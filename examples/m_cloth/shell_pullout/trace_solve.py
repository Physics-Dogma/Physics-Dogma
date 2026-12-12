"""Eliminate non-contact coordinates exactly inside the large pull-out Newton solve.

Kinematic and friction rows stay those of the reference. Only the coordinates
touched by the active contact Jacobian take part in the dense Newton updates.
"""
import logging
import numpy as np
import scipy.linalg as la
from scipy import sparse
from src.cloth.mj_reference import ClothMJPython

class CPUFactor:
    def __init__(self,m):
        from cvxopt import spmatrix,cholmod
        c=sparse.tril(m,format='coo')
        a=spmatrix(c.data,c.row,c.col,m.shape)
        self.L=cholmod.symbolic(a);cholmod.numeric(a,self.L)
    def solve(self,b):
        from cvxopt import matrix,cholmod
        r=matrix(b);cholmod.solve(self.L,r)
        return np.asarray(r).reshape(b.shape)
class DeviceFactor:
    def __init__(self,m,b):
        from nvmath.sparse.advanced import DirectSolver
        logger=logging.getLogger('shell.cudss');logger.setLevel(logging.ERROR)
        self.D=DirectSolver(m.tocsr(),np.asfortranarray(b), options={'sparse_system_type':3,'logger':logger})
        self.D.plan();self.D.factorize()
    def solve(self,b):
        self.D.reset_operands(b=np.asfortranarray(b))
        return self.D.solve()
    def close(self):self.D.free()

class Trace:
    def rows(self,x,v,cons,h,arm):
        result=super().rows(x,v,cons,h,arm)
        J=result[0]
        mask=np.r_[np.repeat(self.free,3),np.ones(J.shape[1]-3*self.n,bool)]
        touched=np.unique(J.indices)
        self.trace_ids=(np.cumsum(mask)-1)[touched[mask[touched]]]
        return result
    def linear_solver(self,m):
        engine=self
        class Factor:
            def solve(_,b):
                ids=getattr(engine,'trace_ids',np.array([],dtype=int))
                B=np.zeros((len(b),1+len(ids)),order='F')
                B[:,0]=b; B[ids,np.arange(len(ids))+1]=1.
                if engine.device=='cpu': X=CPUFactor(m).solve(B)
                else:
                    fac=DeviceFactor(m,B)
                    try:X=fac.D.solve()
                    finally:fac.close()
                X=np.asarray(X).reshape(B.shape)
                engine.a_free=X[:,0].copy();engine.U=X[:,1:].copy()
                return engine.a_free
        return Factor()
    def solve(self,m,rhs,J,aref,D,a0):
        if not len(D):return self.a_free,0,{'cost':0.,'gradient':0.}
        ids=np.unique(J.indices);n=len(ids)
        assert np.array_equal(ids,self.trace_ids)
        U=self.U
        H=U[ids,:];H=.5*(H+H.T)
        S=la.cho_solve(la.cho_factor(H),np.eye(n))
        j=J[:,ids].toarray()
        target=S@self.a_free[ids]
        a=a0[ids].copy()
        scales=1/(self.meaninertia*len(rhs))
        r=1/D.reshape(-1,3);mu=np.asarray([el[2] for el in self._groups])
        eye2=np.eye(2)
        def eval_(a):
            gap=(j@a-aref).reshape(-1,3); z=gap[:,0];t=gap[:,1:]
            mag=np.linalg.norm(t,axis=1); unit=t/np.maximum(mag,1e-30)[:,None]
            trial=-gap/r;stick=np.linalg.norm(trial[:,1:],axis=1)<=mu*trial[:,0]
            slope=1/(r[:,0]+mu**2*r[:,1]); fn=np.maximum(0,(mu*mag-z)*slope)
            d=np.column_stack((np.ones(len(z)),-mu[:,None]*unit))
            force=fn[:,None]*d;force[stick]=trial[stick]
            Ed=.5*np.sum(r*force**2)
            h=(slope*(fn>0))[:,None,None]*d[:,:,None]*d[:,None,:]
            h[:,1:,1:]+=(mu*fn/np.maximum(mag,1e-30))[:,None,None]*(eye2-unit[:,:,None]*unit[:,None,:])
            h[stick]=(np.eye(3)/r[stick,:,None])
            grad=S@a-target-j.T@force.ravel()
            return .5*a@S@a-target@a+Ed,grad,h
        for it in range(self.opt.iterations):
            cost,g,h=eval_(a)
            H=S+j.T@(h@j.reshape(-1,3,n)).reshape(-1,n)
            p=la.cho_solve(la.cho_factor(H),-g)
            if scales*np.linalg.norm(g)<1.e-9 or -.5*scales*(g@p)<1.e-12:break
            for ls in range(26):
                anew=a+p*2**-ls
                cnew,gn,_=eval_(anew)
                if cnew<cost or np.linalg.norm(gn)<.8*np.linalg.norm(g):
                    a=anew;break
            else:raise ArithmeticError('trace Newton line search failed')
        else:raise ArithmeticError('trace Newton iteration limit')
        # Recover all unconstrained cloth coordinates from the original equations.
        x=self.a_free+U@(S@(a-self.a_free[ids]))
        return x,it,dict(cost=float(cost),gradient=float(np.linalg.norm(g)*scales))
