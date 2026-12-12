"""Three-component static CMS with POD port/interior spaces and optional positive cubature."""
from time import perf_counter
import numpy as np
from scipy.sparse.linalg import splu
from numba import njit
from mechanics import GAPS,equilibrium
from src.rom.pod import compute_pod
from src.nonlinear.rom import nnls_tolerance


def cms_basis(m,S,port_rank,local_rank):
    # Partition at element faces along the length. Shared nodes carry a common port displacement.
    centers = m.X[m.conn,0].mean(axis=1)
    pieces = np.digitize(centers,[.033,.066])
    domains = [np.unique(m.conn[pieces==i]) for i in range(3)]
    memberships=np.zeros(len(m.X),int)
    for nodes in domains:
        memberships[nodes]+=1
    interface=np.where(memberships[m.free//3]>1)[0]
    interior=np.where(memberships[m.free//3]==1)[0]
    ports=compute_pod(S[interface],r_max=port_rank).Phi
    extension=np.zeros((len(m.free),ports.shape[1]))
    extension[interface]=ports
    lu=splu(m.K[interior][:,interior].tocsc())
    extension[interior]=lu.solve(-(m.K[interior][:,interface]@ports))
    residual=S-extension@(ports.T@S[interface])
    modes=[extension]
    for nodes in domains:
        ids=np.intersect1d(interior,np.where(np.isin(m.free//3,nodes))[0])
        local=compute_pod(residual[ids],r_max=local_rank).Phi
        basis=np.zeros((len(m.free),local.shape[1]))
        basis[ids]=local
        modes.append(basis)
    return np.linalg.qr(np.column_stack(modes),mode='reduced')[0]


@njit(cache=True)
def fill_constitutive_tangent(A, H, coefficient, mu, lam):
    """Derivative of the first Piola stress with respect to the deformation gradient."""
    for j in range(9):
        b, c = divmod(j, 3)
        for k in range(9):
            d, e = divmod(k, 3)
            diagonal = mu if j == k else 0.
            A[j, k] = diagonal + (lam * H[b, c] * H[d, e] - coefficient * H[b, e] * H[d, c])


@njit(cache=True)
def quadrature(q,D,w,mu,lam,tangent,save_point_forces):
    n,r=len(D),len(q)
    energy=0.;res=np.zeros(r);K=np.zeros((r,r))
    samples=np.zeros((n if save_point_forces else 0,r))
    for i in range(n):
        F=(D[i]@q).reshape(3,3)+np.eye(3)
        J=np.linalg.det(F)
        if J<=0:return np.inf,res,K,samples
        H=np.linalg.inv(F).T
        logJ=np.log(J);a=lam*logJ-mu
        P=mu*F+a*H
        energy+=w[i]*(.5*mu*((F*F).sum()-3)-mu*logJ+.5*lam*logJ**2)
        fi=w[i]*(D[i].T@P.flatten())
        res+=fi
        if save_point_forces:samples[i]=fi
        if tangent:
            A = np.empty((9, 9))
            fill_constitutive_tangent(A, H, a, mu, lam)
            K+=w[i]*(D[i].T@(A@D[i]))
    return energy,res,K,samples


class Reduced:
    def __init__(self,m,V):
        self.m=m;self.V=V
        phi=np.zeros((m.ndof,V.shape[1]))
        phi[m.free]=V
        modes=phi.reshape(-1,3,V.shape[1])[m.conn]
        self.D=np.ascontiguousarray(np.einsum('eqna,enbr->eqbar',m.grad,modes,optimize=True).reshape(-1,9,V.shape[1]))
        self.w=m.weight.ravel().copy()
        self.C=np.ascontiguousarray(V[m.contact_dofs].reshape(-1,V.shape[1]))

    def compress(self,S):
        # Match generalized internal forces in the training states, and the rest tangent.
        r=self.V.shape[1]
        rows=[]
        for q in (self.V.T@S).T:
            if np.linalg.norm(q)<1e-10:continue
            _,force,_,samples=quadrature(q,self.D,self.w,self.m.mu,self.m.lam,False,True)
            rows.append(samples.T/max(np.linalg.norm(force),.1))
        identity=np.eye(3)
        A=np.zeros((9,9))
        for j in range(9):
            b,c=divmod(j,3)
            for k in range(9):
                d,e=divmod(k,3)
                A[j,k]=self.m.mu*((j==k)+float(b==e and c==d))+self.m.lam*identity[b,c]*identity[d,e]
        Ke=self.w[:,None,None]*(self.D.transpose(0,2,1)@(A@self.D))
        Kr=Ke.sum(axis=0)
        norm=np.sqrt(np.outer(Kr.diagonal(),Kr.diagonal()))
        indices=np.triu_indices(r)
        rows.append((Ke/norm)[:,indices[0],indices[1]].T)
        G=np.ascontiguousarray(np.vstack(rows))
        weights,info=nnls_tolerance(G,G.sum(axis=1),tol=1e-5,max_active=440)
        active=weights>0
        self.D=np.ascontiguousarray(self.D[active])
        self.w=self.w[active]*weights[active]
        return info

    def evaluate(self,q,center,gap,tangent):
        energy,r,K,_=quadrature(q,self.D,self.w,self.m.mu,self.m.lam,tangent,False)
        ec, contact_force, C, kc, reaction, depth = self.contact_response(q, center, gap)
        if tangent and len(C):
            K += np.sum(C.transpose(0,2,1) @ (kc @ C), axis=0)
        return energy + ec, r + contact_force, K, reaction, depth

    def contact_response(self, q, center, gap):
        ec, active, rc, kc, depth = self.m.contact((self.C @ q).reshape(-1, 2), center, gap)
        C = self.C.reshape(-1, 2, len(q))[active]
        force = C.reshape(-1, len(q)).T @ rc.ravel()
        return ec, force, C, kc, rc[:, 1].sum(), depth

    def run(self):
        q=np.zeros(self.V.shape[1])
        us=[];forces=[];times=[];penetrations=[]
        for gap in GAPS:
            start=perf_counter()
            q,f,d,_=equilibrium(lambda x,k:self.evaluate(x,.071,gap,k),q)
            u=self.V@q  # include full-field reconstruction in online time
            times.append(perf_counter()-start);us.append(u);forces.append(f);penetrations.append(d)
        return dict(u=us,force=forces,times=times,penetration=penetrations)
