"""Run CPU or GPU shell pull-out, including the same force-controlled FEM contact rig."""
import argparse,json,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parents[2]),str(HERE.parent)]
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
import warp as wp
from operators import Shell
from pullout import (grid_sheet,model_from_mesh,ClothParams,ContactSpec,Geom,BOX,
                     MJOptions,ClothMJPython,ArmBody,ArmTerms,DT)

class Coupled(ClothMJPython):
    def smooth(self,x,v,h):
        return self.shell.smooth(x,v,h)
    def linear_solver(self,matrix):
        if self.shell.device=='cpu':return splu(matrix.tocsc(),permc_spec='MMD_AT_PLUS_A')
        from nvmath.sparse.advanced import DirectSolver
        m=matrix.tocsr();m.sort_indices()
        old=getattr(self,'pattern',None)
        if old is None or not (np.array_equal(m.indptr,old.indptr) and np.array_equal(m.indices,old.indices)):
            if old is not None:self.factor.free()
            self.factor=DirectSolver(m,np.zeros(m.shape[0]));self.factor.plan()
        else:self.factor.reset_operands(a=m)
        self.pattern=m
        self.factor.factorize()
        class Factor:
            def solve(_,b):
                self.factor.reset_operands(b=np.ascontiguousarray(b))
                return self.factor.solve()
        return Factor()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('method',choices=['fd','sph','fem'])
    p.add_argument('backend',choices=['cpu','gpu']);p.add_argument('case',choices=['coupon','sheet'])
    p.add_argument('--steps',type=int,default=None);p.add_argument('--tag',default='')
    p.add_argument('--until-slip',action='store_true',help='stop after gross slip and 4.5 mm marker travel, or at the time limit')
    a=p.parse_args();dev='cuda:0' if a.backend=='gpu' else 'cpu'
    auto=a.steps is None
    if auto:a.steps=240
    L,W,nx,ny=(.020,.040,5,9) if a.case=='coupon' else (.25,.25,61,61)
    mesh=grid_sheet(L,W,nx,ny,origin=(-L/2,0,.005),axes=[[1,0],[0,0],[0,-1]])
    m=model_from_mesh(mesh,ClothParams(),radius=.0005)
    spec=ContactSpec(friction=.5,solref=(.0002,1),priority=1)
    pads=[Geom(BOX,(.012,.002,.006),np.array([0.,s*.00251,0.]),np.eye(3),spec,body=n) for s,n in zip((-1,1),'LR')]
    end=np.isclose(mesh.uv[:,1],W)
    marker=(np.isclose(mesh.uv[:,1],round(.005/(W/(ny-1)))*W/(ny-1))) & (np.abs(mesh.X[:,0])<=.01001)
    opt=MJOptions(timestep=DT,gravity=(0,0,0),cone='elliptic',impratio=10.,refsafe=False,iterations=100)
    klass=ClothMJPython if a.method=='fem' else Coupled
    assert a.method!='fem' or a.backend=='cpu'
    if a.case=='sheet':
        from trace_solve import Trace
        klass=type('TraceCoupled',(Trace,klass),{})
    e=klass(m,pads,opt,ContactSpec(friction=.5),False,pinned=np.flatnonzero(end),arm_inertia_diag=np.full(2,.05))
    e.device=dev
    if a.method!='fem':
        e.shell=Shell(mesh,a.method,dev)
        e.smooth(e.x,e.v,DT)       # JIT excluded
        if a.backend=='gpu': e.linear_solver(sparse.eye(4,format='csr')).solve(np.ones(4)) # load libraries/context
    dest=HERE.parent/'results'/'shell_pullout';dest.mkdir(exist_ok=True,parents=True)
    name=f'{a.case}_{a.method}_{a.backend}{a.tag}'
    vel=np.zeros(2);rows=[];steps_s=0.;start=time.perf_counter()
    # Cache identical pre-step operator for diagnostic driven-edge reaction.
    base=e.smooth
    def smooth(x,v,h):
        e.last_smooth=base(x,v,h)
        return e.last_smooth
    e.smooth=smooth
    status='complete'; had_gross=False
    try:
        for k in range(a.steps):
            clamp=30*min(1.,(k+1)/40)
            bodies={}
            for j,pad in enumerate(pads):
                jac=np.zeros((3,2));jac[1,j]=1.
                bodies[pad.body]=ArmBody(pad.pos.copy(),jac,np.zeros_like(jac),20.)
            arm=ArmTerms(np.diag([.05,.05]),clamp*np.array([1.,-1.]),vel.copy(),bodies)
            e.v[end,2]=-.06*np.clip((k-79)/20,0,1)
            x,v=e.x.copy(),e.v.copy()
            t=time.perf_counter();info=e.step(arm=arm);steps_s+=time.perf_counter()-t
            if not info.converged or not np.isfinite(e.x).all():raise ArithmeticError(f'failed at {k}')
            mat,rhs=e.last_smooth
            J,_,_,_=e.rows(x,v,e.contacts,DT,arm)
            res=mat@((e.v-v).ravel()/DT)-rhs-(J.T@e.efc_force)[:3*e.n]
            pull=-res.reshape(-1,3)[end,2].sum()
            vel+=DT*info.a_arm
            for j,pad in enumerate(pads):pad.pos[1]+=DT*vel[j]
            f=np.array(info.geom_force); tr=e.efc_force.reshape(-1,3);fn=tr[:,0]
            sat=(fn>1e-8)&(np.linalg.norm(tr[:,1:],axis=1)>=(.5-1e-7)*fn)
            frac=fn[sat].sum()/max(1e-30,fn.sum())
            rows.append([(k+1)*DT,clamp,-f[0,1],f[1,1],pull,-f[:,2].sum(),
                         1000*np.mean(mesh.X[end,2]-e.x[end,2]),1000*np.mean(mesh.X[marker,2]-e.x[marker,2]),frac])
            if k>=80 and frac>.99:had_gross=True
            if a.until_slip and k>=239 and had_gross and rows[-1][7]>=4.5:break
            if (k+1)%40==0:print(name,k+1,round(time.perf_counter()-start,2),'s wall, pull N / relative mm / sliding load',np.round([pull,rows[-1][7],frac],3),flush=True)
    except BaseException as exc:
        status=repr(exc)
        raise
    finally:
        wall=time.perf_counter()-start
        np.savetxt(dest/(name+'.csv'),rows,delimiter=',',header='time_s,command_per_pad_N,left_N,right_N,pull_N,pad_shear_N,end_mm,marker_mm,sliding_load_fraction',comments='')
        result=dict(method=a.method,backend=a.backend,case=a.case,status=status,steps=len(rows),wall_s=wall,step_s=steps_s,rtf=len(rows)*DT/wall,nodes=mesh.n)
        (dest/(name+'.json')).write_text(json.dumps(result,indent=2));print(result,flush=True)
        if hasattr(getattr(e,'global_factor',None),'close'):e.global_factor.close()
        if getattr(e,'factor',None):e.factor.free()
if __name__=='__main__':main()
