"""250 mm cantilever, 100 N static preload and instantaneous undamped release.
Run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/mechanics/sandwich_release.py
Pass --refine for the second mesh (first 10 ms). Outputs use SI except as labeled.
"""
from __future__ import annotations
import argparse, json, time, os
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu, eigsh
from run_sandwich_beam_verification import (graded_mesh, FACE, CORE, B,C,T,ROOT,total_force_on_plane,assemble_global_stiffness)
from src.fem.elements import HEX20, h20_shape, element_dof_indices
L=.25
RF,RC=2700.,100.
OUT=ROOT/'results/studies/sandwich_beam/free_vibration'
clock=time.perf_counter

def assemble(shape):
    mesh=graded_mesh(L,*shape)
    conn=mesh.hexes
    xyz=mesh.nodes[conn]; cent=xyz.mean(1)
    core=(cent[:,2]>T)&(cent[:,2]<T+C)
    K=sum(assemble_global_stiffness(mesh.nodes,[conn[s]],mat) for s,mat in [(core,CORE),(~core,FACE)])
    vol=np.prod(np.ptp(xyz,axis=1),axis=1)
    N,_=HEX20.evaluate()
    mn=N.T@(HEX20.quad_weights[:,None]*N)/8
    scalar=sp.coo_matrix(((vol*np.where(core,RC,RF))[:,None,None].__mul__(mn).ravel(),
                           (np.repeat(conn,20,axis=1).ravel(),np.tile(conn,(1,20)).ravel())),shape=(mesh.n_nodes,)*2).tocsr()
    assert np.isclose(scalar.sum(),L*B*(2*T*RF+C*RC))
    M=sp.kron(scalar,sp.eye(3),format='csr')
    f=total_force_on_plane(mesh,0,L,[0,0,-100.]); assert np.isclose(f[2::3].sum(),-100)
    # Same arithmetic mean on tip nodes as the published static displacement.
    H=np.zeros((2,len(f))); tip=mesh.nodes_on_plane(0,L)
    H[0,3*tip+2]=-1/len(tip)
    # Width-mean tau_xz at (L/2,H/2); average both sides on any element boundary.
    lo=xyz.min(1); hi=xyz.max(1); mid=(C+2*T)/2
    ids=np.flatnonzero(core & (lo[:,0]-1e-10<=L/2)&(hi[:,0]+1e-10>=L/2)&(lo[:,2]-1e-10<=mid)&(hi[:,2]+1e-10>=mid))
    pts,wt=np.polynomial.legendre.leggauss(3)
    width=hi[ids,1]-lo[ids,1]
    for j,iw in zip(ids,width/width.sum()):
        xi=2*(L/2-lo[j,0])/(hi[j,0]-lo[j,0])-1
        z=2*(mid-lo[j,2])/(hi[j,2]-lo[j,2])-1
        _,d=h20_shape(np.stack([pts*0+xi,pts,pts*0+z],axis=1))
        for grad,aw in zip(d,wt/2):
            grad=grad@np.linalg.inv(xyz[j].T@grad)
            H[1,3*conn[j]]+=iw*aw*CORE.shear_modulus*grad[:,2]
            H[1,3*conn[j]+2]+=iw*aw*CORE.shear_modulus*grad[:,0]
    free=np.repeat(~np.isclose(mesh.nodes[:,0],0),3)
    return K[free][:,free].tocsc(),M[free][:,free].tocsr(),f[free],H[:,free],len(conn)

def integrate_full(K,M,u,H,dt,n):
    start=clock(); fac=splu((M+K*(dt**2/4)).tocsc()); prep=clock()-start
    obs=sp.csr_matrix(H); out=np.empty((n+1,2)); start=clock()
    out[0]=obs@u; prev=u; cur=2*fac.solve(M@u)-u
    for i in range(1,n+1):
        out[i]=obs@cur
        if i<n: prev,cur=cur,4*fac.solve(M@cur)-2*cur-prev
    return out,clock()-start,prep

def integrate_rom(ev,q0,H,dt,n):
    start=clock()
    cf=4/(1+ev*dt**2/4)-2
    out=np.empty((n+1,2)); out[0]=H@q0
    prev=q0; cur=cf*q0/2
    for i in range(1,n+1):
        out[i]=H@cur
        if i<n: prev,cur=cur,cf*cur-prev
    return out,clock()-start

def main():
    p=argparse.ArgumentParser();p.add_argument('--refine',action='store_true');a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    shape=(67,4,2,4) if a.refine else (33,2,1,2)
    duration=.010 if a.refine else 1.; dt=1e-5; n=round(duration/dt)
    start=clock(); K,M,f,H,ne=assemble(shape); assembly=clock()-start
    start=clock(); fac=splu(K); u=fac.solve(f); static=clock()-start
    start=clock(); count=4 if a.refine else 64
    from scipy.sparse.linalg import LinearOperator
    ev,V=eigsh(K,k=count,sigma=0.,M=M,OPinv=LinearOperator(K.shape,matvec=fac.solve),v0=np.random.default_rng(2026).normal(size=len(f)))
    basis=clock()-start; idx=np.argsort(ev); ev,V=ev[idx],V[:,idx]
    q0=V.T@(M@u); h=H@V
    assert np.max(abs(V.T@(M@V)-np.eye(count)))<1e-6
    assert np.linalg.norm(K@u-f)/np.linalg.norm(f)<1e-5
    meta=dict(mesh=shape,elements=ne,free_dofs=len(f),dt_s=dt,duration_s=duration,rho_face=RF,rho_core=RC,
              assembly_s=assembly,static_s=static,basis_s=basis,eig_hz=(np.sqrt(ev)/(2*np.pi)).tolist(),initial_si=(H@u).tolist(),
              initial_energy_J=float(f@u/2),static_energy_fractions=(ev*q0**2/(f@u)).tolist())
    print('assembled',shape,len(f),meta['initial_si'],meta['eig_hz'][0],flush=True)
    name='refined' if a.refine else 'primary'
    data=dict(t=dt*np.arange(n+1))
    data['full'],wall,prep=integrate_full(K,M,u,H,dt,n)
    meta.update(full_wall_s=wall,full_factor_s=prep)
    print('full',name,wall,flush=True)
    if not a.refine:
        data['timecheck'],_,_=integrate_full(K,M,u,H,dt/2,round(.01/(dt/2)))
        meta['rom_wall_s']={}
        for r in (1,2,4,8,16,32,64):
            walls=[]
            for rep in range(3):
                data['rom'+str(r)],w=integrate_rom(ev[:r],q0[:r],np.ascontiguousarray(h[:,:r]),dt,n)
                walls.append(w)
            meta['rom_wall_s'][r]=walls
        # Exact in time for the same truncated 3-D basis for the first 10 ms.
        data['exact64_short']=(h*q0)@np.cos(np.sqrt(ev)[:,None]*data['t'][:1001])
    (OUT/(name+'.json')).write_text(json.dumps(meta,indent=2))
    np.savez_compressed(OUT/(name+'.npz'),**data)
if __name__=='__main__': main()
