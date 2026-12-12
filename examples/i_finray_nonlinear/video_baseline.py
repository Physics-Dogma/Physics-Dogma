"""Reproduce the original video's precomputed unit-load solve, timing mechanics only."""
from time import perf_counter
import numpy as np
from scipy.optimize import minimize
from mechanics import GAPS,RADIUS

def prepare(m):
    inner=np.flatnonzero(np.isclose(m.X[:,1],.030)&(abs(m.X[:,0]-.071)<.031))
    ids=np.searchsorted(m.free,3*inner+1)
    basis=np.zeros((len(m.free),len(ids)))
    basis[ids,np.arange(len(ids))]=1
    response=m.model.fem._lu.solve(basis)
    return inner,response,response[ids]

def run(m,inner,response,C):
    lam=np.zeros(len(inner));u=np.zeros_like(m.X)
    times=[];displacements=[];forces=[]
    for gap in GAPS:
        start=perf_counter()
        for it in range(45):
            dx=m.X[inner,0]+u[inner,0]-.071
            bound=np.where(abs(dx)<RADIUS,gap-np.sqrt(np.maximum(RADIUS**2-dx**2,0)),.10)
            def energy(x):
                cx=C@x
                return x@(.5*cx+bound),cx+bound
            opt=minimize(energy,lam,method='L-BFGS-B',jac=True,bounds=[(0,None)]*len(inner),
                         options=dict(ftol=1e-17,gtol=5e-9,maxiter=1000,maxcor=20))
            lam=opt.x
            un=m.model.partition.full_vector(-response@lam).reshape(-1,3)
            if np.max(abs(un-u))<2e-7:
                break
            u=.5*(u+un)
        u=un
        times.append(perf_counter()-start);displacements.append(u.ravel()[m.free]);forces.append(lam.sum())
    return dict(u=np.asarray(displacements),force=forces,times=times,gaps=GAPS)
