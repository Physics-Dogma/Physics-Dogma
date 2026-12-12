from time import perf_counter
import numpy as np
from mechanics import equilibrium

def run(finger,center,gaps,linear=False):
    x = np.zeros(len(finger.free))
    xs,forces,penetration,times = [],[],[],[]
    for g in gaps:
        t=perf_counter()
        x,f,d,_=equilibrium(lambda u,k:finger.full(u,center,g,k,linear),x)
        xs.append(x);forces.append(f);penetration.append(d);times.append(perf_counter()-t)
    return dict(u=xs,force=forces,penetration=penetration,times=times,gaps=gaps)
