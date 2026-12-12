"""Independent analytical two-field sandwich cantilever with effective (thin-face) core shear.
Exact spatial transfer exp(A*x/L), no spatial mesh or fitted frequencies. Numerically find
clamped-free eigenvalues and truncate the exact cosine modal series. Recover mid-core
tau_xz from the section shear Q using the layered first-moment (static shear profile)
coefficient. This stress recovery is a beam approximation in dynamics.
"""
import json,time
import numpy as np
from scipy.linalg import expm,eig,svd
from scipy.optimize import brentq
from sandwich_release import OUT,L,RF,RC,B,T,C
from run_sandwich_beam_verification import theory,theory_profiles
P=100.; th=theory(L); D=th['D0']+th['Df']; S=th['S']
mu=B*(2*T*RF+C*RC); J=B*(RC*C**3+RF*((C+2*T)**3-C**3))/12
tau_per_q=theory_profiles(L,L/2,np.array([0.]),1.)['tau'][0]
def mat(freq):
    # y=[w/L, theta, M*L/D, Q*L^2/D].  xi=x/L; w is downward positive.
    w2=(2*np.pi*freq)**2
    return np.array([[0,1,0,D/(S*L**2)],[0,0,1,0],[0,-J*L**2*w2/D,0,-1],[-mu*L**4*w2/D,0,0,0]])
def residual(f):
    return np.linalg.det(expm(mat(f))[2:,2:])
def roots(n,step):
    found=[]; lo=0.; a=residual(lo)
    while len(found)<n:
        hi=lo+step; b=residual(hi)
        if a*b<0: found.append(brentq(residual,lo,hi,xtol=2e-9))
        lo,a=hi,b
    return np.array(found)
def modes(fs):
    xi=np.linspace(0,1,4097); coeff=[]
    for f in fs:
        A=mat(f); E=expm(A); m0=svd(E[2:,2:])[2][-1]
        vals,V=eig(A); amps=np.linalg.solve(V,np.r_[0,0,m0]); shape=((V*amps)@np.exp(vals[:,None]*xi)).real
        w=L*shape[0]; mnorm=L*np.trapezoid(mu*w*w+J*shape[1]**2,xi)
        Qmid=shape[3,len(xi)//2]*D/L**2
        coeff.append(P*w[-1]/(mnorm*(2*np.pi*f)**2)*np.array([w[-1],Qmid*tau_per_q]))
    return np.array(coeff).T.copy()
def advance(cf,co,n):
    start=time.perf_counter(); out=np.empty((n+1,2)); prev=np.ones(len(cf)); cur=cf/2
    out[0]=co@prev
    for i in range(1,n+1):
        out[i]=co@cur
        if i<n: prev,cur=cur,cf*cur-prev
    return out,time.perf_counter()-start
def main():
    d=json.loads((OUT/'primary.json').read_text()); dt=d['dt_s']; n=round(d['duration_s']/dt)
    start=time.perf_counter(); f=roots(256,12.5); check=roots(256,6.25)
    assert np.allclose(f,check,rtol=1e-9)
    co=modes(f); prep=time.perf_counter()-start
    cf=2*np.cos(2*np.pi*f*dt); tr={}
    for r in (64,128,256):
        wall=[]
        for _ in range(3 if r==256 else 1):
            tr[str(r)],sec=advance(cf[:r],np.ascontiguousarray(co[:,:r]),n);wall.append(sec)
    static=[P*L**3/(3*D)+P*L/S,P*tau_per_q]
    info=dict(bending_D=D,shear_S=S,mu=mu,J=J,frequencies_hz=f.tolist(),unit_force_to_mid_tau=tau_per_q,static_si=static,initial_256_si=tr['256'][0].tolist(),prep_s=prep,wall_s=wall)
    np.savez_compressed(OUT/'theory.npz',**tr);(OUT/'theory.json').write_text(json.dumps(info,indent=2))
    print('first Hz',f[0],'static, series',static,tr['256'][0], 'wall',wall,'prep',prep)
if __name__=='__main__': main()
