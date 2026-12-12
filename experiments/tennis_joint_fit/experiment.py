"""Joint inverse test on the filmed drop's fixed FEM basis. Run prepare.py first."""
import json
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
model = np.load(HERE/'model.npz')
gas = np.load(HERE/'gas_projection.npz')
fit = np.load(HERE/'fit.npz')
E0, RHO0 = float(gas['modulus']), float(gas['rho'])
REFERENCE = np.array([E0, RHO0, fit['hist'][-1,0]])
UNITS = np.array([1e7,1e3,1e-4])
GRAVITY = -model['grav'][0]/model['M'][0,0]
DT = .00025
SAMPLE = fit['ts']
SPEED = float(np.load(HERE/'track.npz')['speed'])
SHELL_K = model['K'] - gas['K']
SHELL_M = model['M'] - gas['M']
Z = model['X'][:,2]
ZB = model['B'][:,2].copy()
LOW = Z < .023
FLOOR_B = ZB[LOW].copy()
FLOOR_Z = Z[LOW]
# Illustrative per-reading uncertainties, in metres, newtons and kilograms.
SIGMA = np.r_[np.full(len(SAMPLE),.005), 1., .0001]


def plate_force(ks, penalty, closure=.006):
    """Symmetric, frictionless, quasi-static plates. Gas compression is isothermal."""
    stiff = ks + gas['K']/float(gas['gamma'])
    upper = Z > Z.max() - .012
    lower = Z < Z.min() + .012
    basis = np.vstack((ZB[lower], -ZB[upper]))
    gaps = np.r_[Z[lower]-Z.min(),Z.max()-Z[upper]] - closure/2
    weights = np.r_[penalty[lower],penalty[upper]]
    active = gaps < 0
    for _ in range(25):
        b = basis[active]
        k = weights[active]
        lu = cho_factor(stiff + (b.T*k)@b)
        state = cho_solve(lu,-b.T@(k*gaps[active]))
        gap = gaps + basis@state
        if np.array_equal(active, gap<0):
            break
        active = gap < 0
    else:
        raise RuntimeError('Plate active set did not converge')
    top = np.arange(len(gaps)) >= lower.sum()
    force = -weights[top & active]@gap[top & active]
    # The penalty scales with E, including its explicit contribution to the reaction.
    dstate = cho_solve(lu, -ks@state - b.T@(k*gap[active]))
    slope = force - weights[top & active]@(basis[top & active]@dstate)
    return force, slope


@lru_cache(maxsize=256)
def simulate(log_params):
    return forward(log_params)


def forward(log_params, record_motion=False, end_time=None):
    E,rho,beta = UNITS*np.exp(log_params)
    ks = SHELL_K*(E/E0)
    ms = SHELL_M*(rho/RHO0)
    K = ks + gas['K']
    M = ms + gas['M']
    C = beta*K
    mass = M[0,0]
    com = M[0]/mass
    dcom = (ms[0]-com*ms[0,0])/mass
    gravity = -GRAVITY*M[:,0]
    penalty = model['kn']*(E/E0)
    kn = penalty[LOW]
    c0 = DT*DT/4
    c1 = DT/2
    effective = M + c1*C + c0*K
    # The original drop starts at -0.624 s. Its undeformed ballistic state at
    # -0.006 s is known exactly, before the first floor contact.
    t0 = -.006
    end = SAMPLE[-1] if end_time is None else max(end_time, SAMPLE[-1])
    timeline = t0 + DT*np.arange(round((end-t0)/DT)+2)
    u = np.zeros(len(M))
    lead = .624
    elapsed = t0 + lead
    initial_v = 9.81*lead-SPEED  # Initialization used by the video solver.
    u[0] = SPEED*lead-.5*9.81*lead**2 + initial_v*elapsed-.5*GRAVITY*elapsed**2
    v = np.zeros_like(u)
    v[0] = initial_v-GRAVITY*elapsed
    a = np.zeros_like(u)
    a[0] = -GRAVITY
    du,dv,da = np.zeros((3,len(M),3))
    heights = np.empty(len(timeline))
    jac = np.zeros((len(timeline),3))
    if record_motion:
        states = np.empty((len(timeline),len(M)))
        states[0] = u
    heights[0] = com@u
    zero = np.empty(0,dtype=int)
    factors = {}
    for i in range(1,len(timeline)):
        pred = u + DT*v + c0*a
        vel = v + c1*a
        rhs = gravity-C@vel-K@pred
        near = pred[0] < .023
        active = np.flatnonzero(FLOOR_Z+FLOOR_B@pred<0) if near else zero
        for _ in range(15):
            key = active.tobytes()
            if key not in factors:
                b = FLOOR_B[active]
                kc = (b.T*kn[active])@b
                offset = b.T@(kn[active]*FLOOR_Z[active])
                factors[key] = cho_factor(effective+c0*kc),kc,offset
            lu,kc,offset = factors[key]
            a = cho_solve(lu,rhs-kc@pred-offset,check_finite=False)
            u = pred + c0*a
            updated = np.flatnonzero(FLOOR_Z+FLOOR_B@u<0) if near else zero
            if np.array_equal(updated,active):
                break
            active = updated
        else:
            raise RuntimeError('Impact active set did not converge')
        v = vel + c1*a
        dp = du + DT*dv + c0*da
        dw = dv + c1*da
        tangent_rhs = -(K+kc)@dp - C@dw
        tangent_rhs[:,0] -= ks@(u+beta*v) + kc@u+offset
        tangent_rhs[:,1] -= ms@a + GRAVITY*ms[:,0]
        tangent_rhs[:,2] -= C@v
        da = cho_solve(lu,tangent_rhs,check_finite=False)
        du = dp + c0*da
        dv = dw + c1*da
        if record_motion:
            states[i] = u
        heights[i] = com@u
        jac[i] = com@du
        jac[i,1] += dcom@u

    positions = np.interp(SAMPLE,timeline,heights)
    height_jac = np.column_stack([np.interp(SAMPLE,timeline,j) for j in jac.T])
    force,dforce = plate_force(ks,penalty)
    observations = np.r_[positions,force,mass]
    if record_motion:
        return observations, timeline, states, heights
    return observations,np.vstack((height_jac,[dforce,0,0],[0,ms[0,0],0]))


def inverse(start, observed, count, accepted=None):
    def residual(x):
        return ((simulate(tuple(x))[0]-observed)/SIGMA)[:count]
    def tangent(x):
        if accepted is not None:
            accepted.append(x.copy())
        return (simulate(tuple(x))[1]/SIGMA[:,None])[:count]
    limits = np.log(np.array([[5e6,650,50e-6],[45e6,2500,550e-6]])/UNITS)
    fit_result = least_squares(residual,np.log(start/UNITS),jac=tangent,bounds=limits,
                               max_nfev=45,gtol=1e-8,ftol=1e-11,xtol=1e-10)
    estimate = UNITS*np.exp(fit_result.x)
    pred = simulate(tuple(fit_result.x))[0]
    return dict(start=start.tolist(),estimate=estimate.tolist(),
                error_percent=(100*(estimate/REFERENCE-1)).tolist(),
                height_rmse_mm=float(1000*np.sqrt(np.mean((pred[:len(SAMPLE)]-observed[:len(SAMPLE)])**2))),
                nfev=fit_result.nfev,status=fit_result.status)


def filmed_trials():
    # Only the 19 recorded rebound heights enter these fits; no specimen mass
    # or compression force was measured in the drop video.
    trials = []
    for factors in ([.85,1.12,1.2],[1.15,.9,.8],[.9,.85,1.15]):
        observed = np.r_[fit['obs'],np.nan,np.nan]
        record = inverse(REFERENCE*np.array(factors),observed,len(SAMPLE))
        del record['error_percent']  # The specimen's true parameters are unknown.
        trials.append(record)
        print('recorded heights',record['estimate'],record['height_rmse_mm'],flush=True)
    return trials


def main():
    x=np.log(REFERENCE/UNITS)
    truth,J=simulate(tuple(x))
    expected = np.interp(SAMPLE,fit['time'],fit['height'][-1])
    baseline_difference = float(np.max(np.abs(expected-truth[:len(SAMPLE)])))
    assert baseline_difference < .0001, baseline_difference
    fd_step = 1e-5
    finite = np.column_stack([(simulate(tuple(x+d))[0]-simulate(tuple(x-d))[0])/(2*fd_step)
                              for d in np.eye(3)*fd_step])
    rel = np.linalg.norm((J-finite)/SIGMA[:,None],axis=0)/np.linalg.norm(finite/SIGMA[:,None],axis=0)
    assert np.max(rel)<.005,rel
    report=dict(reference=REFERENCE.tolist(),sample_times_s=SAMPLE.tolist(),clean_observations=truth.tolist(),
                sigma=SIGMA.tolist(),jacobian_fd_relative_errors=rel.tolist(),baseline_max_deviation_m=baseline_difference,
                singular_values={}, trials=[])
    for mode,count in [('trajectory',len(SAMPLE)),('trajectory_force_mass',len(truth))]:
        sv=np.linalg.svd((J/SIGMA[:,None])[:count],compute_uv=False)
        report['singular_values'][mode]=sv.tolist()
        print(mode,'weighted singular values',sv,flush=True)
    for seed in [None,7,11,19]:
        rng=np.random.default_rng(seed)
        observed=truth.copy() if seed is None else truth+rng.normal(size=len(truth))*SIGMA
        for mode,count in [('trajectory',len(SAMPLE)),('trajectory_force_mass',len(truth))]:
            offsets=[[.85,1.12,1.2],[1.15,.9,.8],[.9,.85,1.15]] if seed in (None,7) else [[.85,1.12,1.2]]
            for factors in offsets:
                record=inverse(REFERENCE*np.array(factors),observed,count)
                record.update(seed=seed,mode=mode)
                print(seed,mode,np.round(record['error_percent'],3),record['height_rmse_mm'],record['nfev'],flush=True)
                report['trials'].append(record)
                (HERE/'results.json').write_text(json.dumps(report,indent=2)+'\n')

    report['filmed_height_trials'] = filmed_trials()
    (HERE/'results.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    main()
