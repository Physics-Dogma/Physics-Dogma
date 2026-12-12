"""Short displacement-controlled equilibrium probe starting at the saved first touch."""
import json
from time import perf_counter
import numpy as np
from scipy import sparse
from dent_contact_minute import CONTACT, TIMES, OUT
from dent_bathe import ImplicitCan


def run():
    sim = ImplicitCan(True)
    with np.load(OUT / 'touch.npz') as snap:
        y = snap['y'].astype(float)
        sim.block.set_state(**{k: snap[k].reshape(a.shape) for k, a in sim.block.get_state().items()})
    sim.m.damping = 0.
    t0 = TIMES[CONTACT]
    travel = sim.travel.copy()
    hold = np.interp(t0, sim.t, travel)
    scale = sim.scale
    def norm(f):
        return float(np.linalg.norm(scale*f))
    def internal(z, old):
        inc = z-old
        f, m = sim.block.step(sim.m.x0+z[:,:3], inc[:,:3], inc[:,3:], 1., commit=False)
        return np.column_stack([np.bincount(sim.quads.ravel(), weights=v[:,:,k].ravel(), minlength=len(z))
                                for v in (f,m) for k in range(3)])
    history = []
    start = perf_counter()
    advance = 0.
    du = .002
    try:
        for attempt in range(16):
            fixed = attempt == 0
            if fixed:
                sim.travel = np.full_like(travel,hold)
            else:
                sim.travel = travel
            target = t0 if fixed else t0+(advance+du)/.5
            h = .0002 if fixed else du/.5  # slip regularization scale; no inertia
            z = y.copy()
            def ev(q, tangent=False):
                return sim.forces(q,y,(q-y)/h,target,coef=h if tangent else None)
            for it in range(30):
                f, blocks, load = ev(z, True)
                err = norm(f)
                row = dict(attempt=attempt, it=it, residual=err, reaction_N=float(load), seconds=perf_counter()-start)
                history.append(row)
                if err < .0002 + .0002*abs(load):
                    inc = z-y
                    sim.block.step(sim.m.x0+z[:,:3],inc[:,:3],inc[:,3:],1.,commit=True)
                    y=z
                    if not fixed: advance+=du
                    row['status']='converged'
                    break
                K=sim.K.copy()
                for ids,jac in blocks:
                    idx=sim.dof[ids]
                    rr,cc=np.broadcast_arrays(idx[:,:,None],idx[:,None,:])
                    K+=sparse.coo_matrix((jac.ravel(),(rr.ravel(),cc.ravel())),shape=K.shape).tocsc()
                reg=sparse.diags(np.maximum(abs(sim.K.diagonal()),1.)*1e-7)
                lu=sim._factor_gpu(K+reg,f.ravel())
                d=lu.solve().reshape(z.shape)
                def check_direction():
                    # Residual R=-forces; material history frozen across all probes.
                    probes=[]
                    shell0=internal(z,y)
                    ks=(sim.K@d.ravel()).reshape(z.shape)
                    kt=(K@d.ravel()).reshape(z.shape)
                    for eps in (1e-5,1e-6,1e-7):
                        delta=(f-ev(z+eps*d)[0])/eps
                        shell=(internal(z+eps*d,y)-shell0)/eps
                        probes.append(dict(eps=eps,total_rel=norm(kt-delta)/max(norm(delta),1e-15),
                                           shell_rel=norm(ks-shell)/max(norm(shell),1e-15),
                                           shell_abs=norm(ks-shell),contact_abs=norm((kt-ks)-(delta-shell))))
                    return probes
                if it == 0:
                    row['directional_check'] = check_direction()
                for power in range(12):
                    trial=z+d/(2**power)
                    if norm(ev(trial)[0])<err:
                        z=trial
                        break
                else:
                    row['status']='line_search_stalled'
                    if 'directional_check' not in row:
                        row['directional_check'] = check_direction()
                    node = int(np.argmax(np.linalg.norm(scale*f, axis=1)))
                    row['peak_residual_node'] = dict(node=node, world_position_m=(sim.m.x0[node]+z[node,:3]+sim.world.origin).tolist(), force_N=f[node,:3].tolist(), moment_Nm=f[node,3:].tolist(), touching_rigid=any(node in ids for ids,_ in blocks))
                    break
                if perf_counter()-start>60: break
            if (fixed and history[-1].get('status')!='converged') or advance>=.002 or perf_counter()-start>60:
                break
            if not fixed and history[-1].get('status')!='converged': du/=2
            du=min(du,.002-advance)
    finally:
        sim.close()
    result=dict(wall_s=perf_counter()-start,advance_mm=advance*1000,iterations=history)
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    run()
