"""Rough per-step cost breakdown of the isaac scene (GPU synchronised around every phase; not a timing of record).

    python examples/m_cloth/profile_isaac.py [iterations]    # prints ms per step and the shares per window
"""
import sys, time, json, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import warp as wp
import cloth as C
import src.cloth.isaac_warp as IW
a = C.argparse.Namespace(N=61, solver="isaac", iterations=10, h=None, pad_contact="rigid", mj_contact="step", flex_radius=0.5e-3,
                         tol_v=1e-3, integrator="bdf2", threads=None, python=False, t_end=None, isaac_iters=int(sys.argv[1]) if len(sys.argv) > 1 else 16)
s = C.settings_from(a); sc = C.make_scene(s)
cl = sc.cloth
T = {}
def wrap(obj, name):
    f = getattr(obj, name)
    def g(*args, **kw):
        wp.synchronize()
        t0 = time.perf_counter()
        r = f(*args, **kw)
        wp.synchronize()
        T[name] = T.get(name, 0.0) + time.perf_counter() - t0
        return r
    setattr(obj, name, g)
for n in ("narrowphase", "_upload_rc", "_shell", "_rigid_pass", "_self_position", "_self_midphase", "_cc", "_root_bound"):
    wrap(cl, n)
arm = sc.arm
for n in ("begin_step", "substep_velocity", "apply_impulses", "substep_integrate"):
    wrap(arm, n)
def run(t1):
    n = 0; wall = 0.0
    while sc.t < t1 - 1e-9:
        wp.synchronize(); t0 = time.perf_counter(); sc.step(); wp.synchronize(); wall += time.perf_counter() - t0; n += 1
    return n, wall
for name, t0, t1 in (("approach (cloth asleep)", 0.0, 3.4), ("close, hold (pinch contacts)", 3.4, 5.3), ("lift .. end", 5.3, 14.5)):
    T.clear()
    n, wall = run(t1)
    print(json.dumps(dict(window=name, steps=n, ms_per_step=1e3 * wall / n, rtf=(t1 - t0) / wall,
                          breakdown_ms_per_step={k: round(1e3 * v / n, 3) for k, v in sorted(T.items(), key=lambda kv: -kv[1])})))
