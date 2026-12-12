"""(README 2026-11-12) python examples/d_can_crush/profile_warp.py 15   # finger travel [mm] at which to profile

Profile the Warp shell engine in the dent scenario mid squeeze (finger travel about 15 mm).

Per kernel GPU times (uncaptured launches, wp.timing_begin), graph replay time per step, host time per control step."""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples/d_can_crush"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))
import can_crush as cc  # noqa: E402

s_stop = float(sys.argv[1]) if len(sys.argv) > 1 else 15.0
o = dict(cc.DEFAULTS)
o["backend"] = "warp"
o["max_wall"] = 1e5
sim = cc.Sim("dent", o)
snap = {}


def hook(sim_, eng, T, name, s):
    if s * 1e3 >= s_stop and "done" not in snap:
        snap["done"] = True
        raise StopIteration


sim.hook = hook
t0 = time.perf_counter()
try:
    for fr in sim.gen:
        pass
except (StopIteration, RuntimeError):
    pass
print(f"reached mid squeeze in {time.perf_counter() - t0:.1f} s", flush=True)
eng = sim.world.eng
import warp as wp  # noqa: E402

from src.shell import warp_engine as we  # noqa: E402

out = {"s_mm": s_stop, "elements": eng.E, "nodes": eng.N, "dt": eng.dt, "pairs": eng.n_pairs, "cap": eng.cap}
print("pairs", eng.n_pairs, "cap", eng.cap, flush=True)

# --- graph replay: steps per second
eng.synchronize()
for n in (1000, 10000):
    t = time.perf_counter()
    eng.step(n)
    eng.synchronize()
    dtw = time.perf_counter() - t
    out[f"graph_us_per_step_{n}"] = dtw / n * 1e6
    print(f"graph replay {n} steps: {dtw / n * 1e6:.2f} us/step", flush=True)

# --- per kernel times (uncaptured)
eng.use_graph = False
eng.step(200)
eng.synchronize()
wp.timing_begin(cuda_filter=wp.TIMING_KERNEL)
nst = 2000
t = time.perf_counter()
eng.step(nst)
eng.synchronize()
dtw = time.perf_counter() - t
res = wp.timing_end()
agg = {}
for r in res:
    k = r.name
    a = agg.setdefault(k, [0, 0.0])
    a[0] += 1
    a[1] += r.elapsed
tot = 0.0
print(f"uncaptured {nst} steps: {dtw / nst * 1e6:.2f} us/step wall", flush=True)
kern = {}
for k, (c, e) in sorted(agg.items(), key=lambda kv: -kv[1][1]):
    kern[k] = dict(calls=c, total_ms=e, us_per_step=e * 1e3 / nst, us_per_call=e * 1e3 / c)
    tot += e
    print(f"  {k:40s} calls {c:6d}  {e * 1e3 / nst:7.2f} us/step  {e * 1e3 / c:7.2f} us/call", flush=True)
print(f"  sum of kernel times {tot * 1e3 / nst:.2f} us/step", flush=True)
out["uncaptured_wall_us_per_step"] = dtw / nst * 1e6
out["kernels"] = kern
out["kernel_sum_us_per_step"] = tot * 1e3 / nst
eng.use_graph = True

# --- host time of one control step (as in contact_phase), chunk 100
w = sim.world
nb = w.n_bodies
parts = {k: 0.0 for k in ("set_vel", "stable_dt", "set_dt", "reset_imp", "step", "sync", "impulse", "energies")}
nc = 200
dirs = np.zeros((nb, 3))
T0 = time.perf_counter()
for c in range(nc):
    t = time.perf_counter()
    for i in range(nb):
        eng.set_body_velocity(i, 0.0 * dirs[i])
    t1 = time.perf_counter(); parts["set_vel"] += t1 - t
    dt = min(eng.stable_dt(w.m.dt_safety), w.m.dt)
    t2 = time.perf_counter(); parts["stable_dt"] += t2 - t1
    eng.set_dt(dt)
    t3 = time.perf_counter(); parts["set_dt"] += t3 - t2
    eng.reset_body_impulse()
    t4 = time.perf_counter(); parts["reset_imp"] += t4 - t3
    eng.step(100)
    t5 = time.perf_counter(); parts["step"] += t5 - t4
    eng.synchronize()
    t6 = time.perf_counter(); parts["sync"] += t6 - t5
    eng.body_impulse_total()
    t7 = time.perf_counter(); parts["impulse"] += t7 - t6
    eng.energies()
    t8 = time.perf_counter(); parts["energies"] += t8 - t7
Ttot = time.perf_counter() - T0
out["control_step_ms"] = Ttot / nc * 1e3
out["control_parts_ms"] = {k: v / nc * 1e3 for k, v in parts.items()}
print(f"control step (100 shell steps): {Ttot / nc * 1e3:.3f} ms = {Ttot / nc / 100 * 1e6:.2f} us/shell step", flush=True)
for k, v in parts.items():
    print(f"  {k:10s} {v / nc * 1e3:.3f} ms", flush=True)
# stable_dt kernel alone
wp.timing_begin(cuda_filter=wp.TIMING_KERNEL)
for c in range(50):
    eng.stable_dt(0.8)
r = wp.timing_end()
out["stable_dt_kernel_us"] = float(np.mean([x.elapsed for x in r]) * 1e3)
print("stable_dt kernel us", out["stable_dt_kernel_us"])
# memory footprint of the element / node state touched per step
E, N, nip = eng.E, eng.N, eng.nip
by_elem = E * (nip * (12 + 4) * 2 + (8 + 8 + 4 + 8) * 2 + 12 * 2 + 4 * 16 * 3 * 1 + 4 * 4 + 4 + 4 + 3 * 8 * 2)
# reads: x,v,w gathers (4 nodes x 36 B), quads 16 B, thick, mat; state sig/ep r+w, qs hgt hgz hgr r+w, e1p r+w, fe me w (4x12x2), eel r+w
out["element_bytes_per_step_est"] = by_elem
print(json.dumps(out, indent=1))
Path(sys.argv[2] if len(sys.argv) > 2 else str(ROOT / "examples/d_can_crush/results/speed_2026-11-12/profile_dent.json")).write_text(json.dumps(out, indent=1))
