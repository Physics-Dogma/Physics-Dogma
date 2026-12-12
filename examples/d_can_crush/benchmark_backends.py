"""Throughput of the shell engines on the can (physics alone): steps per second, element updates per second and the real
time factor (simulated time over wall time) for every available backend, plus the GPU load at the time.

    python examples/d_can_crush/benchmark_backends.py --h-circ 2.0 --h-ax 2.0 --steps 3000 --out results/bench_2mm.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import crush_run as cr  # noqa: E402
from src.shell import ShellSim, available_backends  # noqa: E402

MM = 1e-3


def gpu_load():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().split(",")
        return dict(gpu_util_percent=float(out[0]), gpu_mem_mib=float(out[1]))
    except Exception:
        return {}


def bench(backend, h_circ, h_ax, steps, warm, speed, mass_factor=1.0, target_dt=None):
    m, _ = cr.build_can_model(h_circ * MM, h_ax * MM, mass_factor, None if target_dt is None else target_dt, 0.1)
    sim = ShellSim(m, backend)
    eng = sim.engine
    eng.set_plane_velocity(1, (0.0, 0.0, -speed))
    eng.step(warm)
    eng.synchronize()
    load0 = gpu_load()
    t0 = time.perf_counter()
    eng.step(steps)
    eng.synchronize()
    wall = time.perf_counter() - t0
    load1 = gpu_load()
    return dict(backend=backend, h_circ=h_circ, h_ax=h_ax, elements=m.n_elem, dt=eng.dt, steps=steps, wall_s=wall, steps_per_s=steps / wall,
                element_updates_per_s=steps * m.n_elem / wall, rtf=steps * eng.dt / wall, gpu_before=load0, gpu_after=load1,
                mass_factor=mass_factor, target_dt=target_dt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h-circ", type=float, default=2.0)
    ap.add_argument("--h-ax", type=float, default=2.0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--warm", type=int, default=2000)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--mass-factor", type=float, default=1.0)
    ap.add_argument("--target-dt", type=float, default=None)
    ap.add_argument("--backends", nargs="*", default=None)
    ap.add_argument("--python-steps", type=int, default=20)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = []
    for b in a.backends or available_backends():
        st, wm = (a.python_steps, 5) if b == "python" else (a.steps, a.warm)
        r = bench(b, a.h_circ, a.h_ax, st, wm, a.speed, a.mass_factor, a.target_dt)
        print(json.dumps(r), flush=True)
        res.append(r)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
