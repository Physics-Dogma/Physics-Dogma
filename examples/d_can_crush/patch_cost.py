#!/usr/bin/env python
"""Cost per step of the Warp shell engine against the element count (feasibility bound of a substructured model, README
2026-11-12): bands of axial rows cut from the 1 x 1 mm can mesh (same element size, thickness, materials, selective mass
scaling to 1.5e-7 s, self contact, the table plane and 5 hand bodies as in the scenarios), CUDA graph replay.

    python examples/d_can_crush/patch_cost.py --out examples/d_can_crush/results/speed_2026-11-12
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

import can_model as cm  # noqa: E402
import crush_run as cr  # noqa: E402
from src.shell import Body, Plane, ShellModel  # noqa: E402
from src.shell.warp_engine import WarpEngine  # noqa: E402

MM = 1e-3


def band_model(rows_keep, x, q, t, mat, nc, f64=False):
    r = np.arange(len(q)) // nc
    sel = np.isin(r, rows_keep)
    qs = q[sel]
    used = np.unique(qs)
    ren = -np.ones(len(x), np.int64)
    ren[used] = np.arange(len(used))
    m = ShellModel.build(x[used], ren[qs], t[sel], cr.can_materials(), mat_ids=mat[sel], nip=5, target_dt=1.5e-7, eps_t=0.02, eps_w=0.05,
                         eps_r=0.05, self_contact=True, contact_friction=0.2)
    m.planes = [Plane(np.array([0.0, 0.0, x[:, 2].min() - 1e-3]), np.array([0.0, 0.0, 1.0]), np.zeros(3), 0.3)]
    m.bodies = [Body(center=np.array([0.2 + 0.05 * k, 0.0, 0.06]), R=np.eye(3), half=np.array([0.01, 0.01, 0.01]), radius=0.001, friction=0.5)
                for k in range(5)]
    m.position_f64 = f64
    return m


def time_engine(m, n=4000):
    e = WarpEngine(m)
    e.step(1000)
    e.synchronize()
    t0 = time.perf_counter()
    e.step(n)
    e.synchronize()
    return (time.perf_counter() - t0) / n * 1e6, e


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(HERE / "results" / "speed_2026-11-12"))
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    x, q, t, mat, nc, nr = cm.build_can_mesh(1.0 * MM, 1.0 * MM, 10.0 * MM)
    nrow = len(q) // nc
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    res = dict(n_circ=nc, rows=nrow, gpu_before=gpu, cases=[])
    mid = nrow // 2
    for k in (1, 2, 4, 8, 16, 32, 64, 128, nrow):
        rows = np.arange(max(0, mid - k // 2), max(0, mid - k // 2) + k) if k < nrow else np.arange(nrow)
        m = band_model(rows, x, q, t, mat, nc)
        us, e = time_engine(m)
        m64 = band_model(rows, x, q, t, mat, nc, f64=True)
        us64, _ = time_engine(m64)
        res["cases"].append(dict(rows=int(k), elements=int(m.n_elem), nodes=int(m.n_nodes), dt=float(m.dt), us_per_step=us, us_per_step_x64=us64,
                                 pairs=int(e.n_pairs)))
        print(f"rows {k:4d} elements {m.n_elem:6d}  dt {m.dt:.2e}  {us:7.2f} us/step (float64 positions {us64:7.2f})  pairs {e.n_pairs}", flush=True)
    res["gpu_after"] = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    (out / "patch_cost.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
