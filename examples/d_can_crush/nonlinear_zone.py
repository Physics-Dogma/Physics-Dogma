#!/usr/bin/env python
"""Extent of the nonlinear zone of the can in a Panda scenario (feasibility bound of a substructured reduced model, README
2026-11-12): which elements leave the range of a linear (small displacement, elastic) superelement, at the end and over time.

    python examples/d_can_crush/nonlinear_zone.py --scenario dent --out examples/d_can_crush/results/speed_2026-11-12

Runs the unchanged scenario (``can_crush.Sim``, default settings, Warp) and every ``--every-us`` of shell time reads the
element state. Per element and snapshot (rigid motion of the whole can removed by a least squares rigid fit, Kabsch):

* plastic: equivalent plastic strain above 0 at any of the 5 Gauss points (history: once plastic, always counted);
* rotation: angle between the element normal and its initial normal (after the rigid fit) above 0.05 and 0.10 rad;
* deflection: displacement of the element centre normal to its initial mid-surface above 1 t (0.103 mm) and 1 mm.

Writes ``nonlinear_zone_<scenario>.json`` (counts and fractions over time, final masks summarised by axial rows) and
``nonlinear_zone_<scenario>.npz`` (per element first time of each criterion).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[1] / "examples"))

import can_crush as cc  # noqa: E402


def kabsch(P, Q):
    """Rotation R and translation t that best map P to Q (least squares, rows are points)."""
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    return R, qc - R @ pc


def normals(x, q):
    d1 = x[q[:, 2]] - x[q[:, 0]]
    d2 = x[q[:, 3]] - x[q[:, 1]]
    n = np.cross(d1, d2)
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="dent", choices=cc.ALL_SCENARIOS)
    p.add_argument("--every-us", type=float, default=500.0, help="snapshot interval [us of shell time]")
    p.add_argument("--out", default=str(HERE / "results" / "speed_2026-11-12"))
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    o = dict(cc.DEFAULTS)
    o["backend"] = "warp"
    sim = cc.Sim(a.scenario, o)
    w = sim.world
    m = w.m
    q = m.quads
    E = m.n_elem
    x0 = w.x_init.copy()
    n0 = normals(x0, q)
    c0 = x0[q].mean(1)
    t = m.thick
    crit = ("plastic", "rot_0.05", "rot_0.10", "defl_1t", "defl_1mm")
    first = {k: np.full(E, np.inf) for k in crit}
    hist = []
    state = dict(t_next=0.0)

    def hook(sim_, eng, T, name, s):
        if w.t < state["t_next"]:
            return
        state["t_next"] = w.t + a.every_us * 1e-6
        x = eng.positions()
        R, tr = kabsch(x0, x)
        xr = (x - tr) @ R                    # current positions brought back by the rigid fit (R^T (x - t))
        ep = eng.ep.numpy().reshape(E, -1).max(1)
        nn = normals(xr, q)
        ang = np.arccos(np.clip(np.sum(nn * n0, 1), -1.0, 1.0))
        cen = xr[q].mean(1)
        dn = np.abs(np.sum((cen - c0) * n0, 1))
        masks = {"plastic": ep > 0.0, "rot_0.05": ang > 0.05, "rot_0.10": ang > 0.10, "defl_1t": dn > t, "defl_1mm": dn > 1e-3}
        for k, mk in masks.items():
            first[k] = np.where(mk & ~np.isfinite(first[k]), w.t, first[k])
        ever = {k: int(np.isfinite(first[k]).sum()) for k in crit}
        union = np.zeros(E, bool)
        for k in ("plastic", "rot_0.10", "defl_1t"):
            union |= np.isfinite(first[k])
        hist.append(dict(shell_t_ms=w.t * 1e3, phase=name, travel_mm=s * 1e3, now={k: int(v.sum()) for k, v in masks.items()}, ever=ever,
                         union_plastic_rot010_defl1t=int(union.sum()), rigid_rotation_deg=float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))))

    sim.hook = hook
    for _ in sim.gen:
        pass
    # summary by axial row of the revolved mesh (n_circ elements per row)
    nc = w.n_circ
    rows = E // nc
    ax_row = c0[:, 2] if a.scenario != "side" else None
    res = dict(scenario=a.scenario, elements=E, n_circ=nc, rows=rows, every_us=a.every_us, history=hist,
               final_ever={k: int(np.isfinite(first[k]).sum()) for k in crit},
               final_ever_fraction={k: float(np.isfinite(first[k]).mean()) for k in crit})
    union = np.zeros(E, bool)
    for k in ("plastic", "rot_0.10", "defl_1t"):
        union |= np.isfinite(first[k])
    res["union_plastic_rot010_defl1t"] = int(union.sum())
    res["union_fraction"] = float(union.mean())
    # rows touched by the union (the patch of a structured revolved mesh is a band of rows) and per row circumferential coverage
    row_id = np.arange(E) // nc
    touched = np.unique(row_id[union])
    res["rows_touched"] = int(len(touched))
    res["rows_touched_range"] = [int(touched.min()), int(touched.max())] if len(touched) else None
    res["band_elements"] = int((touched.max() - touched.min() + 1) * nc) if len(touched) else 0
    for k in crit:
        r = np.unique(row_id[np.isfinite(first[k])])
        res[f"rows_{k}"] = int(len(r))
    res["phases"] = [{k: v for k, v in ph.items() if k in ("name", "Fmax_N", "travel_at_max_mm", "kin_over_int_max", "steps")} for ph in sim.phases]
    (out / f"nonlinear_zone_{a.scenario}.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(out / f"nonlinear_zone_{a.scenario}.npz", **{f"first_{k}": v for k, v in first.items()}, centroid0=c0, row=row_id)
    print(json.dumps({k: v for k, v in res.items() if k != "history"}, indent=1))


if __name__ == "__main__":
    main()
