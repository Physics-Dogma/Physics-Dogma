#!/usr/bin/env python
"""Stage 4 check: turbulent channel flow (periodic in x and y, walls at z = 0 and 2 delta, driven by a uniform body force
g_x = u_tau^2 / delta, so the wall stress is known exactly) on a coarse lattice, without and with the wall model of the
engine (Spalding's law through the first cell's viscosity, ``wall_model``). Checks: the mean velocity at the first cell
against the log law at y = dx / 2 (u+ = ln(y+) / 0.41 + 5.2), the mean profile, and the bulk velocity against Dean's (1978)
correlation C_f = 0.073 Re_b^-1/4 (C_f = 2 u_tau^2 / U_b^2, Re_b = 2 delta U_b / nu).

    python examples/n_boat/channel_wm.py --cells 20 --re-tau 2000
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.lbm import LBMSimulation, lattice_units  # noqa: E402

KAP, B = 0.41, 5.2


def dean_ub(re_tau, nu, delta):
    """Bulk velocity from Dean's correlation for the given friction velocity (fixed point on Re_b)."""
    ut = re_tau * nu / delta
    ub = 20 * ut
    for _ in range(100):
        reb = 2 * delta * ub / nu
        cf = 0.073 * reb ** -0.25
        ub = ut * math.sqrt(2.0 / cf)
    return ub


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", type=int, default=20, help="cells across the channel (2 delta)")
    ap.add_argument("--re-tau", type=float, default=2000.0)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--flow-throughs", type=float, default=40.0, help="simulated time in delta / u_tau")
    ap.add_argument("--wm", type=int, default=1)
    ap.add_argument("--smagorinsky", type=float, default=0.17)
    a = ap.parse_args(argv)
    nu = 1.0e-6
    delta = a.delta
    ut = a.re_tau * nu / delta
    dx = 2 * delta / a.cells
    ub_dean = dean_ub(a.re_tau, nu, delta)
    units = lattice_units(dx, nu=nu, gravity=(ut * ut / delta, 0.0, 0.0), u_char=1.3 * ub_dean, warn=False)
    nx = int(round(2 * math.pi * delta / dx))
    ny = int(round(math.pi * delta / dx))
    sim = LBMSimulation((0, 0, 0), (nx * dx, ny * dx, 2 * delta), units=units, smagorinsky=a.smagorinsky, free_surface=False,
                        periodic=(True, True, False))
    sim._s.wall_model = a.wm
    xc, yc, zc = sim.cell_centers()
    yw = np.minimum(zc, 2 * delta - zc)
    yp = yw * ut / nu
    u0 = ut * (np.log(np.maximum(yp, 1.0)) / KAP + B)
    rng = np.random.default_rng(1)
    U = np.zeros(sim.shape + (3,))
    U[..., 0] = u0[None, None, :]
    U += 0.1 * ut * 3 * rng.standard_normal(U.shape) * np.sin(math.pi * zc / (2 * delta))[None, None, :, None]
    # streamwise streaks to trip the turbulence
    U[..., 0] += 2 * ut * np.sin(2 * math.pi * yc / (math.pi * delta / 2))[None, :, None] * np.sin(math.pi * zc / (2 * delta))[None, None, :]
    sim.set_fluid(phi=np.ones(sim.shape), velocity=U, hydrostatic=False)
    T = a.flow_throughs * delta / ut
    nsamp = 200
    dt_s = T / nsamp
    t0 = time.perf_counter()
    prof = []
    ub_hist = []
    while sim.time < T - 1e-12:
        sim.advance(dt_s)
        v = np.asarray(sim.velocity)[..., 0]
        p = v.mean(axis=(0, 1))
        ub_hist.append((sim.time, float(p.mean())))
        if sim.time > 0.5 * T:
            prof.append(p)
    wall = time.perf_counter() - t0
    P = np.mean(prof, axis=0)
    half = P[: a.cells // 2]
    y1 = yw[0]
    u1 = 0.5 * (P[0] + P[-1])
    up_log = math.log(y1 * ut / nu) / KAP + B
    res = {"cells": a.cells, "re_tau": a.re_tau, "wall_model": a.wm, "dx": dx, "y1_plus": y1 * ut / nu, "u_tau": ut,
           "U_b": float(P.mean()), "U_b_dean": ub_dean, "U_b_err_rel": float(P.mean()) / ub_dean - 1,
           "u1_plus": u1 / ut, "u1_plus_loglaw": up_log, "u1_err_rel": (u1 / ut) / up_log - 1,
           "profile_yplus": (yw[: a.cells // 2] * ut / nu).tolist(), "profile_uplus": (half / ut).tolist(),
           "loglaw_uplus": (np.log(yw[: a.cells // 2] * ut / nu) / KAP + B).tolist(), "wall_s": wall,
           "ub_history": ub_hist[:: max(1, len(ub_hist) // 20)]}
    out = Path(__file__).resolve().parent / "results" / "channel"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"channel_n{a.cells}_Ret{a.re_tau:g}_wm{a.wm}.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("profile") and k not in ("loglaw_uplus", "ub_history")}, indent=1, default=float))
    print("u+ profile:", np.round(half / ut, 2).tolist())
    print("log law   :", np.round(np.log(yw[: a.cells // 2] * ut / nu) / KAP + B, 2).tolist())
    print("U_b over time (first, last):", ub_hist[0], ub_hist[-1])


if __name__ == "__main__":
    main()
