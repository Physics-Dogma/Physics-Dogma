#!/usr/bin/env python
"""Stage 4: calm-water resistance of the Wigley III hull (L = 1 m) towed at a Froude number, free to sink and trim, with
the wall-stress wall model of the lattice (``--no-wm``: without it) and the skin friction of the same law in the force.

Reference: Journee (1992), measured still-water resistance of the 3 m Wigley III: 3.42 N at Fn 0.2, 9.97 N at Fn 0.3. The
1 m model has a lower Reynolds number; the comparison is made the ITTC-1957 way: C_T = R / (1/2 rho U^2 S),
C_F from the ITTC-1957 correlation line 0.075 / (log10 Re - 2)^2, residuary C_R = C_T - C_F the same at both scales
(Froude similarity), so C_T(1 m) expected = C_F(Re of 1 m) + C_R(Journee).

    python examples/n_boat/resistance.py --fn 0.2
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
from src.marine.coupling import FloatingBody  # noqa: E402
from src.marine.hull import Wigley  # noqa: E402
from src.marine.lbm_tools import WallPressure  # noqa: E402
from src.marine.rigid import RigidBody, rotvec  # noqa: E402
from src.marine.tank import TankSettings, WaveTank  # noqa: E402

RHO, G, NU = 1000.0, 9.81, 1.0e-6
JOURNEE_RSW = {0.2: 3.42, 0.3: 9.97, 0.4: 19.86}  # Wigley III, L = 3 m [N]


def wetted_area(hull):
    P, N, A = hull.surface(nx=400, nz=60, nzf=1, with_deck=False)
    z_wl = hull.d - hull.KG
    return float(A[P[:, 2] < z_wl - 1e-9].sum())


def cf_ittc(re):
    return 0.075 / (math.log10(re) - 2.0) ** 2


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fn", type=float, default=0.2)
    ap.add_argument("--dx", type=float, default=0.01)
    ap.add_argument("--L", type=float, default=1.0)
    ap.add_argument("--run", type=float, default=5.0, help="towed distance [m]")
    ap.add_argument("--no-wm", action="store_true")
    ap.add_argument("--c-lat", type=float, default=0.05)
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    hull = Wigley.model("III", L=a.L)
    hs = hull.hydrostatics()
    U = a.fn * math.sqrt(G * hull.L)
    T_run = a.run / U
    depth, width = 0.83 * a.L, 1.41 * a.L
    zone = 1.0 * hull.L
    x0 = zone + a.run + 0.7 * hull.L
    length = x0 + 0.6 * hull.L + zone
    ts = TankSettings(depth=depth, length=length, air=0.12, width=width, dx=a.dx, period=1.0, height=0.0, wavemaker=False,
                      zone=zone, zone_left=zone, zone_gamma=math.pi * 2 * math.pi * G / (2 * math.pi * U),
                      c_lat=a.c_lat, smagorinsky=0.17)
    m = RHO * hs["V"]
    Iyy = m * hull.kyy ** 2
    I = np.diag([m * (0.35 * hull.B) ** 2, Iyy, Iyy])
    A = np.diag([0, 0, 0.85 * m, 0, 0.77 * Iyy, 0])
    R0 = rotvec(np.array([0.0, 0.0, math.pi]))
    body = RigidBody(m, I, hull.boxes(a.dx), np.array([x0, 0.5 * width, depth - hull.d + hull.KG]), R0, dof=(0, 0, 1, 0, 1, 0), added_mass=A)
    ts.init_exclude = body.box_arrays()
    ts.extra_obstacles = body.box_arrays()
    # time step from the towing speed (Mach 0.05 of 1.5 U) unless the tank's default (wave celerity of a 1 s wave) is smaller
    tank = WaveTank(ts)
    tank.eng.wall_model = 0 if a.no_wm else 1
    P, N, Ar = hull.surface(nx=int(round(hull.L / (0.5 * a.dx))), nz=max(8, int(round(hull.d / (0.5 * a.dx)))), nzf=4)
    wpres = WallPressure(tank.eng, P, N, Ar, RHO, tank.units.pressure_scale)
    wpres.friction = True
    wpres.nu = NU
    wpres.vscale = tank.units.velocity_scale
    fb = FloatingBody(tank, body, wpres)
    fb.v_prescribed = np.array([-U, 0.0, 0.0])
    S = wetted_area(hull)
    rec = {k: [] for k in ("t", "Fx", "Ffx", "z", "pitch")}
    t0 = time.perf_counter()
    acc_t = 0.0
    print(json.dumps({"U": U, "S": S, "cells": int(tank.nx * tank.ny * tank.nz), "dt": tank.units.dt, "T_run": T_run, "wm": not a.no_wm}), flush=True)
    while tank.t < T_run:
        # accelerate over the first 1 s (a towing carriage does too)
        ramp = min(1.0, tank.t / 1.0)
        fb.v_prescribed = np.array([-U * ramp, 0.0, 0.0])
        fb.step()
        rec["t"].append(tank.t); rec["Fx"].append(fb.F[0]); rec["Ffx"].append(wpres.F_friction[0])
        rec["z"].append(body.x[2] - (depth - hull.d + hull.KG)); ex = body.R[:, 0]; rec["pitch"].append(math.degrees(math.atan2(-ex[2], -ex[0])))
        if len(rec["t"]) % 250 == 0:
            el = time.perf_counter() - t0
            print(f"t {tank.t:6.2f} s ({tank.t / el:.3f}x)  R {fb.F[0]:+.4f} N (friction {wpres.F_friction[0]:+.4f})  sinkage {1e3 * rec['z'][-1]:+.2f} mm  trim {rec['pitch'][-1]:+.3f} deg", flush=True)
    arr = {k: np.array(v) for k, v in rec.items()}
    w = arr["t"] > T_run - 2.0 * hull.L / U          # the last two ship lengths
    Rt = float(arr["Fx"][w].mean())                  # the hull moves in -x: the resistance is +x
    Rf = float(arr["Ffx"][w].mean())
    q = 0.5 * RHO * U ** 2 * S
    re = U * hull.L / NU
    # Journee's 3 m model: C_T, C_F (ITTC-57, nu 1.14e-6 m^2/s, fresh water 15 C as the ITTC standard), C_R
    U3 = a.fn * math.sqrt(G * 3.0)
    h3 = Wigley.model("III", L=3.0)
    S3 = wetted_area(h3)
    ct3 = JOURNEE_RSW.get(round(a.fn, 2), float("nan")) / (0.5 * RHO * U3 ** 2 * S3)
    cr = ct3 - cf_ittc(U3 * 3.0 / 1.14e-6)
    res = {"fn": a.fn, "U": U, "L": hull.L, "S": S, "Re": re, "dx": a.dx, "wall_model": not a.no_wm, "R_total": Rt, "R_friction": Rf,
           "R_pressure": Rt - Rf, "C_T": Rt / q, "C_F_lbm": Rf / q, "C_F_ittc57": cf_ittc(re), "C_R_journee": cr, "C_T_journee_3m": ct3,
           "C_T_expected_1m": cf_ittc(re) + cr, "C_T_err_rel": (Rt / q) / (cf_ittc(re) + cr) - 1, "sinkage_mm": float(1e3 * arr["z"][w].mean()),
           "trim_deg": float(arr["pitch"][w].mean()), "wall_s": time.perf_counter() - t0}
    out = Path(__file__).resolve().parent / "results" / "resistance"
    out.mkdir(parents=True, exist_ok=True)
    name = f"wigleyIII_Fn{a.fn:g}_dx{a.dx:g}_{'wm' if not a.no_wm else 'nowm'}" + (f"_{a.tag}" if a.tag else "")
    np.savez_compressed(out / f"{name}.npz", **arr)
    (out / f"{name}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
