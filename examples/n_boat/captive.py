#!/usr/bin/env python
"""LBM runs that identify coefficients of the reduced model (src/marine/reduced.py) for the boat of boat.py (Wigley III form,
L = 1 m, KG = 0.5 d), on the lattice of boat.py (dx = 12.5 mm, depth 0.5 m):

  roll   free roll decay in calm water (other DoF held), from ``--roll0`` deg: viscous roll damping B44, B44q
  tow    towed at speed U with a drift angle ``--beta`` (oblique towing; free sinkage and trim): X, Y, N -> C_T, Y'_v, N'_v
  yaw    pure yaw (planar motion mechanism): the path y = y_a sin(omega t) with the heading along it (no drift), sinkage and
         trim free: Y, N against r and r_dot -> Y'_r, N'_r (and the yaw added mass)

    python examples/n_boat/captive.py roll --roll0 10
    python examples/n_boat/captive.py tow --beta 0
    python examples/n_boat/captive.py tow --beta 10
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
from src.marine.lbm_tools import CellOps, WallPressure  # noqa: E402
from src.marine.propulsion import ActuatorDisk, Rudder  # noqa: E402
from src.marine.rigid import RigidBody, rotvec  # noqa: E402
from src.marine.tank import TankSettings, WaveTank  # noqa: E402

RHO, G = 1000.0, 9.81
OUT = Path(__file__).resolve().parent / "results" / "captive"


def make(a, length, width, x0, y0, yaw, dof, roll0=0.0, zone=0.8, zone_left=0.8, zone_side=0.4, gamma=20.0):
    hull = Wigley.model("III", L=1.0)
    hull.KG = 0.5 * hull.d
    hs = hull.hydrostatics()
    ts = TankSettings(depth=a.depth, length=length, air=0.12, width=width, dx=a.dx, period=1.0, height=0.0, wavemaker=False,
                      zone=zone, zone_left=zone_left, zone_side=zone_side, zone_gamma=gamma, c_lat=0.05, smagorinsky=0.17)
    m = RHO * hs["V"]
    I = np.diag([m * (0.40 * hull.B) ** 2, m * hull.kyy ** 2, m * hull.kyy ** 2])
    A = np.diag([0.05 * m, 2.0 * m, 0.85 * m, 0.2 * I[0, 0], 0.77 * I[1, 1], 2.8 * I[2, 2]])
    R0 = rotvec(np.array([0.0, 0.0, yaw])) @ rotvec(np.array([roll0, 0.0, 0.0]))
    body = RigidBody(m, I, hull.boxes(a.dx), np.array([x0, y0, a.depth - hull.d + hull.KG]), R0, dof=dof, added_mass=A)
    ts.init_exclude = body.box_arrays()
    ts.extra_obstacles = body.box_arrays()
    tank = WaveTank(ts)
    tank.eng.wall_model = 1
    P, N, Ar = hull.surface(nx=int(round(hull.L / (0.5 * a.dx))), nz=max(8, int(round(hull.d / (0.5 * a.dx)))), nzf=4)
    wpres = WallPressure(tank.eng, P, N, Ar, RHO, tank.units.pressure_scale)
    wpres.friction = True
    wpres.vscale = tank.units.velocity_scale
    fb = FloatingBody(tank, body, wpres)
    fb.appendages = None
    if getattr(a, "prop", None) is not None or getattr(a, "rudder", None) is not None:
        # the self-propelled boat's actuator disk and rudder (boat.py), at a fixed thrust and rudder angle (captive tests)
        z_wl = hull.d - hull.KG
        ops = CellOps(tank.eng)
        prop = ActuatorDisk(centre_b=np.array([-0.5 * hull.L - 0.03, 0.0, z_wl - 0.6 * hull.d]), diameter=0.045)
        prop.thrust = float(a.prop or 0.0)
        rud = Rudder(centre_b=np.array([-0.5 * hull.L - 0.075, 0.0, z_wl - 0.5 * hull.d]), span=0.05, chord=0.04)
        rud.delta = rud.command = math.radians(a.rudder or 0.0)
        fb.appendages = (ops, prop, rud)
        fb.extra = [lambda f: prop.apply(ops, body, tank.dt_ctrl, tank.units)[:2], lambda f: rud.apply(ops, body, tank.dt_ctrl, tank.units)[:2]]
    return hull, hs, tank, body, fb, m, I


def disk_inflow(fb, body, tank):
    """Axial water velocity relative to the hull over the actuator disk area (body x, from ahead) [m/s]: 13 points on the
    disk; with no thrust it is the nominal wake velocity u (1 - w_n)."""
    ops, prop, rud = fb.appendages
    R = body.R
    Rt = 0.5 * prop.diameter
    pts = [np.zeros(3)] + [np.array([0.0, r * math.cos(t), r * math.sin(t)]) for r in (0.5 * Rt, 0.85 * Rt) for t in np.linspace(0, 2 * math.pi, 7)[:-1]]
    P = np.array([body.x + R @ (prop.centre_b + q) for q in pts])
    uv = ops.velocity(ops.cell_index(P))
    live = uv[:, 3] > 0
    u = (uv[live, :3] * tank.units.velocity_scale) if live.any() else np.zeros((1, 3))
    rel = u - body.v
    return float(np.mean(-(rel @ R[:, 0])))


def roll(a):
    # layers of about one radiated wavelength (T ~ 0.6 s: 0.56 m) at 0.6 m or more from the hull
    dof = {"hinged": (0, 0, 0, 1, 0, 0), "free": (1, 1, 1, 1, 1, 1)}[a.roll_mode]
    hull, hs, tank, body, fb, m, I = make(a, 3.4, 2.6, 1.7, 1.3, 0.0, dof, roll0=math.radians(a.roll0),
                                          zone=0.6, zone_left=0.6, zone_side=0.6, gamma=33.0)
    fb.implicit = a.implicit
    x_start = body.x.copy()
    its = []
    t0 = time.perf_counter()
    rec = []
    # (the runs of the first session, dx 12.5 mm hinged explicit, keep their names roll_decay_<roll0>)
    stem = f"roll_decay_{a.roll0:g}" if (a.dx == 0.0125 and a.roll_mode == "hinged" and not a.implicit and not a.tag) else \
        f"roll_decay_{a.roll_mode}_dx{a.dx:g}_r{a.roll0:g}" + ("_implicit" if a.implicit else "") + (f"_{a.tag}" if a.tag else "")
    npy = OUT / f"{stem}.npy"
    if a.reanalyze and npy.exists():
        r = np.load(npy)
    else:
        while tank.t < a.duration:
            fb.step()
            R = body.R
            rec.append((tank.t, math.atan2(R[2, 1], R[2, 2]), body.w[0], fb.T[0], *(body.x - x_start), math.atan2(R[1, 0], R[0, 0])))
            its.append(fb.iters)
            if len(rec) % 250 == 0:
                print(f"t {tank.t:.2f} roll {math.degrees(rec[-1][1]):+.3f} deg  iterations {np.mean(its[-250:]):.2f}  wall {time.perf_counter() - t0:.0f} s", flush=True)
        r = np.array(rec)
    t, phi = r[:, 0], r[:, 1]
    # peaks of |phi| between zero crossings, then Froude's decay fit: d(phi_a)/dn per half cycle = a1 phi_m + a2 phi_m^2
    zc = np.where(np.sign(phi[:-1]) != np.sign(phi[1:]))[0]
    pk = [(t[0], abs(phi[0]))]
    for i0, i1 in zip(zc[:-1], zc[1:]):
        j = i0 + int(np.argmax(np.abs(phi[i0:i1 + 1])))
        pk.append((t[j], abs(phi[j])))
    pk = np.array(pk)
    per = 2 * np.diff(pk[:, 0]).mean() if len(pk) > 2 else float("nan")
    om = 2 * math.pi / per
    # equivalent linear damping per half cycle: phi_{n+1} = phi_n exp(-zeta om T/2) -> zeta_n; fit zeta = z1 + z2 phi_m
    zs, pm = [], []
    for i in range(1, len(pk) - 1):  # (the first half cycle after the release is a start-up transient: left out)
        if pk[i + 1, 1] < 0.1 * pk[0, 1]:
            break
        d = math.log(pk[i, 1] / pk[i + 1, 1])
        zs.append(d / math.pi)
        pm.append(0.5 * (pk[i, 1] + pk[i + 1, 1]))
    zs, pm = np.array(zs), np.array(pm)
    if len(zs) >= 3:
        z2, z1 = np.polyfit(pm, zs, 1)
    else:
        z1, z2 = (float(zs.mean()) if len(zs) else float("nan")), 0.0
    C44 = RHO * G * hs["V"] * hs["GM_T"]
    Ivirt = C44 / om ** 2
    # equivalent linear damping B_eq = 2 zeta om Ivirt; quadratic: B_eq = B1 + (8/(3 pi)) B2 om phi_a  (Ikeda / Himeno)
    B1 = 2 * z1 * om * Ivirt
    B2 = 2 * z2 * om * Ivirt * 3 * math.pi / (8 * om)
    res = {"roll0_deg": a.roll0, "dx": a.dx, "period": per, "omega": om, "C44": C44, "I_virtual": Ivirt, "I_dry": I[0, 0],
           "zeta_per_halfcycle": zs.tolist(), "phi_mean": pm.tolist(), "zeta_lin": z1, "zeta_quad_slope": z2, "B44": B1, "B44q": B2,
           "cells": int(tank.nx * tank.ny * tank.nz), "wall_s": time.perf_counter() - t0, "coupling": "implicit" if a.implicit else "explicit"}
    OUT.mkdir(parents=True, exist_ok=True)
    res["roll_mode"] = a.roll_mode
    np.save(OUT / f"{stem}.npy", r)
    (OUT / f"{stem}.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


def tow(a):
    U = a.U
    beta = math.radians(a.beta)
    run = U * a.duration
    zone = 0.8
    length = zone + run + 1.6
    width = 2.0
    x0 = zone + run + 0.8
    # the hull moves in -x; heading pi + beta (bow towards -x, turned by beta): drift angle beta (positive: the flow comes from port)
    hull, hs, tank, body, fb, m, I = make(a, length, width, x0, 0.5 * width, math.pi + beta, (0, 0, 1, 0, 1, 0), zone=zone,
                                          zone_left=zone, zone_side=0.3, gamma=math.pi * G / U)
    t0 = time.perf_counter()
    rec = []
    while tank.t < a.duration:
        ramp = min(1.0, tank.t / 1.0)
        fb.v_prescribed = np.array([-U * ramp, 0.0, 0.0])
        fb.step()
        Fb = body.R.T @ fb.F          # body frame (x forward, y port): fluid force on the hull (pressure + friction)
        Tb = body.R.T @ fb.T
        extra = ()
        if fb.appendages is not None:
            ops, prop, rud = fb.appendages
            Fr = body.R.T @ fb.F_extra
            extra = (rud.F_N, rud.U_R, rud.alpha_R, rud.delta - rud.alpha_R, disk_inflow(fb, body, tank), Fr[0], Fr[1], (body.R.T @ fb.T_extra)[2])
        rec.append((tank.t, Fb[0], Fb[1], Tb[2], fb.wpres.F_friction @ body.R[:, 0]) + extra)
        if len(rec) % 250 == 0:
            print(f"t {tank.t:.2f}  X {Fb[0]:+.3f}  Y {Fb[1]:+.3f}  N {Tb[2]:+.4f}", flush=True)
    r = np.array(rec)
    w = r[:, 0] > a.duration - 2.0 / U
    X, Y, N = (float(r[w, i].mean()) for i in (1, 2, 3))
    Xf = float(r[w, 4].mean())
    # body velocity in the body frame: the hull moves with -U along world x; heading pi + beta -> u = U cos(beta), v = U sin(beta) (port)
    u_b, v_b = U * math.cos(beta), -U * math.sin(beta)
    qd = 0.5 * RHO * hull.L * hull.d * U ** 2
    from resistance import wetted_area  # noqa: E402
    S = wetted_area(hull)
    app = {}
    if fb.appendages is not None:
        FN, UR, aR, bR, uP, Xe, Ye, Ne = (float(r[w, i].mean()) for i in range(5, 13))
        app = {"thrust": a.prop, "delta_deg": a.rudder, "F_N": FN, "U_R": UR, "alpha_R_deg": math.degrees(aR), "beta_R_deg": math.degrees(bR),
               "u_disk": uP, "X_appendages": Xe, "Y_appendages": Ye, "N_appendages": Ne}
    res = {"beta_deg": a.beta, "U": U, "dx": a.dx, "X": X, "Y": Y, "N": N, "X_friction": Xf, "u": u_b, "v": v_b, "v_prime": v_b / U, **app,
           "C_T": -X / (0.5 * RHO * S * U ** 2), "S": S, "Y_prime": Y / qd, "N_prime": N / (qd * hull.L),
           "cells": int(tank.nx * tank.ny * tank.nz), "wall_s": time.perf_counter() - t0}
    OUT.mkdir(parents=True, exist_ok=True)
    stem = f"tow_beta{a.beta:g}" + (f"_T{a.prop:g}_d{a.rudder:g}" if fb.appendages is not None else "")
    np.save(OUT / f"{stem}.npy", r)
    (OUT / f"{stem}.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


def yaw(a):
    U, om, ya = a.U, a.omega, a.ya
    T_run = a.duration
    run = U * T_run
    zone = 0.8
    length = zone + run + 1.6
    width = 2.0
    x0 = zone + run + 0.8
    hull, hs, tank, body, fb, m, I = make(a, length, width, x0, 0.5 * width, math.pi, (0, 0, 1, 0, 1, 0), zone=zone,
                                          zone_left=zone, zone_side=0.3, gamma=math.pi * G / U)
    t0 = time.perf_counter()
    rec = []
    t_ramp = 1.0
    while tank.t < T_run:
        t = tank.t
        ramp = min(1.0, t / t_ramp)
        # sway velocity and heading of the path y(t) = y_a sin(omega (t - t_ramp)) after the ramp (no drift: heading along the path)
        ts = max(0.0, t - t_ramp)
        ydot = ya * om * math.cos(om * ts) if t > t_ramp else 0.0
        yddot = -ya * om * om * math.sin(om * ts) if t > t_ramp else 0.0
        vx = -U * ramp
        psi_dot = (vx * yddot) / (vx * vx + ydot * ydot) if t > t_ramp else 0.0  # d/dt atan2(ydot, vx)
        fb.v_prescribed = np.array([vx, ydot, 0.0])
        fb.w_prescribed = np.array([0.0, 0.0, psi_dot])
        fb.step()
        Fb = body.R.T @ fb.F
        Tb = body.R.T @ fb.T
        extra = ()
        if fb.appendages is not None:
            ops, prop, rud = fb.appendages
            extra = (rud.F_N, rud.U_R, rud.alpha_R, rud.delta - rud.alpha_R)
        rec.append((tank.t, Fb[0], Fb[1], Tb[2], body.w[2], body.v @ body.R[:, 1]) + extra)
    r = np.array(rec)
    t = r[:, 0]
    w = t > T_run - 2 * math.pi / om                    # the last full period
    rr = r[w, 4]
    rd = np.gradient(r[:, 4], t)[w]
    M = np.stack([rr, rd, np.ones(w.sum())], 1)
    cY, *_ = np.linalg.lstsq(M, r[w, 2], rcond=None)
    cN, *_ = np.linalg.lstsq(M, r[w, 3], rcond=None)
    qd = 0.5 * RHO * hull.L * hull.d * U ** 2
    app = {}
    if fb.appendages is not None:
        # rudder inflow angle against the yaw rate: beta_R = -gamma_R l'_R r' (pure yaw, no drift) -> gamma_R l_R
        bR = r[w, 9]
        cb, *_ = np.linalg.lstsq(np.stack([rr * hull.L / U, np.ones(w.sum())], 1), np.tan(bR) * r[w, 7] / U, rcond=None)
        app = {"thrust": a.prop, "delta_deg": a.rudder, "dtanbetaR_uR_over_U_d_rprime": float(cb[0]), "F_N_mean": float(r[w, 6].mean())}
    res = {"U": U, "omega": om, "y_a": ya, "r_amp": float(np.abs(rr).max()), **app, "r_prime_amp": float(np.abs(rr).max() * hull.L / U),
           "v_drift_max": float(np.abs(r[w, 5]).max()), "Y_r": cY[0], "Y_rdot": cY[1], "N_r": cN[0], "N_rdot": cN[1],
           "Y_prime_r": cY[0] * U / (qd * hull.L), "N_prime_r": cN[0] * U / (qd * hull.L ** 2), "cells": int(tank.nx * tank.ny * tank.nz),
           "wall_s": time.perf_counter() - t0}
    OUT.mkdir(parents=True, exist_ok=True)
    stem = f"yaw_om{om:g}_ya{ya:g}" + (f"_T{a.prop:g}_d{a.rudder:g}" if fb.appendages is not None else "")
    np.save(OUT / f"{stem}.npy", r)
    (OUT / f"{stem}.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=["roll", "tow", "yaw"])
    ap.add_argument("--omega", type=float, default=1.5)
    ap.add_argument("--ya", type=float, default=0.05)
    ap.add_argument("--dx", type=float, default=0.0125)
    ap.add_argument("--depth", type=float, default=0.5)
    ap.add_argument("--roll0", type=float, default=10.0)
    ap.add_argument("--duration", type=float, default=4.0)
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--U", type=float, default=0.6)
    ap.add_argument("--implicit", action="store_true")
    ap.add_argument("--roll-mode", choices=["hinged", "free"], default="hinged", help="roll: about the CoG only, or all 6 DoF free")
    ap.add_argument("--tag", default="")
    ap.add_argument("--prop", type=float, default=None, help="tow, yaw: actuator-disk thrust [N] (with the rudder)")
    ap.add_argument("--rudder", type=float, default=None, help="tow, yaw: rudder angle [deg] (with the propeller)")
    ap.add_argument("--reanalyze", action="store_true", help="roll: analyse the saved record again (no lattice run)")
    a = ap.parse_args()
    {"roll": roll, "tow": tow, "yaw": yaw}[a.case](a)
