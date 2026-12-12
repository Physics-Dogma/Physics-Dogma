#!/usr/bin/env python
"""Coefficients of the reduced model (src/marine/reduced.py) from the LBM runs, each with its source.

Inputs (all from the LBM, examples/n_boat/results/):
  captive/roll_decay_10.json   viscous roll damping B44, B44q (free roll decay of the hull)
  captive/tow_beta0.json       resistance coefficient C_T (towed, dx = 12.5 mm, the lattice of boat.py)
  captive/tow_beta10.json      Y'_v, N'_v (oblique towing, linear in v' through the origin)
  captive/yaw_*.json           Y'_r, N'_r (pure yaw)
  sail/log.npz                 rudder inflow of the self-propelled run: epsilon (1 - w_P), kappa (straight run), gamma_R, l_R (turn)

    python examples/n_boat/identify.py   -> examples/n_boat/results/rom/coefficients.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.marine.reduced import Coefficients  # noqa: E402

RES = Path(__file__).resolve().parent / "results"
RHO = 1000.0
A_R, F_ALPHA, D_P, H_R = 0.05 * 0.04, 6.13 * 1.25 / (1.25 + 2.25), 0.045, 0.05


def main():
    c = Coefficients()
    src, unid = {}, []
    # viscous roll damping (research.md, "Roll of the reduced model"): the LBM decays of the boat are not resolved in roll at the
    # affordable dx (12.5 mm: period 8 % short of the converged potential flow, small-amplitude damping below the radiation
    # damping alone; 6.25 mm: period within 1 %, damping still below the radiation damping at small amplitude), so the
    # viscous part (friction, eddy making, hull lift) comes from Ikeda's component method (ITTC 7.5-02-07-04.5), at the
    # potential-flow free-roll frequency; the radiation part is the panel code's (in the memory kernel). The LBM decays are
    # kept as validation (rom_validate.py roll).
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import ikeda_roll
    cj = json.loads((RES / "capytaine/roll_convergence_cosine.json").read_text())
    run = [r for r in cj["runs"] if r["lid"]][-1]
    om_r = run["free"]["omega_peak"]
    Iv = cj["I44"] + float(np.interp(om_r, run["omega"], np.array(run["A"])[:, 1, 1]))
    phi = math.radians(5.0)
    k0 = ikeda_roll.components(om_r, phi, 0.0, 0.0, Iv)
    k1 = ikeda_roll.components(om_r, phi, 0.6, 0.0, Iv)
    c.B44, c.B44q = 0.0, 0.0
    c.ikeda_omega = om_r
    c.B_F0 = k0["B_F"]
    c.B_L1 = k1["B_L"] / 0.6
    c.B_Eq = 3 * math.pi * k0["B_E0"] / (8 * om_r * phi)
    src["B_F0, B_L1, B_Eq (viscous roll)"] = (f"Ikeda's components (ikeda_roll.py) at the free-roll frequency {om_r:.2f} rad/s of the converged panel "
                                            f"model (Capytaine 100 x 20 cosine mesh with lid): friction {k0['B_F']:.2e} N m s, hull lift "
                                            f"{c.B_L1:.2e} N m s per m/s, eddy (equivalent quadratic) {c.B_Eq:.2e} N m s^2; zeta at 5 deg, zero speed: "
                                            f"F {k0['zeta_F']:.4f}, E {k0['zeta_E']:.4f}; at 0.6 m/s: F {k1['zeta_F']:.4f}, E {k1['zeta_E']:.4f}, L {k1['zeta_L']:.4f}")
    p = RES / "captive/tow_beta0.json"
    if p.exists():
        d = json.loads(p.read_text())
        c.C_T, c.S = d["C_T"], d["S"]
        src["C_T"] = f"LBM towed at {d['U']} m/s, dx {d['dx']} (captive.py tow --beta 0): C_T = {d['C_T']:.5f} (constant with speed assumed)"
    else:
        unid.append("C_T")
    p = RES / "captive/tow_beta10.json"
    if p.exists() and "Y'_v, N'_v" not in src:
        d = json.loads(p.read_text())
        d0 = json.loads((RES / "captive/tow_beta0.json").read_text()) if (RES / "captive/tow_beta0.json").exists() else {"Y_prime": 0.0, "N_prime": 0.0}
        c.Yv = (d["Y_prime"] - d0["Y_prime"]) / d["v_prime"]     # the offset of the beta = 0 run (lattice asymmetry) removed
        c.Nv = (d["N_prime"] - d0["N_prime"]) / d["v_prime"]
        src["Y'_v, N'_v"] = f"LBM oblique towing beta = {d['beta_deg']} deg (linear through the origin): Y' = {d['Y_prime']:.4f}, N' = {d['N_prime']:.4f} at v' = {d['v_prime']:.4f}"
    else:
        unid.append("Y'_v, N'_v")
    # oblique towing at +-5 and +-10 deg (bare hull): the antisymmetric part removes the lattice's offset at 0 deg; Y' = Y'_v v' +
    # Y'_vvv v'^3, N' = N'_v v' + N'_vvv v'^3 (MMG standard form) by least squares
    obl = {b: RES / f"captive/tow_beta{b}.json" for b in (5, -5, 10, -10)}
    if all(q.exists() for q in obl.values()):
        D = {b: json.loads(q.read_text()) for b, q in obl.items()}
        vp_, Ya, Na = [], [], []
        for b in (5, 10):
            vp_.append(D[b]["v_prime"]); Ya.append(0.5 * (D[b]["Y_prime"] - D[-b]["Y_prime"])); Na.append(0.5 * (D[b]["N_prime"] - D[-b]["N_prime"]))
        vp_, Ya, Na = np.array(vp_), np.array(Ya), np.array(Na)
        M_ = np.stack([vp_, vp_ ** 3], 1)
        (c.Yv, c.Yvvv), (c.Nv, c.Nvvv) = np.linalg.solve(M_, Ya), np.linalg.solve(M_, Na)
        src["Y'_v, N'_v"] = (f"LBM oblique towing at +-5 and +-10 deg (antisymmetric part, the 0 deg offset of the lattice removed): Y' {np.round(Ya, 4).tolist()}, "
                             f"N' {np.round(Na, 4).tolist()} at v' {np.round(vp_, 4).tolist()}; Y'_v {c.Yv:.3f}, Y'_vvv {c.Yvvv:.3f}, N'_v {c.Nv:.3f}, N'_vvv {c.Nvvv:.3f}")
    ys = sorted(q for q in (RES / "captive").glob("yaw_*.json") if "_T" not in q.name)   # bare hull (no propeller, no rudder)
    if len(ys) >= 2:
        # two amplitudes of pure yaw: the equivalent linear N'_r(r_a) = N'_r + 3/4 N'_rrr r_a^2 (first harmonic of a cubic)
        Ds = [json.loads(q.read_text()) for q in ys]
        ra = np.array([d_["r_prime_amp"] for d_ in Ds])
        Ne = np.array([d_["N_prime_r"] for d_ in Ds])
        Ye = np.array([d_["Y_prime_r"] for d_ in Ds])
        M_ = np.stack([np.ones(len(ra)), 0.75 * ra ** 2], 1)
        (c.Nr, c.Nrrr), *_ = np.linalg.lstsq(M_, Ne, rcond=None)
        c.Yr = float(Ye[np.argmin(ra)])
        src["Y'_r, N'_r, N'_rrr"] = (f"LBM pure yaw at r' amplitudes {np.round(ra, 3).tolist()}: equivalent N'_r {np.round(Ne, 4).tolist()} -> N'_r {c.Nr:.4f}, "
                                     f"N'_rrr {c.Nrrr:.4f}; Y'_r {c.Yr:.4f} (smallest amplitude)")
    elif ys:
        d = json.loads(ys[-1].read_text())
        c.Yr, c.Nr = d["Y_prime_r"], d["N_prime_r"]
        src["Y'_r, N'_r"] = f"LBM pure yaw (captive.py yaw), omega {d['omega']}, r' amplitude {d['r_prime_amp']:.3f}"
    else:
        unid.append("Y'_r, N'_r")
    p = RES / "sail/log.npz"
    if p.exists():
        L = np.load(p)
        t, u, T, dl, UR, FN = (L[k] for k in ("t", "u", "thrust", "delta", "U_R", "F_N"))
        hd = np.unwrap(np.radians(L["heading"]))
        x, y = L["x"], L["y"]
        dt = np.gradient(t)
        vx, vy = np.gradient(x) / dt, np.gradient(y) / dt
        v = -np.sin(hd) * vx + np.cos(hd) * vy
        r = np.gradient(hd) / dt
        k = max(1, int(round(0.9 / np.median(dt))))       # one wave period: low-pass (manoeuvring part)
        sm = lambda a: np.convolve(a, np.ones(k) / k, mode="same")  # noqa: E731
        u_s, T_s, UR_s, v_s, r_s, dl_s, FN_s = (sm(a) for a in (u, T, UR, v, r, np.radians(dl), FN))
        straight = (t > 2.5) & (np.abs(np.degrees(dl_s)) < 8.0) & (u_s > 0.3)
        # u_R = eps_wP u sqrt(eta (1 + kappa (sqrt(1 + C_Th) - 1))^2 + 1 - eta): grid search (eps_wP, kappa)
        eta = D_P / H_R
        best = None
        for e in np.linspace(0.3, 1.5, 61):
            for kp in np.linspace(0.0, 1.5, 61):
                uP = e * u_s[straight]
                CTh = 8 * T_s[straight] / (RHO * math.pi * D_P ** 2 * np.maximum(uP, 0.05) ** 2)
                uR = uP * np.sqrt(eta * (1 + kp * (np.sqrt(1 + CTh) - 1)) ** 2 + 1 - eta)
                err = float(np.mean((uR - UR_s[straight]) ** 2))
                if best is None or err < best[0]:
                    best = (err, e, kp)
        c.eps_wP, c.kappa = best[1], best[2]
        src["eps (1 - w_P), kappa"] = f"LBM self-propelled run (sail/log.npz), straight segments, rms error {math.sqrt(best[0]):.3f} m/s"
        # inflow angle: beta_R = delta - alpha_R, alpha_R from F_N; tan(beta_R) u_R = -gamma_R (v + l_R L r)
        sa = np.clip(FN_s / np.maximum(0.5 * RHO * A_R * UR_s ** 2 * F_ALPHA, 1e-9), -1, 1)
        alpha = np.arcsin(sa)
        betaR = dl_s - alpha
        sel = (t > 2.5) & (u_s > 0.3)
        Mx = np.stack([-v_s[sel], -r_s[sel]], 1)          # (gamma_R, gamma_R l_R L)
        rhs = np.tan(betaR[sel]) * UR_s[sel]
        sol, *_ = np.linalg.lstsq(Mx, rhs, rcond=None)
        if 0.1 < sol[0] < 1.2:
            c.gamma_R = float(sol[0])
            c.l_R = float(sol[1] / sol[0] / 1.0)
            src["gamma_R, l_R"] = f"LBM self-propelled run, least squares of the rudder inflow angle over t > 2.5 s (v and r low-passed): gamma_R {sol[0]:.3f}, gamma_R l_R L {sol[1]:.3f}"
        else:
            c.gamma_R, c.l_R = 1.0, -0.575
            unid.append(f"gamma_R, l_R: the least-squares fit gave gamma_R = {sol[0]:.2f} (outside the physical range; the run's turn is too "
                        "short and its lateral motion too small); used: no flow straightening, gamma_R = 1, l_R = x_R / L = -0.575 (the "
                        "rudder's geometric position)")
    else:
        unid.append("rudder inflow coefficients")
    # thrust deduction: towed at 0.6 m/s with the actuator disk at fixed thrusts (captive.py tow --prop T --rudder 0): the hull's
    # resistance grows by t_P T (MMG: X_P = (1 - t_P) T); least squares through the origin over the thrusts
    t0 = RES / "captive/tow_beta0_T0_d0.json"
    tps = [RES / f"captive/tow_beta0_T{T:g}_d0.json" for T in (0.15, 0.3)]
    if t0.exists() and all(q.exists() for q in tps):
        d0 = json.loads(t0.read_text())
        Ts, dX = [], []
        for q in tps:
            d = json.loads(q.read_text())
            Ts.append(d["thrust"]); dX.append(-(d["X"] - d0["X"]))
        Ts, dX = np.array(Ts), np.array(dX)
        c.t_P = float(Ts @ dX / (Ts @ Ts))
        src["t_P"] = (f"LBM towed at 0.6 m/s with the actuator disk at T = {Ts.tolist()} N: hull resistance up by {np.round(dX, 4).tolist()} N "
                      f"(least squares through the origin); nominal wake at the disk 1 - w = {d0['u_disk'] / d0['U']:.3f}")
    else:
        unid.append("t_P (thrust deduction: captive.py tow --prop runs missing; 0 used)")
    # hull-rudder interaction: towed straight with the propeller (T = 0.15 N) and the rudder at delta (captive.py tow --rudder):
    # MMG Y_R = -(1 + a_H) F_N cos(delta), N_R = -(x_R + a_H x_H) F_N cos(delta); the hull's share is the fluid force on the hull
    # minus that at delta = 0
    base = RES / "captive/tow_beta0_T0.15_d0.json"
    rr = [RES / f"captive/tow_beta0_T0.15_d{dd}.json" for dd in (10, 20, 30)]
    rr = [q for q in rr if q.exists()]
    if base.exists() and rr:
        b0 = json.loads(base.read_text())
        FNc, dY, dN = [], [], []
        for q in rr:
            d = json.loads(q.read_text())
            FNc.append(d["F_N"] * math.cos(math.radians(d["delta_deg"])))
            dY.append(d["Y"] - b0["Y"]); dN.append(d["N"] - b0["N"])
        FNc, dY, dN = np.array(FNc), np.array(dY), np.array(dN)
        c.a_H = float(-(FNc @ dY) / (FNc @ FNc))
        c.x_H = float(-(FNc @ dN) / (FNc @ FNc) / c.a_H) if abs(c.a_H) > 1e-6 else 0.0
        src["a_H, x_H"] = (f"LBM towed at 0.6 m/s, T = 0.15 N, rudder at {[json.loads(q.read_text())['delta_deg'] for q in rr]} deg: hull side force "
                           f"{np.round(dY, 4).tolist()} N and yaw moment {np.round(dN, 4).tolist()} N m against F_N cos(delta) "
                           f"{np.round(FNc, 4).tolist()} N (least squares): a_H = {c.a_H:.3f}, x_H = {c.x_H:.3f} m")
    else:
        unid.append("a_H, x_H (captive.py tow --rudder runs missing; 0 used)")
    # flow straightening: oblique towing at 10 deg with propeller and rudder at 0: tan(beta_R) u_R = -gamma_R v  (the rudder's
    # inflow angle measured from the lattice velocity one chord ahead); l_R from pure yaw: tan(beta_R) u_R / U = -gamma_R l_R r'
    ob = RES / "captive/tow_beta10_T0.15_d0.json"
    yw = RES / "captive/yaw_om1.5_ya0.05_T0.15_d0.json"
    if ob.exists() and base.exists():
        unid[:] = [u_ for u_ in unid if not u_.startswith("gamma_R, l_R")]
        d = json.loads(ob.read_text())
        b0 = json.loads(base.read_text())
        lhs = math.tan(math.radians(d["beta_R_deg"])) * d["U_R"] - math.tan(math.radians(b0["beta_R_deg"])) * b0["U_R"]
        c.gamma_R = float(-lhs / d["v"])
        src["gamma_R"] = (f"LBM oblique towing beta = 10 deg with the propeller (0.15 N) and the rudder at 0: rudder inflow angle "
                          f"{d['beta_R_deg']:.2f} deg at U_R {d['U_R']:.3f} m/s (straight run {b0['beta_R_deg']:.2f} deg removed), v = {d['v']:.3f} m/s")
        if yw.exists():
            dy = json.loads(yw.read_text())
            c.l_R = float(-dy["dtanbetaR_uR_over_U_d_rprime"] / c.gamma_R)
            src["l_R"] = f"LBM pure yaw with the propeller and the rudder at 0: d(tan beta_R u_R / U)/d r' = {dy['dtanbetaR_uR_over_U_d_rprime']:.3f}"
        else:
            unid.append("l_R (captive.py yaw --prop run missing; geometric -0.575 used)")
    unid += ["X'_vv, X'_vr, X'_rr, Y'_vvr, Y'_vrr, Y'_rrr, N'_vvr, N'_vrr (nonlinear hull terms needing combined drift and yaw runs; 0 used)",
             "mean wave drift forces in sway and yaw (oblique and beam seas; not in the model)"]
    c.sources, c.unidentified = src, unid
    out = RES / "rom"
    out.mkdir(parents=True, exist_ok=True)
    (out / "coefficients.json").write_text(c.to_json())
    print(c.to_json())


if __name__ == "__main__":
    main()
