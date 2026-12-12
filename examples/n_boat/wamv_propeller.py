#!/usr/bin/env python
"""Propeller and motor of the WAM-V thrusters (src/marine/propeller.py), and the surge resistance re-derived with them.

1. BEMT check: the method against the Wageningen B-series regression (nine members) -> results/wamv/bemt_bseries_check.json.
2. Blade geometry from the VRX propeller mesh (propeller.dae: three blades, D 0.464 m) by cylindrical cuts.
3. Four-quadrant open-water table by BEMT (361 advance angles), smoothed by a 20-harmonic Fourier series.
4. Motor: the trial boat's thrusters are 12 V electric trolling motors ("two 120 N electric thrusters, each powered by a 12 V
   lead acid battery", Sarda et al. 2016): a permanent-magnet DC motor with a PWM speed control. With the propeller's bollard
   coefficients K_T0, K_Q0, the steady bollard balance V = k_e omega + R Q / k_e, Q = K_Q0 rho n^2 D^5, T = K_T0 rho n^2 D^4
   reads V = a sqrt(T) + b T with a = 2 pi k_e / sqrt(K_T0 rho D^4), b = R K_Q0 D / (K_T0 k_e). Table 2 of Sarda et al.
   (bollard thrust against the command) is fitted with V = 12 V x command over the forward commands 40 to 100 % (the
   curvature of T(command) identifies the split between back-EMF and resistance, i.e. how much the motor speeds up when the
   propeller unloads); k_e, R follow. The drive's command -> armature voltage map is then the exact inversion of every row of
   Table 2 (so J = 0 reproduces the table), the reverse rows with the reverse-shaft coefficients.
   Rotor inertia: the VRX propeller link (engine.xacro: 0.0144 kg m^2, the polar moment of the propeller) plus a
   trolling-motor armature estimate.
5. Surge resistance: Sarda et al. fitted D(u) = 51.3 u + 72.4 u|u| to the steady speeds of their acceleration tests taking the
   thrust as the bollard thrust ("this assumes that there is no speed dependence on the thrust"), over 0.7 to 1.5 m/s. At a
   speed u of that range their fit says that the command c(u) with bollard thrust T_b(c) = D(u) held the boat at u. The thrust
   the propellers really gave there is T(c(u), V_A = (1 - w) u) from the model above; the hull resistance is
   R(u) = 2 (1 - t) T(c(u), u), refitted in the same form. w = t = 0 (research.md P3: the propeller disc lies 0.45 m behind and
   below the end of the demihull, outside its boundary layer except the upper blade tips; no data to set them otherwise).

    python examples/n_boat/wamv_propeller.py      # -> results/wamv/propulsion.json, propeller.png, bemt_bseries_check.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from src.marine import propeller as PP  # noqa: E402
from src.marine.wamv import ASSETS, SARDA_TABLE2, sarda_drag  # noqa: E402

OUT = HERE / "results" / "wamv"
RHO = 1025.0                     # sea water (Sarda's trials: sea; the bollard test at the same site)
V_BATT = 12.0
J_ROT = 0.0144 + 0.002           # VRX propeller link (engine.xacro: izz 0.0144 kg m^2) + armature of a 12 V trolling motor
                                 # (estimate: a 0.1 m steel rotor of 2 kg, 1/2 m r^2 = 0.0025; within a factor 2)
W_WAKE, T_DED = 0.0, 0.0
BS_MEMBERS = [(3, 0.5, 0.6), (3, 0.5, 1.0), (3, 0.65, 0.8), (3, 0.65, 1.2), (4, 0.55, 0.8), (4, 0.7, 1.0), (4, 0.55, 1.2),
              (4, 0.85, 1.4), (3, 0.35, 1.0)]


def bseries_check():
    rows = []
    for Z, EAR, PD in BS_MEMBERS:
        b = PP.bseries_blade(Z, EAR, PD, D=0.25)
        bem = PP.BEMT(b)
        n, up = 20.0, None
        J = np.linspace(0.0, 1.1 * PD, 8)
        r = {"member": f"B{Z}-{int(round(100 * EAR))} P/D {PD}", "J": J.tolist(), "KT_bemt": [], "KQ_bemt": []}
        kt0, kq0 = PP.bseries_kt_kq(0.0, PD, EAR, Z)
        for j in J:
            T, Q, up = bem.solve(j * n * b.D, 2 * math.pi * n, up)
            r["KT_bemt"].append(T / (1000 * n * n * b.D ** 4))
            r["KQ_bemt"].append(Q / (1000 * n * n * b.D ** 5))
        kt, kq = PP.bseries_kt_kq(J, PD, EAR, Z)
        r["KT_bseries"], r["KQ_bseries"] = kt.tolist(), kq.tolist()
        valid = kt > 0.02
        r["rms_err_KT_over_KT0"] = float(np.sqrt(np.mean(((np.array(r["KT_bemt"]) - kt) / kt0)[valid] ** 2)))
        r["rms_err_KQ_over_KQ0"] = float(np.sqrt(np.mean(((np.array(r["KQ_bemt"]) - kq) / kq0)[valid] ** 2)))
        rows.append(r)
        print(f"  {r['member']:18s} KT0 {r['KT_bemt'][0]:.3f} (B {kt0:.3f})  rms KT {100 * r['rms_err_KT_over_KT0']:.1f} %, KQ "
              f"{100 * r['rms_err_KQ_over_KQ0']:.1f} % of the bollard value", flush=True)
    s = PP.BEMTSettings()
    return {"members": rows, "settings": {"camber_factor": s.camber_factor, "slope_factor": s.slope_factor, "stall_deg": s.stall_deg},
            "rms_KT": float(np.sqrt(np.mean([r["rms_err_KT_over_KT0"] ** 2 for r in rows]))),
            "rms_KQ": float(np.sqrt(np.mean([r["rms_err_KQ_over_KQ0"] ** 2 for r in rows]))),
            "reference": "Oosterveld & van Oossanen (1975), Wageningen B-series regression, Rn 2e6"}


def vrx_blade():
    import trimesh

    m = trimesh.load(str(ASSETS / "propeller" / "mesh" / "propeller.dae"), force="scene").to_geometry()
    if m.bounds[1][0] > 50:
        m.apply_scale(0.01)
    m.merge_vertices()
    V, F = np.asarray(m.vertices), np.asarray(m.faces)
    c0, ax = PP.principal_axis(V, F)
    R = float(np.hypot(V[:, 1], V[:, 2]).max())
    D = 2 * R
    centre = np.array([c0[0], 0.0, 0.0])
    secs, hand = PP.blade_sections(V, F, centre, np.array([1.0, 0.0, 0.0]), np.linspace(0.3, 0.99, 24) * R, 3)
    # the innermost cut runs through the blade root fillet on the hub (pitch 72 deg): sections from r/R 0.34 on
    secs = [s for s in secs if s["r"] / R > 0.33]
    x = np.array([s["r"] / R for s in secs])
    blade = PP.Blade(Z=3, D=D, x=x, c=np.array([s["c"] / D for s in secs]),
                     PD=np.array([2 * math.pi * s["r"] * math.tan(s["pitch"]) / D for s in secs]),
                     # the low-poly mesh (11 triangles per blade face) resolves no camber or thickness: thin flat sections
                     # (measured |f/c| < 0.03 and t/c 0 to 0.08, noise of the faceting) are taken as f/c 0.01, t/c 0.05
                     f=np.full(len(x), 0.01), t=np.full(len(x), 0.05),
                     xh=float(0.066 / R), source="VRX propeller.dae (osrf/vrx, Apache 2.0): cylindrical cuts at 24 radii")
    return blade, hand, centre, ax


def table2_points():
    ks = np.array(sorted(SARDA_TABLE2), float)
    return ks / 100.0, np.array([SARDA_TABLE2[int(k)] for k in ks], float) / 2.0      # per thruster


def identify_motor(ow):
    bol = ow.bollard()
    D = ow.D
    c, T = table2_points()
    fw = (c >= 0.4)
    A = np.stack([np.sqrt(T[fw]), T[fw]], 1)
    (a, b), *_ = np.linalg.lstsq(A, V_BATT * c[fw], rcond=None)
    resid = A @ np.array([a, b]) - V_BATT * c[fw]
    ke = a * math.sqrt(bol["KT0_fwd"] * RHO * D ** 4) / (2 * math.pi)
    R = b * bol["KT0_fwd"] * ke / (bol["KQ0_fwd"] * D)
    return {"ke": float(ke), "R": float(R), "Qf": 0.0, "J": J_ROT, "I_max": None, "a": float(a), "b": float(b),
            "fit_rows": [int(round(100 * x)) for x in c[fw]], "fit_resid_V": resid.tolist(),
            "source": "12 V permanent-magnet DC trolling motor (Sarda et al. 2016: 120 N, 12 V lead acid battery); k_e, R from the "
                      "curvature of Table 2 with V = 12 V x command over 40 to 100 % and the BEMT bollard coefficients"}


def voltage_map(ow, mo):
    """Armature voltage at each Table 2 row: the steady bollard voltage that gives the measured thrust (forward rows with the
    forward-shaft coefficients, reverse rows with the reverse ones); zero at zero command."""
    c, T = table2_points()
    prop = PP.Propulsor(ow, mo, 1, RHO)
    V = []
    for Tk in T:
        lo, hi = (0.0, 40.0) if Tk > 0 else (-40.0, 0.0)
        for _ in range(60):
            m = 0.5 * (lo + hi)
            prop.steady(m, 0.0)
            if prop.T[0] > Tk:
                hi = m
            else:
                lo = m
        V.append(0.5 * (lo + hi))
    cc = np.insert(c, np.searchsorted(c, 0.0), 0.0)
    VV = np.insert(np.array(V), np.searchsorted(c, 0.0), 0.0)
    return cc, VV


def steady_thrust(ow, mo, V, Va):
    p = PP.Propulsor(ow, mo, 1, RHO)
    p.steady(V, Va)
    return float(p.T[0]), float(p.rpm[0]), float(p.I[0])


def table_inverse(T_total):
    """Command whose Table 2 bollard thrust (total) is T_total (forward branch, linear between the rows)."""
    c, T = table2_points()
    k = c > 0
    return float(np.interp(T_total / 2.0, T[k], c[k]))


def rederive_drag(ow, mo, cmap):
    us = np.linspace(0.7, 1.55, 18)
    rows = []
    for u in us:
        Db = float(sarda_drag(u))
        cmd = table_inverse(Db)
        V = float(np.interp(cmd, *cmap))
        T, rpm, I = steady_thrust(ow, mo, V, (1 - W_WAKE) * u)
        rows.append(dict(u=float(u), D_sarda=Db, cmd=cmd, V=V, T_bollard_total=Db, T_total=2 * T, rpm=rpm, I=I,
                         R=2 * (1 - T_DED) * T))
    u = np.array([r["u"] for r in rows])
    R = np.array([r["R"] for r in rows])
    (Xu, Xuu), *_ = np.linalg.lstsq(np.stack([u, u * u], 1), R, rcond=None)
    # ITTC 1957 friction of the two demihulls (wetted surface 3.25 m^2, waterline 4.11 m, sea water 1.19e-6 m^2/s)
    Rf = 0.5 * RHO * 3.25 * u * u * PP.ittc_cf(u * 4.11 / 1.19e-6)
    return {"Xu": float(Xu), "Xuu": float(Xuu), "rows": rows, "R_friction_ittc": Rf.tolist(),
            "fit_rms_N": float(np.sqrt(np.mean((Xu * u + Xuu * u * u - R) ** 2))), "w": W_WAKE, "t": T_DED}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("1. BEMT against the Wageningen B-series", flush=True)
    chk = bseries_check()
    PP.save_json(OUT / "bemt_bseries_check.json", chk)
    print(f"   rms over the members: K_T {100 * chk['rms_KT']:.1f} %, K_Q {100 * chk['rms_KQ']:.1f} % of the bollard values")
    print("2. VRX propeller geometry", flush=True)
    blade, hand, centre, ax = vrx_blade()
    print(f"   D {blade.D:.3f} m, Z {blade.Z}, EAR {blade.EAR():.3f}, P/D(0.7R) {np.interp(0.7, blade.x, blade.PD):.3f}, hand {hand:+.0f}")
    print("3. four-quadrant BEMT", flush=True)
    be, CT, CQ, bem = PP.four_quadrant(blade, n_beta=361)
    cT, CTs = PP.fourier_fit(be, CT)
    cQ, CQs = PP.fourier_fit(be, CQ)
    ow = PP.OpenWater(blade.D, be, CTs, CQs)
    bol = ow.bollard()
    J = np.linspace(0, 1.6, 17)
    kt, kq = ow.kt_kq(J)
    ktb, kqb = PP.bseries_kt_kq(J, float(np.interp(0.7, blade.x, blade.PD)), max(blade.EAR(), 0.3), 3)
    print("   bollard:", {k: round(v, 4) for k, v in bol.items()})
    print("4. motor", flush=True)
    mot = identify_motor(ow)
    mo = PP.DCMotor(ke=mot["ke"], R=mot["R"], Qf=0.0, J=J_ROT, source=mot["source"])
    cmap = voltage_map(ow, mo)
    print(f"   k_e {mo.ke:.4f} V s/rad, R {mo.R:.4f} ohm; fit residuals {np.round(mot['fit_resid_V'], 2).tolist()} V")
    print(f"   armature voltage at -100 / +100 %: {cmap[1][0]:.2f} / {cmap[1][-1]:.2f} V (12 V battery)")
    # J = 0 check: Table 2 against the model's steady bollard thrust at the mapped voltage
    c, T = table2_points()
    chk0 = [dict(cmd=int(round(100 * ci)), T_table=float(Ti), T_model=steady_thrust(ow, mo, float(np.interp(ci, *cmap)), 0.0)[0],
                 rpm=steady_thrust(ow, mo, float(np.interp(ci, *cmap)), 0.0)[1], I=steady_thrust(ow, mo, float(np.interp(ci, *cmap)), 0.0)[2])
            for ci, Ti in zip(c, T)]
    # what the linear-duty hypothesis alone predicts at -100 % (reverse shaft, V = -12 V): a check of the reverse coefficients
    T_rev_pred = steady_thrust(ow, mo, -V_BATT, 0.0)[0]
    print(f"   reverse at -12 V: {T_rev_pred:.1f} N per thruster (Table 2: {T[0]:.1f} N)")
    # thrust against speed at 100 %, 70 %
    speeds = np.linspace(0, 2.0, 21)
    curves = {}
    for cc in (1.0, 0.7, -1.0):
        V = float(np.interp(cc, *cmap))
        curves[f"{int(100 * cc)}"] = [dict(zip(("T", "rpm", "I"), steady_thrust(ow, mo, V, u))) for u in speeds]
    print("   thrust per thruster at 100 %: " + ", ".join(f"{u:.1f} m/s {r['T']:.0f} N ({r['rpm']:.0f} rpm)" for u, r in zip(speeds[::4], curves['100'][::4])))
    print("5. surge resistance", flush=True)
    dr = rederive_drag(ow, mo, cmap)
    print(f"   R(u) = {dr['Xu']:.2f} u + {dr['Xuu']:.2f} u|u|  (Sarda: 51.3 u + 72.4 u|u|), fit rms {dr['fit_rms_N']:.2f} N")
    for r in dr["rows"][::4]:
        print(f"   u {r['u']:.2f}: Sarda D {r['D_sarda']:.0f} N (cmd {100 * r['cmd']:.0f} %), thrust at speed {r['T_total']:.0f} N "
              f"({r['rpm']:.0f} rpm, {r['I']:.0f} A) -> R {r['R']:.0f} N")
    out = {"blade": blade.to_dict(), "hand": hand, "EAR": blade.EAR(), "PD07": float(np.interp(0.7, blade.x, blade.PD)),
           "table": {"beta": be.tolist(), "CT": CTs.tolist(), "CQ": CQs.tolist(), "CT_raw": CT.tolist(), "CQ_raw": CQ.tolist(),
                     "fourier_CT": cT.tolist(), "fourier_CQ": cQ.tolist(), "scale_T": [1, 1], "scale_Q": [1, 1]},
           "bollard": bol, "KT_KQ": {"J": J.tolist(), "KT": kt.tolist(), "KQ": kq.tolist(), "KT_B3": ktb.tolist(), "KQ_B3": kqb.tolist()},
           "motor": mot, "command_map": {"cmd": cmap[0].tolist(), "V": cmap[1].tolist(), "battery_V": V_BATT},
           "J0_check": chk0, "reverse_at_minus12V_N": T_rev_pred, "speed_curves": {"u": speeds.tolist(), **curves},
           "drag": dr, "rho": RHO, "w": W_WAKE, "t": T_DED,
           "sources": {"geometry": blade.source, "BEMT": "src/marine/propeller.py (calibrated on the B-series: bemt_bseries_check.json)",
                       "bollard": "Sarda et al. 2016, Table 2 (total of both motors; half per thruster)",
                       "drag": "Sarda et al. 2016 Fig. 5 fit, re-derived with the thrust at speed"}}
    PP.save_json(OUT / "propulsion.json", out)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax_ = plt.subplots(2, 2, figsize=(12, 8))
        a = ax_[0, 0]
        a.plot(np.degrees(be), CT, ".", ms=2, color="0.6", label="C_T* BEMT")
        a.plot(np.degrees(be), CTs, "-", label="C_T* (20 harmonics)")
        a.plot(np.degrees(be), 10 * CQ, ".", ms=2, color="0.8", label="10 C_Q* BEMT")
        a.plot(np.degrees(be), 10 * CQs, "-", label="10 C_Q* (20 harmonics)")
        a.set_xlabel("beta [deg]"); a.set_title("VRX propeller, four quadrants"); a.legend(fontsize=7); a.grid(alpha=0.3)
        a = ax_[0, 1]
        a.plot(J, kt, "-", label="K_T BEMT"); a.plot(J, ktb, "--", label="K_T B3 series, same P/D, EAR")
        a.plot(J, 10 * kq, "-", label="10 K_Q BEMT"); a.plot(J, 10 * kqb, "--", label="10 K_Q B3")
        a.set_xlabel("J"); a.set_ylim(-0.2, 1.0); a.legend(fontsize=7); a.grid(alpha=0.3); a.set_title("first quadrant")
        a = ax_[1, 0]
        for k_, v in curves.items():
            a.plot(speeds, [r["T"] for r in v], label=f"{k_} %")
        a.set_xlabel("advance speed [m/s]"); a.set_ylabel("thrust per thruster [N]"); a.legend(); a.grid(alpha=0.3)
        a.set_title("steady thrust at the command (DC motor speeds up)")
        a = ax_[1, 1]
        uu = np.array([r["u"] for r in dr["rows"]])
        a.plot(uu, sarda_drag(uu), "k-", label="Sarda fit (bollard thrust)")
        a.plot(uu, [r["R"] for r in dr["rows"]], "o", label="thrust at speed")
        ug = np.linspace(0, 1.6, 50)
        a.plot(ug, dr["Xu"] * ug + dr["Xuu"] * ug * ug, "-", label="re-derived fit")
        a.plot(uu, dr["R_friction_ittc"], ":", label="ITTC-57 friction")
        a.set_xlabel("u [m/s]"); a.set_ylabel("N"); a.legend(fontsize=7); a.grid(alpha=0.3); a.set_title("surge resistance")
        fig.tight_layout()
        fig.savefig(OUT / "propeller.png", dpi=110)
    except Exception as e:  # noqa: BLE001
        print("no figure:", e)


if __name__ == "__main__":
    main()
