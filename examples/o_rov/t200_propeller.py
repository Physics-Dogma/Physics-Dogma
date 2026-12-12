#!/usr/bin/env python
"""Propeller and motor of the Blue Robotics T200 (src/marine/propeller.py), identified from the manufacturer's data.

1. Blade geometry. Outline (chord against radius) and diameter from the propeller parts of the BlueROV2 Heavy CAD assembly
   (src/rov/vehicle_mesh.py; D = 76.6 mm, 76 mm in Blue Robotics' data). Pitch: the CAD blades are simplified (a constant
   44.5 deg angle to the plane of rotation at every radius, i.e. P/D from 1.7 at the root to 2.9 at the tip: not a propeller
   pitch distribution), so the pitch is Blue Robotics' "22.5 deg at 75 % of the radius" (T200 product page), constant
   pitch P/D = 0.75 pi tan 22.5 deg = 0.976 (Lam et al. 2023 take the same value: zero thrust expected at J = 0.97).
   Handedness of each of the eight propellers from its CAD blades (the CW and CCW versions alternate).
2. Four-quadrant table by BEMT of the bare rotor, smoothed by 20 harmonics.
3. Motor and speed controller (ESC) from Blue Robotics' bollard data (PWM 1100 to 1900 us at 10 to 20 V: rpm, current,
   thrust): averaged PWM-drive model, duty d = l(pwm) with l linear from the end of the 25 us dead band to full command,
   armature voltage d V_bus, bus current d I_m. Steady state V_bus d = k_e omega + R I_m and I_bus = d I_m give
   V_bus l^2 - k_e omega l - R I_bus = 0 for every row (k_e, R by least squares over the rows at 12, 14 and 16 V, the range of
   the vehicle's 4S battery, above 800 rpm; at 18 and 20 V the drive limits the power); the propeller torque k_e I_m - Q_f then gives K_Q0, the thrust K_T0 (forward and reverse).
4. The duct: the T200 is a ducted thruster, the BEMT is that of the bare rotor. Its bollard coefficients are scaled to the
   measured K_T0 and K_Q0 (forward and reverse shaft separately: ``OpenWater(scale_T, scale_Q)``); the shape over the advance
   ratio is the rotor's (the duct's own thrust falls faster with J: the T200's thrust loss at speed is if anything
   underestimated; no open-water data of the T200 exist apart from Lam et al. 2023, see research.md).
5. Validation at J = 0: thrust and rpm against PWM at every voltage of the data.

    python examples/o_rov/t200_propeller.py      # -> examples/o_rov/results/rom/t200_propulsion.json, t200_propeller.png
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.marine import propeller as PP  # noqa: E402

OUT = ROOT / "examples" / "o_rov" / "results" / "rom"
T200 = ROOT / "examples" / "o_rov" / "assets" / "t200"
RHO_TEST = 1000.0               # Blue Robotics' test tank: fresh water
PITCH_DEG_075 = 22.5            # Blue Robotics, T200 product page
KGF = 9.80665
J_ROT = 3.0e-5                  # rotor bell + propeller about the shaft [kg m^2] (estimate: 60 g of bell at 20 mm, 12 g of
                                # propeller at 20 mm); its time constant J R / k_e^2 is a few ms, below the ESC's (K(s))


def load_data():
    rows = [np.loadtxt(T200 / f"T200_{v}V.csv", delimiter=",", skiprows=1) for v in (10, 12, 14, 16, 18, 20)]
    d = np.concatenate(rows)
    return dict(pwm=d[:, 0], rpm=d[:, 1], I=d[:, 2], V=d[:, 3], F=d[:, 5] * KGF)


def duty(pwm):
    from src.rov.thrusters import esc_duty

    return esc_duty(pwm)


def cad_blade():
    from src.rov.thrusters import heavy_layout
    from src.rov.vehicle_mesh import VehicleMesh

    m = VehicleMesh.load()
    lay = heavy_layout("cad")
    hands, axes, centres = [], [], []
    secs0 = None
    for i, n in enumerate(lay.names):
        F = m.F[m.part == m.names.index(f"Prop_{n}")]
        c0, ax = PP.principal_axis(m.V, F)
        e = ax * np.sign(ax @ lay.e[i])
        R = float(np.linalg.norm(m.V[np.unique(F)] - c0 - np.outer((m.V[np.unique(F)] - c0) @ e, e), axis=1).max())
        secs, h = PP.blade_sections(m.V, F, c0, e, np.linspace(0.3, 0.98, 18) * R, 3)
        hands.append(h)
        axes.append(e.tolist())
        centres.append(c0.tolist())
        if secs0 is None:
            secs0, R0 = secs, R
    D = 2 * R0
    x = np.array([s["r"] / R0 for s in secs0])
    k = x > 0.45                       # inside r/R 0.45 the cut meets the hub fillet
    x = x[k]
    c = np.array([s["c"] / D for s in secs0])[k]
    pd_cad = np.array([2 * math.pi * s["r"] * math.tan(s["pitch"]) / D for s in secs0])[k]
    tc = np.array([s["t"] for s in secs0])[k]
    PD = 0.75 * math.pi * math.tan(math.radians(PITCH_DEG_075))
    # root: the outline continued to the hub at the innermost measured chord
    xh = 0.25
    x = np.concatenate([[xh + 0.01], x])
    c = np.concatenate([[c[0]], c])
    tc = np.concatenate([[tc[0]], tc])
    blade = PP.Blade(Z=3, D=D, x=x, c=c, PD=np.full(len(x), PD), f=np.full(len(x), 0.02), t=np.clip(tc, 0.05, 0.15), xh=xh,
                     source="outline: BlueROV2 Heavy CAD (Prop_FR); pitch: Blue Robotics (22.5 deg at 0.75 R, constant pitch); "
                            "camber 2 % (thin moulded blade, not resolved by the CAD), thickness from the CAD (5 to 15 %)")
    return blade, hands, axes, centres, pd_cad.tolist()


def identify_motor(d, volts=(12, 14, 16)):
    """Least squares over the rows at the voltages of the vehicle's 4S battery (12.8 to 16.8 V): at 18 and 20 V the data show
    the drive limiting (thrust at 1700 us no higher at 20 V than at 16 V), which a constant-resistance model does not have."""
    k = (d["rpm"] > 800) & (d["I"] > 0.5) & np.isin(d["V"], volts)
    pwm, w, I, V = d["pwm"][k], d["rpm"][k] * 2 * math.pi / 60, d["I"][k], d["V"][k]
    l = np.abs(duty(pwm))
    A = np.stack([w * l, I], 1)
    (ke, R), *_ = np.linalg.lstsq(A, V * l * l, rcond=None)
    rel = (A @ np.array([ke, R]) - V * l * l) / (V * l * l)
    return float(ke), float(R), float(np.sqrt(np.mean(rel ** 2)))


def bollard_coeffs(d, ke, R, D, volts=(12, 14, 16)):
    k = (d["rpm"] > 800) & (d["I"] > 0.5) & np.isin(d["V"], volts)
    n = d["rpm"][k] / 60
    l = np.abs(duty(d["pwm"][k]))
    Im = d["I"][k] / l
    Q = ke * Im
    fw = d["pwm"][k] > 1500
    KQ = Q / (RHO_TEST * n * n * D ** 5)
    KT = np.abs(d["F"][k]) / (RHO_TEST * n * n * D ** 4)
    return {"KT0_fwd": float(KT[fw].mean()), "KT0_rev": float(KT[~fw].mean()), "KQ0_fwd": float(KQ[fw].mean()),
            "KQ0_rev": float(KQ[~fw].mean()), "KT0_fwd_std": float(KT[fw].std()), "KT0_rev_std": float(KT[~fw].std()),
            "KQ0_fwd_std": float(KQ[fw].std()), "KQ0_rev_std": float(KQ[~fw].std())}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load_data()
    blade, hands, axes, centres, pd_cad = cad_blade()
    print(f"geometry: D {blade.D * 1000:.1f} mm, EAR {blade.EAR():.3f}, P/D {blade.PD[0]:.3f}; CAD 'P/D' {np.round(pd_cad, 2).tolist()}")
    print(f"hands (FR FL BR BL TFL TFR TBL TBR): {hands}")
    ke, R, rel = identify_motor(d)
    print(f"motor: k_e {ke:.5f} V s/rad (Kv {60 / (2 * math.pi * ke):.0f} rpm/V), R {R:.3f} ohm, rms rel residual {100 * rel:.1f} %")
    meas = bollard_coeffs(d, ke, R, blade.D)
    print("measured bollard coefficients:", {k_: round(v, 4) for k_, v in meas.items()})
    be, CT, CQ, bem = PP.four_quadrant(blade, n_beta=361)
    cT, CTs = PP.fourier_fit(be, CT)
    cQ, CQs = PP.fourier_fit(be, CQ)
    raw = PP.OpenWater(blade.D, be, CTs, CQs).bollard()
    print("BEMT (bare rotor) bollard:", {k_: round(v, 4) for k_, v in raw.items()})
    sT = (meas["KT0_fwd"] / raw["KT0_fwd"], meas["KT0_rev"] / abs(raw["KT0_rev"]))
    sQ = (meas["KQ0_fwd"] / raw["KQ0_fwd"], meas["KQ0_rev"] / abs(raw["KQ0_rev"]))
    print(f"duct / level factors: thrust {sT[0]:.3f} fwd, {sT[1]:.3f} rev; torque {sQ[0]:.3f}, {sQ[1]:.3f}")
    ow = PP.OpenWater(blade.D, be, CTs, CQs, sT, sQ)
    mo = PP.DCMotor(ke=ke, R=R, Qf=0.0, J=J_ROT, source="Blue Robotics T200 bollard data 10 to 20 V (averaged PWM-drive model)")
    # J = 0 validation over every voltage and PWM
    prop = PP.Propulsor(ow, mo, 1, RHO_TEST)
    val = {}
    errs_T, errs_n = [], []
    for v in (10, 12, 14, 16, 18, 20):
        sel = (d["V"] == v) & (np.abs(d["pwm"] - 1500) >= 60)
        pw = d["pwm"][sel]
        Tm, nm = [], []
        for p_ in pw:
            prop.steady(duty(p_) * v, 0.0)
            Tm.append(float(prop.T[0]))
            nm.append(float(abs(prop.rpm[0])))
        Tm, nm = np.array(Tm), np.array(nm)
        eT = (Tm - d["F"][sel]) / np.abs(d["F"][sel]).max()
        en = (nm - d["rpm"][sel]) / d["rpm"][sel].max()
        errs_T.append(eT)
        errs_n.append(en)
        val[str(v)] = {"pwm": pw[::10].tolist(), "T_data": d["F"][sel][::10].tolist(), "T_model": Tm[::10].tolist(),
                       "rpm_data": d["rpm"][sel][::10].tolist(), "rpm_model": nm[::10].tolist(),
                       "T_err_rms_of_max": float(np.sqrt(np.mean(eT ** 2))), "rpm_err_rms_of_max": float(np.sqrt(np.mean(en ** 2)))}
        print(f"  {v:2d} V: thrust rms error {100 * val[str(v)]['T_err_rms_of_max']:.1f} % of the maximum, rpm "
              f"{100 * val[str(v)]['rpm_err_rms_of_max']:.1f} %")
    J = np.linspace(0, 1.2, 13)
    kt, kq = ow.kt_kq(J)
    ktb, kqb = PP.bseries_kt_kq(J, float(blade.PD[0]), min(max(blade.EAR(), 0.3), 1.05), 3)
    # thrust against the advance speed at full command, 14.8 V, sea water (the scene's battery), steady
    curves = {}
    for pwm_ in (1900, 1700, 1100):
        r_ = []
        for u in np.linspace(-1.0, 1.5, 26):
            pr = PP.Propulsor(ow, mo, 1, 1025.0)
            pr.steady(duty(pwm_) * 14.8, u)
            r_.append(dict(u=float(u), T=float(pr.T[0]), rpm=float(pr.rpm[0])))
        curves[str(pwm_)] = r_
    out = {"blade": blade.to_dict(), "EAR": blade.EAR(), "hands": hands, "axes_cad": axes, "centres_cad": centres,
           "names": ["FR", "FL", "BR", "BL", "TFL", "TFR", "TBL", "TBR"], "PD_cad_constant_angle": pd_cad,
           "table": {"beta": be.tolist(), "CT": CTs.tolist(), "CQ": CQs.tolist(), "CT_raw": CT.tolist(), "CQ_raw": CQ.tolist(),
                     "scale_T": list(sT), "scale_Q": list(sQ)},
           "bollard_bemt_bare_rotor": raw, "bollard_measured": meas, "bollard_model": ow.bollard(),
           "KT_KQ": {"J": J.tolist(), "KT": kt.tolist(), "KQ": kq.tolist(), "KT_B3": ktb.tolist(), "KQ_B3": kqb.tolist()},
           "motor": {"ke": ke, "R": R, "Qf": 0.0, "J": J_ROT, "I_max": None, "fit_rel_rms": rel, "deadband_us": 25.0,
                     "source": mo.source}, "J0_validation": val, "speed_curves_14.8V_sea": curves,
           "rho": 1025.0, "w": 0.0, "t": 0.0,
           "sources": {"data": "Blue Robotics T200 public performance data, 10 to 20 V (September 2019)",
                       "pitch": "Blue Robotics T200 page: 22.5 deg at 75 % radius", "geometry": blade.source}}
    PP.save_json(OUT / "t200_propulsion.json", out)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 2, figsize=(12, 8))
        a = ax[0, 0]
        for v in ("12", "16", "20"):
            a.plot(val[v]["pwm"], val[v]["T_data"], "o", ms=3, label=f"data {v} V")
            a.plot(val[v]["pwm"], val[v]["T_model"], "-", label=f"model {v} V")
        a.set_xlabel("PWM [us]"); a.set_ylabel("thrust [N]"); a.legend(fontsize=7); a.grid(alpha=0.3); a.set_title("J = 0: thrust")
        a = ax[0, 1]
        for v in ("12", "16", "20"):
            a.plot(val[v]["pwm"], val[v]["rpm_data"], "o", ms=3, label=f"data {v} V")
            a.plot(val[v]["pwm"], val[v]["rpm_model"], "-", label=f"model {v} V")
        a.set_xlabel("PWM [us]"); a.set_ylabel("rpm"); a.legend(fontsize=7); a.grid(alpha=0.3); a.set_title("J = 0: shaft speed")
        a = ax[1, 0]
        a.plot(np.degrees(be), ow.CT, label="C_T* (scaled)"); a.plot(np.degrees(be), 10 * ow.CQ, label="10 C_Q*")
        a.plot(np.degrees(be), CT, ".", ms=2, color="0.6"); a.set_xlabel("beta [deg]"); a.legend(); a.grid(alpha=0.3)
        a.set_title("T200 four quadrants (BEMT, level from the bollard data)")
        a = ax[1, 1]
        for k_, r_ in curves.items():
            a.plot([x["u"] for x in r_], [x["T"] for x in r_], label=f"{k_} us")
        a.set_xlabel("advance speed [m/s]"); a.set_ylabel("thrust [N]"); a.grid(alpha=0.3); a.legend(); a.set_title("14.8 V, sea water, steady")
        fig.tight_layout()
        fig.savefig(OUT / "t200_propeller.png", dpi=110)
    except Exception as e:  # noqa: BLE001
        print("no figure:", e)


if __name__ == "__main__":
    main()
