"""Stage (c) of the ROV validation: the whole vehicle model against the published experiment.

von Benzon et al. (2022), Figure 5: the BlueROV2 Heavy in a 6.1 m pool, open-loop surge input 0.5 (normalised; the four
horizontal thrusters at +-0.5 through ArduSub's mixer) from t = 20.0 s to 26.45 s; measured: the integral of the surge
velocity (short-baseline positioning), and their simulation. Digitised from the vector paths of the PDF
(examples/o_rov/assets/bluerov2_heavy/digitized/vonbenzon2022_fig5_surge50.json).

Runs: (1) our implementation with their parameter set and their thrust regression: checks the implementation against their
simulation curve; (2) the same with this project's coefficients (Capytaine added mass, LBM quadratic damping): the model of
the default scene against the measurement; (3) Wu (2018)'s set. Fresh water of the pool: rho 1000 kg/m^3, g 9.82 m/s^2 (their
Lab environment). Writes examples/o_rov/results/validation/fig5.json and fig5.png.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.rov import params as PR  # noqa: E402
from src.rov.sim import ROVSim  # noqa: E402
from src.rov.thrusters import PropellerBank, ThrusterBank, esc_duty, heavy_layout, published_tam, vonbenzon_force  # noqa: E402

OUT = ROOT / "examples" / "o_rov" / "results" / "validation"
FIG5 = ROOT / "examples" / "o_rov" / "assets" / "bluerov2_heavy" / "digitized" / "vonbenzon2022_fig5_surge50.json"


POOL_V = 14.8      # battery voltage for the PWM path (Blue Robotics 4S, nominal)


def surge_run(P, layout="published", u_in=0.5, t_on=20.01, t_off=26.45, t_end=32.5, dt=0.01, stabilise=True, thrust_scale=1.0,
              propulsion="bollard"):
    """Open-loop surge input on the four horizontal thrusters (ArduSub mixing: +-u along the signs of the TAM's surge row).
    ``stabilise``: the vertical thrusters hold depth (proportional-derivative, as the depth controller of the experiment) and
    keep roll and pitch level, the horizontal ones hold the heading (ArduSub's stabilise mode of the Heavy); their gains as in
    src/rov/control.py. Without it a set
    with a large heave added mass and a small metacentric height pitches over in open loop (the Munk moment
    (Z_wdot - X_udot) u w exceeds the restoring moment B z_b), which the published set, with a smaller difference, does not.
    ``propulsion``: "bollard" (the previous model: the force of their regression at every speed); "propeller_vb" (the motor and
    propeller model, src/marine/propeller.py, commanded so that its bollard thrust is their regression's force: isolates the
    effect of the thrust at speed); "propeller_pwm" (the same model driven by the input itself, PWM 1500 + 400 V us through the
    ESC duty at POOL_V: Blue Robotics' bollard data instead of their regression)."""
    from src.rov.fossen import quat_to_euler

    lay = heavy_layout(layout)
    if propulsion == "bollard":
        bank = ThrusterBank(lay, -30.4, 30.4)
    else:
        bank = PropellerBank(lay, POOL_V, rho=P.rho)
    sim = ROVSim(P, bank, dt=dt)
    Tp = published_tam()
    sgn = np.sign(Tp[0])
    Tv = bank.T[2:5, 4:8]                                  # heave, roll, pitch rows of the vertical thrusters
    Tv_pinv = np.linalg.pinv(Tv)
    Th_yaw = bank.T[5, 0:4]                                # yaw row of the horizontal thrusters
    Th_yaw_pinv = Th_yaw / float(Th_yaw @ Th_yaw)
    M = np.diag(P.M())
    wz, wa = 1.0, 6.0
    t, x, u = [], [], []
    while sim.t < t_end - 1e-9:
        V = sgn * (u_in if t_on <= sim.t < t_off else 0.0)
        f = thrust_scale * vonbenzon_force(V)
        if propulsion == "propeller_pwm":
            # PWM 1500 + 400 V -> ESC duty -> bollard force of the model at that armature voltage (the bank's static input)
            Va = esc_duty(1500.0 + 400.0 * V) * POOL_V
            f = thrust_scale * np.interp(Va, bank.V_tab, bank.F_tab)
        if stabilise:
            eul = quat_to_euler(sim.veh.q)
            nu = sim.veh.nu
            Z = -M[2] * wz ** 2 * sim.veh.p[2] - 2 * wz * M[2] * nu[2] + (P.W - P.B)
            K = -M[3] * wa ** 2 * eul[0] - 2 * wa * M[3] * nu[3]
            Mm = -M[4] * wa ** 2 * eul[1] - 2 * wa * M[4] * nu[4]
            f = f.copy()
            f[4:8] = np.clip(Tv_pinv @ np.array([Z, K, Mm]), bank.f_min[4:8], bank.f_max[4:8])
            # heading hold on the horizontal thrusters (ArduSub's stabilise mode holds the heading when the pilot gives no
            # yaw input). With the propeller model the open-loop vehicle with the identified set is directionally unstable
            # near 1 m/s (Munk moment (A22 - A11) u v; the reaction torques of the motors seed it): research.md P6
            Nn = -M[5] * wa ** 2 * eul[2] - 2 * wa * M[5] * nu[5]
            f[0:4] = np.clip(f[0:4] + Th_yaw_pinv * Nn, bank.f_min[0:4], bank.f_max[0:4])
        sim.step(f)
        t.append(sim.t)
        x.append(sim.veh.p[0])
        u.append(sim.veh.nu[0])
    return np.array(t), np.array(x), np.array(u)


def main():
    d = json.loads(FIG5.read_text())
    tm, xm = np.array(d["measurement"]["t"]), np.array(d["measurement"]["x"])
    ts, xs = np.array(d["simulation"]["t"]), np.array(d["simulation"]["x"])
    # both curves are zeroed at the input step in the figure (the measurement drifts before it: tether and positioning noise)
    x0m = np.interp(20.01, tm, xm)
    selm0 = (tm > 22.0) & (tm < 26.4)
    u_meas = float(np.polyfit(tm[selm0], xm[selm0], 1)[0])
    sets = {"von_benzon_2022": PR.von_benzon_2022(rho=1000.0, g=9.82), "wu_2018": PR.wu_2018(rho=1000.0, g=9.82)}
    if PR.COEFFS.exists():
        sets["identified"] = PR.identified(rho=1000.0, g=9.82)
    res = {}
    runs = [(k, P, "bollard") for k, P in sets.items()]
    if "identified" in sets:
        runs += [("identified_propeller_vb", sets["identified"], "propeller_vb"), ("identified_propeller_pwm", sets["identified"], "propeller_pwm"),
                 ("von_benzon_2022_propeller_vb", sets["von_benzon_2022"], "propeller_vb")]
    for k, P, prop in runs:
        t, x, u = surge_run(P, propulsion=prop)
        x = x - np.interp(20.01, t, x)
        sel = (t > 22.0) & (t < 26.4)
        u_ss = float(np.polyfit(t[sel], x[sel], 1)[0])
        res[k] = dict(t=t[::5].tolist(), x=x[::5].tolist(), u_steady=u_ss, x_end=float(x[-1]), u_max=float(u.max()))
        # drag alone: the thrust scaled so that the steady speed is the measured one; then the coast after the input stops
        # depends only on the damping and the inertia (the thrust decays within 0.2 s through K(s))
        lo, hi = 0.02, 3.0
        for _ in range(30):
            sc = np.sqrt(lo * hi)
            tt, xx, uu = surge_run(P, thrust_scale=sc, propulsion=prop)
            selc = (tt > 22.0) & (tt < 26.4)
            if np.polyfit(tt[selc], xx[selc], 1)[0] > u_meas:
                hi = sc
            else:
                lo = sc
        xx = xx - np.interp(26.45, tt, xx)
        res[k]["propulsion"] = prop
        res[k]["thrust_scale_for_measured_speed"] = float(sc)
        res[k]["coast_distance_m"] = float(xx[-1])
        res[k]["coast_t"] = tt[tt >= 26.45][::5].tolist()
        res[k]["coast_x"] = xx[tt >= 26.45][::5].tolist()
    selm = (tm > 22.0) & (tm < 26.4)
    sels = (ts > 22.0) & (ts < 26.4)
    meas = dict(u_steady=float(np.polyfit(tm[selm], xm[selm] - x0m, 1)[0]), x_end=float(xm[-1] - x0m),
                coast_distance_m=float(xm[-1] - np.interp(26.45, tm, xm)))
    pub = dict(u_steady=float(np.polyfit(ts[sels], xs[sels], 1)[0]), x_end=float(xs[-1]))
    # our implementation with their set against their published simulation curve
    tt = np.array(res["von_benzon_2022"]["t"])
    xx = np.array(res["von_benzon_2022"]["x"])
    m = (ts >= 20.0) & (ts <= 32.5)
    impl_rms = float(np.sqrt(np.mean((np.interp(ts[m], tt, xx) - xs[m]) ** 2)))
    out = dict(measurement=meas, published_simulation=pub,
               runs={k: {kk: v for kk, v in r.items() if kk not in ("t", "x", "coast_t", "coast_x")} for k, r in res.items()},
               implementation_rms_vs_published_simulation_m=impl_rms, source=d["source"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fig5.json").write_text(json.dumps(dict(out, curves=res), indent=1))
    print(json.dumps(out, indent=1))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(tm, xm - x0m, "k-", lw=2, label="measured (von Benzon 2022, Fig. 5)")
        ax.plot(ts, xs, "k--", lw=1, label="their simulation")
        for k, r in res.items():
            ax.plot(r["t"], r["x"], label=f"this code, {k} set")
        ax.axvspan(20.01, 26.45, color="0.9")
        ax.set_xlim(18, 32.5)
        ax.set_xlabel("time [s]")
        ax.set_ylabel("surge distance [m]")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(OUT / "fig5.png", dpi=130)
    except Exception as e:  # noqa: BLE001
        print("plot:", e)


if __name__ == "__main__":
    main()
