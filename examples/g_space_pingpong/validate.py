#!/usr/bin/env python
"""Validation and calibration of the space ping-pong ball (run before the demo; writes ``data/calibration.json`` and ``results/validation.json``).

    python examples/g_space_pingpong/validate.py               # all checks with the stored calibration
    python examples/g_space_pingpong/validate.py --calibrate   # re-fit sigma_y to the ITTF drop first (about 1 minute)

1. ITTF Technical Leaflet T3, B.7: dropped from 305 mm onto a standard steel block (rigid plane here), the ball rebounds 240 to 260 mm. The drop
   is simulated in Earth air (drag Cd(Re), buoyancy, added mass) with the shell ball (rigid-body projection, real spin, sealed air at 1 atm,
   20 C). Heights are of the ball's bottom above the block. First the yield stress fitted for beer pong (20.17 MPa, to the video's rebound apex at a
   4.4 m/s impact) is checked; then (``--calibrate``) sigma_y is fitted to the middle of the band, 250 mm: a CALIBRATION to the ITTF test, whose
   2.4 m/s impact is the impact speed of the demo.
2. Cross-check of that calibration at the beer pong impact (4.36 m/s normal, 1.26 m/s tangential): restitution against the one the video's apex
   needs (0.738 with the old model).
3. Earth terminal velocity with Cd(Re) (literature about 8 to 9 m/s for a ping-pong ball).
4. Vacuum: a free spinning shell keeps its angular momentum (with and without the projection); the rigid flight is an exact parabola (Moon)
   and a straight line (orbit).
5. Internal overpressure and hoop stress of the shell in every environment (model and thin-shell formula pR/(2t)).
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from src.grasp.pingpong_env import (ENVIRONMENTS, Flight, ball_at, describe, hoop_stress, radiative_cooling_rate,  # noqa: E402
                                    shell_ball)

CAL_FILE = HERE / "data" / "calibration.json"
SIGMA_Y_BEER_PONG = 20173953.499968458          # examples/c_beer_pong/ball_fit.json (fit to the video's apex)


def load_sigma_y() -> float:
    return float(json.loads(CAL_FILE.read_text())["sigma_y_Pa"])


def drop_to_plane(fl: Flight, x, v, omega, h=2.0e-4, t_max=5.0):
    """Integrate the flight until the ball's bottom touches z = 0 (bisection). Returns (t, x, v)."""
    R = fl.ball.radius
    t = 0.0
    while t < t_max:
        x1, v1 = fl.rk4(x, v, omega, h)
        if x1[2] - R <= 0.0:
            lo, hi = 0.0, h
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                xm, _ = fl.rk4(x, v, omega, mid)
                lo, hi = (mid, hi) if xm[2] - R > 0.0 else (lo, mid)
            x, v = fl.rk4(x, v, omega, hi)
            return t + hi, x, v
        x, v, t = x1, v1, t + h
    raise RuntimeError("no impact")


def rise_to_apex(fl: Flight, x, v, omega, h=2.0e-4):
    t = 0.0
    while v[2] > 0.0:
        x0, v0 = x, v
        x, v = fl.rk4(x, v, omega, h)
        t += h
    lo, hi = 0.0, h                                   # bisection on v_z = 0 inside the last step
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        _, vm = fl.rk4(x0, v0, omega, mid)
        lo, hi = (mid, hi) if vm[2] > 0.0 else (lo, mid)
    x, v = fl.rk4(x0, v0, omega, hi)
    return t - h + hi, x, v


def ittf_drop(sigma_y_cal: float, env_name: str = "earth", drop: float = 0.305, n: int = 10) -> dict:
    env = ENVIRONMENTS[env_name]
    ball = ball_at(env, sigma_y_cal)
    fl = Flight(env, ball)
    R = ball.radius
    t1, x, v = drop_to_plane(fl, np.array([0.0, 0.0, drop + R]), np.zeros(3), np.zeros(3))
    sb = shell_ball(env, ball, n=n)
    r = sb.bounce(v, omega=np.zeros(3))
    t2, xa, _ = rise_to_apex(fl, np.array([0.0, 0.0, R]), r["v_out"], r["omega_out"])
    return dict(env=env_name, sigma_y_cal_Pa=sigma_y_cal, sigma_y_at_T_Pa=ball.sigma_y, E_Pa=ball.E, T_ball_K=env.T_ball, impact_speed=float(-v[2]),
                vacuum_impact_speed=float(np.sqrt(2 * env.g * drop)) if env.g > 0 else None, e=r["e"], rebound_m=float(xa[2] - R),
                t_fall=t1, t_rise=t2, t_contact_ms=1e3 * r["t_contact"], peak_force_N=r["peak_force"], strain_max=r["strain_max"],
                plastic_mJ=1e3 * r["energies_impact"]["plastic"], viscous_mJ=1e3 * r["energies_impact"].get("viscous", 0.0), gas_dp_gauge_Pa=(r["preload"].get("dp_gauge") if r["preload"] else 0.0),
                gas_p_max_Pa=r["gas_p_max"], wall_s=r["wall"], n=n)


def calibrate(target: float = 0.250) -> dict:
    from scipy.optimize import brentq

    log = []

    def f(sy):
        d = ittf_drop(sy)
        log.append((sy, d["rebound_m"], d["e"]))
        print(f"  sigma_y {sy / 1e6:.3f} MPa: rebound {1e3 * d['rebound_m']:.2f} mm (e {d['e']:.4f})", flush=True)
        return d["rebound_m"] - target

    t0 = time.perf_counter()
    sy = brentq(f, 18e6, 45e6, xtol=2e4)
    d = ittf_drop(sy)
    out = dict(sigma_y_Pa=sy, calibrated_to="ITTF Technical Leaflet T3 (ball standard), test B.7: drop from 305 mm onto a standard steel block, "
                                            "rebound 240 to 260 mm; target the middle, 250 mm (ball bottom above the block), in Earth air at 20 C",
               model="ShellBall n=10 (600 BLT elements) with rigid-body projection, real initial spin, sealed air (1 atm, 20 C, adiabatic gamma 1.4 "
                     "during the impact), E 2.318 GPa at 20 C (2.3 GPa at 23 C by the DMA ratio), nu 0.38, rho 1040, linear hardening 200 MPa (assumed), "
                     "viscoelastic Prony branches 1e-2 to 1e-6 s for tan delta 0.0193 (DMA, 20 C, assumed constant over frequency)",
               result=d, evaluations=log, wall_s=time.perf_counter() - t0, date="2026-11-14")
    CAL_FILE.write_text(json.dumps(out, indent=1))
    return out


def beer_pong_crosscheck(sy: float) -> dict:
    """The beer pong table impact with the ITTF calibration, against the old fit (the video's apex needs e = 0.738 with the old model)."""
    fit = json.loads((HERE.parent / "c_beer_pong" / "ball_fit.json").read_text())
    imp = fit["impact"]
    env = ENVIRONMENTS["earth"]
    new = shell_ball(env, ball_at(env, sy)).bounce(imp["v"], omega=[0.0, imp["omega_y"], 0.0])
    old_phys = shell_ball(env, ball_at(env, fit["sigma_y_Pa"])).bounce(imp["v"], omega=[0.0, imp["omega_y"], 0.0])
    return dict(impact_v=imp["v"], impact_omega_y=imp["omega_y"], e_video_fit_old_model=imp["e"], spin_out_old_model_returned=imp["omega_out_y"],
                old_sigma_y_physical_model=dict(e=old_phys["e"], kt=old_phys["kt"], spin_out=float(old_phys["omega_out"][1])),
                ittf_calibrated=dict(e=new["e"], kt=new["kt"], spin_out=float(new["omega_out"][1]), rolling_spin=float(new["v_out"][0] / 0.020)),
                note="e needed by the video's rebound apex 0.51 +- 0.04 m: 0.738 (old model); the apex scales with e^2, so 0.51 +- 0.04 m is e = 0.738 "
                     "+- 0.029")


def restitution_curve(sy: float) -> dict:
    """Normal restitution on the rigid plane against the impact speed, Earth (20 C, no overpressure), with and without the viscoelastic
    branches (the plastic loss alone vanishes below yield)."""
    env = ENVIRONMENTS["earth"]
    ball = ball_at(env, sy)
    out = {}
    for ve in (True, False):
        sb = shell_ball(env, ball, viscoelastic=ve)
        out["viscoelastic" if ve else "plastic_only"] = {f"{v:.1f}": sb.bounce([0.0, 0.0, -v], omega=np.zeros(3))["e"] for v in (0.5, 1.0, 1.5, 2.0, 2.45, 3.0, 4.0, 5.0)}
    return out


def terminal_velocity() -> dict:
    env = ENVIRONMENTS["earth"]
    fl = Flight(env, ball_at(env, load_sigma_y()))
    x, v = np.zeros(3), np.zeros(3)
    hist = []
    for k in range(int(6.0 / 1e-3)):
        x, v = fl.rk4(x, v, np.zeros(3), 1e-3)
        if k % 500 == 499:
            hist.append((round((k + 1) * 1e-3, 3), float(-v[2])))
    return dict(v_terminal_fixed_point=fl.terminal_speed(), v_after_6s=float(-v[2]), history=hist,
                Re_terminal=describe(env, fl.terminal_speed())["Re"], Cd_terminal=describe(env, fl.terminal_speed())["Cd"],
                literature="about 8 to 9 m/s for a 40 mm 2.7 g ball (task statement)")


def vacuum_checks() -> dict:
    """Free spinning shell (angular momentum, with and without the projection) and the rigid flight in vacuum."""
    from src.grasp.shell_ball import ShellBall
    from src.shell import ShellSim

    res = {}
    for proj in (False, True):
        b = ShellBall(load_sigma_y(), projection=proj)
        m = b.model()
        eng = ShellSim(m, "cpp").engine
        X = eng.positions()
        xc = (m.mass[:, None] * X).sum(0) / m.mass.sum()
        om = np.array([0.0, 100.0, 0.0])
        eng.set_state(np.cross(om, X - xc), np.tile(om, (len(X), 1)))

        def L():
            x, vv, w = eng.positions(), eng.velocities(), np.asarray(eng.w)
            c = (m.mass[:, None] * x).sum(0) / m.mass.sum()
            cv = (m.mass[:, None] * vv).sum(0) / m.mass.sum()
            return (m.mass[:, None] * np.cross(x - c, vv - cv)).sum(0) + (m.inertia[:, None] * w).sum(0)

        L0, K0 = L(), eng.energies()["kinetic"]
        eng.set_dt(min(eng.stable_dt(m.dt_safety), m.dt))
        hist = []
        for _ in range(10):
            eng.step(800)
            hist.append((1e3 * eng.time, float(L()[1] / L0[1]), float(eng.energies()["kinetic"] / K0)))
        res["projection" if proj else "no_projection"] = dict(spin_rad_s=100.0, t_ms_L_over_L0_KE_over_KE0=hist)
    # rigid flight in vacuum: exact parabola and straight line
    out = {}
    for name in ("moon", "orbit"):
        env = ENVIRONMENTS[name]
        fl = Flight(env, ball_at(env, load_sigma_y()))
        x0, v0, om = np.array([0.0, 0.0, 0.5]), np.array([0.3, -0.2, 2.0]), np.array([0.0, 80.0, 0.0])
        x, v = x0.copy(), v0.copy()
        T, h = 1.0, 1e-3
        for _ in range(int(T / h)):
            x, v = fl.rk4(x, v, om, h)
        exact = x0 + v0 * T + 0.5 * np.array([0.0, 0.0, -env.g]) * T ** 2
        out[name] = dict(max_position_error_m=float(np.abs(x - exact).max()), velocity_error=float(np.abs(v - (v0 + np.array([0, 0, -env.g]) * T)).max()))
    res["rigid_flight_vacuum"] = out
    return res


def pressure_table(sy: float) -> dict:
    out = {}
    for name, env in ENVIRONMENTS.items():
        ball = ball_at(env, sy)
        sb = shell_ball(env, ball)
        _, _, info = sb.preloaded_engine(1e-4)
        dp = ball.p_gas - env.p
        Rm = ball.radius - 0.5 * sb.thickness
        out[name] = dict(T_ball_K=env.T_ball, E_GPa=ball.E / 1e9, E_ratio_to_23C=ball.E_ratio, sigma_y_MPa=ball.sigma_y / 1e6, radius_mm=1e3 * ball.radius,
                         wall_mm=1e3 * sb.thickness, p_gas_kPa=ball.p_gas / 1e3, p_amb_Pa=env.p, overpressure_kPa=dp / 1e3,
                         overpressure_after_inflation_kPa=info.get("dp_gauge", 0.0) / 1e3,
                         hoop_formula_MPa=hoop_stress(dp, Rm, sb.thickness) / 1e6, hoop_model_mean_MPa=info.get("hoop_stress_mean", 0.0) / 1e6,
                         hoop_model_range_MPa=[info.get("hoop_stress_min", 0.0) / 1e6, info.get("hoop_stress_max", 0.0) / 1e6],
                         hoop_over_yield=hoop_stress(dp, Rm, sb.thickness) / ball.sigma_y, radial_growth_um=1e6 * info.get("radial_growth", 0.0),
                         mass_gas_mg=1e6 * ball.mass_gas, rho_amb=env.rho, mu_amb=env.mu, sound_speed=env.sound_speed,
                         radiative_cooling_K_per_s=radiative_cooling_rate(env.T_ball) if env.vacuum else None)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calibrate", action="store_true")
    a = ap.parse_args(argv)
    res = {}
    print("ITTF drop with the beer pong yield stress (fit to the video, old model) in the new model:", flush=True)
    res["ittf_old_sigma_y"] = ittf_drop(SIGMA_Y_BEER_PONG)
    print(f"  rebound {1e3 * res['ittf_old_sigma_y']['rebound_m']:.1f} mm (band 240 to 260)", flush=True)
    if a.calibrate or not CAL_FILE.exists():
        print("calibrating sigma_y to the ITTF rebound 250 mm:", flush=True)
        res["calibration"] = calibrate()
    sy = load_sigma_y()
    res["sigma_y_cal_Pa"] = sy
    res["ittf_calibrated"] = ittf_drop(sy)
    res["ittf_mesh"] = {n: {k: ittf_drop(sy, n=n)[k] for k in ("e", "rebound_m", "strain_max")} for n in (8, 14)}
    # the same 2.45 m/s impact on the Moon (drop height scaled by g; vacuum, 101 kPa overpressure of the sealed air) and on Mars (78 kPa, 223 K)
    res["same_impact_moon"] = ittf_drop(sy, "moon", drop=0.305 * 9.81 / ENVIRONMENTS["moon"].g)
    res["same_impact_mars"] = ittf_drop(sy, "mars", drop=0.305 * 9.81 / ENVIRONMENTS["mars"].g)
    res["beer_pong_crosscheck"] = beer_pong_crosscheck(sy)
    res["restitution_vs_speed"] = restitution_curve(sy)
    res["terminal_velocity"] = terminal_velocity()
    res["vacuum"] = vacuum_checks()
    res["pressure"] = pressure_table(sy)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "validation.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != "calibration"}, indent=1, default=float))


if __name__ == "__main__":
    main()
