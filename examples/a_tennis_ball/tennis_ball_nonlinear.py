#!/usr/bin/env python
"""Pressurised tennis ball dropped from 1.80 m onto a rigid floor: hollow neo-Hookean shell, ideal-gas pressure, bounces.

The rigid Franka Panda holds the ball in its hand on a 1.40 m stand and opens the fingers; the ball falls 1.80 m (lowest point to
floor, no air drag) and bounces. Each impact is simulated with the full nonlinear FEM model (hollow sphere, outer diameter 6.7 cm,
wall 3.3 mm, 57.7 g, T10 neo-Hookean Total Lagrangian, quarter model, follower ideal-gas pressure, frictional penalty floor,
Rayleigh damping, Newmark with 0.05 ms steps); the flights between impacts are rigid ballistic motion of the centre of mass with the
shell state carried over (shell vibration after each impact is integrated by the full model for 60 ms at a coarse step).
E is calibrated on the ITF slow compression (80.1 N -> 0.62 cm) and one damping factor on e_1 = 0.70 (see README.md);
the second impact, the contact time and the flight times T1 to T4 are predictions.

    python examples/a_tennis_ball/tennis_ball.py                  # headless run -> a temporary folder (or --out): summary.json, summary.md, figure
    python examples/a_tennis_ball/tennis_ball.py --interactive    # live window (T: real time / fast, Space: pause, Esc: close)
    python examples/a_tennis_ball/tennis_ball.py --video          # + video.mp4 (story) and video_titled.mp4
    python examples/a_tennis_ball/tennis_ball.py --calibrate      # redo the calibration (about an hour), writes calibration.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import numpy as np  # noqa: E402

from ball_drop import DropSimulation  # noqa: E402
from ball_model import (G, MASS, MU_FLOOR, NU, P0_GAUGE, PSI, R_OUT, WALL, Ball, shell_mesh)  # noqa: E402

CAL_FILE = HERE / "calibration.json"

# measured by the user from 30 fps video: times of flight between successive impacts [s] (+- 1/30 s)
MEASURED_T = {"ball1": [0.87, 0.60, 0.42, 0.23], "ball2": [0.83, 0.57, 0.33, 0.27], "ball3": [0.84, 0.60, 0.36, 0.27]}
MEASURED_E1 = {"ball1": 0.72, "ball2": 0.69, "ball3": 0.69}
MEASURED_E2 = {"ball1": 0.69, "ball2": 0.69, "ball3": 0.71}
DROP_H = 1.80


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="examples/a_tennis_ball/tennis_ball.py", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--interactive", action="store_true", help="live window instead of the headless run")
    p.add_argument("--video", "--record", dest="video", action="store_true", help="also record video.mp4 and video_titled.mp4")
    p.add_argument("--calibrate", action="store_true", help="redo the calibration of E and the damping (slow), then run")
    p.add_argument("--E", type=float, default=None, help="Young's modulus [Pa] (default: calibrated, midpoint of the ITF band)")
    p.add_argument("--band", choices=["low", "mid", "high"], default="mid",
                   help="ITF deformation band used for E: low = 0.495 cm, mid = 0.62 cm, high = 0.74 cm (damping stays as calibrated)")
    p.add_argument("--beta", type=float, default=None, help="Rayleigh stiffness factor [s] (default: calibrated)")
    p.add_argument("--dt", type=float, default=None, help="time step of the impacts [s] (default: calibrated, 5e-5)")
    p.add_argument("--calibration", default=None, help="calibration file (default examples/a_tennis_ball/calibration.json)")
    p.add_argument("--impacts", type=int, default=4, help="number of impacts simulated with the FEM model")
    p.add_argument("--out", default=None, help="output folder (default: a temporary folder)")
    p.add_argument("--realtime", dest="realtime", action=argparse.BooleanOptionalAction, default=False,
                   help="live window: lock sim time to the wall clock (default: as fast as possible, key T switches)")
    return p.parse_args(argv)


def load_calibration(path=None) -> dict:
    global CAL_FILE
    if path:
        CAL_FILE = Path(path)
    if not CAL_FILE.exists():
        raise SystemExit("calibration.json is missing: run with --calibrate (or python examples/a_tennis_ball/calibrate.py)")
    return json.loads(CAL_FILE.read_text())


def model_description(cal: dict, E: float, beta: float, ball: Ball) -> dict:
    """Every model choice with its source (also in README.md)."""
    return {
        "geometry": {"outer_diameter_m": 2 * R_OUT, "wall_m": WALL, "mass_kg": MASS,
                     "source": "ITF diameter 6.54 to 6.86 cm, mass 56.0 to 59.4 g; wall 3.25 to 3.61 mm (US patent 5593157)",
                     "felt": "folded into the density (uniform rho = mass / rubber volume), not a separate layer"},
        "mesh": {"type": "quarter cubed-sphere shell, T10", "n_across_diameter": cal["n"], "layers_through_wall": cal["layers"],
                 "nodes": ball.n_nodes, "elements": int(ball.mesh.tets.shape[0]), "dof_quarter_model": ball.n_dof,
                 "dof_free": int(ball._free_dyn.sum()), "equivalent_dof_full_ball": 4 * ball.n_dof,
                 "reference_outer_radius_m": ball.r_out0, "reference_inner_radius_m": ball.r_in0,
                 "density_kg_m3": ball.rho, "total_mass_check_kg": float(4 * ball.m_node.sum())},
        "material": {"law": "compressible neo-Hookean, Total Lagrangian, mean dilatation (src/nonlinear)", "E_Pa": E, "nu": NU,
                     "source": "E calibrated on the ITF compression to 80.1 N; nu 0.49 (near incompressible rubber, as the package's materials)"},
        "gas": {"model": "ideal gas, p_abs = p_abs0 (V0/V)^1.4 during the impact (adiabatic), follower pressure on the inner surface",
                "p0_gauge_Pa": P0_GAUGE, "p0_gauge_psi": P0_GAUGE / PSI, "atmosphere_Pa": 101325.0,
                "source": "internal gauge pressure 10 to 15 psi (69 to 103 kPa), 12 psi chosen; isothermal (gamma 1) in the slow compression"},
        "floor": {"model": "rigid plane, Gauss-point penalty (src/nonlinear/face_contact.py), Coulomb friction", "mu": MU_FLOOR,
                  "penalty_Pa_per_m": ball.eps_n, "restitution_term": "none (undamped normal law; damping is in the material)"},
        "damping": {"model": "Rayleigh stiffness-proportional C = beta K(inflated state), no mass-proportional term",
                    "beta_s": beta, "source": "one parameter fitted to e_1 = 0.70 at 5.94 m/s"},
        "integration": {"scheme": "Newmark, gamma = %.2f (beta_N = (gamma+1/2)^2/4), chord Newton" % cal["gamma"], "dt_impact_s": cal["dt"],
                        "dt_vibration_s": 5e-4, "vibration_duration_s": 0.06,
                        "flights": "rigid ballistic centre of mass, shell state carried over (frozen after 60 ms of full-model vibration)"},
    }


def run_drop(args, cal: dict, record: bool, log=print) -> tuple[DropSimulation, Ball, dict]:
    E = args.E if args.E is not None else {"low": cal["E_band"]["4.95"]["E"], "mid": cal["E"],
                                           "high": cal["E_band"]["7.4"]["E"]}[args.band] if "E_band" in cal else cal["E"]
    beta = args.beta if args.beta is not None else cal["beta"]
    dt = args.dt if args.dt is not None else cal["dt"]
    t0 = time.perf_counter()
    mesh = shell_mesh(cal["n"], cal["layers"])
    ball = Ball(E=E, beta=beta, n=cal["n"], n_layers=cal["layers"], mesh=mesh)
    t_setup = time.perf_counter() - t0
    log(f"[tennis_ball] quarter model {ball.n_dof} DOF ({ball.n_nodes} nodes, {ball.mesh.tets.shape[0]} T10), E {E:.4g} Pa, "
        f"beta {beta:.3g} s, dt {dt:g} s (setup {t_setup:.1f} s)")
    sim = DropSimulation(ball, dt=dt, gamma=cal["gamma"], n_impacts=args.impacts, record=record)
    last = {"k": -1}

    def progress(s):
        k = len(s.impacts)
        if s.phase == "impact":
            print(f"\r  t = {s.t:6.4f} s  impact {k + 1}  step {s._imp.steps}  F {s._imp.hist['force'][-1]:7.1f} N", end="", flush=True)

    t1 = time.perf_counter()
    load0 = os.getloadavg()[0]
    sim.run(progress=progress)
    wall = time.perf_counter() - t1
    print()
    info = {"wall_run_s": wall, "wall_setup_s": t_setup, "loadavg_start": load0, "loadavg_end": os.getloadavg()[0], "E": E, "beta": beta,
            "dt": dt, "ncpu": os.cpu_count()}
    return sim, ball, info


def results(sim: DropSimulation, ball: Ball, info: dict, cal: dict, desc: dict) -> dict:
    imps = sim.impacts
    v_in = [r.v_in for r in imps]
    v_out = [r.v_out for r in imps]
    e = [r.e for r in imps]
    contact = [r.contact_time for r in imps]
    flight_pred = [contact[k] + 2 * v_out[k] / G for k in range(len(imps))]       # touch to touch of the next impact
    T_sim = sim.flight_times()                                                      # from the simulated touch times
    heights_com = [v ** 2 / (2 * G) for v in v_out]
    heights_T = [G * T ** 2 / 8 for T in flight_pred]                               # the video measure
    meas = {}
    for name, T in MEASURED_T.items():
        meas[name] = {"T": T, "heights_cm": [100 * G * t * t / 8 for t in T], "e_n_from_T": [T[0] / (2 * np.sqrt(2 * G * DROP_H) / G)]
                      + [T[i] / T[i - 1] for i in range(1, len(T))], "e1": MEASURED_E1[name], "e2": MEASURED_E2[name]}
    sim_t = float(sim.t)
    wall = info["wall_run_s"]
    dof = ball.n_dof
    summ = {
        "example": "tennis_ball", "case": case_name(info), "drop_height_m": DROP_H, "impact_speed_ms": v_in[0],
        "model": desc,
        "calibration": {k: cal[k] for k in ("E", "beta", "E_band", "beta_fit", "dt_convergence", "n", "layers", "dt", "gamma") if k in cal},
        "e_impacts": e, "v_in_ms": v_in, "v_out_ms": v_out, "contact_time_ms": [1e3 * c for c in contact],
        "peak_force_N": [float(r.force.max()) for r in imps],
        "max_flattening_mm": [1e3 * float(r.flat.max()) for r in imps],
        "flight_times_s_pred_touch_to_touch": flight_pred, "flight_times_s_from_run": T_sim,
        "bounce_height_cm_from_T": [100 * h for h in heights_T], "bounce_height_cm_com": [100 * h for h in heights_com],
        "measured": meas,
        "validation": {
            "e1_target": 0.70, "e1_model": e[0], "e2_model": e[1] if len(e) > 1 else None,
            "e2_measured": MEASURED_E2, "e1_measured": MEASURED_E1,
            "contact_time_published_ms": 4.5, "contact_time_model_first_ms": 1e3 * contact[0],
            "contact_time_source": "Tadrist and Darbois Texier, arXiv:1708.01282 (2017), Table 2: tennis ball, rigid surface, mean contact time 4.5 ms, e 0.70",
        },
        "vibration_after_impact_rel_KE_J": sim.wall.get("vibrate_ke", []),
        "performance": {"simulated_time_s": sim_t, "wall_run_s": wall, "realtime_factor": sim_t / wall,
                        "wall_impact_s": sim.wall["impact"], "wall_vibrate_s": sim.wall["vibrate"], "wall_other_s": sim.wall["other"],
                        "simulated_impact_time_s": float(sum(r.t_leave for r in imps)),
                        "realtime_factor_impacts_only": float(sum(r.t[-1] for r in imps)) / sim.wall["impact"],
                        "wall_per_step_impact_s": sim.wall["impact"] / max(sum(r.steps for r in imps), 1),
                        "steps_impact": int(sum(r.steps for r in imps)), "newton_iterations": int(sum(r.newton for r in imps)),
                        "dof_quarter_model": dof, "loadavg_start": info["loadavg_start"], "loadavg_end": info["loadavg_end"],
                        "cpu": f"{info['ncpu']} logical CPUs, single-threaded SuperLU/NumPy (CPU, no GPU)",
                        "note": "physics alone, no rendering; real time factor = simulated time / wall time (< 1 means slower than real time)"},
    }
    return summ


DROP_H_V = None
DROP_H = 1.80


def case_name(info: dict) -> str:
    return "tennis_ball_fem"


def figure(path: Path, sim: DropSimulation, summ: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, K = "#0000FF", "k"
    plt.rcParams.update({"font.size": 11})
    fig, ax = plt.subplots(2, 3, figsize=(17, 9), constrained_layout=True)
    for a in ax.ravel():
        for s in a.spines.values():
            s.set_color("0.6")
        a.grid(True, color="0.9", lw=0.6)
    imps = sim.impacts
    a = ax[0, 0]
    for k, r in enumerate(imps[:2]):
        a.plot(1e3 * r.t, r.force, lw=1.6, color=BLUE, ls="-" if k == 0 else "--",
               label=f"impact {k + 1}: {r.v_in:.2f} m/s, contact {1e3 * r.contact_time:.2f} ms, peak {r.force.max():.0f} N")
    a.axvline(4.5, color=K, lw=1, ls=":")
    a.text(4.6, 0.02 * a.get_ylim()[1], "published 4.5 ms\n(Tadrist 2017)", fontsize=9)
    a.set_xlabel("time since the start of the impact run [ms]"); a.set_ylabel("floor force on the ball [N]")
    a.legend(frameon=False, fontsize=8)
    a = ax[0, 1]
    for k, r in enumerate(imps[:2]):
        a.plot(1e3 * r.t, 1e3 * r.flat, lw=1.6, color=BLUE, ls="-" if k == 0 else "--", label=f"impact {k + 1}")
    a.set_xlabel("time [ms]"); a.set_ylabel("approach of the centre of mass after touch [mm]"); a.legend(frameon=False)
    a = ax[0, 2]
    t, z = np.array(sim.history).T if len(sim.history) else (np.zeros(0), np.zeros(0))
    a.plot(t, z - (-1.4 + R_OUT), color=BLUE, lw=1.6, label="this work (centre of mass)")
    a.set_xlabel("time since the start [s]"); a.set_ylabel("COM height above its resting height [m]"); a.legend(frameon=False)
    a = ax[1, 0]
    n = len(imps)
    idx = np.arange(1, n + 1)
    for (name, m), mk in zip(summ["measured"].items(), "osd"):
        a.plot(idx, m["T"][:n], mk, color=K, ms=7, mfc="none", label=f"measured {name}")
    a.plot(idx, summ["flight_times_s_pred_touch_to_touch"], "-o", color=BLUE, lw=1.6, label="this work")
    a.fill_between(idx, np.array(summ["flight_times_s_pred_touch_to_touch"]) - 1 / 30, np.array(summ["flight_times_s_pred_touch_to_touch"]) + 1 / 30, color=BLUE, alpha=0.1, lw=0)
    a.set_xlabel("flight n (between impact n and n+1)"); a.set_ylabel("time of flight T_n [s]"); a.set_xticks(idx); a.legend(frameon=False, fontsize=9)
    a = ax[1, 1]
    for (name, m), mk in zip(summ["measured"].items(), "osd"):
        a.plot(idx, m["heights_cm"][:n], mk, color=K, ms=7, mfc="none", label=f"measured {name}")
    a.plot(idx, summ["bounce_height_cm_from_T"], "-o", color=BLUE, lw=1.6, label="this work, g T^2/8")
    a.plot(idx, summ["bounce_height_cm_com"], "--", color=BLUE, lw=1.2, label="this work, v_out^2/2g")
    a.set_xlabel("bounce n"); a.set_ylabel("bounce height [cm]"); a.set_xticks(idx); a.legend(frameon=False, fontsize=9)
    a = ax[1, 2]
    a.plot(idx, summ["e_impacts"], "-o", color=BLUE, lw=1.6, label="this work e_n = v_out / v_in")
    for (name, m), mk in zip(summ["measured"].items(), "osd"):
        a.plot([1, 2], [m["e1"], m["e2"]], mk, color=K, ms=7, mfc="none", label=f"measured {name}")
    a.axhline(0.70, color="0.6", ls=":", lw=1)
    a.set_ylim(0.5, 0.9)
    a.set_xlabel("impact n"); a.set_ylabel("coefficient of restitution"); a.set_xticks(idx); a.legend(frameon=False, fontsize=9)
    E = summ["model"]["material"]["E_Pa"]
    fig.suptitle(f"Tennis ball drop from 1.80 m: FEM hollow shell, E = {E / 1e6:.1f} MPa, beta = {summ['model']['damping']['beta_s']:.2e} s, "
                 f"12 psi, 57.7 g (black: measured from 30 fps video, +-1/30 s)", fontsize=12)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_summary_md(path: Path, s: dict) -> None:
    v = s["validation"]
    perf = s["performance"]
    L = ["# tennis_ball: pressurised tennis ball dropped from 1.80 m", "",
         f"* model: {s['model']['mesh']['type']}, {s['model']['mesh']['dof_quarter_model']} DOF quarter model "
         f"({s['model']['mesh']['equivalent_dof_full_ball']} for the full ball), E = {s['model']['material']['E_Pa']:.4g} Pa, nu {NU}, "
         f"beta = {s['model']['damping']['beta_s']:.3g} s, gas 12 psi gauge adiabatic 1.4, mu {MU_FLOOR}, dt {s['model']['integration']['dt_impact_s']:g} s",
         f"* e_1 = {s['e_impacts'][0]:.4f} (target 0.70), e_2 = {s['e_impacts'][1]:.4f} (not fitted; measured {MEASURED_E2})" if len(s['e_impacts']) > 1 else "",
         f"* contact time {', '.join(f'{c:.2f}' for c in s['contact_time_ms'])} ms (published 4.5 ms)",
         f"* flights T1..T4 predicted {', '.join(f'{t:.3f}' for t in s['flight_times_s_pred_touch_to_touch'])} s; measured {MEASURED_T}",
         f"* bounce heights (g T^2/8) {', '.join(f'{h:.0f}' for h in s['bounce_height_cm_from_T'])} cm",
         f"* performance (CPU, load average {perf['loadavg_start']:.1f} at start): simulated {perf['simulated_time_s']:.2f} s in "
         f"{perf['wall_run_s']:.0f} s = {perf['realtime_factor']:.4f} x real time (impacts alone {perf['realtime_factor_impacts_only']:.5f} x)"]
    path.write_text("\n".join(l for l in L if l) + "\n")


def main(argv=None) -> dict:
    args = parse_args(argv)
    if args.calibrate:
        import calibrate

        sys.argv = ["calibrate.py"]
        calibrate.main()
    cal = load_calibration(args.calibration)
    if args.interactive:
        return run_live(args, cal)
    sim, ball, info = run_drop(args, cal, record=args.video)
    desc = model_description(cal, info["E"], info["beta"], ball)
    summ = results(sim, ball, info, cal, desc)
    if args.out:
        out = Path(args.out)
    else:   # no permanent results folder for this version (the only one is results/tennis_ball_rom/): a temporary one, printed at the end
        import tempfile

        out = Path(tempfile.mkdtemp(prefix="tennis_ball_nonlinear_"))
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "impacts.npz", **{f"impact{k + 1}_{n}": getattr(r, n) for k, r in enumerate(sim.impacts)
                                              for n in ("t", "force", "com_z", "com_v", "penetration", "pressure", "flat")})
    if args.video:
        from ball_video import render_videos

        mesh = summ["model"]["mesh"]
        perf = summ["performance"]
        sub = (f"{mesh['dof_quarter_model']} DOF (quarter model of {mesh['equivalent_dof_full_ball']})  |  "
               f"{perf['realtime_factor']:.4f}x real time ({perf['wall_run_s']:.0f} s for {perf['simulated_time_s']:.2f} s, CPU, dt {info['dt'] * 1e3:g} ms)")
        t0 = time.perf_counter()
        vinfo = render_videos(sim, out, title="This work (Robotics_simulator): tennis ball", subtitle=sub,
                              case="Tennis ball, 57.7 g, 12 psi, E %.0f MPa, drop 1.80 m, mu 0.5" % (info["E"] / 1e6))
        summ["video"] = {**vinfo, "render_s": time.perf_counter() - t0}
        print(f"  videos -> {out} ({vinfo}, render {time.perf_counter() - t0:.0f} s)")
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    write_summary_md(out / "summary.md", summ)
    figure(out / "validation.png", sim, summ)
    print(f"[tennis_ball] e = {[round(x, 3) for x in summ['e_impacts']]}, contact {[round(x, 2) for x in summ['contact_time_ms']]} ms, "
          f"T = {[round(x, 3) for x in summ['flight_times_s_pred_touch_to_touch']]} s, "
          f"real-time factor {summ['performance']['realtime_factor']:.4f} -> {out}")
    return summ


def run_live(args, cal: dict) -> dict:
    """Live window: the physics runs on a worker thread (the impacts are far slower than real time), the window draws the state."""
    from src.grasp.object_view import BackgroundStepper
    from src.grasp.panda_demo import run_interactive
    from src.rendering.status_panel import Cell, Row, StatusPanel
    from ball_scene import DropScene, ensure_ffmpeg  # noqa: F401

    sim, ball, info = None, None, None
    E = args.E or cal["E"]
    beta = args.beta if args.beta is not None else cal["beta"]
    ball = Ball(E=E, beta=beta, n=cal["n"], n_layers=cal["layers"])
    sim = DropSimulation(ball, dt=args.dt or cal["dt"], gamma=cal["gamma"], n_impacts=args.impacts)
    scene = DropScene(ball.mesh)
    stepper = BackgroundStepper(sim)
    panel = StatusPanel("Robotics simulator")

    def frame_fn(st):
        x, opening = st.sim.render_state()
        return scene.frame(x, opening)

    def rows_fn(st):
        s = st.sim
        r = [Row("Time", [Cell(f"{s.t:.4f} s")]), Row("Phase", [Cell(s.phase)]),
             Row("Ball", [Cell(f"tennis ball {MASS * 1e3:.1f} g, 6.7 cm, wall 3.3 mm")], rule=True),
             Row("Model", [Cell("hollow T10 neo-Hookean + gas")], note=f"{ball.n_dof} DOF (quarter), E {E / 1e6:.1f} MPa"),
             Row("Height", [Cell(f"{max(s.zc - (-1.4) - R_OUT, 0.0):.3f} m")])]
        for k, res in enumerate(s.impacts):
            r.append(Row(f"Impact {k + 1}", [Cell(f"e = {res.e:.3f}"), Cell(f"{1e3 * res.contact_time:.1f} ms")], rule=(k == 0)))
        return r

    run_interactive(stepper, scene.rend, args, {"label": "tennis ball"}, view=scene.camera_overview(), title="Robotics simulator",
                    live_kw={"frame_fn": frame_fn, "rows_fn": rows_fn, "panel": panel, "column_titles": None}, keep_open=True)
    stepper.join()
    return {"impacts": len(sim.impacts)}


if __name__ == "__main__":
    main()
