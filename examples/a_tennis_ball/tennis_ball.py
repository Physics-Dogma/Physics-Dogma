#!/usr/bin/env python
"""Pressurised tennis ball dropped from 1.80 m onto a rigid floor, linear FEM with a reduced order model (ROM by default).

Hollow sphere (outer diameter 6.7 cm, wall 3.3 mm, 57.7 g), T10 small-strain linear FEM on the package's floating-frame dynamic
model (src/grasp/fem_dynamic.py): the state lives in body coordinates, so large rigid motion costs nothing. The internal gas is
linearised (pressure change proportional to the volume change, a soft solid core with the bulk modulus gamma * p_abs). The rigid
floor is the package's Gauss-point penalty contact with Coulomb friction. E comes from the ITF slow compression (80.1 N -> 6.2 mm,
static solves). One stiffness-proportional damping time (270 microseconds) balances the first two recorded rebound heights.
The floor separation speed is computed by the FEM. The ROM (default) is a POD basis of full-model impact runs at other speeds, self-verifying by default:
every control step is checked against the full model and solved again by it when the check fails (src/grasp/adaptive_dynamic.py,
README "Self-verifying reduced model"; --no-adaptive: the pure ROM).
The rigid Panda holds the ball on a 1.40 m stand and opens its fingers; the ball is not touched after the release.

    python examples/a_tennis_ball/tennis_ball.py                  # headless, self-verifying ROM -> results/tennis_ball_rom/
    python examples/a_tennis_ball/tennis_ball.py --no-adaptive    # pure ROM (no check against the full model)
    python examples/a_tennis_ball/tennis_ball.py --full           # full linear FEM (reference): outputs in a temporary folder or --out,
                                                                # its numbers -> results/tennis_ball_rom/reference_full.json
    python examples/a_tennis_ball/tennis_ball.py --interactive    # live window (T: real time / fast, Space: pause, Esc: close)
    python examples/a_tennis_ball/tennis_ball.py --video          # + video_clean.mp4 and video_detailed.mp4
    (the paused nonlinear (neo-Hookean) version: tennis_ball_nonlinear.py, see README.md)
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

from ball_linear import (GAMMA_AD, MASS, NU, P0_GAUGE, PSI, R_OUT, WALL, BallDynamic, adaptive_settings)  # noqa: E402
from linear_drop import G, LinearDrop  # noqa: E402

CAL_FILE = HERE / "calibration_linear.json"
MEASURED_T = {"ball1": [0.87, 0.60, 0.42, 0.23], "ball2": [0.83, 0.57, 0.33, 0.27], "ball3": [0.84, 0.60, 0.36, 0.27]}
MEASURED_E1 = {"ball1": 0.72, "ball2": 0.69, "ball3": 0.69}
MEASURED_E2 = {"ball1": 0.69, "ball2": 0.69, "ball3": 0.71}
DROP_H = 1.80
PEN, SUBS = 20.0, 8


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="examples/a_tennis_ball/tennis_ball.py", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--full", action="store_true", help="full linear FEM instead of the reduced model")
    p.add_argument("--rom-r", type=int, default=None, help="number of POD modes of the ROM (default: calibration file, 40)")
    p.add_argument("--no-adaptive", dest="adaptive", action="store_false",
                   help="pure ROM: no check of the steps against the full model and no fallback (default: self-verifying ROM)")
    p.add_argument("--interactive", action="store_true", help="live window instead of the headless run")
    p.add_argument("--video", "--record", dest="video", action="store_true", help="also record video.mp4 and video_titled.mp4")
    p.add_argument("--states", action="store_true",
                   help="--arm dynamic: video pipeline step 1 only, the state of every control step to <out>/states/ (no drawing)")
    p.add_argument("--render-only", action="store_true", help="redo the video from the saved states (results/<case>/states/): clips and assembly, no physics")
    p.add_argument("--clips", nargs="+", default=["main"], choices=["main", "closeup", "slowmo"],
                   help="with --render-only: the clips to draw again (default: main only, the real-time video; slowmo adds the slow-motion close-up videos)")
    p.add_argument("--E", type=float, default=None, help="Young's modulus [Pa] (default: calibrated, ITF midpoint)")
    p.add_argument("--band", choices=["low", "mid", "high"], default="mid", help="ITF band for E: 4.95 / 6.2 / 7.4 mm at 80.1 N")
    p.add_argument("--beta", type=float, default=None, help="Rayleigh stiffness factor [s] (default: calibrated)")
    p.add_argument("--dt", type=float, default=None, help="control step [s] (default: calibrated)")
    p.add_argument("--impacts", type=int, default=5, help="number of impacts to simulate")
    p.add_argument("--calibration", default=None, help="calibration file (default examples/a_tennis_ball/calibration_linear.json)")
    p.add_argument("--out", default=None, help="output folder (default examples/a_tennis_ball/results/<case>)")
    p.add_argument("--realtime", dest="realtime", action=argparse.BooleanOptionalAction, default=False,
                   help="live window: lock sim time to the wall clock (default: as fast as possible, key T switches)")
    p.add_argument("--arm", choices=["kinematic", "dynamic"], default="kinematic",
                   help="kinematic: the ball starts free at rest, the Panda is drawn only (default); dynamic: the torque-controlled "
                        "Panda holds the ball by pad friction (two-way coupled at 1 ms) and the Franka Hand opens (dynamic_drop.py)")
    p.add_argument("--grip-force", type=float, default=None,
                   help="--arm dynamic: grip force per finger [N] (default: 2 m g / (2 mu), the smallest hold with safety factor 2)")
    p.add_argument("--hold-s", type=float, default=0.5, help="--arm dynamic: hold by friction alone before the release [s]")
    p.add_argument("--coupling", choices=["python", "native"], default="native",
                   help="--arm dynamic: the ball's side of the interface iteration in one native call per iteration (default; "
                        "deferred commit, pad wrench and interface tangent from the ball step's own end state, the ROM; "
                        "the full model takes the Python path) or in Python (the reference), as examples/_common.py")
    args = p.parse_args(argv)
    if args.arm == "dynamic":
        if not args.full and args.adaptive:
            p.error("--arm dynamic couples the arm to the pure ROM (--no-adaptive) or the full model (--full)")
        if args.interactive:
            p.error("--arm dynamic: no live window yet (headless run; --states / --video for the video pipeline)")
    return args


def settings(args) -> dict:
    cal = json.loads(Path(args.calibration or CAL_FILE).read_text())
    band = {"low": "4.95", "mid": "6.2", "high": "7.4"}[args.band]
    E = args.E or (cal["E_band"][band]["E"] if band in cal.get("E_band", {}) else cal["E"])
    return {"E": E, "beta": args.beta if args.beta is not None else cal["beta"], "dt": args.dt or cal.get("dt_rom" if not args.full else "dt", cal["dt"]),
            "n": cal.get("n", 10), "layers": cal.get("layers", 2), "rho_inf": cal.get("rho_inf", 1.0),
            "r": None if args.full else (args.rom_r or cal.get("rom_r", 40)), "e_floor": None, "cal": cal,
            "adaptive": bool(getattr(args, "adaptive", True)) and not args.full}


def make_object(s: dict) -> BallDynamic:
    """The ball of the example; ROM with ``s["adaptive"]``: self-verifying (output the floor force, accepted restitution error
    ``E_TOL_ROM`` per impact, ``ball_linear.adaptive_settings``)."""
    ad = adaptive_settings() if s.get("adaptive") and s["r"] else None
    return BallDynamic(s["E"], s["beta"], n=s["n"], n_layers=s["layers"], dt=s["dt"], rho_inf=s["rho_inf"], penalty_alpha=PEN,
                       impact_substeps=SUBS, rom=s["r"], adaptive=ad)


RESULTS = HERE / "results" / "tennis_ball_rom"      # the one results folder
REFERENCE = RESULTS / "reference_full.json"          # summary of the full-model run (python tennis_ball.py --full), kept next to the ROM results
REFERENCE_SERIES = RESULTS / "reference_full_series.npz"


def case_name(args) -> str:
    return "tennis_ball_rom"


def adaptive_summary(obj) -> dict | None:
    """Numbers of the self-verifying ROM of the run (None: pure ROM or full model)."""
    ad = getattr(obj, "_adaptive", None)
    if ad is None:
        return None
    rec = ad.records
    return {**ad.summary(), "force_tol_rel": ad.s.force_tol_rel, "output_faces": list(ad.s.output_faces),
            "fom_call_steps": [k for k, r in enumerate(rec) if r["fom_called"]],
            "tolerance": "floor-force tolerance de m v_imp / T_c per impact (de = force_tol_rel, T_c 4.5 ms published, "
                         "ball_linear.BallDynamic.impact_force_scale)",
            "bound_note": "local energy-norm bound and floor-force bound of each step (src/grasp/adaptive_dynamic.py); a rigorous "
                          "bound only on the backward-Euler steps without slip ('monotone_steps'); the generalized-alpha impact "
                          "substeps and slipping points make it an estimate"}


def output_dir(args) -> Path:
    """``--out``; else the results folder (ROM run) or a temporary folder (``--full``: its reference numbers are copied to ``REFERENCE``)."""
    if args.out:
        return Path(args.out)
    if args.full:
        import tempfile

        return Path(tempfile.mkdtemp(prefix="tennis_ball_full_"))
    return RESULTS


def model_description(s: dict, obj: BallDynamic, args) -> dict:
    full_dof = int(3 * obj.om.n_nodes)
    return {
        "geometry": {"outer_diameter_m": 2 * R_OUT, "wall_m": WALL, "mass_kg": MASS,
                     "source": "ITF diameter 6.54 to 6.86 cm, mass 56.0 to 59.4 g; wall 3.25 to 3.61 mm (US patent 5593157)",
                     "felt": "folded into the rubber density (uniform rho_shell = (mass - gas mass) / shell volume), not a separate layer",
                     "rho_shell_kg_m3": obj.rho_shell, "mass_check_kg": float(obj.m3.sum() / 3.0)},
        "mesh": {"type": "full ball, T10, shell (%d cell layers) + gas core" % s["layers"], "n_across_diameter": s["n"],
                 "nodes": int(obj.om.n_nodes), "elements": int(obj.om.tets.shape[0]), "dof_full": full_dof,
                 "dof_model": full_dof if args.full else int(s["r"] + 6), "rom_modes": None if args.full else int(s["r"])},
        "material": {"law": "linear small-strain elasticity on the floating-frame dynamic model (src/grasp/fem_dynamic.py)",
                     "E_Pa": s["E"], "nu": NU, "source": "E calibrated: slow compression to 80.1 N gives the ITF forward deformation 0.62 cm "
                     "(band 0.495 to 0.74 cm in calibration_linear.json); nu 0.49"},
        "gas": {"model": "linearised ideal gas: p_gauge change = -gamma p_abs0 dV/V0 through a soft core solid (bulk modulus gamma p_abs0, "
                         "shear modulus 0.2 percent of it); gamma 1.4 in the impact, 1.0 (isothermal) in the plate test",
                "p0_gauge_Pa": P0_GAUGE, "p0_gauge_psi": P0_GAUGE / PSI, "source": "internal gauge pressure 10 to 15 psi, 12 psi chosen",
                "limitation": "no prestress and no pressure-load geometric stiffness (linear model)"},
        "floor": {"model": "rigid plane, Gauss-point penalty and Coulomb friction (src/nonlinear/face_contact.py)", "mu": 0.5,
                  "penalty_alpha": PEN, "impact_substeps": SUBS, "restitution_term": "no contact damping on the rigid floor face",
                  "separation_speed_cap": None},
        "damping": {"model": "Rayleigh stiffness-proportional C = beta K (fixed beta, no mass term)", "beta_s": s["beta"],
                    "source": s["cal"].get("beta_note", "calibration file") if args.beta is None else "command-line override"},
        "integration": {"control_step_s": s["dt"], "scheme": "backward Euler between impacts, generalized-alpha (rho_inf %.2f) with automatic impact substeps"
                        " (fem_dynamic.py)" % s["rho_inf"]},
    }


def summarise(run: LinearDrop, obj: BallDynamic, s: dict, args, desc: dict) -> dict:
    imps = run.impacts
    n = len(imps)
    e = [im["e"] for im in imps]
    contact = [im["t_leave"] - im["t_touch"] for im in imps]
    T = run.flight_times() if hasattr(run, "flight_times") else list(np.diff(run.touch_times()))
    meas = {k: {"T": v, "heights_cm": [100 * G * t * t / 8 for t in v], "e1": MEASURED_E1[k], "e2": MEASURED_E2[k]} for k, v in MEASURED_T.items()}
    sim_t = run.t
    wall = run.wall_step
    return {
        "example": "tennis_ball", "case": case_name(args), "drop_height_m": DROP_H, "model": desc,
        "calibration": {k: s["cal"][k] for k in ("E", "E_band", "beta", "beta_note", "beta_fit_e1_0.70_old", "e_floor", "e_floor_note", "dt_convergence", "rom_check") if k in s["cal"]},
        "restitution_correction": {
            "what": "FEM separation velocity", "e_floor": None, "per_impact": obj.restitution_log},
        "v_in_ms": [im["v_in"] for im in imps], "v_out_ms": [im["v_out"] for im in imps], "e_impacts": e,
        "contact_time_ms": [1e3 * c for c in contact], "peak_force_N": [im["peak"] for im in imps],
        "flight_times_s_touch_to_touch": T, "bounce_height_cm_from_T": [100 * G * t * t / 8 for t in T],
        "bounce_height_cm_com": [100 * im["v_out"] ** 2 / (2 * G) for im in imps], "measured": meas,
        "validation": {"e1_target": 0.70, "e1_model": e[0], "e2_model": e[1] if n > 1 else None, "e1_measured": MEASURED_E1,
                       "e2_measured": MEASURED_E2, "contact_time_published_ms": 4.5,
                       "contact_time_source": "Tadrist and Darbois Texier, arXiv:1708.01282 (2017), Table 2: tennis ball on a rigid surface, mean contact time 4.5 ms, e 0.70"},
        "adaptive": adaptive_summary(obj),
        "performance": {"simulated_time_s": sim_t, "wall_physics_s": wall, "realtime_factor": sim_t / wall, "control_steps": run.steps,
                        "loadavg_end": os.getloadavg()[0], "ncpu": os.cpu_count(), "max_rigid_rotation_deg": run.max_rot,
                        "note": "physics alone (obj.step), no rendering; real-time factor = simulated time / wall time, CPU, "
                                "loadavg_end: 1 min load average at the end of the run, this run included", "native_step": type(obj._native).__name__ if obj._native else None},
    }


def figure(path: Path, run: LinearDrop, summ: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, K = "#0000FF", "k"
    plt.rcParams.update({"font.size": 11})
    fig, ax = plt.subplots(2, 3, figsize=(17, 9), constrained_layout=True)
    for a in ax.ravel():
        for sp in a.spines.values():
            sp.set_color("0.6")
        a.grid(True, color="0.9", lw=0.6)
    t, F, zc = np.array(run.t_series), np.array(run.F_series), np.array(run.zc_series)
    n = len(run.impacts)
    a = ax[0, 0]
    for k, im in enumerate(run.impacts[:2]):
        m = (t >= im["t_touch"] - 2e-3) & (t <= im["t_leave"] + 2e-3)
        a.plot(1e3 * (t[m] - im["t_touch"]), F[m], color=BLUE, ls="-" if k == 0 else "--", lw=1.6,
               label=f"impact {k + 1}: {im['v_in']:.2f} m/s, contact {1e3 * (im['t_leave'] - im['t_touch']):.2f} ms, peak {im['peak']:.0f} N")
    a.axvline(4.5, color=K, lw=1, ls=":")
    a.set_xlabel("time from first touch [ms]"); a.set_ylabel("floor force [N]"); a.legend(frameon=False, fontsize=8)
    a.text(4.6, 5, "published 4.5 ms\n(Tadrist 2017)", fontsize=9)
    ax[0, 1].plot(t, zc, color=BLUE, lw=1.4)
    ax[0, 1].set_xlabel("time since release [s]"); ax[0, 1].set_ylabel("centre height [m]")
    ax[0, 2].plot(t, np.array(run.vc_series), color=BLUE, lw=1.0)
    ax[0, 2].set_xlabel("time since release [s]"); ax[0, 2].set_ylabel("vertical velocity [m/s]")
    idx = np.arange(1, n + 1)
    Tp = summ["flight_times_s_touch_to_touch"]
    iT = np.arange(1, len(Tp) + 1)
    a = ax[1, 0]
    for (name, m), mk in zip(summ["measured"].items(), "osd"):
        a.plot(iT[:len(m["T"])], m["T"][:len(iT)], mk, color=K, ms=7, mfc="none", label=f"measured {name}")
    a.plot(iT, Tp, "-o", color=BLUE, lw=1.6, label="this work")
    a.set_xlabel("flight n (impact n to n+1)"); a.set_ylabel("time of flight T_n [s]"); a.set_xticks(iT); a.legend(frameon=False, fontsize=9)
    a = ax[1, 1]
    for (name, m), mk in zip(summ["measured"].items(), "osd"):
        a.plot(iT[:len(m["T"])], m["heights_cm"][:len(iT)], mk, color=K, ms=7, mfc="none", label=f"measured {name}")
    a.plot(iT, summ["bounce_height_cm_from_T"], "-o", color=BLUE, lw=1.6, label="this work, g T^2/8")
    a.set_xlabel("bounce n"); a.set_ylabel("bounce height [cm]"); a.set_xticks(iT); a.legend(frameon=False, fontsize=9)
    a = ax[1, 2]
    a.plot(idx, summ["e_impacts"], "-o", color=BLUE, lw=1.6, label="this work e_n = v_out / v_in")
    for (name, m), mk in zip(summ["measured"].items(), "osd"):
        a.plot([1, 2], [m["e1"], m["e2"]], mk, color=K, ms=7, mfc="none", label=f"measured {name}")
    a.axhline(0.70, color="0.6", ls=":", lw=1); a.set_ylim(0.4, 0.9)
    a.set_xlabel("impact n"); a.set_ylabel("coefficient of restitution"); a.set_xticks(idx); a.legend(frameon=False, fontsize=9)
    m = summ["model"]
    fig.suptitle(f"Tennis ball drop from 1.80 m, linear FEM ({'full' if m['mesh']['rom_modes'] is None else 'ROM r = %d' % m['mesh']['rom_modes']}), "
                 f"E = {m['material']['E_Pa'] / 1e6:.1f} MPa, beta = {m['damping']['beta_s']:.2e} s (black: measured, 30 fps video)", fontsize=12)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_md(path: Path, s: dict) -> None:
    p, v = s["performance"], s["validation"]
    L = [f"# tennis_ball ({s['case']})", "",
         f"* model: {s['model']['mesh']['type']}, {s['model']['mesh']['dof_model']} DOF" + (f" (ROM of {s['model']['mesh']['dof_full']})" if s['model']['mesh']['rom_modes'] else ""),
         f"* E = {s['model']['material']['E_Pa']:.4g} Pa, beta = {s['model']['damping']['beta_s']:.3g} s, control step {s['model']['integration']['control_step_s']:g} s",
         f"* e_n = {', '.join(f'{x:.3f}' for x in s['e_impacts'])} (e_1 fitted to 0.70; measured e_2 {MEASURED_E2})",
         f"* contact time {', '.join(f'{c:.2f}' for c in s['contact_time_ms'])} ms (published 4.5 ms)",
         f"* flights T_n {', '.join(f'{t:.3f}' for t in s['flight_times_s_touch_to_touch'])} s; measured {MEASURED_T}",
         f"* real-time factor {p['realtime_factor']:.3f} (simulated {p['simulated_time_s']:.2f} s in {p['wall_physics_s']:.1f} s, CPU, load average {p['loadavg_end']:.0f})"]
    ad = s.get("adaptive")
    if ad:
        L.append(f"* self-verifying ROM: {ad['fom_calls']} of {ad['steps']} control steps solved again by the full model, basis "
                 f"{ad['r_offline']} -> {ad['r_final']} modes, accepted restitution error {ad['force_tol_rel']:g} per impact")
    if "rom_vs_full" in s:
        L.append(f"* ROM against the full model: {s['rom_vs_full']}")
    path.write_text("\n".join(L) + "\n")


def video_panel(summ: dict, s: dict) -> dict:
    """Text of the status panel of video_detailed.mp4: what is simulated and the measured simulation speed of the production run (physics alone)."""
    mesh, p = summ["model"]["mesh"], summ["performance"]
    reduced = bool(mesh["rom_modes"])
    return {"object": "tennis ball 57.7 g, 12 psi", "model": "linear FEM, reduced (POD)" if reduced else "linear FEM, full",
            "model_note": f"{mesh['dof_model']} DOF" + (f" (full model {mesh['dof_full']})" if reduced else "") + f", control step {s['dt'] * 1e3:g} ms",
            "material": f"rubber E {s['E'] / 1e6:.1f} MPa, damping beta {s['beta']:.1e} s", "restitution": f"e = {s['e_floor']:.2f}" if s.get("e_floor") else "none",
            "rtf": p["realtime_factor"], "wall_s": p["wall_physics_s"], "loadavg": p.get("loadavg_end"), "n_cpu": os.cpu_count(),
            "rtf_note": f"{'ROM' if reduced else 'full model'}, dt {s['dt'] * 1e3:g} ms (the close-up frames come from a dt 0.1 ms run)"}


def compare_with_full(summ: dict, out: Path) -> None:
    f = REFERENCE
    if not f.exists():
        return
    ref = json.loads(f.read_text())
    n = min(len(ref["e_impacts"]), len(summ["e_impacts"]))
    err = {"e_abs_diff": [abs(a - b) for a, b in zip(summ["e_impacts"][:n], ref["e_impacts"][:n])],
           "contact_ms_diff": [a - b for a, b in zip(summ["contact_time_ms"][:n], ref["contact_time_ms"][:n])],
           "flight_s_diff": [a - b for a, b in zip(summ["flight_times_s_touch_to_touch"], ref["flight_times_s_touch_to_touch"])],
           "bounce_height_cm_diff": [a - b for a, b in zip(summ["bounce_height_cm_from_T"], ref["bounce_height_cm_from_T"])],
           "peak_force_rel_diff": [a / b - 1 for a, b in zip(summ["peak_force_N"][:n], ref["peak_force_N"][:n])],
           "speedup_vs_full_realtime_factor": summ["performance"]["realtime_factor"] / ref["performance"]["realtime_factor"],
           "full_realtime_factor": ref["performance"]["realtime_factor"]}
    summ["rom_vs_full"] = err


def main(argv=None) -> dict:
    args = parse_args(argv)
    s = settings(args)
    t0 = time.perf_counter()
    obj = make_object(s)
    if args.interactive:
        return run_live(obj, s, args)
    if args.render_only:
        from linear_scene import render_from_states

        out = output_dir(args)
        import dynamic_video as dv

        if dv.is_dynamic(out):   # a run with the dynamic arm (dynamic_video.py: the main clip at 1x)
            summ = json.loads((out / "summary.json").read_text())
            summ["video"] = dv.render_from_states(out, obj.om, obj.shell)
            (out / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
            return summ
        summ = json.loads((out / "summary.json").read_text())
        v = render_from_states(out, obj.om, obj.shell, which=tuple(args.clips))
        summ["video"] = {**summ.get("video", {}), **v}
        (out / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
        return summ
    if args.arm == "dynamic":   # the dynamic Panda holds and releases the ball (never writes the kinematic reference files)
        from dynamic_drop import run_dynamic

        if not args.out:
            raise SystemExit("--arm dynamic needs --out")
        return run_dynamic(args, s, obj, model_description, summarise, Path(args.out))
    run = LinearDrop(obj, DROP_H, record=False)
    t_setup = time.perf_counter() - t0
    print(f"[tennis_ball] {'full' if args.full else 'ROM'}: {3 * obj.om.n_nodes if args.full else s['r'] + 6} DOF, E {s['E']:.4g} Pa, beta {s['beta']:.3g} s, dt {s['dt']:g} s (setup {t_setup:.1f} s)", flush=True)
    run.run(args.impacts, progress=lambda r: print(f"\r  t = {r.t:6.3f} s, impacts {len(r.impacts)}", end="", flush=True))
    print()
    desc = model_description(s, obj, args)
    summ = summarise(run, obj, s, args, desc)
    out = output_dir(args)
    out.mkdir(parents=True, exist_ok=True)
    summ["performance"]["wall_setup_s"] = t_setup
    if not args.full:
        compare_with_full(summ, out)
    if args.video:
        from linear_scene import plan_closeup, render_videos

        # the video comes from a second run with a 0.1 ms control step (about 35 frames in a 3.5 ms contact, slow motion x330);
        # the numbers in summary.json are from the run above at the production step
        s_v = dict(s, dt=1e-4)
        obj_v = make_object(s_v)
        # smooth close-up: frames for the camera move and the slow-motion ramp are recorded at the times of the plan, which is made from the
        # contact times of the run above (dense frames cover 2 ms before the contact and 2 ms after the lift-off)
        im0 = run.impacts[0]
        plan = plan_closeup(im0["t_touch"], im0["t_leave"], dt=s_v["dt"], t_hold=0.35)
        run_v = LinearDrop(obj_v, DROP_H, record=True, t_hold=0.35, record_times=plan["record_times"], dense_window=plan["dense_window"])
        run_v.run(args.impacts)
        summ["video_run"] = {"dt_s": 1e-4, "e_impacts": [im["e"] for im in run_v.impacts],
                             "contact_time_ms": [1e3 * (im["t_leave"] - im["t_touch"]) for im in run_v.impacts]}

        t1 = time.perf_counter()
        v = render_videos(run_v, out, obj.om, obj.shell, plan=plan, panel=video_panel(summ, s))
        summ["video"] = {**v, "render_s": time.perf_counter() - t1}
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    write_md(out / "summary.md", summ)
    np.savez_compressed(out / "series.npz", t=run.t_series, force=run.F_series, zc=run.zc_series, vc=run.vc_series)
    if args.full:   # the reference numbers of the ROM comparison live in the one results folder
        import shutil

        RESULTS.mkdir(parents=True, exist_ok=True)
        shutil.copy(out / "summary.json", REFERENCE)
        shutil.copy(out / "series.npz", REFERENCE_SERIES)
    figure(out / "validation.png", run, summ)
    print(f"[tennis_ball] e = {[round(x, 3) for x in summ['e_impacts']]}, contact {[round(x, 2) for x in summ['contact_time_ms']]} ms, "
          f"T = {[round(x, 3) for x in summ['flight_times_s_touch_to_touch']]} s, real-time factor {summ['performance']['realtime_factor']:.3f} -> {out}")
    return summ


def run_live(obj, s: dict, args) -> dict:
    from src.grasp.object_view import BackgroundStepper
    from src.grasp.panda_demo import run_interactive
    from src.rendering.status_panel import Cell, Row, StatusPanel

    from linear_scene import OPEN_JOINT, LinearScene

    run = LinearDrop(obj, DROP_H, record=False)
    run.n_target = args.impacts
    scene = LinearScene(obj.om, obj.shell)
    stepper = BackgroundStepper(run)
    panel = StatusPanel("Robotics simulator")

    def frame_fn(st):
        return scene.frame(st.sim.obj.world_positions(), OPEN_JOINT)

    def rows_fn(st):
        r = st.sim
        rows = [Row("Time", [Cell(f"{r.t:.4f} s")]), Row("Phase", [Cell(r.phase)]),
                Row("Ball", [Cell(f"tennis ball {MASS * 1e3:.1f} g, 6.7 cm, wall 3.3 mm")], rule=True),
                Row("Model", [Cell("linear FEM, " + ("full" if not obj.reduced else f"ROM r = {s['r']}"))],
                    note=f"{3 * obj.om.n_nodes if not obj.reduced else s['r'] + 6} DOF, E {s['E'] / 1e6:.1f} MPa"),
                Row("Height", [Cell(f"{max(float(obj.frame_p[2]) - R_OUT, 0.0):.3f} m")])]
        for k, im in enumerate(r.impacts):
            rows.append(Row(f"Impact {k + 1}", [Cell(f"e = {im['e']:.3f}"), Cell(f"{1e3 * (im['t_leave'] - im['t_touch']):.1f} ms")], rule=(k == 0)))
        return rows

    run_interactive(stepper, scene.rend, args, {"label": "tennis ball"}, view=scene.camera_overview(), title="Robotics simulator",
                    live_kw={"frame_fn": frame_fn, "rows_fn": rows_fn, "panel": panel, "column_titles": None}, keep_open=True)
    stepper.join()
    return {"impacts": len(run.impacts)}


if __name__ == "__main__":
    main()
