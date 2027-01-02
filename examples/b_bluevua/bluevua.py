#!/usr/bin/env python
"""Countertop RO water purifier (Bluevua ROPOT, white model) fills its carafe from the raw-water tank (free-surface LBM).

The Panda presses the round start button on the front panel; the pump draws water out of the raw-water tank
(translucent, on the right behind the carafe recess) at 1700 ml per 330 s (0.309 L/min), the water travels through the four filter
cartridges (drawn: a tube with the water moving along it at the speed set by the flow rate and the tube cross-section;
there is NO purification physics) and leaves the nozzle: a jet through the 10 mm lid hole falls into the glass carafe
until its MAX line (1700 ml, 179 mm, 330 s). The housing is drawn translucent (X-ray) so that the line shows.

Engine: D3Q19 lattice Boltzmann, TRT collision with a Smagorinsky eddy viscosity, free surface by mass tracking
(``src/lbm``), two separate lattices coupled only by the transferred volume: the raw-water tank (a mass sink port at
its bottom, ``Q``) and the carafe (a mass source port in the lid hole, ``Q`` delayed by the transit time of the line).
Each lattice has its own time step (the tank's from the compressibility limit of its water column, the carafe's from the
Mach limit of the jet, 2.2 m/s at the empty floor). The ports are velocity bounce-back wall cells (C++ reference engine
and Warp, same results to float32 round-off; not in the Taichi engine). CAD: ``examples/b_bluevua/cad`` (run
``make_jar_cad.py`` to regenerate it).

    python examples/b_bluevua/bluevua.py                      # headless, default 5 mm lattice -> examples/b_bluevua/results/fill_5mm/
    python examples/b_bluevua/bluevua.py --video              # states, clips, video_clean.mp4 and video_detailed.mp4
    python examples/b_bluevua/bluevua.py --dx 0.002           # finer reference (2 mm)
    python examples/b_bluevua/bluevua.py --interactive        # live window (T: real time / fast, Space: pause, Esc: close)
    python examples/b_bluevua/bluevua.py --backend cpu        # C++ engine instead of Warp
    python examples/b_bluevua/bluevua.py --arm dynamic        # the torque-controlled dynamic Panda presses the button
                                                            # (rigid contact, force-guarded press; src/grasp/purifier_dynamic.py)

The fall in air is not simulated: a stream a few cells wide does not hold together in the free-surface LBM (see
``examples/b_bluevua/README.md``). The water leaves the nozzle tip (8 mm bore, 0.56 m/s) as an analytic ballistic stream (free fall,
diameter d = d0 sqrt(v0 / v) by continuity, straight on the axis, drawn as a smooth tapered tube down to the water surface) that carries
exactly ``Q``. The carafe lattice covers only the pool and a gap of 15 to 40 mm above it; its top wall layer holds a one-cell source port
(the virtual nozzle, 1.13 m/s at 5 mm cells, exactly ``Q``) and the lattice is rebuilt higher (fields copied, volume kept) as the water rises.
"""

from __future__ import annotations

import sys as _sys
import time
from pathlib import Path as _Path

import numpy as np

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # shared helpers in examples/
import _material_common as _mc
from _material_common import base_parser, beside_panel, default_threads, run_live, write_outputs

from src.grasp.purifier_scene import PurifierSettings, PurifierSim
from src.rendering.scene_renderer import FreeCamera

HERE = _Path(__file__).resolve().parent
BADGES = {"idle": (96, 106, 120), "approach": (47, 125, 225), "press": (232, 128, 32), "retreat": (130, 96, 230),
          "transit": (64, 138, 156), "fill": (34, 166, 110), "settle": (96, 106, 120), "done": (96, 106, 120)}


def make_sim(args) -> PurifierSim:
    backend = args.backend
    if backend in (None, "auto"):
        from src.native.backends import warp_available

        backend = "warp" if warp_available() else "cpu"  # Taichi LBM does not support ports
    s = PurifierSettings(dx=args.dx, dx_tank=args.dx_tank, fps=args.fps, flow_lpm=args.flow, threads=args.threads or default_threads(),
                         backend=backend, smagorinsky=args.smagorinsky)
    if getattr(args, "arm", "kinematic") == "dynamic":   # the dynamic arm presses the button (the water is the same)
        from src.grasp.purifier_dynamic import DynamicPurifierSim, PressSettings

        return DynamicPurifierSim(s, PressSettings(arm_dt=args.arm_dt))
    return PurifierSim(s)


def camera(sim) -> FreeCamera:
    """From the front right and far back (a narrow field of view), so that the whole Panda pressing the button, the handle in profile beside
    the glass, the line, the carafe and the tank water show."""
    return FreeCamera(lookat=np.array([0.5, -0.02, 0.30]), distance=2.2, azimuth=34.0, elevation=-10.0, fovy=28.0)


def make_renderer(backend=None):
    from src.rendering.scene_renderer import PandaSceneLayout, PandaSceneRenderer

    layout = PandaSceneLayout(pedestal_height=0.0, colormap="white_red", table_center=(0.5, 0.0, -0.02),
                              table_size=(1.4, 0.8, 0.04))
    return PandaSceneRenderer(None, layout, panda_fingers=True, backend=backend)


def rows(sim: PurifierSim, frame) -> list:
    from src.rendering.status_panel import DIM_RGB, Cell, Row

    L = sim.log
    d = sim.describe()
    ph = sim.phase
    return [Row("Time", [Cell(f"{sim.t:.1f} s")]),
            Row("Action", [Cell(ph.capitalize(), badge=BADGES.get(ph, BADGES["idle"]))]),
            Row("Flow", [Cell(f"{60e3 * L['Q_src'][-1]:.2f} L/min"), Cell(f"tank {60e3 * L['Q_sink'][-1]:.2f}", DIM_RGB, font="small")],
                note="carafe inlet, pump outlet", rule=True),
            Row("Carafe", [Cell(f"{1e6 * L['V_carafe'][-1]:.0f} ml"), Cell(f"level {1e3 * L['level_carafe'][-1]:.0f} mm", DIM_RGB, font="small")],
                note=f"MAX {sim.settings.max_ml:.0f} ml at {1e3 * sim.level_max:.0f} mm"),
            Row("Tank", [Cell(f"{1e6 * L['V_tank'][-1]:.0f} ml"), Cell(f"level {1e3 * L['level_tank'][-1]:.0f} mm", DIM_RGB, font="small")]),
            Row("Model", [Cell("LBM D3Q19, free surface")],
                note=f"dx {1e3 * sim.settings.dx:g} mm (tank {1e3 * sim.settings.dx_tank:g}) · {d['cells_total']} cells (carafe {'×'.join(map(str, d['cells_carafe']))}, "
                     f"tank {'×'.join(map(str, d['cells_tank']))})", rule=True),
            Row("Backend", [Cell(d["backend_label"])]),
            Row("Mass change", [Cell(f"{100.0 * L['mass_total_rel'][-1]:+.3f} %")], note="tank + carafe + line")]


def fit_rate(t, y, t0, t1):
    m = (t >= t0) & (t <= t1)
    return float(np.polyfit(t[m], y[m], 1)[0]) if m.sum() > 2 else float("nan")


def summary(sim: PurifierSim) -> dict:
    L = sim.arrays()
    t = L["t"]
    Q = sim.Q
    t_a, t_b = sim.t_src + 5.0, sim.t_stop_actual() + sim.transit - 1.0    # source flowing, the jet settled
    on = (t > sim.t_src + 0.5) & (t < sim.t_stop_actual() + sim.transit - 0.5)
    sink_on = (t > sim.t_pump + 0.5) & (t < sim.t_stop_actual() - 0.5)
    act = (t > sim.t_pump) & (t <= t[-1])           # the physics runs (tank, then carafe too)
    wall = np.asarray(L["wall_s"])
    ph = np.asarray(L["phase"])
    run = wall > 0
    d = sim.describe()
    rate = fit_rate(t, L["level_carafe"], t_a, t_b)
    n_run = int(run.sum())
    out = {
        "system": "RO purifier (Bluevua ROPOT, white), raw-water tank -> carafe through the lid hole; water 20 C",
        "flow_set_L_min": sim.settings.flow_lpm, "carafe_final_ml": 1e6 * float(L["V_carafe"][-1]),
        "tank_initial_ml": 1e6 * sim.V_tank0, "tank_final_ml": 1e6 * float(L["V_tank"][-1]),
        "drawn_ml": 1e6 * sim.drawn, "pump_on_s": sim.t_stop_actual() - sim.t_pump,
        "transit_s": sim.transit, "line_length_m": sim.L_line, "tube_speed_m_s": sim.v_tube,
        "level_final_mm": 1e3 * float(L["level_carafe"][-1]), "level_max_expected_mm": 1e3 * sim.level_max,
        "level_rise_mm_s_expected": 1e3 * Q / sim.A_in, "level_rise_mm_s_measured": 1e3 * rate,
        "level_rise_window_s": [t_a, t_b],
        "Q_sink_mean_L_min": 6e4 * float(np.mean(np.asarray(L["Q_sink"])[sink_on])),
        "Q_source_mean_L_min": 6e4 * float(np.mean(np.asarray(L["Q_src"])[on])),
        "sink_volume_error_rel": float(sim.drawn / sim.V_max - 1.0),
        "source_volume_ml": 1e6 * sim.src_volume,
        "source_volume_error_rel": float(sim.src_volume / sim.V_max - 1.0),
        "mass_total_change_max_abs_rel": float(np.abs(L["mass_total_rel"]).max()),
        "mass_total_change_final_rel": float(L["mass_total_rel"][-1]),
        "lattice_mass_error_tank_max_rel": float(np.abs(L["mass_rel_tank"]).max()),
        "lattice_mass_error_carafe_max_rel": float(np.abs(L["mass_rel_carafe"]).max()),
        "jet_radius_at_lid_exit_max_mm": 1e3 * float(np.max(L["jet_r_exit"])),
        "jet_radius_exit_over_30mm_fraction_of_source_time": float(np.mean(np.asarray(L["jet_r_exit"])[on] > 0.03)),
        "splash_high_ml_max": float(np.max(L["splash_high_ml"])), "top_wall_ml_max": float(np.max(L["top_wall_ml"])),
        "jet_radius_above_surface_max_mm": 1e3 * float(np.max(L["jet_r_max"])),
        "nozzle_d_mm": 1e3 * sim.d0, "nozzle_v0_m_s": sim.v0, "virtual_nozzle_cells": sim.n_hole, "virtual_nozzle_v_m_s": sim.v_in,
        "momentum_flux_ratio_lattice_over_ballistic_start_end": [float(sim.v_in / sim.stream_speed(sim.z_floor + sim.settings.nozzle_gap_max)),
                                                               float(sim.v_in / sim.stream_speed(sim.z_floor + sim.level_max + sim.settings.nozzle_gap_min))],
        "window_rebuilds": sim.rebuilds, "n_window_rebuilds": len(sim.rebuilds),
        "nozzle_gap_mm_range": [1e3 * float(np.min(np.asarray(L["z_nozzle"]) - np.asarray(L["z_surface_jet"]))), 1e3 * float(np.max(np.asarray(L["z_nozzle"]) - np.asarray(L["z_surface_jet"])))], "carafe_inner_radius_mm": 1e3 * sim.ri,
        "droplets_in_flight_max_g": float(np.max(L["droplets_g"])),
        "velocity_clamped_cells_carafe": int(sim.carafe.mass_report()["velocity_clamped_cells"]),
        "velocity_clamped_cells_tank": int(sim.tank.mass_report()["velocity_clamped_cells"]),
        "lattice": d,
        # physics alone: the steps of the engines (stepping and waiting for the GPU) of the control steps in which
        # a lattice runs, not the arm's idle seconds; the generic physics_rtf of this file counts all control steps
        "control_steps_with_physics": n_run,
        "sim_time_with_physics_s": float(n_run * sim.dt), "wall_physics_active_s": float(wall[run].sum()),
        "physics_rtf": float(n_run * sim.dt / wall[run].sum()) if n_run else 0.0,
        "wall_diagnostics_s": float(np.sum(L["diag_s"])),
    }
    out["physics_rtf_active"] = out["physics_rtf"]
    if getattr(sim, "arm_mode", "kinematic") == "dynamic":
        # the arm is physics too: its 1 kHz steps are in wall_s, so with the dynamic arm every control step counts (the arm is
        # stepped until it is at rest after the retreat); the pump start stays time-scheduled (the water does not depend on the arm)
        out["arm"] = "dynamic"
        out["dynamic_arm"] = sim.robot.summary(sim.t_pump)
        out["wall_arm_s"] = float(np.sum(L["wall_arm_s"]))
        out["pump_start"] = {"t_s": sim.t_pump, "rule": "time-scheduled at the end of the press phase, as with the kinematic arm"}
    else:
        out["arm"] = "kinematic"
    return out


def plot(path, sim: PurifierSim) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    L = sim.arrays()
    t = L["t"]
    Q = sim.Q
    plt.rcParams.update({"font.size": 11})
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6), constrained_layout=True)
    for a in ax:
        for sp in a.spines.values():
            sp.set_color("0.6")
        a.grid(True, color="0.9", lw=0.6)
    blue, grey = "#0000FF", "0.15"
    tp, ts, te = sim.t_pump, sim.t_src, sim.t_stop_actual()
    a = ax[0]
    a.plot(t, 1e6 * np.asarray(L["V_tank"]), color=blue, lw=1.8, label="tank water (LBM)")
    a.plot(t, 1e6 * np.asarray(L["V_carafe"]), color=blue, lw=1.8, ls="--", label="carafe water (LBM)")
    a.plot(t, 1e6 * (sim.V_tank0 - Q * np.clip(t - tp, 0, te - tp)), color=grey, lw=1.0, ls=":", label="expected: $V_0 - Q\\,(t - t_{pump})$")
    a.plot(t, 1e6 * Q * np.clip(t - ts, 0, te - tp), color=grey, lw=1.0, ls="-.", label="expected: $Q\\,(t - t_{pump} - t_{transit})$")
    a.set_xlabel("time [s]")
    a.set_ylabel("water volume [ml]")
    a.legend(frameon=False, fontsize=9, loc="center right")
    a = ax[1]
    a.plot(t, 1e3 * np.asarray(L["level_carafe"]), color=blue, lw=1.8, label="carafe level (LBM, columns away from the jet)")
    a.plot(t, 1e3 * Q / sim.A_in * np.clip(t - ts, 0, te - tp), color=grey, lw=1.0, ls="-.",
           label=f"expected: {1e3 * Q / sim.A_in:.2f} mm/s")
    a.axhline(1e3 * sim.level_max, color="0.6", lw=0.8, ls=":")
    a.text(t[0], 1e3 * sim.level_max, f" MAX {sim.settings.max_ml:.0f} ml", va="bottom", fontsize=9, color="0.4")
    a.set_xlabel("time [s]")
    a.set_ylabel("level above the carafe floor [mm]")
    a.legend(frameon=False, fontsize=9, loc="center right")
    a = ax[2]
    a.plot(t, 6e4 * np.asarray(L["Q_sink"]), color=blue, lw=1.0, ls="--", label="tank outlet (sink port)")
    a.plot(t, 6e4 * np.asarray(L["Q_src"]), color=blue, lw=1.0, label="carafe inlet (source port)")
    a.axhline(6e4 * Q, color=grey, lw=1.0, ls=":", label=f"set {sim.settings.flow_lpm:g} L/min")
    a.set_xlabel("time [s]")
    a.set_ylabel("volume flow through the ports [L/min]")
    a.legend(frameon=False, fontsize=9, loc="center left")
    d = sim.describe()
    fig.suptitle(f"RO purifier: raw-water tank to carafe, free-surface LBM, {d['backend_label']}, dx {1e3 * sim.settings.dx:g} mm, "
                 f"carafe {'x'.join(map(str, d['cells_carafe']))} + tank {'x'.join(map(str, d['cells_tank']))} cells", fontsize=12)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_press(path, sim) -> None:
    """Dynamic arm: the press force (contact force along the button axis and the robot's estimate from its joint torques), the
    pad reference and the pad along the button normal, the joint tracking error."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    A = sim.robot
    L = A.press_log()
    t = L["t"]
    n = A.n
    m = (t >= A.t2 - 0.05) & (t <= A.t3 + 0.15)
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6), constrained_layout=True)
    for a in ax:
        a.grid(True, color="0.9", lw=0.6)
    a = ax[0]
    a.plot(t[m], -(L["F_true"][m] @ n), color="#0000FF", lw=1.4, label="contact force along the button axis")
    a.plot(t[m], -(L["F_est"][m] @ n), color="0.3", lw=1.0, ls="--", label="robot's estimate from the joint torques")
    a.axhline(A.cfg.F_stop, color="0.6", lw=0.8, ls=":", label=f"guard {A.cfg.F_stop:g} N")
    for tt, lab in ((A.events["t_first_contact"], "touch"), (A.events["t_guard"], "guard"), (A.t3, "pump on")):
        if tt is not None:
            a.axvline(tt, color="0.7", lw=0.8)
            a.text(tt, a.get_ylim()[1] * 0.95, " " + lab, fontsize=9, color="0.4", va="top")
    a.set_xlabel("time [s]")
    a.set_ylabel("force [N]")
    a.legend(frameon=False, fontsize=9)
    a = ax[1]
    x0 = A.p_c @ n
    a.plot(t[m], 1e3 * (L["p_ref"][m] @ n - x0), color="0.3", lw=1.0, ls="--", label="pad reference")
    a.plot(t[m], 1e3 * (L["p_pad"][m] @ n - x0), color="#0000FF", lw=1.4, label="pad (actual)")
    a.set_xlabel("time [s]")
    a.set_ylabel("along the button normal from the first touch [mm]")
    a.legend(frameon=False, fontsize=9)
    a = ax[2]
    e = np.abs(L["q_ref"] - L["z"][:, :7]).max(axis=1)
    a.semilogy(t, np.maximum(e, 1e-12), color="#0000FF", lw=1.0)
    a.set_xlabel("time [s]")
    a.set_ylabel("joint tracking error, max over the joints [rad]")
    fig.suptitle("Dynamic Panda presses the start button: rigid button face, force-guarded press", fontsize=12)
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------- run
def run_headless(args, sim: PurifierSim, run_dir: _Path, case: str) -> dict:
    """Headless run. ``--video`` / ``--states``: step 1 of the video pipeline, the state of every video frame (one per ``--every`` control
    steps, 24 frames per second of simulated time: real time) goes to ``results/<case>/states/``; ``--video`` then draws the clips and cuts
    ``video_clean.mp4`` and ``video_detailed.mp4`` (``bluevua_clips.py``, steps 2 and 3, no physics)."""
    t_max = args.t_max if args.t_max else sim.expected_end() + 5.0
    rec = None
    if args.video or args.states:
        import _material_clips as mc
        import bluevua_clips as hooks

        rec = mc.StateRecorder(run_dir, hooks.scalars, every=args.every, fps=sim.settings.fps / args.every)
    last_phase = None
    t0 = time.perf_counter()
    nstep = 0
    while not sim.done and sim.t < t_max:
        if rec is not None and nstep % args.every == 0:
            rec.add(sim)
        sim.step()
        nstep += 1
        if sim.phase != last_phase:
            print(f"  t = {sim.t:6.2f} s  {sim.phase}", flush=True)
            last_phase = sim.phase
        elif nstep % 240 == 0:
            L = sim.log
            print(f"  t = {sim.t:6.1f} s  carafe {1e6 * L['V_carafe'][-1]:6.0f} ml  tank {1e6 * L['V_tank'][-1]:6.0f} ml  "
                  f"wall {time.perf_counter() - t0:6.1f} s", flush=True)
    if rec is not None:
        rec.add(sim)
    t_run = time.perf_counter() - t0
    fields = summary(sim)
    fields["run_rtf_with_state_saving"] = float(sim.t / t_run) if t_run > 0 else 0.0
    out = write_outputs(run_dir, "bluevua", case, sim, t_run, fields)
    plot(run_dir / "volumes.png", sim)
    if getattr(sim, "arm_mode", "kinematic") == "dynamic":
        np.savez_compressed(run_dir / "press_log.npz", **sim.robot.press_log())
        plot_press(run_dir / "press.png", sim)
    if rec is not None:
        # speed numbers of the panel: physics alone while a lattice runs (the steps of the control steps with physics)
        rec.close({"example": "bluevua", "case": case, "argv": _sys.argv[1:], "dt": sim.dt, "backend_label": out["backend_label"],
                   "physics_rtf": fields["physics_rtf"], "run_rtf": out["run_rtf"], "wall_physics_s": fields["wall_physics_active_s"],
                   "wall_run_s": t_run, "sim_time_s": fields["sim_time_with_physics_s"], "sim_time_total_s": float(sim.t)})
        if args.video:
            mc.run_after_states(run_dir, hooks.load_sim, hooks.rows, hooks.cam_fn_of, make_renderer)
    print(f"[bluevua] {'done' if sim.success() else 'finished: ' + (sim.failed or sim.message or 'see summary')}; sim {sim.t:.2f} s in "
          f"{t_run:.1f} s wall, physics {fields['physics_rtf']:.3f}x real time while a lattice runs "
          f"({fields['control_steps_with_physics']} control steps) -> {run_dir}")
    return out


def build_parser():
    p = base_parser("bluevua", __doc__)
    p.add_argument("--dx", type=float, default=5e-3, help="lattice spacing of both lattices [m] (default 5 mm; 0.002 is the fine reference)")
    p.add_argument("--dx-tank", type=float, default=5e-3, help="lattice spacing of the tank [m] (its flow is slow; default 5 mm whatever --dx)")
    p.add_argument("--fps", type=float, default=24.0, help="control steps per second (the video's frame rate with --every 1)")
    p.add_argument("--flow", type=float, default=PurifierSettings.flow_lpm, help="flow rate [L/min] (default 1700 ml in 330 s)")
    p.add_argument("--smagorinsky", type=float, default=0.15, help="Smagorinsky constant of both lattices (eddy-viscosity damping)")
    p.add_argument("--every", type=int, default=1, help="--video: one frame per this many control steps")
    return p


def main(argv=None):
    p = build_parser()
    args = p.parse_args(argv)
    args.t_max = None if args.t_max == 60.0 else args.t_max      # base parser default is for the other examples
    sim = make_sim(args)
    d = sim.describe()
    case = f"fill_{1e3 * args.dx:g}mm" + ("" if args.flow == PurifierSettings.flow_lpm else f"_{args.flow:g}lpm") + \
        ("_dyn" if args.arm == "dynamic" else "")
    print(f"[bluevua] carafe {d['cells_carafe']} cells dt {1e6 * d['dt_carafe']:.0f} us ({d['steps_per_control_carafe']} steps per 1/{args.fps:g} s), "
          f"tank {d['cells_tank']} cells dt {1e6 * d['dt_tank']:.0f} us ({d['steps_per_control_tank']}); backend {d['backend_label']}; "
          f"line {d['line_length_m']:.2f} m, transit {d['transit_s']:.2f} s; pump on t = {sim.t_pump:.1f} s")
    if args.interactive:
        _mc.make_renderer = make_renderer      # the live window draws on the larger table
        return run_live(sim, args, camera=beside_panel(camera(sim)), rows=rows)
    run_dir = _Path(args.out) if args.out else HERE / "results" / case
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_headless(args, sim, run_dir, case)


if __name__ == "__main__":
    main()
