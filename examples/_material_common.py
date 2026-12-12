"""Shared frame of the MPM and LBM examples: command line, headless run, live window, recording.

    python examples/<physics>/<physics>.py                  # headless → examples/<physics>/results/<case>/
    python examples/<physics>/<physics>.py --interactive    # live window (T: real time / fast, Space: pause, Esc: close)
    python examples/<physics>/<physics>.py --video          # recording of the rendered scene (mp4), stills, summary

Same Panda, renderer, status panel and live window as the FEM examples (``examples/_common.py``); the
sim of these examples (:class:`~src.grasp.granular_scene.GranularSim`,
:class:`~src.grasp.liquid_scene.LiquidCarrySim`) scripts the arm and couples it to the native engine
through kinematic boxes. The physics runs on a background thread in the live window
(:class:`~src.grasp.material_scene.FrameStepper`, which also builds the frame to draw there), so the
window stays responsive at any physics speed; the panel's Physics row shows the steps per second and
the real-time factor the physics alone reaches.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

RESULTS = Path(__file__).resolve().parent   # examples/<name>/results/<case>
PANEL_TITLE = "Robotics simulator"
# badge colours of the actions these examples add to the panel's (src.rendering.status_panel.PHASE_RGB)
EXTRA_BADGES = {"Move": (34, 166, 110), "Pour": (232, 128, 32), "Empty": (214, 60, 60), "Return": (47, 125, 225),
                "Settle": (96, 106, 120), "Shake": (232, 128, 32), "Pause": (96, 106, 120), "Tilt": (130, 96, 230),
                "Set down": (47, 125, 225), "Swirl": (232, 128, 32), "Still": (96, 106, 120), "Done": (96, 106, 120)}


def default_threads() -> int:
    """OpenMP threads of the native engines: ``$SIM_THREADS``, else 8 (at most the CPU count)."""
    env = os.environ.get("SIM_THREADS")
    if env:
        return max(1, int(env))
    return max(1, min(8, os.cpu_count() or 1))


def base_parser(name: str, doc: str, *, example_file: str | None = None) -> argparse.ArgumentParser:
    from src.grasp.panda_demo import add_realtime_args

    script = Path(example_file).resolve().relative_to(ROOT) if example_file else Path(f"examples/{name}.py")
    results = script.parent / "results" if example_file else Path("examples") / name / "results"
    p = argparse.ArgumentParser(prog=str(script), description=doc,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--interactive", action="store_true", help="live window instead of the headless run")
    p.add_argument("--video", "--record", dest="video", action="store_true",
                   help="save the states of every video frame, then draw the clips and cut video_clean.mp4 and video_detailed.mp4 "
                        "(examples/_material_clips.py)")
    p.add_argument("--states", action="store_true", help="only save the states (results/<case>/states/), no clips and no videos")
    add_realtime_args(p)
    p.add_argument("--threads", type=int, default=None,
                   help="OpenMP threads of the CPU engine (default $SIM_THREADS or 8)")
    p.add_argument("--backend", choices=["auto", "warp", "taichi", "cpu"], default=None,
                   help="physics backend: auto (default, or $SIM_BACKEND): Warp on an NVIDIA GPU, else Taichi on a "
                        "GPU (Metal, Vulkan), else the C++ engine on the CPU")
    p.add_argument("--out", default=None, help=f"output folder (default {results}/<case>)")
    p.add_argument("--t-max", type=float, default=60.0, help="stop the run at this sim time [s]")
    p.add_argument("--arm", choices=["kinematic", "dynamic"], default="kinematic",
                   help="kinematic (default): the planned joints are set directly; dynamic: our own rigid-body dynamics "
                        "of the Panda (src/robot) carrying the cup as a rigid body, two-way coupled to the material "
                        "(src/grasp/dynamic_carry.py)")
    p.add_argument("--arm-dt", type=float, default=1e-3, help="with --arm dynamic: arm step [s] (the material is advanced over each)")
    p.add_argument("--cup", choices=["welded", "floating"], default="welded",
                   help="with --arm dynamic (Phase 3): welded (default): the cup a rigid body fixed to the hand; floating: "
                        "a free rigid body held by the pads through friction (Moreau-Jean contact)")
    p.add_argument("--cup-grip-force", type=float, default=30.0, help="with --cup floating: grasp force per finger [N]")
    p.add_argument("--rigid-contact", action="store_true",
                   help="with --arm dynamic and the welded cup: joint limits and self-collision (Moreau-Jean)")
    p.add_argument("--cup-grasp-pitch", type=float, default=0.0,
                   help="side grasp turned about the jaw axis [deg], fingers forward and down, the hand above the table "
                        "(Phase 3 follow-up; 0: the default grasp)")
    p.add_argument("--cup-grip-height", type=float, default=None,
                   help="pad centre above the cup's inner floor [m] (default: half the inner height)")
    p.add_argument("--arm-table", choices=["auto", "on", "off"], default="auto",
                   help="with the dynamic arm and contact: arm-table contact (auto: on iff --cup-grasp-pitch > 0)")
    p.add_argument("--ctrl-contents", action="store_true",
                   help="dynamic arm: the controller's load model holds the cup's contents (setLoad of the filled cup)")
    return p


def cup_options(args) -> dict:
    """Settings of the Phase 3 follow-up options (both cup scenes)."""
    return dict(grasp_pitch_deg=args.cup_grasp_pitch, grip_height=args.cup_grip_height,
                arm_table=None if args.arm_table == "auto" else args.arm_table == "on",
                ctrl_contents=args.ctrl_contents)


def cup_case(args) -> str:
    out = ""
    if args.cup_grasp_pitch:
        out += f"_pitch{args.cup_grasp_pitch:g}"
    if args.cup_grip_height is not None:
        out += f"_grip{1e3 * args.cup_grip_height:g}mm"
    if args.arm_table != "auto":
        out += f"_armtable{args.arm_table}"
    if args.ctrl_contents:
        out += "_ctrlload"
    return out


def action_badge(phase: str):
    from src.rendering.status_panel import PHASE_RGB

    action = {"idle": "Idle", "approach": "Approach", "squeeze": "Squeeze", "lift": "Lift", "hold": "Hold"}.get(
        phase, phase.capitalize())
    return action, PHASE_RGB.get(action, EXTRA_BADGES.get(action, PHASE_RGB["Idle"]))


def beside_panel(cam, frac: float = 0.17):
    """The camera moved sideways so that its look-at point appears ``frac`` of the view distance right of
    the image centre (the status panel covers the left part of the image)."""
    cam = cam.copy()
    cam.lookat = cam.lookat - frac * cam.distance * cam.basis()[2]
    return cam


def make_renderer(backend: str | None = None):
    from src.rendering.scene_renderer import PandaSceneLayout, PandaSceneRenderer

    return PandaSceneRenderer(None, PandaSceneLayout(pedestal_height=0.0, colormap="white_red"), panda_fingers=True,
                              backend=backend)


def run_material(name: str, args, sim, *, case: str, camera, rows, summary, plot, camera_fn=None, example_dir=None) -> dict:
    """Run ``sim`` as asked by ``args``: headless (progress lines, outputs), ``--video`` (also the
    recording and stills) or ``--interactive`` (live window kept open at the end until Esc).

    ``rows(sim, frame) -> list[Row]``: the example's status rows; ``summary(sim) -> dict``: its result
    fields; ``plot(path, sim)``: its figure of the run. ``camera_fn(sim, frame) -> FreeCamera``: a camera
    that moves with the scene (e.g. following a vehicle), used instead of the fixed ``camera`` by the
    recording and the live window (where the mouse and the W / S keys then orbit and zoom about it)."""
    if args.interactive:
        return run_live(sim, args, camera=camera, rows=rows, camera_fn=camera_fn)
    run_dir = Path(args.out) if args.out else (example_dir or RESULTS / name) / "results" / case
    run_dir.mkdir(parents=True, exist_ok=True)
    last = {"phase": None}

    def progress(s):
        if s.phase != last["phase"]:
            print(f"  t = {s.t:5.2f} s  {s.phase}", flush=True)
            last["phase"] = s.phase

    t0 = time.perf_counter()
    rec = None
    if args.video or args.states:   # step 1 of the video pipeline: the state of every video frame (every 3rd control step)
        import importlib

        import _material_clips as mc

        hooks = importlib.import_module(f"{name}_clips")
        every = 3
        rec = mc.StateRecorder(run_dir, hooks.scalars, every=every, fps=1.0 / (every * sim.dt))
        n = 0
        while not sim.done and sim.t < args.t_max:
            if n % every == 0:
                rec.add(sim)
            sim.step()
            n += 1
            progress(sim)
        rec.add(sim)
    else:
        sim.run(t_max=args.t_max, callback=progress)
    t_run = time.perf_counter() - t0
    out = write_outputs(run_dir, name, case, sim, t_run, summary(sim))
    plot(run_dir / "forces.png", sim)
    if rec is not None:
        rec.close({"example": name, "case": case, "argv": sys.argv[1:], "dt": sim.dt, "backend_label": out["backend_label"],
                   "physics_rtf": out["physics_rtf"], "run_rtf": out["run_rtf"], "wall_physics_s": out["wall_physics_s"],
                   "wall_run_s": out["wall_run_s"], "sim_time_s": out["sim_time_s"]})
        if args.video:
            mc.run_after_states(run_dir, hooks.load_sim, hooks.rows, hooks.cam_fn_of, make_renderer)
    print(f"[{name}] {'done' if sim.success() else 'finished: ' + (sim.failed or sim.message or 'see summary')}; "
          f"sim {sim.t:.2f} s in {t_run:.1f} s wall, physics {out['physics_rtf']:.3f}× real time "
          f"({out['wall_per_control_step_s'] * 1e3:.1f} ms per {1e3 * sim.dt:.0f} ms control step) → {run_dir}")
    return out


def write_outputs(run_dir: Path, name: str, case: str, sim, t_run: float, fields: dict) -> dict:
    L = sim.arrays()
    wall = np.asarray(L["wall_s"], float)
    n = max(len(wall) - 1, 1)
    phys = float(wall[1:].sum())
    if getattr(sim, "dynamic", False):   # --arm dynamic: tracking, torques, interface work, wall split
        from src.grasp.dynamic_carry import carry_summary

        fields = {**fields, "dynamic_arm": carry_summary(sim)}
        if getattr(sim.robot, "floating", False):   # Phase 3: grip, friction use, slip, solver
            from src.grasp.dynamic_carry import floating_summary

            fields["dynamic_arm"]["floating_cup"] = floating_summary(sim.robot)
            np.savez_compressed(run_dir / "contact_log.npz", **{k: np.asarray(v) for k, v in sim.robot.contact_log.items()})
        np.savez_compressed(run_dir / "dyn_log.npz", **{k: np.asarray(v) for k, v in sim.dlog.items()})
    out = {"example": name, "case": case, "model": sim.describe(), "success": bool(sim.success()),
           "final_phase": sim.phase, "message": sim.message, "failure": sim.failed or "",
           "sim_time_s": float(sim.t), "control_dt_s": sim.dt, "control_steps": int(n),
           "engine_substeps_per_control_step": float(np.mean(L["substeps"][1:])) if n else 0.0,
           "wall_run_s": t_run, "wall_physics_s": phys, "physics_rtf": float(sim.t / phys) if phys > 0 else 0.0,
           "run_rtf": float(sim.t / t_run) if t_run > 0 else 0.0, "wall_per_control_step_s": phys / n,
           "threads": getattr(sim.settings, "threads", None), "backend": sim.describe().get("backend"),
           "backend_label": sim.describe().get("backend_label"), **fields}
    (run_dir / "summary.json").write_text(json.dumps(out, indent=1, default=float))
    np.savez_compressed(run_dir / "log.npz", **{k: (np.asarray(v) if k != "phase" else np.asarray(v, dtype="U16"))
                                                for k, v in L.items()})
    lines = [f"# {name}: {case}", ""] + [f"* {k}: {v}" for k, v in out.items() if k not in ("model",)]
    lines += ["", "## model", ""] + [f"* {k}: {v}" for k, v in out["model"].items()]
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n")
    return out


def compose(rend, sim, frame, camera, rows, size=(1920, 1080), panel=None):
    """Rendered image of ``frame`` with the status panel."""
    from src.rendering.status_panel import StatusPanel

    rend.set_frame(frame)
    img = rend.render(*size, camera)
    panel = panel or StatusPanel(PANEL_TITLE)
    return panel.draw(img, rows(sim, frame))


def record(path: Path, sim, rend, *, camera, rows, size=(1920, 1080), every: int = 3, t_max: float = 60.0,
           callback=None, stills_dir: Path | None = None, camera_fn=None) -> dict:
    """Run ``sim`` to the end and write the rendered scene to ``path`` (one frame per ``every`` control
    steps, real-time playback, status panel). ``stills_dir``: also a PNG at each phase change and at the end,
    and at the sim times of ``sim.still_times`` (optional ``{name: t}``, ``still_<name>.png``).
    ``camera_fn(sim, frame)``: camera of each frame (instead of the fixed ``camera``)."""
    from PIL import Image

    from src.rendering.status_panel import StatusPanel
    from src.utils.video_io import RGBVideoWriter

    panel = StatusPanel(PANEL_TITLE)
    video = RGBVideoWriter(path, fps=1.0 / (every * sim.dt))
    n, last_phase, t_render = 0, None, 0.0
    stills = dict(getattr(sim, "still_times", {}) or {})  # optional {name: sim time} of extra stills
    while not sim.done and sim.t < t_max:
        due = [k for k, ts in stills.items() if sim.t >= ts]
        if due and stills_dir is not None:
            fr = sim.build_frame()
            img = compose(rend, sim, fr, camera if camera_fn is None else camera_fn(sim, fr), rows, size, panel)
            for k in due:
                Image.fromarray(img).save(Path(stills_dir) / f"still_{k}.png")
        for k in due:
            stills.pop(k)
        if n % every == 0 or sim.phase != last_phase:
            t0 = time.perf_counter()
            fr = sim.build_frame()
            img = compose(rend, sim, fr, camera if camera_fn is None else camera_fn(sim, fr), rows, size, panel)
            t_render += time.perf_counter() - t0
            if n % every == 0:
                video.write(img)
            if stills_dir is not None and sim.phase != last_phase:
                Image.fromarray(img).save(Path(stills_dir) / f"stage_{sim.phase.replace(' ', '_')}.png")
            last_phase = sim.phase
        sim.step()
        n += 1
        if callback is not None:
            callback(sim)
    fr = sim.build_frame()
    img = compose(rend, sim, fr, camera if camera_fn is None else camera_fn(sim, fr), rows, size, panel)
    for _ in range(int(round(0.5 / (every * sim.dt)))):  # half a second on the last state
        video.write(img)
    if stills_dir is not None:
        Image.fromarray(img).save(Path(stills_dir) / "stage_end.png")
    out = video.close()
    return {"path": str(out), "frames": video.n_frames, "render_s": t_render}


def follow_view(cam, offset):
    """``cam`` turned and zoomed by the live window's mouse / key ``offset`` (a FreeCamera that starts at azimuth
    0, elevation 0, distance 1, look-at 0: orbit adds to the angles, W / S scale the distance, a pan shifts the
    look-at point in units of the distance)."""
    import numpy as np

    out = cam.copy()
    out.azimuth = cam.azimuth + offset.azimuth
    out.elevation = float(np.clip(cam.elevation + offset.elevation, -89.0, 89.0))
    out.distance = cam.distance * offset.distance
    out.lookat = cam.lookat + cam.distance * np.asarray(offset.lookat, float)
    return out


def run_live(sim, args, *, camera, rows, camera_fn=None) -> dict:
    """Live window: the physics on a worker thread, the window kept open on the final state until Esc.
    ``camera_fn(sim, frame)``: a moving camera; the window's mouse and keys then act relative to it."""
    from src.grasp.material_scene import FrameStepper
    from src.grasp.panda_demo import run_interactive
    from src.rendering.status_panel import StatusPanel

    stepper = FrameStepper(sim)
    rend = make_renderer()
    live_kw = {"frame_fn": lambda st: st.frame, "rows_fn": lambda st: rows(st.sim, st.frame),
               "panel": StatusPanel(PANEL_TITLE), "column_titles": None}
    if camera_fn is not None:
        from src.rendering.scene_renderer import FreeCamera

        live_kw["camera_fn"] = lambda st, fr, view: follow_view(camera_fn(st.sim, fr), view)
        camera = FreeCamera(lookat=np.zeros(3), distance=1.0, azimuth=0.0, elevation=0.0)
    try:
        run_interactive(stepper, rend, args, {}, view=camera, title=PANEL_TITLE, live_kw=live_kw, keep_open=True)
    finally:
        stepper.join()
    if stepper.error is not None:
        print(f"physics error: {stepper.error}")
    return {"success": bool(sim.success()), "t": float(sim.t), "phase": sim.phase}


def force_axes(n: int, title: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 11})
    fig, ax = plt.subplots(1, n, figsize=(5.2 * n, 4.2), constrained_layout=True)
    ax = np.atleast_1d(ax)
    for a in ax:
        for s in a.spines.values():
            s.set_color("0.6")
        a.grid(True, color="0.9", lw=0.6)
    fig.suptitle(title, fontsize=12)
    return fig, ax


def shade_phases(a, t, phases) -> None:
    """Thin grey lines at the phase changes, labelled at the top."""
    ph = np.asarray(phases)
    idx = [0] + [i for i in range(1, len(ph)) if ph[i] != ph[i - 1]]
    for i in idx[1:]:
        a.axvline(t[i], color="0.8", lw=0.8, zorder=0)
    ymax = a.get_ylim()[1]
    for k, i in enumerate(idx):
        if ph[i] in ("done",):
            continue
        a.text(t[i], ymax, f" {ph[i]}", fontsize=8, color="0.45", va="top", rotation=90 if k else 0)
