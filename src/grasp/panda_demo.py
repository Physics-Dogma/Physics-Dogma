"""Grasp on the Franka Emika Panda with our own renderer: stills, 2 × 2 video, story video, interactive viewer.

The grasp loop is :class:`~src.grasp.arm_sim.ArmGraspSim` with a pluggable force feedback
(:mod:`src.grasp.feedback`); every image comes from :class:`~src.rendering.scene_renderer.PandaSceneRenderer`.
``scripts/grasp/run_panda_grasp.py`` is the command line; another package reuses :func:`run` with its own
feedback and hooks:

* ``feedback``        – name, factory ``f(mech, cfg)`` or object (default ``"gt"``);
* ``prepare_config``  – ``f(cfg, scanned)`` edits the config after the object is set, before the sim is built;
* ``retarget``        – ``f(sim, cfg, feedback) -> sim`` when a scanned object needs a new force target
  (default :func:`stiffen_for_target`);
* ``after_run``       – ``f(run_dir, sim)`` after the run (e.g. a summary file).

    python scripts/grasp/run_panda_grasp.py                                  # gt feedback → results/figure2_panda/gt/
    python scripts/grasp/run_panda_grasp.py --video --story --object bell    # + viewer.mp4, story.mp4, story_nopanel.mp4
    python scripts/grasp/run_panda_grasp.py --feedback inverse               # inverse estimate at the known contact
    python scripts/grasp/run_panda_grasp.py --feedback mypkg.feedback:make   # any feedback factory f(mech, cfg)
    python scripts/grasp/run_panda_grasp.py --interactive                    # live window (needs a display)
"""

from __future__ import annotations

import argparse
import copy
import os
import time
from pathlib import Path

import numpy as np

from ..rendering.scanned_object import MASS_KG, OBJECTS, ScannedObject
from ..rendering.camera_move import FADE_S, MOVE_S, blend_camera, smooth, window_schedule
from ..rendering.scene_renderer import FreeCamera, PandaSceneRenderer
from ..rendering.status_panel import DIM_RGB, EST_RGB, PHASE_RGB, TRUTH_RGB, Cell, Row, StatusPanel
from ..utils.config import load_config
from ..utils.video_io import RGBVideoWriter
from . import grid_video
from .cameras import resize_camera
from .factory import build_arm_grasp_sim
from .live_force_plot import display_force_estimate, force_plot, render_force_strip, stack_camera_and_force
from .panda_view import OUT_EST_RGBA, OUT_GT_RGBA, panda_frame, scene_layout

T_MAX_S = 10.0  # [s] on sim.t_nominal, used when neither --duration nor arm.duration_s is set (legacy run length)
STILL_SIZE = (1920, 1080)
VIDEO_PANEL = (960, 540)  # each of the 2 × 2 video panels → 1924 × 1084 frame
STORY_SIZE = (1920, 1080)
VIDEO_PANEL_SCALE = 0.85  # status panel of video_detailed.mp4 (1920 x 1080)
STORY_PANEL_SCALE = 1.1   # story video: status panel 1.1 × its default size (readable in the half-size README GIF)
STORY_ARROW_M = 0.040     # story video: force arrow length at the force target [m]
STORY_MOVE = 30           # story video: frames of a camera move between shots (≈ 0.9 s)
STORY_FADE = 10           # frames over which the colour map / arrows / plot insets fade in or out
CLOSEUP_DIST = 0.09       # grip close-up camera distance [m]
HOLD_MARGIN_S, CLOSEUP_S = 0.25, 2.0   # hold before the camera moves in, time on the close-up (the arm holds still during all of it)
STORY_PLOT = (800, 1040)  # story video: stacked plots in the white sidebar during lift / hold
VIDEO_EVERY = 3  # sim steps per video frame (dt = 0.01 → 33.3 fps, real time)
INSET_CAMERA = (480, 360)
GRID_PANEL_SCALE = 0.7    # status panel on the 960 × 540 overview of the 2 × 2 video (1.0 = sized for 1080 px)


def overview_camera() -> FreeCamera:
    """Free camera framing arm, pedestal and gripper (front-left of the robot)."""
    return FreeCamera(lookat=(0.36, -0.02, 0.17), distance=0.95, azimuth=150.0, elevation=-22.0)


def overview_camera_wide() -> FreeCamera:
    """Main view of the grasp video: the arm and the object fill the frame right of the status panel (the look-at point is moved 0.17 of the
    distance sideways), so the approach, the grip and the lift read as motion."""
    cam = FreeCamera(lookat=(0.32, 0.0, 0.20), distance=0.90, azimuth=200.0, elevation=-24.0)
    cam.lookat = cam.lookat - 0.17 * cam.distance * cam.basis()[2]
    return cam


def overview_camera_video() -> FreeCamera:
    """Video overview from the front-left: gripper, fingers and object in view (the arm no longer hides them)."""
    return FreeCamera(lookat=(0.38, 0.0, 0.15), distance=0.60, azimuth=200.0, elevation=-30.0)


def stiffen_for_target(sim, cfg: dict, feedback="gt", *, margin: float = 1.4):
    """Raise the fingers' Young's modulus if the jaw limit cannot reach the force target.

    The jaw stops at ``gripper.opening_min`` (physical limit, kept); there the finger force is
    ``λ_max ∝ E``. If ``λ_max < margin × target`` (margin covers the estimate's error, which the
    controller turns into extra true force), E is scaled up to meet it, rounded up to 10 MPa.
    """
    target = float(cfg["control"]["force_target"])
    lam_max = sim.mech.force_from_opening(float(cfg["gripper"]["opening_min"]))
    if lam_max >= margin * target:
        return sim
    mat = cfg["fem"]["material"]
    E0 = float(mat["youngs_modulus"])
    E = float(np.ceil(E0 * margin * target / lam_max / 1.0e7) * 1.0e7)
    print(f"[panda] jaw limit gives {lam_max:.2f} N < {margin:g} × {target:.2f} N → finger E "
          f"{E0 / 1e6:.0f} → {E / 1e6:.0f} MPa")
    mat["youngs_modulus"] = E
    return build_arm_grasp_sim(cfg, feedback=feedback)


def closeup_camera(lookat: np.ndarray) -> FreeCamera:
    """Free camera on the gripper (same side as :func:`overview_camera`), following ``lookat``."""
    return FreeCamera(lookat=lookat, distance=0.24, azimuth=150.0, elevation=-25.0)


def paste_inset(img: np.ndarray, inset: np.ndarray, *, width_frac: float = 0.34, margin: int = 12,
                border: int = 3, border_rgb=(255, 140, 26)) -> np.ndarray:
    """Picture-in-picture at the top-right (inset float [0, 1] or uint8), bilinear resize."""
    from PIL import Image

    ins = np.asarray(inset)
    if ins.dtype != np.uint8:
        ins = np.round(255.0 * np.clip(ins, 0.0, 1.0)).astype(np.uint8)
    H, W = img.shape[:2]
    w = int(width_frac * W)
    h = int(round(ins.shape[0] * w / ins.shape[1]))
    ins = np.asarray(Image.fromarray(ins).resize((w, h), Image.BILINEAR))
    out = img.copy()
    y0, x0 = margin, W - margin - w
    out[y0 - border:y0 + h + border, x0 - border:x0 + w + border] = border_rgb
    out[y0:y0 + h, x0:x0 + w] = ins
    return out


ACTION = {"idle": "Idle", "home": "Approach", "reach": "Approach", "approach_ee": "Approach",
          "squeeze": "Squeeze", "grip_hold": "Hold", "lift": "Lift", "hold": "Hold", "drop": "Drop"}


def scene_info(cfg: dict, scanned, feedback) -> dict:
    """Static status-panel fields: object, mass, finger type and stiffness, what the sensing time covers
    (``feedback.describe()``; no sensing-rate row without it)."""
    fem = cfg["fem"]
    finray = (fem.get("geometry", {}) or {}).get("type", "rectangular") == "finray"
    note = feedback.describe()
    return {"object": "box" if scanned is None else scanned.name.replace("_", " "),
            "mass_g": 1e3 * float(cfg["object"]["mass"]),
            "finger": "Fin Ray" if finray else "solid bar",
            "E_mpa": float(fem["material"]["youngs_modulus"]) / 1e6,
            "sensing_note": note, "label": str(getattr(feedback, "label", "measured"))}


def status_rows(info: dict, *, t: float, phase: str, force=(np.nan, np.nan), contact=(np.nan, np.nan),
                tip=(np.nan, np.nan), sense_hz: float = np.nan, sense_p99_ms: float = np.nan, sense_n: int = 0,
                sense_scope: str = "whole run", shape_scale: float | None = None) -> list[Row]:
    """Status-panel rows; pairs are (feedback, ground truth), NaN drawn as a dash. Sensing
    rate = 1 / median compute time of the full-pipeline measurements (``sense_n`` of them)."""
    def num(x, fmt, unit):
        return "-" if x is None or not np.isfinite(x) else f"{x:{fmt}} {unit}"

    def pair(label, xy, fmt, unit, rule=False):
        return Row(label, [Cell(num(xy[0], fmt, unit), EST_RGB), Cell(num(xy[1], fmt, unit), TRUTH_RGB)], rule=rule)

    action = ACTION.get(phase, phase.capitalize())
    rows = [Row("Time", [Cell(f"{t:.2f} s")]),
            Row("Action", [Cell(action, badge=PHASE_RGB.get(action, PHASE_RGB["Idle"]))]),
            Row("Object", [Cell(f"{info['object']} · {info['mass_g']:.0f} g")], rule=True),
            Row("Finger", [Cell(f"{info['finger']} · E {info['E_mpa']:.0f} MPa")]),
            pair("Grip force", force, ".2f", "N", rule=True),
            pair("Contact", contact, ".1f", "mm"),
            pair("Tip bend", tip, ".2f", "mm")]
    if info.get("sensing_note"):
        note = info["sensing_note"] + (f"\ncompute only, median of {sense_n} frames ({sense_scope})" if sense_n else "")
        rows.append(Row("Sensing rate", [Cell(num(sense_hz, ".0f", "Hz")),
                                         Cell("" if not np.isfinite(sense_p99_ms) else f"p99 {sense_p99_ms:.1f} ms",
                                              DIM_RGB, font="small")], note=note, rule=True))
    if shape_scale is not None:
        rows.append(Row("Shape scale", [Cell(f"×{shape_scale:g}"), Cell("display only", DIM_RGB, font="small")],
                        rule=not info.get("sensing_note")))
    return rows


PANEL = StatusPanel("Compliant-finger simulator")


def panel_columns(label: str) -> list:
    return [(label, EST_RGB), ("ground truth", DIM_RGB)]


def draw_status(img: np.ndarray, info: dict, trace, i: int, force_est: np.ndarray, *, shape_scale: float | None,
                scale: float | None = None, extra: list | None = None) -> np.ndarray:
    """Status panel (top-left) for video frame ``i`` of ``trace``; ``extra``: further rows at the end (heat-map scale, playback, speed)."""
    # a sensing feedback (with a sensing-rate row) shows its values from its first full measurement on
    measured = np.isfinite(trace.sense_hz[i]) or not info.get("sensing_note")
    # one number for the whole video: the run's full-pipeline median (shown from the first such call)
    rows = status_rows(info, t=trace.t[i], phase=trace.phase[i],
                       force=(force_est[i] if measured else np.nan, trace.lam_true[i]),
                       contact=(trace.contact_est[i], trace.contact_true[i]),
                       tip=(trace.defl_est[i], trace.defl_true[i]),
                       sense_hz=info["sense_hz"] if measured else np.nan,
                       sense_p99_ms=info["sense_p99_ms"] if measured else np.nan,
                       sense_n=info["sense_n"] if measured else 0, shape_scale=shape_scale)
    return PANEL.draw(img, rows + list(extra or []), scale=scale, column_titles=panel_columns(info.get("label", "measured")))


def build_scene(config: str, feedback="gt", object_name: str | None = None, *, retarget=None, prepare_config=None):
    """Config, Panda grasp sim and scene renderer; ``object_name`` swaps the box for a scanned
    object (its mass, grip-force target, and finger stiffening if the jaw limit needs it, see
    ``retarget``). ``prepare_config(cfg, scanned)`` may edit the config before the sim is built.
    The feedback's ``attach(sim, renderer)`` is called last. ``config``: name, path or a config dict."""
    cfg = copy.deepcopy(dict(config)) if isinstance(config, dict) else load_config(config)
    layout = scene_layout(cfg)
    scanned = None
    if object_name is not None:
        size = [float(x) for x in cfg["object"]["size"]]
        grip_height = float(cfg["arm"]["table_z"]) + 0.5 * size[2]  # object centre at rest = finger centre line
        scanned = ScannedObject.load(object_name, grip_height=grip_height)
        cfg["object"]["size"] = [scanned.grip_length, scanned.grip_width, size[2]]
        if object_name in MASS_KG:
            # Grip force: the configured target keeps its margin over the box's hold force
            # (2.2 N vs 1.31 N); a heavier object gets the same margin over its own hold force.
            ob, ctl = cfg["object"], cfg["control"]
            margin = float(ctl["force_target"]) / (float(ob["mass"]) * 9.80665 / (2.0 * float(ob["friction"])))
            ob["mass"] = MASS_KG[object_name]
            hold = ob["mass"] * 9.80665 / (2.0 * float(ob["friction"]))
            ctl["force_target"] = max(float(ctl["force_target"]), margin * hold)
            print(f"[panda] mass {1e3 * ob['mass']:.0f} g → hold force {hold:.2f} N per finger, "
                  f"target {ctl['force_target']:.2f} N")
        layout.pedestal_height = 0.0  # the scanned object stands on the table
        print(f"[panda] object {scanned.name}: grasped width {1e3 * scanned.grip_width:.1f} mm, "
              f"length {1e3 * scanned.grip_length:.1f} mm, height {1e3 * scanned.height:.0f} mm")
    if prepare_config is not None:
        prepare_config(cfg, scanned)
    sim = build_arm_grasp_sim(cfg, feedback=feedback)
    if scanned is not None:
        sim = (retarget or stiffen_for_target)(sim, cfg, feedback)
    rend = PandaSceneRenderer(sim.mech.model.mesh.surface_faces, layout, scanned=scanned)
    sim.feedback.attach(sim, rend)
    return cfg, sim, rend, scanned


def argument_parser(*, feedback_arg: bool = True) -> argparse.ArgumentParser:
    """Command line of :func:`run`; ``feedback_arg=False`` leaves out ``--feedback`` (the caller sets it)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="grasp_panda")
    if feedback_arg:
        p.add_argument("--feedback", default="gt",
                       help="gt | inverse | package.module:factory (factory(mech, cfg) -> feedback)")
    p.add_argument("--robot", default="visual", choices=["visual", "collision", "both"])
    p.add_argument("--video", action="store_true")
    p.add_argument("--interactive", action="store_true", help="live window (orbit with the mouse) instead of headless output")
    add_realtime_args(p)
    p.add_argument("--raw-force", action="store_true", help="plot the raw estimate (no display EMA)")
    p.add_argument("--object", default=None, help=f"scanned household object ({', '.join(OBJECTS)}) instead of the box")
    p.add_argument("--deform-scale", type=float, default=None,
                   help="video only: drawn finger deformation × this factor (display only); "
                        "default: fingertip drawn ≈ 10 mm at the force target, ×1–×5")
    p.add_argument("--render-only", action="store_true",
                   help="with --video and --out: redo the clips and video.mp4 from the saved states (<out>/states), no physics run")
    p.add_argument("--story", action="store_true",
                   help="with --video: also story.mp4 (approach → squeeze close-up with |u| and force arrows → lift with plot insets) "
                        "and story_nopanel.mp4 (the same frames without the status panel)")
    p.add_argument("--duration", type=float, default=None,
                   help="total simulated time [s] incl. idle and approach (default: arm.duration_s of the config; "
                        f"without it the legacy stop at t_nominal = {T_MAX_S:g} s)")
    p.add_argument("--out", default=None, help="stills / force plot directory (default results/figure2_panda/<feedback>)")
    return p


def add_realtime_args(p: argparse.ArgumentParser) -> None:
    """``--fast`` (default) / ``--realtime`` for the live window (key T switches)."""
    p.add_argument("--realtime", dest="realtime", action=argparse.BooleanOptionalAction, default=False,
                   help="live window: lock sim time to the wall clock; default (--no-realtime) runs as fast as "
                        "possible while still drawing frames (key T switches in the window)")
    p.add_argument("--fast", dest="realtime", action="store_false", help="same as --no-realtime (the default)")


def main(argv=None) -> None:
    run(argument_parser().parse_args(argv))


def run(args, *, feedback=None, retarget=None, prepare_config=None, after_run=None, results_root=None, legacy_videos: bool = True) -> None:
    """One Panda grasp run (see the module docstring); ``feedback`` defaults to ``args.feedback``.
    Default output folders are under ``results_root`` (default: the working directory's ``results/``)."""
    if feedback is None:
        feedback = getattr(args, "feedback", "gt")
    results_root = Path("results") if results_root is None else Path(results_root)
    cfg, sim, rend, scanned = build_scene(args.config, feedback, args.object, retarget=retarget,
                                          prepare_config=prepare_config)
    est = sim.feedback
    mode = str(est.mode)
    if args.duration is None and cfg.get("arm", {}).get("duration_s") is not None:
        args.duration = float(cfg["arm"]["duration_s"])
    disp = dict(cfg.get("display") or {})
    ema = 1.0 if args.raw_force else float(disp.get("force_ema", 0.18))
    view = overview_camera()
    fixed = sim.cameras.fixed if sim.cameras.fixed is not None else est.camera  # inset camera
    cam_inset = resize_camera(fixed, *INSET_CAMERA) if fixed is not None else None

    def compose(width: int, height: int) -> np.ndarray:
        fr = panda_frame(sim)
        rend.set_frame(fr)
        img = rend.render(width, height, view, robot=args.robot)
        if cam_inset is None:
            return img
        if est.last_image is not None:
            cam = est.last_image  # the exact frame the feedback saw
        else:
            cam = rend.render(*INSET_CAMERA, cam_inset, style="camera")
        strip = render_force_strip(sim.log, width=INSET_CAMERA[0], height=200, beautify=ema < 1.0, ema=ema)
        return paste_inset(img, stack_camera_and_force(cam, strip))

    if args.interactive:
        run_interactive(sim, rend, args, scene_info(cfg, scanned, est))
        return

    if args.out is not None:
        run_dir = Path(args.out)
    elif args.video:
        run_dir = results_root / "videos" / (f"panda_{mode}{'_raw' if args.raw_force else ''}"
                                             f"{'' if args.object is None else '_' + args.object}")
    else:
        run_dir = results_root / "figure2_panda" / mode
    run_dir.mkdir(parents=True, exist_ok=True)
    if getattr(args, "render_only", False):
        frames_s, trace_s, info_s, k_s, fest_s, win_s, fps_s = load_pipeline_states(run_dir / "states")
        c = render_pipeline_clips(run_dir, rend, sim.mech.model.mesh, frames_s, trace_s, info_s, k_s, fest_s, win_s, fps_s, robot=args.robot,
                                  finger_length=sim.mech.model.geometry.length)
        cuts = assemble_pipeline(run_dir, c)
        import json

        (run_dir / "grip_closeup.json").write_text(json.dumps({**win_s, **c, **cuts}, indent=1, default=float))
        print(f"[panda] pipeline video from saved states: {cuts}")
        rend.close()
        sim.feedback.close()
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frames, story_frames, trace = [], [], grid_video.GridTrace()
    probe = grid_video.TipProbe(sim) if args.video else None
    if args.video and args.deform_scale is None:
        tip_mm = 1e3 * probe.per_newton * float(cfg["control"]["force_target"])
        args.deform_scale = round(float(np.clip(10.0 / tip_mm, 1.0, 5.0)), 1)
        print(f"[panda] fingertip ≈ {tip_mm:.1f} mm at the force target → drawn ×{args.deform_scale:g}")
    last_phase, n, wall_phys, wall_loop = None, 0, 0.0, 0.0
    while running(sim, args.duration, n):
        t_w = t_loop = time.perf_counter()
        sim.step()
        wall_phys += time.perf_counter() - t_w
        if sim.phase != last_phase:
            last_phase = sim.phase
            if not args.video:
                plt.imsave(run_dir / f"stage_{sim.phase}.png", compose(*STILL_SIZE))
        if args.video and n % VIDEO_EVERY == 0:
            fr = panda_frame(sim, deform_scale=args.deform_scale)
            frames.append((fr, sim._ee_object_center().copy()))
            if args.story:
                story_frames.append(panda_frame(sim, deform_scale=args.deform_scale,
                                                force_style="outside",
                                                newton_to_m=STORY_ARROW_M / float(cfg["control"]["force_target"])))
            grid_video.record(trace, sim, probe)
        n += 1
        wall_loop += time.perf_counter() - t_loop
    if args.video:
        info = scene_info(cfg, scanned, est)
        g = sim.grasp
        info.update(sense_hz=g.sensing_rate_hz() or np.nan, sense_p99_ms=g.sensing_p99_ms() or np.nan,
                    sense_n=len(g.measure_s))
        if g.measure_s:
            print(f"[panda] sensing compute (full pipeline, {len(g.measure_s)} calls): median "
                  f"{1e3 / g.sensing_rate_hz():.2f} ms → {g.sensing_rate_hz():.0f} Hz, p99 {g.sensing_p99_ms():.2f} ms")
        info.update(physics_rtf=sim.t / max(wall_phys, 1e-9), physics_wall_s=wall_phys, loop_rtf=sim.t / max(wall_loop, 1e-9), loop_wall_s=wall_loop, loadavg=os.getloadavg()[0], n_cpu=os.cpu_count())
        if legacy_videos:   # the 2 x 2 viewer video and the story video (plots in them); the example videos use the pipeline below only
            write_grid_video(run_dir / "viewer.mp4", frames, trace, sim, rend, args, overview_camera_video(), info, ema=ema)
            if args.story:
                write_story_video(run_dir / "story.mp4", story_frames, frames, trace, sim, rend, args, info, ema=ema,
                                  nopanel_path=run_dir / "story_nopanel.mp4")
        # video pipeline: states, clips, assembly (the grip close-up in real time)
        win = grip_window(sim)
        lam_hat = np.asarray(sim.log["lam_meas"], float)
        if ema < 1.0:
            lam_hat = display_force_estimate(lam_hat, ema=ema)
        fps = 1.0 / (VIDEO_EVERY * sim.dt)
        save_pipeline_states(run_dir, frames, trace, info, float(args.deform_scale or 1.0), lam_hat[np.asarray(trace.log_index)], win, fps)
        if win.get("t_closing_start_s") is not None:
            c = render_pipeline_clips(run_dir, rend, sim.mech.model.mesh, *load_pipeline_states(run_dir / "states")[:2], info, float(args.deform_scale or 1.0),
                                      lam_hat[np.asarray(trace.log_index)], win, fps, robot=args.robot,
                                      finger_length=sim.mech.model.geometry.length)
            cuts = assemble_pipeline(run_dir, c)
            import json

            (run_dir / "grip_closeup.json").write_text(json.dumps({**win, **c, **cuts}, indent=1, default=float))
            print(f"[panda] grip {win}; pipeline video: close-up {cuts['cut_1_at_s']:.2f} to {cuts['cut_2_at_s']:.2f} s of the video (real time)")
    else:
        plt.imsave(run_dir / f"stage_{sim.phase}.png", compose(*STILL_SIZE))
    plot_path = force_plot(run_dir, sim.log, ema=ema)
    if after_run is not None:
        after_run(run_dir, sim)
    lam = np.asarray(sim.log["lam_true"], float)
    hat = np.asarray(sim.log["lam_meas"], float)
    win = np.isin(np.asarray(sim.log["phase"]), ("lift", "hold")) & (lam > 0.3)
    ce = est.last_contact_err_m
    print(f"phase={sim.phase} held={sim.held()} success={sim.success()}  → {run_dir}")
    if win.any():
        err = np.abs(hat[win] - lam[win])
        print(f"raw |λ̂−λ| median over lift/hold: {np.median(err):.3f} N ({100 * np.median(err / lam[win]):.1f} %), "
              f"contact error {'-' if ce is None else f'{1e3 * ce:.1f} mm'}")
    print(f"force plot → {plot_path}")
    rend.close()
    est.close()


def running(sim, duration: float | None, n: int) -> bool:
    """Run-loop condition: ``n`` control steps done so far; ``duration`` = total simulated time [s] (idle and
    approach included), else the legacy stop at ``sim.t_nominal = T_MAX_S``."""
    if duration is None:
        return sim.t_nominal < T_MAX_S
    return n < int(round(float(duration) / sim.dt))


def plot_t_max(trace, duration: float | None = None) -> float:
    """Plot time axis: the run duration if set, else the whole run rounded up to 0.5 s."""
    if duration is not None:
        return float(duration)
    return float(np.ceil(2.0 * trace.t[-1] - 1e-6) / 2.0)


def write_grid_video(path: Path, frames, trace, sim, rend: PandaSceneRenderer, args, view, info: dict, *,
                     ema: float) -> None:
    """2 × 2 video: overview with the status panel | gripper close-up / deformation estimate | force estimate."""
    lam_hat = np.asarray(sim.log["lam_meas"], float)
    if ema < 1.0:
        lam_hat = display_force_estimate(lam_hat, ema=ema)
    est_label = "estimate" + (" (smoothed)" if ema < 1.0 else "")
    force_est = lam_hat[np.asarray(trace.log_index)]
    plots = grid_video.PlotPanels(trace, VIDEO_PANEL, t_max=plot_t_max(trace, args.duration), force_est=force_est,
                                  est_label=est_label, finger_length=sim.mech.model.geometry.length)
    cbar = grid_video.colorbar_image(rend.layout.colormap, rend.layout.colormap_max_mm)
    import time

    t0 = time.perf_counter()
    video = RGBVideoWriter(path, fps=1.0 / (VIDEO_EVERY * sim.dt))
    for i, (fr, lookat) in enumerate(frames):
        rend.set_frame(fr)
        main = rend.render(*VIDEO_PANEL, view, robot=args.robot, fem="plain", arrows=False)
        zoom = rend.render(*VIDEO_PANEL, closeup_camera(lookat), robot=args.robot, fem="cmap")
        main = draw_status(main, info, trace, i, force_est, shape_scale=args.deform_scale, scale=GRID_PANEL_SCALE)
        zoom = grid_video.paste_right(zoom, cbar)
        video.write(grid_video.grid(main, zoom, plots.deformation(i), plots.force(i)))
    dt = time.perf_counter() - t0
    print(f"[panda] video → {video.close()}  ({video.n_frames} frames, {1e3 * dt / max(video.n_frames, 1):.0f} ms/frame)")


def squeeze_camera(lookat: np.ndarray) -> FreeCamera:
    """Story close-up, front-right of the fingertips: the near finger's |u| field and both force arrows."""
    return FreeCamera(lookat=lookat, distance=0.21, azimuth=-60.0, elevation=-40.0)


def framing_camera(v: FreeCamera, p: np.ndarray, uv: tuple[float, float], size: tuple[int, int],
                   fovy_deg: float | None = None) -> FreeCamera:
    """Camera with the orientation and distance of ``v``, panned so world point ``p`` is seen at
    pixel ``uv`` (used to centre the gripper in the part of the frame left free by the plot sidebar)."""
    fovy = v.fovy if fovy_deg is None else float(fovy_deg)
    fwd, up, right = v.basis()
    f = 0.5 * size[1] / np.tan(0.5 * np.radians(fovy))
    dx, dy = (uv[0] - 0.5 * size[0]) * v.distance / f, (uv[1] - 0.5 * size[1]) * v.distance / f
    return FreeCamera(lookat=np.asarray(p, float) - dx * right + dy * up, distance=v.distance,
                      azimuth=v.azimuth, elevation=v.elevation, fovy=fovy)


def write_story_video(path: Path, story_frames, frames, trace, sim, rend: PandaSceneRenderer, args, info: dict, *,
                      ema: float, nopanel_path: Path | None = None) -> None:
    """One-view video in real time with a moving camera and the status panel top-left: overview
    while idle and approaching; the camera dollies in to a close-up arriving at first touch, where
    the |u| colour map and the normal-force arrows (red measured by the feedback, black ground truth) fade in for
    the squeeze; then it dollies back out (panned left) for lift / hold, and a white sidebar with
    the deformation-and-contact and force plots fades in on the right."""
    phase = np.asarray(trace.phase)
    sq = np.nonzero(phase == "squeeze")[0]
    touch = np.nonzero((phase == "squeeze") & (np.asarray(trace.lam_true) > 0.02))[0]
    if len(sq) == 0 or len(touch) == 0:
        raise RuntimeError("no squeeze with contact in the run")
    s0, s1 = int(touch[0]), int(sq[-1]) + 1  # squeeze shot: first touch → end of the squeeze
    lam_hat = np.asarray(sim.log["lam_meas"], float)
    if ema < 1.0:
        lam_hat = display_force_estimate(lam_hat, ema=ema)
    force_est = lam_hat[np.asarray(trace.log_index)]
    # time series of the video, for figures drawn outside the video (paper)
    np.savez(Path(path).with_name("trace.npz"), **trace.arrays(), force_est=force_est,
             phase=np.asarray(trace.phase), force_target=trace.force_target, hold_force=trace.hold_force)
    panels = grid_video.PlotPanels(trace, VIDEO_PANEL, t_max=plot_t_max(trace, args.duration), force_est=force_est,
                                   est_label="estimate" + (" (smoothed)" if ema < 1.0 else ""),
                                   finger_length=sim.mech.model.geometry.length)
    plots = grid_video.SidebarPlots(panels, STORY_PLOT, est_label=info.get("label", "measured"))
    cbar = grid_video.colorbar_image(rend.layout.colormap, rend.layout.colormap_max_mm, size=(240, 520), fontsize=26)
    W, H = STORY_SIZE
    fovy = rend.fovy
    pw, ph = STORY_PLOT
    side_x = W - pw - 2 * 24  # white sidebar: 24 px margin around the plots, full height
    wide = overview_camera_video()
    # lift / hold: the held object right of and below the middle of the free part, so the hand (to its
    # left) and the object stay clear of the status panel (top-left) and the sidebar
    lift_view = overview_camera_video()
    lift_view.distance = 0.50
    wide_out = framing_camera(lift_view, frames[-1][1], (0.70 * side_x, 0.60 * H), STORY_SIZE, fovy)
    from PIL import Image

    def camera_t(i: int) -> float:  # 0 overview … 1 close-up; in-move ends at first touch, out-move starts after the squeeze
        if i < s1:
            return smooth((i - (s0 - STORY_MOVE)) / STORY_MOVE)
        return 1.0 - smooth((i - s1) / STORY_MOVE)

    def style_t(i: int) -> float:  # colour map + arrows: in after first touch, out at the end of the squeeze
        return min(smooth((i - s0) / STORY_FADE), 1.0 - smooth((i - s1) / STORY_FADE))

    def sidebar_t(i: int) -> float:  # sidebar + plots: in during the last part of the move back out
        return smooth((i - (s1 + STORY_MOVE - STORY_FADE)) / STORY_FADE)

    def sidebar(img: np.ndarray, i: int, a: float) -> np.ndarray:
        """Opaque white column on the right (no scene behind or between the plots), plots evenly spaced."""
        out = img.astype(np.float32)
        side = np.full((H, W - side_x, 3), 255.0, np.float32)
        y0 = (H - ph) // 2
        side[y0:y0 + ph, 24:24 + pw] = plots(i)
        out[:, side_x:] = (1.0 - a) * out[:, side_x:] + a * side
        return np.round(out).astype(np.uint8)

    import time

    t0 = time.perf_counter()
    video = RGBVideoWriter(path, fps=1.0 / (VIDEO_EVERY * sim.dt))
    # optional second stream: the identical frames without the status panel
    bare = None if nopanel_path is None else RGBVideoWriter(nopanel_path, fps=1.0 / (VIDEO_EVERY * sim.dt))
    for i, (fr_plain, lookat) in enumerate(frames):
        t_cam = camera_t(i)
        cam = blend_camera(wide if i < s1 else wide_out, squeeze_camera(lookat), t_cam)
        a = style_t(i)
        plain = None
        if a < 1.0:
            rend.set_frame(fr_plain)
            plain = rend.render(W, H, cam, robot=args.robot, fem="plain", arrows=False)
        if a > 0.0:
            rend.set_frame(story_frames[i])
            styled = rend.render(W, H, cam, robot=args.robot, fem="cmap", arrows=True)
            if i == s1 - 1:  # end of the squeeze: still without any text, for figures drawn elsewhere (paper)
                Image.fromarray(styled).save(Path(path).with_name("still_squeeze.png"))
            styled = _arrow_labels(grid_video.paste_right(styled, cbar, margin=24, top=110), story_frames[i], cam, fovy,
                                   est_text=f"{info.get('label', 'measured')} force")
            img = styled if plain is None else np.round(a * styled + (1.0 - a) * plain).astype(np.uint8)
        else:
            img = plain
        if i == len(frames) - 1:  # last frame, scene only (no sidebar, no panel)
            Image.fromarray(img).save(Path(path).with_name("still_end.png"))
        b = sidebar_t(i)
        if b > 0.0:
            img = sidebar(img, i, b)
        if bare is not None:
            bare.write(img)
        video.write(draw_status(img, info, trace, i, force_est, shape_scale=args.deform_scale, scale=STORY_PANEL_SCALE))
    dt = time.perf_counter() - t0
    print(f"[panda] story video → {video.close()}  ({video.n_frames} frames, {1e3 * dt / max(video.n_frames, 1):.0f} ms/frame "
          "incl. plots, panel and encoding)")
    if bare is not None:
        print(f"[panda] story video without status panel → {bare.close()}  ({bare.n_frames} frames)")


# ------------------------------------------------------------------------------------------------ video pipeline (CLAUDE.md)
# (1) states -> <run_dir>/states/, (2) clips rendered from them -> <run_dir>/clips/main.mp4 (overview with the status panel, normal
# speed) and clips/closeup_grip.mp4 (the grip in REAL TIME, faces of the fingers coloured by face strain, mesh lines dark),
# (3) <run_dir>/video.mp4 by cutting: main up to the start of the closing, the close-up, main again from the end of the grip.
def grip_window(sim) -> dict:
    """Phase times from the control log [s of simulation time]: first step the jaws move (closing start), grip complete (first step of
    ``grip_hold``, the arm holds still), start of the lift, and the first time the true force reaches 99 % of the target."""
    L = sim.log
    t = np.asarray(L["t"], float)
    op = np.asarray(L["opening"], float)
    ph = np.asarray(L["phase"])
    lam = np.asarray(L["lam_true"], float)
    moving = np.nonzero(op < op[0] - 1e-9)[0]
    lift = np.nonzero(ph == "lift")[0]
    hold = np.nonzero(ph == "grip_hold")[0]
    done = hold if len(hold) else lift             # the grip is complete when the arm starts to hold (or to lift when there is no hold phase)
    tgt = float(sim.grasp.force_target)
    reach = np.nonzero(lam >= 0.99 * tgt)[0]
    out = {"t_closing_start_s": float(t[moving[0] - 1]) if len(moving) else None,
           "t_grip_complete_s": float(t[done[0]]) if len(done) else None,
           "t_hold_start_s": float(t[hold[0]]) if len(hold) else None, "t_lift_start_s": float(t[lift[0]]) if len(lift) else None,
           "t_force_at_99pct_target_s": float(t[reach[0]]) if len(reach) else None, "force_target_N": tgt}
    if out["t_closing_start_s"] is not None and out["t_grip_complete_s"] is not None:
        out["grip_duration_s"] = out["t_grip_complete_s"] - out["t_closing_start_s"]
    return out


def save_pipeline_states(run_dir: Path, frames, trace, info: dict, k_show: float, ema_force_est, win: dict, fps: float) -> Path:
    """Step 1: per video frame (every ``VIDEO_EVERY`` control steps) the robot, the finger nodes (drawn shape), the object pose and the
    status-panel series, float32 compressed, to ``run_dir/states/``."""
    import json

    d = Path(run_dir) / "states"
    d.mkdir(parents=True, exist_ok=True)
    fr = [f for f, _ in frames]
    np.savez_compressed(
        d / "states.npz", t=np.asarray(trace.t, np.float32), phase=np.asarray(trace.phase),
        q_arm=np.stack([f.q_arm for f in fr]).astype(np.float32), opening=np.array([f.finger_opening for f in fr], np.float32),
        nodes_left=np.stack([f.nodes_left for f in fr]).astype(np.float32), nodes_right=np.stack([f.nodes_right for f in fr]).astype(np.float32),
        umag=np.stack([f.umag_left for f in fr]).astype(np.float32), object_center=np.stack([f.object_center for f in fr]).astype(np.float32),
        object_R=np.stack([f.object_R for f in fr]).astype(np.float32), object_size=np.stack([f.object_size for f in fr]).astype(np.float32),
        panel=np.stack([np.asarray(getattr(trace, k), np.float32) for k in ("lam_true", "contact_est", "contact_true", "defl_est", "defl_true",
                                                                           "sense_hz", "lam_meas")]), force_est=np.asarray(ema_force_est, np.float32))
    (d / "meta.json").write_text(json.dumps({"info": {k: (v if not isinstance(v, float) or np.isfinite(v) else None) for k, v in info.items()},
                                             "deform_scale_drawn": k_show, "grip": win, "video_every": VIDEO_EVERY, "fps": fps,
                                             "force_target": float(trace.force_target), "hold_force": float(trace.hold_force),
                                             "units": "t [s], q [rad], nodes [m] world, opening [m]"}, indent=1, default=float))
    return d


def load_pipeline_states(d: Path):
    """Step 2 input: ``(PandaFrames, trace-like, info, k_show, force estimate, grip window, fps)`` from ``save_pipeline_states``."""
    import json
    from types import SimpleNamespace

    d = Path(d)
    z, m = np.load(d / "states.npz"), json.loads((d / "meta.json").read_text())
    n = len(z["t"])
    from ..rendering.scene_renderer import PandaFrame

    frames = [PandaFrame(q_arm=z["q_arm"][i].astype(float), nodes_left=z["nodes_left"][i].astype(float), nodes_right=z["nodes_right"][i].astype(float),
                         umag_left=z["umag"][i].astype(float), umag_right=z["umag"][i].astype(float), object_center=z["object_center"][i].astype(float),
                         object_R=z["object_R"][i].astype(float), object_size=z["object_size"][i].astype(float),
                         finger_opening=float(z["opening"][i])) for i in range(n)]
    P = z["panel"].astype(float)
    trace = SimpleNamespace(t=z["t"].astype(float), phase=list(z["phase"]), lam_true=P[0], contact_est=P[1], contact_true=P[2], defl_est=P[3],
                            defl_true=P[4], sense_hz=P[5], lam_meas=P[6] if len(P) > 6 else z["force_est"].astype(float),
                            force_target=float(m.get("force_target", 0.0)), hold_force=float(m.get("hold_force", 0.0)))
    info = {k: (("" if k == "sensing_note" else np.nan) if v is None else v) for k, v in m["info"].items()}
    return frames, trace, info, float(m["deform_scale_drawn"]), z["force_est"].astype(float), m["grip"], float(m["fps"])


def status_extra_rows(info: dict, red: float) -> list:
    """Rows at the end of the status panel of ``video_detailed.mp4``: the heat-map scale and the measured simulation speed (no playback rate: the
    videos play in real time, rule of 2026-11-14). The timer covers ``sim.step()`` only (arm inverse kinematics along the planned path, jaw force
    control, the finger as a linear model whose unit-load responses were computed once beforehand, ground-truth force feedback: no camera network
    and nothing replayed); the loop speed with the frame preparation (``loop_rtf``) is not shown."""
    rtf, load, ncpu = info.get("physics_rtf"), info.get("loadavg"), info.get("n_cpu")
    speed = "not measured" if rtf is None else f"{rtf:.0f}x real time"
    note = None if rtf is None else (f"step loop alone ({info.get('physics_wall_s', 0.0):.2f} s for {info.get('physics_wall_s', 0.0) * rtf:.0f} s): arm IK, jaw force control,\n"
                                      f"linear finger model (precomputed responses), true-force feedback, no vision;\n"
                                      f"machine {'loaded' if load and ncpu and load > 0.5 * ncpu else 'not loaded'}, load average {load:.0f}")
    return [Row("Face strain", [Cell("0"), Cell(f"\u2265 {red:.2g}")], colorbar="white_redff", rule=True),
            Row("Simulation speed", [Cell(speed)], note=note, rule=True)]


def render_pipeline_clips(run_dir: Path, rend: PandaSceneRenderer, mesh, frames, trace, info, k_show, force_est, win, fps: float,
                          robot="visual", finger_length: float | None = None) -> dict:
    """Step 2: ``clips/main_{clean,detailed}.mp4`` and ``clips/closeup_grip_{clean,detailed}.mp4`` from saved states (no physics): clean = the view
    only (fingers carry the face heat map, mesh lines only in the close-up), detailed = the same frames plus the status panel. The animated
    force / deflection / contact plots are written to their own files ``clips/plot_deformation.mp4`` and ``clips/plot_force.mp4``."""
    from ..rendering import closeup as cu

    clips = Path(run_dir) / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    t = np.asarray(trace.t, float)
    # storyline: approach and grip in the wide main view; the grip is complete, the arm holds still; after HOLD_MARGIN_S the camera dollies in
    # (MOVE_S), the close-up stays CLOSEUP_S, the camera dollies out (MOVE_S), then the arm lifts in the wide view again
    ia = int(np.argmax(t >= win["t_grip_complete_s"] + HOLD_MARGIN_S + MOVE_S - 1e-4))      # first frame on the close-up camera
    ib = int(np.argmax(t >= win["t_grip_complete_s"] + HOLD_MARGIN_S + MOVE_S + CLOSEUP_S - 1e-4))   # first frame of the move out
    if win.get("t_lift_start_s") is not None and t[min(ib + int(round(MOVE_S * fps)), len(t) - 1)] > win["t_lift_start_s"] + 1e-6:
        raise RuntimeError("the lift starts before the camera is back on the main view: lengthen arm.grip_hold_s")
    wide = overview_camera_wide()
    W, H = STORY_SIZE
    F_fin, rest = mesh.surface_faces, mesh.nodes
    red = max(1e-12, cu.red_end([cu.finger_face_values(rest, F_fin, getattr(f, f"nodes_{s}"), k_show) for f in frames for s in ("left", "right")]))
    extra = status_extra_rows(info, red)
    panel = lambda i: (lambda im: draw_status(im, info, trace, i, force_est, shape_scale=k_show, scale=VIDEO_PANEL_SCALE, extra=extra))
    pm = cu.PairWriter(clips / "main", fps)
    for i, fr in enumerate(frames):
        pm.write(cu.finger_closeup_image(rend, fr, wide, STORY_SIZE, F_fin, rest, k_show, red, lines_alpha=0.0, bar=False), panel(i))
    pm.close()
    last = frames[min(ib, len(frames) - 1)]
    near = "left"
    sq = squeeze_camera(np.asarray(last.object_center, float))
    if (np.linalg.norm(np.asarray(last.nodes_right, float).mean(axis=0) - sq.position) < np.linalg.norm(np.asarray(last.nodes_left, float).mean(axis=0) - sq.position)):
        near = "right"
    i_tip = int(np.argmax(np.asarray(last.umag_left, float)))
    zoom = wide.distance / CLOSEUP_DIST
    # the close-up clip starts and ends on the main camera at the same frames as the main clip (cuts invisible): the camera dollies in
    # during the n_move frames before the close-up (smoothstep), stays on the close-up, dollies back out; the mesh lines fade in when the
    # camera has arrived and out before it leaves
    n_move, n_fade = int(round(MOVE_S * fps)), int(round(FADE_S * fps))
    i_s, i_e = max(ia - n_move, 0), min(ib + n_move, len(frames))
    pc = cu.PairWriter(clips / "closeup_grip", fps)
    stills = {j: ia + int(f * (ib - 1 - ia)) for j, f in enumerate((0.0, 0.25, 0.5, 0.75, 1.0))}
    stills.update({"move_in": ia - n_move // 2, "move_out": ib + n_move // 2})
    from PIL import Image

    for i in range(i_s, i_e):
        fr = frames[i]
        close = FreeCamera(lookat=np.asarray(getattr(fr, f"nodes_{near}"), float)[i_tip], distance=CLOSEUP_DIST, azimuth=-60.0, elevation=-40.0)
        tm, alpha = window_schedule(i, ia, ib, n_move, n_fade)
        cam = blend_camera(wide, close, tm)
        img = cu.finger_closeup_image(rend, fr, cam, STORY_SIZE, F_fin, rest, k_show, red, lines_alpha=alpha, bar=False)
        for j, ci in list(stills.items()):
            if ci == i:
                Image.fromarray(img).save(Path(run_dir) / (f"still_closeup_{j}.png" if isinstance(j, int) else f"still_{j}.png"))
                stills.pop(j)
        pc.write(img, panel(i))
    pc.close()
    if finger_length is not None:
        from . import grid_video

        gt = grid_video.GridTrace(t=list(t), phase=list(trace.phase), defl_true=list(trace.defl_true), defl_est=list(trace.defl_est), lam_true=list(trace.lam_true),
                                  lam_meas=list(trace.lam_meas), contact_true=list(trace.contact_true), contact_est=list(trace.contact_est),
                                  force_target=trace.force_target, hold_force=trace.hold_force)
        panels = grid_video.PlotPanels(gt, VIDEO_PANEL, t_max=float(t[-1]), force_est=force_est, est_label="estimate", finger_length=finger_length)
        wd, wf = RGBVideoWriter(clips / "plot_deformation.mp4", fps=fps), RGBVideoWriter(clips / "plot_force.mp4", fps=fps)
        for i in range(len(t)):
            wd.write(panels.deformation(i))
            wf.write(panels.force(i))
        wd.close()
        wf.close()
    return {"cut_frame_start": i_s, "cut_frame_end": i_e, "closeup_frame_start": ia, "closeup_frame_end": ib, "move_frames": n_move, "fade_frames": n_fade,
            "fps": fps, "zoom": zoom, "red_end_face_strain_p99": red, "n_frames_main": len(frames), "n_frames_closeup": i_e - i_s}


def assemble_pipeline(run_dir: Path, c: dict) -> dict:
    """Step 3: ``video_clean.mp4`` and ``video_detailed.mp4`` = main frames before the camera move, the close-up clip (it starts and ends on the
    main camera at the same frames: no visible cut), main frames after it."""
    import subprocess

    ia, ib = c["cut_frame_start"], c["cut_frame_end"]
    W, H = STORY_SIZE   # every input is fitted into this size keeping its aspect ratio (letterbox), never stretched
    fit = f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar=1"
    fc = (f"[0:v]{fit},split[m1][m2];[m1]trim=start_frame=0:end_frame={ia},setpts=PTS-STARTPTS[a];[1:v]{fit},setpts=PTS-STARTPTS[c];"
          f"[m2]trim=start_frame={ib},setpts=PTS-STARTPTS[b];[a][c][b]concat=n=3:v=1:a=0[v]")
    clips = Path(run_dir) / "clips"
    for kind in ("clean", "detailed"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(clips / f"main_{kind}.mp4"), "-i", str(clips / f"closeup_grip_{kind}.mp4"),
                        "-filter_complex", fc, "-map", "[v]", "-r", f"{c['fps']:.6f}", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", str(Path(run_dir) / f"video_{kind}.mp4")], check=True)
    fps = c["fps"]
    return {"cut_1_at_s": ia / fps, "cut_2_at_s": ib / fps, "closeup_s": (ib - ia) / fps}


def project_free_camera(cam: FreeCamera, p: np.ndarray, size: tuple[int, int], fovy_deg: float | None = None) -> np.ndarray:
    """Pixel (u right, v down) of world point ``p`` seen by a free camera (its own ``fovy`` unless given)."""
    c = cam if fovy_deg is None else FreeCamera(cam.lookat, cam.distance, cam.azimuth, cam.elevation, float(fovy_deg))
    return c.project(p, size)


def _arrow_labels(img: np.ndarray, fr, cam: FreeCamera, fovy_deg: float, *,
                  est_text: str = "measured force") -> np.ndarray:
    """``est_text`` / 'ground truth' written at the tail of the arrows on the right of the image
    (kept inside the frame)."""
    from PIL import Image, ImageDraw, ImageFont

    im = Image.fromarray(np.asarray(img, np.uint8))
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 46)
    except OSError:
        font = ImageFont.load_default()
    size = (im.width, im.height)
    for rgba, text in ((OUT_EST_RGBA, est_text), (OUT_GT_RGBA, "ground truth")):
        arrows = [a for a in fr.arrows if tuple(a[2]) == tuple(rgba)]
        if not arrows:
            continue
        tails = [project_free_camera(cam, a[0], size, fovy_deg) for a in arrows]
        tips = [project_free_camera(cam, a[0] + a[1], size, fovy_deg) for a in arrows]
        k = int(np.argmax([t[0] for t in tails]))  # the arrow further right has room for the text
        tail, tip = tails[k], tips[k]
        away = tail - tip
        away = away / max(np.linalg.norm(away), 1e-6)
        x, y = tail + 18.0 * away
        rgb = tuple(int(255 * c) for c in rgba[:3])
        w = d.textlength(text, font=font)
        x0 = float(np.clip(x if away[0] >= 0 else x - w, 12.0, im.width - 12.0 - w))
        d.text((x0, y - 27), text, fill=rgb, font=font, stroke_width=5, stroke_fill=(255, 255, 255))
    return np.asarray(im)


def live_status_rows(sim, info: dict, probe) -> list[Row]:
    """Status rows from the current sim state (interactive viewer)."""
    st = sim.grasp.state
    c = sim.feedback.located_contact()
    g = sim.grasp
    hz = g.sensing_rate_hz()
    return status_rows(info, t=sim.t, phase=sim.phase, force=(st.lam_meas if (hz is not None or not info.get("sensing_note")) else np.nan, st.lam_true),
                       contact=(np.nan if c is None else 1e3 * float(np.asarray(c)[0]), 1e3 * float(sim.mech.contact_local[0])),
                       tip=probe(sim), sense_hz=np.nan if hz is None else hz,
                       sense_p99_ms=np.nan if hz is None else g.sensing_p99_ms(), sense_n=len(g.measure_s),
                       sense_scope="so far")


LIVE_PANEL_SCALE = 0.8
LIVE_PANEL_DT = 0.1      # [s] of sim time between status-panel value updates
LIVE_PANEL_WALL = 0.5    # [s] of wall time between updates while the sim time stands still (fps row)
LIVE_STEP_BUDGET = 1 / 15  # [s] of wall time per window frame spent catching the sim up with the clock
LIVE_MAX_LAG = 0.25      # [s] the sim may fall behind the wall clock before the backlog is dropped
LIVE_IDLE_DT = 1 / 60    # [s] of wall time per window frame at least once the sim is done (window kept open)


class LiveLoop:
    """Simulation and display of the live window, decoupled.

    Real time (default): the sim follows the wall clock: :meth:`advance` runs as many ``sim.step()`` as
    needed to keep sim time equal to wall time, at most :data:`LIVE_STEP_BUDGET` of wall time per window
    frame; a backlog over :data:`LIVE_MAX_LAG` is dropped (the clock is re-anchored), so a slow sim runs
    below real time instead of spiralling. Fast mode (``realtime=False``, key T in the window): as many
    steps per frame as fit in :data:`LIVE_STEP_BUDGET`, regardless of the clock, so a fast sim runs ahead
    of real time and the window stays responsive. :meth:`draw` renders the current state and shows it
    without a host round trip of the image: with the OpenGL backend straight into the current window's
    framebuffer, with the Taichi backend into a GPU field for ``ti.ui.Canvas.set_image``. The status
    panel's values are refreshed every :data:`LIVE_PANEL_DT` of sim time and composited on the GPU.
    The panel shows rendering and physics apart: ``fps`` (window frames per second, capped by vsync at
    the display refresh rate) and ``fps_max`` (the frame rate the drawing alone could reach: frames per
    second of frame + render + panel + present work, without the sim steps and the wait for the display);
    ``phys_sps`` / ``phys_rtf`` (sim steps and sim seconds per second of ``sim.step()`` work, i.e. how fast
    the physics alone could run; a background stepper reports its ``step_wall``); ``rtf`` (sim seconds per
    wall second, what the window actually runs at) and the mode. Once the sim is done, these statistics
    stay at their last values and the panel shows that the run has finished.

    Other simulations plug in with ``frame_fn(sim) -> PandaFrame`` and ``rows_fn(sim) -> list[Row]``
    (optionally ``camera_fn(sim, frame, view) -> camera``, a camera that moves with the frame)
    (then ``sim`` needs ``step()``, ``t``, ``dt`` and, optionally, ``done``). A sim that is not ready yet
    (e.g. while its reduced model is being built) sets the instance attribute ``waiting``: no steps are
    run and the clock is held, as when paused, and the panel says so (``wait_text``, Esc cancels)."""

    def __init__(self, sim, rend: PandaSceneRenderer, info: dict, *, size=(1280, 720), robot: str = "visual",
                 duration: float | None = None, clock=None, realtime: bool = True, frame_fn=None, rows_fn=None,
                 panel: StatusPanel | None = None, column_titles=None, fem: str = "cmap", camera_fn=None) -> None:
        import time

        self.sim, self.rend, self.info, self.robot, self.duration = sim, rend, info, robot, duration
        self.W, self.H = size
        self.clock = time.perf_counter if clock is None else clock
        self.realtime = bool(realtime)
        self.frame_fn, self.rows_fn, self.fem = frame_fn, rows_fn, fem
        self.camera_fn = camera_fn  # (sim, frame, view) -> camera of the frame (moving camera), or None
        self.panel = PANEL if panel is None else panel
        self.column_titles = (panel_columns(info.get("label", "measured")) if column_titles is None and frame_fn is None
                              else column_titles)
        if frame_fn is None:
            from .panda_view import SuperposedDisplacement

            self.disp = SuperposedDisplacement(sim.mech)
            self.probe = grid_video.TipProbe(sim, displacement=self.disp)
        self.win = rend.window_image(self.W, self.H)
        self.n = 0                      # sim steps run
        self.frames = 0                 # window frames drawn
        self.paused = False
        self.fps = self.fps_max = self.rtf = self.phys_sps = self.phys_rtf = float("nan")
        self._phys_wall = 0.0  # [s] spent in sim.step() called from advance (direct stepping)
        self._work = [0.0, 0]  # [s] of work and frames since the last stats update (for fps_max)
        self.external_work = False  # True: the window loop reports the work time per frame (add_work)
        now = self.clock()
        self._anchor = (now, float(sim.t))  # (wall, sim time) the clock is measured from
        self._stat = (now, float(sim.t), 0, 0.0)
        self._panel_at = (-np.inf, -np.inf)  # (sim time, wall) of the last panel update
        self._panel_rows = None
        self.timing: dict[str, float] = {}  # [s] of the last advance / draw, per stage

    @property
    def done(self) -> bool:
        d = getattr(self.sim, "done", None)
        if isinstance(d, bool) and self.duration is None:
            return d
        return not running(self.sim, self.duration, self.n)

    @property
    def waiting(self) -> bool:
        return bool(getattr(self.sim, "__dict__", {}).get("waiting", False))

    def set_realtime(self, realtime: bool) -> None:
        """Switch between real time (sim locked to the wall clock) and fast (as many steps as fit)."""
        if bool(realtime) != self.realtime:
            self.realtime = bool(realtime)
            self._anchor = (self.clock(), float(self.sim.t))
            self._panel_at = (-np.inf, -np.inf)

    def set_paused(self, paused: bool) -> None:
        if paused != self.paused:
            self.paused = paused
            self._anchor = (self.clock(), float(self.sim.t))
            self._panel_at = (-np.inf, -np.inf)

    def advance(self) -> int:
        """Run the sim steps due by the wall clock (within the budget); returns how many ran."""
        sim, now = self.sim, self.clock()
        if self.paused or self.waiting:
            self._anchor = (now, float(sim.t))
            return 0
        deadline, k = now + LIVE_STEP_BUDGET, 0
        if not self.realtime:  # fast: fill the frame budget, no clock
            while not self.done and (k == 0 or self.clock() < deadline):
                self._timed_step()
                self.n += 1
                k += 1
            t = self.clock()
            self._anchor = (t, float(sim.t))
            self.timing["step"] = t - now
            return k
        target = self._anchor[1] + (now - self._anchor[0])
        while sim.t + 0.5 * sim.dt < target and not self.done and (k == 0 or self.clock() < deadline):
            self._timed_step()
            self.n += 1
            k += 1
        t = self.clock()
        if target - sim.t > LIVE_MAX_LAG:  # too far behind: drop the backlog
            self._anchor = (t, float(sim.t))
        self.timing["step"] = t - now
        return k

    def _timed_step(self) -> None:
        t = self.clock()
        self.sim.step()
        self._phys_wall += self.clock() - t

    def _physics_wall(self) -> float:
        """[s] of ``sim.step()`` work so far (a background stepper times the steps on its thread)."""
        w = getattr(self.sim, "__dict__", {}).get("step_wall")
        return float(w) if w is not None else self._phys_wall

    def _stats(self) -> None:
        if self.done:  # finished: keep the statistics of the run (the window may stay open on the final state)
            return
        now = self.clock()
        t0, s0, f0, p0 = self._stat
        if now - t0 >= 0.5:
            sim_t, pw = float(self.sim.t), self._physics_wall()
            self.fps = (self.frames - f0) / (now - t0)
            if not self.waiting:
                self.rtf = (sim_t - s0) / (now - t0)
            if pw - p0 > 1e-6 and sim_t > s0 and not self.waiting:
                self.phys_rtf = (sim_t - s0) / (pw - p0)
                self.phys_sps = self.phys_rtf / float(self.sim.dt)
            self._stat = (now, sim_t, self.frames, pw)
            if self._work[1] > 0 and self._work[0] > 0:
                self.fps_max = self._work[1] / self._work[0]
            self._work = [0.0, 0]

    def panel_rows(self) -> list[Row]:
        rows = self.rows_fn(self.sim) if self.rows_fn is not None else live_status_rows(self.sim, self.info, self.probe)
        mode = "real time" if self.realtime else "fast"
        if not np.isfinite(self.fps):
            render = "measuring"
        else:
            render = f"{self.fps:.0f} fps" + (f" (max {self.fps_max:.0f})" if np.isfinite(self.fps_max) else "")
        physics = ("measuring" if not np.isfinite(self.phys_sps)
                   else f"{self.phys_sps:.0f} steps/s ({self.phys_rtf:.2f}× real time max)")
        rows.append(Row("Rendering", [Cell(render)], rule=True))
        rows.append(Row("Physics", [Cell(physics)]))
        if self.waiting:
            wait = str(getattr(self.sim, "__dict__", {}).get("wait_text", "waiting"))
            rows.append(Row("Simulation", [Cell(wait), Cell("Esc to cancel" if not self.done else "Esc to close",
                                                            DIM_RGB, font="small")]))
            return rows
        if self.done:
            rows.append(Row("Simulation", [Cell("finished"), Cell("Esc to close", DIM_RGB, font="small")]))
            rows.append(Row("Mode", [Cell(mode)]))
            return rows
        speed = "paused" if self.paused else ("measuring" if not np.isfinite(self.rtf) else f"{self.rtf:.2f}× real time")
        rows.append(Row("Simulation", [Cell(speed)]))
        rows.append(Row("Mode", [Cell(mode), Cell("T: real time / fast", DIM_RGB, font="small")]))
        return rows

    def draw(self, view: FreeCamera):
        """Render the current state into the window (OpenGL: the window framebuffer; Taichi: the
        canvas field, returned)."""
        c = self.clock
        t0 = c()
        fr = self.frame_fn(self.sim) if self.frame_fn is not None else panda_frame(self.sim, displacement=self.disp)
        if self.camera_fn is not None:
            view = self.camera_fn(self.sim, fr, view)
        t1 = c()
        self.rend.set_frame(fr)
        ss = 2 if self.rend.backend == "taichi" else None  # Taichi: 2 x 2 supersampling; OpenGL: default MSAA
        frame = self.rend.render(self.W, self.H, view, robot=self.robot, fem=self.fem, supersample=ss, to_numpy=False)
        t2 = c()
        self._stats()
        sim_t, wall = float(self.sim.t), c()
        if sim_t - self._panel_at[0] >= LIVE_PANEL_DT - 1e-9 or wall - self._panel_at[1] >= LIVE_PANEL_WALL:
            self._panel_at = (sim_t, wall)
            layers = self.panel.layers((self.H, self.W), self.panel_rows(), scale=LIVE_PANEL_SCALE,
                                       column_titles=self.column_titles)
            self.win.set_panel(layers)
        t3 = c()
        field = self.win.update(frame)
        t4 = c()
        self.frames += 1
        if self.frames == 1:  # the first frame compiled the kernels: start the clock now
            now = c()
            self._anchor, self._stat = (now, sim_t), (now, sim_t, 1, self._physics_wall())
        self.timing.update(frame=t1 - t0, render=t2 - t1, panel=t3 - t2, present=t4 - t3)
        if self.frames > 1 and not self.external_work:
            self._work[0] += t4 - t0
            self._work[1] += 1
        return field

    def add_work(self, seconds: float) -> None:
        """Work time of one frame measured by the window loop (excluding the wait for the display)."""
        if self.frames > 1:
            self._work[0] += float(seconds)
            self._work[1] += 1


def orbit_pan(view: FreeCamera, cur: np.ndarray, last: np.ndarray | None, *, orbit: bool, pan: bool) -> None:
    """Mouse drag on the live view. ``cur``, ``last``: cursor in window fractions, y growing upward.
    Both drags move the scene with the cursor, as if grabbing it: orbit (dragging up raises the
    camera's line of sight, so the scene tips up) and pan alike."""
    if last is None:
        return
    if orbit:
        view.azimuth -= 180.0 * (cur[0] - last[0])
        view.elevation = float(np.clip(view.elevation + 90.0 * (cur[1] - last[1]), -89.0, 89.0))
    elif pan:
        _, up, right = view.basis()
        view.lookat = view.lookat - view.distance * ((cur[0] - last[0]) * right + (cur[1] - last[1]) * up)


def run_interactive(sim, rend: PandaSceneRenderer, args, info: dict, *, size=(1280, 720), view: FreeCamera | None = None,
                    title: str = "Compliant-finger simulator", live_kw: dict | None = None,
                    keep_open: bool = False) -> None:
    """Live window showing the scene renderer's image of the running grasp with the status panel;
    the sim runs on the wall clock and the window draws as often as it can (:class:`LiveLoop`).
    OpenGL backend: a GLFW window drawn by our shaders directly; Taichi backend: a GGUI canvas.
    Mouse: left drag orbits, right drag pans; keys W / S zoom, R resets the view, Space pauses,
    T switches between real time and fast, Esc closes. ``view``: initial camera (default the overview);
    ``live_kw``: extra :class:`LiveLoop` arguments (``frame_fn``, ``rows_fn``, ...). ``keep_open``: when
    the sim is done, keep the window open on the final state (view and panel still live, no more steps)
    until the user closes it; otherwise the window closes as soon as the sim is done."""
    if rend.backend == "gl":
        return run_interactive_gl(sim, rend, args, info, size=size, view=view, title=title, live_kw=live_kw,
                                  keep_open=keep_open)
    import time

    import taichi as ti

    W, H = size
    view = overview_camera() if view is None else view.copy()
    home = view.copy()
    live = LiveLoop(sim, rend, info, size=size, robot=getattr(args, "robot", "visual"),
                    duration=getattr(args, "duration", None), realtime=getattr(args, "realtime", True), **(live_kw or {}))
    window = ti.ui.Window(title, (W, H), vsync=True)
    canvas = window.get_canvas()
    last = None
    while window.running and (keep_open or not live.done):
        t_frame = time.perf_counter()
        quit_ = False
        for e in window.get_events(ti.ui.PRESS):
            if e.key == ti.ui.SPACE:
                live.set_paused(not live.paused)
            elif e.key in ("t", "T"):
                live.set_realtime(not live.realtime)
            elif e.key == ti.ui.ESCAPE:
                quit_ = True
        if quit_:
            break
        cur = np.asarray(window.get_cursor_pos(), float)  # window fractions, y up
        orbit_pan(view, cur, last, orbit=window.is_pressed(ti.ui.LMB), pan=window.is_pressed(ti.ui.RMB))
        last = cur
        if window.is_pressed("w"):
            view.distance *= 0.97
        if window.is_pressed("s"):
            view.distance /= 0.97
        if window.is_pressed("r"):
            view = home.copy()
        live.advance()
        canvas.set_image(live.draw(view))
        window.show()
        if keep_open and live.done:  # final state only: cap the redraw rate instead of spinning
            time.sleep(max(0.0, t_frame + LIVE_IDLE_DT - time.perf_counter()))
    print(f"phase={sim.phase} success={sim.success()}  ({live.frames} frames, {live.fps:.0f} fps shown (vsync), "
          f"max {live.fps_max:.0f} fps for the drawing alone; physics {live.phys_sps:.0f} steps/s = "
          f"{live.phys_rtf:.2f}× real time max; {live.rtf:.2f}× real time at the end)")


GL_PRESENT_ENV = "SIM_GL_PRESENT"  # live window presentation: auto (default), direct, copy or prime


def open_gl_window(title: str, size: tuple[int, int], *, vsync: bool = True, visible: bool = True):
    """A GLFW window with an OpenGL 4.1 core context (forward compatible, as macOS requires), made
    current; returns (window, moderngl context). On Linux with an X display the X11 build of GLFW
    is used (also under Wayland, through XWayland): the Wayland build's window decorations load GTK,
    which aborts on some desktops; set ``PYGLFW_LIBRARY_VARIANT=wayland`` to use Wayland anyway.
    ``SIM_GL_PRESENT=prime`` asks for NVIDIA PRIME render offload (window context on the NVIDIA GPU
    of a hybrid system)."""
    import os
    import sys

    if sys.platform.startswith("linux") and os.environ.get("DISPLAY"):
        os.environ.setdefault("PYGLFW_LIBRARY_VARIANT", "x11")
    if os.environ.get(GL_PRESENT_ENV, "").strip().lower() == "prime":
        os.environ.setdefault("__NV_PRIME_RENDER_OFFLOAD", "1")  # window context on the NVIDIA GPU
    import glfw
    import moderngl

    if not glfw.init():
        raise RuntimeError("GLFW could not be initialised (no display?)")
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 4)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 1)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
    glfw.window_hint(glfw.VISIBLE, bool(visible))
    if sys.platform.startswith("linux"):  # EGL like the headless context (GLX next to EGL fails on NVIDIA)
        glfw.window_hint(glfw.CONTEXT_CREATION_API, glfw.EGL_CONTEXT_API)
    win = glfw.create_window(int(size[0]), int(size[1]), title, None, None)
    if not win:
        glfw.terminate()
        raise RuntimeError("GLFW could not open an OpenGL 4.1 core window")
    glfw.make_context_current(win)
    glfw.swap_interval(1 if vsync else 0)
    # moderngl's default loader attaches to the current context (EGL or GLX on Linux, CGL, WGL); it
    # is used only while no default context is registered, so the headless one is set aside meanwhile
    store = moderngl._store
    prev, store.default_context = store.default_context, None
    try:
        ctx = moderngl.create_context(require=410)
    finally:
        store.default_context = prev
    return win, ctx


def run_interactive_gl(sim, rend: PandaSceneRenderer, args, info: dict, *, size=(1280, 720),
                       vsync: bool = True, max_seconds: float | None = None, on_frame=None,
                       view: FreeCamera | None = None, title: str = "Compliant-finger simulator",
                       live_kw: dict | None = None, keep_open: bool = False) -> LiveLoop:
    """:func:`run_interactive` with the OpenGL backend, in a GLFW window. When the window's context
    is on the renderer's GPU, the renderer draws in it (frame resolved on the GPU, drawn as a quad,
    the status panel blended on top; no host round trip). When it is not (hybrid graphics: display
    on an integrated GPU, rendering on a discrete one), the frame is rendered headless and copied
    through the host (``SIM_GL_PRESENT``: auto, direct, copy, or prime for NVIDIA render offload).
    ``max_seconds`` / ``on_frame(live)``: for timing runs; ``keep_open``: as in :func:`run_interactive`
    (``max_seconds`` still ends the loop). Returns the loop."""
    import os
    import time

    W, H = size
    view = overview_camera() if view is None else view.copy()
    home = view.copy()
    old_ctx = rend.r.ctx
    from ..rendering.gl_backend import current, set_restore

    with current(old_ctx):
        gpu = old_ctx.info["GL_RENDERER"]  # the renderer's GPU (queried before the window exists)
    win, ctx = open_gl_window(title, size, vsync=vsync)
    import glfw  # after open_gl_window, which picks the GLFW build

    set_restore(lambda: glfw.make_context_current(win))
    mode = os.environ.get(GL_PRESENT_ENV, "auto").strip().lower()
    if mode in ("auto", "prime"):  # draw in the window's context if it is on the renderer's GPU
        mode = "direct" if ctx.info["GL_RENDERER"] == gpu else "copy"
    if mode not in ("direct", "copy"):
        raise ValueError(f"{GL_PRESENT_ENV} must be auto, direct, copy or prime, got {mode!r}")
    if mode == "direct":
        rend.r.set_context(ctx)
    print(f"[live] window on {ctx.info['GL_RENDERER']}; renderer on {gpu}; "
          f"{'drawn in the window context' if mode == 'direct' else 'frames copied through the host'}")
    keys: list[int] = []
    glfw.set_key_callback(win, lambda w, key, sc, action, mods: keys.append(key) if action == glfw.PRESS else None)
    try:
        live = LiveLoop(sim, rend, info, size=size, robot=getattr(args, "robot", "visual"),
                        duration=getattr(args, "duration", None), realtime=getattr(args, "realtime", True),
                        **(live_kw or {}))
        live.win = rend.window_image(W, H, ctx=ctx)
        live.present_mode = mode
        live.external_work = True
        last = None
        t_end = None if max_seconds is None else time.perf_counter() + float(max_seconds)
        while not glfw.window_should_close(win) and (keep_open or not live.done):
            t_frame = time.perf_counter()
            glfw.poll_events()
            if glfw.KEY_ESCAPE in keys:
                break
            if keys.count(glfw.KEY_SPACE) % 2:
                live.set_paused(not live.paused)
            if keys.count(glfw.KEY_T) % 2:
                live.set_realtime(not live.realtime)
            keys.clear()
            ww, wh = glfw.get_window_size(win)
            x, y = glfw.get_cursor_pos(win)
            cur = np.array([x / max(ww, 1), 1.0 - y / max(wh, 1)])  # window fractions, y up
            orbit_pan(view, cur, last, orbit=glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS,
                      pan=glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS)
            last = cur
            if glfw.get_key(win, glfw.KEY_W) == glfw.PRESS:
                view.distance *= 0.97
            if glfw.get_key(win, glfw.KEY_S) == glfw.PRESS:
                view.distance /= 0.97
            if glfw.get_key(win, glfw.KEY_R) == glfw.PRESS:
                view = home.copy()
            live.win.viewport = (0, 0, *glfw.get_framebuffer_size(win))  # HiDPI: framebuffer ≠ window size
            live.advance()
            live.draw(view)
            # drawing work of this frame without the display: frame, render, panel and the host copy
            # (the sim steps, the window-side draw and anything that waits for the compositor / vsync are left out)
            tm = live.timing
            live.add_work(tm["frame"] + tm["render"] + tm["panel"]
                          + float(getattr(live.win, "last_copy_s", 0.0)))
            glfw.swap_buffers(win)
            if on_frame is not None:
                on_frame(live)
            if t_end is not None and time.perf_counter() > t_end:
                break
            if keep_open and live.done:  # final state only: cap the redraw rate (vsync may be off or not block)
                time.sleep(max(0.0, t_frame + LIVE_IDLE_DT - time.perf_counter()))
        print(f"phase={sim.phase} success={sim.success()}  ({live.frames} frames, {live.fps:.0f} fps shown"
              f"{' (vsync)' if vsync else ''}, max {live.fps_max:.0f} fps for the drawing alone; physics "
              f"{live.phys_sps:.0f} steps/s = {live.phys_rtf:.2f}× real time max; {live.rtf:.2f}× real time at the end)")
    finally:
        set_restore(None)
        rend.r.drop_context(ctx)
        rend.r.set_context(old_ctx)
        glfw.destroy_window(win)
        glfw.terminate()
    return live
