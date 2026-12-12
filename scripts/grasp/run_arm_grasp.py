#!/usr/bin/env python
"""7-DoF stick arm + IK carrying the parallel-jaw gripper, Taichi viewer.

The arm reaches a pregrasp, approaches, the jaw force controller squeezes on the feedback force,
and the arm lifts via IK. The force feedback is pluggable (``src.grasp.feedback``): ``gt`` (true
force), ``inverse`` (FEM field at the known contact) or ``package.module:factory``. A feedback that
provides camera frames (``last_image``) gets them shown as an inset next to the force strip.

Outputs: ``results/figure2/<feedback>/stage_<phase>.png`` and ``force_plot.png``.

Keys (plus viewer defaults):
    Space   pause / resume
    9       lift now (once squeezing)
    0       reset
    [ / ]   force target − / + 0.2 N
    4 / 5 / 7   switch feedback mode gt / inverse / nn, if the feedback supports it (``feedback.modes``)

Run:
    python scripts/grasp/run_arm_grasp.py                      # gt feedback, interactive
    python scripts/grasp/run_arm_grasp.py --headless
    python scripts/grasp/run_arm_grasp.py --video              # → results/videos/<feedback>/viewer.mp4 (+ camera.mp4)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.grasp.factory import build_arm_grasp_sim  # noqa: E402
from src.grasp.live_force_plot import force_plot as _plot  # noqa: E402
from src.grasp.live_force_plot import render_force_strip, stack_camera_and_force  # noqa: E402
from src.grasp.scene import build_arm_grasp_state  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.figure_res import viewer_window_config  # noqa: E402
from src.utils.video_io import RGBVideoWriter  # noqa: E402

FIGURE2_ROOT = ROOT / "results" / "figure2"
# Cap sim time, then quit automatically (interactive + headless).
T_MAX_S = 10.0
VIDEO_SIZE = (1280, 720)
VIDEO_EVERY = 3  # sim steps per video frame (dt = 0.01 → 33.3 fps, real time)
CAMERA_SCALE = 4  # feedback camera frames (e.g. 240×180) upscaled in camera.mp4


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="grasp")
    p.add_argument("--feedback", default=None,
                   help="gt | inverse | package.module:factory (default: the config's feedback, else gt)")
    p.add_argument("--target", type=float, default=None)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--out", default=None, help="override output dir (default: results/figure2/<feedback>)")
    p.add_argument("--video", action="store_true",
                   help="headless run that records viewer.mp4 (+ camera.mp4 for a camera feedback) to results/videos/<feedback>")
    p.add_argument("--raw-force", action="store_true",
                   help="plot / inset the raw estimate (no display EMA)")
    p.add_argument("--object-stiffness", type=float, default=None,
                   help="deformable object: width stiffness k_obj [N/m] (default: config, rigid)")
    args = p.parse_args()
    if args.video:
        args.headless = True

    cfg = load_config(args.config)
    if args.object_stiffness is not None:
        cfg["object"]["stiffness"] = float(args.object_stiffness)
    sim = build_arm_grasp_sim(cfg, feedback=args.feedback)
    if args.target is not None:
        sim.grasp.force_target = float(args.target)
    disp = dict(cfg.get("display") or {})
    beautify = bool(disp.get("force_beautify", True)) and not args.raw_force
    force_ema = float(disp.get("force_ema", 0.18))
    mode = sim.feedback.mode

    from src.visualization.taichi_viewer import TaichiViewer

    if args.out is not None:
        run_dir = Path(args.out)
        run_dir.mkdir(parents=True, exist_ok=True)
    elif args.video:  # video-size stills must not replace the paper's Figure-2 stills
        name = mode
        if args.object_stiffness is not None:
            name += f"_soft{args.object_stiffness:g}"
        if args.raw_force:
            name += "_raw"
        run_dir = ROOT / "results" / "videos" / name
        run_dir.mkdir(parents=True, exist_ok=True)
    else:
        run_dir = FIGURE2_ROOT / str(mode)
        run_dir.mkdir(parents=True, exist_ok=True)

    viewer = TaichiViewer(
        show_window=not args.headless,
        title=f"arm grasp {mode}",
        config=viewer_window_config(*VIDEO_SIZE) if args.video else viewer_window_config(),
    )
    viewer.options.amplification = 1.0
    paused = {"v": False}
    live = {"strip_every": 0, "force_img": None}
    shot = {"last_phase": None}

    def _overlay(st) -> None:
        est = sim.feedback
        if est.camera is None and est.last_image is None:
            viewer.set_overlay_image(None)
            return
        cam = None if est.last_image is None else est.last_image.astype("float32") / 255.0
        live["strip_every"] += 1
        if live["force_img"] is None or live["strip_every"] % 2 == 0:
            live["force_img"] = render_force_strip(
                sim.log, width=420, height=200,
                beautify=beautify, ema=force_ema,
            )
        force = live["force_img"]
        if cam is None:
            viewer.set_overlay_image(force, max_width_frac=0.42)
        else:
            viewer.set_overlay_image(stack_camera_and_force(cam, force), max_width_frac=0.42)

    def apply(first: bool = False) -> None:
        st = build_arm_grasp_state(sim)
        viewer.set_state(st, refit_camera=first)
        _overlay(st)

    def shot_if_phase_changed(*, force: bool = False) -> None:
        """Save a viewer screenshot once per arm phase."""
        ph = str(sim.phase)
        if not force and ph == shot["last_phase"]:
            return
        shot["last_phase"] = ph
        apply()
        path = run_dir / f"stage_{ph}.png"
        viewer.save_screenshot(path)
        print(f"[arm] screenshot → {path}")

    def on_frame(v) -> None:
        if not paused["v"]:
            for _ in range(2):
                if sim.t >= T_MAX_S:
                    break
                sim.step()
            shot_if_phase_changed()
            apply()
        if sim.t >= T_MAX_S:
            print(f"[arm] t={sim.t:.2f} s ≥ {T_MAX_S:.0f} s, quitting")
            viewer.close()

    def toggle_pause(_v) -> None:
        paused["v"] = not paused["v"]

    def set_mode(m: str):
        def _fn(_v):
            sim.set_mode(m)
            live["force_img"] = None
            print(f"[arm] feedback → {m}")
        return _fn

    def bump_target(d: float):
        def _fn(_v):
            sim.grasp.force_target = max(0.2, sim.grasp.force_target + d)
            print(f"[arm] target → {sim.grasp.force_target:.2f} N  (hold ≥ {sim.mech.hold_force:.2f} N)")
        return _fn

    def on_reset(_v) -> None:
        sim.reset()
        live["force_img"] = None
        live["strip_every"] = 0
        shot["last_phase"] = None
        apply(True)
        shot_if_phase_changed(force=True)

    viewer.register_key(" ", toggle_pause, "pause / resume")
    for key, m in (("4", "gt"), ("5", "inverse"), ("7", "nn")):
        if m in tuple(getattr(sim.feedback, "modes", ())):
            viewer.register_key(key, set_mode(m), f"feedback mode {m}")
    viewer.register_key("9", lambda _v: setattr(sim.grasp, "force_lift", True), "lift now")
    viewer.register_key("0", on_reset, "reset arm grasp")
    viewer.register_key("[", bump_target(-0.2), "target −0.2 N")
    viewer.register_key("]", bump_target(+0.2), "target +0.2 N")

    sim.feedback.attach(sim)
    if sim.feedback.describe():
        print(f"[arm] feedback: {sim.feedback.describe()}")

    apply(first=True)
    shot_if_phase_changed(force=True)
    uc = "unknown contact" if sim.feedback.unknown_contact else "known contact"
    print(f"hold threshold {sim.mech.hold_force:.2f} N, target {sim.grasp.force_target:.2f} N, "
          f"k = {sim.mech.stiffness:.0f} N/m, feedback={mode} ({uc})")
    print(f"[arm] output → {run_dir}")
    print(f"[arm] auto-quit at t = {T_MAX_S:.0f} s")

    if args.headless:
        # Step ourselves so we can capture each phase (sim.run has no hooks).
        video = cam_video = None
        if args.video:
            fps = 1.0 / (VIDEO_EVERY * sim.grasp.dt)
            video = RGBVideoWriter(run_dir / "viewer.mp4", fps=fps)
            blank = None
        n_step = 0
        while sim.t < T_MAX_S:
            sim.step()
            shot_if_phase_changed()
            if video is not None and n_step % VIDEO_EVERY == 0:
                apply()
                video.write(viewer.render_offscreen())
                img = sim.feedback.last_image
                if img is not None and cam_video is None:  # first camera frame of the feedback
                    cam_video = RGBVideoWriter(run_dir / "camera.mp4", fps=fps, scale=CAMERA_SCALE)
                    blank = np.zeros_like(img[..., :3])
                    for _ in range(n_step // VIDEO_EVERY):
                        cam_video.write(blank)
                if cam_video is not None:
                    cam_video.write(blank if img is None else img[..., :3])
            n_step += 1
        for w in (video, cam_video):
            if w is not None:
                print(f"[arm] video → {w.close()}  ({w.n_frames} frames)")
        apply()
        shot_if_phase_changed(force=True)
        plot_path = _plot(
            run_dir, sim.log,
            ema=force_ema if beautify else 1.0,
        )
        print(f"phase={sim.phase} held={sim.held()} success={sim.success()}  → {run_dir}")
        lam = np.asarray(sim.log["lam_true"], float)
        hat = np.asarray(sim.log["lam_meas"], float)
        win = np.isin(np.asarray(sim.log["phase"]), ("lift", "hold")) & (lam > 0.3)
        ce = sim.feedback.last_contact_err_m
        if win.any():
            err = np.abs(hat[win] - lam[win])
            print(f"raw |λ̂−λ| median over lift/hold: {np.median(err):.3f} N "
                  f"({100 * np.median(err / lam[win]):.1f} %), contact error "
                  f"{'-' if ce is None else f'{1e3 * ce:.1f} mm'}")
        print(f"force plot → {plot_path}")
        viewer.destroy()
    else:
        viewer.run(on_frame=on_frame)
        plot_path = _plot(
            run_dir, sim.log,
            ema=force_ema if beautify else 1.0,
        )
        print(f"force plot → {plot_path}")
    sim.feedback.close()


if __name__ == "__main__":
    main()
