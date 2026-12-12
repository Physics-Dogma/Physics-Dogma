"""Rendering of the object-physics examples: rigid Panda fingers, the deformed object, status panel.

* :func:`make_renderer`: the scene renderer with the Panda's own rigid fingers drawn (no FEM
  fingers), the pedestal under the object and the white → red ``|u|`` colour map.
* :func:`object_frame`: a :class:`~src.rendering.scene_renderer.PandaFrame` of the current state;
  the object is the deformed surface of the physics model (:class:`SurfaceMesh` hook), coloured by
  the deformation magnitude with the rigid motion removed.
* :func:`status_rows`: object, material, model, grip force, max deformation, lift height.
* :func:`record`: run the grasp and write the rendered scene as-is to an mp4 (fixed camera,
  status panel), the generic recording of the simulator.
* :class:`BackgroundStepper`: the physics on a worker thread, so the live window stays responsive
  when one step takes longer than a frame (full FEM models).
* :class:`PreparingStepper`, :func:`preparation_rows`: the live window opened while a missing reduced
  model is built (:class:`~src.grasp.rom_builder.RomPreparation`): the initial scene, the progress of
  the preparation in the panel, then the reduced-model run in the same window.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import numpy as np

from ..rendering.scene_renderer import FreeCamera, PandaFrame, PandaSceneLayout, PandaSceneRenderer, SurfaceMesh
from ..rendering.status_panel import DIM_RGB, PHASE_RGB, Cell, Row, StatusPanel

ACTION = {"idle": "Idle", "reach": "Approach", "approach_ee": "Approach", "squeeze": "Squeeze", "grip_hold": "Hold", "lift": "Lift",
          "hold": "Hold", "release": "Release", "drop": "Drop"}
PANEL = StatusPanel("Robotics simulator")
PANEL_SCALE = 0.8   # status panel of video_detailed.mp4 on the 1920 x 1080 frames


def layout_for(sim) -> PandaSceneLayout:
    s = sim.settings
    return PandaSceneLayout(pedestal_center=tuple(s.object_xy), pedestal_size=tuple(s.support_size),
                            pedestal_height=float(s.table_z), colormap="white_red",
                            colormap_max_mm=1e3 * color_max(sim))


def color_max(sim) -> float:
    """Top of the |u| colour scale [m]: the 95th percentile of the surface deformation, the largest of the
    run so far (never shrinks, so the colours do not flicker). The deformation of a squeezed object is
    concentrated under the pads, so scaling to the maximum would leave almost all of the surface white;
    above the top the colour saturates at red (as the earlier finger colour bars did). A small floor keeps
    an undeformed object white."""
    _, _, um = sim.physics.surface(1.0)
    p95 = float(np.percentile(um, 95.0)) if len(um) else 0.0
    seen = max(float(getattr(sim, "_cmap_seen", 0.0)), p95)
    sim._cmap_seen = seen
    return max(seen, 2e-5)


def make_renderer(sim, backend: str | None = None) -> PandaSceneRenderer:
    return PandaSceneRenderer(None, layout_for(sim), panda_fingers=True, backend=backend)


def object_frame(sim, *, deform_scale: float = 1.0, plain_rgb=None) -> PandaFrame:
    """Frame of the current state (``deform_scale`` exaggerates the drawn deformation; colours keep |u|).
    ``plain_rgb``: draw the object in this single colour instead (deformation close-up, where mesh lines carry the strain)."""
    V, F, umag = sim.physics.surface(deform_scale)
    if plain_rgb is not None:
        surf = SurfaceMesh(V, F, rgb=tuple(plain_rgb))
    else:
        surf = SurfaceMesh(V, F, scalar=umag, scalar_max=color_max(sim), rgb=(0.85, 0.45, 0.18))
    st = sim.state
    return PandaFrame(q_arm=sim.q.copy(), nodes_left=np.zeros((0, 3)), nodes_right=np.zeros((0, 3)),
                      umag_left=np.zeros(0), umag_right=np.zeros(0), object_center=st.center.copy(),
                      object_R=st.R.copy(), object_size=np.full(3, 0.01), finger_opening=sim.finger_joint,
                      surfaces=[surf], draw_object=False)


def scene_info(sim) -> dict:
    d = sim.physics.describe()
    d["mass_g"] = 1e3 * sim.physics.mass
    return d


def _modulus(E: float) -> str:
    return f"{E / 1e9:.3g} GPa" if E >= 1e8 else f"{E / 1e6:.3g} MPa"


def status_rows(sim, info: dict, *, deform_scale: float | None = None) -> list[Row]:
    """Status-panel rows: time, action, object, material, model, grip force, max deformation, lift."""
    action = ACTION.get(sim.phase, sim.phase.capitalize())
    E_txt = _modulus(info["E"])
    model = info["model"]
    sub = f"{info['n_dof']:,} DOF".replace(",", " ")
    if info.get("rom_r"):
        sub += f", r = {info['rom_r']}"
    rows = [Row("Time", [Cell(f"{sim.t:.2f} s")]),
            Row("Action", [Cell(action, badge=PHASE_RGB.get(action, PHASE_RGB["Idle"]))]),
            Row("Object", [Cell(f"{info['shape']} · {info['mass_g']:.1f} g")], rule=True),
            Row("Material", [Cell(f"{info['material']} · E {E_txt} · ν {info['nu']:g}")]),
            Row("Model", [Cell(model)], note=sub),
            Row("Grip force", [Cell(f"{sim.grip_force():.2f} N"), Cell(f"target {sim.force_target:.2f} N", DIM_RGB,
                                                                        font="small")], rule=True),
            Row("Max deformation", [Cell(f"{1e3 * sim.state.deformation_max:.2f} mm")]),
            Row("Deformation |u|", [Cell("0"), Cell(f"≥ {1e3 * color_max(sim):.2f} mm")], colorbar="white_red"),
            Row("Lift height", [Cell(f"{1e3 * max(sim.lift_height(), 0.0):.1f} mm")])]
    if deform_scale is not None and deform_scale != 1.0:
        rows.append(Row("Shape drawn", [Cell(f"×{deform_scale:g}"), Cell("display only", DIM_RGB, font="small")],
                        rule=True))
    return rows


def preparation_rows(st, info: dict) -> list[Row]:
    """Status-panel rows while the reduced model is prepared (``st``: a :class:`PreparingStepper`, ``info``
    of its preview): object, the preparation stage, a progress bar per child run (training run: sim time
    over the expected end time; basis build: stages done), elapsed time and ETA, or the error."""
    from ..utils.progress import fmt_duration

    snap = st.prep.snapshot()
    model = info["model"].replace(" (reduced)", "")
    rows = [Row("Action", [Cell("Preparing", badge=PHASE_RGB["Preparing"])]),
            Row("Object", [Cell(f"{info['shape']} · {info['mass_g']:.1f} g")], rule=True),
            Row("Material", [Cell(f"{info['material']} · E {_modulus(info['E'])} · ν {info['nu']:g}")]),
            Row("Model", [Cell(f"{model}, reduced")], note="basis not built yet (first run)")]
    stage = st.wait_text if st.wait_text != "preparing reduced model" else snap["stage"]
    note = f"step {snap['index']} of {snap['of']}" if snap["of"] > 1 and snap["index"] and not st.halted else None
    if st.waiting and not st.halted and stage == snap["stage"] and snap["index"] == 1:
        note = (note + ": " if note else "") + st.prep.describe_short()
    rows.append(Row("Preparing", [Cell(f"reduced model: {stage}")], rule=True, note=note))
    setup = st.__dict__.get("setup_stage")
    if setup is not None and st.waiting and not st.halted:  # the object being set up after the build
        rows.append(Row("Setup", [Cell(setup[0])], progress=setup[1] if setup[1] is not None else 0.0))
    for v in snap["runs"]:
        if snap["kind"] == "cms":
            k, n = v["index"], v["of"]
            frac = 1.0 if v["state"] == "done" else ((k - 1 + (v["frac"] or 0.0)) / n if k and n else 0.0)
        else:
            frac = v["frac"] or 0.0
        rows.append(Row(f"Run {v['label']}" if snap["kind"] == "snapshots" else v["label"],
                        [Cell(v["left"] or " "), Cell(v["right"] or " ")], progress=frac, note=v["note"]))
    eta = None
    if snap["kind"] == "snapshots" and snap["index"] == 1 and not st.halted:
        eta = (f"ETA ≈ {fmt_duration(snap['eta'])} (rough: from the recent solved steps)" if snap["eta"] is not None
               else "ETA: not known yet")
    rows.append(Row("Elapsed", [Cell(fmt_duration(snap["elapsed"]))], rule=True, note=eta))
    err = st.prep_error or snap["error"]
    if err:
        lines = [err[i:i + 56] for i in range(0, min(len(err), 3 * 56), 56)]
        rows.append(Row("Error", [Cell(lines[0], font="small")], note="\n".join(lines[1:]) or None))
    return rows


HOLD_MARGIN_S, CLOSEUP_S = 0.25, 2.0   # video: hold before the camera moves in, time on the close-up (the arm holds still during all of it)


def grasp_camera_wide(sim) -> FreeCamera:
    """Main view of the grasp video: the arm and the object fill the frame right of the status panel, so the approach, the grip and the lift read as motion (looking back at the robot from the front)."""
    cam = FreeCamera(lookat=(0.30, 0.0, 0.27), distance=1.0, azimuth=200.0, elevation=-24.0)
    cam.lookat = cam.lookat - 0.17 * cam.distance * cam.basis()[2]       # the arm and the object fill the frame right of the status panel
    return cam


def grasp_camera(sim) -> FreeCamera:
    """Fixed view of the grasp: gripper, pedestal and the object over the whole lift."""
    c = np.array([sim.settings.object_xy[0], sim.settings.object_xy[1], sim.settings.table_z + 0.5 * sim.height])
    return FreeCamera(lookat=c + np.array([0.0, 0.0, 0.5 * sim.settings.lift_height]), distance=0.24,
                      azimuth=-55.0, elevation=-22.0)


def record(path: Path, sim, rend: PandaSceneRenderer, *, camera: FreeCamera | None = None, size=(1920, 1080),
           every: int = 3, panel: bool = True, deform_scale: float = 1.0, t_max: float = 60.0,
           callback=None, stills_dir: Path | None = None, closeup: bool = False) -> dict:
    """Run ``sim`` to the end and write the rendered scene to ``path`` (one frame per ``every`` control
    steps, real-time playback). ``stills_dir``: also save a PNG at each phase change.
    ``closeup=True``: the video of a grasp with a hold phase (``GraspSettings.grip_hold_s``) and a deformation close-up (CLAUDE.md):
    wide main view (approach, grip, lift) = ``video_clean/detailed.mp4`` (fixed camera, no zoom, no mesh lines), and while the arm holds still after the grip
    ``video_closeup_clean/detailed.mp4`` alone: the camera dollies in over about 1 s (smoothstep)
    to a magnified close-up of the object in REAL TIME, with its faces coloured by face strain (white 0, red = 99th percentile of the run) and the
    surface element edges dark on top, plus a colour bar and a caption; the colours fade in on arrival and out before the camera dollies back
    out (about 1 s); the lift starts only after that. No hard cut: the first and the last frame of the move are the main view."""
    if closeup:
        return _record_closeup(path, sim, rend, camera=camera, size=size, every=every, panel=panel,
                               deform_scale=deform_scale, t_max=t_max, callback=callback, stills_dir=stills_dir)
    from PIL import Image

    from ..utils.video_io import RGBVideoWriter

    cam = grasp_camera(sim) if camera is None else camera
    info = scene_info(sim)
    video = RGBVideoWriter(path, fps=1.0 / (every * sim.dt))
    n, last_phase, t_render = 0, None, 0.0

    def frame() -> np.ndarray:
        rend.set_frame(object_frame(sim, deform_scale=deform_scale))
        img = rend.render(*size, cam)
        if panel:
            img = PANEL.draw(img, status_rows(sim, info, deform_scale=deform_scale))
        return img

    while not sim.done and sim.t < t_max:
        if n % every == 0 or sim.phase != last_phase:
            t0 = time.perf_counter()
            img = frame()
            t_render += time.perf_counter() - t0
            if n % every == 0:
                video.write(img)
            if stills_dir is not None and sim.phase != last_phase:
                Image.fromarray(img).save(Path(stills_dir) / f"stage_{sim.phase}.png")
            last_phase = sim.phase
        sim.step()
        n += 1
        if callback is not None:
            callback(sim)
    img = frame()
    video.write(img)          # the last state once (no frozen frames: the video plays in real time throughout, rule of 2026-11-14)
    if stills_dir is not None:
        Image.fromarray(img).save(Path(stills_dir) / "stage_end.png")
    out = video.close()
    return {"path": str(out), "frames": video.n_frames, "render_s": t_render}


def _record_closeup(path, sim, rend, *, camera, size, every, panel, deform_scale, t_max, callback, stills_dir,
                    ) -> dict:
    """:func:`record` with the deformation close-up (two passes: the run is stepped and its states kept, then rendered)."""
    from dataclasses import replace

    from PIL import Image

    from ..rendering.camera_move import FADE_S, MOVE_S, blend_camera, window_schedule
    from ..rendering.closeup import PairWriter, StrainLines, closeup_image
    from ..rendering.deformation_lines import red_end

    cam = grasp_camera_wide(sim) if camera is None else camera     # main view: wide, the arm is seen approaching, gripping and lifting
    info = scene_info(sim)
    V0 = np.asarray(sim.physics.surface(1.0)[0], float)
    snaps, n = [], 0
    while not sim.done and sim.t < t_max:
        fr = object_frame(sim, deform_scale=deform_scale)
        Vs, F = fr.surfaces[0].vertices.copy(), fr.surfaces[0].triangles
        V1 = Vs if deform_scale == 1.0 else np.asarray(sim.physics.surface(1.0)[0], float)
        snaps.append(dict(n=n, t=sim.t, phase=sim.phase, frame=fr, rows=status_rows(sim, info, deform_scale=deform_scale),
                          Vs=Vs, V1=V1, F=F, center=sim.state.center.copy(), grip=sim.grip_force()))
        sim.step()
        n += 1
        if callback is not None:
            callback(sim)
    fr = object_frame(sim, deform_scale=deform_scale)
    last = dict(n=n, t=sim.t, phase=sim.phase, frame=fr, rows=status_rows(sim, info, deform_scale=deform_scale))
    F = snaps[0]["F"]
    sl = StrainLines(V0, F, quarter=True)           # element edges and face strain (T10 surface: corner nodes of each face)
    red = max(1e-12, red_end([sl.face_values(s["V1"]) for s in snaps]))   # 99th percentile of all faces and frames
    # storyline: approach and grip in the wide main view; the grip is established and the arm holds still (phase grip_hold); after HOLD_MARGIN_S
    # the camera dollies in (MOVE_S), the close-up stays CLOSEUP_S, the camera dollies out (MOVE_S); only then the arm lifts
    i_hold = next((k for k, q in enumerate(snaps) if q["phase"] == "grip_hold"), None)
    i_lift = next((k for k, q in enumerate(snaps) if q["phase"] == "lift"), None)
    a = b = None
    ccam = None
    if i_hold is not None:
        a = i_hold + int(round((HOLD_MARGIN_S + MOVE_S) / sim.dt))      # camera arrives (first step on the close-up)
        b = a + int(round(CLOSEUP_S / sim.dt))                          # camera starts to leave
        if i_lift is not None and b + int(round(MOVE_S / sim.dt)) > i_lift:
            raise RuntimeError("the lift starts before the camera is back on the main view: lengthen grip_hold_s")
    size_obj = float(max(getattr(sim, "width", 0.05), getattr(sim, "height", 0.05)))
    if a is not None:
        ccam = replace(grasp_camera(sim), distance=0.9 * size_obj / np.tan(0.5 * np.radians(cam.fovy)))
    zoom = cam.distance / ccam.distance if ccam is not None else 1.0
    fps = 1.0 / (every * sim.dt)
    # close-up in REAL TIME (1 s simulated = 1 s of video): the camera dollies in over the n_move video frames before it (smoothstep), stays
    # on the object, dollies back out; the strain colours, mesh lines, colour bar and caption fade in on arrival and out before leaving
    n_move, n_fade = int(round(MOVE_S * fps)), int(round(FADE_S * fps))
    a_v, b_v = (a // every, b // every) if a is not None else (0, 0)
    # the two videos of the example from the same frames (CLAUDE.md): video_clean.mp4 = the view only (heat map on the object in every view, mesh lines only
    # in the close-up, no text), video_detailed.mp4 = the same frames plus the status panel (heat-map scale, measured physics-only simulation speed; no
    # playback rate: the videos play in real time, rule of 2026-11-14)
    out_dir = Path(path).parent
    wall = np.asarray(sim.arrays()["wall_s"], float)
    rtf = sim.t / max(float(wall.sum()), 1e-9)
    load, ncpu = os.getloadavg()[0], os.cpu_count()
    extra = [Row("Face strain", [Cell("0"), Cell(f"\u2265 {red:.2g}")], colorbar="white_redff", rule=True),
             Row("Simulation speed", [Cell(f"{rtf:.3f}x real time")], rule=True,
                 note=f"physics alone ({wall.sum():.0f} s of work)\nmachine {'loaded' if load > 0.5 * ncpu else 'not loaded'}, load average {load:.0f} on {ncpu} cores")]

    def rows_of(s):
        return [r for r in s["rows"] if not r.label.startswith("Deformation |u|")] + extra

    # video_clean / video_detailed = the main view alone (naive simulator video: fixed wide camera, real time, no zoom, no mesh lines);
    # video_closeup_clean / video_closeup_detailed = the close-up alone (dolly in, mesh lines, dolly out, real time)
    pair = PairWriter(out_dir / "video", fps)
    pair_cu = PairWriter(out_dir / "video_closeup", fps) if a is not None else None
    last_phase, t_render = None, 0.0

    def emit(img, s, pw=pair):
        pw.clean.write(img)
        pw.detailed.write(PANEL.draw(img, rows_of(s), scale=PANEL_SCALE) if panel else img)

    def heat(frame, s, camera, lines_alpha):
        fr = replace(frame, surfaces=[replace(frame.surfaces[0], vertices=s["Vs"])])
        return closeup_image(rend, fr, camera, size, {0: sl}, [("object", [0])], [red], strain_vertices={0: s["V1"]}, lines_alpha=lines_alpha, bar=False)

    for i, s in enumerate(snaps):
        vi = i // every
        if a is not None and i % every == 0 and a_v - n_move <= vi < b_v + n_move:
            t0 = time.perf_counter()
            tm, alpha = window_schedule(vi, a_v, b_v, n_move, n_fade)
            cc = replace(ccam, lookat=np.asarray(s["center"], float) - 0.22 * ccam.distance * ccam.basis()[2])   # object right of the middle (panel at the left)
            img = heat(s["frame"], s, blend_camera(cam, cc, tm), alpha)
            emit(img, s, pair_cu)
            if stills_dir is not None and vi == (a_v + b_v) // 2:
                Image.fromarray(img).save(Path(stills_dir) / "still_closeup.png")
            emit(heat(s["frame"], s, cam, 0.0), s)         # the main video keeps the main camera through the close-up window
            t_render += time.perf_counter() - t0
            last_phase = s["phase"]
            continue
        if i % every == 0 or s["phase"] != last_phase:
            t0 = time.perf_counter()
            img = heat(s["frame"], s, cam, 0.0)
            t_render += time.perf_counter() - t0
            if i % every == 0:
                emit(img, s)
            if stills_dir is not None and s["phase"] != last_phase:
                Image.fromarray(img).save(Path(stills_dir) / f"stage_{s['phase']}.png")
            last_phase = s["phase"]
    img = heat(last["frame"], dict(Vs=snaps[-1]["Vs"], V1=snaps[-1]["V1"]), cam, 0.0)
    emit(img, dict(rows=last["rows"]))      # the last state once (no frozen frames, rule of 2026-11-14)
    if stills_dir is not None:
        Image.fromarray(img).save(Path(stills_dir) / "stage_end.png")
    pair.close()
    if pair_cu is not None:
        pair_cu.close()
    res = {"path": str(out_dir / "video_detailed.mp4"), "frames": pair.clean.n_frames, "render_s": t_render, "sim_rtf": rtf}
    if a is not None:
        res["closeup"] = {"t_hold_start_s": snaps[i_hold]["t"], "t_lift_start_s": None if i_lift is None else snaps[i_lift]["t"],
                          "t_start_s": snaps[a]["t"], "t_end_s": snaps[b]["t"],
                          "slowdown": 1.0, "move_s": n_move / fps, "move_in_starts_s": snaps[max((a_v - n_move) * every, 0)]["t"],
                          "move_out_ends_s": snaps[min((b_v + n_move) * every, len(snaps) - 1)]["t"], "zoom": zoom, "red_end_face_strain_p99": red, "deform_scale": deform_scale,
                          "frames": b - a + 1}
    return res


class BackgroundStepper:
    """Runs ``sim.step()`` on a worker thread for the live window: :meth:`step` starts one step if none
    is running and returns at once; the window keeps drawing the last finished state. Attributes the
    live loop reads (``t``, ``dt``, ``done``, ``phase`` ...) are forwarded to the sim."""

    def __init__(self, sim) -> None:
        self.sim = sim
        self._thread: threading.Thread | None = None
        self.error: BaseException | None = None
        self.step_wall = 0.0  # [s] spent in sim.step() on the worker thread (physics speed in the panel)

    def __getattr__(self, name):
        return getattr(self.sim, name)

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _run(self) -> None:
        t = time.perf_counter()
        try:
            self.sim.step()
        except BaseException as e:  # keep the window alive, report at the end
            self.error = e
        finally:
            self.step_wall += time.perf_counter() - t

    def step(self, dt=None) -> None:
        if self.busy:
            time.sleep(0.002)
            return
        if self.sim.done:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def join(self) -> None:
        if self._thread is not None:
            self._thread.join()


class PreparingStepper(BackgroundStepper):
    """:class:`BackgroundStepper` of a live window that opens before its sim exists: while ``prep`` (a
    :class:`~src.grasp.rom_builder.RomPreparation`) builds the reduced model on a worker thread, the
    window shows ``preview`` (a sim at its initial state, never stepped) with ``waiting`` set, so the
    live loop runs no steps and holds its clock (:class:`~src.grasp.panda_demo.LiveLoop`); then
    ``make_sim()`` builds the sim on the same thread and the stepper switches to it. ``wait_text``: what
    is going on; ``halted``: the preparation failed or was cancelled (the preview stays). :meth:`join`
    cancels a preparation still running, which terminates its child processes."""

    def __init__(self, preview, prep, make_sim, *, on_event=None, on_update=None) -> None:
        super().__init__(preview)
        self.prep, self._make_sim, self._on_event, self._on_update = prep, make_sim, on_event, on_update
        self.waiting = True
        self.wait_text = "preparing reduced model"
        self.halted = False
        self.prep_error: str | None = None
        self.setup_s = None  # [s] building the sim after the preparation
        self._worker = threading.Thread(target=self._prepare, daemon=True, name="rom-preparation")
        self._worker.start()

    @property
    def done(self) -> bool:
        return self.halted if self.waiting else bool(self.sim.done)

    def _prepare(self) -> None:
        try:
            if not self.prep.run(on_event=self._on_event, on_update=self._on_update):
                self.wait_text = "cancelled" if self.prep.cancelled else "preparation failed"
                self.prep_error = self.prep.error
                self.halted = True
                return
            self.wait_text = "setting up the reduced model"
            self.setup_stage = None  # (stage, fraction) reported by the object while it is set up
            t0 = time.perf_counter()
            sim = self._make_sim()
            self.setup_s = time.perf_counter() - t0
            if self.prep.cancelled:
                self.wait_text, self.halted = "cancelled", True
                return
            self.sim = sim
            self.waiting = False
        except BaseException as e:  # keep the window alive, report in the panel and at the end
            self.prep_error = f"{type(e).__name__}: {e}"
            self.wait_text, self.halted = "preparation failed", True

    def step(self, dt=None) -> None:
        if self.waiting:
            time.sleep(0.002)
            return
        super().step(dt)

    def join(self) -> None:
        if self.waiting and not self.halted:
            self.prep.cancel()
        self._worker.join()
        super().join()
