"""Video pipeline of the tennis-ball drop with the dynamic arm (``tennis_ball.py --arm dynamic --video``, ``--states``,
``--render-only``), the three steps of CLAUDE.md "Video pipeline" (2026-11-16):

1. states: the run saves the state of every control step (10 ms) of the whole story, from the open hand around the ball on
   the pedestal through the squeeze, the hold, the release and the fall with its bounces: time [s] from the start of the
   run, the ball's node positions in the world (float32), the arm's seven joints, the finger slide joint (the Franka Hand
   as the simulation has it, not a scripted opening) and the phase -> ``<out>/states/states.npz`` and ``meta.json``
   (the floor impacts on the run's time axis, the opening time, the text of the status panel with the measured
   physics-only real-time factor of the run);
2. clips from the states only (no physics): ``clips/main_clean.mp4`` and ``clips/main_detailed.mp4``, the fixed
   experiment camera of the kinematic video (``linear_scene.experiment_camera``), 1x over the whole run (one video
   frame every 1/30 s of simulated time, the states interpolated linearly between the saved control steps), the face
   heat map on the ball (white 0, #FF0000 at the 99th percentile of all frames), the status panel in the detailed clip;
3. ``video_clean.mp4`` / ``video_detailed.mp4`` = the main clip (no zoom, no slow motion, no picture in picture).

:func:`check_states` is step 2 without drawing (the states read back, the frame schedule, every frame's scene data
built as the renderer would get it, the heat-map scale): the test of the pipeline that renders nothing.
"""

from __future__ import annotations

import json
import sys as _sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
_sys.path.insert(0, str(HERE))
_sys.path.insert(0, str(HERE.parents[1]))

FPS = 30.0
STATE_KEYS = ("t", "x", "q", "s", "phase")


# ------------------------------------------------------------------------------------------------ step 1: states
def capture(sim) -> tuple:
    """The state of one frame of a :class:`dynamic_drop.TennisHoldSim` (time from the start of the run, the ball's world
    node positions, arm joints, finger slide, phase)."""
    o = sim.physics
    return (float(sim.t), np.asarray(o.world_positions(), np.float32), np.asarray(sim.robot.z[:7], float).copy(),
            float(sim.robot.z[7]), str(sim.phase))


def save_states(out_dir, frames: list, meta: dict) -> Path:
    """Step 1: ``frames`` (:func:`capture`) to ``out_dir/states/states.npz`` (float32 positions, compressed) and ``meta``
    (JSON) to ``meta.json``."""
    d = Path(out_dir) / "states"
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "states.npz", t=np.array([f[0] for f in frames]), x=np.stack([f[1] for f in frames]).astype(np.float32),
                        q=np.stack([f[2] for f in frames]), s=np.array([f[3] for f in frames]),
                        phase=np.array([f[4] for f in frames], dtype="U16"))
    (d / "meta.json").write_text(json.dumps(dict(meta, arm="dynamic", fps=FPS,
                                                  units="t [s] from the start of the run, x [m] world (robot base at the "
                                                        "origin, floor at FLOOR_Z), q [rad], s [m] finger slide"),
                                             indent=1, default=float))
    return d


def is_dynamic(out_dir) -> bool:
    m = Path(out_dir) / "states" / "meta.json"
    return m.exists() and json.loads(m.read_text()).get("arm") == "dynamic"


def load_states(d) -> SimpleNamespace:
    """Step 2 input: the saved states and their meta data."""
    d = Path(d)
    z = np.load(d / "states.npz")
    m = json.loads((d / "meta.json").read_text())
    from src.utils import machine_state as ms

    sp = ms.load_speed(d.parent)            # the speed of a separate physics-only timing run of the same scene (panel_speed.json)
    if sp is not None:
        st = sp["machine_state"]["start"]
        m["panel"] = dict(m.get("panel", {}), rtf=float(sp["rtf"]), wall_s=float(sp["wall_s"]), rtf_note=sp["source"],
                          loadavg=float(st["loadavg"][0]), n_cpu=int(st["cpus"]))
    return SimpleNamespace(t=z["t"], x=z["x"], q=z["q"], s=z["s"], phase=z["phase"], meta=m, impacts=m.get("impacts", []),
                           panel=m.get("panel", {}))


# ------------------------------------------------------------------------------------------------ step 2: clips
def schedule(run, fps: float = FPS) -> np.ndarray:
    """Simulated time of every video frame: 1x, one frame every 1 / fps s from the first to the last saved state."""
    n = int(np.floor((run.t[-1] - run.t[0]) * fps + 1e-9)) + 1
    return run.t[0] + np.arange(n) / fps


def state_at(run, ts: float):
    """Ball positions, arm joints and finger slide at ``ts``, linearly interpolated between the two saved states around
    it; the phase of the nearer one."""
    t = run.t
    i = int(np.clip(np.searchsorted(t, ts), 1, len(t) - 1))
    w = float(np.clip((ts - t[i - 1]) / (t[i] - t[i - 1]), 0.0, 1.0))
    x = (1.0 - w) * run.x[i - 1].astype(float) + w * run.x[i].astype(float)
    q = (1.0 - w) * run.q[i - 1] + w * run.q[i]
    s = (1.0 - w) * run.s[i - 1] + w * run.s[i]
    return x, q, float(s), str(run.phase[i - 1] if w < 0.5 else run.phase[i])


def surface_faces(om) -> np.ndarray:
    """The ball's drawn surface triangles (as ``linear_scene.LinearScene.F_full``)."""
    from linear_scene import _sub_tris

    return _sub_tris(om.mesh.surface_tris)


def frame_data(x, q, s, F, vals, red):
    """The renderer's input of one frame (``linear_scene.LinearScene.frame`` with the arm and the hand as simulated): the
    ball surface with the face heat map, the arm joints ``q``, the finger slide ``s``; ``x`` world positions."""
    from src.rendering.closeup import face_colored_surface
    from src.rendering.scene_renderer import PandaFrame

    z = np.zeros(3)
    return PandaFrame(q_arm=np.asarray(q, float).copy(), nodes_left=z, nodes_right=z, umag_left=z[:0], umag_right=z[:0],
                      object_center=z, object_R=np.eye(3), object_size=z, finger_opening=float(s),
                      surfaces=[face_colored_surface(x, F, vals, red)], draw_object=False)


def heat_scale(run, om, F, ts_all) -> tuple:
    """The face-strain lines of the ball (rest = the undeformed mesh: edge lengths do not depend on the pose) and the red
    end of the heat map, the 99th percentile of the face strain of all video frames."""
    from src.rendering.closeup import StrainLines
    from src.rendering.deformation_lines import red_end

    sl = StrainLines(np.asarray(om.nodes, float), F, quarter=True)
    red = max(1e-12, red_end([sl.face_values(state_at(run, ts)[0]) for ts in ts_all]))
    return sl, red


def panel_rows(pi: dict, t_clock: float, phase: str, red: float) -> list:
    """Status panel of ``video_detailed.mp4`` (the kinematic run's rows, ``linear_scene.panel_rows``, with the arm and the grip)."""
    from linear_scene import panel_rows as rows_kin
    from src.rendering.status_panel import Cell, Row

    rows = rows_kin(pi, t_clock, phase, red, 1.0)
    extra = [Row("Arm", [Cell(pi.get("arm", "dynamic Panda"))], note=pi.get("arm_note")),
             Row("Grip", [Cell(f"{pi['grip_N']:.2f} N per finger")], note=pi.get("grip_note"))] if "grip_N" in pi else []
    return rows[:3] + extra + rows[3:]


def check_states(out_dir, om, log=print) -> dict:
    """Step 2 without drawing: read the states back, make the frame schedule, build every video frame's renderer input
    (:func:`frame_data`) and its panel rows, the heat-map scale. Returns counts and the checks; raises on a defect."""
    run = load_states(Path(out_dir) / "states")
    n = len(run.t)
    if not (run.x.shape == (n, om.n_nodes, 3) and run.q.shape == (n, 7) and run.s.shape == (n,) and run.phase.shape == (n,)):
        raise ValueError(f"states: unexpected shapes {run.x.shape}, {run.q.shape}, {run.s.shape}, {run.phase.shape}")
    if not np.all(np.diff(run.t) > 0):
        raise ValueError("states: times not increasing")
    F = surface_faces(om)
    ts_all = schedule(run)
    sl, red = heat_scale(run, om, F, ts_all)
    phases = []
    for k, ts in enumerate(ts_all):
        x, q, s, ph = state_at(run, ts)
        fr = frame_data(x, q, s, F, sl.face_values(x), red)
        if not (np.all(np.isfinite(fr.surfaces[0].vertices)) and np.all(np.isfinite(fr.q_arm))):
            raise ValueError(f"frame {k}: not finite")
        panel_rows(run.panel, ts, ph, red)
        phases.append(ph)
    out = {"states": n, "video_frames": len(ts_all), "video_s": float(ts_all[-1] - ts_all[0]), "fps": FPS,
           "phases": list(dict.fromkeys(phases)), "red_end_face_strain_p99": red, "impacts": len(run.impacts),
           "finger_slide_range_m": [float(run.s.min()), float(run.s.max())]}
    log(f"[dynamic video, dry] {n} states -> {len(ts_all)} frames ({out['video_s']:.2f} s at 1x), phases {out['phases']}, "
        f"red end {red:.3g}; nothing drawn")
    return out


def render_clips(run, out_dir, om, shell, log=print) -> dict:
    """Step 2: ``clips/main_clean.mp4`` and ``clips/main_detailed.mp4`` from the states (fixed experiment camera, 1x)."""
    from linear_scene import LinearScene, PANEL, PANEL_SCALE, SIZE, ensure_ffmpeg, experiment_camera, room_surfaces
    from src.rendering.closeup import PairWriter

    ensure_ffmpeg()
    clips = Path(out_dir) / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    scene = LinearScene(om, shell)
    cam = experiment_camera()
    scene.rend.light.update(ambient=0.40, head=0.55, key=0.45)
    room = room_surfaces(cam.lookat[0])
    F = surface_faces(om)
    ts_all = schedule(run)
    sl, red = heat_scale(run, om, F, ts_all)
    pm = PairWriter(clips / "main", fps=FPS)
    for ts in ts_all:
        x, q, s, ph = state_at(run, ts)
        fr = frame_data(x, q, s, F, sl.face_values(x), red)
        fr.surfaces += room
        scene.rend.set_frame(fr)
        img = scene.rend.render(SIZE[0], SIZE[1], cam, style="camera", shadows=True)
        pm.write(img, lambda im, ts=ts, ph=ph: _draw_panel(im, panel_rows(run.panel, ts, ph, red)))
    pm.close()
    log(f"[dynamic video] main clip: {len(ts_all)} frames at 1x, red end {red:.3g}")
    return {"main_frames": len(ts_all), "red_end_face_strain_p99": red}


def _draw_panel(im, rows):
    """The status panel at the kinematic video's place (320, 1095), moved up / left as far as needed so that the whole card
    stays on the frame (the dynamic arm's panel has two more rows, which ran off the bottom edge; round r)."""
    from linear_scene import PANEL, PANEL_SCALE

    H, W = im.shape[:2]
    W_p, H_p = PANEL._layout((100000, 100000), rows, PANEL_SCALE, (0, 0), None, None)["card"]
    return PANEL.draw(im, rows, scale=PANEL_SCALE, origin=(max(0, min(320, W - W_p - 8)), max(0, min(1095, H - H_p - 8))))


def assemble(out_dir, log=print) -> dict:
    """Step 3: ``video_clean.mp4`` / ``video_detailed.mp4`` = the main clip (1x, fixed camera)."""
    import shutil

    out_dir = Path(out_dir)
    for kind in ("clean", "detailed"):
        shutil.copy(out_dir / "clips" / f"main_{kind}.mp4", out_dir / f"video_{kind}.mp4")
    log("[assemble] video = the main clip (1x, fixed camera)")
    return {"videos": ["video_clean.mp4", "video_detailed.mp4"]}


def render_from_states(out_dir, om, shell, log=print) -> dict:
    """Steps 2 and 3 from ``out_dir/states`` (no physics)."""
    run = load_states(Path(out_dir) / "states")
    info = render_clips(run, out_dir, om, shell, log=log)
    info.update(assemble(out_dir, log=log))
    return info
