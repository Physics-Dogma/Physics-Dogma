"""Scene, rendering and videos of the linear tennis ball (rigid Panda on a tall stand, rigid floor, simulator renderer)."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

import numpy as np
from PIL import Image

HERE = _Path(__file__).resolve().parent
_sys.path.insert(0, str(HERE))
_sys.path.insert(0, str(HERE.parents[1]))

from ball_scene import (BALL_X, BALL_YELLOW, DROP_HEIGHT, FLOOR_Z, DropScene as _BaseScene, ensure_ffmpeg)  # noqa: E402,F401
from src.rendering.camera_move import FADE_S, MOVE_S, blend_camera, ramp_times, smooth, window_schedule  # noqa: E402
from src.rendering.closeup import PairWriter, StrainLines, draw_edge_lines, face_colored_surface, front_edge_mask  # noqa: E402
from src.rendering.status_panel import Cell, Row, StatusPanel  # noqa: E402
from src.rendering.deformation_lines import red_end  # noqa: E402
from src.rendering.scene_renderer import FreeCamera, PandaFrame, SurfaceMesh  # noqa: E402
from src.utils.video_io import RGBVideoWriter  # noqa: E402

SIZE = (720, 1280)   # portrait, like the experiment video (Robot_video/experiments/Tennis_ball_drop.mp4)
PANEL_SCALE = 0.34   # status panel on the 960 x 720 frames
PANEL_SHIFT = (0.0, 0.0)   # the look-at point is moved so that the scene appears right of the panel (fraction of the distance: main view, close-up)
T_OPEN0, T_OPEN1, T_RELEASE = 0.20, 0.35, 0.35
GRIP_JOINT, OPEN_JOINT = 0.0335, 0.040


def _sub_tris(tris6: np.ndarray) -> np.ndarray:
    t = np.asarray(tris6, np.int64)
    return np.concatenate([t[:, [0, 3, 5]], t[:, [3, 1, 4]], t[:, [5, 4, 2]], t[:, [3, 4, 5]]])


def section_tris(om, shell: np.ndarray) -> np.ndarray:
    """Boundary triangles (corner nodes) of the shell elements with y >= 0: outer, inner and the cut plane, oriented outward."""
    tets = om.tets[shell]
    keep = om.nodes[tets[:, :4]].mean(axis=1)[:, 1] >= 0.0
    t4 = tets[keep][:, :4]
    x = om.nodes
    fs = [(t4[:, [1, 2, 3]], t4[:, 0]), (t4[:, [0, 3, 2]], t4[:, 1]), (t4[:, [0, 1, 3]], t4[:, 2]), (t4[:, [0, 2, 1]], t4[:, 3])]
    F = np.concatenate([f for f, _ in fs])
    O = np.concatenate([o for _, o in fs])
    key = np.sort(F, axis=1)
    _, idx, cnt = np.unique(key, axis=0, return_index=True, return_counts=True)
    F, O = F[idx[cnt == 1]], O[idx[cnt == 1]]
    V = x[F]
    n = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0])
    bad = (n * (x[O] - V[:, 0])).sum(1) > 0
    F[bad] = F[bad][:, [0, 2, 1]]
    return F


class LinearScene(_BaseScene):
    """Panda + floor + the deformed ball surface (full ball or section)."""

    def __init__(self, om, shell, backend=None) -> None:
        # the base class builds quarter-model welded meshes; only its renderer, Panda and cameras are used here
        class _M:  # minimal stand-in so the base constructor has a mesh to weld
            grid = np.zeros((1, 3))
        self.rend_only = True
        self._init_scene(backend)
        self.om = om
        self.F_full = _sub_tris(om.mesh.surface_tris)
        self.F_sec = section_tris(om, shell)
        self.body_rgb = BALL_YELLOW
        self.surface_hook = None   # (V, F) -> SurfaceMesh replacing the ball surface (deformation close-up)
        self.extra = []            # further static surfaces (the room of the experiment view)

    def _init_scene(self, backend) -> None:
        from src.grasp.arm import make_T
        from src.grasp.panda_pads import PandaPads
        from src.rendering.scene_renderer import PandaSceneLayout, PandaSceneRenderer
        from src.robot.panda import R_HAND_EE, PandaArm

        lay = PandaSceneLayout(table_center=(0.0, 0.0, -0.02), table_size=(0.5, 0.5, 0.04), pedestal_height=0.0, floor_z=FLOOR_Z)
        self.rend = PandaSceneRenderer(None, lay, panda_fingers=True, backend=backend)
        self.arm = PandaArm()
        self.pads = PandaPads(kin=self.arm.kin)
        F = self.arm.kin.body_frames(np.zeros(7), 0.0)
        Th = F["hand"]
        mid = 0.5 * sum(F[n][:3, :3] @ self.pads.center_local + F[n][:3, 3] for n in ("left_finger", "right_finger"))
        self.mid_in_hand = Th[:3, :3].T @ (mid - Th[:3, 3])
        self.ball_center0 = np.array([BALL_X, 0.0, FLOOR_Z + DROP_HEIGHT + 0.0335])
        Rh = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])
        ph = self.ball_center0 - Rh @ self.mid_in_hand
        T = make_T(Rh @ R_HAND_EE, ph + self.arm.ee_offset * Rh[:, 2])
        self.q, err = self.arm.solve(T, np.array([0.0, -0.5, 0.0, -2.2, 0.0, 1.7, 0.785]))
        self.ik_error = float(err)

    def frame(self, x_world: np.ndarray, opening: float, section: bool = False) -> PandaFrame:
        """``x_world``: (N, 3) node positions in the simulation world (floor z = 0, ball axis x = y = 0)."""
        x = np.asarray(x_world, float) + np.array([BALL_X, 0.0, FLOOR_Z])
        z = np.zeros(3)
        return PandaFrame(q_arm=self.q.copy(), nodes_left=z, nodes_right=z, umag_left=z[:0], umag_right=z[:0], object_center=z,
                          object_R=np.eye(3), object_size=z, finger_opening=opening,
                          surfaces=[self.surface_hook(x, self.F_sec if section else self.F_full) if self.surface_hook
                                    else SurfaceMesh(x, self.F_sec if section else self.F_full, rgb=self.body_rgb)] + self.extra, draw_object=False)


def opening_at(t: float) -> float:
    f = float(np.clip((t - T_OPEN0) / (T_OPEN1 - T_OPEN0), 0.0, 1.0))
    return GRIP_JOINT + (OPEN_JOINT - GRIP_JOINT) * f * f * (3.0 - 2.0 * f)


# ------------------------------------------------------------------------------------------------ video pipeline
# (1) states: every recorded frame of the run saved (time, node positions float32, phase) -> results/<case>/states/
# (2) clips rendered from the saved states only: clips/main_{clean,detailed}.mp4 (fixed main camera, whole story, real time) and
#     clips/closeup_impact1_slowmo_{clean,detailed}.mp4 (the smooth move into the section close-up of the first impact, slow motion, and back; plan:
#     plan_closeup); clean = the view only, no text, heat map on the ball in every view, mesh lines only in the close-up; detailed = the same frames
#     plus the status panel. (clips/closeup_impact1_* = a real-time close-up, plan_realtime, is optional and in no video.)
# (3) video_clean.mp4 / video_detailed.mp4 = the main clip alone (naive real-time view); only when the slow-motion clip is drawn (``which`` with "slowmo",
#     not the default since 2026-11-14: every video plays in real time) video_slowmo_clean.mp4 / video_slowmo_detailed.mp4 = the slow close-up clip alone.
def plan_closeup(t_c: float, t_l: float, *, dt: float, t_hold: float, fps: float = 30.0, move_s: float = MOVE_S, margin_in: float = 2e-3,
                 margin_out: float = 2e-3) -> dict:
    """Frame times of the smooth close-up of an impact (no hard cut, see CLAUDE.md), from the contact time ``t_c`` and lift-off time
    ``t_l`` of a run (an estimate is enough: the dense frames cover ``margin_in`` before the contact and ``margin_out`` after it).

    * move in, ``n`` video frames (about 1 s): the camera dollies from the overview to the close-up while the playback rate (simulated s per
      video s) goes from 1 to ``dt * fps`` (one control step per video frame, x333 slow motion), eased in log rate
      (``camera_move.ramp_times``); the first frame is the main clip's frame at the grid time ``t_in[0]`` (``k0 / fps - t_hold``), the last
      is the first dense frame, ``margin_in`` before the contact;
    * close-up: every control step of ``t_dense`` (one video frame each, slow motion x1 / (dt fps));
    * move out, ``n`` frames: rate back from the slow motion to 1, the last frame is the main clip's frame ``k1`` (grid time ``t_out[-1]``).
    The ramp times are stretched by a few percent so that both ends fall exactly on the main clip's frame grid and on the dense window."""
    n = int(round(move_s * fps))
    rate1 = dt * fps
    r = ramp_times(0.0, n, fps, 1.0, rate1)
    t_arr = round((t_c - margin_in) / dt) * dt
    k0 = int(np.floor((t_arr - r[-1] + t_hold) * fps))
    t_in0 = k0 / fps - t_hold
    r = ramp_times(t_in0, n, fps, 1.0, rate1)
    t_in = t_in0 + (r - t_in0) * (t_arr - t_in0) / (r[-1] - t_in0)
    t_d1 = round((t_l + margin_out) / dt) * dt
    t_dense = t_arr + dt * np.arange(int(round((t_d1 - t_arr) / dt)) + 1)
    r = ramp_times(t_d1, n, fps, rate1, 1.0)
    k1 = int(np.ceil((r[-1] + t_hold) * fps))
    t_out = t_d1 + (r - t_d1) * (k1 / fps - t_hold - t_d1) / (r[-1] - t_d1)
    return {"n": n, "k0": k0, "k1": k1, "t_in": t_in, "t_dense": t_dense, "t_out": t_out, "dt": dt, "fps": fps,
            "record_times": np.concatenate([t_in, t_out]), "dense_window": (float(t_dense[0]), float(t_dense[-1])),
            "t_c_estimate": t_c, "t_l_estimate": t_l, "t_hold": t_hold}


def plan_realtime(t_c: float, t_l: float, *, t_hold: float, fps: float = 30.0, fade_s: float = FADE_S) -> dict:
    """Real-time close-up (rate 1) of an impact from its contact time ``t_c`` and lift-off time ``t_l``: video frame ``i`` shows the simulated time
    ``i / fps - hold``. The contact lasts a few ms, so ``hold`` is ``t_hold`` shifted by less than half a frame so that the video frame ``k_c`` falls
    in the middle of the contact (this only chooses which instants the 30 fps samples; the rate stays 1). The camera dollies in over the ``a`` frames
    before the window ``[a, b)`` (it starts on frame 0, the main camera) and out over as many frames after it; the mesh lines fade in and out over
    ``fade_s`` around ``k_c`` (``window_schedule``). The clip replaces the main frames ``0`` to ``i1``."""
    t_mid = 0.5 * (t_c + t_l)
    k_c = int(round((t_mid + t_hold) * fps))
    n_fade = int(round(fade_s * fps))
    a, b = k_c - n_fade, k_c + n_fade + 1
    return {"fps": fps, "hold": k_c / fps - t_mid, "k_c": k_c, "a": a, "b": b, "n_move": a, "n_fade": n_fade, "i0": 0, "i1": b + a - 1}


def realtime_sequence(plan: dict) -> list:
    """The video frames of the real-time close-up clip: ``(sim time, camera blend, line opacity)``."""
    return [(i / plan["fps"] - plan["hold"], *window_schedule(i, plan["a"], plan["b"], plan["n_move"], plan["n_fade"])) for i in range(plan["i0"], plan["i1"] + 1)]


def closeup_sequence(plan: dict) -> list:
    """The video frames of the close-up clip: ``(sim time, camera blend, dense index or None)``; ``n + m - 1 + n - 1`` frames."""
    n, ti, td, to = plan["n"], plan["t_in"], plan["t_dense"], plan["t_out"]
    seq = [(float(ti[k]), smooth(k / (n - 1)), None) for k in range(n - 1)]
    seq += [(float(td[j]), 1.0, j) for j in range(len(td))]
    seq += [(float(to[k]), 1.0 - smooth(k / (n - 1)), None) for k in range(1, n)]
    return seq


def save_states(run, out_dir: _Path, plan: dict | None = None, panel: dict | None = None) -> _Path:
    """Step 1: the frames of a finished :class:`linear_drop.LinearDrop` to ``out_dir/states/states.npz`` (float32, compressed);
    ``plan``: the close-up plan (:func:`plan_closeup`) the frames were recorded for, ``panel``: the text of the status panel (object, model,
    simulation speed), both kept in ``meta.json``."""
    import json

    d = _Path(out_dir) / "states"
    d.mkdir(parents=True, exist_ok=True)
    t = np.array([f[0] for f in run.frames])
    X = np.stack([f[1] for f in run.frames]).astype(np.float32)
    phase = np.array([run.phase_at(float(ti)) for ti in t])
    np.savez_compressed(d / "states.npz", t=t, x=X, phase=phase)
    meta = {"dt": run.dt, "t_hold": run.t_hold, "t_end_video": run.t_end_video, "impacts": run.impacts, "units": "t [s], x [m] world (floor z = 0)"}
    if plan is not None:
        meta["plan"] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in plan.items()}
    if panel is not None:
        meta["panel"] = panel
    (d / "meta.json").write_text(json.dumps(meta, indent=1, default=float))
    return d


def load_states(d: _Path):
    """Step 2 input: a run-like object (``frames``, ``impacts``, ``dt``, ``t_hold``, ``t_end_video``, ``phase_at``, ``plan``) from saved states."""
    import json
    from types import SimpleNamespace

    d = _Path(d)
    z = np.load(d / "states.npz")
    m = json.loads((d / "meta.json").read_text())
    t, X, ph = z["t"], z["x"], z["phase"]
    plan = None
    if "plan" in m:
        plan = {k: (np.array(v) if isinstance(v, list) else v) for k, v in m["plan"].items()}
    return SimpleNamespace(frames=[(float(t[i]), X[i]) for i in range(len(t))], impacts=m["impacts"], dt=m["dt"], t_hold=m["t_hold"],
                           t_end_video=m["t_end_video"], phases=ph, times=t, plan=plan, panel=m.get("panel"),
                           phase_at=lambda ts: str(ph[int(np.argmin(np.abs(t - ts)))]))


PANEL = StatusPanel("Robotics simulator")

# Camera of the experiment video (fitted from the wall arrows at 30 to 180 cm: 423 px/m at the wall, 127 px per 30 cm; the ball's own scale 463 px/m;
# measured: arrow spacing, baseboard / floor line at 1126 px = height 0 at the wall, optical axis (image row 640) at 1.156 m above the floor, arrow column 40 px
# right of the image centre. Guessed: the vertical field of view 69.4 deg (a 26 mm equivalent phone camera, f = 923 px) and a horizontal viewing direction
# (the verticals of the arrows are parallel). From them: the camera 1.99 m from the plane of the ball, the wall 0.19 m behind that plane.)
EXP_FOVY, EXP_CAM_Z, EXP_BALL_DEPTH, EXP_WALL_GAP = 69.4, 1.156, 1.99, 0.19
EXP_BALL_PX_LEFT = 180         # release point of the ball: 180 px left of the image centre in the experiment (drop 2: x = 180 of 720)


def experiment_camera() -> FreeCamera:
    """Main camera of the clean / detailed videos: the experiment's view (portrait 720 x 1280, fixed, horizontal, looking along +y)."""
    xc = BALL_X + EXP_BALL_PX_LEFT / (0.5 * SIZE[1] / np.tan(np.radians(0.5 * EXP_FOVY)) / EXP_BALL_DEPTH)
    return FreeCamera(lookat=np.array([xc, 0.0, FLOOR_Z + EXP_CAM_Z]), distance=EXP_BALL_DEPTH, azimuth=90.0, elevation=0.0, fovy=EXP_FOVY)


def room_surfaces(xc: float) -> list:
    """The experiment's room as flat surfaces: wall plane with baseboard and the 6 black arrows (30 to 180 cm), wood floor."""
    def grid(P0, P1, P2, n, rgb):
        """Parallelogram P0, P1, P2 (P3 = P1 + P2 - P0) as an n x n grid of triangles, two sided (the rasteriser does not clip triangles that cross the
        camera plane, so a large floor must be made of small ones)."""
        u, v = np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 1)
        U, Vv = np.meshgrid(u, v, indexing="ij")
        V = P0 + U[..., None] * (P1 - P0) + Vv[..., None] * (P2 - P0)
        idx = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
        T = np.concatenate([np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:]], -1).reshape(-1, 3), np.stack([idx[:-1, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 3)])
        return SurfaceMesh(V.reshape(-1, 3), np.concatenate([T, T[:, [0, 2, 1]]]), rgb=rgb, smooth=False)

    def quad(x0, x1, y, z0, z1, rgb):
        return grid(np.array([x0, y, z0]), np.array([x1, y, z0]), np.array([x0, y, z1]), 8, rgb)

    yw = EXP_WALL_GAP
    out = [quad(xc - 4.0, xc + 4.0, yw, FLOOR_Z, FLOOR_Z + 4.0, (0.86, 0.86, 0.85)),
           quad(xc - 4.0, xc + 4.0, yw - 0.002, FLOOR_Z, FLOOR_Z + 0.085, (0.93, 0.93, 0.92))]
    out.append(grid(np.array([xc - 4, -4.0, FLOOR_Z + 0.001]), np.array([xc + 4, -4.0, FLOOR_Z + 0.001]), np.array([xc - 4, yw, FLOOR_Z + 0.001]), 48, (0.36, 0.24, 0.19)))
    xa = xc + 40.0 / 423.0       # arrows 40 px right of the image centre at 423 px/m
    for k in range(6):
        z = FLOOR_Z + 0.30 * (k + 1)
        # left pointing arrow, 8.5 cm long, 3 cm high
        P = np.array([[xa - 0.0425, z], [xa - 0.005, z + 0.015], [xa - 0.005, z + 0.007], [xa + 0.0425, z + 0.007],
                      [xa + 0.0425, z - 0.007], [xa - 0.005, z - 0.007], [xa - 0.005, z - 0.015]])
        V = np.array([[x, yw - 0.004, zz] for x, zz in P])
        T = np.array([[0, 1, 6], [2, 3, 4], [2, 4, 5]])
        out.append(SurfaceMesh(V, np.concatenate([T, T[:, [0, 2, 1]]]), rgb=(0.07, 0.07, 0.07), smooth=False))
    return out


def beside_panel(cam, frac: float):
    """``cam`` moved sideways so that the look-at point appears ``frac`` of the distance right of the image centre (the status panel covers the left)."""
    cam = cam.copy()
    cam.lookat = cam.lookat - frac * cam.distance * cam.basis()[2]
    return cam


def panel_rows(pi: dict, t_clock: float, phase: str, red: float, slow: float) -> list:
    """Status panel of ``video_detailed.mp4``: what is simulated, the clock, the heat-map scale and the measured physics-only simulation speed (``slow``
    is not shown: no playback rate in the panel, rule of 2026-11-14)."""
    load, ncpu = pi.get("loadavg"), pi.get("n_cpu")
    return [Row("Time", [Cell(f"{t_clock:.3f} s")]),
            Row("Action", [Cell(phase)]),
            Row("Object", [Cell(pi["object"])], rule=True),
            Row("Model", [Cell(pi["model"])], note=pi.get("model_note")),
            Row("Material", [Cell(pi["material"])]),
            Row("Restitution", [Cell(pi["restitution"])], note="velocity-level correction at the end of each contact"),
            Row("Face strain", [Cell("0"), Cell(f"\u2265 {red:.2g}")], colorbar="white_redff", rule=True),
            Row("Simulation speed", [Cell(f"{pi['rtf']:.2f}x real time")], rule=True,
                note=f"physics alone ({pi['wall_s']:.0f} s of work), {pi['rtf_note']}\nmachine {'loaded' if load and ncpu and load > 0.5 * ncpu else 'not loaded'}, load average {load:.2f} on {ncpu} cores")]


def render_clips(run, out_dir: _Path, om, shell, *, impact: int = 0, which=("main",), log=print) -> dict:
    """Step 2: render ``clips/main_*.mp4``, ``clips/closeup_impact<k>_*.mp4`` and ``clips/closeup_impact<k>_slowmo_*.mp4`` (``clean`` and
    ``detailed``) from the states in ``run`` (no physics); ``which`` picks the clips to draw.

    The real-time close-up clip (plan: :func:`plan_realtime`) starts on the main clip's frame 0: the camera dollies in, the front half of the ball
    dissolves into the section view during the move (and back), the mesh lines fade in once the camera has arrived and out before it leaves, the
    camera dollies out and the clip ends on a main clip frame. The slow-motion clip (plan: :func:`plan_closeup`) is the same move while the
    playback rate ramps from real time to the slow motion and back. The ball carries the face heat map (white 0, #FF0000 at the 99th percentile
    of the close-up frames) in every view; ``detailed`` adds the status panel."""
    ensure_ffmpeg()
    clips = _Path(out_dir) / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    scene = LinearScene(om, shell)
    cam0 = experiment_camera()
    scene.rend.light.update(ambient=0.40, head=0.55, key=0.45)      # a bright room: the experiment's wall is white
    cam = cam0
    scene.extra = room_surfaces(cam0.lookat[0])
    times = np.array([f[0] for f in run.frames])
    t_end = run.t_end_video
    info = {}
    plan = run.plan
    n = plan["n"]
    im = run.impacts[impact]
    seq = closeup_sequence(plan)
    fps = plan["fps"]
    rtp = plan_realtime(im["t_touch"], im["t_leave"], t_hold=run.t_hold)
    hold = rtp["hold"]                                   # video frame k shows the simulated time k / fps - hold
    dense = [q[0] for q in seq if q[2] is not None]
    if im["t_leave"] > plan["dense_window"][1] or im["t_touch"] < plan["dense_window"][0]:
        raise RuntimeError("the contact lies outside the dense frames of the plan (its estimate was off)")

    def state_at(ts):
        """Node positions at the simulated time ``ts``, linearly interpolated between the two saved frames around it (no repeated or nearest
        state when the saved frames are sparser than the video; the states before the contact are a rigid fall, between the dense frames of the
        plan the interpolation is exact to the step)."""
        i = int(np.clip(np.searchsorted(times, ts), 1, len(times) - 1))
        w = float(np.clip((ts - times[i - 1]) / (times[i] - times[i - 1]), 0.0, 1.0))
        return (1.0 - w) * run.frames[i - 1][1] + w * run.frames[i][1]

    off = np.array([BALL_X, 0.0, FLOOR_Z])
    rest = state_at(dense[0]) + off                      # the undeformed ball just before the contact
    sl_sec, sl_full = StrainLines(rest, scene.F_sec), StrainLines(rest, scene.F_full, quarter=True)
    red = max(1e-12, red_end([sl_sec.face_values(state_at(t) + off) for t in dense]))

    def heat(x, op, camera, section, lines_alpha=0.0):
        """The ball with the face heat map (section: the cut half, plus the mesh lines with ``lines_alpha``)."""
        sl = sl_sec if section else sl_full
        vals = sl.face_values(x + off)
        scene.surface_hook = lambda V, F: face_colored_surface(V, F, vals, red)
        scene.rend.set_frame(scene.frame(x, op, section=section))
        img = scene.rend.render(SIZE[0], SIZE[1], camera, style="camera", shadows=True)
        scene.surface_hook = None
        if section and lines_alpha > 0.0:
            xw = x + off
            lined = draw_edge_lines(img, camera, xw, sl.edges, mask=front_edge_mask(xw, scene.F_sec, sl.edges, camera.position))
            img = lined if lines_alpha >= 1.0 else np.round((1.0 - lines_alpha) * img + lines_alpha * lined).astype(np.uint8)
        return img, vals

    pi = run.panel

    def panel_fn(t_clock, phase, slow):
        return lambda img: PANEL.draw(img, panel_rows(pi, t_clock, phase, red, slow), scale=PANEL_SCALE, origin=(320, 1095))

    n_main = int((t_end + hold) * 30) + 1
    pm = PairWriter(clips / "main", fps=30.0) if "main" in which else None
    for k in range(n_main if pm else 0):
        tg = k / 30.0
        ts = tg - hold                                 # simulation time
        if ts < 0:
            x, op, ph = run.frames[0][1], opening_at(tg), "hold"
        else:
            x, op, ph = state_at(ts), OPEN_JOINT, run.phase_at(ts)
        pm.write(heat(x, op, cam, False)[0], panel_fn(tg, ph, 1.0))
    if pm:
        pm.close()
        info["main_frames"] = n_main
    def close_cam(z):
        c = scene.camera_impact(z=z, dist=0.20)
        c.fovy = 50.0        # portrait frame: the ball (6.7 cm) fills about 60 percent of the width
        return c

    ccam = close_cam(FLOOR_Z + 0.034)
    f_px = lambda c: 0.5 * SIZE[1] / np.tan(np.radians(0.5 * c.fovy)) / c.distance
    zoom = f_px(ccam) / f_px(cam0)
    n_fade, m = int(round(FADE_S * fps)), len(dense)
    best = (-1.0, None)
    seq_slow = [(ts, tm, 0.0 if j is None else min(smooth(j / n_fade), 1.0 - smooth((j - (m - 1 - n_fade)) / n_fade))) for ts, tm, j in seq]
    for name, sq in ((f"closeup_impact{impact + 1}", realtime_sequence(rtp)), (f"closeup_impact{impact + 1}_slowmo", seq_slow)):
        slowmo = name.endswith("slowmo")
        if ("slowmo" if slowmo else "closeup") not in which:
            continue
        rate = np.gradient(np.array([q[0] for q in sq])) * fps       # simulated s per video s of every frame
        pc = PairWriter(clips / name, fps=30.0)
        for q, (ts, tm, alpha) in enumerate(sq):
            x = state_at(ts)
            # the close-up camera looks at the ball centre (not below the contact height): it follows the falling ball during the move in and the
            # rising ball during the move out; the look-at point is moved ahead of the distance (ease-out) so that the ball stays in view
            cz = float(x[:, 2].mean() + FLOOR_Z)
            ccam_i = close_cam(max(cz, FLOOR_Z + 0.034))
            cam_i = blend_camera(cam0, ccam_i, tm)
            w_look = 1.0 - (1.0 - tm) ** 2
            cam_i.lookat = (1.0 - w_look) * cam0.lookat + w_look * ccam_i.lookat
            a_img, _ = heat(x, OPEN_JOINT, cam_i, False)                           # full ball
            if tm > 0.0:                                                           # the front half dissolves into the section during the move
                b_img, vals = heat(x, OPEN_JOINT, cam_i, True, alpha)
                a_img = np.round((1.0 - tm) * a_img + tm * b_img).astype(np.uint8)
                if slowmo and alpha >= 1.0 and vals.max() >= best[0]:
                    best = (float(vals.max()), a_img)
            img = a_img
            if slowmo and q in (n // 3, 2 * n // 3):
                Image.fromarray(img).save(_Path(out_dir) / f"still_move_in_{q}.png")
            if slowmo and q in (len(sq) - 2 * n // 3, len(sq) - n // 3):
                Image.fromarray(img).save(_Path(out_dir) / f"still_move_out_{q}.png")
            pc.write(img, panel_fn(ts + hold, run.phase_at(ts), 1.0 / rate[q]))
        pc.close()
        info["closeup_slowmo_frames" if slowmo else "closeup_frames"] = len(sq)
    if best[1] is not None:
        Image.fromarray(best[1]).save(_Path(out_dir) / "still_closeup.png")      # the frame of the largest face strain
    slow_c = 1.0 / (plan["dt"] * fps)
    log(f"[close-up] impact {impact + 1}: t_touch {im['t_touch']:.4f} s, move {plan['n'] / fps:.2f} s each way, slow x{slow_c:.0f}, zoom x{zoom:.0f}, "
        f"red end (p99 face strain) {red:.4f}")
    info.update(closeup_red_end_face_strain_p99=red, closeup_zoom=zoom, closeup_slowdown=slow_c,
                closeup_move_s=plan["n"] / fps)
    return info


def assemble(run, out_dir: _Path, impact: int = 0, slowmo: bool = False, log=print) -> dict:
    """Step 3: ``video_clean.mp4`` and ``video_detailed.mp4`` = the main clip alone (fixed main camera, real time, no zoom, no close-up);
    only with ``slowmo``: ``video_slowmo_clean.mp4`` and ``video_slowmo_detailed.mp4`` = the slow-motion close-up clip alone."""
    import shutil

    out_dir = _Path(out_dir)
    im = run.impacts[impact]
    for kind in ("clean", "detailed"):
        shutil.copy(out_dir / "clips" / f"main_{kind}.mp4", out_dir / f"video_{kind}.mp4")
        if slowmo:
            shutil.copy(out_dir / "clips" / f"closeup_impact{impact + 1}_slowmo_{kind}.mp4", out_dir / f"video_slowmo_{kind}.mp4")
    log("[assemble] video = the main clip (real time, fixed camera)" + ("; slow-motion video = the slow close-up clip alone" if slowmo else ""))
    return {"t_touch_sim_s": im["t_touch"], "t_leave_sim_s": im["t_leave"]}


def render_videos(run, out_dir: _Path, om, shell, *, plan: dict, panel: dict, log=print) -> dict:
    """``run``: a finished :class:`linear_drop.LinearDrop` recorded for ``plan`` (:func:`plan_closeup`); ``panel``: the text of the status panel
    (object, model, material, restitution, measured simulation speed). Steps 1 to 3 (states, clips, assembly) in one call; steps 2 and 3 alone:
    :func:`render_from_states`."""
    save_states(run, out_dir, plan, panel)
    return render_from_states(out_dir, om, shell, log=log)


def render_from_states(out_dir: _Path, om, shell, *, which=("main",), log=print) -> dict:
    """Steps 2 and 3 from ``out_dir/states`` (no physics run); ``which``: the clips to draw again (:func:`render_clips`; "slowmo" also makes the
    slow-motion videos)."""
    run = load_states(_Path(out_dir) / "states")
    info = render_clips(run, out_dir, om, shell, which=which, log=log)
    info.update(assemble(run, out_dir, slowmo="slowmo" in which, log=log))
    return info
