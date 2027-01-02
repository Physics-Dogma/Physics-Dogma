"""Video pipeline of beer pong (CLAUDE.md "Video pipeline"): states -> clips -> two assembled videos.

Step 1 (``StateRecorder``, used by ``beer_pong.py --video`` while the physics runs, and ``save``): per control step the time, the ball positions, the
beer fill fraction and solid mask of the lattice (zero while the lattice is not stepped), the droplets; static: the initial beer, the dense 1 kHz track of the
thrown ball, the shell snapshots of the bounce (nodes, strain mesh, times). ``results/<case>/states/`` (float32, compressed). The arm is re-evaluated from
the throw plan (a function of time, no physics).
Step 2 (``render_clips``): from the states only, ``clips/main.mp4`` (the main camera at normal speed, wide shot then the dolly to the goblet) and
``clips/closeup_slowmo.mp4`` (the table bounce of the shell ball: the camera dollies in from the main camera to the contact over 1 s of video while the playback
rate ramps smoothly from 1 to 1 / 1000, the slow-motion contact, then the camera and the rate ramp back out; the front half of the ball fades out during the
move in (the section view appears) and back in during the move out; the mesh lines fade in on arrival and out before leaving). The clips carry no text at all.
The ball is white (zero strain on the heat map white to #FF0000) in every view and carries the face heat map of its deformation.
Step 3 (``assemble_videos``): ``video_clean.mp4`` = the main clip alone (naive simulator video: fixed camera, real time, no zoom, no close-up, no word or
number on the frame). ``video_detailed.mp4`` = the same frames plus the status panel on the left (what is simulated, phase, time, ball, the heat map scale
and the physics-only simulation speed of the run). Every video plays in real time (rule of 2026-11-14), so the panel shows no playback rate.
Only with ``slowmo=True`` (``--slowmo``): ``video_slowmo_clean.mp4`` / ``video_slowmo_detailed.mp4`` = the slow-motion close-up clip alone, without / with
the panel. ``clips/edit.json`` lists the simulated time and the playback rate of every frame.
A change of the drawing or the edit only needs steps 2 and 3: ``python examples/c_beer_pong/beer_pong_clips.py [results/throw_dx3mm]``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

from src.grasp import shell_ball_view as V  # noqa: E402
from src.grasp.beer_pong_scene import BEER_ABSORPTION, BEER_RGB, GLASS_RGB  # noqa: E402
from src.grasp.beer_pong_throw import PandaHold, Throw  # noqa: E402
from src.grasp.goblet import GobletSpec  # noqa: E402
from src.rendering.camera_move import FADE_S, MOVE_S, blend_camera, ramp_times, smooth  # noqa: E402
from src.rendering.deformation_lines import face_strain, red_end  # noqa: E402
from src.rendering.scene_renderer import FreeCamera, PandaFrame, SurfaceMesh  # noqa: E402
from src.utils import machine_state as ms  # noqa: E402
from src.utils import video_pipeline as vp  # noqa: E402

FPS = 30.0
SIZE = (976, 1920)          # portrait, as the experiment video (BeerPong.mp4, phone held upright) with 104 px cropped off its right edge (the thrower's hand)
PANEL_SCALE = 0.8           # status panel of the detailed video, top left of the portrait frame (above the ball path)
T_END = 4.5                 # the main video ends here, 1.0 s after the ball enters the beer (the main clip has 6 s)
T_START = 2.45              # the video starts here: the Panda and the ball are out of the frame to the right before the release at 2.5 s
BALL_RGB = (1.0, 1.0, 1.0)   # zero strain on the heat map: white (the heat map of the ball's faces, white 0 to #FF0000, in every view)
SHIFT = 0.0                   # close-up: the scene is moved sideways by this [m] (not needed in the portrait frame)
MAX_DROPS = 256


# ---------------------------------------------------------------------------------------------------------------- step 1
class StateRecorder:
    """Collects the state of every control step of a run (``capture(sim)`` after each ``sim.step()``) and writes ``states/`` (``save``)."""

    def __init__(self, sim) -> None:
        self.t, self.balls, self.fill, self.solid, self.drops = [], [], [], [], []
        lb = sim.lbm
        self.fill0 = np.array(lb.fill_fraction, np.float32)
        self.solid0 = ((np.asarray(lb.flags) & (8 | 16)) > 0).astype(np.uint8)
        self.zero_fill = np.zeros_like(self.fill0)
        self.zero_solid = np.zeros_like(self.solid0)
        self.capture(sim)
        if sim.mode[0] == "held" and getattr(sim, "arm_model", "kinematic") != "dynamic":   # the thrown ball is placed in the hand by the first step
            self.balls[0][0] = sim._held_state(sim.t).pos

    def capture(self, sim) -> None:
        lb = sim.lbm
        self.t.append(sim.t)
        self.balls.append(np.array([b.pos for b in sim.balls], np.float32))
        if sim.lbm_on:
            self.fill.append(np.array(lb.fill_fraction, np.float32))
            self.solid.append(((np.asarray(lb.flags) & (8 | 16)) > 0).astype(np.uint8))
            d = lb.droplets
            arr = np.full((MAX_DROPS, 4), np.nan, np.float32)
            k = min(len(d["mass"]), MAX_DROPS)
            if k:
                arr[:k, :3] = d["position"][:k]
                arr[:k, 3] = d["mass"][:k]
            self.drops.append(arr)
        else:
            self.fill.append(self.zero_fill)
            self.solid.append(self.zero_solid)
            self.drops.append(np.full((MAX_DROPS, 4), np.nan, np.float32))

    def save(self, sim, run_dir: Path, extra_meta: dict | None = None) -> dict:
        rec = sim.bounce_record
        static = {"fill0": self.fill0, "solid0": self.solid0, "traj": np.asarray(sim.traj, np.float64), "lo": np.asarray(sim.lbm.lo, np.float64)}
        if getattr(sim, "arm_model", "kinematic") == "dynamic":   # the measured arm at every torque period (joints and finger slide)
            A = sim.alog_arrays()
            static.update(arm_t=np.r_[0.0, A["t"]], arm_z=np.vstack([sim.alog_z0, A["z"]]))
        meta = {"plan": sim.plan, "xc": float(sim.xc), "yc": float(sim.yc), "level": float(sim.level), "dx": float(sim.dx), "t_release": float(sim.t_rel),
                "t_entry": sim.t_entry, "radius": sim.spec.radius, "n_balls": len(sim.balls), "case_t_end": float(sim.t), "closeup_factor": float(sim.settings.closeup_factor),
                "lbm_on_from": sim.t_lbm_on, **(extra_meta or {})}
        if rec is not None and "snapshots" in rec:
            sh = sim.shell
            omega_in = float(rec["omega_in_y"]) if "omega_in_y" in rec else (
                float(rec["omega_in"][1]) if np.ndim(rec["omega_in"]) > 0 else float(rec["omega_in"])
            )
            static.update(snaps=np.asarray(rec["snapshots"], np.float32), snap_t=np.asarray(rec["times"], np.float64), X0=sh.X0, Q=sh.Q)
            meta["bounce"] = {"t": float(rec.get("t", 0.0)), "t_first_contact": float(rec["t_first_contact"]), "c0": [float(x) for x in rec["c0"]],
                              "v_in": [float(x) for x in rec["v_in"]], "v_out": [float(x) for x in rec["v_out"]], "omega_in": omega_in,
                              "omega_out": float(rec["omega_out"][1]), "thickness": float(sh.thickness), "e": float(rec["e"]),
                              "strain_max": float(rec["strain_max"])}
        idx = vp.save_states(run_dir / "states", {"balls": np.stack(self.balls), "fill": np.stack(self.fill), "solid": np.stack(self.solid), "drops": np.stack(self.drops)},
                             times=self.t, static=static, meta=meta, units={"balls": "m", "fill": "fill fraction", "drops": "m, kg"})
        return idx


class StateScene:
    """Read access to ``states/``: the scene at any time (arm from the throw plan, ball from the dense track, beer from the nearest step)."""

    def __init__(self, run_dir: Path) -> None:
        self.r = vp.StateReader(Path(run_dir) / "states")
        self.meta = self.r.index["meta"]
        self.static = self.r.static
        self.times = np.asarray(self.r.index["times"], float)
        pl = self.meta["plan"]
        self.plan = pl
        self.throw = Throw(pl["q_w"], pl["q_s"], pl["T"])
        self.hold = PandaHold()
        self.xc, self.yc, self.level, self.radius = self.meta["xc"], self.meta["yc"], self.meta["level"], self.meta["radius"]
        self.goblet = GobletSpec()
        self.traj = self.static["traj"]
        self.t_release, self.t_entry = self.meta["t_release"], self.meta["t_entry"]
        self.arm_t = np.asarray(self.static["arm_t"], float) if "arm_t" in self.static else None     # dynamic arm: the measured joints
        self.arm_z = np.asarray(self.static["arm_z"], float) if "arm_t" in self.static else None
        self._glass = None
        self._beer0 = None
        self._cache = (None, None)

    def balls_at(self, t: float) -> np.ndarray:
        i = int(np.clip(np.searchsorted(self.times, t) - 1, 0, len(self.times) - 2))
        w = float(np.clip((t - self.times[i]) / (self.times[i + 1] - self.times[i]), 0.0, 1.0))
        a, b = self.r.frame(i)["balls"], self.r.frame(i + 1)["balls"]
        pos = ((1 - w) * a + w * b).astype(float)
        if t >= self.traj[0, 0]:
            pos[0] = [np.interp(t, self.traj[:, 0], self.traj[:, 1 + k]) for k in range(3)]
        return pos

    def frame_index(self, t: float) -> int:
        i = int(np.clip(np.searchsorted(self.times, t), 1, len(self.times) - 1))
        return i if abs(self.times[i] - t) < abs(self.times[i - 1] - t) else i - 1

    def state_at(self, t: float) -> dict:
        i = self.frame_index(t)
        if self._cache[0] != i:
            self._cache = (i, self.r.frame(i))
        return self._cache[1]

    def in_water(self, t: float) -> bool:
        return self.t_entry is not None and t >= self.t_entry

    def q_at(self, t: float) -> np.ndarray:
        """Arm joints at ``t``: the plan (kinematic run) or the measured joints of the dynamic arm (linear between torque periods)."""
        if self.arm_t is None:
            return self.throw.q(t)
        return np.array([np.interp(t, self.arm_t, self.arm_z[:, j]) for j in range(7)])

    def finger_opening(self, t: float) -> float:
        if self.arm_t is not None:
            return float(np.interp(t, self.arm_t, self.arm_z[:, 7]))
        tr = self.t_release
        gap = 0.040 + 0.045 * np.clip((t - tr) / 0.12, 0.0, 1.0) if t >= tr else 0.040
        return self.hold.pads.joint_for_gap(gap)


# ---------------------------------------------------------------------------------------------------------------- cameras
def wide_camera() -> FreeCamera:
    """The camera of the experiment video (BeerPong.mp4), fitted by ``video_analysis/fit_camera.py``: fixed, perpendicular to the throw plane
    (image right = world -x, the thrower on the right), 11.8 deg down, 1.456 m from the optical-axis point, vertical field of view 69 deg (assumed phone lens),
    portrait 976 x 1920 (the experiment frame without its right 104 px); the goblet rim centre at pixel (128, 1193) and the goblet 88 px wide, as measured in the experiment."""
    return FreeCamera(lookat=np.array([0.889, 0.0, 0.397]), distance=1.456, azimuth=-90.0, elevation=-11.83, fovy=69.0)


def main_camera(sc: StateScene, t: float, ball: np.ndarray) -> FreeCamera:
    """The main view: the fixed camera of the experiment video (no pan, no zoom)."""
    return wide_camera()


# ---------------------------------------------------------------------------------------------------------------- frames
def _glass(sc: StateScene):
    from src.rendering.iso_surface import FluidSurface

    if sc._glass is None:
        m = sc.goblet.glass_mesh(64)
        V0 = np.asarray(m.vertices) + np.array([sc.xc, sc.yc, 0.0])
        sc._glass = FluidSurface(mesh=(V0, np.asarray(m.faces), np.asarray(m.vertex_normals)), rgb=GLASS_RGB, opacity=0.22, specular=0.8, shininess=96.0, name="Goblet")
    return sc._glass


def _beer(sc: StateScene, t: float):
    from src.rendering.iso_surface import FluidSurface

    st = sc.state_at(t)
    idle = not np.any(st["fill"])
    if idle and sc._beer0 is not None:
        return sc._beer0
    fill = sc.static["fill0"] if idle else st["fill"]
    solid = (sc.static["solid0"] if idle else st["solid"]) > 0
    origin = sc.static["lo"] + 0.5 * sc.meta["dx"]
    beer = FluidSurface(np.asarray(fill, np.float32), origin=origin, spacing=sc.meta["dx"], solid=solid, smooth=1, upsample=2, look="water", rgb=BEER_RGB,
                        absorption=BEER_ABSORPTION, specular=1.0, shininess=90.0, name="Beer")
    beer._fill_volume = float(np.asarray(fill).sum(dtype=np.float64)) * sc.meta["dx"] ** 3
    beer.surface()
    beer.absorption_field()
    if idle:
        sc._beer0 = beer
    return beer


def scene_frame(sc: StateScene, t: float, ball_centre: np.ndarray | None = None, with_ball: bool = True, extra_surfaces=None) -> PandaFrame:
    """The scene at time ``t``: the Panda, the goblet, the beer, the balls (the thrown ball at ``ball_centre`` if given), droplets, extra surfaces."""
    from src.rendering.particles import ParticleSet

    pos = sc.balls_at(t)
    if ball_centre is not None:
        pos[0] = ball_centre
    parts = []
    if with_ball:
        parts.append(ParticleSet(pos[:1].astype(np.float32), radius=sc.radius, rgb=BALL_RGB, specular=0.4, shininess=40.0, min_pixels=0.0,
                                 cast_shadows=not sc.in_water(t), name="Thrown ball"))
    if len(pos) > 1:
        parts.append(ParticleSet(pos[1:].astype(np.float32), radius=sc.radius, rgb=BALL_RGB, specular=0.4, shininess=40.0, min_pixels=0.0, cast_shadows=False,
                                 name="Floating balls"))
    st = sc.state_at(t)
    d = st["drops"]
    ok = np.isfinite(d[:, 0])
    if ok.any():
        rr = np.cbrt(3.0 * d[ok, 3] / (4.0 * np.pi * 1000.0)).astype(np.float32)
        parts.append(ParticleSet(d[ok, :3].astype(np.float32), radius=rr, rgb=(0.93, 0.70, 0.26), specular=1.0, shininess=180.0, cast_shadows=False, name="Droplets"))
    return PandaFrame(q_arm=sc.q_at(t).copy(), nodes_left=np.zeros((0, 3)), nodes_right=np.zeros((0, 3)), umag_left=np.zeros(0), umag_right=np.zeros(0),
                      object_center=np.zeros(3), object_R=np.eye(3), object_size=np.full(3, 0.01), finger_opening=sc.finger_opening(t), draw_object=False,
                      particles=parts, fluids=[_beer(sc, t), _glass(sc)], surfaces=list(extra_surfaces or []))


# ---------------------------------------------------------------------------------------------------------------- close-up geometry
class BounceGeometry:
    """Positions of the shell's nodes (lab frame) and the strain of its faces at any simulated time around the bounce: before the contact the undeformed
    ball on the dense track, in the recorded window the shell snapshots, after it the last snapshot relaxed onto the ball of the track (the offset between the
    shell's centre at the end of the window and the rigid ball decays to zero during the move out, so the front half and the main view match again)."""

    def __init__(self, sc: StateScene) -> None:
        b = sc.meta["bounce"]
        self.sc, self.b = sc, b
        self.X0, self.Q = sc.static["X0"], sc.static["Q"]
        self.snaps, self.ts = sc.static["snaps"].astype(float), sc.static["snap_t"]
        self.tf, self.t_b = b["t_first_contact"], b["t"]
        self.v_in, self.v_out = np.asarray(b["v_in"]), np.asarray(b["v_out"])
        R = sc.radius
        self.C0 = np.array([b["c0"][0] - self.v_in[0] * self.tf, b["c0"][1] - self.v_in[1] * self.tf, R + abs(self.v_in[2]) * self.tf])
        self.t_a = self.t_b + self.ts[0] - self.tf
        self.t_e = self.t_b + self.ts[-1] - self.tf
        self.strains = [face_strain(self.X0, X, self.Q) for X in self.snaps]
        self.red = red_end(self.strains)
        self.smax = float(max(s.max() for s in self.strains))
        low = np.array([X[:, 2].min() - X[:, 2].mean() for X in self.snaps])
        self.flat = float((low - low[0]).max())
        self.c_end = self.snaps[-1].mean(axis=0) + self.C0 + self.v_in * self.ts[-1]          # shell centre at the end of the window
        self.rigid_end = self._track(self.t_e)
        self.delta = self.c_end - self.rigid_end
        self.t_end_move = None

    def _track(self, t: float) -> np.ndarray:
        tr = self.sc.traj
        return np.array([np.interp(t, tr[:, 0], tr[:, 1 + k]) for k in range(3)])

    def centre(self, t: float) -> np.ndarray:
        """Centre of the ball drawn at time t (the track, joined to the shell's centre at the end of the window)."""
        if t < self.t_a or t > self.t_e:
            c = self._track(t)
            if t > self.t_e and self.t_end_move:
                w = 1.0 - smooth((t - self.t_e) / (self.t_end_move - self.t_e))
                c = c + w * self.delta
            return c
        j = int(np.argmin(np.abs(self.t_b + self.ts - self.tf - t)))
        return self.snaps[j].mean(axis=0) + self.C0 + self.v_in * self.ts[j]

    def nodes(self, t: float):
        """(P (N, 3) lab nodes, face strain (F,))."""
        if t < self.t_a:
            phi = self.b["omega_in"] * (t - self.t_a)
            return (_roty(phi) @ self.X0.T).T + self.centre(t), np.zeros(len(self.Q))
        if t <= self.t_e + 1e-12:
            j = int(np.argmin(np.abs(self.t_b + self.ts - self.tf - t)))
            return self.snaps[j] + self.C0 + self.v_in * self.ts[j], self.strains[j]
        last = self.snaps[-1] - self.snaps[-1].mean(axis=0)
        phi = self.b["omega_out"] * (t - self.t_e)
        return (_roty(phi) @ last.T).T + self.centre(t), np.zeros(len(self.Q))


def _roty(phi: float) -> np.ndarray:
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def closeup_plan(sc: StateScene, geo: BounceGeometry, n_move: int, fps: float = FPS) -> dict:
    """Times, camera weight s, front-half weight and tint weight of every frame of the close-up clip: move in (rate 1 -> 1 / slow), the recorded window,
    move out (rate 1 / slow -> 1)."""
    slow = sc.meta["closeup_factor"]
    r_in = ramp_times(0.0, n_move + 1, fps, 1.0, 1.0 / slow)
    T0 = geo.t_a - r_in[-1]
    t_in = T0 + r_in[:n_move]
    s_in = np.array([smooth(k / n_move) for k in range(n_move)])
    t_win = geo.t_b + geo.ts - geo.tf
    S = len(t_win)
    nf = max(2, int(round(FADE_S * fps)))
    tint = np.array([min(smooth(j / nf), smooth((S - 1 - j) / nf)) for j in range(S)])
    r_out = ramp_times(0.0, n_move + 1, fps, 1.0 / slow, 1.0)
    t_out = geo.t_e + r_out[1:]
    s_out = np.array([1.0 - smooth(k / n_move) for k in range(1, n_move + 1)])
    t = np.concatenate([t_in, t_win, t_out])
    s = np.concatenate([s_in, np.ones(S), s_out])
    tint_all = np.concatenate([np.zeros(n_move), tint, np.zeros(n_move)])
    return {"t": t, "s": s, "tint": tint_all, "n_in": n_move, "n_win": S, "n_out": n_move, "T0": float(T0), "T1": float(t_out[-1]), "slow": slow,
            "rate": np.concatenate([np.diff(t_in, append=t_win[0]) * fps, np.full(S, 1.0 / slow), np.diff(np.concatenate([[t_win[-1]], t_out])) * fps])}


def closeup_camera_base(geo: BounceGeometry) -> FreeCamera:
    return FreeCamera(lookat=np.array([geo.b["c0"][0] - SHIFT, geo.b["c0"][1], 0.019]), distance=0.15, azimuth=-90.0, elevation=-3.0, fovy=40.0)


def _tracking_lookat(geo: BounceGeometry, t: float) -> np.ndarray:
    """Look-at point of the close-up camera: the fixed contact point inside the recorded window, the ball's motion added before and after it
    (continuous at both ends of the window)."""
    base = closeup_camera_base(geo).lookat
    if geo.t_a <= t <= geo.t_e:
        return base  # inside the window the camera is fixed on the contact point
    d = geo.centre(t) - geo.centre(geo.t_a if t < geo.t_a else geo.t_e)
    return base + np.array([d[0], d[1], max(d[2], 0.0)])


def closeup_frame(sc: StateScene, geo: BounceGeometry, rend, plan: dict, k: int, size=SIZE) -> np.ndarray:
    t, s, tint = float(plan["t"][k]), float(plan["s"][k]), float(plan["tint"][k])
    ball_c = geo.centre(t)
    main = main_camera(sc, t, ball_c)
    base = closeup_camera_base(geo)
    cam = blend_camera(main, base, s)
    s_l = smooth(min(1.0, 2.5 * s))
    cam.lookat = (1 - s_l) * main.lookat + s_l * _tracking_lookat(geo, t)
    # A: the main drawing (rigid sphere); B: the section view of the shell
    rend.set_frame(scene_frame(sc, t, ball_centre=ball_c))
    A = rend.render(*size, cam)
    a_s = s
    if a_s <= 1e-4 and tint <= 0.0:
        return A
    P, st = geo.nodes(t)
    tris = np.concatenate([geo.Q[:, [0, 1, 2]], geo.Q[:, [0, 2, 3]]])
    fwd = cam.basis()[0]
    rear = V.rear_faces(geo.X0, geo.Q, -np.array([fwd[0], fwd[1], 0.0]) / np.hypot(fwd[0], fwd[1]))
    rear_tri = np.concatenate([rear, rear + len(geo.Q)])
    rend.set_frame(scene_frame(sc, t, ball_centre=ball_c, with_ball=False, extra_surfaces=[SurfaceMesh(P, tris[rear_tri], rgb=BALL_RGB, smooth=True)]))
    Bgrey = rend.render(*size, cam)
    Bsec = V.section_colour_image(Bgrey, cam, P, geo.Q, geo.X0, st, geo.red, thickness=geo.b["thickness"], tint=1.0, lines=tint, base_rgb=BALL_RGB)
    img = (1 - a_s) * A.astype(np.float32) + a_s * Bsec.astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------------------------------------------- steps 2 and 3
def render_clips(run_dir: Path, rend, n_move: int | None = None) -> dict:
    """Render ``clips/main.mp4`` and ``clips/closeup.mp4`` from ``states/`` (no physics)."""
    run_dir = Path(run_dir)
    sc = StateScene(run_dir)
    n_move = n_move or int(round(MOVE_S * FPS))
    clips = run_dir / "clips"
    clips.mkdir(exist_ok=True)
    t_end = float(sc.times[-1])
    info = {"fps": FPS}
    t0 = time.perf_counter()
    nm = int(np.floor(t_end * FPS)) + 1
    with vp.ClipWriter(clips / "main.mp4", fps=FPS) as w:
        for k in range(nm):
            t = k / FPS
            ball = sc.balls_at(t)[0]
            rend.set_frame(scene_frame(sc, t))
            w.write(rend.render(*SIZE, main_camera(sc, t, ball)))
    info["main"] = {"frames": nm, "render_s": time.perf_counter() - t0}
    if "bounce" in sc.meta:
        t1 = time.perf_counter()
        geo = BounceGeometry(sc)
        jpk = int(np.argmax([float(x.mean()) for x in geo.strains]))
        info["strain_max"] = geo.smax
        for key, fname in (("closeup_slowmo", "closeup_slowmo.mp4"),):
            t1 = time.perf_counter()
            plan = closeup_plan(sc, geo, n_move)
            geo.t_end_move = plan["T1"]
            with vp.ClipWriter(clips / fname, fps=FPS) as w:
                for k in range(len(plan["t"])):
                    w.write(closeup_frame(sc, geo, rend, plan, k))
            # stills: the peak flattening frame and the first frame of the window
            from PIL import Image

            for name, k in (("still_closeup_peak.png", plan["n_in"] + jpk), ("still_closeup_before.png", plan["n_in"])):
                Image.fromarray(closeup_frame(sc, geo, rend, plan, k)).save(run_dir / name)
            info[key] = {"frames": len(plan["t"]), "render_s": time.perf_counter() - t1, "T0": plan["T0"], "T1": plan["T1"], "n_in": plan["n_in"], "n_win": plan["n_win"],
                         "n_out": plan["n_out"], "slow": plan["slow"], "t_a": float(geo.t_a), "t_e": float(geo.t_e), "times": [float(x) for x in plan["t"]],
                         "rate": [float(x) for x in plan["rate"]], "s": [float(x) for x in plan["s"]], "tint": [float(x) for x in plan["tint"]], "red": geo.red,
                         "strain_max": geo.smax}
    (clips / "render.json").write_text(json.dumps(info))
    return info


BADGES = {"wind-up": (47, 125, 225), "ready": (96, 106, 120), "throw": (232, 128, 32), "flight": (130, 96, 230), "bounce": (214, 60, 60),
          "splash": (34, 166, 110), "settle": (96, 106, 120)}


def phase_at(sc: StateScene, t: float, t_a: float | None, t_e: float | None) -> str:
    """Phase name at simulated time ``t``: the throw (wind-up, ready, throw), flight, the table bounce (the recorded shell window), splash, settle."""
    if t < sc.t_release:
        return sc.throw.phase(t) if sc.throw.phase(t) in ("wind-up", "ready") else "throw"
    if t_a is not None and t_a - 2e-4 <= t <= t_e + 5e-4:
        return "bounce"
    if sc.t_entry is not None and t >= sc.t_entry:
        return "splash" if t < sc.t_entry + 1.0 else "settle"
    return "flight"


def panel_rows(sc: StateScene, t: float, rate: float, red: float, run: dict, t_a=None, t_e=None):
    """Rows of the status panel of ``video_detailed.mp4`` at simulated time ``t``; ``rate`` (simulated s per video s) is not shown (the panel shows
    no playback rate, rule of 2026-11-14)."""
    from src.rendering.status_panel import DIM_RGB, Cell, Row

    pos = np.array([np.interp(t, sc.traj[:, 0], sc.traj[:, 1 + k]) for k in range(3)]) if t >= sc.traj[0, 0] else sc.balls_at(t)[0]
    if t >= sc.traj[0, 0]:
        vel = np.array([np.interp(t, sc.traj[:, 0], sc.traj[:, 4 + k]) for k in range(3)])
    else:                                                        # held in the hand: the speed of the pad midpoint
        vel = (sc.balls_at(t + 4e-3)[0] - sc.balls_at(max(t - 4e-3, 0.0))[0]) / 8e-3
    ph = phase_at(sc, t, t_a, t_e)
    b = sc.meta.get("bounce", {})
    sim_speed = f"{run['rtf']:.2f}x real time"
    note = "physics alone, whole run\n" + (run["speed_source"] + "\n" if run.get("speed_source") else "") + run["machine"]   # one speed number only
    return [Row("Simulated", [Cell("Panda throws a ball", font="label")], note="40 mm 2.7 g ball, ABS shell FEM\n(600 elements, wall %.2f mm) at the table\nbeer 317 ml in a 95 mm goblet, LBM 3 mm" % (1e3 * b.get("thickness", 0.0))),
            Row("Time", [Cell(f"{t:7.4f} s")], rule=True),
            Row("Action", [Cell(ph.capitalize(), badge=BADGES.get(ph, BADGES["settle"]))]),
            Row("Ball", [Cell(f"{np.linalg.norm(vel):.2f} m/s"), Cell(f"z {1e3 * pos[2]:.0f} mm", DIM_RGB, font="small")]),
            Row("Face strain", [Cell("0"), Cell(f">= {100 * red:.2f} %")], colorbar="white_redff", note="mean edge strain of each face\n(99th percentile); mesh in the close-up", rule=True),
            Row("Simulation speed", [Cell(sim_speed)], note=note, rule=True)]


def _detailed_video(run_dir: Path, sc: StateScene, src: str, dst: str, times, rates, c: dict, run: dict) -> int:
    """``dst`` = the frames of ``src`` plus the status panel (simulated time and playback rate per frame from ``times`` and ``rates``)."""
    from src.rendering.status_panel import StatusPanel

    panel = StatusPanel("Robotics simulator", subtitle="Panda throws a ping-pong ball into a goblet of beer")
    n = 0
    with vp.ClipWriter(run_dir / dst, fps=FPS) as w:
        for fr, t, r in zip(vp._decode(run_dir / src, 0.0, len(times) / FPS + 1.0, 1.0, SIZE, FPS), times, rates):
            w.write(panel.draw(np.ascontiguousarray(fr), panel_rows(sc, t, r, c["red"], run, c["t_a"], c["t_e"]), scale=PANEL_SCALE))
            n += 1
    return n


def assemble_videos(run_dir: Path, run: dict | None = None, slowmo: bool = False) -> dict:
    """``video_clean.mp4`` = the main clip alone over T_START to T_END (naive simulator video: fixed camera, real time, no zoom, no close-up, no mesh lines, no text)
    and ``video_detailed.mp4`` = the same frames plus the status panel. Only with ``slowmo``: ``video_slowmo_clean.mp4`` / ``video_slowmo_detailed.mp4`` = the
    slow-motion close-up clip (``clips/closeup_slowmo.mp4``), without / with the panel. ``clips/edit.json`` has the simulated time and the playback rate of every frame.
    ``run`` (from ``summary.json``): rtf, rtf_lattice (physics alone) for the simulation speed row; ``machine``: the panel text of the recorded
    machine state (default: from ``machine_state.json`` of the run, see ``src/utils/machine_state.py``)."""
    run_dir = Path(run_dir)
    clips = run_dir / "clips"
    info = json.loads((clips / "render.json").read_text())
    nm = info["main"]["frames"]
    cs = info.get("closeup_slowmo")
    if cs is None:
        raise RuntimeError("no close-up clip")
    k0 = int(round(T_START * FPS))
    k_end = min(nm, int(round(T_END * FPS)))
    out = vp.assemble([vp.Cut(str(clips / "main.mp4"), k0 / FPS, k_end / FPS)], run_dir / "video_clean.mp4", size=SIZE, fps=FPS)
    times = [k / FPS for k in range(k0, k_end)]
    rates = [1.0] * len(times)
    (clips / "edit.json").write_text(json.dumps({"times": times, "rates": rates, "frames": out["frames"], "pieces": out["pieces"]}))
    sc = StateScene(run_dir)
    run = dict(run or {})
    run.setdefault("rtf", 0.0), run.setdefault("rtf_lattice", 0.0)
    if "machine" not in run:
        run["machine"] = ms.panel_text(ms.load(run_dir))
    n = _detailed_video(run_dir, sc, "video_clean.mp4", "video_detailed.mp4", times, rates, cs, run)
    out.update({"sim_time_of_frame": times, "rate_of_frame": rates, "detailed_frames": n})
    if slowmo:
        slow = vp.assemble([vp.Cut(str(clips / "closeup_slowmo.mp4"))], run_dir / "video_slowmo_clean.mp4", size=SIZE, fps=FPS)
        _detailed_video(run_dir, sc, "video_slowmo_clean.mp4", "video_slowmo_detailed.mp4", cs["times"], cs["rate"], cs, run)
        out["slowmo"] = {"frames": slow["frames"], "seconds": slow["seconds"]}
    return out


def run_summary(run_dir: Path, machine_state=None) -> dict:
    """Simulation speed numbers of the run from ``summary.json`` (measured physics real-time factor) and the panel text of the recorded
    machine state (``machine_state``: a record file, default ``machine_state.json`` of the run; "not recorded" without one)."""
    f = Path(run_dir) / "summary.json"
    sp = ms.load_speed(run_dir)
    if sp is not None:                      # the speed of a separate physics-only timing run of the same scene (panel_speed.json)
        return {"rtf": float(sp["rtf"]), "rtf_lattice": 0.0, "machine": ms.panel_text(sp["machine_state"]), "speed_source": sp["source"]}
    machine = ms.panel_text(ms.load(run_dir, machine_state))
    if not f.exists():
        return {"machine": machine}
    d = json.loads(f.read_text())
    return {"rtf": d["physics_rtf_all"], "rtf_lattice": d.get("physics_rtf_lattice_running") or 0.0, "machine": machine}


def render_stills(run_dir: Path, rend) -> list:
    """Main view stills (clean, no text) at the release, the bounce, the entry, 0.25 s and 1 s after it, and the end."""
    from PIL import Image

    sc = StateScene(run_dir)
    tb = sc.meta.get("bounce", {}).get("t")
    te = sc.t_entry
    names = [("release", sc.t_release), ("bounce", tb), ("entry", te and te + 0.02), ("splash", te and te + 0.25), ("settle", te and te + 1.0), ("end", sc.times[-1] - 0.01)]
    done = []
    for name, tt in names:
        if tt is None:
            continue
        rend.set_frame(scene_frame(sc, tt))
        Image.fromarray(rend.render(*SIZE, main_camera(sc, tt, sc.balls_at(tt)[0]))).save(Path(run_dir) / f"still_{name}.png")
        done.append(name)
    return done


def rerender(run_dir: Path, machine_state=None, slowmo: bool = False) -> dict:
    """Steps 2 and 3 only (no physics). ``machine_state``: record file of the run's machine state (default ``machine_state.json`` of the run);
    ``slowmo``: also the slow-motion close-up videos."""
    from beer_pong import make_renderer

    rend = make_renderer()
    info = render_clips(run_dir, rend)
    render_stills(run_dir, rend)
    return {"render": info, "assembly": assemble_videos(run_dir, run_summary(run_dir, machine_state), slowmo=slowmo)}


if __name__ == "__main__":
    # default run: the reduced ball model (2026-11-12, results/throw_dx3mm_rom); results/throw_dx3mm is the full shell reference
    import argparse

    ap = argparse.ArgumentParser(description="steps 2 and 3 of the video pipeline from the saved states (no physics)")
    ap.add_argument("run_dir", nargs="?", default=None, help="result folder with states/ (default: results/throw_dx3mm_rom or results/throw_dx3mm)")
    ap.add_argument("--machine-state", default=None, help="machine state record of the run (default: <run_dir>/machine_state.json)")
    ap.add_argument("--assemble-only", action="store_true", help="step 3 only (the status panel is drawn there): the videos from the existing clips")
    ap.add_argument("--slowmo", action="store_true", help="also video_slowmo_{clean,detailed}.mp4 (the slow-motion close-up; not by default: videos play in real time)")
    a = ap.parse_args()
    d = Path(a.run_dir) if a.run_dir else next((HERE / "results" / c for c in ("throw_dx3mm_rom", "throw_dx3mm")
                                                         if (HERE / "results" / c / "states").exists()), HERE / "results" / "throw_dx3mm")
    out = {"assembly": assemble_videos(d, run_summary(d, a.machine_state), slowmo=a.slowmo)} if a.assemble_only else rerender(d, a.machine_state, slowmo=a.slowmo)
    print({k: (v if k != "assembly" else {kk: vv for kk, vv in v.items() if kk not in ("sim_time_of_frame", "rate_of_frame")}) for k, v in out.items()})
