#!/usr/bin/env python
"""The Panda crushes the 355 ml aluminium can, as hard as the real robot can (shell FEM, Warp).

    python examples/d_can_crush/can_crush.py --scenario upright           # headless -> results/upright/ (summary, force plot, stills)
    python examples/d_can_crush/can_crush.py --scenario dent --video      # + video.mp4 (1920x1080)
    python examples/d_can_crush/can_crush.py --all --video                # the three scenarios
    python examples/d_can_crush/can_crush.py --scenario side --interactive  # live window (may be slower than real time)

Scenarios (see README.md, section "Panda scenarios"):

* ``upright``: the closed fingertips push straight down on the lid of the upright can.
* ``dent``: the open hand closes its two fingers on opposite sides of the can at mid height and squeezes with the largest grasping
  force of the Franka Hand (140 N), releases and backs away (no top-down push, 2026-11-01). (``dent_poke``: the earlier
  attempt, a fingertip poke into one side with the base of the can held.)
* ``side``: the can lies on its side on the table, the fingertips push down on the middle of the wall.

``--arm dynamic`` (``dent`` only, 2026-11-15 l, ``can_dynamic.py``): the dynamic Panda (torque control at 1 kHz within
Franka's limits) with the gripper at the 70 N continuous grasp force, two-way coupled to the shell without time scaling
(``--dyn time_scale=25`` for the production scaling as a sensitivity run); see the docstring of ``can_dynamic.py``.

Force limit: at every step of the contact phase the largest push force the Panda can apply along the push direction at
its current pose follows from the joint torque limits (87 Nm joints 1 to 4, 12 Nm joints 5 to 7), the Jacobian of the
fingertip contact point and the gravity load of the arm (``src/robot/panda_push.py``). The hand advances at the
quasi-static contact speed while the measured contact force is below that limit and backs off above it (an admittance
law); the measured force and the limit are plotted. The contact phases run on the shell engine at ``--v-sim`` (0.5 m/s),
the real robot would press at ``--v-real`` (20 mm/s): the shell time is stretched by v_sim / v_real to robot time
(quasi-static, verified by the kinetic / internal energy ratio and by a run at half the speed). Approach and retreat
motions have no contact and are kinematic.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[1] / "examples"))

import can_model as cm  # noqa: E402
import closeup as cu  # noqa: E402
import crush_run as cr  # noqa: E402
from src.grasp.material_scene import Key, PoseTrack, rotvec, rot_axis  # noqa: E402
from src.robot.panda import PandaArm  # noqa: E402
from src.robot.panda_push import (C_GRASP, C_TIP, TIP_END, finger_closing_dirs, hand_bodies, hand_pose_target, push_capability, search_push_pose,  # noqa: E402
                                  solve_ik)
from src.shell import Plane, ShellSim  # noqa: E402
from src.shell.diagnostics import max_interpenetration  # noqa: E402
from src.shell.reference import body_sdf  # noqa: E402
from src.utils import machine_state as ms  # noqa: E402

MM = 1e-3
BLUE, BLACK = "#0000FF", "#000000"
W, H = 1920, 1080
FPS = 30.0
K_MAIN = 3     # lines drawn on the can: every 3rd mesh line (1 mm mesh at the 0.70 m camera distance)
POSES = HERE / "panda_poses.json"
SCENARIOS = ("upright", "dent", "side")
ALL_SCENARIOS = SCENARIOS + ("dent_poke",)   # dent_poke: the earlier one sided fingertip poke

# ----------------------------------------------------------------------------------------------- settings
DEFAULTS = dict(
    h_circ=1.0, h_ax=1.0,           # mesh [mm] (1.5 x 1.5 mm with 2.25e-7 s was tried on 2026-11-02 and rolled back by user decision, see README "Mesh choice")
    target_dt=1.5e-7,               # selective mass scaling target element step [s] (scale it with the element size for a coarser mesh)
    v_sim=0.5,                      # hand speed of the contact phases on the shell [m/s]
    v_real=0.02,                    # hand speed of the real robot in contact [m/s]
    chunk=100,                      # shell steps per control step
    tau_filter=1.0e-4,              # time constant of the force filter of the admittance law [s]
    gain=0.05,                      # force error (fraction of the limit) that gives full speed
    hold_ms=1.5,                    # hold at the limit before the phase ends [ms of shell time]
    settle_ms=2.0,                  # rest after the unloading [ms]
    mu_hand=0.5, mu_table=0.3, mu_self=0.2,
    gap=1.0 * MM,                   # gap between the hand and the shell at the start of a contact phase
    snap_us=40.0,                   # snapshot every this many us of shell time
    max_travel_mm=30.0,
    seed=1,
    grasp_limit=140.0,              # Franka Hand maximum grasping force [N] (datasheet)
    open_start=0.040,               # finger slide joint of the open hand [m] each (pad gap 80 mm)
    max_squeeze_mm=34.0,            # finger travel in contact before the squeeze is stopped
    offset_mm=(0.0, 0.0, 0.0),      # variation for the reduced-model training: shift of the first contact point [mm, world frame]
    limit_scale=1.0,                # variation: scale of the push force limit of the arm
    tilt_deg=0.0,                   # variation: small rotation of the hand about its y axis [deg]
    position_f64=False,             # Warp: node positions in float64 (needed for slow hand speeds, see README 2026-11-12)
    mesh_grading=None,              # optional graded mesh (can_model.GRADING_PRESETS or bands, README 2026-11-21); None: the uniform mesh
    nip=5,                          # through-thickness Gauss points of the shell (5; 3 only as the study option of README "2026-11-21, step cost")
)

CONTROLLER_TIMES = ("chunk", "tau_filter", "hold_ms", "settle_ms", "snap_us")   # in shell time; scaled by --controller-ref-v


def load_poses(arm: PandaArm, force_search: bool = False) -> dict:
    """Arm configurations of the largest fingertip push force (random search, stored in ``panda_poses.json``)."""
    if POSES.exists() and not force_search:
        return json.loads(POSES.read_text())
    t_lid = cm.H_CAN + 0.1e-3
    spec = {"down_top": (t_lid + 0.5e-3, "down"), "down_side": (2 * cm.R_BODY + 0.1e-3 + 0.5e-3, "down"),
            "horizontal": (cm.H_CAN / 2, "horizontal")}
    out = {}
    for k, (z, mode) in spec.items():
        r = search_push_pose(arm, z, mode, iters=80, batch=40000, seed=1, r_range=(0.25, 0.70), tol_dir=np.radians(2), x_min=0.30)
        out[k] = dict(q=r["q"].tolist(), F_max_no_target_fix=float(r["F_max"]), contact=r["contact"].tolist(), d=r["d"].tolist(),
                      R_hand=r["R_hand"].tolist(), z_target=z, mode=mode)
        print(f"  pose search {k}: {r['F_max']:.1f} N at {np.round(r['contact'], 3)}")
    POSES.write_text(json.dumps(out, indent=1))
    return out


def hand_R(z_axis, y_hint) -> np.ndarray:
    """Hand rotation (columns x, y, z) with the z axis (the fingers) along ``z_axis`` and the y axis (finger slide) as close
    as possible to ``y_hint``."""
    z = np.asarray(z_axis, float)
    z = z / np.linalg.norm(z)
    y = np.asarray(y_hint, float) - (np.asarray(y_hint, float) @ z) * z
    y = y / np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z], axis=1)


class Arm:
    """Panda with inverse kinematics of the fingertip contact point and hand orientation."""

    def __init__(self, q0):
        self.arm = PandaArm()
        self.q = np.asarray(q0, float).copy()

    def pose_to(self, R, p, steps=40):
        """Move the hand to orientation ``R`` and contact point ``p`` in ``steps`` small IK steps (from the current q)."""
        Rh0 = self.arm.kin.hand(self.q)[0]
        p0 = self.contact()
        w = rotvec(Rh0.T @ R)
        th = float(np.linalg.norm(w))
        err = 0.0
        for k in range(1, steps + 1):
            s = k / steps
            Rk = Rh0 @ (np.eye(3) if th < 1e-12 else rot_axis(w / th, s * th))
            self.q, err = solve_ik(self.arm, self.q, hand_pose_target(self.arm, Rk, p0 + s * (p - p0)), n=100, tol=1e-8)
        if err > 1e-5:
            raise RuntimeError(f"IK did not converge (error {err:.2e})")
        return self.q

    def contact(self):
        from src.robot.panda_push import contact_point

        return contact_point(self.arm, self.q)

    def hand_R(self):
        return self.arm.kin.hand(self.q)[0]


# ----------------------------------------------------------------------------------------------- shell world
class ShellWorld:
    """The can on the table (a plane) and the Panda hand bodies, advanced by one shell engine (Warp by default)."""

    def __init__(self, scenario, geom, hand_arm, q_hand, o):
        self.o = o
        self.scenario = scenario
        kw = {} if o.get("mesh_grading") is None else dict(grading=o["mesh_grading"])
        m, info = cr.build_can_model(o["h_circ"] * MM, o["h_ax"] * MM, 1.0, o["target_dt"], 0.1, "random", o["seed"], o["mu_table"], o.get("mu_self", 0.0),
                                     (0.02, 0.05, 0.05), foot_height=10.0 * MM, nip=int(o.get("nip", 5)), **kw)
        self.n_circ = int(info["n_circ"])
        x = m.x0.copy()
        zb = x[:, 2].min()
        self.ring = x[:, 2] < zb + 1e-9
        self.top_ring = np.isclose(x[:, 2], cm.H_CAN) & (np.hypot(x[:, 0], x[:, 1]) > cm.R_NECK - 1e-6)
        self.ax0 = x[:, 2] - zb                      # axial coordinate in the can frame
        self.r0 = np.hypot(x[:, 0], x[:, 1])
        self.is_wall = (self.ax0 > 12 * MM) & (self.ax0 < cm.Z_TAPER0 - 2 * MM)
        nt_bot = m.node_thick[self.ring].max()
        self.nt_bot = nt_bot
        if scenario == "side":
            a = np.asarray(geom["axis"], float)
            down = np.array([0.0, 0.0, -1.0])
            Rc = np.stack([down, np.cross(a, down), a], axis=1)     # can z -> a, can x -> down
            ctr = np.array([geom["cx"], geom["cy"], cm.R_BODY + 0.5 * cm.T_THIN])
            xw = (x - np.array([0.0, 0.0, zb + 0.5 * cm.H_CAN])) @ Rc.T + ctr
            self.z_mid_top = ctr[2] + cm.R_BODY              # mid-surface of the top generatrix
        else:
            xw = x + np.array([geom["cx"], geom["cy"], 0.5 * nt_bot - zb])
        # The engine works in a frame centred on the can (float32 positions: a node at x = 0.4 m cannot resolve the 1e-8 m steps of a slow
        # contact, a node within 0.13 m of the origin can); world positions are shell positions plus ``origin``.
        self.origin = np.array([geom["cx"], geom["cy"], 0.0])
        xw = xw - self.origin
        m.x0 = xw
        self.x_init = xw.copy()
        self.z_lid = float(xw[self.top_ring, 2].mean()) if scenario != "side" else None
        self.z_mid = 0.5 * float(xw[self.ring, 2].mean() + xw[self.top_ring, 2].mean()) if scenario != "side" else None
        m.planes = [Plane(np.zeros(3), np.array([0.0, 0.0, 1.0]), np.zeros(3), o["mu_table"])]
        m.bodies = [b for _, b in self._shifted(hand_arm, q_hand)]
        m.position_f64 = bool(o.get("position_f64", False))
        if o.get("contact_vreg") is not None:     # regularisation speed of the self contact friction (model default 0.01 m/s)
            m.contact_vreg = float(o["contact_vreg"])
        self.m = m
        if o.get("backend") == "rom":      # reduced model (POD of the deformation, src/shell/rom_engine.py): the step is not limited by the element size
            from types import SimpleNamespace

            from src.shell.rom_engine import RomEngine

            m.dt = float(o["rom_dt"])
            self.sim = SimpleNamespace(engine=RomEngine(m, o["rom_file"], dt=o["rom_dt"], safety_dt=o.get("rom_safety", 1.6), kappa=o.get("rom_kappa", 0.25), zeta=o.get("rom_zeta", 0.5), kappa_s=o.get("rom_kappa_s"), eps_scale=o.get("rom_eps_scale")), backend="rom", wall=0.0, model=m)
        else:
            self.sim = ShellSim(m, o.get("backend", "warp"))
        self.eng = self.sim.engine
        self.backend = self.sim.backend
        self.diagnostics = None
        if o.get("fast_dent"):
            from dent_gpu_diagnostics import DentDiagnostics
            self.diagnostics = DentDiagnostics(m, self.eng)
        self.t = 0.0
        self.wall_s = 0.0
        self.n_bodies = len(m.bodies)
        self._R = [b.R for b in m.bodies]
        self.tri = np.concatenate([m.quads[:, [0, 1, 2]], m.quads[:, [0, 2, 3]]]).astype(np.int64)
        self.phi = np.arctan2(x[:, 1], x[:, 0])
        self.split_dir = None

    def last_nodes_subsample(self, x, step=3):
        return np.asarray(x, np.float64)[::step]

    def _shifted(self, arm, q, opening=0.0):
        hb = hand_bodies(arm, q, opening, friction=self.o["mu_hand"])
        for _, b in hb:
            b.center = b.center - self.origin
        return hb

    def world_positions(self, x=None):
        """Node positions in the world frame (float32) from shell frame positions (default: the engine's)."""
        x = self.eng.positions() if x is None else x
        return (x + self.origin).astype(np.float32)

    def place_hand(self, arm: PandaArm, q, opening=0.0):
        hb = self._shifted(arm, q, opening)
        for i, (_, b) in enumerate(hb):
            self.eng.set_body_pose(i, b.center, b.R)
            self.eng.set_body_velocity(i, np.zeros(3))
        self._R = [b.R for _, b in hb]
        if self.diagnostics is not None:
            self.diagnostics.rotations.assign(np.array(self._R, dtype=np.float64))

    def set_clamp(self, on: bool):
        fv = np.ones((self.m.n_nodes, 3))
        fw = np.ones((self.m.n_nodes, 3))
        if on:
            fv[self.ring] = 0.0
            fw[self.ring] = 0.0
        self.eng.set_free(fv, fw)

    def penetration(self, x):
        """Largest depth [m] of a shell node inside a hand body beyond the contact thickness (0 if none)."""
        P = self.eng.body_positions()
        worst = 0.0
        for i, b in enumerate(self.m.bodies):
            sd, _ = body_sdf(x, P[i], self._R[i], b.half, b.radius)
            worst = max(worst, float(np.max(0.5 * self.m.node_thick - sd)))
        return worst

    def deform(self, x):
        """Deformation of the can (axis from the ring centroids): change of height along the axis, largest inward and
        outward radial displacement in the middle band, near the lid and near the base, slide of the can on the table."""
        def axis(xx):
            cb, ct = xx[self.ring].mean(0), xx[self.top_ring].mean(0)
            a = ct - cb
            return cb, a / np.linalg.norm(a), float(np.linalg.norm(a))

        cb0, a0, h0 = axis(self.x_init)
        cb, a, h = axis(x)

        def rad(xx, cb_, a_):
            d = xx - cb_
            return np.linalg.norm(d - np.outer(d @ a_, a_), axis=1)

        dr = rad(x, cb, a) - rad(self.x_init, cb0, a0)      # radial displacement, positive outward
        w = self.is_wall
        ax_ = self.ax0
        mid = w & (np.abs(ax_ - 0.5 * cm.H_CAN) < 15 * MM)
        lid = (ax_ > cm.H_CAN - 15 * MM)
        foot = (ax_ < 12 * MM)
        lidn = self.ax0 > cm.H_CAN - 0.5 * MM
        ax_move = ((x - cb) @ a - (self.x_init - cb0) @ a0)
        side = {}
        if self.split_dir is not None:
            sg = (x - cb) @ self.split_dir
            sg0 = (self.x_init - cb0) @ self.split_dir
            for nm, sel in (("plus", sg0 > 0), ("minus", sg0 < 0)):
                side[f"inward_max_mid_{nm}_mm"] = float(-dr[mid & sel].min() / MM)
        out = dict(**side, lid_dish_max_mm=float(-(ax_move[lidn].min() - ax_move[self.top_ring].mean()) / MM),
                   height_change_mm=float((h - h0) / MM), inward_max_mid_mm=float(-dr[mid].min() / MM), outward_max_mid_mm=float(dr[mid].max() / MM),
                   inward_max_lid_mm=float(-dr[lid].min() / MM), inward_max_foot_mm=float(-dr[foot].min() / MM),
                   inward_max_wall_mm=float(-dr[w].min() / MM),
                   slide_mm=float(np.linalg.norm((cb - cb0)[:2]) / MM), tilt_deg=float(np.degrees(np.arccos(np.clip(a @ a0, -1, 1)))))
        return out


# ----------------------------------------------------------------------------------------------- scenario
class Sim:
    """One scenario: a generator of frames (robot motion and shell snapshots), force log, phases and summary.
    Also the interface of the live window (``step``, ``build_frame``, ``t``, ``dt``, ``done``, ``phase``, ``success``)."""

    def __init__(self, scenario, o):
        self.o = o
        self.scenario = scenario
        self.t = 0.0           # playback time [s]
        self.dt = 1.0 / FPS
        self.phase = "Start"
        self.failed = None
        self.done = False
        self.log = {"t": [], "F": [], "F_raw": [], "F_lim": [], "s": [], "phase": [], "ke_int": []}
        self.phases: list[dict] = []
        self.robot_t = 0.0
        self.t_shell_total = 0.0
        self.cur = None
        self.last_x = None
        self.opening = 0.0
        self.avoid_dir = None
        self.hook = None       # optional callback(sim, engine, T, phase_name, s) after every control chunk (reduced model training data)
        self.setup()
        self.last_x = self.world.world_positions()
        self.gen = self.run_iter()

    # ---------------------------------------------------------------- poses and can
    def setup(self):
        o = self.o
        P = self.P = load_poses(PandaArm())
        sc = self.scenario
        Rb = cm.R_BODY
        gap = o["gap"]
        yd = lambda key: np.array(P[key]["R_hand"])[:, 1] * [1, 1, 0]
        up = np.array([0.0, 0.0, 1.0])
        if sc == "upright":
            c = np.array(P["down_top"]["contact"])
            geom = dict(cx=c[0], cy=c[1])
            self.arm = Arm(P["down_top"]["q"])
            self.R_main = hand_R([0, 0, -1], yd("down_top"))
            self.d_push = -up
        elif sc == "side":
            c = np.array(P["down_side"]["contact"])
            self.R_main = hand_R([0, 0, -1], yd("down_side"))
            geom = dict(cx=c[0], cy=c[1], axis=self.R_main[:, 1].copy())
            self.arm = Arm(P["down_side"]["q"])
            self.d_push = -up
        elif sc == "dent":                          # two finger grasp: the can axis is under the middle of the pads
            c = np.array(P["horizontal"]["contact"])
            dh = np.array(P["horizontal"]["d"])
            dh[2] = 0.0
            dh /= np.linalg.norm(dh)
            geom = dict(cx=c[0] - dh[0] * (TIP_END - C_GRASP), cy=c[1] - dh[1] * (TIP_END - C_GRASP))
            self.arm = Arm(P["horizontal"]["q"])
            self.R_main = hand_R(dh, [-dh[1], dh[0], 0.0])      # jaw axis (hand y) horizontal, pads about 18 mm tall
            self.d_push = dh
            self.avoid_dir = self.R_main[:, 1].copy()
            self.R_down = hand_R([0, 0, -1], yd("down_top"))
        else:                                       # dent_poke: fingertip poke from one side (earlier attempt)
            c = np.array(P["horizontal"]["contact"])
            dh = np.array(P["horizontal"]["d"])
            dh[2] = 0.0
            dh /= np.linalg.norm(dh)
            geom = dict(cx=c[0] + dh[0] * Rb, cy=c[1] + dh[1] * Rb)
            self.arm = Arm(P["horizontal"]["q"])
            self.R_main = hand_R(dh, up)
            self.d_push = dh
            self.avoid_dir = dh
            self.R_down = hand_R([0, 0, -1], yd("down_top"))
        self.geom = geom
        self.world = ShellWorld(sc, geom, self.arm.arm, self.arm.q, o)
        w = self.world
        if sc == "upright":
            self.p_touch = np.array([geom["cx"], geom["cy"], w.z_lid + 0.5 * cm.T_LID + gap])
        elif sc == "side":
            self.p_touch = np.array([geom["cx"], geom["cy"], w.z_mid_top + 0.5 * cm.T_THIN + gap])
        elif sc == "dent":
            self.p_touch = np.array([geom["cx"], geom["cy"], w.z_mid]) + self.d_push * (TIP_END - C_GRASP)
            self.p_touch2 = np.array([geom["cx"], geom["cy"], w.z_lid + 0.5 * cm.T_LID + gap])
            w.split_dir = self.R_main[:, 1].copy()
        else:
            self.p_touch = np.array([geom["cx"], geom["cy"], w.z_mid]) - self.d_push * (Rb + 0.5 * cm.T_THIN + gap)
            self.p_touch2 = np.array([geom["cx"], geom["cy"], w.z_lid + 0.5 * cm.T_LID + gap])
        if o["tilt_deg"]:
            a_ = np.radians(o["tilt_deg"])
            Ry = np.array([[np.cos(a_), 0.0, np.sin(a_)], [0.0, 1.0, 0.0], [-np.sin(a_), 0.0, np.cos(a_)]])
            self.R_main = self.R_main @ Ry
        self.p_touch = self.p_touch + np.asarray(o["offset_mm"], float) * MM
        self.arm.pose_to(self.R_main, self.p_touch)
        if sc == "side":
            self.avoid_dir = np.append(geom["axis"][:2], 0.0)
        self.deform0 = w.deform(w.x_init)

    # ---------------------------------------------------------------- frames
    def emit(self, label, shell_t, F, F_lim, s, contact, x=None):
        if x is not None:
            self.last_x = x
        fr = dict(q=self.arm.q.copy(), opening=self.opening, label=label, robot_t=self.robot_t, shell_t=shell_t, F=F, F_lim=F_lim, s=s,
                  contact=contact, x=self.last_x, log_n=len(self.log["t"]), phase=self.phase, play_t=None)
        self.cur = fr
        return fr

    def move(self, keys, label):
        """Kinematic motion of the contact point through keyframes (smoothstep per segment), IK at every frame."""
        track = PoseTrack(keys)
        n = max(1, int(round(track.t_end * FPS)))
        for i in range(1, n + 1):
            p, R = track(i / FPS)
            self.arm.q, err = solve_ik(self.arm.arm, self.arm.q, hand_pose_target(self.arm.arm, R, p), n=60, tol=1e-8)
            if err > 1e-4:
                self.failed = f"IK error {err:.2e} in {label}"
            self.robot_t += 1.0 / FPS
            yield self.emit(label, None, 0.0, None, 0.0, False)

    def path_clearance(self, qs, ts, pts, n=60):
        """Smallest signed distance [m] between the hand bodies and the can nodes ``pts`` along a joint space path."""
        from src.grasp.material_scene import smoothstep

        c = 1e9
        for i in range(n + 1):
            t = ts[-1] * i / n
            k = min(int(np.searchsorted(ts, t, side="right")) - 1, len(qs) - 2)
            q = qs[k] + smoothstep((t - ts[k]) / (ts[k + 1] - ts[k])) * (qs[k + 1] - qs[k])
            for _, b in hand_bodies(self.arm.arm, q):
                sd, _ = body_sdf(pts, b.center, b.R, b.half, b.radius)
                c = min(c, float(sd.min()))
        return c

    def ramp_opening(self, a, b, T, label):
        """Kinematic opening / closing of the fingers (arm at rest)."""
        from src.grasp.material_scene import smoothstep

        n = max(1, int(round(T * FPS)))
        for i in range(1, n + 1):
            self.opening = a + (b - a) * smoothstep(i / n)
            self.robot_t += 1.0 / FPS
            yield self.emit(label, None, 0.0, None, 0.0, False)

    def move_joint(self, qs, ts, label):
        """Joint space motion through the configurations ``qs`` at the times ``ts`` (smoothstep per segment); the clearance of
        the hand bodies to the can nodes is tracked (``self.clearance_min``)."""
        from src.grasp.material_scene import smoothstep

        n = max(1, int(round(ts[-1] * FPS)))
        w = self.world
        pts = w.last_nodes_subsample(self.last_x)
        for i in range(1, n + 1):
            t = i / FPS
            k = min(int(np.searchsorted(ts, t, side="right")) - 1, len(qs) - 2)
            u = smoothstep((t - ts[k]) / (ts[k + 1] - ts[k]))
            self.arm.q = qs[k] + u * (qs[k + 1] - qs[k])
            for _, b in hand_bodies(self.arm.arm, self.arm.q):
                sd, _ = body_sdf(pts, b.center, b.R, b.half, b.radius)
                self.clearance_min = min(getattr(self, "clearance_min", 1e9), float(sd.min()))
            self.robot_t += 1.0 / FPS
            yield self.emit(label, None, 0.0, None, 0.0, False)

    # ---------------------------------------------------------------- contact phase with the admittance law
    def contact_phase(self, name, d, R_hand, p_touch, clamp=False, max_travel=None, grasp=None):
        o = self.o
        w = self.world
        eng = w.eng
        ph_id = len(self.phases)
        ph = dict(name=name, direction=d.tolist(), shell_t_start_ms=w.t * 1e3)
        self.phases.append(ph)
        if grasp is None:
            self.arm.pose_to(R_hand, p_touch)
        w.place_hand(self.arm.arm, self.arm.q, grasp["d0"] if grasp else 0.0)
        ph["kind"] = "grasp" if grasp else "push"
        if clamp:
            w.set_clamp(True)
        v_sim, chunk = o["v_sim"], o["chunk"]
        max_travel = (max_travel or o["max_travel_mm"]) * MM
        s, F_f, F_lim, s_lim = 0.0, 0.0, None, -1.0
        t_snap, t0 = -1.0, w.t
        mode, t_hold, t_settle, unload_extra = "load", 0.0, 0.0, 0.0
        Fmax = Fmax_raw = ke_max = s_at_max = pen_max = s_peak = 0.0
        wall0, steps0 = w.wall_s, eng.steps
        cap = None
        FLf = FRf = FLmax = FRmax = 0.0
        directions = np.asarray(grasp["dirs"][:w.n_bodies]) if grasp is not None else np.broadcast_to(d, (w.n_bodies, 3))
        bulk_velocity = getattr(eng, "set_body_velocities", None)
        linear_impulse = getattr(eng, "body_linear_impulse", None)
        while True:
            if grasp is not None:
                if F_lim is None:
                    F_lim, s_lim = grasp["limit"], 0.0
                    cap = dict(F_max=F_lim, F_max_no_gravity=F_lim, joint=0)
            elif F_lim is None or abs(s - s_lim) > 0.2 * MM:
                self.arm.q, _ = solve_ik(self.arm.arm, self.arm.q, hand_pose_target(self.arm.arm, R_hand, p_touch + s * d), n=60, tol=1e-8)
                cap = push_capability(self.arm.arm, self.arm.q, d, C_TIP, gravity=True)
                F_lim, s_lim = cap["F_max"] * o["limit_scale"], s
            if mode == "load":
                v = v_sim * float(np.clip((F_lim - F_f) / (o["gain"] * F_lim), -0.5, 1.0))
            elif mode == "unload":
                v = -v_sim
            else:
                v = 0.0
            velocities = v * directions
            if bulk_velocity is not None:
                bulk_velocity(velocities)
            else:
                for i, velocity in enumerate(velocities):
                    eng.set_body_velocity(i, velocity)
            dt = min(eng.stable_dt(w.m.dt_safety), w.m.dt)
            eng.set_dt(dt)
            eng.reset_body_impulse()
            tw = time.perf_counter()
            eng.step(chunk)
            eng.synchronize()
            w.wall_s += time.perf_counter() - tw
            T = chunk * dt
            if self.hook is not None:
                self.hook(self, eng, T, name, s)
            f_imp = np.asarray(linear_impulse() if linear_impulse is not None else eng.body_impulse_total()[0])
            if grasp is not None:                      # grasp force: the mean of the two fingers' force along their closing direction
                FL = float(-(f_imp[0] + f_imp[1]) @ grasp["dirs"][0] / T)
                FR = float(-(f_imp[2] + f_imp[3]) @ grasp["dirs"][2] / T)
                F = 0.5 * (FL + FR)
                FLf += (FL - FLf) * (1.0 - np.exp(-T / o["tau_filter"]))
                FRf += (FR - FRf) * (1.0 - np.exp(-T / o["tau_filter"]))
                FLmax, FRmax = max(FLmax, FLf), max(FRmax, FRf)
            else:
                Ftot = f_imp.sum(0) / T
                F = float(-Ftot @ d)                   # the can pushes back on the hand, against d
            s += v * T
            w.t += T
            F_f += (F - F_f) * (1.0 - np.exp(-T / o["tau_filter"]))
            if w.diagnostics is None:
                en = eng.energies()
                ke = en["kinetic"] / max(en["internal"] + en["hourglass"], 1e-30)
                self.log["ke_int"].append(ke)
                if F_f > 0.1 * F_lim and ke > ke_max:
                    ke_max = ke
            else:
                w.diagnostics.record_energy()
            if F_f > Fmax:
                Fmax, s_at_max = F_f, s
            Fmax_raw, s_peak = max(Fmax_raw, F), max(s_peak, s)
            for k, val in (("t", self.t_shell_total + (w.t - t0)), ("F", F_f), ("F_raw", F), ("F_lim", F_lim), ("s", s), ("phase", ph_id)):
                self.log[k].append(val)
            if mode == "load":
                t_hold = t_hold + T if (abs(F_f - F_lim) < 0.02 * F_lim and s > 0.0) else 0.0
                if t_hold >= o["hold_ms"] * 1e-3:
                    mode, ph["outcome"] = "unload", "reached the force limit and held"
                elif grasp is not None and grasp["d0"] - s < 0.5 * MM:
                    mode, ph["outcome"] = "unload", "stopped by the finger travel limit"
                elif s > max_travel:
                    mode, ph["outcome"] = "unload", f"no hold: advanced {max_travel / MM:.0f} mm without reaching the force limit (collapse)"
                if mode == "unload":
                    ph["loaded"] = w.deform(eng.positions())
                    ph["loaded"]["travel_mm"] = s / MM
            elif mode == "unload":
                if F_f < 0.5:
                    unload_extra += abs(v) * T
                if unload_extra >= 1.0 * MM:
                    mode = "settle"
            else:
                t_settle += T
                if t_settle >= o["settle_ms"] * 1e-3:
                    break
            if w.t - t_snap >= o["snap_us"] * 1e-6:
                t_snap = w.t
                xs = eng.positions()
                x = w.world_positions(xs)
                depth = w.penetration(xs) if w.diagnostics is None else w.diagnostics.penetration()
                pen_max = max(pen_max, depth)
                self.robot_t_c = self.robot_t + (w.t - t0) * v_sim / o["v_real"]
                keep = self.robot_t
                self.robot_t = self.robot_t_c
                if grasp is not None:
                    self.opening = grasp["d0"] - s
                fr = self.emit(name.capitalize(), w.t, F_f, F_lim, s, True, x)
                self.robot_t = keep
                yield fr
            if not np.isfinite(F) or w.wall_s - wall0 > o.get("max_wall", 1800.0):
                self.failed = "non-finite force or wall time limit"
                ph.setdefault("outcome", "aborted")
                break
        dur = w.t - t0
        self.robot_t += dur * v_sim / o["v_real"]
        self.t_shell_total += dur
        x = eng.positions()                        # shell frame
        idx = [i for i, p in enumerate(self.log["phase"]) if p == ph_id]
        if w.diagnostics is not None:
            ratios = w.diagnostics.finish_energy_history()
            self.log["ke_int"].extend(ratios.tolist())
            ke_max = max((r for r, i in zip(ratios, idx, strict=True)
                          if self.log["F"][i] > 0.1 * self.log["F_lim"][i]), default=0.0)
        k = idx[int(np.argmin([abs(self.log["s"][i] - s_at_max) for i in idx]))]
        ph.update(Fmax_N=float(Fmax), Fmax_raw_chunk_N=float(Fmax_raw), F_limit_at_max_N=float(self.log["F_lim"][k]),
                  F_limit_final_N=float(F_lim), F_limit_no_gravity_N=float(cap["F_max_no_gravity"]), limit_joint=int(cap["joint"]),
                  travel_at_max_mm=float(s_at_max / MM), travel_peak_mm=float(s_peak / MM), shell_time_ms=float(dur * 1e3),
                  robot_time_s=float(dur * v_sim / o["v_real"]), wall_s=float(w.wall_s - wall0), steps=int(eng.steps - steps0),
                  kin_over_int_max=float(ke_max), hand_penetration_max_mm=float(pen_max / MM),
                  self_interpenetration=float(max_interpenetration(x, w.m)), final=w.deform(x))
        ph.setdefault("outcome", "aborted")
        if grasp is not None:
            self.opening = grasp["d0"] - s
            ph.update(F_left_max_N=float(FLmax), F_right_max_N=float(FRmax), finger_travel_loaded_mm=float(ph["loaded"]["travel_mm"]) if "loaded" in ph else None)
        if clamp:
            w.set_clamp(False)
        self.last_x = w.world_positions(x)

    # ---------------------------------------------------------------- scripts
    def run_iter(self):
        sc = self.scenario
        w = self.world
        d = self.d_push
        up = np.array([0.0, 0.0, 1.0])
        far = 0.15
        back = -d if sc in ("dent", "dent_poke") else up
        grasp_sc = sc == "dent"
        p0 = self.p_touch
        self.last_x = w.world_positions()
        if grasp_sc:
            self.opening = self.o["open_start"]
        self.arm.pose_to(self.R_main, p0 + back * far)
        yield self.emit("Start", None, 0.0, None, 0.0, False)
        self.phase = "Approach"
        yield from self.move([Key(0.0, p0 + back * far, self.R_main), Key(3.0, p0, self.R_main)], "Approach")
        if grasp_sc:
            self.phase = "Close"
            d0 = (cm.R_BODY + 0.5 * cm.T_THIN + self.o["gap"])      # pad face at a 1 mm gap from the can wall on both sides
            yield from self.ramp_opening(self.opening, d0, 1.0, "Close")
            self.phase = "Squeeze"
            grasp = dict(d0=d0, limit=self.o["grasp_limit"], dirs=np.array([*[finger_closing_dirs(self.arm.arm, self.arm.q, d0)[0]] * 2,
                                                                         *[finger_closing_dirs(self.arm.arm, self.arm.q, d0)[1]] * 2, np.zeros(3)]))
            yield from self.contact_phase("squeeze", d, self.R_main, p0, max_travel=self.o["max_squeeze_mm"], grasp=grasp)
            self.phase = "Release"
            yield from self.ramp_opening(self.opening, self.o["open_start"], 0.7, "Release")
        else:
            self.phase = "Poke" if sc == "dent_poke" else "Push"
            yield from self.contact_phase("poke" if sc == "dent_poke" else "push", d, self.R_main, p0, clamp=(sc == "dent_poke"),
                                          max_travel=(45.0 if sc == "side" else None))
        if sc == "dent_poke":
            self.phase = "Move over"
            pe = self.arm.contact()
            yield from self.move([Key(0.0, pe, self.R_main), Key(1.5, pe - d * 0.06, self.R_main)], "Move over")   # straight back first
            if grasp_sc:
                yield from self.ramp_opening(self.opening, 0.0, 1.0, "Move over")
            pe = self.arm.contact()
            A = Arm(self.arm.q)
            A.pose_to(self.R_main, pe - d * 0.14, steps=20)
            B = Arm(self.P["down_top"]["q"])
            B.pose_to(self.R_down, self.p_touch2 + up * far, steps=80)
            C = Arm(self.P["down_top"]["q"])
            C.pose_to(self.R_down, self.p_touch2 + up * 0.32, steps=80)
            cands = [([self.arm.q.copy(), A.q.copy(), B.q.copy()], [0.0, 2.0, 8.0]),
                     ([self.arm.q.copy(), A.q.copy(), C.q.copy(), B.q.copy()], [0.0, 2.0, 6.0, 9.0])]
            pts = self.world.last_nodes_subsample(self.last_x)
            best = None
            for qs, ts in cands:
                c = self.path_clearance(qs, ts, pts)
                if best is None or c > best[0]:
                    best = (c, qs, ts)
                if c > 10e-3:
                    best = (c, qs, ts)
                    break
            yield from self.move_joint(best[1], best[2], "Move over")
            self.arm.pose_to(self.R_down, self.p_touch2 + up * far, steps=2)
            yield from self.move([Key(0.0, self.p_touch2 + up * far, self.R_down), Key(2.0, self.p_touch2, self.R_down)], "Approach")
            self.phase = "Push"
            yield from self.contact_phase("push", -up, self.R_down, self.p_touch2)
            R_last = self.R_down
        else:
            R_last = self.R_main
        self.phase = "Retreat"
        p_now = self.arm.contact()
        out_dir = back if sc == "dent" else up      # dent: the open hand backs away from the can along the closing axis' normal (no top-down push)
        yield from self.move([Key(0.0, p_now, R_last), Key(3.0, p_now + out_dir * far, R_last)], "Retreat")
        self.phase = "Done"
        for _ in range(int(FPS)):
            self.robot_t += 1.0 / FPS
            yield self.emit("Done", None, 0.0, None, 0.0, False)
        self.done = True

    # ---------------------------------------------------------------- live window interface
    def step(self):
        if self.done:
            return
        try:
            next(self.gen)
            self.t += self.dt
        except StopIteration:
            self.done = True

    def success(self):
        return self.failed is None

    def build_frame(self):
        from src.rendering.scene_renderer import PandaFrame, SurfaceMesh

        fr = self.cur
        x = self.last_x if fr is None else fr["x"]
        surf = [SurfaceMesh(x.astype(np.float64), self.world.tri, rgb=(0.72, 0.74, 0.78), smooth=True)]
        return PandaFrame(q_arm=(self.arm.q if fr is None else fr["q"]), nodes_left=np.zeros((0, 3)), nodes_right=np.zeros((0, 3)),
                          umag_left=np.zeros(0), umag_right=np.zeros(0), object_center=np.zeros(3), object_R=np.eye(3),
                          object_size=np.ones(3), finger_opening=(self.opening if fr is None else fr["opening"]), surfaces=surf, draw_object=False)


# ----------------------------------------------------------------------------------------------- reports
def gpu_state() -> dict:
    """GPU utilisation and memory (nvidia-smi), to state how loaded the shared GPU was."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"], capture_output=True,
                           text=True, timeout=10).stdout.strip().split(",")
        return dict(util_percent=float(r[0]), memory_mib=float(r[1]))
    except Exception:  # noqa: BLE001
        return dict(util_percent=None, memory_mib=None)


SCN_TEXT = {"upright": "upright can, push down on the lid", "dent": "grip and squeeze both sides at mid height, release",
            "dent_poke": "poke a dent at mid height with one fingertip, then push down on the lid",
            "side": "can on its side, push down on the middle"}


def make_sim(scenario, o):
    """The kinematic scenario (:class:`Sim`) or, with ``o["arm"] == "dynamic"``, the dent on the dynamic arm (can_dynamic.py)."""
    if o.get("arm") == "dynamic":
        from can_dynamic import DynamicDentSim

        return DynamicDentSim(scenario, o)
    return Sim(scenario, o)


def mesh_label(o) -> str:
    """Mesh of the run for the texts: "1 x 1 mm" (uniform) or the graded mesh spec."""
    if o.get("mesh_grading") is None:
        return f"{o['h_circ']:g} x {o['h_ax']:g} mm"
    return f"graded {o['mesh_grading']}, 1 x 1 mm outside the coarse band"


def system_text(sim: Sim) -> str:
    w = sim.world
    o = sim.o
    if o.get("arm") == "dynamic":
        return (f"Empty 355 ml can (wall 0.103 mm, 3004-H19 body, 5182-H19 lid)  |  shell FEM, {w.m.n_elem:,} elements ({mesh_label(o)})  |  "
                f"Warp {'float32 GPU' if w.backend == 'warp' else w.backend}  |  dynamic Panda (torque control, Franka limits), gripper 70 N continuous")
    return (f"Empty 355 ml can (wall 0.103 mm, 3004-H19 body, 5182-H19 lid)  |  shell FEM, {w.m.n_elem:,} elements ({mesh_label(o)})  |  "
            f"Warp {'float32 GPU' if w.backend == 'warp' else w.backend}  |  "
            + ("push limited by arm joint torques, squeeze by the 140 N gripper limit" if sim.scenario == "dent" else "Panda push force limited by joint torques"))


def summarize(sim: Sim, wall_total: float, gpu0: dict, gpu1: dict) -> dict:
    w, o = sim.world, sim.o
    phs = [{k: v for k, v in p.items()} for p in sim.phases]
    wall_phys = float(sum(p.get("wall_s", 0.0) for p in sim.phases))
    shell_t = float(sum(p.get("shell_time_ms", 0.0) for p in sim.phases) * 1e-3)
    robot_t = float(sum(p.get("robot_time_s", 0.0) for p in sim.phases))
    steps = int(sum(p.get("steps", 0) for p in sim.phases))
    last = sim.phases[-1] if sim.phases else {}
    collapsed = any(p.get("outcome", "").startswith("no hold") for p in sim.phases)
    out = dict(
        scenario=sim.scenario, description=SCN_TEXT[sim.scenario], system=system_text(sim),
        can="empty US 355 ml (202/211), wall 0.103 mm, neck 0.18 mm, dome 0.29 mm, lid 0.224 mm; body 3004-H19 (E 69 GPa, Voce 254+25(1-exp(-60 ep)) MPa), lid 5182-H19; imperfection 0.1 t random seed %d" % o["seed"],
        mesh_mm=[o["h_circ"], o["h_ax"]], elements=int(w.m.n_elem), nodes=int(w.m.n_nodes), backend=w.backend, dt_initial_s=float(w.m.dt),
        mass_added_fraction=float(w.m.mass_added_fraction), target_dt_s=o["target_dt"],
        hand_speed_shell_m_s=o["v_sim"], hand_speed_robot_m_s=o["v_real"], time_stretch_shell_to_robot=o["v_sim"] / o["v_real"],
        friction=dict(hand=o["mu_hand"], table=o["mu_table"], can_self=w.m.contact_friction), torque_limits_Nm=[87, 87, 87, 87, 12, 12, 12],
        gravity_of_arm_included=True, hand_clearance_min_mm_in_transfer=(None if not hasattr(sim, 'clearance_min') else sim.clearance_min / MM),
        phases=phs, collapsed=collapsed, failed=sim.failed,
        max_force_N=float(max([p.get("Fmax_N", 0.0) for p in sim.phases] or [0.0])),
        final_deformation=last.get("final"), initial=sim.deform0,
        shell_time_s=shell_t, robot_contact_time_s=robot_t, steps=steps, wall_physics_s=wall_phys, wall_total_s=float(wall_total),
        steps_per_s=float(steps / max(wall_phys, 1e-9)), rtf_shell_time=float(shell_t / max(wall_phys, 1e-9)),
        rtf_robot_time=float(robot_t / max(wall_phys, 1e-9)),
        gpu_before=gpu0, gpu_after=gpu1, controller={k: o[k] for k in CONTROLLER_TIMES}, position_f64=bool(o.get("position_f64", False)), contact_vreg=float(w.m.contact_vreg),
        **({} if o.get("mesh_grading") is None else dict(mesh_grading=o["mesh_grading"])),
        **({} if int(o.get("nip", 5)) == 5 else dict(nip=int(o["nip"]))),
        note_lid="the central 20 mm of the lid and dome are not modelled (free edge, README)")
    return out


def plot_force(sim: Sim, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": False, "legend.frameon": False})
    L = {k: np.array(v) for k, v in sim.log.items()}
    n_ph = len(sim.phases)
    fig, ax = plt.subplots(2, n_ph, figsize=(5.2 * n_ph + 1.0, 7.4), squeeze=False)
    for j in range(n_ph):
        sel = L["phase"] == j
        t = (L["t"][sel] - L["t"][sel][0]) * 1e3
        a = ax[0, j]
        a.plot(t, L["F"][sel], color=BLUE, lw=2.0, label="Measured contact force (this work)")
        a.plot(t, L["F_lim"][sel], color=BLACK, lw=1.6, ls="--", label="Robot force limit (arm torques, gripper 140 N)")
        a.set_xlabel("Shell simulation time (ms)")
        grasp = sim.phases[j].get("kind") == "grasp"
        a.set_ylabel("Grasp force per finger (N)" if grasp else "Push force along the hand direction (N)")
        a.set_title(f"{sim.phases[j]['name'].capitalize()}", loc="left")
        a.set_ylim(0, 1.2 * max(L["F_lim"][sel].max(), L["F"][sel].max()))
        if j == 0:
            a.legend(loc="lower right", fontsize=9)
        b = ax[1, j]
        b.plot(L["s"][sel] * 1e3, L["F"][sel], color=BLUE, lw=2.0)
        b.plot(L["s"][sel] * 1e3, L["F_lim"][sel], color=BLACK, lw=1.6, ls="--")
        b.set_xlabel("Travel of each finger (mm)" if grasp else "Hand displacement along the push direction (mm)")
        b.set_ylabel("Grasp force per finger (N)" if grasp else "Push force (N)")
        b.set_ylim(0, 1.2 * max(L["F_lim"][sel].max(), L["F"][sel].max()))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- rendering
def font(size):
    from PIL import ImageFont
    import matplotlib

    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"), size)


def arm_points(sim: Sim, q):
    """Points along the arm links 2 to 7 (and the hand origin) for the occlusion test of the camera."""
    F = sim.arm.arm.kin.body_frames(q, 0.0)
    pts = [F[n][:3, 3] for n in ("link2", "link3", "link4", "link5", "link6", "link7", "hand")]
    out = []
    for a, b in zip(pts[:-1], pts[1:]):
        out += [a + (b - a) * u for u in np.linspace(0, 1, 6)[:-1]]
    out.append(pts[-1])
    return np.array(out)


def best_azimuth(sim: Sim, frames, dist, look_fn, avoid_dir=None, near=0.12, step=10):
    """Camera azimuth [deg] with the fewest arm link points between the camera and the can (over the contact frames), and the
    view direction as perpendicular as possible to ``avoid_dir`` (the push direction or the can axis)."""
    cf = [f for f in frames if f["shell_t"] is not None]
    cf = cf[:: max(1, len(cf) // 8)] if cf else frames[::50]
    best = (1e18, 0.0)
    for az in range(0, 360, step):
        fwd = np.array([np.cos(np.radians(az)), np.sin(np.radians(az)), 0.0])
        score = 0.0
        for f in cf:
            la = look_fn(f)
            P = arm_points(sim, f["q"])
            rel = P - la
            depth = -(rel @ fwd)                              # distance towards the camera from the look-at point
            lat = np.linalg.norm((rel - np.outer(rel @ fwd, fwd))[:, :], axis=1)
            score += float(np.sum((depth > 0.0) & (depth < dist) & (lat < near)))
        if avoid_dir is not None:
            score += 8.0 * abs(float(fwd @ avoid_dir)) * len(cf)
        if score < best[0]:
            best = (score, float(az))
    return best[1]


class Scene:
    def __init__(self, sim: Sim, frames=None):
        from src.rendering.scene_renderer import FreeCamera, PandaSceneLayout, PandaSceneRenderer

        self.sim = sim
        w = sim.world
        lay = PandaSceneLayout(table_center=(0.40, 0.10, -0.02), table_size=(1.2, 1.0, 0.04), pedestal_height=0.0, floor_z=-0.75,
                               table_color=(0.30, 0.31, 0.34), pedestal_color=(0.12, 0.12, 0.14))
        self.rend = PandaSceneRenderer(None, lay, panda_fingers=True, backend="gl")
        from src.rendering.scene_renderer import PandaFrame, SurfaceMesh
        self.PandaFrame, self.SurfaceMesh = PandaFrame, SurfaceMesh
        rng = np.random.default_rng(3)
        streak = sum(rng.normal() * np.sin(k * w.phi + rng.uniform(0, 6.28)) / np.sqrt(k) for k in range(20, 400, 7))
        streak = streak / np.abs(streak).max()
        self.colors = np.clip(np.array([0.68, 0.70, 0.74])[None, :] * (1.0 + 0.05 * streak[:, None]), 0, 1)
        self.rend.light.update(key_dir=(0.55, 0.6, -0.55), key=0.7, key_spec=0.5, ambient=0.30, fill=0.22)
        g = sim.geom
        ctr = np.array([g["cx"], g["cy"], 0.06])
        avoid = sim.avoid_dir
        self.FreeCamera = FreeCamera
        look = ctr + np.array([0.0, 0.0, 0.04])
        az = best_azimuth(sim, frames, 0.70, lambda f: look, avoid_dir=avoid, near=0.10) if frames else 0.0
        # close-up: the camera looks at the contact point from a similar side, chosen against the links near the hand
        self.cam = FreeCamera(lookat=look, distance=0.70, azimuth=az, elevation=-14.0, fovy=34.0)
        self.az = az
        self.az_inset = best_azimuth(sim, frames, 0.25, lambda f: fr_pt(sim, f), avoid_dir=avoid, near=0.06, step=10) if frames else az

    def render(self, fr, size=(W, H), cam=None):
        from PIL import Image

        sim = self.sim
        fr_ = self.PandaFrame(q_arm=fr["q"], nodes_left=np.zeros((0, 3)), nodes_right=np.zeros((0, 3)), umag_left=np.zeros(0),
                              umag_right=np.zeros(0), object_center=np.zeros(3), object_R=np.eye(3), object_size=np.ones(3),
                              finger_opening=fr["opening"], draw_object=False,
                              surfaces=[self.SurfaceMesh(fr["x"].astype(np.float64), sim.world.tri, rgb=(0.68, 0.70, 0.74), smooth=True)])
        self.rend.set_frame(fr_)
        cache = self.rend._surface_cache
        cache[0].set_colors(self.colors)
        cache[0].material.specular, cache[0].material.shininess = 0.55, 40.0
        main = self.rend.render(size[0], size[1], cam or self.cam, shadows=True)
        return main


def fr_pt(sim: Sim, fr):
    from src.robot.panda_push import contact_point

    return contact_point(sim.arm.arm, fr["q"])


def compose(main, fr, play_info, title, ft):
    from PIL import Image, ImageDraw

    img = Image.fromarray(main)
    dr = ImageDraw.Draw(img, "RGBA")
    dr.rectangle([0, 0, W, 60], fill=(255, 255, 255, 235))
    dr.text((20, 8), title[0], fill=(0, 0, 0), font=ft["title"])
    dr.text((20, 33), title[1], fill=(60, 60, 60), font=ft["sub"])
    dr.rectangle([0, H - 112, W, H], fill=(255, 255, 255, 238))
    st = fr["shell_t"]
    lim = "" if fr["F_lim"] is None else f"     Force {fr['F']:6.1f} N  (robot limit {fr['F_lim']:6.1f} N)"
    shell = "" if st is None else f"     Shell time {st * 1e3:7.2f} ms"
    dr.text((20, H - 104), f"{fr['phase']}     Robot time {fr['robot_t']:6.2f} s{shell}{lim}", fill=(0, 0, 0), font=ft["big"])
    dr.text((20, H - 50), play_info, fill=(40, 40, 40), font=ft["small"])
    return np.asarray(img)



class CanStyle:
    """Drawing of the can from the first contact on: faces coloured by face strain (mean edge strain of the quad, white 0, #FF0000 at
    the 99th percentile of all faces of all contact frames), mesh lines in one dark colour (thinned), colour bar. Same cameras and layout
    as before (main view, full frame, no inset and no plot)."""

    def __init__(self, sim, frames, scene, contact_idx, max_values=60_000_000):
        w = sim.world
        self.sim, self.scene, self.world = sim, scene, w
        self.quads = w.m.quads
        self.edges = cu.edges_of(self.quads)
        self.rest = np.asarray(frames[0]["x"], np.float64)
        self.first = contact_idx[0]
        step = max(1, int(np.ceil(len(contact_idx) * len(self.quads) / max_values)))
        t0 = time.perf_counter()
        vals = [cu.face_strain(self.rest, np.asarray(frames[i]["x"], np.float64), self.quads).astype(np.float32) for i in contact_idx[::step]]
        self.red = cu.red_end(vals)
        self.max = float(max(v.max() for v in vals))
        self.sampled_every = step
        print(f"  face strain pre-pass: red end (99th percentile) {self.red:.4f}, largest {self.max:.4f}, every {step}th contact frame "
              f"({time.perf_counter() - t0:.0f} s)", flush=True)
        self.keep_main = cu.grid_keep(self.edges, w.n_circ, K_MAIN, K_MAIN)
        self.keep_all = np.ones(len(self.edges), bool)
        axis = np.array([0.0, 0.0, 1.0]) if sim.scenario != "side" else np.asarray(sim.geom["axis"], float)
        d = self.rest - self.rest.mean(axis=0)
        rad = d - np.outer(d @ axis, axis)
        n = cu.vertex_normals(self.rest, w.tri)
        self.sign = 1.0 if float(np.mean(np.einsum("ij,ij->i", n, rad)[w.is_wall])) > 0 else -1.0
        self.tri = w.tri

    def render(self, fr, cam, size=(W, H), thin=None, lines=True, alpha=1.0):
        """Image of the frame from ``cam``: face heatmap always; the dark mesh lines (every ``thin``-masked edge) only if ``lines``, blended with
        opacity ``alpha`` (the lines fade in and out in the close-up)."""
        scene, rend = self.scene, self.scene.rend
        x = fr["x"].astype(np.float64)
        fs = cu.face_strain(self.rest, x, self.quads)
        rgb = cu.quad_colors(fs, self.red)
        nrm = self.sign * cu.vertex_normals(x, self.tri)
        keep, width, sh = (self.keep_main if thin is None else thin), 1.0, True
        if True:
            def draw(mode, shadows_):
                if mode == "none":
                    surf = []
                elif mode == "paint":
                    surf = [scene.SurfaceMesh(*cu.face_mesh(x, self.tri, np.tile([1.0, 0.0, 1.0], (len(self.tri), 1)))[:2], rgb=(1, 0, 1), smooth=True)]
                else:
                    surf = [scene.SurfaceMesh(*cu.face_mesh(x, self.tri, rgb)[:2], rgb=(0.68, 0.70, 0.74), smooth=True)]
                f_ = scene.PandaFrame(q_arm=fr["q"], nodes_left=np.zeros((0, 3)), nodes_right=np.zeros((0, 3)), umag_left=np.zeros(0),
                                      umag_right=np.zeros(0), object_center=np.zeros(3), object_R=np.eye(3), object_size=np.ones(3),
                                      finger_opening=fr["opening"], draw_object=False, surfaces=surf)
                rend.set_frame(f_)
                if mode != "none":
                    c = rend._surface_cache[0]
                    c.set_colors(cu.face_mesh(x, self.tri, np.tile([1.0, 0.0, 1.0], (len(self.tri), 1)) if mode == "paint" else rgb)[2])
                    c.material.specular, c.material.shininess = 0.25, 30.0
                return rend.render(size[0], size[1], cam, shadows=shadows_)

            img = draw("faces", sh)
            if not lines or alpha <= 0:
                return img
            mask = cu.can_mask(draw("paint", False), draw("none", False))
            out = cu.draw_lines(img, cam, x, self.edges[keep], nrm, mask, width=width, tri=self.tri, eps=1.5e-3)
            return out if alpha >= 1.0 else np.round((1 - alpha) * img.astype(np.float32) + alpha * out.astype(np.float32)).astype(np.uint8)

    def legend(self, img, ft):
        return cu.colorbar(img, self.red, 40, 120, 200, ft["sub"], ft["sub"],
                           notes=(f"lines: every {K_MAIN}rd mesh line", f"largest face strain {100 * self.max:.3g} %"))


# ----------------------------------------------------------------------------------------------- main
def run_scenario(scn, a, o):
    """Three steps (CLAUDE.md "Video pipeline"): simulate and save the states, render the clips from the states, assemble ``video.mp4``.
    ``--render-only``: steps 2 and 3 from the saved states; ``--assemble-only``: step 3 only."""
    import can_clips as clips

    out_dir = Path(a.out) if a.out and not a.all else HERE / "results" / scn
    out_dir.mkdir(parents=True, exist_ok=True)
    S = None
    if not (a.render_only or a.assemble_only):
        machine0 = ms.snapshot()      # machine state before and after the physics (machine_state.json, the panel's machine line)
        gpu0 = gpu_state()
        t0 = time.perf_counter()
        sim = make_sim(scn, o)
        print(f"[can_crush] {scn}: {sim.world.m.n_elem} elements, backend {sim.world.backend}, dt {sim.world.m.dt:.2e} s, GPU {gpu0}", flush=True)
        frames = []
        for fr in sim.gen:
            frames.append(fr)
            if len(frames) % 100 == 0 and fr["shell_t"] is not None:
                print(f"  {fr['label']}: shell {fr['shell_t'] * 1e3:.2f} ms  s {fr['s'] * 1e3:.2f} mm  F {fr['F']:.1f} N  limit {fr['F_lim']:.1f} N", flush=True)
        gpu1 = gpu_state()
        wall_total = time.perf_counter() - t0
        ms.save(out_dir, machine0, ms.snapshot())
        S = summarize(sim, wall_total, gpu0, gpu1)
        plot_force(sim, out_dir / "force.png")
        if hasattr(sim, "dynamic_summary"):     # --arm dynamic (can_dynamic.py): the arm's record, limits and interface
            import can_dynamic as cd

            S["arm"] = "dynamic"
            S["dynamic_arm"] = sim.dynamic_summary()
            np.savez_compressed(out_dir / "dyn_log.npz", **sim.dyn_arrays())
            kin = HERE / "results" / "dent_kin1115l" / "log.npz"    # the kinematic run of the same scenario (comparison curve)
            cd.plot_dynamic(sim, out_dir / "dynamic.png", dict(np.load(kin)) if kin.exists() else None)
        if not getattr(a, "no_states", False):
            sel = clips.select_frames(sim, frames)
            idx = clips.save_states_of_run(out_dir, sim, frames, sel)
            S["states"] = dict(mb=idx["mb"], frames=idx["n_frames"], main_frames=len(sel["main"]), window_frames=len(sel["window"]),
                               distinct_deformed_states=int(len(set(id(frames[i]["x"]) for i in set(sel["main"]) | set(sel["window"])))))
            print(f"  states: {idx['mb']} MB, {idx['n_frames']} frames", flush=True)
        np.savez(out_dir / "log.npz", **{k: np.array(v) for k, v in sim.log.items()})
        (out_dir / "summary.json").write_text(json.dumps(S, indent=1, default=float))
        del frames
    if a.video or a.render_only or a.assemble_only:
        t1 = time.perf_counter()
        R = {}
        if not a.assemble_only:
            R = clips.render_clips(out_dir, real_time=a.real_time, slowmo=a.slowmo, machine_state=a.machine_state)
        A = clips.assemble_scenario(out_dir)
        R["assembled"] = A
        R["total_render_and_assemble_s"] = time.perf_counter() - t1
        sp = out_dir / "summary.json"
        S0 = json.loads(sp.read_text()) if sp.exists() else {}
        S0["render"] = {**S0.get("render", {}), **R} if a.assemble_only else R
        sp.write_text(json.dumps(S0, indent=1, default=float))
        print(f"[can_crush] {scn}: video {A['seconds']:.1f} s ({A['frames']} frames) from clips in {out_dir / 'clips'}", flush=True)
    if S is not None:
        ph = S["phases"]
        print(f"[can_crush] {scn}: " + "; ".join(f"{p['name']}: max force {p['Fmax_N']:.1f} N (limit {p['F_limit_at_max_N']:.1f} N), {p['outcome']}" for p in ph)
              + f"; physics {S['wall_physics_s']:.0f} s, shell/wall {S['rtf_shell_time']:.2e}, robot/wall {S['rtf_robot_time']:.2e} -> {out_dir}", flush=True)
    return S


def make_live_renderer(backend=None):
    from src.rendering.scene_renderer import PandaSceneLayout, PandaSceneRenderer

    lay = PandaSceneLayout(table_center=(0.40, 0.10, -0.02), table_size=(1.2, 1.0, 0.04), pedestal_height=0.0, floor_z=-0.75,
                           table_color=(0.30, 0.31, 0.34), pedestal_color=(0.12, 0.12, 0.14))
    return PandaSceneRenderer(None, lay, panda_fingers=True, backend=backend)


def live_rows(sim: Sim, frame):
    from src.rendering.status_panel import DIM_RGB, Cell, Row

    f = sim.cur or {}
    F, lim = f.get("F", 0.0), f.get("F_lim")
    w = sim.world
    return [Row("Scenario", [Cell(sim.scenario)], note=SCN_TEXT[sim.scenario]),
            Row("Phase", [Cell(sim.phase)]),
            Row("Robot time", [Cell(f"{f.get('robot_t', 0.0):.2f} s")]),
            Row("Shell time", [Cell("" if f.get("shell_t") is None else f"{f['shell_t'] * 1e3:.2f} ms")],
                note=f"contact at {sim.o['v_sim']:g} m/s, robot {sim.o['v_real'] * 1e3:g} mm/s"),
            Row("Force", [Cell(f"{F:.1f} N"), Cell("" if lim is None else f"limit {lim:.1f}", DIM_RGB, font="small")], note="measured / robot limit"),
            Row("Model", [Cell("Shell FEM, plasticity")], note=f"{w.m.n_elem:,} elements, {sim.o['h_circ']:g} x {sim.o['h_ax']:g} mm", rule=True),
            Row("Backend", [Cell(w.backend)], note="runs slower than real time")]


def main(argv=None):
    from _material_common import base_parser

    p = base_parser("can_crush", __doc__)
    p.add_argument("--scenario", choices=ALL_SCENARIOS, default="upright")
    p.add_argument("--all", action="store_true", help="run the three scenarios")
    p.add_argument("--h-circ", type=float, default=DEFAULTS["h_circ"], help="circumferential element size [mm]")
    p.add_argument("--h-ax", type=float, default=DEFAULTS["h_ax"], help="axial element size [mm]")
    p.add_argument("--rom", default=None, help="reduced model file (results/rom_data/rom_<group>_<modes>.npz): run the scenario on the POD reduced engine")
    p.add_argument("--rom-dt", type=float, default=5.0e-6, help="time step of the reduced engine [s]")
    p.add_argument("--target-dt", type=float, default=None, help="selective mass scaling target element step [s] (default 1.5e-7 s at 1 mm; scale it with the element size)")
    p.add_argument("--v-sim", type=float, default=DEFAULTS["v_sim"], help="hand speed of the contact phases on the shell [m/s]")
    p.add_argument("--v-real", type=float, default=DEFAULTS["v_real"], help="hand speed of the real robot in contact [m/s]")
    p.add_argument("--max-travel", type=float, default=DEFAULTS["max_travel_mm"], help="stop loading after this hand travel [mm]")
    p.add_argument("--max-wall", type=float, default=1800.0, help="wall time limit of one contact phase [s]")
    p.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    p.add_argument("--controller-ref-v", type=float, default=None,
                   help="scale the controller times given in shell time (control chunk, force filter, hold, settle, snapshot interval) by "
                        "this speed / --v-sim, so that the controller is the same in robot time as the default run at this shell speed "
                        "(e.g. 0.5 with --v-sim 0.02: the same robot controller as the default run, no time scaling)")
    p.add_argument("--contact-vreg", type=float, default=None,
                   help="regularisation speed of the self contact friction tanh(v / vreg) [m/s] (model default 0.01; a speed: scale it "
                        "with --v-sim for the time scaling symmetry, 0.01 x v_sim / 0.5)")
    p.add_argument("--no-states", action="store_true", help="do not save the frame states (study runs without a video)")
    p.add_argument("--x64", action="store_true", help="Warp: node positions in float64 (slow hand speeds, README 2026-11-12)")
    p.add_argument("--fast-dent", action="store_true", help="reduce energy and gripper penetration diagnostics on the GPU for the kinematic dent")
    p.add_argument("--mesh-grading", default=None, help="graded mesh (README 2026-11-21): a preset of can_model.GRADING_PRESETS (upright_1x2, "
                   "upright_2x2, upright_2x2_taper, upright_2x2_foot_taper) or bands j0:j1:ax:cf[,...] on the 1 x 1 mm lattice; default: the uniform mesh")
    p.add_argument("--nip", type=int, default=DEFAULTS["nip"], help="through-thickness Gauss points of the shell (default 5; 3 is the "
                   "study option of README 2026-11-21, not a production setting)")
    p.add_argument("--render-only", action="store_true", help="steps 2 and 3 from the saved states (results/<scenario>/states): clips and assembled video.mp4")
    p.add_argument("--real-time", action=argparse.BooleanOptionalAction, default=True,
                   help="render the video in real robot time (1 s of robot time = 1 s of video, no slow motion; the default since 2026-11-14); "
                        "--no-real-time: the old main clip with the contact phases thinned to 10 s of video each (slow motion)")
    p.add_argument("--slowmo", action="store_true", help="also draw the slow-motion close-up clip (clips/contact_slowmo_*) for video_slowmo_clean.mp4 and video_slowmo_detailed.mp4")
    p.add_argument("--assemble-only", action="store_true", help="step 3 only: cut results/<scenario>/clips into video.mp4")
    p.add_argument("--machine-state", default=None, help="machine state record of the run for the status panel (default: <out>/machine_state.json, "
                                                         "written by the simulation step; src/utils/machine_state.py)")
    p.add_argument("--search-poses", action="store_true", help="redo the random search of the arm poses (panda_poses.json)")
    p.add_argument("--dyn", action="append", default=None, metavar="KEY=VALUE",
                   help="with --arm dynamic: override a setting of can_dynamic.DYN_DEFAULTS (e.g. force_ramp_s=1.5); repeatable")
    a = p.parse_args(argv)
    if a.arm == "dynamic" and (a.all or a.scenario != "dent" or a.rom):   # 2026-11-15 l: only dent is ported (can_dynamic.py)
        p.error("--arm dynamic is ported for --scenario dent only (full shell model, Warp)")
    if a.fast_dent and (a.all or a.scenario != "dent" or a.arm == "dynamic" or a.rom or a.x64 or a.backend == "cpu"):
        p.error("--fast-dent uses the float32 Warp kinematic dent scenario")
    o = dict(DEFAULTS)
    o["fast_dent"] = a.fast_dent
    o["arm"] = a.arm
    o["dyn"] = {}
    if a.dyn:
        from can_dynamic import DYN_DEFAULTS

        for kv in a.dyn:
            k, v = kv.split("=", 1)
            if k not in DYN_DEFAULTS:
                p.error(f"--dyn: unknown setting {k}")
            t0 = type(DYN_DEFAULTS[k])
            o["dyn"][k] = (v.lower() in ("1", "true", "yes")) if t0 is bool else t0(v)
    if a.target_dt is not None:
        o["target_dt"] = a.target_dt
    o.update(h_circ=a.h_circ, h_ax=a.h_ax, v_sim=a.v_sim, v_real=a.v_real, max_travel_mm=a.max_travel, max_wall=a.max_wall, seed=a.seed)
    o["position_f64"] = bool(a.x64)
    o["mesh_grading"] = a.mesh_grading
    o["nip"] = int(a.nip)
    o["contact_vreg"] = a.contact_vreg
    if a.controller_ref_v is not None:
        k = a.controller_ref_v / a.v_sim
        for key in CONTROLLER_TIMES:
            o[key] = o[key] * k
        o["chunk"] = int(round(o["chunk"]))
        if abs(o["chunk"] - DEFAULTS["chunk"] * k) > 1e-9 * max(1.0, o["chunk"]):
            print(f"[can_crush] note: control chunk rounded to {o['chunk']} steps ({DEFAULTS['chunk'] * k:g} exact)", flush=True)
    if a.backend in (None, "auto"):
        from src.shell.simulation import select_backend

        be = select_backend("auto")
    else:
        be = {"warp": "warp", "cpu": "cpp"}.get(a.backend)
    if a.rom:
        be = "rom"
        o["rom_file"], o["rom_dt"] = a.rom, a.rom_dt
    if be is None:
        raise SystemExit("the shell engine has Warp and C++ backends only (no Taichi)")
    o["backend"] = be
    if a.search_poses:
        load_poses(PandaArm(), force_search=True)
    if a.interactive:
        import _material_common as mc

        mc.make_renderer = make_live_renderer
        from _material_common import beside_panel, run_live
        from src.rendering.scene_renderer import FreeCamera

        sim = make_sim(a.scenario, o)
        g = sim.geom
        cam = FreeCamera(lookat=np.array([g["cx"], g["cy"], 0.10]), distance=0.9, azimuth=float(np.degrees(np.arctan2(g["cy"], g["cx"])) + 90.0),
                         elevation=-14.0, fovy=34.0)
        return run_live(sim, a, camera=beside_panel(cam), rows=live_rows)
    scns = SCENARIOS if a.all else (a.scenario,)
    return [run_scenario(s, a, o) for s in scns]


if __name__ == "__main__":
    main()
