"""Thread scene: the dynamic Panda picks up a sewing thread by its end, lifts it off the table, carries it and lays it down.

The thread (Madeira Monofil nylon sewing thread, :mod:`src.rod.materials`) lies straight on the table with its last
``overhang`` beyond the rounded table edge (a free end that a parallel gripper can reach: pinching a 0.14 mm thread
lying flat would need the pads to touch the table). The Panda (dynamic, :mod:`src.rod.arm_scene`) comes down with
open jaws on both sides of the overhanging end, closes the Franka Hand in its grasp mode (50 mm/s, 30 N per finger),
holds, lifts the end 0.40 m (the thread peels off the table and slides over the edge until it hangs free), carries it
across the table and lowers it while moving backwards, so the thread is laid down along a line, opens the jaws and
retreats. Before the scene the thread settles on the table for ``preroll`` seconds (not part of the scene time).

Physics per 1 ms (the torque period): the arm step and the thread step coupled through the pad contact with the
interface iteration of :class:`~src.rod.arm_scene.PadCoupler`; the thread is the discrete elastic rod of
:mod:`src.rod.system` (native engine by default) with air drag, contact with the table (rounded box, edge radius 3 mm),
with the two pads, and with itself.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..grasp.panda_pads import PandaPads
from ..robot.control import HAND_SPEED
from ..robot.coupling import DynamicPanda
from .arm_scene import CartesianPlan, Keyframe, PadCoupler, pad_box, pad_poses, plan_reference
from .forces import ContactParams, RigidBox
from .materials import AIR, GRIP_FORCE, PAD_MU, THREAD_MU_SELF, THREAD_MU_TABLE, thread_params
from .native import make_rod_system
from .system import NewtonSettings


@dataclass
class ThreadSettings:
    length: float = 0.30           # [m] thread
    edges: int = 100               # 3 mm edges
    x_edge: float = 0.55           # [m] table edge (table top z = 0)
    overhang: float = 0.04         # [m] thread beyond the edge
    pinch_from_edge: float = 0.025 # [m] pad centre beyond the edge
    edge_radius: float = 3e-3      # [m] rounded table edge (ASSUMPTION)
    y: float = 0.0                 # [m] the thread's line on the table
    lay_y: float = 0.30            # [m] line the thread is laid along
    k_table: float = 1e6           # [N/m^2] line penalty, thread on the table (own weight: 0.2 nm)
    k_pad: float = 5e7             # [N/m^2] line penalty, thread in the pads (30 N over 17.5 mm: about 34 um)
    k_self: float = 20.0           # [N/m] thread self-contact penalty per edge pair
    delta_s: float = 5e-7          # [m] smoothing width of the penalty (K1 = 15 / delta_s)
    nu: float = 1e-2               # [m/s] slip-velocity tolerance of the friction law (table, self-contact)
    nu_pad: float = 0.05           # [m/s] the same for the pads: their friction capacity (2 mu F = 30 N) is 1e5 times the
                                   # thread's weight, so the creep of the pinched thread, about (2 nu / 15) F_t / (mu F_n),
                                   # stays below 1e-7 m/s; the larger value keeps Newton in the smooth range of tanh
    grip_force: float = GRIP_FORCE
    max_iter: int = 100            # Newton iterations per (sub)step before the step is cut (the touch-down of the
                                   # hanging end, a buckling column on a frictional table, takes up to about 90)
    dt: float = 1e-3               # [s] torque period = coupled step
    preroll: float = 1.0           # [s] settling of the thread on the table before the scene
    t_end: float = 15.5
    fps_states: float = 60.0
    air: bool = True
    native: bool | None = None
    substeps: int = 1              # thread steps per 1 ms arm step (a power of two)
    scheme: str = "euler"          # time integrator of the rod
    threads: int = 0               # OpenMP threads of the rod engine (0: default_threads())


PHASES = ("approach", "descend", "close", "hold", "lift", "carry", "lay", "release", "retreat", "rest")


class ThreadScene:
    def __init__(self, s: ThreadSettings | None = None) -> None:
        self.s = s = s or ThreadSettings()
        par = thread_params()
        self.par = par
        r = par.radius
        x0 = s.x_edge + s.overhang - s.length
        n = s.edges
        nodes = np.stack([np.linspace(x0, x0 + s.length, n + 1), np.full(n + 1, s.y), np.full(n + 1, r)], 1)
        cp = ContactParams(n_quad=4, delta_s=s.delta_s, nu=s.nu, k_rod=s.k_self, mu_rod=THREAD_MU_SELF, self_skip=1)
        self.rods = make_rod_system([(nodes, par, [0.0, 1.0, 0.0], None)], air=AIR if s.air else None, contact=cp,
                                    newton=NewtonSettings(max_iter=s.max_iter, min_cut=int(round(np.log2(s.substeps)))), native=s.native, threads=s.threads)
        table = RigidBox(c=[s.x_edge - 0.6, 0.0, -0.025], R=np.eye(3), half=[0.6, 0.6, 0.025], rounding=s.edge_radius,
                         k_line=s.k_table, mu=THREAD_MU_TABLE, name="table")
        self.rods.add_body(table)
        self.pads = PandaPads()
        self.pad_ids = [self.rods.add_body(pad_box(self.pads, s.k_pad, PAD_MU, nm, nu=s.nu_pad)) for nm in ("left_pad", "right_pad")]
        self.t = 0.0
        self.log = {k: [] for k in ("t", "phase", "F_left", "F_right", "grip_N", "iters", "coupling_iters", "pen_max", "pen_rr",
                                    "lifted_len", "hand_z", "s")}

    # ------------------------------------------------------------ setup
    def settle(self) -> None:
        """The thread alone on the table (pads far away) for ``preroll`` s."""
        for b in self.pad_ids:
            self.rods.bodies[b].active = False
        for _ in range(int(round(self.s.preroll / self.s.dt))):
            self.rods.step(self.s.dt)
        for b in self.pad_ids:
            self.rods.bodies[b].active = True
        self.rods.t = 0.0
        if hasattr(self.rods, "eng"):
            self.rods.eng.t = 0.0

    def thread_z_at(self, x: float) -> float:
        X = self.rods.x_of(0)
        return float(np.interp(x, X[:, 0], X[:, 2]))

    def plan(self) -> None:
        s = self.s
        xp = s.x_edge + s.pinch_from_edge
        zp = self.thread_z_at(xp)
        self.zp = zp
        P = lambda x, y, z: np.array([x, y, z], float)  # noqa: E731
        self.events = {"close": 4.0, "release": 13.0}
        keys = [Keyframe(0.0, P(xp, s.y, 0.25)), Keyframe(1.0, P(xp, s.y, 0.25)), Keyframe(2.6, P(xp, s.y, zp + 0.03)),
                Keyframe(4.0, P(xp, s.y, zp)), Keyframe(5.5, P(xp, s.y, zp)),
                Keyframe(8.0, P(xp, s.y, 0.40)),
                Keyframe(10.0, P(0.50, s.lay_y, 0.36)),
                Keyframe(13.0, P(0.28, s.lay_y, 0.015)),
                Keyframe(13.6, P(0.28, s.lay_y, 0.015)),
                Keyframe(15.0, P(0.28, s.lay_y, 0.15))]
        self.phase_times = [(0.0, "approach"), (1.0, "descend"), (4.0, "close"), (4.5, "hold"), (5.5, "lift"), (8.0, "carry"),
                            (10.0, "lay"), (13.0, "release"), (13.6, "retreat"), (15.0, "rest")]
        self.cplan = CartesianPlan(keys)
        t0 = time.perf_counter()
        self.traj, self.ts_ref, self.Q_ref, self.ik_err = plan_reference(self.cplan, s.t_end)
        self.plan_wall = time.perf_counter() - t0
        self.s_open = self.pads.joint_for_gap(0.020)
        q0 = self.Q_ref[0]
        self.robot = DynamicPanda(q0, self.s_open, dt=s.dt, pad_center_local=self.pads.center_local)
        self.robot.ctrl.grip_mode = "position"
        self.robot.ctrl.F_grip = s.grip_force
        for b, (c, R) in zip(self.pad_ids, pad_poses(self.robot, self.pads)):
            self.rods.bodies[b].set_pose(c, R)
            self.rods.bodies[b].commit()
        self.coupler = PadCoupler(self.robot, self.rods, self.pads, self.pad_ids)

    def phase(self, t: float) -> str:
        name = self.phase_times[0][1]
        for t0, nm in self.phase_times:
            if t >= t0:
                name = nm
        return name

    # ------------------------------------------------------------ one torque period
    def step(self) -> dict:
        s, R = self.s, self.robot
        t = self.t
        q, qd, qdd = self.traj(t)
        c = R.ctrl
        if t >= self.events["release"]:
            if c.grip_mode != "position":
                c.grip_mode = "position"
                self._open_from = (t, R.s)
            t_o, s_from = self._open_from
            s_d = min(self.s_open, s_from + HAND_SPEED * (t - t_o))
            sd_d = HAND_SPEED if s_d < self.s_open else 0.0
        elif t >= self.events["close"]:
            if c.grip_mode != "grasp":
                c.grip_mode = "grasp"
                c.start_grasp()
                c.v_grip = -HAND_SPEED
            s_d, sd_d = R.s, 0.0
        else:
            s_d, sd_d = self.s_open, 0.0
        tau, M, h = R.control((q, qd, qdd, s_d, sd_d))
        info = self.coupler.step(tau, M, h, s.dt)
        self.t += s.dt
        return info

    def record_log(self, info) -> None:
        L = self.log
        F = self.coupler.F
        L["t"].append(self.t)
        L["phase"].append(self.phase(self.t))
        L["F_left"].append(F[0].tolist())
        L["F_right"].append(F[1].tolist())
        # grip: the pads' normal forces (along the jaw axis, hand y)
        Rh, _ = self.robot.body_pose("hand")
        L["grip_N"].append(float(0.5 * (abs(F[0] @ Rh[:, 1]) + abs(F[1] @ Rh[:, 1]))))
        L["iters"].append(int(info["iters"]))
        L["coupling_iters"].append(int(info.get("coupling_iters", 1)))
        L["pen_max"].append(float(info["stats"]["pen_max"]))
        L["pen_rr"].append(float(info["stats"]["pen_rr"]))
        X = self.rods.x_of(0)
        L["lifted_len"].append(float(np.sum(np.linalg.norm(np.diff(X, axis=0), axis=1)[(X[1:, 2] > 2 * self.par.radius + 1e-4)])))
        L["hand_z"].append(float(self.robot.body_pose("hand")[1][2]))
        L["s"].append(float(self.robot.s))

    def bending_strain(self) -> np.ndarray:
        """Largest fibre strain of bending at every node, r |kappa| (kappa = curvature binormal / Voronoi length)."""
        X = self.rods.x_of(0)
        e = np.diff(X, axis=0)
        t = e / np.linalg.norm(e, axis=1)[:, None]
        kb = 2 * np.cross(t[:-1], t[1:]) / (1 + np.einsum("ij,ij->i", t[:-1], t[1:]))[:, None]
        lv = 0.5 * (np.linalg.norm(e[:-1], axis=1) + np.linalg.norm(e[1:], axis=1))
        k = np.linalg.norm(kb, axis=1) / lv
        out = np.zeros(len(X))
        out[1:-1] = self.par.radius * k
        out[0], out[-1] = out[1], out[-2]
        return out
