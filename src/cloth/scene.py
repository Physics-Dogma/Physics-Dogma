"""Cloth scene: the dynamic Panda pinches a cotton handkerchief that hangs over a steel rail, pulls it off, carries it and lays it
down on the table, where it folds onto itself.

Bodies
* Cloth: :mod:`src.cloth` (shell model, implicit Euler, Newton, IPC barrier contact with CCD, friction; parameters and sources in
  :mod:`src.cloth.params`), square ``L`` x ``L`` with ``N`` x ``N`` nodes, warp along x.
* Table (steel top, box 1.0 x 0.8 x 0.04 m, top at z = 0) and a round steel rail (16 mm diameter, along y, 0.40 m long, top at
  0.216 m; contact with its axis segment offset by the radius) as rigid obstacles.
* Panda: :class:`~src.robot.coupling.DynamicPanda` (Featherstone dynamics, computed-torque joint control at 1 kHz with the
  Franka torque, rate and speed limits, force-limited Franka Hand). The two finger pads are rigid rectangles (the inner faces of the
  black pads, :class:`~src.grasp.panda_pads.PandaPads`) that enter the cloth solver as moving obstacle meshes.

Two-way coupling (the linearly implicit staggered scheme of :mod:`src.grasp.dynamic_grasp`, at the cloth step ``h``): over one cloth
step the arm takes ``h / arm_dt`` torque periods with the force of the cloth on each finger linearised about the last cloth solution,
``F(c) = F* - S (c - c*)`` (``c`` the two pad centres, ``S`` the joint 6 x 6 condensed contact stiffness of both fingers, with the
cross terms, from the Schur complement of the cloth's last Newton system, :meth:`ClothNative.condensed_tangent`), i.e.
``Q_c = J^T F`` and ``K_c = J^T S J`` in the arm's semi-implicit step; the moments of the finger forces are exchanged explicitly
(lagged one step). Each finger is two rounded boxes in the cloth solver (pad and finger body). Then the cloth takes the step with
the fingers at the arm's new pose (moving from their old pose inside the Newton loop). If the cloth's end-of-step force differs
from the force the arm used by more than ``couple_tol + couple_rel |F|``, arm and cloth are rolled back and the step is repeated
with the new linearisation (a Newton iteration on the interface), at most ``couple_max_iter`` times; a step that does not
converge (or whose prescribed finger motion is blocked) is cut in halves, down to ``h / 2^max_cut``, with the 1 kHz zero-order
hold of the torque kept; an interval unconverged at the smallest cut raises an error.

Solver "mujoco" (MuJoCo's algorithm, :mod:`src.cloth.mj_reference`): one step of 1 ms (the arm's torque period) solves arm and
cloth in one constraint solve, as MuJoCo does for a robot and a flex: the arm's 8 generalised accelerations are unknowns of the
same convex problem as the cloth's vertex accelerations, with the arm's metric ``M + h D`` and smooth force ``tau - c - D qd``
(exactly the semi-implicit step of :class:`DynamicPanda`); a finger contact row couples them through the finger's point
Jacobian. The table is a MuJoCo box, the rail a capsule; the gripper is the Franka Hand of the MuJoCo Menagerie
(third_party/mujoco_menagerie/franka_emika_panda, Apache-2.0): each finger the convex hulls of its two meshes, the black pad
``finger_1.obj`` and the finger body ``finger_0.obj``, and the hand the hull of its collision mesh ``hand.stl``, collided as MuJoCo
collides a mesh geom with a flex element (GJK / EPA on the hull, :mod:`src.cloth.mj_ccd`; ``mj_gripper="box"``: the earlier
bounding boxes of the two finger meshes). No interface iteration, no step cutting, no lagged force.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np

from ..grasp.panda_pads import PandaPads
from ..robot.control import HAND_SPEED
from ..robot.coupling import FINGERS, DynamicPanda
from .mesh import grid_sheet
from .native import make_cloth
from .params import ClothParams
from .reference import PAD, box_obstacle, box_vertices, capsule_obstacle

# MuJoCo's hard-contact impedance: d at mjMAXIMP over the whole width (solimp d0 = dwidth = 0.9999; width, midpoint, power as
# MuJoCo's defaults)
HARD_SOLIMP = (0.9999, 0.9999, 0.001, 0.5, 2.0)

Q_HOME = np.array([0.0, -0.3, 0.0, -2.2, 0.0, 2.0, 0.785])

_HULLS: dict = {}


def gripper_hulls() -> dict:
    """Vertices of the convex hulls of the Franka Hand's meshes in their body frames (MuJoCo Menagerie franka_emika_panda,
    Apache-2.0; derived by the Menagerie from Franka's franka_description): ``pad`` (finger_1.obj, the black fingertip pad),
    ``finger`` (finger_0.obj, the finger body; the Menagerie's collision geom of the finger), ``hand`` (hand.stl, the Menagerie's
    collision mesh of the hand). MuJoCo collides a mesh geom by the convex hull of its vertices; the mesh geoms of the Menagerie
    have no offset, so the hull is in the body frame."""
    if not _HULLS:
        from scipy.spatial import ConvexHull

        from ..rendering.meshes import load_obj, load_stl
        from ..robot.panda import PANDA_XML
        a = PANDA_XML.parent / "assets"
        for key, f in (("pad", "finger_1.obj"), ("finger", "finger_0.obj"), ("hand", "hand.stl")):
            v = (load_stl if f.endswith(".stl") else load_obj)(str(a / f)).vertices
            v = np.unique(np.asarray(v, float), axis=0)
            _HULLS[key] = np.ascontiguousarray(v[ConvexHull(v).vertices])
    return _HULLS


@dataclass
class SceneSettings:
    L: float = 0.25                 # [m] side of the handkerchief
    N: int = 61                     # nodes per side (4.17 mm, 2.2 elements per bending length; README "Mesh": the scene-scale
                                    # cantilever within 5 deg of the elastica, 81 x 81 within 2.8 deg at about three times the cost)
    solver: str = "mujoco"          # "mujoco" (default) (MuJoCo's algorithm: 2D flex, discrete integrator, soft-constraint contact,
                                    # primal Newton, the arm in the same solve; README), "ipc-newton" (the converged IPC / Newton
                                    # solver) or "vbd" (Vertex Block Descent on the GPU as in NVIDIA Newton: not converged for the
                                    # measured cotton, README "Fast solver")
    iterations: int = 10            # VBD iterations per step (Newton SolverVBD default)
    h: float = 1.0e-3               # cloth step [s]: the arm's torque period for "mujoco" and "vbd"; 5 ms for "ipc-newton"
                                    # (cloth.py and run_timed.py set it)
    arm_dt: float = 1.0e-3          # Panda torque period [s]
    tol_v: float = 1.0e-3           # Newton tolerance of the cloth [m/s]
    tol_f: float | None = None      # and its force residual per node [N] (None: 0.2 x the weight of a node)
    integrator: str = "bdf2"        # "bdf2" (default) or "euler"
    table_lo: tuple = (-0.20, -0.40, -0.04)
    table_hi: tuple = (0.80, 0.40, 0.0)
    rail_c: tuple = (0.52, 0.0, 0.208)     # rail axis centre [m]
    rail_r: float = 0.008                  # round steel rail, 16 mm diameter
    rail_len: float = 0.60                 # held by one post at its +y end (the robot works on the -y side)
    grip_force: float = 30.0        # [N] per finger (Franka Hand, lower end of 30 to 70 N)
    couple_tol: float = 5.0e-3      # [N] interface force mismatch accepted: couple_tol + couple_rel * |F|
    couple_rel: float = 2.0e-3
    grasp_speed: float = 5.0e-3     # [m/s] per finger, the speed of the grasp command (Franka Hand: up to 0.05 m/s)
    pregrasp_gap: float = 6.0e-3    # [m] the hand closes in position mode to this pad gap before the grasp command
    couple_max_iter: int = 8
    couple_iterate: bool | None = None   # interface iteration to couple_tol (None: for ipc-newton only); off: one linearly
                                         # implicit staggered pass per step (the arm's step with Q_c, K_c, then the cloth),
                                         # the force mismatch is logged ("iface_err")
    max_cut: int = 6                # step cutting: halve the coupled step up to this many times (5 ms -> 78 us)
    settle_s: float = 2.0           # [s] settling of the cloth on the rail before t = 0 (no robot motion)
    fold_u: float = 0.14            # [m] warp coordinate of the line on the rail: the near half (towards the robot) hangs 0.14 m,
                                    # the far half 0.11 m (tension ratio 1.27 below the capstan limit exp(mu pi) = 1.66 of mu 0.161)
    native: bool | None = None
    threads: int = 8                # OpenMP threads of the cloth engine (the results are bit-identical for any number)
    books: bool = True              # energy books per step (diagnostics; off for timing)
    t_end: float = 14.5
    home_point: tuple = (0.34, -0.30, 0.36)   # pad midpoint at the start [m]
    # solver "mujoco" (h = arm_dt): flex radius = MuJoCo's collision half thickness of the cloth. 0.5 mm, not the measured half
    # thickness 0.09 mm: MuJoCo has no continuous collision detection, and at 0.09 mm fold layers moving more than 0.18 mm per
    # 1 ms step relative to each other pass through each other (research.md 15.5); MuJoCo's docs: the radius "might be
    # constrained by considerations related to collision detection"
    flex_radius: float = 0.5e-3
    mj_bending: str = "voronoi"     # "voronoi" (vertex form of the cotangent bending, validated) or "mujoco" (MuJoCo's edge stencil)
    mj_cone: str = "elliptic"       # MuJoCo friction cone: "elliptic" (MuJoCo's remedy for slow slippage) or "pyramidal" (default)
    mj_impratio: float = 10.0       # MuJoCo's impratio (frictional-to-normal impedance ratio; MuJoCo default 1)
    mj_contact: str = "step"        # MuJoCo contact parameters (README "Contact parameters", research.md 15.4):
                                    #  "step": table, rail, self-contact at the stiffest spring the step resolves (solref timeconst =
                                    #          the timestep, dampratio 1; default solimp), the gripper rows at mj_pad_timeconst
                                    #          (2e-4 s since 2026-11-23; before the rigid limit 1e-6 s), refsafe off;  "default": MuJoCo's default solref / solimp everywhere (pads
                                    #          per pad_contact);  "resolved": timeconst 1e-6 s everywhere, refsafe on;  "hard": as
                                    #          "resolved" with solimp 0.9999;  "pads-rigid": defaults, pads rigid, refsafe off
    pad_contact: str = "rigid"      # with mj_contact "default": the pads "rigid" or "default" too
    mj_pad_timeconst: float = 2.0e-4   # solref timeconst of the gripper rows, refsafe off (user decision 2026-11-23, research.md
                                       # 18.6 / 18.9: 2e-4 s; the earlier rigid limit 1e-6 s made the squeezed cloth oscillate with
                                       # period 2; 5e-4 s and above lose the 30 N pinch)
    mj_gripper: str = "padbox"      # mujoco solver, the gripper's collision geoms (Franka Hand of the MuJoCo Menagerie, README
                                    # "Gripper", research.md 18): "padbox" (default, user decision 2026-11-23) the bounding box of
                                    # the hull of finger_1.obj (the real pad, its face flat to 0.1 mm; box path, a row per vertex)
                                    # + the hulls of finger_0.obj (finger body) and hand.stl; "menagerie" the Menagerie's own
                                    # collision set, finger_0.obj hull + its five fingertip boxes per finger, hand.stl hull; "mesh"
                                    # the convex hulls of finger_1.obj (pad) and finger_0.obj per finger and of hand.stl, all by
                                    # MuJoCo's mesh path (GJK / EPA, one contact per element: loses the 30 N pinch); "box" the
                                    # earlier bounding boxes of the two finger meshes (no hand)
    # solver "isaac" (Isaac Sim / PhysX 5 surface deformable, src/cloth/isaac_reference.py, isaac_warp.py; README "Isaac solver"):
    # h = Isaac's physics step 1/60 s, isaac_iters position iterations (TGS sub-steps; Isaac default 16)
    isaac_iters: int = 16
    isaac_bend: float = 8.778e4     # surfaceBendStiffness [Pa]: B / (1.475 t^3), the measured rigidity under Isaac's hinge formula
                                    # on the 61 x 61 mesh along warp and weft (2.24 t^3 kb along the diagonal; README)
    isaac_self_collision: bool = True


# ------------------------------------------------------------------------------------------------ geometry helpers
def draped_over_rail(s: SceneSettings) -> np.ndarray:
    """Initial cloth positions before settling: folded over the rail along the warp line ``fold_u``, the nodes on a half circle
    around the rail axis whose radius keeps every chord between nodes 1 mm off the bar, then both halves straight down."""
    m = grid_sheet(s.L, s.L, s.N, s.N)
    u, v = m.uv[:, 0], m.uv[:, 1]
    cx, _, cz = s.rail_c
    he = s.L / (s.N - 1)
    rho = float(np.hypot(s.rail_r + 1.0e-3, 0.5 * he))
    a = u - s.fold_u
    X = np.zeros((m.n, 3))
    X[:, 1] = v - 0.5 * s.L + s.rail_c[1]
    arc = 0.5 * np.pi * rho
    on = np.abs(a) <= arc
    th = a[on] / rho
    X[on, 0] = cx + rho * np.sin(th)
    X[on, 2] = cz + rho * np.cos(th)
    off = ~on
    X[off, 0] = cx + np.sign(a[off]) * rho
    X[off, 2] = cz - (np.abs(a[off]) - arc)
    return X


def hand_frame_side_grasp() -> np.ndarray:
    """Hand rotation for the side pinch: approach (hand z) +y, jaw axis (hand y) +x, hand x = +z."""
    return np.column_stack([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def rot_err(R_d, R):
    E = R_d @ R.T
    c = np.clip(0.5 * (np.trace(E) - 1.0), -1.0, 1.0)
    th = np.arccos(c)
    w = np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
    return w * (0.5 / np.sinc(th / np.pi)) if th > 1e-9 else 0.5 * w


def ik(robot: DynamicPanda, q_seed, p_mid, R_hand, s: float, tol=1e-9, n_iter=200):
    """Joints that put the midpoint of the two pad centres at ``p_mid`` with the hand rotation ``R_hand`` (finger slide ``s``)."""
    q = np.asarray(q_seed, float).copy()
    lo, hi = robot.joint_limits()
    for _ in range(n_iter):
        z = np.r_[q, s]
        poses = robot.poses(z)
        c = robot.pad_centers(z, poses).mean(axis=0)
        Rh, _ = robot.body_pose("hand", poses=poses)
        e = np.r_[p_mid - c, rot_err(R_hand, Rh)]
        if np.linalg.norm(e) < tol:
            break
        Jv, Jw = robot.dyn.point_jacobian(z, "hand", c, poses)
        J = np.vstack([Jv[:, :7], Jw[:, :7]])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-8 * np.eye(6), e)
        q = np.clip(q + dq, lo[:7] + 1e-3, hi[:7] - 1e-3)
    return q, float(np.linalg.norm(e))


def min_jerk(s):
    s = np.clip(s, 0.0, 1.0)
    return s ** 3 * (10 - 15 * s + 6 * s * s)


# ------------------------------------------------------------------------------------------------ scene
@dataclass
class Phase:
    name: str
    t0: float
    t1: float
    p0: np.ndarray | None = None    # pad midpoint path (min-jerk straight line), None: hold
    p1: np.ndarray | None = None
    grip: str = "open"              # open / close / hold / release


class ClothScene:
    def __init__(self, s: SceneSettings | None = None, settled: np.ndarray | None = None) -> None:
        self.s = s = s or SceneSettings()
        self.params = ClothParams()
        self.params.solver.h = s.h
        self.params.solver.tol_v = s.tol_v
        self.params.solver.tol_f = s.tol_f
        self.params.solver.integrator = s.integrator
        self.params.solver.books = s.books
        self.mesh = grid_sheet(s.L, s.L, s.N, s.N)
        self.pads = PandaPads()
        # start pose: the hand already turned for the side pinch, above and outside the cloth (joint path to the grasp is short)
        tmp = DynamicPanda(Q_HOME, self.pads.joint_for_gap(0.04), dt=s.arm_dt, pad_center_local=self.pads.center_local)
        self.R_g = hand_frame_side_grasp()
        best = None
        for sgn in (1.0, -1.0):        # the two hand orientations of a symmetric pinch (hand x = +z or -z)
            Rg = self.R_g * np.array([sgn, sgn, 1.0])
            q0, err = ik(tmp, Q_HOME[:7], np.array(s.home_point), Rg, self.pads.joint_for_gap(0.04))
            if err < 1e-8 and (best is None or np.abs(q0 - Q_HOME).sum() < np.abs(best[0] - Q_HOME).sum()):
                best = (q0, Rg)
        if best is None:
            raise RuntimeError("no IK solution for the start pose")
        self.q_home, self.R_g = best
        self.robot = DynamicPanda(self.q_home, self.pads.joint_for_gap(0.04), dt=s.arm_dt, pad_center_local=self.pads.center_local)
        self.robot.ctrl.grip_mode = "position"
        self.robot.ctrl.F_grip = s.grip_force
        rc, ax = np.asarray(s.rail_c), np.array([0.0, 0.5 * s.rail_len, 0.0])
        obst = [box_obstacle(s.table_lo, s.table_hi, "table"), capsule_obstacle(rc - ax, rc + ax, s.rail_r, "rail")]
        obst += self.pad_obstacles(self.robot.z)
        vset = None
        if s.solver == "vbd":
            from .vbd import VBDSettings
            vset = VBDSettings(iterations=s.iterations)
            self.params.solver.integrator = "euler"           # VBD minimises the implicit Euler incremental potential
        if s.solver == "mujoco":
            self.cloth = self._make_mj_cloth()
        elif s.solver == "isaac":
            self.cloth = self._make_isaac_cloth()
        else:
            self.cloth = make_cloth(self.mesh, self.params, obst, native=s.native, solver=s.solver, vbd_settings=vset)
        if s.solver == "vbd":
            if abs(s.h - s.arm_dt) > 1e-12:
                raise ValueError("the VBD scene steps with the arm's torque period (h = arm_dt)")
            self.cloth.set_pads([2, 3, 4, 5], [0, 0, 1, 1])
        if hasattr(self.cloth, "e"):
            self.cloth.e.threads = s.threads
        self.cloth.x = draped_over_rail(s) if settled is None else settled
        self.t = 0.0
        self.F = np.zeros((2, 3))          # force of the cloth on each pad (last solution)
        self.Mo = np.zeros((2, 3))         # its moment about the pad centre
        self.S = np.zeros((6, 6))         # joint condensed stiffness of the two pad forces (with the cross terms)
        self.c = self.robot.pad_centers()
        self.log = {k: [] for k in ("t", "z", "zd", "tau", "F", "M", "newton", "iface", "cut", "contacts", "residual", "phase",
                                    "grip_state", "E_start", "E_end", "W_drag", "W_slip", "W_obst", "iface_err",
                                    "force_residual", "pen", "pen_geom", "F_hand", "warm_used")}
        self.tick = 0
        self._hold = None
        self.wall = dict(arm=0.0, cloth=0.0)
        self.n_cloth_steps = 0
        self.frames = []                   # (t, z, cloth x float32)
        self.phases: list[Phase] = []
        self.q_plan = None

    # -------------------------------------------------------------- pads
    # the distal part of each Panda finger as two rounded boxes in the finger frame (bounds of the Menagerie meshes finger_1.obj,
    # the black pad, and finger_0.obj, the finger body; edges rounded by FINGER_R): the cloth meets the pad face and cannot pass
    # round the pad into the finger
    FINGER_R = 1.5e-3
    FINGER_BOXES = (((-0.0089, None, 0.0361), (0.0089, 0.0109, 0.0539)),       # pad: inner face y_face (filled in)
                    ((-0.0105, 0.0025, 0.0001), (0.0105, 0.0263, 0.0539)))     # body

    def finger_boxes(self, z, poses=None):
        """Vertex arrays of the four finger boxes (left pad, left body, right pad, right body) at the state ``z``."""
        R = self.robot
        poses = R.poses(z) if poses is None else poses
        out = []
        for name in FINGERS:
            Rb, pb = R.body_pose(name, poses=poses)
            for lo, hi in self.FINGER_BOXES:
                lo = (lo[0], self.pads.y_face if lo[1] is None else lo[1], lo[2])
                out.append(box_vertices(lo, hi, self.FINGER_R, Rb, pb))
        return out

    def pad_obstacles(self, z):
        names = ("pad_left", "finger_left", "pad_right", "finger_right")
        lohi = [((b[0][0], self.pads.y_face if b[0][1] is None else b[0][1], b[0][2]), b[1]) for b in self.FINGER_BOXES] * 2
        obs = [box_obstacle(lo, hi, nm, self.FINGER_R, kind=PAD) for (lo, hi), nm in zip(lohi, names)]
        for o, V in zip(obs, self.finger_boxes(z)):
            o.V = V
        return obs

    # -------------------------------------------------------------- MuJoCo solver: geoms and engine
    def mj_geoms(self, z=None, poses=None, geoms=None):
        """MuJoCo geoms of the scene: the table (box), the rail (capsule along y) and the four finger boxes (pad and finger body
        of each finger, plain boxes with the bounds of the Menagerie meshes, as MuJoCo's Panda collision boxes) at the arm state
        ``z``. Contact parameters: the measured friction of each pair via geom priority (MuJoCo's mixing rule: the
        higher-priority geom's parameters are used), MuJoCo's default solref / solimp, on the pads the rigid limit
        (``pad_contact``). ``geoms``: update these in place."""
        from .mj_reference import BOX, CAPSULE, MESH, ContactSpec, Geom
        s, c = self.s, self.params.contact
        mode = s.mj_gripper
        if mode not in ("mesh", "menagerie", "padbox", "box"):
            raise ValueError(f"unknown mj_gripper {mode!r}")
        if geoms is None:
            lo, hi = np.asarray(s.table_lo), np.asarray(s.table_hi)
            tab = ContactSpec(friction=c.mu_table, priority=1)
            rail_R = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])      # local z along world y
            pad = ContactSpec(friction=c.mu_pad, priority=1)
            self._mj_specs(tab, pad)
            geoms = [Geom(BOX, tuple(0.5 * (hi - lo)), 0.5 * (hi + lo), np.eye(3), tab, name="table"),
                     Geom(CAPSULE, (s.rail_r, 0.5 * s.rail_len), np.asarray(s.rail_c, float), rail_R, tab, name="rail")]
            for body, name, kind, size, verts, p_loc in self.gripper_geoms():
                geoms.append(Geom(kind, size, np.zeros(3), np.eye(3), pad, body=body, name=name, verts=verts))
                geoms[-1].p_local = p_loc
        R = self.robot
        z = R.z if z is None else z
        poses = R.poses(z) if poses is None else poses
        if mode != "box":              # geoms fixed in their body frames
            Rb = {}
            for g in geoms[2:]:
                if g.body not in Rb:
                    Rb[g.body] = R.body_pose(g.body, poses=poses)
                Rw, pw = Rb[g.body]
                g.pos, g.R = Rw @ g.p_local + pw, Rw.copy()
            return geoms
        g = 2
        for name in FINGERS:
            Rb, pb = R.body_pose(name, poses=poses)
            for lo_, hi_ in self.FINGER_BOXES:
                lo_ = np.array((lo_[0], self.pads.y_face if lo_[1] is None else lo_[1], lo_[2]))
                hi_ = np.asarray(hi_, float)
                geoms[g].size = tuple(0.5 * (hi_ - lo_))
                geoms[g].pos = Rb @ (0.5 * (lo_ + hi_)) + pb
                geoms[g].R = Rb.copy()
                g += 1
        return geoms

    def _mj_specs(self, *specs, flex=False):
        """Set solref / solimp of the geom specs (table and rail first, then the pads) or of the flex for ``mj_contact``."""
        s = self.s
        mode = s.mj_contact
        if mode not in ("step", "default", "resolved", "hard", "pads-rigid"):
            raise ValueError(f"unknown mj_contact {mode!r}")
        stiff = {"step": (s.h, 1.0), "resolved": (1.0e-6, 1.0), "hard": (1.0e-6, 1.0)}.get(mode)
        for k, sp in enumerate(specs):
            is_pad = (not flex) and k == len(specs) - 1
            if is_pad:
                if mode == "step":            # the default: mj_pad_timeconst (2e-4 s, user decision 2026-11-23), refsafe off
                    sp.solref = (s.mj_pad_timeconst, 1.0)
                elif mode != "default" or s.pad_contact == "rigid":   # the other study modes: the rigid limit, as before
                    sp.solref = (1.0e-6, 1.0)
            elif stiff is not None:
                sp.solref = stiff
            if mode == "hard":
                sp.solimp = HARD_SOLIMP

    # the Menagerie's fingertip collision boxes (panda.xml, classes fingertip_pad_collision_1..5): half sizes and centres in the
    # finger frame; "manually designed collision geoms for the fingertips" (Menagerie README, step 11)
    MENAGERIE_PAD_BOXES = (((0.0085, 0.004, 0.0085), (0.0, 0.0055, 0.0445)),
                           ((0.003, 0.002, 0.003), (0.0055, 0.002, 0.05)),
                           ((0.003, 0.002, 0.003), (-0.0055, 0.002, 0.05)),
                           ((0.003, 0.002, 0.0035), (0.0055, 0.002, 0.0395)),
                           ((0.003, 0.002, 0.0035), (-0.0055, 0.002, 0.0395)))

    def gripper_geoms(self) -> list:
        """Collision geoms of the gripper for the mujoco solver, (body, name, kind, size, hull vertices, centre in the body frame),
        per finger first (left, right), then the hand. ``mj_gripper``: "mesh" (pad = hull of finger_1.obj, finger body = hull of
        finger_0.obj, hand = hull of hand.stl), "menagerie" (the Menagerie's own collision set: finger_0.obj hull and the five
        fingertip boxes, hand.stl hull), "box" (the earlier bounding boxes of the two finger meshes, no hand; placed by
        :meth:`mj_geoms` itself)."""
        from .mj_reference import BOX, MESH
        mode = self.s.mj_gripper
        if mode == "box":
            return [(nm, f"{nm}_{k}", BOX, (1.0, 1.0, 1.0), None, np.zeros(3)) for nm in FINGERS for k in ("pad", "body")]
        hl = gripper_hulls()
        z0 = (0.0, 0.0, 0.0)
        out = []
        for nm in FINGERS:
            if mode == "mesh":
                out.append((nm, f"{nm}_pad", MESH, z0, hl["pad"], np.zeros(3)))
                out.append((nm, f"{nm}_body", MESH, z0, hl["finger"], np.zeros(3)))
            elif mode == "padbox":     # the pad's hull is a box to 0.1 mm (flat gripping face): its bounding box, box path
                lo, hi = hl["pad"].min(axis=0), hl["pad"].max(axis=0)
                out.append((nm, f"{nm}_pad", BOX, tuple(0.5 * (hi - lo)), None, 0.5 * (lo + hi)))
                out.append((nm, f"{nm}_body", MESH, z0, hl["finger"], np.zeros(3)))
            else:
                out.append((nm, f"{nm}_body", MESH, z0, hl["finger"], np.zeros(3)))
                for i, (h, c) in enumerate(self.MENAGERIE_PAD_BOXES):
                    out.append((nm, f"{nm}_pad{i + 1}", BOX, h, None, np.asarray(c, float)))
        out.append(("hand", "hand", MESH, z0, hl["hand"], np.zeros(3)))
        return out

    def mj_bodies(self) -> tuple:
        """Arm bodies that carry collision geoms of the cloth solver."""
        return FINGERS if self.s.mj_gripper == "box" else FINGERS + ("hand",)

    def mj_refsafe(self) -> bool:
        return self.s.mj_contact in ("resolved", "hard")

    def _make_mj_cloth(self):
        from .mj_model import model_from_mesh
        from .mj_native import make_mj_cloth
        from .mj_reference import ContactSpec, MJOptions
        s, p = self.s, self.params
        if abs(s.h - s.arm_dt) > 1e-12:
            raise ValueError("the MuJoCo-algorithm scene steps with the arm's torque period (h = arm_dt)")
        mdl = model_from_mesh(self.mesh, p, bending=s.mj_bending, radius=s.flex_radius)
        # "resolved": refsafe on (MuJoCo's default) turns the 1e-6 s rows into the stiffest resolvable rows; otherwise refsafe off
        # so that the pad rows' rigid limit is honoured (the default rows, timeconst 0.02 s > h, are not affected by refsafe)
        opt = MJOptions(timestep=s.h, refsafe=self.mj_refsafe(), gravity=tuple(p.solver.gravity), impratio=s.mj_impratio,
                        cone=s.mj_cone)
        R = self.robot
        M0, _ = R.dyn.terms(R.z, np.zeros(8))
        self.mj_invweight = {}
        Minv = np.linalg.inv(M0)
        poses = R.poses()
        for name in self.mj_bodies():  # body_invweight0 of MuJoCo (mj_setConst): mean translational inverse inertia at the start pose
            _, pb = R.body_pose(name, poses=poses)
            Jv, _ = R.dyn.point_jacobian(R.z, name, pb, poses)
            self.mj_invweight[name] = float(np.trace(Jv @ Minv @ Jv.T) / 3.0)
        self.mj_geoms_list = self.mj_geoms()
        drag = (p.air.rho, p.air.Cd) if p.drag else None
        flex = ContactSpec(friction=p.contact.mu_self)
        self._mj_specs(flex, flex=True)
        return make_mj_cloth(mdl, self.mj_geoms_list, opt, flex, True, drag, None,
                             np.diag(M0), native=s.native)

    # -------------------------------------------------------------- Isaac Sim / PhysX surface deformable
    def isaac_settings(self):
        from .isaac_reference import IsaacSettings
        s, f = self.s, self.params.fabric
        return IsaacSettings(dt=s.h, pos_iters=s.isaac_iters, youngs=0.5 * (f.E1 + f.E2) / f.thickness, poissons=f.nu12,
                             thickness=f.thickness, density=f.rho_A / f.thickness, dynamic_friction=self.params.contact.mu_self,
                             bending_stiffness=s.isaac_bend, self_collision=s.isaac_self_collision,
                             gravity=tuple(self.params.solver.gravity))

    def isaac_shapes(self, with_fingers=True):
        """PhysX shapes: the table (box), the rail (capsule along y; PhysX capsules lie along local x), the two boxes of each
        finger on the finger links (bodies 0 and 1). Friction via the rigid materials' combine modes so that every pair gets
        its measured coefficient with the cloth's 0.39 (cotton on cotton): steel 0.161 with MIN, pads 0.5 with MAX."""
        from .isaac_reference import BOX, CAPSULE, COMBINE, RigidScene, Shape
        s, c = self.s, self.params.contact
        lo, hi = np.asarray(s.table_lo), np.asarray(s.table_hi)
        sh = [Shape(BOX, half=tuple(0.5 * (hi - lo)), p=0.5 * (hi + lo), friction=c.mu_table, combine=COMBINE["min"], name="table"),
              Shape(CAPSULE, radius=s.rail_r, half_height=0.5 * s.rail_len, p=np.asarray(s.rail_c, float),
                    R=np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]), friction=c.mu_table,
                    combine=COMBINE["min"], name="rail")]
        if with_fingers:
            for b, name in enumerate(FINGERS):
                for k, nm in enumerate(("pad", "body")):
                    lo_, hi_ = self.FINGER_BOXES[k]
                    lo_ = np.array((lo_[0], self.pads.y_face if lo_[1] is None else lo_[1], lo_[2]))
                    hi_ = np.asarray(hi_, float)
                    sh.append(Shape(BOX, half=tuple(0.5 * (hi_ - lo_)), p=0.5 * (lo_ + hi_), body=b, friction=c.mu_pad,
                                    combine=COMBINE["max"], name=f"{name}_{nm}"))
        return RigidScene(sh)

    def _make_isaac_cloth(self):
        from .isaac_coupling import PandaArmCoupling
        s = self.s
        if abs(s.h - 1.0 / 60.0) > 1e-12 and s.h > 0.1:
            raise ValueError("isaac: h is Isaac's physics step")
        if s.native is False:
            from .isaac_reference import IsaacClothRef as Cls
        else:
            from .isaac_warp import IsaacClothWarp as Cls
        X = self.mesh.X.copy()
        cl = Cls(X, self.mesh.tris, self.isaac_settings())
        cl.m = cl.mass
        self.isaac_scene = self.isaac_shapes()
        self.isaac_static = self.isaac_shapes(with_fingers=False)
        self.arm = PandaArmCoupling(self)
        self.robot.dt = s.h / s.isaac_iters       # the torque loop runs at the sub-step rate (module docstring)
        return cl

    def _step_isaac(self):
        """One Isaac Sim step (1/60 s): PhysX's TGS loop with the arm sub-stepped inside (src/cloth/isaac_coupling.py)."""
        tc = time.perf_counter()
        self.arm.t = self.t
        info = self.cloth.step(self.isaac_scene, self.arm)
        self.wall["cloth"] += time.perf_counter() - tc
        self.n_cloth_steps += 1
        self.F, self.Mo = self.arm.F.copy(), self.arm.Mo.copy()
        self.c = self.robot.pad_centers()
        self._iface_err = 0.0
        self._pen = self.isaac_penetration()
        return info

    def isaac_penetration(self, x=None):
        """Depth of the cloth's mid-surface inside the rail, the table and the finger boxes at the end of the step, and the
        deepest overlap of the inflated self-contact shells (2 rest offsets minus the distance) [m, negative = inside]."""
        s = self.s
        x = self.cloth.x if x is None else x
        rc = np.asarray(s.rail_c)
        d_rail = np.hypot(x[:, 0] - rc[0], x[:, 2] - rc[2]) - s.rail_r
        lo, hi = np.asarray(s.table_lo), np.asarray(s.table_hi)
        inside_t = np.all((x >= lo) & (x <= hi), axis=1)
        d_tab = np.where(inside_t, -np.min(np.minimum(x - lo, hi - x), axis=1), 0.0)
        d_pad = 0.0
        for sh in self.isaac_scene.shapes[2:]:
            Rb, pb = self.robot.body_pose(FINGERS[sh.body])
            xl = (x - (Rb @ sh.p + pb)) @ Rb
            h = np.asarray(sh.half)
            ins = np.all(np.abs(xl) <= h, axis=1)
            if ins.any():
                d_pad = min(d_pad, -float(np.min(np.min(h - np.abs(xl[ins]), axis=1))))
        return np.array([min(0.0, float(d_rail.min())), min(0.0, float(d_tab.min())), d_pad, 0.0])

    def _try_mj(self, k0: int, nk: int):
        """One step of MuJoCo's algorithm for arm and cloth together (one constraint solve, module docstring of
        src/cloth/mj_reference.py): the arm's 8 generalised accelerations join the cloth's in the solve with the arm's metric
        ``M + h D`` and smooth force ``tau - c - D qd`` (the semi-implicit step of DynamicPanda), the finger contacts couple
        them through the finger point Jacobians; then both take the step (``qd += h a``, ``q += h qd``)."""
        from .mj_reference import ArmBody, ArmTerms
        s, R, T = self.s, self.robot, self.TICKS
        dt = nk * s.arm_dt / T
        if k0 % T == 0 or self._hold is None:
            r = self.ref(k0 * s.arm_dt / T)
            s_d, sd_d = self.gripper(k0 * s.arm_dt / T)
            tau, M, hb = R.control((r[0], r[1], r[2], s_d, sd_d))
            self._hold = tau.copy()
        else:
            tau = self._hold
            M, hb = R.dyn.terms(R.z, R.zd)
        ta = time.perf_counter()
        poses = R.poses()
        self.mj_geoms(R.z, poses, self.mj_geoms_list)
        bodies = {}
        for name in self.mj_bodies():
            _, pb = R.body_pose(name, poses=poses)
            Jv, Jw = R.dyn.point_jacobian(R.z, name, pb, poses)
            bodies[name] = ArmBody(pb, Jv, Jw, self.mj_invweight[name])
        D = R.dyn.D
        arm = ArmTerms(M + dt * D, tau - hb - D @ R.zd, R.zd.copy(), bodies)
        self.wall["arm"] += time.perf_counter() - ta
        tc = time.perf_counter()
        info = self.cloth.step(dt, arm)
        self.wall["cloth"] += time.perf_counter() - tc
        self.n_cloth_steps += 1
        zd1 = R.zd + dt * info.a_arm
        R.commit(R.z + dt * zd1, zd1, tau)
        gf = np.array(info.geom_force)
        gm = np.array(info.geom_moment)
        cen = R.pad_centers()
        F = np.zeros((2, 3))
        Mo = np.zeros((2, 3))
        for f in range(2):
            for k, g in enumerate(self.mj_geoms_list):
                if g.body == FINGERS[f]:
                    F[f] += gf[k]
                    Mo[f] += gm[k] + np.cross(g.pos - cen[f], gf[k])
        self.F, self.c, self.Mo = F, cen, Mo
        self.F_hand = sum((gf[k] for k, g in enumerate(self.mj_geoms_list) if g.body == "hand"), np.zeros(3))  # cloth on the hand
        self._iface_err = 0.0
        for k in ("E_start", "E_end", "W_drag", "W_slip", "W_obst"):
            setattr(info, k, 0.0)
        info.residual = info.gradient
        info.force_residual = 0.0
        # deepest contact of the step per class (start-of-step distances; negative = overlap of the inflated surfaces) [m]
        ca = self.cloth.contacts_array() if hasattr(self.cloth, "contacts_array") else \
            np.array([[c.dist, *c.pos, c.geom, *c.elem] for c in self.cloth.contacts]).reshape(-1, 7)
        pen = np.zeros(4)
        pen_g = np.zeros(len(self.mj_geoms_list) + 1)          # per geom, the last entry self-contact
        if len(ca):
            g = ca[:, 4]
            for k, m in enumerate((g == 0, g == 1, g >= 2, g < 0)):
                if m.any():
                    pen[k] = min(0.0, float(ca[m, 0].min()))
            for k in range(len(pen_g)):
                m = (g == k) if k < len(pen_g) - 1 else (g < 0)
                if m.any():
                    pen_g[k] = min(0.0, float(ca[m, 0].min()))
        self._pen = pen
        self._pen_geom = pen_g
        return info, 1

    # -------------------------------------------------------------- settling
    def settle(self, seconds: float | None = None, log_every: int = 100) -> np.ndarray:
        n = int(round((self.s.settle_s if seconds is None else seconds) / self.s.h))
        if self.s.solver == "isaac":
            for k in range(n):
                st = self.cloth.step(self.isaac_static)
                if log_every and k % 10 == 0:
                    print(f"  settle {k * self.s.h:.2f} s  contacts {st.rigid_contacts} active {st.rigid_active}  "
                          f"|v|max {np.abs(self.cloth.v).max():.2e}  asleep {st.asleep}", flush=True)
            return self.cloth.x.copy()
        for k in range(n):
            info = self.cloth.step(self.s.h)
            if not info.converged:
                raise RuntimeError(f"settling: Newton not converged at step {k}")
            if log_every and k % log_every == 0:
                print(f"  settle {k * self.s.h:.2f} s  newton {info.newton + 1}  contacts {info.n_contacts}  "
                      f"|v|max {np.abs(self.cloth.v).max():.2e}", flush=True)
        self.cloth.v = np.zeros_like(self.cloth.x)     # not used: the scene starts from the settled positions at rest only
        return self.cloth.x.copy()

    # -------------------------------------------------------------- plan
    def plan(self):
        """Pad-midpoint path and gripper commands (module docstring of examples/m_cloth/cloth.py)."""
        s = self.s
        x = self.cloth.x
        near = x[:, 0] < s.rail_c[0]
        k = np.nonzero(near)[0]
        corner = k[np.argmin(x[k, 1] * 10.0 + x[k, 2])]          # the lower near corner at -y
        pc = x[corner]
        a1, a2 = self.pads.half
        grasp = np.array([pc[0], pc[1] + a2 + 1.5e-3, pc[2] + a1 + 2.0e-3])     # pads cover the corner
        pre = grasp + np.array([0.0, -0.07, 0.0])
        via = np.array([0.42, -0.30, 0.22])
        lift = np.array([0.36, -0.12, 0.46])
        carry = np.array([0.30, -0.08, 0.40])
        lay = np.array([0.30, 0.18, 0.060])          # lowered while moving +y: the cloth lies out on the table behind the hand
        fold = np.array([0.30, 0.0, 0.042])          # back over the laid part: the held corner folds onto the cloth
        back = fold + np.array([0.0, -0.08, 0.0])     # open hand pulled out backwards along the fingers
        up = back + np.array([0.0, 0.0, 0.10])
        R_g = self.R_g
        p_home = self.robot.pad_centers().mean(axis=0)
        ph = [Phase("Idle", 0.0, 0.3, None, None, "open"),
              Phase("Approach", 0.3, 1.6, p_home, via, "open"),
              Phase("Approach", 1.6, 2.6, via, pre, "open"),
              Phase("Insert", 2.6, 3.4, pre, grasp, "open"),
              Phase("Close", 3.4, 3.9, None, None, "preclose"),
              Phase("Close", 3.9, 4.7, None, None, "close"),
              Phase("Hold", 4.7, 5.3, None, None, "hold"),
              Phase("Lift", 5.3, 7.5, grasp, lift, "hold"),
              Phase("Carry", 7.5, 8.7, lift, carry, "hold"),
              Phase("Lay out", 8.7, 11.0, carry, lay, "hold"),
              Phase("Fold", 11.0, 12.6, lay, fold, "hold"),
              Phase("Release", 12.6, 13.1, None, None, "release"),
              Phase("Retreat", 13.1, 13.9, fold, back, "release"),
              Phase("Retreat", 13.9, 14.5, back, up, "release")]
        self.phases = ph
        self.s_open = s_open = self.pads.joint_for_gap(0.04)
        from ..robot.control import JointTrajectory
        self.ik_err = 0.0
        segs = []
        q_cur = self.robot.z[:7].copy()
        first = True
        for p in ph:
            if p.p1 is None:
                segs.append((p.t0, p.t1, None, q_cur.copy()))
                continue
            ts = np.linspace(p.t0, p.t1, max(int(round((p.t1 - p.t0) / 0.05)) + 1, 3))
            Q = []
            for t in ts:
                f = min_jerk((t - p.t0) / (p.t1 - p.t0))
                Rt = R_g
                qq, err = ik(self.robot, Q[-1] if Q else q_cur, p.p0 + f * (p.p1 - p.p0), Rt, s_open)
                self.ik_err = max(self.ik_err, err)
                Q.append(qq)
            first = False
            Q = np.array(Q)
            segs.append((p.t0, p.t1, JointTrajectory(ts, Q), Q[-1].copy()))
            q_cur = Q[-1].copy()
        self.segs = segs
        return ph

    def phase_at(self, t):
        for p in self.phases:
            if t < p.t1:
                return p
        return self.phases[-1]

    def ref(self, t):
        for t0, t1, tr, qe in self.segs:
            if t < t1 or (t0, t1) == self.segs[-1][:2]:
                if tr is None:
                    return qe, np.zeros(7), np.zeros(7)
                return tr(t)
        return self.segs[-1][3], np.zeros(7), np.zeros(7)

    def gripper(self, t):
        """Set the hand's mode for time t: open (position, 40 mm), close (grasp: close at the hand speed, then press with the
        grip force), release (position, open)."""
        c = self.robot.ctrl
        p = self.phase_at(t)
        if p.grip in ("open", "release"):
            c.grip_mode = "position"
            return self.s_open, 0.0
        if p.grip == "preclose":           # position mode, min-jerk from the open gap to the pre-grasp gap
            c.grip_mode = "position"
            f = min_jerk((t - p.t0) / (p.t1 - p.t0))
            s1 = self.pads.joint_for_gap(self.s.pregrasp_gap)
            return self.s_open + f * (s1 - self.s_open), 0.0
        if c.grip_mode != "grasp":         # franka::Gripper::grasp at grasp_speed: close at that speed, then press with F_grip
            c.grip_mode = "grasp"
            c.v_grip = -self.s.grasp_speed
            c.start_grasp()
        return self.s_open, 0.0

    # -------------------------------------------------------------- coupled step
    TICKS = 64                      # time unit of the step cutting: arm_dt / 64

    def _arm_state(self):
        R = self.robot
        c = R.ctrl
        return (R.z.copy(), R.zd.copy(), R.tau.copy(), None if c.tau_prev is None else c.tau_prev.copy(), c.grip_mode,
                c.grasp_state, c._reached, c._slow, len(R.cmd_log), None if self._hold is None else self._hold.copy())

    def _arm_restore(self, st):
        R = self.robot
        c = R.ctrl
        R.z, R.zd, R.tau = st[0].copy(), st[1].copy(), st[2].copy()
        c.tau_prev = None if st[3] is None else st[3].copy()
        c.grip_mode, c.grasp_state, c._reached, c._slow = st[4], st[5], st[6], st[7]
        del R.cmd_log[st[8]:]
        self._hold = None if st[9] is None else st[9].copy()

    def _cloth_state(self):
        cl = self.cloth
        h = cl.hist
        h = None if h is None else (h[0].copy(), h[1].copy(), [V.copy() for V in h[2]], h[3])
        return cl.x.copy(), cl.v.copy(), cl.t, [o.V.copy() for o in cl.obstacles], h

    def _cloth_restore(self, st):
        cl = self.cloth
        cl.x, cl.v, cl.t = st[0], st[1], st[2]
        cl.hist = st[4]
        for k, V in enumerate(st[3]):
            if hasattr(cl, "set_obstacle"):
                cl.set_obstacle(k, V)
            else:
                cl.obstacles[k].V = V.copy()

    def _arm_advance(self, k0: int, nk: int, Fs, cs, Ss, Ms) -> None:
        """Arm over the ticks [k0, k0 + nk): the torque is computed at each 1 ms period start and held over the period (zero-order
        hold of the 1 kHz interface); a cut interval inside a period integrates with the held torque."""
        R, T, s = self.robot, self.TICKS, self.s
        dt_tick = s.arm_dt / T
        k = k0
        while k < k0 + nk:
            k1 = min((k // T + 1) * T, k0 + nk)
            t = k * dt_tick
            if k % T == 0 or self._hold is None:
                r = self.ref(t)
                s_d, sd_d = self.gripper(t)
                tau, M, h = R.control((r[0], r[1], r[2], s_d, sd_d))
                self._hold = tau.copy()
            else:
                tau = self._hold
                M, h = R.dyn.terms(R.z, R.zd)
            poses = R.poses()
            if np.any(Fs) or np.any(Ss):
                cen = R.pad_centers(poses=poses)
                jac = R.jacobians([(FINGERS[j], cen[j]) for j in range(2)], poses=poses)
                Jv = np.vstack([jac[0][0], jac[1][0]])                       # (6, 8)
                Fl = Fs.ravel() - Ss @ (cen - cs).ravel()
                Q = Jv.T @ Fl + jac[0][1].T @ Ms[0] + jac[1][1].T @ Ms[1]
                K = Jv.T @ Ss @ Jv
                z1, zd1 = R.advance(tau, M, h, Q_c=Q, K_c=K, dt=(k1 - k) * dt_tick)
            else:
                z1, zd1 = R.advance(tau, M, h, dt=(k1 - k) * dt_tick)
            R.commit(z1, zd1, tau)
            k = k1

    def _try_vbd(self, k0: int, nk: int):
        """One coupled interval for the VBD cloth: the two fingers are rigid blocks inside the VBD solve (as a gripper in
        Newton's single VBD solve), carrying the arm's exact one-step response. The arm's semi-implicit step (DynamicPanda,
        torque held over the period) is linear in the generalised contact force: z1 = z_free + dt^2 A^-1 Q, A = M + dt D, so
        the pad centres move by c1 = c_free + G F with G = dt^2 J A^-1 J^T (J the 6 x 8 linear Jacobian of both pad centres).
        The cloth step minimises its incremental potential plus 1/2 d^T G^-1 d over the fingers' translation d from the free
        pose c_free (the arm's step without contact force, moments lagged one step); then the arm takes its step with the
        cloth's end force. A one-pass implicit coupling: no interface iteration, no linearised force acting explicitly."""
        s, R, T = self.s, self.robot, self.TICKS
        n_static = 2
        arm0, cl0 = self._arm_state(), self._cloth_state()
        dt = nk * s.arm_dt / T
        if k0 % T == 0 or self._hold is None:
            r = self.ref(k0 * s.arm_dt / T)
            s_d, sd_d = self.gripper(k0 * s.arm_dt / T)
            tau, M, h = R.control((r[0], r[1], r[2], s_d, sd_d))
            self._hold = tau.copy()
        else:
            tau = self._hold
            M, h = R.dyn.terms(R.z, R.zd)
        ta = time.perf_counter()
        poses = R.poses()
        cen = R.pad_centers(poses=poses)
        jac = R.jacobians([(FINGERS[j], cen[j]) for j in range(2)], poses=poses)
        Jv = np.vstack([jac[0][0], jac[1][0]])                               # (6, 8)
        Qm = jac[0][1].T @ self.Mo[0] + jac[1][1].T @ self.Mo[1]           # moments, lagged one step
        A = M + dt * R.dyn.D
        G = dt * dt * Jv @ np.linalg.solve(A, Jv.T)
        z_free, _ = R.advance(tau, M, h, Q_c=Qm, dt=dt)
        poses_f = R.poses(z_free)
        cen_f = R.pad_centers(z_free, poses_f)
        targets = [o.V for o in self.cloth.obstacles[:n_static]] + self.finger_boxes(z_free, poses_f)
        self.wall["arm"] += time.perf_counter() - ta
        tc = time.perf_counter()
        info = self.cloth.step(dt, targets, [o.V.mean(axis=0) for o in self.cloth.obstacles[:n_static]] + [cen_f[0], cen_f[0], cen_f[1], cen_f[1]],
                               pad_Ginv=np.linalg.inv(G))
        self.wall["cloth"] += time.perf_counter() - tc
        self.n_cloth_steps += 1
        if not info.converged:
            if os.environ.get("CLOTH_SCENE_DEBUG"):
                print(f"    cloth step not converged: dt {dt * 1e3:.3f} ms blocked {info.blocked}", flush=True)
            self._arm_restore(arm0)
            self._cloth_restore(cl0)
            return None, 1
        Fo = np.array(info.obstacle_force[n_static:])
        F1 = Fo[0::2] + Fo[1::2]
        Mo = np.array(info.obstacle_moment[n_static:])
        ta = time.perf_counter()
        z1, zd1 = R.advance(tau, M, h, Q_c=Jv.T @ F1.ravel() + Qm, dt=dt)
        R.commit(z1, zd1, tau)
        self.wall["arm"] += time.perf_counter() - ta
        cen1 = R.pad_centers()
        cl_c = np.array([o.V.mean(axis=0) for o in self.cloth.obstacles[n_static:]])
        cl_c = np.array([cl_c[0:2].mean(axis=0), cl_c[2:4].mean(axis=0)])
        self._iface_err = float(np.abs(cen1 - (cen_f + (cl_c - np.array([b.mean(axis=0) for b in targets[n_static:]]).reshape(2, 2, 3).mean(axis=1)))).max())
        self.F, self.c, self.Mo = F1, cen1, Mo[0::2] + Mo[1::2]
        return info, 1

    def _try(self, k0: int, nk: int):
        """One coupled interval with the interface iteration; on failure everything is rolled back and None is returned."""
        if self.s.solver == "vbd":
            return self._try_vbd(k0, nk)
        if self.s.solver == "mujoco":
            return self._try_mj(k0, nk)
        s = self.s
        n_static = 2
        arm0, cl0 = self._arm_state(), self._cloth_state()
        Fs, cs, Ss, Ms = self.F.copy(), self.c.copy(), self.S.copy(), self.Mo.copy()
        dt = nk * s.arm_dt / self.TICKS
        for it in range(s.couple_max_iter):
            if it:
                self._arm_restore(arm0)
                self._cloth_restore(cl0)
            ta = time.perf_counter()
            self._arm_advance(k0, nk, Fs, cs, Ss, Ms)
            self.wall["arm"] += time.perf_counter() - ta
            poses = self.robot.poses()
            cen1 = self.robot.pad_centers(poses=poses)
            targets = [o.V for o in self.cloth.obstacles[:n_static]] + self.finger_boxes(self.robot.z, poses)
            tc = time.perf_counter()
            info = self.cloth.step(dt, targets, [o.V.mean(axis=0) for o in self.cloth.obstacles[:n_static]] + [cen1[0], cen1[0], cen1[1], cen1[1]])
            self.wall["cloth"] += time.perf_counter() - tc
            self.n_cloth_steps += 1
            if not info.converged:
                if os.environ.get("CLOTH_SCENE_DEBUG"):
                    print(f"    cloth step not converged: dt {dt * 1e3:.3f} ms blocked {info.blocked} "
                          f"cycles {getattr(info, 'cycles', '-')} newton {info.newton + 1}", flush=True)
                break
            Fo = np.array(info.obstacle_force[n_static:])
            F1 = Fo[0::2] + Fo[1::2]                      # force of the cloth on each finger (pad box + body box)
            F_used = (Fs.ravel() - Ss @ (cen1 - cs).ravel()).reshape(2, 3)
            err = float(np.abs(F1 - F_used).max())
            if os.environ.get("CLOTH_SCENE_DEBUG"):
                print(f"    iface {it} dt {dt * 1e3:.3f} ms err {err:.3e} F1 {np.round(F1[:, 0], 4)} used {np.round(F_used[:, 0], 4)} "
                      f"newton {info.newton + 1} gap {np.linalg.norm(cen1[0] - cen1[1]) * 1e3:.4f} mm", flush=True)
            Mo = np.array(info.obstacle_moment[n_static:])
            Fs, cs, Ms = F1, cen1, Mo[0::2] + Mo[1::2]
            if np.any(Fo):                                # joint stiffness of the two fingers (both boxes of a finger move together)
                S12 = self.cloth.condensed_tangent(list(range(n_static, n_static + 4)))
                T = np.kron(np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]), np.eye(3))
                Ss = T.T @ S12 @ T
            else:
                Ss = np.zeros((6, 6))
            iterate = (s.solver != "vbd") if s.couple_iterate is None else s.couple_iterate
            if not iterate or err <= s.couple_tol + s.couple_rel * float(np.abs(F1).max()):
                self.F, self.c, self.S, self.Mo = Fs, cs, Ss, Ms
                self._iface_err = err
                return info, it + 1
        self._arm_restore(arm0)
        self._cloth_restore(cl0)
        return None, s.couple_max_iter

    def _interval(self, k0: int, nk: int, depth: int, stats: dict):
        info, iters = self._try(k0, nk)
        stats["iface"] = max(stats["iface"], iters)
        if info is not None:
            if stats.get("E_start") is None:
                stats["E_start"] = info.E_start
            stats["E_end"] = info.E_end
            for k in ("W_drag", "W_slip", "W_obst"):
                stats[k] = stats.get(k, 0.0) + getattr(info, k)
            stats["newton"] = max(stats["newton"], info.newton + 1)
            stats["depth"] = max(stats["depth"], depth)
            stats["info"] = info
            return
        if depth >= self.s.max_cut:
            raise RuntimeError(f"coupled step not converged at t = {k0 * self.s.arm_dt / self.TICKS:.4f} s even at "
                               f"{nk * self.s.arm_dt / self.TICKS * 1e3:.3f} ms")
        half = nk // 2
        self._interval(k0, half, depth + 1, stats)
        self._interval(k0 + half, nk - half, depth + 1, stats)

    def step(self):
        """One scene step of ``h`` (cut into halves where the coupled step does not converge, module docstring)."""
        s, R = self.s, self.robot
        if s.solver == "isaac":
            st = self._step_isaac()
            self.tick += 1
            self.t = self.tick * s.h
            stats = dict(iface=1, newton=s.isaac_iters, depth=0)
            from types import SimpleNamespace
            info = SimpleNamespace(n_contacts=st.rigid_contacts, residual=0.0, force_residual=0.0, vt=st.vt_pairs, ee=st.ee_pairs,
                                   asleep=st.asleep, active=st.rigid_active)
        else:
            nk = int(round(s.h / s.arm_dt)) * self.TICKS
            stats = dict(iface=0, newton=0, depth=0, info=None, E_start=None)
            self._interval(self.tick, nk, 0, stats)
            self.tick += nk
            self.t = self.tick * s.arm_dt / self.TICKS
            info = stats["info"]
        L = self.log
        L["t"].append(self.t)
        L["z"].append(R.z.copy())
        L["zd"].append(R.zd.copy())
        L["tau"].append(R.tau.copy())
        L["F"].append(self.F.copy())
        L["M"].append(self.Mo.copy())
        L["newton"].append(stats["newton"])
        L["iface"].append(stats["iface"])
        L["cut"].append(stats["depth"])
        L["contacts"].append(info.n_contacts)
        for k in ("E_start", "E_end", "W_drag", "W_slip", "W_obst"):
            L[k].append(stats.get(k, 0.0))
        L["residual"].append(info.residual)
        L["iface_err"].append(getattr(self, "_iface_err", 0.0))
        L["pen"].append(getattr(self, "_pen", np.zeros(4)).copy())
        # mujoco: deepest overlap per geom (table, rail, finger geoms, hand; last entry self-contact), force of the cloth on the hand,
        # Newton initializer: smooth acceleration (0), previous acceleration (1), or optional external candidate (2)
        L["pen_geom"].append(getattr(self, "_pen_geom", np.zeros(8)).copy())
        L["F_hand"].append(getattr(self, "F_hand", np.zeros(3)).copy())
        L["warm_used"].append(int((getattr(info, "prof", None) or {}).get("warm_used", -1)))
        L["force_residual"].append(info.force_residual)
        L["phase"].append(self.phase_at(self.t - 1e-9).name)
        L["grip_state"].append(R.ctrl.grasp_state if R.ctrl.grip_mode == "grasp" else R.ctrl.grip_mode)
        return info

    # -------------------------------------------------------------- outputs
    def edge_strain_max(self, x=None):
        x = self.cloth.x if x is None else x
        e = self.mesh.edges
        l0 = np.linalg.norm(self.mesh.X[e[:, 1]] - self.mesh.X[e[:, 0]], axis=1)
        return float(np.max(np.abs(np.linalg.norm(x[e[:, 1]] - x[e[:, 0]], axis=1) / l0 - 1.0)))
