"""Drone hand-over with the dynamic Panda (``--arm dynamic`` of ``examples/k_drone_delivery/drone_delivery.py``).

:class:`DynamicDeliverySim` is :class:`~src.aero.delivery_scene.DroneDeliverySim` (same drone, gripper, parcel, timeline
and phase logic) with the kinematic arm replaced by our dynamic Panda (:class:`~src.robot.coupling.DynamicPanda`,
Featherstone tree, computed-torque joint control at the 1 kHz torque period, Franka torque / rate / velocity limits, the
Franka Hand as a force-limited drive). The kinematic planner of the scene (:class:`~src.aero.delivery_scene.HandoffPanda`,
IK of the planned pad midpoint) now only gives the joint reference.

**Three bodies.** The x500 with its Fin Ray gripper (flight dynamics, its own controller), the parcel (dynamic FEM, CMS-POD
ROM or the full model) and the Panda (dynamic arm). The parcel touches the drone through the two finger faces (the
finger's compliance a series layer of the parcel's penalty, the explicit tilt / cross part as before) and the Panda
through the two pads. From the squeeze on, every coupled step of ``arm_dt`` = 1 ms (the Panda's torque period, also the
flight step) is, in this order (block Gauss-Seidel between the drone and the arm-parcel pair):

1. drone: one flight step with the wrench of the parcel on the fingers from the last accepted parcel step (explicit,
   lagged one step), then the drone gripper's servo step; the drone finger faces at the new pose are fixed for the rest
   of the step (prescribed motion for the parcel);
2. arm and parcel: the interface Newton iteration of :class:`~src.grasp.dynamic_grasp.DynamicArmGraspSim` (linearly
   implicit arm step with ``Q_c = -J^T W0`` and ``K_c = J^T S J``, ``S`` the parcel's condensed interface tangent at the
   Panda pads with the drone fingers held at their new pose; the parcel's backward-Euler step with the pads at the arm's
   new pose; repeat until the end-of-step pad force matches the linearised force the arm used to ``couple_tol`` of the
   force scale; step cutting with the arm's torque held and the drone faces interpolated over the cut);
3. the accepted parcel step's contact force on the finger faces (the force of its residual, damping included) is the
   load on the drone for the next step (momentum given by the parcel is received by the drone one step later).

Implicit: the arm-parcel contact (converged interface, both sides apply the same force at acceptance, so the contact work
on the arm and on the parcel agree to the tolerance) and the finger compliance (inside the parcel's contact). Lagged: the
parcel's wrench on the drone (one step, 1 ms); the drone's explicit finger deflection (as before). The lag is stable when
``k h^2 / m`` and ``k r^2 h^2 / I`` of the drone against the finger contact are far below 4 (k from the drone-finger block of
the same condensed tangent, logged); its energy error per step ``(W^{n+1} - W^n) . dc`` is logged as the drone-side
interface work mismatch.

The Panda's gripper is the Franka Hand of the FEM grasps: grasp mode, closes at 20 mm/s (gap rate) to 2 mm from the parcel
and creeps at 4 mm/s, detects the stall itself and presses with the force command ``F_cmd`` (per finger), which ramps from
``touch_fraction`` of the target to the target (8 N, below the 70 N continuous limit) over ``force_ramp_s``; the kinematic
arm's PI law on the jaw gap is gone. The approach and the draw-back follow quintic smootherstep paths (zero velocity and
acceleration at both ends); the 1 kHz joint reference is the cubic Hermite between the 10 ms planner knots of
``DynamicArmGraspSim``. Before the squeeze the arm runs alone at 1 ms inside the 5 ms drone-parcel coupling steps (the
parcel sees the pads at the arm's actual pose).

The arm compliance under the parcel (no integral action and no load model in the computed-torque law: the parcel's weight
is a disturbance the feedback rejects, as with the FEM grasps) and the tracking errors come out of the dynamics.
"""

from __future__ import annotations

import time

import numpy as np

from ..grasp import fem_coupling as FC
from ..grasp.dynamic_carry import DynamicCarrier
from ..grasp.material_scene import smoothstep5
from ..grasp.object_physics import PhysicsStepError
from ..robot.control import HAND_FORCE_CONT
from ..robot.coupling import FINGERS
from .delivery_scene import DRAW_SPIN, DroneDeliverySim
from .dynamics import G

COUPLED_PHASES = ("squeeze", "release", "climb", "stow", "done")
N_GRIP = 4          # contact faces of the parcel that grip it: drone_left, drone_right, left, right (then the support)
ARM_FACES = (2, 3)  # the Panda pads among them


def _rotvec_scipy(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(R).as_rotvec()


def _rotvec(R: np.ndarray) -> np.ndarray:
    """Rotation vector of a rotation matrix: scipy's ``Rotation.from_matrix(R).as_rotvec()`` (Markley's quaternion, then the
    angle by atan2 with the series below 1e-3 rad), written out for one 3 x 3 matrix (the same formulas as
    ``cpp/fem/src/contact.cpp`` quat_from_matrix / rotvec_from_quat; equal to scipy to round-off, without the overhead of
    its object construction, 2026-11-16)."""
    m = np.asarray(R, float)
    m00, m01, m02 = float(m[0, 0]), float(m[0, 1]), float(m[0, 2])
    m10, m11, m12 = float(m[1, 0]), float(m[1, 1]), float(m[1, 2])
    m20, m21, m22 = float(m[2, 0]), float(m[2, 1]), float(m[2, 2])
    tr = m00 + m11 + m22
    dec = (m00, m11, m22, tr)
    choice = 0
    for i in (1, 2, 3):
        if dec[i] > dec[choice]:
            choice = i
    M = ((m00, m01, m02), (m10, m11, m12), (m20, m21, m22))
    q = [0.0, 0.0, 0.0, 0.0]
    if choice != 3:
        i = choice
        j, k = (i + 1) % 3, (i + 2) % 3
        q[i] = 1.0 - tr + 2.0 * M[i][i]
        q[j] = M[j][i] + M[i][j]
        q[k] = M[k][i] + M[i][k]
        q[3] = M[k][j] - M[j][k]
    else:
        q[0], q[1], q[2], q[3] = m21 - m12, m02 - m20, m10 - m01, 1.0 + tr
    n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) ** 0.5
    q = [x / n for x in q]
    if q[3] < 0.0:
        q = [-x for x in q]
    nv = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]) ** 0.5
    angle = 2.0 * float(np.arctan2(nv, q[3]))
    if angle <= 1e-3:
        a2 = angle * angle
        sc = 2.0 + a2 / 12.0 + 7.0 * a2 * a2 / 2880.0
    else:
        sc = angle / float(np.sin(angle / 2.0))
    return np.array([sc * q[0], sc * q[1], sc * q[2]])


def _interp_face(f0, f1, x: float):
    """Rigid face moved a fraction ``x`` of the way from ``f0`` to ``f1`` (centre linear, rotation geodesic)."""
    from ..grasp.fem_dynamic import rotation_matrix

    if x >= 1.0:
        return f1
    c = (1.0 - x) * np.asarray(f0.center, float) + x * np.asarray(f1.center, float)
    R = np.asarray(f0.R, float)
    return f1.moved(c, rotation_matrix(x * _rotvec(np.asarray(f1.R, float) @ R.T)) @ R)


def _eval_group(c, u_loc, x, group, h: float):
    """Nodal forces of the faces in ``group`` (two faces on opposite sides of the parcel) from one evaluation with all
    other faces moved out of reach, split by the nearer face plane (as ``fem_coupling._eval_pads``, which assumes the
    pads are the first faces; here the drone fingers and the Panda pads press the same two side planes, so the split
    is done within each pair, where it is exact)."""
    faces, targets = c.faces, c.targets
    try:
        c.faces = [f if j in group else FC._far(f) for j, f in enumerate(faces)]
        c.targets = [f if j in group else FC._far(f) for j, f in enumerate(targets)]
        fl, _, _ = c.evaluate_local(u_loc, 1.0, False, h=h)
    finally:
        c.faces, c.targets = faces, targets
    fl = np.asarray(fl, float).reshape(-1, 3)
    d = np.stack([np.abs((x - np.asarray(targets[k].center, float)) @ np.asarray(targets[k].normal, float))
                  for k in group])
    own = np.argmin(d, axis=0)
    blocks = (np.zeros((0, 18), np.int64), np.zeros((0, 18, 18)))
    return {k: (np.where((own == i)[:, None], fl, 0.0).reshape(-1), blocks) for i, k in enumerate(group)}


def grip_interface(obj, faces_old_world: list, faces_new_world: list, pre: dict, h: float, *, tangent: bool = True,
                   tangent_faces=ARM_FACES) -> dict:
    """:func:`~src.grasp.fem_coupling.pad_interface` for the parcel held by four faces (the drone's two fingers, then the
    Panda's two pads; the support last): the wrench of each of the four faces on the parcel over the step just taken
    (``W``, ``M`` about the face centre, ``c``: (4, 3), world) and, with ``tangent``, the condensed tangent ``S`` =
    dW_k / dc_j for ``k, j`` in ``tangent_faces`` (default the Panda pads: (6, 6)), with the other faces held at their
    end-of-step poses (their contact is in the parcel's step Jacobian). Same derivation and evaluation as
    ``pad_interface`` (contact history of the step start, per-face evaluation with the element blocks of the contact
    tangent, Schur complement through the parcel's step Jacobian ``T``); only the face order and the column subset
    differ."""
    c = obj.contact
    keys = ("anchor", "state", "gap0", "vimp", "sprev")
    post = {k: getattr(c, k) for k in keys if hasattr(c, k)}
    post_faces, post_targets = c.faces, c.targets
    Q = obj.frame_Q if getattr(obj, "floating", False) else np.eye(3)
    names = [f.name for f in post_faces]
    forces = getattr(obj.state, "forces", {})
    active = [k < N_GRIP or (forces[nm].n_active > 0 if nm in forces else True) for k, nm in enumerate(names)]
    sel = tuple(tangent_faces)
    try:
        for k in post:
            setattr(c, k, pre["contact"][k])
        c.faces = [obj._to_body(f) for f in faces_old_world]
        c.targets = [obj._to_body(f) for f in faces_new_world]
        u = np.asarray(obj._local_u(obj.z), float)
        x = c.X + u.reshape(-1, 3)
        n3 = 3 * c.n_local
        empty = (np.zeros(n3), (np.zeros((0, 18), np.int64), np.zeros((0, 18, 18))))
        if tangent:
            per = [FC._eval_face(c, u, k, h) if active[k] else empty for k in range(len(c.faces))]
        else:
            g = {**_eval_group(c, u, x, (0, 1), h), **_eval_group(c, u, x, (2, 3), h)}
            per = [g[k] for k in range(N_GRIP)]
        out = {"W": np.zeros((N_GRIP, 3)), "M": np.zeros((N_GRIP, 3)), "c": np.zeros((N_GRIP, 3)),
               "n_active": [int(a) for a in active]}
        for k in range(N_GRIP):
            fk = per[k][0].reshape(-1, 3)
            ck = np.asarray(c.targets[k].center, float)
            out["W"][k] = Q @ fk.sum(axis=0)
            out["M"][k] = Q @ np.cross(x - ck, fk).sum(axis=0)
            out["c"][k] = faces_new_world[k].center
        if not tangent:
            return out
        Gs, Hs, As = [], [], []
        for k in sel:
            d, Ke = per[k][1]
            if len(d):
                act, inv = np.unique(d.reshape(-1), return_inverse=True)
                Ke = np.asarray(Ke).reshape(-1, 18, 18)
                Gk, Hk = np.zeros((act.size, 3)), np.zeros((act.size, 3))
                np.add.at(Gk, inv, (Ke @ FC._T6).reshape(-1, 3))
                np.add.at(Hk, inv, np.einsum("ia,fij->fja", FC._T6, Ke).reshape(-1, 3))
            else:
                act, Gk, Hk = np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros((0, 3))
            Gs.append(Gk)
            Hs.append(Hk.T)
            As.append(act)
        m = len(sel)
        if not any(a.size for a in As):
            out["S"] = np.zeros((3 * m, 3 * m))
            return out
        solve, Bc = FC._object_jacobian(obj, h, [p[1] for p in per])
        if obj.reduced:
            rhs = np.concatenate([Bc[As[i]].T @ Gs[i] for i in range(m)], axis=1)
            dD = -solve(rhs)
            dU = [Bc[As[i]] @ dD for i in range(m)]
        else:
            rhs = np.zeros((obj.solid.n_dof, 3 * m))
            for i in range(m):
                rhs[Bc[As[i]], 3 * i:3 * i + 3] = Gs[i]
            sol = -solve(rhs)
            dU = [sol[Bc[As[i]]] for i in range(m)]
        S = np.zeros((3 * m, 3 * m))
        for i in range(m):
            S[3 * i:3 * i + 3] = Hs[i] @ dU[i]
            direct = np.zeros((3, 3))
            for a in range(3):
                direct[:, a] = Hs[i][:, As[i] % 3 == a].sum(axis=1)
            S[3 * i:3 * i + 3, 3 * i:3 * i + 3] -= direct
        Qb = np.kron(np.eye(m), Q)
        out["S"] = Qb @ S @ Qb.T
        return out
    finally:
        for k, v in post.items():
            setattr(c, k, v)
        c.faces, c.targets = post_faces, post_targets


class DynamicDeliverySim(DroneDeliverySim):
    """The delivery scene with the dynamic Panda (see the module docstring)."""

    arm_mode = "dynamic"

    def __init__(self, settings=None, progress=None, *, arm_dt: float = 1e-3, controller: str = "computed_torque",
                 couple_tol: float = 1e-3, couple_max_iter: int = 6, tangent_every: int = 10, max_cut_depth: int = 6,
                 touch_fraction: float = 0.1, force_ramp_s: float = 0.3, close_speed: float = 0.02,
                 creep_speed: float = 0.004, creep_margin: float = 0.002, drone_force: str = "step",
                 native_coupling: bool = False) -> None:
        super().__init__(settings, progress)
        # the parcel's side of the interface iteration in one native call per iteration (deferred commit, the wrench of the
        # four grip faces and the condensed tangent from the step's own final evaluation, see _try_native, 2026-11-16);
        # False: the Python reference (_try with grip_interface)
        self.native_coupling = bool(native_coupling)
        s = self.settings
        if getattr(self.parcel, "_adaptive", None) is not None:
            raise ValueError("the dynamic arm couples to the pure parcel ROM or the full parcel (--no-adaptive or --full): "
                             "the interface iteration rolls the parcel back, which the self-verifying ROM's twin does not follow")
        if s.grip_force > HAND_FORCE_CONT:
            raise ValueError(f"grip target {s.grip_force} N above the Franka Hand's {HAND_FORCE_CONT} N")
        self.arm_dt = float(arm_dt)
        if abs(self.n_cpl_handoff * self.arm_dt - self.dt) > 1e-12 or abs(round(s.coupling_dt / self.arm_dt) * self.arm_dt
                                                                          - s.coupling_dt) > 1e-12:
            raise ValueError("the control and coupling steps must be multiples of arm_dt")
        self.couple_tol, self.couple_max_iter = float(couple_tol), int(couple_max_iter)
        self.tangent_every, self.max_cut_depth = int(tangent_every), int(max_cut_depth)
        self.touch_fraction, self.force_ramp_s = float(touch_fraction), float(force_ramp_s)
        self.close_speed, self.creep_speed, self.creep_margin = float(close_speed), float(creep_speed), float(creep_margin)
        self.controller = controller
        # the force on the drone body in the coupled steps: "step" (default), the parcel's step force at the finger faces
        # (damping included, reciprocal); "elastic": the reported rate-independent force as DroneDeliverySim (diagnostic)
        if drone_force not in ("step", "elastic"):
            raise ValueError(drone_force)
        self.drone_force = drone_force
        # the kinematic planner gives the reference; the dynamic arm starts at its pose, at rest, holding it
        self.planner = self.robot
        self.robot = DynamicCarrier(self.planner, None, arm_dt=self.arm_dt, control_dt=self.dt, controller=controller)
        self.arm = self.robot.robot
        self.arm.ctrl.grip_mode = "position"
        self.arm.ctrl.F_grip = HAND_FORCE_CONT
        self.s_ref = self.planner.pads.joint_for_gap(self.gap_open)
        self.q_ref = self.planner.q.copy()
        self.q_ref_prev = self.q_ref.copy()
        self._knots = [self.q_ref.copy() for _ in range(4)]   # planned joints q_{n-3} .. q_n (reference one step behind)
        self.F_cmd = 0.0
        self.press_t = None
        self.touch_t = None
        self.coupled = False
        self.iface = None
        self._step_W = None        # the accepted coupled parcel step's wrench on the four grip faces (None: uncoupled)
        self._step_M = None
        self.unexpected_touch = 0
        self._n_coupled = 0
        self.dlog = {k: [] for k in ("t", "z", "zd", "tau", "q_ref", "mid_err", "F_cmd", "iters", "e_max", "P_arm", "P_obj",
                                     "P_dpar", "P_dron", "W", "S_norm", "K_s", "k_drone", "cuts", "tau_max", "sat", "guard",
                                     "rate", "substeps", "wall_arm", "wall_obj", "wall_iface", "F_drone_step",
                                     "F_drone_elastic", "grasp_state")}
        self._sat = np.zeros(7, int)
        self._guard = np.zeros(7, int)
        self._rate = np.zeros(7, int)
        self._log_dyn([], [], (0.0, 0.0, 0.0))

    # ------------------------------------------------------------ queries
    def _pad_faces(self, z) -> list:
        return self._set_robot_mu(self.planner.pads.faces(np.asarray(z[:7], float), self.planner.pads.gap(z[7])))

    def _pad_faces_dyn(self, z) -> list:
        """:meth:`_pad_faces` from the arm's own compiled forward kinematics (``DynamicPanda.poses``; the finger frames of
        ``pads.faces`` to round-off, as ``DynamicArmGraspSim._faces_world_dyn``), the native coupling's pad faces."""
        R = self.arm
        poses = R.poses(z)
        tpl = getattr(self, "_pad_tpl", None)
        if tpl is None:
            tpl = self._pad_tpl = self._pad_faces(np.asarray(z, float))
        cl = self.planner.pads.center_local
        out = []
        for k, name in enumerate(FINGERS):
            Rb, pb = R.body_pose(name, poses=poses)
            out.append(tpl[k].moved(pb + Rb @ cl, np.stack([Rb[:, 0], Rb[:, 2], -Rb[:, 1]], axis=1)))
        return self._set_robot_mu(out)

    def _native_ok(self) -> bool:
        """The native coupling applies: asked for, the parcel's native reduced step with the deferred commit."""
        if not self.native_coupling:
            return False
        acc = getattr(self.parcel, "_native", None)
        return acc is not None and hasattr(acc, "step_pending") and getattr(self.parcel, "_adaptive", None) is None

    def _committed_world(self) -> list:
        """The parcel's committed contact faces (the end poses of its last step) in the world."""
        p = self.parcel
        faces = list(p.contact.faces)
        if not getattr(p, "floating", False):
            return faces
        Q, fp, Xc = p.frame_Q, p.frame_p, p.Xc
        return [f.moved(fp + Q @ (np.asarray(f.center, float) - Xc), Q @ np.asarray(f.R, float)) for f in faces]

    def _load_cell(self) -> float:
        """As the parent (vertical force of the parcel on the drone's fingers); in the coupled steps the force of the
        accepted parcel step (the force the drone receives)."""
        W = getattr(self, "_step_W", None)
        if W is not None:
            return float(W[0, 2] + W[1, 2])
        return super()._load_cell()

    # ------------------------------------------------------------ planner
    def _robot_target(self):
        """As the parent, with the reach and the draw-back on quintic smootherstep paths (rest to rest, zero acceleration at
        both ends) and the reach starting from the reference (planner) pose."""
        s = self.settings
        t = self.t + self.dt
        pre = self.station + np.array([-s.pregrasp_back, 0.0, -s.pad_offset])
        if self.phase in ("fly in", "hover"):
            return pre, self.gap_open
        if self.phase in ("reach", "squeeze") and self.robot_touch_gap is None:
            self.grasp_p = self.state.center + np.array([0.0, 0.0, -s.pad_offset])
        if self.phase == "reach":
            if self.reach_p0 is None:
                self.reach_p0 = self.planner.mid_frame()[0]
            x = smoothstep5((t - self._t_phase["reach"]) / s.reach_s)
            return self.reach_p0 + x * (self.grasp_p - self.reach_p0), self.gap_open
        if self.phase in ("stow", "done"):
            x = smoothstep5((t - self._t_phase["stow"]) / s.stow_s)
            return self.grasp_p + x * np.asarray(s.stow_by, float), None
        return self.grasp_p, None

    def _hand(self) -> None:
        """The Franka Hand for this control step: position mode (open) until the squeeze, then the grasp mode with its own
        stall detection and the force command ramp (as DynamicArmGraspSim)."""
        s = self.settings
        c = self.arm.ctrl
        if self.phase not in COUPLED_PHASES:
            c.grip_mode = "position"
            c.F_grip = HAND_FORCE_CONT
            self.s_ref = self.planner.pads.joint_for_gap(self.gap_open)
            return
        F = self.robot_grip()
        if c.grip_mode != "grasp":
            c.grip_mode = "grasp"
            c.start_grasp()
        if c.grasp_state == "closing":
            v = self.close_speed if self.robot.gap > self.size[1] + self.creep_margin else self.creep_speed
            self.F_cmd = self.touch_fraction * s.grip_force
        else:
            if self.press_t is None:
                self.press_t = self.t
            v = self.creep_speed
            self.F_cmd = min(s.grip_force, s.grip_force * (self.touch_fraction + (1.0 - self.touch_fraction)
                                                             * (self.t - self.press_t) / self.force_ramp_s))
        c.v_grip, c.F_grip = -0.5 * v, self.F_cmd
        if self.phase == "squeeze":
            if self.press_t is not None and self.F_cmd >= s.grip_force and abs(F - s.grip_force) <= s.grip_tol * s.grip_force:
                self.squeeze_settle += self.dt
            else:
                self.squeeze_settle = 0.0

    # ------------------------------------------------------------ arm-parcel interface (one coupled step)
    def _start_coupling(self) -> None:
        self.coupled = True
        self._since_tangent = 0
        self.iface = {"W": np.zeros((2, 3)), "M": np.zeros((2, 3)), "c": self.arm.pad_centers(), "S": np.zeros((6, 6))}

    def _coupled(self, ref, dfaces1):
        R = self.arm
        w0 = time.perf_counter()
        tau, M, h = R.control(ref)
        self._w = [time.perf_counter() - w0, 0.0, 0.0]
        rec = {"iters": 0, "e_max": 0.0, "P_arm": 0.0, "P_obj": 0.0, "P_dpar": 0.0, "P_dron": 0.0, "cuts": 0,
               "substeps": 1, "depth": 0, "k_drone": np.nan}
        f0 = self._committed_world()
        st = self._interval(tau, (M, h), f0[:2], dfaces1, 0.0, 1.0, self.arm_dt, 0, rec)
        R.tau = np.asarray(tau, float).copy()
        it = self.iface
        poses = R.poses()
        cz = R.pad_centers(poses=poses)
        J = np.vstack([Jv for Jv, _ in R.jacobians(list(zip(FINGERS, cz)), poses=poses)])
        rec.update({"W": it["W"].copy(), "S_norm": float(np.abs(it["S"]).max()),
                    "K_s": float(J[:, 7] @ it["S"] @ J[:, 7]), "wall": tuple(self._w)})
        self._n_coupled += 1
        return st, tau, rec

    def _interval(self, tau, terms, df0, df1, x0: float, x1: float, H: float, depth: int, rec: dict):
        """Arm and parcel over ``H`` (the fraction ``x0`` to ``x1`` of the coupled step: the drone faces move from
        ``df0`` to ``df1`` over the whole step) with the torque held; on failure two halves (recursively)."""
        R, obj = self.arm, self.parcel
        z0, zd0, it0 = R.z.copy(), R.zd.copy(), self.iface
        t1 = time.perf_counter()
        native = self._native_ok()
        pre = FC.snapshot_light(obj) if native else FC.snapshot(obj)
        W_used, M_used = self._step_W, self._step_M
        self._w[2] += time.perf_counter() - t1
        plan_on = hasattr(obj, "substep_plan")
        if plan_on:
            obj.substep_plan = None
        dfx = [_interp_face(a, b, x1) for a, b in zip(df0, df1)]
        try:
            ok, st, part = (self._try_native if native else self._try)(tau, terms, dfx, H, pre)
        finally:
            if plan_on:
                obj.substep_plan = None
        if not ok and depth >= self.max_cut_depth:
            if "error" in part:
                raise PhysicsStepError(part["error"])
            raise PhysicsStepError(f"interface iteration not converged at the smallest cut (H = {H:.3g} s, "
                                   f"{part['iters']} iterations, |e| = {part['e_max']:.3g} N)")
        if ok:
            rec["iters"] += part["iters"]
            rec["e_max"] = max(rec["e_max"], part["e_max"])
            for k in ("P_arm", "P_obj", "P_dpar", "P_dron"):
                rec[k] += part[k]
            rec["depth"] = max(rec["depth"], depth)
            rec["substeps"] = max(rec["substeps"], int(st.info.get("substeps", 1)))
            if np.isfinite(part.get("k_drone", np.nan)):
                rec["k_drone"] = part["k_drone"]
            return st
        R.z, R.zd = z0, zd0
        (FC.restore_light if native else FC.restore)(obj, pre)
        self.iface, self._step_W, self._step_M = it0, W_used, M_used
        rec["cuts"] += 1
        rec["iters"] += part["iters"]
        xm = 0.5 * (x0 + x1)
        self._interval(tau, terms, df0, df1, x0, xm, 0.5 * H, depth + 1, rec)
        M, h = R.dyn.terms(R.z, R.zd)
        return self._interval(tau, (M, h), df0, df1, xm, x1, 0.5 * H, depth + 1, rec)

    def _try(self, tau, terms, dfaces1, H: float, pre: dict):
        """The interface Newton iteration of ``DynamicArmGraspSim._try`` with the drone finger faces held at ``dfaces1``
        (their pose at the end of the step); returns ``(converged, state, record)``."""
        R, obj = self.arm, self.parcel
        M, h = terms
        w0 = time.perf_counter()
        poses = R.poses()
        c0 = R.pad_centers(poses=poses)
        jac = R.jacobians(list(zip(FINGERS, c0)), poses=poses)
        J = np.vstack([Jv for Jv, _ in jac])
        Jw = [Jw_ for _, Jw_ in jac]
        it = self.iface
        W_lin, S = it["W"].reshape(-1), it["S"]
        c_lin = c0.reshape(-1) + H * (J @ R.zd)
        Mom = it["M"]
        faces0 = self._committed_world()
        sup = faces0[-1]
        obj.dt = H
        self._w[0] += time.perf_counter() - w0
        n_it, e_max, new, st = 0, np.inf, None, None
        scale = max(self.settings.grip_force, self.weight)
        k_drone = np.nan
        for n_it in range(1, self.couple_max_iter + 1):
            t1 = time.perf_counter()
            W0 = W_lin + S @ (c0.reshape(-1) - c_lin)
            Q_c = -(J.T @ W0) - sum(Jw[k].T @ Mom[k] for k in range(2))
            K_c = J.T @ S @ J
            z1, zd1 = R.advance(tau, M, h, Q_c, K_c, dt=H)
            faces1 = list(dfaces1) + self._pad_faces(z1) + [sup]
            self._w[0] += time.perf_counter() - t1
            t1 = time.perf_counter()
            if n_it > 1:
                FC.restore(obj, pre)
            try:
                st = obj.step(faces1[:-1], None)
            except PhysicsStepError as e:
                self._w[1] += time.perf_counter() - t1
                FC.restore(obj, pre)
                return False, None, {"iters": n_it, "e_max": np.inf, "error": str(e)}
            if hasattr(obj, "substep_plan"):
                obj.substep_plan = obj.last_plan
            self._w[1] += time.perf_counter() - t1
            t1 = time.perf_counter()
            fresh = (n_it > 1 or self.tangent_every <= 1 or self._since_tangent + 1 >= self.tangent_every
                     or H != self.arm_dt or not it.get("tangent_ok", False))
            new = grip_interface(obj, faces0, faces1, pre, H, tangent=fresh,
                                 tangent_faces=(0, 1, 2, 3) if (fresh and n_it == 1) else ARM_FACES)
            if fresh and new["S"].shape[0] == 12:   # diagnostic: the drone fingers' block (the lagged side)
                Sd = new["S"][:6, :6]
                k_drone = float(np.abs(np.linalg.eigvals(0.5 * (Sd + Sd.T))).max())
                new["S"] = new["S"][6:, 6:]
            if not fresh:
                if new["n_active"] != it.get("n_active"):
                    new = grip_interface(obj, faces0, faces1, pre, H, tangent=True)
                    fresh = True
                else:
                    new["S"] = it["S"]
            new["tangent_ok"] = H == self.arm_dt
            self._since_tangent = 0 if fresh else self._since_tangent + 1
            self._w[2] += time.perf_counter() - t1
            c1 = new["c"][2:4].reshape(-1)
            W_used = W0 + S @ (J @ (z1 - R.z))
            e = new["W"][2:4].reshape(-1) - W0 - S @ (c1 - c0.reshape(-1))
            e_max = float(np.abs(e).max())
            if e_max <= self.couple_tol * scale:
                break
            W_lin, c_lin, S = new["W"][2:4].reshape(-1), c1, new["S"]   # (pad moments lagged one step, as DynamicArmGraspSim)
        if e_max > self.couple_tol * scale:
            FC.restore(obj, pre)
            return False, st, {"iters": n_it, "e_max": e_max}
        dz = z1 - R.z
        P_arm = float(W_used @ (J @ dz)) + float(sum(Mom[k] @ (Jw[k] @ dz) for k in range(2)))
        dth = [Jw[k] @ dz for k in range(2)]
        P_obj = float(new["W"][2:4].reshape(-1) @ (c1 - c0.reshape(-1))) + float(sum(new["M"][2 + k] @ dth[k] for k in range(2)))
        # drone fingers: work of the step's force on the parcel against the work of the (lagged) force the drone's flight
        # step used, both over the finger faces' motion of the step
        P_dpar = P_dron = 0.0
        Wd_used = self._step_W
        Md_used = self._step_M
        for k in range(2):
            dc = np.asarray(faces1[k].center, float) - np.asarray(faces0[k].center, float)
            dq = _rotvec(np.asarray(faces1[k].R, float) @ np.asarray(faces0[k].R, float).T)
            P_dpar += float(new["W"][k] @ dc + new["M"][k] @ dq)
            if Wd_used is not None:
                P_dron += float(Wd_used[k] @ dc + Md_used[k] @ dq)
        R.z, R.zd = np.asarray(z1, float).copy(), np.asarray(zd1, float).copy()
        self.iface = {k: new[k] if k in ("n_active", "tangent_ok", "S") else new[k][2:4].copy() for k in
                      ("W", "M", "c", "S", "n_active", "tangent_ok")}
        self._step_W, self._step_M = new["W"].copy(), new["M"].copy()
        self._faces_step = faces1
        return True, st, {"iters": n_it, "e_max": e_max, "P_arm": P_arm, "P_obj": P_obj, "P_dpar": P_dpar,
                          "P_dron": P_dron, "k_drone": k_drone}

    def _try_native(self, tau, terms, dfaces1, H: float, pre: dict):
        """:meth:`_try` with the parcel's side native (as ``DynamicArmGraspSim._try_native``): every interface iteration is
        one deferred parcel step (``ReducedAccelerator.step_pending`` with the four grip faces as its first faces) whose
        final evaluation gives the wrench of the drone fingers and the Panda pads over the step (the contact force of the
        step residual at the end state with the step-start history, the quantities of :func:`grip_interface`) and, when
        asked, the condensed tangent of the four faces (the pads' block is the arm's tangent, the drone fingers' block the
        diagnostic ``k_drone`` in the first iteration, as in :meth:`_try`); the step is committed only when the iteration is
        accepted. A step of several substeps is committed and evaluated by the Python :func:`grip_interface` from the start
        history (rolled back in place if it iterates). Same iteration, tolerance and tangent refresh rule as :meth:`_try`;
        the faces in touch that trigger a refresh are those of the end state."""
        R, obj = self.arm, self.parcel
        acc = obj._native
        M, h = terms
        w0 = time.perf_counter()
        poses = R.poses()
        c0 = R.pad_centers(poses=poses)
        jac = R.jacobians(list(zip(FINGERS, c0)), poses=poses)
        J = np.vstack([Jv for Jv, _ in jac])
        Jw = [Jw_ for _, Jw_ in jac]
        it = self.iface
        W_lin, S = it["W"].reshape(-1), it["S"]
        c_lin = c0.reshape(-1) + H * (J @ R.zd)
        Mom = it["M"]
        faces0 = self._committed_world()
        sup = faces0[-1]
        obj.dt = H
        self._w[0] += time.perf_counter() - w0
        n_it, e_max, new, st = 0, np.inf, None, None
        scale = max(self.settings.grip_force, self.weight)
        k_drone = np.nan
        committed, hist0 = False, None
        c0f = c0.reshape(-1)
        for n_it in range(1, self.couple_max_iter + 1):
            t1 = time.perf_counter()
            W0 = W_lin + S @ (c0f - c_lin)
            Q_c = -(J.T @ W0) - (Jw[0].T @ Mom[0] + Jw[1].T @ Mom[1])
            K_c = J.T @ S @ J
            z1, zd1 = R.advance(tau, M, h, Q_c, K_c, dt=H)
            faces1 = list(dfaces1) + self._pad_faces_dyn(z1) + [sup]
            self._w[0] += time.perf_counter() - t1
            t1 = time.perf_counter()
            if committed:   # (a multi-substep step of the last iteration was committed)
                FC.restore_light(obj, pre, hist0)
                committed = False
            fresh = (n_it > 1 or self.tangent_every <= 1 or self._since_tangent + 1 >= self.tangent_every
                     or H != self.arm_dt or not it.get("tangent_ok", False))
            out = acc.step_pending(faces1[:-1], None, n_pads=N_GRIP, tangent=fresh)
            obj.substep_plan = obj.last_plan
            if out["status"] != 0:
                acc.discard()
                self._w[1] += time.perf_counter() - t1
                return False, None, {"iters": n_it, "e_max": np.inf, "error": out["message"]}
            self._w[1] += time.perf_counter() - t1
            t1 = time.perf_counter()
            if out["single"]:
                na = [1] * N_GRIP + [int(x > 0) for x in out["n_active_faces"][N_GRIP:]]
                new = {"W": np.asarray(out["W"], float), "M": np.asarray(out["M"], float),
                       "c": np.array([f.center for f in faces1[:N_GRIP]], float), "n_active": na}
                if not fresh and na != it.get("n_active"):   # the faces in touch changed: the tangent of this step
                    S4 = acc.interface_tangent(N_GRIP)
                    fresh = True
                else:
                    S4 = out["S"] if fresh else None
                if fresh:
                    if n_it == 1:   # diagnostic: the drone fingers' block (the lagged side), as _try
                        Sd = S4[:6, :6]
                        k_drone = float(np.abs(np.linalg.eigvals(0.5 * (Sd + Sd.T))).max())
                    new["S"] = np.ascontiguousarray(S4[6:, 6:])
                else:
                    new["S"] = it["S"]
            else:   # several substeps: commit, then the Python interface from the start history
                hist0 = acc.start_history()
                st = acc.accept()
                committed = True
                hpre = {"contact": hist0}
                new = grip_interface(obj, faces0, faces1, hpre, H, tangent=fresh,
                                     tangent_faces=(0, 1, 2, 3) if (fresh and n_it == 1) else ARM_FACES)
                if fresh and new["S"].shape[0] == 12:
                    Sd = new["S"][:6, :6]
                    k_drone = float(np.abs(np.linalg.eigvals(0.5 * (Sd + Sd.T))).max())
                    new["S"] = new["S"][6:, 6:]
                if not fresh:
                    if new["n_active"] != it.get("n_active"):
                        new = grip_interface(obj, faces0, faces1, hpre, H, tangent=True)
                        fresh = True
                    else:
                        new["S"] = it["S"]
            new["tangent_ok"] = H == self.arm_dt
            self._since_tangent = 0 if fresh else self._since_tangent + 1
            self._w[2] += time.perf_counter() - t1
            c1 = new["c"][2:4].reshape(-1)
            W_used = W0 + S @ (J @ (z1 - R.z))
            e = new["W"][2:4].reshape(-1) - W0 - S @ (c1 - c0f)
            e_max = float(np.abs(e).max())
            if e_max <= self.couple_tol * scale:
                break
            if not committed and n_it < self.couple_max_iter:
                acc.discard()
            W_lin, c_lin, S = new["W"][2:4].reshape(-1), c1, new["S"]
        if e_max > self.couple_tol * scale:
            if committed:
                FC.restore_light(obj, pre, hist0)
            else:
                acc.discard()
            return False, None, {"iters": n_it, "e_max": e_max}
        t1 = time.perf_counter()
        if not committed:
            st = acc.accept()
        self._w[1] += time.perf_counter() - t1
        dz = z1 - R.z
        P_arm = float(W_used @ (J @ dz)) + float(sum(Mom[k] @ (Jw[k] @ dz) for k in range(2)))
        dth = [Jw[k] @ dz for k in range(2)]
        P_obj = float(new["W"][2:4].reshape(-1) @ (c1 - c0f)) + float(sum(new["M"][2 + k] @ dth[k] for k in range(2)))
        P_dpar = P_dron = 0.0
        Wd_used = self._step_W
        Md_used = self._step_M
        for k in range(2):
            dc = np.asarray(faces1[k].center, float) - np.asarray(faces0[k].center, float)
            dq = _rotvec(np.asarray(faces1[k].R, float) @ np.asarray(faces0[k].R, float).T)
            P_dpar += float(new["W"][k] @ dc + new["M"][k] @ dq)
            if Wd_used is not None:
                P_dron += float(Wd_used[k] @ dc + Md_used[k] @ dq)
        R.z, R.zd = np.asarray(z1, float).copy(), np.asarray(zd1, float).copy()
        self.iface = {k: new[k] if k in ("n_active", "tangent_ok", "S") else new[k][2:4].copy() for k in
                      ("W", "M", "c", "S", "n_active", "tangent_ok")}
        self._step_W, self._step_M = new["W"].copy(), new["M"].copy()
        self._faces_step = faces1
        return True, st, {"iters": n_it, "e_max": e_max, "P_arm": P_arm, "P_obj": P_obj, "P_dpar": P_dpar,
                          "P_dron": P_dron, "k_drone": k_drone}

    # ------------------------------------------------------------ control step
    def step(self) -> None:
        if self.done:
            return
        t0 = time.perf_counter()
        s = self.settings
        g = self.gripper
        t = self.t
        # ---- scene logic (as DroneDeliverySim.step)
        if self.phase == "squeeze" and self.hold_t0 is None and self.squeeze_settle >= 0.3:
            self.hold_t0 = t
        if self.phase == "fly in" and t >= self.ends["fly in"] - 1e-9:
            self._set_phase("hover")
        elif self.phase == "hover" and t >= self.ends["hover"] - 1e-9:
            self._set_phase("reach")
        elif self.phase == "reach" and t >= self.ends["reach"] - 1e-9:
            self._set_phase("squeeze")
        elif self.phase == "squeeze" and self.hold_t0 is not None and t >= self.hold_t0 + s.hold_s - 1e-9:
            self._set_phase("release")
            g.open()
            self.release_z = float(self.fv.state.p[2])
        elif self.phase == "release" and t >= self._t_phase["release"] + s.release_s - 1e-9:
            self._set_phase("climb")
            self.climb_p0 = self.fv.state.p.copy()
        elif self.phase == "climb" and t >= self._t_phase["climb"] + s.climb_s - 1e-9:
            self._set_phase("stow")
        elif self.phase == "stow" and t >= self._t_phase["stow"] + max(s.stow_s, s.leave_s) - 1e-9:
            self._set_phase("done")
            self.t_end = self.t + s.end_s
        # ---- references for this control step: planned joints (IK of the planned pad midpoint), the hand
        p_rob, _ = self._robot_target()
        self.planner.track(p_rob, self.R_grasp)
        self.q_ref = self.planner.q.copy()
        self._hand()
        if not self.coupled and self.phase in COUPLED_PHASES:
            self._start_coupling()
        # 1 kHz reference: the cubic Hermite of DynamicCarrier.reference (central-difference knot velocities, exact for a
        # constant acceleration, so the acceleration is continuous at the knots up to O(jerk h)), between the knots
        # q_{n-2} and q_{n-1}: the plan, which aims at the parcel where it is now and so cannot look ahead, is followed one
        # control step (10 ms) late. (DynamicArmGraspSim's backward secants turn a constant acceleration a into a
        # sawtooth between 4a and -2a with a jump 6a at every knot; here that drove libfranka's 1000 N m/s torque-rate
        # limit in 129 control steps of the reach: seen, 2026-11-15 l.)
        self._knots = self._knots[1:] + [self.q_ref.copy()]
        kn = self._knots
        h_c = self.dt
        q_a, q_b = kn[1].copy(), kn[2].copy()
        v_a, v_b = (kn[2] - kn[0]) / (2.0 * h_c), (kn[3] - kn[1]) / (2.0 * h_c)
        self.q_ref = q_b
        n_sub = int(round(self.dt / self.arm_dt))

        def ref(k):   # cubic Hermite between the knots, at the start of arm period k
            y = k / n_sub
            y2, y3 = y * y, y * y * y
            return ((2 * y3 - 3 * y2 + 1) * q_a + (y3 - 2 * y2 + y) * h_c * v_a + (3 * y2 - 2 * y3) * q_b + (y3 - y2) * h_c * v_b,
                    ((6 * y2 - 6 * y) * (q_a - q_b) / h_c + (3 * y2 - 4 * y + 1) * v_a + (3 * y2 - 2 * y) * v_b),
                    ((12 * y - 6) * (q_a - q_b) / h_c ** 2 + ((6 * y - 4) * v_a + (6 * y - 2) * v_b) / h_c),
                    self.s_ref, 0.0)

        self.n_cpl = self.n_cpl_handoff if self.coupled else self.n_cpl_free
        self.h = self.dt / self.n_cpl
        n_arm = int(round(self.h / self.arm_dt))
        recs, taus = [], []
        w_arm = w_obj = w_if = 0.0
        k = 0
        touched = False
        try:
            for j in range(self.n_cpl):
                F_ext, M_ext = g.wrench(self.fv.state.T())
                self._fly(F_ext, M_ext)
                g.servo_step(self.h, g.grip_force())
                T1 = self.fv.state.T()
                if self.coupled:
                    # the parcel's largest deformation is read (logged) once per control step, from the last coupled step
                    self.parcel.report_deformation = j == self.n_cpl - 1
                    st, tau, rec = self._coupled(ref(k), g.faces(T1))
                    k += 1
                    taus.append(tau)
                    recs.append(rec)
                    self._count_limits()
                    w_arm, w_obj, w_if = w_arm + rec["wall"][0], w_obj + rec["wall"][1], w_if + rec["wall"][2]
                    self.state = st
                    # the drone's load for the next step: the finger deflection (explicit part, quasi-static) from the
                    # parcel's elastic contact force as in DroneDeliverySim (a rate-dependent force in this explicit loop
                    # through a massless face is unstable at 1 ms: seen, the damping force grew 5x per step); the force
                    # on the drone body the parcel's step force (damping included: what the parcel received)
                    f = st.forces
                    g.update_deflection(T1, {+1: f["drone_left"].force, -1: f["drone_right"].force},
                                        self._cops(self._faces_step))
                    if self.drone_force == "step":
                        for side, kf in ((+1, 0), (-1, 1)):
                            g.force[side] = -self._step_W[kf].copy()
                else:
                    t1 = time.perf_counter()
                    for _ in range(n_arm):
                        R = self.arm
                        tau, M, h = R.control(ref(k))
                        z1, zd1 = R.advance(tau, M, h)
                        R.commit(z1, zd1, tau)
                        taus.append(tau)
                        self._count_limits()
                        k += 1
                    w_arm += time.perf_counter() - t1
                    t1 = time.perf_counter()
                    st = self._parcel_step(T1, None)   # pads at the arm's actual pose
                    w_obj += time.perf_counter() - t1
                    if st.forces["left"].normal > 0 or st.forces["right"].normal > 0:
                        touched = True   # couple from the next control step on (as DynamicArmGraspSim)
                a = self.h / max(s.load_tau, self.h)
                m_load = max(self._load_cell(), 0.0) / G
                if self.phase == "squeeze":
                    m_load = self.payload_est
                elif self.phase == "release":
                    m_load = min(m_load, self.payload_est)
                self.payload_est += a * (m_load - self.payload_est)
                self.ctl.extra_mass = self.payload_est
        except PhysicsStepError as e:
            self.failed = f"{self.phase} at t = {self.t:.2f} s: {e}"
            self.message = self.failed
        finally:
            self.parcel.report_deformation = True
        if touched and not self.coupled:
            self.unexpected_touch += 1
            self._start_coupling()
        self.q_ref_prev = q_b
        self.t += self.dt
        if self.phase == "squeeze" and self.robot_touch_gap is None and self.robot_grip() > 0.0:
            self.robot_touch_gap = self.robot.gap
            self.touch_t = self.t
        self.angles += np.minimum(self.fv.motors.omega, DRAW_SPIN) * self.dt
        self._record(time.perf_counter() - t0)
        self._log_dyn(taus, recs, (w_arm, w_obj, w_if))

    def _count_limits(self) -> None:
        c = self.arm.ctrl
        self._sat += c.saturated
        self._guard += c.vel_guard
        self._rate += getattr(c, "rate_limited", np.zeros(7, bool))

    def _log_dyn(self, taus, recs, walls) -> None:
        L = self.dlog
        R = self.arm
        L["t"].append(self.t)
        L["z"].append(R.z.copy())
        L["zd"].append(R.zd.copy())
        L["tau"].append(R.tau.copy())
        L["q_ref"].append(self.q_ref.copy())
        L["mid_err"].append(self.planner.mid_frame(R.q)[0] - self.planner.mid_frame(self.q_ref)[0])
        L["F_cmd"].append(self.F_cmd)
        L["tau_max"].append(np.abs(np.asarray(taus)).max(axis=0) if len(taus) else np.abs(R.tau))
        L["sat"].append(self._sat.copy())
        L["guard"].append(self._guard.copy())
        L["rate"].append(self._rate.copy())
        L["iters"].append([r["iters"] for r in recs])
        L["e_max"].append(max([r["e_max"] for r in recs], default=0.0))
        for key in ("P_arm", "P_obj", "P_dpar", "P_dron"):
            L[key].append([r[key] for r in recs])
        L["W"].append(recs[-1]["W"] if recs else np.zeros((2, 3)))
        L["S_norm"].append(recs[-1]["S_norm"] if recs else 0.0)
        L["K_s"].append(max([r["K_s"] for r in recs], default=0.0))
        kd = [r["k_drone"] for r in recs if np.isfinite(r["k_drone"])]
        L["k_drone"].append(max(kd) if kd else np.nan)
        L["cuts"].append([r["cuts"] for r in recs])
        L["substeps"].append(max([r["substeps"] for r in recs], default=1))
        L["wall_arm"].append(walls[0])
        L["wall_obj"].append(walls[1])
        L["wall_iface"].append(walls[2])
        f = self.state.forces
        L["F_drone_step"].append((self._step_W[0] + self._step_W[1]).copy() if self._step_W is not None else np.full(3, np.nan))
        L["F_drone_elastic"].append((f["drone_left"].force + f["drone_right"].force).copy())
        L["grasp_state"].append(1 if R.ctrl.grip_mode == "grasp" and R.ctrl.grasp_state == "pressing" else 0)

    def dyn_arrays(self) -> dict:
        L = self.dlog
        out = {k: np.asarray(L[k]) for k in ("t", "z", "zd", "tau", "q_ref", "mid_err", "F_cmd", "e_max", "W", "S_norm",
                                             "K_s", "k_drone", "tau_max", "sat", "guard", "rate", "substeps", "wall_arm",
                                             "wall_obj", "wall_iface", "F_drone_step", "F_drone_elastic", "grasp_state")}
        for key in ("P_arm", "P_obj", "P_dpar", "P_dron"):
            out[key] = np.concatenate([np.asarray(p, float) for p in L[key]]) if L[key] else np.zeros(0)
        out["iters"] = np.concatenate([np.asarray(p, int) for p in L["iters"]]) if L["iters"] else np.zeros(0, int)
        out["cuts"] = np.concatenate([np.asarray(p, int) for p in L["cuts"]]) if L["cuts"] else np.zeros(0, int)
        return out

    def describe(self) -> dict:
        d = super().describe()
        d["model"] = d["model"].replace("rigid Panda pads", "dynamic Panda (computed torque, 1 kHz) with rigid pads, "
                                        "two-way coupled to the parcel by the interface Newton iteration")
        d["arm"] = {"mode": "dynamic", "arm_dt_s": self.arm_dt, "controller": self.controller, "couple_tol_rel": self.couple_tol,
                    "couple_max_iter": self.couple_max_iter, "tangent_every": self.tangent_every,
                    "max_cut_depth": self.max_cut_depth, "touch_fraction": self.touch_fraction, "drone_force": self.drone_force,
                    "force_ramp_s": self.force_ramp_s}
        return d


def delivery_dynamic_summary(sim: DynamicDeliverySim) -> dict:
    """Result fields of the dynamic arm in the hand-over: tracking, torques and limits, the hand, the arm-parcel interface
    (iterations, mismatch, contact work on both sides), the drone-parcel interface (work of the lagged force against the
    parcel's step force, explicit-stability numbers), the arm's sag and compliance under the parcel, wall split."""
    from ..robot.control import PANDA_QD_MAX, PANDA_TAU_MAX
    from ..robot.franka_limits import robot_limits_summary

    D = sim.dyn_arrays()
    L = sim.arrays()
    ph = np.asarray(L["phase"])
    t = np.asarray(L["t"])
    e = np.linalg.norm(D["mid_err"][1:], axis=1)
    ez = D["mid_err"][1:, 2]
    by_phase = {p: {"pad_mid_err_max_mm": 1e3 * float(e[ph == p].max()),
                    "pad_mid_err_rms_mm": 1e3 * float(np.sqrt(np.mean(e[ph == p] ** 2))),
                    "pad_mid_err_z_mean_mm": 1e3 * float(ez[ph == p].mean())} for p in dict.fromkeys(ph)}
    tau_peak = D["tau_max"][:, :7].max(axis=0)
    dP = D["P_arm"] - D["P_obj"]
    Pabs = np.abs(D["P_obj"])
    loaded = Pabs > 1e-3 * max(Pabs.max(initial=0.0), 1e-300)
    dPd = D["P_dron"] - D["P_dpar"]
    Pd = np.abs(D["P_dpar"])
    out = {"arm_dt": sim.arm_dt, "controller": sim.controller, "couple_tol_rel": sim.couple_tol,
           "pad_mid_err_max_mm": 1e3 * float(e.max()), "pad_mid_err_rms_mm": 1e3 * float(np.sqrt(np.mean(e ** 2))),
           "pad_mid_err_by_phase": by_phase,
           "joint_err_max_rad": np.abs(D["q_ref"][1:] - D["z"][1:, :7]).max(axis=0).tolist(),
           "tau_peak_Nm": tau_peak.tolist(), "tau_peak_over_limit": (tau_peak / PANDA_TAU_MAX).tolist(),
           "steps_saturated": D["sat"][-1].tolist(), "steps_velocity_guard": D["guard"][-1].tolist(),
           "steps_torque_rate_limited": D["rate"][-1].tolist(),
           "qd_peak_over_limit": (np.abs(D["zd"][:, :7]).max(axis=0) / PANDA_QD_MAX).tolist(),
           "finger_force_cmd_peak_N": float(D["F_cmd"].max()), "hand_force_limit_N": HAND_FORCE_CONT,
           "touch_t": sim.touch_t, "press_t": sim.press_t, "unexpected_touch_steps": sim.unexpected_touch,
           "coupled_steps": int(D["P_arm"].size),
           "interface_iterations_mean": float(D["iters"].mean()) if D["iters"].size else 0.0,
           "interface_iterations_max": int(D["iters"].max(initial=0)), "steps_with_iterations": int((D["iters"] > 1).sum()),
           "step_cuts": int(D["cuts"].sum()), "interface_force_mismatch_max_N": float(D["e_max"].max()),
           "work_arm_on_parcel_J": float(D["P_arm"].sum()), "work_received_by_parcel_J": float(D["P_obj"].sum()),
           "work_abs_parcel_J": float(Pabs.sum()),
           "work_mismatch_per_step_max_J": float(np.abs(dP).max(initial=0.0)),
           "work_mismatch_per_step_max_rel": float((np.abs(dP[loaded]) / Pabs[loaded]).max(initial=0.0)),
           "work_mismatch_total_rel": float(np.abs(dP).sum() / max(Pabs.sum(), 1e-300)),
           "drone_work_by_parcel_step_force_J": float(D["P_dpar"].sum()),
           "drone_work_by_lagged_force_J": float(D["P_dron"].sum()),
           "drone_work_abs_J": float(Pd.sum()),
           "drone_work_mismatch_total_abs_J": float(np.abs(dPd).sum()),
           "drone_work_mismatch_total_rel": float(np.abs(dPd).sum() / max(Pd.sum(), 1e-300)),
           "drone_work_mismatch_net_J": float(dPd.sum()),
           "object_substeps_max": int(D["substeps"].max(initial=1)),
           "wall_arm_s": float(D["wall_arm"].sum()), "wall_parcel_s": float(D["wall_obj"].sum()),
           "wall_interface_s": float(D["wall_iface"].sum()),
           "franka_limits": robot_limits_summary(sim.arm)}
    # explicit stability of the lagged drone side: k h^2 / m and k r^2 h^2 / I_min with k the largest stiffness of the
    # drone fingers' condensed block (r: finger face centre to the drone's centre of mass)
    kd = D["k_drone"][np.isfinite(D["k_drone"])]
    if kd.size:
        k = float(kd.max())
        m = float(sim.fv.mass)
        I_min = float(np.linalg.eigvalsh(sim.fv.I).min())
        r = float(np.linalg.norm(sim.gripper.faces(sim.fv.state.T())[0].center - sim.fv.state.p))
        h = sim.arm_dt
        out["drone_finger_stiffness_max_N_m"] = k
        out["drone_explicit_k_h2_over_m"] = k * h * h / m
        out["drone_explicit_k_r2_h2_over_I"] = k * r * r * h * h / I_min
    # the step force on the drone against the reported (elastic) force: what the drone receives in addition (damping)
    hand = np.isin(ph, ["squeeze", "release"])
    Fs, Fe = D["F_drone_step"][1:], D["F_drone_elastic"][1:]
    ok = hand & np.all(np.isfinite(Fs), axis=1)
    if ok.any():
        out["drone_step_minus_elastic_force_max_N"] = float(np.abs(Fs[ok] - Fe[ok]).max())
    # sag under the parcel: vertical pad-midpoint error (actual - reference) at the end of the hold (drone and robot
    # share) and at the end of the release (the robot carries all), against the vertical load the robot carries
    Fr = np.asarray(L["F_robot"])[:, 2]
    wnd = 0.2
    rel = ph == "release"
    sq = ph == "squeeze"
    if rel.any() and sq.any():
        t_rel = t[rel][0]
        a = sq & (t > t_rel - wnd)
        b = rel & (t > t[rel][-1] - wnd)
        dz = float(ez[b].mean() - ez[a].mean())
        dF = float(Fr[b].mean() - Fr[a].mean())
        out["sag"] = {"pad_mid_err_z_end_hold_mm": 1e3 * float(ez[a].mean()),
                      "pad_mid_err_z_end_release_mm": 1e3 * float(ez[b].mean()),
                      "robot_vertical_load_end_hold_N": float(Fr[a].mean()),
                      "robot_vertical_load_end_release_N": float(Fr[b].mean()),
                      "sag_handoff_mm": -1e3 * dz, "compliance_m_per_N": float(-dz / dF) if abs(dF) > 1e-6 else None,
                      "stiffness_N_per_m": float(-dF / dz) if abs(dz) > 1e-12 else None,
                      "pad_mid_err_z_before_touch_mm": 1e3 * float(ez[ph == "reach"][-20:].mean()) if (ph == "reach").any() else None}
    return out
