"""The dynamic Panda two-way coupled to the rod engine (thread and hair examples).

**Arm.** :class:`~src.robot.coupling.DynamicPanda` (our Featherstone model, 7 joints and the coupled finger slide),
computed-torque control at the 1 kHz torque period with the Panda's torque, torque-rate and velocity limits
(:mod:`src.robot.control`). The joint reference is planned before the run (not part of the physics): Cartesian
keyframes of the pad midpoint (minimum-jerk between keyframes, optional added oscillations), solved by damped
least-squares IK every 10 ms with a warm start, interpolated by a C2 cubic spline (``JointTrajectory``) and evaluated
with its first and second derivatives at every torque period. The reference is checked against Franka's joint
position, velocity, acceleration and jerk limits (:func:`~src.robot.franka_limits.robot_limits_summary`).

**Coupling through contact (thread: the pads pinch the rod).** Each finger pad is a rigid rounded box of the rod
engine attached to its finger body. One coupled step of 1 ms follows the linearly implicit staggered scheme of
:mod:`src.grasp.dynamic_grasp` with an interface iteration:

1. the arm step with the pad forces linearised about the last rod solution, ``F(c) = F* - S (c - c*)`` (``c`` the
   pad box centres, ``S = -dF/dc`` the rod's condensed stiffness of the pad translations,
   :meth:`~src.rod.system.RodSystem.condensed_stiffness`): generalised force ``Q_c = sum J_v^T F(c0) + J_w^T T*`` and
   tangent ``K_c = sum J_v^T S J_v`` (semi-implicit Euler of the arm, ``DynamicPanda.advance``);
2. the rod step (implicit Euler, Newton) with the pads at the arm's new pose;
3. the check: the rod's pad force at the end of the step ``F1`` against the linearised force the arm used,
   ``e = F1 - F(c1)``; above ``tol`` the rod is rolled back, the linearisation moves to ``(c1, F1)`` with a new ``S``
   and both steps are repeated. At acceptance both sides used the same force to the tolerance. Pad moments use the
   last rod solution of the iteration.

**Coupling through a clamp (hair: the tress clamp is held in the hand).** The clamp is a rigid payload of the hand's
tree body (:func:`~src.robot.dynamics.with_payload`; the controller's model includes it, as
``franka::Robot::setLoad``); the fibres' roots follow the clamp. The force of the fibres on the clamp (the reaction of
the clamped degrees of freedom) acts on the hand as the generalised force of the next arm step (explicit, lagged by
one step). This is stable and accurate here because the fibres are light: the condensed stiffness of the roots over a
1 ms step is of the order of the hair's mass over dt^2 (tens of N/m), against the arm's effective mass over dt^2
(about 1e6 N/m); the ratio, about 1e-4, is the size of the error of the lag.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..grasp.panda_pads import PandaPads
from ..robot.control import JointTrajectory
from ..robot.coupling import FINGERS, DynamicPanda
from ..robot.panda import Q_READY, PandaArm
from .forces import RigidBox

R_DOWN = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])   # hand axes: x = -X, y = Y (jaws), z = -Z (approach)
PAD_T = 2.0e-3            # [m] thickness of the pad box behind its face (only the face and its rounded rim are touched)
PAD_ROUND = 1.0e-3        # [m] rounding of the pad rim (ASSUMPTION)


def rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def min_jerk(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s ** 3 * (10 - 15 * s + 6 * s * s)


@dataclass
class Keyframe:
    t: float
    p: np.ndarray            # pad midpoint [m]
    yaw: float = 0.0         # rotation of the hand about the vertical [rad]


@dataclass
class CartesianPlan:
    """Pad-midpoint keyframes (minimum jerk between consecutive ones) plus an optional added displacement ``extra(t)``."""

    keys: list
    extra: object = None

    def pose(self, t: float):
        ks = self.keys
        if t <= ks[0].t:
            k0 = k1 = ks[0]
            s = 0.0
        elif t >= ks[-1].t:
            k0 = k1 = ks[-1]
            s = 0.0
        else:
            i = max(i for i in range(len(ks) - 1) if ks[i].t <= t)
            k0, k1 = ks[i], ks[i + 1]
            s = min_jerk((t - k0.t) / (k1.t - k0.t))
        p = (1 - s) * np.asarray(k0.p, float) + s * np.asarray(k1.p, float)
        yaw = (1 - s) * k0.yaw + s * k1.yaw
        if self.extra is not None:
            p = p + np.asarray(self.extra(t), float)
        return p, rot_z(yaw) @ R_DOWN


def pad_midpoint_offset() -> float:
    """Distance of the pad-face centres' midpoint from the hand origin along the hand's approach axis."""
    pads = PandaPads()
    R = DynamicPanda(Q_READY, 0.01, pad_center_local=pads.center_local)
    Rh, ph = R.body_pose("hand")
    mid = R.pad_centers().mean(axis=0)
    return float((Rh.T @ (mid - ph))[2])


def plan_reference(plan: CartesianPlan, t_end: float, q_seed=Q_READY, dt_ik: float = 0.01, tol: float = 1e-6):
    """Joint reference (``JointTrajectory``) tracking the plan's pad-midpoint pose; IK every ``dt_ik`` with a warm start.
    Returns the trajectory, the sample times, joints and the largest IK pose error."""
    from ..grasp.arm import make_T, pose_error
    from ..robot.panda import R_HAND_EE

    arm = PandaArm(ee_offset=pad_midpoint_offset())
    ts = np.arange(0.0, t_end + 1e-9, dt_ik)
    Q = []
    q = np.asarray(q_seed, float).copy()
    err_max = 0.0
    for k, t in enumerate(ts):
        p, Rh = plan.pose(t)
        T = make_T(Rh @ R_HAND_EE, p)
        if k == 0:
            q, _ = arm.solve(T, q, n_iter=400, tol=tol)
        for _ in range(60):
            e = np.linalg.norm(pose_error(arm.fk(q), T))
            if e < tol:
                break
            q, e = arm.ik_step(q, T, damping=1e-6, max_dq=0.05, q_pref=Q_READY, null_gain=0.0, rot_weight=1.0)
        err_max = max(err_max, float(np.linalg.norm(pose_error(arm.fk(q), T))))
        Q.append(q.copy())
    Q = np.array(Q)
    return JointTrajectory(ts, Q), ts, Q, err_max


def pad_box(pads: PandaPads, k_line: float, mu: float, name: str, nu: float = 0.0) -> RigidBox:
    half = np.array([pads.half[0], 0.5 * PAD_T, pads.half[1]])
    return RigidBox(c=np.zeros(3), R=np.eye(3), half=half, rounding=PAD_ROUND, k_line=k_line, mu=mu, name=name, nu=nu)


def pad_poses(robot: DynamicPanda, pads: PandaPads, z=None):
    """World (centre, R) of the two pad boxes: the face at the finger's pad centre, the box behind it (finger +y)."""
    poses = robot.poses(z)
    out = []
    for name in FINGERS:
        Rf, pf = robot.body_pose(name, z, poses=poses)
        c_local = pads.center_local + np.array([0.0, 0.5 * PAD_T, 0.0])
        out.append((pf + Rf @ c_local, Rf))
    return out


@dataclass
class CouplingStats:
    iters: list = field(default_factory=list)
    err: list = field(default_factory=list)


class PadCoupler:
    """Interface iteration between the arm and the rod system through the two pad boxes (see the module docstring)."""

    def __init__(self, robot: DynamicPanda, rods, pads: PandaPads, body_ids, *, tol_rel: float = 1e-3, tol_abs: float = 1e-4,
                 max_iter: int = 8) -> None:
        self.robot, self.rods, self.pads = robot, rods, pads
        self.bodies = list(body_ids)
        self.tol_rel, self.tol_abs, self.max_iter = tol_rel, tol_abs, max_iter
        self.F = np.zeros((2, 3))       # rod force on each pad at the last accepted step (box centre)
        self.T = np.zeros((2, 3))
        self.S = np.zeros((6, 6))
        self.stats = CouplingStats()

    def _set_pads(self, z) -> list:
        ps = pad_poses(self.robot, self.pads, z)
        for b, (c, R) in zip(self.bodies, ps):
            self.rods.bodies[b].set_pose(c, R)
        return ps

    def step(self, tau, M, h, dt) -> dict:
        """One coupled step of ``dt`` (the arm's torque period); commits the arm and the rods."""
        R = self.robot
        z0 = R.z.copy()
        ps0 = pad_poses(R, self.pads, z0)
        c0 = np.concatenate([c for c, _ in ps0])
        jac = R.jacobians([(name, c) for name, (c, _) in zip(FINGERS, ps0)])
        Jv = np.vstack([j[0] for j in jac])                 # (6, 8)
        s0 = self.rods.get_state()
        Fs, cs, S, Ts = self.F.ravel().copy(), c0.copy(), self.S.copy(), self.T.copy()
        err = 0.0
        for it in range(1, self.max_iter + 1):
            if np.any(Fs != 0.0) or np.any(S != 0.0):
                F_at_c0 = Fs + S @ (cs - c0)
                Q = Jv.T @ F_at_c0 + sum(j[1].T @ Ts[k] for k, j in enumerate(jac))
                z1, zd1 = R.advance(tau, M, h, np.asarray(Q, float) * np.ones(8), Jv.T @ S @ Jv)
            else:
                z1, zd1 = R.advance(tau, M, h)
            ps1 = self._set_pads(z1)
            c1 = np.concatenate([c for c, _ in ps1])
            info = self.rods.step(dt)
            F1 = np.concatenate([info["body_F"][b] for b in self.bodies])
            T1 = np.array([info["body_T"][b] for b in self.bodies])
            e = F1 - (Fs - S @ (c1 - cs))
            tol = self.tol_rel * max(np.abs(F1).max(), np.abs(Fs).max()) + self.tol_abs
            err = float(np.abs(e).max())
            if err <= tol:
                break
            if it == self.max_iter:
                raise RuntimeError(f"pad interface did not converge at t = {self.rods.t:.4f} s (error {err:.3e} N)")
            S = self.rods.condensed_stiffness(self.bodies)
            Fs, cs, Ts = F1, c1, T1
            self.rods.set_state(s0)
        self.F, self.T = F1.reshape(2, 3), T1
        self.S = self.rods.condensed_stiffness(self.bodies) if np.any(F1 != 0.0) else np.zeros((6, 6))
        R.commit(z1, zd1, tau)
        self.stats.iters.append(it)
        self.stats.err.append(err)
        info["coupling_iters"] = it
        info["coupling_err"] = err
        return info
