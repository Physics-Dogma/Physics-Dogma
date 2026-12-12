"""Coupling of the dynamic Panda to the Isaac Sim / PhysX surface deformable (``--solver isaac`` of the cloth scene).

PhysX solves rigid-cloth contacts inside its TGS sub-step loop and writes the contact impulses to the articulation links
(``solveRigidClothContact`` -> ``rigidDeltaVel`` -> ``accumulateRigidDeltas`` -> ``PxgArticulationCore::pushImpulse``); the
contact's unit response uses the link's spatial response matrix of the step start (``prepareRigidDbContact``,
``articulation.spatialResponseMatrixW``), and the articulation integrates its positions after the cloth in every sub-step
(``stepArticulation``). Our arm is not a PhysX articulation but the project's DynamicPanda (Featherstone dynamics,
computed-torque control, semi-implicit Euler with the joint damping implicit). The closest equivalent, used here:

* each finger (pad box and finger-body box) is one "link" (body 0: left finger, 1: right finger);
* the response of a link to a spatial impulse is ``W = [Jv; Jw] A^-1 [Jv; Jw]^T`` with ``A = M + dt_sub D`` of the arm at the
  step start (the arm's exact one-sub-step response, mass and implicit joint damping), J the 6 x 8 Jacobian of the finger
  origin;
* the arm is sub-stepped with the cloth: in every sub-step its free velocity update (our controller's torque, Coriolis,
  gravity, damping: DynamicPanda's own step) comes first (PhysX: the articulation's internal constraints), then the cloth
  sub-step with the contacts, whose impulses change the arm's velocity by ``A^-1 J^T P`` (pushImpulse), then the arm's
  position update ``q += dt_sub qd`` (stepArticulation); the velocity iteration applies its impulses to the velocity only;
* the joint position limits are hard, as in a PhysX articulation (the finger slide stops at 0, the pads' faces then 0.08 mm
  into each other);
* the arm's torque controller runs at the sub-step rate (Isaac's step 1/60 s with 16 position iterations: 1.042 ms, i.e.
  960 Hz instead of Franka's 1 kHz), the torque held over the sub-step.
"""

from __future__ import annotations

import numpy as np

from ..robot.coupling import FINGERS


def rotvec(R: np.ndarray) -> np.ndarray:
    c = np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0)
    th = np.arccos(c)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return 0.5 * w if th < 1e-9 else w * (th / (2.0 * np.sin(th)))


class PandaArmCoupling:
    """The DynamicPanda seen by the PhysX cloth solver as a two-link articulation (the fingers)."""

    n_bodies = 2

    def __init__(self, scene):
        self.sc = scene                     # ClothScene (robot, reference trajectory, gripper commands)
        self.R = scene.robot
        self.t = 0.0
        self.F = np.zeros((2, 3))           # force of the cloth on each finger, mean over the last step [N]
        self.Mo = np.zeros((2, 3))          # its moment about the finger origin [N m]
        self._imp = np.zeros((2, 6))
        self.lo, self.hi = scene.robot.joint_limits()
        self.limit_hits = 0

    # -------------------------------------------------------------------------------------------- PhysX side
    def begin_step(self, dt, n):
        R = self.R
        self.dt, self.dts = dt, dt / n
        poses = R.poses()
        self.p0, self.R0, self.W = [], [], []
        M, _ = R.dyn.terms(R.z, R.zd)
        A = M + self.dts * R.dyn.D
        Ainv = np.linalg.inv(A)
        for name in FINGERS:
            Rb, pb = R.body_pose(name, poses=poses)
            Jv, Jw = R.dyn.point_jacobian(R.z, name, pb, poses)
            J = np.vstack([Jv, Jw])
            self.p0.append(pb.copy())
            self.R0.append(Rb.copy())
            self.W.append(J @ Ainv @ J.T)
        self._imp[:] = 0
        self._state()

    def body_pose0(self, b):
        return self.R0[b], self.p0[b]

    def response(self, b):
        return self.W[b]

    def pen_bias_clamp(self, b):
        return -3.4e38                      # PxArticulationLink max depenetration velocity default: PX_MAX_F32

    def _state(self):
        R = self.R
        poses = R.poses()
        self._J, self._st = [], []
        for b, name in enumerate(FINGERS):
            Rb, pb = R.body_pose(name, poses=poses)
            Jv, Jw = R.dyn.point_jacobian(R.z, name, pb, poses)
            self._J.append((Jv, Jw))
            self._st.append((Jv @ R.zd, Jw @ R.zd, pb - self.p0[b], rotvec(Rb @ self.R0[b].T)))

    def body_state(self, b):
        return self._st[b]

    def substep_velocity(self, dts):
        """The arm's free velocity update of the sub-step (controller torque held over it)."""
        sc, R = self.sc, self.R
        r = sc.ref(self.t)
        s_d, sd_d = sc.gripper(self.t)
        tau, M, h = R.control((r[0], r[1], r[2], s_d, sd_d))
        self._tau = tau
        _, zd1 = R.advance(tau, M, h, dt=dts)
        self._A = M + dts * R.dyn.D
        R.zd = zd1
        self._state()

    def apply_impulses(self, imp: dict):
        """pushImpulse: the contact impulses (linear, angular about the finger origin) change the arm's velocity."""
        R = self.R
        Q = np.zeros(8)
        for b, P in imp.items():
            Jv, Jw = self._J[b]
            Q += Jv.T @ P[:3] + Jw.T @ P[3:]
            self._imp[b] += P
        R.zd = R.zd + np.linalg.solve(self._A, Q)
        self._state()

    def substep_integrate(self, dts):
        """stepArticulation; the joint position limits are hard (a PhysX articulation enforces them in its solver, zero
        restitution): a joint that would cross its limit in this sub-step gets the velocity that ends on it."""
        R = self.R
        zd = R.zd.copy()
        z1 = R.z + dts * zd
        lo_hit, hi_hit = z1 < self.lo, z1 > self.hi
        if lo_hit.any() or hi_hit.any():
            zd[lo_hit] = (self.lo[lo_hit] - R.z[lo_hit]) / dts
            zd[hi_hit] = (self.hi[hi_hit] - R.z[hi_hit]) / dts
            self.limit_hits += 1
            R.zd = zd
        R.commit(R.z + dts * R.zd, R.zd, self._tau)
        self.t += dts
        self._state()

    def end_step(self):
        # the impulses on the fingers are the cloth's impulses on the arm: mean force over the step
        self.F = self._imp[:, :3] / self.dt
        self.Mo = self._imp[:, 3:] / self.dt


class FreeBodyCoupling:
    """A free rigid body (PhysX rigid dynamic: velocity integrated per step with gravity once per step, positions per
    sub-step, contact impulses on the velocity) for the validation against Isaac Sim (tests, validate_isaac.py)."""

    n_bodies = 1

    def __init__(self, mass, inertia, p, R=None, gravity=(0.0, 0.0, -9.80665)):
        self.m = float(mass)
        self.I = np.asarray(inertia, float)
        self.p = np.asarray(p, float).copy()
        self.R = np.eye(3) if R is None else np.asarray(R, float).copy()
        self.v = np.zeros(3)
        self.w = np.zeros(3)
        self.g = np.asarray(gravity, float)

    def begin_step(self, dt, n):
        self.v = self.v + self.g * dt
        self.p0, self.R0 = self.p.copy(), self.R.copy()
        Iw = self.R @ self.I @ self.R.T
        self.W = np.zeros((6, 6))
        self.W[:3, :3] = np.eye(3) / self.m
        self.W[3:, 3:] = np.linalg.inv(Iw)

    def body_pose0(self, b):
        return self.R0, self.p0

    def response(self, b):
        return self.W

    def pen_bias_clamp(self, b):
        return -5.0                         # PxRigidBody max depenetration velocity in Isaac (physxRigidBody default 5 m/s)

    def body_state(self, b):
        return self.v.copy(), self.w.copy(), self.p - self.p0, rotvec(self.R @ self.R0.T)

    def substep_velocity(self, dts):
        pass

    def apply_impulses(self, imp):
        P = imp[0]
        self.v = self.v + self.W[:3, :3] @ P[:3]
        self.w = self.w + self.W[3:, 3:] @ P[3:]

    def substep_integrate(self, dts):
        self.p = self.p + dts * self.v
        th = np.linalg.norm(self.w) * dts
        if th > 0:
            k = self.w / np.linalg.norm(self.w)
            K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            self.R = (np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K) @ self.R

    def end_step(self):
        pass
