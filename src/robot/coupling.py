"""The dynamic Panda as one partner of a coupled simulation (Phase 2 of the own arm dynamics).

:class:`DynamicPanda` holds the state ``(z, zd)`` of :class:`~src.robot.dynamics.PandaDynamics` (7 joints and the
coupled finger slide ``s``), the joint controller of :mod:`src.robot.control` and the geometry the other physics
needs: the world poses of the finger pads and of the hand, and the Jacobians that map world forces on points of the
fingers or the hand to generalised forces. One coupled step of ``dt`` is

1. :meth:`control`: the controller torque from the measured state and the reference (computed torque with the
   model of the robot alone, ``M`` and ``h`` without the contact loads: the contact forces are disturbances the
   feedback rejects, as on the real robot; the gripper is a force-limited drive);
2. :meth:`advance`: one semi-implicit Euler step of the arm with the generalised contact force ``Q_c`` (explicit
   part) and the coupling tangent ``K_c`` (implicit part, the ``K`` hook of
   :meth:`~src.robot.dynamics.ArticulatedBody.step`), i.e. the contact force linearised about the last
   solution of the other physics, ``Q(z1) = Q_c - K_c (z1 - z0)``;

the other physics then takes the same step with the bodies at the new pose (:mod:`src.grasp.dynamic_grasp` for
the FEM objects, :mod:`src.grasp.liquid_scene` / :mod:`src.grasp.granular_scene` for LBM and MPM). No physics
engine is used.

Phase 3 (opt-in, :meth:`DynamicPanda.enable_contact`): rigid-rigid contact (links, hand and pads against the table,
free rigid bodies such as a cup, self-collision of non-adjacent links) and the joint position limits, by the
Moreau-Jean time stepping of :mod:`src.robot.nonsmooth`; the advance then is one step of that scheme with the same
``Q_c`` / ``K_c`` (the FEM interface tangent enters the Delassus operator through ``W = M + h D + h^2 K_c``). Without
it, or with no contact active, :meth:`advance` is the Phase 2 step unchanged.
"""

from __future__ import annotations

import numpy as np

from .control import PandaJointController
from .dynamics import PandaDynamics, TreeModel

FINGERS = ("left_finger", "right_finger")


class DynamicPanda:
    """Dynamic Panda arm + gripper (see the module docstring).

    ``q0``: start joints (7), ``s0``: start finger slide (each finger) [m]; ``tree``: a tree with a payload (e.g.
    :func:`~src.robot.dynamics.with_payload`); ``mode``: controller mode of
    :class:`~src.robot.control.PandaJointController`."""

    def __init__(self, q0, s0: float, *, dt: float = 1e-3, mode: str = "computed_torque",
                 tree: TreeModel | None = None, backend: str = "numba", pad_center_local=None,
                 ctrl_tree: TreeModel | None = None) -> None:
        self.dyn = PandaDynamics(tree=tree, backend=backend)
        # the controller's model of the robot (e.g. with the load of a held object, as franka::Robot::setLoad) when it
        # differs from the plant (a floating cup is its own body in the plant); None: the plant's own terms
        self.ctrl_dyn = None if ctrl_tree is None else PandaDynamics(tree=ctrl_tree, backend=backend)
        self.world = None       # Phase 3: RigidWorld (enable_contact)
        self.pending = None
        self.ctrl = PandaJointController(mode=mode)
        self.dt = float(dt)
        self.z = np.concatenate([np.asarray(q0, float).reshape(7), [float(s0)]])
        self.zd = np.zeros(8)
        self.pad_center_local = None if pad_center_local is None else np.asarray(pad_center_local, float)
        M, h = (self.dyn if self.ctrl_dyn is None else self.ctrl_dyn).terms(self.z, self.zd)
        self.ctrl.reset(h[:7] + (self.dyn.D @ self.zd)[:7])  # the robot holds its start pose
        # the joint reference and the measured joints of every torque period, for the check against Franka's published
        # position, velocity, acceleration and jerk limits (src/robot/franka_limits.py, robot_limits_summary)
        self.cmd_log = []
        self.tau = np.zeros(8)
        self.tau[:7] = h[:7]

    # ------------------------------------------------------------ state
    @property
    def q(self) -> np.ndarray:
        return self.z[:7].copy()

    @property
    def s(self) -> float:
        return float(self.z[7])

    def poses(self, z=None):
        return self.dyn.poses(self.z if z is None else z)

    def body_pose(self, name: str, z=None, poses=None) -> tuple[np.ndarray, np.ndarray]:
        """World rotation and origin of the description body ``name`` (e.g. ``hand``, ``left_finger``)."""
        Rw, pw = self.poses(z) if poses is None else poses
        host, R, p = self.dyn.tree.attach[name]
        return Rw[host] @ R, Rw[host] @ p + pw[host]

    def pad_centers(self, z=None, poses=None) -> np.ndarray:
        """(2, 3) world centres of the left and right pad faces (``pad_center_local`` in the finger frame)."""
        poses = self.poses(z) if poses is None else poses
        out = []
        for name in FINGERS:
            R, p = self.body_pose(name, poses=poses)
            out.append(p + R @ self.pad_center_local)
        return np.asarray(out)

    def jacobians(self, points: list[tuple[str, np.ndarray]], z=None, poses=None) -> list[tuple[np.ndarray, np.ndarray]]:
        """``(J_v, J_w)`` of each ``(body name, world point)``."""
        z = self.z if z is None else z
        poses = self.poses(z) if poses is None else poses
        return [self.dyn.point_jacobian(z, name, x, poses) for name, x in points]

    @staticmethod
    def generalized_force(jac, forces, torques=None) -> np.ndarray:
        """``Q = sum_k J_v,k^T F_k + J_w,k^T T_k`` (world forces ``F_k`` at the Jacobians' points, couples ``T_k``)."""
        Q = 0.0
        for k, (Jv, Jw) in enumerate(jac):
            Q = Q + Jv.T @ np.asarray(forces[k], float)
            if torques is not None:
                Q = Q + Jw.T @ np.asarray(torques[k], float)
        return np.asarray(Q, float) * np.ones(8)

    # ------------------------------------------------------------ one step
    def control(self, ref):
        """Controller torque (8,) for the reference ``ref = (q_d, qd_d, qdd_d, s_d, sd_d)`` from the state; returns
        ``(tau, M, h)`` with the model terms of the robot alone (no contact loads)."""
        M, h = self.dyn.terms(self.z, self.zd)
        self.cmd_log.append(np.concatenate([np.asarray(ref[0], float)[:7], self.z[:7]]))   # reference, measured
        if self.ctrl_dyn is None:
            tau = self.ctrl(self.z, self.zd, ref, M, h, self.dyn.D, self.dt)
        else:
            Mc, hc = self.ctrl_dyn.terms(self.z, self.zd)
            tau = self.ctrl(self.z, self.zd, ref, Mc, hc, self.dyn.D, self.dt)
        return tau, M, h

    def advance(self, tau, M, h, Q_c=None, K_c=None, dt: float | None = None, body_loads=None):
        """New ``(z1, zd1)`` (not committed) of one step with the generalised contact force ``Q_c`` (8,) at the
        start and its tangent ``K_c`` (8, 8), ``Q(z1) = Q_c - K_c (z1 - z0)``. ``dt``: a sub-step of the torque period
        (step cutting; the torque ``tau`` is held, as the zero-order hold of the 1 kHz interface); default ``self.dt``."""
        h_ext = h if Q_c is None else h - Q_c
        if self.world is None:
            return self.dyn.step(self.z, self.zd, tau, self.dt if dt is None else dt, K=K_c, terms=(M, h_ext))
        res = self.world.step(self.z, self.zd, tau, self.dt if dt is None else dt, terms=(M, h_ext), K=K_c,
                              body_loads=body_loads)
        self.pending = res
        return res.z1, res.zd1

    def commit(self, z1, zd1, tau) -> None:
        self.z, self.zd, self.tau = np.asarray(z1, float).copy(), np.asarray(zd1, float).copy(), np.asarray(tau, float).copy()
        if self.world is not None and self.pending is not None:
            self.world.commit(self.pending)
            self.last = self.pending
            self.pending = None

    # ------------------------------------------------------------ Phase 3: rigid contact and joint limits
    def joint_limits(self) -> tuple[np.ndarray, np.ndarray]:
        """Position limits in the coordinates ``z`` (the coupled finger slide: the tighter of the two finger ranges)."""
        t, G = self.dyn.tree, self.dyn.G
        lo, hi = np.full(self.dyn.n, -np.inf), np.full(self.dyn.n, np.inf)
        for j in range(self.dyn.n):
            rows = np.nonzero(G[:, j])[0]
            lo[j] = max(t.q_min[r] for r in rows)
            hi[j] = min(t.q_max[r] for r in rows)
        return lo, hi

    def enable_contact(self, *, static=(), bodies=(), materials=None, limits: bool = True, self_collision: bool = True,
                       arm_body_exclude=(), arm_static: bool = True, extra_geoms=(), **kw):
        """Switch on the Moreau-Jean contact of :mod:`src.robot.nonsmooth`: the Panda's collision geometry
        (:mod:`src.robot.panda_collision`) against the ``static`` geoms (world frame; the base is not checked against
        them, it stands on the table) and the free ``bodies``, self-collision of non-adjacent links, joint limits.
        ``extra_geoms``: ``(description body, Geom in that body's frame)`` added to the arm (e.g. the plates of a cup
        welded to the hand); they meet the static geoms and the bodies, not the arm's own geoms."""
        from .nonsmooth import RigidWorld
        from .panda_collision import panda_geoms, self_collision_pairs

        geoms = panda_geoms(self.dyn)
        pairs = self_collision_pairs(self.dyn, geoms) if self_collision else []
        for body, g in extra_geoms:
            host, Rb, pb = self.dyn.tree.attach[body]
            geoms.append((host, type(g)(g.kind, g.size, Rb @ g.R, Rb @ g.p + pb, g.material, f"{body}:{g.name}")))
        base = [i for i, (b, _) in enumerate(geoms) if b < 0 or not arm_static]   # arm_static False: no arm-table contact
        self.world = RigidWorld(arm=self.dyn, arm_geoms=geoms, self_pairs=pairs, arm_static_exclude=base,
                                static=static, bodies=bodies, materials=materials,
                                limits=self.joint_limits() if limits else None, gravity=self.dyn.tree.gravity,
                                arm_body_exclude=arm_body_exclude, **kw)
        self.geoms = geoms
        return self.world
