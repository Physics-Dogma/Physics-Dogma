"""The dynamic Panda carrying a rigid container through a fluid or granular material (LBM, MPM): opt-in
``arm="dynamic"`` of :class:`~src.grasp.liquid_scene.LiquidCarrySim` and :class:`~src.grasp.granular_scene.GranularSim`.

**Container.** In the kinematic scenes the cup is a set of kinematic plates placed every control step at the pose
the pads hold it in; it has no mass. Here the cup is a rigid body attached to the hand: its plates (glass, density
``GLASS_DENSITY``) are merged into the hand's tree body (link 7 + hand) with the parallel-axis rule
(:func:`~src.robot.dynamics.with_payload`), at the pose of the grasp at the start. The grip on the cup (rigid pads
on rigid glass) is rigid-rigid contact, not modelled in this phase: the cup is welded to the hand and the fingers
hold their opening (position mode of the gripper at the cup's width). The controller's model includes the cup (as
``franka::Robot::setLoad`` does), not the liquid or the sand.

**Coupling (explicit, momentum exchange).** The arm steps at ``arm_dt`` (1 ms) with the joint controller tracking
the scene's planned joints (IK of the planned pad trajectory, interpolated over the control step). Per arm step:

1. the arm step with the mean wrench of the material on the bodies over the previous arm step (lagged one step);
2. the material advances over the same interval with every collider moving from its pose at the step start to its
   pose at the step end (the actual arm), so the fluid / particles see the bodies where the arm puts them;
3. the boundary impulse summed over the material's substeps (momentum exchange: LBM
   ``obstacle_forces`` x time, MPM ``collider_forces`` x time) divided by the arm step is the mean wrench for the
   next arm step; the impulse is conserved (what the material gives, the arm receives, one step later).

The material is light against the arm (50 g of water, 77 g of sand against the hand + cup + arm inertia) and the
coupling has no stiffness, so the explicit exchange is stable (added-mass ratio well below 1); the interface work
of the lag is logged (``P_arm`` vs ``P_mat``).
"""

from __future__ import annotations

import numpy as np

from ..robot.coupling import DynamicPanda
from ..robot.dynamics import panda_tree, with_payload

GLASS_DENSITY = 2500.0  # [kg/m^3] soda-lime glass (the cup is drawn as glass)


def box_inertia(m: float, half) -> np.ndarray:
    a, b, c = 2.0 * np.asarray(half, float)
    return m / 12.0 * np.diag([b * b + c * c, a * a + c * c, a * a + b * b])


def container_payload(container, c_world, R_world, R_host, p_host, density: float = GLASS_DENSITY):
    """Mass, centre of mass and inertia about it (host body frame) of the container's plates at the world pose
    ``(c_world, R_world)``, the host body at ``(R_host, p_host)``."""
    m_tot, mc, parts = 0.0, np.zeros(3), []
    for _, cc, RR, h in container.world_parts(c_world, R_world):
        m = density * float(np.prod(2.0 * np.asarray(h, float)))
        x = R_host.T @ (cc - p_host)
        I = R_host.T @ RR @ box_inertia(m, h) @ RR.T @ R_host
        parts.append((m, x, I))
        m_tot += m
        mc += m * x
    com = mc / m_tot
    I_tot = np.zeros((3, 3))
    for m, x, I in parts:
        d = x - com
        I_tot += I + m * (d @ d * np.eye(3) - np.outer(d, d))
    return m_tot, com, I_tot


class DynamicCarrier:
    """Dynamic arm with the same queries as :class:`~src.grasp.material_scene.ScriptedPanda` (``q``, ``gap``,
    ``finger_joint``, ``mid_frame``, ``finger_frames``, ``pad_normals``) for the actual state; the planner (a
    ScriptedPanda) gives the reference joints."""

    floating = False   # the cup welded to the hand (Phase 2); FloatingCupCarrier: a free body held by friction

    def __init__(self, planner, container=None, *, arm_dt: float = 1e-3, control_dt: float = 0.01,
                 controller: str = "computed_torque", density: float = GLASS_DENSITY, contents=None) -> None:
        self.planner = planner
        self.arm, self.pads = planner.arm, planner.pads
        self.n_sub = int(round(control_dt / arm_dt))
        if abs(self.n_sub * arm_dt - control_dt) > 1e-12:
            raise ValueError("the control step must be a multiple of arm_dt")
        self.arm_dt, self.control_dt = float(arm_dt), float(control_dt)
        q0, s0 = planner.q.copy(), planner.finger_joint
        tree = panda_tree()
        self.payload = None
        if container is not None:
            probe = DynamicPanda(q0, s0, tree=tree)
            host = probe.dyn.body_index("hand")
            Rw, pw = probe.poses()
            c, R = container.pose_from_pads(*planner.mid_frame(q0))
            m, com, I = container_payload(container, c, R, Rw[host], pw[host], density)
            tree = with_payload(tree, host, m, com, I)
            self.payload = {"mass": m, "com_host": com.tolist(), "inertia_host": I.tolist(), "density": density}
            self._cup_start = (c, R, Rw[host], pw[host])
        ctrl_tree = None
        if contents is not None and container is not None:   # the controller's load model holds the contents too
            ctrl_tree = with_payload(tree, host, *_contents_payload(contents, c, R, Rw[host], pw[host]))
            self.payload["contents_in_controller_kg"] = float(contents[0])
        self.robot = DynamicPanda(q0, s0, dt=arm_dt, mode=controller, tree=tree, pad_center_local=self.pads.center_local,
                                  ctrl_tree=ctrl_tree)
        self.robot.ctrl.grip_mode = "position"
        self.s_hold = float(s0)
        self.q_ref_prev = q0.copy()     # planned joints at the start of the control step
        self.q_ref_prev2 = q0.copy()    # ... one control step before
        self._q_next = None             # planned joints one control step ahead (see targets)
        self._seg = None

    def enable_rigid_contact(self, container, *, arm_table: bool, table_z: float = 0.0, materials=None) -> None:
        """Phase 3 contact for the welded cup: joint limits, self-collision, the cup's plates as geometry of the hand
        (glass) and, with ``arm_table``, the arm (and the welded cup) against the table plane."""
        from ..robot.collision import Geom
        from ..robot.nonsmooth import Materials

        c, R, Rh, ph = self._cup_start
        plates = [("hand", Geom("box", h, Rh.T @ R, Rh.T @ (c + R @ cl - ph), "glass", f"cup:{n}"))
                  for n, cl, h in container.parts()]
        host = self.robot.dyn.body_index("hand")
        # the attach frame of "hand" in its tree body: the plates were placed in the tree body's frame above
        _, Ra, pa = self.robot.dyn.tree.attach["hand"]
        plates = [("hand", Geom(g.kind, g.size, Ra.T @ g.R, Ra.T @ (g.p - pa), g.material, g.name)) for _, g in plates]
        static = [Geom("plane", (), np.eye(3), [0.0, 0.0, table_z], "table", "table")] if arm_table else []
        self.robot.enable_contact(static=static, arm_static=arm_table, extra_geoms=plates,
                                  materials=Materials(dict(CUP_MATERIALS if materials is None else materials)))
        del host

    # ------------------------------------------------------------ queries (actual state)
    @property
    def q(self) -> np.ndarray:
        return self.robot.q

    @property
    def gap(self) -> float:
        return self.pads.gap(self.robot.z[7])

    @property
    def finger_joint(self) -> float:
        return float(self.robot.z[7])

    def mid_frame(self, q=None):
        return self.planner.mid_frame(self.q if q is None else q)

    def finger_frames(self, q=None, gap=None) -> dict:
        return self.planner.finger_frames(self.q if q is None else q, self.gap if gap is None else gap)

    def pad_normals(self, q=None, gap=None) -> dict:
        return self.planner.pad_normals(self.q if q is None else q, self.gap if gap is None else gap)

    # ------------------------------------------------------------ one arm step
    def targets(self, plan, t1: float):
        """Planned joints at the end of this control step and one step later, ``plan(t)`` = IK of the scene's
        planned pad pose at ``t`` (the scenes script the motion, so the planner can look one step ahead)."""
        q1 = plan(t1) if self._q_next is None else self._q_next
        q2 = plan(t1 + self.control_dt)
        self._q_next = q2
        h = self.control_dt
        qa, qb = self.q_ref_prev, q1
        self._seg = (qa, qb, (qb - self.q_ref_prev2) / (2.0 * h), (q2 - qa) / (2.0 * h))
        return q1

    def reference(self, k: int, q_target) -> tuple:
        """Joint reference (position, velocity, acceleration) of substep ``k`` of the control step: cubic Hermite
        between the planned joints at the step's ends with central-difference velocities (C1 in time, the acceleration
        fed forward to the computed-torque controller); without :meth:`targets`, linear towards ``q_target``."""
        h, x = self.control_dt, k / self.n_sub
        if self._seg is None:
            qa, qb = self.q_ref_prev, np.asarray(q_target, float)
            return (qa + x * (qb - qa), (qb - qa) / h, np.zeros(7), self.s_hold, 0.0)
        qa, qb, va, vb = self._seg
        x2, x3 = x * x, x * x * x
        q = (2 * x3 - 3 * x2 + 1) * qa + (x3 - 2 * x2 + x) * h * va + (-2 * x3 + 3 * x2) * qb + (x3 - x2) * h * vb
        qd = ((6 * x2 - 6 * x) * qa + (3 * x2 - 4 * x + 1) * h * va + (-6 * x2 + 6 * x) * qb + (3 * x2 - 2 * x) * h * vb) / h
        qdd = ((12 * x - 6) * qa + (6 * x - 4) * h * va + (-12 * x + 6) * qb + (6 * x - 2) * h * vb) / (h * h)
        return (q, qd, qdd, self.s_hold, 0.0)

    def step(self, ref, loads) -> tuple[np.ndarray, np.ndarray]:
        """One arm step with the explicit loads ``[(body, world force, world point, world torque)]`` (the material on
        the robot); returns the state before and after ``(z0, zd0), (z1, zd1)`` and the generalised load force."""
        R = self.robot
        z0, zd0 = R.z.copy(), R.zd.copy()
        tau, M, h = R.control(ref)
        Q = np.zeros(8)
        if loads:
            poses = R.poses()
            jac = R.jacobians([(b, x) for b, _, x, _ in loads], poses=poses)
            Q = R.generalized_force(jac, [F for _, F, _, _ in loads], [T for _, _, _, T in loads])
        z1, zd1 = R.advance(tau, M, h, Q)
        R.commit(z1, zd1, tau)
        if R.world is not None and getattr(R, "last", None) is not None:   # Phase 3: contact forces of the welded arm
            W, res = R.world, R.last
            L = self.__dict__.setdefault("rc_log", {"table_N": [], "other_N": [], "limit_active": [], "residual": []})
            tab = sum(c_["P"][0] for c_ in res.contacts if W.pairs[c_["pair"]][2].name == "table") / self.arm_dt
            L["table_N"].append(float(tab))
            L["other_N"].append(float(sum(c_["P"][0] for c_ in res.contacts) / self.arm_dt - tab))
            L["limit_active"].append(float(max([l_["P"] / self.arm_dt for l_ in res.limits], default=0.0)))
            L["residual"].append(float(res.residual))
            R.last = None
        c = R.ctrl
        self.hits = getattr(self, "hits", {"rate": np.zeros(7, int), "velocity_guard": np.zeros(7, int),
                                           "torque": np.zeros(7, int)})
        self.hits["rate"] += c.rate_limited
        self.hits["velocity_guard"] += c.vel_guard
        self.hits["torque"] += c.saturated
        return (z0, zd0), (z1, zd1), Q, tau

    def point_velocity(self, body: str, x, z=None, zd=None) -> np.ndarray:
        R = self.robot
        z = R.z if z is None else z
        zd = R.zd if zd is None else zd
        Jv, _ = R.dyn.point_jacobian(z, body, x)
        return Jv @ zd

    def end_control_step(self, q_target) -> None:
        self.q_ref_prev2 = self.q_ref_prev
        self.q_ref_prev = np.asarray(q_target, float).copy()


def _contents_payload(contents, c, R, R_host, p_host):
    """``(mass, com, inertia)`` in the host frame of the contents ``(mass, com in the container frame)`` as a point mass
    (the controller's load model of a filled container, as ``franka::Robot::setLoad`` with the total load)."""
    m, x = float(contents[0]), np.asarray(contents[1], float)
    com = R_host.T @ (np.asarray(c, float) + np.asarray(R, float) @ x - p_host)
    return m, com, np.zeros((3, 3))


def carry_summary(sim) -> dict:
    """Result fields of a dynamic-arm material run (:class:`~src.grasp.liquid_scene.LiquidCarrySim` or
    :class:`~src.grasp.granular_scene.GranularSim`): tracking, torques against the limits, the torque the material
    adds (``tau - g(q)`` of the robot with the cup against the reaction ``-J^T W`` of the material, per phase), the
    interface work (arm side with the lagged force against the material side), the wall time split."""
    from ..robot.control import PANDA_QD_MAX, PANDA_TAU_MAX

    L = {k: np.asarray(v) for k, v in sim.dlog.items()}
    D = sim.robot
    ph = np.asarray(sim.log["phase"])[1:]
    e = L["ee_err"]
    g = np.array([D.robot.dyn.gravity_torque(z) for z in L["z"]])
    dtau = L["tau"][:, :7] - g[:, :7]            # what the motors give beyond the robot's (and cup's) own weight
    react = -L["Q_load"][:, :7]                  # static share of the material's load (lagged one arm step)
    by_phase = {}
    for p in dict.fromkeys(ph):
        m = ph == p
        by_phase[p] = {"ee_err_max_mm": 1e3 * float(e[m].max()), "dtau_mean_Nm": dtau[m].mean(axis=0).tolist(),
                       "reaction_mean_Nm": react[m].mean(axis=0).tolist()}
    dP = L["P_arm"] - L["P_mat"]
    wall_m = L["wall_fluid"] if "wall_fluid" in L else L["wall_mpm"]
    wall = float(L["wall_arm"].sum() + wall_m.sum())
    tau_peak = L["tau_max"][:, :7].max(axis=0)
    hits = {k: v.tolist() for k, v in getattr(D, "hits", {}).items()}
    rc = None
    if getattr(D, "rc_log", None):
        RL = {k: np.asarray(v) for k, v in D.rc_log.items()}
        rc = {"table_force_N_max": float(RL["table_N"].max()), "steps_with_table_force": int((RL["table_N"] > 0).sum()),
              "other_contact_force_N_max": float(RL["other_N"].max()),
              "limit_force_max": float(RL["limit_active"].max()),
              "velocity_residual_max": float(RL["residual"].max())}
    out = {"arm_dt": D.arm_dt, "cup_payload": D.payload, "limit_hits_steps": hits,
            "retimed": getattr(sim, "retimed", {}),
            "ee_err_max_mm": 1e3 * float(e.max()), "ee_err_rms_mm": 1e3 * float(np.sqrt(np.mean(e ** 2))),
            "tau_peak_Nm": tau_peak.tolist(), "tau_peak_over_limit": (tau_peak / PANDA_TAU_MAX).tolist(),
            "qd_peak_over_limit": (np.abs(L["zd"][:, :7]).max(axis=0) / PANDA_QD_MAX).tolist(),
            "by_phase": by_phase,
            "work_arm_on_material_J": float(L["P_arm"].sum()), "work_received_by_material_J": float(L["P_mat"].sum()),
            "work_abs_material_J": float(np.abs(L["P_mat"]).sum()),
            "work_mismatch_total_rel": float(np.abs(dP).sum() / max(np.abs(L["P_mat"]).sum(), 1e-300)),
            "wall_arm_s": float(L["wall_arm"].sum()), "wall_material_s": float(wall_m.sum()), "wall_physics_s": wall,
            "physics_rtf": float(sim.t / wall) if wall > 0 else 0.0}
    from ..robot.franka_limits import robot_limits_summary
    out["franka_limits"] = robot_limits_summary(D.robot)
    if rc is not None:
        out["rigid_contact"] = rc
    return out


def retime_track(scene, *, fixed=(), rebuild, margin: float = 0.8, dt: float = 0.01, passes: int = 4) -> dict:
    """Time-scale the segments of a scene's scripted pad trajectory whose planned joint speeds exceed ``margin`` of
    the Panda's velocity limits (the scripted motion is the same path, only slower). The planned joints are the
    scene's own IK (:class:`~src.grasp.material_scene.ScriptedPanda`) sampled at ``dt``; a segment ``k`` with the peak
    ratio ``r = max |qd| / qd_max > margin`` gets its duration multiplied by ``1.05 r / margin`` (repeated until no
    segment exceeds). Segments named in ``fixed`` are the scene's experiment (their timing sets the physics, e.g. the
    shaking frequency): they are not stretched, an excess there raises. ``scene._dur_scale`` holds the factors by key
    index and ``rebuild()`` rebuilds the track from them. Returns ``{segment: {scale, ratio_before, ratio_after}}``."""
    from ..robot.control import PANDA_QD_MAX
    from .material_scene import ScriptedPanda

    def ratios():
        p0, R0 = scene.track(0.0)
        pl = ScriptedPanda(p0, R0, gap=scene.container.outer_width)
        ends = np.array([T for T, _ in scene._phase_end])
        ts = np.arange(0.0, scene.t_end + 0.5 * dt, dt)
        Q = []
        for t in ts:
            pl.track(*scene.track(t))
            Q.append(pl.q.copy())
        r = (np.abs(np.diff(np.asarray(Q), axis=0)) / dt / PANDA_QD_MAX).max(axis=1)
        seg = np.searchsorted(ends, 0.5 * (ts[1:] + ts[:-1]) - 1e-12)
        return {int(k): float(r[seg == k].max()) for k in np.unique(seg)}

    out = {}
    for _ in range(passes):
        rr = ratios()
        need = {k: v for k, v in rr.items() if v > margin}
        for k, v in rr.items():
            name = f"{k}:{scene._phase_end[k][1]}"
            if name in out:
                out[name]["ratio_after"] = v
        if not need:
            break
        for k, v in need.items():
            name = scene._phase_end[k][1]
            if name in fixed:
                raise ValueError(f"segment {name} asks for {v:.2f} of a joint velocity limit; it is not retimed")
            f = 1.05 * v / margin
            scene._dur_scale[k] = scene._dur_scale.get(k, 1.0) * f
            key = f"{k}:{name}"
            out.setdefault(key, {"ratio_before": v})
            out[key]["scale"] = scene._dur_scale[k]
        rebuild()
    return out


# ----------------------------------------------------------------------------- Phase 3: the cup as a free rigid body
#: normal stiffness of the elastomer pad layer per contact point (Materials, src/robot/nonsmooth.py): k = E A / (4 t)
#: with the pad face A = 17.8 x 17.8 mm (PandaPads), E = 5 MPa (a rubber of about Shore A 60-70) and an effective layer
#: thickness t = 0.3 mm: 1.3e6 N/m per point, 5.3e6 N/m per pad (30 N compress it by 5.7 um). Assumed: the Franka
#: fingertip material is not documented. Only the uniformity of k sets the force distribution over the pad face. A first
#: value with t = 3 mm (1.3e5 N/m per point) was discarded: the floating cup's lateral mode on the pads (about 440 Hz,
#: omega h = 2.75 at 1 ms) is then not resolved and couples with the LBM water, whose artificial sound speed (about
#: 6 m/s) makes it respond non-rigidly at that frequency, into a sustained 331 Hz oscillation (docs/DETAILS.md, Phase 3).
PAD_E, PAD_T, PAD_A = 5.0e6, 3.0e-4, 0.0178 * 0.0178
K_PAD_POINT = PAD_E * PAD_A / (4.0 * PAD_T)
#: normal stiffness per contact point of glass on the wooden table (Materials): k = E A / t with E = 0.5 GPa (wood
#: across the grain), the corner region of the floor plate A = 4 x 12 mm and an effective depth t = 5 mm: 5e6 N/m
#: (1.4 N of cup and water compress it by 0.07 um). Assumed. It resolves the indeterminate normal split over the four
#: coplanar corners of the cup's floor on the table (as the pad layer does over the pad points), for which the
#: rigid problem's Newton Jacobian is singular (docs/DETAILS.md, Phase 3 real-time stage).
K_TABLE_POINT = 0.5e9 * 0.004 * 0.012 / 0.005
#: friction coefficient, restitution (and the pad's compliance) of the material pairs of the floating cup (assumed,
#: not identified for the Panda: the pad value is the one of the FEM grasps, PandaPads.mu; glass on a wooden table and
#: on the arm's housing are handbook-order values; all impacts plastic, e = 0)
CUP_MATERIALS = {("pad", "glass"): (0.5, 0.0, K_PAD_POINT), ("arm", "glass"): (0.3, 0.0),
                 ("table", "glass"): (0.4, 0.0, K_TABLE_POINT),
                 ("table", "arm"): (0.4, 0.0), ("table", "pad"): (0.4, 0.0, K_PAD_POINT)}
GRIP_FORCE = 30.0   # [N] per finger: the low end of the Franka Hand's adjustable grasping force (30-70 N)


class FloatingCupCarrier(DynamicCarrier):
    """:class:`DynamicCarrier` with the cup as a free 6-DOF rigid body (opt-in ``cup="floating"`` of the scenes,
    Phase 3): the cup is held by the pads through friction, its plates are boxes of glass against the pads, the
    fingers, the hand and the links (Moreau-Jean contact, :mod:`src.robot.nonsmooth`) and against the table plane
    (``table_z``); the gripper is in its force mode (``franka::Gripper::grasp``) pressing with ``grip_force`` per finger
    from the start (the grasp has been made before the scene starts: the pads touch the side walls, the cup stands on
    the table or 0.1 mm above it). The material's wrench on the cup is applied to the cup body (``cup_loads`` of
    :meth:`step`), the finger loads to the fingers. ``added_mass = (m_A, p_A)`` (liquid scenes): the liquid's mass as a
    point at ``p_A`` (container frame) is part of the cup body in the implicit step and the scene applies only the
    remainder of the liquid's force, ``F_w + m_A (a_A - g)`` (``a_A`` the point's acceleration over the previous arm
    step): the explicit exchange of the whole force with a body this light (90.8 g of glass, 50.9 g of water) drives
    the cup's mode on the pad layer (a 331 Hz oscillation along the jaw axis, growing sloshing); moving the known
    inertial part of the interface force into the body's mass is the added-mass partitioned scheme (J. W. Banks, W. D.
    Henshaw, D. W. Schwendeman, Q. Tang, "A stable partitioned FSI algorithm for rigid bodies and incompressible flow",
    J. Comput. Phys. 343 (2017) 469-500; the instability: C. Foerster, W. A. Wall, E. Ramm, Comput. Methods Appl. Mech.
    Engrg. 196 (2007) 1278-1293). The controller's model holds the cup as a load at its grasp pose
    (as ``franka::Robot::setLoad``); the plant has no payload. ``arm_table=False``: no contact of the arm with the table
    (the scripted cup scenes hold the cup on the table with the wrist 22 mm below the table top, see docs/DETAILS.md,
    Phase 3); the cup keeps its table contact."""

    floating = True

    def __init__(self, planner, container, *, arm_dt: float = 1e-3, control_dt: float = 0.01,
                 controller: str = "computed_torque", density: float = GLASS_DENSITY, grip_force: float = GRIP_FORCE,
                 table_z: float | None = 0.0, materials: dict | None = None, arm_table: bool = True,
                 added_mass: tuple | None = None, contents=None) -> None:
        from ..robot.collision import Geom
        from ..robot.nonsmooth import FreeBody, Materials

        self.planner = planner
        self.arm, self.pads = planner.arm, planner.pads
        self.n_sub = int(round(control_dt / arm_dt))
        if abs(self.n_sub * arm_dt - control_dt) > 1e-12:
            raise ValueError("the control step must be a multiple of arm_dt")
        self.arm_dt, self.control_dt = float(arm_dt), float(control_dt)
        q0, s0 = planner.q.copy(), planner.finger_joint
        tree = panda_tree()
        probe = DynamicPanda(q0, s0, tree=tree)
        host = probe.dyn.body_index("hand")
        Rw, pw = probe.poses()
        c, R = container.pose_from_pads(*planner.mid_frame(q0))
        m, com_h, I_h = container_payload(container, c, R, Rw[host], pw[host], density)
        ctrl_tree = with_payload(tree, host, m, com_h, I_h)
        if contents is not None:   # the controller's load model holds the contents too (setLoad of the filled cup)
            ctrl_tree = with_payload(ctrl_tree, host, *_contents_payload(contents, c, R, Rw[host], pw[host]))
        # the cup body: reference frame = container frame; COM and inertia in it
        Rh, ph = Rw[host], pw[host]
        com_w = Rh @ com_h + ph
        com_c = R.T @ (com_w - c)
        I_c = R.T @ Rh @ I_h @ Rh.T @ R
        geoms = [Geom("box", h, np.eye(3), cl, "glass", f"cup:{n}") for n, cl, h in container.parts()]
        # added mass (liquid): the liquid's mass m_A as a point at p_A (container frame) moves with the cup in the
        # implicit step; the scene applies the explicit remainder F_w + m_A (a_A - g) (see the module docstring)
        self.added = None
        if added_mass is not None:
            mA, pA = float(added_mass[0]), np.asarray(added_mass[1], float)
            mt = m + mA
            com_t = (m * com_c + mA * pA) / mt
            d1, d2 = com_c - com_t, pA - com_t
            I_c = I_c + m * (d1 @ d1 * np.eye(3) - np.outer(d1, d1)) + mA * (d2 @ d2 * np.eye(3) - np.outer(d2, d2))
            m, com_c = mt, com_t
            self.added = (mA, pA)
        self.cup = FreeBody("cup", m, I_c, R, c, com=com_c, geoms=geoms)
        self.container = container
        self.payload = {"mass": float(container_payload(container, c, R, Rw[host], pw[host], density)[0]),
                        "com_host": com_h.tolist(), "inertia_host": I_h.tolist(), "density": density,
                        "floating": True, "grip_force_N": grip_force,
                        "added_mass_kg": None if self.added is None else self.added[0],
                        "contents_in_controller_kg": None if contents is None else float(contents[0])}
        self.robot = DynamicPanda(q0, s0, dt=arm_dt, mode=controller, tree=tree, ctrl_tree=ctrl_tree,
                                  pad_center_local=self.pads.center_local)
        static = [] if table_z is None else [Geom("plane", (), np.eye(3), [0.0, 0.0, table_z], "table", "table")]
        mats = Materials(dict(CUP_MATERIALS if materials is None else materials))
        self.world = self.robot.enable_contact(static=static, bodies=[self.cup], materials=mats, arm_static=arm_table)
        c_ = self.robot.ctrl
        c_.grip_mode, c_.F_grip = "grasp", float(grip_force)
        c_.grasp_state = "pressing"
        self.grip_force = float(grip_force)
        self.s_hold = float(s0)
        self.q_ref_prev = q0.copy()
        self.q_ref_prev2 = q0.copy()
        self._q_next = None
        self._seg = None
        # the cup's pose in the hand frame at the start (for the slip: the cup's motion relative to the hand)
        Th = self._hand(self.robot.z)
        self._rel0 = (Th[0].T @ (self.cup.origin - Th[1]), Th[0].T @ self.cup.R)
        self.cup_s0 = self.cup_s1 = self.cup.state()
        self.contact_log = {k: [] for k in ("F_n_left", "F_n_right", "F_t_left", "F_t_right", "mu_use", "n_contacts",
                                            "pgs", "newton", "residual", "table_N", "other_N", "slip_mm", "slip_deg",
                                            "pen_max")}

    def _hand(self, z):
        return self.robot.body_pose("hand", z)

    # ------------------------------------------------------------ queries
    def cup_pose(self, state=None):
        """Container frame (origin, rotation) of the cup state ``(x, R, v, w)`` (default: the present state)."""
        x, R = (self.cup.x, self.cup.R) if state is None else (state[0], state[1])
        return x - R @ self.cup.com, R

    def added_point(self, state=None):
        """World position and velocity of the added-mass point (None without added mass)."""
        if self.added is None:
            return None
        o, R = self.cup_pose(state)
        x = o + R @ self.added[1]
        return x, self.cup_point_velocity(x, state)

    def cup_point_velocity(self, p, state=None):
        x, R, v, w = self.cup.state() if state is None else state
        r = np.asarray(p, float) - x
        # w x r written out: the products and differences of np.cross, in the same order (same result to the bit)
        return v + np.array([w[1] * r[2] - w[2] * r[1], w[2] * r[0] - w[0] * r[2], w[0] * r[1] - w[1] * r[0]])

    def slip(self):
        """Cup motion relative to the hand since the start: translation [m] and rotation [rad]."""
        Rh, ph = self._hand(self.robot.z)
        o, R = self.cup_pose()
        dp = Rh.T @ (o - ph) - self._rel0[0]
        dR = (Rh.T @ R) @ self._rel0[1].T
        from .material_scene import rotvec
        return float(np.linalg.norm(dp)), float(np.linalg.norm(rotvec(dR)))

    # ------------------------------------------------------------ one arm step
    def step(self, ref, loads, cup_loads=None):
        """One arm step: ``loads`` on the arm bodies (fingers), ``cup_loads`` = ``[(world force, world point, world
        torque)]`` on the cup, both held over the step (the material's mean wrench of the previous step). Returns as
        :meth:`DynamicCarrier.step`; the cup states before and after are ``cup_s0``, ``cup_s1``."""
        R = self.robot
        z0, zd0 = R.z.copy(), R.zd.copy()
        self.cup_s0 = self.cup.state()
        tau, M, h = R.control(ref)
        Q = np.zeros(8)
        if loads:
            poses = R.poses()
            jac = R.jacobians([(b, x) for b, _, x, _ in loads], poses=poses)
            Q = R.generalized_force(jac, [F for _, F, _, _ in loads], [T for _, _, _, T in loads])
        z1, zd1 = R.advance(tau, M, h, Q, body_loads=[cup_loads or []])
        res = R.pending
        R.commit(z1, zd1, tau)
        self.cup_s1 = self.cup.state()
        c = R.ctrl
        self.hits = getattr(self, "hits", {"rate": np.zeros(7, int), "velocity_guard": np.zeros(7, int),
                                           "torque": np.zeros(7, int)})
        self.hits["rate"] += c.rate_limited
        self.hits["velocity_guard"] += c.vel_guard
        self.hits["torque"] += c.saturated
        self._log_contact(res)
        return (z0, zd0), (z1, zd1), Q, tau

    def _contact_class(self) -> np.ndarray:
        """Per pair of the world: 0 left pad on the cup, 1 right pad on the cup, 2 table (A side), 3 other (the
        classification of :meth:`_log_contact`)."""
        cls = getattr(self, "_pair_cls", None)
        if cls is None:
            cls = np.full(len(self.world.pairs), 3, np.int64)
            for ip, (ka, oa, ga, kb, ob, gb) in enumerate(self.world.pairs):
                names = (ga.name, gb.name)
                pad = next((n for n in names if n.endswith(":pad")), None)
                if pad is not None and any(n.startswith("cup:") for n in names):
                    cls[ip] = 0 if pad.startswith("left") else 1
                elif ga.name == "table":
                    cls[ip] = 2
            self._pair_cls = cls
        return cls

    def _log_contact_packed(self, res, o) -> None:
        """:meth:`_log_contact` from the packed arrays of a native step (:class:`~src.robot.robot_native.NativeStepResult`):
        the same quantities with the same arithmetic (the sums in contact order, the tangent bases of the step)."""
        h = self.arm_dt
        cls = self._contact_class()[o["c_pair"]]
        P = o["c_P"]
        Pn = (P[:, 0] / h).tolist()
        Fn = [0.0, 0.0]
        Ft = [np.zeros(3), np.zeros(3)]
        tab = oth = 0.0
        ft = (P[:, 1:2] * o["c_t1"] + P[:, 2:3] * o["c_t2"]) / h      # (P_t1 a + P_t2 b) / h of every contact
        for k, c in enumerate(cls.tolist()):
            if c < 2:
                Fn[c] += Pn[k]
                Ft[c] = Ft[c] + ft[k]
            elif c == 2:
                tab += Pn[k]
            else:
                oth += Pn[k]
        pad = (cls < 2) & (P[:, 0] / h > 1e-9)
        use = 0.0
        if pad.any():
            Pp = P[pad]
            use = max(0.0, float((np.sqrt(Pp[:, 1] * Pp[:, 1] + Pp[:, 2] * Pp[:, 2]) / (o["c_mu"][pad] * Pp[:, 0])).max()))
        L = self.contact_log
        L["F_n_left"].append(Fn[0])
        L["F_n_right"].append(Fn[1])
        L["F_t_left"].append(Ft[0])
        L["F_t_right"].append(Ft[1])
        L["mu_use"].append(use)
        L["n_contacts"].append(len(cls))
        L["pgs"].append(res.iterations)
        L["newton"].append(res.newton)
        L["residual"].append(res.residual)
        L["table_N"].append(tab)
        L["other_N"].append(oth)
        sp, sr = self.slip()
        L["slip_mm"].append(1e3 * sp)
        L["slip_deg"].append(np.degrees(sr))
        L["pen_max"].append(res.proj_before)

    def _log_contact(self, res) -> None:
        o = getattr(res, "packed", None)
        if o is not None:
            return self._log_contact_packed(res, o)
        W, h = self.world, self.arm_dt
        Fn = {"left": 0.0, "right": 0.0}
        Ft = {"left": np.zeros(3), "right": np.zeros(3)}
        use, tab, oth = 0.0, 0.0, 0.0
        for ct in res.contacts:
            ka, oa, ga, kb, ob, gb = W.pairs[ct["pair"]]
            Pn = ct["P"][0] / h
            names = (ga.name, gb.name)
            pad = next((n for n in names if n.endswith(":pad")), None)
            if pad is not None and any(n.startswith("cup:") for n in names):
                side = "left" if pad.startswith("left") else "right"
                Fn[side] += Pn
                from ..robot.collision import tangent_basis
                a, b = tangent_basis(ct["n"])
                Ft[side] = Ft[side] + (ct["P"][1] * a + ct["P"][2] * b) / h
                if Pn > 1e-9:
                    use = max(use, float(np.linalg.norm(ct["P"][1:])) / (ct["mu"] * ct["P"][0]))
            elif ga.name == "table":
                tab += Pn
            else:
                oth += Pn
        L = self.contact_log
        L["F_n_left"].append(Fn["left"])
        L["F_n_right"].append(Fn["right"])
        L["F_t_left"].append(Ft["left"])
        L["F_t_right"].append(Ft["right"])
        L["mu_use"].append(use)
        L["n_contacts"].append(len(res.contacts))
        L["pgs"].append(res.iterations)
        L["newton"].append(res.newton)
        L["residual"].append(res.residual)
        L["table_N"].append(tab)
        L["other_N"].append(oth)
        sp, sr = self.slip()
        L["slip_mm"].append(1e3 * sp)
        L["slip_deg"].append(np.degrees(sr))
        L["pen_max"].append(res.proj_before)


def floating_summary(D: FloatingCupCarrier) -> dict:
    """Grip, friction use, slip and solver statistics of a floating-cup run (per arm step logs)."""
    L = {k: np.asarray(v) for k, v in D.contact_log.items() if k not in ("F_t_left", "F_t_right")}
    Ft = np.array([np.linalg.norm(a) + np.linalg.norm(b) for a, b in zip(D.contact_log["F_t_left"], D.contact_log["F_t_right"])])
    return {"grip_force_cmd_N": D.grip_force, "cup_mass_kg": D.cup.mass,
            "pad_normal_N_mean": [float(L["F_n_left"].mean()), float(L["F_n_right"].mean())],
            "pad_normal_N_min": [float(L["F_n_left"].min()), float(L["F_n_right"].min())],
            "pad_friction_N_max": float(Ft.max()), "friction_use_max": float(L["mu_use"].max()),
            "slip_mm_max": float(L["slip_mm"].max()), "slip_mm_end": float(L["slip_mm"][-1]),
            "slip_deg_max": float(L["slip_deg"].max()), "table_force_N_max": float(L["table_N"].max()),
            "other_contact_force_N_max": float(L["other_N"].max()),
            "contacts_mean": float(L["n_contacts"].mean()), "pgs_sweeps_mean": float(L["pgs"].mean()),
            "pgs_sweeps_max": int(L["pgs"].max()), "newton_steps": int((L["newton"] > 0).sum()),
            "newton_iter_max": int(L["newton"].max()), "velocity_residual_max": float(L["residual"].max()),
            "penetration_max_m": float(L["pen_max"].max())}
