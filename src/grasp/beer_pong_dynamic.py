"""Beer pong on the dynamic arm: the torque-controlled Panda (our Featherstone model, :mod:`src.robot.coupling`) throws the ball.

The scene (:class:`~src.grasp.beer_pong_scene.BeerPongSim`: ball flight, shell bounce, beer) is unchanged; only the arm and the hold of the
ball differ from the kinematic version:

* **Arm.** :class:`~src.robot.coupling.DynamicPanda` (7 joints and the coupled finger slide), computed-torque control at the 1 kHz torque
  period of the Franka interface, torque saturation 87 / 12 N m and the 1000 N m/s torque rate as the actuator's limits
  (:mod:`src.robot.control`), Moreau-Jean rigid contact (joint limits, self-collision, the arm against the table plane). The reference is the
  minimum-jerk throw of :mod:`src.grasp.beer_pong_throw` evaluated at every torque period with its analytic first and second derivatives
  (:meth:`Throw.ref`, the acceleration fed forward). The arm runs on its own 1 ms clock; the scene's control step (``1 / fps`` rounded to the
  lattice, 8.3 ms) is not a multiple of it, so at the end of a scene step the arm is at the last completed torque period (at most 1 ms behind).

* **Ball in the hand: a rigid payload of the hand until the pads let it go.** The ball (2.7 g, thin ABS shell, ``I = 2/5 m (R^5 - r^5) /
  (R^3 - r^3)``) is merged into the hand body at the pad midpoint (:func:`~src.robot.dynamics.with_payload`), so its inertia and weight load
  the arm. Justification (checked every torque period, :attr:`hold_log`): the pads hold it by friction, two contacts each pressed with the
  grip force ``F`` (``GRIP_FORCE`` = 30 N, the low end of the Franka Hand's adjustable continuous grasping force 30 to 70 N, Franka Hand
  product manual 1.2), ``mu`` = 0.5 (the pad friction of the repo's grasps, :class:`~src.grasp.panda_pads.PandaPads`, an estimate). The
  force the ball needs to follow the hand is ``m (a - g)`` (``a``: acceleration of the ball centre on the moving hand); its part in the pad
  plane must be below ``2 mu F``, the part along the jaw axis below ``2 F``; the couple ``I alpha`` (hand angular acceleration) must be below
  the pads' friction couples. The squeeze of the ball is elastic and stiff: Reissner's point-load stiffness of a thin spherical shell
  ``k = 4 E t^2 / (R sqrt(3 (1 - nu^2)))`` (E. Reissner, J. Math. Phys. 25, 1946; as quoted by D. Vella et al., Phys. Rev. Lett. 109, 144302,
  2012; from memory) with the shell ball's E = 2.3 GPa, nu = 0.38, t = 0.533 mm, R = 20 mm gives 8.2e4 N/m per pole, i.e. 0.37 mm per pole at
  30 N (below the wall thickness, the linear range of the law). Check against the repo's own shell FEM: a linear contact spring of this ``k``
  gives a bounce contact time ``pi sqrt(m / k)`` = 0.57 ms and a peak force ``v sqrt(m k)`` = 65 N at the throw's 4.36 m/s; the shell FEM gives
  0.56 ms and 63 N. The ball on this stiffness rings at ``sqrt(2 k / m) / 2 pi`` = 1.2 kHz, far above the throw (a few Hz): the ball follows
  the hand quasi-statically (relative motion ``m |a - g| / 2k`` below 1 um), so it is a rigid payload of the hand.

* **Release.** The fingers hold the squeezed width (position mode of the gripper, pad gap ``2 R - 2 delta_0``, force limit ``F``). The opening
  is a ramp of the finger target at the Franka Hand's 50 mm/s per finger (:data:`~src.robot.control.HAND_SPEED`). The pads keep the ball while
  the friction capacity ``2 mu k delta`` (``delta = (2 R - gap) / 2``, the measured finger slide of the plant) is above the force the ball needs;
  the ball leaves the hand at the first torque period where it is not (``delta`` within about 1 um of zero). Its state is that of the actual
  arm at that instant: position = the pad midpoint of the measured joints, velocity = the point velocity of the ball centre on the moving hand
  ``J_v(z) zd``, spin = the hand's angular velocity ``J_w(z) zd`` (the ball is part of the hand until then). The opening is commanded
  ``t_unload`` earlier than the planned release (the throw is designed for the release at the speed maximum), ``t_unload`` from the gripper's
  own closed loop (the computed-torque position law of :mod:`src.robot.control` on the finger coordinate at 1 kHz), as a real controller
  would schedule it. The non-real-time latency of the real Franka Hand's interface is not modelled (no published value). At the release the
  plant loses the payload (the hand's inertia without the ball); the controller's load model keeps it (``franka::Robot::setLoad`` is not
  called inside the control loop): a 2.7 g model error. After the release the ball is clear of the pads (the gap opens and the ball moves away
  along the fingers); :func:`dynamic_summary` checks the distance of the ball centre to both pad faces over the next 0.3 s.

* Ball after the release, beer and bounce: the scene's models, unchanged.
"""

from __future__ import annotations

import numpy as np

from ..robot.control import HAND_SPEED, PANDA_TAU_MAX
from ..robot.coupling import DynamicPanda
from ..robot.dynamics import PandaDynamics, panda_tree, with_payload
from .beer_pong_scene import BeerPongSettings, BeerPongSim
from .beer_pong_ball import Ball
from .shell_ball import ABS

GRIP_FORCE = 30.0     # [N] per finger: low end of the Franka Hand's adjustable continuous grasping force (30-70 N, Franka Hand manual 1.2)
MU_PAD = 0.5          # pad on the ball: the pad friction of the repo's grasps (PandaPads.mu, estimate; not identified for ABS)
WALL = 0.533e-3       # [m] wall of the 40 mm 2.7 g ball at the ABS density 1040 kg/m^3 (README "The ball as a shell")
OPEN_GAP = 0.078     # [m] pad gap the opening drives to
PATCH_RADIUS = 1.0e-3 # [m] lower bound used for the pads' torsional friction couple (the shell's flat patch at 30 N is about 3 to 4 mm)


def reissner_stiffness(E: float = ABS["E"], nu: float = ABS["nu"], t: float = WALL, R: float = 0.02) -> float:
    """Point-load stiffness of a thin spherical shell ``4 E t^2 / (R sqrt(3 (1 - nu^2)))`` [N/m] (linear for a deflection below ``t``)."""
    return 4.0 * E * t * t / (R * np.sqrt(3.0 * (1.0 - nu * nu)))


def shell_inertia(m: float, R: float, t: float) -> float:
    r = R - t
    return 0.4 * m * (R ** 5 - r ** 5) / (R ** 3 - r ** 3)


def gripper_unload_steps(delta0: float, delta_need: float, dt: float, wn: float, v: float) -> int:
    """Torque periods from the opening command until the per-pole squeeze ``delta0`` has fallen to ``delta_need``: the finger coordinate
    under the gripper's computed-torque position law of :class:`~src.robot.control.PandaJointController` (``s'' = wn^2 (s_d - s) +
    2 wn (sd_d - s')``, the model terms compensated), tracking the ramp ``s_d = v t`` from rest, zero-order hold and the semi-implicit Euler
    step of the plant at ``dt``."""
    s, sd, k = 0.0, 0.0, 0
    while delta0 - s > delta_need:
        sdes, vdes = v * k * dt, v
        a = wn * wn * (sdes - s) + 2.0 * wn * (vdes - sd)
        sd += dt * a
        s += dt * sd
        k += 1
        if k > 10000:
            raise RuntimeError("gripper never opens")
    return k


class DynamicBeerPongSim(BeerPongSim):
    """:class:`BeerPongSim` with the torque-controlled dynamic Panda (see the module docstring)."""

    arm_model = "dynamic"     # (not ``dynamic``: that attribute selects the carry summary of _material_common.write_outputs)

    def __init__(self, settings: BeerPongSettings | None = None, throw_plan: dict | None = None, *, arm_dt: float = 1e-3,
                 grip_force: float = GRIP_FORCE, mu: float = MU_PAD, contact: bool = True) -> None:
        self.robot = None
        super().__init__(settings, throw_plan)
        sp = self.spec
        self.arm_dt = float(arm_dt)
        self.grip_force, self.mu = float(grip_force), float(mu)
        self.R_ball, self.m_ball = float(sp.radius), float(sp.mass)
        self.I_ball = shell_inertia(self.m_ball, self.R_ball, WALL)
        self.k_pole = reissner_stiffness(R=self.R_ball)
        self.delta0 = self.grip_force / self.k_pole
        pads = self.hold.pads
        self.s_hold = pads.joint_for_gap(2.0 * self.R_ball - 2.0 * self.delta0)
        q0 = self.throw.q(0.0)
        probe = DynamicPanda(q0, self.s_hold, dt=self.arm_dt, pad_center_local=pads.center_local)
        host = probe.dyn.body_index("hand")
        Rw, pw = probe.poses()
        c = probe.pad_centers().mean(axis=0)
        self.ball_com_host = Rw[host].T @ (c - pw[host])
        tree_ball = with_payload(panda_tree(), host, self.m_ball, self.ball_com_host, self.I_ball * np.eye(3))
        self.robot = DynamicPanda(q0, self.s_hold, dt=self.arm_dt, tree=tree_ball, ctrl_tree=tree_ball,
                                  pad_center_local=pads.center_local)
        ctrl = self.robot.ctrl
        ctrl.grip_mode = "position"
        ctrl.F_grip = self.grip_force
        # opening target: 78 mm pad gap, 1 mm per finger short of the fingers' end stop (79.8 mm), so the drive stops them, not the stop
        self.s_open = min(pads.joint_for_gap(OPEN_GAP), float(self.robot.joint_limits()[1][7]) - 1e-3)
        self.contact = bool(contact)
        if self.contact:
            from ..robot.collision import Geom
            from ..robot.nonsmooth import Materials
            from .dynamic_carry import CUP_MATERIALS

            self.robot.enable_contact(static=[Geom("plane", (), np.eye(3), [0.0, 0.0, 0.0], "table", "table")],
                                      materials=Materials(dict(CUP_MATERIALS)))
        # opening command: the planned release minus the gripper's unloading time (friction need at the planned release)
        a_plan = self._planned_ball_acc(self.throw.t_release)
        need = self._need(a_plan, self.hold.mid_frame(self.throw.q(self.throw.t_release))[1][:, 1])[0]
        self.n_unload = gripper_unload_steps(self.delta0, need / (2.0 * self.mu * self.k_pole), self.arm_dt, ctrl.wn_grip, HAND_SPEED)
        self.t_open_cmd = round(self.throw.t_release / self.arm_dt) * self.arm_dt - self.n_unload * self.arm_dt
        self.alog_z0 = self.robot.z.copy()   # the arm at t = 0 (the log holds the state at the end of every torque period)
        self.k_arm = 0                       # completed torque periods
        self.t_sep: float | None = None
        self.release_state: dict | None = None
        self._v_prev = None
        self._w_prev = None
        self.alog = {k: [] for k in ("t", "z", "zd", "tau", "q_ref", "qd_ref", "s_ref", "sat", "rate", "vguard", "n_contacts",
                                     "limit_impulse", "residual")}
        self.hold_log = {k: [] for k in ("t", "p", "v", "a", "w", "alpha", "F_t", "F_n", "delta", "cap_t")}
        self._held_ball = self._ball_from_arm()[0]
        self.balls[0] = Ball(self._held_ball.pos, self._held_ball.vel)
        self.log["q"][-1] = self.q_now()

    # ------------------------------------------------------------------------------------------------ geometry of the actual arm
    @property
    def t_arm(self) -> float:
        return self.k_arm * self.arm_dt

    def _ball_point(self, z=None):
        R = self.robot
        z = R.z if z is None else z
        poses = R.poses(z)
        host = R.dyn.body_index("hand")
        p = poses[0][host] @ self.ball_com_host + poses[1][host]
        return p, poses

    def _ball_from_arm(self):
        """The held ball from the measured state: (Ball(p, v, omega), jaw axis); v and omega of the point fixed to the hand."""
        R = self.robot
        p, poses = self._ball_point()
        Jv, Jw = R.dyn.point_jacobian(R.z, "hand", p, poses)
        b = Ball(p, Jv @ R.zd)
        b.omega = Jw @ R.zd
        Rl, _ = R.body_pose("left_finger", poses=poses)
        return b, Rl[:, 1]

    def _planned_ball_acc(self, t: float, e: float = 5e-4) -> np.ndarray:
        f = lambda tt: self.hold.mid_frame(self.throw.q(tt))[0]
        return (f(t + e) - 2.0 * f(t) + f(t - e)) / (e * e)

    def _need(self, a, n):
        """Force the pads must give the ball, ``m (a - g)``: (in-plane part, part along the jaw axis ``n``)."""
        F = self.m_ball * (np.asarray(a, float) - np.array([0.0, 0.0, -9.80665]))
        Fn = float(F @ n)
        return float(np.linalg.norm(F - Fn * n)), Fn

    # ------------------------------------------------------------------------------------------------ the arm over a scene step
    @property
    def t_rel(self) -> float:
        return self.t_sep if self.t_sep is not None else self.throw.t_release

    def q_now(self) -> np.ndarray:
        return self.throw.q(self.t) if self.robot is None else self.robot.q

    def finger_opening(self) -> float:
        return self.hold.pads.joint_for_gap(2.0 * self.R_ball) if self.robot is None else float(self.robot.z[7])

    def _gripper_ref(self, t: float):
        if t < self.t_open_cmd - 1e-12:
            return self.s_hold, 0.0
        s = self.s_hold + HAND_SPEED * (t - self.t_open_cmd)
        return (s, HAND_SPEED) if s < self.s_open else (self.s_open, 0.0)

    def _arm_step(self) -> None:
        R, dt = self.robot, self.arm_dt
        t = self.t_arm
        q_d, qd_d, qdd_d = self.throw.ref(t)
        s_d, sd_d = self._gripper_ref(t)
        tau, M, h = R.control((q_d, qd_d, qdd_d, s_d, sd_d))
        z1, zd1 = R.advance(tau, M, h)
        R.commit(z1, zd1, tau)
        self.k_arm += 1
        c = R.ctrl
        A = self.alog
        A["t"].append(self.t_arm)
        A["z"].append(R.z.copy())
        A["zd"].append(R.zd.copy())
        A["tau"].append(tau[:7].copy())
        A["q_ref"].append(q_d)
        A["qd_ref"].append(qd_d)
        A["s_ref"].append(s_d)
        A["sat"].append(c.saturated.copy())
        A["rate"].append(c.rate_limited.copy())
        A["vguard"].append(c.vel_guard.copy())
        last = getattr(R, "last", None)
        A["n_contacts"].append(0 if last is None else len(last.contacts))
        A["limit_impulse"].append(0.0 if last is None else float(max([l_["P"] for l_ in last.limits], default=0.0)))
        A["residual"].append(0.0 if last is None else float(last.residual))
        R.last = None

    def _hold_check(self) -> bool:
        """Friction hold of the ball at the end of the torque period just done; False when the pads no longer hold it."""
        b, n = self._ball_from_arm()
        dt = self.arm_dt
        a = np.zeros(3) if self._v_prev is None else (b.vel - self._v_prev) / dt
        alpha = np.zeros(3) if self._w_prev is None else (b.omega - self._w_prev) / dt
        self._v_prev, self._w_prev = b.vel.copy(), b.omega.copy()
        F_t, F_n = self._need(a, n)
        gap = self.hold.pads.gap(self.robot.z[7])
        delta = 0.5 * (2.0 * self.R_ball - gap)
        cap = 2.0 * self.mu * self.k_pole * max(delta, 0.0)
        H = self.hold_log
        for k, v in (("t", self.t_arm), ("p", b.pos), ("v", b.vel), ("a", a), ("w", b.omega), ("alpha", alpha), ("F_t", F_t), ("F_n", F_n),
                     ("delta", delta), ("cap_t", cap)):
            H[k].append(v)
        self._held_ball = b
        return delta > 0.0 and F_t < cap and abs(F_n) < 2.0 * self.k_pole * delta

    def _arm_advance(self, t0: float, t1: float) -> None:
        while self.t_arm + self.arm_dt <= t1 + 1e-9:
            self._arm_step()
            if not self.released:
                if not self._hold_check():
                    if self.t_arm < self.t_open_cmd - 1e-12:
                        self.failed = f"the ball slipped in the pads before the opening at t = {self.t_arm:.3f} s"
                    self._release_now()
        if not self.released:
            self.balls[0] = Ball(self._held_ball.pos, self._held_ball.vel)

    def _release_now(self) -> None:
        b = self._held_ball
        self.t_sep = self.t_arm
        self.balls[0] = Ball(b.pos, b.vel)
        self.balls[0].omega = b.omega.copy()
        self.mode[0] = "air"
        self.released = True
        self.events.append((self.t_sep, "release"))
        self.event_pos.append(b.pos.copy())
        self.release_state = {"t_s": self.t_sep, "position_m": b.pos.tolist(), "velocity_m_s": b.vel.tolist(), "spin_rad_s": b.omega.tolist(),
                              "z": self.robot.z.tolist(), "zd": self.robot.zd.tolist()}
        # the plant loses the payload (same geometry, the hand without the ball); the controller's load model keeps it
        plain = PandaDynamics(tree=panda_tree())
        self.robot.dyn = plain
        if self.robot.world is not None:
            self.robot.world.arm = plain

    def alog_arrays(self) -> dict:
        return {k: np.asarray(v) for k, v in self.alog.items()}

    def describe(self) -> dict:
        d = super().describe()
        d["arm"] = ("dynamic Panda (Featherstone, computed torque at 1 kHz, torque 87/12 N m, 1000 N m/s, Moreau-Jean joint limits, "
                    "self-collision, arm-table), ball a rigid payload of the hand until the pads let it go")
        return d


# ---------------------------------------------------------------------------------------------------- summary
def _pad_distance(sim: DynamicBeerPongSim, q, s, x) -> float:
    """Distance of the point ``x`` to the nearer pad face (finite rectangle) for joints ``q`` and finger slide ``s``."""
    pads = sim.hold.pads
    best = np.inf
    for f in pads.faces(q, pads.gap(s)):
        d = np.asarray(x, float) - f.center
        u, v, w = d @ f.R[:, 0], d @ f.R[:, 1], d @ f.R[:, 2]
        best = min(best, float(np.sqrt(max(abs(u) - f.half[0], 0.0) ** 2 + max(abs(v) - f.half[1], 0.0) ** 2 + w * w)))
    return best


def dynamic_summary(sim: DynamicBeerPongSim) -> dict:
    """Release (actual against plan), tracking, friction hold, torques, Franka limits, clearance of the released ball."""
    from ..robot.franka_limits import CART_V_MAX, robot_limits_summary

    A = sim.alog_arrays()
    H = {k: np.asarray(v) for k, v in sim.hold_log.items()}
    th, plan = sim.throw, sim.plan
    t = A["t"]
    q_ref_t = np.array([th.q(x) for x in t])            # reference at the end of each period (the logged state's time)
    err = A["z"][:, :7] - q_ref_t
    out = {"arm_dt_s": sim.arm_dt, "controller": sim.robot.ctrl.mode, "wn_rad_s": float(sim.robot.ctrl.wn[0]),
           "rigid_contact": sim.contact, "periods": int(len(t))}
    out["ball_payload"] = {"mass_kg": sim.m_ball, "inertia_kg_m2": sim.I_ball, "com_in_hand_body_m": sim.ball_com_host.tolist(),
                           "note": "merged into the hand body (link7 + hand) until the release; the controller's load model keeps it after"}
    # ---- the hold
    held = H["t"] < (sim.t_open_cmd - 1e-12)
    sf_t = 2.0 * sim.mu * sim.grip_force / np.maximum(H["F_t"][held], 1e-300)
    I_al = sim.I_ball * np.linalg.norm(H["alpha"][held], axis=1)
    cap_rot = min((4.0 / 3.0) * sim.mu * sim.grip_force * PATCH_RADIUS, 2.0 * sim.mu * sim.grip_force * sim.R_ball)
    out["hold"] = {
        "grip_force_N": sim.grip_force, "grip_source": "Franka Hand manual 1.2: grasping (continuous) force adjustable 30-70 N; low end used",
        "mu": sim.mu, "mu_source": "PandaPads.mu of the repo's grasps (estimate, not identified for the pad on ABS)",
        "k_pole_N_m": sim.k_pole, "k_source": "Reissner thin-shell point-load stiffness 4 E t^2 / (R sqrt(3(1-nu^2))), E 2.3 GPa, nu 0.38, t 0.533 mm",
        "squeeze_per_pole_mm": 1e3 * sim.delta0,
        "need_inplane_max_N": float(H["F_t"][held].max()), "need_jaw_axis_max_N": float(np.abs(H["F_n"][held]).max()),
        "friction_capacity_N": 2.0 * sim.mu * sim.grip_force, "safety_factor_min": float(sf_t.min()),
        "grip_force_needed_N": float(H["F_t"][held].max() / (2.0 * sim.mu)),
        "ball_acc_max_m_s2": float(np.linalg.norm(H["a"][held], axis=1).max()),
        "couple_need_max_Nm": float(I_al.max()), "couple_capacity_lower_bound_Nm": cap_rot,
        "couple_safety_factor_min": float(cap_rot / max(I_al.max(), 1e-300)),
        "stick": bool(sf_t.min() > 1.0 and cap_rot > I_al.max()),
    }
    # ---- the release
    rs = sim.release_state
    tr = th.t_release
    p_plan, _ = sim.hold.mid_frame(th.q(tr))
    v_plan, w_plan = np.asarray(plan["v_release"], float), np.asarray(plan["omega_release"], float)
    rel = {"opening_command_s": sim.t_open_cmd, "unload_periods_predicted": sim.n_unload, "planned_t_s": tr,
           "planned": {"position_m": p_plan.tolist(), "velocity_m_s": v_plan.tolist(), "speed_m_s": float(np.linalg.norm(v_plan)),
                       "spin_rad_s": w_plan.tolist()}}
    if rs is not None:
        p, v, w = (np.asarray(rs[k], float) for k in ("position_m", "velocity_m_s", "spin_rad_s"))
        k = int(np.argmin(np.abs(t - rs["t_s"])))
        p_plan_ts, _ = sim.hold.mid_frame(th.q(rs["t_s"]))
        rel["actual"] = {"t_s": rs["t_s"], "position_m": p.tolist(), "velocity_m_s": v.tolist(), "speed_m_s": float(np.linalg.norm(v)),
                         "angle_below_horizontal_deg": float(np.degrees(np.arctan2(-v[2], np.hypot(v[0], v[1])))), "spin_rad_s": w.tolist()}
        rel["actual_minus_planned"] = {
            "t_ms": 1e3 * (rs["t_s"] - tr), "position_mm": (1e3 * (p - p_plan)).tolist(), "position_mm_norm": 1e3 * float(np.linalg.norm(p - p_plan)),
            "velocity_mm_s": (1e3 * (v - v_plan)).tolist(), "velocity_mm_s_norm": 1e3 * float(np.linalg.norm(v - v_plan)),
            "speed_rel": float(np.linalg.norm(v) / np.linalg.norm(v_plan) - 1.0), "spin_rad_s": (w - w_plan).tolist(),
            "direction_deg": float(np.degrees(np.arccos(np.clip(v @ v_plan / (np.linalg.norm(v) * np.linalg.norm(v_plan)), -1, 1))))}
        rel["tracking_at_release"] = {"joint_error_rad": err[k].tolist(), "joint_error_max_rad": float(np.abs(err[k]).max()),
                                      "ball_centre_vs_reference_at_same_t_mm": 1e3 * float(np.linalg.norm(p - p_plan_ts))}
        # clearance of the released ball from the pads (ball trajectory against the actual hand over 0.3 s)
        tj = np.asarray(sim.traj)
        m = (t > rs["t_s"] + 1e-9) & (t < rs["t_s"] + 0.3) & (t <= tj[-1, 0])
        dmin, t_dmin = np.inf, None
        for i in np.nonzero(m)[0]:
            x = np.array([np.interp(t[i], tj[:, 0], tj[:, 1 + j]) for j in range(3)])
            d = _pad_distance(sim, A["z"][i, :7], A["z"][i, 7], x) - sim.R_ball
            if d < dmin:
                dmin, t_dmin = d, float(t[i])
        rel["clearance_to_pads_after_release"] = {"min_gap_mm": 1e3 * dmin, "at_t_s": t_dmin, "window_s": 0.3,
                                                  "first_period_gap_mm": 1e3 * (_pad_distance(sim, A["z"][k + 1, :7], A["z"][k + 1, 7],
                                                                                             np.array([np.interp(t[k + 1], tj[:, 0], tj[:, 1 + j]) for j in range(3)])) - sim.R_ball)
                                                  if k + 1 < len(t) else None}
    out["release"] = rel
    # ---- tracking, torques, limits
    out["tracking"] = {"joint_error_max_rad": np.abs(err).max(axis=0).tolist(),
                       "joint_error_max_throw_rad": float(np.abs(err[(t >= th.t0) & (t <= th.t_end)]).max())}
    tau = A["tau"]
    out["torque"] = {"peak_Nm": np.abs(tau).max(axis=0).round(3).tolist(), "peak_over_limit": (np.abs(tau).max(axis=0) / PANDA_TAU_MAX).round(4).tolist(),
                     "peak_rate_Nm_s": (np.abs(np.diff(tau, axis=0)).max(axis=0) / sim.arm_dt).round(1).tolist(),
                     "saturated_periods": A["sat"].sum(axis=0).tolist(), "rate_limited_periods": A["rate"].sum(axis=0).tolist(),
                     "velocity_guard_periods": A["vguard"].sum(axis=0).tolist(),
                     "peak_in_throw_Nm": np.abs(tau[(t >= th.t0) & (t <= th.t_end)]).max(axis=0).round(3).tolist()}
    out["rigid_contact_log"] = {"periods_with_contacts": int((A["n_contacts"] > 0).sum()), "limit_impulse_max_N_s": float(A["limit_impulse"].max()),
                                "velocity_residual_max": float(A["residual"].max())}
    # TCP speeds (planned reference, measured): the pad midpoint (ball) and the hand's EE frame origin
    arm = sim.hold.arm
    Tm = arm.fk_batch(A["z"][:, :7])
    pe = Tm[:, :3, 3]
    ve = np.linalg.norm(np.diff(pe, axis=0), axis=1) / sim.arm_dt
    out["cartesian"] = {"ee_frame_speed_max_m_s": float(ve.max()), "ball_centre_speed_max_m_s": float(np.linalg.norm(H["v"], axis=1).max()),
                        "franka_cartesian_limit_m_s": CART_V_MAX,
                        "note": "the 1.7 m/s limit belongs to Franka's Cartesian motion generator; the dynamic arm is driven by joint "
                                "torques (torque interface), where it does not apply"}
    out["franka_limits"] = robot_limits_summary(sim.robot)
    return out
