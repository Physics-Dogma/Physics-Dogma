"""Space ping-pong on the dynamic arm: :class:`~src.grasp.space_pingpong_scene.SpacePingPong` with the torque-controlled Featherstone Panda
instead of the kinematic one (Stage 2, 2026-11-15 l).

**Paddle.** The bat (blade + handle) is clamped between the fingers and is a rigid payload of the hand's tree body (link 7 + hand, merged
with the parallel-axis rule, :func:`~src.robot.dynamics.with_payload`). Geometry as drawn by ``space_pingpong_clips.py`` and used by the
contact: blade a disk of radius ``paddle_radius`` (75 mm) and thickness ``Paddle.BLADE_T`` (6 mm), mid-plane centre ``paddle_offset``
(0.255 m) from the flange; handle a box 26 mm (in the blade plane) x 16 mm (along the blade normal), from 0.075 m after the flange to the
blade edge. Material: wood, density ``WOOD_DENSITY`` = 540 kg/m^3, the air-dry density (12 % moisture) of limba (Terminalia superba), a
usual outer-ply wood of table-tennis blades: CIRAD Tropix sheet "Afara" (2023), specific gravity 0.54 at 12 % moisture content. The
blade is modelled solid limba (real blades are 5 to 7 ply laminates, partly lighter woods such as ayous): ASSUMPTION. Result: 57.3 g
blade + 23.6 g handle = 80.8 g (:func:`paddle_payload`). The fingers hold their opening at the handle's thickness (position mode).
The controller's model includes the paddle (as ``franka::Robot::setLoad``).

**Impact on the arm.** Every ball-paddle impact is computed as in the kinematic scene (shell FEM in the frame of the paddle's contact
point), but the paddle state is the ACTUAL arm's: the face pose and the velocity of the contact point (``J_v(x_c) zd`` of the hand body,
a point fixed to the hand; with the floating base the base twist included) at the instant of the touch. The ball's momentum change
``P = m_ball (v_out - v_in)`` (``m_ball`` shell + sealed gas, the mass the flight carries) and the change of its spin angular momentum about
its centre ``dH = R_f (L_out - L_in)`` (the shell's own angular momentum, from the FEM) act on the hand as the opposite impulse: force
``-P`` at the ball centre and couple ``-dH`` (Newton-Euler of the ball over the contact; the ball centre moves by about 1.5 mm during the
0.6 ms contact, neglected for the moment arm, below 0.5 % of the moment about the shoulder). The impulse is spread over the contact
duration ``t_c`` of that impact (from the shell FEM, about 0.6 ms) and applied as the mean wrench of each 1 ms arm step it overlaps:
step ``k`` gets the fraction ``|[t_i, t_i + t_c] n [t_k, t_k+1]| / t_c``. Why: the arm steps by semi-implicit Euler with the torque held
over 1 ms; a constant load over a step changes the generalised momentum by exactly ``dt Q``, so the generalised impulse ``J^T (-P, -dH)``
reaches the arm exactly, split as in time; the force history inside the 0.6 ms (shorter than a step) cannot be resolved by the 1 ms arm
step and does not need to be: the arm's position moves by ``(dP / m_eff) t_c`` (micrometres) during the contact. The ball sees the arm's
motion without the impact force up to the touch (the impact force is zero before it): the arm step that contains the touch is first taken
without the new impulse, the touch and the shell impact are found against that motion, then the step is retaken with the impulse share.
During the contact the shell model keeps the paddle at the touch velocity (infinite mass over 0.6 ms); the paddle's velocity change from
the impulse is ``P / m_eff`` (m_eff the hand's effective mass along the normal at the contact point, about 1 to 3 kg against the 2.7 g
ball: a relative error of order m_ball / m_eff, about 1e-3, in the ball's outgoing velocity; logged per impact).

**Reference.** The controller tracks the planned quintic itself: ``(q, qd, qdd)`` of the analytic quintic at every 1 ms torque period
(computed torque, :class:`~src.robot.control.PandaJointController`, saturation and torque rate as the actuator). The plan respects Franka's
joint limits (:func:`~src.grasp.space_pingpong_scene.segment_limits`, replanned when not); the 1 kHz reference and the measured joints are
checked with :func:`~src.robot.franka_limits.robot_limits_summary`. The planner replans from the reference state (continuous reference),
from the measured ball.

**Earth, Mars, Moon:** fixed base (the Panda stands on the ground), :class:`~src.robot.coupling.DynamicPanda`, no rigid contact needed (no
part of the arm reaches the ground; joint positions checked against the limits).

**Orbit (user decision: free-floating base).** :class:`~src.robot.floating_base.PandaFloatingBase` with g = 0, the base body ``link0`` alone
(the scene has nothing the arm is mounted on: no servicer, no anchor; the wall is part of the station as before). The torque law is computed
torque with the floating-base model reduced to the joints: with the base unactuated and no wrench on it, the base rows ``M_00 a_b + M_0j zdd +
h_0 = 0`` eliminate ``a_b`` and the joints obey ``M~ zdd + h~ + D zd = tau`` with the Schur complement ``M~ = M_jj - M_j0 M_00^-1 M_0j`` and
``h~ = h_j - M_j0 M_00^-1 h_0`` (the hybrid dynamics of RBDA ch. 9, ``inverse_dynamics_free``); the law ``tau = M~ (qdd_d + Kp e + Kd ed) + h~ +
D zd`` then gives the same error dynamics as on the fixed base (the ball's impulse a disturbance for the feedback, as on the ground). The
planner works in the station frame: the base pose at the next hit is predicted from momentum conservation along the planned joint path
(``V_b = M_00^-1 (h_b - M_0j zd)``, ``h_b`` the robot's momentum, constant between paddle impacts, in base coordinates; RK2 at 2 ms), the IK
is solved in that predicted base frame and the joint speeds at the hit from the generalised Jacobian (Umetani and Yoshida 1989:
``v = (J_j - J_b M_00^-1 M_0j) zd + J_b M_00^-1 h_b``), iterated to a fixed point. Integrator: ``step`` (semi-implicit Euler, momentum to
first order) or ``step_rk4`` (fourth order), :attr:`DynamicSettings.fb_integrator`; RK4 is the default: in the 12 s orbit run the Euler
step drifted the robot's momentum by 2.4e-3 N s between impacts (32 % of the 7.5e-3 N s one impact transfers), RK4 by 6e-11 N s.
On the free base a sideways move of the hand costs a large joint motion (the light base and link 1 counter-rotate: the generalised
Jacobian is much weaker than the fixed-base one), so in orbit the controller lets the ball meet the blade up to ``LAT_ALLOW`` = 30 mm
from its centre (blade radius 75 mm) instead of steering the blade centre under the ball; the normal and the face plane are exact.
Every paddle impact gives the robot the ball's momentum and its moment about the system's centre of mass; nothing in the scene removes
them (no thrusters, no wheel), so the robot drifts away from the wall and spins up over the rally (run 2026-11-15 l: 0.19 m, 74 deg in
12 s), until no plan within the limits exists (the replan is then rejected, see space_pingpong_scene "Limits").

**Native path (2026-11-16, round m).** ``_paddle_joints`` on the free base (prediction, IK, the whole fixed-point loop) is one C++ call, and
the RK4 step and the momentum of the free Panda run in C++ (:mod:`src.robot.floating_base_native`); the Python code here is the reference
and runs with ``RSIM_FBASE_NATIVE=0`` (agreement to round-off, ``tests/test_floating_base_native.py``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from ..robot import floating_base_native as _fbn
from ..robot.control import PANDA_TAU_MAX, PandaJointController
from ..robot.coupling import DynamicPanda
from ..robot.dynamics import _composite, panda_tree, with_payload
from ..robot.floating_base import FloatingState, PandaFloatingBase, se3_exp_update, so3_exp
from ..robot.franka_limits import robot_limits_summary
from ..robot.panda import R_HAND_EE
from .space_pingpong_scene import Paddle, Quintic, Settings, SpacePingPong

WOOD_DENSITY = 540.0          # [kg/m^3] limba, air dry (12 % MC): CIRAD Tropix "Afara" (Terminalia superba), specific gravity 0.54
HANDLE_HALF_W = 0.013         # [m] handle half width (in the blade plane), as drawn (space_pingpong_clips.Geometry)
HANDLE_HALF_T = 0.008         # [m] handle half thickness (along the blade normal = the jaw axis), as drawn
HANDLE_START = 0.075          # [m] handle start after the flange (Settings.paddle_offset comment)
S_HOLD = HANDLE_HALF_T        # [m] each finger's slide: the pads on the 16 mm handle


def so3_log(R) -> np.ndarray:
    R = np.asarray(R, float)
    c = np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0)
    th = float(np.arccos(c))
    w = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return w if th < 1e-8 else w * th / np.sin(th)


@dataclass
class DynamicSettings:
    arm_dt: float = 1.0e-3                 # torque period [s]
    density: float = WOOD_DENSITY          # paddle wood
    fb_integrator: str = "rk4"             # orbit: "rk4" (step_rk4) or "euler" (semi-implicit step)
    base_payload: tuple | None = None      # orbit: none (link0 alone)
    plan_iter: int = 12                    # orbit: Gauss-Newton iterations of the hit pose on the predicted base
    plan_tol: float = 2.0e-5               # [m, rad] orbit: residual of the hit pose that ends them (and accepts the plan)


def paddle_payload(tree, s: Settings, density: float = WOOD_DENSITY) -> dict:
    """Mass, centre of mass and inertia about it of the bat (blade disk + handle box), in the frame of the hand's tree body."""
    host, Ra, pa = tree.attach["hand"]
    Fh = R_HAND_EE[:, [2, 0, 1]]                          # paddle frame (tangent, approach, normal) in hand coordinates (Paddle.frame)
    c0 = np.array([0.0, 0.0, s.paddle_offset])            # blade mid-plane centre, hand coordinates
    r, t = s.paddle_radius, Paddle.BLADE_T
    m_b = density * np.pi * r * r * t
    I_b = np.diag([m_b * (3 * r * r + t * t) / 12.0] * 2 + [0.5 * m_b * r * r])
    a0, a1 = -(s.paddle_offset - HANDLE_START), -r        # handle along the approach axis, relative to the blade centre
    half = np.array([HANDLE_HALF_W, 0.5 * (a1 - a0), HANDLE_HALF_T])
    m_h = density * float(np.prod(2 * half))
    a, b, c = 2 * half
    I_h = m_h / 12.0 * np.diag([b * b + c * c, a * a + c * c, a * a + b * b])
    parts = [(m_b, c0, Fh @ I_b @ Fh.T), (m_h, c0 + Fh @ np.array([0.0, 0.5 * (a0 + a1), 0.0]), Fh @ I_h @ Fh.T)]
    m, com, I = parts[0]
    m, com, I = _composite(m, com, I, *parts[1])
    return {"host": int(host), "mass": float(m), "com_host": Ra @ com + pa, "inertia_host": Ra @ I @ Ra.T, "mass_blade": float(m_b),
            "mass_handle": float(m_h), "density": float(density), "com_hand": com}


# ----------------------------------------------------------------------------------------------------------------- arms
class _FixedArm:
    """Fixed-base dynamic Panda (DynamicPanda, semi-implicit Euler at the torque period)."""

    floating = False

    def __init__(self, q0, tree, dt) -> None:
        self.robot = DynamicPanda(q0, S_HOLD, dt=dt, tree=tree)
        self.robot.ctrl.grip_mode = "position"
        self.dyn, self.dt = self.robot.dyn, dt
        self.host = self.dyn.body_index("hand")
        self.attach = self.dyn.tree.attach["hand"]

    @property
    def cmd_log(self):
        return self.robot.cmd_log

    @property
    def z(self):
        return self.robot.z

    @property
    def zd(self):
        return self.robot.zd

    def control(self, ref):
        self.tau, self.M, self.h = self.robot.control(ref)
        return self.tau

    def advance(self, loads):
        R = self.robot
        Q = None
        if loads:
            jac = R.jacobians([("hand", x) for _, _, x in loads])
            Q = R.generalized_force(jac, [F for F, _, _ in loads], [T for _, T, _ in loads])
        self.z1, self.zd1 = R.advance(self.tau, self.M, self.h, Q)

    def commit(self):
        self.robot.commit(self.z1, self.zd1, self.tau)

    def state_at(self, frac):
        """The arm inside the running step (semi-implicit Euler: z0 + s dt zd1, velocity zd1)."""
        return (self.robot.z + frac * self.dt * self.zd1, self.zd1)

    def committed(self):
        return (self.robot.z.copy(), self.robot.zd.copy())

    def hand_pose(self, st):
        z = st[0]
        return self.robot.body_pose("hand", z)

    def point_velocity(self, st, x):
        Jv, Jw = self.dyn.point_jacobian(st[0], "hand", x)
        return Jv @ st[1], Jw @ st[1]

    def eff_mass(self, st, x, n):
        Jv, _ = self.dyn.point_jacobian(st[0], "hand", x)
        M = self.dyn.mass_matrix(st[0])
        j = n @ Jv
        return 1.0 / float(j @ np.linalg.solve(M, j))

    def q_of(self, st):
        return st[0][:7]


class _FloatingArm:
    """Free-floating Panda (PandaFloatingBase, g = 0) with computed torque on the joint block (Schur complement)."""

    floating = True

    def __init__(self, q0, tree, dt, integrator="rk4", base_payload=None) -> None:
        self.fb = PandaFloatingBase(gravity=(0.0, 0.0, 0.0), tree=tree, base_payload=base_payload)
        self.dyn = self.fb
        self.dt, self.integrator = dt, integrator
        self.s = self.fb.state(np.concatenate([np.asarray(q0, float), [S_HOLD]]))
        self.ctrl = PandaJointController(mode="computed_torque")
        self.ctrl.grip_mode = "position"
        M, h = self.fb.terms(self.s)
        Mt, ht = self.reduced(M, h)
        self.ctrl.reset(ht + (self.fb.D[6:, 6:] @ self.s.zd))
        self.cmd_log = []
        self.host = self.fb.body_index("hand")
        self.attach = self.fb.tree.attach["hand"]
        self.n_rk4 = 0

    @staticmethod
    def reduced(M, h):
        A = np.linalg.solve(M[:6, :6], np.concatenate([M[:6, 6:], h[:6, None]], axis=1))
        return M[6:, 6:] - M[6:, :6] @ A[:, :-1], h[6:] - M[6:, :6] @ A[:, -1]

    @property
    def z(self):
        return self.s.z

    @property
    def zd(self):
        return self.s.zd

    def control(self, ref):
        s = self.s
        M, h = self.fb.terms(s)
        Mt, ht = self.reduced(M, h)
        self.cmd_log.append(np.concatenate([np.asarray(ref[0], float)[:7], s.z[:7]]))
        self.tau = self.ctrl(s.z, s.zd, ref, Mt, ht, self.fb.D[6:, 6:], self.dt)
        self._terms = (M, h)
        return self.tau

    def advance(self, loads):
        s = self.s
        fe = fbase = None
        terms = self._terms
        if loads:
            fe, fbase = self.fb.wrench(s, [("hand", F, x, T) for F, T, x in loads])
            terms = None
        if self.integrator == "rk4":
            if _fbn.enabled():                              # the same RK4 step in C++ (RSIM_FBASE_NATIVE=0: Python)
                self.s1 = _fbn.step_rk4(self.fb, s, self.tau, self.dt, fe, fbase)
            else:
                self.s1 = self.fb.step_rk4(s, self.tau, self.dt, fe, fbase)
        else:
            self.s1 = self.fb.step(s, self.tau, self.dt, fe, fbase, terms=terms)

    def commit(self):
        self.s = self.s1

    def committed(self):
        return self.s.copy()

    def state_at(self, frac):
        s0, s1, dt = self.s, self.s1, self.dt
        if self.integrator == "euler":
            R, p = se3_exp_update(s0.R, s0.p, s1.V, frac * dt)
            return FloatingState(R, p, s0.z + frac * dt * s1.zd, s1.nu)
        x, x2, x3 = frac, frac * frac, frac ** 3
        h00, h10, h01, h11 = 2 * x3 - 3 * x2 + 1, x3 - 2 * x2 + x, -2 * x3 + 3 * x2, x3 - x2
        z = h00 * s0.z + h10 * dt * s0.zd + h01 * s1.z + h11 * dt * s1.zd
        p = h00 * s0.p + h10 * dt * (s0.R @ s0.V[3:]) + h01 * s1.p + h11 * dt * (s1.R @ s1.V[3:])
        R = s0.R @ so3_exp(frac * so3_log(s0.R.T @ s1.R))
        return FloatingState(R, p, z, (1 - frac) * s0.nu + frac * s1.nu)

    def hand_pose(self, st):
        Rw, pw = self.fb.poses(st)
        host, Ra, pa = self.attach
        return Rw[host] @ Ra, Rw[host] @ pa + pw[host]

    def point_velocity(self, st, x):
        Jv, Jw = self.fb.point_jacobian(st, "hand", x)
        return Jv @ st.nu, Jw @ st.nu

    def eff_mass(self, st, x, n):
        Jv, _ = self.fb.point_jacobian(st, "hand", x)
        M = self.fb.mass_matrix(st)
        j = n @ Jv
        return 1.0 / float(j @ np.linalg.solve(M, j))

    def q_of(self, st):
        return st.z[:7]

    def momentum(self, st=None):
        st = self.s if st is None else st
        mo = _fbn.momentum(self.fb, st) if _fbn.enabled() else self.fb.momentum(st)
        return mo["H_O"], mo["L"], mo


# ----------------------------------------------------------------------------------------------------------------- scene
class DynamicSpacePingPong(SpacePingPong):
    """The scene of :class:`SpacePingPong` on the dynamic arm (module docstring)."""

    LAT_ALLOW = 0.030      # orbit (free base): the ball may meet the blade this far from its centre [m] (blade radius 75 mm)

    def __init__(self, s: Settings, d: DynamicSettings | None = None) -> None:
        self.d = DynamicSettings() if d is None else d
        self.arm = None
        self.wall_arm = 0.0
        self.wall_plan = 0.0
        super().__init__(s)                               # plans the first hit with the kinematic IK; replanned below on the dynamic arm
        if abs(s.h - self.d.arm_dt) > 1e-15:
            raise ValueError("the ball's flight step must equal the torque period")
        floating = bool(self.env.wall)
        grav = (0.0, 0.0, 0.0) if floating else (0.0, 0.0, -self.env.g)
        tree = panda_tree(gravity=grav)
        self.payload = paddle_payload(tree, s, self.d.density)
        pl = self.payload
        tree = with_payload(tree, pl["host"], pl["mass"], pl["com_host"], pl["inertia_host"])
        if floating:
            self.IK_TOL = self.d.plan_tol
            self.arm = _FloatingArm(self.q_home, tree, self.d.arm_dt, self.d.fb_integrator, self.d.base_payload)
        else:
            self.arm = _FixedArm(self.q_home, tree, self.d.arm_dt)
        self.k = 0
        self.pending: dict[int, list] = {}
        self.log = {k: [] for k in ("t", "q", "qd", "q_ref", "tau", "base_p", "base_R", "H", "L")}
        self.hit_log: list[dict] = []
        self.hits = {k: np.zeros(7, int) for k in ("rate", "velocity_guard", "torque")}   # torque periods with a controller limit active
        self._open = []                                   # impact records waiting for their last impulse step (impulse balance)
        self.traj = Quintic(self.q_home)
        self.plans = []
        self.plan_next(self.t)

    # ------------------------------------------------------------------ geometry of the actual arm
    def _paddle_from_hand(self, Rh, ph):
        """(face centre, normal, frame) from the world pose of the hand (as Paddle.pose of PandaArm.fk)."""
        Te = Rh @ R_HAND_EE
        F = np.column_stack([Te[:, 2], Te[:, 0], Te[:, 1]])
        p_end = ph + self.s.paddle_offset * Rh[:, 2]
        return p_end + 0.5 * Paddle.BLADE_T * F[:, 2], F[:, 2].copy(), F

    def _st(self, t):
        frac = min(max((t - self._t0) / self.d.arm_dt, 0.0), 1.0)
        return self.arm.state_at(frac)

    def paddle_gap(self, t, x):
        if self.arm is None:
            return super().paddle_gap(t, x)
        st = self._st(t)
        p, n, _ = self._paddle_from_hand(*self.arm.hand_pose(st))
        d = x - p
        dn = float(d @ n)
        lat = float(np.linalg.norm(d - dn * n))
        return dn - self.R, lat, p, n, st

    def pad_velocity(self, t):
        if self.arm is None:
            return super().pad_velocity(t)
        st = self._st(t)
        p, _, _ = self._paddle_from_hand(*self.arm.hand_pose(st))
        return self.arm.point_velocity(st, p)[0]

    # ------------------------------------------------------------------ planning on the floating base
    def _base_twist(self, R, p, z, zd, H, L):
        st = FloatingState(R, p, z, np.zeros(self.arm.fb.nv))
        M = self.arm.fb.mass_matrix(st)
        hb = np.concatenate([R.T @ (H - np.cross(p, L)), R.T @ L])
        return np.linalg.solve(M[:6, :6], hb - M[:6, 6:] @ zd), M

    PREDICT_H = 4.0e-3     # [s] step of the base prediction (RK2 on SE(3)) along the planned joint path

    def _predict_base(self, t0, t1, segs, R, p, H, L, h=None):
        """Base pose at t1 along the joint path ``segs`` from (R, p) at t0 with the robot momentum (H, L) (RK2 on SE(3))."""
        h = self.PREDICT_H if h is None else h
        tq = Quintic.__new__(Quintic)
        tq.segs = segs

        def zz(t):
            q, qd, _ = tq.eval(t)
            return np.concatenate([q, [S_HOLD]]), np.concatenate([qd, [0.0]])

        n = max(int(np.ceil((t1 - t0) / h)), 1)
        hh = (t1 - t0) / n
        t = t0
        for _ in range(n):
            V1, _ = self._base_twist(R, p, *zz(t), H, L)
            Rm, pm = se3_exp_update(R, p, V1, 0.5 * hh)
            V2, _ = self._base_twist(Rm, pm, *zz(t + 0.5 * hh), H, L)
            R, p = se3_exp_update(R, p, V2, hh)
            t += hh
        return R, p

    def _robot_momentum_after(self):
        """Robot momentum (H_O, L) after every impulse already found (the committed state plus the loads still to be applied)."""
        H, L, _ = self.arm.momentum()
        for k, loads in list(self.pending.items()) + [(self.k, getattr(self, "_loads", []))]:
            if k < self.k:
                continue
            for F, T, x in loads:
                L = L + F * self.d.arm_dt
                H = H + (T + np.cross(x, F)) * self.d.arm_dt
        return H, L

    def _gen_jacobian(self, Rb, pb, z1, x, H, L):
        """Generalised Jacobian (Umetani and Yoshida 1989) of the world point ``x`` fixed to the hand, joints 1-7, and the drift of the point
        and of the hand's rotation from the momentum alone: ``[v; w] = Jg qd + drift`` at the base pose (Rb, pb) and joints z1."""
        A = self.arm
        st = FloatingState(Rb, pb, z1, np.zeros(A.fb.nv))
        Jv, Jw = A.fb.point_jacobian(st, "hand", x)
        V0, M = self._base_twist(Rb, pb, z1, np.zeros(8), H, L)
        G = np.linalg.solve(M[:6, :6], M[:6, 6:])
        Jg = np.vstack([Jv[:, 6:] - Jv[:, :6] @ G, Jw[:, 6:] - Jw[:, :6] @ G])[:, :7]
        return Jg, np.concatenate([Jv[:, :6] @ V0, Jw[:, :6] @ V0])

    def _paddle_joints(self, t_now, ti, p, n, un):
        """Floating base: the joints at the hit such that the face, on the base pose predicted along the planned path, has the normal ``n``,
        the ball's contact point on its plane through ``p`` and the ball within ``LAT_ALLOW`` of the blade centre (Gauss-Newton on q1 with
        the generalised Jacobian, the residual from the full prediction); the joint speeds from the generalised Jacobian with the drift of
        the momentum."""
        if self.arm is None or not self.arm.floating:
            return super()._paddle_joints(t_now, ti, p, n, un)
        A = self.arm
        H, L = self._robot_momentum_after()
        s0 = A.s
        t0 = self.k * self.d.arm_dt
        if _fbn.enabled():                                  # the whole loop below in one C++ call (RSIM_FBASE_NATIVE=0: Python)
            q1, qd1, res, it, lat, Rb, pb, face = _fbn.paddle_joints(
                A.fb, self.pad, t_now, ti, p, n, un, self.traj.segs, s0.R, s0.p, H, L, t0, self.PREDICT_H, self.d.plan_iter,
                self.d.plan_tol, self.LAT_ALLOW, S_HOLD)
            self._plan_info = {"base_iter": it, "plan_residual": float(res), "ball_offset_on_blade_m": lat, "base_pred_p": pb.tolist(),
                               "base_pred_rot_deg": float(np.degrees(np.linalg.norm(so3_log(Rb)))), "face_plan": face.tolist()}
            return q1, qd1, res
        Rb, pb = self._predict_base(t0, ti, self.traj.segs, s0.R, s0.p, H, L)
        q1, _ = self.pad.ik(Rb.T @ (p - pb), Rb.T @ n, self.traj.eval(ti)[0])
        res, it, lat = np.inf, 0, 0.0
        for it in range(1, self.d.plan_iter + 1):
            z1 = np.concatenate([q1, [S_HOLD]])
            Rh, ph = A.hand_pose(FloatingState(Rb, pb, z1, np.zeros(A.fb.nv)))
            face, nn, _ = self._paddle_from_hand(Rh, ph)
            Jg, drift = self._gen_jacobian(Rb, pb, z1, face, H, L)
            qd1 = np.linalg.pinv(Jg) @ (np.concatenate([un * n, np.zeros(3)]) - drift)
            segs, _, _ = self.traj.candidate(t_now, ti, q1, qd1)
            Rb, pb = self._predict_base(t0, ti, segs, s0.R, s0.p, H, L)
            Rh, ph = A.hand_pose(FloatingState(Rb, pb, z1, np.zeros(A.fb.nv)))
            face, nn, _ = self._paddle_from_hand(Rh, ph)
            d = face - p
            dn = float(d @ n)
            dl = d - dn * n
            lat = float(np.linalg.norm(dl))
            c = np.cross(nn, n)
            rot = c / max(np.linalg.norm(c), 1e-30) * np.arctan2(np.linalg.norm(c), nn @ n)
            exc = max(lat - self.LAT_ALLOW, 0.0)
            res = max(abs(dn), float(np.linalg.norm(rot)), exc)
            if res < self.d.plan_tol:
                break
            Jg, _ = self._gen_jacobian(Rb, pb, z1, face, H, L)
            Pn = np.eye(3) - np.outer(n, n)
            rows, rhs = [n @ Jg[:3], Pn @ Jg[3:]], [[-dn], Pn @ rot]
            if exc > 0.0:
                u = dl / lat
                rows.append(u @ Jg[:3])
                rhs.append([-exc])
            Ar = np.vstack(rows)
            dq = np.linalg.pinv(Ar, rcond=1e-9) @ np.concatenate(rhs)
            nq = np.linalg.norm(dq)
            if nq > 0.2:
                dq *= 0.2 / nq
            q1 = np.clip(q1 + dq, self.pad.arm.q_min, self.pad.arm.q_max)
        self._plan_info = {"base_iter": it, "plan_residual": float(res), "ball_offset_on_blade_m": lat, "base_pred_p": pb.tolist(),
                           "base_pred_rot_deg": float(np.degrees(np.linalg.norm(so3_log(Rb)))), "face_plan": face.tolist()}
        return q1, qd1, res

    def plan_next(self, t_now):
        t0 = time.perf_counter()
        super().plan_next(t_now)
        self.wall_plan += time.perf_counter() - t0

    # ------------------------------------------------------------------ time stepping
    def step(self, dt):
        """Advance by whole torque periods to the one nearest the target time (the sum of the ``dt`` asked so far)."""
        self._t_target = getattr(self, "_t_target", 0.0) + dt
        n = int(round(self._t_target / self.d.arm_dt)) - self.k
        for _ in range(max(n, 0)):
            if self.failed is not None:
                break
            self._arm_step()

    def _arm_step(self):
        h = self.d.arm_dt
        self._t0 = t0 = self.k * h
        t1 = t0 + h
        q, qd, qdd = self.traj.eval(t0)                           # the analytic quintic and its derivatives at the torque period
        w0 = time.perf_counter()
        tau = self.arm.control((q, qd, qdd, S_HOLD, 0.0))
        self._loads = self.pending.pop(self.k, [])
        self.arm.advance(self._loads)
        self.wall_arm += time.perf_counter() - w0
        self._ball(t1)
        w0 = time.perf_counter()
        self.arm.commit()
        self.k += 1
        self.t = self.k * h
        L = self.log
        L["t"].append(t0)
        L["q"].append(self.arm.z[:7].copy())
        L["qd"].append(self.arm.zd[:7].copy())
        L["q_ref"].append(q)
        L["tau"].append(np.asarray(tau[:7], float).copy())
        c = self.arm.robot.ctrl if not self.arm.floating else self.arm.ctrl
        for name, flag in (("rate", c.rate_limited), ("velocity_guard", c.vel_guard), ("torque", c.saturated)):
            self.hits[name] += np.asarray(flag, int)
        if self.arm.floating:
            st = self.arm.s
            L["base_p"].append(st.p.copy())
            L["base_R"].append(st.R.copy())
            if self.k % 10 == 0 or self._open:
                Hm, Lm, _ = self.arm.momentum()
                L["H"].append(np.concatenate([[self.t], Hm]))
                L["L"].append(np.concatenate([[self.t], Lm]))
        for rec in list(self._open):
            if self.k > rec["last_step"]:
                if self.arm.floating:
                    Hm, Lm, _ = self.arm.momentum()
                    rec["dL_robot"] = (Lm - np.asarray(rec["L_before"])).tolist()
                    rec["dH_robot"] = (Hm - np.asarray(rec["H_before"])).tolist()
                self._open.remove(rec)
        self.wall_arm += time.perf_counter() - w0

    def _ball(self, t_end):
        """The ball over the running arm step (the flight and the contacts of SpacePingPong.step, the paddle of the actual arm)."""
        t0w = time.perf_counter()
        while self.t < t_end - 1e-12 and self.failed is None:
            h = t_end - self.t
            x1, v1 = self.flight.rk4(self.x, self.v, self.omega, h)
            gp = self.paddle_gap(self.t + h, x1)
            hit_p = gp[0] <= 0.0 and gp[1] <= self.s.paddle_radius and (self.v - self.pad_velocity(self.t + h)) @ gp[3] < 0
            hit_w = self.z_wall is not None and x1[2] + self.R >= self.z_wall and v1[2] > 0
            if not (hit_p or hit_w):
                self._advance(x1, v1, h)
                continue
            lo, hi = 0.0, h
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                xm, _ = self.flight.rk4(self.x, self.v, self.omega, mid)
                inside = (self.paddle_gap(self.t + mid, xm)[0] <= 0.0) if hit_p else (xm[2] + self.R >= self.z_wall)
                lo, hi = (lo, mid) if inside else (mid, hi)
            xm, vm = self.flight.rk4(self.x, self.v, self.omega, hi)
            self._advance(xm, vm, hi)
            if hit_p:
                self._paddle_impact()
            else:
                Rf = np.column_stack([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])
                imp = self._shell_impact(self.t, "wall", Rf, np.zeros(3))
                self.e_wall = float(imp.e)
            self.wall_total += time.perf_counter() - t0w
            t0w = time.perf_counter()
            self.plan_next(self.t)
        self.wall_total += time.perf_counter() - t0w

    def _paddle_impact(self):
        A = self.arm
        _, _, p, n, st = self.paddle_gap(self.t, self.x)
        Rf = self._paddle_from_hand(*A.hand_pose(st))[2]
        cp = self.x - self.R * n
        u, w_pad = A.point_velocity(st, cp)                        # contact point of the ACTUAL arm (without this impact's force)
        first = not any(i.surface == "paddle" for i in self.impacts)
        x_ball = self.x.copy()
        imp = self._shell_impact(self.t, "paddle", Rf, u, record=self.s.record_closeup and first)
        vin_n = (imp.v_in - u) @ n
        self.e_est = float(-((imp.v_out - u) @ n) / vin_n)
        self.t_last_impact_z = self.x[2]
        self._rise_model = self._fly_vertical(float(imp.v_out[2]))[0] if self.env.g > 0 else None
        # impulse of the ball and its moment, applied to the hand over the contact duration
        r = self.last_bounce
        P = self.ball.mass * (imp.v_out - imp.v_in)
        dH = Rf @ (np.asarray(r["L_out"], float) - np.asarray(r["L_in"], float))
        h = self.d.arm_dt
        ta, tb = self.t, self.t + max(float(imp.t_contact), 1e-9)
        shares = {}
        k = self.k
        while k * h < tb:
            ov = min(tb, (k + 1) * h) - max(ta, k * h)
            if ov > 0:
                shares[k] = ov / (tb - ta)
            k += 1
        rec = {"t": self.t, "P": P.tolist(), "dH": dH.tolist(), "x_ball": x_ball.tolist(), "shares": {str(a): b for a, b in shares.items()},
               "last_step": max(shares), "t_contact": float(imp.t_contact)}
        m_eff = A.eff_mass(st, x_ball, n)
        zd_without = np.array(A.zd1 if not A.floating else A.s1.nu, float)
        for kk, f in shares.items():
            load = (-P * f / h, -dH * f / h, x_ball)
            if kk == self.k:
                self._loads = self._loads + [load]
            else:
                self.pending.setdefault(kk, []).append(load)
        if A.floating:
            Hm, Lm, _ = A.momentum()
            rec["H_before"], rec["L_before"] = Hm.tolist(), Lm.tolist()
            rec["dL_expected"] = (-P).tolist()
            rec["dH_expected"] = (-(dH + np.cross(x_ball, P))).tolist()
        w0 = time.perf_counter()
        A.advance(self._loads)                                     # the step retaken with the impulse share
        self.wall_arm += time.perf_counter() - w0
        zd_with = np.array(A.zd1 if not A.floating else A.s1.nu, float)
        # the contact point's velocity change in this step against the effective-mass prediction of this step's share
        st_wo = A.state_at(1.0)
        if A.floating:
            Jv = A.fb.point_jacobian(st_wo, "hand", x_ball)[0]
        else:
            Jv = A.dyn.point_jacobian(st_wo[0], "hand", x_ball)[0]
        dv_n = float(n @ (Jv @ (zd_with - zd_without)))
        rec.update(m_eff_kg=m_eff, dv_n_step=dv_n, dv_n_pred=float(-(P @ n) * shares[self.k] / m_eff))
        self._open.append(rec)
        # tracking at the impact: actual against the reference / plan
        q_ref, qd_ref, _ = self.traj.eval(self.t)
        plan = next((pl for pl in reversed(self.plans) if pl["t_plan"] <= self.t + 1e-12), None)
        q_act = A.q_of(st)
        if not A.floating:
            p_ref, n_ref, _ = self.pad.pose(q_ref)
        else:
            p_ref, n_ref = np.asarray(plan.get("face_plan", np.asarray(plan["x"]) - self.R * np.asarray(plan["n"]))), np.asarray(plan["n"])
        p_face = p
        rec.update(q_err_max_rad=float(np.abs(q_act - q_ref).max()), face_err_mm=1e3 * float(np.linalg.norm(p_face - p_ref)),
                   normal_err_deg=float(np.degrees(np.arccos(np.clip(n @ n_ref, -1, 1)))),
                   u_actual=u.tolist(), u_n_actual=float(u @ n), u_n_planned=float(plan["u_n"]) if plan else None,
                   omega_paddle=w_pad.tolist(), t_planned=float(plan["t_impact"]) if plan else None,
                   v_out=imp.v_out.tolist(), e=float(imp.e), lateral_mm=1e3 * float(np.linalg.norm((x_ball - p) - ((x_ball - p) @ n) * n)))
        if A.floating:
            rec["base_p"] = st.p.tolist()
            rec["base_rot_deg"] = float(np.degrees(np.linalg.norm(so3_log(st.R))))
        self.hit_log.append(rec)

    # ------------------------------------------------------------------ outputs
    @property
    def q_actual(self):
        return self.arm.z[:7].copy()


def _limits_outside(t, q, t_imp, dt, before: float = 2e-3, after: float = 10e-3) -> dict:
    """Largest fractions of the joint limits of the measured motion outside the impacts (the stretches between ``t_i - before`` and the next
    ``t_i + after``): the motion the controller makes, without the velocity jump of the impulse itself."""
    from ..robot.franka_limits import motion_limits

    t, q = np.asarray(t), np.asarray(q)
    keep = np.ones(len(t), bool)
    for ti in t_imp:
        keep &= ~((t > ti - before) & (t < ti + after))
    out = {}
    idx = np.flatnonzero(keep)
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(idx) else []
    for r in runs:
        if len(r) < 8:
            continue
        m = motion_limits(t[r], q[r])
        for k in ("pos", "vel", "acc", "jerk"):
            out[k] = max(out.get(k, 0.0), m[f"{k}_fraction_max"])
    return {f"{k}_fraction_max": v for k, v in out.items()}


def dynamic_summary(sim: DynamicSpacePingPong) -> dict:
    """The dynamic-arm fields of the run summary: paddle payload, limits (reference and measured at 1 kHz), tracking, torques, the impacts on
    the arm (impulse, effective mass, impulse balance in orbit), the base motion in orbit."""
    L = {k: np.asarray(v) for k, v in sim.log.items() if len(v)}
    A = sim.arm
    tau = L["tau"]
    e = np.abs(L["q"] - L["q_ref"])
    c = A.robot.ctrl if not A.floating else A.ctrl
    pl = sim.payload
    out = {"arm": "dynamic (Featherstone Panda, computed torque at 1 kHz, the quintic reference with its derivatives)",
           "base": "free-floating (link0 alone, g = 0)" if A.floating else "fixed (on the ground)",
           "integrator": (sim.d.fb_integrator if A.floating else "semi-implicit Euler"), "arm_dt": sim.d.arm_dt,
           "paddle_payload": {"mass_kg": pl["mass"], "mass_blade_kg": pl["mass_blade"], "mass_handle_kg": pl["mass_handle"],
                              "density_kg_m3": pl["density"], "com_hand_m": np.asarray(pl["com_hand"]).tolist(),
                              "source": "limba (Terminalia superba), specific gravity 0.54 at 12 % MC, CIRAD Tropix 'Afara' 2023"},
           "franka_limits": robot_limits_summary(A),
           "measured_limits_outside_impacts": _limits_outside(L["t"], L["q"], [h["t"] for h in sim.hit_log], sim.d.arm_dt),
           "controller_limit_hits_periods": {k: v.tolist() for k, v in sim.hits.items()},
           "tracking_q_err_max_rad": float(e.max()), "tracking_q_err_rms_rad": float(np.sqrt((e ** 2).mean())),
           "tau_peak_Nm": np.abs(tau).max(0).tolist(), "tau_peak_over_limit": (np.abs(tau).max(0) / PANDA_TAU_MAX).tolist(),
           "saturated_now": np.asarray(c.saturated).tolist(),
           "wall_arm_s": sim.wall_arm, "wall_plan_s": sim.wall_plan}
    H = sim.hit_log
    if H:
        def arr(k):
            return np.array([h[k] for h in H if h.get(k) is not None], float)
        out["impacts_on_arm"] = {
            "n": len(H), "impulse_N_s_mean": float(np.mean([np.linalg.norm(h["P"]) for h in H])),
            "spin_impulse_N_m_s_max": float(max(np.linalg.norm(h["dH"]) for h in H)),
            "m_eff_kg_min": float(arr("m_eff_kg").min()), "m_eff_kg_max": float(arr("m_eff_kg").max()),
            "dv_n_step_over_pred_max_dev": float(np.abs(arr("dv_n_step") / arr("dv_n_pred") - 1.0).max()),
            "face_err_mm_max": float(arr("face_err_mm").max()), "face_err_mm_mean": float(arr("face_err_mm").mean()),
            "normal_err_deg_max": float(arr("normal_err_deg").max()), "q_err_at_impact_max_rad": float(arr("q_err_max_rad").max()),
            "u_n_actual_mean": float(arr("u_n_actual").mean()),
            "u_n_err_max": float(np.abs(arr("u_n_actual") - arr("u_n_planned")).max()),
            "t_hit_err_ms_max": 1e3 * float(np.abs(arr("t") - arr("t_planned")).max()),
            "lateral_mm_max": float(arr("lateral_mm").max()),
        }
        if A.floating:
            bal = [(np.linalg.norm(np.subtract(h["dL_robot"], h["dL_expected"])) / np.linalg.norm(h["dL_expected"]),
                    np.linalg.norm(np.subtract(h["dH_robot"], h["dH_expected"])) / np.linalg.norm(h["dH_expected"]))
                   for h in H if "dL_robot" in h]
            if bal:
                b = np.array(bal)
                out["impacts_on_arm"]["impulse_balance_rel_err_max"] = {"linear": float(b[:, 0].max()), "angular": float(b[:, 1].max())}
    if A.floating:
        P, R = L["base_p"], L["base_R"]
        ang = np.degrees([np.linalg.norm(so3_log(r)) for r in R])
        Hm, Lm = L["H"], L["L"]
        # momentum drift between paddle impacts (no external force there): largest change over a stretch free of impulse steps
        t_imp = [h["t"] for h in H]
        drift_L, drift_H = 0.0, 0.0
        edges = [0.0] + t_imp + [sim.t]
        for a, b in zip(edges[:-1], edges[1:]):
            m = (Lm[:, 0] > a + 3e-3) & (Lm[:, 0] < b - 1e-9)
            if m.sum() > 1:
                drift_L = max(drift_L, float(np.linalg.norm(Lm[m, 1:] - Lm[m, 1:][0], axis=1).max()))
                drift_H = max(drift_H, float(np.linalg.norm(Hm[m, 1:] - Hm[m, 1:][0], axis=1).max()))
        out["floating_base"] = {
            "base_payload": sim.d.base_payload, "base_mass_kg": A.fb.base_inertial[0], "system_mass_kg": A.fb.mass_total,
            "base_displacement_final_m": (P[-1] - P[0]).tolist(), "base_displacement_max_m": float(np.linalg.norm(P - P[0], axis=1).max()),
            "base_rotation_final_deg": float(ang[-1]), "base_rotation_max_deg": float(ang.max()),
            "robot_L_final_N_s": Lm[-1, 1:].tolist(), "robot_H_O_final_N_m_s": Hm[-1, 1:].tolist(),
            "momentum_drift_between_impacts": {"L_N_s": drift_L, "H_N_m_s": drift_H,
                                               "per_impact_impulse_N_s": out.get("impacts_on_arm", {}).get("impulse_N_s_mean")},
        }
    return out
