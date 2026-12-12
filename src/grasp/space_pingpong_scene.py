"""Space ping-pong: the Franka Panda keeps a ping-pong ball bouncing on a rigid paddle in four environments (``pingpong_env.ENVIRONMENTS``).

Physics
* Ball in flight: rigid sphere (:class:`~src.grasp.pingpong_env.Flight`: gravity, buoyancy, added mass, drag Cd(Re), Magnus lift by Loth 2008;
  vacuum: gravity only), RK4 with step ``h``; the contact instant is found by bisection on the gap to the paddle plane (and the wall in orbit).
* Every impact (paddle and wall) is computed on the shell FEM of the ball (:class:`~src.grasp.shell_ball.ShellBall` through
  :func:`~src.grasp.pingpong_env.shell_ball`: 600 BLT elements, rigid-body projection, real initial spin, the sealed air as an enclosed gas) in
  the frame of the paddle's contact point: the ball's velocity relative to the paddle point and its spin are rotated into the paddle frame (normal
  = local z), the shell bounces on a rigid plane, the outgoing velocity and spin are rotated back and the paddle point's velocity added. The paddle
  is rigid, flat, of infinite mass (it is moved by the position-controlled arm; the Panda's effective mass at the hand is three orders of magnitude
  above 2.7 g); its rotation during the 0.6 ms contact is neglected (below 1 mrad) as is gravity during the contact. Coulomb friction ``mu``
  (0.25, ESTIMATE for a hard blade without rubber). The paddle is a hard flat blade: no rubber model, no restitution coefficient anywhere.
* The Panda is kinematic here: perfect tracking of the planned joint trajectories (quintic in joint space between impacts). The dynamic
  arm (torque-controlled Featherstone Panda, the paddle as a payload of the hand, the impact impulses applied back to the hand; in orbit a
  free-floating base) is :mod:`src.grasp.space_pingpong_dynamic`, on the same controller.
* Franka's published joint limits (:mod:`src.robot.franka_limits`: position, speed, acceleration 15, 7.5, 10, 12.5, 15, 20, 20 rad/s^2,
  jerk 7500, 3750, 5000, 6250, 7500, 10000, 10000 rad/s^3) are checked on every planned segment (analytic derivatives of the quintic);
  a plan that violates one is REPLANNED within them (see "Limits" below), not clipped.

Controller (uses the measured ball state, a model of the flight, and estimates learnt from the measured impacts)
* After every impact (and every wall bounce in orbit) the next paddle impact is predicted with the flight model of the environment (step 2 ms):
  the instant the ball's centre comes down to the hit height plus one radius, its position and incoming velocity v_in.
* Wanted outgoing velocity v_out: the vertical part for the target apex (rise ``apex`` of the ball centre above the impact; with drag found
  by a 1-D shooting on the vertical flight) times a feedback gain learnt from the measured apexes; the horizontal part returns the ball to the
  home point over the predicted airtime. In orbit (no apex) the outgoing speed is sqrt(2 g_Earth apex) towards the wall at the apex height.
* The controller chooses the paddle normal along v_out - v_in and solves for the blade speed that produces
  the desired normal velocity in the shell FEM. Predicted wall rebounds use the same shell solve.


Limits (2026-11-15 l). The segment to the next impact and the stop segment after it are checked against the joint position, speed,
acceleration and jerk limits on the analytic quintic (sampled every 0.5 ms). A plan that violates one is replanned with the controller's
own freedoms, in this order: (1) in orbit a smaller rise of the outgoing speed at this hit (the ramp towards sqrt(2 g_Earth apex) is a
choice of the controller: the outgoing v_z is lowered in steps towards the incoming |v_z|, last a passive block with the paddle at
rest at the hit); (2) a later hit: the ball is intercepted
lower on its predicted path (1 to 6 cm below the nominal hit height, more time for the move); (3) both. The stop segment (rest after
the impact if no new plan follows) is lengthened from 0.3 s until it is within the limits. If no candidate is within the limits the
replan is rejected and the running plan (accepted earlier, within the limits, ending at rest) stays: the controller never commands a
move outside the limits (``plans[-1]["rejected"]``; the ball may then be missed).
Before 2026-11-15 l the acceleration was checked against 15 rad/s^2 (joints 1-4) and 20 (5-7) only, after the plan, and no jerk check.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq

from ..robot import floating_base_native as _fbn
from ..robot.panda import Q_READY, PandaArm
from .arm import make_T
from .shell_ball import contact_frame
from .pingpong_env import ENVIRONMENTS, Flight, ball_at, describe, shell_ball

from ..robot.franka_limits import Q_MAX, Q_MIN, QD_MAX, QDD_MAX, QDDD_MAX  # noqa: E402  published FER limits (were [15]*4 + [20]*3)

G_EARTH = 9.81


def segment_limits(c, T: float, dt: float = 5e-4) -> dict:
    """Largest fraction of Franka's joint position (from the range centre), speed, acceleration and jerk limits on the quintic segment
    with coefficients ``c`` (6, 7) over ``[0, T]`` (analytic derivatives, sampled every ``dt`` and at both ends)."""
    s = np.linspace(0.0, T, max(int(np.ceil(T / dt)) + 1, 3))
    one, z = np.ones_like(s), np.zeros_like(s)
    P = np.stack([one, s, s ** 2, s ** 3, s ** 4, s ** 5], 1)
    D1 = np.stack([z, one, 2 * s, 3 * s ** 2, 4 * s ** 3, 5 * s ** 4], 1)
    D2 = np.stack([z, z, 2 * one, 6 * s, 12 * s ** 2, 20 * s ** 3], 1)
    D3 = np.stack([z, z, z, 6 * one, 24 * s, 60 * s ** 2], 1)
    cen, half = 0.5 * (Q_MAX + Q_MIN), 0.5 * (Q_MAX - Q_MIN)
    f = {"pos": np.abs(P @ c - cen).max(0) / half, "vel": np.abs(D1 @ c).max(0) / QD_MAX, "acc": np.abs(D2 @ c).max(0) / QDD_MAX,
         "jerk": np.abs(D3 @ c).max(0) / QDDD_MAX}
    out = {k: float(v.max()) for k, v in f.items()}
    out["worst"] = max(out.values())
    out["joint_acc_max"] = int(np.argmax(f["acc"])) + 1
    return out


@dataclass
class Settings:
    env: str = "earth"
    sigma_y_cal: float = 27.49e6          # yield stress calibrated to the ITTF drop (examples/g_space_pingpong/data/calibration.json)
    apex: float = 0.30                    # rise of the ball centre above its centre at the impact [m]
    home: tuple = (0.55, 0.0, 0.35)       # blade face centre at a nominal impact [m]
    t_end: float = 12.0
    paddle_radius: float = 0.075          # blade, 150 mm across (table tennis blades are about 150 x 158 mm)
    paddle_offset: float = 0.255          # blade centre along the hand's approach axis from the flange [m] (handle 0.075 to 0.18)
    mu: float = 0.25                      # ball-blade Coulomb friction (ESTIMATE)
    h: float = 1.0e-3                     # flight step [s]
    shell_threads: int = 4
    fps: float = 60.0                     # saved states per second
    e_guess: float = 0.90             # legacy input; impact ratios are output diagnostics
    magnus: bool = True
    release_speed: float = 1.2            # orbit: the ball is pushed off the wall at this speed (first impact after 0.25 s, as the Earth drop)
    ramp: float = 1.4                     # orbit: the outgoing speed is raised by at most this factor per hit, up to sqrt(2 g_Earth apex)
    start_offset: tuple = (0.03, -0.02)    # the ball starts this far (x, y) from above the home point [m] (the controller brings it back)
    record_closeup: bool = False          # shell snapshots of the first paddle impact for the slow-motion close-up
    closeup_dt: float = 2.0e-5


class Quintic:
    """Joint trajectory made of quintic segments (position, velocity and acceleration continuous at the joints between segments)."""

    def __init__(self, q0) -> None:
        q0 = np.asarray(q0, float)
        self.segs = [(-1e9, 1e9, np.vstack([q0, np.zeros((5, 7))]))]

    @staticmethod
    def _coef(T, q0, v0, a0, q1, v1, a1):
        c0, c1, c2 = q0, v0, 0.5 * a0
        M = np.array([[T ** 3, T ** 4, T ** 5], [3 * T ** 2, 4 * T ** 3, 5 * T ** 4], [6 * T, 12 * T ** 2, 20 * T ** 3]])
        rhs = np.vstack([q1 - (c0 + c1 * T + c2 * T ** 2), v1 - (c1 + 2 * c2 * T), a1 - 2 * c2])
        c345 = np.linalg.solve(M, rhs)
        return np.vstack([c0, c1, c2, c345])

    def candidate(self, t0, t1, q1, v1, a1=None, hold=None, tr0: float = 0.3):
        """The segments of :meth:`plan` and their limit check, without committing: ``(segments, limits of the move, stop time tr)``. The
        stop segment (rest at ``hold`` after t1) starts at ``tr0`` and is lengthened by 25 % steps (up to 3 s) until it is within the limits."""
        q0, v0, a0 = self.eval(t0)
        a1 = np.zeros(7) if a1 is None else a1
        q1, v1 = np.asarray(q1, float), np.asarray(v1, float)
        qh = q1 if hold is None else np.asarray(hold, float)
        if _fbn.enabled():                                  # the same coefficients and checks in C++ (RSIM_FBASE_NATIVE=0: Python)
            c_move, c_stop, tr, lim = _fbn.candidate(t1 - t0, q0, v0, a0, q1, v1, a1, qh, tr0)
        else:
            c_move = self._coef(t1 - t0, q0, v0, a0, q1, v1, a1)
            tr = tr0
            while True:
                c_stop = self._coef(tr, q1, v1, a1, qh, np.zeros(7), np.zeros(7))
                if segment_limits(c_stop, tr)["worst"] <= 1.0 or tr > 3.0:
                    break
                tr *= 1.25
            lim = segment_limits(c_move, t1 - t0)
            lim["stop_worst"] = segment_limits(c_stop, tr)["worst"]
        segs = [(a, min(b, t0), c) for a, b, c in self.segs if a < t0]       # the executed history, the running segment ends at t0
        segs += [(t0, t1, c_move), (t1, t1 + tr, c_stop), (t1 + tr, 1e9, np.vstack([qh, np.zeros((5, 7))]))]
        return segs[-6:], lim, tr

    def plan(self, t0, t1, q1, v1, a1=None, hold=None):
        """From the current state at t0 to (q1, v1, a1) at t1; after t1 a segment that brings the arm to rest at ``hold`` (0.3 s, longer if
        needed for the limits), then rest. Returns the limit check of the move (:func:`segment_limits`)."""
        self.segs, lim, _ = self.candidate(t0, t1, q1, v1, a1, hold)
        return lim

    def jerk(self, t):
        for a, b, c in reversed(self.segs):
            if t >= a:
                s = t - a
                return np.array([0, 0, 0, 6, 24 * s, 60 * s ** 2]) @ c
        return np.zeros(7)

    def eval(self, t):
        for a, b, c in reversed(self.segs):
            if t >= a:
                s = t - a
                p = np.array([1, s, s ** 2, s ** 3, s ** 4, s ** 5])
                d = np.array([0, 1, 2 * s, 3 * s ** 2, 4 * s ** 3, 5 * s ** 4])
                dd = np.array([0, 0, 2, 6 * s, 12 * s ** 2, 20 * s ** 3])
                return p @ c, d @ c, dd @ c
        c = self.segs[0][2]
        return c[0], np.zeros(7), np.zeros(7)


class Paddle:
    """Panda + bat: a flat handle clamped between the fingers (the jaw axis, column 1 of :meth:`PandaArm.fk`, is the blade normal), running
    along the hand's approach axis (column 0) to the blade, whose mid-plane centre is the arm's end point (``ee_offset`` = paddle_offset from the
    flange); the hitting face is half the blade thickness along the normal."""

    BLADE_T = 0.006

    def __init__(self, s: Settings) -> None:
        self.arm = PandaArm(ee_offset=s.paddle_offset)
        self.s = s

    @staticmethod
    def frame(T):
        """Right-handed (tangent, tangent, normal) columns of the blade: (column 2, column 0 = approach, column 1 = jaw axis) of the pose."""
        return np.column_stack([T[:3, 2], T[:3, 0], T[:3, 1]])

    def pose(self, q):
        """(face centre, normal, frame) of the blade at the joints q."""
        T = self.arm.fk(q)
        F = self.frame(T)
        return T[:3, 3] + 0.5 * self.BLADE_T * F[:, 2], F[:, 2].copy(), F

    def twist(self, q, qd):
        J = self.arm.jacobian(q)
        w = J @ qd
        return w[:3], w[3:]

    def target(self, p_face, n):
        """End-effector pose whose blade face centre is ``p_face`` with normal ``n``; the approach axis is horizontal-radial (pointing away
        from the base) projected normal to n."""
        n = np.asarray(n, float) / np.linalg.norm(n)
        a = np.array([p_face[0], p_face[1], 0.0])
        a = a / np.linalg.norm(a)
        a = a - (a @ n) * n
        a /= np.linalg.norm(a)
        return make_T(np.column_stack([a, n, np.cross(a, n)]), np.asarray(p_face, float) - 0.5 * self.BLADE_T * n)

    Q_PREF = np.array([0.0, 0.2, 0.0, -2.0, 0.0, 0.75, 2.356])      # natural posture: hand forward, about horizontal, jaw axis vertical (up)

    def ik(self, p, n, q_seed, tol=1e-10, n_iter=80, null_gain=0.5):
        """5-DoF IK: the blade face centre at ``p`` with normal ``n`` (the rotation of the bat about its normal is free): damped Newton steps on
        the face position and the rotation vector from the blade normal to ``n``, the two redundant directions pulled towards Q_PREF.
        Returns (q, error norm). Runs in C++ (:mod:`src.robot.floating_base_native`) unless ``RSIM_FBASE_NATIVE=0``."""
        if _fbn.enabled():
            return _fbn.ik(self, p, n, q_seed, tol, n_iter, null_gain)
        n_des = np.asarray(n, float) / np.linalg.norm(n)
        q = np.asarray(q_seed, float).copy()
        h = 0.5 * self.BLADE_T
        err = np.inf
        for _ in range(n_iter):
            pf, nn, _ = self.pose(q)
            c = np.cross(nn, n_des)
            sn, cs = float(np.linalg.norm(c)), float(nn @ n_des)
            if sn < 1e-12:
                axis = np.zeros(3) if cs > 0 else np.cross(nn, [1.0, 0.0, 0.0] if abs(nn[0]) < 0.9 else [0.0, 1.0, 0.0])
                axis = axis / max(np.linalg.norm(axis), 1e-30)
            else:
                axis = c / sn
            e = np.concatenate([np.asarray(p, float) - pf, axis * np.arctan2(sn, cs)])
            err = float(np.linalg.norm(e))
            if err < tol:
                break
            J6 = self.arm.jacobian(q)
            T = self.arm.fk(q)
            Jw = T[:3, :3] @ J6[3:]                                    # world angular velocity (the arm's rotation rows are body-frame)
            Jp = J6[:3] + np.cross(Jw.T, h * nn).T                     # face point: v_tcp + w x (h n)
            Pn = np.eye(3) - np.outer(nn, nn)                          # the spin about the normal is free
            A = np.vstack([Jp, Pn @ Jw])
            Ap = A.T @ np.linalg.pinv(A @ A.T + 1e-10 * np.eye(6), rcond=1e-9)
            dq = Ap @ e + null_gain * (np.eye(7) - Ap @ A) @ (self.Q_PREF - q)
            nq = np.linalg.norm(dq)
            if nq > 0.3:
                dq *= 0.3 / nq
            q = np.clip(q + dq, self.arm.q_min, self.arm.q_max)
        return q, err


@dataclass
class Impact:
    t: float
    surface: str
    v_in: np.ndarray
    v_out: np.ndarray
    omega_in: np.ndarray
    omega_out: np.ndarray
    u: np.ndarray
    n: np.ndarray
    e: float
    t_contact: float
    peak_force: float
    strain_max: float
    gas_p_max: float
    plastic_J: float
    wall_s: float
    viscous_J: float
    pos: np.ndarray
    record: dict = field(default=None, repr=False)


class SpacePingPong:
    def __init__(self, s: Settings) -> None:
        self.s = s
        self.env = ENVIRONMENTS[s.env]
        self.ball = ball_at(self.env, s.sigma_y_cal)
        self.R = self.ball.radius
        self.flight = Flight(self.env, self.ball, magnus=s.magnus)
        self.pred = Flight(self.env, self.ball, magnus=s.magnus)          # the controller's model (same physics, coarser step)
        self.shell = shell_ball(self.env, self.ball, shell_threads=s.shell_threads, mu_table=s.mu)
        self.pad = Paddle(s)
        self.home = np.asarray(s.home, float)
        self.q_home, err = self.pad.ik(self.home, [0, 0, 1.0], Paddle.Q_PREF)
        if err > 1e-6:
            raise RuntimeError(f"home pose of the paddle not reachable (error {err:.2e})")
        self.traj = Quintic(self.q_home)
        self.z_c = self.home[2] + self.R                                # ball centre at a nominal impact
        self.z_wall = self.z_c + s.apex + self.R if self.env.wall else None
        self.v0 = float(np.sqrt(2.0 * G_EARTH * s.apex))               # orbit: outgoing speed (the Earth value of the same apex)
        # state
        self.t = 0.0
        x0 = self.home + np.array([s.start_offset[0], s.start_offset[1], self.R + s.apex])
        if self.env.wall:                                              # orbit: pushed off the wall towards the paddle at release_speed
            self.x, self.v = x0, np.array([0.0, 0.0, -s.release_speed])
        else:                                                          # released at rest at the apex height
            self.x, self.v = x0, np.zeros(3)
        self.omega = np.zeros(3)
        self.e_est, self.e_wall = 0., 0.
        self.kz = 1.0
        self.impacts: list[Impact] = []
        self.apexes: list[tuple] = []
        self.plans: list[dict] = []
        self.failed = None
        self.wall_shell = 0.0
        self.wall_total = 0.0
        self.t_last_impact_z = None
        self._rising = False
        self.plan_next(self.t)

    # ------------------------------------------------------------------------------------------------ prediction and plan
    def _vertical_shoot(self, rise: float) -> tuple[float, float]:
        """(v_z, airtime) for which the ball rises ``rise`` and comes back to the start height (vertical flight with the environment's drag)."""
        g = self.env.g
        vz = float(np.sqrt(2 * g * rise))
        if self.env.vacuum:
            return vz, 2 * vz / g

        fly = self._fly_vertical

        for _ in range(8):
            top, T = fly(vz)
            vz *= (rise / top) ** 0.5
        return vz, fly(vz)[1]

    def _fly_vertical(self, vz0):
        """(rise, airtime) of a vertical throw at vz0 with the controller's model."""
        if self.env.vacuum:
            return vz0 ** 2 / (2 * self.env.g), 2 * vz0 / self.env.g
        x, v, t, top = np.zeros(3), np.array([0.0, 0.0, vz0]), 0.0, 0.0
        h = 2e-3
        while True:
            x1, v1 = self.pred.rk4(x, v, np.zeros(3), h)
            top = max(top, x1[2])
            if v1[2] < 0 and x1[2] <= 0.0:
                f = x[2] / (x[2] - x1[2])
                return top, t + f * h
            x, v, t = x1, v1, t + h

    def _predicted_bounce(self, v, omega, normal, surface_speed=0.):
        frame = contact_frame(normal, v)
        surface = surface_speed * normal
        rec = self.shell.bounce(frame.T @ (v - surface), omega=frame.T @ omega)
        return frame @ rec["v_out"] + surface, frame @ rec["omega_out"]

    def predict(self, t0, x, v, omega, h=2.0e-3, z_hit=None):
        """Predicted next paddle impact (time, ball centre, velocity) with the controller's model; in orbit through a wall bounce with the
        shell impact solve. ``z_hit``: height of the ball centre at the hit (default the nominal ``z_c``)."""
        z_c = self.z_c if z_hit is None else z_hit
        t = t0
        while t < t0 + 5.0:
            x1, v1 = self.pred.rk4(x, v, omega, h)
            if self.z_wall is not None and x1[2] + self.R >= self.z_wall and v1[2] > 0:
                v1, omega = self._predicted_bounce(v1, omega, np.array([0., 0., -1.]))
            if v1[2] < 0 and x1[2] <= z_c:
                f = (x[2] - z_c) / (x[2] - x1[2])
                return t + f * h, x + f * (x1 - x), v + f * (v1 - v)
            x, v, t = x1, v1, t + h
        return None

    HIT_LOWER = (0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06)     # replanning: the ball intercepted this much lower [m] (later hit)
    VZ_STEPS = 6                                               # orbit replanning: outgoing v_z lowered in this many steps towards |v_z,in|
    IK_TOL = 1e-6                                              # a plan is accepted only with the paddle pose reached to this [m, rad]

    def _hit_target(self, t_now, ti, xi, vin, vz_scale=1.0):
        """Outgoing velocity, paddle normal and speed of a hit at (ti, xi) with incoming vin (the laws of the module docstring);
        ``vz_scale`` in [0, 1]: orbit, the outgoing v_z between its nominal value (1) and |v_z,in| (0); -1: orbit, a passive block (the
        paddle at rest at the hit, the ball returns with the restitution of the impact)."""
        passive = self.env.wall and vz_scale < 0.
        if self.env.wall:
            up = np.array([0., 0., 1.])
            if passive:
                rebound, _ = self._predicted_bounce(vin, self.omega, up)
                vz = rebound[2]
            else:
                vz = min(self.v0, self.s.ramp * abs(float(vin[2])))
                if vz > abs(vin[2]):
                    vz = abs(vin[2]) + vz_scale * (vz - abs(vin[2]))
            wall_out, _ = self._predicted_bounce(vz * up, self.omega, -up)
            T = self.s.apex * (1. / vz + 1. / abs(wall_out[2]))
        else:
            if getattr(self, "_shoot", None) is None:             # depends only on the target apex: computed once (same value every bounce)
                self._shoot = self._vertical_shoot(self.s.apex)
            vz, T = self._shoot
            vz *= self.kz
        vout = np.array([(self.home[0] - xi[0]) / T, (self.home[1] - xi[1]) / T, vz])
        n = vout - vin
        n /= np.linalg.norm(n)
        if passive:
            return vout, n, 0.
        incoming, target = float(vin @ n), float(vout @ n)
        def error(speed):
            if speed == incoming:
                return incoming - target
            predicted, _ = self._predicted_bounce(vin, self.omega, n, speed)
            return float(predicted @ n) - target
        un = brentq(error, incoming, target, xtol=2e-4)
        return vout, n, float(un)

    def _paddle_joints(self, t_now, ti, p, n, un):
        """Joints and joint speeds that put the blade face centre at ``p`` with normal ``n`` and the face moving at ``un n`` (no rotation) at
        ``ti`` (the kinematic, fixed-base arm; the floating base of orbit overrides this)."""
        q_seed = self.traj.eval(ti)[0]
        q1, err = self.pad.ik(p, n, q_seed)
        J = self.pad.arm.jacobian(q1)
        qd1 = np.linalg.pinv(J) @ np.concatenate([un * n, np.zeros(3)])
        return q1, qd1, err

    def plan_next(self, t_now):
        """Plan the paddle move to the next impact within Franka's joint limits (module docstring, "Limits")."""
        vz_scales = [1.0] + (list(np.linspace(1.0, 0.0, self.VZ_STEPS)[1:]) + [-1.0] if self.env.wall else [])
        order = [(0.0, v) for v in vz_scales] + [(dz, 1.0) for dz in self.HIT_LOWER[1:]]
        order += [(dz, v) for dz in self.HIT_LOWER[1:] for v in vz_scales[1:]]
        best, tried, pred = None, 0, {}
        for dz, vs in order:
            if dz not in pred:
                pred[dz] = self.predict(t_now, self.x, self.v, self.omega, z_hit=self.z_c - dz)
            pr = pred[dz]
            if pr is None:
                continue
            ti, xi, vin = pr
            if ti - t_now < 0.04:
                continue
            vout, n, un = self._hit_target(t_now, ti, xi, vin, vs)
            p = xi - self.R * n
            self._plan_info = {}
            q1, qd1, err = self._paddle_joints(t_now, ti, p, n, un)
            segs, lim, tr = self.traj.candidate(t_now, ti, q1, qd1)
            tried += 1
            cand = (lim["worst"] + (1e3 if err >= self.IK_TOL else 0.0), dz, vs, ti, xi, vin, vout, n, un, err, segs, lim, tr, q1, qd1,
                    dict(self._plan_info))
            if best is None or cand[0] < best[0]:
                best = cand
            if lim["worst"] <= 1.0 and err < self.IK_TOL:
                best = cand
                break
        if best is None:
            return
        _, dz, vs, ti, xi, vin, vout, n, un, err, segs, lim, tr, q1, qd1, info = best
        worst = lim["worst"]
        feasible = worst <= 1.0 and err < self.IK_TOL
        if feasible:
            self.traj.segs = segs
        else:                                                   # never command a move outside the limits: keep the running plan
            self.rejected_plans = getattr(self, "rejected_plans", 0) + 1
        self.plans.append(dict(t_plan=t_now, t_impact=ti, x=xi.tolist(), v_in=vin.tolist(), v_out=vout.tolist(), n=n.tolist(), u_n=float(un),
                               e_est=float(self.e_est), kz=float(self.kz), ik_err=float(err), limits=lim, limits_ok=bool(worst <= 1.0),
                               hit_lower_m=float(dz), vz_scale=float(vs), candidates_tried=tried, stop_time_s=float(tr), rejected=not feasible,
                               q_hit=np.asarray(q1).tolist(), qd_hit=np.asarray(qd1).tolist(), **info))

    # ------------------------------------------------------------------------------------------------ contact
    def paddle_gap(self, t, x):
        q = self.traj.eval(t)[0]
        p, n, _ = self.pad.pose(q)
        d = x - p
        dn = float(d @ n)
        lat = float(np.linalg.norm(d - dn * n))
        return dn - self.R, lat, p, n, q

    def _shell_impact(self, t, surface, R_frame, u_point, record=False):
        """Impact in the frame R_frame (columns: tangent, tangent, normal towards the ball); u_point: velocity of the surface point."""
        vrel = R_frame.T @ (self.v - u_point)
        om = R_frame.T @ self.omega
        kw = {}
        if record:
            kw = dict(record_dt=self.s.closeup_dt, lead=0.4e-3, tail=0.4e-3)
        t0 = time.perf_counter()
        r = self.shell.bounce(vrel, omega=om, **kw)
        self.wall_shell += time.perf_counter() - t0
        self.last_bounce = r                                           # the dynamic arm takes the angular momentum change from it
        v_new = R_frame @ r["v_out"] + u_point
        w_new = R_frame @ r["omega_out"]
        imp = Impact(t=t, surface=surface, v_in=self.v.copy(), v_out=v_new, omega_in=self.omega.copy(), omega_out=w_new, u=u_point.copy(),
                     n=R_frame[:, 2].copy(), e=r["e"], t_contact=r["t_contact"], peak_force=r["peak_force"], strain_max=r["strain_max"],
                     gas_p_max=r["gas_p_max"], plastic_J=r["energies_impact"]["plastic"], wall_s=r["wall"],
                     viscous_J=r["energies_impact"].get("viscous", 0.0), pos=self.x.copy(),
                     record=({k: r[k] for k in ("snapshots", "times", "plane_z", "t_first_contact", "force_t", "force")} | {"R": R_frame, "v_rel": vrel,
                             "omega_rel": om, "thickness": self.shell.thickness} if record else None))
        self.v, self.omega = v_new, w_new
        self.impacts.append(imp)
        return imp

    # ------------------------------------------------------------------------------------------------ step
    def step(self, dt):
        """Advance the ball by ``dt`` (contacts inside found by bisection)."""
        t_end = self.t + dt
        t0w = time.perf_counter()
        while self.t < t_end - 1e-12 and self.failed is None:
            h = min(self.s.h, t_end - self.t)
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
                _, _, p, n, q = self.paddle_gap(self.t, self.x)
                qd = self.traj.eval(self.t)[1]
                vlin, wang = self.pad.twist(q, qd)
                cp = self.x - self.R * n
                u = vlin + np.cross(wang, cp - p)
                Rf = self.pad.pose(q)[2]
                first = not any(i.surface == "paddle" for i in self.impacts)
                imp = self._shell_impact(self.t, "paddle", Rf, u, record=self.s.record_closeup and first)
                vin_n = (imp.v_in - u) @ n
                self.e_est = float(-((imp.v_out - u) @ n) / vin_n)
                self.t_last_impact_z = self.x[2]
                self._rise_model = self._fly_vertical(float(imp.v_out[2]))[0] if self.env.g > 0 else None
            else:
                Rf = np.column_stack([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])
                imp = self._shell_impact(self.t, "wall", Rf, np.zeros(3))
                self.e_wall = float(imp.e)
            self.plan_next(self.t)
        self.wall_total += time.perf_counter() - t0w

    def pad_velocity(self, t):
        q, qd, _ = self.traj.eval(t)
        p, n, _ = self.pad.pose(q)
        return self.pad.twist(q, qd)[0]

    def _advance(self, x1, v1, h):
        was_up = self.v[2] > 0
        self.x, self.v = x1, v1
        self.t += h
        if not self.env.wall and was_up and self.v[2] <= 0 and self.t_last_impact_z is not None:
            rise = float(self.x[2] - self.t_last_impact_z)
            self.apexes.append((self.t, float(self.x[2]), rise))
            # apex feedback on the model error only: the measured rise against the rise the vertical model gives for the measured
            # outgoing v_z (the restitution error is already removed by the measured e); multiplicative on the commanded v_z
            if getattr(self, "_rise_model", None):
                self.kz *= (self._rise_model / max(rise, 1e-3)) ** 0.5
        if self.x[2] < self.home[2] - 0.25 or np.linalg.norm(self.x[:2] - self.home[:2]) > 0.6:
            self.failed = f"ball lost at t = {self.t:.3f} s"

    # ------------------------------------------------------------------------------------------------ outputs
    def aero_now(self):
        D, L, Re = self.flight.aero.forces(self.v, self.omega)
        return float(np.linalg.norm(D)), float(np.linalg.norm(L)), float(Re)
