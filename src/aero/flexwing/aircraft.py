"""Flight dynamics of the flexible aircraft: 6-DoF rigid body coupled with the elastic wing modes and the
aerodynamic lag states, at 1 ms steps.

State: position ``p`` and velocity ``v`` of the body origin (undeformed centre of mass) in the world (z up),
attitude quaternion ``q`` (body FLU -> world, scalar first, as :mod:`src.aero.dynamics`), body rates ``w``,
generalised elastic coordinates ``eta`` and rates, their accelerations of the last step, and the Wagner lag
states of every strip.

Equations (body frame, unknowns the body-axis acceleration ``a`` of the origin, the angular acceleration
``alpha`` and ``eta_ddot``):

    [ m I + A_tt     A_tr        M_et^T + A_te ] [ a       ]   [ R^T F_world + A_t. (w x v_b)    ]
    [ A_rt           I + A_rr    M_er^T + A_re ] [ alpha   ] = [ M_body - w x I w                ]
    [ M_et + A_et    M_er + A_er M_ee + A_ee   ] [ eta_dd  ]   [ Q + M_et g_b - C eta_d - K eta  ]

``A`` the apparent-mass matrix of :class:`~src.aero.flexwing.aero.UnsteadyVLM` (it acts on the accelerations
relative to the body axes, hence the ``w x v_b`` term), ``M_et``, ``M_er`` the beam-rigid coupling of
:class:`~src.aero.flexwing.structure.ElasticWing`. The elastic rows are integrated with the trapezoidal rule
(Newmark average acceleration: no numerical damping, stable for any mode frequency), so the stiffness and
damping enter the constant system matrix ``S = M_total + diag(0, 0, dt/2 C + dt^2/4 K)``, inverted once. The
rigid body uses semi-implicit Euler as :mod:`src.aero.dynamics` (rates and velocity, then position and the
exact quaternion exponential). The aerodynamic loads are evaluated at the start of each step (explicit); the
lag states take their exact exponential step.

``clamped=True``: the body is held (wind-tunnel mount) at the velocity ``v_clamped`` (body axes); only the
elastic and lag states move.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from ..dynamics import G, matrix_to_quat, quat_exp, quat_mul, quat_to_matrix
from .aero import UnsteadyVLM


@dataclass
class GliderControls:
    aileron: float = 0.0     # [rad] > 0: left trailing edge down (roll right)
    elevator: float = 0.0    # [rad] > 0: trailing edge down (nose down)
    rudder: float = 0.0      # [rad] > 0: trailing edge left (nose left)
    throttle: float = 0.0    # [0, 1]

    def deflections(self) -> np.ndarray:
        return np.array([self.aileron, self.elevator, self.rudder])


@dataclass
class FlexState:
    p: np.ndarray
    v: np.ndarray
    q: np.ndarray
    w: np.ndarray
    eta: np.ndarray
    eta_d: np.ndarray
    eta_dd: np.ndarray
    lag: np.ndarray

    @property
    def R(self) -> np.ndarray:
        return quat_to_matrix(self.q)

    def copy(self) -> "FlexState":
        return FlexState(*(np.array(getattr(self, k), float) for k in ("p", "v", "q", "w", "eta", "eta_d", "eta_dd",
                                                                        "lag")))


@dataclass
class StepInfo:
    F_aero: np.ndarray = field(default_factory=lambda: np.zeros(3))
    M_aero: np.ndarray = field(default_factory=lambda: np.zeros(3))
    thrust: float = 0.0
    airspeed: float = 0.0
    alpha: float = 0.0
    beta: float = 0.0
    load_factor: float = 1.0
    cl: np.ndarray | None = None
    gamma: np.ndarray | None = None
    accel_body: np.ndarray = field(default_factory=lambda: np.zeros(3))


class FlexibleAircraft:
    """Configuration (:func:`~src.aero.flexwing.glider.build_glider`) flown at ``dt`` with its unsteady lattice."""

    def __init__(self, config, *, dt: float = 1e-3, aero_mode: str = "vlm", unsteady: bool = True,
                 clamped: bool = False, v_clamped=None, gravity: bool = True) -> None:
        self.cfg = config
        self.dt = float(dt)
        self.rho = config.rho
        self.wing = config.wing
        self.aero = UnsteadyVLM(config.strips, config.wing, rho=config.rho, mode=aero_mode,
                                cda_body=config.cda_body, unsteady=unsteady)
        self.ne = 0 if config.wing is None else config.wing.n
        self.mass = float(config.mass)
        self.I = np.asarray(config.inertia, float)
        self.I_inv = np.linalg.inv(self.I)
        self.clamped = bool(clamped)
        self.v_clamped = np.zeros(3) if v_clamped is None else np.asarray(v_clamped, float)
        self.gravity = bool(gravity)
        self.g_scale = 1.0          # load factor of the static analyses (gravity times this)
        self.R_clamped = np.eye(3)  # attitude of a clamped body (gravity direction)
        p = config.params
        self.thrust_static = getattr(p, "thrust_static", 0.0) if p is not None else 0.0
        self.pitch_speed = getattr(p, "pitch_speed", 1.0) if p is not None else 1.0
        self.thrust_point = np.array([(p.nose_x if p is not None else 0.0), 0.0, 0.0]) + config.datum_to_body
        self._build_matrices()
        n = self.aero.n
        self.state = FlexState(np.zeros(3), np.zeros(3), np.array([1.0, 0, 0, 0]), np.zeros(3), np.zeros(self.ne),
                               np.zeros(self.ne), np.zeros(self.ne), np.zeros((2, n)))
        self.info = StepInfo()
        self.t = 0.0
        self.step_wall = 0.0
        self.steps = 0

    # ------------------------------------------------------------ matrices
    def _build_matrices(self) -> None:
        ne, dt = self.ne, self.dt
        nx = 6 + ne
        Mt = np.zeros((nx, nx))
        Mt[:3, :3] = self.mass * np.eye(3)
        Mt[3:6, 3:6] = self.I
        if ne:
            w = self.wing
            Mt[6:, :6] = w.M_er
            Mt[:6, 6:] = w.M_er.T
            Mt[6:, 6:] = w.M
        Mt += self.aero.M_app
        self.M_total = Mt
        if ne:
            self.K = self.wing.K
            self.C = self.wing.C
        else:
            self.K = self.C = np.zeros((0, 0))
        S = Mt.copy()
        if ne:
            S[6:, 6:] += 0.5 * dt * self.C + 0.25 * dt * dt * self.K
        if self.clamped:
            self.S_inv = np.linalg.inv(S[6:, 6:]) if ne else np.zeros((0, 0))
        else:
            self.S_inv = np.linalg.inv(S)

    # ------------------------------------------------------------ setup
    def place(self, p, R=None, v=None, w=None) -> None:
        s = self.state
        s.p = np.asarray(p, float).copy()
        s.q = matrix_to_quat(np.eye(3) if R is None else np.asarray(R, float))
        s.v = np.zeros(3) if v is None else np.asarray(v, float).copy()
        s.w = np.zeros(3) if w is None else np.asarray(w, float).copy()

    def thrust(self, throttle: float, V: float) -> float:
        return float(max(0.0, min(1.0, throttle)) * self.thrust_static * max(0.0, 1.0 - V / self.pitch_speed))

    def strip_points_world(self) -> np.ndarray:
        s = self.state
        return s.p[None] + self.aero.P @ s.R.T

    # ------------------------------------------------------------ loads
    def loads(self, s: FlexState, ctrl: GliderControls, wind_world: np.ndarray):
        """Aerodynamic, propulsive and gravity loads at state ``s``; ``wind_world`` (n, 3) at the strips.
        Returns (rhs (6 + ne), AeroOut, v_b, thrust)."""
        R = s.R if not self.clamped else self.R_clamped
        v_b = (R.T @ s.v) if not self.clamped else self.v_clamped
        w_b = s.w if not self.clamped else np.zeros(3)
        wind_b = wind_world @ R
        V = float(np.linalg.norm(v_b - wind_b.mean(axis=0)))
        out = self.aero.forces(v_b, w_b, s.eta, s.eta_d, wind_b, ctrl.deflections(), s.lag, max(V, 1.0))
        T = self.thrust(ctrl.throttle, V)
        ne = self.ne
        rhs = np.zeros(6 + ne)
        F = out.F + np.array([T, 0.0, 0.0])
        Mb = out.M + np.cross(self.thrust_point, np.array([T, 0.0, 0.0]))
        g_b = R.T @ np.array([0.0, 0.0, -G * self.g_scale]) if self.gravity else np.zeros(3)
        rhs[:3] = F + self.mass * g_b
        rhs[3:6] = Mb - np.cross(w_b, self.I @ w_b)
        if ne:
            w = self.wing
            rhs[6:] = out.Q + w.M_er_t @ g_b
            # the deformation moves the beam masses: gravity moment of the elastic displacement
            rhs[3:6] += np.cross(w.M_er_t.T @ s.eta, g_b)
        # apparent mass acts on accelerations relative to the body axes
        rhs += self.aero.M_app[:, :3] @ np.cross(w_b, v_b)
        return rhs, out, v_b, T, V

    # ------------------------------------------------------------ step
    def rebuild(self) -> None:
        """Recompute the elastic shapes of the lattice and the system matrices after the wing basis changed
        (:meth:`~src.aero.flexwing.structure.ElasticWing.set_basis`; used by the adaptive model)."""
        self.ne = 0 if self.wing is None else self.wing.n
        self.aero.set_wing(self.wing)
        self._build_matrices()

    def accelerations(self, s: FlexState, rhs: np.ndarray, S_inv=None, C=None, K=None) -> np.ndarray:
        """Solution ``[a_b, alpha, eta_dd(n+1)]`` of the coupled step from state ``s`` (start of the step) with the
        loads ``rhs`` of :meth:`loads`: the elastic rows carry the Newmark average-acceleration predictors,
        ``S acc = rhs - [0, C (eta_d + dt/2 eta_dd) + K (eta + dt eta_d + dt^2/4 eta_dd)]``. ``S_inv``, ``C``, ``K``
        default to this model's; the adaptive model passes the full FE beam ones for a fallback step."""
        S_inv = self.S_inv if S_inv is None else S_inv
        C = self.C if C is None else C
        K = self.K if K is None else K
        dt = self.dt
        ne = len(s.eta)
        r = rhs.copy()
        if ne:
            ed, edd = s.eta_d, s.eta_dd
            r[6:] = rhs[6:] - C @ (ed + 0.5 * dt * edd) - K @ (s.eta + dt * ed + 0.25 * dt * dt * edd)
        if self.clamped:
            return np.concatenate([np.zeros(6), S_inv @ r[6:] if ne else np.zeros(0)])
        return S_inv @ r

    def advance(self, s: FlexState, acc: np.ndarray, out, V: float) -> None:
        """Update ``s`` over one step with the accelerations ``acc`` (Newmark average acceleration for the elastic
        coordinates, exact exponential for the lag states, semi-implicit Euler for the rigid body)."""
        dt = self.dt
        a_b, alpha, edd_new = acc[:3], acc[3:6], acc[6:]
        if len(edd_new):
            s.eta = s.eta + dt * s.eta_d + 0.25 * dt * dt * (s.eta_dd + edd_new)
            s.eta_d = s.eta_d + 0.5 * dt * (s.eta_dd + edd_new)
            s.eta_dd = edd_new
        s.lag = self.aero.lag_step(s.lag, out.b, max(V, 1.0), dt)
        if not self.clamped:
            R = s.R
            s.w = s.w + dt * alpha
            s.v = s.v + dt * (R @ a_b)
            s.p = s.p + dt * s.v
            q = quat_mul(s.q, quat_exp(s.w, dt))
            s.q = q / np.linalg.norm(q)

    def _finish(self, t0: float, rhs, out, v_b, T, wind_world, a_b) -> None:
        s = self.state
        self.t += self.dt
        self.steps += 1
        # diagnostics
        vb = v_b - (wind_world @ (s.R if not self.clamped else np.eye(3))).mean(axis=0)
        Vr = max(float(np.linalg.norm(vb)), 1e-6)
        self.info = StepInfo(out.F, out.M, T, Vr, math.atan2(-vb[2], vb[0]), math.asin(max(-1.0, min(1.0, -vb[1] / Vr))),
                             float((rhs[2] - self.mass * (s.R.T @ np.array([0, 0, -G]))[2]) / (self.mass * G))
                             if not self.clamped else 0.0, out.cl, out.gamma, a_b)
        self.step_wall += time.perf_counter() - t0

    def step(self, ctrl: GliderControls, wind_world: np.ndarray | None = None) -> None:
        t0 = time.perf_counter()
        s = self.state
        if wind_world is None:
            wind_world = np.zeros((self.aero.n, 3))
        rhs, out, v_b, T, V = self.loads(s, ctrl, wind_world)
        acc = self.accelerations(s, rhs)
        self.advance(s, acc, out, V)
        self._finish(t0, rhs, out, v_b, T, wind_world, acc[:3])

    # ------------------------------------------------------------ continuous-time model (linear analyses)
    def derivative(self, x: np.ndarray, ctrl: GliderControls, wind_b=None) -> np.ndarray:
        """Time derivative of the reduced state ``x = [v_b (3), w (3), roll, pitch (2), eta, eta_d, lag]`` for
        the linear analyses (free flight: body-axis velocity and rates, Euler roll and pitch for gravity; clamped:
        ``[eta, eta_d, lag]`` only). Same loads as :meth:`step`."""
        ne, n = self.ne, self.aero.n
        if self.clamped:
            eta, eta_d, lag = x[:ne], x[ne:2 * ne], x[2 * ne:].reshape(2, n)
            s = FlexState(np.zeros(3), np.zeros(3), np.array([1.0, 0, 0, 0]), np.zeros(3), eta, eta_d, np.zeros(ne), lag)
            wind_w = np.zeros((n, 3)) if wind_b is None else wind_b
            rhs, out, v_b, T, V = self.loads(s, ctrl, wind_w)
            Me = self.M_total[6:, 6:]
            edd = np.linalg.solve(Me, rhs[6:] - self.C @ eta_d - self.K @ eta)
            dlag = self.aero.lag_rate(lag, out.b, max(V, 1.0))
            return np.concatenate([eta_d, edd, dlag.ravel()])
        v_b, w_b, ang = x[:3], x[3:6], x[6:8]
        eta, eta_d = x[8:8 + ne], x[8 + ne:8 + 2 * ne]
        lag = x[8 + 2 * ne:].reshape(2, n)
        phi, th = ang
        # attitude from roll and pitch (heading 0): R = Rz(0) Ry(-th) Rx(phi) in FLU (pitch up = rotation -y)
        cph, sph, cth, sth = math.cos(phi), math.sin(phi), math.cos(th), math.sin(th)
        Rx = np.array([[1, 0, 0], [0, cph, -sph], [0, sph, cph]])
        Ry = np.array([[cth, 0, -sth], [0, 1, 0], [sth, 0, cth]])
        R = Ry @ Rx
        s = FlexState(np.zeros(3), R @ v_b, matrix_to_quat(R), w_b, eta, eta_d, np.zeros(ne), lag)
        wind_w = np.zeros((n, 3)) if wind_b is None else wind_b @ R.T
        rhs, out, _, T, V = self.loads(s, ctrl, wind_w)
        r = rhs.copy()
        if ne:
            r[6:] -= self.C @ eta_d + self.K @ eta
        acc = np.linalg.solve(self.M_total, r)
        # body-axis velocity derivative: v_b_dot = a - w x v_b
        dv = acc[:3] - np.cross(w_b, v_b)
        # Euler-angle rates: the FRD relations with q_FRD = -q, r_FRD = -r (FLU body rates; bank and pitch
        # have the same sign in both frames)
        p_, q_, r_ = w_b
        dphi = p_ + (-q_ * sph - r_ * cph) * math.tan(th)
        dth = -q_ * cph + r_ * sph
        dlag = self.aero.lag_rate(lag, out.b, max(V, 1.0))
        return np.concatenate([dv, acc[3:6], [dphi, dth], eta_d, acc[6:], dlag.ravel()])


def realtime_factor(ac: FlexibleAircraft, ctrl: GliderControls, seconds: float = 2.0) -> float:
    n = int(seconds / ac.dt)
    t0 = time.perf_counter()
    for _ in range(n):
        ac.step(ctrl)
    return n * ac.dt / (time.perf_counter() - t0)
