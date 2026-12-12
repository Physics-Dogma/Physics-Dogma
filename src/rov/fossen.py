"""6-DoF model of an underwater vehicle (Fossen 2011, Handbook of Marine Craft Hydrodynamics and Motion Control, ch. 3, 6, 7,
10; the model of von Benzon et al. 2022 for the BlueROV2 Heavy is this model with diagonal added mass and damping).

Frames: NED world frame {n} (x north, y east, z down), body frame {b} (SNAME: x forward, y starboard, z down), origin at the
centre of gravity CG. State: position p (NED), attitude quaternion q (body -> NED, scalar first), body velocities
nu = [v; w] (linear, angular). Equations of motion with a current (Fossen 2011, sec. 10.3; von Benzon 2022, eq. 20):

    M_RB nu_dot + C_RB(nu) nu + M_A nu_r_dot + C_A(nu_r) nu_r + D(nu_r) nu_r + g(q) = tau_thr + tau_ext + tau_FK

* ``nu_r = nu - [R^T v_c; 0]``: velocity relative to the water (current ``v_c`` uniform in space, NED); ``nu_r_dot`` its
  time derivative in the body frame, ``nu_dot - [d/dt (R^T v_c); 0] = nu_dot + [w x (R^T v_c) - R^T a_c; 0]``.
* ``tau_FK = [rho V R^T a_c; r_b x (rho V R^T a_c)]``: the Froude-Krylov force of an accelerating current (the pressure
  gradient that accelerates the water also pushes on the displaced volume; with the added-mass term this gives the
  classical inertia force (rho V + A) a_c of a body held in an accelerating flow). Zero for a constant current.
* M_RB, C_RB with CG at the origin (Fossen eq. 3.44 / 3.57): ``M_RB = diag(m I, I_c)``, C_RB nu = [m w x v; w x I_c w].
* M_A: full 6 x 6 symmetric added mass (Capytaine gives couplings; the published sets are diagonal), C_A from it
  (Fossen eq. 6.43): with ``A nu_r = [a1; a2]``, ``C_A(nu_r) nu_r = [w_r x a1 ... ]`` written as
  ``[-S(a1) w_r; -S(a1) v_r - S(a2) w_r]``, which is ``[w x a1; v x a1 + w x a2]``.
* D(nu_r) nu_r = D_l nu_r + D_q |nu_r| nu_r (diagonal linear and quadratic damping, von Benzon 2022 eq. 10, 11); optionally
  a different D_q for negative velocities (heave up and down differ for a vehicle that is not symmetric top to bottom).
* g(q) = -[f_g + f_b; r_g x f_g + r_b x f_b], ``f_g = R^T [0, 0, W]``, ``f_b = -R^T [0, 0, B]`` (Fossen eq. 4.6).

Signs: the published coefficients are given as SNAME derivatives (X_udot = -A11 < 0 or as positive magnitudes, depending
on the source); :class:`ROVParams` stores the positive magnitudes: ``MA`` positive definite, ``D_lin``, ``D_quad`` >= 0.

Integration: classical Runge-Kutta 4 on (p, q, nu) with the quaternion renormalised after every step; the thruster states
(:mod:`src.rov.thrusters`) are integrated in the same stages. Python/NumPy is the reference implementation (there is no
native path for this model: it runs about two orders of magnitude faster than real time as it is).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def skew(a: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])


def quat_to_R(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def euler_to_quat(phi: float, theta: float, psi: float) -> np.ndarray:
    """zyx convention (Fossen eq. 2.18): R = Rz(psi) Ry(theta) Rx(phi)."""
    cp, sp = np.cos(phi / 2), np.sin(phi / 2)
    ct, st = np.cos(theta / 2), np.sin(theta / 2)
    cs, ss = np.cos(psi / 2), np.sin(psi / 2)
    return np.array([cp * ct * cs + sp * st * ss, sp * ct * cs - cp * st * ss, cp * st * cs + sp * ct * ss, cp * ct * ss - sp * st * cs])


def quat_to_euler(q: np.ndarray) -> np.ndarray:
    R = quat_to_R(q)
    theta = -np.arcsin(np.clip(R[2, 0], -1.0, 1.0))
    phi = np.arctan2(R[2, 1], R[2, 2])
    psi = np.arctan2(R[1, 0], R[0, 0])
    return np.array([phi, theta, psi])


@dataclass
class ROVParams:
    name: str
    m: float                      # [kg]
    I_c: np.ndarray               # (3, 3) inertia about the CG, body axes [kg m^2]
    volume: float                 # displaced volume [m^3]
    r_b: np.ndarray               # centre of buoyancy, body frame [m]
    MA: np.ndarray                # (6, 6) added mass (positive) [kg, kg m, kg m^2]
    D_lin: np.ndarray             # (6,) linear damping (positive) [N s/m, N m s]
    D_quad: np.ndarray            # (6,) quadratic damping (positive) [N s^2/m^2, N m s^2]
    rho: float = 1025.0
    g: float = 9.81
    r_g: np.ndarray = field(default_factory=lambda: np.zeros(3))
    sources: dict = field(default_factory=dict)
    D_quad_neg: np.ndarray | None = None   # (6,) quadratic damping for negative velocity (None: symmetric)

    @property
    def W(self) -> float:
        return self.m * self.g

    @property
    def B(self) -> float:
        return self.rho * self.g * self.volume

    def M_RB(self) -> np.ndarray:
        M = np.zeros((6, 6))
        M[:3, :3] = self.m * np.eye(3)
        M[3:, 3:] = self.I_c
        return M

    def M(self) -> np.ndarray:
        return self.M_RB() + self.MA


def restoring(P: ROVParams, R: np.ndarray) -> np.ndarray:
    fg = R.T @ np.array([0.0, 0.0, P.W])
    fb = -R.T @ np.array([0.0, 0.0, P.B])
    return -np.concatenate([fg + fb, np.cross(P.r_g, fg) + np.cross(P.r_b, fb)])


def coriolis_rb(P: ROVParams, nu: np.ndarray) -> np.ndarray:
    v, w = nu[:3], nu[3:]
    return np.concatenate([P.m * np.cross(w, v), np.cross(w, P.I_c @ w)])


def coriolis_a(P: ROVParams, nur: np.ndarray) -> np.ndarray:
    a = P.MA @ nur
    v, w = nur[:3], nur[3:]
    return np.concatenate([np.cross(w, a[:3]), np.cross(v, a[:3]) + np.cross(w, a[3:])])


def damping(P: ROVParams, nur: np.ndarray) -> np.ndarray:
    Dq = P.D_quad if P.D_quad_neg is None else np.where(nur >= 0.0, P.D_quad, P.D_quad_neg)
    return P.D_lin * nur + Dq * np.abs(nur) * nur


class Vehicle:
    """State and right-hand side of the 6-DoF model. ``tau_fn(t, state) -> (6,)`` external generalised force (thrusters,
    tether) in the body frame; ``current_fn(t) -> (v_c, a_c)`` NED current velocity and acceleration."""

    def __init__(self, P: ROVParams, p0=(0.0, 0.0, 0.0), euler0=(0.0, 0.0, 0.0)):
        self.P = P
        self.p = np.asarray(p0, float).copy()
        self.q = euler_to_quat(*euler0)
        self.nu = np.zeros(6)
        self.t = 0.0
        self._Minv = np.linalg.inv(P.M())

    def R(self) -> np.ndarray:
        return quat_to_R(self.q)

    def euler(self) -> np.ndarray:
        return quat_to_euler(self.q)

    def accel(self, q: np.ndarray, nu: np.ndarray, tau: np.ndarray, vc: np.ndarray, ac: np.ndarray):
        """nu_dot from the equations of motion (module docstring)."""
        P = self.P
        R = quat_to_R(q)
        vcb = R.T @ vc
        acb = R.T @ ac
        w = nu[3:]
        nur = nu.copy()
        nur[:3] -= vcb
        # M_A nu_r_dot = M_A nu_dot - M_A [d/dt(R^T v_c); 0], d/dt(R^T v_c) = -w x R^T v_c + R^T a_c
        dvc = -np.cross(w, vcb) + acb
        fk = P.rho * P.volume * acb
        rhs = (tau - coriolis_rb(P, nu) - coriolis_a(P, nur) - damping(P, nur) - restoring(P, R)
               + P.MA @ np.concatenate([dvc, np.zeros(3)]) + np.concatenate([fk, np.cross(P.r_b, fk)]))
        return self._Minv @ rhs

    def deriv(self, q, nu, tau, vc, ac):
        R = quat_to_R(q)
        pdot = R @ nu[:3]
        qdot = 0.5 * quat_mul(q, np.concatenate([[0.0], nu[3:]]))
        return pdot, qdot, self.accel(q, nu, tau, vc, ac)

    def step_rk4(self, dt: float, tau_fn, current_fn) -> None:
        t, p, q, nu = self.t, self.p, self.q, self.nu

        def f(tt, pp, qq, vv):
            vc, ac = current_fn(tt)
            tau = tau_fn(tt, pp, qq, vv)
            return self.deriv(qq, vv, tau, vc, ac)

        k1 = f(t, p, q, nu)
        k2 = f(t + dt / 2, p + dt / 2 * k1[0], q + dt / 2 * k1[1], nu + dt / 2 * k1[2])
        k3 = f(t + dt / 2, p + dt / 2 * k2[0], q + dt / 2 * k2[1], nu + dt / 2 * k2[2])
        k4 = f(t + dt, p + dt * k3[0], q + dt * k3[1], nu + dt * k3[2])
        self.p = p + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        qn = q + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        self.q = qn / np.linalg.norm(qn)
        self.nu = nu + dt / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        self.t = t + dt
