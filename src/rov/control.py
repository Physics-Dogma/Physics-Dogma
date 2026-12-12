"""Guidance, control and thrust allocation of the ROV (standard practice of ROV dynamic positioning: Fossen 2011, ch. 12 and 13).

* Guidance (``Path``): a list of segments (straight lines and circular arcs about a vertical axis, each with a heading law),
  each traversed with the quintic minimum-jerk time law ``s = 10 tau^3 - 15 tau^4 + 6 tau^5`` (zero velocity and
  acceleration at both ends), giving the reference position, velocity, acceleration and heading at any time.
* Control (``Controller``): nonlinear PID with model feed-forward in the body frame (Fossen 2011, sec. 12.2, "PID with
  acceleration feed-forward and restoring-force compensation"): ``tau = M a_ref,b + D(nu_ref) nu_ref + g(q) - K_p e_b - K_d e_v
  - K_i int(e)`` (the damping feed-forward uses the reference velocity over ground: the current is not measured)
  for the translation (errors rotated into the body frame) and the same structure for roll, pitch (to zero) and heading; the
  integral is formed in NED for the position (the current's steady push is a NED-fixed bias) and saturated. Ideal state
  feedback (position from USBL/DVL navigation, attitude and rates from the IMU): no sensor noise or delay is modelled.
  Gains from the model's inertia: ``K_p = M omega_n^2``, ``K_d = 2 zeta omega_n M``, ``K_i = K_p omega_n / 5``; omega_n 1.0 rad/s for the translation, 6.0 rad/s for the rotation (it must hold the Munk moment of the
  added-mass Coriolis term, (A33 - A11) u_r^2 = 9.4 N m/rad at 0.7 m/s through the water, against the restoring 1.3 N m/rad; the thruster
  dynamics have their slowest pole at 12.5 rad/s).
* Allocation: the minimum-norm solution ``f = T^+ tau`` of the 6 x 8 thrust configuration matrix; when a thruster exceeds its
  limit the whole vector is scaled down (the direction of the generalised force is kept, Fossen 2011 sec. 11.2.2).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .fossen import ROVParams, damping, quat_to_R, quat_to_euler, restoring


def _minjerk(tau):
    tau = np.clip(tau, 0.0, 1.0)
    s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
    ds = 30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4
    dds = 60 * tau - 180 * tau ** 2 + 120 * tau ** 3
    return s, ds, dds


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


@dataclass
class Segment:
    kind: str                   # "line" or "arc" or "hold"
    T: float                    # duration [s]
    phase: str
    p0: np.ndarray = None       # line: start / end; arc: centre (x, y), radius, angles, depths
    p1: np.ndarray = None
    centre: np.ndarray = None
    radius: float = 0.0
    a0: float = 0.0
    a1: float = 0.0
    z0: float = 0.0
    z1: float = 0.0
    psi0: float = 0.0
    psi1: float = 0.0
    face_centre: bool = False   # arc: heading towards the centre

    def ref(self, t):
        tau = t / self.T
        s, ds, dds = _minjerk(tau)
        ds /= self.T
        dds /= self.T ** 2
        if self.kind in ("line", "hold"):
            d = self.p1 - self.p0
            p = self.p0 + s * d
            v = ds * d
            a = dds * d
            dpsi = wrap(self.psi1 - self.psi0)
            return p, v, a, self.psi0 + s * dpsi, ds * dpsi
        th = self.a0 + s * (self.a1 - self.a0)
        dth = ds * (self.a1 - self.a0)
        ddth = dds * (self.a1 - self.a0)
        c, sn = np.cos(th), np.sin(th)
        r = self.radius
        z = self.z0 + s * (self.z1 - self.z0)
        p = np.array([self.centre[0] + r * c, self.centre[1] + r * sn, z])
        v = np.array([-r * sn * dth, r * c * dth, ds * (self.z1 - self.z0)])
        a = np.array([-r * c * dth ** 2 - r * sn * ddth, -r * sn * dth ** 2 + r * c * ddth, dds * (self.z1 - self.z0)])
        psi = th + np.pi if self.face_centre else self.psi0
        r_ = dth if self.face_centre else 0.0
        return p, v, a, psi, r_


class Path:
    def __init__(self, segments):
        self.segs = segments
        self.t_end = np.cumsum([s.T for s in segments])

    @property
    def duration(self):
        return float(self.t_end[-1])

    def index(self, t):
        return int(min(np.searchsorted(self.t_end, t, side="right"), len(self.segs) - 1))

    def ref(self, t):
        i = self.index(t)
        t0 = self.t_end[i - 1] if i > 0 else 0.0
        return self.segs[i].ref(min(t - t0, self.segs[i].T))

    def phase(self, t):
        return self.segs[self.index(t)].phase


@dataclass
class Gains:
    wn_lin: float = 1.0
    wn_ang: float = 6.0
    zeta: float = 1.0
    i_ratio: float = 0.2
    i_max: float = 40.0         # [N] cap of the integral force
    i_max_ang: float = 4.0      # [N m]


class Controller:
    def __init__(self, P: ROVParams, T: np.ndarray, f_min, f_max, gains: Gains = Gains()):
        self.P = P
        self.T = T
        self.Tp = np.linalg.pinv(T)
        self.f_min = np.asarray(f_min, float)
        self.f_max = np.asarray(f_max, float)
        g = gains
        M = np.diag(P.M())
        self.M = M
        self.Kp = np.r_[M[:3] * g.wn_lin ** 2, M[3:] * g.wn_ang ** 2]
        self.Kd = np.r_[2 * g.zeta * g.wn_lin * M[:3], 2 * g.zeta * g.wn_ang * M[3:]]
        self.Ki = np.r_[self.Kp[:3] * g.wn_lin * g.i_ratio, self.Kp[3:] * g.wn_ang * g.i_ratio]
        self.g = g
        self.int_n = np.zeros(3)      # NED position integral [m s]
        self.int_a = np.zeros(3)      # attitude integral [rad s]
        self.saturated = False

    def __call__(self, dt, p, q, nu, ref):
        pr, vr, ar, psir, rr = ref
        R = quat_to_R(q)
        eul = quat_to_euler(q)
        e_n = p - pr
        self.int_n = np.clip(self.int_n + dt * e_n, -self.g.i_max / np.maximum(self.Ki[:3], 1e-9), self.g.i_max / np.maximum(self.Ki[:3], 1e-9))
        e_b = R.T @ e_n
        ev_b = nu[:3] - R.T @ vr
        a_b = R.T @ ar
        F = self.M[:3] * a_b - self.Kp[:3] * e_b - self.Kd[:3] * ev_b - R.T @ (self.Ki[:3] * self.int_n)
        e_a = np.array([eul[0], eul[1], wrap(eul[2] - psir)])
        self.int_a = np.clip(self.int_a + dt * e_a, -self.g.i_max_ang / np.maximum(self.Ki[3:], 1e-9), self.g.i_max_ang / np.maximum(self.Ki[3:], 1e-9))
        ew = nu[3:] - np.array([0.0, 0.0, rr])
        Mo = -self.Kp[3:] * e_a - self.Kd[3:] * ew - self.Ki[3:] * self.int_a
        nu_ref = np.r_[R.T @ vr, 0.0, 0.0, rr]
        tau = np.r_[F, Mo] + restoring(self.P, R) + damping(self.P, nu_ref)
        f = self.Tp @ tau
        k = 1.0
        for i in range(len(f)):
            if f[i] > self.f_max[i]:
                k = min(k, self.f_max[i] / f[i])
            elif f[i] < self.f_min[i]:
                k = min(k, self.f_min[i] / f[i])
        self.saturated = k < 1.0
        return f * k, tau
