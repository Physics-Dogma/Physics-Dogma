"""Time stepping of the BlueROV2 Heavy: rigid-body model (:mod:`src.rov.fossen`), thrusters (:mod:`src.rov.thrusters`),
ocean current (:mod:`src.rov.current`) and optionally the tether (:mod:`src.rov.tether`).

Splitting per step ``dt``: (1) the thruster dynamics K(s) are advanced exactly over the step (zero-order hold of the
commanded static forces, or with the propeller model of the armature voltages, matrix exponential); with the propeller model
the motors' shaft speeds are then advanced over the step (src/marine/propeller.Propulsor) at the advance speeds of the start
of the step; the thrust inside the step is interpolated linearly between its start and end values; (2) the vehicle is advanced by RK4 with that thrust, the current, and the tether force of the start of the
step; (3) the tether is advanced over the step (its own sub-steps) with its end node following the vehicle's tether
attachment point (the vehicle's motion over the step interpolated). The tether-vehicle coupling is therefore explicit
(one step lag in the tether force), which is stable here because the tether force changes on a time scale far longer than
``dt`` (checked by halving ``dt``, research.md).
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm

from .fossen import ROVParams, Vehicle, quat_to_R
from .thrusters import K_DEN, K_NUM, ThrusterBank


def _zoh(dt: float):
    a2, a1, a0 = K_DEN
    A = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-a0, -a1, -a2]])
    B = np.array([0.0, 0.0, 1.0])
    M = np.zeros((4, 4))
    M[:3, :3] = A
    M[:3, 3] = B
    E = expm(M * dt)
    return E[:3, :3], E[:3, 3]


class ROVSim:
    def __init__(self, P: ROVParams, bank: ThrusterBank, current=None, tether=None, dt: float = 0.01, p0=(0, 0, 0), euler0=(0, 0, 0),
                 tether_point_b=(-0.2, 0.0, -0.05)):
        self.P = P
        self.veh = Vehicle(P, p0, euler0)
        self.bank = bank
        self.current = current
        self.tether = tether
        self.dt = float(dt)
        self.Ad, self.Bd = _zoh(self.dt)
        self.tether_point_b = np.asarray(tether_point_b, float)
        self.F_tether = np.zeros(3)     # NED force of the tether on the vehicle (at the attachment point)
        self.thrust = np.zeros(8)
        self.t = 0.0

    def current_at(self, t):
        if self.current is None:
            return np.zeros(3), np.zeros(3)
        if getattr(self, "_cur_t", None) == t:          # the propeller inflow and the first RK4 stage ask for the same time
            return self._cur
        self._cur_t, self._cur = t, self.current(t)
        return self._cur

    def attach_point(self, p=None, q=None):
        p = self.veh.p if p is None else p
        q = self.veh.q if q is None else q
        return p + quat_to_R(q) @ self.tether_point_b

    def step(self, cmd: np.ndarray) -> None:
        dt = self.dt
        bank = self.bank
        bank.set_command(cmd)
        x0 = bank.x
        t0 = self.t
        Ft = self.F_tether.copy()
        rb = self.tether_point_b
        if getattr(bank, "prop", None) is not None:
            # motor and propeller: K(s) on the armature voltage, the shaft speeds advanced over the step at the advance speeds of
            # the start of the step (velocity relative to the water), the thrust interpolated between the steps' end values
            x1 = x0 @ self.Ad.T + np.outer(bank.Vcmd, self.Bd)
            vc, _ = self.current_at(t0)
            nur = self.veh.nu.copy()
            nur[:3] -= quat_to_R(self.veh.q).T @ vc
            bank.Va = bank.advance_speed(nur)
            T1, Q1 = bank.prop.step(bank.output(x1), bank.Va, dt)
            g0 = self._tau_thr if hasattr(self, "_tau_thr") else bank.tau_from(T1, Q1)
            g1 = bank.tau_from(T1, Q1)
            self._tau_thr = g1
            f1 = T1
        else:
            x1 = x0 @ self.Ad.T + np.outer(bank.cmd, self.Bd)
            f0, f1 = bank.output(x0), bank.output(x1)
            T = bank.T
            g0, g1 = T @ f0, T @ f1

        def tau_fn(tt, p, q, nu):
            s = (tt - t0) / dt
            tau = (1 - s) * g0 + s * g1
            if self.tether is not None:
                fb = quat_to_R(q).T @ Ft
                tau = tau + np.concatenate([fb, np.cross(rb, fb)])
            return tau

        pa0 = self.attach_point()
        self.veh.step_rk4(dt, tau_fn, self.current_at)
        bank.x = x1
        self.thrust = f1
        self.t = self.veh.t
        if self.tether is not None:
            pa1 = self.attach_point()
            self.F_tether = self.tether.step(dt, pa0, pa1, self.current_at, t0)
