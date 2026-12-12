"""Flight controllers of the PX4 vehicles for :mod:`src.aero.dynamics` (simplified PX4 structure).

x500 (:class:`X500Controller`): cascaded position -> acceleration -> thrust vector and attitude -> body rates
-> moments, as PX4's multicopter stack (mc_pos_control, mc_att_control, mc_rate_control). The position loop is
a PID on the position and velocity errors plus the reference acceleration; the commanded force
``m (a + g z)`` gives the collective thrust (its component along the current body z) and the desired body z
axis; the attitude error is the geometric one of Lee, Leok and McClamroch (2010), ``e_R = 1/2 vee(R_d^T R -
R^T R_d)``; the rate loop is a PI with the inertia as gain plus the gyroscopic term. The moments and the
thrust are mixed into rotor thrusts with the allocation matrix of the rotor positions and the torque-to-thrust
ratio of the BEMT table, raised by the wake download on the frame (hover fraction of
:class:`~src.aero.dynamics.FlightVehicle`), and the rotor thrusts into speed commands ``sqrt(T_i / k)``.
``extra_mass`` (default 0) adds a payload estimate to the mass of the thrust feed-forward (e.g. from a load cell
in a gripper, :mod:`src.aero.delivery_scene`).

RC Cessna (:class:`CessnaController`): a total-energy-free autopilot of the fixed-wing stack (fw_att_control,
a simplified TECS): airspeed by throttle (PI), altitude by the climb angle (PD) and the climb angle by the
elevator (PD on the pitch, with pitch-rate damping); turns by the bank angle (coordinated turn plus a radial
correction to stay on a circle) and the aileron (PD with roll-rate damping); the rudder cancels the sideslip.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .dynamics import G, Controls, FlightVehicle


def _vee(S: np.ndarray) -> np.ndarray:
    return np.array([S[2, 1], S[0, 2], S[1, 0]])


def yaw_frame(z: np.ndarray, yaw: float) -> np.ndarray:
    z = z / np.linalg.norm(z)
    h = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    y = np.cross(z, h)
    y /= np.linalg.norm(y)
    return np.column_stack([np.cross(y, z), y, z])


@dataclass
class X500Gains:
    kp: float = 4.0          # [1/s^2] position
    kd: float = 3.6          # [1/s] velocity
    ki: float = 0.3          # [1/s^3] position integral (horizontal)
    ki_z: float = 2.0        # [1/s^3] position integral (height: takes up the thrust model error, e.g. the wake)
    k_att: float = 9.0       # [1/s] attitude -> rate
    k_rate: float = 25.0     # [1/s] rate loop (times the inertia)
    ki_rate: float = 5.0     # [1/s^2]
    tilt_max: float = math.radians(35.0)
    a_max: float = 6.0       # [m/s^2] horizontal acceleration command limit


class X500Controller:
    def __init__(self, vehicle: FlightVehicle, gains: X500Gains | None = None) -> None:
        self.v = vehicle
        self.g = gains or X500Gains()
        P = np.array([m.p for m in vehicle.mounts])
        s = np.where(vehicle.ccw, 1.0, -1.0)
        kappa = vehicle.k_torque / vehicle.k_thrust
        # [T, tau_x, tau_y, tau_z] = A T_i (FLU, thrust along +z, ccw rotor reaction -kappa T about z)
        A = np.vstack([np.ones(len(P)), P[:, 1], -P[:, 0], -kappa * s])
        self.A_inv = np.linalg.pinv(A)
        self.int_p = np.zeros(3)
        self.int_w = np.zeros(3)
        self.extra_mass = 0.0  # [kg] estimate of a carried payload, added to the thrust feed-forward (default none)

    def update(self, p_ref, v_ref=(0.0, 0.0, 0.0), a_ref=(0.0, 0.0, 0.0), yaw_ref: float = 0.0,
               thrust_on: bool = True) -> Controls:
        g = self.g
        veh = self.v
        st = veh.state
        R = st.R
        dt = veh.dt
        if not thrust_on:
            self.int_p[:] = 0.0
            self.int_w[:] = 0.0
            return Controls(np.zeros(len(veh.mounts)))
        e_p = np.asarray(p_ref, float) - st.p
        e_v = np.asarray(v_ref, float) - st.v
        self.int_p = np.clip(self.int_p + e_p * dt, -0.5, 0.5)
        a = g.kp * e_p + g.kd * e_v + np.array([g.ki, g.ki, g.ki_z]) * self.int_p + np.asarray(a_ref, float)
        ah = np.linalg.norm(a[:2])
        if ah > g.a_max:
            a[:2] *= g.a_max / ah
        m = veh.mass + self.extra_mass
        F = m * (a + np.array([0.0, 0.0, G]))
        F[2] = max(F[2], 0.1 * m * G)
        # tilt limit
        tilt = math.atan2(np.linalg.norm(F[:2]), F[2])
        if tilt > g.tilt_max:
            F[:2] *= math.tan(g.tilt_max) * F[2] / np.linalg.norm(F[:2])
        Rd = yaw_frame(F, yaw_ref)
        T = float(F @ R[:, 2])
        e_R = 0.5 * _vee(Rd.T @ R - R.T @ Rd)
        w_cmd = -g.k_att * e_R
        e_w = w_cmd - st.w
        self.int_w = np.clip(self.int_w + e_w * dt, -0.3, 0.3)
        tau = veh.I @ (g.k_rate * e_w + g.ki_rate * self.int_w) + np.cross(st.w, veh.I @ st.w)
        Ti = np.clip(self.A_inv @ np.concatenate([[T], tau]), 0.0, None) / (1.0 - veh.wake_fraction)
        return Controls(np.sqrt(Ti / veh.k_thrust))


@dataclass
class CessnaGains:
    k_v: float = 60.0         # [rad/s per m/s] throttle on airspeed
    ki_v: float = 25.0
    k_h: float = 0.25         # [rad/m] climb angle on altitude
    k_hd: float = 0.08        # [rad s/m]
    k_th: float = 1.6         # elevator on pitch error [rad/rad]
    k_q: float = 0.25         # elevator on pitch rate [rad s/rad]
    k_phi: float = 1.0        # aileron on roll error
    k_p: float = 0.12         # aileron on roll rate
    k_beta: float = 1.5       # rudder on sideslip [rad/rad]
    k_r: float = 0.15         # yaw damper
    k_orbit: float = 3.0      # orbit following: course offset atan(k (d - R) / R)
    k_chi: float = 1.2        # bank on the course error [rad/rad]
    k_h_thr: float = 40.0     # [rad/s per m] throttle on the altitude error (energy: climb needs power)
    bank_max: float = math.radians(45.0)
    defl_max: float = math.radians(25.0)
    gamma_max: float = math.radians(20.0)


class CessnaController:
    def __init__(self, vehicle: FlightVehicle, gains: CessnaGains | None = None, omega_trim: float = 650.0,
                 pitch_trim: float = math.radians(4.0)) -> None:
        self.v = vehicle
        self.g = gains or CessnaGains()
        self.omega_trim = float(omega_trim)
        self.pitch_trim = float(pitch_trim)
        self.int_v = 0.0

    @staticmethod
    def angles(R: np.ndarray):
        """Bank (right wing down positive), pitch (nose up positive), heading of the body x axis."""
        x, y = R[:, 0], R[:, 1]
        pitch = math.asin(max(-1.0, min(1.0, x[2])))
        bank = math.atan2(y[2], R[2, 2])  # a positive roll about the body x (forward) lifts the left wing
        return bank, pitch, math.atan2(x[1], x[0])

    def update(self, V_ref: float, h_ref: float, bank_ref: float = 0.0, circle=None) -> Controls:
        """``circle = (centre (2,), radius, +1 ccw / -1 cw)``: fly around it at ``V_ref`` (bank from the turn
        rate plus the course error of a vector field that converges on the circle); else hold ``bank_ref``."""
        g = self.g
        veh = self.v
        st = veh.state
        R = st.R
        dt = veh.dt
        v_b = R.T @ st.v
        V = max(float(np.linalg.norm(v_b)), 0.1)
        bank, pitch, _ = self.angles(R)
        # throttle
        e_V = V_ref - V
        self.int_v = float(np.clip(self.int_v + e_V * dt, -20.0, 20.0))
        e_h = h_ref - st.p[2]
        om = float(np.clip(self.omega_trim + g.k_v * e_V + g.ki_v * self.int_v + g.k_h_thr * e_h, 0.0, 1000.0))
        # altitude -> climb angle -> pitch
        gamma = float(np.clip(g.k_h * (h_ref - st.p[2]) - g.k_hd * st.v[2], -g.gamma_max, g.gamma_max))
        q_up = -st.w[1]  # nose-up rate (FLU: +y points left, a positive rotation lowers the nose)
        e_th = (gamma + self.pitch_trim) - pitch
        elevator = float(np.clip(-(g.k_th * e_th - g.k_q * q_up), -g.defl_max, g.defl_max))
        # lateral
        if circle is not None:  # vector-field orbit following (Nelson, Barber, McLain, Beard 2007)
            c, rad, sense = circle
            r = st.p[:2] - np.asarray(c, float)
            dist = float(np.linalg.norm(r))
            gam = math.atan2(r[1], r[0])
            chi_c = gam + sense * (0.5 * math.pi + math.atan(g.k_orbit * (dist - rad) / rad))
            chi = math.atan2(st.v[1], st.v[0])
            e_chi = (chi_c - chi + math.pi) % (2.0 * math.pi) - math.pi
            bank_ref = -sense * math.atan(V * V / (G * rad)) - g.k_chi * e_chi
        bank_ref = float(np.clip(bank_ref, -g.bank_max, g.bank_max))
        aileron = float(np.clip(g.k_phi * (bank_ref - bank) - g.k_p * st.w[0], -g.defl_max, g.defl_max))
        beta = math.asin(max(-1.0, min(1.0, -v_b[1] / V)))
        r_turn = -G * math.tan(bank) / V * math.cos(bank)  # yaw rate of the coordinated turn (right bank: negative)
        rudder = float(np.clip(-g.k_beta * beta - g.k_r * (st.w[2] - r_turn),
                               -g.defl_max, g.defl_max))
        return Controls(np.array([om]), aileron=aileron, elevator=elevator, rudder=rudder)
