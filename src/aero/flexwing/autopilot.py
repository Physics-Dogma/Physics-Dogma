"""Autopilot of the flexible-wing motor glider (the structure of :class:`src.aero.control.CessnaController`).

Longitudinal, one of three modes:

* ``"altitude"`` (motor on): airspeed by throttle (PI), altitude by the climb angle (PD), climb angle plus the
  trim pitch as the pitch command;
* ``"airspeed"`` (motor off, gliding): airspeed by pitch, ``theta_cmd = theta_glide + k_V (V - V_ref)`` plus an
  integral (too slow: nose down);
* ``"load"``: load factor ``n_ref`` by the elevator (PI on the normal acceleration of the body z axis), for the
  pull-up.

The pitch command is slew-limited (20 deg/s) and restarts from the current attitude at a mode change. Pitch
command to elevator: PD on the pitch error with pitch-rate damping (elevator > 0 trailing edge down).
Lateral: bank angle by the aileron (PD with roll-rate damping), a heading command turned into a bank command
(proportional, limited), rudder against the sideslip plus a yaw damper about the coordinated-turn yaw rate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..control import CessnaController
from ..dynamics import G
from .aircraft import FlexibleAircraft, GliderControls


@dataclass
class GliderGains:
    k_v_thr: float = 0.25      # throttle per m/s airspeed error
    ki_v_thr: float = 0.08
    k_h: float = 0.08          # [rad/m] climb angle on altitude error
    k_hd: float = 0.04
    k_v_pitch: float = 0.06    # [rad per m/s] pitch on airspeed error (gliding)
    ki_v_pitch: float = 0.02
    k_th: float = 1.4          # elevator on pitch error
    k_q: float = 0.18          # elevator on pitch rate
    k_n: float = 0.10          # elevator on load-factor error [rad per g]
    ki_n: float = 0.60
    k_phi: float = 0.9         # aileron on bank error
    k_p: float = 0.08          # aileron on roll rate
    k_psi: float = 1.0         # bank on heading error
    k_beta: float = 1.2        # rudder on sideslip
    k_r: float = 0.10          # yaw damper
    bank_max: float = math.radians(45.0)
    defl_max: float = math.radians(20.0)
    gamma_max: float = math.radians(15.0)
    pitch_rate_max: float = math.radians(20.0)  # slew limit of the pitch command [rad/s]


class GliderAutopilot:
    def __init__(self, ac: FlexibleAircraft, gains: GliderGains | None = None, pitch_trim: float = 0.0,
                 glide_pitch: float = math.radians(-4.0), throttle_trim: float = 0.35) -> None:
        self.ac = ac
        self.g = gains or GliderGains()
        self.pitch_trim = float(pitch_trim)
        self.glide_pitch = float(glide_pitch)
        self.throttle_trim = float(throttle_trim)
        self.int_thr = 0.0
        self.int_pitch = 0.0
        self.int_n = 0.0
        self.elev_hold = 0.0
        self.mode = "altitude"
        self.theta_cmd = None

    def _slew(self, target: float, dt: float) -> float:
        step = self.g.pitch_rate_max * dt
        self.theta_cmd = float(self.theta_cmd + np.clip(target - self.theta_cmd, -step, step))
        return self.theta_cmd

    def reset_integrators(self) -> None:
        self.int_thr = self.int_pitch = self.int_n = 0.0

    def update(self, V: float, *, mode: str = "altitude", V_ref: float = 11.0, h_ref: float = 20.0,
               n_ref: float = 1.0, bank_ref: float | None = None, heading_ref: float | None = None) -> GliderControls:
        g, ac = self.g, self.ac
        st = ac.state
        dt = ac.dt
        R = st.R
        bank, pitch, heading = CessnaController.angles(R)
        q_up = -st.w[1]
        if self.theta_cmd is None:
            self.theta_cmd = pitch
        if mode != self.mode:
            if mode == "load":  # start the load-factor loop from the current elevator
                self.int_n = 0.0
            else:  # pitch loops restart from the current attitude
                self.theta_cmd = pitch
                self.int_pitch = 0.0
            self.mode = mode
        throttle = 0.0
        if mode == "altitude":
            e_v = V_ref - V
            self.int_thr = float(np.clip(self.int_thr + e_v * dt, -5.0, 5.0))
            throttle = float(np.clip(self.throttle_trim + g.k_v_thr * e_v + g.ki_v_thr * self.int_thr, 0.0, 1.0))
            gamma = float(np.clip(g.k_h * (h_ref - st.p[2]) - g.k_hd * st.v[2], -g.gamma_max, g.gamma_max))
            theta_cmd = self._slew(self.pitch_trim + gamma, dt)
            elevator = -(g.k_th * (theta_cmd - pitch) - g.k_q * q_up)
        elif mode == "airspeed":
            e_v = V - V_ref
            self.int_pitch = float(np.clip(self.int_pitch + e_v * dt, -10.0, 10.0))
            theta_cmd = self._slew(float(np.clip(self.glide_pitch + g.k_v_pitch * e_v + g.ki_v_pitch * self.int_pitch,
                                                 math.radians(-30), math.radians(20))), dt)
            elevator = -(g.k_th * (theta_cmd - pitch) - g.k_q * q_up)
        elif mode == "load":
            # load factor along the body z axis from the specific force of the last step
            n = float(ac.info.load_factor)
            e_n = n_ref - n
            self.int_n = float(np.clip(self.int_n + e_n * dt, -2.0, 2.0))
            elevator = self.elev_hold - (g.k_n * e_n + g.ki_n * self.int_n) + g.k_q * 0.3 * q_up
            self.theta_cmd = pitch
        else:
            raise ValueError(mode)
        if mode != "load":
            self.elev_hold = float(np.clip(elevator, -g.defl_max, g.defl_max))
        if heading_ref is not None:
            e_psi = (heading_ref - heading + math.pi) % (2 * math.pi) - math.pi
            bank_ref = -g.k_psi * e_psi  # turn left (heading up) = bank left = negative bank
        bank_ref = float(np.clip(0.0 if bank_ref is None else bank_ref, -g.bank_max, g.bank_max))
        aileron = float(np.clip(g.k_phi * (bank_ref - bank) - g.k_p * st.w[0], -g.defl_max, g.defl_max))
        v_b = R.T @ st.v
        Vb = max(float(np.linalg.norm(v_b)), 0.1)
        beta = math.asin(max(-1.0, min(1.0, -v_b[1] / Vb)))
        r_turn = -G * math.tan(bank) / Vb * math.cos(bank)
        rudder = float(np.clip(-g.k_beta * beta - g.k_r * (st.w[2] - r_turn), -g.defl_max, g.defl_max))
        return GliderControls(aileron=aileron, elevator=float(np.clip(elevator, -g.defl_max, g.defl_max)),
                              rudder=rudder, throttle=throttle)
