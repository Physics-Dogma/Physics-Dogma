"""Joint-space control of the dynamic Panda (:mod:`src.robot.dynamics`): trajectory tracking and the gripper.

Limits (cited, not invented):

* Joint torque 87 N m (joints 1-4) and 12 N m (joints 5-7), joint velocity 2.1750 rad/s (1-4) and
  2.6100 rad/s (5-7): franka_description ``robots/panda/joint_limits.yaml`` (franka_ros, Franka Emika;
  the same torques are the actuator ``forcerange`` of ``panda.xml``).
* Torque rate 1000 N m/s: libfranka ``include/franka/rate_limiting.h`` (``kMaxTorqueRate``), applied by
  ``franka::limitRate`` to every torque command.
* Franka Hand: continuous grasping force 70 N (adjustable 30-70 N), travel speed 50 mm/s per finger:
  Franka Hand product manual (Franka Emika, 2022, R50010 v1.1 / 220010 v1.2); the original Panda datasheet
  also gives 140 N maximum. Finger travel 0-40 mm each: ``panda.xml`` joint range.

Control laws, all evaluated once per 1 ms step from the measured state and held over the step (zero-order
hold, as the Franka control interface at 1 kHz):

* ``computed_torque`` (default): ``tau = M (qdd_d + Kp e + Kd ed) + h + D qd`` with ``Kp = wn^2``, ``Kd = 2 zeta wn``
  (the error dynamics are then ``e'' + Kd e' + Kp e = 0`` while no limit is active).
* ``impedance``: ``tau = Kp e + Kd ed + h`` (gravity and Coriolis compensation; default gains of the
  libfranka example ``joint_impedance_control.cpp``, 600/600/600/600/250/150/50 N m/rad and 50/50/50/50/30/25/15 N m s/rad).

then the velocity guard (the commanded acceleration may not take a joint past its velocity limit within the
step), the torque-rate limit and the torque saturation. The gripper coordinate ``s`` (each finger's slide,
both fingers coupled) is position-controlled with its force saturated at the grasp force ``F_grip`` per
finger (at most 70 N): free motion follows ``s_d``, against an object the fingers press with at most ``F_grip``,
like ``franka::Gripper::grasp(width, speed, force)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

PANDA_TAU_MAX = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0])        # [N m]  joint_limits.yaml
PANDA_QD_MAX = np.array([2.1750, 2.1750, 2.1750, 2.1750, 2.6100, 2.6100, 2.6100])  # [rad/s] joint_limits.yaml
PANDA_DTAU_MAX = 1000.0                                                     # [N m/s] libfranka kMaxTorqueRate
HAND_FORCE_CONT = 70.0                                                      # [N] Franka Hand, continuous
HAND_SPEED = 0.05                                                           # [m/s] per finger, Franka Hand
IMPEDANCE_KP = np.array([600.0, 600.0, 600.0, 600.0, 250.0, 150.0, 50.0])   # libfranka example gains
IMPEDANCE_KD = np.array([50.0, 50.0, 50.0, 50.0, 30.0, 25.0, 15.0])


class JointTrajectory:
    """C2 cubic spline through joint samples ``Q[k]`` at times ``t[k]`` (zero velocity at both ends):
    position, velocity and acceleration at any time (held constant outside the samples)."""

    def __init__(self, t, Q) -> None:
        from scipy.interpolate import CubicSpline
        self.t0, self.t1 = float(t[0]), float(t[-1])
        self.sp = CubicSpline(np.asarray(t, float), np.asarray(Q, float), axis=0, bc_type="clamped")
        self.d1, self.d2 = self.sp.derivative(1), self.sp.derivative(2)

    def __call__(self, t: float):
        if t <= self.t0 or t >= self.t1:
            q = self.sp(min(max(t, self.t0), self.t1))
            return q, np.zeros_like(q), np.zeros_like(q)
        return self.sp(t), self.d1(t), self.d2(t)


@dataclass
class PandaJointController:
    """Arm (7 joints) + coupled gripper coordinate ``s`` of :class:`~src.robot.dynamics.PandaDynamics`."""

    mode: str = "computed_torque"
    wn: np.ndarray = field(default_factory=lambda: np.full(7, 25.0))   # [rad/s] computed torque bandwidth
    zeta: float = 1.0
    kp: np.ndarray = field(default_factory=lambda: IMPEDANCE_KP.copy())
    kd: np.ndarray = field(default_factory=lambda: IMPEDANCE_KD.copy())
    tau_max: np.ndarray = field(default_factory=lambda: PANDA_TAU_MAX.copy())
    dtau_max: float = PANDA_DTAU_MAX
    qd_max: np.ndarray = field(default_factory=lambda: PANDA_QD_MAX.copy())
    wn_grip: float = 60.0              # [rad/s] gripper position loop
    F_grip: float = HAND_FORCE_CONT    # [N] per finger force limit (grasp force), <= 70 N
    tau_prev: np.ndarray | None = None
    grip_mode: str = "position"        # "position": s follows s_d; "grasp": as franka::Gripper::grasp (below)
    v_grip: float = 0.0                # [m/s] finger speed reference of the grasp mode (negative: closing)
    stall_steps: int = 5               # grasp mode: steps below half the commanded speed that mean contact

    def __post_init__(self) -> None:
        if self.F_grip > HAND_FORCE_CONT:
            raise ValueError(f"grasp force {self.F_grip} N above the Franka Hand's continuous {HAND_FORCE_CONT} N")
        self.saturated = np.zeros(7, bool)
        self.vel_guard = np.zeros(7, bool)
        self.start_grasp()

    def start_grasp(self) -> None:
        """Restart the grasp state machine (``grasp_state`` "closing"; see :meth:`__call__`)."""
        self.grasp_state = "closing"
        self._reached = False
        self._slow = 0

    def reset(self, tau0=None) -> None:
        """``tau0``: torque of the arm before the first command (e.g. the gravity torque of the held pose),
        the start of the rate limit."""
        self.tau_prev = None if tau0 is None else np.asarray(tau0, float)[:7].copy()

    def __call__(self, z, zd, ref, M, h, D, dt) -> np.ndarray:
        """Generalised force (8,) from the state ``(z, zd)``, the reference ``ref = (q_d, qd_d, qdd_d, s_d, sd_d)``
        and the model terms ``M, h`` at the state (the ones the integrator uses), joint damping ``D``."""
        q_d, qd_d, qdd_d, s_d, sd_d = ref
        q, qd = z[:7], zd[:7]
        qd_d = np.clip(qd_d, -self.qd_max, self.qd_max)
        e, ed = q_d - q, qd_d - qd
        hD = h + D @ zd
        if self.mode == "computed_torque":
            Kp, Kd = self.wn ** 2, 2.0 * self.zeta * self.wn
            a = qdd_d + Kp * e + Kd * ed
            lo, hi = (-self.qd_max - qd) / dt, (self.qd_max - qd) / dt   # velocity guard
            self.vel_guard = (a < lo) | (a > hi)
            a = np.clip(a, lo, hi)
            acc = np.zeros(len(z))
            acc[:7] = a   # finger acceleration demand 0 in the arm rows (finger mass 2 x 15 g)
            tau = (M @ acc + hD)[:7]
        elif self.mode == "impedance":
            tau = self.kp * e + self.kd * ed + hD[:7]
        else:
            raise ValueError(self.mode)
        self.rate_limited = np.zeros(7, bool)
        if self.tau_prev is not None:
            step = self.dtau_max * dt
            self.rate_limited = (tau < self.tau_prev - step) | (tau > self.tau_prev + step)
            tau = np.clip(tau, self.tau_prev - step, self.tau_prev + step)
        self.saturated = np.abs(tau) >= self.tau_max
        tau = np.clip(tau, -self.tau_max, self.tau_max)
        self.tau_prev = tau.copy()
        out = np.zeros(len(z))
        out[:7] = tau
        # gripper (two fingers on s), force per finger saturated at F_grip:
        # "position": computed-torque PD on s; "grasp": the behaviour of franka::Gripper::grasp(width, speed, force):
        # "closing", a speed loop on s (gain 2 wn_grip) towards v_grip, force limited at F_grip; when the finger has
        # reached the speed once and then runs slower than half of it for stall_steps steps (it is stopped by the
        # object: the hand's own sensing, encoder speed), "pressing": the force command F_grip per finger
        if self.F_grip > HAND_FORCE_CONT:
            raise ValueError(f"grasp force {self.F_grip} N above the Franka Hand's continuous {HAND_FORCE_CONT} N")
        m_s = M[7, 7]
        if self.grip_mode == "grasp":
            if self.grasp_state == "closing":
                v = float(zd[7])
                if self.v_grip < 0.0 and v <= 0.8 * self.v_grip:
                    self._reached = True
                self._slow = self._slow + 1 if (self._reached and v > 0.5 * self.v_grip) else 0
                if self._slow >= self.stall_steps:
                    self.grasp_state = "pressing"
            if self.grasp_state == "pressing":
                Q = -2.0 * self.F_grip + hD[7]
            else:
                Q = m_s * 2.0 * self.wn_grip * (self.v_grip - zd[7]) + hD[7]
        elif self.grip_mode == "position":
            Q = m_s * (self.wn_grip ** 2 * (s_d - z[7]) + 2.0 * self.wn_grip * (sd_d - zd[7])) + hD[7]
        else:
            raise ValueError(self.grip_mode)
        out[7] = np.clip(Q, -2.0 * self.F_grip, 2.0 * self.F_grip)
        return out
