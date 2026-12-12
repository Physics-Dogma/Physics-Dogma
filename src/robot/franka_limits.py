"""Published limits of the Franka Emika Panda (FER), the check of a joint motion against them, and libfranka's
joint-position rate limiter (kept for reference; not used on our references, see below).

Sources (cited, not invented):

* Joint and Cartesian limits: Franka Control Interface documentation, "Control Interface Specification and Robot
  Limits", section "Limits for Franka Emika Robot (FER)" (https://frankarobotics.github.io/docs/robot_specifications.html,
  read 2026-11-15): q_min / q_max, qd_max 2.1750 (1-4) and 2.6100 rad/s (5-7), qdd_max 15, 7.5, 10, 12.5, 15, 20,
  20 rad/s^2, qddd_max 7500, 3750, 5000, 6250, 7500, 10000, 10000 rad/s^3, tau_max 87 (1-4) / 12 N m (5-7),
  tau_dot_max 1000 N m/s; Cartesian p_dot_max 1.7 m/s, p_ddot_max 13 m/s^2, p_dddot_max 6500 m/s^3 (translation).
  The same page states which conditions are necessary for which interface: for the joint and Cartesian motion
  generators the joint position, velocity, acceleration and jerk limits (and, for the Cartesian generator, the
  Cartesian ones); for the torque interface only the torque rate (torque recommended). Our dynamic arm is driven
  through the torque interface (joint torques from a joint-space computed-torque law, src/robot/control.py), so the
  Cartesian 1.7 m/s limit, a limit of Franka's Cartesian motion generator, does not apply to it. The joint position,
  velocity, acceleration and jerk limits are enforced on the joint reference anyway (user decision, 2026-11-15):
  every task plans its joint reference within them (replanned where it was not), and the reference given to the
  controller and the measured joint motion are checked at the 1 kHz torque period (:func:`robot_limits_summary`).
* Rate limiter: libfranka ``src/rate_limiting.cpp``, ``franka::limitRate(max_velocity, max_acceleration, max_jerk,
  commanded_positions, last_commanded_positions, last_commanded_velocities, last_commanded_accelerations)`` (the
  joint-position version that Franka applies to joint position commands): the commanded velocity is differentiated
  to a jerk, the jerk clamped, the acceleration clamped to the bounds that still let the velocity stop at its limit
  with the jerk limit, ``(qddd_max / qdd_max) (+-qd_max - qd_last)``, and integrated back to the position. It is a
  safety net for smooth commands: fed with our 10 ms piecewise-linear references it hunts (the position gap of one
  period becomes a velocity demand, the acceleration runs bang-bang between its limits; tried 2026-11-15 l), so the
  references are planned within the limits instead and only checked.
* Franka Hand: continuous grasping force 70 N (Franka Hand product manual 1.2, 2022: "Grasping (continuous) force
  adjustable 30-70 N"); maximum force 140 N (Panda datasheet, Franka Emika: "continuous force: 70 N, maximum force:
  140 N"). Neither document states for how long the 140 N may be applied (checked 2026-11-15), so no duration can be
  assigned to it: a held grasp force is limited to the 70 N continuous value; 140 N is the bound of any momentary
  finger force.
"""

from __future__ import annotations

import numpy as np

Q_MIN = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])   # [rad]
Q_MAX = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])         # [rad]
QD_MAX = np.array([2.1750, 2.1750, 2.1750, 2.1750, 2.6100, 2.6100, 2.6100])         # [rad/s]
QDD_MAX = np.array([15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0])                       # [rad/s^2]
QDDD_MAX = np.array([7500.0, 3750.0, 5000.0, 6250.0, 7500.0, 10000.0, 10000.0])     # [rad/s^3]
TAU_MAX = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0])                      # [N m]
DTAU_MAX = 1000.0                                                                    # [N m/s]
CART_V_MAX = 1.7       # [m/s]   Cartesian motion generator only (not the torque interface)
CART_A_MAX = 13.0      # [m/s^2]
CART_J_MAX = 6500.0    # [m/s^3]
HAND_FORCE_CONT = 70.0     # [N] per finger, continuous
HAND_FORCE_MAX = 140.0     # [N] maximum (no duration published)


def limit_rate(q_cmd, q_last, qd_last, qdd_last, dt: float = 1e-3, qd_max=QD_MAX, qdd_max=QDD_MAX, qddd_max=QDDD_MAX):
    """libfranka ``limitRate`` for joint positions (see the module docstring): returns the limited ``(q, qd, qdd)``
    of this period from the wanted position ``q_cmd`` and the last commanded ``(q, qd, qdd)``."""
    q_cmd, q_last = np.asarray(q_cmd, float), np.asarray(q_last, float)
    qd_last, qdd_last = np.asarray(qd_last, float), np.asarray(qdd_last, float)
    v_cmd = (q_cmd - q_last) / dt
    jerk = ((v_cmd - qd_last) / dt - qdd_last) / dt
    a = qdd_last + np.clip(jerk, -qddd_max, qddd_max) * dt
    a_hi = np.minimum((qddd_max / qdd_max) * (qd_max - qd_last), qdd_max)
    a_lo = np.maximum((qddd_max / qdd_max) * (-qd_max - qd_last), -qdd_max)
    a = np.clip(a, a_lo, a_hi)
    v = qd_last + a * dt
    return q_last + v * dt, v, a


def motion_limits(t, q) -> dict:
    """Largest joint position excursion, speed, acceleration and jerk of a sampled joint motion ``q`` (n, 7) at times
    ``t`` (finite differences of the samples), each as a fraction of the published limit (per joint and overall).
    Position: the fraction of the way from the range centre to the nearer end (1 = at the limit)."""
    t, q = np.asarray(t, float), np.asarray(q, float)[:, :7]
    out = {}
    c, half = 0.5 * (Q_MAX + Q_MIN), 0.5 * (Q_MAX - Q_MIN)
    out["pos"] = np.abs(q - c).max(axis=0) / half
    d = [q]
    tt = [t]
    for _ in range(3):
        dtk = np.diff(tt[-1])
        d.append(np.diff(d[-1], axis=0) / dtk[:, None])
        tt.append(0.5 * (tt[-1][1:] + tt[-1][:-1]))
    for k, (name, lim) in enumerate((("vel", QD_MAX), ("acc", QDD_MAX), ("jerk", QDDD_MAX)), start=1):
        out[name] = np.abs(d[k]).max(axis=0) / lim if len(d[k]) else np.zeros(7)
    res = {f"{k}_fraction": v.round(4).tolist() for k, v in out.items()}
    res.update({f"{k}_fraction_max": float(v.max()) for k, v in out.items()})
    res["within_limits"] = bool(all(v.max() <= 1.0 for v in out.values()))
    return res


def robot_limits_summary(robot) -> dict | None:
    """Limit check of a dynamic-arm run from :class:`~src.robot.coupling.DynamicPanda`'s ``cmd_log`` (one row per
    torque period: the joint position reference given to the controller and the measured joints at the period start),
    each sampled at the torque period as Franka samples a joint command stream: ``reference`` and ``measured`` by
    :func:`motion_limits` (finite differences of the 1 kHz samples; the measured jerk includes the zero-order hold of
    the torque)."""
    L = getattr(robot, "cmd_log", None)
    if not L or len(L) < 4:
        return None
    A = np.asarray(L, float)
    t = np.arange(len(A)) * float(robot.dt)
    return {"reference": motion_limits(t, A[:, :7]), "measured": motion_limits(t, A[:, 7:14]), "periods": int(len(A))}
