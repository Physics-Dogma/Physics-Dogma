"""Panda throw for the beer-pong example: joint-space design that respects the Franka Panda limits.

The ball is held between the fingers at the pad midpoint (hand fingers forward and slightly down, jaw axis along ``y``) and released
at the instant the fingers start to open. The arm moves with a minimum-jerk profile in joint space from the wind-up pose ``q_w`` to
the stop pose ``q_s``; the release is at the middle of the profile (``tau = 1/2``, the speed maximum), where

    q_r = (q_w + q_s) / 2,    dq_r = 1.875 (q_s - q_w) / T,    v_release = J(q_r) dq_r,    omega_ball = omega_hand = Jw dq_r.

Design (:func:`design_throw`): (1) the release posture ``q_r`` of the planar arm (joints 2, 4, 6; the others fixed) from a grid, the one
that needs the smallest fraction of the joint speed limits for the wanted release velocity, with room for the wind-up and the stop pose
inside the joint ranges and the hand above the table; (2) the release velocity from the ballistic problem (:func:`src.grasp.beer_pong_ball.
plan_release`, bounce at ``db`` before the goblet, entry on its axis) for the release point of that posture; (3) the joint velocity
``dq_r`` as the least fraction of the limits that gives that velocity (linear program), a few fixed-point iterations of (2) and (3)
because the ball's spin (hand rotation) and the release point depend on each other slightly.

Limits: Franka's published FER limits (:mod:`src.robot.franka_limits`, FCI "Robot and interface specifications", read 2026-11-15): joint
speed 2.175 rad/s (joints 1 to 4), 2.61 rad/s (5 to 7), joint acceleration 15, 7.5, 10, 12.5, 15, 20, 20 rad/s^2, joint jerk 7500, 3750, 5000,
6250, 7500, 10000, 10000 rad/s^3, joint positions q_min / q_max (until 2026-11-15 l the acceleration was checked against 15 / 20 rad/s^2 and
the jerk not at all). The design keeps the speeds within the limits by construction (linear program) and :func:`check_throw` checks the
whole sequence (positions, speeds, accelerations, jerks from the analytic derivatives of the minimum-jerk profile); :func:`design_throw`
refuses a plan whose minimum-jerk throw would exceed the acceleration or jerk limits. The Cartesian 1.7 m/s of the FCI table is a limit of
Franka's Cartesian motion generator; the throw is a joint motion (joint torque control on the dynamic arm), so it does not apply to it.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from ..robot.franka_limits import Q_MAX as FR_Q_MAX
from ..robot.franka_limits import Q_MIN as FR_Q_MIN
from ..robot.franka_limits import QD_MAX as FR_QD_MAX
from ..robot.franka_limits import QDD_MAX as FR_QDD_MAX
from ..robot.franka_limits import QDDD_MAX as FR_QDDD_MAX
from ..robot.panda import Q_READY, PandaArm
from .beer_pong_ball import Ball, BallSpec, World, plan_release
from .panda_pads import PandaPads

QD_MAX = FR_QD_MAX.copy()        # [rad/s]   2.175 (1-4), 2.61 (5-7)
QDD_MAX = FR_QDD_MAX.copy()      # [rad/s^2] 15, 7.5, 10, 12.5, 15, 20, 20 (was [15]*4 + [20]*3 until 2026-11-15 l)
QDDD_MAX = FR_QDDD_MAX.copy()    # [rad/s^3] 7500, 3750, 5000, 6250, 7500, 10000, 10000
MJ_ACC_PEAK = 10.0 / np.sqrt(3.0)   # largest |second derivative| of the minimum-jerk shape (at tau = 1/2 -+ sqrt(3)/6)
MJ_JERK_PEAK = 60.0                 # largest |third derivative| (at tau = 0 and 1)


def minjerk(tau):
    tau = np.clip(tau, 0.0, 1.0)
    return 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5


def minjerk_d(tau):
    tau = np.clip(tau, 0.0, 1.0)
    return 30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4


def minjerk_dd(tau):
    tau = np.clip(tau, 0.0, 1.0)
    return 60 * tau - 180 * tau ** 2 + 120 * tau ** 3


def minjerk_ddd(tau):
    """Third derivative of the minimum-jerk shape inside [0, 1] (0 outside: the profile is at rest there; the jerk jumps at the ends)."""
    tau = np.asarray(tau, float)
    return np.where((tau >= 0.0) & (tau <= 1.0), 60 - 360 * tau + 360 * tau ** 2, 0.0)


class PandaHold:
    """Panda arm + pads: pad-midpoint (ball centre) position and velocity from joints."""

    def __init__(self):
        self.arm = PandaArm()
        self.pads = PandaPads(kin=self.arm.kin)
        self.mid = self.pads.center_in_ee(self.arm.T_hand_ee)

    def mid_frame(self, q):
        T = self.arm.fk(q)
        return T[:3, 3] + T[:3, :3] @ self.mid, T[:3, :3]

    def jac(self, q, eps=1e-6):
        """(3, 7) of the pad midpoint and (3, 7) angular (world frame) Jacobians (forward differences)."""
        p0, R0 = self.mid_frame(q)
        Jp, Jw = np.zeros((3, 7)), np.zeros((3, 7))
        for i in range(7):
            dq = np.zeros(7)
            dq[i] = eps
            p, R = self.mid_frame(q + dq)
            Jp[:, i] = (p - p0) / eps
            Rr = R @ R0.T
            Jw[:, i] = 0.5 * np.array([Rr[2, 1] - Rr[1, 2], Rr[0, 2] - Rr[2, 0], Rr[1, 0] - Rr[0, 1]]) / eps
        return Jp, Jw


class Throw:
    """Joint trajectory of the whole sequence: ready pose -> wind-up (smooth), short pause, throw (min jerk), hold at the stop pose."""

    def __init__(self, q_w, q_s, T=0.9, t_move=1.8, t_pause=0.25, q_start=None):
        self.q_w, self.q_s, self.T = np.asarray(q_w, float), np.asarray(q_s, float), float(T)
        self.q_start = Q_READY.copy() if q_start is None else np.asarray(q_start, float)
        self.t_move, self.t_pause = float(t_move), float(t_pause)
        self.t0 = self.t_move + self.t_pause          # start of the throw
        self.t_release = self.t0 + 0.5 * self.T
        self.t_end = self.t0 + self.T

    def q(self, t):
        if t < self.t_move:
            return self.q_start + (self.q_w - self.q_start) * minjerk(t / self.t_move)
        if t < self.t0:
            return self.q_w.copy()
        return self.q_w + (self.q_s - self.q_w) * minjerk((t - self.t0) / self.T)

    def qd(self, t):
        if t < self.t_move:
            return (self.q_w - self.q_start) * minjerk_d(t / self.t_move) / self.t_move
        if t < self.t0 or t > self.t_end:
            return np.zeros(7)
        return (self.q_s - self.q_w) * minjerk_d((t - self.t0) / self.T) / self.T

    def _seg(self, t):
        """(start, displacement, duration, tau) of the segment that holds ``t`` (duration None: at rest)."""
        if t < self.t_move:
            return self.q_start, self.q_w - self.q_start, self.t_move, t / self.t_move
        if t < self.t0:
            return self.q_w, np.zeros(7), None, 0.0
        if t > self.t_end:
            return self.q_s, np.zeros(7), None, 1.0
        return self.q_w, self.q_s - self.q_w, self.T, (t - self.t0) / self.T

    def qdd(self, t):
        """Joint acceleration, analytic (the minimum-jerk shape's second derivative)."""
        _, d, T, x = self._seg(t)
        return np.zeros(7) if T is None else d * minjerk_dd(x) / T ** 2

    def qddd(self, t):
        """Joint jerk, analytic."""
        _, d, T, x = self._seg(t)
        return np.zeros(7) if T is None else d * float(minjerk_ddd(x)) / T ** 3

    def ref(self, t):
        """1 kHz reference of the joint controller: (q, qd, qdd) from the analytic derivatives of the profile."""
        return self.q(t), self.qd(t), self.qdd(t)

    def phase(self, t):
        if t < self.t_move:
            return "wind-up"
        if t < self.t0:
            return "ready"
        return "throw" if t < self.t_release else "release"


def _planar_lp(hold, q, d, bound=1.0):
    """Max speed along unit ``d`` at posture ``q`` with planar joints only (2, 4, 6); returns (speed, dq (7,), omega_hand)."""
    Jp, Jw = hold.jac(q)
    c = np.zeros(8)
    c[7] = -1.0
    A = np.zeros((3, 8))
    A[:, :7] = Jp
    A[:, 7] = -d
    bnds = [(0, 0), (-bound * QD_MAX[1], bound * QD_MAX[1]), (0, 0), (-bound * QD_MAX[3], bound * QD_MAX[3]), (0, 0),
            (-bound * QD_MAX[5], bound * QD_MAX[5]), (0, 0), (0, None)]
    r = linprog(c, A_eq=A, b_eq=np.zeros(3), bounds=bnds)
    if not r.success:
        return 0.0, np.zeros(7), np.zeros(3)
    return float(r.x[7]), r.x[:7], Jw @ r.x[:7]


def design_throw(spec: BallSpec | None = None, D: float = 1.0, db: float = 0.5, T: float = 0.9, vr0: float = 1.45,
                 d0=(1.35, 0.0, -0.4), z_range=(0.68, 0.88), verbose: bool = False, q_r=None, guess=(1.4, -0.5), margin: float = 0.75) -> dict:
    spec = spec or BallSpec()
    kw_T = T
    hold = PandaHold()
    arm = hold.arm
    d0 = np.asarray(d0, float) / np.linalg.norm(d0)
    if q_r is None:
        cands = []
        for q2, q4, q6 in itertools.product(np.linspace(-0.4, 1.2, 33), np.linspace(-2.4, -0.3, 22), np.linspace(0.2, 3.4, 33)):
            q = np.array([0, q2, 0, q4, 0, q6, 0.0])
            p, Rq = hold.mid_frame(q)
            if not (0.25 < p[0] < 0.6 and z_range[0] < p[2] < z_range[1]) or Rq[2, 0] > -0.15:   # fingers must point down or forward
                continue
            s, qd, _ = _planar_lp(hold, q, d0)
            if s < vr0 / margin:
                continue
            qd = qd * vr0 / s
            dq = qd * T / 1.875
            qw, qs = q - 0.5 * dq, q + 0.5 * dq
            lo, hi = arm.q_min + 0.05, arm.q_max - 0.05
            if np.any(qw < lo) or np.any(qw > hi) or np.any(qs < lo) or np.any(qs > hi):
                continue
            tau = np.linspace(0, 1, 21)
            qq = qw[None] + (qs - qw)[None] * minjerk(tau)[:, None]
            Tp = arm.fk_batch(qq)
            pm = Tp[:, :3, 3] + np.einsum("nij,j->ni", Tp[:, :3, :3], hold.mid)
            if pm[:, 2].min() < 0.45:
                continue
            cands.append((vr0 / s, q))
        if not cands:
            raise RuntimeError("no release posture for the requested throw")
        cands.sort(key=lambda t: t[0])
        q_r = cands[0][1]
        # jaw axis along y: rotate joint 7
        best7 = min(np.linspace(-2.8, 2.8, 113), key=lambda a7: abs(hold.arm.fk(np.r_[q_r[:6], a7])[1, 1]) * -1)
        q_r = np.r_[q_r[:6], best7]

    q_r = np.asarray(q_r, float)
    omega = np.zeros(3)
    v = np.array([guess[0], 0.0, guess[1]])
    for it in range(4):
        P, R = hold.mid_frame(q_r)
        w = World(xy=(P[0] + D, 0.0), goblet=World().goblet)
        sol, r, res = plan_release(spec, w, P, w.xy[0] - db, guess=(v[0], v[2]), omega=omega)
        v = np.array([sol[0], 0.0, sol[1]])
        s, qd, omega = _planar_lp(hold, q_r, v / np.linalg.norm(v))
        qd = qd * np.linalg.norm(v) / s
        _, Jw = hold.jac(q_r)
        omega = Jw @ qd
        if verbose:
            print(it, P.round(4), v.round(3), "speed fraction", np.linalg.norm(v) / s, "omega", omega.round(2))
    # duration: as asked, shortened where the wind-up or the stop pose would come within 0.03 rad of a joint limit
    room = np.minimum(q_r - (arm.q_min + 0.03), arm.q_max - 0.03 - q_r)      # both sides: the wind-up and the stop are symmetric about q_r
    with np.errstate(divide="ignore"):
        T = float(min(T, np.min(np.where(np.abs(qd) > 1e-9, 1.875 * 2.0 * room / np.maximum(np.abs(qd), 1e-9), np.inf))))
    dq = qd * T / 1.875
    q_w, q_s = q_r - 0.5 * dq, q_r + 0.5 * dq
    # 2026-11-15 l: Franka's published acceleration and jerk limits; the minimum-jerk throw peaks at MJ_ACC_PEAK |dq| / T^2 and
    # MJ_JERK_PEAK |dq| / T^3 (the wind-up from the ready pose is checked by check_throw). A plan above them is refused, not clipped.
    acc, jerk = MJ_ACC_PEAK * np.abs(dq) / T ** 2, MJ_JERK_PEAK * np.abs(dq) / T ** 3
    if np.any(acc > QDD_MAX) or np.any(jerk > QDDD_MAX) or np.any(np.minimum(q_w, q_s) < FR_Q_MIN) or np.any(np.maximum(q_w, q_s) > FR_Q_MAX):
        raise RuntimeError(f"throw above the Franka limits: acceleration {np.round(acc / QDD_MAX, 3)}, jerk {np.round(jerk / QDDD_MAX, 3)} of the limits")
    out = {"D": D, "db": db, "T": T, "T_asked": kw_T, "q_r": q_r.tolist(), "q_w": q_w.tolist(), "q_s": q_s.tolist(), "dq_r": qd.tolist(),
           "p_release": P.tolist(), "v_release": v.tolist(), "omega_release": omega.tolist(), "goblet_xy": list(w.xy),
           "v_impact": None if getattr(spec.table_impact, "last", None) is None else spec.table_impact.last[0].tolist(),
           "omega_impact": None if getattr(spec.table_impact, "last", None) is None else spec.table_impact.last[1].tolist(),
           "t_flight": float(r["entry"][0]) if r["entry"] is not None else None,
           "t_bounce": float(next(te for te, n in r["events"] if n == "table")),
           "apex_after_bounce_m": float(r["pos"][r["t"] > next(te for te, n in r["events"] if n == "table"), 2].max()),
           "entry_speed_m_s": float(np.linalg.norm(r["entry"][2])) if r["entry"] is not None else None,
           "x_bounce": float(next(r["pos"][int(np.argmin(np.abs(r["t"] - te))), 0] for te, n in r["events"] if n == "table")),
           "speed_fraction_of_limit": float(np.linalg.norm(v) / s), "hand_fingers_dir": R[:, 0].tolist(), "jaw_dir": R[:, 1].tolist()}
    return out


def check_throw(plan: dict, hold: PandaHold | None = None, dt: float = 1e-3, **kw) -> dict:
    """Joint and Cartesian limits along the whole sequence of a plan (sampled at ``dt``) and the release state from the kinematics."""
    hold = hold or PandaHold()
    th = Throw(plan["q_w"], plan["q_s"], plan["T"], **kw)
    ts = np.arange(0.0, th.t_end + 0.5, dt)
    q = np.array([th.q(t) for t in ts])
    qd = np.array([th.qd(t) for t in ts])
    qdd = np.array([th.qdd(t) for t in ts])      # analytic (was np.gradient of qd until 2026-11-15 l)
    qddd = np.array([th.qddd(t) for t in ts])
    c, half = 0.5 * (FR_Q_MAX + FR_Q_MIN), 0.5 * (FR_Q_MAX - FR_Q_MIN)
    pos_frac = np.abs(q - c).max(0) / half
    p = np.array([hold.mid_frame(x)[0] for x in q])
    v = np.gradient(p, dt, axis=0)
    i = int(round(th.t_release / dt))
    arm = hold.arm
    T = arm.fk_batch(q)
    jaw_dev = float(np.max(np.abs(T[ts >= th.t0, 2, 1])))
    return {"max_joint_speed_fraction": (np.abs(qd).max(0) / QD_MAX).round(3).tolist(),
            "max_joint_speed_fraction_all": float((np.abs(qd).max(0) / QD_MAX).max()),
            "max_joint_acc_fraction_all": float((np.abs(qdd).max(0) / QDD_MAX).max()),
            "max_joint_acc_rad_s2": np.abs(qdd).max(0).round(2).tolist(),
            "max_joint_acc_fraction": (np.abs(qdd).max(0) / QDD_MAX).round(4).tolist(),
            "max_joint_jerk_rad_s3": np.abs(qddd).max(0).round(2).tolist(),
            "max_joint_jerk_fraction": (np.abs(qddd).max(0) / QDDD_MAX).round(4).tolist(),
            "max_joint_jerk_fraction_all": float((np.abs(qddd).max(0) / QDDD_MAX).max()),
            "joint_position_fraction": pos_frac.round(4).tolist(),
            "joint_position_fraction_all": float(pos_frac.max()),
            "joint_margin_rad": float(np.minimum(q - arm.q_min, arm.q_max - q).min()),
            "joint_margin_franka_rad": float(np.minimum(q - FR_Q_MIN, FR_Q_MAX - q).min()),
            "within_franka_joint_limits": bool(max((np.abs(qd).max(0) / QD_MAX).max(), (np.abs(qdd).max(0) / QDD_MAX).max(),
                                                   (np.abs(qddd).max(0) / QDDD_MAX).max(), pos_frac.max()) <= 1.0),
            "limits_source": "src/robot/franka_limits.py (FCI FER table); the Cartesian 1.7 m/s applies to Franka's Cartesian motion generator only",
            "max_cartesian_speed_m_s": float(np.linalg.norm(v, axis=1).max()),
            "release_speed_m_s": float(np.linalg.norm(v[i])), "release_velocity_m_s": v[i].round(4).tolist(),
            "release_position_m": p[i].round(4).tolist(), "min_ball_height_m": float(p[:, 2].min()),
            "jaw_axis_z_component_max": jaw_dev, "t_release_s": th.t_release,
            "max_cartesian_acc_m_s2": float(np.linalg.norm(np.gradient(v, dt, axis=0), axis=1).max())}


def load_or_design(path: Path, force: bool = False, **kw) -> dict:
    """The stored plan (``examples/c_beer_pong/throw_plan.json``, written by ``fit_ball.py`` with the shell ball's bounce). A plan for other D / db
    uses the supplied ball contact model and is returned without being written (the stored one is never overwritten here)."""
    path = Path(path)
    if path.exists() and not force:
        d = json.loads(path.read_text())
        if all(abs(d[k] - kw.get(k, d[k])) < 1e-12 for k in ("D", "db")):      # T may have been shortened by the design
            return d
    d = design_throw(**kw)
    if force:
        path.write_text(json.dumps(d, indent=1))
    return d
