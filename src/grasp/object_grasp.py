"""Grasp loop of the examples: Panda arm, rigid Panda fingers, PI force control, pluggable object physics.

Phases (same names as :class:`~src.grasp.arm_sim.ArmGraspSim`): ``idle`` → ``reach`` / ``approach_ee``
(the arm follows a damped least-squares IK path to the pre-grasp and grasp poses, slowed to
``approach_s`` with a smoothstep time profile) → ``squeeze`` (the jaws close, then a PI controller
regulates the grip force) → ``lift`` (load transfer, then the arm rises) → ``hold`` → ``release`` (dynamic
objects: the support goes back to its height, the jaws open and the object falls and bounces on it for
``release_s``); ``drop`` if the object slips out.

**Jaws.** The pad gap ``w`` closes at ``close_speed`` until it is ``creep_margin`` wider than the
object, then at ``creep_speed`` until the pads touch.

**Force control.** The same PI law as :class:`~src.grasp.sim.GraspSim` on the ground-truth force
(mean normal force of the two pads from the object model), ``Δw = -(k_p e + k_i ∫e dt) C`` with
``e = F* - F``, but with the gains scheduled by the measured contact compliance ``C = -Δw/ΔF``
(secant of the last two loaded steps): the objects span four decades of stiffness (foam 0.05 MPa to
plastic 1 GPa), so a fixed gain in m/N cannot work for all. The closure per step is limited to the
closing speed and to doubling the closure since first touch (contact stiffens). Inside the
tolerance band the jaws stand still (no new solve), and after ``settle_s`` there the lift starts.

**Load-ramped lift.** Before the arm moves, the support is lowered in growing increments (2 µm,
doubling, up to ``transfer_max``): the weight passes from the support to the pad friction
gradually, and every increment has an equilibrium because the support still carries whatever
friction cannot. When the support carries no load the object hangs in the pads and the arm lifts
at ``lift_speed``. If the support is still loaded at ``transfer_max``, the object has followed it
down: it slips in the pads (``μ N < m g / 2``); the jaws open and the arm lifts without it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..robot.panda import PandaArm
from .arm import make_T, pose_error
from .object_physics import ObjectPhysics, PhysicsStepError
from .panda_pads import PandaPads, plane_face

G = 9.80665


@dataclass
class GraspSettings:
    force_target: float = 1.0      # [N] per pad
    force_tol: float = 0.08        # relative tolerance band of the force controller
    settle_s: float = 0.15         # [s] inside the band before lifting
    kp: float = 0.7                # proportional gain (× measured compliance)
    ki: float = 1.0                # [1/s] integral gain (× measured compliance)
    approach_fraction: float = 0.5  # closing step at most this fraction of the remaining force error (no overshoot)
    lag_steps: float = 3.0         # the contact force keeps rising this many control steps after the jaws stop
    squeeze_speed: float = 0.005   # [m/s] largest jaw closing speed from half the force target on (the contact
                                   # force lags the jaws: faster closing overshoots the target); close_speed
                                   # at first touch, linear in between
    close_speed: float = 0.02      # [m/s] jaw closing in free space
    creep_speed: float = 0.002     # [m/s] jaw closing near the object
    creep_margin: float = 0.0015   # [m] start creeping this much wider than the object
    jaw_clearance: float = 0.016   # [m] pad gap beyond the object width while approaching
    max_squeeze: float = 0.45      # jaw limit: the gap never closes below (1 - this) × width
    lift_height: float = 0.03      # [m]
    lift_speed: float = 0.01       # [m/s]
    lift_accel: float | None = None  # [m/s^2] the lift starts at 0.01 m/s, ramps up to ``lift_speed`` and down to 0.01 m/s at the top at this rate
                                   # (None: constant ``lift_speed``; a start or stop with more than about 0.01 m/s makes the dynamic step of
                                   # a full model fail to converge)
    hold_s: float = 1.0            # [s]
    grip_hold_s: float = 0.0       # [s] phase ``grip_hold``: after the grip is established the arm stands still this long before the lift
                                   # (the video shows its deformation close-up then; 0: lift at once)
    release_s: float = 1.5         # [s] after the hold the jaws open and the object falls back on the support
                                   # (objects with dynamics only; 0: the run ends after the hold)
    transfer_step0: float = 2e-6   # [m] first support-lowering increment (doubles each step)
    transfer_max: float = 2e-3     # [m] support lowered at most this much
    mu: float = 0.5                # pad friction coefficient
    mu_support: float = 0.5        # support friction coefficient
    dt: float = 0.01               # [s] control step
    idle_s: float = 0.5            # [s] still arm at the start
    approach_s: float = 2.0        # [s] arm motion to the grasp pose
    object_xy: tuple = (0.45, 0.0)
    table_z: float = 0.06          # support (pedestal top) height [m]
    floor_z: float | None = 0.0    # table top under the pedestal [m]: an object that falls off the pedestal lands
                                   # here (as drawn by the renderer); None: nothing below the pedestal
    support_size: tuple = (0.016, 0.016)  # pedestal top (x, y) [m]
    grasp_yaw_deg: float = 90.0    # jaw axis along world -x, fingers along +y (as configs/grasp_panda.yaml)
    pregrasp_offset: tuple = (-0.07, 0.0, 0.04)  # in the EE frame


def grasp_rotation(settings: GraspSettings) -> np.ndarray:
    """Grasp frame in the world (columns: along the fingers, jaw axis, up), from ``grasp_yaw_deg``."""
    yaw = np.radians(settings.grasp_yaw_deg)
    return np.array([[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]])


@dataclass
class ObjectGraspSim:
    """Panda + rigid pads + object physics (see the module docstring)."""

    physics: ObjectPhysics
    settings: GraspSettings = field(default_factory=GraspSettings)
    log: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        s = self.settings
        self.arm = PandaArm()
        self.pads = PandaPads(kin=self.arm.kin, mu=s.mu)
        self.R_grasp = grasp_rotation(s)
        self.support0 = plane_face([s.object_xy[0], s.object_xy[1], s.table_z], [0.0, 0.0, 1.0], mu=s.mu_support,
                                   name="support", half=(0.5 * s.support_size[0], 0.5 * s.support_size[1]),
                                   band=1e-3, e1=[1.0, 0.0, 0.0])
        self.floor = None if s.floor_z is None else plane_face(
            [s.object_xy[0], s.object_xy[1], s.floor_z], [0.0, 0.0, 1.0], mu=s.mu_support, name="table")
        if self.floor is not None:
            self.floor.support = True
        self.width = float(self.physics.width)
        self.height = float(self.physics.height)
        self.weight = float(self.physics.mass) * G
        c = np.array([s.object_xy[0], s.object_xy[1], s.table_z + 0.5 * self.height])
        mid = self.pads.center_in_ee(self.arm.T_hand_ee)
        self.T_grasp = make_T(self.R_grasp, c - self.R_grasp @ mid)
        self.T_pre = self.T_grasp.copy()
        self.T_pre[:3, 3] += self.R_grasp @ np.asarray(s.pregrasp_offset, float)
        self.T_lift = self.T_grasp.copy()
        self.T_lift[:3, 3] += np.array([0.0, 0.0, s.lift_height])
        self.q_home = self.arm.planar_seeds(self.T_pre)[0]
        self.gap_open = self.width + s.jaw_clearance
        self.gap_min = (1.0 - s.max_squeeze) * self.width
        self.reset()

    # ------------------------------------------------------------ state
    def reset(self) -> None:
        s = self.settings
        self.q = self.q_home.copy()
        self.gap = self.gap_open
        self.t = 0.0
        self.phase = "idle" if s.idle_s > 0 else "reach"
        self._idle_left = int(round(s.idle_s / s.dt))
        self._plan_approach()
        self._path_step = 0
        self.support = self.support0
        self.lowered = 0.0
        self._transfer_step = s.transfer_step0
        self.integral = 0.0
        self._e_prev = 0.0  # force error of the last control step (integral reset on crossing)
        self._F_prev = None  # grip force of the last control step outside the band
        self.settle_t = 0.0
        self._in_band = False
        self.hold_t = 0.0
        self.grip_hold_t = 0.0
        self.lift_v = 0.0
        self.release_t = 0.0
        self.hold_success = None  # success() and lift_height() at the end of the hold (before the release)
        self.hold_lift = None
        self.touch_gap = None
        self._prev = None  # (gap, force) of the last loaded step
        self.compliance = None
        self._compliance_last = None  # compliance of the last step alone (contacts stiffen while squeezed)
        self.lift_z = float(self.T_grasp[2, 3])
        self._lift_anchored = False   # the lift path starts at the hand pose reached (_anchor_lift)
        self.message = ""
        self.failed = None
        self.slipped = False
        st = self.physics.place(self.support, self.contact_faces(), self.settings.object_xy, self.R_grasp)
        self.state = st
        self.weight = float(self.physics.mass) * G  # consistent with the placed (curved T10) mesh
        self.z0 = float(st.center[2])
        self.last_wall = 0.0
        self.log = {k: [] for k in ("t", "phase", "gap", "force_target", "F_left", "F_right", "F_support",
                                    "Ft_left", "Ft_right", "Ft_support", "center", "lift", "deformation", "pad_z",
                                    "solved", "iterations", "cuts", "wall_s", "balance", "n_slip")}
        self._record({"solved": True, "wall_s": st.info.get("wall_s", 0.0), "iterations": st.info.get("iterations", 0),
                      "cuts": st.info.get("cuts", 0)})

    @property
    def dt(self) -> float:
        return self.settings.dt

    @property
    def force_target(self) -> float:
        return self.settings.force_target

    @property
    def T_ee(self) -> np.ndarray:
        return self.arm.fk(self.q)

    @property
    def finger_joint(self) -> float:
        return self.pads.joint_for_gap(self.gap)

    def pad_faces(self, q=None, gap=None):
        return self.pads.faces(self.q if q is None else q, self.gap if gap is None else gap)

    def contact_faces(self, q=None, gap=None):
        """Rigid faces of the object physics besides the support: the pads and the table under the pedestal."""
        return self.pad_faces(q, gap) + ([self.floor] if self.floor is not None else [])

    def grip_force(self, st=None) -> float:
        st = self.state if st is None else st
        return 0.5 * (st.forces["left"].normal + st.forces["right"].normal)

    def lift_height(self) -> float:
        return float(self.state.center[2] - self.z0)

    def held(self) -> bool:
        return self.state.forces["support"].normal <= 1e-6 * max(self.weight, 1e-9) and self.grip_force() > 0.0

    @property
    def releases(self) -> bool:
        """The run ends with the release (objects with dynamics)."""
        return self.settings.release_s > 0.0 and bool(getattr(self.physics, "dynamic", False))

    @property
    def done(self) -> bool:
        s = self.settings
        if self.failed is not None:
            return True
        if self.phase == "release":
            return self.release_t >= s.release_s
        return self.phase == "drop" and self.hold_t >= s.hold_s or (
            self.phase == "hold" and self.hold_t >= s.hold_s and not self.releases)

    def expected_end(self) -> float:
        """Approximate sim time at which the run ends [s], for progress displays: the scheduled phases
        (idle, approach, lift travel, hold) from the settings and the squeeze estimated from the jaw
        travel at the closing speeds plus the settle time, refined as the phases pass. A run that fails
        or drops the object ends at another time; the estimate is a guide only."""
        s = self.settings
        if self.done:
            return float(self.t)
        travel = max(self.gap_open - self.width - s.creep_margin, 0.0) / s.close_speed + s.creep_margin / s.creep_speed
        squeeze = travel + s.settle_s + 0.3                         # + about 0.3 s of force control
        to_top = (float(self.T_lift[2, 3]) - self.lift_z) / s.lift_speed
        rel = s.release_s if self.releases else 0.0
        lift = 10 * s.dt + to_top + s.hold_s + rel                  # load transfer: about ten steps
        t, ph = float(self.t), self.phase
        if ph in ("idle", "reach", "approach_ee"):
            return s.idle_s + s.approach_s + squeeze + lift
        if ph == "squeeze":
            return max(s.idle_s + s.approach_s + squeeze, t + s.settle_s) + lift
        if ph == "lift":
            return t + (to_top + s.hold_s + rel if self.held() else lift)
        if ph == "hold":
            return t + max(s.hold_s - self.hold_t, 0.0) + rel
        if ph == "release":
            return t + max(s.release_s - self.release_t, 0.0)
        return t + (self.gap_open - self.gap) / s.close_speed + to_top + max(s.hold_s - self.hold_t, 0.0)  # drop

    def success(self) -> bool:
        if self.phase == "release":  # judged at the end of the hold
            return self.failed is None and bool(self.hold_success)
        return (self.failed is None and self.phase == "hold" and self.held()
                and self.lift_height() >= 0.9 * self.settings.lift_height)

    # ------------------------------------------------------------ arm path
    def _ik_converge(self, q, T_des, tol=2e-5, n=400, path=None, rot_tol=1e-4, null_space=True):
        """Damped least-squares IK iterated until the position error is below ``tol`` and the rotation
        error below ``rot_tol``. ``null_space``: pull the redundant joint towards the home posture
        (planning); off for small tracking moves, where the pull keeps the iteration from converging."""
        for _ in range(n):
            q, _ = self.arm.ik_step(q, T_des, damping=2e-3, max_dq=0.05, q_pref=self.q_home if null_space else None)
            if path is not None:
                path.append(q.copy())
            e = pose_error(self.arm.fk(q), T_des)
            if np.linalg.norm(e[:3]) < tol and np.linalg.norm(e[3:]) < rot_tol:
                break
        return q

    def _anchor_lift(self, q) -> None:
        """At the first step the arm rises: the lift path becomes the vertical line from the hand pose actually reached,
        ``T_lift = fk(q)`` raised by ``lift_height``, ``lift_z`` its height. The approach IK stops within its tolerance
        (2e-5 m, 1e-4 rad) of ``T_grasp``; a lift path from ``T_grasp`` made the first lift step also correct that residual
        in one control step (cylinder: 43 um sideways and 1.3e-4 rad within 10 ms, the jaws dragging the held object
        across; docs/DETAILS.md, round 2026-11-15h)."""
        if self._lift_anchored:
            return
        T0 = self.arm.fk(q)
        self.T_lift = T0.copy()
        self.T_lift[2, 3] += self.settings.lift_height
        self.lift_z = float(T0[2, 3])
        self._lift_anchored = True

    def _plan_approach(self) -> None:
        path = [self.q_home.copy()]
        q = self._ik_converge(self.q_home.copy(), self.T_pre, tol=1e-3, path=path)
        q = self._ik_converge(q, self.T_grasp, path=path)
        self._path = np.asarray(path)
        self._path_s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(self._path, axis=0), axis=1))])

    def _follow(self) -> bool:
        n = max(1, int(round(self.settings.approach_s / self.dt)))
        self._path_step += 1
        if self._path_step >= n:
            self.q = self._path[-1].copy()
            return True
        x = self._path_step / n
        sarc = x * x * (3.0 - 2.0 * x) * self._path_s[-1]
        k = int(np.clip(np.searchsorted(self._path_s, sarc, side="right") - 1, 0, len(self._path) - 2))
        seg = max(self._path_s[k + 1] - self._path_s[k], 1e-12)
        self.q = self._path[k] + ((sarc - self._path_s[k]) / seg) * (self._path[k + 1] - self._path[k])
        if self.phase == "reach" and x > 0.5:
            self.phase = "approach_ee"
        return False

    # ------------------------------------------------------------ control
    def _force_control(self, F: float) -> float:
        """New gap from the PI law (gain-scheduled by the measured compliance); 0 change in the band."""
        s = self.settings
        e = s.force_target - F
        # hysteresis: enter the band near the target (half the tolerance), leave it at the full tolerance
        if abs(e) <= (1.0 if self._in_band else 0.5) * s.force_tol * s.force_target:
            self._in_band = True
            self.settle_t += self.dt
            return self.gap
        self._in_band = False
        self.settle_t = 0.0
        if e * self._e_prev < 0.0:  # the force crossed the target: drop the integral (no wind-up overshoot)
            self.integral = 0.0
        self._e_prev = e
        F_prev, self._F_prev = self._F_prev, F
        self.integral = float(np.clip(self.integral + e * self.dt, -2.0 * s.force_target, 2.0 * s.force_target))
        C = self.compliance
        if C is None:  # secant since first touch
            C = max(self.touch_gap - self.gap, s.creep_speed * self.dt) / max(F, 1e-9)
        dw = -(s.kp * e + s.ki * self.integral * self.dt) * C
        if e > 0.0:  # closing: at most a fraction of the remaining force error per step (the force lags the jaws)
            # error left once the force has caught up: extrapolate its rate over the lag
            rate = 0.0 if F_prev is None else max(F - F_prev, 0.0)
            e_lag = e - s.lag_steps * rate
            C_cap = C if self._compliance_last is None else min(C, self._compliance_last)
            dw = max(dw, -s.approach_fraction * max(e_lag, 0.0) * C_cap)
        closure = max(self.touch_gap - self.gap, s.creep_speed * self.dt)
        v_close = s.close_speed + (s.squeeze_speed - s.close_speed) * min(max(F / (0.5 * s.force_target), 0.0), 1.0)
        dw = float(np.clip(dw, -min(v_close * self.dt, closure), s.close_speed * self.dt))
        return float(np.clip(self.gap + dw, self.gap_min, self.gap_open))

    def _update_compliance(self, gap_new: float, F_new: float) -> None:
        if self._prev is not None:
            dg, dF = gap_new - self._prev[0], F_new - self._prev[1]
            if abs(dF) > 1e-3 * self.settings.force_target and abs(dg) > 0:
                C = -dg / dF
                if C > 0:
                    self.compliance = C if self.compliance is None else 0.5 * (self.compliance + C)
                    self._compliance_last = C
        self._prev = (gap_new, F_new)

    # ------------------------------------------------------------ step
    def step(self, dt: float | None = None) -> None:
        if self.done:
            return
        s = self.settings
        self.t += self.dt
        support = None
        try:
            if self.phase == "idle":
                self._idle_left -= 1
                if self._idle_left <= 0:
                    self.phase = "reach"
            elif self.phase in ("reach", "approach_ee"):
                if self._follow():
                    self.phase = "squeeze"
            elif self.phase == "squeeze":
                F = self.grip_force()
                if self.touch_gap is None:
                    v = s.close_speed if self.gap > self.width + s.creep_margin else s.creep_speed
                    self.gap = max(self.gap_min, self.gap - v * self.dt)
                else:
                    self.gap = self._force_control(F)
                    if self.settle_t >= s.settle_s:
                        self.phase = "grip_hold" if s.grip_hold_s > 0.0 else "lift"
                        self.grip_hold_t = 0.0
                    elif self.gap <= self.gap_min + 1e-12 and F < (1 - s.force_tol) * s.force_target:
                        self.message = f"jaw limit reached at {F:.3f} N"
                        self.phase = "lift"
            elif self.phase == "grip_hold":   # the arm and the jaws stand still (the force stays in its band), then the lift
                self.grip_hold_t += self.dt
                self.gap = self._force_control(self.grip_force())   # the force control of the squeeze goes on
                if self.grip_hold_t >= s.grip_hold_s - 1e-9:
                    self.phase = "lift"
            elif self.phase == "lift":
                if not self.held() and not self.slipped:
                    if self.lowered >= s.transfer_max - 1e-12:
                        self.slipped = True
                        self.message = (f"slip: the support still carries {self.state.forces['support'].normal:.3g} N "
                                        f"after lowering it {1e3 * self.lowered:.1f} mm (pad friction cannot hold "
                                        f"the weight {self.weight:.3g} N)")
                        self.phase = "drop"
                    else:
                        self.lowered = min(s.transfer_max, self.lowered + self._transfer_step)
                        self._transfer_step *= 2.0
                        support = self.support0.moved(self.support0.center - [0.0, 0.0, self.lowered], self.support0.R)
                        self.support = support
                else:
                    self._anchor_lift(self.q)
                    if s.lift_accel is None:
                        self.lift_v = s.lift_speed
                    else:   # starts at 0.01 m/s, ramps up and down at lift_accel (stops from at most 0.01 m/s at the top)
                        r = max(float(self.T_lift[2, 3]) - self.lift_z, 0.0)
                        self.lift_v = min(s.lift_speed, max(0.01, self.lift_v + s.lift_accel * self.dt), float(np.sqrt(1e-4 + 2.0 * s.lift_accel * r)))
                    self.lift_z = min(float(self.T_lift[2, 3]), self.lift_z + self.lift_v * self.dt)
                    T_des = self.T_lift.copy()
                    T_des[2, 3] = self.lift_z
                    self.q = self._ik_converge(self.q, T_des, tol=1e-8, n=50, rot_tol=1e-9, null_space=False)
                    if self.lift_z >= self.T_lift[2, 3] - 1e-9:
                        self.phase = "hold"
            elif self.phase == "drop":
                self.gap = min(self.gap_open, self.gap + s.close_speed * self.dt)
                if self.gap >= self.gap_open - 1e-12:
                    self._anchor_lift(self.q)
                    self.lift_z = min(float(self.T_lift[2, 3]), self.lift_z + s.lift_speed * self.dt)
                    T_des = self.T_lift.copy()
                    T_des[2, 3] = self.lift_z
                    self.q = self._ik_converge(self.q, T_des, tol=1e-8, n=50, rot_tol=1e-9, null_space=False)
                    if self.lift_z >= self.T_lift[2, 3] - 1e-9:
                        self.hold_t += self.dt
            elif self.phase == "hold":
                self.hold_t += self.dt
                F = self.grip_force()
                if abs(s.force_target - F) > 2.0 * s.force_tol * s.force_target:  # wide band while holding
                    self.gap = self._force_control(F)
                if self.hold_t >= s.hold_s and self.releases:
                    self.hold_success, self.hold_lift = self.success(), self.lift_height()
                    self.phase = "release"
                    support = self.support = self.support0  # back to its height: the object lands on it
                    self._start_substep_monitor()
            elif self.phase == "release":
                self.release_t += self.dt
                self.gap = min(self.gap_open, self.gap + s.close_speed * self.dt)
            t0 = time.perf_counter()
            st = self.physics.step(self.contact_faces(), support)
            self.last_wall = time.perf_counter() - t0
            self._keep_substep_log(self.t - self.dt, self.dt)
        except PhysicsStepError as e:
            self.failed = f"{self.phase} at t = {self.t:.2f} s: {e}"
            self.message = self.failed
            self._record({"solved": False, "wall_s": 0.0, "iterations": 0, "cuts": 0})
            return
        self.state = st
        F = self.grip_force()
        if self.phase == "squeeze":
            if self.touch_gap is None and (st.forces["left"].normal > 0 or st.forces["right"].normal > 0):
                self.touch_gap = self.gap + s.creep_speed * self.dt
            if self.touch_gap is not None and st.info.get("solved"):
                self._update_compliance(self.gap, F)
        self._record(st.info)

    # ------------------------------------------------------------ landing impact (substep resolution)
    def _start_substep_monitor(self) -> None:
        """From the release on, the object's substep monitor (``DynamicFEMObject.set_substep_monitor``) is on and its
        rows are kept with the absolute time (``substep_log``): the landing impact lasts a few ms and is not resolved
        by the control steps."""
        if hasattr(self.physics, "set_substep_monitor"):
            self.physics.set_substep_monitor(True)
            self.substep_rows = []
            self.substep_faces = list(self.physics.contact.names)

    def _keep_substep_log(self, t0: float, dt: float) -> None:
        """Rows of the last object step (``last_substep_log``) with ``t_end`` turned into the absolute time
        ``t0 + t_end dt`` (t0: the start of the step)."""
        rows = getattr(self.physics, "last_substep_log", None) if hasattr(self, "substep_rows") else None
        if rows is None or len(rows) == 0:
            return
        rows = np.array(rows, float)
        rows[:, 0] = t0 + rows[:, 0] * dt
        self.substep_rows.append(rows)

    def substep_log(self) -> np.ndarray | None:
        """All monitored substep rows ``(t, h, ga, d_max, f_n[k], n_active[k] ...)`` since the release, or None."""
        rows = getattr(self, "substep_rows", None)
        return np.concatenate(rows) if rows else None

    def landing_impact(self, pads: tuple = ("left", "right")) -> dict | None:
        """The first landing impact after the release, at substep resolution (``substep_log``): it starts at the
        first substep with an active point on a face other than the pads (the support, or the table) and ends at
        the first later substep where that contact is lost (no active point on those faces) or its normal force is
        back to zero. Returned: the face first touched, start and end time, duration, number of substeps, the peak
        of the largest nodal deformation norm with the rigid motion removed (the measure of the logged
        ``deformation``) over the impact and its time, the peak normal force of the support faces, the largest pad
        force during the impact (0: the pads are clear), the deformation at the last substep before the touch, and
        whether the impact ended within the run."""
        L = self.substep_log()
        if L is None:
            return None
        names = getattr(self, "substep_faces", [])
        K = (L.shape[1] - 4) // 2
        if len(names) != K:
            names = [f"face{k}" for k in range(K)]
        fn, na = L[:, 4::2], L[:, 5::2]
        sup = np.array([n not in pads for n in names])
        pad = ~sup
        touch = (na[:, sup] > 0).any(axis=1)
        if not touch.any():
            return {"found": False, "substeps_logged": int(len(L))}
        i0 = int(np.argmax(touch))
        f_sup = fn[:, sup].sum(axis=1)
        ended = (~touch) | (f_sup <= 0.0)
        later = np.nonzero(ended[i0 + 1:])[0]
        i1 = i0 + 1 + int(later[0]) if later.size else len(L)  # first substep after the impact (exclusive end)
        w = slice(i0, i1)
        j = i0 + int(np.argmax(L[w, 3]))
        first = [names[k] for k in np.nonzero(sup)[0] if na[i0, k] > 0]
        return {
            "found": True, "face": first, "t_start": float(L[i0, 0] - L[i0, 1]), "t_end": float(L[i1 - 1, 0]),
            "duration_s": float(L[i1 - 1, 0] - (L[i0, 0] - L[i0, 1])), "substeps": int(i1 - i0),
            "ended": bool(later.size), "end_reason": ("contact lost" if not touch[i1] else "force zero") if later.size else "run ended",
            "peak_deformation_m": float(L[j, 3]), "t_peak": float(L[j, 0]),
            "peak_support_force_N": float(f_sup[w].max()), "max_pad_force_N": float(fn[w][:, pad].max()) if pad.any() else 0.0,
            "deformation_before_m": float(L[i0 - 1, 3]) if i0 > 0 else None,
            "h_min_s": float(L[w, 1].min()), "h_max_s": float(L[w, 1].max()), "ga_substeps": int(L[w, 2].sum()),
            "substeps_logged": int(len(L)),
        }

    def _record(self, info: dict) -> None:
        st = self.state
        f = st.forces
        L = self.log
        L["t"].append(self.t)
        L["phase"].append(self.phase)
        L["gap"].append(self.gap)
        L["force_target"].append(self.settings.force_target)
        L["F_left"].append(f["left"].normal)
        L["F_right"].append(f["right"].normal)
        L["F_support"].append(f["support"].normal)
        L["Ft_left"].append(f["left"].tangential.copy())
        L["Ft_right"].append(f["right"].tangential.copy())
        L["Ft_support"].append(f["support"].tangential.copy())
        L["center"].append(st.center.copy())
        L["lift"].append(float(st.center[2] - self.z0) if hasattr(self, "z0") else 0.0)
        L["deformation"].append(st.deformation_max)
        L["pad_z"].append(float(np.mean([p.center[2] for p in self.pad_faces()])))
        L["solved"].append(bool(info.get("solved", False)))
        L["iterations"].append(int(info.get("iterations", 0)))
        L["cuts"].append(int(info.get("cuts", 0)))
        L["wall_s"].append(float(info.get("wall_s", 0.0)))
        total = sum(b.force for b in f.values()) + self.weight * np.array([0.0, 0.0, -1.0])
        L["balance"].append(float(np.linalg.norm(total) / max(self.weight, 1e-12)))
        L["n_slip"].append(int(sum(b.n_slip for k, b in f.items() if k in ("left", "right"))))

    def run(self, t_max: float = 30.0, callback=None) -> dict:
        while not self.done and self.t < t_max:
            self.step()
            if callback is not None:
                callback(self)
        return self.arrays()

    def arrays(self) -> dict:
        return {k: (list(v) if k == "phase" else np.asarray(v)) for k, v in self.log.items()}
