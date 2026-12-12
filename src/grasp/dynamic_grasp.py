"""Grasp loop with the dynamic Panda two-way coupled to a dynamic FEM object (opt-in, ``--arm dynamic``).

:class:`DynamicArmGraspSim` runs the phases and the planner of :class:`~src.grasp.object_grasp.ObjectGraspSim`
(same approach path, same lift-height law, same load transfer of the support) at the control step ``dt``
(10 ms), but the arm is no longer set to the planned joints: the planned joints are the reference of the joint
controller of the dynamic arm (:mod:`src.robot.control`, computed torque at 1 kHz, Panda torque, rate and
velocity limits), linearly interpolated over the control step, and the gripper is the force-limited drive of the
Franka Hand: it closes at a speed (``close_speed``, ``creep_speed`` near the object, as the kinematic jaws) and,
in contact, presses with its force command ``F_cmd`` (at most 70 N per finger), which rises from
``touch_fraction`` of the grip target at the first touch to the target over ``force_ramp_s``. There is no
direct setting of the pad gap: the pads are where the dynamic fingers are.

**Coupling (contact).** From the squeeze on, the arm and the object take the same step ``arm_dt`` (1 ms, the
period of the Panda's torque interface). One coupled step:

1. the arm step with the pad forces linearised about the last interface solution, ``W(c) = W* + S (c - c*)``
   (``S`` the object's condensed interface tangent, :func:`~src.grasp.fem_coupling.pad_interface`), i.e. the
   explicit generalised force ``-J^T W*`` and the implicit stiffness ``K = J^T S J`` (``J`` the pad-centre
   Jacobians) of the semi-implicit integrator: linearly implicit staggered coupling;
2. the object step (backward Euler, its own Newton) with the pads at the arm's new pose;
3. the interface check: the object's end-of-step pad force ``W1`` against the force the arm used,
   ``e = W1 - W(c1)``; if ``|e|`` is above ``couple_tol`` times the force scale, both steps are repeated from the
   step start with the linearisation at the new solution (a Newton iteration on the interface: the object is
   rolled back, :func:`~src.grasp.fem_coupling.restore`), so at acceptance both sides used the same force to the
   tolerance and the work of the contact force on the arm and on the object agree (logged per step).
   If the iteration does not converge within ``couple_max_iter``, the step is rolled back and cut in halves (down to
   ``arm_dt / 2^max_cut_depth``); an interval that still does not converge at the smallest cut is rejected
   (:class:`~src.grasp.object_physics.PhysicsStepError`, the run stops): an unconverged interface is never accepted
   (before 2026-11-15h it was accepted at the smallest cut and counted as ``unconverged``; docs/DETAILS.md).
   The object's substep plan (impact substeps and their integrator) is decided by the first iteration of an interval
   and kept for its other iterations (``DynamicFEMObject.substep_plan``); where a later iteration needs finer
   substeps (an impact the plan does not resolve) the object step cuts them as its impact control does (the substep
   is rejected and repeated finer) and the plan keeps the refinement: it is never coarsened within the interval, so
   the iteration does not switch between plans (2026-11-15i).

Without the tangent (``K = 0``) this is the explicit force exchange, unstable once ``k dt^2 / m_eff`` exceeds
about 4 (``m_eff`` 0.23 kg of the finger coordinate). With ``K = S`` the scheme is the backward-Euler (linearly
implicit) treatment of the contact on the arm side, stable for any stiffness (``tests/test_coupling.py``).

Out of contact (idle, reach, approach) the object keeps its control step and the arm runs ``dt / arm_dt`` steps
inside it (no interface, nothing to match). Pad moments are exchanged explicitly (lagged one step).

**Rigid contact (Phase 3, opt-in ``rigid_contact``).** The arm's links, hand and pads against the table (``floor_z``),
self-collision of non-adjacent links and the joint position limits by the Moreau-Jean step of
:mod:`src.robot.nonsmooth`. Splitting: the FEM pad contact stays in the linearly implicit staggered coupling above
(its condensed tangent ``K_c = J^T S J`` and force ``Q_c``), the rigid contacts are solved inside each arm step of the
interface iteration, on the Delassus operator with ``W = M + h D + h^2 K_c`` (the arm already stiffened by the FEM
tangent); the interface iteration then checks the object's force at the arm's new pose as before. The FEM object
against the table is the object's own contact (support and floor faces) and is not duplicated.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..robot.control import HAND_FORCE_CONT
from ..robot.coupling import FINGERS, DynamicPanda
from . import fem_coupling as FC
from .arm import make_T, pose_error
from .object_grasp import ObjectGraspSim
from .object_physics import PhysicsStepError

COUPLED_PHASES = ("squeeze", "grip_hold", "lift", "hold", "release", "drop")


@dataclass
class DynamicArmGraspSim(ObjectGraspSim):
    """:class:`~src.grasp.object_grasp.ObjectGraspSim` with the dynamic arm (see the module docstring)."""

    arm_dt: float = 1e-3               # [s] arm step = coupled step
    controller: str = "computed_torque"
    couple_tol: float = 1e-3           # interface force mismatch accepted, fraction of the force scale
    couple_max_iter: int = 6           # interface iterations per step
    light_inner: bool = True           # the object's reported state only at the last arm step of a control step
    tangent_every: int = 10            # recompute the condensed interface tangent every this many coupled steps
    max_cut_depth: int = 6             # step cutting: halve the coupled step up to this many times when the interface
                                       # iteration does not converge or the object step fails (0: off, as the first Phase 2 runs);
                                       # an interval unconverged at the smallest cut is rejected (PhysicsStepError)
    use_tangent: bool = True           # False: explicit force exchange (for the stability study only)
    rigid_contact: bool = False        # Phase 3: Moreau-Jean contact of the arm (table, self-collision, joint limits)
    limits_override: dict | None = None   # tests only: {coordinate: (lo, hi)} replacing joint ranges of the contact model
    native_coupling: bool = False      # the object side of the interface iteration in one native call per iteration
                                       # (deferred commit, pad wrench and interface tangent from the step's own final
                                       # evaluation, see _try_native); False: the Python reference path (_try)
    touch_fraction: float = 0.1        # F_cmd at the first touch, fraction of the target
    force_ramp_s: float = 0.3          # [s] F_cmd rises to the target over this time after the touch
    dlog: dict = field(default_factory=dict)

    # ------------------------------------------------------------ state
    def reset(self) -> None:
        if not getattr(self.physics, "dynamic", False):
            raise ValueError("the dynamic arm couples to objects with implicit dynamics (DynamicFEMObject)")
        self.__dict__.pop("robot", None)   # the parent's reset places the object with the arm at its home pose
        super().reset()
        s = self.settings
        self.n_sub = int(round(s.dt / self.arm_dt))
        if abs(self.n_sub * self.arm_dt - s.dt) > 1e-12:
            raise ValueError("the control step must be a multiple of arm_dt")
        if s.force_target > HAND_FORCE_CONT:
            raise ValueError(f"grip target {s.force_target} N above the Franka Hand's {HAND_FORCE_CONT} N")
        self.robot = DynamicPanda(self.q_home, self.pads.joint_for_gap(self.gap_open), dt=self.arm_dt,
                                  mode=self.controller, pad_center_local=self.pads.center_local)
        self.q_ref = self.q_home.copy()
        self.q_ref_prev = self.q_home.copy()
        self.s_ref = self.pads.joint_for_gap(self.gap_open)
        self.robot.ctrl.grip_mode = "position"
        self.robot.ctrl.F_grip = HAND_FORCE_CONT
        if self.rigid_contact:
            self._enable_rigid_contact()
        self.F_cmd = 0.0
        self.touch_t = None   # first contact force on a pad (object side)
        self.press_t = None   # the hand detected the contact (stall) and switched to its force command
        self.coupled = False
        self.iface = None
        self.support_world = self.support0
        self.physics_dt0 = getattr(self.physics, "dt", s.dt)
        if hasattr(self.physics, "dt"):
            self.physics.dt = s.dt
        self.dlog = {k: [] for k in ("t", "z", "zd", "tau", "q_ref", "ee_err", "F_cmd", "iters", "e_max",
                                     "W_arm", "W_obj", "P_arm", "P_obj", "W", "M", "S_norm", "K_s", "cuts", "unconverged", "tau_max",
                                     "sat", "guard", "substeps", "wall_arm", "wall_obj", "wall_iface")}
        self._log_dyn([], 0.0, [], (0.0, 0.0, 0.0))

    def _enable_rigid_contact(self) -> None:
        from ..robot.collision import Geom
        from ..robot.nonsmooth import Materials
        from .dynamic_carry import CUP_MATERIALS

        s = self.settings
        static = [] if s.floor_z is None else [Geom("plane", (), np.eye(3), [0.0, 0.0, s.floor_z], "table", "table")]
        W = self.robot.enable_contact(static=static, materials=Materials(dict(CUP_MATERIALS)))
        if self.limits_override:
            for i, (lo, hi) in self.limits_override.items():
                W.limits[0][i], W.limits[1][i] = lo, hi
        self.rc_log = {k: [] for k in ("t", "n_active", "impulse_N_s", "limit_torque", "pgs", "newton", "residual",
                                       "pen")}

    def _rc_record(self) -> None:
        R = self.robot
        res = getattr(R, "last", None)
        if res is None or not hasattr(self, "rc_log"):
            return
        L = self.rc_log
        L["t"].append(self.t)
        L["n_active"].append(sum(1 for c in res.contacts if c["P"][0] > 0) + sum(1 for l in res.limits if l["P"] > 0))
        L["impulse_N_s"].append(float(sum(c["P"][0] for c in res.contacts)))
        lt = np.zeros(R.dyn.n)
        for l in res.limits:
            lt[l["coord"]] += (1.0 if l["side"] < 0 else -1.0) * l["P"] / R.dt
        L["limit_torque"].append(lt)
        L["pgs"].append(res.iterations)
        L["newton"].append(res.newton)
        L["residual"].append(res.residual)
        L["pen"].append(res.proj_before)
        R.last = None

    @property
    def gap(self) -> float:   # the pad gap of the actual finger slide
        return self.pads.gap(self.robot.z[7]) if hasattr(self, "robot") else self._gap0

    @gap.setter
    def gap(self, v) -> None:  # the parent's reset sets the open gap before the robot exists
        self._gap0 = float(v)

    def pad_faces(self, q=None, gap=None):
        return self.pads.faces(self.robot.q if q is None else q, self.gap if gap is None else gap) \
            if hasattr(self, "robot") else super().pad_faces(q, gap)

    @property
    def q(self):
        return self.robot.q if hasattr(self, "robot") else self._q0

    @q.setter
    def q(self, v) -> None:  # the parent's reset sets the home pose before the robot exists
        self._q0 = np.asarray(v, float).copy()

    def _faces_world(self, z, support) -> list:
        return self.pads.faces(z[:7], self.pads.gap(z[7])) + ([self.floor] if self.floor is not None else []) + [support]

    def _faces_world_dyn(self, z, support) -> list:
        """:meth:`_faces_world` from the arm's own forward kinematics (``DynamicPanda.poses``, the compiled tree; the
        same finger frames as the description kinematics of ``pads.faces`` to round-off), its poses kept for the
        Jacobians at the end of the step (native coupling)."""
        R = self.robot
        poses = R.poses(z)
        self._pcache = (np.array(z, float), poses)
        tpl = getattr(self, "_pad_tpl", None)
        if tpl is None:
            tpl = self._pad_tpl = self.pads.faces(np.asarray(z[:7], float), self.pads.gap(z[7]))
        cl = self.pads.center_local
        out = []
        for k, name in enumerate(FINGERS):
            Rb, pb = R.body_pose(name, poses=poses)
            out.append(tpl[k].moved(pb + Rb @ cl, np.stack([Rb[:, 0], Rb[:, 2], -Rb[:, 1]], axis=1)))
        return out + ([self.floor] if self.floor is not None else []) + [support]

    # ------------------------------------------------------------ planner (control step)
    def _follow_ref(self) -> bool:
        n = max(1, int(round(self.settings.approach_s / self.dt)))
        self._path_step += 1
        if self._path_step >= n:
            self.q_ref = self._path[-1].copy()
            return True
        x = self._path_step / n
        # quintic "smootherstep" (zero velocity and acceleration at both ends; 2026-11-15 l: the cubic smoothstep of the
        # kinematic arm starts and stops with an acceleration step, a jerk impulse in the 1 kHz joint reference)
        sarc = x * x * x * (10.0 + x * (6.0 * x - 15.0)) * self._path_s[-1]
        k = int(np.clip(np.searchsorted(self._path_s, sarc, side="right") - 1, 0, len(self._path) - 2))
        seg = max(self._path_s[k + 1] - self._path_s[k], 1e-12)
        self.q_ref = self._path[k] + ((sarc - self._path_s[k]) / seg) * (self._path[k + 1] - self._path[k])
        if self.phase == "reach" and x > 0.5:
            self.phase = "approach_ee"
        return False

    def _open_gripper(self, speed: float) -> None:
        """Position mode, the reference opens at ``speed`` (pad gap rate) to the open gap, force limit 70 N."""
        c = self.robot.ctrl
        if c.grip_mode != "position":
            c.grip_mode = "position"
            self.s_ref = self.robot.s
        c.F_grip = HAND_FORCE_CONT
        self.s_ref = min(self.pads.joint_for_gap(self.gap_open), self.s_ref + 0.5 * speed * self.dt)

    def _plan(self):
        """Phase logic and references for this control step (as ObjectGraspSim.step, gripper through the drive).
        Returns the support face if it moves in this step, else None."""
        s = self.settings
        c = self.robot.ctrl
        support = None
        if self.phase == "idle":
            self._idle_left -= 1
            if self._idle_left <= 0:
                self.phase = "reach"
        elif self.phase in ("reach", "approach_ee"):
            if self._follow_ref():
                self.phase = "squeeze"
        elif self.phase == "squeeze":
            F = self.grip_force()
            if c.grip_mode != "grasp":
                c.grip_mode = "grasp"
                c.start_grasp()
            if c.grasp_state == "closing":   # the hand's own contact sensing (stall), not the object's force
                v = s.close_speed if self.gap > self.width + s.creep_margin else s.creep_speed
                self.F_cmd = self.touch_fraction * s.force_target
            else:
                if self.press_t is None:
                    self.press_t = self.t - self.dt
                v = s.creep_speed
                self.F_cmd = min(s.force_target, s.force_target * (self.touch_fraction + (1.0 - self.touch_fraction)
                                                                    * (self.t - self.press_t) / self.force_ramp_s))
            c.v_grip, c.F_grip = -0.5 * v, self.F_cmd
            if self.press_t is not None and self.F_cmd >= s.force_target and abs(F - s.force_target) <= s.force_tol * s.force_target:
                self.settle_t += self.dt
            else:
                self.settle_t = 0.0
            if self.settle_t >= s.settle_s:
                self.phase = "grip_hold" if s.grip_hold_s > 0.0 else "lift"
                self.grip_hold_t = 0.0
            elif self.gap <= self.gap_min + 1e-12 and F < (1 - s.force_tol) * s.force_target:
                self.message = f"jaw limit reached at {F:.3f} N"
                self.phase = "lift"
        elif self.phase == "grip_hold":
            self.grip_hold_t += self.dt
            if self.grip_hold_t >= s.grip_hold_s - 1e-9:
                self.phase = "lift"
        elif self.phase == "lift":
            if not self.held() and not self.slipped:
                if self.lowered >= s.transfer_max - 1e-12:
                    self.slipped = True
                    self.message = (f"slip: the support still carries {self.state.forces['support'].normal:.3g} N "
                                    f"after lowering it {1e3 * self.lowered:.1f} mm")
                    self.phase = "drop"
                else:
                    self.lowered = min(s.transfer_max, self.lowered + self._transfer_step)
                    self._transfer_step *= 2.0
                    support = self.support0.moved(self.support0.center - [0.0, 0.0, self.lowered], self.support0.R)
                    self.support = support
            else:
                self._anchor_lift(self.q_ref)
                # the lift starts and ends at rest (2026-11-15 l): the speed ramps at lift_accel (default 0.01 m/s^2 when the
                # settings give none) and comes down as sqrt(2 a r) to the top; the kinematic arm's start at 0.01 m/s (or at
                # lift_speed) is a velocity step of the joint reference, 3.6x Franka's joint-2 acceleration and 7.2x its jerk
                # limit when sampled at 1 kHz
                a_l = s.lift_accel if s.lift_accel is not None else 0.01
                r = max(float(self.T_lift[2, 3]) - self.lift_z, 0.0)
                self.lift_v = min(s.lift_speed, self.lift_v + a_l * self.dt, float(np.sqrt(2.0 * a_l * r)))
                if self.lift_v * self.dt >= r or r <= 1e-9:
                    self.lift_v = 0.0
                    self.lift_z = float(self.T_lift[2, 3])
                self.lift_z = min(float(self.T_lift[2, 3]), self.lift_z + self.lift_v * self.dt)
                T_des = self.T_lift.copy()
                T_des[2, 3] = self.lift_z
                self.q_ref = self._ik_converge(self.q_ref, T_des, tol=1e-8, n=50, rot_tol=1e-9, null_space=False)
                if self.lift_z >= self.T_lift[2, 3] - 1e-9:
                    self.phase = "hold"
        elif self.phase == "drop":
            self._open_gripper(s.close_speed)
            if self.gap >= self.gap_open - 1e-4:
                self._anchor_lift(self.q_ref)
                self.lift_z = min(float(self.T_lift[2, 3]), self.lift_z + s.lift_speed * self.dt)
                T_des = self.T_lift.copy()
                T_des[2, 3] = self.lift_z
                self.q_ref = self._ik_converge(self.q_ref, T_des, tol=1e-8, n=50, rot_tol=1e-9, null_space=False)
                if self.lift_z >= self.T_lift[2, 3] - 1e-9:
                    self.hold_t += self.dt
        elif self.phase == "hold":
            self.hold_t += self.dt
            if self.hold_t >= s.hold_s and self.releases:
                self.hold_success, self.hold_lift = self.success(), self.lift_height()
                self.phase = "release"
                support = self.support = self.support0
                self._start_substep_monitor()   # landing impact at substep resolution (ObjectGraspSim.landing_impact)
        elif self.phase == "release":
            self.release_t += self.dt
            self._open_gripper(s.close_speed)
        return support

    # ------------------------------------------------------------ physics
    def _arm_alone(self, ref) -> None:
        R = self.robot
        tau, M, h = R.control(ref)
        z1, zd1 = R.advance(tau, M, h)
        R.commit(z1, zd1, tau)
        return tau

    def _coupled(self, ref, support_new):
        """One coupled step of ``arm_dt`` (see the module docstring); returns the step record. The controller torque
        is computed once per ``arm_dt`` (the torque period) and held; if the interface iteration does not converge or
        the object step fails, the interval is cut in halves (arm and object, the torque held over both) down to
        ``arm_dt / 2^max_cut_depth`` (step cutting)."""
        R = self.robot
        w0 = time.perf_counter()
        tau, M, h = R.control(ref)
        self._w = [time.perf_counter() - w0, 0.0, 0.0]
        rec = {"iters": 0, "e_max": 0.0, "P_arm": 0.0, "P_obj": 0.0, "cuts": 0, "substeps": 1, "depth": 0}
        st = self._interval(tau, (M, h), support_new, self.arm_dt, 0, rec)
        if hasattr(self.physics, "dt"):
            self.physics.dt = self.arm_dt
        R.tau = np.asarray(tau, float).copy()
        it = self.iface
        pc = getattr(self, "_pcache", None)
        poses = pc[1] if pc is not None and np.array_equal(pc[0], R.z) else R.poses()
        cz = R.pad_centers(poses=poses)
        jz = R.jacobians(list(zip(FINGERS, cz)), poses=poses)
        self._zcache = (R.z.copy(), cz, jz)          # the next coupled step starts here
        J = np.vstack([Jv for Jv, _ in jz])
        rec.update({"W": it["W"].copy(), "M": it["M"].copy(), "S_norm": float(np.abs(it["S"]).max()),
                    "K_s": float(J[:, 7] @ it["S"] @ J[:, 7]), "wall": tuple(self._w)})
        return st, tau, rec

    def _interval(self, tau, terms, support_new, H: float, depth: int, rec: dict):
        """Advance arm and object over ``H`` with the held torque; on failure cut into two halves (recursively)."""
        R, obj = self.robot, self.physics
        z0, zd0, sup0, it0 = R.z.copy(), R.zd.copy(), self.support_world, self.iface
        t1 = time.perf_counter()
        native = self._native_ok()
        pre = FC.snapshot_light(obj) if native else FC.snapshot(obj)
        self._w[2] += time.perf_counter() - t1
        # the object's substep plan is decided by the first interface iteration of this interval and kept (refined
        # only) for the others, so the iteration solves one discrete problem (the object step is otherwise a
        # discontinuous function of the pad pose through the impact control); reset for every interval
        plan_on = hasattr(obj, "substep_plan") and getattr(obj, "_adaptive", None) is None
        sp0 = obj.dyn_stats.get("plan_splits", 0) if plan_on else 0
        if plan_on:
            obj.substep_plan = None
        try:
            ok, st, part = (self._try_native if native else self._try)(tau, terms, support_new, H, pre)
        finally:
            if plan_on:
                obj.substep_plan = None
                rec["plan_splits"] = rec.get("plan_splits", 0) + obj.dyn_stats.get("plan_splits", 0) - sp0
        if not ok and depth >= self.max_cut_depth:
            # no smaller cut: reject the step (an interface that did not converge is never accepted; the object and the
            # arm were rolled back by _try / _try_native)
            if "error" in part:   # the object step itself failed
                raise PhysicsStepError(part["error"])
            raise PhysicsStepError(f"interface iteration not converged at the smallest cut (H = {H:.3g} s, "
                                   f"{part['iters']} iterations, |e| = {part['e_max']:.3g} N)")
        if ok:
            # the accepted object step's substep rows (monitor on from the release), absolute time: the interval starts at
            # self._t_iv (set by step() per arm step, advanced here over every accepted interval, cut halves included)
            t_iv = getattr(self, "_t_iv", None)
            if t_iv is not None:
                self._keep_substep_log(t_iv, H)
                self._t_iv = t_iv + H
            for k in ("iters",):
                rec[k] += part[k]
            rec["e_max"] = max(rec["e_max"], part["e_max"])
            rec["P_arm"] += part["P_arm"]
            rec["P_obj"] += part["P_obj"]
            rec["depth"] = max(rec["depth"], depth)
            rec["substeps"] = max(rec["substeps"], int(st.info.get("substeps", 1)))
            return st
        # cut: back to the start of the interval (arm, object, interface), two halves with the torque held
        R.z, R.zd = z0, zd0
        (FC.restore_light if native else FC.restore)(obj, pre)
        self.support_world, self.iface = sup0, it0
        rec["cuts"] += 1
        rec["iters"] += part["iters"]
        self._interval(tau, terms, support_new, 0.5 * H, depth + 1, rec)
        M, h = R.dyn.terms(R.z, R.zd)   # robot terms at the midpoint state for the second half
        return self._interval(tau, (M, h), None, 0.5 * H, depth + 1, rec)

    def _try(self, tau, terms, support_new, H: float, pre: dict):
        """Arm + object over ``H`` with the interface Newton (see the module docstring). Returns ``(converged,
        state, record)``; on failure the object is rolled back to ``pre`` and the arm is not committed."""
        R, obj = self.robot, self.physics
        M, h = terms
        w0 = time.perf_counter()
        zc = getattr(self, "_zcache", None)
        if zc is not None and np.array_equal(zc[0], R.z):   # computed at this configuration at the end of the last step
            c0, jac = zc[1], zc[2]
        else:
            poses = R.poses()
            c0 = R.pad_centers(poses=poses)
            jac = R.jacobians(list(zip(FINGERS, c0)), poses=poses)
        J = np.vstack([Jv for Jv, _ in jac])                       # (6, 8)
        Jw = [Jw_ for _, Jw_ in jac]
        it = self.iface
        # linearisation about the last solution with the pads moving on at their present speed (the object's step
        # start moves with them), W(c1) = W^n + S (c1 - c^n - H J zd^n): the force changes with the relative
        # acceleration, not with a steady common motion of the pads and the object
        W_lin, S = it["W"].reshape(-1), it["S"]
        c_lin = c0.reshape(-1) + H * (J @ R.zd)
        Sa0 = np.zeros_like(S)
        Mom = it["M"]
        sup0 = self.support_world
        sup1 = sup0 if support_new is None else support_new
        fc = getattr(self, "_fcache", None)
        if fc is not None and fc[1] is sup0 and np.array_equal(fc[0], R.z):   # the faces of the last accepted step's end
            faces0 = fc[2]
        else:
            faces0 = self._faces_world(R.z, sup0)
        if hasattr(obj, "dt"):
            obj.dt = H
        self._w[0] += time.perf_counter() - w0
        n_it, e_max, new = 0, np.inf, None
        scale = max(self.settings.force_target, self.weight)
        for n_it in range(1, self.couple_max_iter + 1):
            t1 = time.perf_counter()
            Sa = S if self.use_tangent else Sa0
            W0 = W_lin + Sa @ (c0.reshape(-1) - c_lin)                # linearised pad force at the step start
            Q_c = -(J.T @ W0) - sum(Jw[k].T @ Mom[k] for k in range(2))
            K_c = J.T @ Sa @ J if self.use_tangent else None
            z1, zd1 = R.advance(tau, M, h, Q_c, K_c, dt=H)
            faces1 = self._faces_world(z1, sup1)
            self._w[0] += time.perf_counter() - t1
            t1 = time.perf_counter()
            if n_it > 1:
                FC.restore(obj, pre)
            try:
                st = obj.step(faces1[:-1], support_new)
            except PhysicsStepError as e:
                self._w[1] += time.perf_counter() - t1
                FC.restore(obj, pre)
                return False, None, {"iters": n_it, "e_max": np.inf, "P_arm": 0.0, "P_obj": 0.0, "error": str(e)}
            if hasattr(obj, "substep_plan") and getattr(obj, "_adaptive", None) is None:
                obj.substep_plan = obj.last_plan   # the following iterations of this interval take this plan
            self._w[1] += time.perf_counter() - t1
            t1 = time.perf_counter()
            # the condensed tangent is recomputed every ``tangent_every`` steps, in every interface iteration after the
            # first, at a change of the contact faces in touch and after a step cut; in between the last one is reused
            # (a chord method: the interface iteration still enforces couple_tol, only the linearisation is older)
            fresh = (n_it > 1 or self.tangent_every <= 1 or self._since_tangent + 1 >= self.tangent_every
                     or H != self.arm_dt or not it.get("tangent_ok", False))
            new = FC.pad_interface(obj, faces0, faces1, pre, H, tangent=fresh)
            if not fresh:
                if new["n_active"] != it.get("n_active"):
                    new = FC.pad_interface(obj, faces0, faces1, pre, H, tangent=True)
                    fresh = True
                else:
                    new["S"] = it["S"]
            new["tangent_ok"] = H == self.arm_dt
            self._since_tangent = 0 if fresh else self._since_tangent + 1
            self._w[2] += time.perf_counter() - t1
            c1 = new["c"].reshape(-1)
            W_used = W0 + Sa @ (J @ (z1 - R.z))                       # the force the arm step applied (linearised)
            e = new["W"].reshape(-1) - W0 - Sa @ (c1 - c0.reshape(-1))
            e_max = float(np.abs(e).max())
            if not self.use_tangent or e_max <= self.couple_tol * scale:
                break
            W_lin, c_lin, S = new["W"].reshape(-1), c1, new["S"]
        converged = (not self.use_tangent) or e_max <= self.couple_tol * scale
        if not converged:   # rolled back: cut by _interval, or rejected at the smallest cut
            FC.restore(obj, pre)
            return False, st, {"iters": n_it, "e_max": e_max, "P_arm": 0.0, "P_obj": 0.0}
        dz = z1 - R.z
        P_arm = float(W_used @ (J @ dz)) + float(sum(Mom[k] @ (Jw[k] @ dz) for k in range(2)))
        dth = [Jw[k] @ dz for k in range(2)]
        P_obj = float(new["W"].reshape(-1) @ (c1 - c0.reshape(-1))) + float(sum(new["M"][k] @ dth[k] for k in range(2)))
        R.z, R.zd = np.asarray(z1, float).copy(), np.asarray(zd1, float).copy()
        self._fcache = (R.z.copy(), sup1, faces1)
        if R.world is not None and R.pending is not None:   # Phase 3: the accepted rigid-contact step
            R.world.commit(R.pending)
            R.last, R.pending = R.pending, None
        self.iface = new
        self.support_world = sup1
        return converged, st, {"iters": n_it, "e_max": e_max, "P_arm": P_arm, "P_obj": P_obj}

    def _native_ok(self) -> bool:
        """The native coupling applies: asked for, a native reduced step with the deferred commit, no rigid contact."""
        if not self.native_coupling or self.rigid_contact or not self.use_tangent:
            return False
        acc = getattr(self.physics, "_native", None)
        return acc is not None and hasattr(acc, "step_pending") and getattr(self.physics, "_adaptive", None) is None

    def _try_native(self, tau, terms, support_new, H: float, pre: dict):
        """:meth:`_try` with the object side native: every interface iteration is one deferred object step whose
        final evaluation gives the pads' wrench over the step and, when asked, the condensed interface tangent (the same
        quantities as :func:`~src.grasp.fem_coupling.pad_interface`: the contact force of the step residual at the end
        state with the step-start history, ``S`` from the Newton matrix at the end state); the step is committed only
        when the iteration is accepted, so no rollback of the object is needed. A step of several substeps (impacts)
        is committed and evaluated by the Python ``pad_interface`` from the start history (rolled back in place if it
        iterates). Same interface iteration, tolerance and tangent refresh rule as :meth:`_try`; the contact faces in
        touch that trigger a refresh are those of the end state."""
        R, obj = self.robot, self.physics
        acc = obj._native
        M, h = terms
        w0 = time.perf_counter()
        zc = getattr(self, "_zcache", None)
        if zc is not None and np.array_equal(zc[0], R.z):
            c0, jac = zc[1], zc[2]
        else:
            poses = R.poses()
            c0 = R.pad_centers(poses=poses)
            jac = R.jacobians(list(zip(FINGERS, c0)), poses=poses)
        J = np.vstack([Jv for Jv, _ in jac])
        Jw = [Jw_ for _, Jw_ in jac]
        it = self.iface
        W_lin, S = it["W"].reshape(-1), it["S"]
        c_lin = c0.reshape(-1) + H * (J @ R.zd)
        Mom = it["M"]
        sup0 = self.support_world
        sup1 = sup0 if support_new is None else support_new
        fc = getattr(self, "_fcache", None)
        if fc is not None and fc[1] is sup0 and np.array_equal(fc[0], R.z):
            faces0 = fc[2]
        else:
            faces0 = self._faces_world_dyn(R.z, sup0)
        if hasattr(obj, "dt"):
            obj.dt = H
        self._w[0] += time.perf_counter() - w0
        n_it, e_max, new = 0, np.inf, None
        scale = max(self.settings.force_target, self.weight)
        committed, hist0 = False, None
        c0f = c0.reshape(-1)
        for n_it in range(1, self.couple_max_iter + 1):
            t1 = time.perf_counter()
            W0 = W_lin + S @ (c0f - c_lin)
            Q_c = -(J.T @ W0) - (Jw[0].T @ Mom[0] + Jw[1].T @ Mom[1])
            K_c = J.T @ S @ J
            z1, zd1 = R.advance(tau, M, h, Q_c, K_c, dt=H)
            faces1 = self._faces_world_dyn(z1, sup1)
            self._w[0] += time.perf_counter() - t1
            t1 = time.perf_counter()
            if committed:   # (a multi-substep step of the last iteration was committed)
                FC.restore_light(obj, pre, hist0)
                committed = False
            fresh = (n_it > 1 or self.tangent_every <= 1 or self._since_tangent + 1 >= self.tangent_every
                     or H != self.arm_dt or not it.get("tangent_ok", False))
            out = acc.step_pending(faces1[:-1], support_new, n_pads=2, tangent=fresh)
            obj.substep_plan = obj.last_plan   # the following iterations of this interval take this plan
            if out["status"] != 0:
                acc.discard()
                self._w[1] += time.perf_counter() - t1
                return False, None, {"iters": n_it, "e_max": np.inf, "P_arm": 0.0, "P_obj": 0.0, "error": out["message"]}
            self._w[1] += time.perf_counter() - t1
            t1 = time.perf_counter()
            if out["single"]:
                na = [1] * 2 + [int(x > 0) for x in out["n_active_faces"][2:]]
                new = {"W": out["W"], "M": out["M"], "c": np.array([faces1[0].center, faces1[1].center], float),
                       "n_active": na}
                if fresh:
                    new["S"] = out["S"]
                elif na != it.get("n_active"):   # the faces in touch changed: the tangent of this step
                    new["S"] = acc.interface_tangent(2)
                    fresh = True
                else:
                    new["S"] = it["S"]
            else:   # several substeps: commit, then the Python interface from the start history
                hist0 = acc.start_history()
                st = acc.accept()
                committed = True
                new = FC.pad_interface(obj, faces0, faces1, {"contact": hist0}, H, tangent=fresh)
                if not fresh:
                    if new["n_active"] != it.get("n_active"):
                        new = FC.pad_interface(obj, faces0, faces1, {"contact": hist0}, H, tangent=True)
                        fresh = True
                    else:
                        new["S"] = it["S"]
            new["tangent_ok"] = H == self.arm_dt
            self._since_tangent = 0 if fresh else self._since_tangent + 1
            self._w[2] += time.perf_counter() - t1
            c1 = new["c"].reshape(-1)
            W_used = W0 + S @ (J @ (z1 - R.z))
            e = new["W"].reshape(-1) - W0 - S @ (c1 - c0f)
            e_max = float(np.abs(e).max())
            if e_max <= self.couple_tol * scale:
                break
            if not committed and n_it < self.couple_max_iter:
                acc.discard()
            W_lin, c_lin, S = new["W"].reshape(-1), c1, new["S"]
        converged = e_max <= self.couple_tol * scale
        if not converged:   # rolled back: cut by _interval, or rejected at the smallest cut
            if committed:
                FC.restore_light(obj, pre, hist0)
            else:
                acc.discard()
            return False, None, {"iters": n_it, "e_max": e_max, "P_arm": 0.0, "P_obj": 0.0}
        t1 = time.perf_counter()
        if not committed:
            st = acc.accept()
        post = getattr(obj, "after_step", None)   # record the accepted object step, e.g. floor force
        if post is not None:
            st = post(st)
        self._w[1] += time.perf_counter() - t1
        dz = z1 - R.z
        P_arm = float(W_used @ (J @ dz)) + float(sum(Mom[k] @ (Jw[k] @ dz) for k in range(2)))
        dth = [Jw[k] @ dz for k in range(2)]
        P_obj = float(new["W"].reshape(-1) @ (c1 - c0f)) + float(sum(new["M"][k] @ dth[k] for k in range(2)))
        R.z, R.zd = np.asarray(z1, float).copy(), np.asarray(zd1, float).copy()
        self._fcache = (R.z.copy(), sup1, faces1)
        self.iface = new
        self.support_world = sup1
        return converged, st, {"iters": n_it, "e_max": e_max, "P_arm": P_arm, "P_obj": P_obj}

    def _start_coupling(self) -> None:
        self.coupled = True
        self._since_tangent = 0
        if hasattr(self.physics, "dt"):
            self.physics.dt = self.arm_dt
        c = self.robot.pad_centers()
        self.iface = {"W": np.zeros((2, 3)), "M": np.zeros((2, 3)), "c": c, "S": np.zeros((6, 6))}

    def step(self, dt: float | None = None) -> None:
        if self.done:
            return
        s = self.settings
        t_prev = self.t
        self.t += self.dt
        try:
            phase0 = self.phase
            support = self._plan()
            if not self.coupled and (self.phase in COUPLED_PHASES or phase0 in COUPLED_PHASES):
                self._start_coupling()
            q_a, q_b = self.q_ref_prev.copy(), self.q_ref.copy()
            # 1 kHz joint reference (2026-11-15 l): cubic Hermite between the control-step knots; the velocity at q_a is the
            # last segment's end velocity (continuous), at q_b the second-order estimate s_k + (s_k - s_(k-1)) / 2 from
            # the secants s of this and the last segment (exact for a constant acceleration: the cubic then reproduces the
            # parabola, no sawtooth in the acceleration); position, velocity and acceleration to the controller (before:
            # linear in position with the secant velocity, a velocity step at every 10 ms knot). Causal, no delay.
            h_c = self.dt
            v_a = getattr(self, "_v_knot", np.zeros(7))
            s_k = (q_b - q_a) / h_c
            s_prev = getattr(self, "_s_prev", np.zeros(7))
            v_b = s_k + 0.5 * (s_k - s_prev)
            self._v_knot, self._s_prev = v_b, s_k
            recs, taus = [], []
            w_arm = w_obj = w_if = 0.0
            st = self.state
            for k in range(self.n_sub):
                x = (k + 1) / self.n_sub  # reference at the end of the substep (the controller acts on the next state)
                tk = t_prev + k * self.arm_dt
                y = k / self.n_sub
                y2, y3 = y * y, y * y * y
                ref = ((2 * y3 - 3 * y2 + 1) * q_a + (y3 - 2 * y2 + y) * h_c * v_a + (3 * y2 - 2 * y3) * q_b + (y3 - y2) * h_c * v_b,
                       ((6 * y2 - 6 * y) * (q_a - q_b) / h_c + (3 * y2 - 4 * y + 1) * v_a + (3 * y2 - 2 * y) * v_b),
                       ((12 * y - 6) * (q_a - q_b) / h_c ** 2 + ((6 * y - 4) * v_a + (6 * y - 2) * v_b) / h_c),
                       self.s_ref, 0.0)
                if self.coupled:
                    # the object's reported state (contact forces re-evaluated without damping, the largest deformation:
                    # a full-mesh product; read by the phase logic, the log and the drawing once per control step) is
                    # computed only in the last arm step of the control step (the coupling uses its own pad wrenches)
                    if hasattr(self.physics, "dt") and self.light_inner:
                        self.physics.light_finish = k < self.n_sub - 1
                    self._t_iv = tk
                    st, tau, rec = self._coupled(ref, support if k == 0 else None)
                    recs.append(rec)
                    if self.rigid_contact:
                        self._rc_record()
                    w_arm, w_obj, w_if = w_arm + rec["wall"][0], w_obj + rec["wall"][1], w_if + rec["wall"][2]
                else:
                    t1 = time.perf_counter()
                    tau = self._arm_alone(ref)
                    w_arm += time.perf_counter() - t1
                    if self.rigid_contact:
                        self._rc_record()
                taus.append(tau)
                self._sat_guard(tk)
            if not self.coupled:
                t1 = time.perf_counter()
                st = self.physics.step(self.contact_faces(), support)
                w_obj += time.perf_counter() - t1
                self._keep_substep_log(t_prev, self.dt)
                if st.forces["left"].normal > 0 or st.forces["right"].normal > 0:
                    self._start_coupling()   # unexpected touch out of the squeeze: couple from here on
            self.q_ref_prev = q_b
            self.last_wall = w_arm + w_obj + w_if
        except PhysicsStepError as e:
            self.failed = f"{self.phase} at t = {self.t:.2f} s: {e}"
            self.message = self.failed
            self._record({"solved": False, "wall_s": 0.0, "iterations": 0, "cuts": 0})
            return
        self.state = st
        if self.phase == "squeeze" and self.touch_t is None and (st.forces["left"].normal > 0 or st.forces["right"].normal > 0):
            self.touch_t = self.t
            self.touch_gap = self.gap
        info = dict(st.info)
        info["wall_s"] = self.last_wall
        info["solved"] = True
        self._record(info)
        self._log_dyn(taus, self.last_wall, recs, (w_arm, w_obj, w_if))

    def _sat_guard(self, t) -> None:
        c = self.robot.ctrl
        self._sat = getattr(self, "_sat", np.zeros(7, int)) + c.saturated
        self._guard = getattr(self, "_guard", np.zeros(7, int)) + c.vel_guard

    def _log_dyn(self, taus, wall, recs, walls) -> None:
        L = self.dlog
        R = self.robot
        L["t"].append(self.t)
        L["z"].append(R.z.copy())
        L["zd"].append(R.zd.copy())
        L["tau"].append(R.tau.copy())
        L["q_ref"].append(self.q_ref.copy())
        e = pose_error(self.arm.fk(R.q), self.arm.fk(self.q_ref))
        L["ee_err"].append(float(np.linalg.norm(e[:3])))
        L["F_cmd"].append(self.F_cmd)
        L["tau_max"].append(np.abs(np.asarray(taus)).max(axis=0) if len(taus) else np.abs(R.tau))
        L["sat"].append(getattr(self, "_sat", np.zeros(7, int)).copy())
        L["guard"].append(getattr(self, "_guard", np.zeros(7, int)).copy())
        L["iters"].append([r["iters"] for r in recs])
        L["e_max"].append(max([r["e_max"] for r in recs], default=0.0))
        L["P_arm"].append([r["P_arm"] for r in recs])
        L["P_obj"].append([r["P_obj"] for r in recs])
        L["W_arm"].append(float(sum(r["P_arm"] for r in recs)))
        L["W_obj"].append(float(sum(r["P_obj"] for r in recs)))
        L["W"].append(recs[-1]["W"] if recs else np.zeros((2, 3)))
        L["M"].append(recs[-1]["M"] if recs else np.zeros((2, 3)))
        L["S_norm"].append(recs[-1]["S_norm"] if recs else 0.0)
        L["K_s"].append(max([r["K_s"] for r in recs], default=0.0))
        L["cuts"].append([r.get("cuts", 0) for r in recs])
        L.setdefault("plan_splits", []).append(sum(r.get("plan_splits", 0) for r in recs))
        L["unconverged"].append(sum(r.get("unconverged", 0) for r in recs))
        L["substeps"].append(max([r["substeps"] for r in recs], default=1))
        L["wall_arm"].append(walls[0])
        L["wall_obj"].append(walls[1])
        L["wall_iface"].append(walls[2])

    def dyn_arrays(self) -> dict:
        L = self.dlog
        out = {k: np.asarray(L[k]) for k in ("t", "z", "zd", "tau", "q_ref", "ee_err", "F_cmd", "e_max", "W_arm",
                                             "W_obj", "W", "M", "S_norm", "K_s", "unconverged", "tau_max", "sat", "guard", "substeps",
                                             "wall_arm", "wall_obj", "wall_iface")}
        out["P_arm"] = np.concatenate([np.asarray(p, float) for p in L["P_arm"]]) if L["P_arm"] else np.zeros(0)
        out["P_obj"] = np.concatenate([np.asarray(p, float) for p in L["P_obj"]]) if L["P_obj"] else np.zeros(0)
        out["iters"] = np.concatenate([np.asarray(p, int) for p in L["iters"]]) if L["iters"] else np.zeros(0, int)
        out["cuts"] = np.concatenate([np.asarray(p, int) for p in L["cuts"]]) if L["cuts"] else np.zeros(0, int)
        out["plan_splits"] = np.asarray(L.get("plan_splits", []), int)
        return out


def dynamic_summary(sim: DynamicArmGraspSim, D: dict | None = None) -> dict:
    """Result fields of a dynamic-arm run: tracking, torques against the limits, gripper, coupling interface (work
    of the contact forces on the arm and on the object per coupled step), wall time split."""
    from ..robot.control import PANDA_QD_MAX, PANDA_TAU_MAX
    from ..robot.franka_limits import robot_limits_summary

    D = sim.dyn_arrays() if D is None else D
    ph = np.asarray(sim.log["phase"])
    e = D["ee_err"]
    by_phase = {p: {"ee_err_max_mm": 1e3 * float(e[ph == p].max()), "ee_err_rms_mm": 1e3 * float(np.sqrt(np.mean(e[ph == p] ** 2)))}
                for p in dict.fromkeys(ph)}
    tau_peak = D["tau_max"][:, :7].max(axis=0)
    dP = D["P_arm"] - D["P_obj"]
    Pabs = np.abs(D["P_obj"])
    loaded = Pabs > 1e-3 * max(Pabs.max(initial=0.0), 1e-300)
    wall = float(D["wall_arm"].sum() + D["wall_obj"].sum() + D["wall_iface"].sum())
    jerr = np.abs(D["q_ref"] - D["z"][:, :7]).max(axis=0)
    rc = None
    if getattr(sim, "rigid_contact", False) and hasattr(sim, "rc_log"):
        L = {k: np.asarray(v) for k, v in sim.rc_log.items()}
        rc = {"steps": int(len(L["t"])), "steps_with_impulse": int((L["n_active"] > 0).sum()),
              "impulse_N_s_max": float(L["impulse_N_s"].max(initial=0.0)),
              "limit_torque_max_abs": np.abs(L["limit_torque"]).max(axis=0).tolist() if len(L["t"]) else [],
              "pgs_sweeps_max": int(L["pgs"].max(initial=0)), "newton_steps": int((L["newton"] > 0).sum()),
              "velocity_residual_max": float(L["residual"].max(initial=0.0)),
              "penetration_max_m": float(L["pen"].max(initial=0.0))}
    out = {
        "arm_dt": sim.arm_dt, "controller": sim.controller, "couple_tol_rel": sim.couple_tol,
        "ee_err_max_mm": 1e3 * float(e.max()), "ee_err_rms_mm": 1e3 * float(np.sqrt(np.mean(e ** 2))),
        "ee_err_by_phase": by_phase, "joint_err_max_rad": jerr.tolist(),
        "tau_peak_Nm": tau_peak.tolist(), "tau_peak_over_limit": (tau_peak / PANDA_TAU_MAX).tolist(),
        "steps_saturated": D["sat"][-1].tolist(), "steps_velocity_guard": D["guard"][-1].tolist(),
        "qd_peak_over_limit": (np.abs(D["zd"][:, :7]).max(axis=0) / PANDA_QD_MAX).tolist(),
        "finger_force_cmd_peak_N": float(D["F_cmd"].max()), "touch_t": sim.touch_t, "press_t": sim.press_t,
        "coupled_steps": int(D["P_arm"].size), "interface_iterations_mean": float(D["iters"].mean()) if D["iters"].size else 0.0,
        "interface_iterations_max": int(D["iters"].max(initial=0)),
        "steps_with_iterations": int((D["iters"] > 1).sum()),
        "interface_force_mismatch_max_N": float(D["e_max"].max()),
        "work_arm_on_object_J": float(D["P_arm"].sum()), "work_received_by_object_J": float(D["P_obj"].sum()),
        "work_mismatch_per_step_max_J": float(np.abs(dP).max(initial=0.0)),
        "work_mismatch_per_step_max_rel": float((np.abs(dP[loaded]) / Pabs[loaded]).max(initial=0.0)),
        "work_mismatch_total_rel": float(np.abs(dP).sum() / max(Pabs.sum(), 1e-300)),
        "object_substeps_max": int(D["substeps"].max(initial=1)),
        "wall_arm_s": float(D["wall_arm"].sum()), "wall_object_s": float(D["wall_obj"].sum()),
        "wall_interface_s": float(D["wall_iface"].sum()), "wall_physics_s": wall,
        "physics_rtf": float(sim.t / wall) if wall > 0 else 0.0,
        "franka_limits": robot_limits_summary(sim.robot),
    }
    if rc is not None:
        out["rigid_contact"] = rc
    return out
