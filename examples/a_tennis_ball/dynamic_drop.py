"""Tennis-ball drop with the dynamic Panda: the ball is really held by the pads and released by the opening hand.

The kinematic version (``tennis_ball.py``, ``--arm kinematic``) starts the ball free and at rest with its lowest point 1.80 m
above the floor; the Panda is only drawn. Here (``--arm dynamic``) the arm and the hand are physics:

* the Panda on its stand (base at the world origin, floor 1.40 m below it, ``ball_scene.FLOOR_Z``) is our Featherstone model,
  torque-controlled at 1 kHz (computed torque with gravity, ``src/robot/control.py``), the hand points down as in the drawn
  scene, the jaw axis along the world y axis;
* the ball (``BallDynamic``, ROM or full model, unchanged) is two-way coupled to the pads as in the FEM grasps
  (``src/grasp/dynamic_grasp.py`` ``DynamicArmGraspSim``: linearly implicit staggered coupling at the 1 ms arm step,
  interface Newton iteration with the object's condensed tangent; the class is used as it is, this module only sets the
  scene and adds the phases of the drop);
* set-up of the hold (no physics is skipped): the ball rests on a small pedestal (16 x 16 mm, top 1.80 m above the floor)
  between the open fingers; the Franka Hand closes (grasp mode: speed loop, contact sensed by the stall of the fingers,
  then the force command ``F_grip`` per finger, ramped from 10 % in 0.3 s), the grip settles, the pedestal is lowered in
  growing increments until the pads carry the whole weight (``ObjectGraspSim`` load transfer) and is then taken away;
  the arm holds the ball for ``hold_s`` by pad friction alone;
* release: the hand switches to its position mode and the finger reference opens at 50 mm/s per finger (Franka Hand
  travel speed, ``src/robot/control.py`` ``HAND_SPEED``), ramped at the 1 kHz torque period; the ball slides out of the
  relaxing grip and falls;
* when the hand is fully open and no pad force has acted for a whole control step, the ball can no longer meet the pads
  (it is below them and the open gap is 10 mm wider than the ball): the coupling ends and the drop runs exactly as the
  kinematic version (``linear_drop.LinearDrop`` logic, the ball's own control step and floor contact),
  with the pads still present as contact faces (any touch would show as a pad
  force, checked) and the arm holding its pose.

Grip force (per finger): the smallest that holds the ball with a safety factor ``SAFETY`` on pad friction,
``F = SAFETY m g / (2 mu)`` with the pad friction coefficient ``mu`` = 0.5 of the package's Panda pads (``PandaPads.mu``, the
value of every FEM grasp; no measured felt-on-fingertip value is available): 2 x 0.0577 x 9.80665 / (2 x 0.5) = 1.13 N,
far below the hand's 70 N; it holds the ball down to mu = 0.25. Note: the Franka Hand manual 1.2 gives an adjustable
continuous grasping force of 30-70 N, so a real hand would grip with at least 30 N (``--grip-force 30`` runs that case).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ball_linear import MASS, R_OUT, com_world_velocity, floor_face
from ball_scene import BALL_X, FLOOR_Z
from linear_drop import LinearDrop

from src.grasp.arm import make_T
from src.grasp.dynamic_grasp import DynamicArmGraspSim, dynamic_summary
from src.grasp.object_grasp import G as G_STD, GraspSettings
from src.grasp.panda_pads import PandaPads, plane_face
from src.robot.control import HAND_FORCE_CONT, HAND_SPEED
from src.robot.panda import R_HAND_EE, PandaArm

SAFETY = 2.0                 # safety factor on the friction hold: a chosen margin (2 on a friction grip is common gripper-sizing practice; no specific document checked)
MU_PADS = 0.5                # pad friction coefficient of the package's Panda pads (PandaPads.mu)
DROP_H = 1.80                # [m] lowest point of the ball above the floor at the release (as the kinematic run)
JAW_CLEARANCE = 0.010        # [m] open pad gap beyond the ball (77 mm of the hand's 79.8 mm)
HOLD_S = 0.5                 # [s] the arm holds the ball by friction alone (pedestal removed) before the release
R_HAND_DOWN = np.diag([-1.0, 1.0, -1.0])   # hand z down, jaw axis world y (as linear_scene.LinearScene)
IK_SEED = np.array([0.0, -0.5, 0.0, -2.2, 0.0, 1.7, 0.785])


def grip_force_hold(mu: float = MU_PADS, safety: float = SAFETY) -> float:
    """Smallest grip force per finger that holds the ball by friction with the safety factor: ``safety m g / (2 mu)``."""
    return float(safety * MASS * G_STD / (2.0 * mu))


def tennis_settings(force: float, mu: float = MU_PADS, hold_s: float = HOLD_S) -> GraspSettings:
    if force > HAND_FORCE_CONT:
        raise ValueError(f"grip force {force} N above the Franka Hand's continuous {HAND_FORCE_CONT} N")
    return GraspSettings(force_target=float(force), mu=float(mu), mu_support=0.5, dt=0.01, idle_s=0.1, approach_s=0.01,
                         object_xy=(BALL_X, 0.0), table_z=FLOOR_Z + DROP_H, floor_z=FLOOR_Z, support_size=(0.016, 0.016),
                         jaw_clearance=JAW_CLEARANCE, lift_height=0.0, hold_s=float(hold_s), release_s=10.0,
                         pregrasp_offset=(0.0, 0.0, 0.0))


def deformation_max(obj) -> float:
    """Largest nodal displacement with the rigid motion removed [m] (the measure of the package's ``deformation``)."""
    if obj.reduced:
        u = obj.Phi @ obj.z[6:]
    else:
        R6 = obj.R6.toarray() if hasattr(obj.R6, "toarray") else np.asarray(obj.R6)
        u = obj.z - R6 @ (obj._P6 @ obj.z)
    return float(np.sqrt((np.asarray(u).reshape(-1, 3) ** 2).sum(axis=1)).max())


def rotation_angle(Q: np.ndarray) -> float:
    return float(np.arccos(np.clip(0.5 * (np.trace(Q) - 1.0), -1.0, 1.0)))


def ball_kinematics(obj) -> dict:
    """World centre of mass, its velocity, the angular velocity of the rigid part, the frame rotation angle (tilt from the
    start, the ball starts with the frame = world), the lowest point and the width along the jaw axis (y)."""
    x = obj.world_positions()
    m = obj.m3[::3]
    com = (m[:, None] * x).sum(0) / m.sum()
    Q = obj.frame_Q
    if obj.reduced:
        v, w = Q @ obj.vr[:3], Q @ obj.vr[3:6]
    else:
        r = obj._P6 @ obj.v
        v, w = com_world_velocity(obj), Q @ r[3:]
    return {"com": com, "v": np.asarray(v, float), "omega": np.asarray(w, float), "tilt_rad": rotation_angle(Q),
            "z_low": float(x[:, 2].min()), "width_y": float(np.ptp(x[:, 1]))}


class HandDrop(LinearDrop):
    """:class:`linear_drop.LinearDrop` after the hand let go: same step, impact and series logic, but the ball comes
    from the hand (no ``start_drop``) and keeps its contact faces (pads, floor, the removed pedestal); time from the start
    of the opening."""

    def __init__(self, obj, faces_fn, t0: float) -> None:
        self.obj, self.dt, self.record, self.frame_dt, self.t_hold = obj, obj.dt, False, 1.0 / 120.0, 0.0
        self.record_times, self._ri, self.dense_window = None, 0, None
        self.faces_fn = faces_fn
        self.height = None
        self.t = float(t0)
        self.frames = []
        self.t_series, self.F_series, self.zc_series, self.vc_series = [], [], [], []
        self.impacts = []
        self._in_contact, self._cur = False, None
        self.wall_step = 0.0
        self.steps = 0
        self.max_rot = 0.0
        self._next_frame = 0.0
        self.t_end_video = 0.0
        from linear_drop import com_velocity_z

        self._v_prev = com_velocity_z(obj)
        self.pad_force_max = 0.0

    def step(self) -> None:
        o = self.obj
        faces = self.faces_fn()
        t0 = time.perf_counter()
        st = o.step(faces, None)
        self.wall_step += time.perf_counter() - t0
        self.pad_force_max = max(self.pad_force_max, float(st.forces["left"].normal), float(st.forces["right"].normal))
        # the rest as LinearDrop.step (the floor force from the state of this step)
        self._after(st)

    def _after(self, st) -> None:
        from linear_drop import com_velocity_z

        o = self.obj
        self.steps += 1
        self.t += self.dt
        F = float(st.forces["floor"].normal)
        vz = com_velocity_z(o)
        self.t_series.append(self.t)
        self.F_series.append(F)
        self.zc_series.append(float(o.frame_p[2]) - FLOOR_Z)     # height above the floor (the kinematic world has it at 0)
        self.vc_series.append(vz)
        if F > 0.05 and not self._in_contact:
            self._in_contact = True
            self._cur = {"t_touch": self.t - 0.5 * self.dt, "v_in": -self._v_prev, "peak": 0.0, "steps": 0}
        if self._in_contact:
            self._cur["peak"] = max(self._cur["peak"], F)
            self._cur["steps"] += 1
            if F < 0.02 and self._cur["peak"] > 5.0:
                self._cur.update(t_leave=self.t - 0.5 * self.dt, v_out=vz)
                self._cur["e"] = vz / self._cur["v_in"]
                self._cur["rot_deg"] = self.max_rot
                self.impacts.append(self._cur)
                self._in_contact = False
        self.max_rot = max(self.max_rot, float(np.degrees(rotation_angle(o.frame_Q))))
        self._v_prev = vz


@dataclass
class TennisHoldSim(DynamicArmGraspSim):
    """The scene and the phases of the module docstring on :class:`DynamicArmGraspSim` (whose coupling is used unchanged)."""

    ball_dt: float = 1e-3            # [s] the ball's own control step after the coupling ended (the drop as in LinearDrop)
    n_impacts: int = 5
    t_fall_max: float = 5.0          # [s] after the opening started
    open_speed: float = HAND_SPEED   # [m/s] per finger
    rel_log: dict = field(default_factory=dict)
    record_states: bool = False      # video pipeline step 1 (dynamic_video.py): the state of every control step in self.frames

    # ------------------------------------------------------------ scene
    def __post_init__(self) -> None:
        """As ``ObjectGraspSim.__post_init__`` with the tennis scene: the ball is placed with its mesh frame = the world
        frame (``R_grasp`` = ``ball_to_mesh_axes``: the POD basis is trained with the mesh's -z pole down), the hand points
        down (its EE pose from ``R_HAND_DOWN``), the floor is the ball's floor face (``floor``, restitution term off,
        the support penalty), the arm starts at the grasp pose with the jaws open."""
        s = self.settings
        self.arm = PandaArm()
        self.pads = PandaPads(kin=self.arm.kin, mu=s.mu)
        self.R_grasp = self.physics.ball_to_mesh_axes()
        self.support0 = plane_face([s.object_xy[0], s.object_xy[1], s.table_z], [0.0, 0.0, 1.0], mu=s.mu_support,
                                   name="support", half=(0.5 * s.support_size[0], 0.5 * s.support_size[1]),
                                   band=1e-3, e1=[1.0, 0.0, 0.0])
        fl = floor_face(mu=0.5)
        self.floor = fl.moved(np.array([s.object_xy[0], s.object_xy[1], s.floor_z]), fl.R)
        self.floor.support = True
        self.width = float(self.physics.width)
        self.height = float(self.physics.height)
        self.weight = float(self.physics.mass) * G_STD
        c = np.array([s.object_xy[0], s.object_xy[1], s.table_z + 0.5 * self.height])
        mid = self.pads.center_in_ee(self.arm.T_hand_ee)
        R_ee = R_HAND_DOWN @ R_HAND_EE
        self.T_grasp = make_T(R_ee, c - R_ee @ mid)
        self.T_pre = self.T_grasp.copy()
        self.T_lift = self.T_grasp.copy()
        q, _ = self.arm.solve(self.T_grasp, IK_SEED)
        self.q_home = self._ik_converge(q, self.T_grasp, tol=1e-9, n=200, rot_tol=1e-9, null_space=False)
        self.gap_open = self.width + s.jaw_clearance
        self.gap_min = (1.0 - s.max_squeeze) * self.width
        self.support_away = self.support0.moved(self.support0.center - np.array([0.0, 0.0, 10.0]), self.support0.R)
        self.reset()

    def reset(self) -> None:
        self._open0 = None
        super().reset()
        if self.pads.gap(self.s_ref) > self.pads.gap(0.04) + 1e-12:
            raise ValueError("the open pad gap is wider than the Franka Hand opens")
        self.t_open0 = None
        self.t_support_away = None
        self.t_clear = None
        self.drop = None
        self.rel_log = {k: [] for k in ("t", "phase", "W", "gap", "s", "sd", "com", "v", "omega", "tilt", "z_low", "width_y", "d_max", "pad_mid")}
        self._rel_state = []

    # ------------------------------------------------------------ hand: 1 kHz opening ramp
    @property
    def s_ref(self) -> float:
        if self._open0 is None:
            return self._s_ref
        t0, s0 = self._open0
        t_arm = len(self.robot.cmd_log) * self.arm_dt          # time of the arm step whose reference is being formed
        return float(min(self.pads.joint_for_gap(self.gap_open), s0 + self.open_speed * max(t_arm - t0, 0.0)))

    @s_ref.setter
    def s_ref(self, v) -> None:
        self._s_ref = float(v)

    def _open_gripper(self, speed: float) -> None:
        """Position mode; the finger reference opens at ``open_speed`` per finger from the finger position at the switch,
        evaluated at every 1 kHz arm step (not in 10 ms stairs)."""
        c = self.robot.ctrl
        if c.grip_mode != "position" or self._open0 is None:
            c.grip_mode = "position"
            self._open0 = (self.t - self.dt, self.robot.s)
            if self.t_open0 is None:
                self.t_open0 = self.t - self.dt
        c.F_grip = HAND_FORCE_CONT

    # ------------------------------------------------------------ phases
    def _plan(self):
        phase0 = self.phase
        support = super()._plan()
        if phase0 == "lift" and self.phase == "hold":       # the pads carry the ball: the pedestal is taken away
            support = self.support = self.support_away
            self.t_support_away = self.t
        if phase0 == "hold" and self.phase == "release":    # it stays away (the parent puts it back for a landing on it)
            support = self.support = self.support_away
        return support

    def _coupled(self, ref, support_new):
        st, tau, rec = super()._coupled(ref, support_new)
        if self.phase in ("hold", "release"):
            L = self.rel_log
            L["t"].append(float(self._t_iv))
            L["phase"].append(self.phase)
            L["W"].append(np.asarray(rec["W"], float).copy())
            L["gap"].append(self.gap)
            L["s"].append(self.robot.s)
            L["sd"].append(float(self.robot.zd[7]))
            L["pad_mid"].append(self.robot.pad_centers().mean(axis=0))
            o = self.physics
            if o.reduced:   # the ball's state only; the full-mesh quantities are formed after the run (rel_arrays)
                self._rel_state.append((o.z.copy(), o.vr.copy(), o.frame_Q.copy(), np.array(o.frame_p, float)))
            else:
                k = ball_kinematics(o)
                for key in ("com", "v", "omega"):
                    L[key].append(k[key])
                L["tilt"].append(k["tilt_rad"])
                L["z_low"].append(k["z_low"])
                L["width_y"].append(k["width_y"])
                L["d_max"].append(deformation_max(o))
        return st, tau, rec

    def rel_arrays(self) -> dict:
        """The release log as arrays. Reduced ball: the kinematics (centre of mass, velocity, spin, tilt, lowest point, width
        along the jaw axis, largest deformation) of every logged arm step formed here from the logged states, with the
        formulas of :func:`ball_kinematics` and :func:`deformation_max` (the full-mesh products of all steps in blocks,
        equal to the per-step products to round-off), instead of two full-mesh products inside every arm step."""
        L = {k: list(v) for k, v in self.rel_log.items()}
        o = self.physics
        if o.reduced and self._rel_state:
            m = o.m3[::3]
            X, Xc = o.X, o.Xc
            for k in ("com", "v", "omega", "tilt", "z_low", "width_y", "d_max"):
                L[k] = []
            for i0 in range(0, len(self._rel_state), 200):
                blk = self._rel_state[i0:i0 + 200]
                Z = np.stack([b[0] for b in blk], axis=1)
                U = o.B @ Z                                  # displacements (3N, n): FEMObject.displacement
                Ud = o.Phi @ Z[6:]                           # deformation: deformation_max
                for j, (z, vr, Q, p) in enumerate(blk):
                    x = p + (X + U[:, j].reshape(-1, 3) - Xc) @ Q.T
                    L["com"].append((m[:, None] * x).sum(0) / m.sum())
                    L["v"].append(np.asarray(Q @ vr[:3], float))
                    L["omega"].append(np.asarray(Q @ vr[3:6], float))
                    L["tilt"].append(rotation_angle(Q))
                    L["z_low"].append(float(x[:, 2].min()))
                    L["width_y"].append(float(np.ptp(x[:, 1])))
                    L["d_max"].append(float(np.sqrt((Ud[:, j].reshape(-1, 3) ** 2).sum(axis=1)).max()))
        return {k: (np.asarray(v) if k != "phase" else np.asarray(v, dtype="U8")) for k, v in L.items()}

    @property
    def done(self) -> bool:
        if self.failed is not None:
            return True
        if self.phase == "fall":
            return len(self.drop.impacts) >= self.n_impacts or self.drop.t >= self.t_fall_max
        if self.phase == "release" and self.t_open0 is not None and self.t - self.t_open0 > 1.0:
            return True   # the ball did not leave the pads within 1 s (reported as a failure by run_dynamic)
        return super().done

    def step(self, dt: float | None = None) -> None:
        if self.done:
            return
        if self.record_states:
            from dynamic_video import capture

            if not getattr(self, "frames", None):
                self.frames = [capture(self)]
        self._step(dt)
        if self.record_states:   # (outside the physics walls of the step log)
            self.frames.append(capture(self))

    def _step(self, dt: float | None = None) -> None:
        if self.phase == "fall":
            self._fall_step()
            return
        super().step(dt)
        if self.phase == "release" and self.failed is None:
            W = np.asarray(self.rel_log["W"][-self.n_sub:])
            if self.gap >= self.gap_open - 1e-4 and len(W) == self.n_sub and not np.any(W):
                self._start_fall()

    def _start_fall(self) -> None:
        self.phase = "fall"
        self.t_clear = self.t
        obj = self.physics
        obj.dt = self.ball_dt
        obj.light_finish = False
        # the pads where the arm has them: with the native coupling from the arm's compiled forward kinematics
        # (_faces_world_dyn, the finger frames of pads.faces to round-off), else from the description kinematics
        faces = self._faces_world_dyn if self.native_coupling else self._faces_world
        self.drop = HandDrop(obj, lambda: faces(self.robot.z, self.support_away)[:-1], self.t - self.t_open0)

    def _fall_step(self) -> None:
        """One control step after the coupling: the arm alone holds its pose (n_sub torque periods), the ball takes its own
        steps (``ball_dt``) as in LinearDrop, with the pads where the arm has them."""
        t_prev = self.t
        self.t += self.dt
        n_ball = int(round(self.arm_dt / self.ball_dt))
        z7 = np.zeros(7)
        taus, w_arm, w_obj = [], 0.0, 0.0
        for k in range(self.n_sub):
            t1 = time.perf_counter()
            tau = self._arm_alone((self.q_ref.copy(), z7, z7, self.s_ref, 0.0))
            w_arm += time.perf_counter() - t1
            taus.append(tau)
            self._sat_guard(t_prev + k * self.arm_dt)
            for j in range(n_ball):
                t_b = self.t_open0 + self.drop.t
                t1 = time.perf_counter()
                self.drop.step()
                w_obj += time.perf_counter() - t1
                self._keep_substep_log(t_b, self.ball_dt)
        self.state = self.physics.state
        self.last_wall = w_arm + w_obj
        self._record({"solved": True, "wall_s": self.last_wall, "iterations": 0, "cuts": 0})
        self._log_dyn(taus, self.last_wall, [], (w_arm, w_obj, 0.0))


def release_summary(sim: TennisHoldSim) -> dict:
    """What the release did to the ball: from the start of the opening to the last 1 ms arm step with a pad force (the ball
    leaves the pads); the ball's state there and at the start of the opening; the hold before it."""
    L = sim.rel_arrays()
    t, W = L["t"], L["W"]
    Fn = np.abs(W[:, :, 1])                        # pad normals along the world jaw axis (y)
    F_any = np.abs(W).reshape(len(W), -1).max(axis=1)
    rel = L["phase"] == "release"
    hold = L["phase"] == "hold"
    t0 = sim.t_open0
    i_rel = np.nonzero(rel)[0]
    loaded = np.nonzero(F_any[i_rel] > 0)[0]
    out = {"t_open_start_s": t0, "t_support_removed_s": sim.t_support_away, "t_coupling_ended_s": sim.t_clear}
    if hold.any():
        ih = np.nonzero(hold)[0]
        out["hold"] = {"duration_s": float(t[ih[-1]] - t[ih[0]] + sim.arm_dt),
                       "grip_normal_N_mean": Fn[ih].mean(axis=0).tolist(), "friction_z_N_mean": W[ih, :, 2].mean(axis=0).tolist(),
                       "com_drift_um": (1e6 * (L["com"][ih[-1]] - L["com"][ih[0]])).tolist(),
                       "pad_mid_drift_um": (1e6 * (L["pad_mid"][ih[-1]] - L["pad_mid"][ih[0]])).tolist(),
                       "slip_relative_to_pads_um": (1e6 * ((L["com"][ih[-1]] - L["pad_mid"][ih[-1]]) - (L["com"][ih[0]] - L["pad_mid"][ih[0]]))).tolist(),
                       "ball_below_pad_mid_um": 1e6 * float(L["pad_mid"][ih[-1]][2] - L["com"][ih[-1]][2]),
                       "deformation_max_mm": 1e3 * float(L["d_max"][ih].mean()),
                       "width_y_mm": 1e3 * float(L["width_y"][ih[-1]]), "squeeze_mm": 1e3 * float(2 * R_OUT - L["width_y"][ih[-1]]),
                       "pad_gap_mm": 1e3 * float(L["gap"][ih[-1]]), "z_low_above_floor_m": float(L["z_low"][ih[-1]] - FLOOR_Z)}
    if not i_rel.size or t0 is None:
        out["found"] = False
        return out
    i0 = i_rel[0]
    il = i_rel[loaded[-1]] if loaded.size else i0           # the last arm step with a pad force
    k_pre = int(np.argmin(np.abs(t - t0)))                   # the state at the start of the opening (end time = t0)
    free = np.nonzero((F_any == 0) & (t > t[il]))[0]
    i_free = int(free[0]) if free.size else il               # the first arm step without a pad force (free flight)
    def state(i):
        return {"t_s": float(t[i]), "t_from_open_ms": 1e3 * float(t[i] - t0), "com_m": L["com"][i].tolist(),
                "v_ms": L["v"][i].tolist(), "omega_rad_s": L["omega"][i].tolist(), "spin_rad_s": float(np.linalg.norm(L["omega"][i])),
                "tilt_deg": float(np.degrees(L["tilt"][i])), "deformation_max_mm": 1e3 * float(L["d_max"][i]),
                "squeeze_mm": 1e3 * float(2 * R_OUT - L["width_y"][i]), "z_low_above_floor_m": float(L["z_low"][i] - FLOOR_Z),
                "pad_gap_mm": 1e3 * float(L["gap"][i]), "pad_force_N": W[i].tolist()}
    # friction lets go: the first step where the total pad friction no longer carries the weight
    fz = W[i_rel, :, 2].sum(axis=1)
    slip = np.nonzero(fz < 0.99 * sim.weight)[0]
    out.update({"found": bool(loaded.size), "open_speed_per_finger_m_s": sim.open_speed,
                "at_open_start": state(k_pre), "at_leave": state(il), "at_free": state(i_free),
                "delay_ms": 1e3 * float(t[il] - t0),
                "t_friction_below_weight_ms": 1e3 * float(t[i_rel[slip[0]]] - t0) if slip.size else None,
                "drop_of_com_during_release_mm": 1e3 * float(L["com"][k_pre][2] - L["com"][il][2]),
                "slip_along_pads_during_release_mm": 1e3 * float((L["com"][k_pre][2] - L["pad_mid"][k_pre][2]) - (L["com"][il][2] - L["pad_mid"][il][2])),
                "series": {"t_ms": (1e3 * (t[i_rel] - t0)).tolist(), "Fn_left_N": Fn[i_rel, 0].tolist(), "Fn_right_N": Fn[i_rel, 1].tolist(),
                           "Fz_left_N": W[i_rel, 0, 2].tolist(), "Fz_right_N": W[i_rel, 1, 2].tolist(),
                           "vz_ms": L["v"][i_rel, 2].tolist(), "gap_mm": (1e3 * L["gap"][i_rel]).tolist()}})
    return out


def run_dynamic(args, s: dict, obj, model_description, summarise, out: Path) -> dict:
    """``tennis_ball.py --arm dynamic``: build, run, summarise (no copy to the kinematic reference files)."""
    t0 = time.perf_counter()
    F = float(args.grip_force) if args.grip_force is not None else grip_force_hold()
    sim = TennisHoldSim(obj, tennis_settings(F, hold_s=args.hold_s), arm_dt=1e-3, ball_dt=s["dt"], n_impacts=args.impacts,
                        native_coupling=getattr(args, "coupling", "python") == "native",
                        record_states=bool(getattr(args, "video", False) or getattr(args, "states", False)))
    t_setup = time.perf_counter() - t0
    print(f"[tennis_ball] dynamic arm, {'full' if s['r'] is None else 'ROM r = %d' % s['r']}, grip {F:.4g} N per finger "
          f"(mu {sim.settings.mu}), ball dt {s['dt']:g} s (setup {t_setup:.1f} s)", flush=True)
    last = None
    t1 = time.perf_counter()
    while not sim.done and sim.t < 30.0:
        sim.step()
        if sim.phase != last or int(sim.t * 100) % 50 == 0:
            g = sim.grip_force()
            extra = f", impacts {len(sim.drop.impacts)}" if sim.drop is not None else ""
            print(f"  t = {sim.t:6.3f} s  {sim.phase:9s} grip {g:7.4f} N  support {sim.state.forces['support'].normal:7.4f} N  "
                  f"gap {1e3 * sim.gap:6.2f} mm{extra}  ({time.perf_counter() - t1:.0f} s)", flush=True)
            last = sim.phase
    t_run = time.perf_counter() - t1
    out.mkdir(parents=True, exist_ok=True)
    rel = release_summary(sim)
    failure = sim.failed or ("" if sim.phase == "fall" else f"ended in phase {sim.phase} (the ball did not leave the pads)")
    summ = {"example": "tennis_ball", "case": out.name, "arm": "dynamic", "failure": failure, "message": sim.message,
            "coupling": {"asked": getattr(args, "coupling", "python"), "native_path_used": bool(sim._native_ok()),
                         "native_object_step": type(obj._native).__name__ if getattr(obj, "_native", None) else None}}
    if sim.drop is not None and sim.drop.impacts:
        desc = model_description(s, obj, args)
        summ.update(summarise(sim.drop, obj, s, args, desc))
        summ["case"], summ["arm"] = out.name, "dynamic"
        summ["time_axis"] = "times from the start of the hand's opening (kinematic run: from the release of the ball at rest)"
        summ["fall"] = {"pad_force_max_N": sim.drop.pad_force_max, "ball_dt_s": sim.ball_dt}
    summ["grip"] = {"force_per_finger_N": F, "mu_pads": sim.settings.mu, "safety_factor": SAFETY if args.grip_force is None else None,
                    "rule": "F = S m g / (2 mu) (smallest grip that holds the ball by friction with the safety factor S)"
                            if args.grip_force is None else "given (--grip-force)",
                    "mu_source": "PandaPads.mu = 0.5, the pad friction coefficient of every FEM grasp of the package (no measured "
                                 "felt-on-fingertip value; S = 2 holds the ball down to mu = 0.25)",
                    "franka_hand_note": "Franka Hand manual 1.2: grasping (continuous) force adjustable 30-70 N; F below 30 N is "
                                        "not settable on the real hand (see --grip-force 30)"}
    summ["scene"] = {"floor_z_m": FLOOR_Z, "pedestal_top_m": sim.settings.table_z, "ball_xy_m": list(sim.settings.object_xy),
                     "hand": "points down, jaw axis world y", "open_gap_mm": 1e3 * sim.gap_open,
                     "phases": "idle, reach (none: the arm starts at the grasp pose), squeeze (Franka grasp: close, stall, force "
                               "ramp, settle), lift (load transfer to the pads, lift height 0), hold (pedestal removed), release "
                               "(hand opens at 50 mm/s per finger), fall (coupling ended, drop as the kinematic run)",
                     "phase_start_s": {p: float(np.asarray(sim.log["t"])[np.asarray(sim.log["phase"]) == p][0])
                                       for p in dict.fromkeys(sim.log["phase"])}}
    summ["release"] = rel
    summ["landing_impact"] = sim.landing_impact(pads=("left", "right"))
    D = sim.dyn_arrays()
    summ["dynamic_arm"] = dynamic_summary(sim, D)
    summ["performance_whole_run"] = {"simulated_s": sim.t, "wall_run_s": t_run, "wall_setup_s": t_setup,
                                     "note": "machine loaded (other jobs), not a timing"}
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    np.savez_compressed(out / "dyn_log.npz", **D)
    np.savez_compressed(out / "release_log.npz", **sim.rel_arrays())
    np.savez_compressed(out / "log.npz", **{k: (np.asarray(v) if k != "phase" else np.asarray(v, dtype="U16")) for k, v in sim.log.items()})
    if sim.drop is not None:
        np.savez_compressed(out / "series.npz", t=sim.drop.t_series, force=sim.drop.F_series, zc=sim.drop.zc_series, vc=sim.drop.vc_series)
    sl = sim.substep_log()
    if sl is not None:
        np.savez_compressed(out / "substep_log.npz", rows=sl, faces=np.asarray(getattr(sim, "substep_faces", []), dtype="U16"))
    if sim.record_states:   # video pipeline step 1; steps 2 and 3 (drawing) with --video only
        import os

        import dynamic_video as dv

        da = summ["dynamic_arm"]
        wall = float(da["wall_physics_s"])
        impacts = [{k: (v + sim.t_open0 if k in ("t_touch", "t_leave") else v) for k, v in im.items()}
                   for im in (sim.drop.impacts if sim.drop is not None else [])]
        panel = {"object": "tennis ball 57.7 g, 12 psi", "model": "linear FEM, " + ("full" if s["r"] is None else "reduced (POD)"),
                 "model_note": (f"{3 * obj.om.n_nodes} DOF" if s["r"] is None else f"{s['r'] + 6} DOF (full model {3 * obj.om.n_nodes})")
                               + ", arm and ball coupled at 1 ms",
                 "material": f"rubber E {s['E'] / 1e6:.1f} MPa, damping beta {s['beta']:.1e} s",
                 "restitution": f"e = {s['e_floor']:.2f}" if s.get("e_floor") else "none",
                 "arm": "dynamic Panda, torque control 1 kHz", "arm_note": "Featherstone model, Franka Hand force-limited drive",
                 "grip_N": F, "grip_note": "Franka Hand: 30 to 70 N continuous" if F >= 30.0 else "below the Franka Hand's 30 N",
                 "rtf": sim.t / wall if wall > 0 else 0.0, "wall_s": wall, "rtf_note": f"{args.coupling} coupling, this run",
                 "loadavg": os.getloadavg()[0], "n_cpu": os.cpu_count()}
        dv.save_states(out, sim.frames, {"impacts": impacts, "t_open0": sim.t_open0, "t_clear": sim.t_clear, "panel": panel,
                                         "argv": __import__("sys").argv[1:], "case": out.name})
        if getattr(args, "video", False):
            summ["video"] = dv.render_from_states(out, obj.om, obj.shell)
            (out / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    r = summ["release"]
    print(f"[tennis_ball] dynamic arm: {failure or 'ok'}; release delay {r.get('delay_ms', float('nan')):.1f} ms, "
          f"e = {[round(x, 3) for x in summ.get('e_impacts', [])]}, v_in {[round(x, 3) for x in summ.get('v_in_ms', [])]} -> {out}")
    return summ
