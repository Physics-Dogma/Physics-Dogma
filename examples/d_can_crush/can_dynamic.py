"""The ``dent`` scenario on the dynamic arm (``can_crush.py --scenario dent --arm dynamic``, Stage 2, 2026-11-15 l).

The kinematic scenario (``can_crush.Sim``) sets the arm joints by IK and closes the fingers at a prescribed speed with
an admittance law that stops at the gripper limit (140 N, the Panda datasheet maximum). Here the arm and the gripper are
our dynamic Panda (:class:`~src.robot.coupling.DynamicPanda`: Featherstone dynamics at the 1 kHz torque period,
computed-torque control within Franka's torque, torque-rate and velocity limits, Moreau-Jean rigid contact with the table
and the joint limits), and the can is the shell FEM of the kinematic scenario (same mesh, material, imperfection, Warp).

**Limits (user decision 2026-11-15).** The held grasp force is the Franka Hand's continuous force, 70 N per finger
(Franka Hand product manual 1.2: "Grasping (continuous) force adjustable 30-70 N"); the datasheet's 140 N maximum has no
published duration and is not used for a held squeeze. Joint torques 87 / 12 N m (the controller's saturation). The
joint reference is planned within Franka's position, velocity, acceleration and jerk limits and checked at 1 kHz
(:func:`~src.robot.franka_limits.robot_limits_summary`).

**Gripper.** The stock grasp mode of :class:`~src.robot.control.PandaJointController` (as
:class:`~src.grasp.dynamic_grasp.DynamicArmGraspSim`): the fingers close in its speed loop at ``close_speed`` until the
hand's own stall sensing switches it to the force command; the force command then rises linearly from the force at the
switch to 70 N over ``force_ramp_s``, is held ``hold_s``, comes down to zero over ``unload_s`` (a smooth unloading of the
can's elastic spring-back, at the loading rate, so that the soft tail of the spring-back is followed below the hand's
50 mm/s) and the fingers open in position mode (``open_s``, quintic). A force step instead of the ramp would throw the
0.23 kg finger coordinate into the yielding can (the can resists only about 13 N at 5 mm of travel) far faster than the
hand's published 50 mm/s. In the pressing state the stock drive is a pure force source (joint damping 2 N s/m only): the
finger-can mode is lightly damped and the finger speed oscillates about its quasi-static value (logged).

**Time scale of the shell (the physical choice).** The kinematic scenario runs the shell ``S = 25`` times faster than the
robot (hand 0.5 m/s on the shell for 20 mm/s of the robot), the same as the robot's motion with a uniform mass factor
``S^2 = 625`` on the shell; that is a valid quasi-static model while the hand is kinematic (the shell's inertia cannot act
on a prescribed hand). With a dynamic hand it does act: the scaled shell's inertia enters the hand's equations of motion.
Measured with ``time_scale=25`` (``results/dent_dyn1115_S25``): the shell mass moving with the pads is 0.36 g, i.e.
0.22 kg in robot time, as much as the 0.23 kg of the finger coordinate (the finger-can mode drops from about 23 to about
15 Hz), and the whole can (15 g, 26 g with the base model's selective mass scaling) would weigh about 16 kg against the
hand's lateral motion. That is inertia coupled across time scales. The default is therefore ``time_scale=1``: shell
time is robot time, the can has its own (physical, plus the base model's selective mass scaling) inertia, and float64
node positions (the 1e-9 m hand steps per shell step are below float32 resolution, README 2026-11-12). ``time_scale=25``
stays as a sensitivity run; for it the excess rigid-body inertia of the can, ``(1 - 1/S^2)`` of the shell's rate of
change of momentum and angular momentum (about the pad midpoint, :func:`shell_momentum`), is removed from the net wrench
on the hand (the can's equilibrium: hand + table = dP/dt), while the squeeze direction keeps the apparent pad mass
(bounded in the summary: ``S^2 m_c a``).

**Coupling.** The arm, hand and fingers are integrated at the 1 kHz torque period with their own inertia. Per arm step the
shell is advanced over ``h / S`` with every hand body (two fingertips, two finger bodies, the palm housing: the rounded
boxes of :func:`~src.robot.panda_push.hand_bodies`, posed from the dynamic arm's own kinematics) moving on the straight
line from its pose at the step start to its pose at the step end. The shell's mean contact force and moment on each body
over the interval map by the body Jacobians onto all eight coordinates, ``Q = sum_b J_v,b^T F_b + J_w,b^T M_b`` (two-way:
the finger slide and every arm joint).

The contact is stiff (elastic unloading about 1e5 N/m per finger, tangential stick of the pads) against the 0.23 kg
finger coordinate (``k h^2 / m`` about 1): an explicit exchange of the lagged force is unstable. Each arm step is an
interface iteration with the shell rolled back (as the FEM grasps, :mod:`src.grasp.dynamic_grasp`): the arm takes its
semi-implicit step with the linearised contact force ``Q(z1) = Q* - K (z1 - z*)``, ``K = k_g g g^T`` with ``g`` the
gradient of the pad gap and ``k_g`` the secant of the mean squeeze force against the pad gap (quasi-Newton in the squeeze
direction, carried to the next step; the other components by fixed point: the can is free on the table, so the hand's
common-mode motion meets only the table's friction once the scaled inertia is not passed on); the shell takes the
interval with the bodies at the new pose; the step is accepted when the generalized force the arm used equals the
shell's to ``couple_tol`` of the force scale (2 x 70 N on the slide), otherwise both are repeated from the step start with
the shell state restored on the device (:class:`WarpSnapshot`). At acceptance the work of the contact force on the arm
equals the work the shell received (logged). An interval that does not converge in ``max_iter`` iterations stops the run.
After the release the shell stays coupled (into the retreat) until the force has been zero for 2 ms of shell time and
every hand body is 1 mm clear of the can; the final deformation is measured then.
"""

from __future__ import annotations

import time

import numpy as np

import can_crush as cc
import can_model as cm
from src.grasp.material_scene import FINGER_BOX_PARTS
from src.robot.control import HAND_FORCE_CONT, PANDA_QD_MAX, PANDA_TAU_MAX, JointTrajectory
from src.robot.coupling import DynamicPanda
from src.robot.franka_limits import robot_limits_summary
from src.robot.panda_push import HOUSING, hand_pose_target, solve_ik
from src.shell.reference import body_sdf

MM = 1e-3
HAND_SPEED_MAX = 0.05     # [m/s] per finger, Franka Hand product manual (src/robot/control.py HAND_SPEED)

# shell body i (order of src.robot.panda_push.hand_bodies) -> (description body hosting it, centre in that body's frame)
BODY_HOSTS = (("left_finger", np.asarray(FINGER_BOX_PARTS[0][1], float)), ("left_finger", np.asarray(FINGER_BOX_PARTS[1][1], float)),
              ("right_finger", np.asarray(FINGER_BOX_PARTS[0][1], float)), ("right_finger", np.asarray(FINGER_BOX_PARTS[1][1], float)),
              ("hand", np.asarray(HOUSING[0], float)))

DYN_DEFAULTS = dict(
    time_scale=1.0,           # S: shell time = robot time / S (1: no time scaling, the physically consistent coupling; see the
                              # module docstring; 25 = the kinematic production scaling, kept as a sensitivity run)
    arm_dt=1.0e-3,            # [s] torque period of the Franka control interface = coupled step
    grasp_force=HAND_FORCE_CONT,   # [N] per finger, held (Franka Hand continuous force)
    close_speed=0.02,         # [m/s] per finger, the closing speed of the grasp (the kinematic scenario's 20 mm/s)
    close_force=2.0,          # [N] per finger, force limit of the closing speed loop before the stall (touch)
    force_ramp_s=1.5,         # [s] force command from the touch force to grasp_force
    hold_s=0.5,               # [s] held at grasp_force
    unload_s=1.5,             # [s] force command down to 0 (the loading rate: the can's soft spring-back tail is followed below 50 mm/s)
    open_s=1.0,               # [s] fingers open to open_start (position mode, quintic)
    start_s=0.2, approach_s=3.0, settle_s=0.3, retreat_s=3.0, done_s=1.0,
    couple_gap=2.0e-3,        # [m] the shell is coupled from this pad-to-wall gap on
    decouple_clear=1.0e-3,    # [m] ... and released when every hand body is this far from the can and the force is zero
    couple_tol=1.0e-3,        # interface residual accepted, fraction of the force scale (2 x grasp_force on the finger slide)
    max_iter=8,               # interface iterations per step
    k_max=1.0e7,              # [N/m] bound of the secant tangent
    snap_robot_s=4.0e-3,      # [s] robot time between stored frames while coupled
    energy_every=10,          # coupled steps between shell energy evaluations
    rigid_contact=True,       # Moreau-Jean contact of the arm with the table, joint limits, self-collision
)


def _momentum_kernel_factory():
    import warp as wp

    @wp.kernel
    def momentum_kernel(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), w: wp.array(dtype=wp.vec3),
                        mass: wp.array(dtype=float), inertia: wp.array(dtype=float), p: wp.vec3d,
                        out: wp.array(dtype=wp.float64)):
        i = wp.tid()
        m = wp.float64(mass[i])
        I = wp.float64(inertia[i])
        rx = wp.float64(x[i][0]) - p[0]
        ry = wp.float64(x[i][1]) - p[1]
        rz = wp.float64(x[i][2]) - p[2]
        px = m * wp.float64(v[i][0])
        py = m * wp.float64(v[i][1])
        pz = m * wp.float64(v[i][2])
        wp.atomic_add(out, 0, px)
        wp.atomic_add(out, 1, py)
        wp.atomic_add(out, 2, pz)
        wp.atomic_add(out, 3, ry * pz - rz * py + I * wp.float64(w[i][0]))
        wp.atomic_add(out, 4, rz * px - rx * pz + I * wp.float64(w[i][1]))
        wp.atomic_add(out, 5, rx * py - ry * px + I * wp.float64(w[i][2]))

    return momentum_kernel


_MOMENTUM = None


def shell_momentum(eng, p) -> np.ndarray:
    """Linear momentum and angular momentum about the point ``p`` (shell frame) of the whole shell [P (3), L (3)], from
    the engine's node masses and rotary inertias (the scaled masses the engine integrates), float64 sums on the device."""
    global _MOMENTUM
    import warp as wp

    if _MOMENTUM is None:
        _MOMENTUM = _momentum_kernel_factory()
    out = wp.zeros(6, dtype=wp.float64, device=eng.dev)
    wp.launch(_MOMENTUM, dim=eng.N, inputs=[eng.x, eng.v, eng.w, eng.mass, eng.inertia, wp.vec3d(*[float(a) for a in p]), out],
              device=eng.dev)
    return out.numpy().astype(np.float64)


def smootherstep(x: float) -> float:
    x = min(max(float(x), 0.0), 1.0)
    return x * x * x * (10.0 + x * (6.0 * x - 15.0))


def smootherstep_d(x: float) -> float:
    if x <= 0.0 or x >= 1.0:
        return 0.0
    return 30.0 * x * x * (1.0 - x) ** 2


class WarpSnapshot:
    """Copy of the whole time-dependent state of a :class:`src.shell.warp_engine.WarpEngine` on the device (node
    positions in float32 and float64, velocities, rotations, element stresses, plastic strains, hourglass and
    corotational history, energy accumulators, plane and body state and impulses), restored by device copies. The
    self-contact pair list is not kept: the coupled intervals are whole rebuild blocks, so every interval starts with a
    rebuild from the restored positions."""

    ATTRS = ("x", "x64", "v", "w", "sig", "ep", "qs", "hgt", "hgz", "hgr", "e1p", "fe", "me", "fc", "eel", "nerg",
             "pp", "plast", "pimp", "dtl", "bp", "bpd", "bR", "bv", "blf", "blm", "bimp", "bimpm", "bdtl", "cpot", "sfric")

    def __init__(self, eng) -> None:
        import warp as wp

        self.wp = wp
        self.eng = eng
        self.names = [a for a in self.ATTRS if isinstance(getattr(eng, a, None), wp.array)]
        self.buf = {a: wp.empty_like(getattr(eng, a)) for a in self.names}
        self.host = None

    def save(self) -> None:
        e = self.eng
        if e.sc and e._since_rebuild != 0:
            raise RuntimeError("snapshot inside a rebuild block")
        for a in self.names:
            self.wp.copy(self.buf[a], getattr(e, a))
        self.host = (e.time, e.steps, e._since_rebuild, e.dt)

    def restore(self) -> None:
        e = self.eng
        for a in self.names:
            self.wp.copy(getattr(e, a), self.buf[a])
        e.time, e.steps, e._since_rebuild, dt = self.host
        e.set_dt(dt)


class DynamicDentSim(cc.Sim):
    """``dent`` on the dynamic arm (module docstring). Same geometry, poses, can and output fields as
    :class:`can_crush.Sim`; ``dlog`` holds the 1 kHz record of the arm and the interface."""

    def __init__(self, scenario, o):
        if scenario != "dent":
            raise ValueError("the dynamic arm is ported for the dent scenario only")
        self.D = {**DYN_DEFAULTS, **o.get("dyn", {})}
        if self.D["grasp_force"] > HAND_FORCE_CONT:
            raise ValueError(f"held grasp force {self.D['grasp_force']} N above the Franka Hand's continuous {HAND_FORCE_CONT} N")
        o = dict(o)
        self.S = float(self.D["time_scale"])                     # time scaling robot -> shell
        o["v_sim"] = o["v_real"] * self.S                          # the hand speed on the shell that this scaling stands for
        if o["v_sim"] < 0.25:
            o["position_f64"] = True    # float64 node positions for slow shell motion (README 2026-11-12: float32 loses 1e-9 m steps)
        o["snap_us"] = self.D["snap_robot_s"] / self.S * 1e6     # stored frame interval in shell time (can_clips uses it)
        super().__init__(scenario, o)

    # ---------------------------------------------------------------- geometry of the hand bodies on the dynamic arm
    def body_poses(self, z, poses=None):
        """World centres (5, 3) and rotations (5, 3, 3) of the shell's hand bodies for the arm state ``z``."""
        R = self.robot
        poses = R.poses(z) if poses is None else poses
        C, Rs = np.zeros((5, 3)), np.zeros((5, 3, 3))
        cache = {}
        for i, (host, c) in enumerate(BODY_HOSTS):
            if host not in cache:
                cache[host] = R.body_pose(host, poses=poses)
            Rb, pb = cache[host]
            C[i], Rs[i] = pb + Rb @ c, Rb
        return C, Rs

    def can_gap(self, z=None) -> float:
        """Pad face to can wall gap [m] of the nominal can (finger slide minus the wall's outer radius)."""
        z = self.robot.z if z is None else z
        return float(z[7] - (cm.R_BODY + 0.5 * cm.T_THIN))

    # ---------------------------------------------------------------- arm steps
    def _ref(self, q, qd=None, qdd=None, s_d=0.0, sd_d=0.0):
        z7 = np.zeros(7)
        return (np.asarray(q, float), z7 if qd is None else np.asarray(qd, float), z7 if qdd is None else np.asarray(qdd, float),
                float(s_d), float(sd_d))

    def _count(self):
        c = self.robot.ctrl
        self.hits["rate"] += c.rate_limited
        self.hits["velocity_guard"] += c.vel_guard
        self.hits["torque"] += c.saturated

    def _arm_step(self, ref):
        R = self.robot
        t0 = self._t_step0 = time.perf_counter()
        tau, M, hh = R.control(ref)
        z1, zd1 = R.advance(tau, M, hh)
        R.commit(z1, zd1, tau)
        self._count()
        self.wall["arm"] += time.perf_counter() - t0
        self._log(ref, tau, None)

    def _shell_interval(self, C0, Rs0, C1, n, dt):
        """Advance the shell over ``n`` steps of ``dt`` with the bodies moving from ``C0`` to ``C1``; mean force and moment
        (about the body centres) on the bodies over the interval [N, N m] in the world frame."""
        w = self.world
        eng = w.eng
        T = n * eng.dt
        for i in range(5):
            eng.set_body_pose(i, C0[i] - w.origin, Rs0[i])
            eng.set_body_velocity(i, (C1[i] - C0[i]) / T)
        w._R = [Rs0[i] for i in range(5)]
        eng.reset_body_impulse()
        t0 = time.perf_counter()
        eng.step(n)
        eng.synchronize()
        w.wall_s += time.perf_counter() - t0
        f, mo = eng.body_impulse_total()
        return np.asarray(f) / T, np.asarray(mo) / T

    def _coupled_step(self, ref):
        """One coupled step (module docstring): controller once (zero-order hold), then the interface iteration of the
        arm step and the shell interval with roll-back. Returns the accepted record."""
        R, w, D = self.robot, self.world, self.D
        eng = w.eng
        h = self.h
        t_a = self._t_step0 = time.perf_counter()
        tau, M, hh = R.control(ref)
        z0 = R.z.copy()
        poses0 = R.poses(z0)
        C0, Rs0 = self.body_poses(z0, poses0)
        jac = [R.dyn.point_jacobian(z0, host, C0[i], poses0) for i, (host, _) in enumerate(BODY_HOSTS)]
        nL = -Rs0[0][:, 1]          # closing direction of the left finger (the right one closes along -nL)
        g = (jac[2][0] - jac[0][0]).T @ nL                       # gradient of the pad gap (8,)
        gap0 = float((C0[2] - C0[0]) @ nL)
        # the net wrench of the can on the hand is taken quasi-static: the shell's mean body wrenches plus the rate of
        # change of the shell's momentum and angular momentum about the pad midpoint over the interval (the can's
        # equilibrium: hand + table = dP/dt), i.e. the scaled can's rigid-body inertia is not passed to the arm
        p_mid = 0.5 * (C0[0] + C0[2])
        jh = R.dyn.point_jacobian(z0, "hand", p_mid, poses0)
        # shell step size for this interval: whole rebuild blocks, below the stable step
        T_sh = h / self.S
        blk = eng.block
        dt_st = min(eng.stable_dt(w.m.dt_safety), w.m.dt)
        n = int(blk * np.ceil(T_sh / (dt_st * blk) - 1e-9))
        eng.set_dt(T_sh / n)
        self.snap.save()
        PL0 = shell_momentum(eng, p_mid - w.origin)
        self.wall["arm"] += time.perf_counter() - t_a

        def Q_of(F, Mo):
            Q = np.zeros(8)
            for i, (Jv, Jw) in enumerate(jac):
                Q += Jv.T @ F[i] + Jw.T @ Mo[i]
            return Q

        k_g = self.k_g
        Q_star, z_star = self.Q_last.copy(), z0.copy()            # linearisation point: last accepted solution
        it_hist = []
        tol_s = D["couple_tol"] * 2.0 * D["grasp_force"]
        for it in range(1, D["max_iter"] + 1):
            t_a = time.perf_counter()
            K = k_g * np.outer(g, g)
            Q_c = Q_star + K @ (z_star - z0)                       # Q(z1) = Q* - K (z1 - z*) in the form of advance
            z1, zd1 = R.advance(tau, M, hh, Q_c, K)
            C1, _ = self.body_poses(z1)
            gap1 = float((C1[2] - C1[0]) @ nL)
            Q_used = Q_c - K @ (z1 - z0)
            self.wall["arm"] += time.perf_counter() - t_a
            if it > 1:
                self.snap.restore()
                eng.set_dt(T_sh / n)
            F, Mo = self._shell_interval(C0, Rs0, C1, n, eng.dt)
            # excess inertia of the time-scaled shell: its momentum rate in shell time is S^2 times the physical one
            dPL = (1.0 - 1.0 / self.S ** 2) * (shell_momentum(eng, p_mid - w.origin) - PL0) / (n * eng.dt)
            Q_sh = Q_of(F, Mo) + jh[0].T @ dPL[:3] + jh[1].T @ dPL[3:]
            f_sq = 0.5 * (-(F[0] + F[1]) @ nL + (F[2] + F[3]) @ nL)   # mean squeeze force per finger
            r = Q_sh - Q_used
            tol_j = D["couple_tol"] * (np.abs(Q_sh[:7]).max() + 2.0 * D["grasp_force"] * 0.1)
            it_hist.append((gap1, f_sq))
            ok = abs(r[7]) <= tol_s and np.abs(r[:7]).max() <= tol_j
            if self._debug and (f_sq != 0.0 or it > 1):
                print(f"  it {it} t {self.robot_t:.4f} gap1 {gap1 * 1e3:.5f} f {f_sq:.4e} kg {k_g:.3e} r {np.round(r, 5)} Qsh {np.round(Q_sh, 4)} "
                      f"Fbody {np.round(np.linalg.norm(F, axis=1), 4)} n {n}", flush=True)
            if ok:
                break
            if it >= 2:
                (ga, fa), (gb, fb) = it_hist[-2], it_hist[-1]
                if abs(gb - ga) > 1e-12:
                    k_g = float(np.clip(-(fb - fa) / (gb - ga), 0.0, D["k_max"]))
            elif f_sq != 0.0 and k_g == 0.0:
                k_g = float(np.clip(abs(f_sq) / max(abs(gap1 - gap0), 1e-9), 0.0, D["k_max"]))
            Q_star, z_star = Q_sh, z1                              # relinearise about the shell's answer at this z1
        else:
            raise RuntimeError(f"interface iteration not converged in {D['max_iter']} iterations at t = {self.robot_t:.4f} s "
                               f"(residual slide {r[7]:.3e} N, joints {np.abs(r[:7]).max():.3e} N m)")
        t_a = time.perf_counter()
        R.commit(z1, zd1, tau)
        self._count()
        if len(it_hist) >= 2:                                      # the secant of this step's last two iterates predicts the next step
            (ga, fa), (gb, fb) = it_hist[-2], it_hist[-1]
            if abs(gb - ga) > 1e-10:
                k_g = float(np.clip(-(fb - fa) / (gb - ga), 0.0, D["k_max"]))
            self.k_g = k_g
        self.Q_last = Q_sh
        self.k_g_log = k_g
        dC = C1 - C0
        P_arm = float(Q_used @ (z1 - z0))
        P_sh = float(np.sum(F * dC)) + float(dPL[:3] @ (0.5 * (C1[0] + C1[2]) - p_mid))
        w.t += n * eng.dt
        self.shell_steps += n
        self.wall["arm"] += time.perf_counter() - t_a
        rec = dict(F=F, Mo=Mo, f_sq=f_sq, F_L=float(-(F[0] + F[1]) @ nL), F_R=float((F[2] + F[3]) @ nL), iters=it,
                   res_s=float(abs(r[7])), res_j=float(np.abs(r[:7]).max()), k_g=k_g, P_arm=P_arm, P_shell=P_sh, n=n,
                   dt_shell=eng.dt, Q=Q_sh, gap=gap1, F_net_qs=F.sum(0) + dPL[:3], F_net_raw=F.sum(0), dP=dPL[:3], dL=dPL[3:])
        self._log(ref, tau, rec)
        return rec

    # ---------------------------------------------------------------- record
    def _log(self, ref, tau, rec):
        R = self.robot
        L = self.dlog
        L["t"].append(self.robot_t + self.h)
        L["z"].append(R.z.copy())
        L["zd"].append(R.zd.copy())
        L["tau"].append(np.asarray(tau, float).copy())
        L["q_ref"].append(np.asarray(ref[0], float).copy())
        L["F_cmd"].append(self.F_cmd)
        L["grip_mode"].append(0 if R.ctrl.grip_mode == "position" else (1 if R.ctrl.grasp_state == "closing" else 2))
        L["phase"].append(self.phase)
        L["coupled"].append(rec is not None)
        nan = float("nan")
        for k in ("f_sq", "F_L", "F_R", "iters", "res_s", "res_j", "k_g", "P_arm", "P_shell", "n", "gap"):
            L[k].append(nan if rec is None else float(rec[k]))
        L["F_hand"].append(np.zeros(3) if rec is None else rec["F_net_qs"])
        L["F_bodies"].append(np.zeros(5) if rec is None else np.linalg.norm(rec["F"], axis=1))
        L["F_hand_raw"].append(np.zeros(3) if rec is None else rec["F_net_raw"])
        L["M_inertia"].append(np.zeros(3) if rec is None else rec["dL"])
        L["Q_can"].append(np.zeros(8) if rec is None else rec["Q"].copy())
        L["ke_int"].append(self._ke if rec is not None else nan)
        # physics wall of this arm step (arm, shell and interface iteration; timing record only, 2026-11-16 r)
        L["wall_step"].append(time.perf_counter() - self._t_step0)
        self.robot_t += self.h

    # ---------------------------------------------------------------- the scenario
    def run_iter(self):
        o, D, w = self.o, self.D, self.world
        self.h = h = D["arm_dt"]
        d = self.d_push
        back, far = -d, 0.15
        p0 = self.p_touch
        s_open = o["open_start"]
        self.dlog = {k: [] for k in ("t", "z", "zd", "tau", "q_ref", "F_cmd", "grip_mode", "phase", "coupled", "f_sq", "F_L", "F_R",
                                     "iters", "res_s", "res_j", "k_g", "P_arm", "P_shell", "n", "gap", "F_hand", "F_hand_raw", "F_bodies",
                                     "M_inertia", "Q_can", "ke_int", "wall_step")}
        self.hits = {"rate": np.zeros(7, int), "velocity_guard": np.zeros(7, int), "torque": np.zeros(7, int)}
        self.wall = {"arm": 0.0}
        self.F_cmd = 0.0
        self._ke = float("nan")
        self.k_g = 0.0
        self.Q_last = np.zeros(8)
        self.shell_steps = 0
        self.events = {}
        import os
        self._debug = bool(os.environ.get('CAN_DYN_DEBUG'))
        # planned joints: the approach along the straight line of the kinematic scenario, quintic time law, IK every 10 ms
        A = cc.Arm(self.arm.q)
        A.pose_to(self.R_main, p0 + back * far)
        T_app = D["approach_s"]
        ts = np.linspace(0.0, T_app, int(round(T_app / 0.01)) + 1)
        Q = [A.q.copy()]
        q = A.q.copy()
        ik_err = 0.0
        for t in ts[1:]:
            p = p0 + back * far * (1.0 - smootherstep(t / T_app))
            q, err = solve_ik(self.arm.arm, q, hand_pose_target(self.arm.arm, self.R_main, p), n=100, tol=1e-10)
            ik_err = max(ik_err, err)
            Q.append(q.copy())
        traj_app = JointTrajectory(ts, np.array(Q))
        q_start, q_grasp = Q[0], Q[-1]
        self.q_grasp = q_grasp
        # retreat: back along the push axis, the same law
        T_ret = D["retreat_s"]
        tr = np.linspace(0.0, T_ret, int(round(T_ret / 0.01)) + 1)
        Qr = [q_grasp.copy()]
        q = q_grasp.copy()
        for t in tr[1:]:
            p = p0 + back * far * smootherstep(t / T_ret)
            q, err = solve_ik(self.arm.arm, q, hand_pose_target(self.arm.arm, self.R_main, p), n=100, tol=1e-10)
            ik_err = max(ik_err, err)
            Qr.append(q.copy())
        traj_ret = JointTrajectory(tr, np.array(Qr))
        self.ik_err_max = ik_err
        # the robot
        self.robot = R = DynamicPanda(q_start, s_open, dt=h)
        if D["rigid_contact"]:
            from src.grasp.dynamic_carry import CUP_MATERIALS
            from src.robot.collision import Geom
            from src.robot.nonsmooth import Materials

            R.enable_contact(static=[Geom("plane", (), np.eye(3), [0.0, 0.0, 0.0], "table", "table")],
                             materials=Materials(dict(CUP_MATERIALS)))
        c = R.ctrl
        c.grip_mode, c.F_grip = "position", HAND_FORCE_CONT
        self.snap = WarpSnapshot(w.eng) if w.backend == "warp" else None
        if self.snap is None:
            raise RuntimeError("the coupled dent needs the Warp shell engine (state roll-back of the interface iteration)")
        self.arm.q, self.opening = R.q, R.s
        next_frame = [0.0]

        def frame(label, contact=False, F=0.0, s=0.0):
            self.arm.q, self.opening = R.q, R.s
            if contact:
                x = w.world_positions()
                return self.emit(label, w.t, F, self.F_cmd, s, True, x)
            return self.emit(label, None, 0.0, None, 0.0, False)

        def due(coupled):
            step = D["snap_robot_s"] if coupled else 1.0 / cc.FPS
            if self.robot_t + 1e-12 >= next_frame[0]:
                next_frame[0] = self.robot_t + step
                return True
            return False

        yield frame("Start")
        # ---- start, approach, settle (arm alone, fingers open in position mode)
        self.phase = "Start"
        for k in range(int(round(D["start_s"] / h))):
            self._arm_step(self._ref(q_start, s_d=s_open))
            if due(False):
                yield frame("Start")
        self.phase = "Approach"
        for k in range(int(round(T_app / h))):
            qq, qd, qdd = traj_app((k + 1) * h)
            self._arm_step(self._ref(qq, qd, qdd, s_d=s_open))
            if due(False):
                yield frame("Approach")
        self.phase = "Settle"
        for k in range(int(round(D["settle_s"] / h))):
            self._arm_step(self._ref(q_grasp, s_d=s_open))
            if due(False):
                yield frame("Settle")
        # ---- close (grasp mode, speed loop), coupled from couple_gap on
        ref_hold = self._ref(q_grasp, s_d=s_open)
        ph = dict(name="squeeze", direction=d.tolist(), kind="grasp", shell_t_start_ms=w.t * 1e3)
        self.phases.append(ph)
        ph_id = len(self.phases) - 1
        d0 = cm.R_BODY + 0.5 * cm.T_THIN + o["gap"]         # finger slide of the kinematic squeeze start (1 mm gap): travel 0
        c.grip_mode = "grasp"
        c.start_grasp()
        c.v_grip, c.F_grip = -D["close_speed"], D["close_force"]
        self.F_cmd = D["close_force"]
        self.phase = "Close"
        coupled = False
        t_couple0 = None
        wall0 = None
        Fmax = s_at_max = 0.0
        ke_max = 0.0
        pen_max = 0.0
        FLmax = FRmax = 0.0
        n_coupled = 0

        def coupled_step():
            nonlocal Fmax, s_at_max, ke_max, pen_max, FLmax, FRmax, n_coupled
            rec = self._coupled_step(self._cur_ref)
            n_coupled += 1
            if n_coupled % D["energy_every"] == 0:
                en = w.eng.energies()
                self._ke = en["kinetic"] / max(en["internal"] + en["hourglass"], 1e-30)
                if rec["f_sq"] > 0.1 * D["grasp_force"]:
                    ke_max = max(ke_max, self._ke)
            travel = d0 - R.s
            F = rec["f_sq"]
            if F > Fmax:
                Fmax, s_at_max = F, travel
            FLmax, FRmax = max(FLmax, rec["F_L"]), max(FRmax, rec["F_R"])
            for k_, v_ in (("t", self.t_shell_total + (w.t - t_couple0)), ("F", F), ("F_raw", F), ("F_lim", self.F_cmd), ("s", travel),
                           ("phase", ph_id), ("ke_int", self._ke)):
                self.log[k_].append(v_)
            return rec

        while c.grasp_state == "closing":
            self._cur_ref = ref_hold
            if not coupled and self.can_gap() <= D["couple_gap"]:
                coupled, t_couple0, wall0 = True, w.t, (w.wall_s, self.wall["arm"])
                self.events["coupled_t"] = self.robot_t
            if coupled:
                coupled_step()
            else:
                self._arm_step(ref_hold)
            if due(coupled):
                yield frame("Close", coupled, self.log["F"][-1] if coupled else 0.0, d0 - R.s)
            if self.robot_t > 20.0:
                raise RuntimeError("the fingers did not stall")
        if not coupled:
            raise RuntimeError("the fingers stalled before the shell was coupled")
        self.events["press_t"] = self.robot_t
        F0 = max(0.0, -float(R.tau[7]) / 2.0)    # the hand's own force at the switch (its drive force, not a measurement)
        self.events["press_force_N"] = F0
        self.events["press_travel_mm"] = (d0 - R.s) / MM
        Fg = D["grasp_force"]
        # ---- squeeze: force command ramp to the held force
        self.phase = "Squeeze"
        n_r = int(round(D["force_ramp_s"] / h))
        for k in range(n_r):
            self.F_cmd = F0 + (Fg - F0) * (k + 1) / n_r
            c.F_grip = self.F_cmd
            coupled_step()
            if due(True):
                yield frame("Squeeze", True, self.log["F"][-1], d0 - R.s)
        # ---- hold
        self.phase = "Hold"
        for k in range(int(round(D["hold_s"] / h))):
            coupled_step()
            if due(True):
                yield frame("Hold", True, self.log["F"][-1], d0 - R.s)
        xl = w.eng.positions()
        ph["loaded"] = w.deform(xl)
        ph["loaded"]["travel_mm"] = (d0 - R.s) / MM
        self.x_loaded = w.world_positions(xl)
        self.events["hold_end_t"] = self.robot_t
        # ---- unload: force command down to zero
        self.phase = "Release"
        n_u = int(round(D["unload_s"] / h))
        for k in range(n_u):
            self.F_cmd = Fg * (1.0 - (k + 1) / n_u)
            c.F_grip = self.F_cmd
            coupled_step()
            if due(True):
                yield frame("Release", True, self.log["F"][-1], d0 - R.s)
        # ---- open (position mode), then retreat; the shell stays coupled until the force has been zero for the kinematic
        # scenario's settle time (2 ms of shell time) and every hand body (fingers and palm) is decouple_clear from the can
        self.phase = "Open"
        c.grip_mode, c.F_grip = "position", HAND_FORCE_CONT
        self.F_cmd = 0.0
        s_a = R.s
        n_o = int(round(D["open_s"] / h))
        settle_needed = int(round(o["settle_ms"] * 1e-3 * self.S / h))   # the kinematic scenario's 2 ms of shell rest, in arm steps
        quiet = 0
        self.body_clear_log = []

        def finalize():
            xs = w.eng.positions()
            dur = w.t - t_couple0
            wall_c = (w.wall_s - wall0[0]) + (self.wall["arm"] - wall0[1])
            self.robot_t_coupled = n_coupled * h
            self.t_shell_total += dur
            ph.update(outcome="held at the 70 N continuous grasp force, unloaded and released",
                      Fmax_N=float(Fmax), Fmax_raw_chunk_N=float(Fmax), F_limit_at_max_N=float(Fg), F_limit_final_N=float(Fg),
                      F_limit_no_gravity_N=float(Fg), limit_joint=0, travel_at_max_mm=float(s_at_max / MM),
                      travel_peak_mm=float(max(self.log["s"]) / MM), shell_time_ms=float(dur * 1e3), robot_time_s=float(n_coupled * h),
                      wall_s=float(wall_c), steps=int(self.shell_steps), kin_over_int_max=float(ke_max),
                      hand_penetration_max_mm=float(w.penetration(xs) / MM),
                      self_interpenetration=float(cc.max_interpenetration(xs, w.m)), final=w.deform(xs),
                      F_left_max_N=float(FLmax), F_right_max_N=float(FRmax), finger_travel_loaded_mm=float(ph["loaded"]["travel_mm"]))
            self.last_x = w.world_positions(xs)

        def maybe_coupled(ref):
            """One arm step, coupled while the shell is coupled; returns True when this step decoupled it."""
            nonlocal coupled, quiet
            if not coupled:
                self._arm_step(ref)
                return False
            self._cur_ref = ref
            rec = coupled_step()
            quiet = quiet + 1 if (np.abs(rec["F"]).max() == 0.0 and np.abs(rec["Mo"]).max() == 0.0) else 0
            if quiet == settle_needed and "released" not in ph:
                # the kinematic scenario's "final": 2 ms of shell time after the contact force is zero (the weightless can
                # may drift afterwards, see the report of 2026-11-15 l; "final" is taken when the shell is decoupled)
                ph["released"] = w.deform(w.eng.positions())
                ph["released"]["robot_t"] = self.robot_t
            if quiet >= settle_needed and quiet % 10 == 0:
                xs = w.eng.positions()
                P = w.eng.body_positions()
                cl = [float(body_sdf(xs[::3], P[i], w._R[i], b.half, b.radius)[0].min()) for i, b in enumerate(w.m.bodies)]
                self.body_clear_log.append((self.robot_t, cl))
                if min(cl) >= D["decouple_clear"]:
                    coupled = False
                    self.events["decoupled_t"] = self.robot_t
                    self.events["decoupled_phase"] = self.phase
                    self.events["clearance_at_decouple_mm"] = [c_ / MM for c_ in cl]
                    finalize()
                    return True
            return False

        for k in range(n_o):
            x = (k + 1) / n_o
            s_d = s_a + (s_open - s_a) * smootherstep(x)
            sd_d = (s_open - s_a) * smootherstep_d(x) / D["open_s"]
            was = coupled
            maybe_coupled(self._ref(q_grasp, s_d=s_d, sd_d=sd_d))
            if due(was):
                yield frame("Open", coupled, self.log["F"][-1] if coupled else 0.0, d0 - R.s)
        self.opening = R.s
        self.phase = "Retreat"
        for k in range(int(round(T_ret / h))):
            qq, qd, qdd = traj_ret((k + 1) * h)
            was = coupled
            maybe_coupled(self._ref(qq, qd, qdd, s_d=s_open))
            if due(was):
                yield frame("Retreat", coupled, self.log["F"][-1] if coupled else 0.0, d0 - R.s)
        if coupled:
            raise RuntimeError("the hand did not clear the can by the end of the retreat")
        self.phase = "Done"
        for k in range(int(round(D["done_s"] / h))):
            self._arm_step(self._ref(Qr[-1], s_d=s_open))
            if due(False):
                yield frame("Done")
        self.done = True

    # ---------------------------------------------------------------- results
    def dyn_arrays(self) -> dict:
        L = self.dlog
        out = {k: np.asarray(v) for k, v in L.items() if k != "phase"}
        out["phase"] = np.asarray(L["phase"], dtype="U16")
        return out

    def dynamic_summary(self) -> dict:
        """Result fields of the dynamic arm: limits, torques, the hand's load, gripper, quasi-static checks, interface."""
        A = self.dyn_arrays()
        R, D, w = self.robot, self.D, self.world
        h = self.h
        ph = A["phase"]
        cpl = A["coupled"].astype(bool)
        tau = A["tau"]
        z, zd = A["z"], A["zd"]
        hold = ph == "Hold"
        sq = (ph == "Squeeze") | hold
        # torques
        tau_peak = np.abs(tau[:, :7]).max(axis=0)
        Qc = A["Q_can"][:, :7]
        tau_hold = tau[hold, :7].mean(axis=0)
        Qc_hold = Qc[hold].mean(axis=0)
        Qc_peak = np.abs(Qc).max(axis=0)
        # finger speed and acceleration (robot time), shell speed of the pads
        v_f = -zd[:, 7]
        a_f = np.gradient(zd[:, 7], h)
        cp = cpl & (A["f_sq"] > 0.5)
        vmax = float(np.abs(v_f[cp]).max(initial=0.0))
        amax_sq = float(np.abs(a_f[sq]).max(initial=0.0))
        # shell mass moving with the pads (nodes within 2 mm of a finger body at the end of the hold), apparent in robot time x S^2
        xl = self.x_loaded - w.origin
        m_c = 0.0
        try:
            Cb, Rb = self.body_poses(z[np.flatnonzero(hold)[-1]])
            near = np.zeros(len(xl), bool)
            for i in range(4):
                b = w.m.bodies[i]
                sd, _ = body_sdf(xl, Cb[i] - w.origin, Rb[i], b.half, b.radius)
                near |= sd < 2.0 * MM
            m_c = float(w.m.mass[near].sum())
        except Exception:  # noqa: BLE001
            pass
        m_app = self.S ** 2 * m_c
        res = {
            "model": "Featherstone Panda (DynamicPanda), computed torque at 1 kHz (wn 25 rad/s), torque 87/12 N m, torque rate "
                     "1000 N m/s, velocity guard; Moreau-Jean rigid contact (table, joint limits, self-collision): "
                     + str(bool(D["rigid_contact"])) + "; gripper: control.py grasp mode, force command ramp to the held "
                     "70 N per finger (Franka Hand continuous force; the 140 N datasheet maximum has no published duration)",
            "coupling": "per 1 ms arm step the shell advances h/S (S = time_scale; 1: no time scaling) with the hand bodies "
                        "moving to the arm's new pose; its mean contact wrench per body maps through the body Jacobians onto all "
                        "8 coordinates; interface iteration with shell roll-back and secant tangent in the squeeze direction; "
                        "for S > 1 the excess (1 - 1/S^2) of the can's momentum rate is removed from the net hand wrench",
            "settings": {k: v for k, v in D.items()},
            "time_scale_S": self.S, "shell_interval_s": h / self.S,
            "arm_dt_s": h, "steps_total": int(len(tau)), "coupled_steps": int(cpl.sum()), "events": self.events,
            "ik_error_max": float(self.ik_err_max),
            "franka_limits": robot_limits_summary(R),
            "limit_hits_steps": {k: v.tolist() for k, v in self.hits.items()},
            "tau_peak_Nm": tau_peak.tolist(), "tau_peak_over_limit": (tau_peak / PANDA_TAU_MAX).tolist(),
            "tau_hold_mean_Nm": tau_hold.tolist(), "can_load_on_joints_hold_mean_Nm": Qc_hold.tolist(),
            "can_load_on_joints_peak_abs_Nm": Qc_peak.tolist(),
            "gravity_torque_at_grasp_Nm": R.dyn.gravity_torque(np.r_[self.q_grasp, z[np.flatnonzero(hold)[-1], 7]])[:7].tolist(),
            "qd_peak_over_limit": (np.abs(zd[:, :7]).max(axis=0) / PANDA_QD_MAX).tolist(),
            "hand_net_force_from_can_hold_mean_N": A["F_hand"][hold].mean(axis=0).tolist(),
            "hand_net_force_from_can_peak_N": float(np.linalg.norm(A["F_hand"][cpl], axis=1).max(initial=0.0)),
            "hand_net_force_raw_peak_N": float(np.linalg.norm(A["F_hand_raw"][cpl], axis=1).max(initial=0.0)),
            "body_force_peak_N": dict(zip(("left_tip", "left_finger_body", "right_tip", "right_finger_body", "palm_housing"),
                                          A["F_bodies"][cpl].max(axis=0).tolist())) if cpl.any() else None,
            "body_force_hold_mean_N": dict(zip(("left_tip", "left_finger_body", "right_tip", "right_finger_body", "palm_housing"),
                                               A["F_bodies"][hold].mean(axis=0).tolist())) if hold.any() else None,
            "body_clearance_checks": [(t_, [c_ / MM for c_ in cl]) for t_, cl in getattr(self, "body_clear_log", [])][-5:],
            "finger_force_hold_mean_N": {"left": float(np.nanmean(A["F_L"][hold])), "right": float(np.nanmean(A["F_R"][hold])),
                                         "mean": float(np.nanmean(A["f_sq"][hold]))},
            "finger_force_hold_min_max_N": [float(np.nanmin(A["f_sq"][hold])), float(np.nanmax(A["f_sq"][hold]))],
            "finger_force_cmd_peak_N": float(A["F_cmd"].max()),
            "finger_speed_in_contact_max_m_s": vmax, "pad_speed_on_shell_max_m_s": vmax * self.S,
            "steps_pad_speed_above_validated_0p5_m_s": int((np.abs(v_f[cp]) * self.S > 0.5).sum()),
            "finger_speed_over_hand_limit_50mm_s": vmax / HAND_SPEED_MAX,
            "finger_accel_squeeze_hold_max_m_s2": amax_sq,
            "shell_mass_near_pads_kg": m_c, "apparent_mass_in_robot_time_kg": m_app,
            "inertial_force_bound_squeeze_hold_N": m_app * amax_sq,
            "interface_iterations_mean": float(np.nanmean(A["iters"][cpl])) if cpl.any() else 0.0,
            "interface_iterations_max": int(np.nanmax(A["iters"][cpl])) if cpl.any() else 0,
            "steps_with_iterations": int((A["iters"][cpl] > 1).sum()),
            "interface_residual_slide_max_N": float(np.nanmax(A["res_s"][cpl])) if cpl.any() else 0.0,
            "work_contact_on_arm_J": float(np.nansum(A["P_arm"])), "work_received_by_shell_J": float(np.nansum(A["P_shell"])),
            "work_mismatch_total_rel": float(np.nansum(np.abs(A["P_arm"] - A["P_shell"])) / max(np.nansum(np.abs(A["P_shell"])), 1e-300)),
            "shell_steps_coupled": int(self.shell_steps),
            "wall_arm_s": float(self.wall["arm"]), "wall_shell_s": float(w.wall_s),
            "rtf_physics_coupled_machine_loaded_not_a_timing": float(self.robot_t_coupled / max(w.wall_s + self.wall["arm"], 1e-9)),
            "note_tcp_speed": "joint-space torque control: Franka's 1.7 m/s Cartesian limit belongs to its Cartesian motion generator and does not apply",
        }
        # tracking of the hand
        e = [np.linalg.norm(self.arm.arm.kin.hand(zz[:7])[1] - self.arm.arm.kin.hand(qr)[1]) for zz, qr in zip(z[::5], A["q_ref"][::5])]
        res["hand_tracking_error_max_mm"] = 1e3 * float(np.max(e))
        hold5 = hold[::5]
        res["hand_tracking_error_hold_max_mm"] = 1e3 * float(np.max(np.asarray(e)[hold5])) if hold5.any() else None
        # force-travel monotonicity under force control (a snap-through shows as a fast finger run at a falling force)
        t_sq = cpl & (A["f_sq"] > 1.0) & ((ph == "Squeeze") | (ph == "Close"))
        res["squeeze_force_travel_monotone"] = bool(np.all(np.diff(np.maximum.accumulate(A["f_sq"][t_sq])) >= 0)) if t_sq.any() else None
        return res


def plot_dynamic(sim: DynamicDentSim, path, kin_log=None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False})
    A = sim.dyn_arrays()
    cpl = A["coupled"].astype(bool)
    t = A["t"]
    d0 = cm.R_BODY + 0.5 * cm.T_THIN + sim.o["gap"]
    trav = (d0 - A["z"][:, 7]) / MM
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    a = ax[0, 0]
    if kin_log is not None:
        sel = kin_log["phase"] == 0
        a.plot(kin_log["s"][sel] * 1e3, kin_log["F"][sel], color="#888888", lw=1.4, label="kinematic arm, admittance to 140 N")
    a.plot(trav[cpl], A["f_sq"][cpl], color="#0000FF", lw=1.6, label="dynamic arm, 70 N continuous")
    a.axhline(HAND_FORCE_CONT, color="#000000", ls="--", lw=1.0)
    a.set_xlabel("Travel of each finger from the 1 mm gap (mm)")
    a.set_ylabel("Squeeze force per finger (N)")
    a.legend(loc="upper left", fontsize=8)
    a = ax[0, 1]
    a.plot(t[cpl], A["f_sq"][cpl], color="#0000FF", lw=1.2, label="shell force per finger (mean)")
    a.plot(t[cpl], A["F_cmd"][cpl], color="#000000", lw=1.0, ls="--", label="force command")
    a.set_xlabel("Robot time (s)")
    a.set_ylabel("Force (N)")
    a.legend(fontsize=8)
    a = ax[1, 0]
    for j in range(7):
        a.plot(t, A["tau"][:, j] / PANDA_TAU_MAX[j], lw=1.0, label=f"J{j + 1}")
    a.set_xlabel("Robot time (s)")
    a.set_ylabel("Joint torque / limit")
    a.legend(ncol=4, fontsize=8)
    a = ax[1, 1]
    a.plot(t, -A["zd"][:, 7] * 1e3, color="#0000FF", lw=1.0)
    a.axhline(HAND_SPEED_MAX * 1e3, color="#000000", ls="--", lw=1.0)
    a.set_xlabel("Robot time (s)")
    a.set_ylabel("Finger closing speed (mm/s)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
