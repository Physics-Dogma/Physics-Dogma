"""The purifier task on the dynamic arm (opt-in ``--arm dynamic`` of ``examples/b_bluevua/bluevua.py``): the Panda presses the
start button of the RO purifier with our torque-controlled Featherstone Panda and rigid contact, instead of the kinematic
hand of :class:`~src.grasp.purifier_scene.PurifierSim` that is moved 4 mm into the button.

**Arm.** :class:`~src.robot.coupling.DynamicPanda` (7 joints and the coupled finger slide, computed-torque control at
1 kHz with Franka's torque, torque-rate and velocity limits of :mod:`src.robot.control`), Moreau-Jean rigid contact of
its collision geometry (:mod:`src.robot.panda_collision`) against the static geometry of the purifier's front
(:meth:`~src.robot.coupling.DynamicPanda.enable_contact`), joint position limits and self-collision. The fingers stay
closed (position mode of the gripper at the scene's 4 mm pad gap).

**Reference (1 kHz, within Franka's joint limits).** The scripted pad paths of the kinematic scene, straight lines with
the grasp rotation fixed, are parametrised by a path coordinate; the joints along a path come from the scene's IK
(:class:`~src.grasp.material_scene.ScriptedPanda`) at knots of the path coordinate and a C2 cubic spline through them,
so ``q(t) = q(u(t))``, ``qd = q' u_dot``, ``qdd = q'' u_dot^2 + q' u_ddot`` are exact derivatives (no finite differences).
Approach and retreat follow ``u(t)`` = the quintic smootherstep (rest to rest, zero acceleration at both ends).

**The press (guarded move).** The button's travel and spring are not known (no data), so the button is modelled as a rigid
face (its CAD front face) and the press as a force-guarded move, the usual way a torque-controlled arm presses a button:
the approach ends at rest ``d_pre`` in front of the first contact (from the collision geometry); the pad reference then
moves along the button's normal at ``v_guard`` (speed ramp over ``t_ramp``) until the measured press force has been above
``F_stop`` for ``debounce`` (the impact of the first touch is shorter and is not taken as the press); the reference then
stops (velocity ramp to zero over ``t_stop``) and is held until the scheduled end of the press; the retreat leaves from the
held reference. The press force is what the joint position controller's stiffness gives against the rigid face (no force
control): it rises at about ``K v_guard`` (``K = wn^2 m_eff``, about 2.7 kN/m along the normal at this pose) after the
touch. The press force the robot measures is the external wrench estimated from the joint torques (as Franka's
``O_F_ext_hat_K``: ``F = (J^T)^+ tau_ext`` with ``tau_ext`` the contact part of the measured joint torques; here the
generalised contact force of the step, i.e. a noise-free torque sensor); the true contact force (sum of the normal
impulses / h) is logged as well. The force threshold is a parameter of the robot program (stated), not a property of the
button: the button is taken as pressed when the guard is reached (it switches if its actuation force is below it).

**Pump.** The pump start stays time-scheduled at the end of the press phase, as in the kinematic scene: the water
physics does not depend on the arm. The summary says whether the guard was reached before that time.

**Clock.** The arm runs at its own 1 kHz torque period; the scene's control step is 1/24 s, so every control step
advances the arm by all whole 1 ms periods up to the step's end (the drawn arm state is at most 1 ms older than the
frame).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .material_scene import smoothstep5
from .purifier_scene import R_WORLD, T_WORLD, PurifierSim


@dataclass
class PressSettings:
    arm_dt: float = 1e-3        # [s] torque period (Franka FCI 1 kHz)
    d_pre: float = 0.0015       # [m] the approach ends at rest this far in front of the first contact (along the normal)
    v_guard: float = 0.005      # [m/s] guarded speed along the button normal
    t_ramp: float = 0.05        # [s] speed ramp of the guarded move (quintic in velocity)
    t_stop: float = 0.10        # [s] stop ramp when the guard triggers (0.02 s pulled the hand off the face for 10 ms)
    F_stop: float = 5.0         # [N] press force at which the guarded move stops (robot program parameter)
    debounce: float = 0.010     # [s] the force must stay above F_stop this long (rejects the impact of the touch)
    s_max: float = 0.006        # [m] guarded travel limit past the first contact: stop there and report a failed press
    n_knots: int = 161          # IK knots of the approach and retreat paths
    sleep_after: float = 0.5    # [s] after the retreat: the arm is no longer stepped once it is at rest (see advance_to)
    sleep_tol: float = 1e-9     # [rad], [rad/s] at rest: joint error to the (constant) reference and joint speeds below this
    ds_knot: float = 2.5e-4     # [m] IK knot spacing of the press line
    mu_pad: float = 0.5         # pad (elastomer) on the purifier's plastic: the pad value of the FEM grasps (assumed)
    mu_hard: float = 0.3        # finger housing on plastic (assumed, handbook order for plastic on plastic)


def _spline(x, Q):
    from scipy.interpolate import CubicSpline

    sp = CubicSpline(np.asarray(x, float), np.asarray(Q, float), axis=0)
    return sp, sp.derivative(1), sp.derivative(2)


def _quintic(x):
    """smootherstep, its first and second derivative at ``x`` in [0, 1] (clamped)."""
    x = min(max(float(x), 0.0), 1.0)
    return x ** 3 * (10 - 15 * x + 6 * x * x), 30 * x * x * (1 - x) ** 2, 60 * x * (1 - x) * (1 - 2 * x)


def _quintic_int(x):
    """Integral of smootherstep from 0 to ``x`` in [0, 1]."""
    x = min(max(float(x), 0.0), 1.0)
    return 2.5 * x ** 4 - 3 * x ** 5 + x ** 6


def _hull_cylinder(axis, c, r, h, delta=5e-4, n=48):
    """Geom (hull) of a cylinder of radius ``r`` and length ``h`` about ``c`` along the unit ``axis`` (world frame), edges
    rounded by ``delta`` (:func:`~src.robot.collision.hull_core`)."""
    from ..robot.collision import hull_core

    a = np.asarray(axis, float)
    u = np.cross(a, [0.0, 0.0, 1.0] if abs(a[2]) < 0.9 else [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    w = np.cross(a, u)
    ang = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    ring = r * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * w)
    V = np.concatenate([ring - 0.5 * h * a, ring + 0.5 * h * a])
    Vc, nrm = hull_core(V, delta)
    return Vc, nrm


def purifier_front_geoms(cad: dict):
    """Static geometry (world frame, :class:`~src.robot.collision.Geom`) of the purifier's front that the hand can reach, from
    the CAD numbers of ``examples/b_bluevua/cad/make_jar_cad.py``: the round start button (cylinder r 8 mm, 4 mm proud of the
    panel), the oblong button above it (capsule), the display ring (its convex hull, a disc of r 33 mm, 10 mm proud), the
    quick-guide panel (1.5 mm proud), the front panel left of the recess and the overhang above the recess (housing
    boxes). The tray and the carafe (low, right of the recess) are out of the arm's reach in this task and not included."""
    from ..robot.collision import Geom

    m = cad["machine_m"]
    W, H, p, rx0, rt, top = m["W"], m["H"], m["panel"], m["recess_x0"], m["recess_top"], m["top"]
    cx = 0.5 * (p + rx0)

    def w(x):   # CAD point -> world
        return R_WORLD @ np.asarray(x, float) + T_WORLD

    ax_y = R_WORLD @ np.array([0.0, 1.0, 0.0])      # the CAD y axis (into the machine) in the world: +x
    out = []
    Vc, nrm = _hull_cylinder(ax_y, np.zeros(3), 0.008, 0.004)
    out.append(Geom("hull", (5e-4,), np.eye(3), w([cx, -0.002, 0.266]), "button", "start_button", verts=Vc, normals=nrm))
    Vc, nrm = _hull_cylinder(ax_y, np.zeros(3), 0.033, 0.010)
    out.append(Geom("hull", (5e-4,), np.eye(3), w([cx, -0.005, 0.330]), "housing", "display_ring", verts=Vc, normals=nrm))
    Rc = np.eye(3)                                    # capsule axis (local z) along the CAD x axis (world -y)
    a = R_WORLD @ np.array([1.0, 0.0, 0.0])
    Rc = np.column_stack([np.cross(a, [0.0, 0.0, 1.0]) / np.linalg.norm(np.cross(a, [0.0, 0.0, 1.0])), [0.0, 0.0, 1.0], a])
    Rc[:, 0] = np.cross(Rc[:, 1], Rc[:, 2])
    out.append(Geom("capsule", (0.011, 0.0045), Rc, w([cx, -0.002, 0.286]), "housing", "oblong_button"))

    def box(x0, x1, y0, y1, z0, z1, name):
        c = w([0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)])
        hw = np.abs(R_WORLD @ np.array([0.5 * (x1 - x0), 0.5 * (y1 - y0), 0.5 * (z1 - z0)]))
        return Geom("box", tuple(hw), np.eye(3), c, "housing", name)

    out.append(box(0.012, rx0 - 0.010, -0.0015, 0.0, 0.050, 0.235, "guide_panel"))
    out.append(box(0.0, rx0, 0.0, 0.05, 0.0, H, "front_panel"))           # front panel column (5 cm deep is enough)
    out.append(box(rx0, W, 0.0, 0.05, rt, H, "overhang"))                 # above the recess
    out.append(Geom("plane", (), np.eye(3), [0.0, 0.0, 0.0], "table", "table"))
    del top
    return out


class PurifierPressArm:
    """The dynamic Panda of the purifier task (see the module docstring). ``planner``: the scene's
    :class:`~src.grasp.material_scene.ScriptedPanda` at the start pose (it provides the IK and the pad geometry);
    ``p_away``, ``p_touch``, ``R``: the scene's pad points and grasp rotation; ``times``: ``(t_idle_end, t_approach_end,
    t_press_end, t_retreat_end)``."""

    def __init__(self, planner, cad: dict, p_away, p_touch, R, times, settings: PressSettings | None = None,
                 n_press=np.array([1.0, 0.0, 0.0])) -> None:
        from ..robot.coupling import DynamicPanda
        from ..robot.nonsmooth import Materials
        from .dynamic_carry import K_PAD_POINT

        self.cfg = c = settings or PressSettings()
        self.planner = planner
        self.R = np.asarray(R, float)
        self.n = np.asarray(n_press, float) / np.linalg.norm(n_press)
        self.t1, self.t2, self.t3, self.t4 = (float(x) for x in times)
        self.p_away, self.p_touch = np.asarray(p_away, float), np.asarray(p_touch, float)
        q0, s0 = planner.q.copy(), planner.finger_joint
        self.s_hold = float(s0)
        self.robot = R_ = DynamicPanda(q0, s0, dt=c.arm_dt, pad_center_local=planner.pads.center_local)
        R_.ctrl.grip_mode = "position"
        self.static = purifier_front_geoms(cad)
        mats = {("button", "pad"): (c.mu_pad, 0.0, K_PAD_POINT), ("button", "arm"): (c.mu_hard, 0.0),
                ("housing", "pad"): (c.mu_pad, 0.0, K_PAD_POINT), ("housing", "arm"): (c.mu_hard, 0.0),
                ("table", "arm"): (0.4, 0.0), ("table", "pad"): (0.4, 0.0, K_PAD_POINT)}
        self.materials = mats
        self.world = R_.enable_contact(static=self.static, materials=Materials(dict(mats)))
        self.k = 0
        self.t_sleep = None
        # ---------------------------------------------------------------- the paths and their joint splines
        self.p_c = self._first_contact()                 # pad point at the first touch along the press line
        self.p_pre = self.p_c - c.d_pre * self.n
        self._app = self._path_spline(self.p_away, self.p_pre, q0)
        q_pre = self._app[0](1.0)
        s = np.arange(-c.d_pre, c.s_max + 0.5 * c.ds_knot, c.ds_knot)
        Q, q = [], q_pre.copy()
        for si in s:
            q = self._ik(self.p_c + si * self.n, q)
            Q.append(q)
        Q[0] = q_pre
        self._line = _spline(s, np.asarray(Q))
        self.s_lo, self.s_hi = float(s[0]), float(s[-1])
        # ---------------------------------------------------------------- guarded move state
        self.gs = {"mode": "idle", "s": -c.d_pre, "v": 0.0, "a": 0.0, "t_mode": 0.0, "above": 0.0}
        self.events = {"t_first_contact": None, "t_guard": None, "s_guard": None, "s_hold": None, "F_est_at_guard": None,
                       "travel_limit": False, "t_press_start": self.t2}
        self._ret = None
        self.last_force = {"F_est": np.zeros(3), "F_true": np.zeros(3), "Fn_button": 0.0, "Fn_other": 0.0}
        self.log = {k: [] for k in ("t", "q_ref", "z", "zd", "tau", "p_ref", "p_pad", "s_ref", "Fn_button", "Fn_other",
                                    "F_true", "F_est", "n_contacts", "residual", "pen", "limit_impulse")}
        self.hits = {"rate": np.zeros(7, int), "velocity_guard": np.zeros(7, int), "torque": np.zeros(7, int)}
        self.wall = 0.0

    # ------------------------------------------------------------ queries of the scene (actual state)
    @property
    def q(self) -> np.ndarray:
        return self.robot.q

    @property
    def finger_joint(self) -> float:
        return float(self.robot.z[7])

    def track(self, p, R) -> None:
        """The kinematic scene's per-step IK call: the dynamic arm is advanced by :meth:`advance_to` instead."""

    def pad_point(self, z=None) -> np.ndarray:
        """Pad midpoint of the actual state (the mean of the two pad centres, the scene's scripted point)."""
        return self.robot.pad_centers(z).mean(axis=0)

    # ------------------------------------------------------------ planning helpers
    def _ik(self, p, q):
        pl = self.planner
        pl.q = np.asarray(q, float).copy()
        pl.track(p, self.R)
        return pl.q.copy()

    def _path_spline(self, pa, pb, qa):
        u = np.linspace(0.0, 1.0, self.cfg.n_knots)
        Q, q = [np.asarray(qa, float).copy()], np.asarray(qa, float).copy()
        for ui in u[1:]:
            q = self._ik(pa + ui * (pb - pa), q)
            Q.append(q)
        return _spline(u, np.asarray(Q))

    def _first_contact(self) -> np.ndarray:
        """Pad point on the press line through ``p_touch`` (along ``n``) where the arm's collision geometry first touches the
        start button (bisection on the narrow-phase gap; the gap to every static geom must be open there)."""
        W = self.world
        b = [i for i, (ka, _, ga, kb, _, _) in enumerate(W.pairs) if ka == "s" and ga.name == "start_button" and kb == "a"]

        def gap(x):
            q = self._ik(self.p_touch + x * self.n, self.planner.q)
            z = np.concatenate([q, [self.s_hold]])
            cands, _ = W.detect(z, [], margin=0.05, pairs=np.asarray(b))
            return min([ct.g for _, ct in cands], default=np.inf)

        self.planner.q = self.planner.q.copy()
        q_save = self.planner.q.copy()
        self._ik(self.p_touch, self.planner.q)
        lo, hi = -0.03, 0.01
        if not (gap(lo) > 0.0 > gap(hi)):
            raise RuntimeError("the press line does not cross the start button")
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if gap(mid) > 0.0:
                lo = mid
            else:
                hi = mid
        self.planner.q = q_save
        self.touch_offset = float(lo)          # [m] first contact relative to the scene's p_touch along n
        return self.p_touch + lo * self.n

    # ------------------------------------------------------------ the reference
    def _guard_update(self, t: float, trigger: bool = False) -> None:
        """Advance the 1D guarded motion ``s(t)`` (position along the normal from the first-contact point) to time ``t``;
        ``trigger``: the guard fired, the stop ramp starts at ``t`` from the motion's state at ``t``."""
        c, g = self.cfg, self.gs
        h = c.arm_dt
        if g["mode"] == "idle" and t >= self.t2 - 1e-12:
            g.update(mode="ramp", t_mode=self.t2, s0=g["s"])
        if g["mode"] == "ramp":
            x = (t - g["t_mode"]) / c.t_ramp
            if x >= 1.0:
                g.update(mode="cruise", t_mode=g["t_mode"] + c.t_ramp, s0=g["s0"] + c.v_guard * c.t_ramp * _quintic_int(1.0))
            else:
                f, f1, _ = _quintic(x)
                g.update(s=g["s0"] + c.v_guard * c.t_ramp * _quintic_int(x), v=c.v_guard * f, a=c.v_guard * f1 / c.t_ramp)
        if g["mode"] == "cruise":
            g.update(s=g["s0"] + c.v_guard * (t - g["t_mode"]), v=c.v_guard, a=0.0)
            if g["s"] >= c.s_max - c.v_guard * c.t_stop:   # travel limit: stop (failed press)
                self.events["travel_limit"] = True
                g.update(mode="stop", t_mode=t, s0=g["s"], v_stop=c.v_guard)
        if trigger and g["mode"] in ("ramp", "cruise"):
            self.events["s_guard"] = g["s"]
            if g["mode"] == "ramp":      # (not expected: the guard fires during the speed ramp) stop from that speed
                c_v = g["v"]
            else:
                c_v = c.v_guard
            g.update(mode="stop", t_mode=t, s0=g["s"], v_stop=c_v)
        if g["mode"] == "stop":
            x = (t - g["t_mode"]) / c.t_stop
            v0 = g["v_stop"]
            if x >= 1.0:
                s_end = g["s0"] + v0 * c.t_stop * (1.0 - _quintic_int(1.0))
                g.update(mode="hold", s=s_end, v=0.0, a=0.0)
                self.events["s_hold"] = s_end
            else:
                f, f1, _ = _quintic(x)
                g.update(s=g["s0"] + v0 * c.t_stop * (x - _quintic_int(x)), v=v0 * (1.0 - f), a=-v0 * f1 / c.t_stop)
        if g["mode"] == "hold":
            g.update(v=0.0, a=0.0)

    def _sense(self, t: float) -> bool:
        """The guard: the press force measured in the last period (the robot sees it one period later); True when the
        force has stayed above ``F_stop`` for the debounce time."""
        c, g = self.cfg, self.gs
        F = float(-self.n @ self.last_force["F_est"])      # the force on the hand against the press direction
        if g["mode"] in ("ramp", "cruise"):
            g["above"] = g["above"] + c.arm_dt if F >= c.F_stop else 0.0
            if g["above"] >= c.debounce - 1e-12:
                self.events.update(t_guard=t, F_est_at_guard=F)
                return True
        return False

    def reference(self, t: float):
        """``(q_d, qd_d, qdd_d, s_d, sd_d)`` and the reference pad point at time ``t``."""
        c = self.cfg
        if t < self.t1:
            q, qd, qdd = self._app[0](0.0), np.zeros(7), np.zeros(7)
            p = self.p_away
        elif t < self.t2:
            T = self.t2 - self.t1
            u, u1, u2 = _quintic((t - self.t1) / T)
            u1, u2 = u1 / T, u2 / (T * T)
            sp, d1, d2 = self._app
            q, qd, qdd = sp(u), d1(u) * u1, d2(u) * u1 * u1 + d1(u) * u2
            p = self.p_away + u * (self.p_pre - self.p_away)
        elif t < self.t3:
            self._guard_update(t, self._sense(t))
            g = self.gs
            s = min(max(g["s"], self.s_lo), self.s_hi)
            sp, d1, d2 = self._line
            q, qd, qdd = sp(s), d1(s) * g["v"], d2(s) * g["v"] ** 2 + d1(s) * g["a"]
            p = self.p_c + s * self.n
        else:
            if self._ret is None:
                g = self.gs
                if g["mode"] != "hold":            # the scheduled press end came first: stop where the reference is
                    self.events["s_hold"] = g["s"]
                s = min(max(g["s"], self.s_lo), self.s_hi)
                self._p_hold = self.p_c + s * self.n
                self._ret = self._path_spline(self._p_hold, self.p_away, self._line[0](s))
            T = self.t4 - self.t3
            u, u1, u2 = _quintic((t - self.t3) / T)
            u1, u2 = u1 / T, u2 / (T * T)
            sp, d1, d2 = self._ret
            q, qd, qdd = sp(u), d1(u) * u1, d2(u) * u1 * u1 + d1(u) * u2
            p = self._p_hold + u * (self.p_away - self._p_hold)
        s_ref = self.gs["s"]
        del c
        return (np.asarray(q, float), np.asarray(qd, float), np.asarray(qdd, float), self.s_hold, 0.0), p, s_ref

    # ------------------------------------------------------------ stepping
    def step(self) -> None:
        """One torque period."""
        from ..robot.collision import tangent_basis

        R, W = self.robot, self.world
        h = self.cfg.arm_dt
        t = self.k * h
        ref, p_ref, s_ref = self.reference(t)
        tau, M, hh = R.control(ref)
        z1, zd1 = R.advance(tau, M, hh)
        R.commit(z1, zd1, tau)
        res = R.last
        self.k += 1
        # contact forces of the step: on the arm (static geom A, arm geom B: the impulse acts on B as D^T P)
        F_true, fn_b, fn_o, n_c = np.zeros(3), 0.0, 0.0, 0
        tau_lim = np.zeros(8)
        pen = 0.0
        if res is not None:
            for ct in res.contacts:
                ka, _, ga, kb, _, _ = W.pairs[ct["pair"]]
                if not (ka == "s" and kb == "a"):
                    continue
                n_ = np.asarray(ct["n"], float)
                t1, t2 = tangent_basis(n_)
                F_true += (ct["P"][0] * n_ + ct["P"][1] * t1 + ct["P"][2] * t2) / h
                if ga.name == "start_button":
                    fn_b += ct["P"][0] / h
                else:
                    fn_o += ct["P"][0] / h
                n_c += 1
                pen = max(pen, -float(ct["g0"]))
            for lm in res.limits:
                tau_lim[lm["coord"]] += (1.0 if lm["side"] < 0 else -1.0) * lm["P"] / h
            tau_c = (res.impulse_gen / h if res.impulse_gen is not None and len(res.impulse_gen) else np.zeros(8)) - tau_lim
        else:
            tau_c = np.zeros(8)
        # external wrench estimate from the joint torques (7 arm joints), F = (J^T)^+ tau_ext, at the pad point
        if np.any(tau_c[:7]):
            Jv, Jw = R.dyn.point_jacobian(R.z, "hand", self.pad_point())
            J = np.vstack([Jv[:, :7], Jw[:, :7]])
            wrench = np.linalg.lstsq(J.T, tau_c[:7], rcond=None)[0]
            F_est = wrench[:3]
        else:
            F_est = np.zeros(3)
        self.last_force = {"F_est": F_est, "F_true": F_true, "Fn_button": fn_b, "Fn_other": fn_o}
        if fn_b > 0.0 and self.events["t_first_contact"] is None:
            self.events["t_first_contact"] = t + h
        c = R.ctrl
        self.hits["rate"] += c.rate_limited
        self.hits["velocity_guard"] += c.vel_guard
        self.hits["torque"] += c.saturated
        L = self.log
        L["t"].append(t + h)
        L["q_ref"].append(ref[0])
        L["z"].append(R.z.copy())
        L["zd"].append(R.zd.copy())
        L["tau"].append(tau[:7].copy())
        L["p_ref"].append(np.asarray(p_ref, float))
        L["p_pad"].append(self.pad_point())
        L["s_ref"].append(float(s_ref))
        L["Fn_button"].append(fn_b)
        L["Fn_other"].append(fn_o)
        L["F_true"].append(F_true)
        L["F_est"].append(F_est)
        L["n_contacts"].append(n_c)
        L["residual"].append(float(res.residual) if res is not None else 0.0)
        L["pen"].append(pen)
        L["limit_impulse"].append(float(np.abs(tau_lim).max()))

    def advance_to(self, t_end: float) -> None:
        """All whole torque periods up to ``t_end``."""
        tw = time.perf_counter()
        c = self.cfg
        h = c.arm_dt
        while (self.k + 1) * h <= t_end + 1e-9:
            if self.t_sleep is not None:
                self.k = int(np.floor((t_end + 1e-9) / h))
                break
            self.step()
            # at rest after the retreat (constant reference, no contact, joint error and speeds at round-off level): the
            # controlled arm is at its equilibrium, a fixed point of the time-invariant closed loop (tau = g(q) exactly,
            # the computed-torque law with the plant's own model); its state does not change, so it is not stepped further
            # (body deactivation, as in rigid-body engines)
            t = self.k * h
            if t > self.t4 + c.sleep_after and self.last_force["Fn_button"] == 0.0 and self.last_force["Fn_other"] == 0.0:
                R = self.robot
                if (np.abs(R.zd).max() < c.sleep_tol and np.abs(self.log["q_ref"][-1] - R.z[:7]).max() < c.sleep_tol
                        and abs(R.z[7] - self.s_hold) < c.sleep_tol):
                    self.t_sleep = t
        self.wall += time.perf_counter() - tw

    # ------------------------------------------------------------ result
    def summary(self, t_pump: float) -> dict:
        from ..robot.control import PANDA_QD_MAX, PANDA_TAU_MAX
        from ..robot.franka_limits import HAND_FORCE_CONT, robot_limits_summary

        c = self.cfg
        L = {k: np.asarray(v) for k, v in self.log.items()}
        t = L["t"]
        z = L["z"]
        e_q = np.abs(L["q_ref"] - z[:, :7]).max(axis=1)
        e_p = np.linalg.norm(L["p_ref"] - L["p_pad"], axis=1)
        tf = self.events["t_first_contact"]
        tg = self.events["t_guard"]
        seg = {"idle": t <= self.t1, "approach": (t > self.t1) & (t <= self.t2),
               "press_free": (t > self.t2) & (t <= (tf if tf is not None else self.t3)),
               "press_contact": (t > (tf if tf is not None else self.t3)) & (t <= self.t3),
               "retreat": (t > self.t3) & (t <= self.t4), "rest": t > self.t4}
        track = {k: {"q_err_max_rad": float(e_q[m].max()), "pad_err_max_mm": 1e3 * float(e_p[m].max()),
                     "pad_err_rms_mm": 1e3 * float(np.sqrt(np.mean(e_p[m] ** 2)))} for k, m in seg.items() if m.any()}
        Fb = L["Fn_button"]
        Fest = -(L["F_est"] @ self.n)
        Fo = L["Fn_other"]
        F_all = np.linalg.norm(L["F_true"], axis=1)
        # the impact of the first touch: the first contact period and the impulse of the contact while the force is above
        # the quasi-static level (the force falls back after the touch, then rises with the reference)
        impact = None
        if tf is not None:      # the first touch: the first contact episode (until the contact first opens)
            i0 = int(np.argmax(Fb > 0.0))
            j = i0
            while j + 1 < len(Fb) and Fb[j + 1] > 0.0:
                j += 1
            pre = (t >= tf) & (t <= (tg if tg is not None else self.t3))
            opens = int(np.sum((Fb[1:] == 0.0) & (Fb[:-1] > 0.0) & pre[1:]))
            hold_m = (t > (tg if tg is not None else self.t3)) & (t <= self.t3)
            impact = {"t_s": float(t[i0]), "first_episode_s": float((j - i0 + 1) * c.arm_dt),
                      "first_episode_impulse_Ns": float(Fb[i0:j + 1].sum() * c.arm_dt),
                      "first_episode_peak_N": float(Fb[i0:j + 1].max()),
                      "contact_openings_before_guard": opens,
                      "contact_openings_after_guard": int(np.sum((Fb[1:] == 0.0) & (Fb[:-1] > 0.0) & hold_m[1:])),
                      "approach_speed_mm_s": 1e3 * float(np.linalg.norm(
                          (L["p_pad"][i0 - 1] - L["p_pad"][i0 - 2]) / c.arm_dt)) if i0 >= 2 else None}
        hold = (t > (tg + c.t_stop + 0.05 if tg is not None else self.t3)) & (t <= self.t3)
        Mp = (t > self.t2) & (t <= self.t3 + 0.2)
        tau_peak = np.abs(L["tau"]).max(axis=0)
        press = {
            "model": "rigid button face (CAD front face of the round start button), Moreau-Jean contact of the Panda's "
                     "collision geometry; force-guarded press: reference along the button normal at v_guard until the "
                     "measured press force stays above F_stop for the debounce time, then stop and hold until the "
                     "scheduled end of the press; no force control (the force is the joint controller's stiffness "
                     "against the face)",
            "settings": {k: getattr(c, k) for k in c.__dataclass_fields__},
            "first_contact_offset_from_scene_touch_point_mm": 1e3 * self.touch_offset,
            "t_press_start_s": self.t2, "t_first_contact_s": tf, "t_guard_s": tg,
            "t_scheduled_press_end_pump_on_s": t_pump,
            "guard_reached_before_pump": bool(tg is not None and tg < t_pump and not self.events["travel_limit"]),
            "travel_limit_hit": bool(self.events["travel_limit"]),
            "s_guard_mm": None if self.events["s_guard"] is None else 1e3 * self.events["s_guard"],
            "s_hold_mm": None if self.events["s_hold"] is None else 1e3 * self.events["s_hold"],
            "F_est_at_guard_N": self.events["F_est_at_guard"],
            "hold_force_true_mean_N": float(Fb[hold].mean()) if hold.any() else None,
            "hold_force_est_mean_N": float(Fest[hold].mean()) if hold.any() else None,
            "contact_duration_s": float(((Fb > 0) & (t <= self.t3 + 0.2)).sum() * c.arm_dt),
            "peak_contact_force_button_N": float(Fb.max()), "peak_contact_force_other_geoms_N": float(Fo.max()),
            "peak_contact_force_any_N": float(F_all.max()),
            "peak_force_est_N": float(np.abs(Fest).max()),
            "peak_quasi_static_force_N": float(Fb[(t > (tf + 0.02 if tf is not None else self.t3)) & (t <= self.t3)].max())
            if tf is not None and ((t > tf + 0.02) & (t <= self.t3)).any() else None,
            "est_vs_true_max_abs_diff_N": float(np.abs(Fest + L["F_true"] @ self.n)[Mp].max()) if Mp.any() else None,
            "hold_force_true_along_normal_mean_N": float(-(L["F_true"] @ self.n)[hold].mean()) if hold.any() else None,
            "impact": impact, "hand_force_limit_continuous_N": HAND_FORCE_CONT,
            "peak_contact_force_over_70N": float(F_all.max() / HAND_FORCE_CONT),
            "max_penetration_at_step_start_mm": 1e3 * float(L["pen"].max()),
            "velocity_residual_max": float(L["residual"].max()),
            "joint_limit_impulse_max_Nm": float(L["limit_impulse"].max()),
        }
        lim = robot_limits_summary(self.robot)
        return {"arm_dt": c.arm_dt, "controller": self.robot.ctrl.mode, "wn_rad_s": float(np.max(self.robot.ctrl.wn)),
                "static_geoms": [g.name for g in self.static], "materials": {f"{a}-{b}": v for (a, b), v in self.materials.items()},
                "press": press, "tracking": track,
                "q_err_max_rad": float(e_q.max()), "pad_err_max_free_motion_mm": 1e3 * float(e_p[~(Mp)].max()),
                "tau_peak_Nm": tau_peak.tolist(), "tau_peak_over_limit": (tau_peak / PANDA_TAU_MAX).tolist(),
                "qd_peak_over_limit": (np.abs(L["zd"][:, :7]).max(axis=0) / PANDA_QD_MAX).tolist(),
                "limit_hits_periods": {k: v.tolist() for k, v in self.hits.items()},
                "franka_limits": lim, "periods": int(self.k), "periods_stepped": int(len(self.log["t"])),
                "t_at_rest_not_stepped_after_s": self.t_sleep, "wall_arm_s": float(self.wall),
                "contact_stats": {"active_steps": int(self.world.stats["active_steps"]),
                                  "fallback": int(self.world.stats.get("fallback", 0))}}

    def press_log(self) -> dict:
        """The 1 kHz log of the press window (for ``press_log.npz``)."""
        L = {k: np.asarray(v) for k, v in self.log.items()}
        m = (L["t"] >= self.t1) & (L["t"] <= self.t4 + 0.5)
        return {k: v[m] for k, v in L.items()}


class DynamicPurifierSim(PurifierSim):
    """:class:`~src.grasp.purifier_scene.PurifierSim` with the dynamic arm (see the module docstring). The water, the pump
    schedule and the drawing are those of the base class; ``self.robot`` is the :class:`PurifierPressArm`."""

    arm_mode = "dynamic"

    def __init__(self, settings=None, press: PressSettings | None = None) -> None:
        self._press_settings = press
        super().__init__(settings)
        self.log["wall_arm_s"] = [0.0]

    def _arm_setup(self) -> None:
        super()._arm_setup()                     # the scene's pad points and the kinematic planner at the start pose
        s = self.settings
        t1 = s.idle_s
        times = (t1, t1 + s.approach_s, t1 + s.approach_s + s.press_s, t1 + s.approach_s + s.press_s + s.retreat_s)
        self.planner = self.robot
        self.robot = PurifierPressArm(self.planner, self.cad, self.p_away, self.p_touch, self.R_grasp, times,
                                      self._press_settings)

    def step(self) -> None:
        if self.done:
            return
        tw = time.perf_counter()
        self.robot.advance_to(self.t + self.dt)
        w_arm = time.perf_counter() - tw
        super().step()                           # the base step's robot.track is a no-op here
        self.log["wall_s"][-1] += w_arm          # the arm is physics too
        self.log["wall_arm_s"].append(w_arm)

    def success(self) -> bool:
        ok = super().success()
        ev = self.robot.events
        return ok and ev["t_guard"] is not None and ev["t_guard"] < self.t_pump and not ev["travel_limit"]


def press_arm_only(settings=None, press: PressSettings | None = None) -> PurifierPressArm:
    """The :class:`PurifierPressArm` of the scene without the lattices (tests, checks): the scene's pad points from
    :meth:`PurifierSim._arm_setup` on the CAD numbers."""
    import json

    from .purifier_scene import CAD_DIR, PurifierSettings

    sim = PurifierSim.__new__(PurifierSim)
    sim.settings = s = settings or PurifierSettings()
    sim.cad = json.loads((CAD_DIR / "jar_cad.json").read_text())
    PurifierSim._arm_setup(sim)
    t1 = s.idle_s
    times = (t1, t1 + s.approach_s, t1 + s.approach_s + s.press_s, t1 + s.approach_s + s.press_s + s.retreat_s)
    return PurifierPressArm(sim.robot, sim.cad, sim.p_away, sim.p_touch, sim.R_grasp, times, press)
