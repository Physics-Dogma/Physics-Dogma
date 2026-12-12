"""Native (C++) floating-base kernels of the orbit ping-pong: the planner's base prediction, IK and segment checks and
the RK4 step of the free-floating Panda, in the extension module ``src/robot/_fbase_native`` (``cpp/floating_base/fbase.cpp``,
built by ``scripts/build/build_fbase_native.py``).

What runs natively (one call per use, the whole loop inside):

* :func:`paddle_joints`: :meth:`~src.grasp.space_pingpong_dynamic.DynamicSpacePingPong._paddle_joints` on the free base
  (base pose predicted along the planned path by RK2 on SE(3) from the robot momentum, the IK in the predicted base frame,
  the fixed-point / Gauss-Newton loop with the generalised Jacobian, the candidate's move segment);
* :func:`ik`: :meth:`~src.grasp.space_pingpong_scene.Paddle.ik` (5-DoF IK of the blade, forward-difference Jacobian of
  :class:`~src.robot.panda.PandaArm`);
* :func:`candidate`: the quintic coefficients and the limit checks of :meth:`~src.grasp.space_pingpong_scene.Quintic.candidate`
  (:func:`~src.grasp.space_pingpong_scene.segment_limits` on the 0.5 ms grid, the stop segment lengthened by 25 % steps);
* :func:`step_rk4`: :meth:`~src.robot.floating_base.FloatingBaseBody.step_rk4` (forward dynamics by CRBA + Cholesky with the
  floating RNEA bias of :mod:`src.robot.floating_base_kernels`);
* :func:`momentum`: :meth:`~src.robot.floating_base.FloatingBaseBody.momentum` (the robot's linear and angular momentum, the
  planner's input and the impulse-balance log);
* :func:`rail_run` / :func:`rail_run_flex`: the whole time loop of the rail vehicle of ``scripts/mechanics/run_rail_joint_vibration.py`` (wheel-rail
  Hertz contact, track masses, :meth:`~src.robot.floating_base.FloatingBaseBody.step` with the joint springs implicit).

The Python code stays the reference and the fallback (``RSIM_FBASE_NATIVE=0``, or the module not built). Same algorithms,
tolerances, iteration limits and step sizes; the C++ follows the Python / numba expressions operation by operation, but the
dense solves use Eigen (LU, Cholesky, Jacobi SVD) where NumPy calls LAPACK, and NumPy's BLAS and SIMD functions round the
last bit their own way: the two paths agree to round-off (``tests/test_floating_base_native.py``).
"""

from __future__ import annotations

import os

import numpy as np

try:  # the compiled module is optional
    from . import _fbase_native as _ext
except ImportError:  # pragma: no cover - depends on the build
    _ext = None

ENV = "RSIM_FBASE_NATIVE"


def available() -> bool:
    """True if the compiled module could be imported."""
    return _ext is not None


def enabled() -> bool:
    """Module available and not switched off by ``RSIM_FBASE_NATIVE=0``."""
    return _ext is not None and os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def _f(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=float)


# ----------------------------------------------------------------------------- model objects (cached on the Python objects)
def model(fb):
    """The native copy of a :class:`~src.robot.floating_base.FloatingBaseBody` (tree, base inertia, coupling ``G``, damping,
    the hand's attachment), made once per body."""
    m = fb.__dict__.get("_fbase_native_model")
    if m is None:
        t = fb.tree
        host, Ra, pa = t.attach["hand"] if "hand" in t.attach else (0, np.eye(3), np.zeros(3))  # no hand: unused
        m = _ext.Model(np.ascontiguousarray(t.parent, np.int64), np.ascontiguousarray(t.jtype, np.int64), _f(t.axis),
                       _f(t.R_tree), _f(t.p_tree), _f(t.I6), _f(t.armature), _f(fb.I0), _f(fb.G), _f(t.gravity), _f(fb.D),
                       int(host), _f(Ra), _f(pa))
        m.set_mass_props(_f(t.mass), _f(t.com), float(fb.base_inertial[0]), _f(fb.base_inertial[1]), float(fb.mass_total))
        fb.__dict__["_fbase_native_model"] = m
    return m


def paddle(pad):
    """The native copy of a :class:`~src.grasp.space_pingpong_scene.Paddle` (the arm chain of
    :class:`~src.robot.panda.PandaKinematics`, the end-effector offset, joint ranges, Q_PREF)."""
    P = pad.__dict__.get("_fbase_native_paddle")
    if P is None:
        from .panda import R_HAND_EE

        arm = pad.arm
        kin = arm.kin
        Rs, ps, axes, slots = [], [], [], []
        for i in kin._chain:
            b = kin.model.bodies[i]
            Rs.append(np.asarray(b.R, float))
            ps.append(b.pos + (kin.base if b.parent < 0 else 0.0))
            js = kin._jidx[i]
            if len(js) > 1:
                raise ValueError("native paddle: one joint per chain body expected")
            if js:
                j, k = js[0]
                if j.type != "hinge" or np.any(j.pos):
                    raise ValueError("native paddle: hinge joints at the body origin expected")
                axes.append(np.asarray(j.axis, float))
                slots.append(int(k) if k >= 0 else -1)
            else:
                axes.append(np.zeros(3))
                slots.append(-100)
        P = _ext.Paddle(_f(Rs), _f(ps), _f(axes), np.asarray(slots, np.int64), float(arm.ee_offset), float(pad.BLADE_T),
                        _f(arm.q_min), _f(arm.q_max), _f(pad.Q_PREF), _f(R_HAND_EE))
        pad.__dict__["_fbase_native_paddle"] = P
    return P


_LIMITS = None


def limits():
    """Franka's published joint limits of :mod:`src.robot.franka_limits` (as imported by the planner)."""
    global _LIMITS
    if _LIMITS is None:
        from .franka_limits import Q_MAX, Q_MIN, QD_MAX, QDD_MAX, QDDD_MAX

        _LIMITS = _ext.Limits(_f(Q_MIN), _f(Q_MAX), _f(QD_MAX), _f(QDD_MAX), _f(QDDD_MAX))
    return _LIMITS


def seg_arrays(segs):
    """``(a, b, c)`` arrays of a :class:`~src.grasp.space_pingpong_scene.Quintic` segment list."""
    a = np.array([s[0] for s in segs], float)
    b = np.array([s[1] for s in segs], float)
    c = np.ascontiguousarray(np.stack([np.asarray(s[2], float) for s in segs]))
    return a, b, c


# ----------------------------------------------------------------------------- kernels
def ik(pad, p, n, q_seed, tol=1e-10, n_iter=80, null_gain=0.5):
    """:meth:`Paddle.ik` natively: ``(q, error norm)``."""
    q, err = paddle(pad).ik(_f(p), _f(n), _f(q_seed), float(tol), int(n_iter), float(null_gain))
    return q, float(err)


def candidate(T, q0, v0, a0, q1, v1, a1, hold, tr0):
    """Coefficients and limit checks of :meth:`Quintic.candidate`: ``(c_move, c_stop, tr, lim, stop_worst)`` with ``lim`` the
    dict of :func:`segment_limits` for the move."""
    c_move, c_stop, tr, (pos, vel, acc, jerk, worst, jacc), stop_worst = limits().candidate(
        float(T), _f(q0), _f(v0), _f(a0), _f(q1), _f(v1), _f(a1), _f(hold), float(tr0))
    lim = {"pos": pos, "vel": vel, "acc": acc, "jerk": jerk, "worst": worst, "joint_acc_max": int(jacc), "stop_worst": stop_worst}
    return c_move, c_stop, float(tr), lim


def paddle_joints(fb, pad, t_now, ti, p, n, un, segs, R0, p0, H, L, t0, h_pred, plan_iter, plan_tol, lat_allow, s_hold):
    """The orbit planner's hit joints on the free base (:meth:`DynamicSpacePingPong._paddle_joints`), one native call:
    ``(q1, qd1, res, it, lat, Rb, pb, face)``."""
    if fb.n != 8:
        raise ValueError("native paddle_joints: the Panda with coupled fingers (8 coordinates) expected")
    a, b, c = seg_arrays(segs)
    q1, qd1, res, it, lat, Rb, pb, face = _ext.paddle_joints(
        model(fb), paddle(pad), float(t_now), float(ti), _f(p), _f(n), float(un), a, b, c, _f(R0), _f(p0), _f(H), _f(L),
        float(t0), float(h_pred), int(plan_iter), float(plan_tol), float(lat_allow), float(s_hold))
    return q1, qd1, float(res), int(it), float(lat), Rb, pb, face


def step_rk4(fb, s, tau, dt, f_ext=None, f_base=None):
    """:meth:`FloatingBaseBody.step_rk4` natively; returns a :class:`~src.robot.floating_base.FloatingState`."""
    from .floating_base import FloatingState

    fe = np.zeros((fb.tree.n, 6)) if f_ext is None else _f(f_ext)
    fbs = np.zeros(6) if f_base is None else _f(f_base)
    R1, p1, z1, nu1 = model(fb).step_rk4(_f(s.R), _f(s.p), _f(s.z), _f(s.nu), _f(tau), float(dt), fe, fbs)
    return FloatingState(R1, p1, z1, nu1)


def rail_run(fb, s, u, ud, ws, params, kj, f0, dt, it0, nsteps, log_every, capture_every=0):
    """``nsteps`` steps of the rail vehicle's time loop (``scripts/mechanics/run_rail_joint_vibration.py``, ``simulate``)
    in one native call: contact, track masses and :meth:`FloatingBaseBody.step` with ``K = diag(kj)``. ``params`` = (a, r0,
    C_H, L, h, lq, k_t, c_t, m_t, P0, z_ref). Returns ``(state, u, ud, rec, F_min, F_max, frames)``; ``rec`` rows
    ``(t, z - z_ref, pitch, world vx)`` after every step with ``it % log_every == 0``; ``frames`` a dict of stacked arrays
    (``t, R, p, Rw, pw, u, F``) of the steps with ``it % capture_every == 0`` (empty for ``capture_every = 0``)."""
    from .floating_base import FloatingState

    R1, p1, z1, nu1, u1, ud1, rec, Fmin, Fmax, frames = _ext.rail_run(
        model(fb), _f(s.R), _f(s.p), _f(s.z), _f(s.nu), _f(u), _f(ud), np.ascontiguousarray(ws, np.int64), _f(params),
        _f(kj), _f(f0), float(dt), int(it0), int(nsteps), int(log_every), int(capture_every or 0))
    return FloatingState(R1, p1, z1, nu1), u1, ud1, rec, float(Fmin), float(Fmax), dict(frames)


def momentum(fb, s) -> dict:
    """:meth:`FloatingBaseBody.momentum` natively (same dict: ``L``, ``H_O``, ``H_c``, ``m``, ``c``, ``v_c``)."""
    H_O, L, c = model(fb).momentum(_f(s.R), _f(s.p), _f(s.z), _f(s.nu))
    return dict(L=L, H_O=H_O, H_c=H_O - np.cross(c, L), m=fb.mass_total, c=c, v_c=L / fb.mass_total)


def rail_run_flex(fb, s, xi, xid, u, ud, ws, params, Kx, Bx, f0, probe, dt, it0, nsteps, log_every, capture_every=0):
    """:func:`rail_run` with the flexible car body (``run_rail_joint_vibration.step_flex``): ``xi``, ``xid`` (nm,) the car
    body's modal coordinates and rates, ``Kx``, ``Bx`` (n + nm, n + nm) stiffness and extra damping on ``[z; xi]``,
    ``probe`` (nm,) the weights of the fifth log column (``probe . xi``). Returns ``(state, xi, xid, u, ud, rec, F_min,
    F_max, frames)``; the frames also hold ``xi``."""
    from .floating_base import FloatingState

    R1, p1, z1, nu1, xi1, xid1, u1, ud1, rec, Fmin, Fmax, frames = _ext.rail_run_flex(
        model(fb), _f(s.R), _f(s.p), _f(s.z), _f(s.nu), _f(xi), _f(xid), _f(u), _f(ud), np.ascontiguousarray(ws, np.int64),
        _f(params), _f(Kx), _f(Bx), _f(f0), _f(probe), float(dt), int(it0), int(nsteps), int(log_every), int(capture_every or 0))
    return FloatingState(R1, p1, z1, nu1), xi1, xid1, u1, ud1, rec, float(Fmin), float(Fmax), dict(frames)
