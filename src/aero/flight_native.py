"""Native (C++) flight steps of the x500: the controller and the 6-DoF step of a coupling step in one call.

:class:`NativeFlight` runs what ``n`` calls of ``FlightVehicle.step(X500Controller.update(p_ref, v_ref, a_ref),
f_ext=F, m_ext=M)`` do (:mod:`src.aero.dynamics`, :mod:`src.aero.control`) in the extension module
``src/aero/_flight_native`` (``cpp/flight/flight.cpp``, built by ``scripts/build/build_flight_native.py``):
the PX4-style cascaded controller, the motor lag, the BEMT rotor tables at each rotor's inflow, the rotor wake
on the frame, the airframe tables, the rotor gyroscopic and speed-change moments, ground contact and the
semi-implicit Euler step with the quaternion exponential, the external wrench held over the ``n`` steps. The
reference trajectory of the ``n`` steps is evaluated in Python (the caller's function, at the same times as
the Python loop) and passed in.

The Python classes stay the reference and the fallback: the state lives in the Python objects
(``FlightVehicle.state``, ``.motors.omega``, ``.motors.omega_dot``, ``.t``, ``.info``,
``X500Controller.int_p``, ``.int_w``, ``.extra_mass``) and is read before and written back after every call,
so the two paths can be mixed step by step. The C++ code follows the Python expressions operation by
operation; NumPy's BLAS products and its SIMD ``exp`` / ``log`` / ``arctan2`` may round the last bit
differently from the C library, so the paths agree to round-off (``tests/test_flight_native.py``).

Use: :func:`native_flight` returns a :class:`NativeFlight` or ``None`` (module not built, vehicle not the
x500, or ``RSIM_FLIGHT_NATIVE=0`` in the environment: then the caller runs the Python loop).
"""

from __future__ import annotations

import os

import numpy as np

try:  # the compiled module is optional
    from . import _flight_native as _ext
except ImportError:  # pragma: no cover - depends on the build
    _ext = None

ENV = "RSIM_FLIGHT_NATIVE"


def available() -> bool:
    """True if the compiled module could be imported."""
    return _ext is not None


def enabled() -> bool:
    """Module available and not switched off by ``RSIM_FLIGHT_NATIVE=0``."""
    return _ext is not None and os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


class NativeFlight:
    """The native flight path of one :class:`~src.aero.dynamics.FlightVehicle` (x500) flown by its
    :class:`~src.aero.control.X500Controller`. The vehicle's model data (rotor mounts and table, motors,
    airframe table, contact points and boxes) and the controller's gains, allocation and hover wake fraction
    are copied at construction; the mass and inertia are read at every call (the gripper adds its own)."""

    def __init__(self, fv, ctl=None) -> None:
        from .airframe import X500Airframe

        if _ext is None:
            raise ImportError("src.aero._flight_native is not built (scripts/build/build_flight_native.py)")
        if fv.vehicle != "x500" or not isinstance(fv.airframe, X500Airframe):
            raise ValueError("the native flight step covers the x500 only")
        self.fv = fv
        self.ctl = ctl
        f64 = lambda a: np.ascontiguousarray(a, dtype=np.float64)  # noqa: E731
        tab = fv.table
        mot = fv.motors
        af = fv.airframe
        N = len(fv.mounts)
        if ctl is not None:
            g = ctl.g
            gains = [g.kp, g.kd, g.ki, g.ki_z, g.k_att, g.k_rate, g.ki_rate, g.tilt_max, g.a_max]
            A_inv = ctl.A_inv
        else:
            gains, A_inv = [0.0] * 9, np.zeros((N, 4))
        lo = np.array([b.lo for b in fv.boxes], np.float64).reshape(-1, 3)
        hi = np.array([b.hi for b in fv.boxes], np.float64).reshape(-1, 3)
        self.core = _ext.FlightCore(
            float(fv.dt), float(fv.rho), f64([m.p for m in fv.mounts]), f64([m.R for m in fv.mounts]),
            f64(fv.ccw), f64(fv.wake_area), f64(tab.xi), f64(tab.theta), f64(tab._lv), f64(tab.coef),
            float(tab.radius), float(tab.area), float(tab.rho_ref), f64(mot.tau_up), f64(mot.tau_down),
            f64(mot.omega_max), f64(mot.inertia), f64(mot.spin_vectors), f64(af.theta), f64(af.psi), f64(af._T),
            float(af.S), float(af.L), float(af.rho), f64(fv.points), f64(lo), f64(hi), float(fv.k_contact),
            float(fv.c_contact), float(fv.mu), f64(gains), f64(A_inv), f64(fv.wake_fraction), float(fv.k_thrust))
        self.N = N
        self._x = np.zeros(13 + 2 * N)
        self._c = np.zeros(6)
        self._info = np.zeros(19 + N)
        self._zero3 = np.zeros(3)

    # ------------------------------------------------------------ state exchange with the Python objects
    def _pack(self) -> None:
        fv, x, N = self.fv, self._x, self.N
        s = fv.state
        x[0:3], x[3:6], x[6:10], x[10:13] = s.p, s.v, s.q, s.w
        x[13:13 + N], x[13 + N:] = fv.motors.omega, fv.motors.omega_dot
        if self.ctl is not None:
            self._c[:3], self._c[3:] = self.ctl.int_p, self.ctl.int_w

    def _unpack(self, ctrl: bool) -> None:
        from .dynamics import StepInfo

        fv, x, N, i = self.fv, self._x, self.N, self._info
        s = fv.state
        s.p, s.v, s.q, s.w = x[0:3].copy(), x[3:6].copy(), x[6:10].copy(), x[10:13].copy()
        fv.motors.omega, fv.motors.omega_dot = x[13:13 + N].copy(), x[13 + N:].copy()
        if ctrl:
            self.ctl.int_p, self.ctl.int_w = self._c[:3].copy(), self._c[3:].copy()
        fv.info = StepInfo(i[0:3].copy(), i[3:6].copy(), i[6:9].copy(), i[9:12].copy(), i[12:15].copy(),
                           i[15:18].copy(), i[18:18 + N].copy(), int(i[18 + N]))

    def _wrench(self, f_ext, m_ext):
        f = self._zero3 if f_ext is None else np.ascontiguousarray(f_ext, dtype=np.float64)
        m = self._zero3 if m_ext is None else np.ascontiguousarray(m_ext, dtype=np.float64)
        return f, m

    # ------------------------------------------------------------ steps
    def fly(self, reference, n: int, f_ext=None, m_ext=None, yaw_ref: float = 0.0) -> np.ndarray:
        """``n`` steps of ``fv.step(ctl.update(*reference(fv.t + fv.dt), yaw_ref), f_ext=..., m_ext=...)``
        (``reference(t)`` returns ``(p_ref, v_ref, a_ref)``); returns the rotor speed commands (n, N)."""
        fv = self.fv
        dt = fv.dt
        refs = np.empty((n, 9))
        t = fv.t
        for k in range(n):  # the times of the Python loop (fv.t advanced by repeated addition)
            p_r, v_r, a_r = reference(t + dt)
            refs[k, 0:3], refs[k, 3:6], refs[k, 6:9] = p_r, v_r, a_r
            t += dt
        cmd = np.empty((n, self.N))
        f, m = self._wrench(f_ext, m_ext)
        self._pack()
        self.core.fly(refs, float(yaw_ref), f, m, float(fv.mass), float(self.ctl.extra_mass),
                      np.ascontiguousarray(fv.I, dtype=np.float64), np.ascontiguousarray(fv.I_inv, dtype=np.float64),
                      self._x, self._c, self._info, cmd, True)
        self._unpack(True)
        fv.t = t
        return cmd

    def step(self, rotor_speed, f_ext=None, m_ext=None) -> None:
        """One ``fv.step(Controls(rotor_speed), f_ext=..., m_ext=...)`` (no controller)."""
        fv = self.fv
        cmd = np.ascontiguousarray(np.broadcast_to(np.asarray(rotor_speed, np.float64), (self.N,))).reshape(1, -1)
        cmd = cmd.copy()
        f, m = self._wrench(f_ext, m_ext)
        self._pack()
        self.core.fly(np.zeros((1, 9)), 0.0, f, m, float(fv.mass), 0.0, np.ascontiguousarray(fv.I, dtype=np.float64),
                      np.ascontiguousarray(fv.I_inv, dtype=np.float64), self._x, self._c, self._info, cmd, False)
        self._unpack(False)
        fv.t += fv.dt


def native_flight(fv, ctl=None):
    """A :class:`NativeFlight` for ``fv`` (and its controller), or ``None`` when the native path is not
    available or switched off (``RSIM_FLIGHT_NATIVE=0``) or does not cover the vehicle."""
    if not enabled():
        return None
    try:
        return NativeFlight(fv, ctl)
    except (ImportError, ValueError):
        return None


# ==================================================================== Fin Ray gripper
def _gripper_base():
    from .gripper import FinRayGripper

    return FinRayGripper


class NativeFinRayGripper(_gripper_base()):
    """:class:`~src.aero.gripper.FinRayGripper` with the per-coupling-step geometry and loads in C++
    (``faces``, ``update_deflection``, ``wrench``; ``cops`` for :meth:`DroneDeliverySim._cops`). Same
    state, same results to round-off; the drawing and setup methods are the Python ones."""

    def __init__(self, finger, **kw) -> None:
        from .gripper import BELLY_Z, CARRIAGE_HEIGHT, RAIL_THICKNESS, ROOT_Z

        if _ext is None:
            raise ImportError("src.aero._flight_native is not built (scripts/build/build_flight_native.py)")
        super().__init__(finger, **kw)
        x0, x1, xc = finger.strip
        self._core = _ext.GripperCore(float(finger.W), float(finger.H), float(x0), float(x1), float(xc), float(ROOT_Z),
                                      float(BELLY_Z), float(RAIL_THICKNESS), float(CARRIAGE_HEIGHT),
                                      float(self.rail_mass), float(self.carriage_mass), float(finger.mass),
                                      float(finger.L))
        self._faces_out = np.zeros((2, 12))

    @staticmethod
    def _T(T) -> np.ndarray:
        return np.ascontiguousarray(T, dtype=np.float64)

    def _cop_arrays(self, cops):
        cop = np.zeros((2, 3))
        has = np.zeros(2)
        for k, s in enumerate((+1, -1)):
            if cops[s] is not None:
                cop[k] = cops[s]
                has[k] = 1.0
        return cop, has

    def faces(self, T: np.ndarray) -> list:
        from ..grasp.panda_pads import RigidFace

        q = np.array([self.q[+1], self.q[-1]], np.float64)
        out = self._faces_out
        self._core.faces(self._T(T), float(self.gap), q, out)
        half = self.finger.face_half
        return [RigidFace(out[k, :3], out[k, 3:].reshape(3, 3), half, 1e-3, self.mu, name)
                for k, name in ((0, "drone_left"), (1, "drone_right"))]

    def update_deflection(self, T: np.ndarray, forces: dict, cops: dict) -> None:
        F = np.array([forces[+1], forces[-1]], np.float64)
        cop, has = self._cop_arrays(cops)
        Ce = np.ascontiguousarray(self.finger.C - self.W, dtype=np.float64)
        g = np.zeros((2, 3))
        q = np.zeros((2, 3))
        self._core.deflect(self._T(T), float(self.gap), F, cop, has, Ce, g, q)
        for k, s in enumerate((+1, -1)):
            self.g[s] = g[k]
            self.force[s] = -np.asarray(forces[s], float)
            self.cop[s] = cops[s]
            self.q[s] = q[k]

    def wrench(self, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        f = np.array([self.force[+1], self.force[-1]], np.float64)
        cop, has = self._cop_arrays(self.cop)
        out = np.zeros(6)
        self._core.wrench(self._T(T), float(self.gap), f, cop, has, out)
        return out[:3], out[3:]

    @staticmethod
    def cops(X: np.ndarray, faces) -> dict:
        """:meth:`DroneDeliverySim._cops` for the side nodes ``X`` (world) and the two finger faces."""
        fp = np.empty((2, 12))
        half = np.empty((2, 2))
        for k, f in enumerate(faces[:2]):
            fp[k, :3] = f.center
            fp[k, 3:] = f.R.reshape(-1)
            half[k] = f.half
        cop = np.zeros((2, 3))
        has = np.zeros(2)
        _ext.GripperCore.cops(np.ascontiguousarray(X, dtype=np.float64), fp, half, cop, has)
        return {s: (cop[k].copy() if has[k] else None) for k, s in enumerate((+1, -1))}


def gripper_class():
    """The gripper class of the delivery scene: :class:`NativeFinRayGripper` when the native path is enabled,
    else the Python :class:`~src.aero.gripper.FinRayGripper`."""
    return NativeFinRayGripper if enabled() else _gripper_base()
