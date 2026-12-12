"""Native (C++) flight and gripper steps (src/aero/flight_native.py) against the Python reference
(src/aero/dynamics.py, control.py, gripper.py): one step, a few hundred steps from the same state with the
same controls, ground contact, the gripper's faces / deflection / wrench / centre of pressure, and the switch
back to Python (RSIM_FLIGHT_NATIVE=0). Native = Python to round-off (NumPy's BLAS and SIMD exp / log / arctan2
round the last bit differently from the C library)."""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("trimesh")

from src.aero import flight_native as fn  # noqa: E402
from src.aero.control import X500Controller  # noqa: E402
from src.aero.dynamics import Controls, FlightVehicle, quat_to_matrix  # noqa: E402

pytestmark = pytest.mark.skipif(not fn.available(), reason="src.aero._flight_native not built")

RTOL = 1e-12
F_EXT = np.array([0.3, -0.2, -3.1])
M_EXT = np.array([0.01, -0.02, 0.003])


def _vehicle():
    fv = FlightVehicle("x500")
    fv.mass += 0.2  # as the gripper does (FinRayGripper.attach)
    fv.I = fv.I + np.diag([1e-3, 2e-3, 1e-3])
    fv.I_inv = np.linalg.inv(fv.I)
    fv.place([0.3, -0.2, 0.9], R=quat_to_matrix(np.array([0.99, 0.05, -0.08, 0.1]) / np.linalg.norm([0.99, 0.05, -0.08, 0.1])),
             v=[0.4, -0.3, 0.1], w=[0.2, -0.1, 0.3])
    fv.motors.omega[:] = [390.0, 400.0, 410.0, 395.0]
    ctl = X500Controller(fv)
    ctl.extra_mass = 0.33
    return fv, ctl


def _reference(t):
    """A minimum-jerk path (as the delivery scene's) from the start towards (1, 0.5, 1.3) in 3 s."""
    from src.aero.delivery_scene import min_jerk

    return min_jerk([0.3, -0.2, 0.9], [1.0, 0.5, 1.3], 3.0, t)


def _close(a, b, rtol=RTOL, scale=None):
    a, b = np.asarray(a, float), np.asarray(b, float)
    s = np.abs(b).max() if scale is None else scale
    return float(np.abs(a - b).max()) <= rtol * max(s, 1e-300)


def _same_state(a, b, rtol=RTOL):
    for k in "pvqw":
        assert _close(getattr(b.state, k), getattr(a.state, k), rtol), k
    assert _close(b.motors.omega, a.motors.omega, rtol)
    assert _close(b.motors.omega_dot, a.motors.omega_dot, rtol, scale=np.abs(a.motors.omega).max())
    assert a.t == b.t


@pytest.mark.parametrize("n", [1, 300])
def test_flight_steps_match_python(n):
    a, ca = _vehicle()
    b, cb = _vehicle()
    nat = fn.NativeFlight(b, cb)
    for _ in range(n):
        a.step(ca.update(*_reference(a.t + a.dt)), f_ext=F_EXT, m_ext=M_EXT)
    k = 0
    while k < n:  # in coupling steps of up to 5 flight steps, as the scene
        m = min(5, n - k)
        nat.fly(_reference, m, F_EXT, M_EXT)
        k += m
    _same_state(a, b)
    assert _close(cb.int_p, ca.int_p, scale=1e-3) and _close(cb.int_w, ca.int_w, scale=1e-3)
    for f in ("F_rotor", "M_rotor", "F_air", "M_air", "F_wake", "F_contact", "thrust"):
        x, y = getattr(b.info, f), getattr(a.info, f)
        assert _close(x, y, scale=max(np.abs(y).max(), 1e-6)), f
    assert a.info.n_contacts == b.info.n_contacts


def test_open_loop_step_and_ground_contact():
    a, _ = _vehicle()
    b, _ = _vehicle()
    nat = fn.NativeFlight(b)
    u = np.array([400.0, 380.0, 420.0, 405.0])
    for _ in range(500):
        a.step(Controls(u), f_ext=F_EXT, m_ext=M_EXT)
        nat.step(u, F_EXT, M_EXT)
    _same_state(a, b)
    a, b = FlightVehicle("x500"), FlightVehicle("x500")  # dropped on the floor with a spin: contact and friction
    nat = fn.NativeFlight(b)
    for fv in (a, b):
        fv.place([1.35, 0.0, -0.75 + a.rest_height + 0.03], v=[0.2, 0.1, 0.0], w=[0.3, 0.2, 0.1])
    for _ in range(1500):
        a.step(Controls(np.zeros(4)))
        nat.step(np.zeros(4))
    assert a.info.n_contacts == b.info.n_contacts >= 4
    for k in "pq":
        assert _close(getattr(b.state, k), getattr(a.state, k), 1e-12), k
    for k in "vw":  # nearly at rest: absolute
        assert np.abs(getattr(b.state, k) - getattr(a.state, k)).max() < 1e-10, k
    assert _close(b.info.F_contact, a.info.F_contact, 1e-10)


def test_gripper_matches_python():
    from src.aero.delivery_scene import DroneDeliverySim
    from src.aero.gripper import FinRayGripper, build_finger

    fin = build_finger(0.005, cache=False, element_size=0.003, nz=2)
    kw = dict(gap_open=0.08, servo_speed=0.03, force_limit=6.0, mu=0.8)
    a, b = FinRayGripper(fin, **kw), fn.NativeFinRayGripper(fin, **kw)
    rng = np.random.default_rng(1)
    for it in range(100):
        q = rng.normal(size=4)
        T = np.eye(4)
        T[:3, :3] = quat_to_matrix(q / np.linalg.norm(q))
        T[:3, 3] = rng.uniform(-1.0, 1.0, 3)
        a.gap = b.gap = 0.06 + 0.01 * rng.random()
        F = {+1: 5.0 * rng.normal(size=3), -1: np.zeros(3) if it % 7 == 0 else 5.0 * rng.normal(size=3)}
        fa, fb = a.faces(T), b.faces(T)
        for x, y in zip(fa, fb):
            assert x.name == y.name and x.half == y.half and x.mu == y.mu and x.band == y.band
            assert _close(y.center, x.center) and _close(y.R, x.R)
        X = T[:3, 3] + 0.03 * rng.normal(size=(300, 3))
        host = type("Host", (), {"_side_world": lambda self: X, "gripper": a})()
        ca, cb = DroneDeliverySim._cops(host, fa), b.cops(X, fb)
        for s in (+1, -1):
            assert (ca[s] is None) == (cb[s] is None)
            if ca[s] is not None:
                assert _close(cb[s], ca[s])
        cops = {+1: fa[0].center + 0.003 * fa[0].R[:, 0], -1: None if it % 3 == 0 else fa[1].center}
        a.update_deflection(T, F, cops)
        b.update_deflection(T, F, cops)
        for s in (+1, -1):
            assert _close(b.g[s], a.g[s], scale=max(np.abs(a.g[s]).max(), 1.0))
            assert _close(b.q[s], a.q[s], scale=max(np.abs(a.q[s]).max(), 1e-6))
        for x, y in zip(b.wrench(T), a.wrench(T)):
            assert _close(x, y)


def test_switch_off_falls_back_to_python(monkeypatch):
    from src.aero.gripper import FinRayGripper

    fv, ctl = _vehicle()
    monkeypatch.setenv(fn.ENV, "0")
    assert fn.native_flight(fv, ctl) is None and fn.gripper_class() is FinRayGripper
    monkeypatch.setenv(fn.ENV, "1")
    assert isinstance(fn.native_flight(fv, ctl), fn.NativeFlight) and fn.gripper_class() is fn.NativeFinRayGripper
    assert fn.native_flight(FlightVehicle("rc_cessna")) is None  # the native step covers the x500 only
