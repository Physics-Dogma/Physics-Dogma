"""Flight physics of the PX4 vehicles (src/aero/dynamics.py, src/aero/control.py): free fall, ground contact,
hover rotor speed, position steps, the RC Cessna's trimmed flight and circle, time-step convergence."""

import math

import numpy as np
import pytest

pytest.importorskip("trimesh")

from src.aero.control import CessnaController, X500Controller  # noqa: E402
from src.aero.dynamics import G, Controls, FlightVehicle  # noqa: E402


@pytest.fixture(scope="module")
def x500():
    return FlightVehicle("x500")


def test_free_fall_is_g(x500):
    x500.place([0.0, 0.0, 50.0])
    x500.motors.omega[:] = 0.0
    n = 200  # 0.2 s: speed 2 m/s, airframe drag below 0.5 % of the weight
    for _ in range(n):
        x500.step(Controls(np.zeros(4)))
    assert x500.state.v[2] == pytest.approx(-G * n * x500.dt, rel=5e-3)


def test_rests_on_the_floor(x500):
    z0 = -0.75 + x500.rest_height
    x500.place([1.35, 0.0, z0 + 0.03])
    for _ in range(2000):
        x500.step(Controls(np.zeros(4)))
    assert abs(x500.state.p[2] - z0) < 3e-3  # penalty compression of a few mm
    assert np.linalg.norm(x500.state.v) < 0.02
    assert x500.info.n_contacts >= 4


def test_hover_speed_and_position_step():
    fv = FlightVehicle("x500")
    c = X500Controller(fv)
    p0 = np.array([0.0, 0.0, 2.0])
    fv.place(p0)
    w_h = math.sqrt(fv.mass * G / 4.0 / fv.k_thrust)
    fv.motors.omega[:] = w_h
    for _ in range(3000):
        fv.step(c.update(p0))
    assert np.linalg.norm(fv.state.p - p0) < 0.01
    # hover: within the rotor-wake download (a few %) of the static estimate sqrt(m g / 4 k)
    assert w_h < fv.motors.omega.mean() < 1.03 * w_h
    target = p0 + np.array([0.5, 0.0, 0.0])
    for _ in range(4000):
        fv.step(c.update(target))
    assert np.linalg.norm(fv.state.p - target) < 0.05


def _cessna_flight(dt, seconds, circle=None):
    fv = FlightVehicle("rc_cessna", dt=dt)
    c = CessnaController(fv)
    fv.place([0.0, 0.0, 20.0], v=[15.0, 0.0, 0.0])
    fv.motors.omega[:] = 690.0
    for _ in range(int(round(seconds / dt))):
        fv.step(c.update(15.0, 20.0, circle=circle))
    return fv


def test_cessna_trimmed_flight():
    fv = _cessna_flight(1e-3, 10.0)
    vb = fv.state.R.T @ fv.state.v
    alpha = math.degrees(math.atan2(-vb[2], vb[0]))
    assert abs(np.linalg.norm(fv.state.v) - 15.0) < 0.3
    assert abs(fv.state.p[2] - 20.0) < 0.3
    assert 0.0 < alpha < 8.0  # attached flow, below the stall
    assert np.linalg.norm(fv.state.w) < 0.05


def test_cessna_holds_a_circle():
    circle = (np.array([0.0, 40.0]), 40.0, 1)
    fv = FlightVehicle("rc_cessna")
    c = CessnaController(fv)
    fv.place([0.0, 0.0, 20.0], v=[15.0, 0.0, 0.0])  # on the circle, along its counter-clockwise tangent
    fv.motors.omega[:] = 690.0
    r = []
    for k in range(30000):
        fv.step(c.update(15.0, 20.0, circle=circle))
        if k > 20000:
            r.append(np.linalg.norm(fv.state.p[:2] - circle[0]))
    assert abs(np.mean(r) - 40.0) < 1.0 and np.ptp(r) < 2.0
    assert abs(fv.state.p[2] - 20.0) < 1.0


def test_time_step_convergence():
    a = _cessna_flight(1e-3, 3.0, circle=(np.array([0.0, 40.0]), 40.0, 1))
    b = _cessna_flight(5e-4, 3.0, circle=(np.array([0.0, 40.0]), 40.0, 1))
    assert np.linalg.norm(a.state.p - b.state.p) < 0.05  # 45 m flown
