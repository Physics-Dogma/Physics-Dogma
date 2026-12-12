"""Drone parcel delivery (examples/k_drone_delivery/drone_delivery.py): external wrench and payload hooks of the flight code, the
reduced Fin Ray finger, the gripper geometry, hover with a payload, and a short coupled run on coarse meshes."""

import math
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("trimesh")

from src.aero.control import X500Controller  # noqa: E402
from src.aero.dynamics import G, Controls, FlightVehicle  # noqa: E402
from src.aero.gripper import FinRayGripper, build_finger  # noqa: E402

COARSE = {"element_size": 0.003, "nz": 2}


@pytest.fixture(scope="module")
def finger():
    return build_finger(0.005, cache=False, **COARSE)


def test_external_wrench_is_additive():
    a, b = FlightVehicle("x500"), FlightVehicle("x500")
    for fv in (a, b):
        fv.place([0.0, 0.0, 2.0])
        fv.motors.omega[:] = 380.0
    for _ in range(200):
        a.step(Controls(np.full(4, 380.0)))
        b.step(Controls(np.full(4, 380.0)), f_ext=np.zeros(3), m_ext=np.zeros(3))
    assert np.array_equal(a.state.p, b.state.p) and np.array_equal(a.state.q, b.state.q)
    c = FlightVehicle("x500")
    c.place([0.0, 0.0, 5.0])
    for _ in range(200):  # rotors off, the weight carried by an external force: no motion
        c.step(Controls(np.zeros(4)), f_ext=[0.0, 0.0, G * c.mass], m_ext=[0.0, 0.0, 0.0])
    assert np.linalg.norm(c.state.v) < 0.02  # airframe tables at rest, motors spinning down
    d = FlightVehicle("x500")
    d.place([0.0, 0.0, 5.0])
    for _ in range(100):  # a moment about z turns the vehicle about z
        d.step(Controls(np.zeros(4)), f_ext=[0.0, 0.0, G * d.mass], m_ext=[0.0, 0.0, 0.01])
    assert d.state.w[2] == pytest.approx(0.01 / d.I[2, 2] * 0.1, rel=0.05)


def test_controller_extra_mass_defaults_to_none():
    fv = FlightVehicle("x500")
    fv.place([0.0, 0.0, 2.0])
    c1, c2 = X500Controller(fv), X500Controller(fv)
    assert c1.extra_mass == 0.0
    u1 = c1.update([0.1, 0.0, 2.1])
    c2.extra_mass = 0.3
    u2 = c2.update([0.1, 0.0, 2.1])
    assert np.all(u2.rotor_speed > u1.rotor_speed)


def test_finger_compliance(finger):
    C = finger.C
    assert np.allclose(C, C.T, rtol=1e-8, atol=1e-14)
    assert np.all(np.linalg.eigvalsh(C) > 0.0)
    # production mesh: 0.167 mm/N; the coarse mesh is within 10 %
    assert 1.4e-4 < C[0, 0] < 1.8e-4
    assert max(finger.fit_residual) < 0.25
    # drawing fields: a unit normal load recedes the front face (finger -y) by about C_nn on average
    u = finger.deflection_field([1.0, 0.0, 0.0])
    front = np.abs(finger.X[:, 1] - finger.W) < 1e-9
    assert -u[front, 1].mean() == pytest.approx(C[0, 0], rel=0.3)


def test_gripper_faces_and_mass(finger):
    g = FinRayGripper(finger, gap_open=0.08, gap=0.05)
    T = np.eye(4)
    T[:3, 3] = [0.3, -0.2, 1.0]
    left, right = g.faces(T)
    assert left.normal @ [0, -1, 0] == pytest.approx(1.0) and right.normal @ [0, 1, 0] == pytest.approx(1.0)
    assert left.center[1] - right.center[1] == pytest.approx(0.05)
    fv = FlightVehicle("x500")
    m0 = fv.mass
    g.attach(fv)
    assert fv.mass == pytest.approx(m0 + g.mass)
    assert np.all(np.linalg.eigvalsh(fv.I) > 0)
    # the series penalty is softer than the finger alone and than the penalty
    en, et = g.contact_penalty(5e9, 5e8)
    assert en < 1.0 / (finger.C[0, 0] * finger.info["face_area"]) and et < 5e8


def test_hover_with_payload(finger):
    """x500 + gripper carrying a 0.33 kg payload (an external force): hover rotor speed against sqrt(m g / 4 k)."""
    fv = FlightVehicle("x500")
    FinRayGripper(finger).attach(fv)
    c = X500Controller(fv)
    m_p = 0.33
    c.extra_mass = m_p
    p0 = np.array([0.0, 0.0, 2.0])
    fv.place(p0)
    m = fv.mass + m_p
    w_s = math.sqrt(m * G / 4.0 / fv.k_thrust)
    fv.motors.omega[:] = w_s
    for _ in range(3000):
        fv.step(c.update(p0), f_ext=[0.0, 0.0, -m_p * G])
    assert np.linalg.norm(fv.state.p - p0) < 0.01
    assert w_s < fv.motors.omega.mean() < 1.03 * w_s  # within the rotor-wake download, as without payload


def test_short_delivery_run():
    """The whole scene on coarse meshes and a short timeline: the drone holds the parcel, the robot takes it,
    the drone leaves; forces balance the weight at the end."""
    from src.aero.delivery_scene import DeliverySettings, DroneDeliverySim

    s = DeliverySettings(parcel_mesh=(3, 4, 6), rom=12, n_fixed=4, finger_mesh=COARSE["element_size"],
                         finger_nz=COARSE["nz"], fly_s=2.0, hover_s=0.5, reach_s=1.0, climb_s=0.6, leave_s=0.6,
                         stow_s=0.6, end_s=0.2, drone_start=(0.9, 0.2, 0.6),
                         parcel_adaptive=False)  # the flight test of the pure ROM (the self-verified parcel costs
    sim = DroneDeliverySim(s)                     # about 300 times more, results/validation/adaptive_rom/drone_parcel.md)
    sim.run(t_max=20.0)
    assert sim.failed is None and sim.success()
    L = sim.arrays()
    ph = np.asarray(L["phase"])
    fly = np.isin(ph, ["fly in", "hover", "reach"])
    pb = np.asarray(L["parcel_body"])[fly]
    assert np.linalg.norm(pb - pb[0], axis=1).max() < 5e-4  # no slip in the drone's gripper
    assert np.asarray(L["finger_N"])[fly][-1] == pytest.approx([s.finger_force] * 2, rel=0.1)
    # at the end the robot carries the weight alone
    assert float(L["robot_T"][-1]) == pytest.approx(sim.weight, rel=0.02)
    assert abs(sim._load_cell()) < 1e-6
