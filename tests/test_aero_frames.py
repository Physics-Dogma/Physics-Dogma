"""Rotor mounts of the PX4 vehicles in the FLU body frame (src/aero/frames.py) and the x500 propeller of the
flight physics (measured 13x4.5-class geometry)."""

import numpy as np
import pytest

from src.aero.frames import FLU_TO_FRD, rotor_mounts

pytest.importorskip("trimesh")


def test_x500_mounts_quad_x():
    m = rotor_mounts("x500")
    assert len(m) == 4
    for r in m:
        np.testing.assert_allclose(r.axis, [0.0, 0.0, 1.0], atol=1e-12)  # thrust up
        np.testing.assert_allclose(np.abs(r.p[:2]), [0.174, 0.174])
    # diagonal pairs turn the same way: front-right / rear-left ccw, front-left / rear-right cw
    d = {tuple(np.sign(r.p[:2])): r.direction for r in m}
    assert d[(1, -1)] == d[(-1, 1)] == "ccw" and d[(1, 1)] == d[(-1, -1)] == "cw"


def test_rc_cessna_puller_forward():
    (r,) = rotor_mounts("rc_cessna")
    np.testing.assert_allclose(r.axis, [1.0, 0.0, 0.0], atol=1e-9)
    assert r.p[0] > 0.0  # in front of the origin
    # flying forward at 12 m/s: the air comes along -axis, i.e. axial inflow into the rotor
    v = r.air_velocity([12.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(v, [0.0, 0.0, -12.0], atol=1e-9)


def test_hover_forces_balance():
    from src.aero.propeller import VEHICLE_PROPELLERS, px4_rotor_table

    table = px4_rotor_table(VEHICLE_PROPELLERS["x500"] + "_ccw")
    F_tot, M_tot = np.zeros(3), np.zeros(3)
    for r in rotor_mounts("x500"):
        F, M = table.forces(np.array([370.0]), r.air_velocity(np.zeros(3), np.zeros(3))[None], direction=r.direction)
        Fb, Mb = r.to_body(F[0], M[0])
        F_tot += Fb
        M_tot += Mb
    assert 18.0 < F_tot[2] < 22.0  # 13x4.5 at 370 rad/s holds about 2 kg (the PX4 constant would need 760 rad/s)
    np.testing.assert_allclose(F_tot[:2], 0.0, atol=1e-9)
    np.testing.assert_allclose(M_tot, 0.0, atol=1e-9)  # symmetric quad X, opposite turning pairs


def test_moment_transfer():
    r = rotor_mounts("x500")[0]
    F, M = r.to_body([0.0, 0.0, 5.0], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(M, np.cross(r.p, F))
    np.testing.assert_allclose(FLU_TO_FRD @ np.array([1.0, 2.0, 3.0]), [1.0, -2.0, -3.0])
