"""Finite rigid contact bodies (rounded oriented boxes) of the shell engines: signed distance, a pressed plate on the
numpy reference, C++ and Warp, force and moment reporting, and the runtime node masks."""

import numpy as np
import pytest

from src.shell import Body, ShellModel, elastic
from src.shell.cpp_engine import CppEngine
from src.shell.mesh import rect_plate
from src.shell.reference import ReferenceEngine, body_sdf

try:
    from src.native.backends import warp_available

    HAVE_WARP = warp_available()
except Exception:  # pragma: no cover
    HAVE_WARP = False
warp = pytest.mark.skipif(not HAVE_WARP, reason="no Warp / CUDA")


def test_sdf_box_capsule_sphere():
    R = np.eye(3)
    p = np.zeros(3)
    x = np.array([[0.0, 0.0, 0.3], [0.3, 0.0, 0.0], [0.25, 0.25, 0.0], [0.0, 0.0, 0.01], [0.0, 0.0, -0.05]])
    # box 0.1 x 0.1 x 0.1 half extents, radius 0
    sd, n = body_sdf(x, p, R, np.full(3, 0.1), 0.0)
    assert np.allclose(sd[:2], [0.2, 0.2])
    assert np.allclose(sd[2], np.hypot(0.15, 0.15))
    assert np.allclose(n[2], [1 / np.sqrt(2), 1 / np.sqrt(2), 0])
    assert np.allclose(sd[3], -0.09) and np.allclose(n[3], [0, 0, 1])      # inside: nearest face
    assert np.allclose(sd[4], -0.05) and np.allclose(n[4], [0, 0, -1])
    # capsule: segment along z of half length 0.1, radius 0.02
    sd, n = body_sdf(np.array([[0.05, 0.0, 0.0], [0.0, 0.0, 0.15], [0.0, 0.03, 0.12]]), p, R, np.array([0.0, 0.0, 0.1]), 0.02)
    assert np.allclose(sd, [0.03, 0.03, np.hypot(0.03, 0.02) - 0.02])
    assert np.allclose(n[0], [1, 0, 0]) and np.allclose(n[1], [0, 0, 1])
    # sphere radius 0.05 centred at (1, 0, 0) with a rotated frame (normal in the world frame)
    Rz = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    sd, n = body_sdf(np.array([[1.0, 0.1, 0.0]]), np.array([1.0, 0.0, 0.0]), Rz, np.zeros(3), 0.05)
    assert np.allclose(sd, 0.05) and np.allclose(n, [[0, 1, 0]])
    # rotated box: the long axis (local x) points along world y
    sd, n = body_sdf(np.array([[0.0, 0.5, 0.0]]), p, Rz, np.array([0.3, 0.05, 0.05]), 0.0)
    assert np.allclose(sd, 0.2) and np.allclose(n, [[0, 1, 0]])


def _plate(bodies, mu=0.2):
    """Clamped 24 mm square plate (1 mm thick, 6 x 6 elements) pressed from above by the given bodies."""
    x, q = rect_plate(0.024, 0.024, 8, 8)
    x[:, :2] -= 0.012
    edge = (np.abs(np.abs(x[:, 0]) - 0.012) < 1e-9) | (np.abs(np.abs(x[:, 1]) - 0.012) < 1e-9)
    m = ShellModel.build(x, q, 1e-3, elastic(70e9, 0.3, 2700), fix_v=edge[:, None] & np.ones((1, 3), bool),
                         fix_w=edge[:, None] & np.ones((1, 3), bool))
    m.bodies = bodies
    return m


def _bodies():
    R = np.eye(3)
    th = np.pi / 5
    Rt = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1.0]])
    # a box with tilted axes, a capsule along x and a sphere; all above the plate, moving down at 0.3 m/s
    return [Body(np.array([-0.005, 0.004, 0.0021]), Rt, np.array([0.003, 0.002, 0.001]), 0.0005, np.array([0.0, 0.0, -0.3]), 0.3),
            Body(np.array([0.004, -0.003, 0.0026]), R, np.array([0.003, 0.0, 0.0]), 0.002, np.array([0.01, 0.0, -0.3]), 0.1),
            Body(np.array([0.006, 0.006, 0.00302]), R, np.zeros(3), 0.0025, np.array([0.0, 0.0, -0.3]), 0.0)]


PRIMS = ["box", "capsule", "sphere"]


def _one(name):
    return [_bodies()[PRIMS.index(name)]]


def _impulse(e):
    f, mo = e.body_impulse_total()
    return np.asarray(f), np.asarray(mo)


@pytest.mark.parametrize("name", PRIMS + ["all"])
def test_cpp_matches_reference_bodies(name):
    m = _plate(_bodies() if name == "all" else _one(name))
    R_, C_ = ReferenceEngine(m), CppEngine(m)
    R_.step(1500)
    C_.step(1500)
    assert np.allclose(R_.x, C_.x, atol=1e-12, rtol=0)
    fr, mr = _impulse(R_)
    fc, mc = _impulse(C_)
    assert np.abs(fr).max() > 1e-6                        # the bodies did touch the plate
    assert np.allclose(fr, fc, rtol=1e-8, atol=1e-12) and np.allclose(mr, mc, rtol=1e-8, atol=1e-12)
    assert np.allclose(R_.body_positions(), C_.body_positions(), atol=1e-14)
    er, ec = R_.energies(), C_.energies()
    assert abs(er["plate_work"] - ec["plate_work"]) < 1e-9 * max(abs(er["plate_work"]), 1e-12) + 1e-14


def test_force_on_body_points_away_from_plate():
    R = np.eye(3)
    m = _plate([Body(np.array([0.003, 0.0, 0.0031]), R, np.zeros(3), 0.0025, np.array([0.0, 0.0, -0.3]), 0.0)])
    e = ReferenceEngine(m)
    e.step(1500)
    f, mo = _impulse(e)
    assert f[0, 2] > 0.0                                   # plate pushes the body up
    assert abs(f[0, 0]) < 0.1 * f[0, 2] and abs(f[0, 1]) < 0.1 * f[0, 2]   # a frictionless sphere on a flat plate
    # moment about the centre of the sphere: the force passes near the centre, so the moment is small compared with F * R
    assert np.linalg.norm(mo[0]) < 0.7 * f[0, 2] * 0.0025
    # the body does work on the plate: its prescribed motion pushes against the force the plate exerts on it
    assert e.energies()["plate_work"] > 0.0


@warp
@pytest.mark.parametrize("name", PRIMS + ["all"])
def test_warp_matches_cpp_bodies(name):
    from src.shell.warp_engine import WarpEngine

    m = _plate(_bodies() if name == "all" else _one(name))
    C_, W_ = CppEngine(m), WarpEngine(m)
    C_.step(1500)
    W_.step(1500)
    W_.synchronize()
    xc, xw = C_.x, W_.positions()
    assert np.abs(xc - xw).max() < 2e-3 * 0.3 * 1500 * m.dt + 1e-7     # float32, relative to the travel
    fc, mc = _impulse(C_)
    fw, mw = _impulse(W_)
    assert np.abs(fc).max() > 1e-6
    assert np.allclose(fw, fc, rtol=3e-2, atol=3e-2 * np.abs(fc).max())
    assert np.allclose(mw, mc, rtol=5e-2, atol=5e-2 * np.abs(fc).max() * 3e-3)
    assert np.allclose(W_.body_positions(), C_.body_positions(), atol=1e-6)


@warp
def test_warp_set_pose_and_velocity_and_free():
    from src.shell.warp_engine import WarpEngine

    m = _plate(_bodies())
    C_, W_ = CppEngine(m), WarpEngine(m)
    R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    for e in (C_, W_):
        e.set_body_pose(2, [0.0, 0.0, 0.0032], R)
        e.set_body_velocity(2, [0.0, 0.0, -0.2])
        e.reset_body_impulse()
    C_.step(1500)
    W_.step(1500)
    assert np.allclose(W_.body_positions(), C_.body_positions(), atol=1e-6)
    fc, _ = _impulse(C_)
    fw, _ = _impulse(W_)
    assert np.allclose(fw, fc, rtol=5e-2, atol=5e-2 * np.abs(fc).max())


def test_set_free_masks_nodes_all_engines():
    """Runtime node masks: a vertical load moves the plate; with the vertical translation fixed at run time it does not."""
    for cls in (ReferenceEngine, CppEngine):
        m = _plate([])
        m.ext_f[:, 2] = 1.0
        e = cls(m)
        free = np.ones((m.n_nodes, 3))
        free[:, 2] = 0.0
        e.set_free(free, np.ones((m.n_nodes, 3)))
        e.step(200)
        assert np.abs(np.asarray(e.x)[:, 2]).max() < 1e-14
        m2 = _plate([])
        m2.ext_f[:, 2] = 1.0
        e2 = cls(m2)
        e2.step(200)
        assert np.abs(np.asarray(e2.x)[:, 2]).max() > 1e-9


@warp
def test_warp_set_free_mask():
    from src.shell.warp_engine import WarpEngine

    m = _plate([])
    m.ext_f[:, 2] = 1.0
    e = WarpEngine(m)
    free = np.ones((m.n_nodes, 3))
    free[:, 2] = 0.0
    e.set_free(free, np.ones((m.n_nodes, 3)))
    e.step(200)
    assert np.abs(e.positions()[:, 2]).max() < 1e-12
    e.set_free(np.ones((m.n_nodes, 3)), np.ones((m.n_nodes, 3)))
    e.step(200)
    assert np.abs(e.positions()[:, 2]).max() > 1e-9


@warp
def test_warp_body_position_resolves_slow_motion_far_from_origin():
    """A body 0.4 m from the origin moving at 0.01 m/s advances 1e-9 m per step: float32 positions would lose it."""
    from src.shell.warp_engine import WarpEngine

    m = _plate([Body(np.array([0.4, 0.3, 0.2]), np.eye(3), np.zeros(3), 0.001, np.array([0.01, -0.01, 0.0]), 0.0)])
    e = WarpEngine(m)
    e.step(2000)
    dx = e.body_positions()[0] - np.array([0.4, 0.3, 0.2])
    assert np.allclose(dx, np.array([0.01, -0.01, 0.0]) * 2000 * e.dt, rtol=1e-4, atol=1e-12)
