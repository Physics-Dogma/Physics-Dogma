"""Floating frame of the dynamic FEM objects (DynamicFEMObject._rebase): a free body spinning many turns keeps its
shape and turns at its angular velocity, in the reduced and the full linear model, Python and native alike."""

import numpy as np
import pytest

import src.grasp.damping_scenes as ds
from src.native_fem import enabled as native_enabled
from src.native_fem.accelerate import accelerator

COARSE_BOX = {"size": [0.030, 0.024, 0.020], "n": [4, 3, 3]}
OMEGA = 20.0  # [rad/s] about z, the axis of the largest moment of inertia of the box (steady spin)
STEPS = 50    # 0.5 s: 10 rad


def _spin(rom, native: bool):
    obj = ds.make_object("box", "rubber-linear", mesh=COARSE_BOX, rom=rom)
    obj.gravity = np.zeros(3)  # placed under gravity (the rest state needs it), then weightless
    obj._set_gravity()
    obj._native = accelerator(obj) if native else None
    ds.set_rigid_state(obj, np.array([0.0, 0.0, 0.05]), np.zeros(3), np.array([0.0, 0.0, OMEGA]))
    x0 = ds.positions(obj) - obj.state.center
    far = ds.support_face(-1000.0)
    for _ in range(STEPS):
        obj.step([], far)
    return obj, x0


def _rot_z(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@pytest.mark.parametrize("rom", [None, 8], ids=["full-linear", "cms-pod"])
@pytest.mark.parametrize("native", [False, True], ids=["python", "native"])
def test_free_spin_keeps_shape_and_rate(rom, native):
    if native and not native_enabled():
        pytest.skip("native module not built")
    obj, x0 = _spin(rom, native)
    assert obj.floating
    t = STEPS * obj.dt
    Rz = _rot_z(OMEGA * t)
    assert np.abs(obj.state.R - Rz).max() < 1e-6  # the body turned by ω t (10 rad) as one rigid rotation
    x = ds.positions(obj) - obj.state.center
    size = np.ptp(x0, axis=0).max()
    assert np.abs(x - x0 @ Rz.T).max() < 1e-6 * size  # no stretch: the linearised rotation stays per substep
    assert abs(float(obj.state.center[2]) - float(obj.Xc[2]) - 0.05) < 1e-9
    w = ds.nodal_velocity(obj)
    np.testing.assert_allclose(w, np.cross([0.0, 0.0, OMEGA], x), atol=1e-6 * OMEGA * size)


def test_free_spin_native_matches_python():
    if not native_enabled():
        pytest.skip("native module not built")
    p, _ = _spin(8, False)
    n, _ = _spin(8, True)
    np.testing.assert_allclose(n.frame_Q, p.frame_Q, atol=1e-12)
    np.testing.assert_allclose(n.frame_p, p.frame_p, atol=1e-12)
    np.testing.assert_allclose(ds.positions(n), ds.positions(p), atol=1e-12)
    assert n.dyn_stats["substeps"] == p.dyn_stats["substeps"]
