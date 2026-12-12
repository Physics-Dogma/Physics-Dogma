"""Shell engines agree: numpy reference, C++ (double) and Warp (float32); self contact keeps sheets apart."""

import numpy as np
import pytest

from src.shell import Plane, ShellModel, elastic, voce
from src.shell.cpp_engine import CppEngine
from src.shell.diagnostics import max_interpenetration
from src.shell.mesh import cylinder, rect_plate
from src.shell.reference import ReferenceEngine

try:
    from src.native.backends import warp_available

    HAVE_WARP = warp_available()
except Exception:  # pragma: no cover
    HAVE_WARP = False
warp = pytest.mark.skipif(not HAVE_WARP, reason="no Warp / CUDA")


def _two_sheets(gap_factor=0.9, speed=2.0):
    """Two flat 4x4 sheets above each other (separation just below the contact distance) moving towards each other."""
    t = 1e-3
    x1, q1 = rect_plate(0.02, 0.02, 6, 6)
    x2 = x1.copy()
    x2[:, 2] += gap_factor * t
    # shift the second sheet by half an element so nodes face element interiors
    x2[:, :2] += 0.0005
    x = np.concatenate([x1, x2])
    q = np.concatenate([q1, q1 + len(x1)])
    m = ShellModel.build(x, q, t, elastic(70e9, 0.3, 2700), self_contact=True, contact_friction=0.1, contact_rebuild=5)
    v = np.zeros_like(x)
    v[len(x1):, 2] = -speed
    v[: len(x1), 2] = speed
    return m, v


@pytest.mark.parametrize("engine_cls", [ReferenceEngine, CppEngine])
def test_self_contact_sheets_do_not_pass_through(engine_cls):
    m, v = _two_sheets()
    e = engine_cls(m)
    e.v[:] = v
    z0 = np.asarray(e.x)[:, 2].copy()
    e.step(600)
    x = np.asarray(e.x)
    n = len(x) // 2
    # the sheets keep their order: lower sheet nodes stay below the upper sheet nodes (no passing through)
    assert np.all(x[:n, 2].max() < x[n:, 2].min() + 2e-4)
    assert max_interpenetration(x, m) < 0.8
    assert e.energies()["contact_potential"] >= 0.0


@warp
def test_warp_matches_cpp_two_sheets_contact():
    from src.shell.warp_engine import WarpEngine

    m, v = _two_sheets()
    C, W = CppEngine(m), WarpEngine(m)
    C.v[:] = v
    W.v.assign(v.astype(np.float32))
    C.step(5); W.step(5); W.synchronize()
    assert W.n_pairs == C.n_pairs > 0  # same candidate pairs (grid in Warp, grid in C++)
    for _ in range(3):
        C.step(100); W.step(100)
    W.synchronize()
    xc, xw = np.asarray(C.x), W.positions()
    assert np.abs(xc - xw).max() < 1e-5  # float32; the sheets move by 1e-2 in this run (relative 3e-4)
    assert np.isclose(C.energies()["kinetic"], W.energies()["kinetic"], rtol=2e-3)


@warp
def test_warp_matches_cpp_plastic_platen_run():
    from src.shell.warp_engine import WarpEngine

    x, q = cylinder(0.033, 0.03, 24, 10)
    mat = voce(69e9, 0.33, 2720, 254e6, 25e6, 60.0)
    x = x + np.random.default_rng(1).normal(0, 2e-6, x.shape)
    m = ShellModel.build(x, q, 1.03e-4, mat, self_contact=True, contact_friction=0.2)
    m.planes = [Plane(np.array([0, 0, 0.0]), np.array([0, 0, 1.0]), np.zeros(3), 0.2),
                Plane(np.array([0, 0, 0.03]), np.array([0, 0, -1.0]), np.array([0, 0, -5.0]), 0.2)]
    C, W = CppEngine(m), WarpEngine(m)
    C.step(400); W.step(400); W.synchronize()
    dx = np.abs(np.asarray(C.x) - W.positions()).max()
    assert dx < 2e-3 * np.abs(np.asarray(C.x) - m.x0).max()
    fc, fw = C.plane_force()[1][2], W.plane_force()[1][2]
    assert np.isclose(fc, fw, rtol=2e-3)
    ec, ew = C.energies(), W.energies()
    for k in ("internal", "plastic", "hourglass", "plate_work"):
        assert np.isclose(ec[k], ew[k], rtol=2e-3), k
