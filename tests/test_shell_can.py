"""Can crush example: geometry of the mesh, engines agree on the can, the crush run produces a sensible curve."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples" / "d_can_crush"))

import can_model as cm  # noqa: E402
import crush_run as cr  # noqa: E402
from src.shell import ShellSim  # noqa: E402
from src.shell.cpp_engine import CppEngine  # noqa: E402
from src.shell.reference import ReferenceEngine  # noqa: E402

try:
    from src.native.backends import warp_available

    HAVE_WARP = warp_available()
except Exception:  # pragma: no cover
    HAVE_WARP = False


def test_can_mesh_geometry_and_thickness():
    x, q, t, mat, n_circ, n_rows = cm.build_can_mesh(4e-3)
    assert np.isclose(x[:, 2].min(), 0.0) and np.isclose(x[:, 2].max(), 122.3e-3)
    r = np.hypot(x[:, 0], x[:, 1])
    assert np.isclose(r.max(), 32.95e-3, atol=1e-6)  # body outer diameter 66.0 mm with the 0.103 mm wall
    assert np.isclose(t.min(), 0.103e-3) and np.isclose(t.max(), 0.29e-3)
    assert set(np.unique(mat)) == {0, 1} and np.isclose(t[mat == 1].mean(), 0.224e-3)
    wall = (x[q].mean(1)[:, 2] > 30e-3) & (x[q].mean(1)[:, 2] < 90e-3)
    assert np.allclose(t[wall], 0.103e-3)
    # mass of the can (body + lid) is of the order of 13 g for the real can (about 10.9 g body, 2.3 g lid); ours has no hole of 20 mm
    m, _ = cr.build_can_model(4e-3, imperfection=0.0)
    assert 0.008 < m.mass.sum() < 0.016


@pytest.mark.skipif(not hasattr(__import__("src.native", fromlist=["x"])._native or object(), "ShellSolver"), reason="no C++")
def test_python_cpp_agree_on_the_can():
    m, _ = cr.build_can_model(5e-3, imperfection=0.1)
    R, C = ReferenceEngine(m), CppEngine(m)
    for e in (R, C):
        e.set_plane_velocity(1, (0, 0, -3.0))
        e.step(60)
    assert np.abs(R.x - C.x).max() < 1e-11
    assert np.isclose(R.plane_force_last[1][2], C.plane_force()[1][2], rtol=1e-8)


@pytest.mark.skipif(not hasattr(__import__("src.native", fromlist=["x"])._native or object(), "ShellSolver"), reason="no C++")
def test_coarse_crush_curve_has_a_peak_and_a_drop():
    m, _ = cr.build_can_model(4e-3, imperfection=0.1)
    r = cr.run(m, "cpp", speed=3.0, travel=6e-3, verbose=False)
    s = cr.summarize(r, m, 6e-3)
    assert 600 < s["peak_N"] < 2500  # experiment: 1.26 to 1.30 kN, US specification 0.89 to 1.34 kN
    assert s["min_after_peak_N"] < 0.9 * s["peak_N"]
    assert abs(s["balance_error"]) < 0.05
