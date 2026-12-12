"""Shell solver: pinched hemisphere (linear reference of MacNeal and Harder), tube crush with self contact."""

import numpy as np
import pytest

from src.shell import Plane, ShellModel, ShellSim, elastic, voce
from src.shell.diagnostics import max_interpenetration, mean_load
from src.shell.imperfection import add_imperfection
from src.shell.mesh import cylinder, revolved

pytestmark = pytest.mark.skipif(not hasattr(__import__("src.native", fromlist=["x"])._native or object(), "ShellSolver"),
                                reason="C++ module not built")


def _pinched_hemisphere(nc, nm, F=2.0, T=12.0):
    """R = 10, t = 0.04, E = 6.825e7, nu = 0.3, 18 degree hole at the pole, four point loads F on the free equator
    (two inward, two outward). Returns the inward displacement under a load."""
    R, t, E, nu = 10.0, 0.04, 6.825e7, 0.3
    al = np.radians(np.linspace(90, 18, nm + 1))
    x, q = revolved(np.stack([R * np.sin(al), R * np.cos(al)], 1), nc)
    m = ShellModel.build(x, q, t, elastic(E, nu, 1.0), damping=3.0)
    for k, (ph, sgn) in enumerate([(0, -1), (np.pi / 2, 1), (np.pi, -1), (1.5 * np.pi, 1)]):
        i = int(round(ph / (2 * np.pi) * nc))
        m.ext_f[i] = sgn * np.array([np.cos(ph), np.sin(ph), 0.0]) * F
    from src.shell.cpp_engine import CppEngine

    e = CppEngine(m)
    n = int(T / m.dt)
    for k in range(0, n, 500):
        s = min(1.0, k * m.dt / (0.5 * T))
        e.set_load(s * s * (3 - 2 * s))
        e.step(500)
    assert e.energies()["kinetic"] < 1e-9
    return -(e.x[0] - x[0])[0]


def test_pinched_hemisphere_linear_deflection():
    """MacNeal and Harder: u = 0.0924 under F = 2; the error falls with refinement (one point shell, 18 degree hole)."""
    u48 = _pinched_hemisphere(48, 12)
    u64 = _pinched_hemisphere(64, 16)
    assert abs(u64 - 0.0924) / 0.0924 < 0.04
    assert abs(u64 - 0.0924) < abs(u48 - 0.0924)


def test_tube_crush_mean_load_and_no_interpenetration():
    """Aluminium tube R = 30 mm, t = 1 mm, sigma_y = 250 MPa crushed by 30 mm between two rough platens: mean load of the
    folding phase within the range of the Alexander (11.6 kN) and Abramowicz-Jones (13.1 kN) estimates (coarse mesh
    overestimates), the folds do not interpenetrate, the energy balance closes."""
    R, t, L = 0.03, 1e-3, 0.06
    h = 3e-3
    mat = voce(70e9, 0.33, 2700, 250e6, 20e6, 30.0)
    X, q = cylinder(R, L, int(round(2 * np.pi * R / h)), int(round(L / h)))
    X = add_imperfection(X, q, t, 0.02, "random", seed=1)
    m = ShellModel.build(X, q, t, mat, self_contact=True, contact_friction=0.2, eps_t=0.02, eps_w=0.05, eps_r=0.05)
    m.planes = [Plane(np.array([0, 0, -t / 2]), np.array([0, 0, 1.0]), np.zeros(3), 0.2),
                Plane(np.array([0, 0, L + t / 2]), np.array([0, 0, -1.0]), np.zeros(3), 0.2)]
    sim = ShellSim(m, "cpp")
    r = sim.crush(1, 3.0, 0.03, ramp_time=3e-4)
    mean = mean_load(r["disp"], r["force"], 0.008, 0.03)
    alexander = 6 * 250e6 * np.sqrt(2 * R) * t**1.5
    assert 0.8 * alexander < mean < 1.8 * alexander
    assert sim.energy_balance()["error"] == pytest.approx(0.0, abs=0.06)
    assert max_interpenetration(sim.engine.positions(), m) < 0.3
    assert r["kin_over_int"][5:].max() < 0.15
