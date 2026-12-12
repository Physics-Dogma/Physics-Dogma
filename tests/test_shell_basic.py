"""Shell solver: patch tests, rigid rotation, large rotation cantilever, Python / C++ agreement."""

import numpy as np
import pytest

from src.shell import Plane, ShellModel, elastic, voce
from src.shell.cpp_engine import CppEngine
from src.shell.mesh import cylinder, rect_plate
from src.shell.model import element_geometry
from src.shell.reference import ReferenceEngine

cpp = pytest.mark.skipif(not hasattr(__import__("src.native", fromlist=["x"])._native or object(), "ShellSolver"),
                         reason="C++ module not built")


def _distorted_plate(n=4, dist=0.006):
    rng = np.random.default_rng(0)
    x, q = rect_plate(0.1, 0.1, n, n)
    inner = (x[:, 0] > 1e-9) & (x[:, 0] < 0.1 - 1e-9) & (x[:, 1] > 1e-9) & (x[:, 1] < 0.1 - 1e-9)
    xs = x.copy()
    xs[inner, :2] += rng.uniform(-dist, dist, (inner.sum(), 2))
    return x, xs, q


def _global_stress(e, q):
    e1, e2, _, _, _, _, _ = element_geometry(e.x, q)
    s = np.asarray(e.sig)[:, 2]
    return (s[:, 0, None, None] * e1[:, :, None] * e1[:, None, :] + s[:, 1, None, None] * e2[:, :, None] * e2[:, None, :]
            + s[:, 2, None, None] * (e1[:, :, None] * e2[:, None, :] + e2[:, :, None] * e1[:, None, :]))


@pytest.mark.parametrize("engine_cls", [ReferenceEngine, pytest.param(CppEngine, marks=cpp)])
def test_membrane_patch_distorted_mesh(engine_cls):
    """Uniaxial tension of a distorted patch: uniform global stress in every element (constant strain patch test)."""
    x, xs, q = _distorted_plate()
    fixv = np.zeros((len(x), 3), bool)
    fixv[:, 2] = True
    fixv[x[:, 0] < 1e-9, 0] = True
    fixv[(x[:, 0] < 1e-9) & (x[:, 1] < 1e-9), 1] = True
    m = ShellModel.build(xs, q, 1e-3, elastic(70e9, 0.3, 2700), fix_v=fixv, damping=6e4)
    idx = np.nonzero(x[:, 0] > 0.1 - 1e-9)[0]
    wts = np.ones(len(idx)); wts[0] = wts[-1] = 0.5; wts /= wts.sum()
    m.ext_f[idx, 0] = 70e6 * 1e-3 * 0.1 * wts
    e = engine_cls(m)
    e.step(6000)
    G = _global_stress(e, q)
    assert np.allclose(G[:, 0, 0], 70e6, rtol=2e-3)
    assert np.abs(G[:, 1, 1]).max() < 2e-3 * 70e6 and np.abs(G[:, 0, 1]).max() < 2e-3 * 70e6
    # Poisson contraction
    assert np.isclose((e.x[idx, 1].max() - e.x[idx, 1].min()) / 0.1 - 1, -0.3 * 1e-3, rtol=2e-2)


def test_rigid_rotation_has_no_strain():
    x, q = rect_plate(0.1, 0.1, 2, 2)
    x[4, :2] += [0.007, -0.004]
    m = ShellModel.build(x, q, 1e-3, elastic(70e9, 0.3, 2700))
    for ax in [(0, 0, 1.0), (1.0, 0.5, 0.2)]:
        e = ReferenceEngine(m)
        ax = np.array(ax) / np.linalg.norm(ax)
        om, dt = 300.0, 1e-5
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        for _ in range(int(1.5 / (om * dt))):  # about 1.5 rad
            e.v = np.cross(om * ax, e.x)
            e.w = np.tile(om * ax, (len(x), 1))
            e.element_step(e.x, e.v, e.w, dt)
            th = om * dt
            e.x = e.x @ (np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K).T
        assert np.abs(e.sig).max() < 1e-4 * 70e9 * 1e-2  # below 1e-6 strain
        assert np.abs(e.qs).max() < 1e-3


def _cantilever(frac, nx=24, ny=2, backend=CppEngine):
    L, b, t, E = 12.0, 1.0, 0.1, 1.2e6
    x, q = rect_plate(L, b, nx, ny)
    fixv = np.zeros((len(x), 3), bool); fixv[x[:, 0] < 1e-9] = True
    fixw = fixv.copy()
    fixv[:, 1] = True; fixw[:, 0] = True; fixw[:, 2] = True  # symmetry: planar roll-up
    m = ShellModel.build(x, q, t, elastic(E, 0.0, 1.0), fix_v=fixv, fix_w=fixw, mass_factor=100.0, damping=0.05)
    tip = np.nonzero(x[:, 0] > L - 1e-9)[0]
    w = np.ones(len(tip)); w[0] = w[-1] = 0.5; w /= w.sum()
    I = b * t**3 / 12
    M = 2 * np.pi * E * I / L * frac
    m.ext_m[tip, 1] = -M * w
    e = backend(m)
    T = 600.0
    n = int(T / m.dt)
    for k in range(0, n, 200):
        s = min(1.0, k * m.dt / (0.5 * T)); s = s * s * (3 - 2 * s)
        e.set_load(s); e.step(200)
    th = M * L / (E * I)
    ux, uz = L * (np.sin(th) / th - 1), L * (1 - np.cos(th)) / th
    d = e.x[tip].mean(0) - x[tip].mean(0)
    return d[0], d[2], ux, uz, e


@cpp
@pytest.mark.parametrize("frac", [0.25, 0.75, 1.0])
def test_cantilever_end_moment_rolls_into_circle(frac):
    """Sze, Liu, Lo (2004) cantilever under end moment M = frac * 2 pi E I / L: tip displacement of the exact circle arc."""
    ux, uz, ux_ref, uz_ref, e = _cantilever(frac)
    assert abs(ux - ux_ref) < 2e-3 * 12.0
    assert abs(uz - uz_ref) < 2e-3 * 12.0
    assert e.energies()["kinetic"] < 1e-8


@cpp
def test_cpp_matches_python_plastic_contact_run():
    """Short crush of a plastic tube between two platens with friction: C++ equals the numpy reference to round-off."""
    x, q = cylinder(0.033, 0.03, 24, 10)
    mat = voce(69e9, 0.33, 2720, 254e6, 25e6, 60.0)
    x = x + np.random.default_rng(1).normal(0, 2e-6, x.shape)
    m = ShellModel.build(x, q, 1.03e-4, mat, self_contact=True, contact_friction=0.2)
    m.planes = [Plane(np.array([0, 0, 0.0]), np.array([0, 0, 1.0]), np.zeros(3), 0.2),
                Plane(np.array([0, 0, 0.03]), np.array([0, 0, -1.0]), np.array([0, 0, -5.0]), 0.2)]
    R, C = ReferenceEngine(m), CppEngine(m)
    R.step(400); C.step(400)
    assert np.abs(R.x - C.x).max() < 1e-12
    assert np.abs(R.sig - C.sig).max() < 1e-3  # Pa, on 1e8
    assert np.abs(R.plane_force_last - C.plane_force()).max() < 1e-6 * np.abs(R.plane_force_last).max()
    er, ec = R.energies(), C.energies()
    for k in er:
        assert np.isclose(er[k], ec[k], rtol=1e-9, atol=1e-12)
