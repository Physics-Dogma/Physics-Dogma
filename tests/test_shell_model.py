"""Shell model setup: mass scaling, time step, imperfections, hardening tables."""

import numpy as np

from src.shell import ShellModel, elastic, swift, voce
from src.shell.imperfection import add_imperfection
from src.shell.mesh import cylinder, rect_plate
from src.shell.reference import ReferenceEngine


def test_selective_mass_scaling_reaches_target_dt_and_conserves_mass_elsewhere():
    x, q = rect_plate(0.02, 0.02, 10, 10)
    x[:, 0] = np.where(x[:, 0] < 0.004, x[:, 0] * 0.1, x[:, 0])  # a few small elements
    mat = elastic(70e9, 0.3, 2700)
    plain = ShellModel.build(x, q, 1e-3, mat)
    target = 5 * plain.dt
    scaled = ShellModel.build(x, q, 1e-3, mat, target_dt=target)
    assert np.isclose(scaled.dt, 0.8 * target, rtol=1e-9)  # dt_safety times the target element step
    assert scaled.mass_added_fraction > 0
    uni = ShellModel.build(x, q, 1e-3, mat, mass_factor=25.0)
    assert np.isclose(uni.dt, 5 * plain.dt, rtol=1e-9)
    assert np.isclose(uni.mass.sum(), 25 * plain.mass.sum())
    assert np.isclose(plain.mass.sum(), 2700 * 1e-3 * 0.02 * 0.02, rtol=1e-12)


def test_imperfection_is_seeded_and_scaled_by_thickness():
    x, q = cylinder(0.05, 0.05, 40, 10)
    a = add_imperfection(x, q, 5e-4, 0.1, "random", seed=4)
    b = add_imperfection(x, q, 5e-4, 0.1, "random", seed=4)
    c = add_imperfection(x, q, 5e-4, 0.1, "random", seed=5)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    d = np.linalg.norm(a - x, axis=1)
    assert 0.3 * 5e-5 < d.std() < 2 * 5e-5 and d.max() <= 3 * 5e-5 + 1e-12
    mdl = add_imperfection(x, q, 5e-4, 0.2, "modal", modes=[(0.2, 5, 0, 0.0, 0.05, 0.0)])
    r = np.hypot(mdl[:, 0], mdl[:, 1]) - 0.05
    assert np.isclose(np.abs(r).max(), 0.2 * 5e-4, rtol=0.05)


def test_hardening_tables_and_elastic_never_yields():
    v = voce(69e9, 0.33, 2720, 254e6, 25e6, 60.0)
    assert np.isclose(v.sigma_y(0.0), 254e6) and np.isclose(v.sigma_y(0.02), 254e6 + 25e6 * (1 - np.exp(-1.2)), rtol=2e-3)
    s = swift(70e9, 0.3, 2700, 400e6, 0.01, 0.2)
    assert np.isclose(s.sigma_y(0.05), 400e6 * 0.06**0.2, rtol=2e-3)
    x, q = rect_plate(0.05, 0.05, 2, 2)
    e = ReferenceEngine(ShellModel.build(x, q, 1e-3, elastic(70e9, 0.3, 2700)))
    e.sig[:] = [5e9, 0, 0]  # far above any yield stress of a metal
    e.step(1)
    assert np.all(np.asarray(e.ep) == 0.0)
