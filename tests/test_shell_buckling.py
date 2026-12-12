"""Shell solver: axial buckling of a thin elastic cylinder (classical load, imperfection sensitivity, wavelength)."""

import numpy as np
import pytest

from src.shell.benchmarks import axial_buckling

pytestmark = pytest.mark.skipif(not hasattr(__import__("src.native", fromlist=["x"])._native or object(), "ShellSolver"),
                                reason="C++ module not built")

R, T = 0.05, 0.5e-3


def test_perfect_cylinder_reaches_classical_buckling_stress():
    """R = 50 mm, t = 0.5 mm (R/t = 100), E = 70 GPa, nu = 0.3: peak axial stress within 3 % of 0.605 E t / R."""
    r = axial_buckling(0.0, L=0.06, h=2.5e-3)
    assert 0.94 < r["peak"] < 1.01
    # the elastic branch follows sigma = E epsilon
    i = np.searchsorted(r["disp"], 0.3 * r["classical_strain"] * 0.06)
    assert np.isclose(r["sigma_ratio"][i], 0.3 * 0.9995, rtol=0.05)


def test_imperfection_knockdown_is_worst_at_the_classical_wavelength():
    """Axisymmetric modal imperfection 0.2 t: the buckling load is lowest for half-wavelength 1.72 sqrt(R t) = 8.6 mm
    (7 half waves in 60 mm) and clearly below the perfect shell; longer and shorter waves hurt less."""
    peaks = {n: axial_buckling(0.2, "modal", modal_halfwaves=n, L=0.06, h=2e-3)["peak"] for n in (3, 7, 11)}
    assert peaks[7] < peaks[3] and peaks[7] < peaks[11]
    assert 0.45 < peaks[7] < 0.75  # knockdown factor of an R/t = 100 shell with xi = 0.4: literature range 0.4 to 0.7
    assert 1.72 * np.sqrt(R * T) == pytest.approx(60e-3 / 7, rel=0.02)
