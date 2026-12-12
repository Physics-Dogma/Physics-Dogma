"""Shell solver: plane-stress J2 plasticity (hardening curve in tension, plastic moment of a cantilever)."""

import numpy as np
import pytest

from src.shell import ShellModel, linear_hardening, voce
from src.shell.cpp_engine import CppEngine
from src.shell.mesh import rect_plate
from src.shell.reference import plane_stress_return


def test_return_map_uniaxial_and_consistency():
    """Return map on a uniaxial overshoot lands on the hardening curve; pure shear matches sigma_eq = sqrt(3) tau."""
    mat = voce(70e9, 0.3, 2700, 250e6, 30e6, 50.0)
    tab, dep = mat.yield_table()
    E, nu = np.array([70e9]), np.array([0.3])
    sig = np.array([[[400e6, 0.0, 0.0]]])
    s, ep, wp = plane_stress_return(sig, np.zeros((1, 1)), tab[None, None], np.array([[dep]]), E[None], nu[None])
    seq = np.sqrt(s[0, 0, 0] ** 2 - s[0, 0, 0] * s[0, 0, 1] + s[0, 0, 1] ** 2 + 3 * s[0, 0, 2] ** 2)
    assert np.isclose(seq, mat.sigma_y(ep[0, 0]), rtol=1e-9)
    sig = np.array([[[0.0, 0.0, 300e6]]])
    s, ep, wp = plane_stress_return(sig, np.zeros((1, 1)), tab[None, None], np.array([[dep]]), E[None], nu[None])
    assert np.isclose(np.sqrt(3) * abs(s[0, 0, 2]), mat.sigma_y(ep[0, 0]), rtol=1e-9)
    assert wp[0, 0] > 0


@pytest.mark.parametrize("hard", ["voce", "linear"])
def test_uniaxial_tension_follows_hardening_curve(hard):
    """Strip in force controlled tension: total true strain = sigma / E + ep, with ep on the hardening curve."""
    mat = voce(69e9, 0.33, 2720, 254e6, 25e6, 60.0) if hard == "voce" else linear_hardening(69e9, 0.33, 2720, 254e6, 2e9)
    L, W, t = 0.1, 0.02, 1e-3
    x, q = rect_plate(L, W, 10, 2)
    fixv = np.zeros((len(x), 3), bool); fixv[:, 2] = True; fixv[x[:, 0] < 1e-9, 0] = True; fixv[(x[:, 0] < 1e-9) & (x[:, 1] < 1e-9), 1] = True
    m = ShellModel.build(x, q, t, mat, fix_v=fixv, damping=4e4, mass_factor=1.0)
    idx = np.nonzero(x[:, 0] > L - 1e-9)[0]
    w = np.ones(len(idx)); w[0] = w[-1] = 0.5; w /= w.sum()
    m.ext_f[idx, 0] = 1.0 * t * W * w  # unit stress; scaled by the load factor (Pa)
    e = CppEngine(m)
    e.set_load(0.0)
    res = []
    for sigma in [200e6, 256e6, 262e6, 268e6]:
        s0 = e.load
        nr = int(4e-4 / m.dt / 20)
        for j in range(1, 21):  # smooth ramp, a sudden load would overshoot by up to a factor 2
            e.set_load(s0 + (sigma - s0) * (3 * (j / 20) ** 2 - 2 * (j / 20) ** 3))
            e.step(nr)
        e.step(int(6e-4 / m.dt))
        wid = e.x[idx, 1].max() - e.x[idx, 1].min()
        s_true = sigma * W / wid  # force / (t0 * current width), thickness fixed
        eps = np.log(1 + (e.x[idx, 0].mean() - L) / L)
        ep = np.asarray(e.ep)[:, 2].mean()
        res.append((sigma, s_true, eps, ep))
        assert e.energies()["kinetic"] < 1e-3 * max(e.energies()["internal"], 1e-12)
    for sigma, s_true, eps, ep in res:
        assert np.isclose(eps, s_true / 69e9 + ep, rtol=0.01, atol=2e-5)
        if ep > 1e-5:
            assert np.isclose(s_true, mat.sigma_y(ep), rtol=0.01)
    assert res[-1][3] > 0.003  # clearly plastic at the end


def _arc_curvature(xt, L):
    """Curvature of a circular arc of length L whose chord from the origin has the length of xt (x, z)."""
    from scipy.optimize import brentq

    chord = np.hypot(xt[0], xt[2])
    if chord >= L * (1 - 1e-12):
        return 0.0
    return brentq(lambda kk: 2 * np.sin(kk * L / 2) / kk - chord, 1e-6, 2 * np.pi / L * 0.999)


def test_plastic_cantilever_approaches_fully_plastic_moment():
    """Elastic perfectly plastic strip under end moment: M = Mp (1 - (ky/k)^2 / 3) for k > ky, no static state above Mp = sy b t^2 / 4."""
    E, sy, L, b, t = 70e9, 250e6, 0.2, 0.01, 2e-3
    mat = linear_hardening(E, 0.0, 2700, sy, 0.0)
    x, q = rect_plate(L, b, 20, 1)
    fixv = np.zeros((len(x), 3), bool); fixv[x[:, 0] < 1e-9] = True
    fixw = fixv.copy(); fixw[:, 2] = True  # free width (uniaxial stress); only the drilling rotation is fixed
    m = ShellModel.build(x, q, t, mat, fix_v=fixv, fix_w=fixw, mass_factor=20.0, damping=100.0, nip=7)
    tip = np.nonzero(x[:, 0] > L - 1e-9)[0]
    Mp = sy * b * t**2 / 4
    EI = E * b * t**3 / 12
    ky = 2 * sy / (E * t)
    T = 0.5
    n = int(T / m.dt)

    def run(frac, hold=False):
        m.ext_m[:] = 0
        m.ext_m[tip, 1] = -Mp * frac / len(tip)
        e = CppEngine(m)
        for k in range(0, n, 200):
            s = min(1.0, k * m.dt / (0.4 * T))
            e.set_load(1.0 if hold else s * s * (3 - 2 * s))
            e.step(200)
        return e

    e = run(0.5)
    assert np.isclose(_arc_curvature(e.x[tip].mean(0), L), 0.5 * Mp / EI, rtol=0.01)  # still elastic
    e = run(0.9)
    k9 = _arc_curvature(e.x[tip].mean(0), L)
    # continuum moment curvature law (7 Gauss points through the thickness, free width)
    assert np.isclose(k9, ky / np.sqrt(3 * (1 - 0.9)), rtol=0.05)
    assert e.energies()["kinetic"] < 1e-3 * e.energies()["internal"]
    # above the plastic moment there is no static state: the strip keeps rotating (check before it winds up)
    m.ext_m[:] = 0
    m.ext_m[tip, 1] = -1.1 * Mp / len(tip)
    e = CppEngine(m)
    for k in range(0, int(0.15 / m.dt), 200):
        e.set_load(min(1.0, k * m.dt / 0.06))
        e.step(200)
    assert np.all(np.isfinite(e.x))
    assert abs(e.w[tip, 1].mean()) > 20.0  # rad/s, still accelerating; the 0.9 Mp state is at rest
