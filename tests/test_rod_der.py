"""Discrete elastic rods (src/rod): exact gradients and Hessians of the elastic energies (frames time-parallel transported),
segment distance and rounded-box distance derivatives, drag law limits, a converged implicit Euler step."""

import numpy as np
import pytest

from src.rod import der as D
from src.rod import forces as Fo
from src.rod.system import Clamp, RodParams, RodSystem


def _stencil(seed=0):
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.normal(size=(3, 3)) * 0.3 + np.array([1.0, 0.0, 0.0]), axis=0)
    th = rng.normal(size=2) * 0.5
    t = D.tangents(x)
    d1 = np.array([np.cross(t[j], [0.0, 0.0, 1.0]) for j in range(2)])
    d1 /= np.linalg.norm(d1, axis=1)[:, None]
    return x, th, t, d1


def _energy_of(q, d1, t, ref0, which):
    xx = np.stack([q[0:3], q[4:7], q[8:11]])
    tn = D.tangents(xx)
    d1n = D.transport_frames(d1, t, tn)
    ref = D.reference_twist(d1n, tn, ref0)
    m1, m2 = D.material_frames(d1n, tn, np.array([q[3], q[7]]))
    if which == "bend":
        return D.grad_hess_bend(xx[0], xx[1], xx[2], m1[0], m2[0], m1[1], m2[1], np.array([0.1, -0.2]), 0.9, 1.3)
    return D.grad_hess_twist(xx[0], xx[1], xx[2], q[3], q[7], ref[1], 0.05, 0.9, 0.7)


@pytest.mark.parametrize("which", ["bend", "twist"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_bend_twist_gradient_and_hessian(which, seed):
    x, th, t, d1 = _stencil(seed)
    ref0 = D.reference_twist(d1, t, np.zeros(2))
    q = np.concatenate([x[0], [th[0]], x[1], [th[1]], x[2]])
    G, H, _ = _energy_of(q, d1, t, ref0, which)
    E = lambda qq: _energy_of(qq, d1, t, ref0, which)[2]  # noqa: E731
    h = 1e-6
    g = np.array([(E(q + h * e) - E(q - h * e)) / (2 * h) for e in np.eye(11)])
    assert np.abs(g - G).max() < 1e-8 * max(1.0, np.abs(G).max())
    h = 1e-4
    Hfd = np.zeros((11, 11))
    for i in range(11):
        for j in range(11):
            di, dj = h * np.eye(11)[i], h * np.eye(11)[j]
            Hfd[i, j] = (E(q + di + dj) - E(q + di - dj) - E(q - di + dj) + E(q - di - dj)) / (4 * h * h)
    assert np.abs(Hfd - H).max() < 1e-6 * max(1.0, np.abs(H).max())


def test_stretch_gradient_and_hessian():
    rng = np.random.default_rng(3)
    x0, x1 = rng.normal(size=3), rng.normal(size=3)
    G, H, _ = D.grad_hess_stretch(x0, x1, 0.8, 2.0)
    q = np.concatenate([x0, x1])
    h = 1e-6
    f = lambda qq, k: D.grad_hess_stretch(qq[:3], qq[3:], 0.8, 2.0)[k]  # noqa: E731
    g = np.array([(f(q + h * e, 2) - f(q - h * e, 2)) / (2 * h) for e in np.eye(6)])
    Hfd = np.stack([(f(q + h * e, 0) - f(q - h * e, 0)) / (2 * h) for e in np.eye(6)], axis=1)
    assert np.abs(g - G).max() < 1e-8 and np.abs(Hfd - H).max() < 1e-7


@pytest.mark.parametrize("case", ["crossing", "end", "skew"])
def test_segment_distance_derivatives(case):
    rng = np.random.default_rng({"crossing": 4, "end": 5, "skew": 6}[case])
    if case == "crossing":
        X = np.array([[-1, 0, 0], [1, 0.1, 0], [0.1, -1, 0.3], [0, 1, 0.35]], float)
    elif case == "end":
        X = np.array([[0, 0, 0], [1, 0, 0], [1.3, -0.5, 0.2], [1.4, 0.6, 0.3]], float)
    else:
        X = rng.normal(size=(4, 3))
    q = X.ravel()
    Dd, g, H, *_ = Fo.segment_distance(*X)
    f = lambda qq: Fo.segment_distance(*qq.reshape(4, 3))  # noqa: E731
    h = 1e-6
    gfd = np.array([(f(q + h * e)[0] - f(q - h * e)[0]) / (2 * h) for e in np.eye(12)])
    Hfd = np.stack([(f(q + h * e)[1] - f(q - h * e)[1]) / (2 * h) for e in np.eye(12)], axis=1)
    assert np.abs(gfd - g).max() < 1e-7
    assert np.abs(Hfd - H).max() < 1e-5 * max(1.0, np.abs(H).max())


@pytest.mark.parametrize("p", [[0.3, 0.1, 0.9], [0.62, 0.53, 0.1], [0.62, 0.57, 0.1], [0.61, 0.58, 0.57], [0.1, 0.0, 0.05]])
def test_round_box_sdf_derivatives(p):
    half, r = np.array([0.6, 0.6, 0.6]), 0.05
    p = np.asarray(p, float)
    d, n, H = Fo.sdf_round_box(p, half, r)
    h = 1e-6
    nfd = np.array([(Fo.sdf_round_box(p + h * e, half, r)[0] - Fo.sdf_round_box(p - h * e, half, r)[0]) / (2 * h) for e in np.eye(3)])
    Hfd = np.stack([(Fo.sdf_round_box(p + h * e, half, r)[1] - Fo.sdf_round_box(p - h * e, half, r)[1]) / (2 * h) for e in np.eye(3)], 1)
    assert np.abs(nfd - n).max() < 1e-7 and np.abs(Hfd - H).max() < 1e-5


def test_drag_law_limits():
    # Sucker-Brauer against Lamb's Oseen solution at Re = 0.05 and the measured plateau near C_D = 1.2 at Re = 1e4
    Re = 0.05
    lamb = 8 * np.pi / (Re * (2.002 - np.log(Re)))
    assert Fo.drag_cd(Re) == pytest.approx(lamb, rel=0.08)
    assert Fo.drag_cd(1e4) == pytest.approx(1.2, abs=0.15)
    # phi' against a finite difference
    u, d, rho, mu = 0.3, 7e-5, 1.2, 1.8e-5
    p0, dp = Fo.drag_phi(u, d, rho, mu)
    h = 1e-7
    assert dp == pytest.approx((Fo.drag_phi(u + h, d, rho, mu)[0] - Fo.drag_phi(u - h, d, rho, mu)[0]) / (2 * h), rel=1e-6)


def test_clamped_rod_step_converges_and_hangs():
    L, n = 0.1, 10
    x = np.stack([np.linspace(0, L, n + 1), np.zeros(n + 1), np.zeros(n + 1)], 1)
    S = RodSystem([(x, RodParams(radius=1e-3, E=1e7, G=1e7 / 3, rho=1000), [0, 0, 1.0], None)])
    S.add_clamp(Clamp(0, x[:2], [0, 0, 1.0], np.eye(3), np.zeros(3)))
    for _ in range(5):
        info = S.step(0.01)
    assert info["res_hist"][-1] <= 1e-10 * 10 and info["iters"] <= 10
    assert S.x_of(0)[-1, 2] < 0.0
