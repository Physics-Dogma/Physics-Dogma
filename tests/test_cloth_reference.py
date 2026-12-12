"""Python reference of the cloth solver (src/cloth/reference.py): derivatives, bending calibration, invariances, CCD."""

import numpy as np
import pytest
import scipy.sparse as sp

from src.cloth.mesh import grid_sheet
from src.cloth.params import ClothParams
from src.cloth.reference import ClothReference, accd, box_obstacle, capsule_obstacle, distance


def _cylinder(m, R, axis):
    uv = m.uv - m.uv.mean(axis=0)
    if axis == "diag":
        s, t = (uv[:, 0] + uv[:, 1]) / np.sqrt(2), (uv[:, 0] - uv[:, 1]) / np.sqrt(2)
    elif axis == "warp":
        s, t = uv[:, 0], uv[:, 1]
    else:
        s, t = uv[:, 1], uv[:, 0]
    return np.c_[R * np.sin(s / R), t, R * (1 - np.cos(s / R))]


@pytest.mark.parametrize("axis", ["warp", "weft", "diag"])
def test_bending_cylinder(axis):
    """1/2 x^T Q x on a cylinder -> B kappa^2 / 2 per area; the error is the free-edge strip of half a cell (same in every direction)."""
    for n, expect in ((21, 0.901), (41, 0.950), (81, 0.975)):
        m = grid_sheet(0.2, 0.2, n, n)
        Q = m.bending_matrix(1.0)
        X = _cylinder(m, 0.1, axis)
        E = 0.5 * sum(X[:, d] @ (Q @ X[:, d]) for d in range(3))
        assert abs(E / (0.5 * 100.0 * 0.04) - expect) < 2e-3


def test_bending_rigid_motion():
    m = grid_sheet(0.1, 0.1, 11, 11)
    Q = m.bending_matrix(1.0)
    th = 0.7
    Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1.0]])
    X = m.X @ Rz.T + np.array([0.3, -0.2, 0.5])
    scale = 0.5 * sum(abs(X[:, d]) @ (abs(Q) @ abs(X[:, d])) for d in range(3))
    assert 0.5 * sum(X[:, d] @ (Q @ X[:, d]) for d in range(3)) < 1e-12 * scale


def _setup(seed=0):
    rng = np.random.default_rng(seed)
    m = grid_sheet(0.05, 0.05, 6, 6)
    c = ClothReference(m, obstacles=[box_obstacle([-1, -1, -0.1], [1, 1, -0.0005]),
                                     capsule_obstacle([0.02, -0.1, 0.006], [0.02, 0.1, 0.006], 0.004)])
    x = m.X + 1e-3 * rng.normal(size=m.X.shape)
    x[:, 2] = -0.0001 + 4e-4 * rng.random(m.n)
    c.x, c.v = x.copy(), 0.1 * rng.normal(size=x.shape)
    XO = [o.V.copy() for o in c.obstacles]
    c._lag_friction(c._all_positions(c.x, XO))
    c._drag_setup(c.x)
    return c, rng, XO


def test_membrane_gradient_and_hessian():
    rng = np.random.default_rng(1)
    m = grid_sheet(0.05, 0.05, 6, 6)
    c = ClothReference(m)
    x = (m.X + 1e-5 * rng.normal(size=m.X.shape)) * 1.01          # in tension: the Hessian is exact
    e, g, H = c._membrane(x)
    d = rng.normal(size=x.shape)
    fd = (c._membrane(x + 1e-7 * d, grad=False) - c._membrane(x - 1e-7 * d, grad=False)) / 2e-7
    assert abs(fd - np.sum(g * d)) < 1e-6 * abs(fd)
    gp, gm = c._membrane(x + 1e-7 * d, hess=False)[1], c._membrane(x - 1e-7 * d, hess=False)[1]
    dof = (3 * m.tris[:, :, None] + np.arange(3)).reshape(-1, 9)
    Hg = sp.csr_matrix((H.ravel(), (np.repeat(dof, 9, axis=1).ravel(), np.tile(dof, (1, 9)).ravel())), shape=(3 * m.n, 3 * m.n))
    Hd = Hg @ d.ravel()
    assert np.linalg.norm((gp - gm).ravel() / 2e-7 - Hd) < 1e-6 * np.linalg.norm(Hd)


def test_total_gradient_with_contact_friction_drag():
    c, rng, XO = _setup()
    h = 5e-3
    x_n = c.x.copy()
    xt = x_n + h * c.v
    x1 = x_n + 5e-5 * rng.normal(size=x_n.shape)
    e, g, _ = c._energy(x1, XO, x_n, XO, xt, h)
    assert c.n_active > 10 and len(c._fric) > 10
    for _ in range(3):
        d = 1e-4 * rng.normal(size=x_n.shape)
        ep = c._energy(x1 + 1e-6 * d, XO, x_n, XO, xt, h, hess=False)[0]
        em = c._energy(x1 - 1e-6 * d, XO, x_n, XO, xt, h, hess=False)[0]
        fd = (ep - em) / 2e-6
        assert abs(fd - np.sum(g[: c.n] * d)) < 1e-5 * max(abs(fd), 1e-9)


def test_accd_is_conservative():
    rng = np.random.default_rng(3)
    for kind in (0, 1, 2):
        for _ in range(50):
            X = rng.normal(size=(4, 3)) * 0.01
            if kind == 2:
                X[3] = X[2]
            P = rng.normal(size=(4, 3)) * 0.02
            if kind == 2:
                P[3] = P[2]
            xi = 1e-4
            d0 = distance(kind, X)
            if d0 <= 2 * xi:
                continue
            t = accd(kind, X, P, xi)
            ts = np.linspace(0, t, 200)
            assert min(distance(kind, X + s * P) for s in ts) > xi


def test_free_fall_and_energy_of_a_flat_sheet():
    """A sheet in free fall without air is a rigid translation: exact parabola from implicit Euler (no deformation)."""
    m = grid_sheet(0.05, 0.05, 6, 6, origin=(0, 0, 1.0))
    p = ClothParams()
    p.drag = False
    p.solver.integrator = "euler"
    c = ClothReference(m, p, self_contact=False)
    h = p.solver.h
    for _ in range(10):
        c.step()
    # implicit Euler: v_k = -g k h, x_k = x0 - g h^2 k (k + 1) / 2
    k = 10
    assert np.allclose(c.v[:, 2], -9.80665 * k * h, atol=1e-6)
    assert np.allclose(c.x[:, 2], 1.0 - 9.80665 * h * h * k * (k + 1) / 2, atol=1e-8)


def test_bdf2_free_fall_is_exact():
    """BDF2 is exact for the parabola of a free fall; the error of the first (implicit Euler) step decays with the spurious root 1/3."""
    m = grid_sheet(0.05, 0.05, 6, 6, origin=(0, 0, 1.0))
    p = ClothParams()
    p.drag = False
    p.solver.integrator = "bdf2"
    c = ClothReference(m, p, self_contact=False)
    h = p.solver.h
    zs = []
    for _ in range(10):
        c.step()
        zs.append(c.x[0, 2])
    r = np.diff(zs, 2) / (-9.80665 * h * h)
    k = np.arange(len(r))
    assert np.all(np.abs(r - 1.0) <= 0.12 * (1.0 / 3.0) ** k + 1e-9)
