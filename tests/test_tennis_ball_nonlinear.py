"""Tennis-ball example: hollow-shell mesh, mass, gas pressure tangent, inflated equilibrium, rigid translation, a very short impact run."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "a_tennis_ball"))

from ball_model import (G, MASS, R_OUT, WALL, Ball, ImpactSim, InnerSurface, shell_mesh)  # noqa: E402

RNG = np.random.default_rng(5)


@pytest.fixture(scope="module")
def ball():
    return Ball(E=3.0e7, beta=9e-5, n=8, n_layers=2)


def test_mesh_geometry_and_orientation():
    m = shell_mesh(8, 2)
    assert m.tets.shape[1] == 10 and m.outer.shape[1] == 6
    X = m.nodes(0.0302, 0.0335)
    on_o, on_i = np.unique(m.outer), np.unique(m.inner)
    assert np.allclose(np.linalg.norm(X[on_o], axis=1), 0.0335)
    assert np.allclose(np.linalg.norm(X[on_i], axis=1), 0.0302)
    # at least two element layers through the wall: radial distance between the two spheres is crossed by two cell layers
    assert m.n_layers >= 2
    from src.nonlinear.hyperelastic import NeoHookeanMaterial
    from src.nonlinear.solid import HyperelasticSolid

    s = HyperelasticSolid(X, m.tets, NeoHookeanMaterial(1e7, 0.49, 1000.0), "mean_dilatation")
    exact = 4.0 / 3.0 * np.pi * (0.0335**3 - 0.0302**3)
    assert abs(4 * s.V.sum() / exact - 1) < 0.01        # quarter model x 4 against the spherical shell


def test_mass_radii_and_inflated_equilibrium(ball):
    assert abs(4 * ball.m_node.sum() - MASS) < 1e-12
    info = ball.inflated_info
    assert abs(info["r_out"] - R_OUT) < 1e-6 and abs(info["r_in"] - (R_OUT - WALL)) < 1e-6
    a = ball.accel(ball.u_inf, np.zeros(ball.n_dof))        # free ball in free fall: every node accelerates at -g
    az = a[2::3][ball._free_dyn[2::3]]
    assert np.abs(az + G).max() < 5e-3 * G
    # the quarter cavity volume against the sphere
    assert abs(info["V_cavity_full"] / (4.0 / 3.0 * np.pi * (R_OUT - WALL) ** 3) - 1) < 0.01


def test_gas_volume_gradient_and_pressure_tangent(ball):
    x = ball.X0 + ball.u_inf.reshape(-1, 3)
    inner = ball.inner
    V, g = inner.volume_and_gradient(x)
    K = inner.geometric_stiffness(x)
    v = RNG.standard_normal(ball.n_dof)
    v[0::3][ball.plane_x] = 0.0
    v[1::3][ball.plane_y] = 0.0
    h = 1e-7
    xp, xm = x + h * v.reshape(-1, 3), x - h * v.reshape(-1, 3)
    Vp, gp = inner.volume_and_gradient(xp)
    Vm, gm = inner.volume_and_gradient(xm)
    assert abs((Vp - Vm) / (2 * h) - g @ v) < 1e-7 * abs(g @ v) + 1e-12
    fd = (gp - gm) / (2 * h)
    assert np.linalg.norm(K @ v - fd) < 1e-6 * np.linalg.norm(fd)
    fi = np.flatnonzero(ball._free_dyn)        # symmetric on the symmetry-constrained DOFs (the open quarter surface has edge terms)
    Kf = K[fi][:, fi]
    assert abs(Kf - Kf.T).max() < 1e-12 * abs(Kf).max()
    # complete pressure tangent: d(p g)/du = p' g g^T + p K
    p, dp = ball.gas(V)
    fp = lambda xx: ball.gas(inner.volume_and_gradient(xx)[0])[0] * inner.volume_and_gradient(xx)[1]
    fdp = (fp(xp) - fp(xm)) / (2 * h)
    ana = dp * g * (g @ v) + p * (K @ v)
    assert np.linalg.norm(ana - fdp) < 1e-6 * np.linalg.norm(fdp)


def test_rigid_translation_has_no_force_and_no_damping(ball):
    u = ball.u_inf.copy()
    u[2::3] += 0.7
    u2, f2 = ball.solid.assemble(u, tangent=False)[0], ball.solid.assemble(u, tangent=False)[1]
    f1 = ball.solid.assemble(ball.u_inf, tangent=False)[1]
    assert np.abs(f2 - f1).max() < 1e-7        # round-off of a 0.7 m shift
    t = np.zeros(ball.n_dof)
    t[2::3] = 1.0
    assert np.abs(ball.K_damp @ t).max() < 1e-9 * abs(ball.K_damp).max() + 1e-9


def test_very_short_impact_run_keeps_momentum_before_touch(ball):
    sim = ImpactSim(ball, 5.94, 1e-4, gap0=1.5e-3)          # 1.5 mm gap: touch after 0.25 ms
    for _ in range(2):
        sim.step()
    assert sim.hist["force"][-1] == 0.0
    # free fall: the COM speed changes by g dt only, the shell stays at rest shape
    assert abs(sim.hist["com_v"][-1] - (-5.94 - G * 2e-4)) < 1e-3
    for _ in range(4):
        sim.step()
    assert sim.hist["force"][-1] > 0.0                      # the floor reacts
    assert sim.hist["com_v"][-1] > -5.94                    # and decelerates the ball
