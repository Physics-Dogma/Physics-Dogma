"""Linear tennis ball (examples/a_tennis_ball): hollow mesh and mass, linearised gas, floating-frame drop, ROM path."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "a_tennis_ball"))

import ball_rom  # noqa: E402
from ball_linear import (G, MASS, P0_GAUGE, P_ATM, R_OUT, WALL, BallDynamic, ball_mesh, com_world_velocity, floor_face,  # noqa: E402
                         start_drop)


def _drop(obj, steps, v_in=5.94, gap=6e-3):
    floor = floor_face()
    start_drop(obj, gap, v_in, floor)
    out = []
    for _ in range(steps):
        st = obj.step([], floor)
        out.append((float(st.forces["floor"].normal), float(com_world_velocity(obj)[2])))
    return out


@pytest.fixture(scope="module")
def ball():
    return BallDynamic(2.0e7, 2.2e-4, n=6, dt=5e-4, rho_inf=1.0, penalty_alpha=20.0, impact_substeps=4)


def test_mesh_hollow_ball_radii_and_volumes():
    om, shell = ball_mesh(6, 2)
    r = np.linalg.norm(om.nodes, axis=1)
    assert abs(r.max() - R_OUT) < 1e-12
    tris = om.mesh.surface_tris                       # the boundary of the filled ball is the outer sphere
    assert np.allclose(np.linalg.norm(om.nodes[tris], axis=2), R_OUT)
    from ball_linear import t10_volumes

    vol = t10_volumes(om.nodes, om.tets)
    shell_exact = 4 / 3 * np.pi * (R_OUT**3 - (R_OUT - WALL) ** 3)
    assert abs(vol[shell].sum() / shell_exact - 1) < 0.05
    assert abs(vol.sum() / (4 / 3 * np.pi * R_OUT**3) - 1) < 0.02
    assert shell.sum() > 0 and (~shell).sum() > 0


def test_mass_and_rigid_translation(ball):
    floor = floor_face()
    start_drop(ball, 1e-3, 0.0, floor)
    assert abs(ball.m3.sum() / 3 - MASS) < 1e-12
    t = np.zeros(ball.solid.n_dof)
    t[2::3] = 1.0
    assert np.abs(ball.solid.K @ t).max() < 1e-7 * abs(ball.solid.K).max()


def test_gas_core_is_the_linearised_ideal_gas(ball):
    # uniform dilation u = eps x: the gas core stores 1/2 kappa V0 (dV/V0)^2 with kappa = gamma p_abs0
    K = ball._gas_solid.K
    eps = 1e-4
    u = (eps * ball.om.nodes).reshape(-1)
    E_gas = 0.5 * u @ (K @ u)
    core = ~ball.shell
    from ball_linear import t10_volumes

    V = t10_volumes(ball.om.nodes, ball.om.tets[core]).sum()
    kappa = 1.4 * (P_ATM + P0_GAUGE)
    assert abs(E_gas / (0.5 * kappa * V * (3 * eps) ** 2) - 1) < 0.01


def test_free_fall_then_bounce_momentum(ball):
    out = _drop(ball, 8)
    assert out[0][0] == 0.0 and abs(out[0][1] - (-5.94 - G * 5e-4)) < 2e-3      # free fall at g before the touch
    assert max(f for f, _ in out) > 50.0                                          # the floor reacts
    assert out[-1][1] > -5.94 + 1.0                                               # and the ball is decelerated


def test_rom_runs_with_a_short_training(monkeypatch):
    """The reduced model (floating frame + POD modes of a short full-model run) follows the full model over the first impact."""
    full = BallDynamic(2.0e7, 2.2e-4, n=6, dt=5e-4, rho_inf=1.0, penalty_alpha=20.0, impact_substeps=4)
    floor = floor_face()
    start_drop(full, 6e-3, 5.94, floor)
    S = []
    for _ in range(10):
        full.step([], floor)
        S.append(full.z.copy())
    m3, R6 = full.m3, full.R6
    Y = np.array(S).T * np.sqrt(m3)[:, None]
    Y -= (R6 * np.sqrt(m3)[:, None]) @ np.linalg.solve(R6.T @ (m3[:, None] * R6), (R6.T * m3) @ np.array(S).T)
    U, s, _ = np.linalg.svd(Y, full_matrices=False)
    Phi = U[:, :8] / np.sqrt(m3)[:, None]
    monkeypatch.setattr(ball_rom, "load_basis", lambda *a, **k: (Phi, {"static_modes": 8, "fixed_interface_modes": 0, "pod_energy": 1.0}))
    rom = BallDynamic(2.0e7, 2.2e-4, n=6, dt=5e-4, rho_inf=1.0, penalty_alpha=20.0, impact_substeps=4, rom=8)
    a = _drop(full, 10)
    b = _drop(rom, 10)
    assert rom.reduced and rom.Phi.shape[1] == 8
    assert abs(b[-1][1] - a[-1][1]) < 0.15 * abs(a[-1][1] - (-5.94)) + 0.05


def test_legacy_floor_coefficient_cannot_change_fem_separation():
    """Loading an older calibration must give the same FEM impact."""
    from linear_drop import LinearDrop

    res = {}
    for e_floor in (None, 0.7):
        obj = BallDynamic(2.0e7, 5e-5, n=6, dt=1e-3, rho_inf=1.0, penalty_alpha=20.0, impact_substeps=4, e_floor=e_floor)
        run = LinearDrop(obj, 0.05, record=False)
        run.run(1, t_max=0.5)
        res[e_floor] = (run.impacts[0], obj)
    assert res[0.7][0]["v_out"] == pytest.approx(res[None][0]["v_out"], abs=1e-12)
    assert res[0.7][0]["t_leave"] == res[None][0]["t_leave"]
    assert res[0.7][1].restitution_log == []


def test_fem_separation_native_matches_python():
    from linear_drop import LinearDrop

    out = []
    for use_native in (True, False):
        obj = BallDynamic(2.0e7, 5e-5, n=6, dt=1e-3, rho_inf=1.0, penalty_alpha=20.0, impact_substeps=4, e_floor=0.7)
        run = LinearDrop(obj, 0.05, record=False)
        if not use_native:
            obj._native = None
        run.run(2, t_max=1.0)
        out.append((obj._native is not None, [im["e"] for im in run.impacts], [im["v_out"] for im in run.impacts], obj.restitution_log))
    assert len(out[0][1]) == 2
    assert out[0][1] == pytest.approx(out[1][1], rel=1e-6)
    assert out[0][2] == pytest.approx(out[1][2], rel=1e-6)
    assert out[0][3] == out[1][3] == []
