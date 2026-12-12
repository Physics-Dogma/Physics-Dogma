"""Self-verifying ROM of the tennis ball (examples/tennis_ball, src/grasp/adaptive_dynamic.py): tolerance per impact, FEM separation, fallback in the impact, switch of the example."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "a_tennis_ball"))

import ball_rom  # noqa: E402
from ball_linear import (MASS, T_CONTACT_REF, BallDynamic, adaptive_settings, floor_face, start_drop)  # noqa: E402

KW = dict(n=6, dt=1e-3, rho_inf=1.0, penalty_alpha=20.0, impact_substeps=4)


@pytest.fixture(scope="module")
def short_basis():
    """POD modes of a short full-model impact (as test_tennis_ball.test_rom_runs_with_a_short_training)."""
    full = BallDynamic(2.0e7, 5e-5, **KW)
    floor = floor_face()
    start_drop(full, 2e-3, 3.0, floor)
    S = []
    for _ in range(8):
        full.step([], floor)
        S.append(full.z.copy())
    m3, R6 = full.m3, full.R6
    S = np.array(S).T
    Y = S * np.sqrt(m3)[:, None]
    Y -= (R6 * np.sqrt(m3)[:, None]) @ np.linalg.solve(R6.T @ (m3[:, None] * R6), (R6.T * m3) @ S)
    U, _, _ = np.linalg.svd(Y, full_matrices=False)
    return U[:, :6] / np.sqrt(m3)[:, None]


def _drop(obj, n_impacts=1, height=0.05):
    from linear_drop import LinearDrop

    run = LinearDrop(obj, height, record=False)
    run.run(n_impacts, t_max=0.5)
    return run


def _ball(monkeypatch, Phi, tmp, **kw):
    monkeypatch.setattr(BallDynamic, "_basis_path", lambda self, R_obj=None: Path(tmp) / f"basis_r{Phi.shape[1]}.npz")  # no cache file
    monkeypatch.setattr(ball_rom, "load_basis", lambda *a, **k: (Phi, {"static_modes": Phi.shape[1], "fixed_interface_modes": 0,
                                                                       "pod_energy": 1.0}))
    return BallDynamic(2.0e7, 5e-5, rom=Phi.shape[1], e_floor=0.7, **KW, **kw)


def test_tolerance_follows_the_coming_impact(monkeypatch, short_basis, tmp_path):
    """Before the impact force_ref = m v_imp / T_c with the ballistic impact speed of the present state."""
    obj = _ball(monkeypatch, short_basis, tmp_path, adaptive=adaptive_settings())
    floor = floor_face()
    start_drop(obj, 0.05, 1.0, floor)
    obj.step([], floor)
    ad = obj._adaptive
    v_imp = np.sqrt(1.0 ** 2 + 2 * 9.81 * 0.05)
    assert ad.s.force_ref == pytest.approx(MASS * v_imp / T_CONTACT_REF, rel=2e-2)
    assert ad.s.output_faces == ("floor",) and ad.s.force_tol_rel == pytest.approx(0.01)


def test_fallback_in_the_impact_preserves_fem_separation(monkeypatch, short_basis, tmp_path):
    """A verified impact approaches the force and outgoing speed of the full model."""
    obj = _ball(monkeypatch, short_basis, tmp_path, adaptive=adaptive_settings())
    run = _drop(obj)
    ad = obj._adaptive
    assert ad.stats["fom_calls"] >= 1 and obj.Phi.shape[1] > short_basis.shape[1]
    assert obj.restitution_log == ad.fom.restitution_log == []
    ref = _drop(BallDynamic(2.0e7, 5e-5, e_floor=0.7, **KW))
    pure = _drop(_ball(monkeypatch, short_basis, tmp_path))
    err_ad = abs(run.impacts[0]["peak"] / ref.impacts[0]["peak"] - 1)
    err_pure = abs(pure.impacts[0]["peak"] / ref.impacts[0]["peak"] - 1)
    assert err_ad <= err_pure + 1e-6 and err_ad < 0.02
    assert run.impacts[0]["e"] == pytest.approx(ref.impacts[0]["e"], abs=0.01)


def test_example_switch():
    import tennis_ball as tb

    assert tb.settings(tb.parse_args([]))["adaptive"] is True
    assert tb.settings(tb.parse_args(["--no-adaptive"]))["adaptive"] is False
    assert tb.settings(tb.parse_args(["--full"]))["adaptive"] is False
