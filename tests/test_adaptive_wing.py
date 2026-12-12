"""Self-verifying modal wing (src/aero/flexwing/adaptive.py): residual of the full FE beam, exact local error,
global bound, fallback with basis enrichment, off switch."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.aero.flexwing.adaptive import AdaptiveSettings  # noqa: E402
from src.aero.flexwing.aircraft import FlexState  # noqa: E402
from src.aero.flexwing.scene import FlexWingSim  # noqa: E402


@pytest.fixture(scope="module")
def monitored():
    """Pure modal ROM with the bounds monitored and the full FE beam integrated under the ROM's loads."""
    sim = FlexWingSim(adaptive=AdaptiveSettings(fallback=False, reference=True))
    for _ in range(30):   # 0.5 s, 510 steps
        sim.step()
    return sim


def _step_parts(sim):
    ac = sim.ac
    s = ac.state
    wind = sim._wind_at_strips()
    rhs, out, v_b, T, V = ac.loads(s, sim.ctrl, wind)
    s0 = s.copy()
    s1 = s.copy()
    acc = ac.accelerations(s1, rhs)
    ac.advance(s1, acc, out, V)
    return ac, s0, s1, rhs, out, v_b, V, acc, wind


def test_full_loads_at_lifted_state_equal_rom_loads(monitored):
    """The lattice, gravity and apparent-mass loads are linear in the basis: the full model at the lifted state sees
    exactly the ROM's loads (so the fallback reuses them and the residual uses them)."""
    ac, s0, s1, rhs, out, v_b, V, acc, wind = _step_parts(monitored)
    u, v, a = ac._lift(s0)
    sF = FlexState(s0.p, s0.v, s0.q, s0.w, u, v, a, s0.lag)
    rhsF, outF, _, _, _ = ac.full.loads(sF, monitored.ctrl, wind)
    gF = ac.full_elastic_load(s0, out, v_b)
    scale = np.abs(rhsF).max()
    assert np.abs(rhsF[:6] - rhs[:6]).max() < 1e-12 * scale
    assert np.abs(rhsF[6:] - gF).max() < 1e-12 * scale
    assert np.abs(ac.B.T @ gF - rhs[6:]).max() < 1e-12 * scale          # Galerkin projection of the loads


def test_residual_is_galerkin_orthogonal_and_fast_path_matches(monitored):
    ac, s0, s1, rhs, out, v_b, V, acc, wind = _step_parts(monitored)
    gF = ac.full_elastic_load(s0, out, v_b)
    r = ac.residual(gF, acc[:6], s1)
    assert np.abs(ac.B.T @ r).max() < 1e-9 * np.abs(r).max()
    assert np.allclose(ac.residual_fast(s0, out, v_b, acc[:6], s1), r, rtol=0, atol=1e-13 * np.abs(gF).max())


def test_local_error_is_exact(monitored):
    """One full FE beam step from the lifted start state (same loads, same rigid accelerations) minus the lifted ROM
    step is dt^2/4 S^-1 r, and its A-norm is ||r||_{A^-1}."""
    ac, s0, s1, rhs, out, v_b, V, acc, wind = _step_parts(monitored)
    dt = ac.dt
    gF = ac.full_elastic_load(s0, out, v_b)
    r = ac.residual(gF, acc[:6], s1)
    u, v, a = ac._lift(s0)
    g = gF - ac.MF_er @ acc[:6]
    a1 = ac._solve_S(g - ac.CF @ (v + 0.5 * dt * a) - ac.KF @ (u + dt * v + 0.25 * dt * dt * a))
    u1 = u + dt * v + 0.25 * dt * dt * (a + a1)
    du = u1 - ac.B @ s1.eta
    z = ac._solve_S(r)
    assert np.abs(du - 0.25 * dt * dt * z).max() < 1e-9 * np.abs(du).max()
    A = 4.0 / dt**2 * ac.MF_ee + 2.0 / dt * ac.CF + ac.KF
    assert math.sqrt(du @ A @ du) == pytest.approx(0.5 * dt * math.sqrt(r @ z), rel=1e-8)
    # output: exact value and the Cauchy-Schwarz bound
    o = ac._outputs(r)
    for h in range(2):
        lr = ac.l_root[h] @ du[ac.sl[h]]
        assert abs(lr) == pytest.approx(o[h, 0], rel=1e-8)
        assert abs(lr) <= ac.lA_root[h] * 0.5 * dt * math.sqrt(r[ac.sl[h]] @ z[ac.sl[h]]) * (1 + 1e-12)


def test_trapezoidal_map_is_an_energy_contraction(monitored):
    """Homogeneous Newmark average-acceleration map on (u, v) of the full beam (with apparent mass and damping):
    ||L||_H <= 1 in ||(u, v)||_H^2 = u^T K u + v^T M_s v, the stability constant 1 of the global bound."""
    ac = monitored.ac
    h = 0.5 * ac.dt
    sl = ac.sl[0]
    M, C, K = ac.MF_ee[sl, sl], ac.CF[sl, sl], ac.KF[sl, sl]
    n = M.shape[0]
    Minv = np.linalg.inv(M)
    F = np.block([[np.zeros((n, n)), np.eye(n)], [-Minv @ K, -Minv @ C]])
    L = np.linalg.solve(np.eye(2 * n) - h * F, np.eye(2 * n) + h * F)
    H = np.block([[K, np.zeros((n, n))], [np.zeros((n, n)), M]])
    Lh = np.linalg.cholesky(H)
    G = Lh.T @ L @ np.linalg.inv(Lh.T)
    assert np.linalg.norm(G, 2) <= 1.0 + 1e-8


def test_global_bound_holds_and_static_estimate_tracks_the_error(monitored):
    L = monitored.ac.log
    assert len(L["ref_H"]) == len(L["t"]) > 500
    assert np.all(L["bound_H"] >= L["ref_H"] * (1 - 1e-9))               # rigorous: energy norm
    assert np.all(L["bound_root"] >= L["ref_root"] * (1 - 1e-9))         # rigorous: root bending moment
    assert np.all(L["bound_tip"] >= L["ref_tip"] * (1 - 1e-9))
    # after the start transient (0.2 s) the quasi-static (mode-acceleration) estimate is the error within 5 %
    late = L["t"] > 0.2
    eff = L["est_root"][late] / L["ref_root"][late]
    assert 0.95 < eff.min() and eff.max() < 1.05


def test_fallback_enriches_and_reprojects_exactly():
    sim = FlexWingSim(adaptive=AdaptiveSettings(tol_root_moment=0.0025, tol_tip=0.0025))
    for _ in range(3):
        sim.step()
    ac = sim.ac
    assert ac.fom_steps >= 1 and ac.wing.sizes[0] > 6
    for e in ac.events:
        assert e["reprojection_error_rel"] < 1e-10
    i = np.flatnonzero(ac.log["fallback"])
    assert np.all(ac.log["local_root"][i] < 1e-8 * ac.M_ref)              # the accepted step is the full one
    for h, b in enumerate(ac.wing.beams):
        Phi = ac.wing.halves[h]["Phi"]
        assert np.abs(Phi.T @ b.M @ Phi - np.eye(Phi.shape[1])).max() < 1e-10   # mass-orthonormal
        assert np.array_equal(Phi[:, :6], ac.V0[h])                             # the clamped modes are kept
    assert sim.log["eta"][-1].shape == (200,)                                   # logged in full FE DOFs


def test_basis_cap():
    sim = FlexWingSim(adaptive=AdaptiveSettings(tol_root_moment=1e-6, tol_tip=1e-6, r_max=8))
    for _ in range(2):
        sim.step()
    ac = sim.ac
    assert ac.fom_steps == ac.steps                    # every step over the (unreachable) tolerance
    assert max(ac.wing.sizes) == 8
    assert any(any(e["cap_active"]) for e in ac.events)
    assert np.all(np.isfinite(ac.state.eta))


def test_off_switch_reproduces_the_pure_modal_rom():
    a = FlexWingSim()
    b = FlexWingSim(adaptive=AdaptiveSettings(fallback=False))
    for _ in range(10):
        a.step()
        b.step()
    for k in ("p", "v", "q", "w", "eta", "eta_d", "lag"):
        assert np.array_equal(getattr(a.ac.state, k), getattr(b.ac.state, k))
