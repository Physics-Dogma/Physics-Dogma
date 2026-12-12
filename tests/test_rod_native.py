"""Native rod engine (cpp/rod) against the Python reference (src/rod/system.py): same states, reactions and body forces to
round-off over several steps with clamps, natural curvature, drag, rigid contact with friction and rod-rod contact with
friction (GMRES path); the condensed body stiffness against a finite difference of re-solved steps."""

import numpy as np
import pytest

from src.rod.forces import ContactParams, RigidBox
from src.rod.native import NativeRodSystem, available
from src.rod.system import Clamp, NewtonSettings, RodParams, RodSystem

pytestmark = pytest.mark.skipif(not available(), reason="src/rod/_rod_native not built")


def _scene(cls):
    L, n = 0.1, 12
    s = np.linspace(0, L, n + 1)
    x = np.stack([s, np.zeros(n + 1), np.full(n + 1, 0.004)], 1)
    x2 = np.stack([np.full(n + 1, 0.06), np.linspace(-0.05, 0.05, n + 1), np.full(n + 1, 0.0052)], 1)
    x3 = np.stack([np.linspace(0.0, 0.1, n + 1), np.full(n + 1, 0.02), np.full(n + 1, 0.0006)], 1)
    par = RodParams(radius=5e-4, E=1e7, G=1e7 / 3, rho=1000)
    rest = (np.stack([0.03 * np.sin(s / 0.03), np.zeros(n + 1), 0.03 * (1 - np.cos(s / 0.03))], 1), [0, 1.0, 0])
    S = cls([(x, par, [0, 0, 1.0], rest), (x2, par, [0, 0, 1.0], None), (x3, par, [0, 0, 1.0], None)], air=(1.2, 1.8e-5),
            contact=ContactParams(k_rod=50.0, mu_rod=0.3, delta_s=1e-5), newton=NewtonSettings(max_iter=200))
    S.add_clamp(Clamp(0, x[:2], [0, 0, 1.0], np.eye(3), np.zeros(3)))
    S.add_body(RigidBox(c=[0, 0, -0.01], R=np.eye(3), half=[0.5, 0.5, 0.01], rounding=0.002, k_line=1e4, mu=0.4, name="table"))
    return S


def test_native_matches_python():
    out = []
    for cls in (RodSystem, NativeRodSystem):
        S = _scene(cls)
        infos = []
        for k in range(60):
            S.clamps[0].set_pose(np.eye(3), np.array([0.0, 0.0, 0.004 + 0.01 * k / 60]))
            infos.append(S.step(0.002))
        out.append((S.q.copy(), S.v.copy(), infos, S.energies()["total"]))
    (qa, va, ia, ea), (qb, vb, ib, eb) = out
    assert sum(i["stats"]["n_rr"] for i in ia) > 0          # the rods touched (rod-rod contact and the GMRES path ran)
    # the Newton paths may differ (the native engine adds a pair that comes into reach during a step when its Verlet list
    # is rebuilt at the end, and continues Newton); the converged states agree to the solver tolerance
    print("max |dq|", np.abs(qa - qb).max(), "max |dv|", np.abs(va - vb).max())
    assert np.abs(qa - qb).max() < 1e-10
    assert np.abs(va - vb).max() < 1e-7
    Fa, Ta = ia[-1]["clamp_wrench"][0]
    Fb, Tb = ib[-1]["clamp_wrench"][0]
    assert np.abs(Fa - Fb).max() < 1e-7 * max(1.0, np.abs(Fa).max())
    assert np.abs(ia[-1]["body_F"][0] - ib[-1]["body_F"][0]).max() < 1e-8
    assert ea == pytest.approx(eb, rel=1e-8)


@pytest.mark.parametrize("cls", [RodSystem, NativeRodSystem])
def test_condensed_stiffness_matches_resolve(cls):
    """A short rod pinched between two pads: S = -dF/dc of the pad forces against re-solved steps."""
    n = 8
    x = np.stack([np.full(n + 1, 0.0), np.zeros(n + 1), np.linspace(0.0, 0.04, n + 1)], 1)
    S = cls([(x, RodParams(radius=2e-4, E=1e8, G=1e8 / 2.8, rho=1100), [1.0, 0, 0], None)], air=(1.2, 1.8e-5),
            contact=ContactParams(delta_s=2e-7))
    h = np.array([0.009, 0.0015, 0.009])
    for sgn in (1, -1):
        S.add_body(RigidBox(c=[0, sgn * (0.0015 + 1.9e-4), 0.03], R=np.eye(3), half=h, rounding=5e-4, k_line=1e6, mu=0.5))
    for _ in range(3):
        S.step(1e-3)
    s0 = S.get_state()
    S.step(1e-3)
    K = S.condensed_stiffness([0, 1])
    F0 = np.concatenate([S.last["body_F"][0], S.last["body_F"][1]])
    eps = 1e-9
    Kfd = np.zeros((6, 6))
    for col in range(6):
        S.set_state(s0)
        b = S.bodies[col // 3]
        c = b.c.copy()
        c[col % 3] += eps
        b.set_pose(c, b.R)
        S.step(1e-3)
        F1 = np.concatenate([S.last["body_F"][0], S.last["body_F"][1]])
        Kfd[:, col] = -(F1 - F0) / eps
    assert np.abs(K - Kfd).max() < 2e-3 * np.abs(K).max()


def test_work_accounting_matches_and_closes():
    """Work of drag, contact, friction and clamp (both engines alike); with them the energy balance of every step leaves a
    non-negative remainder, the numerical dissipation of implicit Euler (here dominated by the stiff modes of the released
    stress state, omega dt >> 1, so it does not halve with dt; the first-order check is examples/thread/validate.py energy)."""
    rem = {}
    for cls in (RodSystem, NativeRodSystem):
        for sub in (0, 1):
            S = _scene(cls)
            S.ns.min_cut = sub
            D = 0.0
            for k in range(20):
                S.clamps[0].set_pose(np.eye(3), np.array([0.0, 0.0, 0.004 + 0.01 * k / 60]))
                e0 = S.energies()["total"]
                i = S.step(0.002)
                W = sum(i[key] for key in ("W_drag", "W_body_n", "W_body_f", "W_rr_n", "W_rr_f", "W_clamp"))
                d = W - (S.energies()["total"] - e0)
                assert d > -1e-12
                D += d
            rem[(cls.__name__, sub)] = D
    assert rem[("RodSystem", 0)] == pytest.approx(rem[("NativeRodSystem", 0)], rel=1e-6)
    assert rem[("RodSystem", 1)] == pytest.approx(rem[("NativeRodSystem", 1)], rel=1e-6)
