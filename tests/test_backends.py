"""Backend selection of the MPM / LBM engines and agreement of the GPU engines with the C++ engine."""

import numpy as np
import pytest

from src.native import backends

HAVE_WARP = backends.backend_available("warp")
needs_warp = pytest.mark.skipif(not HAVE_WARP, reason="warp-lang with a CUDA device not available")
needs_cpu = pytest.mark.skipif(not backends.cpu_available(), reason="native module not built")


def test_requested_backend_argument_env_and_errors(monkeypatch):
    monkeypatch.delenv("SIM_BACKEND", raising=False)
    assert backends.requested_backend(None) == "auto"
    monkeypatch.setenv("SIM_BACKEND", "CPU")
    assert backends.requested_backend(None) == "cpu"
    assert backends.requested_backend("warp") == "warp"  # the argument wins over the environment
    with pytest.raises(ValueError, match="unknown backend"):
        backends.requested_backend("cuda")
    monkeypatch.setenv("SIM_BACKEND", "nonsense")
    with pytest.raises(ValueError):
        backends.select_backend(None)


def test_auto_order_and_explicit_unavailable(monkeypatch):
    monkeypatch.setattr(backends, "warp_available", lambda: False)
    monkeypatch.setattr(backends, "taichi_gpu_available", lambda: False)
    if backends.cpu_available():
        assert backends.select_backend("auto", "mpm") == "cpu"
    with pytest.raises(RuntimeError, match="not available"):
        backends.select_backend("warp", "lbm")
    assert "warp" not in backends.available_backends()


@needs_warp
def test_auto_prefers_warp(monkeypatch):
    monkeypatch.delenv("SIM_BACKEND", raising=False)
    assert backends.select_backend("auto") == "warp"
    assert backends.available_backends()[0] == "warp"


@needs_cpu
def test_simulation_backend_argument():
    from src.lbm import LBMSimulation, lattice_units
    from src.mpm import MPMSimulation

    m = MPMSimulation((0, 0, 0), (0.01, 0.01, 0.01), 2e-3, backend="cpu")
    assert m.backend == "cpu" and m.backend_label.startswith("C++")
    u = lattice_units(2e-3, nu=1e-6, u_char=0.5, warn=False)
    s = LBMSimulation((0, 0, 0), (0.01, 0.01, 0.01), units=u, backend="cpu")
    assert s.backend == "cpu"


def _mpm(backend):
    from src.mpm import BoxCollider, MPMSimulation

    sim = MPMSimulation((0, 0, 0), (0.04, 0.04, 0.04), 4e-3, backend=backend, wall_friction=0.3)
    sim.add_material("sand")
    sim.add_block((0.0, 0.0, 0.0), (0.02, 0.04, 0.02), 0, jitter=0.2)
    sim.set_colliders([BoxCollider(center=(0.03, 0.02, 0.01), half_extents=(0.004, 0.03, 0.01),
                                   velocity=(-0.1, 0.0, 0.0), omega=(0.0, 0.0, 0.5), friction=0.4)])
    sim.advance(0.01)
    return sim


@needs_warp
@needs_cpu
def test_warp_mpm_matches_cpu():
    a, b = _mpm("cpu"), _mpm("warp")
    assert a.steps == b.steps and a.time == pytest.approx(b.time, rel=1e-12)
    assert np.abs(a.positions - b.positions).max() < 1e-6  # float32 round-off over ~50 steps
    ca, Ra = a.collider_poses()
    cb, Rb = b.collider_poses()
    assert np.allclose(ca, cb, atol=1e-12) and np.allclose(Ra, Rb, atol=1e-12)
    Fa, Fb = a.collider_forces[0], b.collider_forces[0]
    assert np.abs(Fa - Fb).max() < 1e-3 * np.abs(Fa).max() + 1e-6
    assert np.allclose(a.wall_force, b.wall_force, rtol=1e-3, atol=1e-5)


def _mpm_contact(backend, **engine_kw):
    from src.mpm import BoxCollider, MPMSimulation

    sim = MPMSimulation((0, 0, 0), (0.04, 0.04, 0.04), 4e-3, backend=backend, wall_friction=0.3)
    if engine_kw:  # Warp engine options: rebuild the engine with them
        from src.mpm.warp_engine import WarpMPMSolver

        sim._s = WarpMPMSolver(tuple(sim.lo), tuple(sim.hi), sim.dx, (0.0, 0.0, -9.81), **engine_kw)
        for f in range(6):
            sim._s.set_wall(f, 2, 0.3)
    sim.add_material("sand")
    sim.add_block((0.0, 0.0, 0.0), (0.024, 0.04, 0.02), 0, jitter=0.5)
    sim.set_colliders([BoxCollider(center=(0.03, 0.02, 0.01), half_extents=(0.004, 0.03, 0.01),
                                   velocity=(-0.2, 0.0, 0.0), omega=(0.0, 0.0, 0.5), friction=0.4)])
    sim.advance(0.02)  # the pusher is in contact (about 2.3 N)
    return sim


@needs_warp
@needs_cpu
def test_warp_mpm_contact_matches_cpu():
    # sorted P2G with the warp-level reduction, sparse grid, float32 collider data: same results as the C++
    # engine to float32 round-off (positions) and ~1e-3 (forces, which amplify the round-off)
    a, b = _mpm_contact("cpu"), _mpm_contact("warp")
    assert a.steps == b.steps
    assert np.abs(a.positions - b.positions).max() < 5e-6
    Fa, Fb = a.collider_forces[0], b.collider_forces[0]
    assert np.linalg.norm(Fa) > 1.0 and np.abs(Fa - Fb).max() < 3e-3 * np.abs(Fa).max()
    Ta, Tb = a.collider_torques[0], b.collider_torques[0]
    assert np.abs(Ta - Tb).max() < 3e-3 * np.abs(Ta).max()
    assert np.allclose(a.wall_force, b.wall_force, rtol=3e-3, atol=1e-5)
    g = b.grid  # sparse grid: nodes outside the active blocks read as empty
    assert g.shape == a.grid.shape and g[..., 3].sum() == pytest.approx(b.total_mass(), rel=1e-5)


@needs_warp
def test_warp_mpm_sparse_equals_dense():
    a, b = _mpm_contact("warp"), _mpm_contact("warp", sparse=False)
    assert a.steps == b.steps
    assert np.abs(a.positions - b.positions).max() < 2e-6  # P2G summation order only
    assert np.allclose(a.collider_forces, b.collider_forces, rtol=2e-3, atol=1e-6)
    ga, gb = a.grid.astype(float), b.grid.astype(float)  # node mass and momentum (velocities of nearly empty
    assert np.allclose(ga[..., 3], gb[..., 3], atol=1e-5 * gb[..., 3].max())  # nodes amplify the round-off)
    pa, pb = ga[..., :3] * ga[..., 3:], gb[..., :3] * gb[..., 3:]
    assert np.allclose(pa, pb, atol=1e-3 * np.abs(pb).max())


def _lbm(backend):
    from src.lbm import LBMSimulation, Obstacle, lattice_units

    u = lattice_units(2e-3, nu=1e-6, u_char=0.5, warn=False)
    sim = LBMSimulation((0, 0, 0), (0.03, 0.02, 0.03), units=u, backend=backend)
    sim.set_fluid(box=((0, 0, 0), (0.015, 0.02, 0.02)))  # a small dam break with a moving paddle
    sim.set_obstacles([Obstacle(center=(0.024, 0.01, 0.01), half_extents=(0.002, 0.006, 0.006),
                                velocity=(-0.05, 0.0, 0.0))])
    sim.step(3)
    return sim


@needs_warp
@needs_cpu
def test_warp_lbm_matches_cpu():
    a, b = _lbm("cpu"), _lbm("warp")
    assert np.array_equal(a.flags, b.flags)
    assert np.abs(a.density_lattice - b.density_lattice).max() < 1e-5
    assert np.abs(a.fill_fraction - b.fill_fraction).max() < 1e-4
    assert a.total_mass() == pytest.approx(b.total_mass(), rel=1e-6)
    assert np.allclose(a._s.force_last(), b._s.force_last(), rtol=1e-3, atol=1e-6)
    assert a._s.mass_pool == pytest.approx(b._s.mass_pool, rel=1e-4, abs=1e-6)
