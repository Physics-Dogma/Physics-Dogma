"""Taichi MPM engine (src/mpm/taichi_engine.py) against the C++ engine, side by side.

Runs on the Taichi arch the engines pick (GPU: cuda / vulkan / metal, or ``$SIM_TAICHI_ARCH``); without
a Taichi GPU arch it falls back to Taichi's CPU arch (CI). Kernels are compiled on first use and cached
by Taichi (the first run of this file takes longer). Skipped when Taichi or the C++ engine is missing.
"""

import warnings

import numpy as np
import pytest

taichi = pytest.importorskip("taichi")

from src.native import backends  # noqa: E402

pytestmark = pytest.mark.skipif(not backends.cpu_available(), reason="needs the C++ engine for the comparison")

if not taichi.lang.impl.get_runtime().prog and not backends.taichi_gpu_available():
    from src.mpm import taichi_engine as _te

    _te.set_arch("cpu")

from src.mpm import BoxCollider, GranularMaterial, MPMSimulation  # noqa: E402


def _pair(lo, hi, dx, **kw):
    return {b: MPMSimulation(lo, hi, dx, num_threads=4, backend=b, **kw) for b in ("cpu", "taichi")}


def test_engine_selected_and_init_rule():
    from src.mpm import taichi_engine as te

    sim = MPMSimulation((0, 0, 0), (0.01, 0.01, 0.01), 2e-3, backend="taichi")
    assert sim.backend == "taichi" and isinstance(sim._s, te.TaichiMPMSolver)
    arch = te.ensure_taichi()
    assert sim._s.device == arch and te.available()
    prog = taichi.lang.impl.get_runtime().prog
    other = "vulkan" if arch != "vulkan" else "cuda"
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert te.ensure_taichi(other) == arch  # never re-initialised
    assert any("already runs" in str(x.message) for x in w)
    assert taichi.lang.impl.get_runtime().prog is prog
    from src.visualization import taichi_viewer

    assert taichi_viewer._TAICHI_INITIALIZED["arch"] is not None  # the renderer will not re-initialise


def test_short_slump_trajectory_matches_cpu():
    # sand column collapsing: 150 fixed steps, positions / velocities / stresses / plastic strain
    out = {}
    for b, sim in _pair((0, 0, 0), (0.08, 0.01, 0.05), 5e-3).items():
        mid = sim.add_material("sand")
        sim.set_wall("-y", "slip", 0.0)
        sim.set_wall("+y", "slip", 0.0)
        sim.add_block((0.0, 0.0, 0.0), (0.02, 0.01, 0.04), mid)
        for _ in range(150):
            sim.step(5e-5)
        out[b] = sim
    a, t = out["cpu"], out["taichi"]
    assert t.num_particles == a.num_particles
    assert np.abs(t.positions - a.positions).max() < 2e-6          # 0.04 % of dx
    # float32 round-off grows in the plastic flow: velocities and plastic strain agree to a few 1e-3
    assert np.abs(t.velocities - a.velocities).max() < 5e-3 * np.abs(a.velocities).max()
    tau_a, tau_t = a.kirchhoff_stress.astype(float), t.kirchhoff_stress.astype(float)
    assert np.linalg.norm(tau_t - tau_a) < 0.03 * np.linalg.norm(tau_a)  # plastic flow amplifies round-off
    qa, qt = a.plastic_strain.astype(float), t.plastic_strain.astype(float)
    assert np.linalg.norm(qt - qa) < 0.02 * np.linalg.norm(qa) and np.abs(qt - qa).max() < 5e-4
    assert t.grid.shape == a.grid.shape
    assert t._s.vmax == pytest.approx(a._s.vmax, rel=5e-3)
    assert t.suggest_dt() == pytest.approx(a.suggest_dt(), rel=5e-3)


@pytest.mark.parametrize("mat", [
    GranularMaterial(friction_angle=30.0, dp_fit="plane_strain", cohesion=40.0),
    GranularMaterial(hardening=True, dp_fit="inscribed", volume_correction=False),
    GranularMaterial(model="elastic"),
])
def test_material_options_match_cpu(mat):
    out = {}
    for b, sim in _pair((0, 0, 0), (0.06, 0.012, 0.04), 4e-3).items():
        mid = sim.add_material(mat)
        sim.add_block((0.0, 0.0, 0.0), (0.02, 0.012, 0.024), mid, velocity=(0.2, 0.0, 0.0))
        for _ in range(120):
            sim.step(6e-5)
        out[b] = sim
    a, t = out["cpu"], out["taichi"]
    assert t._s.alpha(0) == pytest.approx(a._s.alpha(0), rel=1e-12)
    assert t._s.wave_speed(0) == pytest.approx(a._s.wave_speed(0), rel=1e-12)
    assert np.abs(t.positions - a.positions).max() < 2e-6
    qa, qt = a.plastic_strain.astype(float), t.plastic_strain.astype(float)
    assert np.linalg.norm(qt - qa) <= 0.02 * np.linalg.norm(qa) and np.abs(qt - qa).max() < 5e-4
    assert np.abs(t._s.vc() - a._s.vc()).max() < 1e-4  # remembered log volume
    Fa, Ft = a.deformation_gradients, t.deformation_gradients
    assert np.abs(Ft - Fa).max() < 1e-4
    ta, tt = a.kirchhoff_stress.astype(float), t.kirchhoff_stress.astype(float)
    assert np.linalg.norm(tt - ta) < 0.03 * np.linalg.norm(ta)


def test_collider_and_wall_forces_match_cpu():
    out = {}
    for b, sim in _pair((0, 0, 0), (0.06, 0.06, 0.06), 4e-3, wall_friction=0.0).items():
        mid = sim.add_material("sand")
        table = BoxCollider(center=(0.03, 0.03, 0.01), half_extents=(0.05, 0.05, 0.01), friction=0.5)
        # a tilted, rotating paddle stirring the top of the layer
        c, s = np.cos(0.3), np.sin(0.3)
        paddle = BoxCollider(center=(0.03, 0.03, 0.034), half_extents=(0.012, 0.003, 0.008),
                             rotation=[[c, -s, 0], [s, c, 0], [0, 0, 1]], omega=(0, 0, 3.0), velocity=(0.05, 0, 0),
                             friction=0.4, mode="slip", padding=0.5e-3)
        sim.set_colliders([table, paddle])
        sim.add_block((0.0, 0.0, 0.02 + 0.5 * 4e-3), (0.06, 0.06, 0.032), mid)
        sim.advance(0.04)
        out[b] = sim
    a, t = out["cpu"], out["taichi"]
    assert t.steps == a.steps
    W = a.total_mass() * 9.81
    assert np.abs(t.collider_forces - a.collider_forces).max() < 5e-3 * W
    assert np.abs(t.collider_torques - a.collider_torques).max() < 5e-3 * W * 0.02
    assert np.abs(t.wall_force - a.wall_force).max() < 5e-3 * W
    assert np.abs(t.collider_forces_last - a.collider_forces_last).max() < 0.05 * W
    ca, Ra = a.collider_poses()
    ct, Rt = t.collider_poses()
    assert np.allclose(ct, ca, atol=1e-12) and np.allclose(Rt, Ra, atol=1e-12)


def test_mirrors_write_back_and_grow():
    sim = MPMSimulation((0, 0, 0), (0.04, 0.04, 0.04), 4e-3, backend="taichi")
    mid = sim.add_material("sand")
    sim.add_block((0, 0, 0), (0.04, 0.04, 0.012), mid)
    n = sim.num_particles
    x0 = sim.positions.copy()
    sim.positions[:, 2] += 0.003  # write-back mirror: uploaded at the next step
    sim.velocities[:, 0] = 0.1
    assert sim.positions is sim.positions  # same snapshot until the next step
    sim.step(1e-5)
    x1 = sim.positions
    assert np.all(x1[:, 2] > x0[:, 2] + 0.0029)
    assert np.median(x1[:, 0] - x0[:, 0]) == pytest.approx(1e-6, rel=0.05)  # moved with the uploaded velocity
    assert sim.deformation_gradients.shape == (n, 3, 3) and sim.kirchhoff_stress.shape == (n, 6)
    assert sim.material_ids.dtype == np.int32 and sim.masses.dtype == np.float32
    g = sim.grid
    assert g.shape == tuple(reversed(sim._s.grid_shape)) + (4,) and g[..., 3].sum() == pytest.approx(sim.total_mass(), rel=1e-5)
    # growing the particle arrays keeps the state of the old particles
    q_before = sim.velocities.copy()
    sim.add_particles([[0.02, 0.02, 0.03]], mid, velocities=[[0.0, 0.0, -0.5]])
    assert sim.num_particles == n + 1
    assert np.array_equal(sim.velocities[:n], q_before)
    assert sim.velocities[n, 2] == pytest.approx(-0.5)
    with pytest.raises(ValueError):
        sim.add_particles([[0.01, 0.01, 0.01]], 7)
    with pytest.raises(ValueError):
        sim.step(0.0)
