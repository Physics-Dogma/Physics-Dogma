"""Fast checks of the MLS-MPM engine on every available backend (C++ CPU, Warp, Taichi; a backend that
cannot run here is skipped)."""

import numpy as np
import pytest

from src.mpm import GRAVEL, SAND, BoxCollider, GranularMaterial, MPMSimulation
from src.native import backends


@pytest.fixture(autouse=True, params=["cpu", "warp", pytest.param("taichi", marks=pytest.mark.slow)])
def backend(request, monkeypatch):
    """Every test of this module runs once per backend (selected through SIM_BACKEND); the Taichi runs take
    minutes (kernel compilation), so they only run with --runslow."""
    if not backends.backend_available(request.param, "mpm"):
        pytest.skip(f"{request.param} backend not available")
    monkeypatch.setenv("SIM_BACKEND", request.param)
    return request.param


def _block_sim(dx=4e-3, L=0.04, h=0.012, **kw):
    sim = MPMSimulation((0, 0, 0), (L, L, 0.04), dx, num_threads=4, **kw)
    mid = sim.add_material("sand")
    sim.add_block((0, 0, 0), (L, L, h), mid)
    return sim


def test_presets_and_wave_speed():
    assert GRAVEL.friction_angle > SAND.friction_angle
    assert GRAVEL.density > SAND.density
    lam = SAND.E * SAND.nu / ((1 + SAND.nu) * (1 - 2 * SAND.nu))
    mu = SAND.E / (2 * (1 + SAND.nu))
    assert SAND.wave_speed == pytest.approx(np.sqrt((lam + 2 * mu) / SAND.density))
    with pytest.raises(ValueError):
        MPMSimulation((0, 0, 0), (0.01, 0.01, 0.01), 1e-3).add_material("unobtainium")


def test_dp_fit_alpha():
    sim = MPMSimulation((0, 0, 0), (0.01, 0.01, 0.01), 1e-3)
    s = np.sin(np.radians(30.0))
    ids = [sim.add_material(GranularMaterial(friction_angle=30.0, dp_fit=f)) for f in ("compression", "plane_strain", "inscribed")]
    A = [6 * s / (np.sqrt(3) * (3 - s)), s, 3 * s / np.sqrt(9 + 3 * s * s)]
    for i, a in zip(ids, A):
        assert sim._s.alpha(i) == pytest.approx(np.sqrt(2) * a / 3)
    # Klar et al.: alpha = sqrt(2/3) 2 sin(phi) / (3 - sin(phi))
    assert sim._s.alpha(ids[0]) == pytest.approx(np.sqrt(2 / 3) * 2 * s / (3 - s))


def test_free_fall_single_particle():
    sim = MPMSimulation((0, 0, 0), (0.1, 0.1, 0.1), 1e-2, max_dt=1e-3)
    sim.add_material("sand")
    sim.add_particles([[0.05, 0.05, 0.08]], 0, volumes=1e-9)
    dt, n = 1e-3, 100
    for _ in range(n):
        sim.step(dt)
    # symplectic Euler: v_n = -g n dt, z_n = z0 - g dt^2 n (n + 1) / 2
    assert sim.velocities[0, 2] == pytest.approx(-9.81 * n * dt, rel=1e-5)
    assert sim.positions[0, 2] == pytest.approx(0.08 - 9.81 * dt * dt * n * (n + 1) / 2, rel=1e-5)
    assert abs(sim.positions[0, 0] - 0.05) < 1e-7


def test_layer_at_rest_carries_its_weight():
    sim = _block_sim()
    m = sim.total_mass()
    assert m == pytest.approx(SAND.density * 0.04 * 0.04 * 0.012, rel=1e-6)
    sim.advance(0.08)
    sim.advance(0.04)
    W = sim.wall_force
    assert W[2] == pytest.approx(m * 9.81, rel=0.03)
    assert abs(W[0]) < 1e-3 * m * 9.81 and abs(W[1]) < 1e-3 * m * 9.81
    assert sim.kinetic_energy() < 1e-6 * m * 9.81 * 0.012
    x = sim.positions
    assert np.all(x >= -sim.dx) and np.all(x[:, 2] < 0.012 + sim.dx)
    assert sim.total_mass() == pytest.approx(m, rel=1e-7)


def test_collider_supports_weight_and_reports_force():
    dx = 4e-3
    # frictionless side walls, so that no weight is carried by wall friction (Janssen effect)
    sim = MPMSimulation((0, 0, 0), (0.06, 0.06, 0.06), dx, num_threads=4, wall_friction=0.0)
    mid = sim.add_material("sand")
    table = BoxCollider(center=(0.03, 0.03, 0.01), half_extents=(0.05, 0.05, 0.01), mode="separate", friction=0.5)
    sim.set_colliders([table])
    sim.add_block((0.0, 0.0, 0.02 + 0.5 * dx), (0.06, 0.06, 0.032), mid)
    m = sim.total_mass()
    sim.advance(0.08)
    sim.advance(0.04)
    F = sim.collider_forces[0]
    # the table pushes the sand up with its weight; the floor carries nothing
    assert F[2] == pytest.approx(m * 9.81, rel=0.05)
    assert abs(sim.wall_force[2]) < 0.05 * m * 9.81
    c, R = sim.collider_poses()
    assert np.allclose(c[0], table.center) and np.allclose(R[0], np.eye(3))


def test_moving_collider_pushes_material_and_moves():
    sim = _block_sim(L=0.04, h=0.012)
    sim.advance(0.05)
    pusher = BoxCollider(center=(-0.004, 0.02, 0.01), half_extents=(0.004, 0.03, 0.01), velocity=(0.2, 0, 0), friction=0.3)
    sim.set_colliders([pusher])
    T = 0.05
    sim.advance(T)
    c, _ = sim.collider_poses()
    assert c[0, 0] == pytest.approx(-0.004 + 0.2 * T, rel=1e-6)
    assert sim.collider_forces[0, 0] > 0.0  # pushes the sand towards +x
    assert sim.time == pytest.approx(0.1, rel=1e-9)


def test_rotating_collider_pose():
    sim = MPMSimulation((0, 0, 0), (0.02, 0.02, 0.02), 2e-3)
    sim.add_material("sand")
    w = np.array([0.0, 0.0, np.pi])  # half a turn per second
    sim.set_colliders([BoxCollider(center=(0.01, 0.01, 0.01), half_extents=(0.002, 0.004, 0.002), omega=w)])
    sim.advance(0.5)
    _, R = sim.collider_poses()
    assert np.allclose(R[0], [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-9)


def test_deterministic_and_writable_positions(backend):
    a = _block_sim(h=0.02)
    b = _block_sim(h=0.02)
    assert a.backend == backend
    a.positions[:, 2] += 0.003  # writable (CPU: zero-copy view; GPU: host copy uploaded before the next step)
    b.positions[:, 2] += 0.003
    for s in (a, b):
        for _ in range(30):
            s.step(2e-5)
    if backend == "cpu":  # bitwise deterministic for a fixed thread count
        assert np.array_equal(a.positions, b.positions)
        assert np.array_equal(a.velocities, b.velocities)
    else:  # GPU P2G uses float atomics: round-off differences (amplified by the stiff contact), not bitwise
        assert np.allclose(a.positions, b.positions, rtol=0, atol=1e-7)
        assert np.allclose(a.velocities, b.velocities, rtol=0, atol=0.01 * np.abs(a.velocities).max())
    assert a.positions[:, 2].min() > 0.0029  # jittered seeding: the lowest particles started just above 3 mm


def test_zero_copy_view_on_cpu(backend):
    if backend != "cpu":
        pytest.skip("zero-copy views only on the CPU engine")
    sim = _block_sim(h=0.008)
    x = sim.positions
    sim.step(1e-5)
    assert np.shares_memory(x, sim.positions) and np.array_equal(x, sim.positions)


def test_sand_block_slumps_but_elastic_block_stands():
    out = {}
    for model in ("sand", "elastic"):
        sim = MPMSimulation((0, 0, 0), (0.08, 0.01, 0.05), 5e-3, num_threads=4)
        mid = sim.add_material(SAND.with_(model=model))
        sim.set_wall("-y", "slip", 0.0)
        sim.set_wall("+y", "slip", 0.0)
        sim.add_block((0.0, 0.0, 0.0), (0.02, 0.01, 0.04), mid)
        sim.advance(0.2)
        out[model] = float(sim.positions[:, 0].max())
    assert out["sand"] > 0.04  # runs out along the floor
    assert out["elastic"] < 0.025  # an elastic column only bulges


def test_add_block_stratified_jitter(backend):
    sim = MPMSimulation((0, 0, 0), (0.02, 0.02, 0.02), 4e-3)
    mid = sim.add_material("sand")
    sim.add_block((0.0, 0.0, 0.0), (0.012, 0.012, 0.008), mid, seed=3)
    x = sim.positions.astype(float)
    h = sim.dx / 2
    assert len(x) == 6 * 6 * 4
    cell = np.floor(x / h).astype(int)  # one particle in every sub-cell, at a random point of it
    assert len({tuple(c) for c in cell}) == len(x)
    frac = x / h - cell
    assert frac.std() > 0.2 and np.all((x >= 0) & (x <= [0.012, 0.012, 0.008]))
    b = MPMSimulation((0, 0, 0), (0.02, 0.02, 0.02), 4e-3)
    b.add_block((0.0, 0.0, 0.0), (0.012, 0.012, 0.008), b.add_material("sand"), seed=3)
    assert np.array_equal(b.positions, sim.positions)  # reproducible
    c = MPMSimulation((0, 0, 0), (0.02, 0.02, 0.02), 4e-3)
    c.add_block((0.0, 0.0, 0.0), (0.012, 0.012, 0.008), c.add_material("sand"), jitter=0.0)
    assert np.allclose(np.unique(np.round(c.positions[:, 0], 7)), h * (0.5 + np.arange(6)))  # lattice on request


def test_heap_shape_of_a_cone(backend):
    from src.mpm.analysis import heap_shape

    rng = np.random.default_rng(0)
    R, phi, hp = 0.03, 33.0, 1e-3
    H = R * np.tan(np.radians(phi))
    g = np.arange(-R, R, hp)
    X, Y, Z = np.meshgrid(g, g, np.arange(0.5 * hp, H, hp), indexing="ij")
    P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1) + rng.uniform(-0.5, 0.5, (X.size, 3)) * hp
    P = P[P[:, 2] <= H * (1 - np.hypot(P[:, 0], P[:, 1]) / R)]
    s = heap_shape(P, 2e-3)
    assert s["angle_deg"] == pytest.approx(phi, abs=2.0)
    assert s["angle_gradient_deg"] == pytest.approx(phi, abs=2.5)
    assert s["height"] == pytest.approx(H, abs=2e-3)
    assert s["radius"] == pytest.approx(R * (1 - 3e-3 / H), rel=0.1)  # footprint thicker than 1.5 cells
