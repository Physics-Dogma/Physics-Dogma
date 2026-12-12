"""Taichi free-surface LBM engine (src/lbm/taichi_engine.py) against the C++ engine, side by side.

Runs on the Taichi arch the engines pick (GPU: cuda / vulkan / metal, or ``$SIM_TAICHI_ARCH``); without
a Taichi GPU arch it falls back to Taichi's CPU arch (CI). Kernels are compiled on first use and cached
by Taichi (the first run of this file takes longer). Skipped when Taichi or the C++ engine is missing.
"""

import numpy as np
import pytest

taichi = pytest.importorskip("taichi")

from src.native import backends  # noqa: E402

pytestmark = pytest.mark.skipif(not backends.cpu_available(), reason="needs the C++ engine for the comparison")

if not taichi.lang.impl.get_runtime().prog and not backends.taichi_gpu_available():
    from src.mpm import taichi_engine as _te

    _te.set_arch("cpu")

from src.lbm import FLUID, INTERFACE, MOVING, LBMSimulation, Obstacle, lattice_units  # noqa: E402


def _pair(lo, hi, dx=2e-3, u_char=0.6, **kw):
    units = lattice_units(dx, nu=1e-6, u_char=u_char, warn=False)
    return {b: LBMSimulation(lo, hi, units=units, num_threads=4, backend=b, **kw) for b in ("cpu", "taichi")}


def _liquid(sim):
    return (sim.flags & (FLUID | INTERFACE)) > 0


def test_engine_selected_and_fields():
    from src.lbm.taichi_engine import TaichiLBMSolver

    sims = _pair((0, 0, 0), (0.02, 0.016, 0.024))
    for sim in sims.values():
        solid = np.zeros(sim.shape, bool)
        solid[4:6, 3:5, 0:3] = True  # a static block on the floor
        sim.set_fluid(box=((0, 0, 0), (0.02, 0.016, 0.012)), solid=solid, velocity=(0.05, 0.0, 0.0))
    a, t = sims["cpu"], sims["taichi"]
    assert isinstance(t._s, TaichiLBMSolver) and t.backend == "taichi"
    for name in ("flags", "phi", "mass", "rho", "u", "f", "obstacle_id"):
        fa, ft = getattr(a._s, name)(), getattr(t._s, name)()
        assert fa.shape == ft.shape and fa.dtype == ft.dtype, name
        assert np.allclose(ft, fa, rtol=0, atol=2e-7), name
    assert t.total_mass() == pytest.approx(a.total_mass(), rel=1e-7)


def test_sloshing_fields_match_cpu():
    # a tank with a moving start and a static wall block: 120 steps, every lattice field compared
    sims = _pair((0, 0, 0), (0.024, 0.016, 0.024))
    for sim in sims.values():
        solid = np.zeros(sim.shape, bool)
        solid[5:7, :, 0:2] = True
        sim.set_fluid(box=((0, 0, 0), (0.012, 0.016, 0.014)), solid=solid, velocity=(0.1, 0.0, 0.0))
        sim.step(120)
    a, t = sims["cpu"], sims["taichi"]
    agree = np.mean(t.flags == a.flags)
    assert agree > 0.995
    both = _liquid(a) & _liquid(t) & (t.flags == a.flags)
    assert np.abs(t.density_lattice[both] - a.density_lattice[both]).max() < 2e-5
    assert np.abs(t.velocity_lattice[both] - a.velocity_lattice[both]).max() < 2e-4
    assert np.abs(t.fill_fraction - a.fill_fraction).sum() < 0.01 * a.fill_fraction.sum()
    m0 = a.initial_mass
    assert abs(t.total_mass() - t.initial_mass) < 1e-6 * m0
    assert t._s.clamped == a._s.clamped
    assert np.abs(t.wall_force - a.wall_force).max() < 1e-3 * m0 * 9.81


def test_moving_obstacle_forces_and_pool_match_cpu():
    sims = _pair((0, 0, 0), (0.03, 0.03, 0.04))
    for sim in sims.values():
        sim.set_fluid(box=((0, 0, 0), (0.03, 0.03, 0.022)))
        c, s = np.cos(0.4), np.sin(0.4)
        sim.set_obstacles([Obstacle(center=(0.012, 0.015, 0.012), half_extents=(0.004, 0.006, 0.004),
                                    rotation=[[c, 0, s], [0, 1, 0], [-s, 0, c]], velocity=(0.08, 0.0, 0.02),
                                    omega=(0.0, 4.0, 0.0)),
                           Obstacle(center=(0.022, 0.015, 0.03), half_extents=(0.003, 0.01, 0.004), velocity=(0, 0, -0.1))])
        sim.advance(0.02)
    a, t = sims["cpu"], sims["taichi"]
    assert t.steps == a.steps
    # the rotated box is voxelised in float32 (the C++ engine: double); a cell centre within ~1e-6 cells of
    # its faces can come out differently, the axis-aligned box exactly as the C++ engine
    ida, idt = a._s.obstacle_id(), t._s.obstacle_id()
    assert np.count_nonzero(idt != ida) <= 0.01 * np.count_nonzero(ida >= 0)
    assert np.array_equal(idt == 1, ida == 1)
    assert np.mean(t.flags == a.flags) > 0.995
    Fa, Ft = a.obstacle_forces, t.obstacle_forces
    assert np.abs(Ft - Fa).max() < 2e-3 * np.abs(Fa).max()
    assert np.abs(t.obstacle_torques - a.obstacle_torques).max() < 5e-3 * np.abs(a.obstacle_torques).max()
    assert np.abs(t.wall_force - a.wall_force).max() < 2e-3 * np.abs(a.wall_force).max()
    ra, rt = a.mass_report(), t.mass_report()
    m0 = ra["initial"]
    assert abs(rt["relative_change"]) < 1e-5
    assert rt["pool_pending"] == pytest.approx(ra["pool_pending"], abs=1e-3 * m0)
    assert rt["displaced_by_obstacles"] == pytest.approx(ra["displaced_by_obstacles"], rel=1e-3)
    assert t._s.mass_injected == pytest.approx(a._s.mass_injected, rel=1e-3, abs=1e-3)
    ca, Ra = a.obstacle_poses()
    ct, Rt = t.obstacle_poses()
    assert np.allclose(ct, ca, atol=1e-12) and np.allclose(Rt, Ra, atol=1e-12)


def test_tilted_cup_conserves_mass():
    from test_lbm import _cup_obstacles  # the moving cup of the C++ engine tests

    inner, wall, fill = (0.02, 0.016, 0.02), 0.004, 0.01
    sims = _pair((-0.03, -0.016, -0.01), (0.03, 0.016, 0.03))
    res = {}
    for b, sim in sims.items():
        sim.set_fluid(box=((-inner[0] / 2, -inner[1] / 2, 0.0), (inner[0] / 2, inner[1] / 2, fill)))
        pivot = np.array([0.0, 0.0, inner[2]])
        T, dtc, A = 0.3, 0.01, np.radians(30.0)
        pool = []
        for k in range(int(round(T / dtc))):
            t = k * dtc
            a = A * np.sin(2 * np.pi * t / T)
            wy = A * 2 * np.pi / T * np.cos(2 * np.pi * t / T)
            R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
            c = pivot - R @ pivot
            w = np.array([0.0, wy, 0.0])
            sim.set_obstacles(_cup_obstacles(c, R, np.cross(w, c - pivot), w, inner, wall))
            sim.advance(dtc)
            pool.append(sim.mass_report()["pool_pending"])
        res[b] = (sim.mass_report(), np.array(pool), sim.obstacle_forces.sum(axis=0))
    (ra, pa, Fa), (rt, pt, Ft) = res["cpu"], res["taichi"]
    assert abs(rt["relative_change"]) < 1e-5
    assert np.abs(pt - pa).max() < 0.02 * ra["initial"]
    assert np.abs(Ft - Fa).max() < 0.05 * ra["initial"] * 9.81


def test_no_free_surface_pool_scales_density_like_cpu():
    # single-phase box with a moving obstacle: the pool is spread by rescaling the liquid density
    sims = _pair((0, 0, 0), (0.02, 0.02, 0.02), free_surface=False)
    for sim in sims.values():
        sim.set_fluid(phi=np.ones(sim.shape), hydrostatic=False)
        sim.set_obstacles([Obstacle(center=(0.006, 0.01, 0.01), half_extents=(0.003, 0.003, 0.003), velocity=(0.1, 0, 0))])
        sim.advance(0.03)
    a, t = sims["cpu"], sims["taichi"]
    assert np.array_equal(t._s.obstacle_id(), a._s.obstacle_id())  # faces on cell centres: decided as in C++
    assert abs(t.mass_report()["relative_change"]) < 1e-5
    assert t.density_lattice.mean() == pytest.approx(a.density_lattice.mean(), abs=1e-5)
    assert np.abs(t.obstacle_forces - a.obstacle_forces).max() < 5e-3 * np.abs(a.obstacle_forces).max()


def test_droplets_match_cpu():
    sims = _pair((0, 0, 0), (0.02, 0.02, 0.04))
    for sim in sims.values():
        phi = sim.fill_box((0, 0, 0), (0.02, 0.02, 0.01))
        phi[5, 5, 15] = 0.6
        phi[2, 7, 12] = 0.3
        sim.set_fluid(phi=phi, velocity=None)
        sim.step(30)
    a, t = sims["cpu"], sims["taichi"]
    da, dt = a.droplets, t.droplets
    assert len(dt["mass"]) == len(da["mass"]) == 2
    ia, it = np.argsort(da["mass"]), np.argsort(dt["mass"])  # list order differs (parallel append)
    assert np.allclose(dt["position"][it], da["position"][ia], atol=1e-9)
    assert np.allclose(dt["velocity"][it], da["velocity"][ia], rtol=1e-5, atol=1e-9)
    assert np.allclose(dt["mass"][it], da["mass"][ia], rtol=1e-6)
    m0 = t.initial_mass
    t.advance(0.07)  # both reach the pool
    assert t.mass_report()["droplet_count"] == 0
    assert abs(t.total_mass() - m0) < 1e-6 * m0


def test_periodic_shear_layer_matches_cpu():
    # periodic in x and y, BGK, Smagorinsky: a sheared layer under a free surface
    sims = _pair((0, 0, 0), (0.016, 0.012, 0.02), periodic=(True, True, False), collision="bgk", smagorinsky=0.15)
    for sim in sims.values():
        z = sim.cell_centers()[2]
        u = np.zeros(sim.shape + (3,))
        u[..., 0] = 0.1 * np.sin(2 * np.pi * z / 0.012)[None, None, :]
        sim.set_fluid(box=((0, 0, 0), (1.0, 1.0, 0.012)), velocity=u)
        sim.step(80)
    a, t = sims["cpu"], sims["taichi"]
    assert np.mean(t.flags == a.flags) > 0.995
    both = _liquid(a) & _liquid(t)
    assert np.abs(t.velocity_lattice[both] - a.velocity_lattice[both]).max() < 2e-4
    t._s.refresh_periodic()
    f = t._s.f()
    assert np.array_equal(f[:, :, :, 0], f[:, :, :, -2]) and np.array_equal(f[:, :, 0, :], f[:, :, -2, :])
