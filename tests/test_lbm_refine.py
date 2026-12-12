"""Two-level grid refinement of the free-surface LBM (``LBMSimulation(refine=True)``, src/lbm/amr_research.md):
mass conservation, parity of the Warp and C++ engines, agreement with the uniform lattice, and the guarantees of the
default (refinement off)."""

import warnings

import numpy as np
import pytest

from src.lbm import LBMSimulation, Obstacle, lattice_units
from src.native import backends


def _have(backend):
    return backends.backend_available(backend, "lbm")


@pytest.fixture(params=["cpu", "warp"])
def backend(request):
    if not _have(request.param):
        pytest.skip(f"{request.param} backend not available")
    return request.param


def _units(dx=2e-3):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return lattice_units(dx=dx, nu=1e-6, u_char=0.5, height=0.04)


def _pool(backend, refine, hi=(0.08, 0.08, 0.06), depth=0.036, obstacles=(), margin=2, phi=None):
    s = LBMSimulation(lo=(0, 0, 0), hi=hi, units=_units(), backend=backend, smagorinsky=0.1, refine=refine,
                      refine_margin=margin)
    if phi is None:
        s.set_fluid(box=((0, 0, 0), (hi[0], hi[1], depth)))
    else:
        s.set_fluid(phi=phi(s))
    if obstacles:
        s.set_obstacles(list(obstacles))
    return s


def _run(s, steps, chunk=100):
    for _ in range(steps // chunk):
        s.step(chunk)
    sync = getattr(s._s, "synchronize", None)
    if sync:
        sync()


def _tilted(s):
    nx, ny, nz = s.shape
    x = (np.arange(nx) + 0.5) / nx
    h = 20.0 * (1 + 0.5 * (x - 0.5))
    phi = np.clip(h[:, None] - np.arange(nz)[None, :], 0, 1)
    return np.broadcast_to(phi[:, None, :], (nx, ny, nz)).copy()


def test_refinement_is_off_by_default_and_a_large_margin_changes_nothing(backend):
    """Without refinement there are no coarse cells; with a margin that leaves no coarse cell the run is bit-identical."""
    a = _pool(backend, False)
    b = _pool(backend, True, margin=30)
    _run(a, 400)
    _run(b, 400)
    assert a.coarse_cells == 0 and b.coarse_cells == 0
    assert np.array_equal(np.asarray(a.fill_fraction), np.asarray(b.fill_fraction))
    assert np.array_equal(np.asarray(a.density_lattice), np.asarray(b.density_lattice))


def test_coarse_region_exists_and_mass_is_conserved(backend):
    """Still pool with a static box in it and a moving box pushing: the coarse region is a union of blocks with
    holes (concave corners, closed by the closure of the diagonal links); the liquid mass stays exact."""
    obstacles = [Obstacle(center=(0.03, 0.04, 0.018), half_extents=(0.006, 0.006, 0.01), velocity=(0.0, 0.0, 0.0)),
                 Obstacle(center=(0.055, 0.04, 0.045), half_extents=(0.008, 0.008, 0.003), velocity=(0.0, 0.0, -0.1))]
    s = _pool(backend, True, hi=(0.1, 0.08, 0.08), obstacles=obstacles)
    s.advance(20 * s.dt)  # (the Warp engine's total mass jumps by 8e-5 over its first step, also without refinement)
    m0 = s.total_mass()
    worst = 0.0
    n_coarse = []
    for _ in range(8):
        s.advance(120 * s.dt)
        worst = max(worst, abs(s.total_mass() - m0) / m0)
        n_coarse.append(s.coarse_cells)
    assert max(n_coarse) > 50, n_coarse
    # float32 populations: round-off level (the uniform lattice shows a few 1e-8 to 1e-6 here)
    assert worst < 2e-6, worst


def test_still_pool_stays_still(backend):
    """No spurious flow from the transition between the levels (the relaxation time floor next to it keeps the
    staggering of the two time grids from growing)."""
    u = _pool(backend, False)
    r = _pool(backend, True)
    _run(u, 600)
    _run(r, 600)
    assert r.coarse_cells > 500
    umax_u = float(np.abs(u.velocity_lattice).max())
    umax_r = float(np.abs(r.velocity_lattice).max())
    assert umax_r < 5e-3 and umax_r < 5 * umax_u + 1e-3, (umax_u, umax_r)
    level = lambda s: s.fill_fraction.sum(axis=2).mean()
    assert abs(level(r) - level(u)) < 0.01  # cells


def test_sloshing_refined_matches_uniform(backend):
    """Released tilted surface: the column heights follow the uniform lattice (rms difference over the run)."""
    u = _pool(backend, False, hi=(0.12, 0.08, 0.08), phi=_tilted)
    r = _pool(backend, True, hi=(0.12, 0.08, 0.08), phi=_tilted)
    d = []
    for _ in range(8):
        _run(u, 100)
        _run(r, 100)
        d.append(np.sqrt(((u.fill_fraction.sum(2).mean(1) - r.fill_fraction.sum(2).mean(1)) ** 2).mean()))
    assert r.coarse_cells > 0
    assert max(d) < 0.1, d  # cells (the surface moves by several cells)


def test_dam_break_refined_matches_uniform(backend):
    """Column collapse: the spread of the water along the floor and the water level follow the uniform lattice."""
    def column(s):
        nx, ny, nz = s.shape
        phi = np.zeros((nx, ny, nz))
        phi[: nx // 3, :, : (2 * nz) // 3] = 1.0
        return phi

    hi = (0.14, 0.06, 0.07)
    u = _pool(backend, False, hi=hi, phi=column)
    r = _pool(backend, True, hi=hi, phi=column)
    _run(u, 800)
    _run(r, 800)
    assert r.coarse_cells > 0
    fu, fr = u.fill_fraction, r.fill_fraction
    # water height profile along x (mean over y)
    hu, hr = fu.sum(axis=2).mean(axis=1), fr.sum(axis=2).mean(axis=1)
    assert np.sqrt(((hu - hr) ** 2).mean()) < 0.6, np.sqrt(((hu - hr) ** 2).mean())  # cells
    assert abs(fu.sum() - fr.sum()) / fu.sum() < 1e-3


def test_warp_matches_cpp_with_refinement():
    """Same region, same state to float32 round-off plus the growth of the differences in a slowly moving flow (a pool
    with a box pushed through its surface; a sloshing surface amplifies float32 against double differences too much)."""
    if not (_have("cpu") and _have("warp")):
        pytest.skip("needs the C++ and the Warp engine")
    res = {}
    for be in ("cpu", "warp"):
        obstacles = [Obstacle(center=(0.04, 0.04, 0.05), half_extents=(0.008, 0.008, 0.006), velocity=(0.0, 0.0, -0.05))]
        s = _pool(be, True, hi=(0.1, 0.08, 0.08), obstacles=obstacles)
        _run(s, 600)
        res[be] = (s.coarse_cells, np.asarray(s.fill_fraction).copy(), np.asarray(s.density_lattice).copy())
    assert res["cpu"][0] == res["warp"][0] > 0
    assert np.sqrt(((res["cpu"][1] - res["warp"][1]) ** 2).mean()) < 2e-3
    assert np.sqrt(((res["cpu"][2] - res["warp"][2]) ** 2).mean()) < 1e-3


def test_refinement_needs_closed_axes():
    with pytest.raises(NotImplementedError):
        LBMSimulation(lo=(0, 0, 0), hi=(0.04, 0.04, 0.04), units=_units(), backend="cpu", periodic=(True, False, False),
                      refine=True)


@pytest.mark.slow
def test_taichi_has_no_refinement():
    if not backends.backend_available("taichi", "lbm"):
        pytest.skip("taichi backend not available")
    with pytest.raises(NotImplementedError):
        LBMSimulation(lo=(0, 0, 0), hi=(0.04, 0.04, 0.04), units=_units(), backend="taichi", refine=True)


def test_ports_with_refinement_keep_the_mass_balance(backend):
    """A sink at the floor and a source in the lid (velocity ports) next to a coarse region: the mass balance holds."""
    dx = 2e-3
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        u = lattice_units(dx, u_char=1.0, warn=False)
    sim = LBMSimulation((0, 0, 0), (0.06, 0.06, 0.2), units=u, backend=backend, refine=True, smagorinsky=0.1)
    X, Y, Z = np.meshgrid(*sim.cell_centers(), indexing="ij")
    hole = np.hypot(X - 0.03, Y - 0.03) <= 0.006
    tube = Z > 0.19
    phi = np.where(tube & hole, 1.0, sim.fill_box((0, 0, 0), (0.06, 0.06, 0.05)))
    sim.set_fluid(phi=phi, solid=tube & ~hole, velocity=(0, 0, -0.1))
    sim.set_ports([((0.0, 0.0, -dx), (0.06, 0.06, 0.0), (0, 0, -0.1), (0.03, 0.03, 0.006)),
                   ((0.0, 0.0, 0.2), (0.06, 0.06, 0.2 + dx), (0, 0, -0.1), (0.03, 0.03, 0.006))])
    m0 = sim.total_mass()
    sim.advance(800 * sim.dt)
    assert sim.coarse_cells > 0
    sink, src = sim.port_volume
    m = sim.mass_report()
    assert (m["current"] - m0) / sim.units.rho == pytest.approx(sink + src, abs=3e-9)
    assert src > 0 > sink
