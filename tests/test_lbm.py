"""Fast checks of the free-surface LBM engine on every available backend (C++ CPU, Warp, Taichi; a
backend that cannot run here is skipped)."""

import warnings

import numpy as np
import pytest

from src.lbm import FLUID, INTERFACE, MOVING, LBMSimulation, LBMUnits, Obstacle, lattice_units
from src.native import backends


@pytest.fixture(autouse=True, params=["cpu", "warp", pytest.param("taichi", marks=pytest.mark.slow)])
def backend(request, monkeypatch):
    """Every test of this module runs once per backend (selected through SIM_BACKEND); the Taichi runs take
    minutes (kernel compilation), so they only run with --runslow."""
    if not backends.backend_available(request.param, "lbm"):
        pytest.skip(f"{request.param} backend not available")
    monkeypatch.setenv("SIM_BACKEND", request.param)
    return request.param


def test_units_and_warnings():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        u = lattice_units(1e-3, nu=1e-6, u_char=0.5, mach=0.1, height=0.04)
    assert u.mach == pytest.approx(0.1)
    assert u.dt == pytest.approx(0.1 / np.sqrt(3) * 1e-3 / 0.5)
    assert u.tau == pytest.approx(0.5 + 3 * 1e-6 * u.dt / 1e-6)
    assert u.g_lat[2] == pytest.approx(-9.81 * u.dt**2 / 1e-3)
    assert u.force_scale == pytest.approx(1000 * 1e-12 / u.dt**2)
    assert any("Smagorinsky" in str(x.message) for x in w)  # tau - 1/2 ~ 1e-4 for water
    with pytest.warns(RuntimeWarning, match="Mach"):
        lattice_units(1e-3, u_char=1.0, dt=1e-4)
    msgs = lattice_units(1e-3, nu=1e-6, u_char=0.05, height=0.1, warn=False).warnings
    assert any("free-fall" in m for m in msgs)


def _poiseuille(collision, N=8, tau=0.8):
    nu_lat = (tau - 0.5) / 3
    dx = 1.0 / N
    nu = 1e-3
    dt = nu_lat * dx * dx / nu
    gl = 1e-6
    u = LBMUnits(dx=dx, dt=dt, nu=nu, rho=1.0, gravity=np.array([gl * dx / dt**2, 0, 0]), u_char=1.0)
    sim = LBMSimulation((0, 0, 0), (2 * dx, 1.0, 2 * dx), units=u, smagorinsky=0.0, collision=collision,
                        free_surface=False, periodic=(True, False, True), num_threads=1)
    sim.set_fluid(phi=np.ones(sim.shape), hydrostatic=False)
    sim.step(int(8 * N * N / nu_lat))
    ux = sim.velocity_lattice[0, :, 0, 0].astype(float)
    y = np.arange(N) + 0.5
    ua = gl / (2 * nu_lat) * y * (N - y)
    return np.sqrt(np.sum((ux - ua) ** 2) / np.sum(ua**2))


def test_poiseuille_trt_exact_bgk_second_order():
    assert _poiseuille("trt") < 1e-4  # TRT with Lambda = 3/16: parabola exact up to float round-off
    e8, e16 = _poiseuille("bgk", 8), _poiseuille("bgk", 16)
    assert e8 < 0.02
    assert np.log2(e8 / e16) == pytest.approx(2.0, abs=0.2)


def _tank(dx=2e-3, depth=0.02, L=0.03, **kw):
    units = lattice_units(dx, nu=1e-6, u_char=0.5, warn=False)
    sim = LBMSimulation((0, 0, 0), (L, L, 0.04), units=units, num_threads=4, **kw)
    sim.set_fluid(box=((0, 0, 0), (L, L, depth)))
    return sim


def test_hydrostatic_tank_at_rest():
    sim = _tank()
    m0 = sim.total_mass()
    # weakly compressible: the hydrostatic start compresses the liquid by ~3 |g_lat| depth / 2
    assert m0 == pytest.approx(1000 * 0.03 * 0.03 * 0.02, rel=1e-2)
    sim.advance(0.05)
    # residual (spurious) currents of the free-surface scheme stay at the 1 cm/s level at dx = 2 mm
    v = np.abs(sim.velocity).max()
    assert v < 0.02
    # liquid presses on the walls with its weight; pressure at the bottom = rho g h
    assert sim.wall_force[2] == pytest.approx(-m0 * 9.81, rel=0.02)
    # instantaneous pressure carries weakly damped acoustic waves (+-10 % here)
    p_bottom = sim.pressure[:, :, 0].mean()
    assert p_bottom == pytest.approx(1000 * 9.81 * (0.02 - 0.5 * sim.dx), rel=0.15)
    assert abs(sim.total_mass() - m0) < 1e-6 * m0


def test_dam_break_conserves_mass_and_spreads():
    units = lattice_units(2e-3, nu=1e-6, u_char=1.0, warn=False)
    sim = LBMSimulation((0, 0, 0), (0.1, 0.008, 0.05), units=units, periodic=(False, True, False), num_threads=4)
    sim.set_fluid(box=((0, 0, 0), (0.025, 1.0, 0.04)))
    m0 = sim.total_mass()
    sim.advance(0.08)
    phi = sim.fill_fraction
    assert phi[:, 0, 0].sum() * sim.dx > 0.05  # front moved well beyond the gate (x = 0.025)
    rep = sim.mass_report()
    assert abs(rep["relative_change"]) < 1e-5
    flags = sim.flags
    # interface layer separates liquid and gas: no liquid cell touches a gas cell
    liquid = (flags & FLUID) > 0
    gas = (flags & 4) > 0
    touch = np.zeros_like(liquid)
    for ax in range(3):
        for s in (1, -1):
            touch |= liquid & np.roll(gas, s, axis=ax)
    assert not touch[1:-1, :, 1:-1].any()


def test_submerged_obstacle_buoyancy_and_drag_sign():
    sim = _tank(dx=2e-3, depth=0.03, L=0.04)
    box = Obstacle(center=(0.02, 0.02, 0.012), half_extents=(0.006, 0.006, 0.004))
    sim.set_obstacles([box])
    sim.advance(0.04)
    nsolid = int(((sim.flags & MOVING) > 0).sum())
    V = nsolid * sim.dx**3
    F = sim.obstacle_forces[0]
    assert F[2] == pytest.approx(1000 * 9.81 * V, rel=0.05)  # Archimedes
    assert abs(F[0]) < 0.05 * F[2] and abs(F[1]) < 0.05 * F[2]
    # move it sideways: the drag opposes the motion, and the pose is advanced by the engine
    box.velocity = np.array([0.1, 0.0, 0.0])
    sim.set_obstacles([box])
    m0 = sim.total_mass()
    n = sim.advance(0.03)
    assert sim.obstacle_forces[0, 0] < 0.0
    c, _ = sim.obstacle_poses()
    assert c[0, 0] == pytest.approx(0.02 + 0.1 * n * sim.dt, rel=1e-6)
    assert abs(sim.total_mass() - m0) <= 1e-5 * m0


def test_views_shapes():
    sim = _tank()
    nx, ny, nz = sim.shape
    assert sim.fill_fraction.shape == (nx, ny, nz)
    assert sim.velocity.shape == (nx, ny, nz, 3)
    assert sim.pressure.shape == (nx, ny, nz)
    full = sim.fill_fraction
    assert np.all(full[:, :, 0] == 1.0) and np.all(full[:, :, -1] == 0.0)
    assert ((sim.flags[:, :, sim.shape[2] // 2 - 1] & (FLUID | INTERFACE)) > 0).all()


def _cup_obstacles(c, R, v, w, inner, wall):
    """Open box (floor + 4 walls) with inner floor centre ``c`` and rotation ``R``, as moving obstacles."""
    lx, ly, lz = inner
    t = wall
    parts = [((0, 0, -t / 2), (lx / 2 + t, ly / 2 + t, t / 2)), ((lx / 2 + t / 2, 0, lz / 2), (t / 2, ly / 2 + t, lz / 2)),
             ((-lx / 2 - t / 2, 0, lz / 2), (t / 2, ly / 2 + t, lz / 2)), ((0, ly / 2 + t / 2, lz / 2), (lx / 2, t / 2, lz / 2)),
             ((0, -ly / 2 - t / 2, lz / 2), (lx / 2, t / 2, lz / 2))]
    out = []
    for pc, h in parts:
        r = R @ np.asarray(pc, float)
        out.append(Obstacle(center=c + r, half_extents=h, rotation=R, velocity=v + np.cross(w, r), omega=w))
    return out


@pytest.mark.parametrize("case", ["translate", "tilt", "tip"])
def test_moving_cup_conserves_liquid_mass(case):
    # a cup made of moving boxes carried through a world-fixed lattice: the liquid it covers, uncovers
    # and pushes goes through the displacement pool, so the mass is kept (it drifted by 10 to 100 %)
    inner, wall, fill = (0.02, 0.016, 0.02), 0.004, 0.01
    units = lattice_units(2e-3, nu=1e-6, u_char=0.6, warn=False)
    lo, hi = {"translate": ((-0.02, -0.016, -0.006), (0.05, 0.016, 0.03)),
              "tilt": ((-0.03, -0.016, -0.01), (0.03, 0.016, 0.03)),
              "tip": ((-0.03, -0.016, -0.03), (0.06, 0.016, 0.03))}[case]
    sim = LBMSimulation(lo, hi, units=units, num_threads=4)
    sim.set_fluid(box=((-inner[0] / 2, -inner[1] / 2, 0.0), (inner[0] / 2, inner[1] / 2, fill)))
    m0 = sim.total_mass()
    pivot = np.array([0.0, 0.0, inner[2]])  # tilting about the rim-height axis along y
    T, dtc = {"translate": 0.2, "tilt": 0.6, "tip": 0.6}[case], 0.01
    pool_max = 0.0
    for k in range(int(round((T + 0.1) / dtc))):
        t = k * dtc
        d, v, a, wy = np.zeros(3), np.zeros(3), 0.0, 0.0
        if case == "translate":
            d, v = np.array([0.1 * min(t, T), 0, 0]), np.array([0.1 if t < T else 0.0, 0, 0])
        elif case == "tilt" and t < T:
            A = np.radians(30.0)
            a, wy = A * np.sin(2 * np.pi * t / T), A * 2 * np.pi / T * np.cos(2 * np.pi * t / T)
        elif case == "tip":
            A = np.radians(115.0)
            a = A * (0.5 - 0.5 * np.cos(np.pi * min(t, T) / T))
            wy = A * 0.5 * np.pi / T * np.sin(np.pi * t / T) if t < T else 0.0
        R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        c = d + pivot - R @ pivot
        w = np.array([0.0, wy, 0.0])
        sim.set_obstacles(_cup_obstacles(c, R, v + np.cross(w, c - d - pivot), w, inner, wall))
        sim.advance(dtc)
        pool_max = max(pool_max, abs(sim.mass_report()["pool_pending"]))
    rep = sim.mass_report()
    assert abs(rep["relative_change"]) < 1e-4
    assert pool_max < 0.1 * m0  # pending pool: below one wetted wall layer (80 cells, 20 % of this small cup)
    flags = sim.flags
    liquid = (flags & (FLUID | INTERFACE)) > 0
    x = sim.cell_centers()[0]
    xc = float((sim.fill_fraction * liquid).sum(axis=(1, 2)) @ x / (sim.fill_fraction * liquid).sum())
    if case == "translate":
        assert xc == pytest.approx(0.02, abs=0.003)  # the water went with the cup
    if case == "tip":  # tipped by 115 degrees about the rim: most of the water has poured out below the cup
        z = sim.cell_centers()[2]
        fz = (sim.fill_fraction * liquid).sum(axis=(0, 1))
        assert fz[z < 0.0].sum() > 0.6 * fz.sum()


def test_resting_force_after_stirring_equals_weight():
    # stirred, then at rest: interface cells are partly filled (sum rho (1 - phi) is several per cent of
    # the mass) and the walls must still carry exactly the weight (they carried that excess too)
    units = lattice_units(2e-3, nu=1e-6, u_char=0.6, warn=False)
    L = 0.024
    sim = LBMSimulation((0, 0, 0), (L, L, 0.03), units=units, num_threads=4)
    sim.set_fluid(box=((0, 0, 0), (L, L, 0.012)))
    m0 = sim.total_mass()
    g0 = np.array(sim._s.g_lat)
    sc = units.dt**2 / units.dx
    t, F, miss = 0.0, [], []
    while t < 2.0 - 1e-9:
        ax = 3.0 * np.sin(2 * np.pi * t / 0.3) if t < 0.6 else 0.0
        sim._s.g_lat = tuple(g0 + np.array([ax * sc, 0.0, 0.0]))
        sim.advance(0.01)
        t += 0.01
        if t > 1.7:
            F.append(sim.wall_force[2])
            itf = (sim.flags & INTERFACE) > 0
            m = sim._s.mass()[1:-1, 1:-1, 1:-1].transpose(2, 1, 0)
            miss.append(float((sim.density_lattice[itf] - m[itf]).sum()) * units.rho * units.dx**3)
    W = m0 * 9.81
    assert np.mean(miss) > 0.02 * m0  # the case would show the old bias
    assert -np.mean(F) == pytest.approx(W, rel=0.02)
    assert abs(sim.total_mass() - m0) < 1e-5 * m0


def test_single_cell_droplet_falls_and_rejoins():
    units = lattice_units(2e-3, nu=1e-6, u_char=0.6, warn=False)
    sim = LBMSimulation((0, 0, 0), (0.02, 0.02, 0.04), units=units, num_threads=4)
    phi = sim.fill_box((0, 0, 0), (0.02, 0.02, 0.01))
    phi[5, 5, 15] = 0.6  # a lone partly filled cell 2 cm above the surface
    sim.set_fluid(phi=phi)
    m0 = sim.total_mass()
    sim.step(2)
    d = sim.droplets
    assert len(d["mass"]) == 1 and d["mass"][0] == pytest.approx(0.6 * 1000 * 8e-9, rel=0.05)
    z0 = d["position"][0, 2]
    n = int(round(0.04 / sim.dt))
    sim.step(n)
    d = sim.droplets
    assert z0 - d["position"][0, 2] == pytest.approx(0.5 * 9.81 * (n * sim.dt) ** 2, rel=0.05)  # free fall
    sim.advance(0.06)  # it reaches the pool (fall time about 0.064 s)
    assert sim.mass_report()["droplet_count"] == 0
    assert abs(sim.total_mass() - m0) < 1e-6 * m0


@pytest.mark.parametrize("where", ["open", "at_wall"])
def test_fragment_of_interface_cells_falls_and_rejoins(where):
    # two partly filled interface cells that touch only each other, 2 cm above the surface (in the open, or
    # against a wall as left behind by a cup set down under them): a cell scheme cannot move them (gas
    # becomes liquid only next to a cell that fills), so they hung in the air for good (the stir scene);
    # they leave the lattice as droplets, fall and rejoin the pool
    units = lattice_units(2e-3, nu=1e-6, u_char=0.6, warn=False)
    sim = LBMSimulation((0, 0, 0), (0.02, 0.02, 0.04), units=units, num_threads=4)
    phi = sim.fill_box((0, 0, 0), (0.02, 0.02, 0.01))
    x = 5 if where == "open" else 0  # x = 0: next to the domain wall
    phi[x, 5, 15], phi[x, 6, 15] = 0.55, 0.6
    sim.set_fluid(phi=phi)
    m0 = sim.total_mass()
    sim.advance(0.12)  # fall time about 0.065 s
    above = sim.fill_fraction[:, :, 8:]  # the surface lies in layer 5
    assert float(above.max()) == 0.0 and sim.mass_report()["droplet_count"] == 0
    assert abs(sim.total_mass() - m0) < 1e-6 * m0


def test_advance_from_fresh_threads(backend):
    # the live windows step the engine on a new thread for every control step while the main thread reads
    # the fields (GPU engines: graph captures on the stepping thread must not break the reader's copies)
    import threading

    if backend == "cpu":
        pytest.skip("GPU engines only")
    sim = _tank(depth=0.012)
    m0 = sim.total_mass()
    errors = []

    def run(k):
        try:
            pad = Obstacle(center=(0.015, 0.015, 0.016 - 0.002 * k), half_extents=(0.004, 0.004, 0.002),
                           velocity=(0, 0, -0.2))
            sim.set_obstacles([pad])
            sim.advance(0.01)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    for k in range(6):
        t = threading.Thread(target=run, args=(k,))
        t.start()
        while t.is_alive():
            float(sim.fill_fraction.sum())  # read while the other thread steps
            t.join(0.0005)
        assert not errors, errors[0]
    assert np.isfinite(sim.obstacle_forces).all()
    assert abs(sim.total_mass() - m0) < 1e-4 * m0
