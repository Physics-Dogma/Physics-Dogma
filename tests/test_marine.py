"""Tests of src/marine (examples/n_boat): the Warp kernels against their NumPy references, wave theory, the rigid body."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.marine import waves


def test_dispersion_and_biesel():
    k = waves.wavenumber(2 * math.pi / 0.93, 0.9)
    assert abs(9.81 * k * math.tanh(k * 0.9) - (2 * math.pi / 0.93) ** 2) < 1e-10
    # deep water: H/S -> 2, shallow water: H/S -> kh
    assert abs(waves.piston_biesel(50.0, 1.0) - 2.0) < 1e-6
    assert abs(waves.piston_biesel(1e-3, 1.0) / 1e-3 - 1.0) < 1e-3


def test_reflection_separation_exact():
    om, h = 2 * math.pi / 1.0, 0.9
    k = waves.wavenumber(om, h)
    t = np.linspace(0, 10, 2001)
    aI, aR = 0.01, 0.002
    xs = np.array([1.0, 1.0 + 0.1 * 2 * math.pi / k, 1.0 + 0.25 * 2 * math.pi / k])
    etas = [aI * np.cos(k * x - om * t) + aR * np.cos(-k * x - om * t + 0.7) for x in xs]
    I, R, KR, res = waves.mansard_funke(etas, xs, k, om, t)
    assert abs(I - aI) < 1e-9 and abs(R - aR) < 1e-9
    I2, R2, _ = waves.goda_suzuki(etas[0], etas[2], xs[2] - xs[0], k, om, t)
    assert abs(I2 - aI) < 1e-9 and abs(R2 - aR) < 1e-9


def test_rigid_body_free_fall_and_spin():
    from src.marine.rigid import BoxPart, RigidBody

    b = RigidBody(2.0, np.diag([1.0, 2.0, 3.0]), [BoxPart(np.zeros(3), np.ones(3) * 0.1)], np.zeros(3))
    for _ in range(100):
        b.step(0.01, np.zeros(3), np.zeros(3))
    assert abs(b.v[2] + 9.81) < 1e-9
    b2 = RigidBody(1.0, np.eye(3), [BoxPart(np.zeros(3), np.ones(3) * 0.1)], np.zeros(3), gravity=(0, 0, 0))
    b2.w = np.array([0.0, 0.0, 1.0])
    for _ in range(100):
        b2.step(0.01, np.zeros(3), np.zeros(3))
    assert abs(math.atan2(b2.R[1, 0], b2.R[0, 0]) - 1.0) < 1e-9


warp_ok = True
try:
    from src.native.warp_util import available
    warp_ok = available()
except Exception:  # pragma: no cover
    warp_ok = False


@pytest.mark.skipif(not warp_ok, reason="needs Warp on an NVIDIA GPU")
def test_damp_zone_matches_numpy():
    from src.lbm import LBMSimulation, lattice_units
    from src.marine.lbm_tools import DampZone, damp_reference

    u = lattice_units(0.01, dt=2e-4, u_char=1.0, warn=False)
    sim = LBMSimulation((0, 0, 0), (0.4, 0.04, 0.2), units=u, periodic=(False, True, False), smagorinsky=0.17, backend="warp")
    rng = np.random.default_rng(0)
    sim.set_fluid(box=((0, 0, 0), (0.4, 0.04, 0.12)), velocity=rng.normal(0, 0.05, sim.shape + (3,)))
    sim.step(8)
    eng = sim._s
    f0 = eng.f().astype(np.float64).copy()
    fl = eng.flags().copy()
    dz = DampZone(eng, 10, 40, gamma=30.0)
    dz.apply(0.01)
    eng.synchronize()
    f1 = eng.f().astype(np.float64)
    ref = damp_reference(f0, fl, 10, 40, dz.factors(0.01).astype(np.float64))
    assert np.abs(f1 - ref).max() < 2e-6 * max(1.0, np.abs(ref).max())
    assert np.abs(f1 - f0).max() > 1e-6  # it did something


@pytest.mark.skipif(not warp_ok, reason="needs Warp on an NVIDIA GPU")
def test_wall_pressure_archimedes():
    """A box held at rest in calm water: the integrated pressure is Archimedes' force within 1 %."""
    from src.lbm import Obstacle
    from src.marine.lbm_tools import WallPressure, box_surface_points
    from src.marine.rigid import BoxPart
    from src.marine.tank import TankSettings, WaveTank

    dx = 0.01
    s = TankSettings(depth=0.3, length=1.0, air=0.1, dx=dx, period=1.0, height=0.0, wavemaker=False, zone=0.2, zone_gamma=10.0)
    W = s.ny * dx
    box = Obstacle(center=(0.5, 0.5 * W, 0.3 - 0.043 + 0.05), half_extents=(0.15, 0.5 * W + 0.5, 0.05))
    s.init_exclude = [box]
    s.extra_obstacles = [box]
    tank = WaveTank(s, backend="warp")
    P, N, A = box_surface_points([BoxPart(np.zeros(3), np.array([0.15, 0.5 * W + 0.5, 0.05]))], 0.5 * dx, y_clip=(-0.5 * W, 0.5 * W))
    wp_ = WallPressure(tank.eng, P, N, A, 1000.0, tank.units.pressure_scale)
    Fz = []
    while tank.t < 3.0:
        tank.step()
        if tank.t > 2.0:
            Fz.append(wp_.compute(np.array(box.center), np.eye(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3))[0][2])
    level = float(tank.probes([0.1]).read()[0])
    arch = 1000 * 9.81 * 0.3 * W * (level - (box.center[2] - 0.05))
    assert abs(np.mean(Fz) / arch - 1) < 0.01


@pytest.mark.skipif(not warp_ok, reason="needs Warp on an NVIDIA GPU")
def test_spalding_kernel_matches_numpy():
    import warp as wp

    from src.lbm import warp_engine as we

    @wp.kernel
    def k_sp(ut: wp.array(dtype=float), out: wp.array(dtype=float)):
        i = wp.tid()
        out[i] = we._spalding_utau(ut[i], 0.5, 1.0e-5)

    def sp(ut, y, nu, kap=0.41, B=5.2):
        # bisection on u_tau of Spalding's law
        lo, hi = 1e-9, ut
        for _ in range(200):
            m = 0.5 * (lo + hi)
            up, yp = ut / m, y * m / nu
            ku = kap * up
            f = up + math.exp(-kap * B) * (math.exp(ku) - 1 - ku - ku ** 2 / 2 - ku ** 3 / 6) - yp
            lo, hi = (m, hi) if f > 0 else (lo, m)
        return 0.5 * (lo + hi)

    uts = np.array([1e-4, 1e-3, 1e-2, 0.04, 0.1], np.float32)
    a = wp.array(uts, dtype=float)
    o = wp.zeros(len(uts), dtype=float)
    wp.launch(k_sp, len(uts), inputs=[a, o])
    got = o.numpy()
    ref = np.array([sp(float(u), 0.5, 1e-5) for u in uts])
    assert np.allclose(got, ref, rtol=2e-3)


def test_rom_state_space_matches_convolution():
    """The reduced model's ERA state-space radiation kernels against the direct convolution (the Python reference)."""
    from pathlib import Path

    from src.marine.reduced import BoatROM, Coefficients

    p = Path(__file__).resolve().parents[1] / "examples/n_boat/results/capytaine/boat_kg0.5_h0.5.json"
    if not p.exists():
        pytest.skip("run examples/n_boat/capytaine_boat.py first")
    out = []
    for mode in ("ss", "convolution"):
        rom = BoatROM(p, Coefficients(), dt=0.01, kernel_mode=mode)
        rom.dof = np.array([0, 0, 1, 1, 1, 0], float)
        rom.add_wave(0.01, 2 * math.pi / 0.9, math.radians(90.0))
        z = []
        for _ in range(600):
            rom.step()
            z.append(rom.eta[2:5].copy())
        out.append(np.array(z))
    d = np.abs(out[0] - out[1]).max(axis=0) / np.abs(out[1]).max(axis=0)
    assert (d < 0.05).all()


# ------------------------------------------------------------------------------------------------ WAM-V 16 (default vessel of boat.py)
def test_wamv_thrust_is_half_the_measured_bollard_pull():
    from src.marine.wamv import SARDA_TABLE2
    from src.marine.wamv_rom import thrust_one

    for c, T in SARDA_TABLE2.items():
        assert abs(thrust_one(c / 100.0) - 0.5 * T) < 1e-9


def test_wamv_drafts_against_the_builder():
    pytest.importorskip("trimesh")
    from src.marine.wamv import WamV

    w = WamV()
    for m, d in ((154.0, 0.089), (374.0, 0.165)):
        ww = WamV(mass=m, x=w.x, yc=w.yc, zc=w.zc, r=w.r)
        assert abs(ww.hydrostatics()["draft"] / d - 1.0) < 0.05


def test_wamv_rom_top_speed():
    from src.marine.wamv_rom import CAPY_DEFAULT, Params, WamvROM

    if not CAPY_DEFAULT.exists():
        pytest.skip("run examples/n_boat/capytaine_wamv.py first")
    rom = WamvROM(CAPY_DEFAULT, Params(nonlinear=False))
    while rom.t < 20.0:
        rom.cmd[:] = 1.0
        rom.step()
    assert abs(rom.nu[0] - 1.55) < 0.03       # the measured drag fit and bollard pull balance at 1.55 m/s


def test_wamv_identified_leg_model_against_its_lbm_runs():
    """The engine-leg model of the reduced model (identified from the LBM captive runs with the legs, identify_wamv.py)
    reproduces the legs' own lateral-force coefficient of the runs it was fitted to, from 8 to 90 deg incidence, and
    load_identified hands it to the reduced model."""
    import json

    from src.marine.wamv_rom import COEF_DEFAULT, Params, load_identified

    if not COEF_DEFAULT.exists():
        pytest.skip("run examples/n_boat/identify_wamv.py first")
    c = json.loads(COEF_DEFAULT.read_text())
    lg = c.get("legs", {})
    m = lg.get("model")
    if not m:
        pytest.skip("no LBM runs with the legs identified")
    for q in lg["points"]["0.02"]:
        if q["run"] not in m["fit_runs"]:
            continue
        cy = -(m["C1"] * q["sa"] * abs(q["ca"]) + m["CDC"] * q["sa"] * abs(q["sa"]))
        assert abs(cy - q["CY"]) < 0.1
    p = load_identified(Params())
    assert p.leg_C1 == m["C1"] and p.C_DC == m["CDC"] and p.leg_aH == m["aH"]
    prev = load_identified(Params(), which="previous")
    assert prev.leg_C1 is None and prev.C_DC == Params().C_DC


# ------------------------------------------------------------------------------------------------ propeller and motor (src/marine/propeller.py)
def test_bemt_against_the_wageningen_b_series():
    """The calibrated BEMT stays within 15 % of the bollard values of the B-series regression over the first quadrant."""
    from src.marine import propeller as PP

    for Z, EAR, PD in ((4, 0.7, 1.0), (3, 0.5, 0.8)):
        b = PP.bseries_blade(Z, EAR, PD, D=0.25)
        bem = PP.BEMT(b)
        kt0, kq0 = PP.bseries_kt_kq(0.0, PD, EAR, Z)
        up, n = None, 20.0
        for J in (0.0, 0.3, 0.6):
            T, Q, up = bem.solve(J * n * b.D, 2 * math.pi * n, up)
            kt_b, kq_b = PP.bseries_kt_kq(J, PD, EAR, Z)
            assert abs(T / (1000 * n * n * b.D ** 4) - kt_b) < 0.15 * kt0
            assert abs(Q / (1000 * n * n * b.D ** 5) - kq_b) < 0.15 * kq0


def test_propulsor_scalar_path_matches_vector_path():
    from src.marine import propeller as PP

    be = np.linspace(-np.pi, np.pi, 361)
    ow = PP.OpenWater(0.3, be, 0.3 * np.cos(be) + 0.1 * np.sin(2 * be), 0.04 * np.cos(be) + 0.01 * np.sin(be))
    mo = PP.DCMotor(ke=0.2, R=0.3, Qf=0.05, J=0.01)
    a, b = PP.Propulsor(ow, mo, 2, 1025.0), PP.Propulsor(ow, mo, 2, 1025.0)
    b.N = 99                                         # force the numpy path
    for k in range(300):
        V = np.array([8.0, -6.0]) * (1 if k < 150 else 0.3)
        Va = np.array([0.5, -0.3]) + 0.01 * k
        a.step(V, Va, 0.01)
        b.step(V, Va, 0.01)
    assert np.allclose(a.omega, b.omega) and np.allclose(a.T, b.T) and np.allclose(a.Qm, b.Qm)


def _wamv_prop():
    from src.marine.propeller import Propulsor, load_propulsion
    from src.marine.wamv_rom import PROP_DEFAULT

    if not PROP_DEFAULT.exists():
        pytest.skip("run examples/n_boat/wamv_propeller.py first")
    ow, mo, d = load_propulsion(PROP_DEFAULT)
    return ow, mo, d, Propulsor


def test_wamv_propeller_reproduces_the_bollard_table_at_j0():
    """J = 0: the motor at the mapped armature voltage gives Sarda's Table 2 (half per thruster) to 0.5 %."""
    from src.marine.wamv import SARDA_TABLE2

    ow, mo, d, Propulsor = _wamv_prop()
    p = Propulsor(ow, mo, 1, d["rho"])
    c, V = d["command_map"]["cmd"], d["command_map"]["V"]
    for cmd, T in SARDA_TABLE2.items():
        p.steady(float(np.interp(cmd / 100.0, c, V)), 0.0)
        assert abs(p.T[0] - 0.5 * T) < 0.005 * 127.0
    # the identified motor keeps the full-command voltage near the 12 V battery (linear duty hypothesis)
    assert abs(V[-1] - 12.0) < 1.0


def test_wamv_thrust_falls_with_speed_and_the_motor_speeds_up():
    ow, mo, d, Propulsor = _wamv_prop()
    p = Propulsor(ow, mo, 1, d["rho"])
    V = d["command_map"]["V"][-1]
    p.steady(V, 0.0)
    T0, n0 = p.T[0], p.rpm[0]
    p.steady(V, 1.54)
    assert 0.4 * T0 < p.T[0] < 0.8 * T0 and p.rpm[0] > 1.2 * n0
    # the re-derived resistance balances the thrust at speed at the measured top speed (both thrusters, t = 0)
    R = d["drag"]["Xu"] * 1.54 + d["drag"]["Xuu"] * 1.54 ** 2
    assert abs(R - 2 * p.T[0]) < 0.05 * R


def test_wamv_rom_speed_at_70_percent_unchanged_by_the_propeller_model():
    from src.marine.wamv_rom import CAPY_DEFAULT, PROP_DEFAULT, Params, WamvROM

    if not (CAPY_DEFAULT.exists() and PROP_DEFAULT.exists()):
        pytest.skip("run examples/n_boat/capytaine_wamv.py and wamv_propeller.py first")
    rom = WamvROM(CAPY_DEFAULT, Params(nonlinear=False))
    while rom.t < 25.0:
        rom.cmd[:] = 0.7
        rom.step()
    assert abs(rom.nu[0] - 1.24) < 0.03 and rom.prop.rpm.min() > 0.0
