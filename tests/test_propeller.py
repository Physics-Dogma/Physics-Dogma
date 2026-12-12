"""BEMT propeller model and motor dynamics (src/aero/propeller.py, src/aero/motor.py)."""

from pathlib import Path

import numpy as np
import pytest

from src.aero.motor import MotorBank, MotorParams, Px4MotorModel, rotor_mass_properties
from src.aero.propeller import (AIR_DENSITY, PX4_DIR, AirfoilPolar, BladeGeometry, Propeller, RotorTable,
                                blade_sections_from_mesh)

ROOT = Path(__file__).resolve().parents[1]
UIUC = ROOT / "data" / "propellers" / "uiuc"


def apc_like_geometry(D=0.254):
    """APC 10x4.7SF chord and twist (UIUC Propeller Data Site values), embedded so the test needs no data."""
    rR = np.array([0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95, 1.0])
    cR = np.array([0.109, 0.132, 0.176, 0.206, 0.223, 0.225, 0.210, 0.197, 0.179, 0.130, 0.087, 0.042])
    beta = np.array([21.11, 23.90, 24.11, 21.01, 17.06, 13.82, 11.36, 10.27, 9.32, 7.27, 6.15, 5.04])
    R = D / 2
    return BladeGeometry(R, rR * R, cR * R, np.radians(beta), 2, name="apc10x4.7")


@pytest.fixture(scope="module")
def prop():
    return Propeller(apc_like_geometry(), AirfoilPolar.thin_airfoil(camber=0.04))


def test_polar_full_circle_and_continuity():
    pol = AirfoilPolar.thin_airfoil(camber=0.04, aspect_ratio=6.0)
    a = np.linspace(-np.pi, np.pi, 3601)
    cl, cd = pol(a, 1e5)
    assert np.all(np.isfinite(cl)) and np.all(cd > 0)
    assert np.max(np.abs(np.diff(cl))) < 0.05 and np.max(np.abs(np.diff(cd))) < 0.05  # no jumps
    cl2, cd2 = pol(a + 2 * np.pi, 1e5)  # periodic
    assert np.allclose(cl, cl2) and np.allclose(cd, cd2)
    _, cd90 = pol(np.pi / 2, 1e5)
    assert abs(cd90 - (1.11 + 0.018 * 6.0)) < 1e-3  # Viterna c_d,max at 90 deg
    cl0, _ = pol(-2 * 0.04, 1e5)
    assert abs(cl0) < 1e-6  # zero lift at alpha_0 = -2 camber


def test_thrust_scales_with_omega_squared_at_fixed_J(prop):
    """Reynolds-independent polar: T(k omega, k V) = k^2 T(omega, V) for any k (dimensional analysis)."""
    w = np.array([300.0, 600.0])
    for V in (0.0, 4.0):
        o = prop.solve(w, V * w / w[0])
        assert o["thrust"][1] / o["thrust"][0] == pytest.approx(4.0, rel=1e-4)
        assert o["torque"][1] / o["torque"][0] == pytest.approx(4.0, rel=1e-4)


def test_hover_momentum_theory(prop):
    o = prop.solve(700.0, 0.0)
    T, P = float(o["thrust"]), float(o["power"])
    A = np.pi * prop.R**2
    vh = np.sqrt(T / (2 * AIR_DENSITY * A))
    assert T > 0 and P > 0
    assert 0.9 * vh < float(o["v_induced_mean"]) < 1.4 * vh  # tip and hub losses raise the mean
    fm = T**1.5 / np.sqrt(2 * AIR_DENSITY * A) / P
    assert 0.3 < fm < 0.85  # figure of merit of a small propeller


def test_zero_thrust_advance_ratio(prop):
    """C_T falls through zero near the advance ratio where the 3/4-radius section meets the air at its
    zero-lift angle, J0 ~ pi 0.75 tan(beta_75 - alpha_0); there the induced velocity is small."""
    J = np.linspace(0.0, 1.0, 101)
    c = prop.coefficients(J, 6000.0)
    ct = c["CT"]
    assert np.all(np.diff(ct) < 0)
    i = np.flatnonzero((ct[:-1] > 0) & (ct[1:] <= 0))[0]
    J0 = J[i] - ct[i] * (J[i + 1] - J[i]) / (ct[i + 1] - ct[i])
    beta75 = prop.geometry.twist_at(0.75 * prop.R)
    J0_est = np.pi * 0.75 * np.tan(beta75 + 2 * 0.04)
    assert abs(J0 / J0_est - 1) < 0.15
    n = 100.0
    o = prop.solve(2 * np.pi * n, J0 * n * prop.geometry.diameter)
    assert abs(float(o["thrust"])) < 0.01 * float(prop.solve(2 * np.pi * n, 0.0)["thrust"])
    assert abs(float(o["v_induced_mean"])) < 0.05 * J0 * n * prop.geometry.diameter


def test_cw_is_mirror_of_ccw(prop):
    rng = np.random.default_rng(3)
    v = rng.normal(0, 4, (6, 3))
    w = rng.uniform(300, 800, 6)
    Fc, Mc = prop.forces(w, v, direction="ccw")
    vm = v * [1, -1, 1]
    Fw, Mw = prop.forces(w, vm, direction="cw")
    assert np.allclose(Fw, Fc * [1, -1, 1], rtol=1e-9, atol=1e-12)
    assert np.allclose(Mw, Mc * [-1, 1, -1], rtol=1e-9, atol=1e-12)  # moments are pseudovectors
    assert np.all(Mc[:, 2] < 0) and np.all(Mw[:, 2] > 0)  # drag torque opposes the rotation


def test_edgewise_flight_loads(prop):
    """Air moving along +x in the disk plane: the H force points downwind, thrust rises (translational
    lift) and the advancing side (blade moving against the air, at +y for ccw) carries more thrust."""
    F0, _ = prop.forces(600.0, [[0.0, 0.0, 0.0]])
    F, M = prop.forces(600.0, [[8.0, 0.0, 0.0]])
    assert F[0, 0] > 0 and abs(F[0, 1]) < 0.3 * F[0, 0]  # side force from the fore-aft inflow skew
    assert F[0, 2] > F0[0, 2]
    assert M[0, 0] > 0  # thrust larger at +y: moment (0, r, 0) x (0, 0, T) about +x is positive


def test_table_matches_direct_bemt(prop):
    tab = RotorTable.build(prop, theta=np.radians(np.arange(0, 180.01, 10.0)), v_ref=np.array([20.0, 80.0, 200.0]))
    rng = np.random.default_rng(0)
    n = 120
    w = rng.uniform(300, 900, n)
    V = rng.uniform(0, 0.25, n) * w * prop.R
    th = rng.uniform(0, np.pi / 2, n)  # climb and forward / edgewise flight
    d = prop.solve(w, V * np.cos(th), V * np.sin(th))
    t = tab.lookup(w, V * np.cos(th), V * np.sin(th))
    T0 = prop.solve(w, 0.0)["thrust"]
    err = np.abs(t["thrust"] - d["thrust"]) / T0
    assert np.percentile(err, 95) < 0.03
    Q0 = prop.solve(w, 0.0)["torque"]
    assert np.percentile(np.abs(t["torque"] - d["torque"]) / Q0, 95) < 0.04
    v = np.column_stack([V * np.sin(th), np.zeros(n), -V * np.cos(th)])
    Ft, Mt = tab.forces(w, v, direction="cw")
    Fd, Md = prop.forces(w, v, direction="cw")
    assert np.percentile(np.abs(Ft[:, 2] - Fd[:, 2]) / T0, 95) < 0.03


def test_descent_is_continuous_and_flags_vrs(prop):
    o = prop.solve(600.0, np.linspace(-30.0, 5.0, 71))
    T = o["thrust"]
    assert np.all(np.isfinite(T)) and np.all(T > 0)
    assert np.max(np.abs(np.diff(T))) < 0.1 * T.mean()
    vh = np.sqrt(prop.solve(600.0, 0.0)["thrust"] / (2 * AIR_DENSITY * np.pi * prop.R**2))
    v = np.linspace(-30.0, 5.0, 71)
    assert np.all(o["vrs"][(v < 0) & (v > -1.5 * vh)])
    assert not np.any(o["vrs"][v >= 0])


def test_motor_first_order_step_response():
    p = MotorParams(time_constant_up=0.0125, time_constant_down=0.025, max_rot_velocity=1000.0)
    for dt in (1e-4, 2.5e-3):
        m = MotorBank([p], [[0, 0, 1]], 1e-5)
        n = int(round(0.0125 / dt))
        for _ in range(n):
            m.step(500.0, dt)
        assert m.omega[0] == pytest.approx(500 * (1 - np.exp(-1)), rel=1e-9)  # exact for any dt
        for _ in range(int(round(0.025 / dt))):
            m.step(0.0, dt)
        assert m.omega[0] == pytest.approx(500 * (1 - np.exp(-1)) * np.exp(-1), rel=1e-9)
    m = MotorBank([p], [[0, 0, 1]], 1e-5)
    m.step(2.0, 1.0, throttle=True)  # throttle clipped to 1, maps to max speed
    assert m.omega[0] == pytest.approx(1000.0, rel=1e-6)


def test_motor_moments_on_airframe():
    ps = [MotorParams(direction="ccw"), MotorParams(direction="cw")]
    m = MotorBank(ps, [[0, 0, 1], [0, 0, 1]], 2e-5, omega0=[500.0, 400.0])
    m.step([500.0, 400.0], 0.01)  # steady
    w = np.array([0.3, -0.2, 0.0])
    h = 2e-5 * (500.0 - 400.0) * np.array([0, 0, 1.0])
    assert np.allclose(m.airframe_moment(w), -np.cross(w, h))
    m.step([600.0, 400.0], 0.001)  # ccw motor speeds up: reaction yaw on the airframe is negative
    assert m.airframe_moment(np.zeros(3))[2] < 0


def test_px4_baseline_model():
    p = MotorParams(direction="cw")
    F, M = Px4MotorModel(p).forces([500.0], [[-3.0, 0.0, 0.0]])  # rotor moving along +x through still air
    assert F[0, 2] == pytest.approx(p.motor_constant * 500**2)
    assert F[0, 0] < 0  # drag opposes the motion
    assert M[0, 2] == pytest.approx(p.moment_constant * F[0, 2])  # cw: reaction torque positive about +z


def test_mesh_geometry_and_inertia():
    pytest.importorskip("trimesh")
    mesh = PX4_DIR / "x500_base" / "meshes" / "1345_prop_ccw.stl"
    if not mesh.exists():
        pytest.skip("PX4 meshes not present")
    s = blade_sections_from_mesh(mesh, hub_center=(0.026, 0.173, 0), span_axis=1, rotation="ccw",
                                 r_fractions=[0.5, 0.75])
    assert s["radius"] == pytest.approx(0.173, abs=1e-3)
    assert np.all(np.degrees(s["twist"]) > 15)  # spun ccw the ccw mesh pushes air along -z
    s_cw = blade_sections_from_mesh(PX4_DIR / "x500_base" / "meshes" / "1345_prop_cw.stl",
                                    hub_center=(0.026, 0.173, 0), span_axis=1, rotation="cw", r_fractions=[0.75])
    assert s_cw["twist"][0] == pytest.approx(s["twist"][1], abs=np.radians(0.5))
    iris = PX4_DIR / "rc_cessna" / "meshes" / "iris_prop_ccw.dae"
    s = blade_sections_from_mesh(iris, hub_center=(0, 0, 0), span_axis=0, rotation="ccw", r_fractions=[0.75])
    assert np.degrees(s["twist"][0]) == pytest.approx(10.2, abs=1.0)  # APC 10x4.7SF: 10.3 deg at 0.75 R
    mp = rotor_mass_properties(iris, hub_center=(0, 0, 0), span_axis=0, n_slices=200)
    import trimesh

    m = trimesh.load(str(iris), force="mesh")
    m.merge_vertices()
    big = max(m.split(only_watertight=False), key=lambda x: len(x.faces))
    assert big.is_watertight
    assert mp["volume"] == pytest.approx(big.volume, rel=0.01)


def test_uiuc_static_thrust_if_data_present():
    """APC 10x4.7SF static C_T at 6000 rpm within 10 % of the UIUC measurement (polar from the cache)."""
    pol_path = ROOT / "data" / "propellers" / "polars" / "naca6409_ncrit5_ar5.0.npz"
    geom = UIUC / "apcsf_10x4.7_geom.txt"
    if not (pol_path.exists() and geom.exists()):
        pytest.skip("UIUC data or cached polar not present (run scripts/flight/validate_propeller_uiuc.py)")
    st = np.loadtxt(next(UIUC.glob("apcsf_10x4.7_static_*.txt")), skiprows=1)
    p = Propeller(BladeGeometry.from_uiuc(geom, 0.254), AirfoilPolar.load(pol_path))
    i = int(np.argmin(np.abs(st[:, 0] - 6000)))
    c = p.coefficients(0.0, st[i, 0])
    assert float(c["CT"]) == pytest.approx(st[i, 1], rel=0.10)
