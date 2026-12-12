"""Space ping-pong (examples/g_space_pingpong): enclosed gas of the shell, rigid-body projection (angular momentum), viscoelastic branches,
Cd(Re) and Magnus lift limits, environment presets, the ball at temperature, the ITTF calibration and a short juggling run."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.grasp.pingpong_env import (ENVIRONMENTS, P_SEAL, T_SEAL, Aero, Flight, abs_modulus_ratio, abs_tan_delta, ball_at, cd_sphere, cl_spin,
                                    describe, hoop_stress, prony_for, shell_ball, sutherland)
from src.grasp.shell_ball import ShellBall
from src.shell import ShellSim

ROOT = Path(__file__).resolve().parents[1]
CAL = json.loads((ROOT / "examples" / "g_space_pingpong" / "data" / "calibration.json").read_text())
FIT = json.loads((ROOT / "examples" / "c_beer_pong" / "ball_fit.json").read_text())


# ------------------------------------------------------------------------------------------------ enclosed gas
@pytest.mark.parametrize("backend", ["cpp", "python"])
def test_gas_pressure_follows_the_volume_adiabatically_and_the_load_is_the_volume_gradient(backend):
    b = ShellBall(25e6, n=6, backend=backend, projection=True, gas=dict(p_ref=101325.0, p_amb=0.0, gamma=1.4))
    m = b.model()
    gf = b.gas_fill()
    m.gas = gf
    eng = ShellSim(m, backend).engine
    assert eng.gas_volume == pytest.approx(b.inner_volume, rel=1e-12)          # the cavity of the undeformed ball
    assert eng.gas_pressure == pytest.approx(101325.0, rel=1e-12)
    # uniform contraction by 1 %: p V^gamma stays constant
    x = eng.positions() * 0.99
    eng2 = ShellSim(m, backend).engine
    if backend == "cpp":
        eng2.s.x()[:] = x
        eng2.set_gas(gf["p0"], gf["V0"], gf["gamma"], gf["p_amb"], gf["V_off"])
    else:
        eng2.x = x
        eng2.gas_force(x)
    V = eng2.gas_volume
    assert V == pytest.approx(0.99 ** 3 * (b.inner_volume + gf["V_off"]) - gf["V_off"], rel=1e-12)
    assert eng2.gas_pressure * V ** 1.4 == pytest.approx(101325.0 * b.inner_volume ** 1.4, rel=1e-12)
    # nodal load = dp dV/dx: zero resultant force and moment (closed surface), gradient checked by finite differences
    from src.shell.reference import ReferenceEngine

    ref = ReferenceEngine(m)
    V0, g = ref.enclosed_volume(m.x0)
    assert np.abs(g.sum(0)).max() < 1e-15
    assert np.abs(np.cross(m.x0, g).sum(0)).max() < 1e-17
    i, h = 17, 1e-6                                                                   # central difference (V is cubic in x)
    xp, xm = m.x0.copy(), m.x0.copy()
    xp[i, 2] += h
    xm[i, 2] -= h
    assert (ref.enclosed_volume(xp)[0] - ref.enclosed_volume(xm)[0]) / (2 * h) == pytest.approx(g[i, 2], rel=1e-7)


def test_static_overpressure_gives_the_thin_shell_hoop_stress_and_stays_elastic():
    b = ShellBall(27.5e6, projection=True, gas=dict(p_ref=101325.0, p_amb=0.0, gamma=1.4))
    _, _, info = b.preloaded_engine(1e-4)
    Rm = b.R - 0.5 * b.thickness
    assert info["hoop_stress_mean"] == pytest.approx(hoop_stress(info["dp_gauge"], Rm, b.thickness), rel=0.02)
    growth = 101325.0 * Rm ** 2 * (1 - b.nu) / (2 * b.E * b.thickness)          # membrane sphere: u = p R^2 (1 - nu) / (2 E t)
    assert info["radial_growth"] == pytest.approx(growth, rel=0.03)
    assert info["hoop_stress_max"] < 0.1 * b.sigma_y


def test_no_overpressure_on_earth_means_no_preload():
    env = ENVIRONMENTS["earth"]
    _, _, info = shell_ball(env, ball_at(env, CAL["sigma_y_Pa"])).preloaded_engine(1e-4)
    assert info["dr_steps"] == 0 and abs(info["dp_gauge"]) < 1e-6


# ------------------------------------------------------------------------------------------------ spin
def _spin_run(projection, steps=1500):
    b = ShellBall(27.5e6, projection=projection)
    m = b.model()
    eng = ShellSim(m, "cpp").engine
    X = eng.positions()
    xc = (m.mass[:, None] * X).sum(0) / m.mass.sum()
    om = np.array([0.0, 100.0, 0.0])
    eng.set_state(np.cross(om, X - xc), np.tile(om, (len(X), 1)))

    def L():
        x, v, w = eng.positions(), eng.velocities(), np.asarray(eng.w)
        c = (m.mass[:, None] * x).sum(0) / m.mass.sum()
        return (m.mass[:, None] * np.cross(x - c, v)).sum(0) + (m.inertia[:, None] * w).sum(0)

    L0 = L()
    eng.set_dt(min(eng.stable_dt(m.dt_safety), m.dt))
    eng.step(steps)
    return L()[1] / L0[1]


def test_free_spinning_shell_keeps_its_angular_momentum_only_with_the_projection():
    assert _spin_run(True) == pytest.approx(1.0, abs=1e-9)
    assert _spin_run(False) < 0.9                                                   # the original BLT element: 13 % lost in 1.15 ms


def test_physical_bounce_returns_the_spin_after_the_impact_not_its_change():
    b = ShellBall(CAL["sigma_y_Pa"], projection=True)
    r = b.bounce(FIT["impact"]["v"], omega=[0.0, FIT["impact"]["omega_y"], 0.0])
    w_roll = r["v_out"][0] / 0.020
    assert r["omega_out"][1] == pytest.approx(w_roll, rel=0.03)                   # the ball leaves rolling (grips), as the old run said
    # normal impact with backspin-free spin 30 rad/s: friction (mu 0.25) is enough to reach rolling; a thin shell (I = 2/3 m R^2) that starts
    # with omega0 and no tangential speed rolls with omega = omega0 k / (1 + k) = 0.4 omega0 and v_t = omega R (angular momentum about the
    # contact point conserved); the deformed contact radius makes it a few percent off
    free = b.bounce([0.0, 0.0, -2.0], omega=[0.0, 30.0, 0.0])
    assert free["omega_out"][1] == pytest.approx(0.4 * 30.0, rel=0.12)
    assert free["v_out"][0] == pytest.approx(free["omega_out"][1] * 0.020, rel=0.05)


def test_original_bounce_is_bitwise_unchanged_for_beer_pong():
    b = ShellBall(FIT["sigma_y_Pa"])
    r = b.bounce(FIT["impact"]["v"], FIT["impact"]["omega_y"])
    assert r["e"] == FIT["impact"]["e"] and r["omega_out"][1] == FIT["impact"]["omega_out_y"]


# ------------------------------------------------------------------------------------------------ viscoelasticity
def test_viscoelastic_branches_match_between_cpp_and_python_and_dissipate():
    kw = dict(n=6, projection=True, gas=dict(p_ref=101325.0, p_amb=0.0, gamma=1.4), prony=prony_for(293.15))
    rc = ShellBall(27.5e6, backend="cpp", **kw).bounce([0.3, 0.0, -2.0], omega=[0.0, 15.0, 3.0])
    rp = ShellBall(27.5e6, backend="python", **kw).bounce([0.3, 0.0, -2.0], omega=[0.0, 15.0, 3.0])
    assert np.abs(rc["v_out"] - rp["v_out"]).max() < 1e-11 and np.abs(rc["omega_out"] - rp["omega_out"]).max() < 1e-9
    assert rc["energies_impact"]["viscous"] > 0.0
    assert rc["energies_impact"]["viscous"] == pytest.approx(rp["energies_impact"]["viscous"], rel=1e-9)


def test_tan_delta_and_prony_branches():
    td = abs_tan_delta(293.15)
    assert 0.015 < td < 0.025                                                        # ABS glassy plateau
    p = prony_for(293.15)
    assert p["g"].sum() == pytest.approx(5 * 2 * np.log(10) / np.pi * td)
    with pytest.raises(ValueError):
        abs_tan_delta(210.0)                                                          # below the measured -50 C: no extrapolation


# ------------------------------------------------------------------------------------------------ aerodynamics
def test_drag_coefficient_limits():
    for Re in (1e-3, 1e-2):
        assert cd_sphere(Re) * Re / 24.0 == pytest.approx(1.0, rel=0.01)             # Stokes
    assert 0.38 < cd_sphere(1e4) < 0.45                                               # Newton regime of a smooth sphere
    assert 0.9 < cd_sphere(120.0) < 1.2                                               # Mars flight
    assert np.all(np.diff([cd_sphere(r) for r in np.logspace(-2, 3, 50)]) < 0)      # monotonic below Re 1e3
    with pytest.raises(ValueError):
        cd_sphere(4e5)                                                                # beyond the subcritical range


def test_magnus_lift_limits():
    assert cl_spin(1e-6, 0.3) == pytest.approx(0.3, rel=1e-3)                        # Rubinow and Keller: C_L = W for Re -> 0
    assert cl_spin(1000.0, 0.3) < cl_spin(10.0, 0.3) < 0.3
    a = Aero(ENVIRONMENTS["earth"])
    D, L, Re = a.forces(np.array([2.0, 0.0, 0.0]), np.array([0.0, 0.0, 50.0]))
    assert L[1] > 0 and abs(L[0]) < 1e-15 and D[0] < 0                                # omega x v direction, drag opposite to v


def test_terminal_velocity_on_earth():
    env = ENVIRONMENTS["earth"]
    assert 8.0 < Flight(env, ball_at(env, CAL["sigma_y_Pa"])).terminal_speed() < 9.0   # 40 mm 2.7 g ball: 8 to 9 m/s


# ------------------------------------------------------------------------------------------------ presets and ball at temperature
def test_environment_presets():
    e, m, mo, o = (ENVIRONMENTS[k] for k in ("earth", "mars", "moon", "orbit"))
    assert e.rho == pytest.approx(1.204, rel=2e-3) and e.mu == pytest.approx(1.81e-5, rel=0.01)
    assert m.rho == pytest.approx(0.0140, rel=0.01) and 1.0e-5 < m.mu < 1.2e-5 and 225 < m.sound_speed < 245
    assert mo.vacuum and o.vacuum and o.g == 0.0 and o.wall and mo.g == 1.62 and m.g == 3.71
    assert describe(m, 2.5)["Mach"] < 0.02 and describe(e, 2.5)["Mach"] < 0.02
    assert sutherland("air", 273.0) == pytest.approx(1.716e-5)


def test_ball_at_temperature():
    sy = CAL["sigma_y_Pa"]
    earth = ball_at(ENVIRONMENTS["earth"], sy)
    mars = ball_at(ENVIRONMENTS["mars"], sy)
    assert earth.p_gas == pytest.approx(P_SEAL) and earth.radius == pytest.approx(0.020)
    s = 1 + 9.0e-5 * (223.15 - T_SEAL)
    assert mars.p_gas == pytest.approx(P_SEAL * 223.15 / T_SEAL / s ** 3, rel=1e-12)   # ideal gas, fixed amount, contracted cavity
    assert mars.E / earth.E == pytest.approx(abs_modulus_ratio(223.15) / abs_modulus_ratio(293.15))
    assert 1.15 < mars.E / earth.E < 1.30 and mars.sigma_y / earth.sigma_y == pytest.approx(mars.E / earth.E)
    assert earth.mass_gas == pytest.approx(37.2e-6, rel=0.01)
    with pytest.raises(ValueError):
        abs_modulus_ratio(210.0)                                                      # outside the DMA data: no extrapolation


# ------------------------------------------------------------------------------------------------ calibration and scene
def test_ittf_calibration_is_inside_the_band():
    r = CAL["result"]
    assert 0.240 <= r["rebound_m"] <= 0.260
    assert r["e"] > 0.9 and r["impact_speed"] < 2.45                                  # air drag on the way down


def test_short_juggling_run_keeps_the_ball_and_reaches_the_apex():
    from src.grasp.space_pingpong_scene import Settings, SpacePingPong

    sim = SpacePingPong(Settings(env="moon", sigma_y_cal=CAL["sigma_y_Pa"], t_end=5.0))
    while sim.t < 5.0 and sim.failed is None:
        sim.step(1 / 60)
    assert sim.failed is None and len(sim.impacts) >= 4
    assert sim.apexes[-1][2] == pytest.approx(0.30, abs=0.003)
    T = np.diff([i.t for i in sim.impacts])[-1]
    assert T == pytest.approx(2 * np.sqrt(2 * 0.30 / 1.62), rel=0.01)               # vacuum airtime for the same apex
