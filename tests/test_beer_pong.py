"""Beer pong example (examples/beer_pong): goblet geometry, ping-pong ball in air (rebound by the ITTF bounce test (305 mm to 250 mm), drag terminal speed, Magnus
sign, bounce spin), the Panda throw (limits, release state), the throw landing in the goblet, floating equilibrium of the ball (0.08 of its
volume submerged), the lattice buoyancy on the voxelised ball. The whole run with the beer lattice is a slow test."""

import json

import numpy as np
import pytest

from src.grasp.beer_pong_ball import Ball, BallSpec, World, acceleration, impact, propagate, rk4, simulate
from src.grasp.beer_pong_scene import PLAN_FILE, BeerPongSettings, BeerPongSim, ball_columns, cap_volume
from src.grasp.beer_pong_throw import PandaHold, check_throw
from src.grasp.goblet import GobletSpec


# ------------------------------------------------------------------ goblet
def test_goblet_dimensions_and_beer_volume():
    g = GobletSpec()
    z = np.linspace(0, g.height, 2000)
    w = 2 * g.rho_outer(z)
    assert w[-1] == pytest.approx(0.095, abs=1e-4)                       # rim outer diameter
    assert w.max() == pytest.approx(0.105, abs=5e-4) and z[np.argmax(w)] == pytest.approx(0.113, abs=0.01)
    assert w[(z > 0.03) & (z < 0.055)].mean() == pytest.approx(0.056, abs=5e-4)       # hollow lower cylinder
    assert 2 * g.rho_outer(0.005) == pytest.approx(0.070, abs=2e-3)      # foot
    assert g.height == 0.140 and g.level_z == pytest.approx(0.100)       # beer 40 mm below the rim
    m = g.glass_mesh()
    assert m.is_watertight and m.bounds[1][2] == pytest.approx(0.1403, abs=1e-3)
    assert 0.30e-3 < g.beer_volume() < 0.34e-3                           # about 317 ml
    # wall thickness 2.75 mm measured normal to the bowl, base 8 mm
    o = g.outer_profile()
    for zi in (0.07, 0.09, 0.11, 0.13):
        p = np.array([g.rho_inner(zi), zi])
        assert np.linalg.norm(o - p, axis=1).min() == pytest.approx(g.wall, abs=4e-4)


# ------------------------------------------------------------------ ball in air
def test_drop_rebound_ittf_305mm_to_250mm():
    s = BallSpec(cd=0.0, magnus=False)
    w = World(xy=(9.0, 9.0))
    b = Ball([0, 0, s.radius + 0.305])
    zmax, hit = 0.0, False
    for _ in range(1500):
        ev = propagate(s, b, 5e-4, w)
        hit = hit or bool(ev)
        if hit:
            zmax = max(zmax, b.pos[2])
    assert (zmax - s.radius) == pytest.approx(0.250, abs=0.003)             # T3 B.7: 240 to 260 mm from 305 mm, the middle


def test_drag_terminal_speed_matches_theory():
    s = BallSpec(magnus=False)
    b = Ball([0, 0, 0])
    for _ in range(3000):
        rk4(s, b, 5e-3)                                              # 15 s of free fall (no table in this loop)
    vt = s.terminal_speed()
    assert vt == pytest.approx(8.8, abs=0.2)                          # ping-pong ball: about 9 m/s
    assert -b.vel[2] == pytest.approx(vt, rel=0.005)
    assert np.linalg.norm(acceleration(s, [0, 0, -vt], np.zeros(3))[2]) < 1e-9 * 9.81 + 1e-6


def test_magnus_topspin_pushes_down_backspin_up():
    s = BallSpec()
    v = np.array([5.0, 0, 0])
    a_top = acceleration(s, v, np.array([0, 150.0, 0]))
    a_back = acceleration(s, v, np.array([0, -150.0, 0]))
    a0 = acceleration(s, v, np.zeros(3))
    assert a_top[2] < a0[2] < a_back[2]
    assert (a_back[2] - a0[2]) == pytest.approx(-(a_top[2] - a0[2]))


def test_oblique_bounce_conserves_the_rule_and_creates_spin():
    s = BallSpec(cd=0.0, magnus=False)
    b = Ball([0, 0, s.radius], [1.0, 0, -3.0])
    impact(s, b, (0, 0, 1.0), s.e_table, s.mu_table)
    assert b.vel[2] == pytest.approx(s.e_table * 3.0)                  # normal restitution
    assert b.vel[0] < 1.0 and abs(b.omega[1]) > 1.0                    # friction slows it and spins it up (topspin, omega_y > 0)
    assert b.omega[1] > 0


def test_glass_contact_keeps_the_ball_outside_the_glass():
    s = BallSpec()
    w = World(xy=(0.0, 0.0))
    b = Ball([0.0, 0.0, 0.25], [0.35, 0.0, -2.0])                         # falls on the rim region
    gaps = []
    for _ in range(1200):
        propagate(s, b, 5e-4, w)
        gaps.append(w.glass_gap(b.pos, s.radius)[0])
    assert min(gaps) > -1e-4


# ------------------------------------------------------------------ Panda throw
def test_throw_respects_the_franka_limits_and_gives_the_release_state():
    plan = json.loads(PLAN_FILE.read_text())
    c = check_throw(plan, PandaHold(), dt=5e-3)
    assert c["max_joint_speed_fraction_all"] < 1.0 and c["max_joint_acc_fraction_all"] < 1.0
    assert c["joint_margin_rad"] > 0.0
    assert c["max_cartesian_speed_m_s"] < 2.0
    assert np.allclose(c["release_velocity_m_s"], plan["v_release"], atol=1e-2)       # kinematics = the planned release velocity
    assert c["jaw_axis_z_component_max"] < 0.02                                      # jaw axis stays horizontal
    assert plan["D"] == 1.0 and plan["db"] == 0.45
    assert c["within_franka_joint_limits"] and c["max_joint_jerk_fraction_all"] < 1.0      # Franka's published q, qd, qdd, qddd


def test_dynamic_arm_holds_the_ball_and_releases_it_as_planned():
    """The torque-controlled Panda (2026-11-15 l): the friction hold sticks, the pads let the ball go at the planned instant, the release
    state of the actual arm is the planned one within the tracking error, no torque saturation, the 1 kHz reference and the measured joints
    within Franka's limits, and the ball clears the pads after the release."""
    from src.grasp.beer_pong_dynamic import DynamicBeerPongSim, dynamic_summary

    s = DynamicBeerPongSim(BeerPongSettings(dx=0.005, threads=2, wake_lead=-100.0, ball_model="rom"))
    while s.t < 2.8:                             # past the release, before the table bounce; the lattice never starts
        s.step()
    d = dynamic_summary(s)
    assert s.failed is None and d["hold"]["stick"] and d["hold"]["safety_factor_min"] > 100.0
    r = d["release"]
    assert abs(r["actual_minus_planned"]["t_ms"]) <= 1.0
    assert r["actual_minus_planned"]["velocity_mm_s_norm"] < 5.0 and r["actual_minus_planned"]["position_mm_norm"] < 0.5
    assert abs(r["actual_minus_planned"]["spin_rad_s"][1]) < 0.01
    assert r["clearance_to_pads_after_release"]["min_gap_mm"] > 0.0
    assert sum(d["torque"]["saturated_periods"]) == 0 and max(d["torque"]["peak_over_limit"]) < 1.0
    assert d["franka_limits"]["reference"]["within_limits"] and d["franka_limits"]["measured"]["within_limits"]


def test_ballistic_plan_bounces_once_and_enters_the_goblet():
    plan = json.loads(PLAN_FILE.read_text())
    from src.grasp.shell_ball import ShellBall, shell_table_impact

    w = World(xy=tuple(plan["goblet_xy"]))
    spec = BallSpec()
    fit = json.loads(PLAN_FILE.with_name("ball_fit.json").read_text())
    spec.table_impact = shell_table_impact(ShellBall(fit["sigma_y_Pa"], projection=True))
    r = simulate(spec, Ball(plan["p_release"], plan["v_release"], plan["omega_release"]), w, t_end=3.0, h=1e-3)
    tab = [t for t, n in r["events"] if n == "table"]
    assert len(tab) == 1 and r["entry"] is not None
    assert not [n for _, n in r["events"] if n == "glass"]                           # straight in, no rim contact
    _, p, _ = r["entry"]
    rho, z = w.to_local(p)
    assert rho < w.goblet.rho_inner(z) - spec.radius                                 # inside the glass
    assert abs(plan["goblet_xy"][0] - plan["p_release"][0] - 1.0) < 1e-6
    i = int(np.argmin(np.abs(r["t"] - tab[0])))
    assert plan["goblet_xy"][0] - r["pos"][i, 0] == pytest.approx(plan["db"], abs=0.01)      # bounce 0.45 m before the goblet


# ------------------------------------------------------------------ the scene
@pytest.fixture(scope="module")
def sim():
    return BeerPongSim(BeerPongSettings(dx=0.005, threads=2, wake_lead=-100.0))        # lattice never starts: air + reduced beer model


def test_floating_equilibrium_is_eight_percent_submerged(sim):
    spec = sim.spec
    d = sim._draft()
    frac = cap_volume(spec.radius, d) / spec.volume
    assert frac == pytest.approx(0.0806, abs=0.001)                                   # 2.7 g / (33.5 cm3 x 1000 kg/m3)
    assert d == pytest.approx(0.00697, abs=2e-4)
    b = Ball([sim.xc, sim.yc, sim.level + spec.radius - d])
    f = sim._hydro(b, sim.level, 1e-3)
    assert abs(b.vel[2]) < 1e-3                                                        # at rest: buoyancy = weight
    for _ in range(400):                                                              # released 5 mm too low: bobs about the same depth, damped
        pass
    b = Ball([sim.xc, sim.yc, sim.level + spec.radius - d - 0.005])
    z = []
    for _ in range(2400):
        sim._hydro(b, sim.level, 5e-4)
        z.append(b.pos[2])
    z = np.array(z)
    assert abs(z[-200:].mean() - (sim.level + spec.radius - d)) < 3e-4                # settles at the draft
    assert np.ptp(z[-200:]) < 1e-3 and z.max() > sim.level + spec.radius - d          # it did oscillate and it decays


def test_entry_impulse_slows_the_ball_and_it_floats_back(sim):
    spec = sim.spec
    b = Ball([sim.xc, sim.yc, sim.level + spec.radius + 0.02], [0.0, 0.0, -2.9])
    zs = []
    for _ in range(4000):
        if b.pos[2] - spec.radius > sim.level + 0.02 and b.vel[2] > 0:
            break
        sim._hydro(b, sim.level, 2.5e-4)
        zs.append(b.pos[2])
    assert min(zs) < sim.level + spec.radius - 0.02       # plunges at least 2 cm below the floating depth ...
    assert min(zs) > sim.level - 0.06                    # ... but is stopped within about one diameter and a half
    assert np.linalg.norm(b.vel) < 3.0


def test_ball_columns_have_the_exact_volume_and_stay_in_the_sphere():
    for dx in (0.002, 0.003, 0.004):
        ij, h = ball_columns(0.02, dx)
        assert dx * dx * 2.0 * h.sum() == pytest.approx(4.0 / 3.0 * np.pi * 0.02 ** 3, rel=1e-9)
        assert len(h) > 20


def test_lattice_buoyancy_on_the_voxelised_ball_is_close_to_the_weight():
    s = BeerPongSim(BeerPongSettings(dx=0.003, threads=2, n_float=1, idle_skip=False))
    b = s.balls[1]
    F = []
    for _ in range(30):
        s._set_obstacles([b])
        s.lbm.advance(s.dt)
        F.append(s._ball_forces(1)[0][2])
    ratio = np.mean(F[10:]) / (s.spec.mass * 9.81)
    assert 0.6 < ratio < 1.2        # momentum-exchange force on the staircase sphere at the analytic draft (voxel draft is a little larger)
    rep = s.lbm.mass_report()
    assert abs(rep["relative_change"]) < 5e-3


def test_throw_into_occupied_cup_resolves_contacts_with_floating_balls():
    s = BeerPongSim(BeerPongSettings(dx=0.005, threads=2, wake_lead=-100.0, settle_s=1.0, n_float=3))      # with the three floating balls
    s.run(t_max=7.0)
    assert s.failed is None and s.t_entry is not None
    assert [event for t, event in s.events if t < s.t_entry] == ["release", "table"]
    assert all(mode == "water" for mode in s.mode[1:])
    assert all(np.isfinite(ball.vel).all() for ball in s.balls)
    assert min(s.world.glass_gap(p, s.spec.radius)[0] for p in np.asarray(s.traj)[:, 1:4]) > -1e-4     # never inside the glass
    d = [np.linalg.norm(a.pos - b.pos) - 2 * s.spec.radius for i, a in enumerate(s.balls) for b in s.balls[i + 1:]]
    assert min(d) > -2e-3                                                              # balls do not interpenetrate


@pytest.mark.slow
def test_full_run_with_the_beer_lattice_lands_in_the_cup():
    s = BeerPongSim(BeerPongSettings(dx=0.003, threads=4))
    s.run(t_max=9.0)
    assert s.success() and s.lbm_on
    assert abs(s.lbm.mass_report()["relative_change"]) < 5e-3
