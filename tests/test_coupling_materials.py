"""Dynamic Panda carrying a cup through LBM water and MPM sand (src/grasp/dynamic_carry.py), Phase 2 validation.

Water carry (cup-frame LBM, the C++ engine of the test configuration): the force of the water on the cup against
``m (g - a)`` with the cup's actual acceleration from the dynamic arm, and the joint torques the water adds
(``tau - g(q)`` of the robot with the cup) against the reaction ``-J^T W``. Sand pour (MPM, 4 mm grid): the load
of the sand while the cup is held still and the torque it adds, then (slow) the whole pour.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.robot.panda import PANDA_XML

pytestmark = pytest.mark.skipif(not PANDA_XML.exists(), reason="third_party Panda model missing")
G = 9.81


def test_kinematic_default_is_unchanged():
    from src.grasp.granular_scene import GranularSettings
    from src.grasp.liquid_scene import LiquidSettings
    from src.grasp.material_scene import ScriptedPanda

    assert LiquidSettings().arm == "kinematic" and GranularSettings().arm == "kinematic"
    from src.grasp.liquid_scene import LiquidCarrySim

    sim = LiquidCarrySim(LiquidSettings(frame="cup", threads=2))
    assert type(sim.robot) is ScriptedPanda and not sim.dynamic


def test_cup_payload_is_the_glass_plates():
    from src.grasp.dynamic_carry import GLASS_DENSITY, DynamicCarrier
    from src.grasp.liquid_scene import LiquidCarrySim, LiquidSettings

    sim = LiquidCarrySim(LiquidSettings(frame="cup", threads=2, arm="dynamic"))
    C = sim.container
    vol = sum(float(np.prod(2.0 * h)) for _, _, h in C.parts())
    assert isinstance(sim.robot, DynamicCarrier)
    assert sim.robot.payload["mass"] == pytest.approx(GLASS_DENSITY * vol, rel=1e-12)
    tree = sim.robot.robot.dyn.tree
    host = sim.robot.robot.dyn.body_index("hand")
    from src.robot.dynamics import panda_tree

    assert tree.mass[host] == pytest.approx(panda_tree().mass[host] + sim.robot.payload["mass"], rel=1e-12)


@pytest.fixture(scope="module")
def carry():
    from src.grasp.liquid_scene import LiquidCarrySim, LiquidSettings

    sim = LiquidCarrySim(LiquidSettings(frame="cup", threads=4, arm="dynamic"))
    while not sim.done and sim.t < 3.6:   # idle, lift, shake, pause
        sim.step()
    return sim


def test_water_force_is_m_g_minus_a(carry):
    sim = carry
    L = sim.arrays()
    ph = np.asarray(L["phase"])
    m = np.asarray(L["in_cup"], float)
    rigid = m[:, None] * (np.array([0.0, 0.0, -G]) - L["accel"])
    F = L["F_water"]
    still = ph == "pause"
    assert np.abs(F[still, 2].mean() / rigid[still, 2].mean() - 1.0) < 1e-2       # at rest: the weight
    shake = ph == "shake"
    err = np.sqrt(np.mean((F[shake] - rigid[shake]) ** 2, axis=0))
    assert err[2] < 0.05 * sim.weight and err[0] < 0.1 * sim.weight              # plus the sloshing part
    assert sim.failed is None and abs(sim.mass_change()) < 1e-6


def test_water_adds_its_reaction_to_the_joint_torques(carry):
    sim = carry
    L = {k: np.asarray(v) for k, v in sim.dlog.items()}
    ph = np.asarray(sim.log["phase"])[1:]
    dyn = sim.robot.robot.dyn
    g = np.array([dyn.gravity_torque(z) for z in L["z"]])
    dtau = (L["tau"] - g)[:, :7]
    react = -L["Q_load"][:, :7]
    still = ph == "pause"
    a, b = dtau[still].mean(axis=0), react[still].mean(axis=0)
    # the largest share (J2, about 0.5 N of water on a 0.42 m lever) to 1 %; the other joints to 5 % of it (the
    # residual sloshing in the pause moves the wrist a little: inertial torques the static reaction does not have)
    assert a[1] == pytest.approx(b[1], rel=1e-2) and np.abs(b[1]) == pytest.approx(0.21, rel=0.1)
    assert np.abs(a - b).max() < 0.05 * np.abs(b).max()
    assert 1e3 * L["ee_err"].max() < 2.0                         # tracking within 2 mm (shake at 2.5 Hz)


def _sand(t_max, idle_s=0.2):
    from src.grasp.granular_scene import GranularSettings, GranularSim

    sim = GranularSim(GranularSettings(arm="dynamic", dx=0.004, threads=4, idle_s=idle_s))
    while not sim.done and sim.t < t_max:
        sim.step()
    return sim


def test_sand_load_and_torque_while_held_still():
    sim = _sand(1.0, idle_s=1.0)   # a longer idle phase: the cup of sand held still by the dynamic arm
    L = {k: np.asarray(v) for k, v in sim.dlog.items()}
    load = np.asarray(sim.log["load"])[1:]
    ph = np.asarray(sim.log["phase"])[1:]
    tt = np.asarray(sim.dlog["t"])
    last = (ph == "idle") & (tt > 0.7) & (tt < 0.95)   # settled, before the reference (one step look-ahead) starts the lift
    assert load[last].mean() == pytest.approx(sim.mass * G, rel=2e-2)
    dyn = sim.robot.robot.dyn
    g = np.array([dyn.gravity_torque(z) for z in L["z"][last]])
    dtau = (L["tau"][last] - g)[:, :7].mean(axis=0)
    react = -L["Q_load"][last, :7].mean(axis=0)
    assert np.abs(dtau - react).max() < 0.03 * np.abs(react).max()


@pytest.mark.slow
def test_sand_pour_with_the_dynamic_arm():
    sim = _sand(60.0)
    assert sim.success() and sim.failed is None
    L = {k: np.asarray(v) for k, v in sim.dlog.items()}
    P_arm, P_mat = L["P_arm"], L["P_mat"]
    assert abs(P_arm.sum() - P_mat.sum()) < 0.02 * np.abs(P_mat).sum()
