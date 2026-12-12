"""7-DoF FK / IK and arm-mounted grasp lift (ground-truth feedback)."""

from __future__ import annotations

import numpy as np
import pytest

from src.fem.finger_model import FingerFEMModel
from src.grasp.arm import SerialArm7, make_T, pose_error
from src.grasp.arm_sim import build_arm_grasp_sim, grasp_T
from src.grasp.feedback import GroundTruthFeedback
from src.grasp.mechanics import GraspMechanics
from src.grasp.sim import GraspSim
from src.grasp.world import ParallelJawWorld


def test_fk_zero_pose():
    arm = SerialArm7()
    T = arm.fk(np.zeros(7))
    expect = np.array([arm.L_upper + arm.L_fore + arm.L_flange, 0.0, arm.d_base])
    assert np.allclose(T[:3, 3], expect, atol=1e-12)
    assert np.allclose(T[:3, :3], np.eye(3), atol=1e-12)


def test_ik_reaches_grasp_pose():
    arm = SerialArm7()
    T_des = make_T(np.eye(3), [0.22, 0.02, 0.03])
    q0 = np.array([0.0, 0.55, 0.0, 1.70, 0.0, 0.70, 0.0])
    q, err = arm.solve(T_des, q0, n_iter=120, tol=1.5e-3)
    e = pose_error(arm.fk(q), T_des)
    assert err < 2.5e-3
    assert np.linalg.norm(e[:3]) < 2.5e-3
    assert np.linalg.norm(e[3:]) < 0.04


def test_world_T_ee_matches_scalar_lift():
    g = FingerFEMModel.from_config({
        "geometry": {"length": 0.1, "width": 0.02, "height": 0.01},
        "mesh": {"nx": 4, "ny": 2, "nz": 2},
        "material": {"youngs_modulus": 5.0e7, "poisson_ratio": 0.4},
        "boundary_conditions": {"fixed_surface": "root"},
    }).geometry
    w = ParallelJawWorld(g)
    nodes = np.array([[0.08, 0.02, 0.005], [0.0, 0.0, 0.0]])
    lift = 0.03
    T = make_T(np.eye(3), [0.0, 0.0, lift])
    a = w.left_nodes(nodes, 0.03, lift)
    b = w.left_nodes(nodes, 0.03, 0.0, T_ee=T)
    assert np.allclose(a, b)


def _tiny_grasp() -> GraspSim:
    model = FingerFEMModel.from_config({
        "geometry": {"length": 0.1, "width": 0.02, "height": 0.01},
        "mesh": {"nx": 12, "ny": 3, "nz": 3},
        "material": {"youngs_modulus": 5.0e7, "poisson_ratio": 0.4},
        "boundary_conditions": {"fixed_surface": "root"},
    })
    mech = GraspMechanics.build(model, [0.85, 1.0, 0.5], [0.028, 0.024, 0.01], mass=0.12, mu=0.45)
    est = GroundTruthFeedback(mech)
    return GraspSim(
        mech, est, opening_start=0.032, opening_min=0.016, close_speed=0.02,
        lift_height=0.03, lift_speed=0.04, force_target=mech.hold_force + 0.6,
        force_tol=0.20, kp=0.006, ki=0.001, settle_s=0.20, dt=0.01,
    )


def test_grasp_T_places_contact_on_object():
    grasp = _tiny_grasp()
    p_obj = np.array([0.32, 0.0, 0.005])
    T = grasp_T(grasp.mech.contact_local, p_obj)
    w = grasp.mech.world
    left = w.left_contact_world(grasp.mech.contact_local, grasp.mech.object_width, T_ee=T)
    assert np.allclose(left[0], p_obj[0], atol=1e-9)
    assert np.allclose(left[2], p_obj[2], atol=1e-9)
    assert left[1] == pytest.approx(-0.5 * grasp.mech.object_width)


def test_arm_stage_a_lifts():
    sim = build_arm_grasp_sim(_tiny_grasp(), {
        "object_xy": [0.32, 0.0],
        "ik_max_dq": 0.12,
        "ik_tol": 3.0e-3,
    })
    sim.run(t_max=14.0)
    assert sim.success()
    assert sim.obj_z > 0.5 * sim.grasp.lift_height


def test_arm_scene_builds():
    from src.grasp.scene import build_arm_grasp_state

    sim = build_arm_grasp_sim(_tiny_grasp(), {"object_xy": [0.32, 0.0]})
    st = build_arm_grasp_state(sim)
    assert st.n_nodes > 0
    assert any(o.name.startswith("link") for o in st.objects)
    assert any(o.name == "object" for o in st.objects)
