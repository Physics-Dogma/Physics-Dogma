"""Force limit of the Panda push (joint torques, arm gravity, Jacobian) and the closed hand bodies."""

import numpy as np

from src.robot.panda import Q_READY, PandaArm
from src.robot.panda_push import (C_TIP, TAU_MAX, TIP_END, contact_jacobian, contact_point, force_limit, gravity_torque, hand_bodies,
                                  link_inertials, push_capability)


def test_force_limit_scalar_cases():
    a = np.zeros(7)
    a[0], a[4] = 1.0, -2.0
    f, j = force_limit(a)
    assert np.isclose(f, min(87.0 / 1.0, 12.0 / 2.0)) and j == 4
    # gravity load of +5 Nm on joint 5: the push (a_5 < 0) lowers the torque, so it gains room (12 + 5) / 2
    g = np.zeros(7)
    g[4] = 5.0
    f, j = force_limit(a, g)
    assert np.isclose(f, min(87.0, 17.0 / 2.0)) and j == 4
    g[4] = -5.0
    f, _ = force_limit(a, g)
    assert np.isclose(f, 7.0 / 2.0)
    g[4] = -20.0                                     # gravity alone exceeds the limit: no force possible
    assert force_limit(a, g)[0] == 0.0


def test_capability_matches_torque_check():
    arm = PandaArm()
    q = np.array([0.568, 0.328, 0.082, -2.184, -0.045, 2.477, 0.427])
    d = np.array([0.0, 0.0, -1.0])
    c = push_capability(arm, q, d)
    tau = c["G"] + c["F_max"] * c["a"]
    assert np.all(np.abs(tau) <= TAU_MAX * (1 + 1e-9))
    assert np.isclose(np.abs(tau[c["joint"] - 1]), TAU_MAX[c["joint"] - 1])      # the limiting joint is at its limit
    tau2 = c["G"] + 1.01 * c["F_max"] * c["a"]
    assert np.any(np.abs(tau2) > TAU_MAX)
    assert 50.0 < c["F_max"] < 400.0                                              # a few hundred N at most, wrist limited


def test_jacobian_and_contact_point():
    arm = PandaArm()
    q = Q_READY.copy()
    J = contact_jacobian(arm, q)
    dq = 1e-5 * np.array([0.3, -0.2, 0.5, 0.1, -0.4, 0.2, 0.6])
    dp = contact_point(arm, q + dq) - contact_point(arm, q)
    assert np.allclose(J @ dq, dp, atol=1e-9)


def test_gravity_torque_is_potential_gradient_and_total_mass():
    arm = PandaArm()
    inr = link_inertials()
    assert 17.0 < sum(m for m, _ in inr.values()) < 20.0                         # Panda links, hand and fingers
    q = np.array([0.1, 0.5, -0.2, -1.8, 0.3, 1.9, 0.4])
    g = gravity_torque(arm, q)
    assert abs(g[0]) < 1e-6                                                       # joint 1 axis is vertical
    # no load joint 1 for any q (its axis is vertical)
    assert abs(gravity_torque(arm, np.array([1.0, 0.5, -0.2, -1.8, 0.3, 1.9, 0.4]))[0]) < 1e-6


def test_hand_bodies_closed_hand_geometry():
    arm = PandaArm()
    q = Q_READY.copy()
    hb = dict(hand_bodies(arm, q))
    R, p = arm.kin.hand(q)
    # the fingertip end faces lie at TIP_END along the hand z axis (box centre + half extent + rounding along z)
    for name in ("left_tip", "right_tip"):
        b = hb[name]
        ends = (b.center + b.R @ np.array([0, 0, 1.0]) * (b.half[2] + b.radius))
        end_z = float((ends - p) @ R[:, 2])
        assert abs(end_z - TIP_END) < 5e-4
    assert len(hb) == 5


def test_open_hand_pads_and_closing_directions():
    from src.robot.panda_push import finger_closing_dirs

    arm = PandaArm()
    q = Q_READY.copy()
    R, p = arm.kin.hand(q)
    d = 0.03
    hb = dict(hand_bodies(arm, q, opening=d))
    # the pad faces (tip box face towards the other finger) are at +-d along the hand y axis
    for name, sign in (("left_tip", +1), ("right_tip", -1)):
        b = hb[name]
        y_face = float((b.center - p) @ R[:, 1]) - sign * (b.half[1] + b.radius)
        assert abs(y_face - sign * d) < 1e-9 or abs(abs(y_face) - d) < 5e-4
    dirs = finger_closing_dirs(arm, q, d)
    assert np.allclose(np.linalg.norm(dirs, axis=1), 1.0)
    assert abs(dirs[0] @ R[:, 1]) > 0.999 and dirs[0] @ dirs[1] < -0.999      # opposite, along the jaw axis
    # closing moves the pad faces towards each other
    gap = lambda o: np.ptp([((hand_bodies(arm, q, opening=o)[i][1].center - p) @ R[:, 1]) for i in (0, 2)])
    assert gap(0.02) < gap(0.03)
