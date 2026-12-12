"""Two-way coupling of the dynamic Panda with the object physics (Phase 2): src/robot/coupling.py,
src/grasp/fem_coupling.py, src/grasp/dynamic_grasp.py.

Fast tests: geometry and Jacobians of the pads, payload, the force-limited hand, the stability of explicit vs
linearly implicit force exchange on a penalty wall.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.robot.control import HAND_FORCE_CONT
from src.robot.coupling import FINGERS, DynamicPanda
from src.robot.dynamics import G_STD, PandaDynamics, panda_tree, with_payload
from src.robot.panda import PANDA_XML

pytestmark = pytest.mark.skipif(not PANDA_XML.exists(), reason="third_party Panda model missing")
RNG = np.random.default_rng(7)
Q0 = np.array([0.0, 0.3, 0.0, -2.0, 0.0, 2.3, 0.8])


def _pads():
    from src.grasp.panda_pads import PandaPads

    return PandaPads()


# ----------------------------------------------------------------------------- geometry
def test_pad_centres_match_the_kinematics_and_jacobian_matches_differences():
    pads = _pads()
    R = DynamicPanda(Q0, 0.02, pad_center_local=pads.center_local)
    for _ in range(10):
        z = np.concatenate([Q0 + RNG.normal(scale=0.3, size=7), [RNG.uniform(0.0, 0.04)]])
        c = R.pad_centers(z)
        faces = pads.faces(z[:7], pads.gap(z[7]))
        assert np.abs(c - np.array([f.center for f in faces])).max() < 1e-14   # same FK as the object's pad faces
        J = R.jacobians(list(zip(FINGERS, c)), z=z)
        eps = 1e-7
        for i in range(8):
            dz = np.zeros(8)
            dz[i] = eps
            d = (R.pad_centers(z + dz) - R.pad_centers(z - dz)) / (2 * eps)
            for k in range(2):
                assert np.abs(J[k][0][:, i] - d[k]).max() < 1e-8


def test_generalized_force_equals_the_wrench_of_the_dynamics():
    pads = _pads()
    R = DynamicPanda(Q0, 0.02, pad_center_local=pads.center_local)
    z, zd = R.z, RNG.normal(size=8)
    c = R.pad_centers()
    F, T = RNG.normal(size=(2, 3)), RNG.normal(size=(2, 3))
    Q = R.generalized_force(R.jacobians(list(zip(FINGERS, c))), F, T)
    fe = R.dyn.wrench(z, [(FINGERS[k], F[k], c[k], T[k]) for k in range(2)])
    h0 = R.dyn.terms(z, zd)[1]
    h1 = R.dyn.terms(z, zd, fe)[1]
    assert np.abs((h0 - h1) - Q).max() < 1e-12 * max(1.0, np.abs(Q).max())


def test_payload_adds_its_weight_torque():
    """A 0.2 kg point-like payload in the hand changes the gravity torque by -J^T (m g) at its centre."""
    t0 = panda_tree()
    host = t0.attach["hand"][0]
    com = np.array([0.01, -0.02, 0.15])
    t1 = with_payload(t0, host, 0.2, com, 1e-6 * np.eye(3))
    a, b = PandaDynamics(tree=t0), PandaDynamics(tree=t1)
    assert b.tree.mass[host] == pytest.approx(t0.mass[host] + 0.2)
    z = np.concatenate([Q0, [0.02]])
    Rw, pw = a.poses(z)
    x = Rw[host] @ com + pw[host]
    Jv, _ = a.point_jacobian(z, "hand", x)
    dg = b.gravity_torque(z) - a.gravity_torque(z)
    assert np.abs(dg - Jv.T @ (0.2 * np.array([0.0, 0.0, G_STD]))).max() < 1e-9


# ----------------------------------------------------------------------------- the hand
def _finger_wall(k_wall, dt, *, implicit=True, F=10.0, T=0.6):
    """The gripper closing in grasp mode on a penalty wall at s = 0.0185 (force ``k (s_w - s)`` on s per finger) with
    the arm held by the controller; the wall force exchanged explicitly or with its tangent (``K`` hook)."""
    pads = _pads()
    R = DynamicPanda(Q0, 0.02, dt=dt, pad_center_local=pads.center_local)
    R.ctrl.grip_mode, R.ctrl.v_grip, R.ctrl.F_grip = "grasp", -0.01, F
    R.ctrl.start_grasp()
    s_w, out = 0.0185, []
    for n in range(int(round(T / dt))):
        tau, M, h = R.control((Q0, np.zeros(7), np.zeros(7), 0.0, 0.0))
        pen = max(s_w - R.z[7], 0.0)
        Q_c, K_c = np.zeros(8), np.zeros((8, 8))
        Q_c[7] = 2.0 * k_wall * pen                  # two fingers on s
        if implicit and pen > 0.0:
            K_c[7, 7] = 2.0 * k_wall
        z1, zd1 = R.advance(tau, M, h, Q_c, K_c if implicit else None)
        R.commit(z1, zd1, tau)
        out.append((R.z[7], R.zd[7], 2.0 * k_wall * max(s_w - R.z[7], 0.0) / 2.0))
        if not np.isfinite(R.z).all() or abs(R.z[7]) > 1.0:
            return np.asarray(out), R, False
    return np.asarray(out), R, True


def test_hand_grasp_presses_with_the_force_command():
    out, R, ok = _finger_wall(1e5, 1e-3, F=12.0)
    assert ok and R.ctrl.grasp_state == "pressing"
    assert out[-1, 2] == pytest.approx(12.0, rel=1e-3)               # wall force per finger = force command
    assert np.abs(out[-50:, 1]).max() < 1e-5                         # at rest
    with pytest.raises(ValueError):
        R.ctrl.F_grip = HAND_FORCE_CONT + 1.0
        R.control((Q0, np.zeros(7), np.zeros(7), 0.0, 0.0))


@pytest.mark.parametrize("k_wall", [1e4, 1e6, 1e8])
def test_implicit_contact_exchange_is_stable_explicit_is_not(k_wall):
    """m_eff of s is 0.23 kg (2 x 0.015 kg fingers + 2 x 0.1 kg armature): explicit exchange is unstable once
    2 k dt^2 / m_eff > 4 (k = 1e6 N/m at 1 ms gives 8.7); with the tangent it is stable for every stiffness."""
    dt = 1e-3
    m_eff = DynamicPanda(Q0, 0.02).dyn.mass_matrix(np.concatenate([Q0, [0.02]]))[7, 7]
    assert m_eff == pytest.approx(0.23, rel=0.01)
    out_i, _, ok_i = _finger_wall(k_wall, dt, implicit=True)
    assert ok_i and out_i[-200:, 2].mean() == pytest.approx(10.0, rel=1e-2)     # pressing at the command
    out_e, _, ok_e = _finger_wall(k_wall, dt, implicit=False)
    stable_e = ok_e and abs(out_e[-200:, 2].mean() - 10.0) < 0.1 and np.ptp(out_e[-200:, 2]) < np.ptp(out_e[:300, 2])
    assert stable_e == (2.0 * k_wall * dt**2 / m_eff < 4.0)
