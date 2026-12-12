"""Own articulated rigid-body dynamics of the Panda (src/robot/dynamics.py, control.py): validation.

MuJoCo is used in ``test_mujoco_reference`` only, as an independent reference for our numbers (the
``mujoco`` Python package, test-only; it is not part of the simulator and is skipped when missing).
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.special import ellipk

from src.robot.control import PANDA_TAU_MAX, PandaJointController
from src.robot.dynamics import (G_STD, ArticulatedBody, PandaDynamics, TreeModel, aba, crba, panda_tree,
                                rnea)
from src.robot.panda import PANDA_XML, PandaKinematics, panda_model

pytestmark = pytest.mark.skipif(not PANDA_XML.exists(), reason="third_party Panda model missing")
RNG = np.random.default_rng(12345)


def _random_state(tree, rng=RNG):
    lo = np.where(np.isfinite(tree.q_min), tree.q_min, -np.pi)
    hi = np.where(np.isfinite(tree.q_max), tree.q_max, np.pi)
    return rng.uniform(lo, hi), rng.normal(size=tree.n), rng.normal(size=tree.n)


# ----------------------------------------------------------------------------- data
def test_inertial_data_from_description():
    """Masses, COMs, inertias, damping, armature of panda.xml are read; the hand is merged into link7."""
    m = panda_model()
    t = panda_tree()
    assert t.names == ["link1", "link2", "link3", "link4", "link5", "link6", "link7", "left_finger", "right_finger"]
    assert t.mass[0] == pytest.approx(4.970684)
    assert t.mass[6] == pytest.approx(0.735522 + 0.73)            # link7 + hand
    assert t.I_com[0][0, 1] == pytest.approx(-0.000139)            # fullinertia ixy of link1
    assert np.all(t.damping == 1.0) and np.all(t.armature == 0.1)
    assert np.all(t.jtype == [0] * 7 + [1, 1])
    total = sum(b.inertial.mass for b in m.bodies if b.name != "link0")
    assert t.mass.sum() == pytest.approx(total, rel=1e-14)
    for I in t.I_com:   # physical inertias: symmetric, positive, triangle inequality
        assert np.allclose(I, I.T)
        e = np.linalg.eigvalsh(I)
        assert e.min() > 0 and e[2] <= e[0] + e[1] + 1e-12


# ----------------------------------------------------------------------------- algorithm consistency
@pytest.mark.parametrize("coupled", [False, True])
def test_python_and_numba_agree(coupled):
    a = PandaDynamics(coupled_fingers=coupled, backend="python")
    b = PandaDynamics(coupled_fingers=coupled, backend="numba")
    for _ in range(30):
        q, qd, _ = _random_state(a.tree)
        z, zd = np.linalg.lstsq(a.G, q, rcond=None)[0], np.linalg.lstsq(a.G, qd, rcond=None)[0]
        fe = RNG.normal(size=(a.tree.n, 6))
        Ma, ha = a.terms(z, zd, fe)
        Mb, hb = b.terms(z, zd, fe)
        assert np.abs(Ma - Mb).max() <= 1e-13 * np.abs(Ma).max()
        assert np.abs(ha - hb).max() <= 1e-13 * np.abs(ha).max()
        Ra, pa = a.poses(z)
        Rb, pb = b.poses(z)
        assert np.abs(Ra - Rb).max() < 1e-14 and np.abs(pa - pb).max() < 1e-14


def test_mass_matrix_symmetric_positive_definite():
    for coupled in (False, True):
        d = PandaDynamics(coupled_fingers=coupled)
        for _ in range(200):
            z = d.G.T @ _random_state(d.tree)[0] / np.maximum(d.G.sum(0), 1)
            M = d.mass_matrix(z)
            assert np.abs(M - M.T).max() == 0.0
            assert np.linalg.eigvalsh(M).min() > 0.09     # armature 0.1 on every diagonal entry


def test_rnea_forward_dynamics_round_trip_and_aba():
    """M qdd + h + D qd = tau round trip, CRBA + Cholesky vs ABA, both to round-off."""
    d = PandaDynamics(coupled_fingers=False, backend="python")
    t = d.tree
    worst = np.zeros(3)
    for _ in range(100):
        q, qd, qdd = _random_state(t)
        fe = RNG.normal(size=(t.n, 6))
        tau = d.inverse_dynamics(q, qd, qdd, fe)
        worst[0] = max(worst[0], np.abs(d.forward_dynamics(q, qd, tau, fe) - qdd).max() / np.abs(qdd).max())
        a = aba(t, q, qd, tau - d.D @ qd, fe)
        worst[1] = max(worst[1], np.abs(a - qdd).max() / np.abs(qdd).max())
        # RNEA with qdd vs CRBA: tau - h = H qdd
        h = rnea(t, q, qd, np.zeros(t.n), fe)
        worst[2] = max(worst[2], np.abs(rnea(t, q, qd, qdd, fe) - h - crba(t, q) @ qdd).max())
    assert worst[0] < 1e-12 and worst[1] < 1e-12 and worst[2] < 1e-12, worst


def test_coupled_fingers_are_the_projection():
    a = PandaDynamics(coupled_fingers=False)
    b = PandaDynamics(coupled_fingers=True)
    z = np.r_[_random_state(b.tree)[0][:7], 0.013]
    zd = RNG.normal(size=8)
    Ma, ha = a.terms(b.full(z), b.full(zd))
    Mb, hb = b.terms(z, zd)
    assert np.allclose(b.G.T @ Ma @ b.G, Mb, rtol=0, atol=1e-14) and np.allclose(b.G.T @ ha, hb, rtol=0, atol=1e-13)


# ----------------------------------------------------------------------------- physics checks
def test_static_gravity_torque_against_hand_calculation():
    """g(q) against tau_i = -z_i . sum_{j distal} (c_j - o_i) x m_j g (hinge) / -a_i . sum m_j g (slide),
    with the body frames of our forward kinematics (src/robot/panda.py) and the description's inertials,
    independent of the spatial-vector code."""
    model = panda_model()
    kin = PandaKinematics(base=(0.2, -0.1, 0.05))
    d = PandaDynamics(coupled_fingers=False, base=(0.2, -0.1, 0.05))
    g = np.array([0.0, 0.0, -G_STD])
    names = [b.name for b in model.bodies]
    for _ in range(50):
        q = _random_state(d.tree)[0]
        q[7:] = RNG.uniform(0, 0.04, 2)
        F = kin.body_frames(q[:7], 0.0)
        F = {**F, **{k: v for k, v in kin.body_frames(q[:7], q[7]).items() if k == "left_finger"},
             **{k: v for k, v in kin.body_frames(q[:7], q[8]).items() if k == "right_finger"}}
        tau = np.zeros(9)
        for i, jn in enumerate(d.tree.joint_names):
            k = next(n for n, b in enumerate(model.bodies) if any(j.name == jn for j in b.joints))
            jt = model.bodies[k].joints[0]
            a_w = F[names[k]][:3, :3] @ jt.axis
            o = F[names[k]][:3, 3]
            for n, b in enumerate(model.bodies):  # bodies distal of (or equal to) body k
                anc, ok = n, False
                while anc >= 0:
                    if anc == k:
                        ok = True
                        break
                    anc = model.bodies[anc].parent
                if not ok or b.inertial is None:
                    continue
                c = F[b.name][:3, :3] @ b.inertial.com + F[b.name][:3, 3]
                W = b.inertial.mass * g
                tau[i] += -a_w @ np.cross(c - o, W) if jt.type == "hinge" else -a_w @ W
        assert np.abs(d.gravity_torque(q) - tau).max() < 1e-12 * max(1.0, np.abs(tau).max())


def test_external_wrench_is_jacobian_transpose():
    """A world force F and couple T on the hand at a point p give h = -J_p^T F - J_w^T T (no gravity, rest),
    J by central differences of our forward kinematics."""
    d = PandaDynamics(coupled_fingers=False, gravity=(0.0, 0.0, 0.0))
    kin = PandaKinematics()
    for _ in range(10):
        q = _random_state(d.tree)[0]
        q[7:] = 0.02
        Fh = kin.body_frames(q[:7], 0.02)["hand"]
        p_loc = np.array([0.01, -0.02, 0.1])
        p = Fh[:3, :3] @ p_loc + Fh[:3, 3]
        F, T = RNG.normal(size=3), RNG.normal(size=3)
        fe = d.wrench(q, [("hand", F, p, T)])
        _, h = d.terms(q, np.zeros(9), fe)
        J = np.zeros((6, 9))
        eps = 1e-6
        for k in range(7):
            dq = np.zeros(7)
            dq[k] = eps
            Tp, Tm = kin.body_frames(q[:7] + dq, 0.02)["hand"], kin.body_frames(q[:7] - dq, 0.02)["hand"]
            J[:3, k] = (Tp[:3, :3] @ p_loc + Tp[:3, 3] - Tm[:3, :3] @ p_loc - Tm[:3, 3]) / (2 * eps)
            dR = (Tp[:3, :3] - Tm[:3, :3]) / (2 * eps) @ Fh[:3, :3].T
            J[3:, k] = [dR[2, 1], dR[0, 2], dR[1, 0]]
        assert np.abs(h - (-(J[:3].T @ F) - J[3:].T @ T)).max() < 1e-7


def test_energy_conservation_free_arm():
    """Undamped, unactuated Panda falling under gravity from rest (0.5 s, joints reach about 15 rad/s):
    semi-implicit Euler energy error is first order in dt (1.5 % of the peak kinetic energy at 1 ms),
    RK4 fourth order. Measured on 2026-11-14: max |dE| 0.66 / 0.33 / 0.16 J at dt 1 / 0.5 / 0.25 ms."""
    d = PandaDynamics()
    d.D[:] = 0.0
    z0 = np.r_[0.3, -0.4, 0.2, -1.8, 0.4, 1.5, 0.6, 0.02]
    zd0 = np.r_[0.8, -0.5, 0.6, 0.7, -1.0, 0.9, 1.2, 0.0]
    E0 = sum(d.energy(z0, zd0))

    def run(stepper, dt, T=0.5):
        z, zd, err, ke = z0.copy(), zd0.copy(), 0.0, 0.0
        for _ in range(int(round(T / dt))):
            z, zd = stepper(z, zd, np.zeros(8), dt)
            K, V = d.energy(z, zd)
            err, ke = max(err, abs(K + V - E0)), max(ke, K)
        return err, ke

    e = [run(d.step, dt) for dt in (1e-3, 5e-4, 2.5e-4)]
    assert e[0][0] < 0.02 * e[0][1]
    assert 1.8 < e[0][0] / e[1][0] < 2.2 and 1.8 < e[1][0] / e[2][0] < 2.2
    r = [run(d.step_rk4, dt, 0.25)[0] for dt in (2e-3, 1e-3)]
    assert r[1] < 1e-5 and r[0] / r[1] > 10.0


def test_compound_pendulum_period_exact():
    """One hinge (tilted frame, offset COM, full inertia): period against T = 4 sqrt(I_O / (m g d)) K(sin^2(th0/2))."""
    Rt = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])   # body x->world y, y->z, z->x
    m, d_com = 1.3, 0.25
    Ic = np.array([[0.02, 0.001, 0.0], [0.001, 0.015, 0.0], [0.0, 0.0, 0.01]])
    # hinge about body z (= world x); COM along body -y (= world -z) hangs down
    tree = TreeModel(names=["b"], joint_names=["j"], parent=np.array([-1]), jtype=np.array([0]),
                     axis=np.array([[0.0, 0.0, 1.0]]), R_tree=Rt[None], p_tree=np.zeros((1, 3)),
                     mass=np.array([m]), com=np.array([[0.0, -d_com, 0.0]]), I_com=Ic[None],
                     armature=np.zeros(1), damping=np.zeros(1), q_min=np.array([-np.inf]), q_max=np.array([np.inf]))
    body = ArticulatedBody(tree, backend="python")
    I_O = Ic[2, 2] + m * d_com ** 2
    th0 = 2.0
    T_exact = 4.0 * np.sqrt(I_O / (m * G_STD * d_com)) * ellipk(np.sin(th0 / 2) ** 2)

    def quarter(stepper, dt):
        z, zd, t = np.array([th0]), np.zeros(1), 0.0
        while True:
            z1, zd1 = stepper(z, zd, np.zeros(1), dt)
            if z1[0] <= 0.0:
                return t + dt * z[0] / (z[0] - z1[0])
            z, zd, t = z1, zd1, t + dt

    assert abs(4 * quarter(body.step_rk4, 1e-3) / T_exact - 1) < 1e-7
    assert abs(4 * quarter(body.step, 1e-3) / T_exact - 1) < 2e-3


def test_double_pendulum_against_textbook_equations():
    """Point-mass double pendulum (relative joint angles) vs the textbook Lagrange equations in absolute
    angles, both integrated with DOP853 at rtol 1e-12; our semi-implicit Euler converges at first order."""
    m1, m2, l1, l2, g = 1.0, 0.7, 0.4, 0.3, G_STD
    Ry = np.eye(3)
    tree = TreeModel(names=["a", "b"], joint_names=["j1", "j2"], parent=np.array([-1, 0]), jtype=np.array([0, 0]),
                     axis=np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]), R_tree=np.stack([Ry, Ry]),
                     p_tree=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -l1]]), mass=np.array([m1, m2]),
                     com=np.array([[0.0, 0.0, -l1], [0.0, 0.0, -l2]]), I_com=np.zeros((2, 3, 3)),
                     armature=np.zeros(2), damping=np.zeros(2), q_min=np.full(2, -np.inf), q_max=np.full(2, np.inf))
    body = ArticulatedBody(tree, backend="python")

    def textbook(_, y):  # absolute angles th1, th2 from the downward vertical
        t1, t2, w1, w2 = y
        dlt = t1 - t2
        A = np.array([[(m1 + m2) * l1, m2 * l2 * np.cos(dlt)], [l1 * np.cos(dlt), l2]])
        b = np.array([-m2 * l2 * w2 ** 2 * np.sin(dlt) - (m1 + m2) * g * np.sin(t1),
                      l1 * w1 ** 2 * np.sin(dlt) - g * np.sin(t2)])
        return [w1, w2, *np.linalg.solve(A, b)]

    def ours(_, y):
        return [*y[2:], *body.forward_dynamics(y[:2], y[2:], np.zeros(2))]

    q0 = np.array([1.2, -0.5, 0.0, 1.0])
    T = 2.0
    ref = solve_ivp(textbook, (0, T), [q0[0], q0[0] + q0[1], q0[2], q0[2] + q0[3]], method="DOP853",
                    rtol=1e-12, atol=1e-12, dense_output=True)
    sol = solve_ivp(ours, (0, T), q0, method="DOP853", rtol=1e-12, atol=1e-12)
    th = ref.sol(T)
    assert abs(sol.y[0, -1] - th[0]) < 1e-8 and abs(sol.y[0, -1] + sol.y[1, -1] - th[1]) < 1e-8
    errs = []
    for dt in (1e-3, 5e-4):
        z, zd = q0[:2].copy(), q0[2:].copy()
        for _ in range(int(round(0.5 / dt))):
            z, zd = body.step(z, zd, np.zeros(2), dt)
        th = ref.sol(0.5)
        errs.append(max(abs(z[0] - th[0]), abs(z[0] + z[1] - th[1])))
    assert errs[0] < 2e-2 and 1.6 < errs[0] / errs[1] < 2.4


def test_implicit_damping_and_coupling_stiffness_stable():
    """Joint damping and an extra stiffness K / damping B (Phase 2 coupling hook) are implicit: a damping
    1e4 N m s/rad and a stiffness 1e7 N m/rad on joint 7 (explicit limits h < 2 m/D, h < 2 sqrt(m/K) are
    about 2e-5 s and 2e-4 s) stay stable and dissipative at 1 ms."""
    d = PandaDynamics(gravity=(0.0, 0.0, 0.0))
    d.D[6, 6] = 1e4
    z, zd = np.r_[0, 0, 0, -1.5, 0, 1.5, 0.3, 0.02], np.r_[0, 0, 0, 0, 0, 0, 5.0, 0]
    for _ in range(200):
        z, zd = d.step(z, zd, np.zeros(8), 1e-3)
    assert abs(zd[6]) < 5.0 * 1e-3 and np.isfinite(z).all()
    d.D[6, 6] = 1.0
    K = np.zeros((8, 8))
    K[6, 6] = 1e7
    B = np.zeros((8, 8))
    B[6, 6] = 10.0
    z, zd = np.r_[0, 0, 0, -1.5, 0, 1.5, 0.3, 0.02], np.zeros(8)
    E = []
    for _ in range(500):
        tau = np.zeros(8)
        tau[6] = -1e7 * (z[6] - 0.29)          # the spring force itself, explicit part
        z, zd = d.step(z, zd, tau, 1e-3, K=K, B=B)
        E.append(0.5 * d.mass_matrix(z)[6, 6] * zd[6] ** 2 + 0.5e7 * (z[6] - 0.29) ** 2)
    assert np.isfinite(z).all() and E[-1] < E[0] and abs(z[6] - 0.29) < 1e-4


try:
    import mujoco  # noqa: F401  (test-only reference)
    HAVE_MUJOCO = True
except ImportError:  # pragma: no cover
    HAVE_MUJOCO = False


@pytest.mark.skipif(not HAVE_MUJOCO, reason="mujoco not installed (test-only reference)")
def test_mujoco_reference():
    """Test-only independent reference: MuJoCo's mass matrix (mj_fullM, armature included), bias forces
    (qfrc_bias) and inverse dynamics (mj_inverse with joint damping) on random states of the same
    description, equality constraint (finger mimic) and contacts disabled. MuJoCo is not used anywhere else."""
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(PANDA_XML))
    dat = mujoco.MjData(m)
    d = PandaDynamics(coupled_fingers=False)
    m.opt.gravity[:] = d.tree.gravity
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_EQUALITY) | int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    worst = np.zeros(3)
    for _ in range(200):
        q, qd, qdd = _random_state(d.tree)
        dat.qpos[:], dat.qvel[:], dat.qacc[:] = q, qd, qdd
        mujoco.mj_forward(m, dat)
        Mm = np.zeros((9, 9))
        mujoco.mj_fullM(m, dat, Mm)
        M, h = d.terms(q, qd)
        worst[0] = max(worst[0], np.abs(Mm - M).max() / np.abs(M).max())
        worst[1] = max(worst[1], np.abs(dat.qfrc_bias - h).max() / np.abs(h).max())
        dat.qacc[:] = qdd
        mujoco.mj_inverse(m, dat)
        tau = d.inverse_dynamics(q, qd, qdd)   # M qdd + h + D qd; MuJoCo: qfrc_inverse = M qdd + bias - passive
        worst[2] = max(worst[2], np.abs(dat.qfrc_inverse - tau).max() / np.abs(tau).max())
    assert worst.max() < 1e-12, worst


# ----------------------------------------------------------------------------- controller
def test_controller_tracks_and_respects_limits():
    """Computed torque on a smooth joint-space move within the Panda limits: small tracking error, torques,
    torque rate and grasp force within the limits; a demand beyond them saturates instead."""
    from src.robot.control import JointTrajectory
    d = PandaDynamics()
    t = np.linspace(0, 2.0, 201)
    q0 = np.array([0.0, -0.3, 0.0, -2.0, 0.0, 1.8, 0.8])
    Q = q0 + 0.4 * np.sin(np.pi * t / 2.0)[:, None] ** 2 * np.array([1, 0.5, -0.5, 0.5, 1, -0.5, 1])
    traj = JointTrajectory(t, Q)
    ctrl = PandaJointController()
    z, zd = np.r_[q0, 0.03], np.zeros(8)
    M, h = d.terms(z, zd)
    ctrl.reset(h)
    dt, err, taus = 1e-3, 0.0, []
    for k in range(2000):
        qd_, vd, ad = traj(k * dt)
        M, h = d.terms(z, zd)
        tau = ctrl(z, zd, (qd_, vd, ad, 0.01, 0.0), M, h, d.D, dt)
        z, zd = d.step(z, zd, tau, dt, terms=(M, h))
        err = max(err, np.abs(traj((k + 1) * dt)[0] - z[:7]).max())
        taus.append(tau)
    taus = np.array(taus)
    assert err < 1e-3
    assert np.all(np.abs(taus[:, :7]) <= PANDA_TAU_MAX + 1e-12)
    assert np.abs(np.diff(taus[:, :7], axis=0)).max() <= 1.0 + 1e-9        # 1000 N m/s at 1 ms
    assert abs(z[7] - 0.01) < 1e-4 and np.abs(taus[:, 7]).max() <= 140.0
    # a jump of 1 rad in the reference: torque rate and saturation hold, wrist joints saturate at 12 N m
    ctrl2 = PandaJointController()
    ctrl2.reset(h)
    tau = ctrl2(z, zd, (z[:7] + 1.0, np.zeros(7), np.zeros(7), z[7], 0.0), M, h, d.D, dt)
    assert np.all(np.abs(tau[:7] - h[:7]) <= 1.0 + 1e-9)
    for _ in range(50):
        tau = ctrl2(z, zd, (z[:7] + 1.0, np.zeros(7), np.zeros(7), z[7], 0.0), M, h, d.D, dt)
    assert np.all(np.abs(tau[:7]) <= PANDA_TAU_MAX) and ctrl2.saturated[4:].all()
    with pytest.raises(ValueError):
        PandaJointController(F_grip=100.0)
