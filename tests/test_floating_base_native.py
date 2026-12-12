"""Native floating-base kernels (src/robot/floating_base_native.py, cpp/floating_base/fbase.cpp) against the Python reference.

Every kernel on random states of the orbit model (the free Panda with the bat as a payload of the hand, g = 0, and once with gravity
and a base payload): floating terms (M, h), mass matrix, body poses, hand pose, point Jacobian, base twist of the momentum,
generalised Jacobian, base prediction along a quintic plan, the arm FK / FD Jacobian / paddle IK, the segment limits and
candidate coefficients, the RK4 step, and the planner's whole ``_paddle_joints`` loop. Tolerances are round-off sized: the C++
follows the Python / numba order of operations, but Eigen's LU / Cholesky / SVD replace LAPACK and NumPy's BLAS rounds its own
way (the forward-difference Jacobian with eps = 1e-6 amplifies the round-off of the FK by 1e6, hence its looser bound)."""

from __future__ import annotations

import os

import numpy as np
import pytest

from src.robot import floating_base_native as fbn
from src.robot.panda import PANDA_XML

pytestmark = pytest.mark.skipif(not (fbn.available() and PANDA_XML.exists()), reason="native module not built / Panda model missing")

from src.grasp.space_pingpong_dynamic import S_HOLD, DynamicSettings, DynamicSpacePingPong, _FloatingArm, paddle_payload  # noqa: E402
from src.grasp.space_pingpong_scene import Paddle, Quintic, Settings, segment_limits  # noqa: E402
from src.robot.dynamics import panda_tree, with_payload  # noqa: E402
from src.robot.floating_base import FloatingState, PandaFloatingBase, so3_exp  # noqa: E402

Q_PREF = Paddle.Q_PREF


@pytest.fixture(autouse=True)
def _python_reference(monkeypatch):
    """The Python side of every comparison is the reference path (native switched off for the Python calls)."""
    monkeypatch.setenv(fbn.ENV, "0")


def orbit_arm():
    s = Settings(env="orbit")
    tree = panda_tree(gravity=(0.0, 0.0, 0.0))
    pl = paddle_payload(tree, s)
    tree = with_payload(tree, pl["host"], pl["mass"], pl["com_host"], pl["inertia_host"])
    return s, _FloatingArm(Q_PREF, tree, 1e-3)


def planner():
    """A DynamicSpacePingPong carrying only what the planning functions use (no ball, no shell)."""
    s, A = orbit_arm()
    sim = DynamicSpacePingPong.__new__(DynamicSpacePingPong)
    sim.s, sim.d, sim.arm, sim.pad = s, DynamicSettings(), A, Paddle(s)
    sim.k, sim.pending, sim._loads = 0, {}, []
    return sim


def random_state(fb, rng):
    q = Q_PREF + rng.normal(size=7) * 0.3
    z = np.concatenate([q, [S_HOLD]])
    return FloatingState(so3_exp(rng.normal(size=3) * 0.5), rng.normal(size=3) * 0.2, z,
                         np.concatenate([rng.normal(size=6) * 0.3, rng.normal(size=8) * 0.5]))


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))


def test_terms_mass_matrix_poses_and_jacobians():
    rng = np.random.default_rng(1)
    for grav, payload in (((0.0, 0.0, 0.0), None), ((0.0, 0.0, -9.81), (30.0, np.array([0.02, 0.0, -0.2]), np.diag([1.0, 0.9, 0.7])))):
        fb = PandaFloatingBase(gravity=grav, base_payload=payload)
        m = fbn.model(fb)
        for _ in range(5):
            st = random_state(fb, rng)
            fe = rng.normal(size=(fb.tree.n, 6))
            fbs = rng.normal(size=6)
            M, h = fb.terms(st, fe, fbs)
            Mn, hn = m.terms(st.R, st.z, st.nu, fe, fbs)
            assert rel(Mn, M) < 1e-14 and rel(hn, h) < 1e-13
            assert rel(m.mass_matrix(st.z), fb.mass_matrix(st)) < 1e-14
            Rw, pw = fb.poses(st)
            Rn, pn = m.poses(st.R, st.p, st.z)
            assert np.abs(Rn - Rw).max() < 1e-14 and np.abs(pn - pw).max() < 1e-14
            x = rng.normal(size=3)
            Jv, Jw = fb.point_jacobian(st, "hand", x)
            Jvn, Jwn = m.point_jacobian(st.R, st.p, st.z, fb.body_index("hand"), x)
            assert np.abs(Jvn - Jv).max() < 1e-14 and np.abs(Jwn - Jw).max() < 1e-14
            mo, mn = fb.momentum(st), fbn.momentum(fb, st)
            for k in ("L", "H_O", "H_c", "c", "v_c"):
                assert np.abs(mn[k] - mo[k]).max() < 1e-14 * max(1.0, np.abs(mo[k]).max())
            tau = rng.normal(size=8)
            assert rel(m.forward_dynamics(st.R, st.z, st.nu, tau, fe, fbs), fb.forward_dynamics(st, tau, fe, fbs)) < 1e-12


def test_rk4_step_matches_python():
    rng = np.random.default_rng(2)
    for grav in ((0.0, 0.0, 0.0), (0.0, 0.0, -9.81)):
        fb = PandaFloatingBase(gravity=grav)
        for _ in range(4):
            st = random_state(fb, rng)
            tau = rng.normal(size=8) * 5
            fe = rng.normal(size=(fb.tree.n, 6))
            fbs = rng.normal(size=6)
            for args in ((None, None), (fe, fbs)):
                s1 = fb.step_rk4(st, tau, 1e-3, *args)
                n1 = fbn.step_rk4(fb, st, tau, 1e-3, *args)
                assert np.abs(n1.R - s1.R).max() < 1e-15 * 10
                assert np.abs(n1.p - s1.p).max() < 1e-15 * 10
                assert np.abs(n1.z - s1.z).max() < 1e-14
                assert rel(n1.nu, s1.nu) < 1e-13


def test_base_twist_gen_jacobian_and_prediction():
    sim = planner()
    A = sim.arm
    m = fbn.model(A.fb)
    rng = np.random.default_rng(3)
    H, L = rng.normal(size=3) * 0.01, rng.normal(size=3) * 0.01
    for _ in range(5):
        st = random_state(A.fb, rng)
        V, _ = sim._base_twist(st.R, st.p, st.z, st.zd, H, L)
        assert rel(m.base_twist(st.R, st.p, st.z, st.zd, H, L), V) < 1e-12
        x = rng.normal(size=3)
        Jg, drift = sim._gen_jacobian(st.R, st.p, st.z, x, H, L)
        Jgn, dn = m.gen_jacobian(st.R, st.p, st.z, x, H, L, 7)
        assert rel(Jgn, Jg) < 1e-12 and rel(dn, drift) < 1e-12
        Rh, ph = A.hand_pose(st)
        Rhn, phn = m.hand_pose(st.R, st.p, st.z)
        assert np.abs(Rhn - Rh).max() < 1e-14 and np.abs(phn - ph).max() < 1e-14
    # a quintic plan from rest to a moving hit 0.3 s later, the base predicted along it from the momentum
    tq = Quintic(Q_PREF)
    tq.plan(0.0, 0.3, Q_PREF + rng.normal(size=7) * 0.2, rng.normal(size=7) * 0.5)
    st = random_state(A.fb, rng)
    Rb, pb = sim._predict_base(0.01, 0.29, tq.segs, st.R, st.p, H, L)
    a, b, c = fbn.seg_arrays(tq.segs)
    Rn, pn = m.predict_base(a, b, c, 0.01, 0.29, st.R, st.p, H, L, 4.0e-3, S_HOLD)
    assert np.abs(Rn - Rb).max() < 1e-13 and np.abs(pn - pb).max() < 1e-13


def test_paddle_fk_jacobian_ik():
    s = Settings()
    pad = Paddle(s)
    P = fbn.paddle(pad)
    rng = np.random.default_rng(4)
    for _ in range(10):
        q = Q_PREF + rng.normal(size=7) * 0.3
        T = pad.arm.fk(q)
        Rn, pn = P.fk(q)
        assert np.abs(Rn - T[:3, :3]).max() < 1e-14 and np.abs(pn - T[:3, 3]).max() < 1e-14
        assert np.abs(P.jacobian(q) - pad.arm.jacobian(q)).max() < 1e-8          # FD with eps 1e-6: FK round-off x 1e6
    home = np.array(s.home)
    for _ in range(10):
        p = home + rng.normal(size=3) * 0.05
        n = np.array([0.0, 0.0, 1.0]) + rng.normal(size=3) * 0.2
        seed = Q_PREF + rng.normal(size=7) * 0.1
        q, err = pad.ik(p, n, seed)
        qn, errn = fbn.ik(pad, p, n, seed)
        assert abs(errn - err) < 1e-9                                           # reachable targets end near 2e-10, others at the same residual
        assert np.abs(qn - q).max() < 1e-8                                       # the null-space pull stops at the residual


def test_segment_limits_and_candidate():
    rng = np.random.default_rng(5)
    Lm = fbn.limits()
    for T in (0.04, 0.123, 0.3, 0.71, 1.9):
        c = Quintic._coef(T, Q_PREF, rng.normal(size=7), rng.normal(size=7), Q_PREF + rng.normal(size=7) * 0.3, rng.normal(size=7),
                          np.zeros(7))
        lim = segment_limits(c, T)
        pos, vel, acc, jerk, worst, ja = Lm.segment_limits(np.ascontiguousarray(c), T, 5e-4)
        for k, v in (("pos", pos), ("vel", vel), ("acc", acc), ("jerk", jerk), ("worst", worst)):
            assert v == pytest.approx(lim[k], rel=1e-13, abs=1e-15)
        assert ja == lim["joint_acc_max"]
    tq = Quintic(Q_PREF)
    tq.plan(0.0, 0.25, Q_PREF + 0.1, np.full(7, 0.4))
    for _ in range(5):
        t0, t1 = 0.1 + rng.uniform(0, 0.1), 0.45 + rng.uniform(0, 0.2)
        q1, v1 = Q_PREF + rng.normal(size=7) * 0.3, rng.normal(size=7)
        segs, lim, tr = tq.candidate(t0, t1, q1, v1)
        q0, v0, a0 = tq.eval(t0)
        c_move, c_stop, trn, limn = fbn.candidate(t1 - t0, q0, v0, a0, q1, v1, np.zeros(7), q1, 0.3)
        assert trn == tr
        assert rel(c_move, segs[-3][2]) < 1e-12 and rel(c_stop, segs[-2][2]) < 1e-12
        for k in ("pos", "vel", "acc", "jerk", "worst", "stop_worst"):
            assert limn[k] == pytest.approx(lim[k], rel=1e-12)


def test_paddle_joints_loop_matches_python(monkeypatch):
    """The whole orbit planner step (_paddle_joints) on a moving, drifting robot: same converged hit joints and speeds, base pose,
    residual and iteration count."""
    sim = planner()
    rng = np.random.default_rng(6)
    A = sim.arm
    A.s = FloatingState(so3_exp(rng.normal(size=3) * 0.3), rng.normal(size=3) * 0.05, np.concatenate([Q_PREF + 0.05, [S_HOLD]]),
                        np.concatenate([rng.normal(size=6) * 0.05, rng.normal(size=7) * 0.3, [0.0]]))
    sim.traj = Quintic(Q_PREF)
    sim.traj.plan(0.0, 0.2, Q_PREF + 0.05, rng.normal(size=7) * 0.3)
    sim.k = 37
    t_now = 0.0374
    for trial in range(4):
        ti = 0.30 + 0.03 * trial
        n = np.array([0.05, -0.03, 1.0]) + rng.normal(size=3) * 0.05
        n /= np.linalg.norm(n)
        p = np.array([0.55, 0.0, 0.35]) + rng.normal(size=3) * 0.03
        un = 0.3 + 0.2 * trial
        monkeypatch.setenv(fbn.ENV, "0")
        q1, qd1, res = sim._paddle_joints(t_now, ti, p, n, un)
        info = dict(sim._plan_info)
        monkeypatch.setenv(fbn.ENV, "1")
        q1n, qd1n, resn = sim._paddle_joints(t_now, ti, p, n, un)
        infon = dict(sim._plan_info)
        assert info["base_iter"] == infon["base_iter"]
        assert np.abs(q1n - q1).max() < 1e-8 and np.abs(qd1n - qd1).max() < 1e-7
        assert abs(resn - res) < 1e-8 and np.abs(np.subtract(infon["base_pred_p"], info["base_pred_p"])).max() < 1e-9
        assert np.abs(np.subtract(infon["face_plan"], info["face_plan"])).max() < 1e-8


def test_switch_off_restores_python(monkeypatch):
    monkeypatch.setenv(fbn.ENV, "0")
    assert not fbn.enabled()
    monkeypatch.setenv(fbn.ENV, "1")
    assert fbn.enabled() == fbn.available()
    assert os.environ[fbn.ENV] == "1"


@pytest.mark.parametrize("flexible", [False, True])
def test_rail_vehicle_loop_matches_python(flexible):
    """The rail vehicle's native time loop (``rail_run``, rigid car body; ``rail_run_flex``, the car body's modal reduced
    model) against the Python loop of scripts/mechanics/run_rail_joint_vibration.py: 0.83 s at 60 m/s over two dipped
    joints, every 100th state compared."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts/mechanics/run_rail_joint_vibration.py"
    spec = importlib.util.spec_from_file_location("rail_joint", path)
    rj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rj)
    if flexible and rj.FLEX is None:
        pytest.skip("car body ROM not built (scripts/mechanics/rail_carbody_fem.py)")
    args = dict(v=60.0, Csz=35822.76851949925, Cpz=13486.490756702238, settle=0.0, periods=2, capture_every=100,
                flex="auto" if flexible else None)
    a = rj.simulate(**args, backend="python")
    b = rj.simulate(**args, backend="native")
    assert len(a["frames"]) == len(b["frames"]) > 400
    for x, y in zip(a["frames"], b["frames"]):
        np.testing.assert_allclose(y["p"], x["p"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(y["pw"], x["pw"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(y["Rw"], x["Rw"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(y["u"], x["u"], rtol=0, atol=1e-15)
        np.testing.assert_allclose(y["F"], x["F"], rtol=1e-9, atol=1e-6)
        if flexible:
            np.testing.assert_allclose(y["xi"], x["xi"], rtol=0, atol=1e-15)
    assert set(a["amp"]) == ({"z_c", "pitch", "bend"} if flexible else {"z_c", "pitch"})
    for k in a["amp"]:
        assert abs(b["amp"][k] / a["amp"][k] - 1) < 1e-8
    assert b["F_max_N"] == pytest.approx(a["F_max_N"], rel=1e-10)
