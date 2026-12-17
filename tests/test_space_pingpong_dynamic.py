"""Space ping-pong on the dynamic arm (src/grasp/space_pingpong_dynamic.py): paddle payload, paddle pose of the dynamic arm against the
kinematic one, the limit check of the planned quintic, computed torque on the floating base, the impact impulse on the arm."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.grasp.space_pingpong_dynamic import (S_HOLD, DynamicSettings, DynamicSpacePingPong, _FloatingArm, paddle_payload)
from src.grasp.space_pingpong_scene import Paddle, Quintic, Settings, segment_limits
from src.robot.dynamics import panda_tree, with_payload
from src.robot.franka_limits import QDD_MAX, QDDD_MAX

ROOT = Path(__file__).resolve().parents[1]
CAL = json.loads((ROOT / "examples" / "g_space_pingpong" / "data" / "calibration.json").read_text())


def test_paddle_payload_mass_and_centre():
    s = Settings()
    pl = paddle_payload(panda_tree(), s)
    r, t = s.paddle_radius, Paddle.BLADE_T
    assert pl["mass_blade"] == pytest.approx(540.0 * np.pi * r * r * t, rel=1e-12)
    assert pl["mass_handle"] == pytest.approx(540.0 * 0.026 * 0.016 * (s.paddle_offset - 0.075 - r), rel=1e-12)
    assert pl["mass"] == pytest.approx(0.0808, abs=2e-4)
    c = pl["com_hand"]                                         # on the hand's approach axis, between the handle and the blade centre
    assert abs(c[0]) < 1e-12 and abs(c[1]) < 1e-12 and 0.075 < c[2] < s.paddle_offset
    assert np.all(np.linalg.eigvalsh(pl["inertia_host"]) > 0)


def test_segment_limits_match_finite_differences():
    tq = Quintic(np.zeros(7))
    rng = np.random.default_rng(1)
    c = Quintic._coef(0.3, rng.normal(size=7) * 0.1, rng.normal(size=7), rng.normal(size=7), rng.normal(size=7) * 0.1, rng.normal(size=7),
                      np.zeros(7))
    lim = segment_limits(c, 0.3, dt=1e-4)
    s = np.linspace(0, 0.3, 3001)
    P = np.stack([s ** k for k in range(6)], 1) @ c
    acc = np.diff(P, 2, axis=0) / (s[1] - s[0]) ** 2
    jerk = np.diff(P, 3, axis=0) / (s[1] - s[0]) ** 3
    assert lim["acc"] == pytest.approx((np.abs(acc).max(0) / QDD_MAX).max(), rel=1e-3)
    assert lim["jerk"] == pytest.approx((np.abs(jerk).max(0) / QDDD_MAX).max(), rel=5e-3)   # the third difference sits 1.5 samples inside the end, where the jerk is largest
    del tq


def test_floating_computed_torque_gives_the_commanded_joint_acceleration():
    """Schur complement of the base rows: with zero tracking error the controller's torque makes the free system's joints accelerate at
    exactly the reference acceleration (forward dynamics of the full floating model)."""
    s = Settings()
    tree = panda_tree(gravity=(0.0, 0.0, 0.0))
    pl = paddle_payload(tree, s)
    tree = with_payload(tree, pl["host"], pl["mass"], pl["com_host"], pl["inertia_host"])
    q0 = np.array([0.0, 0.2, 0.0, -2.0, 0.0, 0.75, 2.356])
    A = _FloatingArm(q0, tree, 1e-3)
    rng = np.random.default_rng(2)
    A.s.nu[:] = rng.normal(size=A.fb.nv) * 0.3
    A.ctrl.tau_prev = None                                      # no rate limit from the start torque
    qdd = rng.normal(size=7) * 0.5
    tau = A.control((A.s.z[:7].copy(), A.s.zd[:7].copy(), qdd, A.s.z[7], A.s.zd[7]))
    nud = A.fb.forward_dynamics(A.s, tau)
    assert np.abs(nud[6:13] - qdd).max() < 1e-9


@pytest.mark.slow
def test_dynamic_earth_short_run_tracks_and_hits():
    sim = DynamicSpacePingPong(Settings(env="earth", sigma_y_cal=CAL["sigma_y_Pa"], t_end=1.3))
    pad = Paddle(sim.s)
    q = sim.q_home + 0.05
    st = (np.concatenate([q, [S_HOLD]]), np.zeros(8))
    p, n, _ = sim._paddle_from_hand(*sim.arm.hand_pose(st))
    pk, nk, _ = pad.pose(q)
    assert np.abs(p - pk).max() < 1e-12 and np.abs(n - nk).max() < 1e-12
    while sim.t < 1.3 and sim.failed is None:
        sim.step(1 / 60)
    assert sim.failed is None and len(sim.hit_log) >= 2
    for h in sim.hit_log:
        assert h["face_err_mm"] < 0.5 and h["normal_err_deg"] < 0.05
        assert abs(h["dv_n_step"] / h["dv_n_pred"] - 1.0) < 0.02         # effective-mass prediction of the impact's velocity change
    assert all(p["limits_ok"] for p in sim.plans)


@pytest.mark.slow
def test_dynamic_orbit_impulse_balance_on_the_free_base(monkeypatch):
    from src.grasp.shell_ball import ShellBall

    # Each physical impact gets one FEM solve. Planning must not add trial impacts.
    bounce = ShellBall.bounce
    calls = 0

    def counted_bounce(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        return bounce(self, *args, **kwargs)

    monkeypatch.setattr(ShellBall, "bounce", counted_bounce)
    sim = DynamicSpacePingPong(Settings(env="orbit", sigma_y_cal=CAL["sigma_y_Pa"], t_end=0.8), DynamicSettings(fb_integrator="rk4"))
    while sim.t < 0.8 and sim.failed is None:
        sim.step(1 / 60)
    assert calls == len(sim.impacts) > 0
    h = [x for x in sim.hit_log if "dL_robot" in x]
    assert h
    for x in h:                                                 # the robot's momentum change equals minus the ball's (and its moment)
        assert np.linalg.norm(np.subtract(x["dL_robot"], x["dL_expected"])) < 1e-4 * np.linalg.norm(x["dL_expected"])
        assert np.linalg.norm(np.subtract(x["dH_robot"], x["dH_expected"])) < 1e-4 * np.linalg.norm(x["dH_expected"])
