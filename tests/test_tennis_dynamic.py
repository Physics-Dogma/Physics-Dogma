"""Tennis ball held and released by the dynamic Panda (examples/a_tennis_ball/dynamic_drop.py, round l 2026-11-15)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples" / "a_tennis_ball"))
sys.path.insert(0, str(ROOT))


def test_grip_force_rule():
    from dynamic_drop import grip_force_hold
    assert grip_force_hold(0.5, 2.0) == pytest.approx(2.0 * 0.0577 * 9.80665 / 1.0)
    assert grip_force_hold(0.5, 2.0) < 70.0


def test_hold_by_friction_and_release_rom():
    import tennis_ball as tb
    from dynamic_drop import TennisHoldSim, grip_force_hold, release_summary, tennis_settings

    s = tb.settings(tb.parse_args(["--no-adaptive"]))
    obj = tb.make_object(s)
    F = grip_force_hold()
    sim = TennisHoldSim(obj, tennis_settings(F, hold_s=0.2), arm_dt=1e-3, ball_dt=s["dt"], n_impacts=1)
    while sim.phase != "fall" and not sim.done:
        sim.step()
    assert sim.failed is None and sim.phase == "fall"
    r = release_summary(sim)
    h = r["hold"]
    assert np.mean(h["grip_normal_N_mean"]) == pytest.approx(F, rel=2e-3)
    assert sum(h["friction_z_N_mean"]) == pytest.approx(sim.weight, rel=2e-3)      # the pads alone carry the ball
    assert np.abs(h["slip_relative_to_pads_um"]).max() < 1.0                      # no slip in the hold
    assert 0.0 < r["delay_ms"] < 10.0
    for _ in range(10):
        sim.step()
    assert sim.drop.pad_force_max == 0.0


def test_com_velocity_world_reduced_equals_full_mesh_sum():
    """BallDynamic.com_velocity_world (the fixed linear map of vr, 2026-11-16) equals com_world_velocity (B vr and the
    mass-weighted sum over all nodes) to round-off."""
    import tennis_ball as tb
    from ball_linear import com_world_velocity, floor_face, start_drop

    s = tb.settings(tb.parse_args(["--no-adaptive"]))
    obj = tb.make_object(s)
    start_drop(obj, 0.01, 2.0, floor_face())
    rng = np.random.default_rng(1)
    for _ in range(5):
        obj.vr = rng.standard_normal(obj.vr.size)
        a, b = obj.com_velocity_world(), com_world_velocity(obj)
        assert np.abs(a - b).max() <= 1e-12 * np.abs(b).max()


def _tennis_run(coupling: str, F: float, n_impacts: int = 1):
    import tennis_ball as tb
    from dynamic_drop import TennisHoldSim, release_summary, tennis_settings

    s = tb.settings(tb.parse_args(["--no-adaptive"]))
    obj = tb.make_object(s)
    sim = TennisHoldSim(obj, tennis_settings(F, hold_s=0.1), arm_dt=1e-3, ball_dt=s["dt"], n_impacts=n_impacts,
                        native_coupling=coupling == "native")
    while not sim.done:
        sim.step()
    assert sim.failed is None and sim.phase == "fall"
    return sim, release_summary(sim)


@pytest.mark.parametrize("F", [1.1317, 30.0])
def test_native_coupling_matches_python(F):
    """--coupling native (one native call per interface iteration, deferred commit) against the Python reference on the same scene: same interface iterations, release step and
    floor impact; pad wrenches equal to the round-off-level difference of the pre- / post-rebase evaluation (DETAILS,
    round e: 1e-5 relative), arm state, ball and impact to round-off."""
    sp, rp = _tennis_run("python", F)
    sn, rn = _tennis_run("native", F)
    assert sn._native_ok() and not sp._native_ok()
    Dp, Dn = sp.dyn_arrays(), sn.dyn_arrays()
    assert np.array_equal(Dp["iters"], Dn["iters"])
    assert np.abs(Dp["W"] - Dn["W"]).max() <= 1e-5 * F
    # (30 N, measured 2026-11-16: W 1.9e-4 N, joints 1.2e-7 rad (joint 6 at the load transfer), impact v_in 1.6e-8 and
    # peak force 3e-6 relative; the interface tolerance is couple_tol x 30 N = 0.03 N)
    assert np.abs(Dp["z"] - Dn["z"]).max() < 1e-6
    assert rp["delay_ms"] == rn["delay_ms"]
    ip, i_n = sp.drop.impacts[0], sn.drop.impacts[0]
    assert ip["t_touch"] == i_n["t_touch"] and ip["t_leave"] == i_n["t_leave"]
    assert i_n["v_in"] == pytest.approx(ip["v_in"], rel=1e-7)
    assert i_n["peak"] == pytest.approx(ip["peak"], rel=1e-5)
    assert i_n["v_out"] == pytest.approx(ip["v_out"], rel=1e-7)
    assert i_n["e"] == pytest.approx(ip["e"], rel=1e-7)
    assert sn.physics.restitution_log == sp.physics.restitution_log == []


def test_dynamic_video_states_round_trip(tmp_path):
    """Video pipeline step 1 with the dynamic arm (dynamic_video.py, 2026-11-16): the states of every control step saved and
    read back unchanged, and step 2 accepts them (check_states: the frame schedule at 1x and every frame's renderer input,
    nothing drawn)."""
    import tennis_ball as tb
    import dynamic_video as dv
    from dynamic_drop import TennisHoldSim, grip_force_hold, tennis_settings

    s = tb.settings(tb.parse_args(["--no-adaptive", "--arm", "dynamic"]))
    obj = tb.make_object(s)
    sim = TennisHoldSim(obj, tennis_settings(grip_force_hold(), hold_s=0.05), arm_dt=1e-3, ball_dt=s["dt"], n_impacts=1,
                        native_coupling=True, record_states=True)
    while not sim.done:
        sim.step()
    assert sim.failed is None and len(sim.frames) > 100
    panel = {"object": "tennis ball", "model": "linear FEM, reduced", "model_note": "46 DOF", "material": "rubber",
             "restitution": "e = 0.70", "grip_N": 1.1317, "rtf": 1.0, "wall_s": 1.0, "rtf_note": "test", "loadavg": 1.0, "n_cpu": 16}
    dv.save_states(tmp_path, sim.frames, {"impacts": [], "panel": panel})
    run = dv.load_states(tmp_path / "states")
    assert np.array_equal(run.t, [f[0] for f in sim.frames])
    assert np.array_equal(run.x, np.stack([f[1] for f in sim.frames]))
    assert np.array_equal(run.q, np.stack([f[2] for f in sim.frames])) and np.array_equal(run.s, [f[3] for f in sim.frames])
    assert list(run.phase) == [f[4] for f in sim.frames] and dv.is_dynamic(tmp_path)
    info = dv.check_states(tmp_path, obj.om)
    assert info["video_frames"] == int(np.floor((run.t[-1] - run.t[0]) * dv.FPS + 1e-9)) + 1
    assert {"squeeze", "hold", "release", "fall"} <= set(info["phases"])
    assert run.s.max() - run.s.min() > 1e-3                 # the hand closes and opens (finger slide as simulated)
