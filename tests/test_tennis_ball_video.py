"""Tennis ball video pipeline (examples/a_tennis_ball/linear_scene.py): states saved and read back, clips cut in the right order."""

import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "a_tennis_ball"))

import linear_scene as ls  # noqa: E402


def _run():
    t = np.linspace(0.0, 1.0, 11)
    frames = [(float(ti), np.full((5, 3), ti, np.float32)) for ti in t]
    impacts = [{"t_touch": 0.42, "t_leave": 0.52}]
    ph = lambda ts: "impact 1" if 0.42 <= ts <= 0.52 else ("fall" if ts < 0.42 else "flight")
    plan = ls.plan_closeup(0.42, 0.52, dt=1e-3, t_hold=0.35)
    return SimpleNamespace(frames=frames, impacts=impacts, dt=1e-3, t_hold=0.35, t_end_video=1.15, phase_at=ph, plan=plan)


def test_states_roundtrip(tmp_path):
    run = _run()
    d = ls.save_states(run, tmp_path, run.plan)
    r = ls.load_states(d)
    assert len(r.frames) == 11 and r.frames[3][1].dtype == np.float32
    assert np.allclose(r.frames[7][1], 0.7, atol=1e-6) and r.impacts == run.impacts
    assert r.phase_at(0.5) == "impact 1" and r.phase_at(0.1) == "fall"
    assert r.plan["k0"] == run.plan["k0"] and np.allclose(r.plan["t_in"], run.plan["t_in"])


def test_plan_has_no_jump_in_time_or_view():
    """The close-up starts and ends on frames of the main clip's grid, the playback rate ramps smoothly from real time to the slow motion
    and back (no jump in time), the camera blend and the section dissolve are continuous."""
    p = _run().plan
    fps, hold, dt = p["fps"], p["t_hold"], p["dt"]
    assert abs(p["t_in"][0] - (p["k0"] / fps - hold)) < 1e-12 and abs(p["t_out"][-1] - (p["k1"] / fps - hold)) < 1e-12
    assert p["t_in"][-1] == pytest.approx(p["t_dense"][0]) and p["t_dense"][-1] == pytest.approx(p["t_out"][0])
    seq = ls.closeup_sequence(p)
    t = np.array([q[0] for q in seq])
    tm = np.array([q[1] for q in seq])
    d = np.diff(t)
    assert np.all(d > 0) and d[0] == pytest.approx(1 / fps, rel=0.1) and d[-1] == pytest.approx(1 / fps, rel=0.2)   # real time at both ends
    assert d[p["n"] + 5] == pytest.approx(dt, rel=1e-6)                                                          # slow motion: one control step per video frame
    assert np.max(np.abs(np.diff(np.log(d)))) < 0.35                                                           # the rate never jumps by more than 30 % per frame
    assert tm[0] == 0.0 and tm[-1] == 0.0 and tm.max() == 1.0 and np.max(np.abs(np.diff(tm))) < 0.12            # camera: main view, close-up, main view
    assert len(seq) == 2 * p["n"] - 2 + len(p["t_dense"])


def test_realtime_plan_plays_one_second_per_second_and_samples_the_contact():
    """Rate 1 everywhere, the camera starts and ends on the main view, the mesh lines are on at the contact frame, which falls inside the contact."""
    p = ls.plan_realtime(0.6058, 0.6095, t_hold=0.35)
    seq = ls.realtime_sequence(p)
    t, tm, al = (np.array([q[i] for q in seq]) for i in range(3))
    assert np.allclose(np.diff(t), 1 / 30.0) and abs(p["hold"] - 0.35) < 1 / 60.0 + 1e-9
    assert 0.6058 <= t[p["k_c"]] <= 0.6095 and tm[0] == 0.0 and tm[-1] == 0.0 and tm.max() == 1.0 and al[p["k_c"]] == 1.0
    assert np.max(np.abs(np.diff(tm))) < 0.2 and len(seq) == p["i1"] + 1


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_assemble_is_the_main_clip_and_the_slowmo_clip_alone(tmp_path):
    run, d = _run(), tmp_path
    (d / "clips").mkdir()
    for name, n in (("main", 50), ("closeup_impact1_slowmo", 40)):
        for suffix in ("_clean", "_detailed"):
            w = ls.RGBVideoWriter(d / "clips" / f"{name}{suffix}.mp4", fps=30.0)
            for k in range(n):
                w.write(np.full((64, 64, 3), 4 * k, np.uint8))
            w.close()
    ls.assemble(run, d, log=lambda *a: None)
    for kind in ("clean", "detailed", "slowmo_clean", "slowmo_detailed"):
        assert (d / f"video_{kind}.mp4").exists()
    assert (d / "video_clean.mp4").read_bytes() == (d / "clips" / "main_clean.mp4").read_bytes()
