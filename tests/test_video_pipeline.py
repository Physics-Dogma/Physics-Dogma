"""Video pipeline helpers (src/utils/video_pipeline.py): state round trip, clip writing, assembly durations."""

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils import video_pipeline as vp  # noqa: E402


def test_states_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(23, 50, 3)).astype(np.float64)
    q = rng.normal(size=(23, 7))
    ph = np.arange(23) // 10
    idx = vp.save_states(tmp_path / "s", {"x": x, "q": q, "contact": ph > 0}, times=np.arange(23) * 0.1, slow=np.full(23, 3.0), phases=["a", "b", "c"],
                         phase_ids=ph, units={"x": "m"}, static={"tri": np.arange(9).reshape(3, 3)}, meta={"case": "t"}, chunk_bytes=50 * 3 * 4 * 8)
    assert len(idx["chunks"]) > 1 and idx["n_frames"] == 23 and idx["units"]["x"] == "m"
    r = vp.StateReader(tmp_path / "s")
    assert r.n == 23 and np.allclose(r.index["times"][5], 0.5) and r.index["phases"][r.index["phase_ids"][15]] == "b"
    for i in (0, 7, 8, 15, 22, 3):
        f = r.frame(i)
        assert f["x"].dtype == np.float32 and np.array_equal(f["x"], x[i].astype(np.float32)) and np.allclose(f["q"], q[i], atol=1e-6)
        assert bool(f["contact"]) == bool(ph[i] > 0)
    assert np.array_equal(r.static["tri"], np.arange(9).reshape(3, 3)) and r.array("x").shape == (23, 50, 3)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_assembler_cuts_the_right_durations(tmp_path):
    def clip(name, w, h, n, shade):
        with vp.ClipWriter(tmp_path / name, fps=30) as cw:
            for i in range(n):
                cw.write(np.full((h, w, 3), shade + i % 5, np.uint8))
    clip("a.mp4", 320, 240, 60, 40)        # 2 s
    clip("b.mp4", 160, 90, 30, 160)        # 1 s, other size and aspect ratio
    info = vp.probe(tmp_path / "a.mp4")
    assert (info["width"], info["height"]) == (320, 240) and abs(info["duration"] - 2.0) < 0.1
    edit = [vp.Cut(str(tmp_path / "a.mp4"), 0.5, 1.5, caption="first piece"),         # 1 s at speed 1
            vp.Cut(str(tmp_path / "b.mp4"), 0.0, 1.0, speed=0.5, hold=0.5),           # 2 s + 0.5 s hold
            vp.Cut(str(tmp_path / "a.mp4"), 1.0, None)]                               # 1 s to the end
    r = vp.assemble(edit, tmp_path / "v.mp4", size=(320, 180), fps=30)
    assert [p["frames"] for p in r["pieces"]] == [30, 75, 30] and abs(r["seconds"] - 4.5) < 1e-9
    o = vp.probe(tmp_path / "v.mp4")
    assert (o["width"], o["height"]) == (320, 180) and abs(o["duration"] - 4.5) < 0.15


def test_closeup_timeline_has_no_hard_cut():
    """Smooth close-up: starts and ends on main clip frames, eased camera, ramped playback rate, colours only inside the window."""
    from src.utils.closeup_timeline import build_timeline

    fps = 30.0
    main_t = np.concatenate([np.arange(0.0, 10.0, 1 / fps), 10.0 + np.arange(0, 400) * (1 / 17) / fps])   # main clip: real time, then 17 times slower
    win_t = 10.0 + np.arange(60) * 0.0015                        # close-up window of 60 states
    tl = build_timeline(fps, 10.0, win_t, main_t, rate_in=1.0, rate_out=1 / 17, hold=1)
    t, cam, sty, rate = tl["t"], tl["cam"], tl["style"], tl["rate"]
    n = tl["n_in"]
    assert np.isclose(n / fps, 1.0) and tl["n_out"] == n and len(t) == n + 60 + n
    assert np.min(np.abs(main_t - t[0])) < 1e-9 and np.min(np.abs(main_t - t[-1])) < 1e-9     # clip starts and ends on main clip frames
    assert np.all(np.diff(t) > 0) and np.isclose(t[n], 10.0)                                   # time never jumps back, the camera arrives at the window
    assert cam[0] == 0.0 and cam[-1] < 0.01 and np.all(cam[n:n + 60] == 1.0)
    assert np.max(np.abs(np.diff(cam))) < 0.12                                                  # eased: no big step of the camera
    assert np.all(sty[:n] == 0) and np.all(sty[n + 60:] == 0) and sty[n + 30] == 1.0 and 0 < sty[n] < 0.2     # colours fade in on arrival, out before leaving
    step = np.diff(t) * fps                                                                     # simulated s per video s of every frame step
    assert abs(step[0] - 1.0) < 0.1 and abs(step[-1] - 1 / 17) < 0.01 * 1.5                           # the rate matches the main clip at both ends
    assert np.max(np.abs(np.diff(np.log(step[:n - 1])))) < 0.25 and np.max(np.abs(np.diff(np.log(step[-n + 1:])))) < 0.25   # smooth ramp of the rate
    assert np.isclose(tl["rate_win"], 0.0015 * fps, rtol=0.05)


def test_real_time_closeup_timeline_plays_one_second_per_second():
    """Real time close-up (the dent push): every frame step is exactly 1/fps of simulated time, only the camera moves smoothly."""
    from src.utils.closeup_timeline import build_timeline

    fps = 30.0
    main_t = np.append(np.arange(0.0, 10.0, 1 / fps), 10.0)
    win_t = np.arange(4.0, 5.4, 1 / fps)
    tl = build_timeline(fps, 4.0, win_t, main_t, 1.0, 1.0, hold=1)
    step = np.diff(tl["t"]) * fps
    assert np.allclose(step, 1.0, atol=1e-6) and np.isclose(tl["rate_win"], 1.0)
    assert np.isclose(tl["t"][0], 3.0) and np.isclose(tl["t"][tl["n_in"]], 4.0)                 # the camera arrives at the first contact after 1 s
    assert tl["cam"][0] == 0.0 and np.all(tl["cam"][tl["n_in"]:tl["n_in"] + len(win_t)] == 1.0) and tl["cam"][-1] < 0.01


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_can_edit_plan_makes_two_videos_of_equal_length(tmp_path):
    """The can edit plan cuts clean and detailed clips the same way: main to the move-in, the close-up clip, main after it (no frame lost or repeated)."""
    import json

    sys.path.insert(0, str(ROOT / "examples" / "d_can_crush"))
    import can_clips

    clips = tmp_path / "clips"
    clips.mkdir()
    fps = can_clips.FPS
    n_main, n_close, i0, i1 = 90, 40, 30, 70                    # the close-up clip replaces main frames i0 .. i1 (inclusive)
    for kind, shade in (("clean", 60), ("detailed", 180)):
        with vp.ClipWriter(clips / f"main_{kind}.mp4", fps=fps) as w:
            for i in range(n_main):
                w.write(np.full((90, 160, 3), shade + i % 7, np.uint8))
        with vp.ClipWriter(clips / f"contact_{kind}.mp4", fps=fps) as w:
            for i in range(n_close):
                w.write(np.full((90, 160, 3), shade + 20, np.uint8))
        with vp.ClipWriter(clips / f"contact_slowmo_{kind}.mp4", fps=fps) as w:
            for i in range(25):
                w.write(np.full((90, 160, 3), shade + 40, np.uint8))
    (clips / "render.json").write_text(json.dumps({"timeline": {"main_start_index": i0, "main_end_index": i1}}))
    res = can_clips.assemble_scenario(tmp_path)
    for kind in ("clean", "detailed"):      # the main video is the main clip alone, no close-up piece
        assert res[kind]["frames"] == n_main and [p["frames"] for p in res[kind]["pieces"]] == [n_main]
        assert (tmp_path / f"video_{kind}.mp4").exists()
        assert res[f"slowmo_{kind}"]["frames"] == 25 and (tmp_path / f"video_slowmo_{kind}.mp4").exists()


def test_held_hand_pose_is_smoothed_and_window_grid_has_no_repeats():
    """The arm pose that the controller updates only every few frames moves in steps; it is interpolated between the update frames.
    A close-up window that plays slower than the state spacing is sampled on a dense time grid (interpolated states), so no frame repeats."""
    sys.path.insert(0, str(ROOT / "examples" / "d_can_crush"))
    import can_clips
    from src.utils.closeup_timeline import build_timeline

    t = np.arange(40) * 0.003
    q = np.repeat(np.arange(14)[:, None] * 1e-3, 3, axis=0)[:40] * np.ones((1, 7))       # held for 3 frames, then a step
    frames = [dict(contact=True, phase="Push", q=q[i].copy(), opening=0.0, robot_t=float(t[i])) for i in range(40)]
    assert np.count_nonzero(np.diff(q[:, 0])) < 20
    can_clips.smooth_held_pose(frames)
    dq = np.diff(np.array([f["q"][0] for f in frames]))
    assert np.all(dq[5:-5] > 0) and dq[5:-5].max() / dq[5:-5].min() < 1.2                  # no more plateaus and steps
    fps = 30.0
    main_t = np.append(np.arange(0.0, 10.0, 1 / fps), 10.0)
    win_t = np.arange(4.0, 5.0, (1 / 6) / fps)                                           # 6 times slower than real time: 5.5 ms per frame
    tl = build_timeline(fps, 4.0, win_t, main_t, 1.0, 1.0, hold=1)
    w = tl["t"][tl["n_in"]:tl["n_in"] + len(win_t)]
    assert np.allclose(np.diff(w), (1 / 6) / fps) and len(np.unique(np.round(w, 9))) == len(w)   # every frame has its own time
