"""Video pipeline of the MPM / LBM examples (examples/_material_clips.py): the states replay the live frame exactly, the writer round
trips, and the two assembled videos come from the same clips (one cut each, so no cut between views)."""

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from src import native
from src.native import backends
from src.utils import video_pipeline as vp

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))
import _material_clips as mc  # noqa: E402


def _same_frame(a, b):
    assert np.allclose(a.q_arm, b.q_arm, atol=1e-6) and a.finger_opening == pytest.approx(b.finger_opening, abs=1e-6)
    assert len(a.fluids) == len(b.fluids) and [f.name for f in a.fluids] == [f.name for f in b.fluids]
    for fa, fb in zip(a.fluids, b.fluids):
        Va, Vb = fa.surface()[0], fb.surface()[0]
        assert Va.shape == Vb.shape and np.allclose(Va, Vb, atol=1e-5)
    assert len(a.particles) == len(b.particles)
    for pa, pb in zip(a.particles, b.particles):
        assert len(pa) == len(pb) and np.allclose(np.asarray(pa.positions), np.asarray(pb.positions), atol=1e-5)
    assert len(a.arrows) == len(b.arrows)
    for (oa, va, *_), (ob, vb, *_) in zip(a.arrows, b.arrows):
        assert np.allclose(oa, ob, atol=1e-5) and np.allclose(va, vb, atol=1e-5)


@pytest.mark.skipif(not native.AVAILABLE, reason="native module not built")
def test_granular_state_replays_the_live_frame():
    from src.grasp.granular_scene import GranularSettings, GranularSim

    sim = GranularSim(GranularSettings(backend="cpu", threads=4, idle_s=0.05))
    for _ in range(15):
        sim.step()
    _same_frame(sim.build_frame(), sim.build_frame(state=sim.state()))


@pytest.mark.skipif(not native.AVAILABLE, reason="native module not built")
@pytest.mark.parametrize("scene,frame", [("pour", "world"), ("stir", "world"), ("pour", "cup")])
def test_liquid_state_replays_the_live_frame(scene, frame):
    from src.grasp.liquid_scene import LiquidCarrySim, LiquidSettings

    sim = LiquidCarrySim(LiquidSettings(frame=frame, scene=scene, dx=4e-3, threads=4, backend="cpu"))
    for _ in range(25):
        sim.step()
    st = sim.state()
    assert st["fill"].dtype == np.float32 and st["drop_pos"].shape[1] == 3
    _same_frame(sim.build_frame(), sim.build_frame(state=st))


def test_purifier_state_replays_the_live_frame():
    from src.grasp.purifier_scene import PurifierSettings, PurifierSim

    be = "warp" if backends.backend_available("warp", "lbm") else "cpu"
    if not backends.backend_available(be, "lbm"):
        pytest.skip("no LBM backend")
    s = PurifierSim(PurifierSettings(dx=0.008, dx_tank=0.008, backend=be, threads=2))
    while s.t < s.t_src + 1.0:
        s.step()
    st = s.state()
    assert st["carafe_fill"].shape[2] == s.nz_full and int(st["nz"]) == s.carafe.shape[2]
    live = s.build_frame()
    stop_k = s.stop_k
    _same_frame(live, s.build_frame(state=st))
    assert s.stop_k == stop_k      # the pump has not stopped yet: nan in the state keeps it off


def test_state_writer_round_trip_in_chunks(tmp_path):
    rng = np.random.default_rng(1)
    w = vp.StateWriter(tmp_path / "s", chunk_frames=4)
    frames = [{"x": rng.normal(size=(5, 3)), "n": np.int32(i), "s_t": np.float64(0.1 * i)} for i in range(10)]
    for f in frames:
        w.add(f)
    idx = w.close(times=[0.1 * i for i in range(10)], phases=["a"], phase_ids=[0] * 10, meta={"fps": 30.0})
    assert idx["n_frames"] == 10 and [c["end"] for c in idx["chunks"]] == [4, 8, 10]
    r = vp.StateReader(tmp_path / "s")
    for i in (0, 3, 4, 9, 5):
        f = r.frame(i)
        assert np.allclose(f["x"], frames[i]["x"], atol=1e-6) and int(f["n"]) == i and f["s_t"] == pytest.approx(0.1 * i)
    assert r.index["meta"]["fps"] == 30.0


def test_speed_rows_state_the_measured_speed_and_the_load():
    quiet = {"loadavg1": 0.5, "cpus": 16, "gpu_util_pct": 3.0, "gpu_processes": 0}
    busy = {"loadavg1": 21.0, "cpus": 16, "gpu_util_pct": 48.0, "gpu_processes": 3}
    assert not mc.is_loaded(quiet) and mc.is_loaded(busy)
    meta = {"physics_rtf": 0.80, "machine_start": busy, "machine_end": quiet, "backend_label": "Warp"}
    rows = mc.speed_rows(meta)                  # every video plays at 1x: no playback row, no speed with rendering (rules of 2026-11-14)
    assert [r.label for r in rows] == ["Simulation speed"]
    assert rows[0].cells[0].text == "0.80× real time"
    note = rows[0].note
    assert "physics alone, this run" in note and "machine loaded" in note and "load 21.0 on 16 CPUs" in note and "shared" in note
    assert "rendering" not in note and "—" not in note and "–" not in note
    # the speed of a separate idle timing run (panel_speed.json, round r): named as such; "shared" only with another GPU process
    note = mc.speed_rows(dict(meta, machine_start=quiet, speed_source="separate idle timing run"))[0].note
    assert "physics alone, separate idle timing run" in note and "machine idle" in note and "shared" not in note


@pytest.mark.skipif(shutil.which("ffmpeg") is None and not (Path(sys.executable).parent / "ffmpeg").exists(), reason="needs ffmpeg")
def test_both_videos_are_one_cut_of_their_clip(tmp_path):
    n, fps = 12, 30.0
    w = vp.StateWriter(tmp_path / "states", chunk_frames=5)
    for i in range(n):
        w.add({"s_t": np.float64(i / fps)})
    w.close(times=[i / fps for i in range(n)], meta={"fps": fps})
    (tmp_path / "clips").mkdir()
    for kind, shade in (("clean", 90), ("detailed", 120)):
        with vp.ClipWriter(tmp_path / f"clips/main_{kind}.mp4", fps=fps) as cw:
            for i in range(n):
                cw.write(np.full((36, 64, 3), shade + i, np.uint8))
    out = mc.assemble_videos(tmp_path, size=(64, 36))
    for kind in ("clean", "detailed"):
        assert [p["frames"] for p in out[kind]["pieces"]] == [n]         # one cut: no change of view anywhere
        assert abs(vp.probe(tmp_path / f"video_{kind}.mp4")["duration"] - n / fps) < 0.1
