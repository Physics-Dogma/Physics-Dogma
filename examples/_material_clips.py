"""Video pipeline of the MPM / LBM examples (CLAUDE.md "Video pipeline"): states -> clips -> two assembled videos.

Step 1, states: ``StateRecorder`` (used by the run of ``fluid.py``, ``mpm.py``, ``bluevua.py`` with ``--video`` or ``--states``) writes
``sim.state()`` of every video frame plus a few scalars for the status panel to ``results/<case>/states/`` (``StateWriter``), and the
run's real-time factors and the machine load to the index (``meta``).
Step 2, clips (``render_clips``, no physics): the saved states are drawn with the example's fixed (or smoothly moving) camera into
``clips/main_clean.mp4`` (the simulator view only: no text of any kind) and ``clips/main_detailed.mp4`` (the same frames plus the one
status panel on the left, ``src/rendering/status_panel.py``). Both are written in one pass from the same rendered frames.
Step 3, assembly (``assemble_videos``): ``video_clean.mp4`` and ``video_detailed.mp4`` are cut from the two clips (one cut each, so there
is no cut between views at all). These examples have no deformable solid, so there is no heatmap and no close-up; the camera is fixed
(a move would use ``src/rendering/camera_move.py``).

Every video plays in real time (1 s of video = 1 s simulated), so the panel shows no playback rate; it shows the simulation speed: the
measured real-time factor of the run (physics alone, rendering not included), and whether the machine was loaded.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import video_pipeline as vp  # noqa: E402
from src.utils.machine_state import load_speed  # noqa: E402

SIZE = (1920, 1080)
CHUNK_BYTES = 48_000_000


def machine_state() -> dict:
    """Load of the machine now: 1 min load average, CPU count, GPU utilisation (nvidia-smi, nan without) and the number of compute processes on it."""
    out = {"loadavg1": float(os.getloadavg()[0]), "cpus": int(os.cpu_count() or 1), "gpu_util_pct": float("nan"), "gpu_processes": 0}
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        out["gpu_util_pct"] = float(r.stdout.split()[0])
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        out["gpu_processes"] = len([ln for ln in r.stdout.splitlines() if ln.strip()])
    except Exception:  # noqa: BLE001  (no GPU, no nvidia-smi)
        pass
    return out


def is_loaded(m: dict) -> bool:
    """A machine counts as loaded when the CPU load is above a quarter of the cores or the GPU is above 20 % busy before our own run."""
    return bool(m["loadavg1"] > 0.25 * m["cpus"] or (np.isfinite(m["gpu_util_pct"]) and m["gpu_util_pct"] > 20.0))


class StateRecorder:
    """Step 1: collect ``sim.state()`` and ``scalars(sim)`` (dict of floats; the key ``phase`` is the phase name) of the video frames."""

    def __init__(self, run_dir, scalars_fn, *, every: int, fps: float) -> None:
        self.dir = Path(run_dir) / "states"
        self.scalars_fn, self.every, self.fps = scalars_fn, int(every), float(fps)
        self.writer = None
        self.times, self.phase_ids, self.phases = [], [], []
        self.wall = 0.0
        self.machine_start = machine_state()

    def add(self, sim) -> None:
        t0 = time.perf_counter()
        sc = dict(self.scalars_fn(sim))
        ph = str(sc.pop("phase"))
        if ph not in self.phases:
            self.phases.append(ph)
        frame = dict(sim.state())
        frame.update({f"s_{k}": np.float64(v) for k, v in sc.items()})
        if self.writer is None:
            per = sum(np.asarray(v).nbytes for v in frame.values())
            self.writer = vp.StateWriter(self.dir, chunk_frames=max(1, int(CHUNK_BYTES // max(per, 1))))
        self.writer.add(frame)
        self.times.append(float(sc["t"]))
        self.phase_ids.append(self.phases.index(ph))
        self.wall += time.perf_counter() - t0

    def close(self, meta: dict) -> dict:
        meta = dict(meta, fps=self.fps, every=self.every, machine_start=self.machine_start, machine_end=machine_state(),
                    wall_state_saving_s=self.wall)
        idx = self.writer.close(times=self.times, slow=np.ones(len(self.times)), phases=self.phases, phase_ids=self.phase_ids, meta=meta)
        print(f"  states -> {self.dir} ({idx['n_frames']} frames, {idx['mb']} MB)")
        return idx


# ------------------------------------------------------------------------------------------------------------ panel rows
def scalars_of(ctx) -> dict:
    """The panel numbers saved with the current frame (``s_<name>`` arrays of the state, as floats, without the prefix)."""
    return {k[2:]: float(v) for k, v in ctx["state"].items() if k.startswith("s_")}


def phase_of(ctx, i: int) -> str:
    idx = ctx["reader"].index
    return idx["phases"][idx["phase_ids"][i]]


def speed_rows(meta: dict) -> list:
    """Panel row of the simulation speed: the measured physics-only real-time factor of the run (no rendering), and the machine load."""
    from src.rendering.status_panel import Cell, Row

    m0, m1 = meta["machine_start"], meta["machine_end"]
    gpu = "/".join(f"{x['gpu_util_pct']:.0f}" for x in (m0, m1) if np.isfinite(x["gpu_util_pct"]))
    load = (f"{'machine loaded' if is_loaded(m0) else 'machine idle'} (load {m0['loadavg1']:.1f} on {m0['cpus']} CPUs"
            + (f", GPU {gpu} % busy" + (", shared" if m0.get("gpu_processes") else "") + ")" if gpu else ")"))   # shared: another GPU process at the start
    return [Row("Simulation speed", [Cell(f"{meta['physics_rtf']:.2f}× real time")], rule=True,
                note=f"physics alone, {meta.get('speed_source', 'this run')}\n{load}")]


# ------------------------------------------------------------------------------------------------------------ clips
def render_clips(run_dir, sim, rows_fn, cam_fn, make_renderer, *, size=SIZE, log_every: int = 200) -> dict:
    """Step 2: draw every saved state (``sim.build_frame(state=...)``, no physics) into ``clips/main_clean.mp4`` and ``clips/main_detailed.mp4``.

    ``rows_fn(i, ctx) -> list[Row]``: panel rows of frame ``i`` (``ctx``: reader, meta, rtf_render, sim, state of frame ``i``; ``scalars(ctx)`` below reads its panel numbers); ``cam_fn(i, t) -> FreeCamera``.
    The drawing speed is first measured on a few frames (it enters the panel's "with render" speed), then every frame is drawn once and
    written to both clips."""
    from src.rendering.status_panel import StatusPanel

    run_dir = Path(run_dir)
    reader = vp.StateReader(run_dir / "states")
    meta = reader.index["meta"]
    sp = load_speed(run_dir)                # the speed of a separate physics-only timing run of the same scene (panel_speed.json)
    if sp is not None:
        st, en = sp["machine_state"]["start"], sp["machine_state"].get("end") or sp["machine_state"]["start"]
        conv = lambda s: {"loadavg1": float(s["loadavg"][0]), "cpus": int(s["cpus"]),                       # noqa: E731
                          "gpu_util_pct": float("nan") if s.get("gpu_util_pct") is None else float(s["gpu_util_pct"]),
                          "gpu_processes": int(s.get("gpu_processes") or 0)}
        meta = dict(meta, physics_rtf=float(sp["rtf"]), wall_physics_s=float(sp["wall_s"]), speed_source=sp["source"],
                    machine_start=conv(st), machine_end=conv(en))
    times = reader.index["times"]
    rend = make_renderer()
    fps = float(meta["fps"])

    def draw(i):
        ctx["state"] = reader.frame(i)
        rend.set_frame(sim.build_frame(state=ctx["state"]))
        return rend.render(size[0], size[1], cam_fn(i, times[i]))

    ctx = {"reader": reader, "meta": meta, "rtf_render": None, "sim": sim, "state": None}
    sample = np.unique(np.linspace(0, reader.n - 1, 14).astype(int))[1:]   # the first frame warms the renderer up
    draw(0)
    t0 = time.perf_counter()
    for i in sample:
        draw(int(i))
    t_frame = (time.perf_counter() - t0) / len(sample)
    wall_phys = float(meta["wall_physics_s"])
    sim_t = float(meta["sim_time_s"])
    rtf_render = sim_t / (wall_phys + reader.n * t_frame)
    print(f"  drawing {1e3 * t_frame:.0f} ms per frame (sample of {len(sample)}); physics {meta['physics_rtf']:.2f}x, with drawing {rtf_render:.2f}x")
    ctx["rtf_render"] = rtf_render
    panel = StatusPanel("Robotics simulator")
    (run_dir / "clips").mkdir(exist_ok=True)
    t0 = time.perf_counter()
    with vp.ClipWriter(run_dir / "clips/main_clean.mp4", fps=fps) as wc, vp.ClipWriter(run_dir / "clips/main_detailed.mp4", fps=fps) as wd:
        for i in range(reader.n):
            img = draw(i)
            wc.write(img)
            wd.write(panel.draw(img, rows_fn(i, ctx)))
            if i % log_every == 0:
                print(f"  clip frame {i}/{reader.n}  {time.perf_counter() - t0:.0f} s", flush=True)
    info = {"frames": reader.n, "fps": fps, "render_s": time.perf_counter() - t0, "draw_ms_per_frame": 1e3 * t_frame, "rtf_with_render": rtf_render}
    (run_dir / "clips/render_info.json").write_text(json.dumps(info, indent=1))
    return info


# ------------------------------------------------------------------------------------------------------------ assembly
def assemble_videos(run_dir, size=SIZE) -> dict:
    """Step 3: ``video_clean.mp4`` and ``video_detailed.mp4`` from the two clips (one cut each, at the frame rate of the states)."""
    run_dir = Path(run_dir)
    fps = float(vp.StateReader(run_dir / "states").index["meta"]["fps"])
    out = {}
    for kind in ("clean", "detailed"):
        r = vp.assemble([vp.Cut(str(run_dir / f"clips/main_{kind}.mp4"))], run_dir / f"video_{kind}.mp4", size=size, fps=fps)
        out[kind] = r
        print(f"  video_{kind}.mp4: {r['frames']} frames, {r['seconds']:.2f} s")
    return out


def cli(description: str, root: Path, load_sim, rows_fn, cam_fn_of, make_renderer) -> None:
    """Command line of an example's clips script: ``--case <name>`` (several allowed; default every case with states), ``--render-only`` (clips,
    then assembly) or ``--assemble-only``. ``load_sim(meta)`` builds the sim (only for its static data); ``cam_fn_of(sim)`` gives the camera path."""
    import argparse

    p = argparse.ArgumentParser(description=description)
    p.add_argument("--case", nargs="*", default=None, help="result folder name(s) under results/ (default: all with saved states)")
    p.add_argument("--assemble-only", action="store_true", help="only step 3 (cut the two videos from the clips)")
    a = p.parse_args()
    cases = a.case or sorted(d.name for d in (root / "results").iterdir() if (d / "states/index.json").exists())
    for c in cases:
        run_dir = root / "results" / c
        print(f"[{c}]")
        if not a.assemble_only:
            reader = vp.StateReader(run_dir / "states")
            sim = load_sim(reader.index["meta"])
            render_clips(run_dir, sim, rows_fn, cam_fn_of(sim), make_renderer)
        assemble_videos(run_dir)


def run_after_states(run_dir, load_sim, rows_fn, cam_fn_of, make_renderer) -> None:
    """``--video`` of the run scripts: step 2 and 3 right after step 1."""
    run_dir = Path(run_dir)
    sim = load_sim(vp.StateReader(run_dir / "states").index["meta"])
    render_clips(run_dir, sim, rows_fn, cam_fn_of(sim), make_renderer)
    assemble_videos(run_dir)


if __name__ == "__main__":
    m = machine_state()
    assert m["cpus"] >= 1 and "gpu_processes" in m
    print(is_loaded(m), m)
