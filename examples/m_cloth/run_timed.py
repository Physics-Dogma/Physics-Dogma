#!/usr/bin/env python
"""Physics-only timing of the default cloth scene (to be run alone on an idle machine; nothing else is measured here).

    python examples/m_cloth/run_timed.py                 # default scene -> examples/m_cloth/results/handkerchief/timing.json
    python examples/m_cloth/run_timed.py --wait-idle 1800  # first wait (up to 1800 s) until the machine is idle
    python examples/m_cloth/cloth_clips.py examples/m_cloth/results/handkerchief      # then steps 2 and 3: the panels show the speed

The scene is built and planned first (settled cloth from the cache, IK of the path; not timed), then the coupled steps of the whole
run (dynamic Panda at 1 kHz + cloth, two-way coupling, no state saving, no rendering) are timed with time.perf_counter. Before and
after the run the machine state is recorded (load average, ``uptime``, ``nvidia-smi``); ``timing.json`` holds the real-time factor
(simulated time / physics wall time) and that record. The waiting loop checks the load average and nvidia-smi (GPU utilisation and compute processes other than this one: the isaac
and vbd solvers hold their own Warp context while waiting), never process names.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

from src.utils import machine_state as ms  # noqa: E402


def _cmd(args) -> str:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"not available ({e})"


def record() -> dict:
    r = ms.snapshot()
    r["gpu_processes_foreign"] = foreign_gpu_processes()     # without this process's own GPU context
    r["uptime"] = _cmd(["uptime"])
    r["nvidia_smi"] = _cmd(["nvidia-smi"])
    return r


def foreign_gpu_processes() -> int | None:
    """GPU compute processes other than this one (nvidia-smi; None without). The scene is built before the wait, so the isaac and
    vbd solvers already hold their own Warp / CUDA context here: our own PID is not a foreign load (``ms.snapshot()["gpu_processes"]``
    counts it, which kept --wait-idle from ever passing for those solvers)."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True,
                           timeout=10)
    except Exception:  # noqa: BLE001  (no GPU or no nvidia-smi)
        return None
    if r.returncode != 0:
        return None
    pids = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    return len([p for p in pids if p != str(os.getpid())])


def wait_idle(max_wait: float) -> None:
    t0 = time.time()
    while True:
        s = ms.snapshot()
        s["gpu_processes_foreign"] = foreign_gpu_processes()
        if s["loadavg"][0] < 0.5 and (s["gpu_util_pct"] in (None, 0.0)) and not s["gpu_processes_foreign"]:
            return
        if time.time() - t0 > max_wait:
            raise SystemExit(f"machine not idle after {max_wait:.0f} s: {s}")
        time.sleep(10)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wait-idle", type=float, default=0.0, help="wait up to this many seconds for an idle machine first")
    ap.add_argument("--out", default=str(HERE / "results" / "handkerchief"))
    ap.add_argument("--solver", choices=["mujoco", "vbd", "ipc-newton", "isaac"], default=None, help="default: the scene's default solver")
    ap.add_argument("--isaac-iters", type=int, default=16, help="isaac: position iterations (Isaac default 16)")
    ap.add_argument("--states", action="store_true", help="save states for rendering outside the physics timer")
    a = ap.parse_args(argv)
    import cloth as ex
    from src.cloth.scene import SceneSettings

    s = SceneSettings()                     # the default configuration of cloth.py
    if a.solver is not None:
        s.solver = a.solver
    s.h = 1.0e-3 if s.solver in ("vbd", "mujoco") else 1.0 / 60.0 if s.solver == "isaac" else 5.0e-3   # as cloth.py
    s.isaac_iters = a.isaac_iters
    if a.solver == "isaac" and a.out == str(HERE / "results" / "handkerchief"):
        a.out = str(HERE / "results" / ("handkerchief_isaac" if a.isaac_iters == 16 else f"handkerchief_isaac_N61_it{a.isaac_iters}"))
    s.books = False                         # no energy books (diagnostics only; the physics is bit-identical without)
    sc = ex.make_scene(s)                   # settled state from the cache (computed and cached first if missing), path planned
    if hasattr(sc.cloth, "diagnostics"):
        sc.cloth.diagnostics = False        # VBD: no per-step force residual / contact count (diagnostics; same physics)
    if a.wait_idle > 0:
        wait_idle(a.wait_idle)
    start = record()
    step_times = []
    frames = [] if a.states else None
    res = ex.run(sc, frames=frames, progress=1.0, step_times=step_times)
    end = record()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rtf = sc.t / res["wall_s"]
    rec = dict(rtf=rtf, sim_s=sc.t, physics_wall_s=res["wall_s"], steps=res["steps"], cloth_steps=sc.n_cloth_steps,
               wall_cloth_s=sc.wall["cloth"], wall_arm_s=sc.wall["arm"],
               engine=ex.engine_name(sc),
               threads=s.threads, settings=dict(N=s.N, h=s.h, solver=s.solver, iterations=s.iterations, tol_v=s.tol_v, tol_f=s.tol_f,
                                                integrator=s.integrator if s.solver == "ipc-newton" else ("discrete" if s.solver == "mujoco" else "euler"),
                                                cone=s.mj_cone if s.solver == "mujoco" else None,
                                                impratio=s.mj_impratio if s.solver == "mujoco" else None,
                                                isaac_iters=s.isaac_iters if s.solver == "isaac" else None),
               machine_state=dict(start=start, end=end, source="run_timed.py (before and after the timed physics)"),
               source=f"examples/m_cloth/run_timed.py, {time.strftime('%Y-%m-%d %H:%M:%S')}, pid {os.getpid()}")
    import numpy as np
    phase = np.asarray(sc.log["phase"])
    elapsed = np.asarray(step_times)
    rec["phase_rtf"] = {name: float(s.h / elapsed[phase == name].mean()) for name in dict.fromkeys(phase)}
    rec["min_phase_rtf"] = min(rec["phase_rtf"].values())
    rec["late_pct"] = float(100 * np.mean(elapsed > s.arm_dt)) if s.h == s.arm_dt else None
    (out / "timing.json").write_text(json.dumps(rec, indent=1))
    print(f"[timing] {sc.t:.2f} s simulated in {res['wall_s']:.1f} s physics wall time: {rtf:.3f}x real time "
          f"(machine {'loaded' if ms.is_loaded(rec['machine_state']) else 'idle'} at the start) -> {out / 'timing.json'}")
    if frames is not None:
        ex.save_states(out, sc, frames)
        np.savez_compressed(out / "log.npz", **{k: np.asarray(v) for k, v in sc.log.items()},
                            step_wall_s=elapsed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
