"""Machine state of a run, for the "simulation speed" row of the status panels (CLAUDE.md: say when the machine was loaded).

The simulation step (step 1 of the video pipeline) takes a ``snapshot()`` before and after the physics and writes both with
``save(run_dir, start, end)`` to ``<run dir>/machine_state.json``. The render scripts (steps 2 and 3) read that record with
``load(run_dir, path)`` and print ``panel_text(record)``. Nothing is assumed: without a record the panel says so, and the words
"idle" or "loaded" only come from the recorded numbers.

A record may also hold ``monitor``: the result of an external monitor that sampled the other processes during the run
(``alone``: no other process above ``cpu_threshold_pct`` of a core and no other GPU process in any of ``n_samples`` samples).

File format (all values as measured; ``None`` when not available):
    {"start": snapshot, "end": snapshot, "source": str, "monitor": {...} (optional)}
    snapshot = {"time": "YYYY-mm-dd HH:MM:SS", "loadavg": [1 min, 5 min, 15 min], "cpus": int, "gpu_util_pct": float, "gpu_processes": int}
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

FILE = "machine_state.json"
CPU_FRACTION = 0.25    # loaded when the 1 min load average at the start is above this fraction of the CPU threads
GPU_PCT = 20.0         # or when the GPU is more than this busy at the start


def snapshot() -> dict:
    """Load of the machine now: load averages, CPU threads, GPU utilisation and number of GPU compute processes (nvidia-smi; None without)."""
    out = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "loadavg": [float(x) for x in os.getloadavg()], "cpus": int(os.cpu_count() or 1),
           "gpu_util_pct": None, "gpu_processes": None}
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        out["gpu_util_pct"] = float(r.stdout.split()[0])
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        out["gpu_processes"] = len([ln for ln in r.stdout.splitlines() if ln.strip()])
    except Exception:  # noqa: BLE001  (no GPU or no nvidia-smi)
        pass
    return out


def save(run_dir, start: dict, end: dict, source: str = "measured by the simulation step (before and after the physics)") -> Path:
    """Write the record of a run to ``<run_dir>/machine_state.json``."""
    p = Path(run_dir) / FILE
    p.write_text(json.dumps({"start": start, "end": end, "source": source}, indent=1))
    return p


def load(run_dir=None, path=None) -> dict | None:
    """The record of a run: ``path`` if given (``--machine-state``), else ``<run_dir>/machine_state.json``; None when there is none."""
    p = Path(path) if path else (Path(run_dir) / FILE if run_dir is not None else None)
    if p is None or not p.exists():
        if path:
            raise FileNotFoundError(f"machine state record not found: {p}")
        return None
    return json.loads(p.read_text())


def is_loaded(rec: dict | None) -> bool | None:
    """True / False from the record (load and GPU at the start, and the monitor if there was one); None without a record."""
    if not rec or not rec.get("start"):
        return None
    s = rec["start"]
    mon = rec.get("monitor") or {}
    if mon and not mon.get("alone", True):
        return True
    gpu = s.get("gpu_util_pct")
    return bool(s["loadavg"][0] > CPU_FRACTION * s["cpus"] or (gpu is not None and gpu > GPU_PCT))


def panel_text(rec: dict | None) -> str:
    """Lines for the status panel: idle or loaded with the recorded numbers, or "machine load not recorded"."""
    loaded = is_loaded(rec)
    if loaded is None:
        return "machine load not recorded"
    s = rec["start"]
    gpu = s.get("gpu_util_pct")
    text = f"machine {'loaded' if loaded else 'idle'} at the start:\nload {s['loadavg'][0]:.2f} on {s['cpus']} CPUs" + ("" if gpu is None else f", GPU {gpu:.0f} %")
    mon = rec.get("monitor") or {}
    if mon:
        text += "\nno other job during the run" if mon.get("alone") else "\nother jobs during the run"
    return text


# ---------------------------------------------------------------------------------------------- speed of a separate timing run
SPEED_FILE = "panel_speed.json"


def load_speed(run_dir) -> dict | None:
    """The panel's simulation speed taken from a separate physics-only timing run of the same scene (2026-11-16 r), or None.

    ``<run dir>/panel_speed.json`` (written by hand or by a script, never by the simulation step):
        {"rtf": float (physics-only real-time factor of the timing run), "wall_s": float (its physics wall time),
         "source": str (where it was measured, e.g. "idle timing run results/timing_1116m/runs/tennis_dyn_1"),
         "machine_state": record of that timing run in the format above (start, end, source, monitor)}
    The video run itself (states saved, machine maybe shared) then only supplies the pictures; the panel shows the timing
    run's number and that run's machine state. Without the file the panels keep the video run's own measurement."""
    p = Path(run_dir) / SPEED_FILE
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    for k in ("rtf", "source", "machine_state"):
        if k not in d:
            raise ValueError(f"{p}: missing '{k}'")
    return d
