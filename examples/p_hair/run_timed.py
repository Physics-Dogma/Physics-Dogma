#!/usr/bin/env python
"""Physics-only timing run of the default hair scenes (straight and curly), to be run alone on an idle machine.

    python examples/p_hair/run_timed.py --hair straight  # -> examples/p_hair/results/straight/timing.json (also: curly, long)
    python examples/p_hair/run_timed.py --threads 8       # OpenMP threads of the rod engine (default: the engine's default)
    python examples/p_hair/run_timed.py --hair long --engine gpu [--fibres 200] [--out timing_200.json]  # -> results/long_gpu/

Runs ``hair.py`` headless (no states, no video; outputs of the run in ``results/<variant>/timing_run/``); the physics wall
time is measured inside the run around the coupled steps only (arm control, arm step, hair step, clamp coupling;
not the IK planning before the run, not the settling pre-roll, not the logging). Records ``uptime`` and ``nvidia-smi``
before and after. The detailed video's speed row reads ``timing.json``: after this run only steps 2 and 3 are needed
(``python examples/p_hair/hair_clips.py results/<variant> --assemble-only``).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable


def machine() -> dict:
    out = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "loadavg": list(os.getloadavg()), "cpus": os.cpu_count()}
    try:
        out["uptime"] = subprocess.run(["uptime"], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:  # noqa: BLE001
        out["uptime"] = f"unavailable: {e}"
    try:
        out["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used", "--format=csv,noheader"],
                                           capture_output=True, text=True, timeout=10).stdout.strip()
        out["nvidia_smi_apps"] = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,name,used_memory", "--format=csv,noheader"],
                                                capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:  # noqa: BLE001
        out["nvidia_smi"] = f"unavailable: {e}"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--hair", choices=("straight", "curly", "long"), default="straight")
    ap.add_argument("--engine", choices=("cpu", "gpu"), default="cpu")
    ap.add_argument("--fibres", type=int, default=0)
    ap.add_argument("--gpu-substeps", type=int, default=0)
    ap.add_argument("--gpu-sweeps", type=int, default=0)
    ap.add_argument("--out", default="timing.json", help="file name in the case folder")
    a = ap.parse_args()
    case_dir = HERE / "results" / (a.hair + ("_gpu" if a.engine == "gpu" else ""))
    case_dir.mkdir(parents=True, exist_ok=True)
    before = machine()
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        tmp = f.name
    cmd = [PY, str(HERE / "hair.py"), "--hair", a.hair, "--out", str(case_dir / "timing_run"), "--timing-out", tmp, "--threads", str(a.threads),
           "--engine", a.engine]
    if a.fibres:
        cmd += ["--fibres", str(a.fibres)]
    if a.gpu_substeps:
        cmd += ["--gpu-substeps", str(a.gpu_substeps)]
    if a.gpu_sweeps:
        cmd += ["--gpu-sweeps", str(a.gpu_sweeps)]
    t0 = time.time()
    rc = subprocess.run(cmd).returncode
    wall_total = time.time() - t0
    after = machine()
    if rc != 0:
        raise SystemExit(f"hair.py failed ({rc})")
    d = json.loads(Path(tmp).read_text())
    os.unlink(tmp)
    rec = {"case": f"hair {a.hair} ({a.engine}" + (f", {a.fibres} fibres" if a.fibres else ", default") + ")", "sim_s": d["sim_s"], "physics_wall_s": d["physics_wall_s"],
           "rtf": d["sim_s"] / d["physics_wall_s"], "process_wall_s": wall_total, "command": " ".join(cmd), "threads": a.threads,
           "load_before": before["loadavg"][0], "load_after": after["loadavg"][0], "machine_before": before, "machine_after": after}
    summ = json.loads((case_dir / "timing_run" / "summary.json").read_text())
    rec.update({"engine": a.engine, "fibres": summ["fibres"], "gpu": summ.get("gpu"), "contacts_mean": summ["fibre_contacts_mean"],
                "contacts_max": summ["fibre_contacts_max"]})
    (case_dir / a.out).write_text(json.dumps(rec, indent=1))
    print(f"[hair {a.hair}] physics {d['sim_s']:.2f} s simulated in {d['physics_wall_s']:.2f} s -> {rec['rtf']:.2f}x real time "
          f"(load before {before['loadavg'][0]:.2f}, after {after['loadavg'][0]:.2f}); {case_dir / a.out}")


if __name__ == "__main__":
    main()
