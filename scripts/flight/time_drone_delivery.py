#!/usr/bin/env python
"""Time the drone_delivery example per phase (native flight path against the Python reference) and compare the runs.

    python scripts/flight/time_drone_delivery.py --out /tmp/dd_time                # 1 warm-up + 3 repeats per path
    python scripts/flight/time_drone_delivery.py --out /tmp/dd_time --repeats 5
    python scripts/flight/time_drone_delivery.py --out /tmp/dd_time --report-only  # tables from earlier runs

Each run is the default ``examples/k_drone_delivery/drone_delivery.py --out <out>/<path>_<k>`` in its own process,
the two paths interleaved (``RSIM_FLIGHT_NATIVE=1`` native, ``0`` Python), run 0 the warm-up. Printed: the
median over the repeats of the physics real-time factor and of the ms per 10 ms control step of each phase,
total / parcel FEM step (``wall_parcel_s``) / rest (``wall_s - wall_parcel_s``: flight, coupling, scene logic),
the load average and GPU utilisation before and after each run, and the largest differences between the
native and the Python run of each repeat (drone trajectory, rotor speeds, finger and robot forces, parcel centre).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "k_drone_delivery" / "drone_delivery.py"
PATHS = (("native", "1"), ("python", "0"))
KEYS = ("drone_p", "drone_v", "omega", "finger_N", "finger_T", "robot_F", "robot_T", "parcel_c", "F_drone", "F_robot",
        "payload_est")


def machine() -> str:
    load = " ".join(f"{x:.2f}" for x in os.getloadavg())
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=10).stdout.strip().replace("\n", ", ")
    except (OSError, subprocess.SubprocessError):
        gpu = "n/a"
    return f"load {load}, GPU {gpu}"


def phases(log: Path) -> dict:
    d = np.load(log, allow_pickle=True)
    ph = np.asarray(d["phase"])
    w, wp = d["wall_s"], d["wall_parcel_s"]
    out = {"rtf": 0.01 * (len(w) - 1) / w[1:].sum()}
    for p in dict.fromkeys(ph):
        m = ph == p
        m[0] = False  # the first control step carries one-off costs
        if m.any():
            out[p] = (1e3 * w[m].mean(), 1e3 * wp[m].mean(), 1e3 * (w[m] - wp[m]).mean())
    return out


def compare(a: Path, b: Path) -> str:
    A, B = np.load(a, allow_pickle=True), np.load(b, allow_pickle=True)
    if not np.array_equal(A["t"], B["t"]) or list(A["phase"]) != list(B["phase"]):
        return "time axes or phases differ"
    parts = []
    for k in KEYS:
        x, y = np.asarray(A[k], float), np.asarray(B[k], float)
        parts.append(f"{k} {np.abs(x - y).max() / max(np.abs(y).max(), 1e-300):.1e}")
    return "max |native - python| / max |python|: " + ", ".join(parts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="scratch folder for the runs")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = range(args.repeats + 1)
    if not args.report_only:
        for k in runs:
            for name, flag in PATHS:
                before = machine()
                env = dict(os.environ, RSIM_FLIGHT_NATIVE=flag)
                r = subprocess.run([sys.executable, str(EXAMPLE), "--out", str(out / f"{name}_{k}")], env=env, cwd=ROOT,
                                   capture_output=True, text=True)
                (out / f"{name}_{k}.machine").write_text(f"before: {before}\nafter: {machine()}\n")
                (out / f"{name}_{k}.out").write_text(r.stdout + r.stderr)
                print(f"run {k} {name}: exit {r.returncode}; {r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ''}",
                      flush=True)
    for name, _ in PATHS:
        res = [phases(out / f"{name}_{k}" / "log.npz") for k in runs if k > 0]
        print(f"\n{name}: physics {np.median([r['rtf'] for r in res]):.3f} x real time (median of {len(res)})")
        print("  phase     total  parcel  rest   [ms per 10 ms control step, median]")
        for p in res[0]:
            if p == "rtf":
                continue
            v = np.median(np.array([r[p] for r in res if p in r]), axis=0)
            print(f"  {p:8s} {v[0]:6.1f} {v[1]:7.1f} {v[2]:5.1f}")
        for k in runs:
            f = out / f"{name}_{k}.machine"
            if f.exists():
                print(f"  run {k}{' (warm-up)' if k == 0 else ''}: " + f.read_text().strip().replace("\n", "; "))
    print()
    for k in runs:
        a, b = out / f"native_{k}" / "log.npz", out / f"python_{k}" / "log.npz"
        if a.exists() and b.exists():
            print(f"run {k}: {compare(a, b)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
