#!/usr/bin/env python
"""Timed run of one environment on an idle machine (the rule of the paper videos: one job at a time, idle machine, monitored).

    python examples/g_space_pingpong/run_timed.py earth [--video] [--wait 1800]   # --video: states, then the clips and videos (not timed)

Waits until the 1 min load average is below 0.5, the GPU is at 0 % and no GPU compute process runs (checked every 10 s, up to ``--wait`` s),
then runs ``space_pingpong.py --env <env>`` as the only job; every 10 s during the job it samples the CPU use of all other processes
(/proc, over 1 s) and the GPU compute processes, and writes the result into the run's ``machine_state.json`` as ``monitor`` (``alone``: no other
process above 25 % of a core and no other GPU process in any sample). The waiting loop uses ``kill -0`` semantics (os.kill(pid, 0)) on the job,
never a process-name search.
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
PY = sys.executable
THRESH = 25.0


def gpu():
    try:
        u = float(subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                 timeout=10).stdout.split()[0])
        apps = [ln.strip() for ln in subprocess.run(["nvidia-smi", "--query-compute-apps=pid,name", "--format=csv,noheader"], capture_output=True,
                                                    text=True, timeout=10).stdout.splitlines() if ln.strip()]
        return u, apps
    except Exception:  # noqa: BLE001
        return None, []


def cpu_times():
    out = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                f = open(f"/proc/{d}/stat").read().rsplit(")", 1)[1].split()
                out[int(d)] = (int(f[11]) + int(f[12]), open(f"/proc/{d}/comm").read().strip())
            except Exception:  # noqa: BLE001
                pass
    return out


def descendants(pid):
    kids, todo = {pid}, [pid]
    while todo:
        p = todo.pop()
        try:
            for c in open(f"/proc/{p}/task/{p}/children").read().split():
                kids.add(int(c))
                todo.append(int(c))
        except Exception:  # noqa: BLE001
            pass
    return kids


def sample(job_pid):
    hz = os.sysconf("SC_CLK_TCK")
    a = cpu_times()
    time.sleep(1.0)
    b = cpu_times()
    mine = descendants(job_pid) | {os.getpid()}
    busy = [(p, b[p][1], round(100.0 * (b[p][0] - a[p][0]) / hz, 1)) for p in b if p in a and p not in mine and (b[p][0] - a[p][0]) / hz * 100 > THRESH]
    u, apps = gpu()
    others = [x for x in apps if int(x.split(",")[0]) not in mine]
    return {"time": time.strftime("%H:%M:%S"), "busy_other": busy, "gpu_util": u, "gpu_other": others}


def wait_idle(max_wait):
    t0 = time.time()
    while True:
        la = os.getloadavg()[0]
        u, apps = gpu()
        if la < 0.5 and (u is None or u == 0.0) and not apps:
            return dict(load=la, gpu=u)
        if time.time() - t0 > max_wait:
            raise SystemExit(f"machine not idle after {max_wait} s (load {la:.2f}, GPU {u} %, apps {apps})")
        time.sleep(10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("env")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--wait", type=float, default=1800.0)
    a = ap.parse_args()
    idle = wait_idle(a.wait)
    print(f"idle: {idle}", flush=True)
    cmd = [PY, str(HERE / "space_pingpong.py"), "--env", a.env] + (["--video", "--no-render"] if a.video else [])
    t0 = time.time()
    job = subprocess.Popen(cmd)
    samples = []
    while True:
        try:
            os.kill(job.pid, 0)
        except OSError:
            break
        if job.poll() is not None:
            break
        samples.append(sample(job.pid))
        for _ in range(9):
            if job.poll() is not None:
                break
            time.sleep(1.0)
    rc = job.wait()
    run_dir = HERE / "results" / a.env
    f = run_dir / "machine_state.json"
    rec = json.loads(f.read_text())
    alone = all(not s["busy_other"] and not s["gpu_other"] for s in samples)
    rec["monitor"] = {"alone": alone, "n_samples": len(samples), "cpu_threshold_pct": THRESH, "samples": samples, "idle_check": idle,
                      "command": " ".join(cmd), "wall_s": time.time() - t0, "returncode": rc}
    f.write_text(json.dumps(rec, indent=1))
    print(f"[{a.env}] rc {rc}, alone {alone}, {len(samples)} samples, {time.time() - t0:.0f} s", flush=True)
    if a.video and rc == 0:                     # steps 2 and 3 after the timed physics (not timed; the panel now reads the monitor)
        subprocess.run([PY, str(HERE / "space_pingpong_clips.py"), str(run_dir)], check=True)


if __name__ == "__main__":
    main()
