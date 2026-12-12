#!/usr/bin/env python
"""Per-step cost of the Phase 3 Moreau-Jean step (physics only), on an idle machine only.

Cases (median and 99th percentile of the wall time per 1 ms step, after a warm-up):

* ``arm_free``: the Phase 2 arm step (no contact world), the reference;
* ``arm_world_nothing_near``: the arm with the contact world on (table, self-collision, limits), nothing within the
  margin: the broad phase only;
* ``cup_held``: the arm holding the floating glass cup in the pads at 30 N (8 pad points; held still);
* ``stack``: three boxes resting on the table (12 contacts);
* ``impact``: the steps of the arm's impact on the table (Newton polish included).

Before the measurement the script waits for an idle machine as ``scripts/robot/time_coupling.py`` (1-minute load
below 0.5, GPU 0 %, no GPU compute process, no other process above 20 % CPU); if it does not get idle within
``--max-wait`` nothing is measured (pending).

    python scripts/robot/time_rigid_contact.py --out results/panda_dynamics/phase3/timing_steps.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "robot"))

import numpy as np  # noqa: E402


def _stats(w):
    w = np.asarray(w) * 1e6
    return {"median_us": float(np.median(w)), "p99_us": float(np.percentile(w, 99)), "n": int(len(w))}


def bench() -> dict:
    import validate_rigid_contact as V
    from src.robot.collision import Geom
    from src.robot.coupling import DynamicPanda
    from src.robot.nonsmooth import FreeBody, Materials, RigidWorld
    from src.robot.panda_collision import HOME

    out = {}
    for name, world in (("arm_free", False), ("arm_world_nothing_near", True)):
        R = DynamicPanda(HOME, 0.03)
        if world:
            R.enable_contact(static=[Geom("plane", p=[0, 0, -0.5], material="table")])
        ws = []
        for k in range(3000):
            t0 = time.perf_counter()
            tau, M, h = R.control((HOME, np.zeros(7), np.zeros(7), 0.03, 0.0))
            R.commit(*R.advance(tau, M, h), tau)
            ws.append(time.perf_counter() - t0)
        out[name] = _stats(ws[500:])
    # cup held in the pads (the cup check's scene, held still at 30 N)
    from src.grasp.dynamic_carry import FloatingCupCarrier
    from src.grasp.liquid_scene import CUP_R0
    from src.grasp.material_scene import Container, ScriptedPanda

    C = Container(inner=(0.048, 0.044, 0.048), wall=0.003, front=True, grip=(0.004, 0.024), grasp="side")
    p0, R0 = C.pad_pose(np.array([0.45, 0.0, C.wall + 0.02]), CUP_R0)
    pl = ScriptedPanda(p0, R0, gap=C.outer_width)
    D = FloatingCupCarrier(pl, C, grip_force=30.0, arm_table=False)
    q = pl.q.copy()
    D.targets(lambda t: q, 0.01)
    ws = []
    for k in range(3000):
        t0 = time.perf_counter()
        D.step(D.reference(k % D.n_sub, q), [], [])
        ws.append(time.perf_counter() - t0)
        if k % D.n_sub == D.n_sub - 1:
            D.end_control_step(q)
            D.targets(lambda t: q, 0.01)
    out["cup_held"] = {**_stats(ws[500:]), "contacts_mean": float(np.mean(D.contact_log["n_contacts"][500:])),
                       "pgs_sweeps_mean": float(np.mean(D.contact_log["pgs"][500:]))}
    hx = np.array([0.03, 0.03, 0.02])
    bodies = [FreeBody(f"b{i}", 0.2, V.box_inertia(0.2, hx), np.eye(3), [0.002 * i, 0.0, hx[2] * (2 * i + 1)],
                       geoms=[Geom("box", hx, material="w")]) for i in range(3)]
    W = RigidWorld(static=[Geom("plane", material="t")], bodies=bodies, materials=Materials({("t", "w"): (0.5, 0.0), ("w", "w"): (0.5, 0.0)}))
    ws = []
    for k in range(3000):
        t0 = time.perf_counter()
        W.commit(W.step(h=1e-3))
        ws.append(time.perf_counter() - t0)
    out["stack"] = _stats(ws[500:])
    R = V._robot(static=[], self_collision=True)
    tz = V._lowest(R) - 0.03
    R.enable_contact(static=[Geom("plane", p=[0, 0, tz], material="table")], materials=Materials({("table", "arm"): (0.4, 0.5)}))
    ws = []
    for k in range(800):
        t0 = time.perf_counter()
        M, hb = R.dyn.terms(R.z, R.zd)
        z1, zd1 = R.advance(np.zeros(8), M, hb)
        act = bool(R.pending.contacts)
        R.commit(z1, zd1, np.zeros(8))
        if act:
            ws.append(time.perf_counter() - t0)
    out["impact"] = _stats(ws)
    return out


def main(argv=None) -> int:
    from time_coupling import machine, wait_idle

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "panda_dynamics" / "phase3" / "timing_steps.json")
    ap.add_argument("--max-wait", type=float, default=1800.0)
    a = ap.parse_args(argv)
    before = wait_idle(a.max_wait)
    if before is None:
        a.out.write_text(json.dumps({"pending": "machine not idle", "machine": machine()}))
        print("machine not idle: not measured (pending)")
        return 1
    r = bench()
    r["machine_before"], r["machine_after"] = before, machine()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
