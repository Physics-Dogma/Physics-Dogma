#!/usr/bin/env python
"""Training and validation data of the reduced shell ball: full-model bounces (C++ shell engine, unchanged) over the impact states.

    python examples/c_beer_pong/ball_rom_collect.py [--out DIR] [--every 2]

The full model's response depends on the impact state only through the normal speed ``vn`` and the slip speed of the contact point
``vs = vt - omega_y R`` (the shell starts at rest in the ball frame, the spin enters as the tangential velocity of the table plane), so the
training states are a grid in (vn, vs) and the held-out states are given as (vn, vt, omega_y) triples, among them the throw's impact state
and the ITTF drop. One ``.npz`` per run (every ``--every``-th step of the full model) and ``states.json``.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from src.grasp.shell_ball import ShellBall  # noqa: E402
from src.shell.ball_rom import full_history  # noqa: E402

FIT = json.loads((HERE / "ball_fit.json").read_text())
IMP = FIT["impact"]
R = 0.020
TRAIN = [(vn, vs, 0.0) for vn in (2.0, 3.0, 4.0, 5.0, 6.0) for vs in (-1.0, 0.0, 1.0, 2.0, 3.0, 3.5)]   # (vn, vt, omega): vt = vs at omega 0
HOLD = {"throw": (-IMP["v"][2], IMP["v"][0], IMP["omega_y"]),
        "ittf": (float(np.sqrt(2 * 9.81 * 0.305)), 0.0, 0.0),
        "h1": (5.5, 2.0, -40.0), "h2": (3.2, 0.6, 30.0), "h3": (2.7, 2.3, 45.0), "h4": (5.8, 0.3, -20.0), "h5": (4.0, 2.5, -40.0),
        "h6": (6.0, 0.0, 40.0), "h7": (2.2, 1.2, 10.0), "h8": (4.8, 1.6, 0.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/claude-1000/-home-jinu/81e73d5b-b232-410a-be0a-2734f28d619f/scratchpad/ballrom/data")
    ap.add_argument("--every", type=int, default=2)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ball = ShellBall(FIT["sigma_y_Pa"])
    runs = {f"train_{i:02d}": s for i, s in enumerate(TRAIN)}
    runs.update({f"hold_{k}": s for k, s in HOLD.items()})
    meta = {}
    for name, (vn, vt, om) in runs.items():
        t0 = time.perf_counter()
        h = full_history(ball, [vt, 0.0, -vn], om, every=a.every)
        arr = {k: h[k] for k in ("t", "x", "v", "w", "th", "fz", "plane_z", "plastic", "dt")}
        np.savez(out / f"{name}.npz", **arr)
        meta[name] = dict(vn=vn, vt=vt, omega_y=om, vs=vt - om * R, e=h["e"], kt=h["kt"], v_out=h["v_out"].tolist(), omega_out=h["omega_out"].tolist(),
                          t_contact=h["t_contact"], peak_force=h["peak_force"], strain_max=h["strain_max"], steps=h["steps"],
                          plastic=h["energies"]["plastic"], t_first_contact=h["t_first_contact"], energies=h["energies"])
        print(f"{name}: vn {vn:.2f} vt {vt:.2f} om {om:+.1f} -> e {h['e']:.4f} kt {h['kt']:.4f} om_out {h['omega_out'][1]:+.2f} steps {h['steps']} "
              f"({time.perf_counter() - t0:.1f} s)", flush=True)
    (out / "states.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
