#!/usr/bin/env python
"""Compare Panda scenario runs at different shell hand speeds (quasi-static check, README 2026-11-12).

    python examples/d_can_crush/compare_speeds.py dent results/dent results/qs_dent_v0.5_x64_2026-11-12 results/qs_dent_v0.02_2026-11-12 ...

For every run folder (``summary.json``, ``log.npz`` of can_crush.py): hand speed, force (filtered, as the controller sees it)
at given hand / finger travels on the loading branch (first chunk at or past the travel), max force, travel at the end of
loading, deformation under load and after unloading, kinetic / internal energy (the scenario definition: largest value while
the force is above 10 % of the limit), steps and physics time. Relative differences against the first folder.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TRAVELS = {"dent": (2, 5, 10, 15, 20, 25, 30), "upright": (1.0, 1.5, 2.0, 2.5, 2.8), "side": (5, 10, 20, 30, 38, 45), "dent_poke": (3, 6, 10, 14)}
DEF_KEYS = {"dent": ("inward_max_mid_plus_mm", "inward_max_mid_minus_mm", "height_change_mm", "lid_dish_max_mm"),
            "upright": ("height_change_mm", "lid_dish_max_mm", "inward_max_wall_mm"),
            "side": ("inward_max_wall_mm", "height_change_mm", "slide_mm"),
            "dent_poke": ("inward_max_mid_mm", "height_change_mm")}


def load(folder):
    f = Path(folder)
    if not f.is_absolute():
        f = HERE / f
    S = json.loads((f / "summary.json").read_text())
    L = dict(np.load(f / "log.npz"))
    return S, L


def force_at(L, travels, phase=0):
    sel = L["phase"] == phase
    s = L["s"][sel] * 1e3
    F = L["F"][sel]
    smax = np.maximum.accumulate(s)
    out = {}
    for tr in travels:
        k = np.nonzero(smax >= tr)[0]
        out[tr] = float(F[k[0]]) if len(k) else None
    return out


def row(scn, folder):
    S, L = load(folder)
    ph = S["phases"][0]
    r = dict(folder=str(folder), v_sim=S["hand_speed_shell_m_s"], x64=S.get("position_f64", False), steps=S["steps"],
             wall_physics_s=S["wall_physics_s"], rtf_robot=S["rtf_robot_time"], gpu=S.get("gpu_before"),
             Fmax=ph["Fmax_N"], travel_loaded=ph.get("loaded", {}).get("travel_mm"), ke_int=ph["kin_over_int_max"],
             F_at=force_at(L, TRAVELS[scn]), loaded={k: ph.get("loaded", {}).get(k) for k in DEF_KEYS[scn]},
             final={k: ph["final"].get(k) for k in DEF_KEYS[scn]}, outcome=ph.get("outcome"))
    return r


def main():
    scn = sys.argv[1]
    rows = [row(scn, f) for f in sys.argv[2:]]
    ref = rows[0]
    print(f"scenario {scn}; reference {ref['folder']}")
    for r in rows:
        print(f"\n{r['folder']}: v_sim {r['v_sim']} m/s, float64 positions {r['x64']}, {r['steps']} steps, physics {r['wall_physics_s']:.0f} s, "
              f"robot time / wall {r['rtf_robot']:.4f}, GPU at start {r['gpu']}")
        print(f"  outcome: {r['outcome']}")
        print(f"  max force {r['Fmax']:.2f} N, travel at end of loading {r['travel_loaded']}, kinetic / internal max {r['ke_int']:.4g}")
        fa = "  ".join(f"{k}: " + ("-" if v is None else f"{v:.1f}") for k, v in r["F_at"].items())
        print(f"  force at travel (mm: N): {fa}")
        if r is not ref:
            rf = ref["F_at"]
            d = "  ".join(f"{k}: " + ("-" if (v is None or rf[k] is None or abs(rf[k]) < 1e-9) else f"{100 * (v / rf[k] - 1):+.1f}%") for k, v in r["F_at"].items())
            print(f"  force difference to the reference: {d}")
        print(f"  loaded: " + ", ".join(f"{k} {v:.2f}" for k, v in r["loaded"].items() if v is not None))
        print(f"  after:  " + ", ".join(f"{k} {v:.2f}" for k, v in r["final"].items() if v is not None))
    out = HERE / "results" / "speed_2026-11-12" / f"compare_{scn}.json"
    out.write_text(json.dumps(rows, indent=1, default=float))


if __name__ == "__main__":
    main()
