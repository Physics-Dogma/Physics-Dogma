#!/usr/bin/env python
"""Mesh convergence of the scene in quantities that do not depend on the bifurcation of the slide-off: node positions on the
nodes common to both meshes until the lift (5.3 s), the pinch force, the vertical load in the carry, the hanging length (vertical
extent of the cloth hanging from the corner during the carry), the strain level, crossings.

    python examples/m_cloth/compare_meshes.py results/handkerchief results/validation/scene_N31 [...]
-> results/validation/mesh_convergence.json"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from src.utils.video_pipeline import StateReader  # noqa: E402


def load(d):
    d = HERE / d if not Path(d).is_absolute() else Path(d)
    r = StateReader(d / "states")
    L = np.load(d / "log.npz", allow_pickle=True)
    S = json.loads((d / "summary.json").read_text())
    return dict(t=np.asarray(r.index["times"]), x=r.array("x"), N=int(S["settings"]["N"]), log=L, S=S)


def window(a, t0, t1):
    t = a["log"]["t"]
    return (t > t0 + 1e-9) & (t <= t1 + 1e-9)


def stats(a):
    L = a["log"]
    ph = L["phase"]
    F = L["F"]
    carry = ph == "Carry"
    m = window(a, 7.5, 8.7)
    ext = a["x"][m][:, :, 2].max(axis=1) - a["x"][m][:, :, 2].min(axis=1)
    return dict(N=a["N"], pinch_N=float(np.abs(F[carry, :, 0]).mean()), carry_load_N=float((-F[carry, :, 2].sum(axis=1)).mean()),
                hanging_length_m=float(ext.mean()), newton_mean=a["S"]["newton_mean"], steps_cut=a["S"]["steps_cut"],
                edge_strain_max=a["S"]["edge_strain_max"], crossings=a["S"]["intersections_found"])


def common(a, b):
    """Node pairs at the same material point (grid nodes every 25 mm, present in 21, 31 and 41 nodes per side)."""
    def idx(N):
        k = (N - 1) // 10
        return [i * N + j for i in range(0, N, k) for j in range(0, N, k)]
    return idx(a["N"]), idx(b["N"])


def main(argv):
    base = load(argv[0])
    out = {"base": stats(base)}
    for d in argv[1:]:
        b = load(d)
        ia, ib = common(base, b)
        k = np.clip(np.searchsorted(b["t"], base["t"] - 1e-9), 0, len(b["t"]) - 1)
        dist = np.linalg.norm(base["x"][:, ia] - b["x"][k][:, ib], axis=2)
        pre = base["t"] <= 5.3 + 1e-9
        out[d] = dict(stats(b), node_distance_to_5_3s_mean_mm=1e3 * float(dist[pre].mean()),
                      node_distance_to_5_3s_max_mm=1e3 * float(dist[pre].max()),
                      node_distance_after_mean_mm=1e3 * float(dist[~pre].mean()))
    (HERE / "results" / "validation" / "mesh_convergence.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
