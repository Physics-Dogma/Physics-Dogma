#!/usr/bin/env python
"""Figure comparing the 2 mm carafe lattice with the 5 mm default over the first 10 s of flow into the carafe.

    python examples/b_bluevua/bluevua.py --dx 0.002 --t-max 16.75     # -> results/fill_2mm/ (10 s of flow, about 6 minutes on the GPU)
    python examples/b_bluevua/bluevua.py                              # -> results/fill_5mm/ (the default 330 s run)
    python examples/b_bluevua/compare_resolution.py                   # -> results/resolution_2mm_vs_5mm.png and .json
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = Path(__file__).resolve().parent / "results"
Q, T_WINDOW = 1.7e-3 / 330.0, 10.0


def load(case):
    d = np.load(R / case / "log.npz")
    s = json.loads((R / case / "summary.json").read_text())
    return d, s


def main():
    out = {}
    plt.rcParams.update({"font.size": 11})
    fig, ax = plt.subplots(1, 4, figsize=(21, 4.4), constrained_layout=True)
    for a in ax:
        for sp in a.spines.values():
            sp.set_color("0.6")
        a.grid(True, color="0.9", lw=0.6)
    for case, col, ls, lab in (("fill_5mm", "#0000FF", "-", "5 mm (default)"), ("fill_2mm", "#0000FF", "--", "2 mm (reference)")):
        d, s = load(case)
        t0 = s["lattice"]["transit_s"] + 0.5 + 1.6 + 0.9              # source on: pump on + transit
        t = d["t"] - t0
        m = (t >= 0) & (t <= T_WINDOW)
        ax[0].plot(t[m], 1e6 * d["V_carafe"][m], color=col, ls=ls, lw=1.8, label=lab)
        ax[1].plot(t[m], 1e3 * d["level_carafe"][m], color=col, ls=ls, lw=1.8, label=lab)
        ax[2].plot(t[m], 1e3 * d["jet_r_exit"][m], color=col, ls=ls, lw=1.0, label=lab)
        ax[3].plot(t[m], d["droplets_g"][m], color=col, ls=ls, lw=1.0, label=lab)
        k = m & (t > 4.0)
        out[case] = {"V_carafe_ml_at_10s": 1e6 * float(d["V_carafe"][m][-1]), "level_mm_at_10s": 1e3 * float(d["level_carafe"][m][-1]),
                     "level_rise_mm_s_4_to_10s": 1e3 * float(np.polyfit(t[k], d["level_carafe"][k], 1)[0]),
                     "jet_r_exit_max_mm": 1e3 * float(d["jet_r_exit"][m].max()), "jet_r_above_surface_max_mm": 1e3 * float(d["jet_r_max"][m].max()),
                     "splash_high_ml_max": float(d["splash_high_ml"][m].max()), "droplets_g_max": float(d["droplets_g"][m].max()),
                     "cells_carafe": s["lattice"]["cells_carafe"], "physics_rtf": s["physics_rtf"]}
    ax[0].plot(t[m], 1e6 * Q * t[m], color="0.15", ls=":", lw=1.0, label="expected $Q\\,t$")
    ax[1].plot(t[m], 1e3 * Q / (np.pi * 0.055 ** 2) * t[m], color="0.15", ls=":", lw=1.0, label="expected 2.98 mm/s")
    ax[2].axhline(55, color="0.6", lw=0.8, ls=":")
    for a, y in zip(ax, ("water in the carafe [ml]", "level, columns away from the jet [mm]", "liquid radius in the 3 layers under the lid [mm]",
                         "drops in flight [g]")):
        a.set_xlabel("time since the water reaches the nozzle [s]")
        a.set_ylabel(y)
        a.legend(frameon=False, fontsize=9)
    fig.suptitle("RO purifier carafe: 2 mm vs 5 mm lattice, first 10 s of flow (free-surface LBM, Warp)", fontsize=12)
    fig.savefig(R / "resolution_2mm_vs_5mm.png", dpi=130)
    (R / "resolution_2mm_vs_5mm.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
