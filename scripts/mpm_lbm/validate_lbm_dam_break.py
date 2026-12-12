"""Free-surface dam break with the native LBM engine vs Martin & Moyce (1952).

Water column of width a = 2.25 in (0.05715 m) and height n^2 a with n^2 = 2 against the back wall
of a long tank, released at t = 0 (quasi-2D: 4 periodic cells across). Compared quantities, in
the dimensionless form of Martin & Moyce:

* surge front position Z = z / a against T = n t sqrt(g / a),
* residual column height H = h / (n^2 a) at the back wall against tau = t sqrt(g / a)
  (liquid contiguous from the floor; a thin film or droplets left on the wall are excluded).

Comparisons stop when the surge reaches the end wall of the tank (the front) or when the
reflected wave can be back at the column (the height). The violent splash at the end wall is
simulated but not compared.

Reference data: Martin & Moyce (1952), Phil. Trans. R. Soc. A 244, 312-324, Tables 2 and 6
(n^2 = 2, a = 2.25 in), as transcribed in the Ocellaris solver (scripts/plot_dam_break.py,
Apache-2.0); the front positions digitised from Fig. 3 of the same paper by the PySPH project
(pysph/examples/db_exp_data.py, BSD) are drawn as a second check.

Output: results/validation/lbm_dam_break/{summary.json, dam_break.png}.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.lbm import LBMSimulation, lattice_units  # noqa: E402

OUT = ROOT / "results" / "validation" / "lbm_dam_break"

# Martin & Moyce 1952, n^2 = 2, a = 2.25 in: Table 2 (front) and Table 6 (column height)
MM_T = np.array([0.41, 0.84, 1.19, 1.43, 1.63, 1.83, 1.98, 2.20, 2.32, 2.51, 2.65, 2.83, 2.98, 3.11, 3.33])
MM_Z = np.array([1.11, 1.22, 1.44, 1.67, 1.89, 2.11, 2.33, 2.56, 2.78, 3.00, 3.22, 3.44, 3.67, 3.89, 4.11])
MM_TAU = np.array([0.56, 0.77, 0.93, 1.08, 1.28, 1.46, 1.66, 1.84, 2.00, 2.21, 2.45, 2.70, 3.06, 3.44, 4.20, 5.25, 7.40])
MM_H = np.array([0.94, 0.89, 0.83, 0.78, 0.72, 0.67, 0.61, 0.56, 0.50, 0.44, 0.39, 0.33, 0.28, 0.22, 0.17, 0.11, 0.06])
# Fig. 3 digitised (PySPH), n^2 = 2, a = 2.25 in: T, Z
MM_FIG3 = np.array([
    [0.832, 1.217], [1.219, 1.474], [1.997, 2.292], [2.547, 2.995], [3.345, 4.134], [4.034, 4.944], [4.418, 5.881],
    [5.091, 6.980], [5.685, 7.945], [6.306, 8.966], [6.822, 9.986], [7.439, 10.963], [8.031, 11.977],
])


def run(res, a, tank, t_end, smag, threads, log):
    g = 9.81
    H0 = 2.0 * a
    dx = a / res
    units = lattice_units(dx, nu=1.0e-6, gravity=(0, 0, -g), u_char=2.0 * np.sqrt(g * H0), height=H0, warn=False)
    sim = LBMSimulation((0, 0, 0), (tank * a, 4 * dx, 1.3 * H0), units=units, smagorinsky=smag,
                        periodic=(False, True, False), num_threads=threads)
    sim.set_fluid(box=((0, 0, 0), (a, 1.0, H0)))
    m0 = sim.total_mass()
    n_out = max(1, int(round(0.002 / units.dt)))
    rows = []
    t0 = time.time()
    while sim.time < t_end:
        sim.step(n_out)
        phi = sim.fill_fraction.mean(axis=1)  # (nx, nz), averaged across the periodic direction
        bottom = phi[:, 0]
        wet = np.where(bottom >= 0.5)[0]
        z_tip = (wet.max() + 1) * dx if len(wet) else 0.0
        # column height at the back wall: liquid contiguous from the floor (phi >= 0.5) plus the
        # fill of the cell above; droplets / film left clinging higher up the wall are not counted
        col = phi[0, :]
        k = 0
        while k < len(col) and col[k] >= 0.5:
            k += 1
        h_col = (k + (col[k] if k < len(col) else 0.0)) * dx
        rows.append((sim.time, z_tip, bottom.sum() * dx, h_col))
    wall = time.time() - t0
    r = np.array(rows)
    t = r[:, 0]
    T = t * np.sqrt(2.0 * g / a)
    tau = t * np.sqrt(g / a)
    Z_tip, Z_int, Hn = r[:, 1] / a, r[:, 2] / a, r[:, 3] / H0
    # compare while the front has not reached the end wall
    valid = Z_tip < tank - 0.5
    T_lim = T[valid].max()
    sel = MM_T <= T_lim
    z_sim = np.interp(MM_T[sel], T, Z_tip)
    z_dev = (z_sim - MM_Z[sel]) / MM_Z[sel]
    sel3 = MM_FIG3[:, 0] <= T_lim
    z3 = np.interp(MM_FIG3[sel3, 0], T, Z_tip)
    z3_dev = (z3 - MM_FIG3[sel3, 1]) / MM_FIG3[sel3, 1]
    # the column height is valid until the reflected wave comes back (front at the end wall + travel back)
    tau_wall = tau[np.argmax(~valid)] if (~valid).any() else tau[-1]
    selh = MM_TAU <= min(tau[-1], 2.0 * tau_wall)
    h_sim = np.interp(MM_TAU[selh], tau, Hn)
    h_dev = h_sim - MM_H[selh]
    mr = sim.mass_report()
    out = {
        "a_over_dx": res,
        "dx": dx,
        "dt": units.dt,
        "tau": units.tau,
        "cells": int(np.prod(sim.shape)),
        "steps": sim.steps,
        "wall_time_s": wall,
        "mlups": np.prod(sim.shape) * sim.steps / wall / 1e6,
        "mass_relative_change": mr["relative_change"],
        "mass_lost_kg": mr["lost_no_neighbour"],
        "initial_mass_kg": m0,
        "velocity_clamped_cells": mr["velocity_clamped_cells"],
        "front_T": MM_T[sel].tolist(),
        "front_Z_sim": z_sim.tolist(),
        "front_rel_dev": z_dev.tolist(),
        "front_mean_abs_rel_dev": float(np.mean(np.abs(z_dev))),
        "front_fig3_T": MM_FIG3[sel3, 0].tolist(),
        "front_fig3_rel_dev": z3_dev.tolist(),
        "height_tau": MM_TAU[selh].tolist(),
        "height_H_sim": h_sim.tolist(),
        "height_abs_dev": h_dev.tolist(),
        "height_mean_abs_dev": float(np.mean(np.abs(h_dev))),
        "series": {"T": T.tolist(), "tau": tau.tolist(), "Z_tip": Z_tip.tolist(), "Z_int": Z_int.tolist(), "H": Hn.tolist()},
    }
    log(
        f"a/dx = {res}: cells {out['cells']}, steps {sim.steps}, {wall:.0f} s ({out['mlups']:.0f} MLUPS); "
        f"front mean |dev| {100 * out['front_mean_abs_rel_dev']:.1f} % (T <= {MM_T[sel].max():.2f}), "
        f"vs Fig. 3 {', '.join(f'{100 * d:+.0f}' for d in z3_dev)} % (T = {', '.join(f'{t:.1f}' for t in MM_FIG3[sel3, 0])}), "
        f"height mean |dev| {out['height_mean_abs_dev']:.3f} (tau <= {MM_TAU[selh].max():.2f}); "
        f"mass change {mr['relative_change']:.1e}"
    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--res", type=int, nargs="+", default=[20, 30, 40], help="cells per column width a")
    ap.add_argument("--tank", type=float, default=10.0, help="tank length in units of a")
    ap.add_argument("--t-end", type=float, default=0.6, help="simulated time [s]")
    ap.add_argument("--smagorinsky", type=float, default=0.1)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    a = 0.05715

    def log(s):
        print(s, flush=True)

    runs = [run(r, a, args.tank, args.t_end, args.smagorinsky, args.threads, log) for r in args.res]
    summary = {
        "setup": {"a": a, "n2": 2, "tank_over_a": args.tank, "smagorinsky": args.smagorinsky, "collision": "trt",
                  "reference": "Martin & Moyce 1952 Tables 2 and 6 (n^2 = 2, a = 2.25 in)"},
        "runs": runs,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#00AA00", "#00AAAA", "#0000FF", "#AA00AA"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(MM_T, MM_Z, "s", color="k", ms=5, label="Martin & Moyce, Table 2")
    ax[0].plot(MM_FIG3[:, 0], MM_FIG3[:, 1], "o", mfc="none", color="k", ms=5, label="Martin & Moyce, Fig. 3")
    ax[1].plot(MM_TAU, MM_H, "s", color="k", ms=5, label="Martin & Moyce, Table 6")
    for i, r in enumerate(runs):
        c = colors[i + max(0, 3 - len(runs))] if i < len(runs) - 1 else "#0000FF"
        s = r["series"]
        Z = np.array(s["Z_tip"])
        ok = Z < args.tank - 0.5
        ax[0].plot(np.array(s["T"])[ok], Z[ok], color=c, label=f"LBM a/dx = {r['a_over_dx']}")
        ax[1].plot(s["tau"], s["H"], color=c, label=f"LBM a/dx = {r['a_over_dx']}")
    ax[0].set_xlabel("T = n t sqrt(g/a)")
    ax[0].set_ylabel("Z = z / a")
    ax[0].set_xlim(0, 8.5)
    ax[0].set_ylim(1, args.tank)
    ax[1].set_xlabel("tau = t sqrt(g/a)")
    ax[1].set_ylabel("H = h / (n^2 a)")
    ax[1].set_xlim(0, 7.6)
    ax[1].set_ylim(0, 1.05)
    for axi in ax:
        axi.legend(frameon=False, fontsize=8)
        for sp in axi.spines.values():
            sp.set_color("0.6")
    fig.tight_layout()
    fig.savefig(args.out / "dam_break.png", dpi=150)
    log(f"wrote {args.out / 'summary.json'} and dam_break.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
