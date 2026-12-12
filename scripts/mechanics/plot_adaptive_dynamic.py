#!/usr/bin/env python
"""Figures of the self-verifying dynamic grasp ROM (house style): grip force of FOM / pure ROM / adaptive ROM,
and the force bound of every step against the true local error of the pure ROM (monitor run).

    python scripts/mechanics/plot_adaptive_dynamic.py linear_cylinder_rubber --adaptive v2 --monitor v1
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

D = Path(__file__).resolve().parents[2] / "results" / "validation" / "adaptive_rom" / "dynamic_grasp"
FOM, ROM, ADA = "#000000", "#C62828", "#0000FF"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "axes.grid": False})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("case")
    p.add_argument("--adaptive", default="v1")
    p.add_argument("--monitor", default=None)
    a = p.parse_args()
    ld = lambda tag: json.loads((D / f"{a.case}_{tag}.json").read_text())
    f, r, ad = ld("v1_fom"), ld("v1_rom"), ld(f"{a.adaptive}_adaptive")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for d, c, ls, lab in ((f, FOM, "-", "full model"), (r, ROM, "--", "pure ROM"), (ad, ADA, "-", "adaptive ROM")):
        ax[0].plot(d["log"]["t"], d["log"]["grip"], color=c, ls=ls, lw=1.4 if c != ADA else 1.0, label=lab)
    t = np.array(ad["log"]["t"])
    calls = [i for i, rec in enumerate(ad["records"]) if rec["fom_called"]]
    ax[0].plot(t[calls], np.zeros(len(calls)) - 0.6, "|", color=ADA, ms=6, label="steps solved by the full model")
    ax[0].set_xlabel("time [s]")
    ax[0].set_ylabel("grip force [N]")
    ax[0].legend(loc="upper left")
    if a.monitor:
        m = ld(f"{a.monitor}_monitor")
        err, bnd = [], []
        for rec in m["records"]:
            if "force_fom_local" in rec and rec["substeps"] == 1 and rec.get("fom_local_substeps", 1) == 1:
                e = max(abs(rec["force_fom_local"][k] - rec["force_rom"][k]) for k in ("left", "right"))
                if e > 1e-9:
                    err.append(e)
                    bnd.append(rec["bound_F"])
        err, bnd = np.array(err), np.array(bnd)
        ax[1].loglog(err, bnd, "o", ms=3, mfc="none", color=ROM, label="pure ROM steps")
        lo, hi = min(err.min(), bnd.min()), max(err.max(), bnd.max())
        ax[1].plot([lo, hi], [lo, hi], color=FOM, lw=1.0, label="bound = true error")
        tol = m["records"][0]["tol_F"]
        ax[1].axhline(tol, color="0.5", ls=":", lw=1.0, label="accepted error (2 % of the target)")
        ax[1].axvline(tol, color="0.5", ls=":", lw=1.0)
        ax[1].set_xlabel("true local grip force error [N]")
        ax[1].set_ylabel("grip force bound [N]")
        ax[1].legend(loc="lower right")
    fig.tight_layout()
    out = D / f"{a.case}.png"
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
