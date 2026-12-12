#!/usr/bin/env python
"""Analyse a ``bluevua_port_check.py`` run: negative interface mass over time, the example's carafe volume against the
delivered source volume and the lattice mass at the Figure 3b readings, and the match with the paper run's log.

    python scripts/mpm_lbm/bluevua_port_check_analyse.py results/studies/lbm_port_check/run_3mm_dyn \
        [--paper examples/b_bluevua/results/fill_3mm_dyn1116/log.npz]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

READ = (63.6, 153.2, 240.4, 327.6)       # Figure 3b: seconds after the first water arrival
VIDEO = (300.0, 850.0, 1350.0, 1700.0)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--paper", default=None)
    a = p.parse_args(argv)
    run = Path(a.run)
    d = np.load(run / "diag.npz")
    L = np.load(run / "log.npz")
    t = d["t"]
    t_first = float(L["t"][np.argmax(L["Q_src"] > 0)])
    meta = json.loads((run / "meta.json").read_text())
    res = {"t_first_arrival_s": t_first, "readings": []}
    on = t > t_first
    for key in ("tank", "carafe"):
        neg = d[f"{key}_neg"]
        i = int(np.argmin(neg))
        res[f"{key}_neg_min_ml"] = float(neg[i])
        res[f"{key}_neg_min_t"] = float(t[i])
        res[f"{key}_neg_mean_ml_after_first_arrival"] = float(neg[on].mean())
        res[f"{key}_min_cell_mass"] = float(np.min(d[f"{key}_min_mass"]))
        res[f"{key}_min_cell_mass_t"] = float(t[np.argmin(d[f"{key}_min_mass"])])
        res[f"{key}_neg_share_next_to_port_mean"] = float(np.sum(d[f"{key}_neg_nb"][on]) / min(np.sum(neg[on]), -1e-30))
        res[f"{key}_n_neg_max"] = int(np.max(d[f"{key}_n_neg"]))
    # tank: relative to its water
    res["tank_neg_min_rel"] = res["tank_neg_min_ml"] / float(d["tank_V_mass"][0])
    paper = np.load(a.paper) if a.paper else None
    for x, vid in zip(READ, VIDEO):
        tt = t_first + x
        g = lambda k: float(np.interp(tt, t, d[k]))
        row = {"after_first_s": x, "t_s": tt, "video_ml": vid, "V_carafe_example_ml": g("V_carafe_log_ml"),
               "src_delivered_ml": g("carafe_src_ml"), "neg_ml": g("carafe_neg"), "exc_ml": g("carafe_exc"), "dens_ml": g("carafe_dens"),
               "V_phi_ml": g("carafe_V_phi"), "V_mass_ml": g("carafe_V_mass"), "total_ml": g("carafe_total_ml")}
        row["example_minus_src_ml"] = row["V_carafe_example_ml"] - row["src_delivered_ml"]
        row["example_minus_src_pct"] = 100 * row["example_minus_src_ml"] / row["src_delivered_ml"]
        row["neg_pct_of_example"] = 100 * row["neg_ml"] / row["V_carafe_example_ml"]
        # window over +-5 s around the reading: the negative mass fluctuates
        w = np.abs(t - tt) <= 5.0
        row["neg_window_min_ml"], row["neg_window_mean_ml"] = float(d["carafe_neg"][w].min()), float(d["carafe_neg"][w].mean())
        if paper is not None:
            row["paper_V_carafe_ml"] = float(np.interp(tt, paper["t"], paper["V_carafe"])) * 1e6
        res["readings"].append(row)
    if paper is not None:
        n = min(len(paper["t"]), len(L["t"]))
        res["max_abs_diff_V_carafe_vs_paper_ml"] = float(np.abs(paper["V_carafe"][:n] - L["V_carafe"][:n]).max()) * 1e6
        res["n_compared"] = n
    res["rebuilds"] = meta["rebuilds"]
    # around each rebuild: the lattice volume just before and just after (V_mass) and the negative mass just before
    for rb in res["rebuilds"]:
        # rb["t"] is the start of the control step that rebuilt: row i is the state just before it, row i + 1 after its step
        i = int(np.argmin(np.abs(t - rb["t"])))
        if i + 1 < len(t):
            rb["before"] = {k: float(d[f"carafe_{k}"][i]) for k in ("neg", "dens", "exc", "V_mass", "V_phi", "total_ml")}
            rb["after"] = {k: float(d[f"carafe_{k}"][i + 1]) for k in ("neg", "dens", "exc", "V_mass", "V_phi", "total_ml")}
            rb["src_before"], rb["src_after"] = float(d["carafe_src_ml"][i]), float(d["carafe_src_ml"][i + 1])
            rb["jump_lattice_minus_delivered_ml"] = (rb["after"]["total_ml"] - rb["before"]["total_ml"]) \
                - (rb["src_after"] - rb["src_before"])
    (run / "analysis.json").write_text(json.dumps(res, indent=1))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4), constrained_layout=True)
    blue = "#0000FF"
    ax[0].plot(t, d["carafe_neg"], color=blue, lw=0.8)
    ax[0].set_ylabel("carafe: sum of negative interface mass [mL]")
    ax[1].plot(t, d["carafe_min_mass"], color=blue, lw=0.8)
    ax[1].set_ylabel("carafe: most negative interface cell mass [lattice]")
    ax[2].plot(t, d["V_carafe_log_ml"] - d["carafe_src_ml"], color=blue, lw=1.0, label="example volume - delivered")
    ax[2].plot(t, -d["carafe_neg"], color="0.2", lw=0.8, ls="--", label="- negative interface mass")
    ax[2].plot(t, d["carafe_dens"], color="0.5", lw=0.8, ls=":", label="liquid compression (rho - 1)")
    ax[2].set_ylabel("[mL]")
    ax[2].legend(frameon=False, fontsize=9)
    for a_ in ax:
        a_.set_xlabel("time [s]")
        a_.grid(True, color="0.9", lw=0.6)
        for x in READ:
            a_.axvline(t_first + x, color="0.7", lw=0.6)
    fig.savefig(run / "port_check.png", dpi=120)
    print(json.dumps({k: v for k, v in res.items() if k != "rebuilds"}, indent=1))


if __name__ == "__main__":
    main()
