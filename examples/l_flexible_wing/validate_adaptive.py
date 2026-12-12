#!/usr/bin/env python
"""Validation of the self-verifying modal wing (src/aero/flexwing/adaptive.py) against the full FE beam.

    python examples/l_flexible_wing/validate_adaptive.py --stage run      # flight runs (full FE, pure ROM, adaptive ROM), cached
    python examples/l_flexible_wing/validate_adaptive.py --stage report   # errors, bound check, figures, summary.json

Runs (the example's flight: cruise, two 1-cosine gusts, 360 deg turn at 40 deg bank, Dryden turbulence, dive, 2 g pull-up,
glide; turbulence light (default), moderate and severe):

* ``full``: the full FE beam coupled with the rigid body and the lattice (the reference);
* ``rom``: the pure modal ROM (6 clamped modes per half);
* ``ad_<tol>``: the adaptive ROM with the accepted error ``tol`` (fraction of the 1 g trim root bending moment and tip
  deflection);
* ``ref_ad`` / ``ref_rom``: the adaptive / pure ROM with the full FE beam integrated alongside under the ROM's own load
  sequence (structural subproblem): the true error the rigorous bound and the estimate refer to.

Output: ``results/validation/adaptive_rom/flexible_wing/`` (``cache/*.npz``, ``summary.json``, figures).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "validation" / "adaptive_rom" / "flexible_wing"
CACHE = OUT / "cache"

FOM_C, ROM_C, AD_C = "#000000", "#C62828", "#0000FF"


def run_one(kind: str, tol: float | None, turb: str, reference: bool = False) -> dict:
    from src.aero.flexwing.adaptive import AdaptiveSettings
    from src.aero.flexwing.scene import FlexWingSim

    if kind == "full":
        sim = FlexWingSim(n_modes=None, turbulence=turb)
    elif kind == "rom" and not reference:
        sim = FlexWingSim(turbulence=turb)
    else:
        sim = FlexWingSim(turbulence=turb, adaptive=AdaptiveSettings(
            fallback=(kind == "ad"), reference=reference, tol_root_moment=tol or 0.0025, tol_tip=tol or 0.0025))
    t0 = time.perf_counter()
    sim.run(t_max=60.0)
    wall = time.perf_counter() - t0
    A = sim.arrays()
    w = sim.cfg.wing
    # root bending moment and tip deflection of both halves from the logged elastic state
    full_log = kind == "full" or sim.adaptive
    if full_log:
        from src.aero.flexwing.structure import ElasticWing
        wf = w if w.full else ElasticWing(w.beams, w.frames, n_modes=None, zeta=w.zeta)
    else:
        wf = w
    eta = A["eta"]
    root = np.array([[wf.root_moment(h, e)[0] for h in range(2)] for e in eta])
    tip = np.array([[wf.tip(h, e)[0] for h in range(2)] for e in eta])
    res = {"kind": kind, "tol": tol, "turbulence": turb, "reference": reference, "wall_s": wall,
           "physics_wall_s": sim.physics_wall, "sim_s": sim.t, "rtf_physics": sim.t / sim.physics_wall,
           "failed": sim.failed, "loadavg": list(os.getloadavg()), "steps": sim.ac.steps,
           "M_ref_Nm": sim.trim0["root_bending_moment_Nm"], "tip_ref_m": abs(sim.trim0["tip_deflection_m"])}
    arrays = {"t": A["t"], "root": root, "tip": tip, "phase": np.array(A["phase"], dtype="U12"), "p": A["p"],
              "n": A["n"], "V": A["V"]}
    if sim.adaptive:
        res.update(sim.ac.summary())
        res["events"] = sim.ac.events
        res["indicator_us_per_step"] = 1e6 * sim.ac.indicator_wall / max(sim.ac.steps, 1)
        for k, v in sim.ac.log.items():
            arrays["ad_" + k] = v
    return res, arrays


def stage_run(args) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    jobs = []
    for turb in args.turbulence:
        jobs += [("full", None, turb, False), ("rom", None, turb, False)]
        jobs += [("ad", tol, turb, False) for tol in args.tol]
    jobs += [("ad", 0.0025, "light", True), ("rom", None, "light", True)]
    for kind, tol, turb, ref in jobs:
        tag = f"{'ref_' if ref else ''}{kind}{'' if tol is None else f'_{tol:g}'}_{turb}"
        f = CACHE / f"{tag}.npz"
        if f.exists() and not args.force:
            print("cached", tag)
            continue
        res, arrays = run_one(kind, tol, turb, ref)
        np.savez_compressed(f, **arrays)
        (CACHE / f"{tag}.json").write_text(json.dumps(res, indent=1, default=float))
        print(tag, {k: res[k] for k in ("rtf_physics", "failed", "loadavg")},
              {k: res.get(k) for k in ("fom_steps", "sizes", "indicator_us_per_step")}, flush=True)


# ------------------------------------------------------------------------------------------------ report
def _load(tag):
    f = CACHE / f"{tag}.npz"
    if not f.exists():
        return None, None
    return dict(np.load(f)), json.loads((CACHE / f"{tag}.json").read_text())


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _phase_errors(ref, other, M_ref, tip_ref):
    """Max error of the root bending moment and tip deflection (both halves) per flight phase, relative to the 1 g trim."""
    n = min(len(ref["t"]), len(other["t"]))
    out = {}
    ph = ref["phase"][:n]
    eM = np.abs(other["root"][:n] - ref["root"][:n]).max(axis=1) / M_ref
    eT = np.abs(other["tip"][:n] - ref["tip"][:n]).max(axis=1) / tip_ref
    for name in list(dict.fromkeys(ph)):
        m = ph == name
        out[name] = {"root_moment_err_max": float(eM[m].max()), "tip_err_max": float(eT[m].max())}
    late = ref["t"][:n] > 1.0   # after the start transient (each model starts from its own static trim)
    out["after_1s"] = {"root_moment_err_max": float(eM[late].max()), "tip_err_max": float(eT[late].max())}
    out["all"] = {"root_moment_err_max": float(eM.max()), "tip_err_max": float(eT.max()),
                  "root_moment_err_rms": float(np.sqrt(np.mean(eM ** 2))), "tip_err_rms": float(np.sqrt(np.mean(eT ** 2)))}
    return out, eM, eT


def stage_report(args) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    summary = {"runs": {}, "errors_vs_full_fe": {}, "bound_check": {}}
    for turb in args.turbulence:
        F, jF = _load(f"full_{turb}")
        if F is None:
            continue
        M_ref, tip_ref = jF["M_ref_Nm"], jF["tip_ref_m"]     # 1 g trim of the full FE beam
        summary["runs"][f"full_{turb}"] = jF
        curves = {}
        for tag in [f"rom_{turb}"] + [f"ad_{t:g}_{turb}" for t in args.tol]:
            X, jX = _load(tag)
            if X is None:
                continue
            summary["runs"][tag] = {k: v for k, v in jX.items() if k != "events"}
            summary["runs"][tag]["n_events"] = len(jX.get("events", []))
            e, eM, eT = _phase_errors(F, X, M_ref, tip_ref)
            summary["errors_vs_full_fe"][tag] = e
            curves[tag] = (X, eM, eT)
        # figure: root bending moment and its error, full / pure / adaptive
        tag_ad = f"ad_0.0025_{turb}"
        if f"rom_{turb}" in curves and tag_ad in curves:
            fig, ax = plt.subplots(3, 1, figsize=(9, 8.5), sharex=True, constrained_layout=True)
            X, eM, eT = curves[f"rom_{turb}"]
            Y, fM, fT = curves[tag_ad]
            ax[0].plot(F["t"], F["root"][:, 0], color=FOM_C, lw=1.1, label="full FE beam")
            ax[0].plot(X["t"], X["root"][:, 0], color=ROM_C, lw=1.0, ls="--", label="pure modal ROM (6 + 6 modes)")
            ax[0].plot(Y["t"], Y["root"][:, 0], color=AD_C, lw=0.9, label="adaptive ROM")
            ax[0].set_ylabel("left root bending moment [N m]")
            ax[0].legend(frameon=False, fontsize=9, loc="lower left")
            ax[1].plot(X["t"][:len(eM)], 100 * eM, color=ROM_C, lw=0.9, ls="--", label="pure modal ROM")
            ax[1].plot(Y["t"][:len(fM)], 100 * fM, color=AD_C, lw=0.9, label="adaptive ROM")
            ax[1].axhline(0.25, color="0.6", lw=0.8, ls=":")
            ax[1].set_ylabel("root moment error [% of 1 g]")
            ax[1].set_yscale("log")
            ax[1].legend(frameon=False, fontsize=9)
            ax[2].plot(Y["ad_t"], Y["ad_r0"], color=AD_C, lw=1.2, label="left half")
            ax[2].plot(Y["ad_t"], Y["ad_r1"], color=AD_C, lw=1.0, ls=":", label="right half")
            fb = Y["ad_fallback"].astype(bool)
            ax[2].plot(Y["ad_t"][fb], Y["ad_r0"][fb], "o", color=FOM_C, ms=3, label="full FE step (fallback)")
            ax[2].set_ylabel("basis size per half")
            ax[2].legend(frameon=False, fontsize=9, loc="lower right")
            ax[2].set_xlabel("time [s]")
            ph = F["phase"]
            for a in ax:
                _style(a)
                for i in range(1, len(ph)):
                    if ph[i] != ph[i - 1]:
                        a.axvline(F["t"][i], color="0.85", lw=0.7, zorder=0)
            for i in [0] + [i for i in range(1, len(ph)) if ph[i] != ph[i - 1]]:
                ax[0].text(F["t"][i], ax[0].get_ylim()[1], f" {ph[i]}", fontsize=8, color="0.45", va="top")
            fig.savefig(OUT / f"root_moment_{turb}.png", dpi=150)
            plt.close(fig)
    # bound check: structural subproblem under the ROM's own loads
    for tag in ("ref_ad_0.0025_light", "ref_rom_light"):
        X, jX = _load(tag)
        if X is None:
            continue
        t = X["ad_t"]
        late = t > 0.2
        rec = {"ref_root_max_Nm": float(X["ad_ref_root"].max()), "ref_tip_max_m": float(X["ad_ref_tip"].max()),
               "ref_H_max": float(X["ad_ref_H"].max()),
               "bound_H_final": float(X["ad_bound_H"][-1]), "bound_root_final_Nm": float(X["ad_bound_root"][-1]),
               "bound_holds_H": bool(np.all(X["ad_bound_H"] >= X["ad_ref_H"])),
               "bound_holds_root": bool(np.all(X["ad_bound_root"] >= X["ad_ref_root"])),
               "bound_holds_tip": bool(np.all(X["ad_bound_tip"] >= X["ad_ref_tip"])),
               "bound_effectivity_H_min": float(np.min(X["ad_bound_H"][late] / np.maximum(X["ad_ref_H"][late], 1e-300))),
               "bound_effectivity_H_final": float(X["ad_bound_H"][-1] / max(X["ad_ref_H"][-1], 1e-300))}
        for out_ in ("root", "tip"):
            ref, est = X[f"ad_ref_{out_}"], X[f"ad_est_{out_}"]
            big = late & (ref > 1e-3 * ref.max())
            eff = est[big] / ref[big]
            rec[f"estimate_effectivity_{out_}"] = {"min": float(eff.min()), "p5": float(np.percentile(eff, 5)),
                                                    "median": float(np.median(eff)), "p95": float(np.percentile(eff, 95)),
                                                    "max": float(eff.max()),
                                                    "underestimate_fraction": float(np.mean(eff < 1.0))}
            loc = X[f"ad_local_{out_}"]
            rec[f"local_over_true_{out_}_median"] = float(np.median(loc[big] / ref[big]))
        summary["bound_check"][tag] = rec
        fig, ax = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True, constrained_layout=True)
        M = jX["M_ref_Nm"]
        ax[0].plot(t, 100 * X["ad_ref_root"] / M, color=FOM_C, lw=1.0, label="true error (full FE beam under the same loads)")
        ax[0].plot(t, 100 * X["ad_est_root"] / M, color=AD_C, lw=0.8, ls="--", label="quasi-static estimate l K^-1 r")
        ax[0].plot(t, 100 * X["ad_local_root"] / M, color="0.65", lw=0.8, label="exact one-step error")
        ax[0].plot(t, 100 * X["ad_bound_root"] / M, color="0.3", lw=1.0, ls="-.", label="rigorous global bound")
        ax[0].set_yscale("log")
        ax[0].set_ylabel("root moment error [% of 1 g]")
        ax[0].legend(frameon=False, fontsize=8, loc="lower right")
        ax[1].plot(t, X["ad_ref_H"], color=FOM_C, lw=1.0, label="true energy-norm error")
        ax[1].plot(t, X["ad_bound_H"], color="0.3", lw=1.0, ls="-.", label="rigorous bound sum ||r_k-1 + r_k||_A^-1")
        ax[1].set_yscale("log")
        ax[1].set_ylabel("energy-norm error [J^0.5]")
        ax[1].set_xlabel("time [s]")
        ax[1].legend(frameon=False, fontsize=8, loc="center right")
        for a in ax:
            _style(a)
        fig.savefig(OUT / f"bound_check_{tag.replace('ref_', '').replace('_light', '')}.png", dpi=150)
        plt.close(fig)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps(summary["bound_check"], indent=1, default=float))
    for tag, e in summary["errors_vs_full_fe"].items():
        print(f"{tag:22s} root max {100 * e['all']['root_moment_err_max']:.3f} %  after 1 s {100 * e['after_1s']['root_moment_err_max']:.3f} %"
              f"  rms {100 * e['all']['root_moment_err_rms']:.3f} %   tip max {100 * e['all']['tip_err_max']:.3f} %"
              f"  after 1 s {100 * e['after_1s']['tip_err_max']:.3f} %  | " + " ".join(
                  f"{k} {100 * v['root_moment_err_max']:.2f}" for k, v in e.items() if k not in ("all", "after_1s")))
    for tag, r in summary["runs"].items():
        print(tag, "rtf %.2f" % r["rtf_physics"], "load %.1f" % r["loadavg"][0], "fom", r.get("fom_steps"),
              "sizes", r.get("sizes"), "ind us", r.get("indicator_us_per_step"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["run", "report"], required=True)
    p.add_argument("--turbulence", nargs="+", default=["light", "moderate", "severe"])
    p.add_argument("--tol", nargs="+", type=float, default=[0.0025, 0.01])
    p.add_argument("--force", action="store_true", help="re-run cached runs")
    args = p.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    {"run": stage_run, "report": stage_report}[args.stage](args)


if __name__ == "__main__":
    main()
