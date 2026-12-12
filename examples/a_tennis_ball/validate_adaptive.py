#!/usr/bin/env python
"""Validation of the self-verifying ROM of the tennis ball (src/grasp/adaptive_dynamic.py) against the full model.

One drop is run four ways, all with the same control step, integrator and FEM contact:

* ``fom``: the full linear model (27 783 DOF);
* ``rom``: the pure ROM (40 POD modes), no check;
* ``monitor``: the ROM with the check of every step and, at every step, the full model solving the same step from the
  ROM's start state (the true local error of the floor force: effectivity of the bound, violations); no fallback;
* ``adaptive``: the self-verifying ROM of the example (check, full-model fallback, basis update).

    python examples/a_tennis_ball/validate_adaptive.py --case default --mode fom
    python examples/a_tennis_ball/validate_adaptive.py --case tilt --mode adaptive
    python examples/a_tennis_ball/validate_adaptive.py --report        # tables and figures from the saved runs

Results: results/validation/adaptive_rom/tennis_ball/<case>_<mode>.json, figures in the same folder.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

OUT = ROOT / "results" / "validation" / "adaptive_rom" / "tennis_ball"
# the default drop of the example and a second drop that is no training case of the basis: lower and tilted 15 degrees about
# x (the training has tilts of 5, 12, 22 degrees at 4 m/s only; this one meets the floor at 4.4 m/s, tilted, then bounces)
CASES = {"default": {"height": 1.80, "tilt": None, "impacts": 5},
         "tilt": {"height": 1.00, "tilt": ("x", 15.0), "impacts": 3}}
MODES = ("fom", "rom", "monitor", "adaptive")


def make(mode: str, s: dict):
    from ball_linear import adaptive_settings

    import tennis_ball as tb

    ad = None
    if mode in ("monitor", "adaptive"):
        ad = adaptive_settings(adapt=mode == "adaptive", reference_local=mode == "monitor")
    return tb.BallDynamic(s["E"], s["beta"], n=s["n"], n_layers=s["layers"], dt=s["dt"], rho_inf=s["rho_inf"],
                          penalty_alpha=tb.PEN, impact_substeps=tb.SUBS, rom=None if mode == "fom" else s["r"],
                          adaptive=ad)


def run(case: str, mode: str, tag: str = "") -> dict:
    import tennis_ball as tb
    from linear_drop import LinearDrop

    c = CASES[case]
    s = tb.settings(tb.parse_args([]))   # the ROM settings of the example (dt 1 ms), also for the full model
    t0 = time.perf_counter()
    obj = make(mode, s)
    drop = LinearDrop(obj, c["height"], record=False, tilt=c["tilt"])
    setup = time.perf_counter() - t0
    load0 = os.getloadavg()
    drop.run(c["impacts"], progress=lambda r: print(f"\r  {case} {mode}: t = {r.t:6.3f} s, impacts {len(r.impacts)}", end="",
                                                    flush=True))
    print()
    ad = getattr(obj, "_adaptive", None)
    T = drop.flight_times()
    out = {"case": case, "mode": mode, "settings": {k: v for k, v in s.items() if k != "cal"}, "drop": c,
           "dof": int(obj.solid.n_dof) if mode == "fom" else int(obj.B.shape[1]), "setup_s": setup,
           "steps": drop.steps, "sim_time_s": drop.t, "wall_s": drop.wall_step, "rtf": drop.t / drop.wall_step,
           "load_avg_start": load0, "load_avg_end": os.getloadavg(), "threads": os.environ.get("FEM_NATIVE_THREADS"),
           "impacts": drop.impacts, "flight_times_s": T, "bounce_height_cm_from_T": [100 * 9.81 * t * t / 8 for t in T],
           "bounce_height_cm_com": [100 * im["v_out"] ** 2 / (2 * 9.81) for im in drop.impacts],
           "max_rot_deg": drop.max_rot, "restitution_log": obj.restitution_log,
           "series": {"t": drop.t_series, "F": drop.F_series, "zc": drop.zc_series, "vc": drop.vc_series}}
    if ad is not None:
        out["adaptive"] = ad.summary()
        out["records"] = ad.records
        out["tol_rel"] = ad.s.force_tol_rel
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{case}_{mode}{'_' + tag if tag else ''}.json").write_text(json.dumps(out, default=float))
    print(f"{case} {mode}: {drop.steps} steps, rtf {out['rtf']:.3f}, load {load0[0]:.1f}, "
          + (json.dumps(out.get("adaptive")) if ad is not None else ""), flush=True)
    return out


# ------------------------------------------------------------------ report
def _load(case, mode):
    f = OUT / f"{case}_{mode}.json"
    return json.loads(f.read_text()) if f.exists() else None


def _errors(d, ref) -> dict:
    """Errors of a run against the full model: per impact (peak force, contact time, effective rebound ratio,
    bounce height from the flight time) and over the whole floor-force series (same time axis: same dt)."""
    n = min(len(d["impacts"]), len(ref["impacts"]))
    a, b = d["impacts"][:n], ref["impacts"][:n]
    Fa, Fb = np.asarray(d["series"]["F"]), np.asarray(ref["series"]["F"])
    m = min(Fa.size, Fb.size)
    za, zb = np.asarray(d["series"]["zc"])[:m], np.asarray(ref["series"]["zc"])[:m]
    nT = min(len(d["flight_times_s"]), len(ref["flight_times_s"]))
    return {"peak_force_rel": [x["peak"] / y["peak"] - 1 for x, y in zip(a, b)],
            "contact_time_ms": [1e3 * ((x["t_leave"] - x["t_touch"]) - (y["t_leave"] - y["t_touch"])) for x, y in zip(a, b)],
            "e": [x["e"] - y["e"] for x, y in zip(a, b)],
            "bounce_height_cm": [d["bounce_height_cm_from_T"][k] - ref["bounce_height_cm_from_T"][k] for k in range(nT)],
            "force_series_max_abs_N": float(np.abs(Fa[:m] - Fb[:m]).max()),
            "force_series_max_rel_peak": float(np.abs(Fa[:m] - Fb[:m]).max() / max(Fb.max(), 1e-300)),
            "com_height_max_mm": float(1e3 * np.abs(za - zb).max())}


def _monitor_stats(d) -> dict:
    """Effectivity of the output bound and violations from the monitor run (true local error from the full model)."""
    rows = []
    for r in d["records"]:
        if "force_fom_local" not in r:
            continue
        err = abs(r["force_rom"].get("floor", 0.0) - r["force_fom_local"].get("floor", 0.0))
        rows.append((r["bound_F"], err, r["tol_F"], r["monotone"], r["substeps"]))
    B = np.array([x[0] for x in rows])
    E = np.array([x[1] for x in rows])
    tol = np.array([x[2] for x in rows])
    mono = np.array([x[3] for x in rows])
    act = B > 0
    contact = E > 1e-9
    eff = B[contact] / E[contact]
    return {"steps": len(rows), "steps_with_candidates": int(act.sum()), "steps_with_force_error": int(contact.sum()),
            "violations": int((E > B * (1 + 1e-9) + 1e-12).sum()),
            "violations_monotone_steps": int(((E > B * (1 + 1e-9) + 1e-12) & mono).sum()),
            "monotone_steps_with_candidates": int((mono & act).sum()),
            "effectivity_min": float(eff.min()) if eff.size else None,
            "effectivity_median": float(np.median(eff)) if eff.size else None,
            "effectivity_max": float(eff.max()) if eff.size else None,
            "true_error_above_tol": int((E > tol).sum()), "bound_above_tol": int((B > tol).sum()),
            "true_error_max_N": float(E.max()), "bound_max_N": float(B.max())}


def report() -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": False})
    STY = {"fom": dict(color="#000000", ls="-", lw=1.6, label="full model (FOM)"),
           "rom": dict(color="#C62828", ls="--", lw=1.4, label="pure ROM"),
           "adaptive": dict(color="#0000FF", ls="-", lw=1.2, label="self-verifying ROM")}
    out = {}
    for case in CASES:
        ref = _load(case, "fom")
        if ref is None:
            continue
        res = {"fom": {"rtf": ref["rtf"], "wall_s": ref["wall_s"], "sim_time_s": ref["sim_time_s"], "dof": ref["dof"],
                       "load_avg": ref["load_avg_start"][0], "impacts": [{k: im[k] for k in ("v_in", "peak", "e")}
                                                                          for im in ref["impacts"]],
                       "contact_ms": [1e3 * (im["t_leave"] - im["t_touch"]) for im in ref["impacts"]],
                       "bounce_height_cm_from_T": ref["bounce_height_cm_from_T"]}}
        for mode in ("rom", "monitor", "adaptive"):
            d = _load(case, mode)
            if d is None:
                continue
            r = {"rtf": d["rtf"], "wall_s": d["wall_s"], "load_avg": d["load_avg_start"][0], "errors": _errors(d, ref)}
            if "adaptive" in d:
                a = d["adaptive"]
                r.update({"fom_calls": a["fom_calls"], "steps": a["steps"], "r_final": a["r_final"],
                          "r_offline": a["r_offline"], "check_s": a["check_s"], "fom_s": a["fom_s"],
                          "update_s": a["update_s"], "python_reruns": a["python_reruns"],
                          "fom_call_steps": [k for k, x in enumerate(d["records"]) if x["fom_called"]],
                          "steps_rejected": int(sum(1 for x in d["records"] if not x["accept"])),
                          "steps_monotone": int(sum(1 for x in d["records"] if x["monotone"]))})
            if mode == "monitor":
                r["bound"] = _monitor_stats(d)
            res[mode] = r
        out[case] = res
        # figure: floor force of the first impact and the error of the floor force over the run
        runs = {m: _load(case, m) for m in ("fom", "rom", "adaptive")}
        fig, ax = plt.subplots(1, 3, figsize=(14, 4.0), constrained_layout=True)
        im0 = ref["impacts"][0]
        for m, d in runs.items():
            if d is None:
                continue
            t, F = np.asarray(d["series"]["t"]), np.asarray(d["series"]["F"])
            w = (t >= im0["t_touch"] - 3e-3) & (t <= im0["t_leave"] + 3e-3)
            ax[0].plot(1e3 * (t[w] - im0["t_touch"]), F[w], **STY[m])
        ax[0].set_xlabel("time from the first touch [ms]")
        ax[0].set_ylabel("floor force [N]")
        ax[0].legend(frameon=False)
        Fr = np.asarray(ref["series"]["F"])
        tr = np.asarray(ref["series"]["t"])
        for m in ("rom", "adaptive"):
            d = runs[m]
            if d is None:
                continue
            F = np.asarray(d["series"]["F"])
            n = min(F.size, Fr.size)
            ax[1].plot(tr[:n], np.abs(F[:n] - Fr[:n]) / Fr.max() * 100, **{**STY[m], "lw": 1.0})
        ax[1].set_xlabel("time since release [s]")
        ax[1].set_ylabel("floor force error [% of the peak force]")
        mon = _load(case, "monitor")
        if mon is not None:
            B, E = [], []
            for x in mon["records"]:
                e = abs(x["force_rom"].get("floor", 0.0) - x["force_fom_local"].get("floor", 0.0))
                if e > 1e-9:
                    B.append(x["bound_F"])
                    E.append(e)
            ax[2].loglog(E, B, "o", color="#0000FF", ms=3, mfc="none", label="steps with a floor force")
            lim = [min(E + B), max(E + B)]
            ax[2].plot(lim, lim, color="#000000", lw=0.8, label="bound = true error")
            tol = mon["records"][0]["tol_F"]
            ax[2].set_xlabel("true local error of the floor force [N]")
            ax[2].set_ylabel("bound of the floor force error [N]")
            ax[2].legend(frameon=False)
        fig.savefig(OUT / f"{case}.png", dpi=140)
        plt.close(fig)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--case", default="default", choices=list(CASES))
    p.add_argument("--mode", default="adaptive", choices=MODES)
    p.add_argument("--tag", default="", help="suffix of the result file (keeps earlier runs)")
    p.add_argument("--report", action="store_true")
    a = p.parse_args(argv)
    if a.report:
        return report()
    return run(a.case, a.mode, a.tag)


if __name__ == "__main__":
    main()
