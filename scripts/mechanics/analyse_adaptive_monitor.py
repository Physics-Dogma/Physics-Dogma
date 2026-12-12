#!/usr/bin/env python
"""Statistics of monitor runs of the self-verifying dynamic ROM (src/grasp/adaptive_dynamic.py).

A monitor run is the pure ROM with the check of every step and, at every step, the FOM solving the same step from the
ROM's start state (``AdaptiveSettings(adapt=False, reference_local=True)``), so each record holds the decision bound
and the true local error of the outputs. Per regime (``free``, ``stick``, ``partial_slip``, ``slip``, ``onset``,
``release``, ``impact``, ``after_fallback``): number of steps, steps whose true local output error exceeds the
tolerance, steps whose bound exceeds it, violations (bound below the true error), and the effectivity
``bound / true error`` (min, 5 %, median, max) of the goal-oriented bound (decision) and of the energy bound.

    python scripts/mechanics/analyse_adaptive_monitor.py RUN.json [RUN.json ...] [--out summary.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _q(x):
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    if not x.size:
        return None
    return {"min": float(x.min()), "p5": float(np.percentile(x, 5)), "median": float(np.median(x)), "max": float(x.max()),
            "n": int(x.size)}


def analyse(d: dict) -> dict:
    recs = d["records"]
    summ = d.get("adaptive", {})
    faces = summ.get("faces")
    outs = summ.get("outputs")
    rows = []
    log = d.get("log") or {}
    ph_all = log.get("phase", []) if isinstance(log, dict) else []
    phases = ph_all[:len(recs)] if 0 <= len(ph_all) - len(recs) <= 1 and ph_all else None
    for ir, r in enumerate(recs):
        if "force_fom_local" not in r or not r.get("bound_F_f"):
            continue
        names = faces or list(r["force_rom"].keys())
        on = outs or [n for n in names if n != "support"]
        idx = [names.index(n) for n in on if n in names]
        err = [abs(r["force_rom"][names[k]] - r["force_fom_local"][names[k]]) for k in idx]
        bg = [r["bound_F_f"][k] for k in idx]
        be = [r["bound_F_energy_f"][k] for k in idx] if r.get("bound_F_energy_f") else [np.nan] * len(idx)
        fv = [float(np.linalg.norm(np.subtract(r["fvec_rom"][names[k]], r["fvec_fom_local"][names[k]]))) for k in idx] \
            if "fvec_rom" in r else [np.nan]
        mv = [float(np.linalg.norm(np.subtract(r["moment_rom"][names[k]], r["moment_fom_local"][names[k]]))) for k in idx] \
            if "moment_rom" in r else [np.nan]
        lin = [r["dF_lin_f"][k] for k in idx] if r.get("dF_lin_f") else [np.nan]
        lin1 = [r["dF_lin1_f"][k] for k in idx] if r.get("dF_lin1_f") else [np.nan]
        goal = [r["bound_F_goal_f"][k] for k in idx] if r.get("bound_F_goal_f") else [np.nan]
        rows.append({"regime": r.get("regime", "?"), "err": max(err), "bound": max(bg), "bound_E": max(be),
                     "lin": max(lin), "lin1": max(lin1), "goal": max(goal), "consistent": bool(r.get("consistent")),
                     "solves_fom": bool(r.get("solves_fom")),
                     "tol": r["tol_F"], "tol_M": r.get("tol_M", np.nan), "rigorous": bool(r.get("rigorous")),
                     "monotone": bool(r.get("monotone")), "ferr_vec": max(fv), "merr": max(mv),
                     "bound_Ft": max([r["bound_Ft_f"][k] for k in idx]) if r.get("bound_Ft_f") else np.nan,
                     "bound_M": max([r["bound_M_f"][k] for k in idx]) if r.get("bound_M_f") else np.nan,
                     "fom_sub": r.get("fom_local_substeps", 1), "sub": r.get("substeps", 1),
                     "deform_err": abs(r.get("deformation_rom", np.nan) - r.get("deformation_fom_local", np.nan)),
                     "check_s": r.get("check_s", np.nan), "phase": phases[ir] if phases is not None else "?",
                     "scores": {"rho_f": r.get("rho_f", np.nan), "rho_f_n": r.get("rho_f_n", np.nan),
                                "rho_f_t": r.get("rho_f_t", np.nan), "slip_frac": max(r.get("slip_frac_f", [0.0]) or [0.0]),
                                "ft_ratio": max(r.get("ft_ratio_f", [0.0]) or [0.0]), "speed": r.get("speed", np.nan),
                                "specific_force": r.get("specific_force", np.nan),
                                "set_change": float(bool(r.get("onset")) or bool(r.get("release"))),
                                "n_uncertain": r.get("n_unc", np.nan), "bound_goal": r.get("bound_F", np.nan),
                                "bound_energy": r.get("bound_F_energy", np.nan)}})
    out = {"n_steps": len(rows)}
    regimes = sorted({x["regime"] for x in rows})
    phases_ = sorted({x["phase"] for x in rows if x["phase"] != "?"})
    groups = [("all", lambda x: True)] + [(g, (lambda g: lambda x: x["regime"] == g)(g)) for g in regimes] \
        + [("phase:" + g, (lambda g: lambda x: x["phase"] == g)(g)) for g in phases_]
    # ROC / AUC of each trigger score against "true local error > tolerance" (Mann-Whitney U / (n+ n-))
    lab = np.array([x["err"] > x["tol"] for x in rows])
    auc = {}
    if rows and 0 < lab.sum() < lab.size:
        for key in rows[0]["scores"]:
            s = np.array([x["scores"][key] for x in rows], float)
            ok = np.isfinite(s)
            if ok.sum() < 2 or not (0 < lab[ok].sum() < ok.sum()):
                continue
            from scipy.stats import rankdata

            rk = rankdata(s[ok])
            npos, nneg = int(lab[ok].sum()), int((~lab[ok]).sum())
            auc[key] = float((rk[lab[ok]].sum() - npos * (npos + 1) / 2) / (npos * nneg))
    out["trigger_auc"] = auc
    out["n_truly_over_tol"] = int(lab.sum())
    for reg, pick in groups:
        sel = [x for x in rows if pick(x)]
        if not sel:
            continue
        tiny = lambda x: max(1e-12, 1e-9 * x["tol"])
        out[reg] = {
            "steps": len(sel),
            "truly_over_tol": int(sum(x["err"] > x["tol"] for x in sel)),
            "bound_over_tol": int(sum(x["bound"] > x["tol"] for x in sel)),
            "energy_bound_over_tol": int(sum(x["bound_E"] > x["tol"] for x in sel)),
            "bound_ok_but_truly_bad": int(sum(x["bound"] <= x["tol"] < x["err"] for x in sel)),
            "violations_goal": int(sum(x["bound"] < x["err"] * (1 - 1e-9) for x in sel)),
            "violations_goal_rigorous": int(sum(x["rigorous"] and x["bound"] < x["err"] * (1 - 1e-6) for x in sel)),
            "violations_energy": int(sum(x["bound_E"] < x["err"] * (1 - 1e-9) for x in sel)),
            "rigorous_steps": int(sum(x["rigorous"] for x in sel)),
            "effectivity_goal": _q([x["bound"] / x["err"] for x in sel if x["err"] > tiny(x)]),
            "effectivity_energy": _q([x["bound_E"] / x["err"] for x in sel if x["err"] > tiny(x)]),
            "effectivity_lin": _q([x["lin"] / x["err"] for x in sel if x["err"] > tiny(x)]),
            "effectivity_lin1": _q([x["lin1"] / x["err"] for x in sel if x["err"] > tiny(x)]),
            "effectivity_goal_bound": _q([x["goal"] / x["err"] for x in sel if x["err"] > tiny(x)]),
            "lin_over_tol": int(sum(x["lin"] > x["tol"] for x in sel)),
            "lin1_over_tol": int(sum(x["lin1"] > x["tol"] for x in sel)),
            "missed_lin": int(sum(x["lin"] <= x["tol"] < x["err"] for x in sel)),
            "missed_lin1": int(sum(x["lin1"] <= x["tol"] < x["err"] for x in sel)),
            "missed_lin_consistent": int(sum(x["consistent"] and x["lin"] <= x["tol"] < x["err"] for x in sel)),
            "consistent_steps": int(sum(x["consistent"] for x in sel)),
            "solves_fom_steps": int(sum(x["solves_fom"] for x in sel)),
            "solves_fom_rel_dev": _q([abs(x["lin"] - x["err"]) / max(x["err"], 1e-12) for x in sel if x["solves_fom"] and x["err"] > tiny(x)]),
            "true_error_N": _q([x["err"] for x in sel]),
            "bound_goal_N": _q([x["bound"] for x in sel]),
            "force_vector_error_N": _q([x["ferr_vec"] for x in sel]),
            "moment_error_Nm": _q([x["merr"] for x in sel]),
            "moment_over_tol": int(sum(x["merr"] > x["tol_M"] for x in sel if np.isfinite(x["merr"]))),
            "force_vector_over_tol": int(sum(x["ferr_vec"] > x["tol"] for x in sel if np.isfinite(x["ferr_vec"]))),
            "deformation_error_m": _q([x["deform_err"] for x in sel]),
            "check_ms": _q([1e3 * x["check_s"] for x in sel]),
        }
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    res = {}
    for f in a.runs:
        d = json.loads(Path(f).read_text())
        res[Path(f).name] = analyse(d)
        s = res[Path(f).name]
        print(f"== {Path(f).name}: {s['n_steps']} steps with a reference")
        print("  trigger AUC:", {k: round(v, 3) for k, v in s.get("trigger_auc", {}).items()})
        for reg, v in s.items():
            if not isinstance(v, dict) or "steps" not in v:
                continue
            eg, ee = v["effectivity_goal"], v["effectivity_energy"]
            fmt = lambda q: "-" if q is None else f"{q['min']:.3g}/{q['p5']:.3g}/{q['median']:.3g}/{q['max']:.3g}"
            print(f"  {reg:15s} steps {v['steps']:5d}  truly>tol {v['truly_over_tol']:4d}  goal>tol {v['bound_over_tol']:4d}"
                  f"  energy>tol {v['energy_bound_over_tol']:4d}  missed {v['bound_ok_but_truly_bad']:3d}"
                  f"  viol g/e {v['violations_goal']}/{v['violations_energy']} (rig {v['violations_goal_rigorous']} of "
                  f"{v['rigorous_steps']})  eff goal {fmt(eg)}  eff energy {fmt(ee)}")
            print(f"  {'':15s} lin: >tol {v['lin_over_tol']} missed {v['missed_lin']} (consistent {v['missed_lin_consistent']}) eff {fmt(v['effectivity_lin'])} | lin1: >tol {v['lin1_over_tol']} missed {v['missed_lin1']} eff {fmt(v['effectivity_lin1'])} | consistent {v['consistent_steps']} solves_fom {v['solves_fom_steps']} | check ms {fmt(v['check_ms'])}")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
