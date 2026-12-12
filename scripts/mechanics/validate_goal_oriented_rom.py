#!/usr/bin/env python
"""Goal-oriented self-verifying POD + ECSW reduced model of the squeezed object: validation.

What is validated (src/nonlinear/adaptive_rom.py, src/nonlinear/dwr.py):

* the dual-weighted-residual estimate of the grip force and centre-of-pressure errors of every reduced
  load step (src/nonlinear/dwr.py), against the true error: effectivity distribution and failure rate,
  on several objects, materials and meshes, with and without friction;
* the adaptive ROM with the goal-oriented threshold (2 % of the grip force, 2 % of the contact patch
  radius for the centre of pressure; reasons in results/validation/adaptive_rom/quasi_static_nonlinear.md),
  against the pure ROM and the full model (FOM);
* the friction history transfer between the reduced and the full contact at every fallback;
* the costs: indicator and estimate every step, warm-started NNLS of the ECSW update (with the cold
  NNLS on the same matrix for comparison), cached element forces of the training snapshots, bounded
  basis (Brand truncation / compression) and training set.

True errors: frictionless squeezes are path independent (hyperelastic solid, frictionless penalty),
so the true state of a reduced step is the full reference solution at the same load factor. With
friction the step depends on the committed anchors, so the true state of a reduced step is a
"shadow" full solve of the same step from the friction history the reduced model had committed
(validation only, not timed); the error against the full reference path (its own history) is
reported as the global error.

    python scripts/mechanics/validate_goal_oriented_rom.py --stage run [--configs S4 S6 ...]
    python scripts/mechanics/validate_goal_oriented_rom.py --stage costs
    python scripts/mechanics/validate_goal_oriented_rom.py --stage report

Output: results/validation/adaptive_rom/quasi_static/ (cache/, runs/*.json, summary.json, figures).
Threads: OMP_NUM_THREADS=4 (shared machine).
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

from src.nonlinear.adaptive_rom import AdaptiveROM, ECSWReducedStatic, IncrementalPOD, StaticFullOrder  # noqa: E402
from src.nonlinear.contact import PenaltyContact  # noqa: E402
from src.nonlinear.dwr import GoalOrientedEstimator, plate_outputs  # noqa: E402
from src.nonlinear.hyperelastic import FOAM, RUBBER, SILICONE  # noqa: E402
from src.nonlinear.mesher import make_object_mesh  # noqa: E402
from src.nonlinear.rom import candidate_faces, ecsw_reduce  # noqa: E402
from src.nonlinear.scenarios import SqueezeCase, plate_pair  # noqa: E402

OUT = ROOT / "results" / "validation" / "adaptive_rom" / "quasi_static"
CACHE = OUT / "cache"
RUNS = OUT / "runs"

# ---------------------------------------------------------------- parameters (reasons in quasi_static_nonlinear.md)
MATERIALS = {"silicone": SILICONE, "rubber": RUBBER, "foam": FOAM}
CONFIGS = {
    # name: object, mesh, material, Coulomb coefficient, squeeze direction
    "S4": {"shape": "sphere", "mesh": {"radius": 0.012, "n_diam": 4}, "material": "silicone", "mu": 0.0, "dir": [0, 0, 1]},
    "S6": {"shape": "sphere", "mesh": {"radius": 0.012, "n_diam": 6}, "material": "silicone", "mu": 0.0, "dir": [0, 0, 1]},
    "S8": {"shape": "sphere", "mesh": {"radius": 0.012, "n_diam": 8}, "material": "silicone", "mu": 0.0, "dir": [0, 0, 1]},
    "C6": {"shape": "cylinder", "mesh": {"radius": 0.012, "length": 0.030, "n_diam": 6, "n_len": 6}, "material": "rubber",
           "mu": 0.0, "dir": [1, 0, 0]},
    "B4": {"shape": "box", "mesh": {"size": [0.030, 0.024, 0.020], "n": [6, 5, 4]}, "material": "foam", "mu": 0.0, "dir": [0, 0, 1]},
    "B5": {"shape": "box", "mesh": {"size": [0.030, 0.024, 0.020], "n": [8, 6, 5]}, "material": "foam", "mu": 0.0, "dir": [0, 0, 1]},
    "S4f": {"shape": "sphere", "mesh": {"radius": 0.012, "n_diam": 4}, "material": "silicone", "mu": 0.5, "dir": [0, 0, 1]},
    "S6f": {"shape": "sphere", "mesh": {"radius": 0.012, "n_diam": 6}, "material": "silicone", "mu": 0.5, "dir": [0, 0, 1]},
    "B4f": {"shape": "box", "mesh": {"size": [0.030, 0.024, 0.020], "n": [6, 5, 4]}, "material": "rubber", "mu": 0.5, "dir": [0, 0, 1]},
}
TRAIN = {"frac": 0.25, "tilt": (0.0, 0.0), "steps": 8}
CASES = {
    "in": {"frac": 0.20, "tilt": (0.0, 0.0), "steps": 5},  # inside the training range, other load points
    "deep": {"frac": 0.35, "tilt": (0.0, 0.0), "steps": 8},  # deeper than trained: new contact area
    "tilt": {"frac": 0.25, "tilt": (6.0, -6.0), "steps": 6},  # wedge: contact moves, friction slips
}
FORMULATION = "mean_dilatation"
POD_ENERGY_TOL = 1e-8
ECSW_TOL = 3e-3
R_MAX = 60
CANDIDATE_MARGIN_FRAC = 0.25
FORCE_TOL = 0.02  # accepted grip-force error: a quarter of the +-8 % band of the grasp force controller
COP_TOL = 0.02  # accepted centre-of-pressure error, fraction of the contact patch radius
MODE = "current"  # dual operator of the estimate that decides (chosen before the validation runs)
DIAG_MODE = "stale"  # second estimate on the same states, recorded only


def mesh(cfg):
    return make_object_mesh(cfg["shape"], **cfg["mesh"])


def make_case(om, cfg, case) -> SqueezeCase:
    lo, hi = om.extent(cfg["dir"])
    depth = case["frac"] * (hi - lo)
    planes = plate_pair(om, cfg["dir"], depth, tilt=tuple(np.radians(case["tilt"])), mu=cfg["mu"])
    return SqueezeCase(om, MATERIALS[cfg["material"]], planes, depth, FORMULATION)


def t_targets(case) -> np.ndarray:
    n = case["steps"]
    return np.linspace(1.0 / n, 1.0, n)


def outputs(sc: SqueezeCase, u: np.ndarray, t: float) -> dict:
    """Grip force, centre of pressure, patch radius (history independent). The stick / slip counts are
    those of ``sc.contact``'s own friction history: meaningful only for the reference path, where
    :func:`fom_path` replays the commits (for the reduced states they are relative to the reference
    configuration and are not used)."""
    o = plate_outputs(sc.contact, u, t, gradients=False)
    sc.contact.evaluate(u, t, tangent=False)
    return {"P": o["P"].tolist(), "cop": o["cop"].tolist(), "radius": o["radius"].tolist(),
            "n_slip": [int(v) for v in sc.contact.last_info["n_slip"]], "n_active": [int(v) for v in sc.contact.last_info["n_active"]]}


def output_errors(o: dict, o_ref: dict) -> dict:
    P, Pr = np.asarray(o["P"]), np.asarray(o_ref["P"])
    c, cr = np.asarray(o["cop"]), np.asarray(o_ref["cop"])
    a = np.asarray(o_ref["radius"])
    fe = np.where(Pr > 0, np.abs(P - Pr) / np.maximum(np.abs(Pr), 1e-300), np.where(P > 0, np.inf, 0.0))
    ce = np.where(a > 0, np.linalg.norm(c - cr, axis=1) / np.maximum(a, 1e-300), 0.0)
    return {"force_err": float(fe.max()), "cop_err": float(ce.max()), "force_err_planes": fe.tolist(), "cop_err_planes": ce.tolist(),
            "dP": (Pr - P).tolist(), "dcop": (cr - c).tolist()}


# ---------------------------------------------------------------- full reference runs
def fom_path(cname: str, name: str, case: dict, om) -> dict:
    cfg = CONFIGS[cname]
    path = CACHE / f"fom_{cname}_{name}.npz"
    key = json.dumps({"cfg": cfg, "case": case, "form": FORMULATION})
    if path.exists():
        z = np.load(path, allow_pickle=False)
        if str(z["key"]) != key:
            raise RuntimeError(f"cache {path} was computed for another configuration; move it away by hand")
        return {"U": z["U"], "t": z["t"], "wall_s": float(z["wall_s"]), "newton": int(z["newton"]), "load": z["load"].tolist(),
                "out": json.loads(str(z["out"]))}
    sc = make_case(om, cfg, case)
    load0 = os.getloadavg()
    t0 = time.perf_counter()
    res = sc.run(t_targets=t_targets(case), keep_states=True)
    wall = time.perf_counter() - t0
    if not res["ok"]:
        raise RuntimeError(f"full run {cname} {name} failed")
    U = np.stack([s["u"] for s in res["steps"]], 1)
    # outputs from a fresh case (the run's contact history is not needed for the output evaluation)
    out = [outputs(make_case(om, cfg, case), U[:, k], tt) for k, tt in enumerate(t_targets(case))]
    if cfg["mu"] > 0:  # slip counts need the history of the run: replay the commits
        sc2 = make_case(om, cfg, case)
        for k, tt in enumerate(t_targets(case)):
            sc2.contact.evaluate(U[:, k], tt, tangent=False)
            out[k]["n_slip"] = [int(v) for v in sc2.contact.last_info["n_slip"]]
            sc2.contact.commit(U[:, k], tt)
    load = list(load0) + list(os.getloadavg())
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, key=np.array(key), U=U, t=t_targets(case), wall_s=wall, newton=res["stats"]["newton_iterations"],
                        load=np.array(load), out=np.array(json.dumps(out)))
    print(f"  FOM {cname} {name}: {om.n_dofs} DOFs, {wall:.1f} s, {res['stats']['newton_iterations']} Newton, load {np.round(load, 2).tolist()}",
          flush=True)
    return {"U": U, "t": t_targets(case), "wall_s": wall, "newton": res["stats"]["newton_iterations"], "load": load, "out": out}


# ---------------------------------------------------------------- estimators
class TwoEstimators:
    """The deciding estimator plus a second one on the same states (recorded, timed apart)."""

    def __init__(self, primary: GoalOrientedEstimator, diag: GoalOrientedEstimator | None):
        self.primary, self.diag = primary, diag
        self.diag_time = 0.0

    def estimate(self, u, t, R):
        r = self.primary.estimate(u, t, R)
        if self.diag is not None:
            t0 = time.perf_counter()
            d = self.diag.estimate(u, t, R)
            r["diag"] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items()}
            self.diag_time += time.perf_counter() - t0
        return r

    def update_from_problem(self):
        self.primary.update_from_problem()
        if self.diag is not None:
            self.diag.update_from_problem()


def offline(cname: str, om, solid):
    U = fom_path(cname, "train", TRAIN, om)["U"]
    pod = IncrementalPOD.from_snapshots(U, POD_ENERGY_TOL, r_max=R_MAX)
    t0 = time.perf_counter()
    E, w, info = ecsw_reduce(solid, pod.Phi, pod.project(U), ECSW_TOL)
    info["time_s"] = time.perf_counter() - t0
    return U, pod, E, w, info


def run_reduced(cname: str, name: str, adapt: bool, r_max: int = R_MAX, compress_window: int | None = None,
                n_online_max: int | None = None, transfer_history: bool = True, compare_cold: bool = True,
                cache_forces: bool = True, warm_start: bool = True, mode: str = MODE, diag_mode: str | None = DIAG_MODE,
                shadow: bool | None = None) -> dict:
    cfg = CONFIGS[cname]
    case = CASES[name]
    om = mesh(cfg)
    sc = make_case(om, cfg, case)
    solid = sc.solid
    U, pod, E, w, einfo = offline(cname, om, solid)
    pod.r_max = r_max
    r0 = pod.r
    ref = fom_path(cname, name, case, om)
    travel = 0.5 * sc.depth
    cand = candidate_faces(om.nodes, om.contact_tris, sc.planes, 1.0, CANDIDATE_MARGIN_FRAC * travel + sc.h)
    rc = PenaltyContact(om.nodes, om.contact_tris[cand], sc.planes, sc.eps_n)
    rom = ECSWReducedStatic(solid, pod.Phi, E, w, [rc], ECSW_TOL, warm_start=warm_start, cache_forces=cache_forces,
                            n_online_max=n_online_max, compare_cold=compare_cold)
    fom = StaticFullOrder(sc.problem)
    est = TwoEstimators(GoalOrientedEstimator(sc.problem, sc.contact, FORCE_TOL, COP_TOL, mode=mode),
                        GoalOrientedEstimator(sc.problem, sc.contact, FORCE_TOL, COP_TOL, mode=diag_mode) if diag_mode else None)
    drv = AdaptiveROM(rom, fom, pod, U, np.inf, adapt=adapt, estimator=est, transfer_history=transfer_history,
                      compress_window=compress_window)
    frictional = cfg["mu"] > 0
    shadow = frictional if shadow is None else shadow
    if shadow:
        sh_case = make_case(om, cfg, case)
        sh = StaticFullOrder(sh_case.problem)
    eval_case = make_case(om, cfg, case)  # output evaluation (no history needed for P, c)
    steps = []
    shadow_time = 0.0
    load0 = os.getloadavg()
    t0 = time.perf_counter()
    failed = None
    for k, tt in enumerate(t_targets(case)):
        contacts_prev = list(drv.rom.contacts_full)
        hist_prev = drv.rom.history() if shadow else None  # the reduced model's committed history
        u_prev, t_prev = drv.u.copy(), drv.t
        try:
            rec = drv.step(tt)
        except RuntimeError as exc:
            failed = str(exc)
            break
        uc = drv.u_candidate.copy()
        s = {"k": k, "state": drv.u.copy(), "cand": uc, "rec": rec}
        if shadow:
            ts = time.perf_counter()
            sh.load_history(contacts_prev, hist_prev, u_prev, t_prev)
            u_true, ok_s, _ = sh.solve({"rom_state": uc, "previous_state": u_prev}, tt, u_prev, t_prev)
            s["u_true"] = u_true if ok_s else None
            shadow_time += time.perf_counter() - ts
        steps.append(s)
    wall_total = time.perf_counter() - t0
    wall = wall_total - shadow_time - est.diag_time
    load = list(load0) + list(os.getloadavg())
    # ---- errors (after the timed loop)
    out_steps = []
    for s in steps:
        k, rec = s["k"], s["rec"]
        tt = float(rec["t"])
        o_acc = outputs(eval_case, s["state"], tt)
        o_c = outputs(eval_case, s["cand"], tt)
        o_ref = ref["out"][k]
        uref = ref["U"][:, k]
        e_glob = output_errors(o_acc, o_ref)
        if s.get("u_true") is not None:
            o_true = outputs(eval_case, s["u_true"], tt)
            u_true = s["u_true"]
        elif not shadow:
            o_true, u_true = o_ref, uref
        else:
            o_true, u_true = None, None
        e_loc = output_errors(o_c, o_true) if o_true is not None else None
        umax = np.linalg.norm(uref.reshape(-1, 3), axis=1).max()
        d = {kk: (float(v) if isinstance(v, (np.floating, float)) else v) for kk, v in rec.items() if not kk.startswith("est_diag")}
        d.update({"out": o_acc, "out_cand": o_c, "out_ref": o_ref, "out_true": o_true,
                  "global": e_glob, "local": e_loc,
                  "disp_err": float(np.linalg.norm((s["state"] - uref).reshape(-1, 3), axis=1).max() / umax),
                  "cand_disp_err_local": (float(np.linalg.norm((s["cand"] - u_true).reshape(-1, 3), axis=1).max() / umax)
                                          if u_true is not None else None),
                  "diag": rec.get("est_diag")})
        out_steps.append(d)
    return {"config": cname, "case": name, "cfg": cfg, "case_cfg": case, "adapt": adapt, "mode": mode, "diag_mode": diag_mode,
            "r_max": r_max, "compress_window": compress_window, "n_online_max": n_online_max, "transfer_history": transfer_history,
            "warm_start": warm_start, "cache_forces": cache_forces, "shadow": bool(shadow),
            "n_dofs": int(om.n_dofs), "n_elements": int(om.n_elements), "steps": out_steps, "wall_s": wall, "wall_total_s": wall_total,
            "shadow_s": shadow_time, "diag_estimator_s": est.diag_time, "load": load, "failed": failed,
            "fom_wall_s": ref["wall_s"], "fom_newton": ref["newton"], "fom_load": ref["load"], "r0": int(r0), "r_final": int(drv.pod.r),
            "ecsw_offline": einfo, "n_elements_offline": int(len(E)), "n_candidate_faces": int(len(cand)),
            "n_faces": int(len(om.contact_tris)), "fom_stats": fom.stats, "rom_stats": rom.stats,
            "estimator_stats": est.primary.stats, "diag_estimator_stats": est.diag.stats if est.diag else None,
            "pod_history": drv.pod.history}


# ---------------------------------------------------------------- io
def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.floating,)):
        o = float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, float) and not np.isfinite(o):
        return None if np.isnan(o) else ("inf" if o > 0 else "-inf")
    return o


def dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(obj), indent=1))


def _num(v):
    if v is None:
        return np.nan
    if v == "inf":
        return np.inf
    if v == "-inf":
        return -np.inf
    return float(v)


def brief(r: dict) -> str:
    st = r["steps"]
    return (f"max force err {max(_num(s['global']['force_err']) for s in st):.2e}, max cop err "
            f"{max(_num(s['global']['cop_err']) for s in st):.2e}, FOM calls {sum(bool(s['fom_called']) for s in st)}/{len(st)}, "
            f"r {r['r0']}->{r['r_final']}, wall {r['wall_s']:.2f} s (FOM {r['fom_wall_s']:.1f} s)")


def stage_run(configs, cases, tag: str = "", only_adaptive: bool = False, **kw) -> None:
    for cname in configs:
        cfg = CONFIGS[cname]
        om = mesh(cfg)
        fom_path(cname, "train", TRAIN, om)
        for name in cases:
            fom_path(cname, name, CASES[name], om)
            for lab, adapt in ((("adaptive", True),) if only_adaptive else (("pure", False), ("adaptive", True))):
                path = RUNS / f"{cname}_{name}_{lab}{tag}.json"
                if path.exists():
                    print(f"  {path.name} exists, skipped", flush=True)
                    continue
                r = run_reduced(cname, name, adapt, **kw)
                dump(path, r)
                print(f"  {cname} {name} {lab}{tag}: {brief(r)}", flush=True)


# ---------------------------------------------------------------- report
BLACK, RED, BLUE, GREY = "#000000", "#C62828", "#0000FF", "#777777"


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(False)


def load_runs(tag: str = "") -> list[dict]:
    out = []
    for p in sorted(RUNS.glob("*.json")):
        stem = p.stem
        if tag:
            if not stem.endswith(tag):
                continue
        elif not (stem.endswith("_pure") or stem.endswith("_adaptive")):
            continue
        out.append(json.loads(p.read_text()))
    return out


def estimate_samples(runs: list[dict], which: str = "primary") -> dict:
    """Per plate and step: estimated and true output errors of the reduced candidate state."""
    S = {"cfg": [], "adapt": [], "mu": [], "P": [], "dP_true": [], "dP_lin": [], "dP_nl": [], "dc_true": [], "dc_lin": [],
         "dc_nl": [], "radius": [], "P_true": [], "fom_called": [], "accepted_err_force": [], "accepted_err_cop": [], "case": []}
    for r in runs:
        for s in r["steps"]:
            if s.get("local") is None:
                continue
            e = s if which == "primary" else (s.get("diag") or {})
            pref = "est_" if which == "primary" else ""
            if e.get(pref + "dP") is None:
                continue
            dPl = np.asarray(e[pref + "dP"], float)
            dPn = np.asarray(e[pref + "dP_nl"], float)
            dcl = np.asarray(e[pref + "dcop"], float)
            dcn = np.asarray(e[pref + "dcop_nl"], float)
            loc = s["local"]
            dPt = np.asarray(loc["dP"], float)
            dct = np.asarray(loc["dcop"], float)
            P = np.asarray(s["out_cand"]["P"], float)
            Pt = np.asarray(s["out_true"]["P"], float)
            rad = np.asarray(s["out_true"]["radius"], float)
            for k in range(len(P)):
                S["cfg"].append(r["config"])
                S["case"].append(r["case"])
                S["adapt"].append(bool(r["adapt"]))
                S["mu"].append(r["cfg"]["mu"])
                S["P"].append(P[k])
                S["P_true"].append(Pt[k])
                S["dP_true"].append(dPt[k])
                S["dP_lin"].append(dPl[k])
                S["dP_nl"].append(dPn[k])
                S["dc_true"].append(np.linalg.norm(dct[k]))
                S["dc_lin"].append(np.linalg.norm(dcl[k]))
                S["dc_nl"].append(np.linalg.norm(dcn[k]))
                S["radius"].append(rad[k])
                S["fom_called"].append(bool(s["fom_called"]))
                S["accepted_err_force"].append(loc["force_err_planes"][k])
                S["accepted_err_cop"].append(loc["cop_err_planes"][k])
    return {k: np.asarray(v) for k, v in S.items()}


def effectivity_stats(S: dict, est_key: str, true_key: str, scale: np.ndarray, tol: float) -> dict:
    """Effectivity est / true on the samples whose true relative error exceeds tol / 10 (the ones
    that matter for the decision), failure counts on all samples."""
    est = np.abs(S[est_key])
    true = np.abs(S[true_key])
    rel_true = true / np.maximum(scale, 1e-300)
    rel_est = est / np.maximum(scale, 1e-300)
    m = (rel_true > tol / 10) & np.isfinite(rel_true) & (scale > 0)
    eff = est[m] / true[m]
    under2 = int(np.sum(eff < 0.5))
    # estimate under the accepted error while the true error is over it (the dangerous case)
    missed = int(np.sum((rel_est <= tol) & (rel_true > tol) & (scale > 0)))
    out = {"n_samples": int(len(est)), "n_relevant": int(m.sum()), "missed_over_tol": missed,
           "under_by_2_relevant": under2, "under_by_2_rate": float(under2 / max(m.sum(), 1))}
    if m.sum():
        q = np.quantile(eff, [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
        out.update({"eff_min": q[0], "eff_p05": q[1], "eff_p25": q[2], "eff_median": q[3], "eff_p75": q[4], "eff_p95": q[5],
                    "eff_max": q[6], "within_factor_2": float(np.mean((eff >= 0.5) & (eff <= 2.0)))})
    return out


def summarise(r: dict) -> dict:
    st = r["steps"]
    rs, fs, es = r["rom_stats"], r["fom_stats"], r["estimator_stats"]
    n = len(st)
    acc_missed = sum((not s["fom_called"]) and s["local"] is not None and
                     (_num(s["local"]["force_err"]) > FORCE_TOL or _num(s["local"]["cop_err"]) > COP_TOL) for s in st)
    glob_over = sum((_num(s["global"]["force_err"]) > FORCE_TOL or _num(s["global"]["cop_err"]) > COP_TOL) for s in st)
    calls = [s for s in st if s["fom_called"]]
    false_al = sum(s["local"] is not None and _num(s["local"]["force_err"]) <= FORCE_TOL and _num(s["local"]["cop_err"]) <= COP_TOL
                   for s in calls)
    ecsw = [s["ecsw_info"] for s in st if s.get("ecsw_info")]
    return {"config": r["config"], "case": r["case"], "adapt": r["adapt"], "n_dofs": r["n_dofs"], "steps": n,
            "max_force_err": max(_num(s["global"]["force_err"]) for s in st), "max_cop_err": max(_num(s["global"]["cop_err"]) for s in st),
            "max_disp_err": max(s["disp_err"] for s in st), "fom_calls": len(calls), "false_alarms": int(false_al),
            "true_alarms": int(len(calls) - false_al), "accepted_over_tol_local": int(acc_missed), "steps_over_tol_global": int(glob_over),
            "r0": r["r0"], "r_final": r["r_final"], "wall_s": r["wall_s"], "fom_wall_s": r["fom_wall_s"], "load": r["load"],
            "fom_load": r["fom_load"], "rom_solve_s": rs["rom_time_s"], "indicator_s": fs["indicator_time_s"],
            "estimate_s": es["time_s"], "estimate_tangent_s": es["time_tangent_s"], "estimate_solve_s": es["time_solve_s"],
            "estimate_factor_s": es["time_factor_s"], "gmres_iterations": es["gmres_iterations"], "gmres_failures": es["gmres_failures"],
            "fom_s": fs["fom_time_s"], "update_s": rs["update_time_s"], "ecsw_matrix_s": rs.get("ecsw_matrix_s"),
            "ecsw_nnls_s": rs.get("ecsw_nnls_s"), "ecsw_resolves": rs["ecsw_resolves"],
            "nnls_warm_iterations": [e.get("iterations") for e in ecsw], "nnls_cold_iterations": [e.get("cold", {}).get("iterations") for e in ecsw],
            "nnls_warm_s": [e.get("time_nnls_s") for e in ecsw], "nnls_cold_s": [e.get("cold", {}).get("time_nnls_s") for e in ecsw],
            "nnls_warm_elements": [e.get("n_elements") for e in ecsw], "nnls_cold_elements": [e.get("cold", {}).get("n_elements") for e in ecsw],
            "ecsw_force_evaluations": [e.get("n_force_evaluations") for e in ecsw], "ecsw_training": [e.get("n_training") for e in ecsw],
            "ecsw_matrix_times": [e.get("time_matrix_s") for e in ecsw],
            "basis_update_s": [s.get("basis_update_s") for s in st if s.get("basis_update_s") is not None],
            "candidate_enlargements": rs.get("candidate_enlargements", 0),
            "reasons": [s["reasons"] for s in st], "n_slip_ref": [s["out_ref"]["n_slip"] for s in st]}


def report(tag: str = "") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    runs = load_runs(tag)
    summary = {"force_tol": FORCE_TOL, "cop_tol": COP_TOL, "mode": MODE, "diag_mode": DIAG_MODE, "runs": [summarise(r) for r in runs]}
    eff = {}
    for which in ("primary", "diag"):
        S = estimate_samples(runs, which)
        if not len(S["P"]):
            continue
        P = np.abs(S["P_true"])
        rad = S["radius"]
        res = {}
        for sub, msk in (("all", np.ones(len(P), bool)), ("frictionless", S["mu"] == 0), ("friction", S["mu"] > 0),
                         ("pure", ~S["adapt"]), ("adaptive", S["adapt"])):
            if not msk.any():
                continue
            T = {k: v[msk] for k, v in S.items()}
            res[sub] = {}
            for lab, ek in (("lin", "dP_lin"), ("nl", "dP_nl")):
                res[sub][f"force_{lab}"] = effectivity_stats(T, ek, "dP_true", P[msk], FORCE_TOL)
            T["dP_max"] = np.maximum(np.abs(T["dP_lin"]), np.abs(T["dP_nl"]))
            res[sub]["force_max"] = effectivity_stats(T, "dP_max", "dP_true", P[msk], FORCE_TOL)
            for lab, ek in (("lin", "dc_lin"), ("nl", "dc_nl")):
                res[sub][f"cop_{lab}"] = effectivity_stats(T, ek, "dc_true", rad[msk], COP_TOL)
            T["dc_max"] = np.maximum(T["dc_lin"], T["dc_nl"])
            res[sub]["cop_max"] = effectivity_stats(T, "dc_max", "dc_true", rad[msk], COP_TOL)
        eff[which] = res
    summary["effectivity"] = eff
    dump(OUT / f"summary{tag}.json", summary)

    # ---- figure 1: estimate vs true error (grip force, centre of pressure), deciding estimator
    S = estimate_samples(runs, "primary")
    if len(S["P"]):
        fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.8))
        for ax, key_t, key_e, scale, tol, lab in ((axs[0], "dP_true", "dP_lin", np.abs(S["P_true"]), FORCE_TOL, "grip force error [%]"),
                                                  (axs[1], "dc_true", "dc_lin", S["radius"], COP_TOL,
                                                   "centre of pressure error [% of patch radius]")):
            x = 100 * np.abs(S[key_t]) / np.maximum(scale, 1e-300)
            y = 100 * np.abs(S[key_e]) / np.maximum(scale, 1e-300)
            ok = (scale > 0) & np.isfinite(x) & np.isfinite(y) & (x > 0)
            fl = S["mu"] > 0
            for msk, mk, lab2 in ((ok & ~fl, "o", "frictionless"), (ok & fl, "^", "friction mu = 0.5")):
                ax.loglog(np.maximum(x[msk & ~S["adapt"]], 1e-6), np.maximum(y[msk & ~S["adapt"]], 1e-6), mk, ms=3.5, mfc="none", color=RED,
                          label=f"pure ROM, {lab2}")
                ax.loglog(np.maximum(x[msk & S["adapt"]], 1e-6), np.maximum(y[msk & S["adapt"]], 1e-6), mk, ms=3.5, mfc="none", color=BLUE,
                          label=f"adaptive ROM, {lab2}")
            lim = [1e-6, 1e4]
            xx = np.logspace(-6, 4, 10)
            ax.loglog(xx, xx, "-", color=BLACK, lw=0.8, label="estimate = true error")
            ax.loglog(xx, 0.5 * xx, ":", color=BLACK, lw=0.8, label="estimate = true error / 2")
            ax.axvline(100 * tol, color=GREY, lw=0.8, ls="--", label="accepted error")
            ax.axhline(100 * tol, color=GREY, lw=0.8, ls="--")
            ax.set_xlim(lim)
            ax.set_ylim(lim)
            ax.set_xlabel("true " + lab)
            ax.set_ylabel("estimated " + lab)
            _style(ax)
        axs[0].legend(frameon=False, fontsize=6.5, loc="upper left")
        fig.tight_layout()
        fig.savefig(OUT / f"estimate_vs_true{tag}.png", dpi=160)
        plt.close(fig)

        # ---- figure 2: effectivity distribution (relevant samples)
        fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.2))
        for ax, key_t, key_e, scale, tol, lab in ((axs[0], "dP_true", "dP_lin", np.abs(S["P_true"]), FORCE_TOL, "grip force"),
                                                  (axs[1], "dc_true", "dc_lin", S["radius"], COP_TOL, "centre of pressure")):
            rel = np.abs(S[key_t]) / np.maximum(scale, 1e-300)
            m = (rel > tol / 10) & (scale > 0) & np.isfinite(rel)
            e = np.abs(S[key_e][m]) / np.abs(S[key_t][m])
            bins = np.linspace(-3, 3, 37)
            ax.hist(np.log10(np.clip(e[~S["adapt"][m]], 1e-3, 1e3)), bins=bins, histtype="step", color=RED, ls="--", label="pure ROM")
            ax.hist(np.log10(np.clip(e[S["adapt"][m]], 1e-3, 1e3)), bins=bins, histtype="step", color=BLUE, label="adaptive ROM")
            ax.axvline(0.0, color=BLACK, lw=0.8)
            ax.axvline(np.log10(0.5), color=BLACK, lw=0.8, ls=":")
            ax.set_xlabel(f"log10 effectivity, {lab} (estimate / true error)")
            ax.set_ylabel("number of samples")
            _style(ax)
        axs[0].legend(frameon=False, fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT / f"effectivity_hist{tag}.png", dpi=160)
        plt.close(fig)

    # ---- figure 3: paths (grip force vs squeeze, error, basis size) for every case with an adaptive run
    by = {}
    for r in runs:
        by.setdefault((r["config"], r["case"]), {})["adaptive" if r["adapt"] else "pure"] = r
    shown = ("S8", "S6f", "C6", "B4f")  # one per object / material / friction; all cases are in the tables
    keys = [(c, k) for c in shown for k in CASES if (c, k) in by and "pure" in by[(c, k)] and "adaptive" in by[(c, k)]]
    if keys:
        ncol = len(CASES)
        nrow = int(np.ceil(len(keys) / ncol))
        fig, axs = plt.subplots(nrow * 2, ncol, figsize=(3.3 * ncol, 2.3 * 2 * nrow), squeeze=False)
        for i, key in enumerate(keys):
            rr = by[key]
            ax = axs[2 * (i // ncol), i % ncol]
            ax2 = axs[2 * (i // ncol) + 1, i % ncol]
            cfg, case = CONFIGS[key[0]], CASES[key[1]]
            for lab, col, ls in (("pure", RED, "--"), ("adaptive", BLUE, "-")):
                st = rr[lab]["steps"]
                sq = 100 * case["frac"] * np.array([s["t"] for s in st])
                P = np.array([s["out"]["P"][0] for s in st])
                if lab == "pure":
                    Pf = np.array([s["out_ref"]["P"][0] for s in st])
                    ax.plot(sq, Pf, "-", color=BLACK, label="full model")
                ax.plot(sq, P, ls, color=col, label="pure ROM" if lab == "pure" else "adaptive ROM")
                ax2.semilogy(sq, [max(100 * _num(s["global"]["force_err"]), 1e-7) for s in st], ls, color=col)
                if lab == "adaptive":
                    call = np.array([bool(s["fom_called"]) for s in st])
                    ax.plot(sq[call], P[call], "o", ms=3.5, mfc="none", color=BLUE, label="full solve called")
            ax2.axhline(100 * FORCE_TOL, color=GREY, lw=0.8, ls="--")
            ax.set_title(f"{key[0]} ({cfg['shape']}, {cfg['material']}, mu {cfg['mu']}), {key[1]}", fontsize=8)
            ax.set_ylabel("top plate grip force [N]")
            ax2.set_ylabel("grip force error [%]")
            ax2.set_xlabel("squeeze [% of the extent]")
            _style(ax)
            _style(ax2)
            if i == 0:
                ax.legend(frameon=False, fontsize=6.5)
        for j in range(len(keys), nrow * ncol):
            axs[2 * (j // ncol), j % ncol].axis("off")
            axs[2 * (j // ncol) + 1, j % ncol].axis("off")
        fig.tight_layout()
        fig.savefig(OUT / f"paths{tag}.png", dpi=140)
        plt.close(fig)
    write_tables(summary, tag)
    for s in summary["runs"]:
        print(f"{s['config']:4s} {s['case']:5s} {'adaptive' if s['adapt'] else 'pure    '} eF {s['max_force_err']:.2e} ec {s['max_cop_err']:.2e} "
              f"calls {s['fom_calls']}/{s['steps']} (false {s['false_alarms']}) acc>tol {s['accepted_over_tol_local']} r {s['r0']}->{s['r_final']} "
              f"wall {s['wall_s']:.2f} FOM {s['fom_wall_s']:.1f}")
    print(json.dumps(_clean(eff), indent=1)[:6000])


def write_tables(summary: dict, tag: str = "") -> None:
    """Markdown tables (pure ROM / adaptive ROM / FOM per case; costs) for quasi_static_nonlinear.md."""
    rows = {}
    for s in summary["runs"]:
        rows.setdefault((s["config"], s["case"]), {})["adaptive" if s["adapt"] else "pure"] = s

    def wall(s):  # pure ROM: the reduced Newton alone (its estimate is only monitored, not part of the model)
        return s["wall_s"] if s["adapt"] else s["rom_solve_s"]
    L = ["| config | case | DOFs | model | max grip force err | max CoP err / a | max disp err | FOM calls / steps | false / true alarms "
         "| accepted over tol (local) | basis r | wall [s] | speed-up vs FOM |",
         "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for (c, k), d in sorted(rows.items(), key=lambda x: (list(CONFIGS).index(x[0][0]), list(CASES).index(x[0][1]))):
        cfg = CONFIGS[c]
        any_ = next(iter(d.values()))
        L.append(f"| {c} ({cfg['shape']}, {cfg['material']}, mu {cfg['mu']}) | {k} | {any_['n_dofs']} | FOM | 0 | 0 | 0 | "
                 f"{any_['steps']} / {any_['steps']} | | | | {any_['fom_wall_s']:.1f} | 1 |")
        for lab in ("pure", "adaptive"):
            if lab not in d:
                continue
            s = d[lab]
            L.append(f"| | | | {'pure ROM' if lab == 'pure' else 'adaptive ROM'} | {100 * s['max_force_err']:.3g} % | {100 * s['max_cop_err']:.3g} % | "
                     f"{100 * s['max_disp_err']:.3g} % | {s['fom_calls']} / {s['steps']} | "
                     f"{(str(s['false_alarms']) + ' / ' + str(s['true_alarms'])) if lab == 'adaptive' else ''} | {s['accepted_over_tol_local']} | "
                     f"{s['r0']}{(' -> ' + str(s['r_final'])) if s['r_final'] != s['r0'] else ''} | {wall(s):.2f} | "
                     f"{s['fom_wall_s'] / max(wall(s), 1e-9):.1f} |")
    C = ["| config | case | steps | ROM solve [s] | residual indicator [s] | DWR estimate [s] (tangent / solve / LU) | GMRES it. "
         "| LU refactorisations | FOM fallback [s] | basis + ECSW update [s] | wall [s] |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for (c, k), d in sorted(rows.items(), key=lambda x: (list(CONFIGS).index(x[0][0]), list(CASES).index(x[0][1]))):
        if "adaptive" not in d:
            continue
        s = d["adaptive"]
        C.append(f"| {c} | {k} | {s['steps']} | {s['rom_solve_s']:.2f} | {s['indicator_s']:.3f} | {s['estimate_s']:.2f} "
                 f"({s['estimate_tangent_s']:.2f} / {s['estimate_solve_s']:.2f} / {s['estimate_factor_s']:.2f}) | {s['gmres_iterations']} | "
                 f"{s['gmres_failures']} | {s['fom_s']:.2f} | {s['update_s']:.2f} | {s['wall_s']:.2f} |")
    N = ["| config | case | update | r | training snapshots | element-force evaluations | G matrix [s] | NNLS warm: it. / [s] / elements "
         "| NNLS cold: it. / [s] / elements |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for (c, k), d in sorted(rows.items(), key=lambda x: (list(CONFIGS).index(x[0][0]), list(CASES).index(x[0][1]))):
        if "adaptive" not in d:
            continue
        s = d["adaptive"]
        for i in range(len(s["nnls_warm_iterations"])):
            wi, ci = s["nnls_warm_iterations"][i], s["nnls_cold_iterations"][i]
            if wi is None:
                continue
            N.append(f"| {c} | {k} | {i + 1} | | {s['ecsw_training'][i]} | {s['ecsw_force_evaluations'][i]} | {s['ecsw_matrix_times'][i]:.3f} | "
                     f"{wi} / {s['nnls_warm_s'][i]:.4f} / {s['nnls_warm_elements'][i]} | "
                     f"{ci if ci is not None else '-'} / {(s['nnls_cold_s'][i] or 0):.4f} / {s['nnls_cold_elements'][i] if s['nnls_cold_elements'][i] is not None else '-'} |")
    (OUT / f"tables{tag}.md").write_text("\n".join(L) + "\n\n" + "\n".join(C) + "\n\n" + "\n".join(N) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["run", "report"], required=True)
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS))
    ap.add_argument("--cases", nargs="*", default=list(CASES))
    ap.add_argument("--tag", default="")
    ap.add_argument("--r-max", type=int, default=R_MAX)
    ap.add_argument("--compress-window", type=int, default=None)
    ap.add_argument("--n-online-max", type=int, default=None)
    ap.add_argument("--no-transfer", action="store_true")
    ap.add_argument("--mode", default=MODE)
    ap.add_argument("--no-cache", action="store_true", help="ECSW training matrix without the cached element forces")
    ap.add_argument("--only-adaptive", action="store_true")
    a = ap.parse_args()
    if a.stage == "run":
        stage_run(a.configs, a.cases, a.tag, only_adaptive=a.only_adaptive, r_max=a.r_max, compress_window=a.compress_window,
                  n_online_max=a.n_online_max, transfer_history=not a.no_transfer, mode=a.mode, cache_forces=not a.no_cache)
    else:
        report(a.tag)


if __name__ == "__main__":
    main()
