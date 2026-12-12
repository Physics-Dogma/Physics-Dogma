#!/usr/bin/env python
"""Validation of the online adaptive POD + ECSW reduced model (src/nonlinear/adaptive_rom.py).

Object: the production silicone sphere of stage 3 (R = 12 mm, n_diam = 8, 3072 T10, 14 739 DOFs,
mean-dilatation neo-Hookean, floating frame), squeezed between two frictionless rigid plates
(penalty alpha = 200), quasi-static, object frame (no canonical mapping, so a tilted plate is a new
contact location for the reduced model).

Training (one load case, as the stage-3 training runs): squeeze along z to 30 % of the diameter in
12 load steps; all 12 full snapshots are the training set of the POD basis and of ECSW.

Cases (squeeze fraction, plate tilts [deg], load steps); calibration and validation are disjoint:

    calibration  cal_in    0.22, (0, 0), 5     inside the training range
                 cal_deep  0.38, (0, 0), 10    deeper than trained
                 cal_tilt  0.30, (5, 0), 8     top plate tilted: contact moves
                 cal_deep2 0.34, (0, 0), 8     added after the first calibration (see README)
                 cal_tilt1 0.30, (1.5, 0), 6   added after the first calibration
                 cal_tilt3 0.30, (3, 0), 6     added after the first calibration
    validation   val_in    0.27, (0, 0), 7     inside (load factors not on the training points)
                 val_deep  0.45, (0, 0), 15    deeper squeeze
                 val_tilt  0.30, (10, 0), 10   larger tilt
    second pass  val_deep_b 0.45, (0, 0), 9    model enriched by the adaptive val_deep run
                 val_tilt_b 0.30, (10, 0), 7   model enriched by the adaptive val_tilt run

Stages (all cached in results/validation/adaptive_rom/cache/):

    python scripts/mechanics/validate_adaptive_rom.py --stage fom        # full reference runs (serial, timed)
    python scripts/mechanics/validate_adaptive_rom.py --stage calibrate  # pure ROM + indicator vs true error
    python scripts/mechanics/validate_adaptive_rom.py --stage validate   # pure ROM / adaptive ROM / FOM on the tests
    python scripts/mechanics/validate_adaptive_rom.py --stage report     # table, figure, summary.json

Output: results/validation/adaptive_rom/{summary.json, calibration.json, validation.json,
indicator_vs_error.png, adaptive_paths.png}.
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
from src.nonlinear.hyperelastic import SILICONE  # noqa: E402
from src.nonlinear.mesher import make_object_mesh  # noqa: E402
from src.nonlinear.rom import candidate_faces, ecsw_reduce  # noqa: E402
from src.nonlinear.scenarios import SqueezeCase, plate_pair  # noqa: E402

OUT = ROOT / "results" / "validation" / "adaptive_rom"
CACHE = OUT / "cache"

# ---------------------------------------------------------------- parameters (reasons in README.md)
MESH = {"radius": 0.012, "n_diam": 8}  # production sphere of stage 3
FORMULATION = "mean_dilatation"  # production choice for nu = 0.49
TRAIN = {"name": "train", "frac": 0.30, "tilt": (0.0, 0.0), "steps": 12}
CASES = {
    "cal_in": {"frac": 0.22, "tilt": (0.0, 0.0), "steps": 5, "role": "calibration"},
    "cal_deep": {"frac": 0.38, "tilt": (0.0, 0.0), "steps": 10, "role": "calibration"},
    "cal_tilt": {"frac": 0.30, "tilt": (5.0, 0.0), "steps": 8, "role": "calibration"},
    "cal_deep2": {"frac": 0.34, "tilt": (0.0, 0.0), "steps": 8, "role": "calibration"},
    "cal_tilt1": {"frac": 0.30, "tilt": (1.5, 0.0), "steps": 6, "role": "calibration"},
    "cal_tilt3": {"frac": 0.30, "tilt": (3.0, 0.0), "steps": 6, "role": "calibration"},
    "val_in": {"frac": 0.27, "tilt": (0.0, 0.0), "steps": 7, "role": "validation"},
    "val_deep": {"frac": 0.45, "tilt": (0.0, 0.0), "steps": 15, "role": "validation"},
    "val_tilt": {"frac": 0.30, "tilt": (10.0, 0.0), "steps": 10, "role": "validation"},
    # second pass: the model enriched by the adaptive run of "base" on new load points of the same case
    "val_deep_b": {"frac": 0.45, "tilt": (0.0, 0.0), "steps": 9, "role": "second_pass", "base": "val_deep"},
    "val_tilt_b": {"frac": 0.30, "tilt": (10.0, 0.0), "steps": 7, "role": "second_pass", "base": "val_tilt"},
}
POD_ENERGY_TOL = 1e-8  # discarded snapshot energy of the initial POD
ECSW_TOL = 3e-3  # stage-3 production ECSW tolerance
R_MAX = 60  # cap on the online basis size (half of the stage-3 sphere r = 120)
ACCEPTED_FORCE_ERR = 0.02  # stage-3 acceptance: < 2 % plate force error
ACCEPTED_DISP_ERR = 0.02  # same level for the max nodal displacement error
CANDIDATE_MARGIN_FRAC = 0.25  # candidate contact faces: gap at t = 1 below 0.25 travel + h (stage 3)


def mesh():
    return make_object_mesh("sphere", **MESH)


def make_case(om, cfg, solid=None) -> SqueezeCase:
    lo, hi = om.extent([0.0, 0.0, 1.0])
    depth = cfg["frac"] * (hi - lo)
    planes = plate_pair(om, [0.0, 0.0, 1.0], depth, tilt=tuple(np.radians(cfg["tilt"])), tilt_axis_angle=0.0)
    return SqueezeCase(om, SILICONE, planes, depth, FORMULATION, solid=solid)


def t_targets(cfg) -> np.ndarray:
    n = cfg["steps"]
    return np.linspace(1.0 / n, 1.0, n)


def plate_forces(case: SqueezeCase, u: np.ndarray, t: float) -> list[float]:
    """Normal force of each plate on the object, evaluated with the full contact operator (all faces)."""
    case.contact.evaluate(u, t, tangent=False)
    return [float(f @ p.normal) for f, p in zip(case.contact.last_info["force"], case.planes)]


# ---------------------------------------------------------------- full reference runs
def fom_run(name: str, cfg: dict, om) -> dict:
    path = CACHE / f"fom_{name}.npz"
    key = json.dumps({"frac": cfg["frac"], "tilt": list(cfg["tilt"]), "steps": cfg["steps"], "mesh": MESH})
    if path.exists():
        z = np.load(path, allow_pickle=False)
        if "key" in z and str(z["key"]) != key:
            raise RuntimeError(f"cache {path} was computed for another configuration; delete it by hand")
        return {"U": z["U"], "F": z["F"], "t": z["t"], "wall_s": float(z["wall_s"]), "newton": int(z["newton"]),
                "load": z["load"].tolist()}
    case = make_case(om, cfg)
    load0 = os.getloadavg()
    t0 = time.perf_counter()
    res = case.run(t_targets=t_targets(cfg), keep_states=True)
    wall = time.perf_counter() - t0
    if not res["ok"]:
        raise RuntimeError(f"full run {name} failed")
    U = np.stack([s["u"] for s in res["steps"]], 1)
    F = np.array([s["force_planes"] for s in res["steps"]])
    load = list(load0) + list(os.getloadavg())
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, key=np.array(key), U=U, F=F, t=t_targets(cfg), wall_s=wall, newton=res["stats"]["newton_iterations"], load=np.array(load))
    print(f"  FOM {name}: {wall:.1f} s, {res['stats']['newton_iterations']} Newton, load {load}", flush=True)
    return {"U": U, "F": F, "t": t_targets(cfg), "wall_s": wall, "newton": res["stats"]["newton_iterations"], "load": load}


def stage_fom() -> None:
    om = mesh()
    fom_run("train", TRAIN, om)
    for name, cfg in CASES.items():
        fom_run(name, cfg, om)


# ---------------------------------------------------------------- reduced runs
def offline(om, solid):
    """Initial POD basis and ECSW set from the training run."""
    U = fom_run("train", TRAIN, om)["U"]
    pod = IncrementalPOD.from_snapshots(U, POD_ENERGY_TOL, r_max=R_MAX)
    E, w, info = ecsw_reduce(solid, pod.Phi, pod.project(U), ECSW_TOL)
    return U, pod, E, w, info


def errors(u_r: np.ndarray, u_f: np.ndarray, F_r, F_f) -> dict:
    nod = np.linalg.norm((u_r - u_f).reshape(-1, 3), axis=1)
    umax = np.linalg.norm(u_f.reshape(-1, 3), axis=1).max()
    return {"disp_err": float(nod.max() / umax), "disp_err_l2": float(np.linalg.norm(u_r - u_f) / np.linalg.norm(u_f)),
            "force_err": float(np.max(np.abs(np.asarray(F_r) - np.asarray(F_f)) / np.abs(np.asarray(F_f))))}


def copy_model(m: dict) -> dict:
    pod = IncrementalPOD(m["pod"].Phi.copy(), m["pod"].sigma.copy(), r_max=R_MAX)
    return {"U": m["U"].copy(), "pod": pod, "E": m["E"].copy(), "w": m["w"].copy(), "einfo": m["einfo"]}


def run_case(name: str, cfg: dict, om, adapt: bool, eta_tol: float, check_every: int = 1, init: dict | None = None) -> dict:
    """Reduced run with the states kept for the error evaluation after the timed loop.

    ``init`` (a "model" entry of an earlier result) starts from an enriched basis / ECSW set / snapshot
    set instead of the offline training model."""
    case = make_case(om, cfg)
    solid = case.solid
    if init is None:
        U, pod, E, w, einfo = offline(om, solid)
    else:
        m = copy_model(init)
        U, pod, E, w, einfo = m["U"], m["pod"], m["E"], m["w"], m["einfo"]
    r0 = pod.r
    ref = fom_run(name, cfg, om)
    travel = 0.5 * case.depth
    cand = candidate_faces(om.nodes, om.contact_tris, case.planes, 1.0, CANDIDATE_MARGIN_FRAC * travel + case.h)
    rc = PenaltyContact(om.nodes, om.contact_tris[cand], case.planes, case.eps_n)
    rom = ECSWReducedStatic(solid, pod.Phi, E, w, [rc], ECSW_TOL)
    fom = StaticFullOrder(case.problem)
    drv = AdaptiveROM(rom, fom, pod, U, eta_tol, check_every=check_every, adapt=adapt)
    states, cands = [], []
    load0 = os.getloadavg()
    t0 = time.perf_counter()
    failed = None
    for tt in t_targets(cfg):
        try:
            drv.step(tt)
        except RuntimeError as exc:
            failed = str(exc)
            break
        states.append(drv.u.copy())  # accepted state (ROM reconstruction or FOM state after a fallback)
        cands.append(drv.u_candidate.copy())  # ROM state the indicator was evaluated on
    wall = time.perf_counter() - t0
    load = list(load0) + list(os.getloadavg())
    steps = []
    for k, (rec, u, uc) in enumerate(zip(drv.records, states, cands)):
        F = plate_forces(case, u, rec["t"])
        e = errors(u, ref["U"][:, k], F, ref["F"][k])  # accepted state
        ec = errors(uc, ref["U"][:, k], plate_forces(case, uc, rec["t"]), ref["F"][k])  # ROM candidate
        s = {kk: (float(v) if isinstance(v, (np.floating, float)) else v) for kk, v in rec.items()}
        s.update(e)
        s.update({"cand_" + kk: v for kk, v in ec.items()})
        s["force_planes"] = F
        s["force_planes_fom"] = ref["F"][k].tolist()
        steps.append(s)
    return {"name": name, "cfg": cfg, "adapt": adapt, "eta_tol": eta_tol, "check_every": check_every, "steps": steps,
            "wall_s": wall, "load": load, "failed": failed, "fom_wall_s": ref["wall_s"], "fom_newton": ref["newton"],
            "fom_load": ref["load"], "r0": int(r0),
            "r_final": int(drv.pod.r), "ecsw_offline": {k: v for k, v in einfo.items()}, "n_elements_offline": int(len(E)),
            "n_candidate_faces": int(len(cand)), "n_faces": int(len(om.contact_tris)), "fom_stats": fom.stats, "rom_stats": rom.stats,
            "pod_history": drv.pod.history, "init": "offline" if init is None else "enriched",
            "model": {"U": drv.snapshots, "pod": drv.pod, "E": rom.elements, "w": rom.weights, "einfo": einfo}, "singular_values_train": drv.pod.all_singular_values.tolist() if hasattr(drv.pod, "all_singular_values") else None}


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, float) and not np.isfinite(o):
        return None if np.isnan(o) else ("inf" if o > 0 else "-inf")
    return o


def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if k != "model"}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def dump(path: Path, obj) -> None:
    obj = _strip(obj)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(obj), indent=1))


# ---------------------------------------------------------------- calibration
def calibrate(runs: list[dict]) -> dict:
    """Threshold on the indicator from the accepted errors, two rules (both reported).

    Samples: every calibration step with a converged, stable reduced state (steps where the Newton or
    stability checks fail trigger the full model anyway): indicator eta and true errors e_F (plate
    force) and e_u (max nodal displacement) against the full model on the same load path.

    Rule A, worst-case effectivity: C_m = max_s e_m,s / eta_s, eta_tol = min_m tol_m / C_m, i.e. the
    linear bound e_m <= C_m eta holds on every calibration sample (conservative when the error grows
    faster than linearly with eta).

    Rule B, statistical error model in the spirit of ROMES (Drohmann & Carlberg 2015, SIAM/ASA JUQ 3,
    116-145, who map cheap indicators to a distribution of the true error; here ordinary least squares
    log10 e = a + b log10 eta with Gaussian residuals instead of their Gaussian process): eta_tol is
    the indicator value at which the one-sided 95 % upper prediction bound of e_m reaches tol_m;
    the smaller of the force and displacement values is used.
    Correlations are of log10 values (Pearson) and of ranks (Spearman)."""
    from scipy import stats

    eta, eF, eu = [], [], []
    for r in runs:
        for s in r["steps"]:
            if s.get("eta") is None or not np.isfinite(s["eta"]) or not s["rom_ok"] or not s["stable"]:
                continue
            eta.append(s["eta"])
            eF.append(s["force_err"])
            eu.append(s["disp_err"])
    eta, eF, eu = map(np.asarray, (eta, eF, eu))
    CF, Cu = float(np.max(eF / eta)), float(np.max(eu / eta))
    out = {"n_samples": int(len(eta)), "accepted_force_err": ACCEPTED_FORCE_ERR, "accepted_disp_err": ACCEPTED_DISP_ERR,
           "A_C_force": CF, "A_C_disp": Cu, "A_eta_tol_force": ACCEPTED_FORCE_ERR / CF, "A_eta_tol_disp": ACCEPTED_DISP_ERR / Cu,
           "A_eta_tol": float(min(ACCEPTED_FORCE_ERR / CF, ACCEPTED_DISP_ERR / Cu))}
    x = np.log10(eta)
    n = len(x)
    tq = stats.t.ppf(0.95, n - 2)
    for key, e, tol in (("force", eF, ACCEPTED_FORCE_ERR), ("disp", eu, ACCEPTED_DISP_ERR)):
        y = np.log10(e)
        b, a = np.polyfit(x, y, 1)
        res = y - (a + b * x)
        sd = float(np.sqrt(res @ res / (n - 2)))
        xm, sxx = x.mean(), float(((x - x.mean()) ** 2).sum())

        def upper(x0):
            return a + b * x0 + tq * sd * np.sqrt(1 + 1 / n + (x0 - xm) ** 2 / sxx)

        grid = np.linspace(x.min() - 1, x.max(), 4001)
        ok = upper(grid) <= np.log10(tol)
        x_tol = float(grid[ok].max()) if ok.any() and b > 0 else float("nan")
        out.update({f"B_{key}_slope": float(b), f"B_{key}_intercept": float(a), f"B_{key}_sd_log10": sd,
                    f"B_eta_tol_{key}": float(10 ** x_tol), f"corr_log_{key}": float(np.corrcoef(x, y)[0, 1]),
                    f"spearman_{key}": float(_spearman(eta, e))})
    out["B_eta_tol"] = float(min(out["B_eta_tol_force"], out["B_eta_tol_disp"]))
    out["eta_tol"] = out["B_eta_tol"]  # rule used by default in the validation (both are run, see stage_validate)
    return out


def _spearman(a, b) -> float:
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def stage_calibrate() -> None:
    om = mesh()
    runs = []
    for name, cfg in CASES.items():
        if cfg["role"] != "calibration":
            continue
        r = run_case(name, cfg, om, adapt=False, eta_tol=np.inf)
        runs.append(r)
        print(f"  pure ROM {name}: " + ", ".join(f"t={s['t']:.2f} eta={s.get('eta', np.nan):.2e} eF={s['force_err']:.2e} eu={s['disp_err']:.2e}"
                                                  for s in r["steps"]), flush=True)
    cal = calibrate(runs)
    print("  calibration:", cal, flush=True)
    dump(OUT / "calibration.json", {"calibration": cal, "runs": runs})


# ---------------------------------------------------------------- validation
def stage_validate(check_every: int = 1) -> None:
    """Pure ROM, adaptive ROM with the rule-B threshold ("adaptive") and with the rule-A threshold
    ("adaptive_A") on the validation cases; the full reference runs come from the cache."""
    om = mesh()
    cal = json.loads((OUT / "calibration.json").read_text())["calibration"]
    out = {"eta_tol": cal["B_eta_tol"], "eta_tol_A": cal["A_eta_tol"], "check_every": check_every, "runs": {}}
    for name, cfg in CASES.items():
        if cfg["role"] == "second_pass":
            base = out["runs"][cfg["base"]]["adaptive"]["model"]
            runs = {"pure": run_case(name, cfg, om, adapt=False, eta_tol=cal["B_eta_tol"], init=base),
                    "adaptive": run_case(name, cfg, om, adapt=True, eta_tol=cal["B_eta_tol"], check_every=check_every, init=base)}
            out["runs"][name] = runs
            for lab, r in runs.items():
                st = r["steps"]
                print(f"  {name} {lab} (enriched, r0 {r['r0']}): max eF {max(s['force_err'] for s in st):.2e}, max eu "
                      f"{max(s['disp_err'] for s in st):.2e}, FOM calls {sum(s['fom_called'] for s in st)}, r {r['r_final']}, "
                      f"wall {r['wall_s']:.2f} s (FOM {r['fom_wall_s']:.1f} s)", flush=True)
            continue
        if cfg["role"] != "validation":
            continue
        runs = {"pure": run_case(name, cfg, om, adapt=False, eta_tol=cal["B_eta_tol"]),
                "adaptive": run_case(name, cfg, om, adapt=True, eta_tol=cal["B_eta_tol"], check_every=check_every)}
        if check_every == 1:
            runs["adaptive_A"] = run_case(name, cfg, om, adapt=True, eta_tol=cal["A_eta_tol"])
        out["runs"][name] = runs
        for lab, r in runs.items():
            st = r["steps"]
            print(f"  {name} {lab}: max eF {max(s['force_err'] for s in st):.2e}, max eu {max(s['disp_err'] for s in st):.2e}, "
                  f"FOM calls {sum(s['fom_called'] for s in st)}, r {r['r_final']}, wall {r['wall_s']:.2f} s (FOM {r['fom_wall_s']:.1f} s)",
                  flush=True)
    dump(OUT / ("validation.json" if check_every == 1 else f"validation_check{check_every}.json"), out)


# ---------------------------------------------------------------- report
BLACK, RED, BLUE = "#000000", "#C62828", "#0000FF"


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(False)


def _num(v):
    return np.inf if v in ("inf", None) else float(v)


def summarise(r: dict) -> dict:
    st = r["steps"]
    rs = r["rom_stats"]
    fs = r["fom_stats"]
    return {"max_force_err": max(s["force_err"] for s in st), "max_disp_err": max(s["disp_err"] for s in st),
            "final_force_err": st[-1]["force_err"], "final_disp_err": st[-1]["disp_err"],
            "fom_calls": int(sum(bool(s["fom_called"]) for s in st)), "steps": len(st), "r0": r["r0"], "r_final": r["r_final"],
            "r_path": [int(s["r"]) for s in st], "wall_s": r["wall_s"], "rom_solve_s": rs["rom_time_s"],
            "indicator_s": fs["indicator_time_s"], "indicator_calls": fs["indicator_calls"], "fom_s": fs["fom_time_s"],
            "update_s": rs["update_time_s"], "ecsw_resolves": rs["ecsw_resolves"], "fom_ref_wall_s": r["fom_wall_s"],
            "rom_newton": rs["rom_newton_iterations"], "fom_newton_in_adaptive": fs["fom_newton_iterations"],
            "fom_ref_newton": r["fom_newton"], "reasons": [s["reasons"] for s in st], "load": r["load"], "fom_load": r["fom_load"],
            # alarms judged with the true error of the ROM candidate state against the accepted errors
            "false_alarms": int(sum(bool(s["fom_called"]) and s["cand_force_err"] <= ACCEPTED_FORCE_ERR
                                    and s["cand_disp_err"] <= ACCEPTED_DISP_ERR for s in st)),
            "true_alarms": int(sum(bool(s["fom_called"]) and (s["cand_force_err"] > ACCEPTED_FORCE_ERR
                                                              or s["cand_disp_err"] > ACCEPTED_DISP_ERR) for s in st)),
            "missed": int(sum((not s["fom_called"]) and (s["force_err"] > ACCEPTED_FORCE_ERR or s["disp_err"] > ACCEPTED_DISP_ERR)
                              for s in st)),
            "init": r.get("init", "offline")}


def report() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    calj = json.loads((OUT / "calibration.json").read_text())
    val = json.loads((OUT / "validation.json").read_text())
    cal = calj["calibration"]
    eta_tol = val["eta_tol"]
    summary = {"calibration": cal, "eta_tol": eta_tol, "eta_tol_A": val["eta_tol_A"], "cases": {}}
    for name, rr in val["runs"].items():
        summary["cases"][name] = {"cfg": CASES[name], **{k: summarise(v) for k, v in rr.items()}}
    v1 = OUT / "validation_check4.json"
    if v1.exists():
        vv = json.loads(v1.read_text())
        summary["check_every_4"] = {n: summarise(rr["adaptive"]) for n, rr in vv["runs"].items()}
    dump(OUT / "summary.json", summary)

    # indicator vs true error: calibration (pure ROM) and validation (pure ROM, adaptive accepted ROM steps)
    fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.6))
    for ax, key, tol, lab in ((axs[0], "force_err", ACCEPTED_FORCE_ERR, "plate force error"),
                              (axs[1], "disp_err", ACCEPTED_DISP_ERR, "max nodal displacement error")):
        def pts(runs, cand=False):
            x, y = [], []
            for r in runs:
                for s in r["steps"]:
                    e = _num(s.get("eta"))
                    if not np.isfinite(e) or not s["rom_ok"] or not s["stable"]:
                        continue
                    x.append(e)
                    y.append(max(s[("cand_" if cand else "") + key], 1e-12))
            return np.array(x), np.array(y)
        x, y = pts(calj["runs"])
        ax.loglog(x, y, "o", ms=4, mfc="none", color=RED, label="pure ROM, calibration cases")
        x, y = pts([rr["pure"] for rr in val["runs"].values()])
        ax.loglog(x, y, "s", ms=4, color=RED, alpha=0.6, label="pure ROM, validation cases")
        x, y = pts([rr["adaptive"] for rr in val["runs"].values()], cand=True)
        ax.loglog(x, y, "^", ms=4, color=BLUE, label="adaptive ROM (state before any fallback)")
        k2 = "force" if key == "force_err" else "disp"
        xx = np.logspace(np.log10(ax.get_xlim()[0]), np.log10(ax.get_xlim()[1]), 50)
        ax.loglog(xx, cal[f"A_C_{k2}"] * xx, ":", color=BLACK, lw=1, label="rule A: worst-case linear bound")
        ax.loglog(xx, 10 ** (cal[f"B_{k2}_intercept"] + cal[f"B_{k2}_slope"] * np.log10(xx)), "-", color="#777777", lw=1,
                  label="rule B: log-log fit")
        ax.axvline(val["eta_tol_A"], color=BLACK, lw=1, ls=":", label="threshold, rule A")
        ax.axvline(eta_tol, color=BLACK, lw=1, ls="--", label="threshold, rule B (used)")
        ax.axhline(tol, color="#777777", lw=1, ls="-.", label="accepted error")
        ax.set_xlabel("residual indicator (full residual / contact force)")
        ax.set_ylabel(lab + " (relative)")
        _style(ax)
    axs[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "indicator_vs_error.png", dpi=160)
    plt.close(fig)

    # paths of the validation cases
    names = [n for n in val["runs"] if CASES[n]["role"] == "validation"]
    fig, axs = plt.subplots(3, len(names), figsize=(3.3 * len(names), 7.6), squeeze=False)
    for j, name in enumerate(names):
        rr = val["runs"][name]
        cfg = CASES[name]
        sq = 100 * cfg["frac"] * np.asarray([s["t"] for s in rr["pure"]["steps"]])
        Ff = np.array([s["force_planes_fom"][0] for s in rr["pure"]["steps"]])
        Fp = np.array([s["force_planes"][0] for s in rr["pure"]["steps"]])
        sqa = 100 * cfg["frac"] * np.asarray([s["t"] for s in rr["adaptive"]["steps"]])
        Fa = np.array([s["force_planes"][0] for s in rr["adaptive"]["steps"]])
        call = np.array([bool(s["fom_called"]) for s in rr["adaptive"]["steps"]])
        ax = axs[0, j]
        ax.plot(sq, Ff, "-", color=BLACK, label="full model")
        ax.plot(sq, Fp, "--", color=RED, label="pure ROM")
        ax.plot(sqa, Fa, "-", color=BLUE, lw=1, label="adaptive ROM")
        ax.plot(sqa[call], Fa[call], "o", ms=4, mfc="none", color=BLUE, label="full solve called")
        ax.set_title(f"{name}: {100 * cfg['frac']:.0f} % squeeze, tilt {cfg['tilt'][0]:.0f} deg", fontsize=9)
        ax.set_ylabel("top plate force (N)")
        ax = axs[1, j]
        ax.semilogy(sq, [max(s["force_err"], 1e-9) for s in rr["pure"]["steps"]], "--", color=RED, label="pure ROM")
        ax.semilogy(sqa, [max(s["force_err"], 1e-9) for s in rr["adaptive"]["steps"]], "-", color=BLUE, label="adaptive ROM")
        ax.axhline(ACCEPTED_FORCE_ERR, color="#777777", lw=1, label="accepted error")
        ax.set_ylabel("plate force error (relative,\nfull-model steps drawn at 1e-9)")
        ax = axs[2, j]
        ax.step(sqa, [s["r"] for s in rr["adaptive"]["steps"]], where="post", color=BLUE, label="adaptive ROM")
        ax.axhline(rr["pure"]["r0"], color=RED, ls="--", label="pure ROM")
        ax.set_ylabel("basis size")
        from matplotlib.ticker import MaxNLocator

        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("squeeze (percent of the diameter)")
        for a in axs[:, j]:
            _style(a)
        if j == 0:
            for a in axs[:, j]:
                a.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "adaptive_paths.png", dpi=160)
    plt.close(fig)
    for name, c in summary["cases"].items():
        print(name, {k: c["pure"][k] for k in ("max_force_err", "max_disp_err", "rom_solve_s")},
              {k: c["adaptive"][k] for k in ("max_force_err", "max_disp_err", "fom_calls", "r_final", "wall_s")}, c["pure"]["fom_ref_wall_s"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["fom", "calibrate", "validate", "report"], required=True)
    ap.add_argument("--check-every", type=int, default=1)
    a = ap.parse_args()
    if a.stage == "fom":
        stage_fom()
    elif a.stage == "calibrate":
        stage_calibrate()
    elif a.stage == "validate":
        stage_validate(a.check_every)
    else:
        report()


if __name__ == "__main__":
    main()
