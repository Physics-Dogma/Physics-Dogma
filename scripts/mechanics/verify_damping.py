#!/usr/bin/env python
"""Small verification runs of the damping of the dynamic FEM objects (coarse meshes, short runs).

    python scripts/mechanics/verify_damping.py drop                 # a. restitution of the contact, bounces of soft balls
    python scripts/mechanics/verify_damping.py sway                 # b. held object kicked: decay time of the sway
    python scripts/mechanics/verify_damping.py drag                 # c. terminal velocity with air drag, free-fall check
    python scripts/mechanics/verify_damping.py flight               # d. free flight with spin: energy kept
    python scripts/mechanics/verify_damping.py all --native both    # every case, Python step and native C++ step

Scenes in ``src/grasp/damping_scenes.py``: a 12 mm sphere with 4 cells across (2187 DOFs) and a
30 x 24 x 20 mm box with 4 x 3 x 3 cells (1323 DOFs), linear rubber (E 1 MPa, nu 0.45) or neo-Hookean
rubber / silicone (E 1 / 0.1 MPa, nu 0.49); for the restitution of the contact law a stiff linear
sphere (E 100 MPa) on a soft contact layer (support penalty factor 1e-4) without gravity. ``--native 0`` runs the Python step (``FEM_NATIVE=0``),
``1`` the C++ step, ``both`` each in turn. Tables are printed (Markdown) and the numbers written to
``--out`` (JSON, default ``results/validation/damping/verify_<case>.json``).

Acceptance checks (printed with PASS / FAIL):

* drop (contact restitution, from the mean velocity after the impact): invariant to legacy face inputs (e = 0.3, 0.5, 0.8) at the control step 10 ms, and within 0.03 between 10, 5 and 2.5 ms and the
  run with the impact substep halved (``--refine``, default ``impact_substeps=40``). The bounces of the
  soft example materials under gravity are reported without a check (their elastic body, not the
  contact law, sets the bounce);
* drag: free fall accelerates at exactly g (no drag), terminal velocity within 1 % of the analytic one;
* flight: the default stiffness-proportional damping does not damp the spin of the nonlinear model
  (spin kept not below the run with beta = 0 by more than 0.02; backward Euler itself loses some spin at
  ``omega h = 0.2`` rad per step); the rigid translation loses only the backward-Euler gravity error
  ``W g h t / 2``.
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


def _fmt(v, nd=4):
    if v is None:
        return "-"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return str(v)
        return f"{v:.{nd}g}"
    return str(v)


def table(rows: list[dict], cols: list[tuple[str, str]]) -> str:
    head = "| " + " | ".join(c[1] for c in cols) + " |"
    sep = "|" + "|".join("---" for _ in cols) + "|"
    body = ["| " + " | ".join(_fmt(r.get(c[0])) for c in cols) + " |" for r in rows]
    return "\n".join([head, sep] + body)


def _clean(r: dict) -> dict:
    out = {}
    for k, v in r.items():
        if k == "record":
            continue
        if isinstance(v, np.generic):
            v = v.item()
        elif isinstance(v, np.ndarray):
            v = v.tolist()
        out[k] = v
    return out


def _kw(pairs) -> dict:
    out = {}
    for p in pairs or []:
        k, v = p.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def _check(name: str, ok: bool, detail: str, checks: list) -> None:
    checks.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")


# ------------------------------------------------------------------ a. drop
def _drop(ds, mat, e, v, dt, gravity, kw, alpha, refined=False) -> dict:
    t0 = time.perf_counter()
    try:
        r = ds.run_drop(mat, e, v, dt, gravity=gravity, alpha=alpha, obj_kw=kw)
    except Exception as exc:  # noqa: BLE001 - reported in the table
        r = {"material": mat, "e": e, "v_imp": v, "dt": dt, "gravity": gravity, "failed": f"{type(exc).__name__}: {exc}"}
    r["run_s"] = time.perf_counter() - t0
    r["refined"] = refined
    if "e_eff" in r:
        r["err"] = r["e_eff"] - r["e"]
    print(f"  drop {mat:13s} {'g' if gravity else '0g'} e {e:.2f} v {v:.2f} dt {1e3 * dt:5.2f} ms"
          f"{' refined' if refined else ''}: e_eff {_fmt(r.get('e_eff'))} ({r['run_s']:.1f} s)"
          f"{'  ' + r['failed'] if r.get('failed') else ''}", flush=True)
    return _clean(r)


DROP_COLS = [("material", "material"), ("E", "E [Pa]"), ("support_factor", "support factor"), ("gravity", "gravity"),
             ("v_imp", "v [m/s]"), ("e", "e"), ("dt", "dt [s]"), ("refined", "N_c x 2"), ("e_eff", "e measured"),
             ("err", "e meas. - e"), ("substeps_mean", "substeps/step"), ("substeps_max", "max substeps"),
             ("newton_mean", "Newton/step"), ("newton_per_substep_max", "max Newton/substep"),
             ("wall_mean_ms", "wall/step [ms]"), ("failed", "failed")]


def case_drop(args, ds, checks) -> list[dict]:
    """Contact restitution (zero gravity, a stiff body on a soft contact layer: the restitution is that of
    the contact law; acceptance checks) and bounces of the soft example materials on the default support
    under gravity (no acceptance: the elastic body dominates, see the module docstring of the scenes)."""
    rows = []
    obj_kw = _kw(args.obj)
    contact_kw = {"support_factor": args.support_factor, **obj_kw}
    for mat in args.contact_materials:
        for v in args.speeds:
            for e in args.restitutions:
                for dt in args.dts:
                    rows.append(_drop(ds, mat, e, v, dt, False, contact_kw, args.alpha))
                if args.refine:
                    rows.append(_drop(ds, mat, e, v, args.dts[0], False, {**contact_kw, **_kw(args.refine)},
                                      args.alpha, refined=True))
    contact_rows = list(rows)
    for mat in args.materials if args.materials is not None else ["rubber-linear", "silicone"]:
        for v in args.speeds:
            for e in args.restitutions:
                rows.append(_drop(ds, mat, e, v, args.dts[0], True, obj_kw, args.alpha))
    print()
    print(table(rows, DROP_COLS))
    for mat in args.contact_materials:
        for v in args.speeds:
            for e in args.restitutions:
                sel = [r for r in contact_rows if r["material"] == mat and r["v_imp"] == v and r["e"] == e]
                base = [r for r in sel if not r["refined"] and r["dt"] == args.dts[0] and "e_eff" in r]
                if not base:
                    _check(f"restitution {mat} e={e} v={v}", False, "run failed", checks)
                    continue
                b = base[0]["e_eff"]
                group = [r["e_eff"] for r in contact_rows if r["material"] == mat and r["v_imp"] == v
                         and not r["refined"] and r["dt"] == args.dts[0] and "e_eff" in r]
                _check(f"FEM rebound {mat} v={v} dt={args.dts[0]}", max(group) - min(group) < 1e-10,
                       f"measured speed ratio {b:.3f}", checks)
                others = [r for r in sel if r is not base[0]]
                if others:
                    bad = [r for r in others if "e_eff" not in r]
                    d = max([abs(r["e_eff"] - b) for r in others if "e_eff" in r], default=0.0)
                    _check(f"restitution {mat} e={e} v={v} convergence", d < 0.03 and not bad,
                           f"max change {d:.3f} over dt {[r['dt'] for r in others if not r['refined']]}"
                           f"{' + N_c x 2' if any(r['refined'] for r in others) else ''} (< 0.03)"
                           f"{', failed runs' if bad else ''}", checks)
    return rows


# ------------------------------------------------------------------ b. sway
SWAY_CONFIGS = [  # label, alpha, e (None: no contact damping), tau_T
    ("old: alpha 2, no contact damping", 2.0, 1.0, 0.0),
    ("alpha 0, no contact damping", 0.0, 1.0, 0.0),
    ("alpha 0, e 0.5, tau_T 0", 0.0, 0.5, 0.0),
]


def case_sway(args, ds, checks) -> list[dict]:
    rows = []
    taus = args.taus
    configs = SWAY_CONFIGS + [(f"alpha 0, e 0.5, tau_T {t:g}", 0.0, 0.5, t) for t in taus if t > 0]
    for mat, shape in [(m, sh) for m in (args.materials or ["rubber-linear", "silicone"]) for sh in args.sway_shapes]:
        for kick in ("vertical", "rotational"):
            for dt in args.sway_dts:
                for label, alpha, e, tau in configs:
                    t0 = time.perf_counter()
                    try:
                        r = ds.run_sway(mat, alpha=alpha, e=e, tau_T=tau, kick=kick, dt=dt, t_after=args.t_after,
                                        shape=shape, grip_offset=args.grip_offset, obj_kw=_kw(args.obj))
                    except Exception as exc:  # noqa: BLE001
                        r = {"material": mat, "shape": shape, "kick": kick, "failed": f"{type(exc).__name__}: {exc}"}
                    r.update(config=label, dt=dt, run_s=time.perf_counter() - t0)
                    rows.append(_clean(r))
                    print(f"  sway {mat:13s} {shape:6s} {kick:10s} dt {1e3 * dt:5.2f} ms {label:34s}: t_10 {_fmt(r.get('t_decay_10'))} s"
                          f" A0 {_fmt(r.get('A0'))} ({r['run_s']:.1f} s){'  ' + str(r['failed']) if r.get('failed') else ''}",
                          flush=True)
    print()
    print(table(rows, [("material", "material"), ("shape", "shape"), ("kick", "kick"), ("dt", "dt [s]"), ("config", "damping"),
                       ("grip_before", "grip [N]"), ("A0", "first amplitude"), ("t_decay_e", "t to 1/e [s]"),
                       ("t_decay_10", "t to 10 % [s]"), ("zero_crossings", "crossings"), ("x_final", "final offset"),
                       ("newton_mean", "Newton/step"), ("newton_max", "max Newton"), ("substeps_mean", "substeps/step"),
                       ("wall_mean_ms", "wall/step [ms]"), ("failed", "failed")]))
    for r in rows:
        if r.get("failed"):
            _check(f"sway {r['material']} {r['kick']} {r['config']}", False, r["failed"], checks)
    return rows


# ------------------------------------------------------------------ c. drag
def case_drag(args, ds, checks) -> list[dict]:
    rows = []
    for mat in args.materials or ["rubber-linear", "silicone"]:
        r = ds.run_freefall(mat, dt=0.01, obj_kw=_kw(args.obj))
        rows.append(_clean({**r, "cd": 0.0, "alpha": 0.0}))
        _check(f"free fall {mat}", abs(r["accel"] / r["g"] - 1.0) < 1e-6,
               f"a / g = {r['accel'] / r['g']:.6f} (W / (M g) = {r['W_over_Mg']:.6f})", checks)
        for cd in args.cds:
            for alpha in (0.0, 2.0):
                t0 = time.perf_counter()
                r = ds.run_drag(mat, cd, alpha=alpha, dt=0.01, obj_kw=_kw(args.obj))
                r["run_s"] = time.perf_counter() - t0
                rows.append(_clean(r))
                print(f"  drag {mat:13s} Cd {cd:g} alpha {alpha:g}: v_end {r['v_end']:.4f} m/s, analytic "
                      f"{r['v_t_with_alpha']:.4f} ({r['run_s']:.1f} s)", flush=True)
                if alpha == 0.0:
                    _check(f"terminal velocity {mat} Cd {cd:g}", abs(r["rel_err"]) < 0.01,
                           f"v_end {r['v_end']:.4f} vs {r['v_t']:.4f} m/s (rel. err {100 * r['rel_err']:.2f} %)", checks)
    print()
    print(table(rows, [("material", "material"), ("cd", "C_d"), ("alpha", "alpha"), ("mass", "M [kg]"),
                       ("A_used", "A [m^2]"), ("accel", "free-fall a [m/s^2]"), ("v_t", "v_t analytic (alpha 0)"),
                       ("v_t_with_alpha", "v_t analytic (with alpha)"), ("v_end", "v measured"),
                       ("rel_err", "rel. err"), ("t_end", "t [s]"), ("newton_mean", "Newton/step"),
                       ("wall_mean_ms", "wall/step [ms]")]))
    return rows


# ------------------------------------------------------------------ d. flight
def case_flight(args, ds, checks) -> list[dict]:
    rows = []
    for mat in args.materials or ["rubber-linear", "rubber", "silicone"]:
        for alpha in (0.0, 2.0):
            for beta in (None, 0.0):
                kw = {**_kw(args.obj)}
                if beta is not None:
                    kw["beta"] = beta
                t0 = time.perf_counter()
                r = ds.run_flight(mat, alpha=alpha, dt=0.01, obj_kw=kw)
                r["beta"] = "dt/2" if beta is None else beta
                r["run_s"] = time.perf_counter() - t0
                rows.append(_clean(r))
                print(f"  flight {mat:13s} alpha {alpha:g} beta {r['beta']}: E loss {100 * r['E_loss_per_s']:.2f} %/s,"
                      f" spin kept {_fmt(r['spin_kept'])}", flush=True)
    print()
    print(table(rows, [("material", "material"), ("model", "model"), ("alpha", "alpha"), ("beta", "beta"),
                       ("spin", "spin [rad/s]"), ("E_loss_per_s", "rigid E loss / s (of KE0)"),
                       ("trans_E_loss_frac", "transl. E loss (0.3 s)"),
                       ("be_gravity_loss_expected", "BE gravity loss expected"),
                       ("rot_KE_loss_frac", "rot. KE loss (0.3 s)"), ("spin_kept", "spin kept"),
                       ("newton_mean", "Newton/step"), ("wall_mean_ms", "wall/step [ms]")]))
    for mat in {r["material"] for r in rows}:
        a = [r for r in rows if r["material"] == mat and r["alpha"] == 0.0]
        on = [r for r in a if r["beta"] == "dt/2"]
        off = [r for r in a if r["beta"] == 0.0]
        if on and off and np.isfinite(on[0]["spin_kept"]):
            ok = on[0]["spin_kept"] >= off[0]["spin_kept"] - 0.02  # the rest is backward Euler's own loss
            _check(f"spin not damped by beta ({mat})", ok,
                   f"spin kept {on[0]['spin_kept']:.3f} (beta dt/2) vs {off[0]['spin_kept']:.3f} (beta 0)", checks)
        if on:
            r = on[0]
            _check(f"rigid translation loss = backward Euler gravity loss ({mat})",
                   abs(r["trans_E_loss_frac"] - r["be_gravity_loss_expected"]) < 0.1 * r["be_gravity_loss_expected"] + 1e-3,
                   f"{r['trans_E_loss_frac']:.4f} vs {r['be_gravity_loss_expected']:.4f}", checks)
    return rows


CASES = {"drop": case_drop, "sway": case_sway, "drag": case_drag, "flight": case_flight}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case", choices=list(CASES) + ["all"])
    ap.add_argument("--native", choices=["0", "1", "both"], default="0", help="Python step (0), C++ step (1) or both")
    ap.add_argument("--materials", nargs="*", default=None, help="rubber-linear, rubber, silicone")
    ap.add_argument("--speeds", type=float, nargs="*", default=[0.5, 1.5])
    ap.add_argument("--restitutions", type=float, nargs="*", default=[0.3, 0.5, 0.8])
    ap.add_argument("--dts", type=float, nargs="*", default=[0.01, 0.005, 0.0025], help="control steps of the drop")
    ap.add_argument("--refine", nargs="*", default=["impact_substeps=40"], metavar="KEY=VALUE",
                    help="dynamic-object options that halve the impact substep (drop at the first dt)")
    ap.add_argument("--contact-materials", nargs="*", default=["stiff-linear"],
                    help="drop: bodies of the contact-restitution runs (zero gravity)")
    ap.add_argument("--support-factor", type=float, default=1e-4,
                    help="drop: support penalty factor of the contact-restitution runs (contact layer softer than the body)")
    ap.add_argument("--obj", nargs="*", default=None, metavar="KEY=VALUE", help="extra DynamicFEMObject options")
    ap.add_argument("--alpha", type=float, default=0.0, help="Rayleigh alpha of the drop runs")
    ap.add_argument("--taus", type=float, nargs="*", default=[0.0, 1e-3, 3e-3, 1e-2, 3e-2], help="tau_T of the sway runs")
    ap.add_argument("--sway-dts", type=float, nargs="*", default=[0.01])
    ap.add_argument("--sway-shapes", nargs="*", default=["box"], help="box, sphere")
    ap.add_argument("--grip-offset", type=float, default=0.0, help="sway: pad centre above the centroid [m]")
    ap.add_argument("--t-after", type=float, default=0.5, help="sway: time simulated after the kick [s]")
    ap.add_argument("--cds", type=float, nargs="*", default=[1.0, 10.0])
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    cases = list(CASES) if args.case == "all" else [args.case]
    modes = ["0", "1"] if args.native == "both" else [args.native]
    results = {}
    all_checks = []
    for mode in modes:
        os.environ["FEM_NATIVE"] = mode  # read when an object is placed (src/native_fem.enabled)
        from src.grasp import damping_scenes as ds
        from src.native_fem import AVAILABLE

        if mode == "1" and not AVAILABLE:
            print("native module not built: skipping the C++ runs (scripts/build/build_fem_native.py)")
            continue
        label = "C++" if mode == "1" else "Python"
        for case in cases:
            print(f"\n## {case} ({label} step)\n", flush=True)
            checks = []
            rows = CASES[case](args, ds, checks)
            results[f"{case}/{label}"] = {"rows": rows, "checks": checks}
            all_checks += [{**c, "case": case, "step": label} for c in checks]
    n_fail = sum(not c["pass"] for c in all_checks)
    print(f"\n{len(all_checks) - n_fail} of {len(all_checks)} checks passed")
    out = args.out or ROOT / "results" / "validation" / "damping" / f"verify_{args.case}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"argv": sys.argv[1:] if argv is None else list(argv), "results": results,
                               "checks": all_checks}, indent=1, default=float))
    print(f"written {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
