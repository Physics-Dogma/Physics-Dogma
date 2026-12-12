#!/usr/bin/env python
"""Accuracy of the GPU hair solver (src/rod/hair_gpu.py) against the CPU reference (results -> results/long_gpu/validation/).

    python examples/p_hair/validate_gpu.py run --engine cpu --substeps 8              # the reference (exact Newton)
    python examples/p_hair/validate_gpu.py run --engine gpu --substeps 8 --sweeps 3   # the GPU sweeps
    python examples/p_hair/validate_gpu.py run ... --no-contact                       # fibre-fibre contact off
    python examples/p_hair/validate_gpu.py compare                                    # tables -> validation/summary.json
    python examples/p_hair/validate_gpu.py residual                                   # GPU residual against the reference's
    python examples/p_hair/validate_gpu.py dissipation                                # energy balance of the booked runs

``run`` simulates the long tress scene (14 fibres, the arm, 2 s pre-roll, 11 s) and saves every step's fibre tips,
clamp wrench, contact count and (every 10 steps) the hair's energy; with ``--book`` also the work of the air drag,
the contact forces and the clamp (the energy balance of research.md section 6). ``compare`` puts every GPU run against
the CPU reference with the same substeps (same time discretisation: the GPU solver converges to it) and the reference
against the default 1 ms reference (the time step's own effect). ``residual`` evaluates the GPU residual (every force
term) and the CPU reference's at the same perturbed state with contacts.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from src.rod.hair_scene import HairScene, HairSettings  # noqa: E402

OUT = HERE / "results" / "long_gpu" / "validation"
KEYS = ("W_drag", "W_rr_n", "W_rr_f", "W_clamp")


def case_name(engine, substeps, sweeps, contact) -> str:
    return f"{engine}_sub{substeps}" + (f"_sw{sweeps}" if engine == "gpu" else "") + ("" if contact else "_nocontact")


def run(engine: str, substeps: int, sweeps: int, contact: bool, book: bool, fibres: int = 14, t_end: float = 11.0) -> Path:
    s = HairSettings(variant="long", n_fibres=fibres, t_end=t_end, engine=engine, gpu_substeps=substeps, gpu_sweeps=sweeps,
                     gpu_diag=book, substeps=substeps if engine == "cpu" else 1, k_rod=2.0 if contact else 0.0,
                     preroll_ramp=0.0)          # the same pre-roll as the CPU reference (no curvature ramp)
    sc = HairScene(s)
    sc.plan()
    sc.settle()
    n = int(round(t_end / s.dt))
    nf = len(sc.rods.rods)
    T = np.zeros(n)
    tips = np.zeros((n, nf, 3), np.float64)
    F = np.zeros((n, 3))
    M = np.zeros((n, 3))
    nrr = np.zeros(n, int)
    pen = np.zeros(n)
    res = np.full(n, np.nan)
    W = np.zeros((n, len(KEYS)))
    E = []
    t0 = time.time()
    for k in range(n):
        info = sc.step()
        T[k] = sc.t
        if engine == "gpu":
            tips[k] = sc.rods.all_nodes()[:, -1]
            res[k] = info.get("res_final", np.nan)
        else:
            tips[k] = np.array([sc.rods.x_of(j)[-1] for j in range(nf)])
        F[k], M[k] = sc.W
        nrr[k] = info["stats"]["n_rr"]
        pen[k] = info["stats"]["pen_rr"]
        if book:
            W[k] = [float(info.get(key, 0.0)) for key in KEYS]
        if k % 10 == 9 or book:
            e = sc.rods.energies()
            E.append((sc.t, e["kinetic"], e["gravity"], e["elastic"]))
        if k % 1000 == 999:
            print(f"  [{case_name(engine, substeps, sweeps, contact)}] t = {sc.t:.2f} s, {time.time() - t0:.0f} s wall", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / (case_name(engine, substeps, sweeps, contact) + ("_book" if book else "") + ".npz")
    extra = {}
    if engine == "gpu":
        extra = {"cut_retries": sc.rods.n_cut_retries, "list_retries": sc.rods.n_list_retries}
    np.savez_compressed(path, t=T, tips=tips, F=F, M=M, n_rr=nrr, pen=pen, res=res, W=W, E=np.array(E),
                        weight=sc.hair_weight(), meta=json.dumps({"engine": engine, "substeps": substeps, "sweeps": sweeps,
                                                                 "contact": contact, "wall_s": time.time() - t0, **extra}))
    print(f"  -> {path} ({time.time() - t0:.0f} s)", flush=True)
    return path


def _load(name):
    p = OUT / f"{name}.npz"
    if not p.exists():
        p = OUT / f"{name}_book.npz"
    if not p.exists():
        return None
    d = dict(np.load(p, allow_pickle=True))
    d["meta"] = json.loads(str(d["meta"]))
    return d


def metrics(a, ref) -> dict:
    """Differences of run a against run ref (same time samples)."""
    dtip = np.linalg.norm(a["tips"] - ref["tips"], axis=2)              # (n, nf) [m]
    amp = np.linalg.norm(ref["tips"] - ref["tips"][:1], axis=2).max()   # largest tip excursion of the reference [m]
    w = float(ref["weight"])
    dF = np.linalg.norm(a["F"] - ref["F"], axis=1)
    out = {"tip_err_max_mm": 1e3 * float(dtip.max()), "tip_err_rms_mm": 1e3 * float(np.sqrt(np.mean(dtip ** 2))),
           "tip_excursion_ref_mm": 1e3 * float(amp),
           "clamp_F_err_rms_rel_weight": float(np.sqrt(np.mean(dF ** 2)) / w), "clamp_F_err_max_rel_weight": float(dF.max() / w),
           "contacts_mean": float(a["n_rr"].mean()), "contacts_max": int(a["n_rr"].max()),
           "contacts_mean_ref": float(ref["n_rr"].mean()), "contacts_max_ref": int(ref["n_rr"].max()),
           "pen_max_um": 1e6 * float(a["pen"].max()), "pen_max_ref_um": 1e6 * float(ref["pen"].max())}
    # tip error at fixed times (growth over the run)
    for tq in (1.0, 2.5, 4.0, 6.14, 8.0, 9.5, 11.0):
        k = min(int(round(tq / 1e-3)) - 1, len(a["t"]) - 1)
        out[f"tip_err_max_mm_t{tq:g}"] = 1e3 * float(dtip[k].max())
    if len(a["E"]) and len(ref["E"]):
        Ea = a["E"][:, 1:].sum(1)
        Er = np.interp(a["E"][:, 0], ref["E"][:, 0], ref["E"][:, 1:].sum(1))
        Ek_r = np.interp(a["E"][:, 0], ref["E"][:, 0], ref["E"][:, 1])
        out["energy_err_max_J"] = float(np.abs(Ea - Er).max())
        out["kinetic_ref_max_J"] = float(Ek_r.max())
        out["kinetic_err_max_J"] = float(np.abs(a["E"][:, 1] - Ek_r).max())
    if np.isfinite(a["res"]).any():
        r = a["res"][np.isfinite(a["res"])]
        out["res_final_median_N"] = float(np.median(r))
        out["res_final_p99_N"] = float(np.percentile(r, 99))
        out["res_final_max_N"] = float(r.max())
    out.update({k: v for k, v in a["meta"].items() if k in ("cut_retries", "list_retries")})
    return out


def compare() -> dict:
    out = {}
    for contact in (True, False):
        for sub in (8, 16):
            ref = _load(case_name("cpu", sub, 0, contact))
            if ref is None:
                continue
            for sw in (1, 2, 3, 4, 6, 8, 12, 16):
                a = _load(case_name("gpu", sub, sw, contact))
                if a is not None:
                    out[f"{case_name('gpu', sub, sw, contact)} vs {case_name('cpu', sub, 0, contact)}"] = metrics(a, ref)
            r1 = _load(case_name("cpu", 1, 0, contact))
            if r1 is not None:
                out[f"{case_name('cpu', 1, 0, contact)} vs {case_name('cpu', sub, 0, contact)}"] = metrics(r1, ref)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(f"{k:45s} tip max {v['tip_err_max_mm']:.4f} mm (rms {v['tip_err_rms_mm']:.4f}, excursion {v['tip_excursion_ref_mm']:.1f}); "
              f"clamp F rms {100 * v['clamp_F_err_rms_rel_weight']:.3f} % of weight; contacts {v['contacts_mean']:.1f}/{v['contacts_max']} "
              f"(ref {v['contacts_mean_ref']:.1f}/{v['contacts_max_ref']})")
    return out


def residual_check() -> dict:
    """The GPU residual (inertia, stretching, bending, twisting, drag, contact, friction) against the reference's
    RodSystem.residual at the same state: a state of the long scene with contacts, perturbed, a substep of 0.125 ms."""
    from src.rod import hair_gpu as H
    from src.rod.system import RodSystem

    s = HairSettings(variant="long", n_fibres=14, engine="gpu")
    sc = HairScene(s)
    sc.plan()
    sc.settle()
    while sc.t < 3.6:
        sc.step()
    G = sc.rods
    G.sync_frames_force()
    rng = np.random.default_rng(1)
    q0 = G.q_vector()
    nf, nn, ne = G.nf, G.nn, G.ne
    v0 = rng.normal(0, 0.02, q0.shape)
    dt = 1.25e-4
    q = q0 + dt * v0 + rng.normal(0, 2e-7, q0.shape)
    # reference
    P = RodSystem.__new__(RodSystem)
    P.__dict__.update({k: v for k, v in G.__dict__.items() if k in ("gravity", "air", "cp", "ns", "rods", "ndof", "mass", "fixed", "clamps", "bodies")})
    P.d1, P.tang, P.ref = [a.copy() for a in G.d1], [a.copy() for a in G.tang], [a.copy() for a in G.ref]
    P.q, P.v, P.a, P.t = q0.copy(), v0.copy(), np.zeros_like(q0), 0.0
    Rref = RodSystem.residual(P, q, q0, v0, dt, jacobian=False)[0]
    Rg, n_contacts = G.residual_at(q, q0, v0, dt)
    free = ~G.fixed
    diff = np.abs(Rg - Rref)[free]
    scale = np.abs(Rref[free]).max()
    pos = np.ones(len(q), bool)
    for r in G.rods:
        pos[r["off"] + 3:r["off"] + r["ndof"]:4] = False
    out_res = {"max_abs_diff_N": float(diff.max()), "max_abs_ref_N": float(scale), "rel": float(diff.max() / scale),
               "max_diff_positions_N": float(np.abs(Rg - Rref)[free & pos].max()),
               "max_diff_twists_Nm": float(np.abs(Rg - Rref)[free & ~pos].max()),
               "contacts": n_contacts}
    print(json.dumps(out_res, indent=1))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "residual_check.json").write_text(json.dumps(out_res, indent=1))
    return out_res


WINDOWS = {"swing": (2.5, 2.5 + 4 / 1.1), "settle": (2.5 + 4 / 1.1, 9.5)}


def dissipation() -> dict:
    """Energy balance of every run saved with --book (research.md section 6): per window the work of the air drag, of
    the contact normal and friction forces and of the clamp, the change of the hair's energy, and the remainder
    W_total - dE, the dissipation of the integrator (and, for the GPU, of the unconverged sweeps)."""
    out = {}
    for p in sorted(OUT.glob("*_book.npz")):
        d = dict(np.load(p, allow_pickle=True))
        t, W, E = d["t"], d["W"], d["E"]
        if len(E) != len(t):
            continue
        Et = E[:, 1:].sum(1)
        dE = np.diff(np.concatenate([[np.nan], Et]))
        row = {}
        for name, (a, b) in WINDOWS.items():
            m = (t > a) & (t <= b)
            m[0] = False
            Wd, Wn, Wf, Wc = (float(W[m, k].sum()) for k in range(4))
            dEw = float(np.nansum(dE[m]))
            Dnum = Wd + Wn + Wf + Wc - dEw
            Ddrag, Dfric = -Wd, -Wf
            tot = Ddrag + Dfric + Dnum
            row[name] = {"W_drag": Wd, "W_rr_n": Wn, "W_rr_f": Wf, "W_clamp": Wc, "dE": dEw, "D_drag": Ddrag,
                         "D_friction": Dfric, "D_numerical": Dnum, "numerical_fraction": Dnum / tot if tot > 0 else None}
        a, b = WINDOWS["settle"]
        m = (t > a) & (t <= b) & (E[:, 1] > 0)
        row["settle"]["Ek_rate_per_s"] = float(-np.polyfit(t[m], np.log(E[m, 1]), 1)[0])
        out[p.stem.replace("_book", "")] = row
        sw, st = row["swing"], row["settle"]
        print(f"{p.stem:32s} swing: drag {sw['D_drag']:.3e} fric {sw['D_friction']:.3e} num {sw['D_numerical']:.3e} J "
              f"({100 * (sw['numerical_fraction'] or 0):.2f} %); settle: drag {st['D_drag']:.3e} num {st['D_numerical']:.3e} J "
              f"({100 * (st['numerical_fraction'] or 0):.2f} %), Ek rate {st['Ek_rate_per_s']:.2f}/s")
    (OUT / "dissipation.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("run", "compare", "residual", "dissipation"))
    ap.add_argument("--engine", choices=("cpu", "gpu"), default="gpu")
    ap.add_argument("--substeps", type=int, default=8)
    ap.add_argument("--sweeps", type=int, default=3)
    ap.add_argument("--no-contact", action="store_true")
    ap.add_argument("--book", action="store_true")
    ap.add_argument("--t-end", type=float, default=11.0)
    a = ap.parse_args()
    if a.what == "run":
        run(a.engine, a.substeps, a.sweeps, not a.no_contact, a.book, t_end=a.t_end)
    elif a.what == "compare":
        compare()
    elif a.what == "dissipation":
        dissipation()
    else:
        residual_check()


if __name__ == "__main__":
    main()
