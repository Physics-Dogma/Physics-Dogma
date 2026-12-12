"""Validation of the LBM wind tunnel (src/aero/wind_tunnel.py) before it trains the airframe tables.

Cases (all through the same mesh voxeliser, interpolated bounce-back and momentum-exchange path as the
vehicles; u_lat = 0.06, Mach 0.10; LES runs start from rest with a ramped inflow):

1. ``sphere``: drag coefficient of a sphere from Re = 100 to 1e5 (diameter D = 24 cells, test section
   8 D x 8 D) against the standard drag curve (Schiller and Naumann 1933 for Re <= 800; Morrison 2013,
   "Data correlation for drag coefficient for sphere", Clarkson University, a fit of the experimental data
   to Re = 1e6). Re >= 1e4 is also run at D = 40 (12 D x 6 D x 6 D) for the grid dependence of the LES regime.
2. ``grid``: grid convergence of the sphere at Re = 100 (steady), D = 12 .. 40 in a 12 D x 6 D x 6 D tunnel,
   observed order and extrapolation to zero cell size (fit of C_D = C_D,0 + k h^p to all five grids).
3. ``cylinder``: finite circular cylinder across the flow (free ends, length 10 D) at Re_D = 1e4, D = 4 and
   12 cells (the x500 arms and landing-gear tubes are 2 to 3 cells across): Hoerner (Fluid-Dynamic Drag,
   1965, fig. 3-16, Wieselsberger's data) gives C_D = 0.82 for L / D = 10 in the subcritical range.
4. ``plate``: rectangular flat plate (aspect ratio 4, 2 % thick) normal to the flow at Re = 1e5 (based on the
   chord), chord 16 and 24 cells: C_D = 1.19 to 1.20 for aspect ratios 4 to 5 (Hoerner 1965, fig. 3-20); the
   separated, Re-insensitive regime of the stalled wing. Blockage 5.6 %, corrected with Maskell's formula
   for three-dimensional bluff bodies, ``C_D,c = C_D / (1 + 5/2 C_D S / C)`` (Maskell 1963, ARC R&M 3400).
5. ``wing``: rectangular wing, aspect ratio 4, NACA 0012 section, chord 24 cells (the RC Cessna wing gets
   21 cells), chord Reynolds number 1e5 (LES, the flight regime): lift and drag versus angle of attack against
   lifting-surface theory (Helmbold 1942, ``a = 2 pi A / (2 + sqrt(A^2 + 4))``) and the vortex lattice of
   src/aero/airframe.py on the same planform, corrected for the closed-section wall interference (image
   vortices, :func:`src.aero.wind_tunnel.wall_interference_delta`); and the same wing at Re = 1e3 (laminar,
   boundary layer resolved by 2 to 3 cells).
6. ``wing_grid``: the wing at alpha = 6 deg, Re = 1e5, chord 16 .. 48 cells.

Output: results/validation/wind_tunnel/{summary.json, sphere_drag.png, sphere_grid.png, wing_lift.png}.
Results of finished cases are cached in summary.json; ``--force`` reruns them.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.aero.airframe import LiftingSurface, vlm_derivatives  # noqa: E402
from src.aero.wind_tunnel import (MeshPart, aircraft_direction, measure, tunnel_rotation,  # noqa: E402
                                  wall_interference_delta)
from src.native.warp_util import device_label  # noqa: E402

OUT = ROOT / "results" / "validation" / "wind_tunnel"
U_LAT = 0.06
BLUE = "#0000FF"


def sphere_cd_reference(re):
    """Morrison (2013) correlation of the standard drag curve (valid to Re = 1e6)."""
    re = np.asarray(re, dtype=np.float64)
    return (24.0 / re + 2.6 * (re / 5.0) / (1 + (re / 5.0) ** 1.52)
            + 0.411 * (re / 2.63e5) ** -7.94 / (1 + (re / 2.63e5) ** -8.0) + 0.25 * (re / 1e6) / (1 + re / 1e6))


def schiller_naumann(re):
    re = np.asarray(re, dtype=np.float64)
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def sphere_part():
    import trimesh  # noqa: PLC0415

    m = trimesh.creation.icosphere(subdivisions=5, radius=0.5)
    return [MeshPart("sphere", np.asarray(m.vertices), np.asarray(m.faces))]


def run_sphere(D: int, re: float, box=(16, 8, 8), upstream=5.0, steady=False, tunnel=None):
    dx = 1.0 / D
    shape = tuple(int(round(b * D)) for b in box)
    tconv = D / U_LAT
    if steady:
        kw = dict(t_min=int(15 * tconv), t_max=int(120 * tconv), window=int(5 * tconv), tol=2e-4)
    else:
        kw = dict(t_min=int(20 * tconv), t_max=int(70 * tconv), window=int(12 * tconv), tol=0.01,
                  ramp_steps=int(3 * tconv))
    r, tunnel = measure(sphere_part(), np.eye(3), (upstream, box[1] / 2, box[2] / 2), dx, shape,
                        nu_lat=U_LAT * D / re, area=math.pi / 4, length=1.0, u_lat=U_LAT, tunnel=tunnel, **kw)
    return {"D": D, "Re": re, "Cd": float(r["CF_t"][0]), "Cl_side": float(np.hypot(r["CF_t"][1], r["CF_t"][2])),
            "change": float(r["change_b"][0]), "std": float(r["std_t"][0]), "steps": r["steps"],
            "converged": bool(r["converged"]), "wall_s": r["wall_s"], "mlups": r["mlups"], "cells": int(np.prod(shape)),
            "box_D": list(box), "volume_ratio": r["lattice_volume"][1] / (math.pi / 6)}, tunnel


def naca00_mesh(t_c: float, AR: float, n: int = 80):
    """Closed rectangular wing of span ``AR`` (chord 1) with a NACA 00xx section (thickness ``t_c``, closed
    trailing edge), leading edge at x = +0.25 and the chord along -x (quarter chord at the origin)."""
    beta = np.linspace(0.0, math.pi, n)
    xc = 0.5 * (1.0 - np.cos(beta))  # cosine spacing, 0 at the leading edge
    yt = 5 * t_c * (0.2969 * np.sqrt(xc) - 0.1260 * xc - 0.3516 * xc**2 + 0.2843 * xc**3 - 0.1036 * xc**4)
    yt[-1] = 0.0
    # section loop: upper surface LE -> TE, lower surface TE -> LE (without repeating the end points)
    sx = np.concatenate([xc, xc[-2:0:-1]])
    sz = np.concatenate([yt, -yt[-2:0:-1]])
    m = len(sx)
    v = []
    for yy in (-AR / 2, AR / 2):
        v += [(0.25 - x, yy, z) for x, z in zip(sx, sz)]
    v = np.array(v)
    f = []
    for k in range(m):
        a, b = k, (k + 1) % m
        f += [(a, b, m + b), (a, m + b, m + a)]
    for k in range(1, m - 1):  # end caps (fans)
        f += [(0, k + 1, k), (m, m + k, m + k + 1)]
    return v, np.array(f)


def wing_part(AR=4.0, t_c=0.12):
    v, f = naca00_mesh(t_c, AR)
    return [MeshPart("wing", v, f)]


WING_BOX = (10.0, 8.0, 5.0)  # chords: length, width, height
WING_LE = 3.0  # chords from the inlet to the leading edge


def run_wing(c: int, alpha: float, re: float, AR=4.0, tunnel=None):
    dx = 1.0 / c
    shape = tuple(int(round(b * c)) for b in WING_BOX)
    t_span = AR * c / U_LAT
    R = tunnel_rotation(aircraft_direction(math.radians(alpha), 0.0))
    r, tunnel = measure(wing_part(AR), R, (WING_LE + 0.25, WING_BOX[1] / 2, WING_BOX[2] / 2), dx, shape,
                        nu_lat=U_LAT * c / re, area=AR, length=1.0, u_lat=U_LAT, t_min=int(3.0 * t_span),
                        t_max=int(8 * t_span), window=int(0.75 * t_span), tol=0.004, tunnel=tunnel,
                        ramp_steps=int(60 * c))
    CD, CY, CL = (float(v) for v in r["CF_t"])
    delta = wall_interference_delta(0.8 * AR, WING_BOX[1], WING_BOX[2])
    sc = AR / (WING_BOX[1] * WING_BOX[2])
    return {"c": c, "alpha": alpha, "Re": re, "CL": CL, "CD": CD, "CY": CY, "Cm_qc": float(r["CM_t"][1]),
            "alpha_corr": alpha + math.degrees(delta * sc * CL), "CD_corr": CD + delta * sc * CL**2,
            "delta": delta, "S_over_C": sc, "change_CL": float(r["change_b"][2]), "std_CL": float(r["std_t"][2]),
            "steps": r["steps"], "converged": bool(r["converged"]), "wall_s": r["wall_s"], "mlups": r["mlups"],
            "cells": int(np.prod(shape))}, tunnel


def run_cylinder(D: int, re: float = 1e4, L_D: float = 10.0):
    """Finite cylinder, axis along y, free ends, test section 2.2 L x 2.2 L (cross-flow)."""
    import trimesh  # noqa: PLC0415

    m = trimesh.creation.cylinder(radius=0.5, height=L_D, sections=64)
    v = np.asarray(m.vertices)[:, [0, 2, 1]]  # axis z -> y
    dx = 1.0 / D
    box = (16.0, 1.6 * L_D, 8.0)
    shape = tuple(int(round(b * D)) for b in box)
    tconv = D / U_LAT
    r, _ = measure([MeshPart("cylinder", v, np.asarray(m.faces))], np.eye(3), (5.0, box[1] / 2, box[2] / 2), dx,
                   shape, nu_lat=U_LAT * D / re, area=L_D, length=1.0, u_lat=U_LAT, t_min=int(40 * tconv),
                   t_max=int(120 * tconv), window=int(25 * tconv), tol=0.01, ramp_steps=int(4 * tconv))
    return {"D": D, "Re": re, "L_D": L_D, "Cd": float(r["CF_t"][0]), "change": float(r["change_b"][0]),
            "steps": r["steps"], "converged": bool(r["converged"]), "wall_s": r["wall_s"],
            "cells": int(np.prod(shape)), "area_ratio": L_D / (box[1] * box[2])}


def run_plate(c: int, re: float = 1e5, AR: float = 4.0):
    """Flat plate (span AR, chord 1, 2 % thick) normal to the flow (alpha = 90 deg)."""
    import trimesh  # noqa: PLC0415

    m = trimesh.creation.box(extents=(1.0, AR, 0.02))
    dx = 1.0 / c
    box = (10.0, 3.0 * AR, 6.0)
    shape = tuple(int(round(b * c)) for b in box)
    R = tunnel_rotation(aircraft_direction(math.radians(90.0), 0.0))
    tconv = c / U_LAT
    r, _ = measure([MeshPart("plate", np.asarray(m.vertices), np.asarray(m.faces))], R, (4.0, box[1] / 2, box[2] / 2),
                   dx, shape, nu_lat=U_LAT * c / re, area=AR, length=1.0, u_lat=U_LAT, t_min=int(40 * tconv),
                   t_max=int(120 * tconv), window=int(25 * tconv), tol=0.01, ramp_steps=int(4 * tconv))
    return {"c": c, "Re": re, "AR": AR, "Cd": float(r["CF_t"][0]), "change": float(r["change_b"][0]),
            "steps": r["steps"], "converged": bool(r["converged"]), "wall_s": r["wall_s"],
            "cells": int(np.prod(shape)), "area_ratio": AR / (box[1] * box[2])}


def flat_plate_vlm(AR=4.0):
    le = np.array([[0.25, -AR / 2, 0.0], [0.25, AR / 2, 0.0]])
    surf = [LiftingSurface("wing", le, np.array([1.0, 1.0]), "wing")]
    return vlm_derivatives(surf, S=AR, b=AR, c=1.0, alphas_deg=[0.0], n_chord=8, span_step=AR / 40)["CLa"]


def helmbold(AR):
    return 2 * math.pi * AR / (2 + math.sqrt(AR * AR + 4))


def style():
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "axes.grid": False})
    return plt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", nargs="+", default=["sphere", "grid", "cylinder", "plate", "wing", "wing_grid"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sf = args.out / "summary.json"
    summ = json.loads(sf.read_text()) if sf.exists() else {}
    summ["device"] = device_label()
    summ["u_lat"] = U_LAT

    def save():
        sf.write_text(json.dumps(summ, indent=1))

    t_all = time.time()
    if "sphere" in args.cases and (args.force or "sphere" not in summ):
        runs, tun = [], None
        for re in (100, 300, 1000, 3000, 1e4, 1e5):
            r, tun = run_sphere(24, re, steady=re <= 100, tunnel=tun)
            runs.append(r)
            print(f"sphere D=24 Re={re:g}: Cd={r['Cd']:.4f} (ref {sphere_cd_reference(re):.4f}) steps={r['steps']} "
                  f"{r['wall_s']:.0f}s", flush=True)
        tun = None
        for re in (1e4, 1e5):
            r, tun = run_sphere(40, re, box=(12, 6, 6), upstream=4.0, tunnel=tun)
            runs.append(r)
            print(f"sphere D=40 Re={re:g}: Cd={r['Cd']:.4f} steps={r['steps']} {r['wall_s']:.0f}s", flush=True)
        tun = None
        summ["sphere"] = runs
        save()
    if "grid" in args.cases and (args.force or "grid" not in summ):
        runs = []
        for D in (12, 16, 24, 32, 40):
            r, _ = run_sphere(D, 100.0, box=(12, 6, 6), upstream=4.0, steady=True)
            runs.append(r)
            print(f"grid D={D}: Cd={r['Cd']:.4f} steps={r['steps']} {r['wall_s']:.0f}s", flush=True)
        summ["grid"] = runs
        save()
    if "cylinder" in args.cases and (args.force or "cylinder" not in summ):
        runs = []
        for D in (4, 12):
            r = run_cylinder(D)
            runs.append(r)
            print(f"cylinder D={D}: Cd={r['Cd']:.4f} (ref 0.82) steps={r['steps']} {r['wall_s']:.0f}s", flush=True)
        summ["cylinder"] = runs
        save()
    if "plate" in args.cases and (args.force or "plate" not in summ):
        runs = []
        for c in (16, 24):
            r = run_plate(c)
            runs.append(r)
            print(f"plate c={c}: Cd={r['Cd']:.4f} (ref 1.19) steps={r['steps']} {r['wall_s']:.0f}s", flush=True)
        summ["plate"] = runs
        save()
    if "wing" in args.cases and (args.force or "wing" not in summ):
        runs, tun = [], None
        for re, alphas in ((1e5, (0, 2, 4, 6, 8, 10, 12, 15, 20, 30)), (1e3, (0, 3, 6, 9, 12, 20))):
            for a in alphas:
                r, tun = run_wing(24, float(a), re, tunnel=tun)
                runs.append(r)
                print(f"wing c=24 Re={re:g} alpha={a}: CL={r['CL']:.4f} CD={r['CD']:.4f} (corr alpha "
                      f"{r['alpha_corr']:.2f}) steps={r['steps']} {r['wall_s']:.0f}s", flush=True)
            tun = None
        summ["wing"] = runs
        summ["wing_theory"] = {"helmbold_CLa": helmbold(4.0), "vlm_CLa": flat_plate_vlm(4.0)}
        save()
    if "wing_grid" in args.cases and (args.force or "wing_grid" not in summ):
        runs = []
        for c in (16, 24, 32, 48):
            r, _ = run_wing(c, 6.0, 1e5)
            runs.append(r)
            print(f"wing grid c={c}: CL={r['CL']:.4f} CD={r['CD']:.4f} steps={r['steps']} {r['wall_s']:.0f}s", flush=True)
        summ["wing_grid"] = runs
        save()
    runs_all = [r for k in ("sphere", "grid", "cylinder", "plate", "wing", "wing_grid") for r in summ.get(k, [])]
    summ["gpu_time_s"] = {"sum_of_runs": float(sum(r["wall_s"] for r in runs_all)),
                          "cell_updates": float(sum(r["steps"] * r["cells"] for r in runs_all if "cells" in r)),
                          "note": "wall time with up to three jobs sharing the GPU"}
    del t_all
    analyse(summ)
    save()
    plots(summ, args.out)
    print(f"wrote {args.out}", flush=True)
    return 0


def analyse(summ):
    a = {}
    if "sphere" in summ:
        errs = []
        for r in summ["sphere"]:
            ref = float(schiller_naumann(r["Re"]) if r["Re"] <= 800 else sphere_cd_reference(r["Re"]))
            r["Cd_ref"] = ref
            r["rel_error"] = r["Cd"] / ref - 1.0
            errs.append((r["D"], r["Re"], r["rel_error"]))
        a["sphere_rel_errors"] = errs
    if "grid" in summ:
        D = np.array([r["D"] for r in summ["grid"]], dtype=float)
        cd = np.array([r["Cd"] for r in summ["grid"]])
        # fit Cd(h) = Cd_inf + k h^p (h = 1 / D) to all grids: p by a scan, Cd_inf and k by least squares
        h = 1.0 / D
        best = None
        for p in np.linspace(0.5, 3.0, 251):
            A = np.stack([np.ones_like(h), h**p], axis=1)
            coef, res, *_ = np.linalg.lstsq(A, cd, rcond=None)
            err = float(np.sum((A @ coef - cd) ** 2))
            if best is None or err < best[0]:
                best = (err, p, coef)
        _, p, (ext, _) = best
        a["grid"] = {"D": D.tolist(), "Cd": cd.tolist(), "observed_order": p, "richardson_Cd": ext,
                     "Cd_ref_schiller_naumann": float(schiller_naumann(100.0)),
                     "Cd_ref_morrison": float(sphere_cd_reference(100.0)),
                     "rel_error_vs_SN": (cd / schiller_naumann(100.0) - 1).tolist()}
    if "cylinder" in summ:
        a["cylinder"] = [{"D": r["D"], "Cd": r["Cd"], "rel_error_vs_hoerner": r["Cd"] / 0.82 - 1.0}
                         for r in summ["cylinder"]]
    if "plate" in summ:
        out = []
        for r in summ["plate"]:
            cc = r["Cd"] / (1.0 + 2.5 * r["Cd"] * r["area_ratio"])
            out.append({"c": r["c"], "Cd_raw": r["Cd"], "Cd_maskell": cc, "rel_error_vs_hoerner": cc / 1.19 - 1.0})
        a["plate"] = out
    if "wing" in summ:
        th = summ["wing_theory"]
        for re in sorted({r["Re"] for r in summ["wing"]}):
            rs = [r for r in summ["wing"] if r["Re"] == re and r["alpha"] <= 6.0]
            if len(rs) >= 2:
                x = np.radians([r["alpha_corr"] for r in rs])
                y = np.array([r["CL"] for r in rs])
                k = np.polyfit(x, y, 1)
                a[f"wing_CLa_Re{re:g}"] = {"CLa_per_rad": float(k[0]), "CL0": float(k[1]),
                                           "vs_helmbold": float(k[0] / th["helmbold_CLa"] - 1),
                                           "vs_vlm": float(k[0] / th["vlm_CLa"] - 1)}
            rr = [r for r in summ["wing"] if r["Re"] == re]
            if rr:
                i = int(np.argmax([r["CL"] for r in rr]))
                a[f"wing_CLmax_Re{re:g}"] = {"CLmax": rr[i]["CL"], "alpha": rr[i]["alpha"]}
    if "wing_grid" in summ:
        a["wing_grid"] = {"c": [r["c"] for r in summ["wing_grid"]], "CL": [r["CL"] for r in summ["wing_grid"]],
                          "CD": [r["CD"] for r in summ["wing_grid"]]}
    summ["analysis"] = a


def plots(summ, out):
    plt = style()
    if "sphere" in summ:
        fig, ax = plt.subplots(figsize=(5.2, 3.8))
        re = np.logspace(1.7, 5.3, 200)
        ax.loglog(re, sphere_cd_reference(re), color="k", label="standard drag curve (Morrison 2013)")
        rs = re[re <= 1000]
        ax.loglog(rs, schiller_naumann(rs), "--", color="k", label="Schiller and Naumann")
        for D, mk in ((24, "o"), (40, "s")):
            r = [x for x in summ["sphere"] if x["D"] == D]
            if r:
                ax.loglog([x["Re"] for x in r], [x["Cd"] for x in r], mk, color=BLUE, mfc=BLUE if D == 24 else "none",
                          label=f"LBM, D = {D} cells")
        ax.set_xlabel("Reynolds number")
        ax.set_ylabel("drag coefficient")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "sphere_drag.png", dpi=200)
        plt.close(fig)
    if "grid" in summ and "grid" in summ.get("analysis", {}):
        g = summ["analysis"]["grid"]
        fig, ax = plt.subplots(figsize=(4.6, 3.6))
        D = np.array(g["D"])
        ax.plot(1 / D, g["Cd"], "o-", color=BLUE, label="LBM, Re = 100")
        ax.axhline(g["Cd_ref_schiller_naumann"], color="k", label="Schiller and Naumann")
        ax.plot([0], [g["richardson_Cd"]], "s", color=BLUE, mfc="none", label="extrapolation to zero cell size")
        ax.set_xlim(left=0)
        ax.set_xlabel("cell size / sphere diameter")
        ax.set_ylabel("drag coefficient")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "sphere_grid.png", dpi=200)
        plt.close(fig)
    if "wing" in summ:
        th = summ["wing_theory"]
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
        aa = np.linspace(0, 14, 50)
        ax[0].plot(aa, th["helmbold_CLa"] * np.radians(aa), color="k", label="lifting-surface theory (Helmbold)")
        ax[0].plot(aa, th["vlm_CLa"] * np.radians(aa), ":", color="k", label="vortex lattice")
        for re, mk in ((1e5, "o"), (1e3, "s")):
            r = [x for x in summ["wing"] if x["Re"] == re]
            if r:
                ax[0].plot([x["alpha_corr"] for x in r], [x["CL"] for x in r], mk + "-", color=BLUE,
                           mfc=BLUE if re == 1e5 else "none", label=f"LBM, Re = {re:.0e}")
                ax[1].plot([x["CL"] for x in r], [x["CD_corr"] for x in r], mk + "-", color=BLUE,
                           mfc=BLUE if re == 1e5 else "none", label=f"LBM, Re = {re:.0e}")
        cl = np.linspace(0, 1.0, 50)
        r0 = [x for x in summ["wing"] if x["Re"] == 1e5 and x["alpha"] == 0]
        if r0:
            ax[1].plot(cl, r0[0]["CD_corr"] + cl**2 / (math.pi * 4.0), color="k", label="C_D0 + C_L^2 / (pi A)")
        ax[0].set_xlabel("angle of attack (deg), wall-corrected")
        ax[0].set_ylabel("lift coefficient")
        ax[1].set_xlabel("lift coefficient")
        ax[1].set_ylabel("drag coefficient")
        for a_ in ax:
            a_.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "wing_lift.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
