#!/usr/bin/env python
"""The 2-D cross-flow drag coefficient C_D of the WAM-V demihull section from the LBM spin runs (captive_wamv.py spin): the
reduced model's bare-hull yaw moment at the run's yaw rate (u = v = 0) is the sum of the linear (Clarke) part, the
cross-flow part C_D * N_cf(1) and the skin friction of the demihulls running axially at -+ r y_c (ITTC 1957 line, which is
what the LBM's wall law gives the bare hull; the measured surge drag of the vessel used in the model lumps propeller and
appendage losses that the bare-hull lattice does not have). C_D follows from the LBM moment; the finest lattice is used and
the coarser one reported as the grid dependence.

The engine legs (``legs``): the LBM runs with the two VRX engine legs (captive_wamv.py --legs) give each leg's own force
(pressure and friction integrated over the leg's surface) and the hull's force with the legs in place. Per leg and run, the
local inflow at the leg's lateral-area centre from the rigid-body kinematics, u_s = u - r y_s, v_s = v + r x_s, and the
lateral-force coefficient C_Y = Y / (1/2 rho A U_s^2). The low-aspect-ratio lifting-surface form (Hoerner 1965; the form of
the textbook model), C_Y = -(C_1 sin a |cos a| + C_DC sin a |sin a|), sin a = v_s / U_s, is fitted by linear least squares
over all runs of one lattice (captive-model practice: a regression over drift, yaw and combined runs), after a hold-out test
(fitted to four runs, predicting the other three). The hull-leg
interaction as in the MMG rudder model: a_H = (Y_hull with legs - Y_bare) / Y_legs and x_H from the matching bare-hull runs.

The hull at speed (``hull_at_speed_attempt``, recorded but not used: its side force is not grid-converged): the linear derivatives Y'_v, Y'_r, N'_v, N'_r of the demihull (the form of Clarke, Gedling &
Hine 1983 that the reduced model uses, per demihull at its own axial speed) and the cross-flow C_D, solved together from the
bare-hull runs (MMG captive practice: drift from the oblique tow, yaw from the circular motion test, C_D from the spin at
u = 0 where the linear terms are small); the pure sway and the spin with surge are checks, not fitted. The axial friction
of the demihulls is the ITTC 1957 line here, as for C_D (the LBM's hull resistance at 1 m/s, 4.4 N, is about that).
Runs that are not used in a fit (the combined drift and yaw runs, the trial spin with surge) check the model.

    python examples/n_boat/identify_wamv.py          # -> results/wamv/coefficients.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from src.marine.wamv_rom import CAPY_DEFAULT, Params, WamvROM  # noqa: E402

sys.path.insert(0, str(HERE))

OUT = HERE / "results" / "wamv"
NU_SEA = 1.19e-6   # kinematic viscosity of sea water at 15 deg C (ITTC 7.5-02-01-03)


def ittc_friction_moment(rom, r):
    """Yaw moment of the skin friction of both demihulls moving axially at -+ r y_c (ITTC 1957 line)."""
    yc = float(rom.syc.mean())
    U = abs(r) * yc
    L = rom.demi["L"]
    Re = U * L / NU_SEA
    Cf = 0.075 / (math.log10(Re) - 2.0) ** 2
    S1 = 0.5 * rom.d["hydrostatics"]["S"]
    D = 0.5 * rom.rho * S1 * Cf * U * U
    return -2.0 * yc * D * math.copysign(1.0, r)


def leg_centre():
    """Lateral area of one leg below the calm water line and its centre (port leg), body frame, from the mesh sections."""
    import captive_wamv as C

    w = C.hull_from_geometry()
    _, (P, N, A), I = C.leg_geometry(w, 0.01, w.z_wl + 0.05)
    wet = (P[:, 2] + w.KG < w.z_wl) & (I == 0)
    wy = A[wet] * np.abs(N[wet, 1])
    c = (P[wet] * wy[:, None]).sum(0) / wy.sum()
    return {"A": float(0.5 * wy.sum()), "x": float(c[0]), "y": float(c[1]), "z": float(c[2]),
            "span": float(w.z_wl - (P[wet, 2] + w.KG).min())}


def _key(d):
    return (d["case"], round(d.get("u", 0.0), 3), round(d.get("v", 0.0), 3), round(d.get("r", 0.0), 3), round(d["dx"], 4))


_ROMS = {}


def rom_forces(p, u, v, r):
    k = repr(p)
    if k not in _ROMS:
        _ROMS[k] = WamvROM(CAPY_DEFAULT, p)
    rom = _ROMS[k]
    rom.nu[:] = [u, v, 0, 0, 0, r]
    rom.cmd[:] = 0.0
    F = rom.mmg_forces()
    from src.marine.wamv import sarda_drag
    yc = float(rom.syc.mean())
    Ns = sum(-yj * (-0.5 * float(sarda_drag(u - r * yj))) for yj in (yc, -yc))
    return {"Y": float(F[1]), "N": float(F[5]), "Y_hull": rom.last["Y_hull"], "N_hull": rom.last["N_hull"],
            "Y_legs": rom.last["Y_struts"], "N_sarda": Ns}


def fit_legs(points):
    """Least squares of C_Y = -(C1 s |c| + CDC s |s|) over the points (dicts with sa, ca, CY)."""
    A = np.array([[-q["sa"] * abs(q["ca"]), -q["sa"] * abs(q["sa"])] for q in points])
    b = np.array([q["CY"] for q in points])
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    res = b - A @ x
    # standard errors from the residual variance
    dof = max(1, len(b) - 2)
    cov = np.linalg.inv(A.T @ A) * float(res @ res) / dof
    return {"C1": float(x[0]), "CDC": float(x[1]), "se_C1": float(math.sqrt(cov[0, 0])), "se_CDC": float(math.sqrt(cov[1, 1])),
            "rms_CY": float(np.sqrt(np.mean(res ** 2))), "n": len(b)}


# the runs of the hold-out test of the leg model (dx = 20 mm): spin at u = 0, pure sway, oblique tow, circular motion; the
# others (combined drift and yaw, the trial spin with surge) are predicted from them
FIT_RUNS = ("spin_r0.37_dx0.02_legs", "sway_v0.4_dx0.02_legs", "tow_u1_v0.14_r0_dx0.02_legs", "cmt_u1_v0_r0.15_dx0.02_legs")


def richardson(h, f):
    """Observed order, extrapolated value and Roache's GCI of the finest of three lattices (non-uniform refinement)."""
    (h1, f1), (h2, f2), (h3, f3) = sorted(zip(h, f), key=lambda t: -t[0])
    q = (f1 - f2) / (f2 - f3) if f2 != f3 else float("inf")
    if not (q > 0 and np.isfinite(q)):
        return {"order": None, "monotone": False, "values": [f1, f2, f3], "dx": [h1, h2, h3]}
    g = lambda p_: (h1 ** p_ - h2 ** p_) / (h2 ** p_ - h3 ** p_) - q  # noqa: E731
    lo, hi = 0.05, 8.0
    if g(lo) * g(hi) > 0:
        return {"order": None, "monotone": True, "values": [f1, f2, f3], "dx": [h1, h2, h3]}
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if g(lo) * g(mid) > 0 else (lo, mid)
    p_ = 0.5 * (lo + hi)
    f0 = f3 - (f2 - f3) * h3 ** p_ / (h2 ** p_ - h3 ** p_)
    gci = 1.25 * abs((f2 - f3) / f3) / ((h2 / h3) ** p_ - 1)
    return {"order": p_, "monotone": True, "extrapolated": f0, "GCI_fine": gci, "values": [f1, f2, f3], "dx": [h1, h2, h3]}


def legs(CD):
    files = [f for f in sorted((OUT / "captive").glob("*.json")) if "smoke" not in f.stem]
    allr = [json.loads(f.read_text()) | {"stem": f.stem} for f in files]
    legr = [d for d in allr if d.get("legs")]
    if not legr:
        return {}
    bare = {_key(d): d for d in allr if not d.get("legs")}
    g = leg_centre()
    rho = 1025.0
    out = {"geometry": g, "runs": {}}
    pts = {}
    for d in legr:
        u, v, r = d.get("u", 0.0), d.get("v", 0.0), d.get("r", 0.0)
        row = {"case": d["case"], "u": u, "v": v, "r": r, "dx": d["dx"], "N_total": d["N"], "Y_total": d["Y"],
               "N_std": d["N_std"], "Y_std": d["Y_std"], "hull": d["hull"], "no_hull": bool(d.get("no_hull"))}
        for k, side in (("leg0", 1.0), ("leg1", -1.0)):
            uL, vL = u - r * side * g["y"], v + r * g["x"]
            U2 = uL * uL + vL * vL
            q = 0.5 * rho * g["A"] * U2
            Y, X = d[k]["Y"], d[k]["X"]
            U = math.sqrt(U2)
            pt = {"run": d["stem"], "leg": k, "u_s": uL, "v_s": vL, "alpha_deg": math.degrees(math.atan2(vL, abs(uL))),
                  "sa": vL / U, "ca": uL / U, "Y": Y, "X": X, "Y_std": d[k]["Y_std"], "CY": Y / q, "CX": X / q, "q": q}
            row[k] = pt
            grp = ("legsonly_" if d.get("no_hull") else "") + f"{d['dx']:g}"
            pts.setdefault(grp, []).append(pt)
        Yl = d["leg0"]["Y"] + d["leg1"]["Y"]
        row["Y_legs"] = Yl
        row["N_legs"] = d["leg0"]["N"] + d["leg1"]["N"]
        b = bare.get(_key(d))
        if b is not None and not d.get("no_hull"):
            row["bare"] = {"Y": b["Y"], "N": b["N"], "stem": b["stem"], "Y_std": b["Y_std"], "N_std": b["N_std"]}
            row["dY_hull"] = d["hull"]["Y"] - b["Y"]
            row["dN_hull"] = d["hull"]["N"] - b["N"]
        out["runs"][d["stem"]] = row
    out["fits"] = {k: fit_legs(p_) for k, p_ in pts.items() if len(p_) >= 4}
    # hold-out test: fitted to the four basic runs, predicting the leg forces of the combined drift and yaw runs and the
    # spin with surge; the model then uses every run of the 20 mm lattice (the regression over all captive runs)
    fit_pts = [q for q in pts.get("0.02", []) if q["run"] in FIT_RUNS]
    if len(fit_pts) >= 4:
        f8 = fit_legs(fit_pts)
        held = [q for q in pts.get("0.02", []) if q["run"] not in FIT_RUNS]
        f8["held_out"] = [{"run": q["run"], "leg": q["leg"], "alpha_deg": q["alpha_deg"], "CY_lbm": q["CY"],
                           "CY_model": -(f8["C1"] * q["sa"] * abs(q["ca"]) + f8["CDC"] * q["sa"] * abs(q["sa"]))} for q in held]
        out["fit_holdout"] = f8
    out["fit_identification"] = out["fits"].get("0.02")
    out["points"] = pts
    # hull-leg interaction (MMG a_H, x_H) from the pairs with forward speed (at u = 0 the vortex shedding off the tubes makes
    # the hull force fluctuate by 15 to 50 N: the differences are within that noise)
    pairs = [rw for rw in out["runs"].values() if "dY_hull" in rw and abs(rw["u"]) > 0.5 and rw["dx"] == 0.02]
    if pairs:
        yl = np.array([rw["Y_legs"] for rw in pairs])
        dy = np.array([rw["dY_hull"] for rw in pairs])
        dn = np.array([rw["dN_hull"] for rw in pairs])
        aH = float(yl @ dy / (yl @ yl))
        out["interaction"] = {"aH": aH, "xH": float((yl @ dn) / (aH * (yl @ yl))) if abs(aH) > 1e-6 else 0.0,
                              "pairs": {rw_k: {"Y_legs": rw["Y_legs"], "dY_hull": rw["dY_hull"], "dN_hull": rw["dN_hull"]}
                                        for rw_k, rw in out["runs"].items() if rw in pairs}}
    # grid dependence of the legs' own force (both legs together) on the cases run on three lattices
    for case in ("spin_r0.37", "tow_u1_v0.14_r0"):
        trip = sorted([rw for k, rw in out["runs"].items() if k.startswith(case + "_dx") and k.endswith("_legs")], key=lambda t: -t["dx"])
        if len(trip) >= 3:
            out.setdefault("grid", {})[case] = {"Y_legs": richardson([t["dx"] for t in trip], [t["Y_legs"] for t in trip]),
                                                 "Y_hull": richardson([t["dx"] for t in trip], [t["Y_total"] - t["Y_legs"] for t in trip]),
                                                 "N_total": richardson([t["dx"] for t in trip], [t["N_total"] for t in trip]),
                                                 "Y_total": richardson([t["dx"] for t in trip], [t["Y_total"] for t in trip])}
    return out


def X_ittc(u, rom):
    """Axial skin friction of one demihull at axial speed u (ITTC 1957 line) [N]."""
    U = abs(u)
    if U < 1e-6:
        return 0.0
    L = rom.demi["L"]
    Cf = 0.075 / (math.log10(U * L / NU_SEA) - 2.0) ** 2
    return -0.5 * rom.rho * 0.5 * rom.d["hydrostatics"]["S"] * Cf * u * U


def hull_rows(rom, u, v, r):
    """The bare hull's Y and N as linear functions of theta = (Y'v, Y'r, N'v, N'r, C_D): rows a_Y, a_N and the constant
    part c_N (axial friction moment), exactly as WamvROM.mmg_forces composes them."""
    rho = rom.rho
    dm = rom.demi
    L, xm = dm["L"], dm["x_mid"]
    yc = float(rom.syc.mean())
    aY, aN, cN = np.zeros(5), np.zeros(5), 0.0
    for yj in (yc, -yc):
        uj = u - r * yj
        Uj = abs(uj)
        sg = 1.0 if uj >= 0 else -1.0
        vm = v + r * xm
        yv, yr = 0.5 * rho * L * L * Uj * vm, 0.5 * rho * L * L * Uj * sg * r * L
        aY[0] += yv
        aY[1] += yr
        aN[0] += xm * yv
        aN[1] += xm * yr
        aN[2] += 0.5 * rho * L ** 3 * Uj * sg * vm
        aN[3] += 0.5 * rho * L ** 3 * Uj * r * L
        cN += -yj * X_ittc(uj, rom)
    vx = v + r * rom.sx
    dY = -0.5 * rho * rom.T0 * vx * np.abs(vx) * rom.sdx
    aY[4] = 2.0 * float(dY.sum())
    aN[4] = 2.0 * float((rom.sx * dY).sum())
    return aY, aN, cN


def hull_fit(N_spin_extrapolated, rom):
    """Joint solution for (Y'v, Y'r, N'v, N'r, C_D) from the bare-hull runs at dx = 20 mm (oblique tow, circular motion)
    and the spin moment (Richardson-extrapolated); checks on the bare runs not used."""
    runs = {f.stem: json.loads(f.read_text()) for f in sorted((OUT / "captive").glob("*.json")) if "smoke" not in f.stem}
    bare = {k: d for k, d in runs.items() if not d.get("legs")}
    need = {"tow": "tow_u1_v0.14_r0_dx0.02", "cmt": "cmt_u1_v0_r0.15_dx0.02"}
    if not all(v in bare for v in need.values()):
        return None
    A, b, eq = [], [], []
    aY, aN, cN = hull_rows(rom, 0.0, 0.0, 0.37)
    A.append(aN); b.append(N_spin_extrapolated - cN); eq.append("spin r 0.37: N (extrapolated)")
    for tag, k in need.items():
        d = bare[k]
        aY, aN, cN = hull_rows(rom, d["u"], d["v"], d["r"])
        A.append(aY); b.append(d["Y"]); eq.append(f"{k}: Y")
        A.append(aN); b.append(d["N"] - cN); eq.append(f"{k}: N")
    A, b = np.array(A), np.array(b)
    th = np.linalg.solve(A, b)
    res = {"Yv": th[0], "Yr": th[1], "Nv": th[2], "Nr": th[3], "CD": th[4], "equations": eq,
           "clarke": dict(rom.clarke), "CD_spin_only": None, "checks": {}}
    # checks: every bare run, the model with these coefficients and with Clarke's (C_D of the spin-only identification)
    for k, d in bare.items():
        aY, aN, cN = hull_rows(rom, d.get("u", 0.0), d.get("v", 0.0), d.get("r", 0.0))
        thc = np.array([rom.clarke["Yv"], rom.clarke["Yr"], rom.clarke["Nv"], rom.clarke["Nr"], 0.0])
        res["checks"][k] = {"dx": d["dx"], "Y_lbm": d["Y"], "N_lbm": d["N"], "Y_std": d["Y_std"], "N_std": d["N_std"],
                            "Y_model": float(aY @ th), "N_model": float(aN @ th + cN),
                            "Y_clarke_noCD": float(aY @ thc), "N_clarke_noCD": float(aN @ thc + cN),
                            "Y_per_CD": float(aY[4]), "N_per_CD": float(aN[4])}
    return res


def leg_model_checks(model, hull, CD):
    """Total Y and N of every LBM run with the legs against the reduced model (identified legs and hull; the textbook model of
    the first version)."""
    out = {}
    runs = {f.stem: json.loads(f.read_text()) for f in sorted((OUT / "captive").glob("*_legs.json")) if "smoke" not in f.stem}
    p_id = Params(nonlinear=False, CD_cross=hull["CD"] if hull else CD, leg_C1=model["C1"], C_DC=model["CDC"], leg_A=model["A"],
                  leg_pos=tuple(model["pos"]), leg_aH=model.get("aH", 0.0), leg_xH=model.get("xH", 0.0),
                  hull_lin=({k: hull[k] for k in ("Yv", "Yr", "Nv", "Nr")} if hull else None))
    p_tb = Params(nonlinear=False, CD_cross=CD)
    for k, d in runs.items():
        u, v, r = d.get("u", 0.0), d.get("v", 0.0), d.get("r", 0.0)
        mi, mt = rom_forces(p_id, u, v, r), rom_forces(p_tb, u, v, r)
        # the model's axial moment uses the lumped drag of the trials (Sarda); the LBM's is the hull friction and the legs'
        # drag: compare the lateral parts (the LBM total minus its axial moment, the model minus its Sarda moment)
        out[k] = {"dx": d["dx"], "u": u, "v": v, "r": r, "Y_lbm": d["Y"], "N_lbm": d["N"], "Y_std": d["Y_std"], "N_std": d["N_std"],
                  "N_lbm_axial": -1.0275 * (d["leg0"]["X"] - d["leg1"]["X"]),
                  "Y_identified": mi["Y"], "N_identified": mi["N"], "N_identified_sarda": mi["N_sarda"],
                  "Y_textbook": mt["Y"], "N_textbook": mt["N"], "used_in_fit": k in model.get("fit_runs", [])}
    return out


def main():
    runs = sorted((OUT / "captive").glob("spin_*.json"))
    runs = [r for r in runs if "smoke" not in r.stem and not json.loads(r.read_text()).get("legs")
            and json.loads(r.read_text()).get("u", 0.0) == 0.0]
    res = {"runs": {}}
    rom = WamvROM(CAPY_DEFAULT, Params(struts=False, nonlinear=False, CD_cross=1.0))
    from src.marine.wamv import sarda_drag
    for f in runs:
        d = json.loads(f.read_text())
        r = d["r"]
        rom.nu[:] = [0, 0, 0, 0, 0, r]
        rom.mmg_forces()
        N_cf1 = rom.last["N_cross"]                        # cross-flow moment for C_D = 1
        yc = float(rom.syc.mean())
        N_axial_sarda = sum(-yj * (-0.5 * float(sarda_drag(-r * yj))) for yj in (yc, -yc))
        N_lin = rom.last["N_hull"] - N_cf1 - N_axial_sarda
        N_fric = ittc_friction_moment(rom, r)
        CD = (d["N"] - N_lin - N_fric) / N_cf1
        res["runs"][f.stem] = {"dx": d["dx"], "r": r, "N_lbm": d["N"], "N_lbm_std": d["N_std"], "N_linear_clarke": N_lin,
                               "N_friction_ittc": N_fric, "N_cross_per_CD": N_cf1, "CD": CD}
    if not res["runs"]:
        print("no spin runs")
        return
    finest = min(res["runs"].values(), key=lambda v: v["dx"])
    CD, src = finest["CD"], f"LBM spin, dx {finest['dx']:g} m (captive_wamv.py)"
    rr = sorted(res["runs"].values(), key=lambda v: -v["dx"])
    N0 = finest["N_lbm"]
    if len(rr) >= 3:
        # Richardson extrapolation of the moment over the three finest lattices and Roache's GCI of the finest
        R = richardson([v["dx"] for v in rr[-3:]], [v["N_lbm"] for v in rr[-3:]])
        N0 = R["extrapolated"]
        CD = (N0 - rr[-1]["N_linear_clarke"] - rr[-1]["N_friction_ittc"]) / rr[-1]["N_cross_per_CD"]
        src = f"LBM spin at dx {R['dx'][0]:g}, {R['dx'][1]:g}, {R['dx'][2]:g} m, Richardson-extrapolated (order {R['order']:.2f})"
        res["richardson"] = {"order": R["order"], "N_extrapolated": N0, "GCI_fine": R["GCI_fine"], "CD_finest": finest["CD"],
                             "CD_extrapolated": CD}
    res.update({"CD_spin_with_clarke": CD, "CD_cross": CD, "CD_source": src,
                "CD_hoerner": float(np.average(rom.CD_hoerner, weights=rom.T0 * rom.sdx)),
                "grid": {v["dx"]: v["CD"] for v in res["runs"].values()}})
    # the hull at speed: linear derivatives and C_D together
    hull = hull_fit(N0, rom)
    if hull is not None:
        # recorded, not used: the hull's side force at speed is not grid-converged (oblique tow with the legs: -45.4, -48.9,
        # -75.9 N at dx 25, 20, 15 mm, still growing over the 15 mm record; research.md W12): the reduced model keeps
        # Clarke's derivatives and the C_D of the spin runs
        hull["used"] = False
        res["hull_at_speed_attempt"] = hull
    hull = None
    lg = legs(res["CD_cross"])
    res["legs"] = lg
    fit = lg.get("fit_identification") if lg else None
    if fit:
        g = lg["geometry"]
        # a_H is not used: the measured 0.05 rests on hull-force differences of 0.03 and -3.5 N, within the hull force's
        # fluctuation and far within its grid dependence at speed
        model = {"C1": fit["C1"], "CDC": fit["CDC"], "A": g["A"], "pos": [g["x"], g["y"], g["z"]],
                 "aH": 0.0, "xH": 0.0, "fit_runs": sorted({q["run"] for q in lg["points"]["0.02"]}),
                 "source": ("LBM captive runs with the VRX engine legs, dx 20 mm: C_1, C_DC from the legs' own force "
                            "(spin, spin with surge, sway, oblique tow, circular motion, combined drift and yaw); "
                            "a_H = 0 (not resolved)")}
        lg["model"] = model
        lg["checks"] = leg_model_checks(model, hull, res["CD_cross"])
    (OUT / "coefficients.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != "legs"}, indent=1, default=float))
    if lg:
        print(json.dumps({k: v for k, v in lg.items() if k not in ("points", "runs")}, indent=1, default=float))


if __name__ == "__main__":
    main()
