"""BEMT propeller model (src/aero/propeller.py) against UIUC wind-tunnel data, and the PX4 propellers.

1. Validation of the method, independent of the PX4 meshes: the measured blade geometry (chord, twist vs
   r/R) of three APC Slow Flyer propellers from the UIUC Propeller Data Site (Brandt and Selig 2011,
   volume 1) is run through the BEMT at the measured rotation speeds and compared with the measured
   static C_T0, C_P0 and C_T(J), C_P(J). APC 11x3.8SF has the pitch-to-diameter ratio of the x500 1345
   (13 x 4.5, P/D 0.35); APC 10x4.7SF is the propeller the rc_cessna iris mesh is modelled after; APC
   11x4.7SF is a third check. Section polars from NeuralFoil (src/aero/propeller.py docstring):
   NACA 4412 with n_crit = 9, chosen before looking at the data, and a section and transition
   setting (n_crit 9 or 5) chosen from a small candidate set by the fit to the 11x3.8 data only, then
   applied unchanged to the other two propellers (held out).
2. The PX4 propellers: blade geometry extracted from the meshes vs the nominal pitch, BEMT static thrust
   and torque vs the PX4 motorConstant / momentConstant, in-plane drag vs rotorDragCoefficient, rotor
   inertia from the mesh vs the SDF values.
3. Real-time cost: direct BEMT per rotor evaluation and the precomputed table (RotorTable) with its
   interpolation error against the direct BEMT.

Output: results/validation/propeller/{summary.json, uiuc_<prop>.png, px4_geometry.png, px4_thrust.png};
caches the polars, PX4 geometries and tables in data/propellers/{polars,geometry,tables}/.
UIUC files are expected in data/propellers/uiuc/ (see data/propellers/README.md).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.aero.motor import px4_motor_params, rotor_mass_properties  # noqa: E402
from src.aero.propeller import (AIR_DENSITY, PX4_DIR, PX4_PROPELLERS, AirfoilPolar, BladeGeometry,  # noqa: E402
                                Propeller, RotorTable, px4_blade_geometry, section_coordinates)

OUT = ROOT / "results" / "validation" / "propeller"
UIUC = ROOT / "data" / "propellers" / "uiuc"
INCH = 0.0254
BLUE, BLACK, GREEN = "#0000FF", "#000000", "#008000"
PROPS = {"apcsf_11x3.8": 11.0, "apcsf_10x4.7": 10.0, "apcsf_11x4.7": 11.0}
CALIBRATION_PROP = "apcsf_11x3.8"
AIRFOILS = ["naca4412", "naca4409", "naca6409", "naca6412", "clarky", "e63", "sd7037"]
N_CRITS = [9.0, 5.0]  # transition amplification factor: 9 quiet tunnel (XFoil default), 5 turbulent inflow
CANDIDATES = [(a, n) for a in AIRFOILS for n in N_CRITS]
BASELINE = "naca4412_ncrit9"
POLAR_AR = 5.0  # blade aspect ratio for the Viterna c_d,max (UIUC APC SF blades: 4.7 to 5.0)


def load_uiuc(prop):
    """Geometry, static (rpm, CT, CP) and dynamic {rpm: (J, CT, CP)} data of a UIUC propeller."""
    geom = BladeGeometry.from_uiuc(UIUC / f"{prop}_geom.txt", PROPS[prop] * INCH, name=prop)
    st = np.loadtxt(next(UIUC.glob(f"{prop}_static_*.txt")), skiprows=1)
    dyn = {}
    for f in sorted(UIUC.glob(f"{prop}_*_*.txt")):
        m = re.match(rf"{re.escape(prop)}_[a-z]+\d+_(\d+)\.txt", f.name)
        if not m:
            continue
        d = np.loadtxt(f, skiprows=1, ndmin=2)
        if len(d) >= 3:
            dyn[int(m.group(1))] = d[:, :3]
    return geom, st, dyn


def zero_thrust_j(J, CT):
    s = np.flatnonzero((CT[:-1] > 0) & (CT[1:] <= 0))
    if not len(s):
        return float("nan")
    i = s[0]
    return float(J[i] - CT[i] * (J[i + 1] - J[i]) / (CT[i + 1] - CT[i]))


def compare(prop_model: Propeller, st, dyn):
    """Errors of the BEMT against the static and dynamic UIUC data of one propeller."""
    D = prop_model.geometry.diameter
    c0 = prop_model.coefficients(np.zeros(len(st)), st[:, 0])
    out = {"static": {"rpm": st[:, 0].tolist(), "CT_meas": st[:, 1].tolist(), "CP_meas": st[:, 2].tolist(),
                      "CT_bemt": c0["CT"].tolist(), "CP_bemt": c0["CP"].tolist(),
                      "CT_mean_rel_err": float(np.mean(c0["CT"] / st[:, 1] - 1)),
                      "CP_mean_rel_err": float(np.mean(c0["CP"] / st[:, 2] - 1)),
                      "CT_max_abs_rel_err": float(np.max(np.abs(c0["CT"] / st[:, 1] - 1))),
                      "CP_max_abs_rel_err": float(np.max(np.abs(c0["CP"] / st[:, 2] - 1)))}}
    runs = {}
    ect, ecp = [], []
    for rpm, d in dyn.items():
        J, CT, CP = d.T
        c = prop_model.coefficients(J, rpm)
        ct0 = float(np.interp(rpm, st[:, 0], st[:, 1]))
        cp0 = float(np.interp(rpm, st[:, 0], st[:, 2]))
        Jf = np.linspace(0, max(J.max() * 1.05, 0.1), 60)
        cf = prop_model.coefficients(Jf, rpm)
        runs[str(rpm)] = {"J": J.tolist(), "CT_meas": CT.tolist(), "CP_meas": CP.tolist(),
                          "CT_bemt": c["CT"].tolist(), "CP_bemt": c["CP"].tolist(),
                          "J_fine": Jf.tolist(), "CT_fine": cf["CT"].tolist(), "CP_fine": cf["CP"].tolist(),
                          "rms_CT_over_CT0": float(np.sqrt(np.mean((c["CT"] - CT) ** 2)) / ct0),
                          "rms_CP_over_CP0": float(np.sqrt(np.mean((c["CP"] - CP) ** 2)) / cp0),
                          "J_zero_meas": zero_thrust_j(J, CT), "J_zero_bemt": zero_thrust_j(Jf, cf["CT"])}
        ect.append((c["CT"] - CT) / ct0)
        ecp.append((c["CP"] - CP) / cp0)
    ect, ecp = np.concatenate(ect), np.concatenate(ecp)
    out["dynamic"] = runs
    out["rms_CT_over_CT0"] = float(np.sqrt(np.mean(ect**2)))
    out["rms_CP_over_CP0"] = float(np.sqrt(np.mean(ecp**2)))
    out["mean_CT_over_CT0"] = float(np.mean(ect))
    out["mean_CP_over_CP0"] = float(np.mean(ecp))
    jz = [(r["J_zero_meas"], r["J_zero_bemt"]) for r in runs.values() if np.isfinite(r["J_zero_meas"])]
    out["J_zero_meas_mean"] = float(np.mean([a for a, _ in jz])) if jz else float("nan")
    out["J_zero_bemt_mean"] = float(np.mean([b for _, b in jz])) if jz else float("nan")
    out["score"] = out["rms_CT_over_CT0"] + out["rms_CP_over_CP0"] + abs(out["static"]["CT_mean_rel_err"]) \
        + abs(out["static"]["CP_mean_rel_err"])
    return out


def style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": False, "legend.frameon": False,
                         "lines.linewidth": 1.6})
    return plt


def plot_uiuc(prop, res_sel, res_base, sel_name, path):
    plt = style()
    fig, ax = plt.subplots(2, 2, figsize=(9.5, 7.0))
    rpms = sorted(res_sel["dynamic"], key=int)
    shown = [rpms[0], rpms[-1]] if len(rpms) > 1 else rpms
    markers = ["o", "s"]
    styles = ["-", "--"]
    for k, rpm in enumerate(shown):
        rs, rb = res_sel["dynamic"][rpm], res_base["dynamic"][rpm]
        for col, key in ((0, "CT"), (1, "CP")):
            a = ax[0, col]
            a.plot(rs["J"], rs[f"{key}_meas"], markers[k], color=BLACK, mfc="none", ms=6,
                   label=f"measured, {rpm} rpm")
            a.plot(rs["J_fine"], rs[f"{key}_fine"], styles[k], color=BLUE, label=f"BEMT, {sel_name}, {rpm} rpm")
            a.plot(rb["J_fine"], rb[f"{key}_fine"], styles[k], color=GREEN, lw=1.0,
                   label=f"BEMT, {BASELINE}, {rpm} rpm")
    for col, key, name in ((0, "CT", "Thrust coefficient"), (1, "CP", "Power coefficient")):
        a = ax[0, col]
        a.set_xlabel("Advance ratio J = V / (n D)")
        a.set_ylabel(name)
        a.axhline(0, color="#999999", lw=0.6)
        st = res_sel["static"]
        b = ax[1, col]
        b.plot(st["rpm"], st[f"{key}_meas"], "o", color=BLACK, mfc="none", ms=5, label="measured")
        b.plot(st["rpm"], st[f"{key}_bemt"], "-", color=BLUE, label=f"BEMT, {sel_name}")
        b.plot(res_base["static"]["rpm"], res_base["static"][f"{key}_bemt"], "-", color=GREEN, lw=1.0,
               label=f"BEMT, {BASELINE}")
        b.set_xlabel("Rotation speed [rpm]")
        b.set_ylabel(f"Static {name.lower()}")
        b.set_ylim(0, None)
    ax[0, 0].legend(fontsize=8)
    ax[1, 0].legend(fontsize=8)
    fig.suptitle(f"{prop.replace('apcsf_', 'APC Slow Flyer ')}: UIUC wind tunnel vs BEMT", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def time_call(fn, n):
    fn()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t) / n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--no-tables", action="store_true", help="skip building the real-time tables")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {"conventions": "CT = T/(rho n^2 D^4), CP = P/(rho n^3 D^5), J = V/(n D), n in rev/s; "
                              "errors of C_T(J), C_P(J) are RMS over all measured points normalised by the "
                              "measured static coefficient at that rpm"}

    # ---- 1. UIUC validation -------------------------------------------------------------------------
    polars = {}
    for af, nc in CANDIDATES:
        name = f"{af}_ncrit{nc:g}"
        polars[name] = AirfoilPolar.cached(af, aspect_ratio=POLAR_AR, name=name, n_crit=nc)
    summary["polars"] = {n: {"source": p.source, "re_range": p.re_range,
                             "stall_deg": np.degrees(p.alpha_stall).round(2).tolist()} for n, p in polars.items()}
    data = {p: load_uiuc(p) for p in PROPS}
    calib = {}
    for name, pol in polars.items():
        g, st, dyn = data[CALIBRATION_PROP]
        calib[name] = compare(Propeller(g, pol), st, dyn)["score"]
    selected = min(calib, key=calib.get)
    summary["airfoil_selection"] = {"calibration_propeller": CALIBRATION_PROP, "score_by_airfoil": calib,
                                    "selected": selected, "baseline_a_priori": BASELINE,
                                    "score": "rms(CT)/CT0 + rms(CP)/CP0 + |static CT err| + |static CP err|"}
    print(f"airfoil selected on {CALIBRATION_PROP}: {selected}  scores {calib}")
    summary["uiuc"] = {}
    for prop, (g, st, dyn) in data.items():
        res_sel = compare(Propeller(g, polars[selected]), st, dyn)
        res_base = compare(Propeller(g, polars[BASELINE]), st, dyn)
        summary["uiuc"][prop] = {
            "diameter_m": g.diameter, "pitch_075R_in": float(g.pitch(0.75 * g.radius) / INCH),
            "rpm_dynamic": sorted(map(int, dyn)), "rpm_static": [float(st[0, 0]), float(st[-1, 0])],
            "held_out": prop != CALIBRATION_PROP, selected: res_sel, BASELINE: res_base}
        plot_uiuc(prop, res_sel, res_base, selected, args.out / f"uiuc_{prop}.png")
        for lab, r in ((selected, res_sel), (BASELINE, res_base)):
            print(f"{prop:14s} {lab:9s} static CT {100 * r['static']['CT_mean_rel_err']:+6.1f}%  CP "
                  f"{100 * r['static']['CP_mean_rel_err']:+6.1f}%  | J sweep rms CT/CT0 {100 * r['rms_CT_over_CT0']:5.1f}% "
                  f"CP/CP0 {100 * r['rms_CP_over_CP0']:5.1f}%  | J0 meas {r['J_zero_meas_mean']:.3f} bemt "
                  f"{r['J_zero_bemt_mean']:.3f}")

    # ---- 2. PX4 propellers --------------------------------------------------------------------------
    px4 = {}
    geoms = {}
    for name, spec in PX4_PROPELLERS.items():
        g1 = px4_blade_geometry(name, scale=1.0, cache=False)
        px4_blade_geometry(name, scale=1.0, cache=True)  # writes data/propellers/geometry/<name>.json
        d = json.loads((ROOT / "data" / "propellers" / "geometry" / f"{name}.json").read_text())
        geoms[name] = (g1, d)
        mp = rotor_mass_properties(PX4_DIR / spec["mesh"], scale=spec["sdf_scale"], hub_center=spec["hub_center"],
                                   axis=spec["axis"], span_axis=spec["span_axis"])
        i75 = int(np.argmin(np.abs(g1.r / g1.radius - 0.75)))
        px4[name] = {"radius_mesh_m": g1.radius, "tip_radii_m": d["tip_radii"], "sdf_scale": spec["sdf_scale"],
                     "diameter_sdf_m": 2 * g1.radius * spec["sdf_scale"],
                     "r_over_R": (g1.r / g1.radius).tolist(), "chord_over_R": (g1.chord / g1.radius).tolist(),
                     "twist_deg": np.degrees(g1.twist).tolist(), "thickness_ratio": d["thickness_ratio"],
                     "camber_ratio": d["camber_ratio"],
                     "pitch_075R_mesh_scale_in": float(g1.pitch(g1.r[i75]) / INCH),
                     "pitch_over_diameter_075R": float(g1.pitch(g1.r[i75]) / g1.diameter),
                     "mass_properties_sdf_scale": mp}
    # section polar of the 1345 mesh (its outline is a usable airfoil; the iris mesh section is a ~2 % plate)
    g1345, d1345 = geoms["x500_1345_ccw"]
    rr = np.asarray(d1345["r"]) / d1345["radius"]
    sel = (rr > 0.6) & (rr < 0.9)
    xy = section_coordinates(np.asarray(d1345["x_bins"]), np.asarray(d1345["mean_line"])[sel].mean(0),
                             np.asarray(d1345["thickness"])[sel].mean(0))
    nc_sel = float(polars[selected].meta["n_crit"])
    pol_1345 = AirfoilPolar.cached(xy, aspect_ratio=POLAR_AR, name=f"px4_1345_section_ncrit{nc_sel:g}", n_crit=nc_sel)
    summary["px4_1345_section_polar"] = {"source": pol_1345.source, "neuralfoil_confidence_attached":
                                         pol_1345.meta.get("neuralfoil_confidence_attached")}

    # BEMT vs PX4 constants
    w = np.linspace(200.0, 1000.0, 9)
    x500 = px4_motor_params(PX4_DIR / "x500" / "model.sdf")[0]
    cessna = px4_motor_params(PX4_DIR / "rc_cessna" / "model.sdf")[0]
    g_11 = data["apcsf_11x3.8"][0]
    cases = {
        "x500 1345 mesh, SDF scale (D 0.293 m), mesh section": (px4_blade_geometry("x500_1345_ccw"), pol_1345, x500),
        "x500 1345 mesh, SDF scale (D 0.293 m), " + selected: (px4_blade_geometry("x500_1345_ccw"), polars[selected], x500),
        "x500 1345 mesh, mesh scale (D 0.346 m), mesh section": (px4_blade_geometry("x500_1345_ccw", 1.0), pol_1345, x500),
        "13x4.5 reference: APC 11x3.8SF geometry scaled to D 13 in, " + selected:
            (g_11.scaled(13.0 / 11.0, "apcsf_11x3.8_to_13in"), polars[selected], x500),
        "rc_cessna iris mesh (D 0.258 m), " + selected: (px4_blade_geometry("rc_cessna_iris_ccw"), polars[selected], cessna),
        "APC 10x4.7SF UIUC geometry, " + selected: (data["apcsf_10x4.7"][0], polars[selected], cessna),
    }
    consts = {}
    for lab, (g, pol, mp) in cases.items():
        pr = Propeller(g, pol)
        o = pr.solve(w, 0.0)
        kT = o["thrust"] / w**2
        # in-plane drag at hover-like speed: H / (omega V_ip) for V_ip = 2 and 5 m/s, PX4 rotorDragCoefficient
        wh = 600.0
        oe = pr.solve(np.full(2, wh), 0.0, np.array([2.0, 5.0]))
        consts[lab] = {"D_m": g.diameter, "omega": w.tolist(), "kT": kT.tolist(),
                       "kT_mean": float(np.mean(kT)), "kT_over_px4": float(np.mean(kT) / mp.motor_constant),
                       "Q_over_T": (o["torque"] / o["thrust"]).tolist(),
                       "Q_over_T_mean": float(np.mean(o["torque"] / o["thrust"])),
                       "px4_motorConstant": mp.motor_constant, "px4_momentConstant": mp.moment_constant,
                       "H_over_omegaV_at_600rad_s": (oe["h_force"] / (wh * np.array([2.0, 5.0]))).tolist(),
                       "px4_rotorDragCoefficient": mp.rotor_drag_coefficient,
                       "roll_moment_over_omegaV_at_600rad_s": (oe["roll_moment"] / (wh * np.array([2.0, 5.0]))).tolist(),
                       "px4_rollingMomentCoefficient": mp.rolling_moment_coefficient,
                       "hover_omega_for_px4_thrust_at_1000": float(np.sqrt(mp.motor_constant * 1e6 / np.mean(kT)))}
        print(f"{lab}: kT {np.mean(kT):.3e} ({np.mean(kT) / mp.motor_constant:.2f} x PX4 {mp.motor_constant:.3e}), "
              f"Q/T {np.mean(o['torque'] / o['thrust']):.4f} (PX4 {mp.moment_constant}), "
              f"H/(wV) {consts[lab]['H_over_omegaV_at_600rad_s'][0]:.2e} (PX4 {mp.rotor_drag_coefficient:.2e})")
    # measured static k for the UIUC props (k = CT rho D^4 / (4 pi^2), highest rpm), and scaled to 13 in
    meas_k = {}
    for prop, (g, st, _) in data.items():
        meas_k[prop] = float(st[-1, 1] * AIR_DENSITY * g.diameter**4 / (4 * np.pi**2))
    meas_k["apcsf_11x3.8 scaled to 13 in (D^4)"] = meas_k["apcsf_11x3.8"] * (13.0 / 11.0) ** 4
    summary["px4"] = {"propellers": px4, "bemt_vs_px4_constants": consts, "uiuc_measured_kT_highest_rpm": meas_k,
                      "px4_sdf": {"x500_motorConstant": x500.motor_constant, "x500_momentConstant": x500.moment_constant,
                                  "rc_cessna_motorConstant": cessna.motor_constant,
                                  "x500_rotor_sdf_mass": 0.016076923076923075, "x500_rotor_sdf_izz": 2.649858234714004e-05,
                                  "rc_cessna_rotor_sdf_mass": 0.005, "rc_cessna_rotor_sdf_izz": 0.000167604,
                                  "rc_cessna_turningDirection": cessna.direction,
                                  "rc_cessna_visual_mesh": "iris_prop_ccw.dae"}}

    # ---- 3. real-time cost and table ----------------------------------------------------------------
    timing = {}
    pr = Propeller(px4_blade_geometry("x500_1345_ccw"), pol_1345)
    timing["direct_axial_one_rotor_ms"] = 1e3 * time_call(lambda: pr.solve(600.0, 2.0), 20)
    timing["direct_oblique_one_rotor_ms"] = 1e3 * time_call(lambda: pr.solve(600.0, 2.0, 5.0), 20)
    timing["direct_oblique_four_rotors_ms"] = 1e3 * time_call(
        lambda: pr.solve(np.full(4, 600.0), np.full(4, 2.0), np.full(4, 5.0)), 20)
    timing["direct_oblique_batch1000_per_point_ms"] = time_call(
        lambda: pr.solve(np.full(1000, 600.0), np.linspace(-3, 10, 1000), 3.0), 2)
    tables = {}
    if not args.no_tables:
        for name, pol in (("x500_1345_ccw", pol_1345), ("rc_cessna_iris_ccw", polars[selected])):
            p = Propeller(px4_blade_geometry(name), pol)
            t0 = time.perf_counter()
            tab = RotorTable.build(p)
            tb = time.perf_counter() - t0
            tab.save(ROOT / "data" / "propellers" / "tables" / f"{name}_{pol.name}.npz")
            chk = tab.check(p, n=600)
            tables[name] = {"polar": pol.name, "build_s": tb, "grid": list(tab.coef.shape[:3]), "check": chk}
            v4 = np.array([[0.5, -0.3, -2.0], [1.0, 0.0, -1.0], [-2.0, 1.0, 0.0], [0.0, 0.0, 3.0]])
            timing[f"table_four_rotors_ms_{name}"] = 1e3 * time_call(
                lambda: tab.forces(np.full(4, 600.0), v4, direction="ccw"), 200)
            timing[f"table_one_rotor_ms_{name}"] = 1e3 * time_call(
                lambda: tab.forces(600.0, v4[:1], direction="ccw"), 200)
            print(f"table {name}: build {tb:.1f} s, check {chk}")
    summary["timing"] = timing
    summary["tables"] = tables
    print("timing", {k: round(v, 4) for k, v in timing.items()})

    plot_px4(geoms, data, consts, w, args.out)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"wrote {args.out / 'summary.json'}")
    return 0


def plot_px4(geoms, data, consts, w, out):
    plt = style()
    fig, ax = plt.subplots(2, 2, figsize=(9.5, 7.0))
    for row, (name, prop, nominal) in enumerate((("x500_1345_ccw", None, (13.0, 4.5)),
                                                 ("rc_cessna_iris_ccw", "apcsf_10x4.7", (10.0, 4.7)))):
        g1, _ = geoms[name]
        x = g1.r / g1.radius
        ax[row, 0].plot(x, g1.chord / g1.radius, "-", color=BLUE, label="PX4 mesh (extracted)")
        ax[row, 1].plot(x, np.degrees(g1.twist), "-", color=BLUE, label="PX4 mesh (extracted)")
        if prop is not None:
            gu = data[prop][0]
            ax[row, 0].plot(gu.r / gu.radius, gu.chord / gu.radius, "o", color=BLACK, mfc="none", ms=5,
                            label="APC 10x4.7SF, UIUC measured")
            ax[row, 1].plot(gu.r / gu.radius, np.degrees(gu.twist), "o", color=BLACK, mfc="none", ms=5,
                            label="APC 10x4.7SF, UIUC measured")
        D, P = nominal
        xs = np.linspace(0.15, 1.0, 50)
        ax[row, 1].plot(xs, np.degrees(np.arctan(P / (np.pi * D * xs))), "--", color=BLACK, lw=1.0,
                        label=f"constant pitch {P} in, D {D:g} in")
        ax[row, 0].set_ylabel("Chord / tip radius")
        ax[row, 1].set_ylabel("Pitch angle [deg]")
        title = "x500 1345 propeller mesh" if row == 0 else "rc_cessna iris propeller mesh"
        ax[row, 0].set_title(title, fontsize=10)
        ax[row, 1].set_title(title, fontsize=10)
        for a in ax[row]:
            a.set_xlabel("Radius / tip radius")
            a.legend(fontsize=8)
            a.set_ylim(0, None)
    fig.tight_layout()
    fig.savefig(out / "px4_geometry.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for a, prefix, px4k, title in ((ax[0], "x500", 8.54858e-06, "x500 rotor"), (ax[1], "rc_cessna", 1.2e-05, "rc_cessna puller")):
        a.plot(w, px4k * w**2, "-", color="#FF0000", label="PX4 motorConstant x omega^2")
        for lab, c in consts.items():
            ok = lab.startswith(prefix) or (prefix == "x500" and lab.startswith("13x4.5")) or \
                (prefix == "rc_cessna" and lab.startswith("APC 10x4.7"))
            if not ok:
                continue
            if "reference" in lab or "UIUC" in lab:
                kw = {"color": GREEN, "ls": "--"}
            elif "mesh scale" in lab:
                kw = {"color": "#00AAAA", "ls": ":"}
            elif "mesh section" in lab or prefix == "rc_cessna":
                kw = {"color": BLUE, "ls": "-"}
            else:
                kw = {"color": "#CC00CC", "ls": "-."}
            short = lab.replace("x500 1345 mesh, ", "1345 mesh, ").replace(
                "13x4.5 reference: APC 11x3.8SF geometry scaled to D 13 in", "APC 11x3.8SF scaled to 13 in (UIUC geometry)")
            a.plot(w, np.asarray(c["kT"]) * w**2, label="BEMT, " + short, **kw)
        a.set_xlabel("Rotation speed [rad/s]")
        a.set_ylabel("Static thrust [N]")
        a.set_title(title, fontsize=10)
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "px4_thrust.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
