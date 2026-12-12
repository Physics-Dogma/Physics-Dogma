#!/usr/bin/env python
"""Checks of the WAM-V reduced model (src/marine/wamv_rom.py) against published data and LBM runs not used to build it.

  trials   calm-water sea trials of the WAM-V USV16 (Sarda et al. 2016, Figs. 6 to 8, read from the figures): acceleration at
           70 % and 100 % throttle, the circle test spun on the spot (port -100 %, starboard +100 %), the zig-zag with one
           motor at 100 % and the other off; the reduced model (with and without the thruster legs of the VRX engine mesh) and
           the VRX 1.0 model of Bingham et al. (2019) (3-DoF Fossen model with xU, xUU, yV, nR and the GLF thrust per thruster)
  lbm      the LBM pure-sway run of the bare hull (not used to identify anything) against the reduced model's prediction, and
           every LBM run with the engine legs (fitted and held out) against the model with the identified and the textbook legs
  periods  natural periods of heave, roll and pitch of the reduced model (free decay in calm water) against the undamped
           estimate sqrt(C / (M + A(omega_n)))

    python examples/n_boat/validate_wamv.py all      # -> results/wamv/validation.json, results/wamv/trials.png
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from src.marine.wamv import thrust_total_glf  # noqa: E402
from src.marine.wamv_rom import Params, WamvROM, load_identified, thrust_one  # noqa: E402

OUT = HERE / "results" / "wamv"
from src.marine.wamv_rom import CAPY_DEFAULT as CAPY  # noqa: E402

# read from Sarda et al. (2016) Figs. 6 to 8 (test curves; about +-0.02 m/s and +-0.01 rad/s reading accuracy)
TRIALS = {"accel70_u_steady": 1.12, "accel100_u_steady": 1.54, "accel100_u_at_5s": 1.45, "accel70_u_at_5s": 1.05,
          "spin_r": 0.37, "spin_u": 0.18, "spin_u_before": 1.47, "zigzag_r_peak": 0.145, "zigzag_half_period_s": 7.0}


def coef_params(struts=True, which="identified", propulsion="propeller"):
    """The reduced model's parameters (src/marine/wamv_rom.load_identified): "identified" = the engine-leg model from the
    LBM captive runs with the legs (the default model); "previous" = the first version (textbook lifting-surface legs);
    both with Clarke's linear hull derivatives and the cross-flow C_D of the LBM spin runs. "legs_fine": the identified leg
    model with C_1 and C_DC scaled by the growth of the legs' force from the 20 mm to the 15 mm lattice (grid sensitivity)."""
    p = Params(struts=struts, nonlinear=False, propulsion=propulsion)
    load_identified(p, OUT / "coefficients.json", which="previous" if which == "previous" else "identified")
    if which == "legs_fine" and p.leg_C1 is not None:
        p.leg_C1 *= LEG_GRID_FACTOR[0]
        p.C_DC *= LEG_GRID_FACTOR[1]
    return p


def leg_grid_factor():
    """Ratios of the legs' lateral force on the 15 mm to the 20 mm lattice: in the oblique tow at 1 m/s (8 deg, where the
    lift-like term C_1 dominates) and in the spin at u = 0 (66 deg, where the cross-flow term C_DC dominates)."""
    try:
        g = json.loads((OUT / "coefficients.json").read_text())["legs"]["grid"]
        f = []
        for case in ("tow_u1_v0.14_r0", "spin_r0.37"):
            v = dict(zip(g[case]["Y_legs"]["dx"], g[case]["Y_legs"]["values"]))
            f.append(v[0.015] / v[0.02])
        return tuple(f)
    except Exception:  # noqa: BLE001
        return (1.0, 1.0)


LEG_GRID_FACTOR = leg_grid_factor()


def run_rom(cmds, T, struts=True, which="identified", propulsion="propeller"):
    rom = WamvROM(CAPY, coef_params(struts, which, propulsion), dt=0.01)
    rec = []
    while rom.t < T:
        rom.cmd[:] = cmds(rom.t)
        rom.step()
        rpm = rom.prop.rpm if rom.prop is not None else (0.0, 0.0)
        rec.append((rom.t, rom.nu[0], rom.nu[1], rom.nu[5], rom.T[0], rom.T[1], rpm[0], rpm[1]))
    return np.array(rec)


def run_vrx(cmds, T, dt=0.01):
    """VRX 1.0 (Bingham et al. 2019): M = diag(m, m, Iz) (added mass 0), D = diag(xU + xUU |u|, yV, nR), Coriolis of the rigid
    body, the GLF thrust at each thruster (+-1.027 m)."""
    m, Iz = 180.0, 446.0
    u = v = r = 0.0
    t = 0.0
    rec = []
    while t < T:
        cp, cs = cmds(t)
        Tp, Ts = float(thrust_total_glf(cp)), float(thrust_total_glf(cs))
        X = Tp + Ts - (51.3 + 72.4 * abs(u)) * u + m * v * r
        Y = -40.0 * v - m * u * r
        N = 1.027 * (Ts - Tp) - 400.0 * r
        u += dt * X / m
        v += dt * Y / m
        r += dt * N / Iz
        t += dt
        rec.append((t, u, v, r))
    return np.array(rec)


def zigzag(t):
    if t < 17.0:
        return (1.0, 1.0)
    k = int((t - 17.0) // TRIALS["zigzag_half_period_s"])
    if k >= 8:
        return (1.0, 1.0)
    return (1.0, 0.0) if k % 2 == 0 else (0.0, 1.0)


def trials():
    cases = {"accel70": (lambda t: (0.7, 0.7), 60.0), "accel100": (lambda t: (1.0, 1.0), 60.0),
             "spin": (lambda t: (1.0, 1.0) if t < 18.0 else (-1.0, 1.0), 58.0), "zigzag": (zigzag, 80.0)}
    out, series = {}, {}
    for name, fn in (("rom", lambda c, T: run_rom(c, T, True)),
                     ("rom_bollard", lambda c, T: run_rom(c, T, True, propulsion="bollard")),
                     ("rom_previous", lambda c, T: run_rom(c, T, True, "previous", propulsion="bollard")),
                     ("rom_legs_grid_sensitivity", lambda c, T: run_rom(c, T, True, "legs_fine")),
                     ("rom_bare_hull", lambda c, T: run_rom(c, T, False)),
                     ("rom_bare_hull_bollard", lambda c, T: run_rom(c, T, False, propulsion="bollard")), ("vrx_1.0", run_vrx)):
        res = {}
        for case, (cmd, T) in cases.items():
            a = fn(cmd, T)
            series[(name, case)] = a
            t = a[:, 0]
            if case.startswith("accel"):
                res[f"{case}_u_steady"] = float(a[t > 50, 1].mean())
                res[f"{case}_u_at_5s"] = float(a[np.argmin(abs(t - 5.0)), 1])
            elif case == "spin":
                sel = (t > 35) & (t < 55)
                res["spin_r"] = float(a[sel, 3].mean())
                res["spin_u"] = float(a[sel, 1].mean())
                if a.shape[1] > 4:
                    res["spin_T_port"], res["spin_T_stbd"] = float(a[sel, 4].mean()), float(a[sel, 5].mean())
                    res["spin_rpm_port"], res["spin_rpm_stbd"] = float(a[sel, 6].mean()), float(a[sel, 7].mean())
            else:
                sel = (t > 24) & (t < 73)
                res["zigzag_r_peak"] = float(0.5 * (a[sel, 3].max() - a[sel, 3].min()))
        out[name] = res
    out["trial"] = TRIALS
    out["leg_grid_factor"] = LEG_GRID_FACTOR
    out["note_propulsion"] = ("'rom', 'rom_legs_grid_sensitivity', 'rom_bare_hull': the propeller and motor model "
                              "(src/marine/propeller.py) with the surge resistance re-derived from Sarda's data (wamv_propeller.py); "
                              "'rom_bollard', 'rom_previous', 'rom_bare_hull_bollard': the previous propulsion (bollard thrust at "
                              "every speed with Sarda's lumped drag fit)")
    out["note"] = ("trial values read from the figures of Sarda et al. (2016) (USV16 with two 120 N trolling-motor thrusters on "
                   "azimuthing mounts at 0 deg); the reduced model and VRX carry the VRX engine mesh: 'rom' = the engine-leg model "
                   "identified from the LBM captive runs with the legs; 'rom_previous' = the first version (textbook lifting-surface "
                   "legs); 'rom_legs_grid_sensitivity' = the identified legs with C_1 and C_DC scaled by the 15 mm / 20 mm ratios of "
                   "the legs' force in the oblique tow and in the spin; 'rom_bare_hull' = without the legs (the same hull in all: Clarke's derivatives, C_D 1.06 from the LBM spin)")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 2, figsize=(12, 8))
        sty = {"rom": "-", "rom_bollard": "-.", "rom_previous": (0, (5, 1, 1, 1)), "rom_legs_grid_sensitivity": (0, (1, 3)),
               "rom_bare_hull": "--", "rom_bare_hull_bollard": (0, (3, 1, 1, 1, 1, 1)), "vrx_1.0": ":"}
        for (name, case), a in series.items():
            k = {"accel70": (0, 0, 1), "accel100": (0, 0, 1), "spin": (0, 1, 3), "zigzag": (1, 0, 3)}[case]
            axx = ax[k[0], k[1]]
            axx.plot(a[:, 0], a[:, k[2]], linestyle=sty[name], label=f"{name} {case}")
        ax[0, 0].axhline(TRIALS["accel70_u_steady"], color="k", lw=0.8); ax[0, 0].axhline(TRIALS["accel100_u_steady"], color="k", lw=0.8)
        ax[0, 0].set_ylabel("u [m/s]"); ax[0, 0].set_title("acceleration (lines: trials, Sarda Fig. 6)")
        ax[0, 1].axhline(TRIALS["spin_r"], color="k", lw=0.8); ax[0, 1].set_ylabel("r [rad/s]"); ax[0, 1].set_title("spin (trial: Fig. 7)")
        ax[1, 0].axhline(TRIALS["zigzag_r_peak"], color="k", lw=0.8); ax[1, 0].axhline(-TRIALS["zigzag_r_peak"], color="k", lw=0.8)
        ax[1, 0].set_ylabel("r [rad/s]"); ax[1, 0].set_title("zig-zag 100/0 % (trial peaks: Fig. 8)")
        for (name, case), a in series.items():
            if case == "spin":
                ax[1, 1].plot(a[:, 0], a[:, 1], linestyle=sty[name], label=name)
        ax[1, 1].axhline(TRIALS["spin_u"], color="k", lw=0.8); ax[1, 1].set_ylabel("u [m/s]"); ax[1, 1].set_title("spin: surge")
        for a_ in ax.flat:
            a_.legend(fontsize=7); a_.set_xlabel("t [s]"); a_.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(OUT / "trials.png", dpi=110)
    except Exception as e:  # noqa: BLE001
        print("no figure:", e)
    return out


def lbm_sway():
    out = {}
    for f in sorted((OUT / "captive").glob("sway_*.json")):
        d = json.loads(f.read_text())
        if d.get("legs") or "smoke" in f.stem:
            continue
        co = json.loads((OUT / "coefficients.json").read_text())
        row = {"lbm_Y": d["Y"], "lbm_Y_std": d["Y_std"], "v": d["v"], "dx": d["dx"]}
        # the model with C_D identified on the same lattice (the like-for-like check of the cross-flow model) and with the
        # Richardson-extrapolated C_D (the one the reduced model uses)
        same = [v for v in co["runs"].values() if abs(v["dx"] - d["dx"]) < 1e-9]
        for tag, cd in (("same_lattice", same[0]["CD"] if same else None), ("model", co["CD_cross"])):
            if cd is None:
                continue
            p_ = coef_params(False)
            p_.CD_cross = cd
            rom = WamvROM(CAPY, p_, dt=0.01)
            rom.nu[:] = [0.0, d["v"], 0.0, 0.0, 0.0, 0.0]
            rom.mmg_forces()
            row[f"rom_Y_{tag}"] = rom.last["Y_hull"]
            row[f"CD_{tag}"] = cd
            row[f"rel_diff_{tag}"] = rom.last["Y_hull"] / d["Y"] - 1 if d["Y"] else None
        out[f.stem] = row
    return out


def periods():
    out = {}
    for dof, name in ((2, "heave"), (3, "roll"), (4, "pitch")):
        rom = WamvROM(CAPY, Params(nonlinear=False), dt=0.01)
        rom.eta[dof] = 0.05 if dof == 2 else math.radians(5.0)
        rec = []
        while rom.t < 8.0:
            rom.step()
            rec.append((rom.t, rom.eta[dof]))
        a = np.array(rec)
        zc = np.where(np.sign(a[:-1, 1]) != np.sign(a[1:, 1]))[0]
        T = 2 * float(np.diff(a[zc, 0]).mean()) if len(zc) > 2 else float("nan")
        C = {2: rom.C33, 3: rom.C44, 4: rom.C55}[dof]
        Mrb = {2: rom.m, 3: rom.M_RB[3, 3], 4: rom.M_RB[4, 4]}[dof]
        # undamped estimate with A(omega) at that frequency (fixed point)
        w = 2 * math.pi / T if np.isfinite(T) else 6.0
        for _ in range(20):
            A = float(np.interp(w, rom.omega, rom.A_w[:, dof, dof]))
            w = math.sqrt(C / (Mrb + A))
        peaks = np.abs(a[:, 1])
        out[name] = {"period_decay": T, "period_estimate": 2 * math.pi / w, "first_peaks": [float(x) for x in a[zc[:4] + 1, 1]] if len(zc) > 3 else []}
    return out


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    p = OUT / "validation.json"
    res = json.loads(p.read_text()) if p.exists() else {}
    geo = json.loads((OUT / "geometry.json").read_text())
    res["hydrostatics"] = {"draft_checks": geo["draft_checks"], "source": "RobotX 16' WAM-V specification 2022 (estimated drafts)"}
    if what in ("all", "trials"):
        res["trials"] = trials()
    if what in ("all", "lbm"):
        res["lbm_sway"] = lbm_sway()
        # the LBM runs with the engine legs against the reduced model (identified and textbook legs; identify_wamv.py)
        co = json.loads((OUT / "coefficients.json").read_text())
        res["lbm_legs"] = co.get("legs", {}).get("checks", {})
    if what in ("all", "periods"):
        res["periods"] = periods()
    res["thrust_check"] = {"table2_total": {k: v for k, v in __import__("src.marine.wamv", fromlist=["SARDA_TABLE2"]).SARDA_TABLE2.items()},
                           "glf_total": {k: float(thrust_total_glf(k / 100)) for k in (20, 30, 40, 50, 60, 70, 80, 90, 100, -50, -100)},
                           "rom_per_thruster": {k: thrust_one(k / 100) for k in (20, 50, 70, 100, -100)}}
    p.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != "thrust_check"}, indent=1, default=float))


if __name__ == "__main__":
    main()
