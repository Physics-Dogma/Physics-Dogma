#!/usr/bin/env python
"""Validation of the reduced model (src/marine/reduced.py) against LBM runs not used to identify it, and against Journee.

  kernels   the state-space radiation kernels against the direct convolution (impulse-response fit error, a regular-wave
            response with both)
  journee   heave and pitch in regular head waves at zero speed of Journee's Wigley III (KG = 0.907 d, depth 0.83 m) against
            the LBM runs of stage 3 (wigley.py, never used by the reduced model) and the experiment (Table 10-III)
  roll      free roll decay from 5 deg against the LBM decay from 5 deg (the damping was identified from 10 deg)
  sail      the self-propelled LBM run replayed with its logged thrust and rudder angle: speed, heading, track, roll, pitch

    python examples/n_boat/rom_validate.py all
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from src.marine import waves  # noqa: E402
from src.marine.reduced import BoatROM, Coefficients, wavenumber  # noqa: E402

RES = HERE / "results"
CAPY = RES / "capytaine"
OUT = RES / "rom"
JOURNEE_10III = {1.0: (0.29, 0.57), 1.25: (0.45, 0.63), 1.5: (0.57, 0.57), 1.75: (0.67, 0.54), 2.0: (0.74, 0.50)}


def coef():
    p = OUT / "coefficients.json"
    return Coefficients.load(p) if p.exists() else Coefficients()


def kernels():
    rom_ss = BoatROM(CAPY / "boat_kg0.5_h0.5.json", coef(), dt=0.01, kernel_mode="ss")
    rom_cv = BoatROM(CAPY / "boat_kg0.5_h0.5.json", coef(), dt=0.01, kernel_mode="convolution")
    errs = {f"{i}{j}": e for (i, j), e in rom_ss.rad.fit_err.items()}
    out = {}
    for rom in (rom_ss, rom_cv):
        rom.dof = np.array([0, 0, 1, 1, 1, 0], float)
        rom.add_wave(0.01, 2 * math.pi / 0.9, math.radians(90.0))
        z = []
        for _ in range(1500):
            rom.step()
            z.append(rom.eta[2:5].copy())
        out[rom.rad.mode] = np.array(z)
    d = np.abs(out["ss"] - out["convolution"]).max(axis=0) / np.maximum(np.abs(out["convolution"]).max(axis=0), 1e-12)
    res = {"impulse_response_rel_error": errs, "beam_sea_response_rel_diff_heave_roll_pitch": d.tolist()}
    print(json.dumps(res, indent=1))
    return res


def journee():
    p = CAPY / "boat_kg0.9067_h0.83.json"
    res = {}
    for lam_L in (1.0, 1.25, 1.5, 2.0):
        rom = BoatROM(p, Coefficients(), dt=0.005)
        rom.dof = np.array([0, 0, 1, 0, 1, 0], float)
        rom.eta[5] = math.pi                           # bow towards -x, waves towards +x: head seas
        lam = lam_L * rom.L
        k = 2 * math.pi / lam
        om = math.sqrt(9.81 * k * math.tanh(k * 0.83))
        a = 0.0067
        rom.add_wave(a, om, 0.0)
        t, z, th = [], [], []
        T = 2 * math.pi / om
        while rom.t < 25 * T:
            rom.step()
            t.append(rom.t); z.append(rom.eta[2]); th.append(rom.eta[4])
        t, z, th = np.array(t), np.array(z), np.array(th)
        w = t > 15 * T
        za = waves.harmonic_amplitudes(z[w], om, t[w], 1)[0]
        ta = waves.harmonic_amplitudes(th[w], om, t[w], 1)[0]
        lb = None
        for name in (f"III_L1_lam{lam_L:g}_Fn0_dx0.01_center", f"III_L1_lam{lam_L:g}_Fn0_dx0.01"):
            q = RES / "wigley" / name / "result.json"
            if q.exists():
                lb = json.loads(q.read_text())
                break
        res[lam_L] = {"rom_heave": za / a, "rom_pitch": ta * rom.L / (2 * math.pi * a),
                      "lbm_heave": lb["heave_rao"] if lb else None, "lbm_pitch": lb["pitch_rao_journee"] if lb else None,
                      "lbm_run": lb["case"] if lb else None, "journee_heave": JOURNEE_10III[lam_L][0], "journee_pitch": JOURNEE_10III[lam_L][1]}
    print(json.dumps(res, indent=1))
    return res


def _peaks(tt, pp):
    zc = np.where(np.sign(pp[:-1]) != np.sign(pp[1:]))[0]
    out = [(float(tt[0]), float(np.degrees(abs(pp[0]))))]
    out += [(float(tt[a_ + np.argmax(np.abs(pp[a_:b_]))]), float(np.degrees(np.abs(pp[a_:b_]).max()))) for a_, b_ in zip(zc[:-1], zc[1:])]
    return out


CAPY_V2 = CAPY / "boat_kg0.5_h0.5_v2.json"


def roll():
    """Free roll decays from 5 deg, calm water: the reduced model (Capytaine radiation, converged mesh with lid; Ikeda's viscous
    components) against the LBM decays (none used to identify it): hinged at the CoG (roll only) and free (6 DoF), dx 12.5 and
    6.25 mm. Peaks and half periods of the first 2 s."""
    res = {}
    for name, mode in (("roll_decay_hinged_dx0.0125_r5_implicit", "hinged"), ("roll_decay_hinged_dx0.00625_r5_implicit", "hinged"),
                       ("roll_decay_free_dx0.0125_r5_implicit", "free"), ("roll_decay_free_dx0.00625_r5_implicit", "free")):
        q = RES / "captive" / f"{name}.npy"
        if not q.exists():
            continue
        r = np.load(q)
        tl, pl = r[:, 0], r[:, 1]
        rom = BoatROM(CAPY_V2, coef(), dt=0.005)
        rom.dof = np.array([0, 0, 0, 1, 0, 0] if mode == "hinged" else [1, 1, 1, 1, 1, 1], float)
        rom.eta[3] = pl[0]
        t, ph = [], []
        while rom.t < min(tl[-1], 3.0):
            rom.step()
            t.append(rom.t); ph.append(rom.eta[3])
        t, ph = np.array(t), np.array(ph)
        pr, plb = _peaks(t, ph)[:8], _peaks(tl, pl)[:8]
        res[name] = {"mode": mode, "rom_peaks": pr, "lbm_peaks": plb,
                     "rom_half_period": float(np.mean(np.diff([x[0] for x in pr[1:6]]))), "lbm_half_period": float(np.mean(np.diff([x[0] for x in plb[1:6]])))}
        print(name, "ROM", [round(x[1], 2) for x in pr], round(res[name]["rom_half_period"], 3), "| LBM", [round(x[1], 2) for x in plb], round(res[name]["lbm_half_period"], 3))
    return res


def sail():
    L = np.load(RES / "sail/log.npz")
    meta = json.loads((RES / "sail/summary.json").read_text())
    s = meta["settings"]
    rom = BoatROM(CAPY_V2, coef(), dt=0.01)
    rom.set_nonlinear(True)
    rom.enable_added_resistance(CAPY / "strips_heave.json")
    rom.eta[0], rom.eta[1], rom.eta[5] = s["x0"], s["y0"], math.pi
    lam = s["wavelength"]
    k = 2 * math.pi / lam
    om = math.sqrt(9.81 * k * math.tanh(k * s["depth"]))
    # the LBM basin's wave: eta = a cos(k (x - x_p) - omega t) (piston at x_p = 0.15 m, no ramp)
    rom.add_wave(s["amplitude"], om, 0.0, phase=-k * 0.15)
    tl = L["t"]
    out = {k_: [] for k_ in ("t", "x", "y", "heading", "u", "roll", "pitch", "heave")}
    while rom.t < tl[-1]:
        rom.thrust = float(np.interp(rom.t, tl, L["thrust"]))
        rom.delta = math.radians(float(np.interp(rom.t, tl, L["delta"])))
        rom.step()
        out["t"].append(rom.t); out["x"].append(rom.eta[0]); out["y"].append(rom.eta[1]); out["heading"].append(math.degrees(rom.eta[5]))
        out["u"].append(rom.nu[0]); out["roll"].append(math.degrees(rom.eta[3])); out["pitch"].append(math.degrees(rom.eta[4])); out["heave"].append(rom.eta[2])
    o = {k_: np.array(v) for k_, v in out.items()}
    cmp = {}
    for key, lk, sc in (("u", "u", 1.0), ("heading", "heading", 1.0), ("x", "x", 1.0), ("y", "y", 1.0), ("pitch", "pitch", 1.0), ("roll", "roll", 1.0), ("heave", "z", 1e3)):
        a = np.interp(tl, o["t"], o[key])
        b = L[lk]
        if key == "heading":
            a = np.degrees(np.unwrap(np.radians(a)))
            b = np.degrees(np.unwrap(np.radians(b)))
            b = b + 360.0 * np.round((a[0] - b[0]) / 360.0)
        w = tl > 2.0
        cmp[key] = {"rms_diff": float(np.sqrt(np.mean(((a - b)[w] * sc) ** 2))), "lbm_std": float(np.std(b[w] * sc)), "rom_std": float(np.std(a[w] * sc)),
                    "rom_end": float(a[-1] * sc), "lbm_end": float(b[-1] * sc)}
    print(json.dumps(cmp, indent=1))
    np.savez_compressed(OUT / "sail_replay.npz", **o)
    return cmp


JOURNEE_8III_FN02 = {  # Journee (1992) Table 8-III, Wigley III, Fn 0.2: lambda/L: (z_a/zeta_a, theta_a/(k zeta_a), R_aw / (rho g zeta_a^2 B^2/L))
    0.75: (0.245, 0.34, (3.3, 5.0)), 1.0: (0.685, 1.445, (19.6, 19.7)), 1.25: (0.71, 1.10, (1.7, 5.9, 7.5, 6.5, 11.3)),
    1.5: (0.82, 0.83, (2.5, 3.2)), 1.75: (0.875, 0.685, (-2.1, 0.1)), 2.0: (0.885, 0.60, (0.9, 0.5))}


def added_resistance():
    """Heave, pitch and added resistance of Journee's Wigley III (KG 0.907 d, depth 0.83 m, free in heave and pitch, the
    speed held) at Fn 0.2 in regular head waves (zeta_a = 20 mm at 3 m scale = 6.7 mm here): the reduced model with the
    strip-theory speed terms and the Gerritsma-Beukelman added resistance, against Journee's Table 8-III."""
    p = CAPY / "boat_kg0.9067_h0.83_v2.json"
    res = {}
    U = 0.2 * math.sqrt(9.81)
    for lamL, (zj, tj, rj) in JOURNEE_8III_FN02.items():
        rom = BoatROM(p, Coefficients(), dt=0.005)
        rom.enable_added_resistance(CAPY / "strips_heave.json")
        rom.dof = np.array([0, 0, 1, 0, 1, 0], float)
        rom.eta[5] = math.pi
        k = 2 * math.pi / lamL
        om = math.sqrt(9.81 * k * math.tanh(k * 0.83))
        a = 0.02 / 3.0
        rom.add_wave(a, om, 0.0)
        ome = om + k * U
        T = 2 * math.pi / ome
        t, z, th, R = [], [], [], []
        while rom.t < 30 * T:
            rom.nu[0] = U
            rom.step()
            rom.eta[0] = -U * rom.t
            t.append(rom.t); z.append(rom.eta[2]); th.append(rom.eta[4]); R.append(rom.raw.R_inst)
        t, z, th, R = map(np.array, (t, z, th, R))
        w = t > 18 * T
        za = waves.harmonic_amplitudes(z[w], ome, t[w], 1)[0]
        ta = waves.harmonic_amplitudes(th[w], ome, t[w], 1)[0]
        Rm = float(np.mean(R[w]))
        Rn = Rm / (1000 * 9.81 * a * a * rom.B_ ** 2 / rom.L)
        res[lamL] = {"heave": za / a, "pitch": ta / (k * a), "R_aw_nd": Rn, "journee": {"heave": zj, "pitch": tj, "R_aw_nd": list(rj)}}
        print(lamL, "heave", round(za / a, 3), zj, "| pitch", round(ta / (k * a), 3), tj, "| R_aw'", round(Rn, 2), rj, flush=True)
    return res


def turn_calm():
    """Calm-water turn with the rudder at 30 deg from t = 4 s (LBM: boat-following window, dx 12.5 mm, boat.py --full --window
    --amplitude 0 --t-turn 4, results/turn_window_calm; not used to identify anything): the reduced model driven by the LBM's
    thrust and rudder histories; heading, speed, rudder force."""
    L = np.load(RES / "turn_window_calm/log.npz")
    tl = L["t"]
    rom = BoatROM(CAPY_V2, coef(), dt=0.01)
    rom.eta[5] = math.pi
    out = []
    while rom.t < tl[-1]:
        rom.thrust = float(np.interp(rom.t, tl, L["thrust"]))
        rom.delta = math.radians(float(np.interp(rom.t, tl, L["delta"])))
        rom.step()
        out.append((rom.t, math.degrees(rom.eta[5]), rom.nu[0], math.degrees(rom.nu[5]), rom.last.get("F_N", 0.0)))
    o = np.array(out)
    hl = np.degrees(np.unwrap(np.radians(L["heading"])))
    res = {}
    for tt in (4.0, 6.0, 8.0, 10.0, 12.0):
        i, j = int(np.argmin(abs(o[:, 0] - tt))), int(np.argmin(abs(tl - tt)))
        res[f"{tt:g}"] = {"rom_heading": float(o[i, 1]), "lbm_heading": float(hl[j]), "rom_u": float(o[i, 2]), "lbm_u": float(L["u"][j])}
    w, wl = o[:, 0] > 8.5, tl > 8.5
    res["turn_rate_after_8.5s"] = {"rom_deg_s": float(np.polyfit(o[w, 0], o[w, 1], 1)[0]), "lbm_deg_s": float(np.polyfit(tl[wl], hl[wl], 1)[0]),
                                   "rom_u": float(o[w, 2].mean()), "lbm_u": float(L["u"][wl].mean()), "rom_F_N": float(o[w, 4].mean()),
                                   "lbm_F_N": float(L["F_N"][wl].mean())}
    print(json.dumps(res, indent=1))
    return res


def headsea(nonlinear: bool = False):
    """Head-sea leg of the self-propelled LBM run (t 2.5 to 6 s) with the reduced model driven along the LBM's own track:
    position, heading and forward speed prescribed from results/sail/log.npz (sway, heave, roll, pitch free), so that the
    wave heading the hull sees (up to 7 deg off head seas) and the encounter frequency are the LBM's. Roll, pitch, heave rms
    against the LBM's; ``nonlinear``: body-nonlinear hydrostatics and Froude-Krylov (src/marine/hydro_nl.py)."""
    L = np.load(RES / "sail/log.npz")
    s = json.loads((RES / "sail/summary.json").read_text())["settings"]
    rom = BoatROM(CAPY_V2, coef(), dt=0.005)
    if nonlinear:
        rom.set_nonlinear(True)
    lam = s["wavelength"]
    k = 2 * math.pi / lam
    om = math.sqrt(9.81 * k * math.tanh(k * s["depth"]))
    rom.add_wave(s["amplitude"], om, 0.0, phase=-k * 0.15)
    tl = L["t"]
    hd = np.unwrap(np.radians(L["heading"]))
    rd = np.gradient(hd, tl)
    rom.eta[0], rom.eta[1], rom.eta[5] = L["x"][0], L["y"][0], hd[0]
    rom.dof = np.array([0, 1, 1, 1, 1, 0], float)
    out = {k_: [] for k_ in ("t", "roll", "pitch", "heave")}
    t_end = 6.0
    while rom.t < t_end:
        tt = rom.t
        rom.eta[0] = float(np.interp(tt, tl, L["x"])); rom.eta[1] = float(np.interp(tt, tl, L["y"])); rom.eta[5] = float(np.interp(tt, tl, hd))
        rom.nu[0] = float(np.interp(tt, tl, L["u"])); rom.nu[5] = float(np.interp(tt, tl, rd))
        rom.thrust = 0.0
        rom.delta = math.radians(float(np.interp(tt, tl, L["delta"])))
        rom.step()
        out["t"].append(rom.t); out["roll"].append(math.degrees(rom.eta[3])); out["pitch"].append(math.degrees(rom.eta[4])); out["heave"].append(1e3 * rom.eta[2])
    o = {k_: np.array(v) for k_, v in out.items()}
    w = (o["t"] > 2.5) & (o["t"] < 6.0)
    wl = (tl > 2.5) & (tl < 6.0)
    res = {}
    for key, lk, sc in (("roll", "roll", 1.0), ("pitch", "pitch", 1.0), ("heave", "z", 1e3)):
        res[key] = {"rom_rms": float(np.std(o[key][w])), "lbm_rms": float(np.std(L[lk][wl] * sc))}
    res["nonlinear"] = nonlinear
    print(json.dumps(res))
    return res


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    res = {}
    for name, fn in (("kernels", kernels), ("journee", journee), ("roll", roll), ("sail", sail), ("added_resistance", added_resistance), ("turn_calm", turn_calm), ("headsea", headsea),
                     ("headsea_nonlinear", lambda: headsea(True))):
        if what in (name, "all"):
            try:
                res[name] = fn()
            except FileNotFoundError as e:
                res[name] = f"missing input: {e}"
                print(name, "missing input:", e)
    prev = json.loads((OUT / "validation.json").read_text()) if (OUT / "validation.json").exists() else {}
    prev.update({k: v for k, v in res.items()})
    (OUT / "validation.json").write_text(json.dumps(prev, indent=1, default=float))
