#!/usr/bin/env python
"""Is the roll of the LBM head-sea run parametric roll? GM_T of the boat (Wigley III form, L = 1 m, KG = 0.5 d) on the wave of
boat.py (lambda = 1.25 m, a = 20 mm, depth 0.5 m) with the hull balanced in sinkage and trim on the wave (quasi-static, the
"GM in waves" of the IMO second-generation intact stability criteria for parametric roll, MSC.1/Circ.1627 (2020), Level 2,
and of ITTC 7.5-02-07-04.5), for wave crest positions along the hull; then the damped Mathieu equation
    phi'' + 2 zeta omega_n phi' + omega_n^2 (GM(t) / GM_0) phi = 0,  GM(t) = GM_m + GM_a cos(omega_e t)
(Francescutto 2001; Spyrou 2005) at the encounter frequency of the head-sea run: stable or not, and the growth rate.

    python examples/n_boat/parametric_roll.py
    python examples/n_boat/parametric_roll.py lbm     # GM along the heave and pitch of the LBM head-sea run
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from src.marine.hull import Wigley  # noqa: E402
from src.marine.hydro_nl import NonlinearFK  # noqa: E402
from src.marine.reduced import wavenumber  # noqa: E402
from src.marine.rigid import rotvec  # noqa: E402

RHO, G = 1000.0, 9.81
OUT = HERE / "results" / "rom"


def hull_fk(depth=0.5):
    w = Wigley.model("III", L=1.0)
    w.KG = 0.5 * w.d
    P, N, A = w.surface(nx=200, nz=24, nzf=8, with_deck=True)
    return w, NonlinearFK(P, N, A, depth)


def balance(fk, mg, waves, t, z0, th0, xg=0.0):
    """Sinkage z and trim theta (heading pi: bow towards -x, waves towards +x) where F_z = m g and M_y = 0 (Newton)."""
    z, th = z0, th0
    for _ in range(30):
        def res(z_, th_):
            R = rotvec(np.array([0.0, 0.0, math.pi])) @ rotvec(np.array([0.0, th_, 0.0]))
            F, M = fk.force(np.array([xg, 0.0, z_]), R, t, waves)
            return np.array([F[2] - mg, M @ R[:, 1]]), R
        r, R = res(z, th)
        if np.abs(r).max() < 1e-7 * mg:
            break
        J = np.zeros((2, 2))
        for j, (dz, dth) in enumerate(((1e-5, 0.0), (0.0, 1e-5))):
            J[:, j] = (res(z + dz, th + dth)[0] - r) / (dz + dth)
        s = np.linalg.solve(J, -r)
        z, th = z + s[0], th + s[1]
    return z, th, R


def mathieu(om_n, zeta, h, om_e, T_end=200.0):
    """Floquet growth rate (per second) of the damped Mathieu equation, from the monodromy matrix over one period."""
    Te = 2 * math.pi / om_e
    n = 2000
    dt = Te / n
    Y = np.eye(2)
    def f(t, y):
        return np.array([y[1], -2 * zeta * om_n * y[1] - om_n ** 2 * (1 + h * math.cos(om_e * t)) * y[0]])
    for col in range(2):
        y = Y[:, col].copy()
        t = 0.0
        for _ in range(n):
            k1 = f(t, y); k2 = f(t + dt / 2, y + dt / 2 * k1); k3 = f(t + dt / 2, y + dt / 2 * k2); k4 = f(t + dt, y + dt * k3)
            y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            t += dt
        Y[:, col] = y
    mu = np.abs(np.linalg.eigvals(Y)).max()
    return math.log(mu) / Te


def main():
    w, fk = hull_fk()
    hs = w.hydrostatics()
    m = RHO * hs["V"]
    mg = m * G
    zg0 = w.KG - w.d
    res = {}
    # calm water: equilibrium and GM_T of the surface quadrature (check against the hydrostatics of the hull formula)
    z, th, R = balance(fk, mg, [], 0.0, zg0, 0.0)
    gm0 = fk.gm_t(np.array([0, 0, z]), R, 0.0, [], mg)
    res["calm"] = {"z_cg": z, "z_cg_formula": zg0, "trim_deg": math.degrees(th), "GM_T": gm0, "GM_T_formula": hs["GM_T"]}
    lam, a, depth = 1.25, 0.020, 0.5
    k = 2 * math.pi / lam
    om = math.sqrt(G * k * math.tanh(k * depth))
    waves = [(a, om, k, 0.0, 0.0)]
    xs = np.linspace(-lam / 2, lam / 2, 25)   # crest position relative to amidships
    gms, zz, tt = [], [], []
    for xc in xs:
        # crest at x = xc at t = 0: eta = a cos(k (x - xc)) -> phase -k xc
        wv = [(a, om, k, 0.0, -k * xc)]
        z, th, R = balance(fk, mg, wv, 0.0, zg0, 0.0)
        gms.append(fk.gm_t(np.array([0, 0, z]), R, 0.0, wv, mg)); zz.append(z - res["calm"]["z_cg"]); tt.append(math.degrees(th))
    gms = np.array(gms)
    res["wave"] = {"lambda": lam, "a": a, "omega": om, "crest_x": xs.tolist(), "GM_T": gms.tolist(), "sinkage": zz, "trim_deg": tt,
                   "GM_crest_amidships": float(gms[len(xs) // 2]), "GM_trough_amidships": float(gms[0]),
                   "GM_mean": float(gms[:-1].mean()), "GM_amp": float(0.5 * (gms.max() - gms.min()))}
    # Mathieu at the head-sea encounter frequency of the LBM run (u = 0.625 m/s) and of the reduced model's run
    om_n = 2 * math.pi / 0.62          # free roll period, Capytaine (0.621 s); the LBM free decay gives 0.54 s at dx 12.5 mm
    h = res["wave"]["GM_amp"] / res["wave"]["GM_mean"]
    out = []
    for U in (0.0, 0.3, 0.6, 0.625, 0.8):
        om_e = om + k * U
        for zeta in (0.0, 0.03, 0.06, 0.1):
            out.append({"U": U, "omega_e": om_e, "ratio_omega_e_over_omega_n": om_e / om_n, "zeta": zeta,
                        "growth_rate_per_s": mathieu(om_n * math.sqrt(res["wave"]["GM_mean"] / gm0), zeta, h, om_e)})
    res["mathieu"] = {"omega_n": om_n, "h": h, "cases": out}
    # the width of the instability regions for this h (zeta 0): omega_e / omega_n where the growth rate is positive
    ratios = np.linspace(0.6, 2.6, 201)
    gr = [mathieu(om_n, 0.0, h, r * om_n) for r in ratios]
    res["mathieu"]["unstable_ratios_zeta0"] = [float(r) for r, g in zip(ratios, gr) if g > 1e-4]
    gr3 = [mathieu(om_n, 0.03, h, r * om_n) for r in ratios]
    res["mathieu"]["unstable_ratios_zeta0.03"] = [float(r) for r, g in zip(ratios, gr3) if g > 1e-4]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "parametric_roll.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"calm": res["calm"], "GM_crest": res["wave"]["GM_crest_amidships"], "GM_trough": res["wave"]["GM_trough_amidships"],
                      "GM_mean": res["wave"]["GM_mean"], "GM_amp": res["wave"]["GM_amp"], "h": h,
                      "unstable_zeta0": res["mathieu"]["unstable_ratios_zeta0"], "unstable_zeta0.03": res["mathieu"]["unstable_ratios_zeta0.03"],
                      "cases": [(c["U"], round(c["ratio_omega_e_over_omega_n"], 3), c["zeta"], round(c["growth_rate_per_s"], 4)) for c in out]}, indent=1))


if __name__ == "__main__" and len(sys.argv) == 1:
    main()


def along_lbm_run():
    """GM_T at the instantaneous pose of the LBM head-sea run (results/sail/log.npz: heave, pitch, heading, position) in the
    incident wave at that time (the basin's wave eta = a cos(k (x - x_p) - omega t), piston at x_p = 0.15 m): the GM
    variation the actual motions produce (heave and pitch of the run are larger than the quasi-static balance)."""
    w, fk = hull_fk()
    hs = w.hydrostatics()
    mg = RHO * hs["V"] * G
    Lg = np.load(HERE / "results/sail/log.npz")
    s = json.loads((HERE / "results/sail/summary.json").read_text())["settings"]
    lam, a = s["wavelength"], s["amplitude"]
    k = 2 * math.pi / lam
    om = math.sqrt(G * k * math.tanh(k * s["depth"]))
    waves = [(a, om, k, 0.0, -k * 0.15)]
    t = Lg["t"]
    sel = np.where((t > 2.5) & (t < 6.0))[0][::4]
    zg0 = w.KG - w.d
    gm, tt = [], []
    for i in sel:
        R = rotvec(np.array([0, 0, math.radians(Lg["heading"][i])])) @ rotvec(np.array([0, math.radians(Lg["pitch"][i]), 0]))
        x = np.array([Lg["x"][i], Lg["y"][i], zg0 + Lg["z"][i]])
        gm.append(fk.gm_t(x, R, t[i], waves, mg)); tt.append(t[i])
    gm, tt = np.array(gm), np.array(tt)
    u = float(np.mean(Lg["u"][sel]))
    om_e = om + k * u
    c = np.polyfit(tt, gm, 0)[0]
    M = np.stack([np.cos(om_e * tt), np.sin(om_e * tt), np.ones_like(tt)], 1)
    co, *_ = np.linalg.lstsq(M, gm, rcond=None)
    amp = float(math.hypot(co[0], co[1]))
    out = {"u": u, "omega_e": om_e, "GM_mean": float(co[2]), "GM_amp_at_omega_e": amp, "GM_min": float(gm.min()), "GM_max": float(gm.max()),
           "h": amp / co[2], "t": tt.tolist(), "GM": gm.tolist()}
    p = OUT / "parametric_roll.json"
    d = json.loads(p.read_text())
    d["along_lbm_run"] = out
    p.write_text(json.dumps(d, indent=1, default=float))
    print({k_: v for k_, v in out.items() if k_ not in ("t", "GM")})


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "lbm":
    along_lbm_run()


def hill_growth(om_n0, zeta, gm_coef, om_e, gm0):
    """Floquet growth rate [1/s] of phi'' + 2 zeta om phi' + om_n0^2 (GM(t) / GM_0) phi = 0, GM(t) a Fourier series in omega_e
    (gm_coef: mean, then cos/sin pairs of harmonics 1, 2, ...): Hill's equation; om = om_n0 sqrt(GM_mean / GM_0)."""
    Te = 2 * math.pi / om_e
    n = 3000
    dt = Te / n
    om = om_n0 * math.sqrt(gm_coef[0] / gm0)
    def gm(t):
        v = gm_coef[0]
        for j in range(1, (len(gm_coef) - 1) // 2 + 1):
            v += gm_coef[2 * j - 1] * math.cos(j * om_e * t) + gm_coef[2 * j] * math.sin(j * om_e * t)
        return v
    def f(t, y):
        return np.array([y[1], -2 * zeta * om * y[1] - om_n0 ** 2 * gm(t) / gm0 * y[0]])
    Y = np.eye(2)
    for col in range(2):
        y = Y[:, col].copy()
        t = 0.0
        for _ in range(n):
            k1 = f(t, y); k2 = f(t + dt / 2, y + dt / 2 * k1); k3 = f(t + dt / 2, y + dt / 2 * k2); k4 = f(t + dt, y + dt * k3)
            y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            t += dt
        Y[:, col] = y
    return math.log(np.abs(np.linalg.eigvals(Y)).max()) / Te


def hill_lbm():
    """Hill's equation with the GM(t) of the LBM run (harmonics 1 to 4 of the encounter frequency)."""
    p = OUT / "parametric_roll.json"
    d = json.loads(p.read_text())
    a = d["along_lbm_run"]
    t, g, oe = np.array(a["t"]), np.array(a["GM"]), a["omega_e"]
    cols = [np.ones_like(t)]
    for n in (1, 2, 3, 4):
        cols += [np.cos(n * oe * t), np.sin(n * oe * t)]
    c, *_ = np.linalg.lstsq(np.stack(cols, 1), g, rcond=None)
    gm0 = d["calm"]["GM_T"]
    out = []
    for T_n in (0.54, 0.58, 0.62, 0.66):         # calm-water roll periods: LBM free decay at dx 12.5 mm .. potential flow
        om_n0 = 2 * math.pi / T_n
        for zeta in (0.0, 0.01, 0.02, 0.03, 0.04, 0.06):
            out.append({"T_n": T_n, "zeta": zeta, "growth_per_s": hill_growth(om_n0, zeta, c, oe, gm0)})
    a["fourier_mm"] = (1e3 * c).tolist()
    a["hill"] = out
    p.write_text(json.dumps(d, indent=1, default=float))
    for o in out:
        print(o)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "hill":
    hill_lbm()
