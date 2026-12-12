#!/usr/bin/env python
"""Ikeda's component method for the roll damping of the boat (Wigley III form, L = 1 m, B = 0.1 m, d = 62.5 mm, KG = 0.5 d,
roll about the CoG): a cross-check of the viscous roll damping identified from the LBM decays (research.md).

Components (Ikeda, Himeno & Tanaka 1978, "A prediction method for ship roll damping", Rep. 405, Dept. Naval Arch., Univ. Osaka
Prefecture; collected in Himeno 1981, "Prediction of ship roll damping: state of the art", Rep. 239, Dept. Naval Arch. Mar. Eng.,
Univ. Michigan; ITTC Recommended Procedure 7.5-02-07-04.5, "Numerical estimation of roll damping"):
  * friction B_F: Kato (1958) as given by Himeno (1981), with Ikeda's speed correction (1 + 4.1 U / (omega L)); the turbulent
    form 0.787 rho S r_f^2 sqrt(omega nu) (1 + 0.00814 (r_f^2 phi_a^2 omega / nu)^0.386) (Falzarano et al. 2015, Ocean Syst.
    Eng. 5, 55, eq. 6),
  * eddy B_E (zero speed, per section, Lewis-form sections; Ikeda's C_R with f1, f2, f3, gamma, C_P) integrated along the
    hull, and Ikeda's forward-speed reduction (0.04 omega L / U)^2 / (1 + (0.04 omega L / U)^2),
  * lift B_L (Ikeda 1978 as in Himeno 1981: rho/2 U L d k_N l_o l_R (1 - 1.4 OG / l_R + 0.7 OG^2 / (l_o l_R)), l_o = 0.3 d,
    l_R = 0.5 d, k_N = 2 pi d / L + kappa (4.1 B / L - 0.045), kappa = 0 for C_M <= 0.92),
  * wave B_W: the radiation damping of the panel code (Capytaine, capytaine_roll.py), not Ikeda's strip formula.
OG is the distance of the roll axis (the CoG) below the water line (positive into the water), as in the ITTC procedure.

Validity: Ikeda's eddy formula was fitted to conventional ship sections with a bilge (Ikeda et al. 1978: sigma 0.5 to 0.99,
H0 0.5 to 2.5 against our sigma 0.667, H0 <= 0.8); the simplified formula of Kawahara, Maekawa & Ikeda (2009) is limited
to B/d 2.5 to 4.5 (ours 1.6) and is not used. The numbers are an order-of-magnitude cross-check, not a reference.

    python examples/n_boat/ikeda_roll.py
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

RHO, NU = 1000.0, 1.0e-6


def lewis(Bs, Ts, Ss):
    """Lewis-form coefficients of a section from its breadth, draught and area (von Kerczek & Tuck 1969)."""
    H = Bs / (2 * Ts)
    sig = Ss / (Bs * Ts)
    C1 = (3 + 4 * sig / math.pi) + (1 - 4 * sig / math.pi) * ((H - 1) / (H + 1)) ** 2
    a3 = (-C1 + 3 + math.sqrt(9 - 2 * C1)) / C1
    a1 = (1 + a3) * (H - 1) / (H + 1)
    M = Bs / (2 * (1 + a1 + a3))
    return a1, a3, M, sig, H


def eddy_section(Bs, Ts, Ss, OG, om, phia):
    """Ikeda's zero-speed eddy damping per unit length [N m s / m] of one section (Himeno 1981, eqs. 37-46)."""
    a1, a3, M, sig, H0 = lewis(Bs, Ts, Ss)
    # r_max: the largest distance of the Lewis contour from the origin, at psi = 0 or psi = 1/2 arccos(a1 (1 + a3) / (4 a3))
    def r_of(psi):
        return M * math.sqrt(((1 + a1) * math.sin(psi) - a3 * math.sin(3 * psi)) ** 2 + ((1 - a1) * math.cos(psi) + a3 * math.cos(3 * psi)) ** 2)
    cands = [0.0]
    arg = a1 * (1 + a3) / (4 * a3) if a3 != 0 else 2.0
    if abs(arg) <= 1.0:
        cands.append(0.5 * math.acos(arg))
    psi = max(cands, key=r_of)
    rmax = r_of(psi)
    A0 = -2 * a3 * math.cos(5 * psi) + a1 * (1 - a3) * math.cos(3 * psi) + ((6 - 3 * a1) * a3 ** 2 + (a1 ** 2 - 3 * a1) * a3 + a1 ** 2) * math.cos(psi)
    B0 = -2 * a3 * math.sin(5 * psi) + a1 * (1 - a3) * math.sin(3 * psi) + ((6 + 3 * a1) * a3 ** 2 + (3 * a1 + a1 ** 2) * a3 + a1 ** 2) * math.sin(psi)
    Hh = 1 + a1 ** 2 + 9 * a3 ** 2 + 2 * a1 * (1 - 3 * a3) * math.cos(2 * psi) - 6 * a3 * math.cos(4 * psi)
    f1 = 0.5 * (1 + math.tanh(20 * (sig - 0.7)))
    f2 = 0.5 * (1 - math.cos(math.pi * sig)) - 1.5 * (1 - math.exp(-5 * (1 - sig))) * math.sin(math.pi * sig) ** 2
    f3 = 1 + 4 * math.exp(-1.65e5 * (1 - sig) ** 2)
    H0p = H0 / (1 - OG / Ts)
    sigp = (sig - OG / Ts) / (1 - OG / Ts)
    gam = math.sqrt(math.pi) * f3 * (rmax + 2 * M / Hh * math.sqrt(A0 ** 2 + B0 ** 2)) / (2 * Ts * (1 - OG / Ts) * math.sqrt(H0p * sigp))
    Cp = 0.5 * (0.87 * math.exp(-gam) - 4 * math.exp(-0.187 * gam) + 3)
    # bilge radius (Ikeda): R = 2 d sqrt(H0 (sigma - 1) / (pi - 4)), limited to d and to B/2
    R = 2 * Ts * math.sqrt(max(H0 * (sig - 1) / (math.pi - 4), 0.0))
    if H0 >= 1 and R > Ts:
        R = Ts
    if H0 < 1 and R > H0 * Ts:
        R = 0.5 * Bs
    CR = (rmax / Ts) ** 2 * Cp * ((1 - f1 * R / Ts) * (1 - OG / Ts - f1 * R / Ts) + f2 * (H0 - f1 * R / Ts) ** 2)
    return 4 / (3 * math.pi) * RHO * Ts ** 4 * om * phia * CR, {"a1": a1, "a3": a3, "sigma": sig, "H0": H0, "gamma": gam, "Cp": Cp, "CR": CR, "R": R}


def components(om, phia, U, B_wave, I_virt):
    w = Wigley.model("III", L=1.0)
    w.KG = 0.5 * w.d
    L, B, d = w.L, w.B, w.d
    OG = d - w.KG
    hs = w.hydrostatics()
    Cb = hs["V"] / (L * B * d)
    from resistance import wetted_area  # noqa: E402
    S = wetted_area(w)
    # friction (Kato; Himeno 1981 eq. 9 with OG positive downward)
    r_f = ((0.887 + 0.145 * Cb) * (S / L) - 2 * OG) / math.pi
    BF0 = 0.787 * RHO * S * r_f ** 2 * math.sqrt(om * NU) * (1 + 0.00814 * (r_f ** 2 * phia ** 2 * om / NU) ** 0.386)
    BF = BF0 * (1 + 4.1 * U / (om * L))
    # eddy: sections along the hull (Wigley sections are one parabola scaled in breadth)
    xs = np.linspace(-L / 2, L / 2, 81)[1:-1]
    be = []
    info_mid = None
    for x in xs:
        Bs = 2 * float(w.half_breadth(x, 0.0))
        Ss = 2.0 / 3.0 * Bs * d
        b, inf = eddy_section(Bs, d, Ss, OG, om, phia)
        be.append(b)
        if abs(x) < 0.01:
            info_mid = inf
    BE0 = float(np.trapezoid(be, xs))
    K = 0.04 * om * L / U if U > 0 else None
    BE = BE0 * (K ** 2 / (1 + K ** 2)) if K else BE0
    # lift (forward speed)
    CM = 2.0 / 3.0
    kappa = 0.0 if CM <= 0.92 else (0.1 if CM <= 0.97 else 0.3)
    lo, lR = 0.3 * d, 0.5 * d
    kN = 2 * math.pi * d / L + kappa * (4.1 * B / L - 0.045)
    BL = RHO / 2 * U * L * d * kN * lo * lR * (1 - 1.4 * OG / lR + 0.7 * OG ** 2 / (lo * lR))
    tot = BF + BE + BL + B_wave
    z = lambda b: b / (2 * om * I_virt)  # noqa: E731
    return {"omega": om, "phi_a_deg": math.degrees(phia), "U": U, "B_F": BF, "B_E": BE, "B_E0": BE0, "B_L": BL, "B_W": B_wave,
            "B_total": tot, "zeta_F": z(BF), "zeta_E": z(BE), "zeta_L": z(BL), "zeta_W": z(B_wave), "zeta_total": z(tot),
            "eddy_midship": info_mid, "r_f": r_f, "S": S, "OG": OG, "Cb": Cb, "I_virtual": I_virt}


def main():
    sys.path.insert(0, str(HERE))
    cj = json.loads((HERE / "results/capytaine/roll_convergence_cosine.json").read_text())
    run = [r for r in cj["runs"] if r["lid"]][-1]
    om_c = np.array(run["omega"])
    B44 = np.array(run["B"])[:, 1, 1]
    A44 = np.array(run["A"])[:, 1, 1]
    I44, C44 = cj["I44"], cj["C44"]
    out = []
    for om, label in ((run["hinged_undamped"]["omega_n"], "hinged, potential-flow natural frequency"), (2 * math.pi / 0.66, "hinged, LBM period"),
                      (2 * math.pi / 0.62, "free roll, potential-flow period")):
        Iv = I44 + float(np.interp(om, om_c, A44))
        Bw = float(np.interp(om, om_c, B44))
        for phi in (2.0, 5.0, 10.0):
            for U in (0.0, 0.6):
                c = components(om, math.radians(phi), U, Bw, Iv)
                c["case"] = label
                out.append(c)
                print(f"{label:42s} om {om:5.2f} phi {phi:4.1f} U {U:.1f}: zeta F {c['zeta_F']:.4f} E {c['zeta_E']:.4f} L {c['zeta_L']:.4f} "
                      f"W {c['zeta_W']:.4f} total {c['zeta_total']:.4f}")
    (HERE / "results/rom/ikeda_roll.json").write_text(json.dumps(out, indent=1, default=float))
    print("midship eddy section:", out[0]["eddy_midship"])


if __name__ == "__main__":
    main()
