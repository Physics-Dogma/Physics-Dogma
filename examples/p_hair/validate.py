#!/usr/bin/env python
"""Validation of the rod engine for hair (results -> examples/p_hair/results/validation/).

    python examples/p_hair/validate.py                    # all checks
    python examples/p_hair/validate.py planar_threshold   # planar_threshold | localized_helix | hair_localized | drag

Against J. T. Miller, A. Lazarus, B. Audoly, P. M. Reis, "Shapes of a suspended curly hair", PRL 112, 068103 (2014):
rod with natural curvature kappa_n, clamped at the top, hanging under its weight; s_bar = kappa_n s from the free end,
w_bar = w / (B kappa_n^3), L_bar = kappa_n L, C_bar = GJ / EI = 1 / (1 + nu).

1. planar_threshold: for long rods (L_bar >> 1) the planar hook loses stability out of its plane below
   w_bar_c = 0.2391 (nu = 0.5, their linear stability analysis). Here: Miller's elastomer rod (r = 1.55 mm,
   E = 1290 kPa, nu = 0.5, rho = 1200 kg/m^3), kappa_n = 50 1/m, L_bar = 20; w_bar is varied through gravity; at each
   w_bar the planar equilibrium is computed and the smallest eigenvalue of the out-of-plane block of the DER Hessian
   (the y coordinates and the twists, decoupled from the in-plane ones by symmetry) gives the onset.
2. localized_helix: L_bar = 19.8, w_bar = 0.12 (their Fig. 4). The 3D equilibrium (from the perturbed planar one by
   implicit Euler relaxation) against their local-helix transition s_bar_LH = 1 / (w_bar C_bar) and their inner-layer
   solution beta_IL = 2 C_bar w_bar^(1/3) / sqrt(4 - 3 C_bar) B_HM((s_bar - s_bar_LH) w_bar^(1/3)) (Hastings-McLeod
   solution of Painleve II, computed here), beta the angle of the tangent from the vertical.
3. hair_localized: the same case (L_bar = 19.8, w_bar = 0.12) with the hair fibre of the example (70 um, E 3.5 GPa,
   G 1.0 GPa, 1300 kg/m^3, real gravity; kappa_n = 46 1/m, L = 0.43 m, C_bar = 0.571): the theory is scale free, so a
   hair with this natural curvature and length must show the same localized helix with its own C_bar.
4. drag: terminal speed of a horizontal hair falling in still air against the speed where the Sucker-Brauer drag equals
   the weight; the drag law against Lamb's Oseen solution at low Re.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from src.rod import forces as Fo  # noqa: E402
from src.rod.materials import AIR, G_STD, HAIR_CURL_KAPPA, hair_params  # noqa: E402
from src.rod.native import NativeRodSystem  # noqa: E402
from src.rod.statics import solve_static  # noqa: E402
from src.rod.system import Clamp, RodParams, RodSystem  # noqa: E402

OUT = HERE / "results" / "validation"
W_C_MILLER = 0.2391

VPS = RodParams(radius=1.55e-3, E=1.29e6, G=1.29e6 / 3.0, rho=1200.0)    # Miller et al. 2014 elastomer rod, nu = 0.5


def hanging_rod(par, kappa_n, L, n, d1=(0.0, 1.0, 0.0)):
    """Rod hanging from the clamp at the origin along -z (clamped edge centred on the clamp, see the thread validation),
    natural curvature kappa_n in the x-z plane (rest polyline: an arc), material director d1 normal to that plane."""
    l = L / (n - 0.5)
    s = -0.5 * l + l * np.arange(n + 1)
    x = np.stack([np.zeros(n + 1), np.zeros(n + 1), -s], 1)
    if kappa_n > 0:
        R = 1.0 / kappa_n
        rest = np.stack([R * (1 - np.cos(s / R)), np.zeros(n + 1), -R * np.sin(s / R)], 1)
    else:
        rest = x.copy()
    return x, (rest, np.asarray(d1, float)), l


def make(cls, par, kappa_n, L, n, g, air=None, start_rest=False, **kw):
    x, rest, l = hanging_rod(par, kappa_n, L, n)
    if start_rest:
        x = rest[0].copy()
    S = cls([(x, par, rest[1], rest)], gravity=(0.0, 0.0, -g), air=air, **kw)
    S.add_clamp(Clamp(0, x[:2], rest[1], np.eye(3), np.zeros(3)))
    return S, l


def beta_profile(S, kappa_n, L, l):
    x = S.x_of(0)
    t = np.diff(x, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    beta = np.arccos(np.clip(-t[:, 2], -1, 1))                 # angle from the vertical (tangent towards the free end: down)
    s_mid = -0.5 * l + l * (np.arange(len(t)) + 0.5)          # arc length of the edge midpoints from the clamp
    return kappa_n * (L - s_mid), beta


# ------------------------------------------------------------------------------------------------ 1 planar threshold
def planar_threshold() -> dict:
    sec = VPS.section()
    kappa_n, Lbar, n = 50.0, 20.0, 160
    L = Lbar / kappa_n
    Cb = sec["GJ"] / sec["EI"]
    wbars = [1.0, 0.6, 0.45, 0.35, 0.3, 0.27, 0.25, 0.24, 0.23, 0.22, 0.2, 0.18]
    S, l = make(NativeRodSystem, VPS, kappa_n, L, n, 1.0)
    P, _ = make(RodSystem, VPS, kappa_n, L, n, 1.0)
    rows = []
    for wb in wbars:
        g = wb * sec["EI"] * kappa_n ** 3 / sec["rhoA"]
        S.gravity = np.array([0, 0, -g])
        solve_static(S, dt=0.05, tol=1e-12, max_steps=4000)
        S.sync_frames()
        P.gravity = S.gravity.copy()
        P.q = S.q.copy()
        P.d1, P.tang, P.ref = [a.copy() for a in S.d1], [a.copy() for a in S.tang], [a.copy() for a in S.ref]
        R, J, _, _ = P.residual(P.q, P.q, np.zeros_like(P.q), 1e6)
        free = ~P.fixed
        out = np.zeros(P.ndof, bool)
        for i in range(n + 1):
            out[4 * i + 1] = True                                 # y of every node
        for j in range(n):
            out[4 * j + 3] = True                                 # twists
        sel = free & out
        A = J.toarray()
        Ao = A[np.ix_(sel, sel)]
        lam = np.linalg.eigvalsh(0.5 * (Ao + Ao.T))[0]
        y_max = float(np.abs(S.x_of(0)[:, 1]).max())
        rows.append({"w_bar": wb, "g_m_s2": g, "lambda_min_out_of_plane": float(lam), "max_abs_y_m": y_max,
                     "tip_z_over_L": float(S.x_of(0)[-1, 2] / L), "static_residual": float(np.abs(R[free]).max())})
        print(f"  w_bar {wb:.3f}: lambda_min(out of plane) {lam:+.4e}, planar (|y| max {y_max:.1e} m)", flush=True)
    # onset: linear interpolation of the sign change
    wc = None
    for a, b in zip(rows, rows[1:]):
        if a["lambda_min_out_of_plane"] > 0 >= b["lambda_min_out_of_plane"]:
            la, lb = a["lambda_min_out_of_plane"], b["lambda_min_out_of_plane"]
            wc = a["w_bar"] + (b["w_bar"] - a["w_bar"]) * la / (la - lb)
    print(f"  onset w_bar_c = {wc} (Miller et al.: {W_C_MILLER} for L_bar -> infinity)", flush=True)
    return {"kappa_n": kappa_n, "L_bar": Lbar, "edges": n, "C_bar": Cb, "rows": rows, "w_bar_c": wc, "w_bar_c_miller": W_C_MILLER,
            "rel_diff": None if wc is None else (wc - W_C_MILLER) / W_C_MILLER}


# ------------------------------------------------------------------------------------------------ 2 localized helix
def hastings_mcleod(S):
    """Hastings-McLeod solution of B'' = S B + 2 B^3 (B ~ Ai(S) for S -> +inf, B ~ sqrt(-S / 2) for S -> -inf)."""
    from scipy.integrate import solve_bvp
    from scipy.special import airy

    a, b = -14.0, 7.0
    s = np.linspace(a, b, 2001)

    def f(x, y):
        return np.vstack([y[1], x * y[0] + 2 * y[0] ** 3])

    def bc(ya, yb):
        return np.array([ya[0] - np.sqrt(-a / 2) * (1 + 1 / (8 * a ** 3)), yb[0] - airy(b)[0]])

    y0 = np.sqrt(np.maximum(-s / 2, 0.0)) + airy(np.maximum(s, -2))[0] * (s > 0)
    sol = solve_bvp(f, bc, s, np.vstack([y0, np.gradient(y0, s)]), tol=1e-9, max_nodes=100000)
    if not sol.success:
        raise RuntimeError(sol.message)
    return np.interp(S, sol.x, sol.y[0], left=np.nan, right=0.0)


def relax_3d(S, dt, T, seed_y=1e-3, sdt=0.05):
    """Implicit Euler relaxation (drag and the integrator's dissipation) from the state with a small out-of-plane push."""
    q = S.q.copy()
    n = (len(q) - 3) // 4
    for i in range(2, n + 1):
        q[4 * i + 1] += seed_y * (i / n) ** 2
    S.set_qv(q, np.zeros_like(q))
    for _ in range(int(round(T / dt))):
        S.step(dt)
    return solve_static(S, dt=sdt, tol=1e-11, max_steps=20000)


def localized_helix(par=VPS, kappa_n=49.5, tag="VPS rod of Miller et al.", sdt=0.05, dynamic=False) -> dict:
    sec = par.section()
    Lbar, wb, n = 19.8, 0.12, 200
    L = Lbar / kappa_n
    Cb = sec["GJ"] / sec["EI"]
    S, l = make(NativeRodSystem, par, kappa_n, L, n, 1.0, air=AIR)
    if not dynamic:
        for w_step in (1.0, 0.5, 0.3, 0.2, wb):                  # planar continuation, then the 3D relaxation
            S.gravity = np.array([0, 0, -w_step * sec["EI"] * kappa_n ** 3 / sec["rhoA"]])
            solve_static(S, dt=sdt, tol=1e-11, max_steps=20000)
        st = relax_3d(S, 0.01, 60.0, sdt=sdt)
    else:                                                        # hair: released straight in air at the final weight
        S.gravity = np.array([0, 0, -wb * sec["EI"] * kappa_n ** 3 / sec["rhoA"]])
        st = relax_3d(S, 1e-3, 20.0, seed_y=1e-4, sdt=sdt)
    sb, beta = beta_profile(S, kappa_n, L, l)
    y_max = float(np.abs(S.x_of(0)[:, 1]).max())
    s_lh = 1.0 / (wb * Cb)
    pref = 2 * Cb * wb ** (1 / 3) / np.sqrt(4 - 3 * Cb)
    b_il = pref * hastings_mcleod((sb - s_lh) * wb ** (1 / 3))
    thr = np.radians(1.5)
    straight = beta <= thr
    # transition: the smallest s_bar above which the rod stays within 1.5 deg of the vertical up to the clamp
    idx = np.where(~straight)[0]
    s_tr = float(sb[idx.min()]) if len(idx) else 0.0       # sb decreases with the index (index 0 at the clamp)
    ii = np.where(np.nan_to_num(b_il, nan=1.0) > thr)[0]
    s_tr_il = float(sb[ii.min()]) if len(ii) else None
    near = np.abs(sb - s_lh) < 3.0 * wb ** (-1 / 3)
    rms = float(np.sqrt(np.nanmean((beta[near] - b_il[near]) ** 2)))
    print(f"  localized helix: 3D (|y| max {y_max:.3f} m); transition s_bar {s_tr:.2f} (inner layer {s_tr_il:.2f}, local helix "
          f"{s_lh:.2f}); rms(beta - beta_IL) in the layer {np.degrees(rms):.2f} deg", flush=True)
    return {"rod": tag, "L_m": L, "g_m_s2": float(-S.gravity[2]), "L_bar": Lbar, "w_bar": wb, "kappa_n": kappa_n, "edges": n, "C_bar": Cb, "max_abs_y_m": y_max,
            "s_bar_transition_der": s_tr, "s_bar_transition_inner_layer": s_tr_il, "s_bar_LH": s_lh,
            "rms_beta_minus_IL_deg_in_layer": float(np.degrees(rms)), "s_bar": sb.tolist(), "beta_deg": np.degrees(beta).tolist(),
            "beta_IL_deg": np.degrees(np.nan_to_num(b_il, nan=-1)).tolist(), "relax": st}


# ------------------------------------------------------------------------------------------------ 3 hair fibre, same case
def hair_localized() -> dict:
    """The localized-helix case (L_bar = 19.8, w_bar = 0.12) with the hair fibre of the example (70 um, E 3.5 GPa,
    G 1.0 GPa, 1300 kg/m^3) under the real gravity: kappa_n = (w / (w_bar EI))^(1/3), C_bar = GJ / EI = 0.571."""
    par = hair_params()
    sec = par.section()
    kappa = (sec["rhoA"] * G_STD / (0.12 * sec["EI"])) ** (1.0 / 3.0)
    return localized_helix(par, kappa, "hair fibre of the example", sdt=1e-3, dynamic=True)


# ------------------------------------------------------------------------------------------------ 4 drag
def drag() -> dict:
    from scipy.optimize import brentq

    par = hair_params()
    sec = par.section()
    d = 2 * sec["radius"]
    rho_a, mu_a = AIR
    w = sec["rhoA"] * G_STD
    vt = brentq(lambda u: Fo.drag_phi(u, d, rho_a, mu_a)[0] - w, 1e-6, 10.0)
    n = 20
    x = np.stack([np.linspace(0, 0.02, n + 1), np.zeros(n + 1), np.zeros(n + 1)], 1)
    S = NativeRodSystem([(x, par, [0, 0, 1.0], None)], air=AIR)
    for _ in range(1000):
        S.step(1e-3)
    v = float(-S.v[2::4][: n + 1].mean()) if False else float(-np.mean([S.v[4 * i + 2] for i in range(n + 1)]))
    table = []
    for Re in (0.01, 0.05, 0.1, 0.5, 1.0):
        table.append({"Re": Re, "Cd_sucker_brauer": Fo.drag_cd(Re), "Cd_lamb_oseen": 8 * np.pi / (Re * (2.002 - np.log(Re)))})
    Re_t = rho_a * vt * d / mu_a
    print(f"  drag: terminal speed {v:.5f} m/s (law {vt:.5f}, Re {Re_t:.3f})", flush=True)
    return {"terminal_speed_sim": v, "terminal_speed_law": vt, "Re": Re_t, "rel_diff": (v - vt) / vt, "lamb_table": table}


CHECKS = {"planar_threshold": planar_threshold, "localized_helix": localized_helix, "hair_localized": hair_localized, "drag": drag}


def main():
    names = sys.argv[1:] or list(CHECKS)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        print(name, flush=True)
        res = CHECKS[name]()
        (OUT / f"{name}.json").write_text(json.dumps(res, indent=1, default=float))
        print(f"  -> {OUT / (name + '.json')}", flush=True)


if __name__ == "__main__":
    main()
