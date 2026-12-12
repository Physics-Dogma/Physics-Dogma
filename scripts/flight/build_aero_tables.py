"""Train the real-time airframe models of src/aero/airframe.py in the LBM wind tunnel (src/aero/wind_tunnel.py).

Vehicles (third_party/px4_models, propellers excluded):

* ``x500``: frame, motor bases and bells. Relative wind over the whole sphere: azimuth psi = 0 .. 180 deg every
  30 deg plus 45 and 135 deg (the arm directions; psi < 0 by the left-right mirror symmetry of the frame,
  checked with a held-out mirrored run) and elevation theta = -60 .. 60 every 30 deg plus the poles (descent,
  climb): 47 runs at 6 mm, scaled by the 3 mm / 6 mm drag ratios of two directions (``--x500-grid-check``,
  the 2 to 3 cell tubes are over-resolved-viscous at 6 mm). The frame is a bluff body
  (plates, tubes, landing gear) whose drag hardly depends on Re in the subcritical range, so the coarse LES at
  the nominal Re (10 m/s) is representative; the direction grid is justified by the held-out runs.
* ``rc_cessna``: body, control surfaces, wheels. LBM table over the whole sphere of (alpha, beta): one alpha
  row per sideslip (beta = 0 dense, 15 and 35 deg medium, 60 deg coarse, 90 deg one run; beta < 0 by mirror
  symmetry), control increments at beta = 0 for alpha = 0, 25, 45 deg, held-out runs for the interpolation
  error. The LBM cannot resolve the attached boundary layers of the wing at the flight Reynolds number
  (1.6e5) on a grid that fits the GPU (results/validation/wind_tunnel: lift of a NACA 0012 wing a factor
  2 to 4 low at 24 cells per chord, no convergence up to 48), so the attached flow is modelled with a vortex
  lattice of the measured planform (lift, moments, control and rate derivatives; Re-independent potential
  flow), a viscous drag build-up at the flight Re (Raymer, Aircraft Design, 5th ed., 2012, sec. 12.5) and
  slender-body fuselage moments (Munk 1924). The attached lift rounds off to a stall peak set by a C_L,max
  criterion (wing C_L,max = 0.9 c_l,max of a thin cambered section at the flight Re, ``stall_criterion``)
  and decays to the LBM table of the separated flow over 10 deg past the peak; the LBM friction-drag excess
  is removed only where the flow is attached (src/aero/airframe.py, RcCessnaAirframe). The stall angles are
  the uncertain part (+-2 deg).

Units SI, body frame FLU (SDF base_link). Coefficients: forces / (q S), roll and yaw moments / (q S b), pitch
moment / (q S c); x500 with S_ref = top-view area, L_ref = motor diagonal.

Outputs: data/aero/{x500,rc_cessna}_airframe.npz and .json (settings, Re, grid, runtimes, errors),
results/validation/aero/*.png, results/validation/aero/summary.json. Finished LBM runs are cached in results/validation/aero/runs_<vehicle>.json
(``--force`` reruns). ``--vehicles rc_cessna --plot-only`` rebuilds the real-time model data, checks and plots
from the cached runs and never starts the LBM (a missing run is an error).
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

from src.aero.airframe import (MIRROR_Y, LiftingSurface, RcCessnaAirframe, X500Airframe,  # noqa: E402
                               vortex_lattice)
from src.aero.wind_tunnel import (aircraft_direction, deflect_cessna, load_vehicle_parts, measure,  # noqa: E402
                                  tunnel_rotation, wall_interference_delta)
from src.native.warp_util import device_label  # noqa: E402

OUT = ROOT / "results" / "validation" / "aero"
DATA = ROOT / "data" / "aero"
NU_AIR = 1.5e-5  # [m^2/s], 20 C
U_LAT = 0.06
BLUE = "#0000FF"

CFG = {
    "x500": {"dx": 0.006, "domain": (1.6, 1.44, 1.44), "origin": (0.55, 0.72, 0.72), "U": 10.0,
             "travel": 0.5, "tol": 0.02, "labels": {"NXP-HGD-CF": 1, "5010Base": 2, "5010Bell": 3}},
    "rc_cessna": {"dx": 0.012, "domain": (2.6, 2.4, 2.4), "origin": (1.0, 1.2, 1.2), "U": 15.0, "travel": 1.1,
                  "tol": 0.01,
                  "labels": {"body": 1, "left_aileron": 2, "right_aileron": 3, "left_flap": 4, "right_flap": 5,
                             "elevators": 6, "rudder": 7}},
}


# ----------------------------------------------------------------------------------------------------------
# Geometry and references
# ----------------------------------------------------------------------------------------------------------
def project(parts, names, box, axes=(0, 1), h=0.002):
    """Occupancy of the projection on ``axes`` of the triangles of ``names`` lying inside ``box``."""
    lo = np.array([b[0] for b in box])
    hi = np.array([b[1] for b in box])
    a0, a1 = axes
    n0 = int(np.ceil((hi[a0] - lo[a0]) / h))
    n1 = int(np.ceil((hi[a1] - lo[a1]) / h))
    occ = np.zeros((n0, n1), bool)
    for p in parts:
        if p.name not in names:
            continue
        T = p.vertices[p.faces]
        ins = np.all((T >= lo - 1e-9) & (T <= hi + 1e-9), axis=(1, 2))
        for t in T[ins]:
            q = t[:, [a0, a1]]
            l0 = np.floor((q.min(0) - lo[[a0, a1]]) / h).astype(int)
            u0 = np.ceil((q.max(0) - lo[[a0, a1]]) / h).astype(int)
            g0, g1 = np.meshgrid(np.arange(l0[0], u0[0] + 1), np.arange(l0[1], u0[1] + 1), indexing="ij")
            pts = np.stack([lo[a0] + (g0 + 0.5) * h, lo[a1] + (g1 + 0.5) * h], -1).reshape(-1, 2)
            v0, v1, v2 = q[2] - q[0], q[1] - q[0], pts - q[0]
            d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
            den = d00 * d11 - d01 * d01
            if abs(den) < 1e-14:
                continue
            d20, d21 = v2 @ v0, v2 @ v1
            u = (d11 * d20 - d01 * d21) / den
            w = (d00 * d21 - d01 * d20) / den
            m = (u >= -1e-9) & (w >= -1e-9) & (u + w <= 1 + 1e-9)
            gi = np.stack([g0.reshape(-1)[m], g1.reshape(-1)[m]], 1)
            gi = gi[(gi[:, 0] >= 0) & (gi[:, 0] < n0) & (gi[:, 1] >= 0) & (gi[:, 1] < n1)]
            occ[gi[:, 0], gi[:, 1]] = True
    c0 = lo[a0] + (np.arange(n0) + 0.5) * h
    c1 = lo[a1] + (np.arange(n1) + 0.5) * h
    return occ, c0, c1


def outline(occ, c0, c1, step=0.02):
    """Leading (max) and trailing (min) coordinate along axis 0 for stations along axis 1."""
    rows = []
    for s in np.arange(c1[0], c1[-1] + 1e-9, step):
        j = int(np.argmin(np.abs(c1 - s)))
        ii = np.flatnonzero(occ[:, j])
        if len(ii):
            rows.append((c1[j], c0[ii.max()], c0[ii.min()]))
    return np.array(rows)


def mean_height(parts, names, x_rng, s_axis, s0, z_rng, ds=0.01):
    """Mean z of the vertices of ``names`` near the station ``s0`` (axis ``s_axis``) in the boxes."""
    v = np.concatenate([p.vertices for p in parts if p.name in names])
    m = (np.abs(v[:, s_axis] - s0) < ds) & (v[:, 0] >= x_rng[0]) & (v[:, 0] <= x_rng[1]) & \
        (v[:, 2] >= z_rng[0]) & (v[:, 2] <= z_rng[1])
    return float(v[m, 2].mean()) if m.any() else float("nan")


def section_geometry(parts, names, y0, x_rng, z_rng):
    """Chord-line incidence and thin-airfoil zero-lift angle of the wing section at y = y0 from the mesh
    (upper / lower surface heights of the triangles cut by the plane, mean line, Glauert integral)."""
    import trimesh  # noqa: PLC0415

    pts = []
    for p in parts:
        if p.name not in names:
            continue
        m = trimesh.Trimesh(p.vertices, p.faces, process=False)
        seg = trimesh.intersections.mesh_plane(m, plane_normal=[0, 1, 0], plane_origin=[0, y0, 0])
        if len(seg):
            pts.append(seg.reshape(-1, 3))
    P = np.concatenate(pts)
    P = P[(P[:, 0] >= x_rng[0]) & (P[:, 0] <= x_rng[1]) & (P[:, 2] >= z_rng[0]) & (P[:, 2] <= z_rng[1])]
    i_le, i_te = int(np.argmax(P[:, 0])), int(np.argmin(P[:, 0]))
    xle, xte = P[i_le, 0], P[i_te, 0]
    zle = 0.5 * (P[np.abs(P[:, 0] - xle) < 0.004, 2].min() + P[np.abs(P[:, 0] - xle) < 0.004, 2].max())
    zte = P[np.abs(P[:, 0] - xte) < 0.004, 2].mean()
    c = xle - xte
    inc = math.atan2(zle - zte, c)  # chord line, leading edge up = positive
    # upper / lower surface: points above / below the chord line, interpolated separately along x
    zc_line = zte + (zle - zte) * (P[:, 0] - xte) / c
    up, lo = P[P[:, 2] >= zc_line], P[P[:, 2] < zc_line]
    xg = np.linspace(xte + 0.02 * c, xle - 0.02 * c, 60)
    ou, ol = np.argsort(up[:, 0]), np.argsort(lo[:, 0])
    zu = np.interp(xg, up[ou, 0], up[ou, 2])
    zl = np.interp(xg, lo[ol, 0], lo[ol, 2]) if len(lo) > 1 else zte + (zle - zte) * (xg - xte) / c
    zm = 0.5 * (zu + zl)
    xp = (xle - xg) / c  # 0 at the leading edge
    zp = (zm - (zte + (zle - zte) * (xg - xte) / c)) / c
    order = np.argsort(xp)
    xp, zp = np.concatenate([[0.0], xp[order], [1.0]]), np.concatenate([[0.0], zp[order], [0.0]])
    th = np.arccos(1 - 2 * np.clip(xp, 1e-6, 1 - 1e-6))
    dzdx = np.gradient(zp, xp)
    a_l0 = -1.0 / math.pi * np.trapezoid(dzdx * (np.cos(th) - 1.0), th)
    return {"y": y0, "chord": float(c), "incidence": float(inc), "alpha_L0": float(a_l0),
            "max_camber": float(zp.max()), "t_c": float(np.max(zu - zl) / c)}


def cessna_geometry(parts):
    """Planform of wing, horizontal and vertical tail from the meshes; reference area, span, mean chord;
    lifting surfaces of the vortex lattice; fuselage dimensions."""
    wing_names = {"body", "left_aileron", "right_aileron", "left_flap", "right_flap"}
    occ, xs, ys = project(parts, wing_names, [(-0.2, 0.1), (-0.6, 0.6), (0.045, 0.1)])
    w = outline(occ, xs, ys, 0.01)
    # root stations (|y| < 0.06) are the fuselage cabin: continue the wing chord inboard at constant chord
    w = w[np.abs(w[:, 0]) >= 0.06]
    yl = w[:, 0]
    half = w[yl > 0]
    root = half[0]
    tip_y = float(half[-1, 0]) + 0.001
    stations = np.concatenate([[(0.0, root[1], root[2])], half])
    yy, le, te = stations[:, 0], stations[:, 1], stations[:, 2]
    chord = le - te
    S = 2.0 * np.trapezoid(chord, yy) + 2 * chord[-1] * (tip_y - yy[-1])
    b = 2.0 * tip_y
    cbar = 2.0 * (2.0 * np.trapezoid(chord**2, yy)) / S / 2.0
    zw = np.array([mean_height(parts, wing_names, (-0.15, 0.08), 1, y, (0.045, 0.1), 0.015) for y in yy])
    zw = np.where(np.isfinite(zw), zw, np.nanmean(zw))
    sec = section_geometry(parts, wing_names, 0.15, (-0.2, 0.1), (0.045, 0.1))
    inc_eff = sec["incidence"] - sec["alpha_L0"]  # flat panels with the zero-lift line of the cambered section
    # horizontal tail (stabiliser + elevator)
    occ, xs, ys = project(parts, {"body", "elevators"}, [(-0.6, -0.38), (-0.2, 0.2), (-0.035, -0.008)])
    h = outline(occ, xs, ys, 0.01)
    h = h[h[:, 0] >= 0.0]
    zh = mean_height(parts, {"body", "elevators"}, (-0.6, -0.38), 1, 0.08, (-0.035, -0.008), 0.03)
    # vertical tail (fin + rudder): projection on the xz plane, stations along z
    occ, xs, zs = project(parts, {"body", "rudder"}, [(-0.62, -0.38), (-0.012, 0.012), (-0.01, 0.15)], axes=(0, 2))
    v = outline(occ, xs, zs, 0.01)
    v = v[v[:, 0] >= 0.0]
    surfaces = []
    full_y = np.concatenate([-yy[::-1][:-1], yy])
    full_le = np.concatenate([le[::-1][:-1], le])
    full_c = np.concatenate([chord[::-1][:-1], chord])
    full_z = np.concatenate([zw[::-1][:-1], zw])
    surfaces.append(LiftingSurface("wing", np.stack([full_le, full_y, full_z], 1), full_c, "wing",
                                   np.full(len(full_y), inc_eff)))
    hy = np.concatenate([-h[::-1, 0][:-1], h[:, 0]]) if h[0, 0] < 0.005 else np.concatenate([-h[::-1, 0], h[:, 0]])
    hl = np.concatenate([h[::-1, 1][:-1], h[:, 1]]) if h[0, 0] < 0.005 else np.concatenate([h[::-1, 1], h[:, 1]])
    ht = np.concatenate([h[::-1, 2][:-1], h[:, 2]]) if h[0, 0] < 0.005 else np.concatenate([h[::-1, 2], h[:, 2]])
    surfaces.append(LiftingSurface("htail", np.stack([hl, hy, np.full(len(hy), zh)], 1), hl - ht, "htail"))
    surfaces.append(LiftingSurface("vtail", np.stack([v[:, 1], np.zeros(len(v)), v[:, 0]], 1), v[:, 1] - v[:, 2],
                                   "vtail"))
    Sh = np.trapezoid(hl - ht, hy)
    Sv = np.trapezoid(v[:, 1] - v[:, 2], v[:, 0])
    body = [p for p in parts if p.name == "body"][0].vertices
    fus = body[np.abs(body[:, 1]) < 0.06]
    L_f = float(fus[:, 0].max() - fus[:, 0].min())
    return {"S": float(S), "b": float(b), "c": float(cbar), "AR": float(b * b / S), "wing_section": sec,
            "incidence_eff": float(inc_eff), "S_htail": float(Sh), "S_vtail": float(Sv),
            "L_fuselage": L_f, "planform": {"y": yy.tolist(), "le": le.tolist(), "te": te.tolist(), "z": zw.tolist()},
            "htail": h.tolist(), "vtail": v.tolist(), "z_htail": zh}, surfaces


def cessna_controls_vlm(parts):
    """Control-surface panel masks for the vortex lattice: panels behind the hinge line inside the span range
    of each control mesh; deflection rotation axis = hinge axis (TE down / left positive = -delta about it)."""
    out = {}
    P = {p.name: p for p in parts}

    def mk(names, group, span_axis):
        defs = []
        for n in names:
            p = P[n]
            s = 1 if span_axis == "y" else 2
            lo, hi = p.vertices[:, s].min(), p.vertices[:, s].max()
            p0, k = p.hinge

            def fn(Pc, G, lo=lo, hi=hi, p0=p0, k=k, s=s):
                along = p0 + np.outer((Pc[:, s] - p0[s]) / k[s], k)  # hinge point at the station
                return (G == group) & (Pc[:, s] >= lo) & (Pc[:, s] <= hi) & (Pc[:, 0] < along[:, 0])
            defs.append((n, fn, k))
        return defs

    out["elevator"] = [(fn, k, 1.0) for (_, fn, k) in mk(["elevators"], "htail", "y")]
    out["aileron"] = [(fn, k, 1.0 if n == "left_aileron" else -1.0)
                      for (n, fn, k) in mk(["left_aileron", "right_aileron"], "wing", "y")]
    out["rudder"] = [(fn, k, 1.0) for (_, fn, k) in mk(["rudder"], "vtail", "z")]
    out["flap"] = [(fn, k, 1.0) for (_, fn, k) in mk(["left_flap", "right_flap"], "wing", "y")]
    return out


def vlm_coefficients(surfaces, S, b, c, alpha, beta=0.0, omega_hat=(0.0, 0.0, 0.0), controls=None, groups=False):
    """VLM body-axis coefficients (FLU) at V = 1 (rates as p b / 2V, q c / 2V, r b / 2V)."""
    v = aircraft_direction(math.radians(alpha), math.radians(beta))
    om = np.array([omega_hat[0] * 2 / b, omega_hat[1] * 2 / c, omega_hat[2] * 2 / b])
    r = vortex_lattice(surfaces, v, om, n_chord=4, span_step=0.02, controls=controls)
    sc = 0.5 * S * np.array([1, 1, 1, b, c, b])
    if groups:
        return {g: np.concatenate(fm) / sc for g, fm in r["groups"].items()}
    return np.concatenate([r["F"], r["M"]]) / sc


def cessna_attached_model(parts, geo, surfaces, alphas):
    """Vortex-lattice tables over alpha: C0, dC/dbeta, dC/ddelta (elevator, aileron, rudder, flap) per rad and
    rate derivatives per group; fuselage Munk moments; viscous drag build-up."""
    S, b, c = geo["S"], geo["b"], geo["c"]
    ctrl = cessna_controls_vlm(parts)
    C0, Cb, Cd, D = [], [], [], []
    groups = ["wing", "htail", "vtail"]
    hd = math.radians(2.0)
    for a in alphas:
        C0.append(vlm_coefficients(surfaces, S, b, c, a))
        Cb.append((vlm_coefficients(surfaces, S, b, c, a, 2.0) - vlm_coefficients(surfaces, S, b, c, a, -2.0)) / (2 * hd))
        row = []
        for name in ("elevator", "aileron", "rudder", "flap"):
            def cl(sign):
                return [(fn, k, -sign * hd * sgn) for (fn, k, sgn) in ctrl[name]]
            row.append((vlm_coefficients(surfaces, S, b, c, a, controls=cl(1.0))
                        - vlm_coefficients(surfaces, S, b, c, a, controls=cl(-1.0))) / (2 * hd))
        Cd.append(row)
        Dg = np.zeros((len(groups), 6, 3))
        for k in range(3):
            e = np.zeros(3)
            e[k] = 0.01
            gp = vlm_coefficients(surfaces, S, b, c, a, omega_hat=e, groups=True)
            gm = vlm_coefficients(surfaces, S, b, c, a, omega_hat=-e, groups=True)
            for ig, g in enumerate(groups):
                Dg[ig, :, k] = (gp[g] - gm[g]) / 0.02
        D.append(Dg)
    C0, Cb, Cd, D = np.array(C0), np.array(Cb), np.array(Cd), np.array(D)
    ar = np.radians(alphas)
    CL = C0[:, 2] * np.cos(ar) + C0[:, 0] * np.sin(ar)
    i0 = int(np.argmin(np.abs(alphas)))
    CLa = float(np.polyfit(ar[np.abs(alphas) <= 6], CL[np.abs(alphas) <= 6], 1)[0])
    return {"alpha": np.asarray(alphas, float), "C0": C0, "Cbeta": Cb, "Cdelta": Cd, "D": D, "groups": groups,
            "CLa": CLa, "CL_at0": float(CL[i0]), "Cma": float(np.polyfit(ar[np.abs(alphas) <= 6],
                                                                         C0[np.abs(alphas) <= 6, 4], 1)[0])}


# stall criterion (RC Cessna): section maximum / minimum lift of a thin (8 %) cambered (5 %) section at the flight
# Re ~ 1.6e5 (low-Re wind-tunnel data of such sections, e.g. Selig et al., Summary of Low-Speed Airfoil Data,
# 1995-1997: c_l,max 1.2 to 1.4; the negative stall of a cambered section is earlier, c_l,min about -0.6), wing
# C_L,max = 0.9 c_l,max for an unswept wing of high aspect ratio (Raymer 2012, ch. 12), lift curve rounding off
# from 85 % of it, separated flow (LBM) reached 10 deg past the peaks
CL_MAX_SECTION = 1.3
CL_MIN_SECTION = -0.6
WING_CLMAX_FACTOR = 0.9
STALL_ONSET_FRACTION = 0.85
POST_STALL_BAND_DEG = (10.0, 10.0)  # (negative, positive)
# vertical tail: effective aspect ratio 1.55 x geometric (end plate effect of fuselage and horizontal tail),
# C_L,max of a low-aspect-ratio thin symmetric surface about 1.0; the linear sideslip derivatives fade out
# over +-8 deg around the resulting fin stall angle
FIN_AR_FACTOR = 1.55
FIN_CLMAX = 1.0
SIDESLIP_HALF_BAND_DEG = 8.0
RC_CESSNA_MASS = 1.5  # [kg], base_link mass of the PX4 SDF


def stall_criterion(geo, surfaces, att):
    """Stall angles of the real-time model: the vortex-lattice wing lift (wing group, beta = 0) reaches the
    wing C_L,max / C_L,min; the attached lift is rounded off between the onset (STALL_ONSET_FRACTION of the
    lift from zero lift) and the peak, and the peak is the angle where the rounded curve has zero slope
    (src.aero.airframe.RcCessnaAirframe.effective_alpha: peak = onset + 2 (linear stall angle - onset));
    sideslip band around the fin stall (Helmbold lift slope of the effective fin aspect ratio)."""
    S, b, c = geo["S"], geo["b"], geo["c"]
    al = att["alpha"]
    ar = np.radians(al)
    CLw = []
    for a in al:
        g = vlm_coefficients(surfaces, S, b, c, a, groups=True)["wing"]
        CLw.append(g[2] * math.cos(math.radians(a)) + g[0] * math.sin(math.radians(a)))
    CLw = np.array(CLw)
    CLt = att["C0"][:, 2] * np.cos(ar) + att["C0"][:, 0] * np.sin(ar)
    clmax_w, clmin_w = WING_CLMAX_FACTOR * CL_MAX_SECTION, WING_CLMAX_FACTOR * CL_MIN_SECTION
    a0w = float(np.interp(0.0, CLw, al))
    lin_p = float(np.interp(clmax_w, CLw, al))
    lin_n = float(np.interp(clmin_w, CLw, al))
    on_p = a0w + STALL_ONSET_FRACTION * (lin_p - a0w)
    on_n = a0w + STALL_ONSET_FRACTION * (lin_n - a0w)
    pk_p = on_p + 2.0 * (lin_p - on_p)
    pk_n = on_n + 2.0 * (lin_n - on_n)
    v = np.array(geo["vtail"])
    h = float(v[:, 0].max() - v[:, 0].min() + 0.01)
    ar_eff = FIN_AR_FACTOR * h * h / geo["S_vtail"]
    a_fin = 2 * math.pi * ar_eff / (2 + math.sqrt(ar_eff**2 + 4))
    beta_s = math.degrees(FIN_CLMAX / a_fin)
    return {"stall_alpha_deg": np.array([pk_n, on_n, on_p, pk_p]), "stall_band_deg": np.array(POST_STALL_BAND_DEG),
            "sideslip_band_deg": np.array([beta_s - SIDESLIP_HALF_BAND_DEG, beta_s + SIDESLIP_HALF_BAND_DEG]),
            "section_cl_max": CL_MAX_SECTION, "section_cl_min": CL_MIN_SECTION,
            "wing_CL_max": clmax_w, "wing_CL_min": clmin_w, "wing_zero_lift_alpha_deg": a0w,
            "linear_stall_alpha_deg": [lin_n, lin_p],
            "total_CL_at_peaks": [float(np.interp(lin_n, al, CLt)), float(np.interp(lin_p, al, CLt))],
            "fin_effective_AR": ar_eff, "fin_lift_slope_per_rad": a_fin, "fin_stall_beta_deg": beta_s}


def _lift_drag(C, a):
    ar = np.radians(a)
    return C[..., 2] * np.cos(ar) + C[..., 0] * np.sin(ar), -C[..., 0] * np.cos(ar) + C[..., 2] * np.sin(ar)


def cessna_checks(model):
    """Trim at zero elevator (beta = 0, no rates), static stability, glide ratio, largest change of each
    coefficient between angles 0.5 deg apart over the whole circle at beta = 0, 15, 35 deg."""
    aa = np.arange(-10.0, 15.0, 0.05)
    C = np.array([model.coefficients(aircraft_direction(math.radians(a), 0.0))[0] for a in aa])
    cm = C[:, 4]
    k = np.flatnonzero((cm[:-1] < 0.0) & (cm[1:] >= 0.0))  # FLU C_m > 0 is nose down: stable zero crossing
    out = {}
    if len(k):
        k = int(k[0])
        a_t = float(aa[k] - cm[k] * (aa[k + 1] - aa[k]) / (cm[k + 1] - cm[k]))
        ct = model.coefficients(aircraft_direction(math.radians(a_t), 0.0))[0]
        L, D = _lift_drag(ct, a_t)
        gam = math.atan2(D, L)
        out = {"mass_kg": RC_CESSNA_MASS, "trim_alpha_deg": a_t, "trim_CL": float(L), "trim_CD": float(D),
               "glide_ratio": float(L / D), "glide_angle_deg": math.degrees(gam),
               "trim_speed_m_s": math.sqrt(2 * RC_CESSNA_MASS * 9.81 * math.cos(gam) / (model.rho * model.S * L)),
               "dCm_dalpha_nose_up_per_rad": float(-(cm[k + 1] - cm[k]) / math.radians(aa[k + 1] - aa[k]))}
    LD = np.array([_lift_drag(c, a) for c, a in zip(C, aa)])
    out["max_L_over_D"] = float(np.max(LD[:, 0] / LD[:, 1]))
    a2 = np.arange(-180.0, 180.01, 0.5)
    jumps = {}
    for bt in (0.0, 15.0, 35.0):
        Cb = np.array([model.coefficients(aircraft_direction(math.radians(a), math.radians(bt)))[0] for a in a2])
        jumps[str(int(bt))] = np.abs(np.diff(Cb, axis=0)).max(axis=0).tolist()
    out["max_step_per_0p5deg"] = jumps
    return out


def drag_buildup(geo, U):
    """Zero-lift drag at the flight Re (Raymer 2012 sec. 12.5): mixed laminar / turbulent flat-plate friction
    (half of the wetted area laminar, Blasius 1.328 / sqrt(Re), half turbulent 0.455 / log10(Re)^2.58), form
    factors ``1 + 2 t/c + 60 (t/c)^4`` (surfaces) and ``1 + 60 / f^3 + f / 400`` (fuselage, fineness f), wheels
    ``C_D = 0.25`` on their frontal area (Hoerner 1965, fig. 13-11), 25 % for struts, gaps and protuberances."""
    def cf(L):
        re = U * L / NU_AIR
        return 0.5 * 1.328 / math.sqrt(re) + 0.5 * 0.455 / math.log10(re) ** 2.58, re

    S = geo["S"]
    tc = geo["wing_section"]["t_c"]
    out = {}
    cfw, rew = cf(geo["c"])
    out["wing"] = cfw * (1 + 2 * tc + 60 * tc**4) * 2.04 * (S - 0.08 * geo["c"]) / S
    ch = np.mean(np.array(geo["htail"])[:, 1] - np.array(geo["htail"])[:, 2])
    cfh, _ = cf(ch)
    out["htail"] = cfh * (1 + 2 * 0.08) * 2.04 * geo["S_htail"] / S
    cv = np.mean(np.array(geo["vtail"])[:, 1] - np.array(geo["vtail"])[:, 2])
    cfv, _ = cf(cv)
    out["vtail"] = cfv * (1 + 2 * 0.08) * 2.04 * geo["S_vtail"] / S
    L, d = geo["L_fuselage"], 0.09
    f = L / d
    cff, _ = cf(L)
    out["fuselage"] = cff * (1 + 60 / f**3 + f / 400) * (math.pi * d * L * 0.8) / S
    out["wheels"] = 0.25 * (2 * 0.06 * 0.01 + 0.05 * 0.01) / S
    tot = 1.25 * sum(out.values())
    return tot, {k: float(v) for k, v in out.items()} | {"Re_wing": rew}


# ----------------------------------------------------------------------------------------------------------
# LBM runs
# ----------------------------------------------------------------------------------------------------------
class Runner:
    """Runs one flow condition of a vehicle, with a JSON cache."""

    def __init__(self, vehicle, refs, force=False, cached_only=False):
        self.vehicle = vehicle
        self.cached_only = cached_only
        self.cfg = CFG[vehicle]
        self.refs = refs  # S, L (roll/yaw), Lp (pitch)
        self.cache_file = OUT / f"runs_{vehicle}.json"
        self.cache = {} if force or not self.cache_file.exists() else json.loads(self.cache_file.read_text())
        self.tunnel = None
        self.base_parts = load_vehicle_parts(vehicle)
        cfg = self.cfg
        self.shape = tuple(int(round(d / cfg["dx"])) for d in cfg["domain"])
        self.travel = cfg["travel"] / cfg["dx"] / U_LAT  # steps per body length
        lref = refs["c"] if vehicle == "rc_cessna" else refs["L"]
        self.re = cfg["U"] * lref / NU_AIR
        self.nu_lat = U_LAT * (lref / cfg["dx"]) / self.re

    def key(self, d, defl):
        return json.dumps([round(float(x), 6) for x in d] + [round(float(x), 4) for x in defl])

    def run(self, d_body, defl=(0.0, 0.0, 0.0, 0.0), tag=""):
        k = self.key(d_body, defl)
        if k in self.cache:
            return self.cache[k]
        if self.cached_only:
            raise RuntimeError(f"{self.vehicle} {tag}: LBM run not in {self.cache_file} "
                               "(--plot-only never runs the LBM)")
        parts = self.base_parts
        if self.vehicle == "rc_cessna" and any(defl):
            parts = deflect_cessna(parts, elevator=defl[0], aileron=defl[1], rudder=defl[2], flap=defl[3])
        labels = [self.cfg["labels"].get(p.name, 8) for p in parts]
        R = tunnel_rotation(d_body)
        cfg = self.cfg
        t0 = time.time()
        r, self.tunnel = measure(parts, R, cfg["origin"], cfg["dx"], self.shape, nu_lat=self.nu_lat,
                                 area=self.refs["S"], length=1.0, u_lat=U_LAT, labels=labels,
                                 t_min=int(3.0 * self.travel), t_max=int(6.0 * self.travel),
                                 window=int(0.8 * self.travel), tol=cfg["tol"], ramp_steps=int(0.8 * self.travel),
                                 tunnel=self.tunnel)
        wall = time.time() - t0
        # body-axis coefficients, moments / (q S L): roll, yaw with L, pitch with Lp
        Lr, Lp = self.refs["L"], self.refs["Lp"]
        cf = np.asarray(r["CF_b"], float)
        cm = np.asarray(r["CM_b"], float) / np.array([Lr, Lp, Lr])
        # Maskell blockage correction (3-D bluff body): q_c / q = 1 + 5/2 C_D S / C
        C_sec = cfg["domain"][1] * cfg["domain"][2]
        cd_t = float(r["CF_t"][0])
        qf = 1.0 + 2.5 * max(cd_t, 0.0) * self.refs["S"] / C_sec
        out = {"d_body": list(map(float, d_body)), "defl": list(map(float, defl)), "tag": tag,
               "C_raw": np.concatenate([cf, cm]).tolist(), "C": (np.concatenate([cf, cm]) / qf).tolist(),
               "CF_t": list(map(float, r["CF_t"])), "q_factor": qf, "steps": int(r["steps"]),
               "converged": bool(r["converged"]), "change": (np.asarray(r["change_b"]) /
                                                             np.array([1, 1, 1, Lr, Lp, Lr])).tolist(),
               "wall_s": wall, "lbm_s": float(r["wall_s"]), "vox_s": float(r["vox_s"]), "mlups": float(r["mlups"]),
               "solid_cells": r["solid_cells"], "thin_cells": r["thin_cells"]}
        self.cache[k] = out
        self.cache_file.write_text(json.dumps(self.cache, indent=0))
        print(f"  {self.vehicle} {tag}: C = {np.round(out['C'], 4)} q_f = {qf:.3f} steps = {out['steps']} "
              f"conv = {out['converged']} {wall:.0f} s", flush=True)
        return out


def x500_refs(parts):
    occ, _, _ = project(parts, {"NXP-HGD-CF", "5010Base", "5010Bell"}, [(-0.3, 0.3), (-0.3, 0.3), (-0.3, 0.1)])
    S = float(occ.sum() * 0.002**2)
    L = 2 * 0.174 * math.sqrt(2.0)
    return {"S": S, "L": L, "Lp": L}


def x500_direction(psi, theta):
    p, t = math.radians(psi), math.radians(theta)
    return np.array([math.cos(t) * math.cos(p), math.cos(t) * math.sin(p), math.sin(t)])


def build_x500(args, summary):
    parts = load_vehicle_parts("x500")
    refs = x500_refs(parts)
    run = Runner("x500", refs, args.force)
    # 30 deg grid plus the arm directions (45, 135 deg), where the drag changes fastest
    psis = np.array([0, 30, 45, 60, 90, 120, 135, 150, 180])
    thetas = np.array([-90, -60, -30, 0, 30, 60, 90])
    t0 = time.time()
    res = {}
    for th in thetas:
        for ps in (psis if abs(th) < 90 else [0]):
            res[(th, ps)] = run.run(x500_direction(ps, th), tag=f"psi={ps} theta={th}")
    held = [(45, 15), (105, -45), (165, 40), (75, -15), (-60, 0), (135, 75)]
    hres = {h: run.run(x500_direction(*h), tag=f"held-out psi={h[0]} theta={h[1]}") for h in held}
    # table over psi in [-180, 180] by mirror symmetry
    psi_full = np.concatenate([-psis[::-1], psis[1:]])
    C = np.zeros((len(thetas), len(psi_full), 6))
    asym = []
    for i, th in enumerate(thetas):
        for j, ps in enumerate(psi_full):
            c = np.asarray(res[(th, 0)]["C"] if abs(th) == 90 else res[(th, abs(ps))]["C"])
            if abs(th) == 90 or abs(ps) in (0, 180):
                # mirror-invariant directions: symmetrise (the antisymmetric part is noise / mesh asymmetry)
                asym.append(float(np.abs(0.5 * (c - c * MIRROR_Y)).max()))
                c = 0.5 * (c + c * MIRROR_Y)
            C[i, j] = c if ps >= 0 else c * MIRROR_Y
    DATA.mkdir(parents=True, exist_ok=True)
    # grid correction: the 6 mm grid resolves the arm and landing-gear tubes by 2 to 3 cells (validation:
    # finite cylinder C_D +93 % at 4 cells); the 3 mm runs of x500_grid_check scale the table with
    # f(theta) = f_h cos^2 theta + f_v sin^2 theta (horizontal and vertical wind drag ratios 3 mm / 6 mm)
    gc = x500_grid_check(summary)
    f_h = gc["horizontal_0.003"]["CD_maskell"] / gc["horizontal_0.006"]["CD_maskell"]
    f_v = gc["descent_0.003"]["CD_maskell"] / gc["descent_0.006"]["CD_maskell"]
    fth = f_h * np.cos(np.radians(thetas)) ** 2 + f_v * np.sin(np.radians(thetas)) ** 2
    np.savez(DATA / "x500_airframe.npz", theta_deg=thetas.astype(float), psi_deg=psi_full.astype(float),
             C=C * fth[:, None, None], C_raw=C, grid_factor=fth, S_ref=refs["S"], L_ref=refs["L"])
    model = X500Airframe(DATA / "x500_airframe.npz", raw=True)
    errs = []
    for (ps, th), r in hres.items():
        c = model.coefficients(ps, th)
        ref = np.asarray(r["C"])
        F, Fm = np.linalg.norm(ref[:3]), np.linalg.norm(c[:3] - ref[:3])
        errs.append({"psi": ps, "theta": th, "C_lbm": ref.tolist(), "C_model": c.tolist(),
                     "force_rel_error": Fm / F, "moment_abs_error": float(np.abs(c[3:] - ref[3:]).max())})
    gpu = sum(v["wall_s"] for v in run.cache.values())
    cell_updates = sum(v["steps"] for v in run.cache.values()) * float(np.prod(run.shape))
    info = {"vehicle": "x500", "cell_updates": cell_updates, "refs": refs, "U_ref": CFG["x500"]["U"], "Re_ref": run.re, "nu_lat": run.nu_lat,
            "dx": CFG["x500"]["dx"], "domain": CFG["x500"]["domain"], "shape": run.shape, "u_lat": U_LAT,
            "psi_deg": psi_full.tolist(), "theta_deg": thetas.tolist(), "n_runs": len(run.cache),
            "gpu_time_s": gpu, "held_out": errs, "device": device_label(),
            "mirror_check": errs[[i for i, h in enumerate(held) if h == (-60, 0)][0]],
            "antisymmetric_part_max_on_symmetric_directions": max(asym),
            "convergence": {"not_converged": sum(not v["converged"] for v in run.cache.values()),
                            "max_change_force": max(float(np.abs(v["change"][:3]).max()) for v in run.cache.values())},
            "blockage_q_factor_max": max(v["q_factor"] for v in run.cache.values()), "build_s": time.time() - t0,
            "grid_correction": {"f_horizontal": f_h, "f_vertical": f_v, "check": gc}}
    (DATA / "x500_airframe.json").write_text(json.dumps(info, indent=1))
    summary["x500"] = info
    plot_x500(model, X500Airframe(DATA / "x500_airframe.npz"), res, hres, thetas)
    return info


def x500_grid_check(summary, force=False):
    """Grid dependence of the x500 table: horizontal wind (psi = 0) and descent (theta = -90) at dx = 6, 4.5
    and 3 mm in a smaller test section (1.2 x 1.0 x 1.0 m, Maskell-corrected); the 6 mm run of this section is
    also compared with the table run (blockage effect of the section size)."""
    cf = OUT / "x500_grid_check.json"
    if cf.exists() and not force:
        res = json.loads(cf.read_text())
    else:
        res = {}
    parts = load_vehicle_parts("x500")
    refs = x500_refs(parts)
    labels = [CFG["x500"]["labels"].get(p.name, 8) for p in parts]
    dom, org = (1.2, 1.0, 1.0), (0.45, 0.5, 0.5)
    for name, (ps, th) in (("horizontal", (0, 0)), ("descent", (0, -90))):
        for dx in (0.006, 0.0045, 0.003):
            k = f"{name}_{dx}"
            if k in res:
                continue
            shape = tuple(int(round(d / dx)) for d in dom)
            re = CFG["x500"]["U"] * refs["L"] / NU_AIR
            nu = U_LAT * (refs["L"] / dx) / re
            travel = 0.5 / dx / U_LAT
            R = tunnel_rotation(x500_direction(ps, th))
            t0 = time.time()
            r, _ = measure(parts, R, org, dx, shape, nu_lat=nu, area=refs["S"], length=1.0, labels=labels,
                           t_min=int(3 * travel), t_max=int(6 * travel), window=int(0.8 * travel), tol=0.02,
                           ramp_steps=int(0.8 * travel))
            cd = float(r["CF_t"][0])
            qf = 1.0 + 2.5 * cd * refs["S"] / (dom[1] * dom[2])
            res[k] = {"dx": dx, "psi": ps, "theta": th, "CD_raw": cd, "CD_maskell": cd / qf, "cells": int(np.prod(shape)),
                      "steps": int(r["steps"]), "converged": bool(r["converged"]), "wall_s": time.time() - t0}
            cf.write_text(json.dumps(res, indent=1))
            print(f"  x500 grid check {k}: C_D = {cd / qf:.4f} ({res[k]['wall_s']:.0f} s)", flush=True)
    summary["x500_grid_check"] = res
    return res


def build_cessna(args, summary):
    parts = load_vehicle_parts("rc_cessna")
    geo, surfaces = cessna_geometry(parts)
    refs = {"S": geo["S"], "L": geo["b"], "Lp": geo["c"], "c": geo["c"]}
    run = Runner("rc_cessna", refs, args.force, cached_only=args.plot_only)
    t0 = time.time()
    rows_spec = {
        0: [-180, -150, -120, -90, -60, -40, -25, -15, -10, -5, 0, 5, 10, 15, 20, 25, 30, 40, 60, 90, 120, 150],
        15: [-180, -120, -60, -25, -10, 0, 10, 20, 30, 60, 120],
        35: [-180, -120, -60, 0, 30, 60, 120],
        60: [-180, -90, 0, 90],
        90: [0],
    }
    rows = {}
    for bt, alist in rows_spec.items():
        rows[bt] = [(a, run.run(aircraft_direction(math.radians(a), math.radians(bt)), tag=f"alpha={a} beta={bt}"))
                    for a in alist]
    # control increments at beta = 0 (elevator, aileron, rudder 20 deg, flap 30 deg)
    ctrl_alpha = [0, 25, 45]
    ctrl_ref = np.array([20.0, 20.0, 20.0, 30.0])
    dC = np.zeros((4, len(ctrl_alpha), 6))
    for k in range(4):
        for ia, a in enumerate(ctrl_alpha):
            defl = [0.0, 0.0, 0.0, 0.0]
            defl[k] = math.radians(ctrl_ref[k])
            r = run.run(aircraft_direction(math.radians(a), 0.0), defl, tag=f"alpha={a} control {k} {ctrl_ref[k]}")
            base = [x for (aa, x) in rows[0] if aa == a]
            base = base[0] if base else run.run(aircraft_direction(math.radians(a), 0.0), tag=f"alpha={a} beta=0")
            dC[k, ia] = np.asarray(r["C"]) - np.asarray(base["C"])
    held = [(70, 0), (-50, 0), (45, 25), (135, 15), (-90, 45), (20, 25), (-10, -15)]
    hres = {h: run.run(aircraft_direction(math.radians(h[0]), math.radians(h[1])), tag=f"held-out alpha={h[0]} "
                       f"beta={h[1]}") for h in held}
    # zero-lift angle from the LBM (geometric: chord-line incidence and camber of the mesh; the under-resolved
    # boundary layers lower the lift slope much more than the zero-lift angle), wing incidence of the vortex
    # lattice set to reproduce it
    a0 = np.array([a for a, _ in rows[0]], float)
    C0r = np.array([x["C"] for _, x in rows[0]])
    CL0r = C0r[:, 2] * np.cos(np.radians(a0)) + C0r[:, 0] * np.sin(np.radians(a0))
    sel = (a0 >= -15) & (a0 <= 10)
    k1 = np.polyfit(a0[sel], CL0r[sel], 1)
    a0L = float(-k1[1] / k1[0])

    def wing_cl(inc):
        sf = [LiftingSurface(x.name, x.le, x.chord, x.group, None if x.group != "wing" else
                             np.full(len(x.le), inc)) for x in surfaces]
        cc = vlm_coefficients(sf, geo["S"], geo["b"], geo["c"], a0L)
        ar = math.radians(a0L)
        return cc[2] * math.cos(ar) + cc[0] * math.sin(ar), sf

    i0 = geo["wing_section"]["incidence"]
    c0, _ = wing_cl(i0)
    c1, _ = wing_cl(i0 + 0.05)
    inc = i0 - c0 * 0.05 / (c1 - c0)
    _, surfaces = wing_cl(inc)
    geo["incidence_eff"] = float(inc)
    geo["alpha_zero_lift_lbm_deg"] = a0L
    # attached-flow model (VLM) and drag build-up
    att_alpha = np.arange(-30.0, 30.01, 2.5)
    att = cessna_attached_model(parts, geo, surfaces, att_alpha)
    stall = stall_criterion(geo, surfaces, att)
    CD0, cd_parts = drag_buildup(geo, CFG["rc_cessna"]["U"])
    # fuselage Munk moments (FLU): k V_f with V_f from the fuselage length and an equivalent diameter 0.09 m
    Vf = math.pi / 4 * 0.09**2 * geo["L_fuselage"] * 0.65
    munk = np.array([-2 * 0.85 * Vf / (geo["S"] * geo["c"]), 2 * 0.85 * Vf / (geo["S"] * geo["b"])])
    # LBM slope factor over alpha from the beta = 0 row (central differences), relative to the LBM slope of
    # the attached range (the slope ratio, not the absolute LBM slope, scales the damping past the stall)
    slope = np.gradient(CL0r, np.radians(a0))
    kfac = np.clip(slope / (k1[0] * 180 / math.pi), -0.5, 1.0)
    # pack rows (periodic rows get the +180 copy of -180)
    beta_rows = np.array(sorted(rows), float)
    nmax = max(len(v) for v in rows.values()) + 1
    RA = np.zeros((len(beta_rows), nmax))
    RC = np.zeros((len(beta_rows), nmax, 6))
    cnt = np.zeros(len(beta_rows), int)
    per = np.zeros(len(beta_rows), bool)
    for i, bt in enumerate(sorted(rows)):
        al = [a for a, _ in rows[bt]]
        cc = [x["C"] for _, x in rows[bt]]
        if bt == 0:  # symmetric flight: drop the (noise) antisymmetric part
            cc = [list(0.5 * (np.asarray(c) + np.asarray(c) * MIRROR_Y)) for c in cc]
        if al[0] == -180:
            al = al + [180]
            cc = cc + [cc[0]]
            per[i] = True
        cnt[i] = len(al)
        RA[i, : len(al)] = al
        RC[i, : len(al)] = cc
    DATA.mkdir(parents=True, exist_ok=True)
    # zero-lift drag excess of the LBM (friction at the low effective Re of the under-resolved boundary
    # layers, thickened thin parts) against the drag build-up
    CD0r = -C0r[:, 0] * np.cos(np.radians(a0)) + C0r[:, 2] * np.sin(np.radians(a0))
    m10 = np.abs(a0) <= 15
    cd_lbm_0L = float(np.interp(a0L, a0[m10], CD0r[m10]))
    excess = cd_lbm_0L - CD0
    np.savez(DATA / "rc_cessna_airframe.npz", lbm_cd0_excess=excess, S_ref=geo["S"], b_ref=geo["b"], c_ref=geo["c"],
             beta_rows_deg=beta_rows, row_alpha_deg=RA, row_C=RC, row_count=cnt, row_periodic=per,
             lbm_ctrl_alpha_deg=np.array(ctrl_alpha, float), lbm_ctrl_ref_deg=ctrl_ref, lbm_ctrl_dC=dC,
             att_alpha_deg=att_alpha, att_C0=att["C0"], att_Cbeta=att["Cbeta"], att_Cdelta=att["Cdelta"],
             rate_D=att["D"], rate_scaled=np.array([g in ("wing", "htail") for g in att["groups"]]),
             CD0=CD0, K_profile=0.01, munk=munk, stall_alpha_deg=stall["stall_alpha_deg"],
             stall_band_deg=stall["stall_band_deg"], sideslip_band_deg=stall["sideslip_band_deg"],
             slope_alpha_deg=a0, slope_factor=kfac)
    model = RcCessnaAirframe(DATA / "rc_cessna_airframe.npz")
    errs = []
    for (a, bt), r in hres.items():
        c = model.static_lbm(a, bt, raw=True)
        ref = np.asarray(r["C"])
        errs.append({"alpha": a, "beta": bt, "C_lbm": ref.tolist(), "C_table": c.tolist(),
                     "force_rel_error": float(np.linalg.norm(c[:3] - ref[:3]) / np.linalg.norm(ref[:3])),
                     "moment_abs_error": float(np.abs(c[3:] - ref[3:]).max())})
    # attached range: LBM vs the blended model at beta = 0
    cmp = []
    for a, x in rows[0]:
        if -25 <= a <= 30:
            v = aircraft_direction(math.radians(a), 0.0)
            cm, _, _ = model.coefficients(v)
            cmp.append({"alpha": a, "C_lbm": x["C"], "C_model": cm.tolist(), "w": model.weight(a, 0.0)})
    i0 = int(np.argmin(np.abs(att_alpha)))
    ctrl_cmp = {name: {"vlm_per_rad_alpha0": att["Cdelta"][i0, k].tolist(),
                       "lbm_per_rad_alpha0": (dC[k, 0] / math.radians(ctrl_ref[k])).tolist()}
                for k, name in enumerate(("elevator", "aileron", "rudder", "flap"))}
    gpu = sum(v["wall_s"] for v in run.cache.values())
    cell_updates = sum(v["steps"] for v in run.cache.values()) * float(np.prod(run.shape))
    sec = geo["wing_section"]
    info = {"vehicle": "rc_cessna", "cell_updates": cell_updates, "geometry": geo, "refs": refs, "U_ref": CFG["rc_cessna"]["U"],
            "Re_ref_chord": run.re, "nu_lat": run.nu_lat, "dx": CFG["rc_cessna"]["dx"],
            "domain": CFG["rc_cessna"]["domain"], "shape": run.shape, "u_lat": U_LAT, "rows": rows_spec,
            "controls_lbm": {"alpha": ctrl_alpha, "ref_deg": ctrl_ref.tolist()}, "n_runs": len(run.cache),
            "gpu_time_s": gpu, "held_out": errs, "attached_vs_lbm": cmp, "control_power_alpha0": ctrl_cmp,
            "lbm_attached_lift_slope_per_rad": float(k1[0] * 180 / math.pi),
            "vlm": {"CLa": att["CLa"], "CL_alpha0": att["CL_at0"], "Cma_FLU": att["Cma"],
                    "rate_derivatives_alpha0": {g: att["D"][i0, i].tolist() for i, g in enumerate(att["groups"])}},
            "CD0": CD0, "CD0_parts": cd_parts, "lbm_CD_at_zero_lift": cd_lbm_0L, "lbm_cd0_excess": excess,
            "munk": munk.tolist(),
            "stall": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in stall.items()},
            "checks": cessna_checks(model), "wing_section": sec,
            "lift_interference_delta": wall_interference_delta(0.8 * geo["b"], CFG["rc_cessna"]["domain"][1],
                                                               CFG["rc_cessna"]["domain"][2]),
            "convergence": {"not_converged": sum(not v["converged"] for v in run.cache.values())},
            "blockage_q_factor_max": max(v["q_factor"] for v in run.cache.values()), "device": device_label(),
            "build_s": time.time() - t0}
    (DATA / "rc_cessna_airframe.json").write_text(json.dumps(info, indent=1))
    summary["rc_cessna"] = info
    plot_cessna(model, rows, hres, att, geo)
    return info


# ----------------------------------------------------------------------------------------------------------
# Real-time cost
# ----------------------------------------------------------------------------------------------------------
def timing(summary):
    rng = np.random.default_rng(0)
    out = {}
    x = X500Airframe()
    c = RcCessnaAirframe()
    vs = rng.normal(size=(2000, 3)) * 8.0
    vs[:, 0] += 12.0
    for name, fn in (("x500", lambda v: x.wrench(v)),
                     ("rc_cessna_static", lambda v: c.wrench(v)),
                     ("rc_cessna_full", lambda v: c.wrench(v, (0.3, -0.2, 0.1), aileron=0.1, elevator=-0.05,
                                                          rudder=0.02, flap=0.0))):
        for v in vs[:50]:
            fn(v)
        t0 = time.perf_counter()
        for v in vs:
            fn(v)
        out[name + "_us_per_call"] = (time.perf_counter() - t0) / len(vs) * 1e6
    summary["timing"] = out
    print("real-time cost [us/call]:", {k: round(v, 1) for k, v in out.items()}, flush=True)


# ----------------------------------------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------------------------------------
def style():
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "axes.grid": False})
    return plt


def plot_x500(model, corrected, res, hres, thetas):
    plt = style()
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    pp = np.linspace(-180, 180, 361)

    def horiz(C, p):
        return -(C[0] * math.cos(math.radians(p)) + C[1] * math.sin(math.radians(p))) * model.S

    ax[0].plot(pp, [horiz(corrected.coefficients(p, 0.0), p) for p in pp], "-", color=BLUE, lw=2.5, alpha=0.4,
               label="grid-corrected table, elevation 0 deg")
    for th, ls in ((0, "-"), (-60, "--"), (60, ":")):
        ax[0].plot(pp, [horiz(model.coefficients(p, th), p) for p in pp], ls, color=BLUE,
                   label=f"table (6 mm), elevation {th} deg")
        for (t, ps), r in res.items():
            if t != th:
                continue
            for sgn in (1, -1):
                C = np.asarray(r["C"]) if sgn == 1 else np.asarray(r["C"]) * MIRROR_Y
                ax[0].plot(sgn * ps, horiz(C, sgn * ps), "o", color="k", ms=3)
    ax[0].plot([], [], "o", color="k", ms=3, label="LBM runs")
    ax[0].set_xlabel("wind azimuth psi (deg)")
    ax[0].set_ylabel("horizontal drag area (m^2)")
    ax[0].legend(fontsize=7)
    th = np.linspace(-90, 90, 181)
    for ps, ls in ((0, "-"), (45, "--")):
        ax[1].plot(th, [-np.dot(model.coefficients(ps, t)[:3], x500_direction(ps, t)) * model.S for t in th], ls,
                   color=BLUE, label=f"table, azimuth {ps} deg")
        for (t, p_), r in res.items():
            if p_ == ps or abs(t) == 90:
                ax[1].plot(t, -np.dot(np.asarray(r["C"])[:3], x500_direction(ps, t)) * model.S, "o", color="k", ms=3)
    ax[1].plot([], [], "o", color="k", ms=3, label="LBM runs")
    ax[1].set_xlabel("wind elevation theta (deg)")
    ax[1].set_ylabel("drag area along the wind (m^2)")
    ax[1].legend(fontsize=7)
    names, lbm, tab = [], [], []
    for (ps, t), r in hres.items():
        names.append(f"{ps}/{t}")
        lbm.append(np.asarray(r["C"])[:3] * model.S)
        tab.append(model.coefficients(ps, t)[:3] * model.S)
    lbm, tab = np.array(lbm), np.array(tab)
    x = np.arange(len(names))
    for k, mk in enumerate(("o", "s", "^")):
        ax[2].plot(x, lbm[:, k], mk, color="k", mfc="none", ms=6, label=f"LBM held-out, {'xyz'[k]}")
        ax[2].plot(x, tab[:, k], mk, color=BLUE, ms=3, label=f"table, {'xyz'[k]}")
    ax[2].set_xticks(x, names, fontsize=7)
    ax[2].set_xlabel("held-out direction, azimuth / elevation (deg)")
    ax[2].set_ylabel("force / dynamic pressure, body axes (m^2)")
    ax[2].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "x500_drag.png", dpi=200)
    plt.close(fig)


def plot_cessna(model, rows, hres, att, geo):
    """Real-time model (blue) against the LBM runs (black) at sideslip 0, 15, 35 deg over the whole circle,
    the stall region at beta = 0 and the sideslip dependence."""
    plt = style()
    fig, ax = plt.subplots(2, 4, figsize=(17, 8.2))
    aa = np.linspace(-180, 180, 721)
    lstyle = {0: "-", 15: "--", 35: ":"}
    marker = {0: "o", 15: "s", 35: "^"}

    def curves(alist, bt):
        C, Dw = [], []
        for a in alist:
            d = aircraft_direction(math.radians(a), math.radians(bt))
            c = model.coefficients(d)[0]
            C.append(c)
            Dw.append(-np.dot(c[:3], d))
        C = np.array(C)
        return _lift_drag(C, np.asarray(alist))[0], np.array(Dw), -C[:, 4]

    def lbm_points(bt):
        a0 = np.array([a for a, _ in rows[bt]], float)
        C0 = np.array([x["C"] for _, x in rows[bt]])
        Dw = np.array([-np.dot(c[:3], aircraft_direction(math.radians(a), math.radians(bt))) for a, c in zip(a0, C0)])
        return a0, _lift_drag(C0, a0)[0], Dw, -C0[:, 4]

    for bt in (0, 15, 35):
        L, D, M = curves(aa, bt)
        a0, L0, D0, M0 = lbm_points(bt)
        for k, (y, y0) in enumerate(((L, L0), (D, D0), (M, M0))):
            ax[0, k].plot(a0, y0, marker[bt], color="k", mfc="k" if bt == 0 else "none", ms=4,
                          label=f"LBM runs, sideslip {bt} deg")
            ax[0, k].plot(aa, y, lstyle[bt], color=BLUE, lw=1.6, label=f"real-time model, sideslip {bt} deg")
    for k, lab in enumerate(("lift coefficient", "drag coefficient (along the wind)",
                             "pitching moment coefficient (nose up > 0)")):
        ax[0, k].set_xlabel("angle of attack (deg)")
        ax[0, k].set_ylabel(lab)
        ax[0, k].set_xticks([-180, -90, 0, 90, 180])
    h, lab = ax[0, 0].get_legend_handles_labels()
    order = [0, 2, 4, 1, 3, 5]
    fig.legend([h[i] for i in order], [lab[i] for i in order], loc="upper center", ncol=6, fontsize=9)
    # stall region, beta = 0
    az = np.linspace(-35, 45, 801)
    L, D, M = curves(az, 0)
    a0, L0, D0, M0 = lbm_points(0)
    m = (a0 >= -35) & (a0 <= 45)
    al = att["alpha"]
    CLlin = _lift_drag(att["C0"], al)[0]
    ml = (CLlin < 1.4) & (CLlin > -1.0)
    ax[0, 3].plot(al[ml], CLlin[ml], "-.", color="0.55", lw=1.2, label="attached-flow model alone (vortex lattice)")
    ax[0, 3].plot(a0[m], L0[m], "o", color="k", ms=4, label="LBM runs (under-resolved attached flow)")
    ax[0, 3].plot(az, L, "-", color=BLUE, lw=1.8, label="real-time model")
    n_pk, _, _, p_pk = model.stall_alpha
    for a in (n_pk, p_pk):
        cl = float(np.interp(a, az, L))
        ax[0, 3].plot(a, cl, "o", color=BLUE, ms=6)
        ax[0, 3].annotate(f"stall {a:.1f} deg, lift {cl:.2f}", (a, cl), textcoords="offset points",
                          xytext=(8, 4) if a > 0 else (10, -14), ha="left", fontsize=9,
                          color=BLUE)
    ax[0, 3].set_xlim(-35, 45)
    ax[0, 3].set_ylim(-1.0, 1.6)
    ax[0, 3].set_xlabel("angle of attack (deg)")
    ax[0, 3].set_ylabel("lift coefficient, sideslip 0 deg")
    ax[0, 3].legend(fontsize=8, loc="upper left")
    ax[1, 0].plot(a0[m], D0[m], "o", color="k", ms=4, label="LBM runs (raw, friction excess of the coarse grid)")
    ax[1, 0].plot(az, D, "-", color=BLUE, lw=1.8, label="real-time model")
    ax[1, 0].set_xlim(-35, 45)
    ax[1, 0].set_xlabel("angle of attack (deg)")
    ax[1, 0].set_ylabel("drag coefficient, sideslip 0 deg")
    ax[1, 0].legend(fontsize=8, loc="upper center")
    ax[1, 1].plot(a0[m], M0[m], "o", color="k", ms=4, label="LBM runs")
    ax[1, 1].plot(az, M, "-", color=BLUE, lw=1.8, label="real-time model (zero elevator)")
    ax[1, 1].set_xlim(-35, 45)
    ax[1, 1].set_xlabel("angle of attack (deg)")
    ax[1, 1].set_ylabel("pitching moment coefficient (nose up > 0)")
    ax[1, 1].legend(fontsize=8, loc="lower left")
    # sideslip: side force and lift
    bb = np.linspace(-90, 90, 361)
    for a, ls in ((0, "-"), (30, "--")):
        Cb = np.array([model.coefficients(aircraft_direction(math.radians(a), math.radians(b)))[0] for b in bb])
        ax[1, 2].plot(bb, Cb[:, 1], ls, color=BLUE, lw=1.6, label=f"real-time model, {a} deg")
        ax[1, 3].plot(bb, _lift_drag(Cb, np.full(len(bb), float(a)))[0], ls, color=BLUE, lw=1.6,
                      label=f"real-time model, {a} deg")
        for bt in rows:
            for a1, x in rows[bt]:
                if a1 != a:
                    continue
                c = np.asarray(x["C"])
                mf = "k" if a == 0 else "none"
                for sg in ((1, -1) if bt else (1,)):
                    cc = c if sg == 1 else c * MIRROR_Y
                    ax[1, 2].plot(sg * bt, cc[1], "o", color="k", mfc=mf, ms=4)
                    ax[1, 3].plot(sg * bt, _lift_drag(cc, a)[0], "o", color="k", mfc=mf, ms=4)
    for k in (2, 3):
        ax[1, k].plot([], [], "o", color="k", ms=4, label="LBM runs, 0 deg")
        ax[1, k].plot([], [], "o", color="k", mfc="none", ms=4, label="LBM runs, 30 deg")
        ax[1, k].set_xlabel("sideslip angle (deg)")
        ax[1, k].set_xticks([-90, -45, 0, 45, 90])
    ax[1, 2].set_ylabel("side force coefficient (body y)")
    ax[1, 3].set_ylabel("lift coefficient")
    ax[1, 2].legend(fontsize=8, loc="upper left", title="angle of attack", title_fontsize=8)
    ax[1, 3].set_ylim(-0.05, 1.05)
    ax[1, 3].legend(fontsize=8, loc="upper center", ncol=2, title="angle of attack", title_fontsize=8)
    for a_ in ax.flat:
        a_.axhline(0.0, color="0.85", lw=0.8, zorder=0)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(OUT / "rc_cessna_coefficients.png", dpi=200)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vehicles", nargs="+", default=["x500", "rc_cessna"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--x500-grid-check", action="store_true", help="also run the x500 grid dependence check")
    ap.add_argument("--plot-only", action="store_true",
                    help="rebuild the real-time model data and plots from the cached LBM runs only (fails instead "
                         "of running the LBM); use with --vehicles rc_cessna")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    sf = OUT / "summary.json"
    summary = json.loads(sf.read_text()) if sf.exists() else {}
    if "x500" in args.vehicles:
        build_x500(args, summary)
        sf.write_text(json.dumps(summary, indent=1))
    if args.x500_grid_check:
        x500_grid_check(summary)
        sf.write_text(json.dumps(summary, indent=1))
    if "rc_cessna" in args.vehicles:
        build_cessna(args, summary)
        sf.write_text(json.dumps(summary, indent=1))
    if (DATA / "x500_airframe.npz").exists() and (DATA / "rc_cessna_airframe.npz").exists():
        timing(summary)
    sf.write_text(json.dumps(summary, indent=1))
    print(f"wrote {DATA} and {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
