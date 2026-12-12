#!/usr/bin/env python
"""Roll decay of the boat's midship section in a 2-D slice of the free-surface LBM: the resolution study that separates
the lattice's under-resolution of the hull (the 3-D boat is only 8 cells wide at dx = 12.5 mm) from the potential-flow
model (Capytaine's long prism of the same section, capytaine_roll.py section). research.md, "Roll of the reduced model".

Section: Wigley III midship section at L = 1 m, y = B/2 (1 - (z/d)^2), B = 0.1 m, d = 0.0625 m, wall-sided above the water
line up to a deck at one draught; centre of gravity 0.5 d below the water line (the boat's KG = 0.5 d); roll radius of
gyration 0.4 B (the boat's); mass of the displaced water. Modes: ``hinged`` (roll about the CoG only, as the 3-D captive
decay), ``free`` (sway, heave, roll).

    python examples/n_boat/roll_section.py --dx 0.0125 --roll0 5
    python examples/n_boat/roll_section.py --dx 0.003125 --roll0 5 --mode free
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from src.marine.coupling import FloatingBody  # noqa: E402
from src.marine.lbm_tools import WallPressure  # noqa: E402
from src.marine.rigid import BoxPart, RigidBody, rotvec  # noqa: E402
from src.marine.tank import TankSettings, WaveTank  # noqa: E402

RHO, G = 1000.0, 9.81
OUT = HERE / "results" / "roll_section"
B, D = 0.1, 0.0625
KG = 0.5 * D
MODES = {"hinged": (0, 0, 0, 0, 1, 0), "free": (1, 0, 1, 0, 1, 0)}   # the section's roll is the rotation about y


def hb(z_wl):
    """Half breadth at height z_wl above the water line (wall-sided above it)."""
    z = np.minimum(np.asarray(z_wl, float), 0.0)
    return 0.5 * B * (1.0 - (z / D) ** 2)


def section_parts(h, W):
    """Layers of height about h below the water line (half breadth at the layer centre, as hull.boxes), one box above."""
    z_wl = D - KG   # water line above the CoG
    nz = int(math.ceil(D / h))
    hz = D / nz
    parts = []
    for j in range(nz):
        zc = -D + (j + 0.5) * hz
        b = float(hb(zc))
        if b < 0.25 * h:
            continue
        parts.append(BoxPart(center=np.array([0.0, 0.0, z_wl + zc]), half=np.array([b, 0.5 * W + 0.5, 0.505 * hz])))
    parts.append(BoxPart(center=np.array([0.0, 0.0, z_wl + 0.5 * D]), half=np.array([0.5 * B, 0.5 * W + 0.5, 0.5 * D + 0.005 * hz])))
    return parts


def section_surface(W, n_girth):
    """Quadrature points on the exact section (both sides and the deck), body frame, per slice width W."""
    z_wl = D - KG
    zs = np.linspace(-D, 0.0, n_girth + 1)
    zc = 0.5 * (zs[1:] + zs[:-1])
    dz = np.diff(zs)
    xp = hb(zc)
    dxdz = -B * zc / D ** 2
    ds = dz * np.sqrt(1 + dxdz ** 2)
    P, N, A = [], [], []
    for s in (1.0, -1.0):
        n = np.stack([s * np.ones_like(zc), np.zeros_like(zc), -dxdz], 1) / np.sqrt(1 + dxdz ** 2)[:, None]
        P.append(np.stack([s * xp, np.zeros_like(zc), z_wl + zc], 1)); N.append(n); A.append(ds * W)
        nf = max(2, n_girth // 2)
        zf = (np.arange(nf) + 0.5) * D / nf
        P.append(np.stack([np.full(nf, s * 0.5 * B), np.zeros(nf), z_wl + zf], 1)); N.append(np.tile([s, 0, 0.0], (nf, 1)))
        A.append(np.full(nf, D / nf * W))
    nd = 8
    xd = -0.5 * B + (np.arange(nd) + 0.5) * B / nd
    P.append(np.stack([xd, np.zeros(nd), np.full(nd, z_wl + D)], 1)); N.append(np.tile([0, 0, 1.0], (nd, 1))); A.append(np.full(nd, B / nd * W))
    return np.concatenate(P), np.concatenate(N), np.concatenate(A)


def peaks_analysis(t, phi, skip_first=True):
    """Peaks of |phi| between zero crossings; period from the peak spacing; zeta per half cycle (log decrement / pi) against
    the mean amplitude; fit zeta = z1 + z2 phi_m (the linear + quadratic equivalent damping, Himeno 1981)."""
    zc = np.where(np.sign(phi[:-1]) != np.sign(phi[1:]))[0]
    pk = [(t[0], abs(phi[0]))]
    for i0, i1 in zip(zc[:-1], zc[1:]):
        j = i0 + int(np.argmax(np.abs(phi[i0:i1 + 1])))
        pk.append((t[j], abs(phi[j])))
    pk = np.array(pk)
    up = np.where((phi[:-1] < 0) & (phi[1:] >= 0))[0]
    tz = t[up] + (t[up + 1] - t[up]) * (-phi[up]) / (phi[up + 1] - phi[up])
    periods = np.diff(tz)
    zs, pm = [], []
    for i in range(1 if skip_first else 0, len(pk) - 1):
        if pk[i + 1, 1] < max(0.08 * pk[0, 1], math.radians(0.3)):
            break
        zs.append(math.log(pk[i, 1] / pk[i + 1, 1]) / math.pi)
        pm.append(0.5 * (pk[i, 1] + pk[i + 1, 1]))
    zs, pm = np.array(zs), np.array(pm)
    if len(zs) >= 3:
        z2, z1 = np.polyfit(pm, zs, 1)
    else:
        z1, z2 = (float(zs.mean()) if len(zs) else float("nan")), 0.0
    return {"peaks_deg": np.degrees(pk[:, 1]).tolist(), "peak_t": pk[:, 0].tolist(), "periods": periods.tolist(),
            "T_mean": float(np.mean(periods[:4])) if len(periods) else float("nan"),
            "zeta_halfcycle": zs.tolist(), "phi_mean_deg": np.degrees(pm).tolist(), "zeta_lin": float(z1), "zeta_quad_slope_per_rad": float(z2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dx", type=float, default=0.0125)
    ap.add_argument("--roll0", type=float, default=5.0)
    ap.add_argument("--mode", choices=list(MODES), default="hinged")
    ap.add_argument("--duration", type=float, default=4.0)
    ap.add_argument("--depth", type=float, default=0.5)
    ap.add_argument("--zone", type=float, default=1.0, help="absorbing layers at both ends [m] (1.5 radiated wavelengths)")
    ap.add_argument("--gap", type=float, default=0.6, help="section to the layers [m]")
    ap.add_argument("--explicit", action="store_true")
    ap.add_argument("--wm", action="store_true", help="wall model (lattice and friction)")
    ap.add_argument("--smagorinsky", type=float, default=0.17)
    a = ap.parse_args()
    om_n = 2 * math.pi / 0.65
    length = 2 * (a.zone + a.gap)
    ts = TankSettings(depth=a.depth, length=length, air=0.1, dx=a.dx, period=0.65, height=0.0, wavemaker=False, zone=a.zone,
                      zone_left=a.zone, zone_gamma=math.pi * om_n, smagorinsky=a.smagorinsky, c_lat=0.05)
    W = ts.ny * a.dx
    area = 2.0 / 3.0 * B * D
    m = RHO * area * W
    I = m * (0.40 * B) ** 2
    parts = section_parts(a.dx, W)
    R0 = rotvec(np.array([0.0, math.radians(a.roll0), 0.0]))
    x0 = np.array([0.5 * length, 0.5 * W, a.depth - D + KG])
    Aest = np.diag([0.0, 0.0, 0.0, 0.0, 0.5 * I, 0.0]) + np.diag([2 * m, 0, 1.0 * m, 0, 0, 0])
    body = RigidBody(m, np.diag([I, I, I]), parts, x0, R0, dof=MODES[a.mode], added_mass=Aest)
    ts.init_exclude = body.boxes()
    ts.extra_obstacles = body.boxes()
    tank = WaveTank(ts)
    P, N, Ar = section_surface(W, max(16, int(round(2 * D / a.dx))))
    wpres = WallPressure(tank.eng, P, N, Ar, RHO, tank.units.pressure_scale)
    if a.wm:
        tank.eng.wall_model = 1
        wpres.friction = True
        wpres.vscale = tank.units.velocity_scale
    fb = FloatingBody(tank, body, wpres)
    fb.implicit = not a.explicit
    fb.ref_len = 0.05
    t0 = time.perf_counter()
    rec = []
    while tank.t < a.duration:
        fb.step()
        rec.append((tank.t, math.atan2(body.R[0, 2], body.R[2, 2]), body.x[0] - x0[0], body.x[2] - x0[2], fb.T[1]))
    r = np.array(rec)
    wall = time.perf_counter() - t0
    # hydrostatics of the section per slice: C44 = rho g A GM W (parabola: centroid 0.4 d below the water line)
    GM = (D - 0.4 * D) + (B ** 3 / 12.0) / area - KG
    C44 = RHO * G * area * GM * W
    res = {"dx": a.dx, "mode": a.mode, "roll0_deg": a.roll0, "cells_across_beam": B / a.dx, "cells": int(tank.nx * tank.ny * tank.nz),
           "I_dry_per_m": I / W, "C44_per_m": C44 / W, "GM": GM, "coupling": "explicit" if a.explicit else "implicit", "wm": a.wm,
           "smagorinsky": a.smagorinsky, "wall_s": wall, "rough_rtf": a.duration / wall}
    res.update(peaks_analysis(r[:, 0], r[:, 1]))
    om = 2 * math.pi / res["T_mean"]
    Iv = C44 / om ** 2
    res["omega"] = om
    res["I_virtual_per_m"] = Iv / W
    res["A44_per_m"] = (Iv - I) / W
    res["B44_lin_per_m"] = 2 * res["zeta_lin"] * om * Iv / W
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"{a.mode}_dx{a.dx:g}_r{a.roll0:g}" + ("_explicit" if a.explicit else "") + ("_wm" if a.wm else "") + (f"_cs{a.smagorinsky:g}" if a.smagorinsky != 0.17 else "")
    np.save(OUT / f"{name}.npy", r)
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: (np.round(v, 4).tolist() if isinstance(v, list) else v) for k, v in res.items()}, default=float))


if __name__ == "__main__":
    main()


# ------------------------------------------------------------------------------------------------ potential-flow comparison
def cummins_decay(om, A, Bw, I, C, phi0, t_end, dt=0.0005, b1=0.0, b2=0.0):
    """1-DoF Cummins roll decay (hinged): (I + A_inf) phi'' + int K(t - s) phi'(s) ds + b1 phi' + b2 |phi'| phi' + C phi = 0,
    K from B(omega) (Ogilvie 1964), A_inf from Ogilvie's relation averaged over the upper half of the frequencies; direct
    convolution (src/marine/reduced.py: retardation_kernels)."""
    from src.marine.reduced import retardation_kernels
    tk = np.arange(0.0, 4.0, dt)
    K = retardation_kernels(om, Bw[:, None, None], tk)[:, 0, 0]
    wts = np.full(len(tk), dt); wts[0] = wts[-1] = 0.5 * dt
    Ainf = np.mean([A[i] + np.sum(wts * np.sin(w * tk) * K) / w for i, w in enumerate(om) if w >= 0.5 * om.max()])
    n = int(round(t_end / dt))
    phi, p = phi0, 0.0
    hist = np.zeros(len(tk))
    out = np.zeros(n)
    for i in range(n):
        hist = np.roll(hist, 1); hist[0] = p
        mu = np.sum(wts * K * hist)
        acc = -(mu + b1 * p + b2 * abs(p) * p + C * phi) / (I + Ainf)
        p += dt * acc
        phi += dt * p
        out[i] = phi
    return np.arange(1, n + 1) * dt, out, Ainf


def compare(files, capy, fit=True):
    """LBM section decays against the Cummins model of Capytaine's prism (per metre) with the viscous b1, b2 fitted (least
    squares on phi(t)) or zero."""
    from scipy.optimize import least_squares
    cj = json.loads(Path(capy).read_text())
    run = cj["runs"][-1]
    om = np.array(run["omega"]); A = np.array(run["A"])[:, 1, 1]; Bw = np.array(run["B"])[:, 1, 1]
    I, C = cj["I44"], cj["C44"]
    res = {}
    for f in files:
        r = np.load(f)
        t, ph = r[:, 0], r[:, 1]
        T_end = min(t[-1], 2.0)
        tt, pp, Ainf = cummins_decay(om, A, Bw, I, C, ph[0], T_end)
        w = t <= T_end
        e0 = float(np.sqrt(np.mean((np.interp(t[w], tt, pp) - ph[w]) ** 2)) / abs(ph[0]))
        out = {"rms_rel_potential_only": e0, "A_inf": Ainf}
        if fit:
            def resid(b):
                tt_, pp_, _ = cummins_decay(om, A, Bw, I, C, ph[0], T_end, dt=0.001, b1=b[0], b2=b[1])
                return (np.interp(t[w], tt_, pp_) - ph[w]) / abs(ph[0])
            s = least_squares(resid, [0.0, 0.0], bounds=([-0.05, 0.0], [0.05, 0.05]), diff_step=1e-3)
            out.update({"b1_per_m": float(s.x[0]), "b2_per_m": float(s.x[1]), "rms_rel_fitted": float(np.sqrt(np.mean(s.fun ** 2)))})
        res[Path(f).stem] = out
        print(Path(f).stem, out, flush=True)
    return res
