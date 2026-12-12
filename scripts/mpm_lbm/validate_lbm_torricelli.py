"""Bernoulli / Torricelli check of the free-surface LBM, in real time: a tank draining through a floor orifice.

One free-draining run (no ports): a square tank with a square orifice in its floor plate empties into a catch box
underneath. h(t) falls slowly compared with the jet transit time, so each moment is quasi-steady and gives

(a) Bernoulli: past the vena contracta the jet is at the gas pressure, so the speed on its core streamline is
    |u| = Cv sqrt(2 g (H - z)) at every height z of the jet (H the tank surface height). Reference: Cv about 0.98 for
    a sharp-edged orifice, only weakly viscosity dependent and closer to 1 for large orifices (Lienhard V and
    Lienhard, Velocity coefficients for free jets from sharp-edged orifices, ASME J. Fluids Eng. 106 (1984) 13-17);
    textbooks quote 0.97 to 0.99. Inviscid Bernoulli gives 1.
(b) Torricelli: A dh/dt = -Cd a sqrt(2 g h), so sqrt(h) falls linearly in t with slope -(a / A) Cd sqrt(g / 2).
    Cd is measured from the flow rate of the same run (Q = -dV/dt of the tank liquid against a sqrt(2 g h)); the check
    is that one Cd describes the whole run (sqrt(h) linear, h(t) matching Torricelli with that Cd). This is a
    consistency check of the quasi-steady orifice law, not an independent measurement of Cd. The textbook Cd of a
    sharp-edged orifice in a thin plate is 0.60 to 0.62 (contraction about 0.61). A staircase box orifice 8 cells
    across in a one-cell plate need not reproduce that contraction: Cd is reported as simulated, nothing is tuned.

Bernoulli and Torricelli are scale-free (gravity driven, high Reynolds number), so the rig is large enough for a
coarse real-time lattice to put 8 cells across the orifice:

* tank 160 x 160 mm, floor plate one cell thick (5 mm at the real-time lattice; t / d = 0.125) at 360 mm above the
  catch floor, square orifice d = 40 mm in its centre (A / a = 16; the approach velocity changes sqrt(2 g h) by
  (Cd a / A)^2 / 2 < 0.2 %, neglected), initial head 250 mm above the plate mid-plane, run until 40 mm,
* the catch box under the plate has the same footprint and holds all the drained water (210 mm rise, pool top still
  3.5 d under the plate); no port anywhere (the sink ports showed negative-mass cells next to them, notes.md),
* the jet falls downwards; a floor orifice keeps the domain to the tank footprint, and the Bernoulli ratio
  |u| / sqrt(2 g (H - z)) is evaluated plane by plane, so the acceleration of the falling jet is accounted for.

The default lattice spacing is dx = 5 mm (d / dx = 8). The
lattice velocity of the jet at the initial head is 0.085 (Mach 0.15, acoustic scaling, dt proportional to
dx), chosen so that the 5 mm lattice runs faster than real time on an RTX 5070 Ti (at 0.07 it ran at 0.94 x; the
run is bound by the per-step overhead of a small lattice, not by the cell count); the water falling into the catch
box reaches about 0.13. A run at 0.05 (``--u-lat 0.05``, results/studies/torricelli/mach_check) shows the Mach
effect. TRT + Smagorinsky 0.1 (engine default).

Measured every ``--sample`` seconds of simulated time:

* H: tank surface height (column sums of the fill fraction above the plate) over the columns more than 1.25 d from
  the orifice axis and two cells from the walls (the surface dips over the orifice; the mean over all columns is
  stored too), h = H - plate mid-plane,
* V: tank liquid volume (cell masses above the plate, at the reference density); Q = -dV/dt by a line fit over
  +-0.05 s; the mass flux through the orifice bore is a cross check,
* jet: on each horizontal plane from the plate exit to 2.5 d below it, the centroid of the liquid in a square window
  (d + 5 cells) that follows the jet, and |u| interpolated there; Cv = the ratio |u| / sqrt(2 g (H - z)) averaged
  over the planes 1.5 d to 2.5 d below the plate (past the vena contracta; the full profile is stored). The water on
  those planes left the orifice a transit time (depth / speed, about 0.04 s) earlier, when the surface was up to
  5 mm higher; the head is taken at that earlier time (without it Cv comes out about 1 % higher; both are stored).

Physics-only real-time factor: simulated time over the wall time of the stepping alone (measurements excluded).

Output: results/studies/torricelli/{metrics.json, torricelli.png, torricelli.pdf, runs/*.json}.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.lbm import FLUID, INTERFACE, LBMSimulation, lattice_units  # noqa: E402

OUT = ROOT / "results" / "studies" / "torricelli"
G = 9.81
NU = 1.0e-6
D = 40.0e-3         # orifice side [m]
W = 160.0e-3        # tank (and catch box) side [m]
Z_P = 360.0e-3      # plate bottom height [m] (catch box below)
TOP = 25.0e-3       # gas above the initial tank surface [m]
POOL = 10.0e-3      # initial pool in the catch box [m]
A_ORIF = D * D
A_TANK = W * W
U_LAT_JET = 0.085   # lattice velocity of the jet at the initial head (default of --u-lat)
PLATEAU = (1.5, 2.5)  # jet planes used for Cv, in orifice sides below the plate exit


def _n(x, dx):
    n = round(x / dx)
    if abs(n * dx - x) > 1e-9:
        raise ValueError(f"{x} m is not a multiple of dx = {dx} m")
    return n


def _bilinear(f, a, b):
    i, j = int(math.floor(a)), int(math.floor(b))
    i, j = min(max(i, 0), f.shape[0] - 2), min(max(j, 0), f.shape[1] - 2)
    fa, fb = a - i, b - j
    return float((1 - fa) * (1 - fb) * f[i, j] + fa * (1 - fb) * f[i + 1, j] + (1 - fa) * fb * f[i, j + 1]
                 + fa * fb * f[i + 1, j + 1])


def run_drain(dx, h0, h1, args, log, on_sample=None):
    """The draining run. ``on_sample(sim, row)`` is called after each measurement (outside the physics timing; the video
    script saves its states there)."""
    tp = dx  # one-cell plate
    nd, nw = _n(D, dx), _n(W, dx)
    kp = _n(Z_P, dx)                       # plate layer index
    z_mid = Z_P + 0.5 * tp                 # head reference: plate mid-plane
    z_top = Z_P + tp
    Lz = z_top + h0 + TOP
    v0 = math.sqrt(2 * G * h0)
    units = lattice_units(dx, nu=NU, gravity=(0, 0, -G), u_char=v0, mach=args.u_lat * math.sqrt(3.0), warn=False)
    sim = LBMSimulation((0, 0, 0), (W, W, Lz), units=units, smagorinsky=args.smagorinsky, backend=args.backend)
    nx, ny, nz = sim.shape
    i0 = (nw - nd) // 2
    solid = np.zeros(sim.shape, bool)
    solid[:, :, kp] = True
    solid[i0:i0 + nd, i0:i0 + nd, kp] = False
    phi = sim.fill_box((0, 0, z_top), (W, W, z_top + h0 + 0.5 * tp)) + sim.fill_box((0, 0, 0), (W, W, POOL))
    phi[solid] = 0.0
    sim.set_fluid(phi=phi, solid=solid)
    vs = units.velocity_scale
    n_prof = int(math.ceil(PLATEAU[1] * D / dx)) + 1
    hw = nd // 2 + 2
    zc_planes = (kp - 1 - np.arange(n_prof) + 0.5) * dx
    depth_below = z_mid - zc_planes         # distance below the plate mid-plane
    plateau = (Z_P - zc_planes >= PLATEAU[0] * D) & (Z_P - zc_planes <= PLATEAU[1] * D)
    # the surface dips over the orifice (h / d down to 1.5): H is taken over the columns farther than 1.25 d from the
    # orifice axis (Chebyshev distance) and two cells from the walls
    cc = (np.arange(nw) + 0.5) * dx - 0.5 * W
    cheb = np.maximum(np.abs(cc)[:, None], np.abs(cc)[None, :])
    far = (cheb > 1.25 * D) & (cheb < 0.5 * W - 2 * dx)

    def measure():
        s = sim._s
        fl = sim.flags
        rho = sim.density_lattice
        ph = sim.fill_fraction
        mf = s.mass()[1:-1, 1:-1, 1:-1].transpose(2, 1, 0)
        ul = sim.velocity_lattice
        live = (fl & (FLUID | INTERFACE)) != 0
        r = {"t": sim.time}
        sl = np.s_[:, :, kp + 1:]
        f = fl[sl]
        r["V"] = float(np.where((f & FLUID) != 0, rho[sl], np.where((f & INTERFACE) != 0, mf[sl], 0.0)).sum(dtype=np.float64)) * dx**3
        col = z_top + ph[:, :, kp + 1:].sum(axis=2, dtype=np.float64) * dx
        r["H"], r["H_std"] = float(col[far].mean()), float(col[far].std())
        r["H_all"] = float(col[2:-2, 2:-2].mean())
        bore = np.s_[i0:i0 + nd, i0:i0 + nd, kp]
        r["Q_bore"] = float(-(rho[bore] * ul[bore][..., 2] * live[bore]).sum(dtype=np.float64)) * vs * dx * dx
        r["M_total"] = sim.total_mass() / units.rho
        # pool depth in the catch box (column sums below the plate, two cells from the walls)
        r["pool"] = float(ph[2:-2, 2:-2, :kp].sum(axis=2, dtype=np.float64).mean()) * dx
        umag, ratio = [], []
        xc = yc = i0 + 0.5 * (nd - 1)
        for m in range(n_prof):
            k = kp - 1 - m
            if k < 0:
                umag.append(np.nan), ratio.append(np.nan)
                continue
            ilo, jlo = max(0, int(round(xc)) - hw), max(0, int(round(yc)) - hw)
            iw, jw = slice(ilo, min(nx, int(round(xc)) + hw + 1)), slice(jlo, min(ny, int(round(yc)) + hw + 1))
            p = np.where(live[iw, jw, k], ph[iw, jw, k], 0.0).astype(np.float64)
            a = p.sum()
            if a < 1.0:
                umag.append(np.nan), ratio.append(np.nan)
                continue
            xc = (p.sum(axis=1) @ np.arange(iw.start, iw.stop)) / a
            yc = (p.sum(axis=0) @ np.arange(jw.start, jw.stop)) / a
            uw = ul[iw, jw, k].astype(np.float64) * vs
            u3 = [_bilinear(uw[..., c], xc - ilo, yc - jlo) for c in range(3)]
            um = math.sqrt(sum(c * c for c in u3))
            umag.append(um)
            ratio.append(um / math.sqrt(2 * G * max(r["H"] - zc_planes[m], 1e-9)))
        r["umag"], r["ratio"] = umag, ratio
        return r

    n_s = max(1, int(round(args.sample / units.dt)))
    rows = [measure()]
    if on_sample is not None:
        on_sample(sim, rows[-1])
    wall_phys = 0.0
    t0 = time.time()
    while rows[-1]["H"] - z_mid > h1 and sim.time < args.t_max:
        tw = time.perf_counter()
        sim.advance(n_s * units.dt)
        wall_phys += time.perf_counter() - tw
        rows.append(measure())
        if on_sample is not None:
            on_sample(sim, rows[-1])
    wall = time.time() - t0
    t = np.array([r["t"] for r in rows])
    h = np.array([r["H"] for r in rows]) - z_mid
    V = np.array([r["V"] for r in rows])
    # Q = -dV/dt by a local line fit over +-0.05 s
    half = max(1, int(round(0.05 / (n_s * units.dt))))
    Q = np.full(len(t), np.nan)
    for i in range(half, len(t) - half):
        Q[i] = -np.polyfit(t[i - half:i + half + 1], V[i - half:i + half + 1], 1)[0]
    ratio = np.array([r["ratio"] for r in rows], float)
    umag = np.array([r["umag"] for r in rows], float)
    Cv_t = np.nanmean(ratio[:, plateau], axis=1)
    v_jet_t = np.nanmean(umag[:, plateau], axis=1)
    H_t = h + z_mid
    v_th_t = np.nanmean(np.sqrt(2 * G * np.clip(H_t[:, None] - zc_planes[None, plateau], 1e-9, None)), axis=1)
    M = np.array([r["M_total"] for r in rows])
    mr = sim.mass_report()
    out = {
        "dx": dx, "d_over_dx": nd, "plate_m": tp, "shape": list(sim.shape), "cells": int(np.prod(sim.shape)),
        "dt": units.dt, "u_lat_jet_initial": v0 / vs, "mach_jet_initial": v0 / vs * math.sqrt(3.0), "tau": units.tau,
        "steps": sim.steps, "t_end": float(t[-1]), "wall_physics_s": wall_phys, "wall_total_s": wall,
        "rtf_physics": float(t[-1]) / wall_phys, "mlups_physics": float(np.prod(sim.shape) * sim.steps / wall_phys / 1e6),
        "backend": sim.backend_label, "smagorinsky": args.smagorinsky, "h0": h0, "h1": h1,
        "mass_rel_change": float(abs(M[-1] - M[0]) / M[0]), "velocity_clamped_cells": mr["velocity_clamped_cells"],
        "droplets_dropped_kg": mr["dropped"],
        "t": t.tolist(), "h": h.tolist(), "V": V.tolist(), "Q": Q.tolist(),
        "Q_bore": [r["Q_bore"] for r in rows], "H_std": [r["H_std"] for r in rows],
        "h_all_columns": [r["H_all"] - z_mid for r in rows], "pool": [r["pool"] for r in rows],
        "Cv_t": Cv_t.tolist(), "v_jet_t": v_jet_t.tolist(), "v_th_t": v_th_t.tolist(),
        "profile_depth_below_plate_mid": depth_below.tolist(), "plateau_planes": plateau.tolist(),
        "ratio_profile_rows": ratio.tolist(),
    }
    log(f"dx={dx * 1e3:.2f} mm (d/dx={nd}, {out['cells']} cells): {t[-1]:.2f} s simulated, h {100 * h[0]:.1f} -> "
        f"{100 * h[-1]:.1f} cm, {sim.steps} steps, physics {wall_phys:.1f} s (RTF {out['rtf_physics']:.2f}, "
        f"{out['mlups_physics']:.0f} MLUPS), total wall {wall:.1f} s, mass change {out['mass_rel_change']:.1e}, "
        f"clamped {mr['velocity_clamped_cells']:.0f}, final pool {1e3 * out['pool'][-1]:.0f} mm")
    return out


def analyse(run, t_skip, fit_lo, fit_hi):
    """Cv and Cd over the quasi-steady part of the run, Torricelli fit and prediction with the run's own Cd."""
    t, h, Q = np.array(run["t"]), np.array(run["h"]), np.array(run["Q"])
    Cv_inst = np.array(run["Cv_t"], float)
    # the water on a jet plane left the orifice a transit time tau = (depth below the plate) / v earlier, when the
    # surface was higher (the surface falls at up to 0.13 m/s): its Bernoulli head is H(t - tau) - z
    dep = np.asarray(run["profile_depth_below_plate_mid"])[np.asarray(run["plateau_planes"], bool)]
    v_jet = np.asarray(run["v_jet_t"], float)
    v_th_lag = np.full(len(t), np.nan)
    for i in range(len(t)):
        if np.isfinite(v_jet[i]) and v_jet[i] > 0:
            tau = dep / v_jet[i]
            Hlag = np.interp(t[i] - tau, t, h, left=h[0])
            v_th_lag[i] = np.mean(np.sqrt(2 * G * (Hlag + dep)))
    Cv_t = v_jet / v_th_lag
    sel = (t >= t_skip) & (h <= fit_hi) & (h >= fit_lo)
    Cd_t = Q / (A_ORIF * np.sqrt(2 * G * np.clip(h, 1e-9, None)))
    ok = sel & np.isfinite(Cd_t)
    Cd = float(np.mean(Cd_t[ok]))
    cv_ok = sel & np.isfinite(Cv_t)
    # binned by head (4 bins over the analysis range) for the table
    edges = np.linspace(fit_lo, fit_hi, 5)
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = (h >= lo) & (h < hi) & (t >= t_skip)
        bc = b & np.isfinite(Cd_t)
        bv = b & np.isfinite(Cv_t)
        if b.any():
            bins.append({"h_lo": lo, "h_hi": hi, "h": float(h[b].mean()),
                         "v_jet": float(np.nanmean(np.array(run["v_jet_t"])[bv])) if bv.any() else None,
                         "sqrt_2gh_loc": float(np.nanmean(v_th_lag[bv])) if bv.any() else None,
                         "Cv_no_transit_lag": float(np.nanmean(Cv_inst[bv])) if bv.any() else None,
                         "sqrt_2gh": float(np.sqrt(2 * G * h[b].mean())),
                         "Cv": float(np.nanmean(Cv_t[bv])) if bv.any() else None,
                         "Cv_std": float(np.nanstd(Cv_t[bv])) if bv.any() else None,
                         "Q": float(np.nanmean(Q[bc])) if bc.any() else None,
                         "Cd": float(np.nanmean(Cd_t[bc])) if bc.any() else None,
                         "Cd_std": float(np.nanstd(Cd_t[bc])) if bc.any() else None, "samples": int(b.sum())})
    s = np.sqrt(h[sel])
    p = np.polyfit(t[sel], s, 1)
    res = s - np.polyval(p, t[sel])
    slope_pred = -(A_ORIF / A_TANK) * Cd * math.sqrt(G / 2)
    # Torricelli h(t) with the run's Cd, started at the first sample of the analysis range
    i0 = int(np.argmax(sel))
    t_pred = t[i0:]
    h_pred = np.clip(math.sqrt(h[i0]) + slope_pred * (t_pred - t[i0]), 0, None) ** 2
    in_fit = sel[i0:]
    Qb = np.array(run["Q_bore"])
    return {
        "t_skip": t_skip, "fit_h_range": [fit_lo, fit_hi], "samples": int(sel.sum()),
        "Cv_mean": float(np.mean(Cv_t[cv_ok])), "Cv_std": float(np.std(Cv_t[cv_ok])),
        "Cv_sem": float(np.std(Cv_t[cv_ok]) / math.sqrt(cv_ok.sum())),
        "Cv_no_transit_lag": float(np.nanmean(Cv_inst[cv_ok])), "v_th_lag": v_th_lag.tolist(),
        "Cd_mean": Cd, "Cd_std": float(np.std(Cd_t[ok])),
        "Q_bore_over_Q": float(np.nanmean(Qb[ok] / Q[ok])),
        "sqrt_h_slope_sim": float(p[0]), "sqrt_h_slope_pred_from_Cd": slope_pred,
        "slope_rel_dev": float(p[0] / slope_pred - 1), "sqrt_h_fit_r2": float(1 - np.sum(res**2) / np.sum((s - s.mean())**2)),
        "sqrt_h_residual_max": float(np.abs(res).max()),
        "h_pred_max_abs_dev_m": float(np.abs(h_pred[in_fit] - h[i0:][in_fit]).max()),
        "t_pred": t_pred.tolist(), "h_pred": h_pred.tolist(), "bins": bins,
    }


def make_figure(metrics, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False})
    runs = sorted(metrics["runs"], key=lambda r: -r["dx"])
    main = runs[0]
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6))
    # (a) h(t)
    for r in runs:
        fine = r is not main
        an = r["analysis"]
        ax[0].plot(r["t"], 100 * np.asarray(r["h"]), color="#00AAAA" if fine else "#0000FF", lw=1.2 if fine else 2.0,
                   ls="--" if fine else "-", label=f"LBM, {r['d_over_dx']} cells across the orifice")
        ax[0].plot(an["t_pred"], 100 * np.asarray(an["h_pred"]), color="#000000", lw=1.0, ls=":" if fine else "-",
                   label=f"Torricelli, Cd = {an['Cd_mean']:.3f} from the same run")
    ax[0].set_xlabel("time [s]")
    ax[0].set_ylabel("head above the orifice [cm]")
    ax[0].set_xlim(0, max(r["t"][-1] for r in runs) * 1.02)
    ax[0].set_ylim(0, 100 * main["h0"] * 1.05)
    ax[0].legend(fontsize=10)
    # (b) jet speed vs sqrt(2 g (H - z)) on the planes 1.5 d to 2.5 d below the plate
    vmax = max(np.nanmax(r["analysis"]["v_th_lag"]) for r in runs) * 1.08
    xx = np.linspace(0.5, vmax, 10)
    ax[1].plot(xx, xx, color="#000000", lw=1.2, label="Bernoulli, Cv = 1")
    ax[1].plot(xx, 0.98 * xx, color="#000000", lw=0.8, ls="--", label="sharp-edged orifice, Cv = 0.98")
    for r in runs:
        fine = r is not main
        t = np.asarray(r["t"])
        k = (t >= r["analysis"]["t_skip"]) & np.isfinite(np.asarray(r["v_jet_t"], float))
        ax[1].plot(np.asarray(r["analysis"]["v_th_lag"])[k], np.asarray(r["v_jet_t"])[k], "^" if fine else "o", ms=3.5 if fine else 4,
                   color="#00AAAA" if fine else "#0000FF", mfc="none" if fine else "#0000FF",
                   label=f"LBM, {r['d_over_dx']} cells across")
    ax[1].set_xlabel("ideal jet speed sqrt(2 g (H - z)) [m/s]")
    ax[1].set_ylabel("simulated jet speed [m/s]")
    vmin = min(np.nanmin(r["analysis"]["v_th_lag"]) for r in runs) * 0.9
    ax[1].set_xlim(vmin, vmax)
    ax[1].set_ylim(vmin, vmax)
    ax[1].legend(fontsize=10)
    for k, a in enumerate(ax):
        a.text(-0.12, 1.02, "ab"[k], transform=a.transAxes, fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"torricelli.{ext}", dpi=200)
    plt.close(fig)


def gpu_state() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"unavailable ({e})"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dx", type=float, nargs="+", default=[5e-3], help="lattice spacings in metres (default: 0.005)")
    ap.add_argument("--h0", type=float, default=0.25)
    ap.add_argument("--h1", type=float, default=0.04)
    ap.add_argument("--t-max", type=float, default=6.0)
    ap.add_argument("--sample", type=float, default=0.01, help="measurement interval [s]")
    ap.add_argument("--t-skip", type=float, default=0.3, help="start-up time left out of the analysis [s]")
    ap.add_argument("--fit", type=float, nargs=2, default=[0.06, 0.22], help="head range of the analysis [m]")
    ap.add_argument("--smagorinsky", type=float, default=0.1)
    ap.add_argument("--u-lat", type=float, default=U_LAT_JET, help="lattice velocity of the jet at the initial head")
    ap.add_argument("--backend", default=None)
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    runs_dir = args.out / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    def log(s):
        print(s, flush=True)

    run_files = {dx: runs_dir / f"drain_dx{dx * 1e4:.0f}e-4m.json" for dx in args.dx}
    if not args.plot_only:
        for dx, f in run_files.items():
            if f.exists() and not args.force:
                log(f"{f.name} exists, skipped (--force reruns it)")
                continue
            before = {"gpu": gpu_state(), "load_average": list(os.getloadavg())}
            r = run_drain(dx, args.h0, args.h1, args, log)
            r["machine"] = {"before": before, "after": {"gpu": gpu_state(), "load_average": list(os.getloadavg())}}
            log(f"   machine before {before}, after {r['machine']['after']}")
            f.write_text(json.dumps(r))
    runs = [json.loads(p.read_text()) for p in run_files.values()]
    for r in runs:
        r["analysis"] = a = analyse(r, args.t_skip, *args.fit)
        log(f"d/dx={r['d_over_dx']}: Cv {a['Cv_mean']:.4f} (std {a['Cv_std']:.4f}, sem {a['Cv_sem']:.4f}; no transit lag {a['Cv_no_transit_lag']:.4f}), Cd {a['Cd_mean']:.4f} (std "
            f"{a['Cd_std']:.4f}), bore flux / Q {a['Q_bore_over_Q']:.4f}, sqrt(h) slope {a['sqrt_h_slope_sim']:.5f} vs "
            f"{a['sqrt_h_slope_pred_from_Cd']:.5f} from Cd ({100 * a['slope_rel_dev']:+.2f} %), R^2 {a['sqrt_h_fit_r2']:.5f}, "
            f"h(t) max dev {1e3 * a['h_pred_max_abs_dev_m']:.1f} mm, RTF {r['rtf_physics']:.2f}")
        for b in a["bins"]:
            log(f"   h {100 * b['h']:.1f} cm: v_jet {b['v_jet']:.3f} vs sqrt(2g(H-z)) {b['sqrt_2gh_loc']:.3f}, Cv {b['Cv']:.4f} "
                f"(std {b['Cv_std']:.4f}), Q {1e3 * b['Q']:.3f} L/s, Cd {b['Cd']:.4f} (std {b['Cd_std']:.4f}), {b['samples']} samples")
    if not runs:
        return 0
    metrics = {
        "setup": {"orifice_side_m": D, "tank_side_m": W, "A_over_a": A_TANK / A_ORIF, "plate": "one cell",
                  "plate_bottom_height_m": Z_P, "head_reference": "plate mid-plane", "h0_m": args.h0, "h1_m": args.h1,
                  "u_lat_jet_initial": args.u_lat, "smagorinsky": args.smagorinsky, "collision": "trt", "ports": "none",
                  "cv_planes_below_plate_in_d": list(PLATEAU), "t_skip_s": args.t_skip, "fit_h_range_m": args.fit,
                  "reference": "Cv about 0.98 (Lienhard and Lienhard 1984, ASME J. Fluids Eng. 106:13-17), textbooks 0.97 "
                               "to 0.99; Cd 0.60 to 0.62 for a sharp-edged thin-plate orifice (textbook value)"},
        "runs": [{k: v for k, v in r.items() if k != "ratio_profile_rows"} for r in runs],
    }
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    make_figure(metrics, args.out)
    log(f"wrote {args.out / 'metrics.json'} and torricelli.png/.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
