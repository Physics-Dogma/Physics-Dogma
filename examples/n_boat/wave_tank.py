#!/usr/bin/env python
"""Stage 1: numerical wave tank on the free-surface LBM (piston wavemaker, absorbing layer), validated against wave theory.

A 2-D tank (periodic slice in y) of the depth of Jung et al. (2006): h = 0.9 m. The piston follows the Biesel transfer
function; the absorbing layer is the forcing zone of Peric & Abdel-Maksoud (2016, 2018). Measured: incident wave height
and wavelength (least-squares fit of incident and reflected waves to a line of probes), the reflection coefficient by
Goda & Suzuki (1976, two probes) and Mansard & Funke (1980, three probes), and the second-harmonic content.

    python examples/n_boat/wave_tank.py --period 0.93 --height 0.027 --dx 0.005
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

from src.marine import waves  # noqa: E402
from src.marine.tank import TankSettings, WaveTank  # noqa: E402

OUT = Path(__file__).resolve().parent / "results" / "wave_tank"


def fit_line(E: np.ndarray, xs: np.ndarray, t: np.ndarray, omega: float, k0: float):
    """Fit eta(x, t) = Re[(A e^{-ikx} + B e^{ikx}) e^{i w t}] to the probe records E (P, T) with k free.
    Returns (k, |A|, |B|, relative residual)."""
    C = np.array([waves._complex_amp(e, omega, t) for e in E])

    def solve(k):
        M = np.stack([np.exp(-1j * k * xs), np.exp(1j * k * xs)], axis=1)
        Z, *_ = np.linalg.lstsq(M, C, rcond=None)
        return float(np.linalg.norm(M @ Z - C) / np.linalg.norm(C)), Z

    ks = np.linspace(0.8 * k0, 1.2 * k0, 801)
    r = [solve(k)[0] for k in ks]
    j = int(np.argmin(r))
    lo, hi = ks[max(j - 1, 0)], ks[min(j + 1, len(ks) - 1)]
    for _ in range(60):  # golden section
        a = lo + 0.382 * (hi - lo)
        b = lo + 0.618 * (hi - lo)
        if solve(a)[0] < solve(b)[0]:
            hi = b
        else:
            lo = a
    k = 0.5 * (lo + hi)
    res, Z = solve(k)
    return k, abs(Z[0]), abs(Z[1]), res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--period", type=float, default=0.93)
    ap.add_argument("--height", type=float, default=0.027)
    ap.add_argument("--depth", type=float, default=0.9)
    ap.add_argument("--dx", type=float, default=0.01)
    ap.add_argument("--c-lat", type=float, default=0.05)
    ap.add_argument("--zone-lambda", type=float, default=2.0, help="absorbing layer thickness in wavelengths")
    ap.add_argument("--gamma-factor", type=float, default=math.pi, help="forcing strength gamma / omega")
    ap.add_argument("--work-lambda", type=float, default=3.0, help="working section length in wavelengths")
    ap.add_argument("--periods", type=float, default=None, help="simulated time in wave periods")
    ap.add_argument("--second-order", action="store_true")
    ap.add_argument("--smagorinsky", type=float, default=0.1)
    ap.add_argument("--tag", default="")
    args = ap.parse_args(argv)

    om = 2 * math.pi / args.period
    k = waves.wavenumber(om, args.depth)
    L = 2 * math.pi / k
    piston_x = 0.15
    length = piston_x + args.work_lambda * L + args.zone_lambda * L
    s = TankSettings(depth=args.depth, length=length, dx=args.dx, period=args.period, height=args.height, c_lat=args.c_lat,
                     zone=args.zone_lambda * L, zone_gamma=args.gamma_factor * om, piston_x=piston_x,
                     second_order=args.second_order, smagorinsky=args.smagorinsky)
    tank = WaveTank(s)
    info = tank.info()
    cg = 0.5 * tank.c * (1 + 2 * k * args.depth / math.sinh(2 * k * args.depth))
    info["cg"] = cg
    # probes: a line over 1.5 wavelengths from 1 wavelength off the paddle; Goda-Suzuki pair and Mansard-Funke triple in it
    x0 = piston_x + 1.0 * L
    xs_line = x0 + np.arange(0, 31) * (L / 20.0)
    xs_gs = np.array([x0, x0 + 0.25 * L])
    xs_mf = np.array([x0, x0 + 0.1 * L, x0 + 0.25 * L])
    xs_all = np.concatenate([xs_line, xs_gs, xs_mf])
    pr = tank.probes(xs_all)
    xs_cell = (np.array([int(np.clip(round(x / s.dx - 0.5), 0, tank.nx - 1)) for x in xs_all]) + 0.5) * s.dx
    # time: the front reaches the end of the working section and the reflection from the layer comes back, + 10 periods
    x_zone = length - s.zone
    t_steady = s.ramp_periods * args.period + (x_zone - piston_x) / cg + (x_zone - x0) / cg
    T_end = args.periods * args.period if args.periods else t_steady + 10 * args.period
    print(json.dumps(info, indent=1), flush=True)
    print(f"steady from {t_steady:.2f} s, run to {T_end:.2f} s", flush=True)
    ts, E, F = [], [], []
    h0 = pr.read()
    m0 = tank.lbm.total_mass()
    t0 = time.perf_counter()
    while tank.t < T_end - 1e-12:
        tank.step()
        ts.append(tank.t)
        E.append(pr.read() - h0)
        F.append(float(tank.lbm.obstacle_forces[0, 0]) if s.wavemaker else 0.0)
        if len(ts) % 500 == 0:
            el = time.perf_counter() - t0
            print(f"t = {tank.t:6.2f} s  wall {el:6.1f} s  ({tank.t / el:.3f} x real time)  eta(x0) = {E[-1][0] * 1e3:+.2f} mm", flush=True)
    wall = time.perf_counter() - t0
    t = np.array(ts)
    E = np.array(E).T
    out = OUT / (f"T{args.period:g}_H{args.height:g}_dx{args.dx:g}" + (f"_{args.tag}" if args.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "probes.npz", t=t, eta=E.astype(np.float32), x=xs_cell, F_paddle=np.array(F))
    # analysis window: whole periods at the end
    nper = int((T_end - t_steady) / args.period)
    nper = max(2, min(nper, 10))
    w = t >= (T_end - nper * args.period)
    nl = len(xs_line)
    kf, aI, aR, res = fit_line(E[:nl, w], xs_cell[:nl], t[w], om, k)
    gs = waves.goda_suzuki(E[nl, w], E[nl + 1, w], xs_cell[nl + 1] - xs_cell[nl], k, om, t[w])
    mf = waves.mansard_funke(E[nl + 2:nl + 5, w], xs_cell[nl + 2:nl + 5], k, om, t[w])
    harm = np.array([waves.harmonic_amplitudes(e, om, t[w], 3) for e in E[:nl, w]])
    H_line = 2 * harm[:, 0]
    a2_theory = waves.stokes2_second_amplitude(args.height, k, args.depth)
    res_d = {
        "case": out.name, **info,
        "t_end": T_end, "window_periods": nper, "wall_time_s": wall, "rough_rtf": T_end / wall,
        "H_target": args.height, "H_incident_fit": 2 * aI, "H_error_rel": 2 * aI / args.height - 1,
        "L_theory": L, "L_fit": 2 * math.pi / kf, "L_error_rel": (2 * math.pi / kf) / L - 1, "fit_residual": res,
        "KR_fit": aR / aI,
        "goda_suzuki": {"H_I": 2 * gs[0], "K_R": gs[2]},
        "mansard_funke": {"H_I": 2 * mf[0], "K_R": mf[2], "residual": mf[3]},
        "H_first_harmonic_along_line": {"x": xs_cell[:nl].tolist(), "H": H_line.tolist()},
        "second_harmonic_amp_mean": float(harm[:, 1].mean()), "second_harmonic_amp_stokes2_bound": a2_theory,
        "mass_rel_change": tank.lbm.total_mass() / m0 - 1,
    }
    (out / "result.json").write_text(json.dumps(res_d, indent=1))
    print(json.dumps({k_: res_d[k_] for k_ in ("H_incident_fit", "H_error_rel", "L_fit", "L_error_rel", "KR_fit", "goda_suzuki",
                                             "mansard_funke", "second_harmonic_amp_mean", "second_harmonic_amp_stokes2_bound",
                                             "fit_residual", "mass_rel_change", "rough_rtf")}, indent=1))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 1, figsize=(9, 6))
        ax[0].plot(t, E[nl] * 1e3, label=f"x = {xs_cell[nl]:.2f} m")
        ax[0].axvspan(t[w][0], t[w][-1], color="0.9")
        ax[0].set_xlabel("t [s]"); ax[0].set_ylabel("eta [mm]"); ax[0].legend()
        ax[1].plot(xs_cell[:nl], H_line * 1e3, "o-", label="LBM, first harmonic")
        ax[1].axhline(args.height * 1e3, color="k", ls="--", label="target (Biesel)")
        ax[1].set_xlabel("x [m]"); ax[1].set_ylabel("H [mm]"); ax[1].legend()
        fig.tight_layout(); fig.savefig(out / "probes.png", dpi=110)
    except Exception as e:  # pragma: no cover
        print("plot failed:", e)


if __name__ == "__main__":
    main()
