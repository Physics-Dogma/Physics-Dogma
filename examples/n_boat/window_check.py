#!/usr/bin/env python
"""Check of the boat-following window (src/marine/window.py) without a boat: the window moves with a point at speed U along
-x (head seas) through the incident wave lambda = 1.25 m, a = 20 mm of boat.py; the elevation at probes in the window's
working area against linear theory (amplitude, phase), with and without moving.

    python examples/n_boat/window_check.py --U 0.6 --duration 6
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
from src.marine.tank import TankSettings  # noqa: E402
from src.marine.window import WindowTank  # noqa: E402
from src.marine import waves as wv  # noqa: E402

G = 9.81


def column_height(eng, i, j):
    fl = eng._flags.numpy().reshape(eng.NZ, eng.NY, eng.NX)[:, j + 1, i + 1]
    m = eng._mass.numpy().reshape(eng.NZ, eng.NY, eng.NX)[:, j + 1, i + 1]
    r = eng._rho.numpy().reshape(eng.NZ, eng.NY, eng.NX)[:, j + 1, i + 1]
    fill = np.where(fl & 1, 1.0, np.where(fl & 2, m / np.maximum(r, 1e-6), 0.0))
    return float(fill[1:-1].sum() * eng._dx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dx", type=float, default=0.0125)
    ap.add_argument("--U", type=float, default=0.6)
    ap.add_argument("--duration", type=float, default=6.0)
    ap.add_argument("--Lx", type=float, default=4.0)
    ap.add_argument("--Ly", type=float, default=3.0)
    ap.add_argument("--zone", type=float, default=0.8)
    ap.add_argument("--jiggle", action="store_true")
    ap.add_argument("--omega2-ratio", type=float, default=0.9719,
                    help="the lattice's own dispersion, omega_lat^2 / (g k tanh kh) from standing_wave.py at this dx and wavelength "
                         "(0.9719 at dx 12.5 mm, lambda 1.25 m); the zones impose the wave with the lattice's wavenumber; 1: linear theory")
    a = ap.parse_args()
    lam, amp, depth = 1.25, 0.020, 0.5
    k = 2 * math.pi / lam
    om = math.sqrt(G * k * math.tanh(k * depth))
    c_rel = om / k + a.U
    s = TankSettings(depth=depth, length=a.Lx, air=0.13, width=a.Ly, dx=a.dx, period=2 * math.pi / om, height=2 * amp,
                     c_lat=0.05 * (om / k) / c_rel, wavemaker=False, smagorinsky=0.17)
    k_lat = k
    for _ in range(50):   # omega^2 = r g k tanh(k h): the wavenumber the lattice carries at the paddle frequency
        f_ = a.omega2_ratio * G * k_lat * math.tanh(k_lat * depth) - om * om
        k_lat -= f_ / (a.omega2_ratio * G * (math.tanh(k_lat * depth) + k_lat * depth / math.cosh(k_lat * depth) ** 2))
    waves = [(amp, om, k_lat, 0.0, -k_lat * 0.15)]
    k = k_lat
    x0 = np.array([5.4, 3.4])
    tank = WindowTank(s, waves, x0 - 0.5 * np.array([a.Lx, a.Ly]), a.zone, math.pi * om)
    eng = tank.eng
    rec = []
    t0 = time.perf_counter()
    nprint = max(1, int(round(0.05 / tank.dt_ctrl)))
    n = 0
    while tank.t < a.duration:
        target = x0 + np.array([-a.U * tank.t, 0.0])
        if a.jiggle:   # shift test: the window moves 4 cells forth and back every 0.1 s (the probes stay)
            target = x0 + np.array([(0.06 if int(tank.t / 0.1) % 2 else 0.0), 0.0])
        tank.follow(target)
        tank.step()
        n += 1
        if n % nprint == 0:
            # probes at the target point and 0.5 m ahead / behind of it (world)
            hs = []
            for dxp in (-0.5, 0.0, 0.5):
                p = target + np.array([dxp, 0.0])
                i = int((p[0] - eng._lo[0]) / eng._dx)
                j = int((p[1] - eng._lo[1]) / eng._dx)
                hs.append(column_height(eng, i, j) - depth)
            rec.append([tank.t] + hs + [target[0]])
    r = np.array(rec)
    wall = time.perf_counter() - t0
    t = r[:, 0]
    w = t > 2.0
    out = {"U": a.U, "dx": a.dx, "k_lattice": k_lat, "omega2_ratio": a.omega2_ratio, "cells": tank.nx * tank.ny * tank.nz, "shifts": tank.window.shifts, "wall_s": wall,
           "rough_rtf": a.duration / wall, "probes": []}
    for c, dxp in enumerate((-0.5, 0.0, 0.5)):
        xp = r[:, 4] + dxp
        th = k * xp - om * t - k * 0.15
        lin = amp * np.cos(th)
        # amplitude and phase error against the incident wave (least squares on cos/sin of the theory's phase)
        M = np.stack([np.cos(th[w]), np.sin(th[w]), np.ones(w.sum())], 1)
        co, *_ = np.linalg.lstsq(M, r[w, 1 + c], rcond=None)
        out["probes"].append({"offset": dxp, "amp_ratio": float(math.hypot(co[0], co[1]) / amp), "phase_deg": float(math.degrees(math.atan2(co[1], co[0]))),
                              "mean_mm": float(1e3 * co[2]), "rms_err_mm": float(1e3 * np.sqrt(np.mean((r[w, 1 + c] - lin[w]) ** 2)))})
    o = HERE / "results" / "window"
    o.mkdir(parents=True, exist_ok=True)
    (o / (f"check_U{a.U:g}_dx{a.dx:g}_r{a.omega2_ratio:g}" + ("_jiggle" if a.jiggle else "") + ".json")).write_text(json.dumps(out, indent=1))
    np.save(o / (f"check_U{a.U:g}_dx{a.dx:g}_r{a.omega2_ratio:g}" + ("_jiggle" if a.jiggle else "") + ".npy"), r)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
