#!/usr/bin/env python
"""Stage 1 check: free standing wave in a periodic 2-D slice (no wavemaker, no absorbing layer) against the linear dispersion
relation omega^2 = g k tanh(k h): isolates the dispersion of the free-surface LBM from the wavemaker and the analysis.

    python examples/n_boat/standing_wave.py --dx 0.01 --wavelength 1.35 --amp 0.005
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.lbm import LBMSimulation, lattice_units  # noqa: E402
from src.marine.lbm_tools import Probes  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dx", type=float, default=0.01)
ap.add_argument("--wavelength", type=float, default=1.35)
ap.add_argument("--depth", type=float, default=0.9)
ap.add_argument("--amp", type=float, default=0.005)
ap.add_argument("--c-lat", type=float, default=0.05)
ap.add_argument("--periods", type=float, default=6)
ap.add_argument("--smagorinsky", type=float, default=0.1)
ap.add_argument("--no-shyd", action="store_true")
a = ap.parse_args()
g = 9.81
k = 2 * math.pi / a.wavelength
om = math.sqrt(g * k * math.tanh(k * a.depth))
c = om / k
dt = a.c_lat * a.dx / c
u = lattice_units(a.dx, dt=dt, u_char=c, warn=False)
nx = int(round(a.wavelength / a.dx))
Lx = nx * a.dx
sim = LBMSimulation((0, 0, 0), (Lx, 4 * a.dx, a.depth + 0.1), units=u, smagorinsky=a.smagorinsky, periodic=(True, True, False))
if a.no_shyd:
    sim._s.surface_hydrostatic = False
xc = (np.arange(nx) + 0.5) * a.dx
eta = a.amp * np.cos(k * xc)
zc = (np.arange(sim.shape[2]) + 0.5) * a.dx
phi = np.clip((a.depth + eta[:, None] - (zc[None, :] - 0.5 * a.dx)) / a.dx, 0, 1)
phi = np.broadcast_to(phi[:, None, :], sim.shape).copy()
sim.set_fluid(phi=phi)
pr = Probes(sim._s, [0, nx // 2], 0)
T = 2 * math.pi / om
nstep = 4
ts, es = [], []
h0 = a.depth
while sim.time < a.periods * T:
    sim.step(nstep)
    sim._s.synchronize()
    ts.append(sim.time)
    es.append(pr.read() - h0)
t = np.array(ts); e = np.array(es)[:, 0] - np.array(es)[:, 1]
# period from zero crossings of the difference of the two probes (antinodes of opposite sign)
z = np.where((e[:-1] > 0) & (e[1:] <= 0))[0]
tz = t[z] + (t[z + 1] - t[z]) * e[z] / (e[z] - e[z + 1])
Tm = float(np.mean(np.diff(tz))) if len(tz) > 1 else float("nan")
pk = [np.abs(e[(t >= i * T) & (t < (i + 1) * T)]).max() / 2 for i in range(int(a.periods))]
r = {"dx": a.dx, "c_lat": a.c_lat, "wavelength": a.wavelength, "amp": a.amp, "T_theory": T, "T_lbm": Tm, "T_err_rel": Tm / T - 1,
     "omega2_ratio": (T / Tm) ** 2, "amp_per_period": pk, "surface_hydrostatic": not a.no_shyd}
print(json.dumps(r, indent=1))
out = Path(__file__).resolve().parent / "results" / "standing_wave"
out.mkdir(parents=True, exist_ok=True)
(out / f"L{a.wavelength:g}_dx{a.dx:g}_a{a.amp:g}{'_noshyd' if a.no_shyd else ''}.json").write_text(json.dumps(r, indent=1))
