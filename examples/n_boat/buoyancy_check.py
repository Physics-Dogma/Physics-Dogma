#!/usr/bin/env python
"""Stage 2 check: hydrostatic force on a box held still in calm water, as a function of its draft (sub-cell positions).

The box is a moving obstacle of the engine at rest. Archimedes: F_z = rho g B W (z_s - z_b) with the free-surface level z_s
measured away from the box. With the half-way bounce-back the wall sits on the cell faces and the force jumps by one
cell layer when the bottom crosses a cell centre; with the interpolated bounce-back (``--ibb``) the force should follow
the draft continuously. Also a heeled box (roll angle) for the restoring moment rho g I_wp theta (small angles, about the
centre of the waterplane).

    python examples/n_boat/buoyancy_check.py --dx 0.005
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.lbm import Obstacle  # noqa: E402
from src.marine.lbm_tools import Probes, WallPressure, box_surface_points  # noqa: E402
from src.marine.rigid import BoxPart  # noqa: E402
from src.marine.tank import TankSettings, WaveTank  # noqa: E402

G = 9.81
RHO = 1000.0


def run(dx, draft, ibb, theta=0.0, B=0.3, D=0.1, depth=0.4, settle=3.0):
    s = TankSettings(depth=depth, length=1.2, air=0.12, dx=dx, period=1.0, height=0.0, wavemaker=False, zone=0.3, zone_gamma=10.0)
    W = s.ny * dx
    zc = depth - draft + 0.5 * D  # box centre: bottom at depth - draft (on the level before the box displaces water)
    R = np.array([[math.cos(theta), 0, math.sin(theta)], [0, 1, 0], [-math.sin(theta), 0, math.cos(theta)]])
    box = Obstacle(center=(0.6, 0.5 * W, zc), half_extents=(0.5 * B, 0.5 * W + 0.5, 0.5 * D), rotation=R)
    s.init_exclude = [box]
    s.extra_obstacles = [box]
    tank = WaveTank(s)
    tank.eng.ibb = 1 if ibb else 0
    pr = Probes(tank.eng, [int(0.15 / dx), int(1.05 / dx)], 0)
    part = BoxPart(center=np.zeros(3), half=np.array([0.5 * B, 0.5 * W + 0.5, 0.5 * D]))
    pts, nrm, area = box_surface_points([part], 0.5 * dx, y_clip=(-0.5 * W, 0.5 * W))
    wpres = WallPressure(tank.eng, pts, nrm, area, RHO, tank.units.pressure_scale)
    F, M, Fs, Ms = [], [], [], []
    xc = np.array([0.6, 0.5 * W, zc])
    while tank.t < settle:
        tank.step()
        F.append(tank.lbm.obstacle_forces[0].copy())
        M.append(tank.lbm.obstacle_torques[0].copy())
        if tank.t > settle - 1.0:
            f_, t_ = wpres.compute(xc, R, np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3))
            Fs.append(f_); Ms.append(t_)
    n = max(1, int(1.0 / tank.dt_ctrl))
    Fz = float(np.mean(np.array(F)[-n:, 2]))
    My = float(np.mean(np.array(M)[-n:, 1]))
    Fz_sim = float(np.mean(np.array(Fs)[:, 2]))
    My_sim = float(np.mean(np.array(Ms)[:, 1]))
    zs = float(pr.read().mean())
    z_b = zc - 0.5 * D
    # submerged area of the (heeled) section below the level zs (exact polygon clip)
    Wd = W  # the box spans the periodic slice
    corners = np.array([[-B / 2, -D / 2], [B / 2, -D / 2], [B / 2, D / 2], [-B / 2, D / 2]])
    c, sn = math.cos(theta), math.sin(theta)
    P = np.array([[0.6 + c * p[0] + sn * p[1], zc - sn * p[0] + c * p[1]] for p in corners])
    A, cxs = _clip_area(P, zs)
    Fz_th = RHO * G * A * Wd
    My_th = -(cxs - 0.6) * Fz_th  # moment of the buoyancy about the box centre, y component of r x F
    return {"dx": dx, "draft_nominal": draft, "theta_deg": math.degrees(theta), "ibb": ibb, "z_level": zs, "Fz": Fz, "Fz_archimedes": Fz_th,
            "Fz_err_rel": Fz / Fz_th - 1, "Fz_sim": Fz_sim, "Fz_sim_err_rel": Fz_sim / Fz_th - 1, "My_sim": My_sim, "My": My, "My_archimedes": My_th,
            "x_buoyancy_centre": cxs, "x_box": 0.6, "submerged_area": A}


def _clip_area(P, zs):
    """Area and centroid x of polygon P below z = zs (Sutherland-Hodgman against one half plane)."""
    out = []
    n = len(P)
    for i in range(n):
        a, b = P[i], P[(i + 1) % n]
        ina, inb = a[1] <= zs, b[1] <= zs
        if ina:
            out.append(a)
        if ina != inb:
            t = (zs - a[1]) / (b[1] - a[1])
            out.append(a + t * (b - a))
    if len(out) < 3:
        return 0.0, 0.0
    Q = np.array(out)
    x, y = Q[:, 0], Q[:, 1]
    cr = x * np.roll(y, -1) - np.roll(x, -1) * y
    A = 0.5 * cr.sum()
    cxs = ((x + np.roll(x, -1)) * cr).sum() / (6 * A)
    return abs(A), cxs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dx", type=float, default=0.005)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--theta", type=float, default=0.0, help="heel angle [deg]")
    a = ap.parse_args()
    out = []
    for ibb in (False,):
        for j in range(a.n):
            d = 0.05 + j * a.dx / a.n
            r = run(a.dx, d, ibb, math.radians(a.theta))
            print(json.dumps({k: r[k] for k in ("ibb", "draft_nominal", "theta_deg", "z_level", "Fz", "Fz_archimedes", "Fz_err_rel", "Fz_sim", "Fz_sim_err_rel", "My", "My_sim", "My_archimedes",
                                                "x_buoyancy_centre")}), flush=True)
            out.append(r)
    p = Path(__file__).resolve().parent / "results" / "buoyancy"
    p.mkdir(parents=True, exist_ok=True)
    (p / f"buoyancy_dx{a.dx:g}_theta{a.theta:g}.json").write_text(json.dumps(out, indent=1))
