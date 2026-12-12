#!/usr/bin/env python
"""LBM captive runs on the WAM-V 16 demihulls (full scale, sea water), for the reduced model's hull cross-flow drag
(src/marine/wamv_rom.py) and its check. The project's free-surface LBM (D3Q19, TRT, Smagorinsky LES, wall-stress wall model
with Spalding's law: the full-scale Reynolds number, no Froude-scaled model), a square basin with absorbing layers on all
four sides, water depth ``--depth``. The lattice sees the two round tubes as boxes (staircase); the force is the pressure
integrated over the exact round surface plus the wall law's friction (as in captive.py). Fully captive: the hull is held at
its calm-water floating position (sinkage and trim at these low speeds are negligible) and moved with the prescribed motion.
Bare hull by default; ``--legs`` adds the underwater units of the two VRX engines (engine.dae: the streamlined strut and
the gearcase pod, at the VRX engine positions, immersed 0.51 m below the calm water line; the propellers are left out) to
the lattice and to the surface integration, and their force is recorded separately (per leg), so the hull force with the
legs in place and the legs' own force come out of the same run.

Every case is a captive motion with constant body-frame velocities (u, v, r) (after a linear ramp): the centre of gravity
moves on a circle of radius U / r (a circular motion test) or on a straight line (r = 0).

  spin   rotation about the centre of gravity at yaw rate ``--r`` (the circle test of Sarda et al. 2016 spun the boat at
         0.37 rad/s), optionally with surge ``--u`` (the trial's 0.18 m/s): the yaw moment -> the 2-D cross-flow drag
         coefficient of the demihull section (identification, bare hull)
  sway   pure sway at ``--v`` m/s, no rotation
  tow    oblique towing: surge ``--u`` and sway ``--v`` (drift angle atan(-v / u)), no rotation
  cmt    circular motion test: ``--u``, ``--v``, ``--r`` together (combined drift and yaw)

``--legs --no-hull``: the two legs alone, at their places and immersion, moved as if the hull were there (the open-water
test of an appendage: the hull's flow straightening and wake are then absent).

The cases with forward speed run in a rectangular basin sized from the swept path (``--basin auto``); the cases at u = 0
in the square basin of the first runs (``--size``).

    python examples/n_boat/captive_wamv.py spin --r 0.37 [--legs]
    python examples/n_boat/captive_wamv.py sway --v 0.4 [--legs]
    python examples/n_boat/captive_wamv.py tow --u 1.0 --v 0.14 --legs
    python examples/n_boat/captive_wamv.py cmt --u 1.0 --r 0.15 --legs
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.marine.coupling import FloatingBody  # noqa: E402
from src.marine.lbm_tools import WallPressure  # noqa: E402
from src.marine.rigid import BoxPart, RigidBody, rotvec  # noqa: E402
from src.marine.tank import TankSettings, WaveTank  # noqa: E402
from src.marine.wamv import WamV, engine_leg_parts, half_width, leg_sections  # noqa: E402

G = 9.81
OUT = Path(__file__).resolve().parent / "results" / "wamv" / "captive"


def hull_from_geometry():
    geo = json.loads((OUT.parent / "geometry.json").read_text())["sections"]
    return WamV(x=np.array(geo["x"]), yc=np.array(geo["yc"]), zc=np.array(geo["zc"]), r=np.array(geo["r"]))


def boxes(w: WamV, h: float):
    """Lattice boxes of both tubes in the body frame (origin at the CoG): slabs of length h, layers of height h from the keel
    up to the tube's top (half breadth of the circle at the layer centre)."""
    parts = []
    nx = int(math.ceil((w.x[-1] - w.x[0]) / h))
    hx = (w.x[-1] - w.x[0]) / nx
    for i in range(nx):
        xc = w.x[0] + (i + 0.5) * hx
        y0, z0, r = [float(v) for v in w.section(xc)]
        nz = max(1, int(round(2 * r / h)))
        hz = 2 * r / nz
        for j in range(nz):
            zl = z0 - r + (j + 0.5) * hz
            hb = math.sqrt(max(r * r - (zl - z0) ** 2, 0.0))
            if hb < 0.25 * h:
                continue
            for side in (1.0, -1.0):
                c = np.array([xc - w.LCG, side * y0, zl - w.KG])
                parts.append(BoxPart(center=c, half=np.array([0.505 * hx, hb, 0.505 * hz])))
    return parts


def surface(w: WamV, h: float):
    """Quadrature points, outward normals and areas over both round tubes (full circles: points above the water carry no
    pressure), body frame."""
    nx = int(math.ceil((w.x[-1] - w.x[0]) / (0.5 * h)))
    xe = np.linspace(w.x[0], w.x[-1], nx + 1)
    xs = 0.5 * (xe[1:] + xe[:-1])
    dx = np.diff(xe)
    P, N, A = [], [], []
    for i, x in enumerate(xs):
        y0, z0, r = [float(v) for v in w.section(x)]
        nt = max(16, int(round(2 * math.pi * r / (0.5 * h))))
        t = (np.arange(nt) + 0.5) * 2 * math.pi / nt
        for side in (1.0, -1.0):
            n = np.stack([np.zeros(nt), np.sin(t), -np.cos(t)], 1)
            p = np.stack([np.full(nt, x - w.LCG), side * y0 + r * n[:, 1], z0 + r * n[:, 2] - w.KG], 1)
            P.append(p); N.append(n); A.append(np.full(nt, r * 2 * math.pi / nt * dx[i]))
    return np.concatenate(P), np.concatenate(N), np.concatenate(A)


def leg_geometry(w: WamV, h: float, z_top: float):
    """Lattice boxes and surface quadrature of both engine legs in the body frame (origin at the CoG).
    Boxes: layers of height h from the strut's tip up to ``z_top`` (base_link), each cut into slabs of length h along x whose
    half-width is the section's (strut or pod, whichever is wider there). Surface: horizontal sections every h / 2; every
    section edge cut into pieces of at most h / 2, with its outward horizontal normal and area (edge length times the layer
    height: the exact horizontal projection, so X, Y, N and the roll moment are integrated exactly; the vertical force of
    the sloping tip and the pod's flat top and bottom is not, and is not used). Section edges of one part that lie inside
    the other part (strut inside the pod) are dropped. Returns boxes, (P, N, A), and the leg index (0 port, 1 starboard) of
    every surface point."""
    strut, pod = engine_leg_parts()
    y0 = 0.5 * (strut.bounds[0][1] + strut.bounds[1][1])
    zb = strut.bounds[0][2]
    off = np.array([w.LCG, 0.0, w.KG])
    parts = []
    nz = int(math.ceil((z_top - zb) / h))
    for k in range(nz):
        z = zb + (k + 0.5) * h
        secs = [leg_sections(strut, z), leg_sections(pod, z)]
        segs = [sg for sg in secs if len(sg)]
        if not segs:
            continue
        allp = np.concatenate([sg.reshape(-1, 2) for sg in segs])
        xa, xb = allp[:, 0].min(), allp[:, 0].max()
        nx = max(1, int(round((xb - xa) / h)))
        hx = (xb - xa) / nx
        for i in range(nx):
            xc = xa + (i + 0.5) * hx
            hw = max(half_width(sg, xc, y0) for sg in segs)
            if hw < 0.25 * h:
                continue
            for side in (1.0, -1.0):
                c = np.array([xc, side * y0, z]) - off
                parts.append(BoxPart(center=c, half=np.array([0.505 * hx, hw, 0.505 * h])))
    P, N, A, I = [], [], [], []
    dz = 0.5 * h
    nzs = int(math.ceil((z_top - zb) / dz))
    for k in range(nzs):
        z = zb + (k + 0.5) * dz
        secs = [leg_sections(strut, z), leg_sections(pod, z)]
        for q, sg in enumerate(secs):
            if not len(sg):
                continue
            other = secs[1 - q]
            cen = sg.reshape(-1, 2).mean(0)
            for a_, b_ in sg:
                L = float(np.hypot(*(b_ - a_)))
                if L < 1e-9:
                    continue
                n_ = max(1, int(math.ceil(L / (0.5 * h))))
                tt = (np.arange(n_) + 0.5) / n_
                mids = a_[None] + tt[:, None] * (b_ - a_)[None]
                t_ = (b_ - a_) / L
                nrm = np.array([t_[1], -t_[0]])
                if (nrm * (mids.mean(0) - cen)).sum() < 0:
                    nrm = -nrm
                for mp in mids:
                    if len(other) and abs(mp[1] - y0) < half_width(other, mp[0], y0) - 1e-6:
                        continue                   # inside the other part
                    for side, leg in ((1.0, 0), (-1.0, 1)):
                        P.append(np.array([mp[0], side * mp[1], z]) - off)
                        N.append(np.array([nrm[0], side * nrm[1], 0.0]))
                        A.append(L / n_ * dz)
                        I.append(leg)
    return parts, (np.array(P), np.array(N), np.array(A)), np.array(I)


class SplitPressure:
    """Surface integration over hull and legs as separate WallPressure objects (the same lattice): the body's force is the
    sum; the parts are kept (body frame) for the record. The wall-point acceleration in the pressure extrapolation is that of
    the steady captive motion (w x v at the CoG plus the centripetal term), which body.a (zero for a fully held body) lacks."""

    def __init__(self, hull, legs, leg_idx):
        self.hull, self.legs, self.leg_idx = hull, legs, leg_idx
        self.P = hull.P + (legs.P if legs is not None else 0)
        self.F_friction = np.zeros(3)
        self.parts = {}

    def compute(self, x_c, R, v, w, a_lin, a_ang, g=(0.0, 0.0, -9.81)):
        a_lin = np.cross(w, v)
        Fh, Th = self.hull.compute(x_c, R, v, w, a_lin, a_ang, g)
        F, T = Fh.copy(), Th.copy()
        self.F_friction = self.hull.F_friction.copy()
        self.parts = {"hull": (R.T @ Fh, R.T @ Th)}
        if self.legs is not None:
            Fl, Tl = self.legs.compute(x_c, R, v, w, a_lin, a_ang, g)
            F += Fl
            T += Tl
            self.F_friction += self.legs.F_friction
            # per leg (pressure and friction per point again, body frame)
            lg = self.legs
            nb = lg.nrm_b
            dF = -(lg.p * lg.area)[:, None] * nb
            if lg.friction:
                uf = lg._uout.numpy().astype(np.float64) * lg.vscale
                rb = lg.pts_b
                vb = R.T @ v + np.cross(R.T @ w, rb)
                rel = uf @ R - vb
                rel -= (rel * nb).sum(1, keepdims=True) * nb
                ut = np.linalg.norm(rel, axis=1)
                dF = dF + (lg.tau_w * lg.area / np.maximum(ut, 1e-12))[:, None] * rel
            for k in (0, 1):
                m = self.leg_idx == k
                self.parts[f"leg{k}"] = (dF[m].sum(0), np.cross(lg.pts_b[m], dF[m]).sum(0))
        return F, T


def make(a, x0, y0, psi0=0.0):
    w = hull_from_geometry()
    rho = w.rho
    ts = TankSettings(depth=a.depth, length=a.length, air=a.air, width=a.width, dx=a.dx, period=1.5, height=0.0, wavemaker=False,
                      zone=a.zone, zone_left=a.zone, zone_side=a.zone, zone_gamma=a.gamma, c_lat=0.05, smagorinsky=0.17)
    parts = [] if a.no_hull else boxes(w, a.dx)
    legs = None
    if a.legs:
        lparts, legs, leg_idx = leg_geometry(w, a.dx, w.z_wl + 0.25)
        parts = parts + lparts
    I = np.diag(w.inertia)
    body = RigidBody(w.mass, I, parts, np.array([x0, y0, a.depth - w.z_wl + w.KG]), rotvec(np.array([0.0, 0.0, psi0])), dof=(0, 0, 0, 0, 0, 0),
                     added_mass=np.diag([0.05 * w.mass, 75.0, 430.0, 480.0, 450.0, 85.0]))   # Capytaine A_inf (capytaine_wamv.json)
    ts.init_exclude = body.box_arrays()
    ts.extra_obstacles = body.box_arrays()
    tank = WaveTank(ts)
    # the engine's lattice units take the water as RHO_LATTICE = 1; the physical density enters through the pressure scale
    tank.eng.wall_model = 1
    P, N, Ar = surface(w, a.dx)
    if a.no_hull:      # the legs alone (open-water test of the appendage): no hull surface either (zero-area dummy point)
        P, N, Ar = P[:1], N[:1], np.zeros(1)
    wps = []
    for (P_, N_, A_) in [(P, N, Ar)] + ([legs] if legs is not None else []):
        wq = WallPressure(tank.eng, P_, N_, A_, rho, tank.units.pressure_scale)
        wq.friction = True
        wq.vscale = tank.units.velocity_scale
        wps.append(wq)
    wpres = SplitPressure(wps[0], wps[1] if legs is not None else None, leg_idx if legs is not None else None)
    fb = FloatingBody(tank, body, wpres)
    fb.implicit = False   # fully captive (prescribed motion; the implicit step of coupling.py prescribes no rotation)
    return w, tank, body, fb, len(parts)


def path(a, dt=0.01):
    """CoG path and heading of the prescribed motion (body-frame u, v, r with the linear ramp) from (0, 0, 0), and the
    corners of the vessel's footprint (bow 2.5 m, stern of the engines -2.8 m, half beam 1.25 m, base_link) over it."""
    t = np.arange(0.0, a.duration + dt, dt)
    ramp = np.minimum(1.0, t / a.ramp)
    psi = np.cumsum(a.r * ramp) * dt
    c, s_ = np.cos(psi), np.sin(psi)
    x = np.cumsum((c * a.u - s_ * a.v) * ramp) * dt
    y = np.cumsum((s_ * a.u + c * a.v) * ramp) * dt
    corners = np.array([[2.5, 1.25], [2.5, -1.25], [-2.8, 1.25], [-2.8, -1.25]]) - np.array([-0.233, 0.0])
    X = x[:, None] + c[:, None] * corners[None, :, 0] - s_[:, None] * corners[None, :, 1]
    Y = y[:, None] + s_[:, None] * corners[None, :, 0] + c[:, None] * corners[None, :, 1]
    return x, y, psi, X, Y


def run(a):
    if a.case == "spin":
        a.v = 0.0
    elif a.case == "sway":
        a.u = a.r = 0.0
    elif a.case == "tow":
        a.r = 0.0
    if a.basin == "auto":
        # rectangular basin around the swept footprint, the mean course along x: margin and absorbing layer on all sides
        a0 = argparse.Namespace(**vars(a))
        _, _, psi, X, Y = path(a0)
        # start heading: the chord of the path along x
        chord = math.atan2(float(Y.mean(1)[-1] - Y.mean(1)[0]), float(X.mean(1)[-1] - X.mean(1)[0]))
        psi0 = -chord if abs(a.u) + abs(a.v) > 0.3 else 0.0
        c0, s0 = math.cos(psi0), math.sin(psi0)
        Xr, Yr = c0 * X - s0 * Y, s0 * X + c0 * Y
        pad = a.zone + a.margin
        a.length = float(Xr.max() - Xr.min()) + 2 * pad
        a.width = float(Yr.max() - Yr.min()) + 2 * pad
        x0 = pad - float(Xr.min())
        y0 = pad - float(Yr.min())
    else:
        a.length = a.width = a.size
        c = 0.5 * a.size
        x0, y0, psi0 = c, c, 0.0
        if a.case == "sway":
            y0 = c - 0.5 * a.v * a.duration          # the boat moves +y (to port) through the middle of the basin
    w, tank, body, fb, nb = make(a, x0, y0, psi0)
    print(f"cells {tank.nx}x{tank.ny}x{tank.nz} = {tank.nx * tank.ny * tank.nz / 1e6:.2f} M, boxes {nb}, surface points {fb.wpres.P}, "
          f"dt {tank.units.dt:.2e} s", flush=True)
    t0 = time.perf_counter()
    rec = []
    while tank.t < a.duration:
        ramp = min(1.0, tank.t / a.ramp)          # linear ramp (as the first runs)
        fb.w_prescribed = np.array([0.0, 0.0, a.r * ramp])
        fb.v_prescribed = body.R @ np.array([a.u * ramp, a.v * ramp, 0.0])
        fb.step()
        Fb = body.R.T @ fb.F
        Tb = body.R.T @ fb.T
        Ff = body.R.T @ fb.wpres.F_friction
        row = [tank.t, Fb[0], Fb[1], Fb[2], Tb[0], Tb[1], Tb[2], Ff[0], Ff[1], body.x[2], body.w[2],
               math.atan2(body.R[1, 0], body.R[0, 0]), body.x[0], body.x[1]]
        for k in ("hull", "leg0", "leg1"):
            Fk, Tk = fb.wpres.parts.get(k, (np.zeros(3), np.zeros(3)))
            row += [Fk[0], Fk[1], Tk[0], Tk[2]]
        rec.append(row)
        if len(rec) % 100 == 0:
            extra = ""
            if "leg0" in fb.wpres.parts:
                extra = f"  legs Y {fb.wpres.parts['leg0'][0][1]:+.1f} {fb.wpres.parts['leg1'][0][1]:+.1f}"
            print(f"t {tank.t:.2f}  X {Fb[0]:+.1f}  Y {Fb[1]:+.1f}  N {Tb[2]:+.1f}{extra}  pos {body.x[0]:.2f} {body.x[1]:.2f}  "
                  f"wall {time.perf_counter() - t0:.0f} s", flush=True)
    r = np.array(rec)
    sel = (r[:, 0] >= a.t_avg[0]) & (r[:, 0] <= a.t_avg[1])
    cols = {"X": 1, "Y": 2, "K": 4, "N": 6}
    res = {"case": a.case, "dx": a.dx, "depth": a.depth, "length": a.length, "width": a.width, "u": a.u, "v": a.v, "r": a.r,
           "t_avg": a.t_avg, "ramp": a.ramp, "gamma": a.gamma, "legs": bool(a.legs), "no_hull": bool(a.no_hull),
           "cells": int(tank.nx * tank.ny * tank.nz), "boxes": nb, "wall_s": time.perf_counter() - t0, "rho": w.rho,
           "X_friction": float(r[sel, 7].mean()), "Y_friction": float(r[sel, 8].mean()),
           "hull": ("no hull: the two VRX engine legs alone (strut and pod, no propeller)" if a.no_hull else
                    "demihulls (VRX mesh sections)" + (" with the two VRX engine legs (strut and pod, no propeller)" if a.legs else ", no thruster legs"))}
    for k, i in cols.items():
        res[k] = float(r[sel, i].mean())
        res[k + "_std"] = float(r[sel, i].std())
    for j, k in enumerate(("hull", "leg0", "leg1")):
        b = 14 + 4 * j
        if k != "hull" and not a.legs:
            continue
        res[k] = {"X": float(r[sel, b].mean()), "Y": float(r[sel, b + 1].mean()), "K": float(r[sel, b + 2].mean()),
                  "N": float(r[sel, b + 3].mean()), "Y_std": float(r[sel, b + 1].std()), "N_std": float(r[sel, b + 3].std())}
    OUT.mkdir(parents=True, exist_ok=True)
    if a.case == "spin" and a.u == 0:
        mot = f"r{a.r:g}"
    elif a.case == "sway":
        mot = f"v{a.v:g}"
    else:
        mot = f"u{a.u:g}_v{a.v:g}_r{a.r:g}"
    stem = f"{a.case}_{mot}_dx{a.dx:g}" + ("_legsonly" if a.no_hull else "_legs" if a.legs else "") + (f"_{a.tag}" if a.tag else "")
    np.save(OUT / f"{stem}.npy", r)
    (OUT / f"{stem}.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=["spin", "sway", "tow", "cmt"])
    ap.add_argument("--u", type=float, default=0.0)
    ap.add_argument("--r", type=float, default=0.37)
    ap.add_argument("--v", type=float, default=0.4)
    ap.add_argument("--legs", action="store_true", help="the two VRX engine legs (strut and pod) in the lattice")
    ap.add_argument("--no-hull", action="store_true", help="with --legs: the legs alone at their positions (open-water test)")
    ap.add_argument("--basin", choices=["square", "auto"], default=None, help="default: square at u = 0, auto otherwise")
    ap.add_argument("--margin", type=float, default=0.6, help="auto basin: water between the swept footprint and the layer [m]")
    ap.add_argument("--dx", type=float, default=0.025)
    ap.add_argument("--depth", type=float, default=1.0)
    ap.add_argument("--air", type=float, default=0.40)
    ap.add_argument("--size", type=float, default=7.5, help="square basin side [m]")
    ap.add_argument("--zone", type=float, default=0.8)
    ap.add_argument("--gamma", type=float, default=4.0, help="absorbing layer source coefficient [1/s]")
    ap.add_argument("--duration", type=float, default=7.0)
    ap.add_argument("--ramp", type=float, default=1.0)
    ap.add_argument("--t-avg", type=float, nargs=2, default=(3.0, 7.0))
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.basin is None:
        a.basin = "auto" if a.u != 0 else "square"
    run(a)
