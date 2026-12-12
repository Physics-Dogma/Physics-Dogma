#!/usr/bin/env python
"""Video of the LBM wind-tunnel flow around a PX4 vehicle (the flow behind the airframe tables of src/aero).

Same tunnel, grid and Reynolds number as ``scripts/flight/build_aero_tables.py``; the flow starts impulsively
(with the usual inflow ramp) and the frames show it developing: the speed in the side view (x-z plane through
the body origin) and the top view (x-y plane through the body origin), and the streamwise vorticity in a
cross-section behind the body (tip vortices of the wing).

    python scripts/flight/render_wind_tunnel_flow.py rc_cessna --alpha 8
    python scripts/flight/render_wind_tunnel_flow.py x500 --psi 0 --theta 0
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import build_aero_tables as bat  # noqa: E402
from src.aero.wind_tunnel import (WindTunnel, aircraft_direction, link_geometry, load_vehicle_parts,  # noqa: E402
                                  reference_point_lattice, tunnel_rotation, voxelize)
from src.utils.video_io import RGBVideoWriter  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("vehicle", choices=["rc_cessna", "x500"])
    p.add_argument("--alpha", type=float, default=8.0, help="rc_cessna: angle of attack [deg]")
    p.add_argument("--beta", type=float, default=0.0, help="rc_cessna: sideslip [deg]")
    p.add_argument("--psi", type=float, default=0.0, help="x500: wind azimuth [deg]")
    p.add_argument("--theta", type=float, default=0.0, help="x500: wind elevation [deg]")
    p.add_argument("--travels", type=float, default=4.0, help="flow time in body lengths")
    p.add_argument("--frames", type=int, default=120)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    v = args.vehicle
    cfg = bat.CFG[v]
    parts = load_vehicle_parts(v)
    if v == "rc_cessna":
        d = aircraft_direction(math.radians(args.alpha), math.radians(args.beta))
        label = f"RC Cessna, angle of attack {args.alpha:g} deg, sideslip {args.beta:g} deg"
        lref = bat.cessna_geometry(parts)[0]["c"]
        tag = f"a{args.alpha:g}_b{args.beta:g}"
    else:
        d = bat.x500_direction(args.psi, args.theta)
        label = f"x500 frame, wind azimuth {args.psi:g} deg, elevation {args.theta:g} deg"
        lref = bat.x500_refs(parts)["L"]
        tag = f"psi{args.psi:g}_th{args.theta:g}"
    dx, U = cfg["dx"], cfg["U"]
    shape = tuple(int(round(s / dx)) for s in cfg["domain"])
    re = U * lref / bat.NU_AIR
    nu_lat = bat.U_LAT * (lref / dx) / re
    travel = cfg["travel"] / dx / bat.U_LAT
    R = tunnel_rotation(d)
    labels = [cfg["labels"].get(q.name, 8) for q in parts]
    tunnel = WindTunnel(shape, nu_lat=nu_lat, u_lat=bat.U_LAT, ramp_steps=int(0.8 * travel))
    vox = voxelize(parts, R, cfg["origin"], dx, shape, labels=labels)
    tunnel.set_body(vox.part, reference_point_lattice(cfg["origin"], dx),
                    links=link_geometry(parts, R, cfg["origin"], dx, vox.part))
    solid = vox.part > 0
    ext = np.argwhere(solid)
    lo, hi = ext.min(axis=0), ext.max(axis=0)
    oj = int(round(0.5 * (lo[1] + hi[1])))                       # side view: through the middle of the body
    ok = int(np.argmax(solid.sum(axis=(0, 1))))                  # top view: the height with the most solid (wing)
    x_cut = min(int(hi[0]) + max(2, int(0.05 / dx)), shape[0] - 2)  # just behind the body
    m = int(0.35 / dx)                                           # margin of the cropped views [cells]
    xs = slice(max(int(lo[0]) - m, 0), min(int(hi[0]) + 3 * m, shape[0]))
    ys = slice(max(int(lo[1]) - m, 0), min(int(hi[1]) + m + 1, shape[1]))
    zs = slice(max(int(lo[2]) - m, 0), min(int(hi[2]) + m + 1, shape[2]))
    dt_phys = dx * bat.U_LAT / U
    n_steps = int(args.travels * travel)
    every = max(1, n_steps // args.frames)
    out = Path(args.out) if args.out else ROOT / "results" / "validation" / "aero" / f"flow_{v}_{tag}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"{v}: lattice {shape} ({np.prod(shape) / 1e6:.1f} M cells), dx {1e3 * dx:g} mm, Re {re:.3g}, "
          f"{n_steps} steps, a frame every {every} steps ({1e3 * every * dt_phys:.2f} ms)", flush=True)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    L_mm = lambda n: n * dx * 1e3  # noqa: E731
    sp_max = 1.6
    writer = RGBVideoWriter(out, fps=24)
    t0 = time.time()
    for f in range(args.frames + 1):
        if f:
            tunnel.step(every)
        _, u = tunnel.macroscopic()
        speed = np.linalg.norm(u, axis=-1) / bat.U_LAT
        speed[solid] = np.nan
        uc = u[x_cut - 1:x_cut + 2]  # vorticity in the cross-section behind the body (tunnel axes: x wind)
        wx = (np.gradient(uc[1, :, :, 2], axis=0) - np.gradient(uc[1, :, :, 1], axis=1)) * U / bat.U_LAT / dx
        wx[solid[x_cut]] = np.nan
        fig = plt.figure(figsize=(16, 9), dpi=100)
        gs = fig.add_gridspec(2, 2, width_ratios=[1.9, 1.0], left=0.05, right=0.97, top=0.9, bottom=0.08,
                              wspace=0.12, hspace=0.3)
        axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])]
        box = lambda a, b: [L_mm(a.start), L_mm(a.stop), L_mm(b.start), L_mm(b.stop)]  # noqa: E731
        for ax, fld, sol, e, title in (
                (axs[0], speed[xs, oj, zs].T, solid[xs, oj, zs].T, box(xs, zs), "side view, speed / wind speed"),
                (axs[1], speed[xs, ys, ok].T, solid[xs, ys, ok].T, box(xs, ys), "top view at the wing, speed / wind speed")):
            im = ax.imshow(fld, origin="lower", extent=e, cmap="Blues", vmin=0.0, vmax=sp_max, interpolation="bilinear")
            ax.imshow(np.where(sol, 1.0, np.nan), origin="lower", extent=e, cmap="Greys", vmin=0, vmax=1.2)
            ax.axvline(L_mm(x_cut), color="0.5", lw=0.8, ls=":")
            ax.set_title(title, loc="left", fontsize=12)
            ax.set_xlabel("along the wind [mm]")
            ax.set_ylabel("height [mm]" if "side" in title else "across [mm]")
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
        w_lim = 1.5 * U / lref
        e = box(ys, zs)
        im2 = axs[2].imshow(wx[ys, zs].T, origin="lower", extent=e, cmap="RdBu_r", vmin=-w_lim, vmax=w_lim,
                            interpolation="bilinear")
        axs[2].imshow(np.where(solid[x_cut][ys, zs].T, 1.0, np.nan), origin="lower", extent=e, cmap="Greys", vmin=0,
                      vmax=1.2)
        axs[2].set_title("behind the body (dotted line), vorticity along the wind [1/s]", loc="left", fontsize=12)
        axs[2].set_xlabel("across [mm]")
        axs[2].set_ylabel("height [mm]")
        for side in ("top", "right"):
            axs[2].spines[side].set_visible(False)
        fig.colorbar(im2, ax=axs[2], fraction=0.046, pad=0.08, orientation="horizontal")
        fig.suptitle(f"LBM wind tunnel: {label}, wind {U:g} m/s, Re {re:.2g}, t = {1e3 * f * every * dt_phys:6.1f} ms",
                     x=0.01, ha="left", fontsize=13)
        fig.canvas.draw()
        writer.write(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
        plt.close(fig)
        if f % 20 == 0:
            print(f"  frame {f}/{args.frames}  {time.time() - t0:.0f} s", flush=True)
    writer.close()
    print(f"video -> {out} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
