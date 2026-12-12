#!/usr/bin/env python
"""Stage 3: Wigley hull (Journee 1992, Delft report 0909) in regular head waves on the free-surface LBM, free in heave and
pitch (as in the experiments: "the model was free to carry out heave and pitch motions only"), at zero speed (his Table 10)
or towed at a Froude number (Table 8, the model not free to surge).

The 3 m models are scaled to L = 1 m (Froude similarity: lambda / L, Fn, zeta_a / L kept; the viscous scale effect on the
motions is small). Tank in proportion to the Delft No. 1 tank (4.22 m wide, 2.5 m deep for the 3 m model): 1.41 m wide,
0.83 m deep. The lattice sees the hull as slabs of boxes (staircase); the force is the pressure integrated over the exact
hull surface.

    python examples/n_boat/wigley.py --lam 1.25 --dx 0.01                # zero speed
    python examples/n_boat/wigley.py --lam 1.25 --fn 0.2 --dx 0.01       # towed at Fn = 0.2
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
from src.marine import waves  # noqa: E402
from src.marine.coupling import FloatingBody  # noqa: E402
from src.marine.hull import Wigley  # noqa: E402
from src.marine.lbm_tools import WallPressure  # noqa: E402
from src.marine.rigid import RigidBody, rotvec  # noqa: E402
from src.marine.tank import TankSettings, WaveTank  # noqa: E402

OUT = Path(__file__).resolve().parent / "results" / "wigley"
RHO, G = 1000.0, 9.81
EXP = Path(__file__).resolve().parent / "data" / "journee1992"


def capytaine_added(hull_name, L, omega):
    p = Path(__file__).resolve().parent / "results" / "capytaine" / f"wigley{hull_name}_L{L:g}_Fn0.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    om = np.array(d["omega"])
    A = np.array(d["A"])
    return float(np.interp(omega, om, A[:, 0, 0])), float(np.interp(omega, om, A[:, 1, 1]))


def build(args):
    hull = Wigley.model(args.model, L=args.L, freeboard_ratio=args.freeboard)
    hs = hull.hydrostatics()
    lam = args.lam * hull.L
    k = 2 * math.pi / lam
    om = math.sqrt(G * k * math.tanh(k * args.depth))
    T = 2 * math.pi / om
    U = args.fn * math.sqrt(G * hull.L)
    piston_x = 0.15
    if U == 0:
        x_body = piston_x + args.up_lambda * lam
        length = x_body + 0.5 * hull.L + args.down_lambda * lam + 2.0 * lam
    else:
        # the model runs towards the paddle (head waves); it starts at x_start and stops one wavelength off the paddle
        run = U * args.duration
        x_body = piston_x + args.up_lambda * lam + run
        length = x_body + 0.5 * hull.L + 0.5 * lam + 2.0 * lam
    c_rel = om / k + U
    s = TankSettings(depth=args.depth, length=length, air=args.air, width=args.width, dx=args.dx, period=T, height=2 * args.zeta_a,
                     c_lat=args.c_lat * (om / k) / c_rel, zone=2.0 * lam, zone_gamma=math.pi * om, piston_x=piston_x,
                     smagorinsky=args.smagorinsky, refine=args.refine)
    m = RHO * hs["V"]
    Iyy = m * hull.kyy ** 2
    I = np.diag([m * (0.35 * hull.B) ** 2 + m * (0.3 * hull.d) ** 2, Iyy, Iyy])
    # body frame: x forward, the bow towards the paddle (-x world): yaw 180 deg
    R0 = rotvec(np.array([0.0, 0.0, math.pi]))
    x0 = np.array([x_body, 0.5 * args.width, args.depth - hull.d + hull.KG])
    om_e = om + k * U
    Aest = capytaine_added(args.model, args.L, om_e) if args.added is None else tuple(args.added)
    if Aest is None:
        Aest = (m, Iyy)
    A = np.diag([0, 0, Aest[0], 0, Aest[1], 0])
    body = RigidBody(m, I, hull.boxes(args.dx), x0, R0, dof=(0, 0, 1, 0, 1, 0), added_mass=A)
    s.init_exclude = body.box_arrays()
    s.extra_obstacles = body.box_arrays()
    tank = WaveTank(s)
    P, N, Ar = hull.surface(nx=int(round(hull.L / (0.5 * args.dx))), nz=max(8, int(round(hull.d / (0.5 * args.dx)))),
                            nzf=max(4, int(round(hull.freeboard / (0.5 * args.dx)))))
    wpres = WallPressure(tank.eng, P, N, Ar, RHO, tank.units.pressure_scale)
    fb = FloatingBody(tank, body, wpres)
    if U > 0:
        fb.v_prescribed = np.array([-U, 0.0, 0.0])
    info = dict(lam=lam, k=k, omega=om, T=T, U=U, omega_e=om_e, T_e=2 * math.pi / om_e, x_body=x_body, mass=m, Iyy=Iyy, A_soding=Aest,
                hydro=hs, boxes=len(body.parts), surface_points=len(Ar))
    return tank, fb, hull, info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="III")
    ap.add_argument("--L", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=1.25, help="wavelength / L")
    ap.add_argument("--zeta-a", type=float, default=0.0067, help="wave amplitude [m] (Journee: 2 cm on 3 m)")
    ap.add_argument("--fn", type=float, default=0.0)
    ap.add_argument("--dx", type=float, default=0.01)
    ap.add_argument("--depth", type=float, default=0.83)
    ap.add_argument("--width", type=float, default=1.41)
    ap.add_argument("--air", type=float, default=0.12)
    ap.add_argument("--freeboard", type=float, default=1.0, help="freeboard / draught")
    ap.add_argument("--c-lat", type=float, default=0.05)
    ap.add_argument("--smagorinsky", type=float, default=0.17)
    ap.add_argument("--up-lambda", type=float, default=2.0)
    ap.add_argument("--down-lambda", type=float, default=1.0)
    ap.add_argument("--duration", type=float, default=14.0)
    ap.add_argument("--added", type=float, nargs=2, default=None)
    ap.add_argument("--refine", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args(argv)
    tank, fb, hull, info = build(args)
    s = tank.s
    lam = info["lam"]
    xa = s.piston_x + 0.75 * lam
    xs = [xa, xa + 0.1 * lam, xa + 0.25 * lam]
    probes = tank.probes(xs)
    xs_cell = (np.array([int(round(x / s.dx - 0.5)) for x in xs]) + 0.5) * s.dx
    h0 = probes.read()
    print(json.dumps({**{k: v for k, v in info.items() if k != "hydro"}, **tank.info()}, default=float), flush=True)
    rec = {k: [] for k in ("t", "x", "z", "pitch", "Fz", "My", "eta")}
    z_eq = s.depth - hull.d + hull.KG
    t0 = time.perf_counter()
    body = fb.body
    while tank.t < args.duration - 1e-12:
        fb.step()
        rec["t"].append(tank.t); rec["x"].append(body.x[0]); rec["z"].append(body.x[2] - z_eq)
        # pitch: rotation about world y (bow down positive for a bow pointing to -x: take the body x axis' z component)
        ex = body.R[:, 0]
        rec["pitch"].append(math.atan2(-ex[2], -ex[0]))
        rec["Fz"].append(fb.F[2]); rec["My"].append(fb.T[1])
        rec["eta"].append(probes.read() - h0)
        if len(rec["t"]) % 250 == 0:
            el = time.perf_counter() - t0
            print(f"t = {tank.t:6.2f} s  wall {el:7.1f} s ({tank.t / el:.3f}x)  heave {1e3 * rec['z'][-1]:+6.2f} mm  pitch {math.degrees(rec['pitch'][-1]):+6.3f} deg  x {body.x[0]:.3f}", flush=True)
    wall = time.perf_counter() - t0
    out = OUT / (f"{args.model}_L{args.L:g}_lam{args.lam:g}_Fn{args.fn:g}_dx{args.dx:g}" + ("_refine" if args.refine else "") + (f"_{args.tag}" if args.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    arr = {k: np.array(v) for k, v in rec.items()}
    np.savez_compressed(out / "record.npz", **arr)
    t = arr["t"]
    om, k, U = info["omega"], info["k"], info["U"]
    om_e = info["omega_e"]
    cg = 0.5 * om / k * (1 + 2 * k * s.depth / math.sinh(2 * k * s.depth))
    # windows: incident at the probes before reflections from the hull return from the paddle; motions at the end
    E = arr["eta"].T
    t_probe = s.ramp_periods * info["T"] + (xa - s.piston_x) / cg
    w_inc = (t > t_probe + 3 * info["T"]) & (t < t_probe + 9 * info["T"])
    mf = waves.mansard_funke(E[:, w_inc], xs_cell, k, om, t[w_inc])
    Te = info["T_e"]
    nwin = int(args.window_periods if hasattr(args, "window_periods") else 6)
    w = t > t[-1] - nwin * Te
    za = waves.harmonic_amplitudes(arr["z"][w], om_e, t[w], 1)[0]
    ta = waves.harmonic_amplitudes(arr["pitch"][w], om_e, t[w], 1)[0]
    A_inc = mf[0]
    res = {"case": out.name, "info": info, "tank": tank.info(), "wall_s": wall, "rough_rtf": args.duration / wall,
           "A_incident": A_inc, "K_R_probes": mf[2], "incident_window": [float(t[w_inc][0]), float(t[w_inc][-1])],
           "motion_window": [float(t[w][0]), float(t[w][-1])], "heave_rao": za / A_inc, "pitch_rao_journee": ta * hull.L / (2 * math.pi * A_inc),
           "mean_heave_mm": float(arr["z"][w].mean() * 1e3), "mean_pitch_deg": float(np.degrees(arr["pitch"][w].mean()))}
    (out / "result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k_: v for k_, v in res.items() if k_ not in ("info", "tank")}, indent=1, default=float))


if __name__ == "__main__":
    main()
