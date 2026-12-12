#!/usr/bin/env python
"""Stage 2: floating rectangular box (barge) on the free-surface LBM, two-way coupled as a rigid body.

The box of Jung, Chang & Jo (2006, J. Eng. Mech. 132, 190; data as reproduced by Ren et al. / the OpenFOAM study of
Bath, see research.md): breadth B = 0.3 m, height D = 0.1 m, length 0.9 m (the width of their 2-D tank), draft 0.05 m,
mass 13.5 kg, roll inertia 0.236 kg m^2 about the centre of gravity, which lies at the still-water level; water depth
0.9 m. Here a 2-D slice (periodic in y) of the tank holds a slice of the box: mass and inertia per metre of length.

Cases:
  decay   free decay (no waves) of the chosen degrees of freedom from an initial offset
  waves   regular waves from the piston; the response amplitude against the incident wave (Mansard & Funke probes
          between the paddle and the box)

    python examples/n_boat/floating_box.py decay --mode roll_hinged --roll0 15 --dx 0.005
    python examples/n_boat/floating_box.py decay --mode heave --heave0 0.01
    python examples/n_boat/floating_box.py waves --mode roll_hinged --period 0.93 --height 0.016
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
from src.marine.lbm_tools import WallPressure, box_surface_points  # noqa: E402
from src.marine.rigid import BoxPart, RigidBody, rotvec  # noqa: E402
from src.marine.tank import TankSettings, WaveTank  # noqa: E402

OUT = Path(__file__).resolve().parent / "results" / "floating_box"
RHO = 1000.0
JUNG = dict(B=0.3, D=0.1, Lb=0.9, draft=0.05, mass=13.5, I_roll=0.236, depth=0.9, kg=0.05)
MODES = {  # dof mask: x, y, z, rot x, rot y, rot z (the box's long axis is y: roll is the rotation about y)
    "roll_hinged": (0, 0, 0, 0, 1, 0),
    "heave": (0, 0, 1, 0, 0, 0),
    "free3": (1, 0, 1, 0, 1, 0),
}


def build(args, wave: bool):
    J = dict(JUNG)
    om = 2 * math.pi / args.period
    k = waves.wavenumber(om, J["depth"])
    L = 2 * math.pi / k
    piston_x = 0.15
    if wave:
        x_body = piston_x + args.up_lambda * L
        length = x_body + args.down_lambda * L + 2.0 * L
        zone = 2.0 * L
    else:
        zone = 1.5 * L  # absorbing layers at both ends (Peric & Abdel-Maksoud: C_R ~ 1-2 % for 1.5 wavelengths)
        x_body = zone + args.decay_gap
        length = 2.0 * x_body
    s = TankSettings(depth=J["depth"], length=length, air=args.air, dx=args.dx, period=args.period, height=args.height,
                     c_lat=args.c_lat, zone=zone, zone_gamma=math.pi * om, piston_x=piston_x, wavemaker=wave,
                     smagorinsky=args.smagorinsky, zone_left=0.0 if wave else zone, n_c=args.n_c)
    # the box starts in its equilibrium (draft 0.05 m) displaced by the initial offset; the cells it covers start dry
    W = s.ny * s.dx
    per_m = W / J["Lb"]
    m = J["mass"] * per_m
    I = J["I_roll"] * per_m
    part = BoxPart(center=np.array([0.0, 0.0, J["D"] / 2 - J["kg"]]), half=np.array([J["B"] / 2, W / 2 + 0.5, J["D"] / 2]))
    z_cg = J["depth"] - J["draft"] + J["kg"]
    x0 = np.array([x_body, 0.5 * W, z_cg])
    if args.case == "decay":
        x0[2] += args.heave0
    R0 = rotvec(np.array([0.0, math.radians(args.roll0 if args.case == "decay" else 0.0), 0.0]))
    A = np.diag(args.added) if args.added is not None else np.zeros(6)
    body = RigidBody(m, np.diag([I, I, I]), [part], x0, R0, dof=MODES[args.mode], added_mass=A)
    s.init_exclude = body.boxes()
    s.extra_obstacles = body.boxes()
    tank = WaveTank(s)
    pts, nrm, area = box_surface_points([part], 0.5 * s.dx, y_clip=(-0.5 * W, 0.5 * W))
    wpres = WallPressure(tank.eng, pts, nrm, area, RHO, tank.units.pressure_scale)
    if args.wm:  # wall-stress wall model in the lattice and its skin friction in the force (stage 4)
        tank.eng.wall_model = 1
        wpres.friction = True
        wpres.vscale = tank.units.velocity_scale
    return tank, body, wpres, dict(om=om, k=k, L=L, x_body=x_body, per_m=per_m, mass=m, I=I, W=W)


def run(args):
    wave = args.case == "waves"
    tank, body, wpres, g = build(args, wave)
    s = tank.s
    probes = None
    if wave:
        L = g["L"]
        xa = s.piston_x + 1.0 * L
        xs = [xa, xa + 0.1 * L, xa + 0.25 * L]
        probes = tank.probes(xs)
        xs_cell = (np.array([int(round(x / s.dx - 0.5)) for x in xs]) + 0.5) * s.dx
        h0 = probes.read()
    rec = {k: [] for k in ("t", "x", "z", "roll", "Fx", "Fz", "My", "eta")}
    T_end = args.duration
    t0 = time.perf_counter()
    F = np.zeros(3)
    T = np.zeros(3)
    fb = FloatingBody(tank, body, wpres)
    fb.implicit = args.coupling == "implicit"
    fb.ref_len = 0.15
    iters = []
    while tank.t < T_end - 1e-12:
        fb.step()
        F, T = fb.F, fb.T
        iters.append(fb.iters)
        rec["t"].append(tank.t)
        rec["x"].append(body.x[0])
        rec["z"].append(body.x[2])
        rec["roll"].append(math.atan2(body.R[0, 2], body.R[2, 2]))
        rec["Fx"].append(F[0]); rec["Fz"].append(F[2]); rec["My"].append(T[1])
        rec["eta"].append((probes.read() - h0).tolist() if probes is not None else [])
        if len(rec["t"]) % 500 == 0:
            el = time.perf_counter() - t0
            print(f"t = {tank.t:6.2f} s  wall {el:6.1f} s  roll {math.degrees(rec['roll'][-1]):+7.3f} deg  z {1e3 * (body.x[2] - (JUNG['depth'] - JUNG['draft'] + JUNG['kg'])):+7.3f} mm  x {1e3 * (body.x[0] - g['x_body']):+.2f} mm", flush=True)
    wall = time.perf_counter() - t0
    out = OUT / (f"{args.case}_{args.mode}_dx{args.dx:g}" + (f"_T{args.period:g}_H{args.height:g}" if wave else f"_r{args.roll0:g}_z{args.heave0:g}")
                 + ("_implicit" if args.coupling == "implicit" else "") + (f"_{args.tag}" if args.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    arr = {k: np.array(v) for k, v in rec.items()}
    np.savez_compressed(out / "record.npz", **arr)
    res = {"case": out.name, "tank": tank.info(), "mass_per_slice": g["mass"], "I_per_slice": g["I"], "slice_width": g["W"],
           "wall_s": wall, "rough_rtf": T_end / wall, "added_mass_soding": args.added, "coupling": args.coupling,
           "mean_iterations": float(np.mean(iters)) if iters else 0.0}
    t = arr["t"]
    if args.case == "decay":
        sig = arr["roll"] if args.mode == "roll_hinged" else arr["z"] - (JUNG["depth"] - JUNG["draft"] + JUNG["kg"])
        res.update(decay_analysis(t, sig))
    else:
        om, k = g["om"], g["k"]
        Tw = args.period
        t_a, t_b = args.window
        w = (t >= t_a) & (t <= t_b)
        E = np.array(rec["eta"]).T
        mf = waves.mansard_funke(E[:, w], xs_cell, k, om, t[w])
        A = mf[0]
        roll_amp = waves.harmonic_amplitudes(arr["roll"][w], om, t[w], 1)[0]
        heave_amp = waves.harmonic_amplitudes(arr["z"][w], om, t[w], 1)[0]
        sway_amp = waves.harmonic_amplitudes(arr["x"][w], om, t[w], 1)[0]
        res.update({"period": Tw, "omega": om, "k": k, "A_incident": A, "H_incident": 2 * A, "K_R_upstream": mf[2], "window": [t_a, t_b],
                    "roll_amp_deg": math.degrees(roll_amp), "RAO_roll_phi_over_kA": roll_amp / (k * A), "RAO_heave": heave_amp / A,
                    "RAO_sway": sway_amp / A, "omega_over_omegaN_jung": om / 6.78})
    (out / "result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k_: v for k_, v in res.items() if k_ != "tank"}, indent=1, default=float))
    return res


def decay_analysis(t, sig):
    """Natural period from the zero up-crossings; damping from the logarithmic decrement of successive peaks
    (the linear equivalent damping ratio zeta = delta / sqrt(4 pi^2 + delta^2) of each pair)."""
    s = sig - np.mean(sig[len(sig) // 2:])
    up = np.where((s[:-1] < 0) & (s[1:] >= 0))[0]
    tz = t[up] + (t[up + 1] - t[up]) * (-s[up]) / (s[up + 1] - s[up])
    periods = np.diff(tz)
    # peaks (both signs) by local extrema of |s| between zero crossings
    zc = np.where(np.sign(s[:-1]) != np.sign(s[1:]))[0]
    pk = [(t[0], abs(s[0]))]  # the release (Jung's extinction curve starts at the initial heel)
    for a, b in zip(zc[:-1], zc[1:]):
        j = a + int(np.argmax(np.abs(s[a:b + 1])))
        pk.append((t[j], abs(s[j])))
    pk = np.array(pk)
    zeta = []
    if len(pk) > 2:
        for i in range(len(pk) - 2):  # successive peaks of the same sign: one period apart
            d = math.log(pk[i, 1] / pk[i + 2, 1])
            zeta.append(d / math.sqrt(4 * math.pi ** 2 + d * d))
    # Jung's "relative decrement": loss per swing (half cycle) against the mean amplitude
    swing = []
    for i in range(len(pk) - 1):
        swing.append(((pk[i, 1] + pk[i + 1, 1]) / 2, pk[i, 1] - pk[i + 1, 1]))
    K1 = None
    if len(swing) >= 3:
        sw = np.array(swing)
        sw = sw[sw[:, 0] >= 0.15 * sw[0, 0]]  # swings down to 15 % of the first (2 deg of 15 deg, Jung's range)
        K1 = float(np.polyfit(sw[:, 0], sw[:, 1], 1)[0])
    return {"extinction_slope_K1": K1, "zeta_from_K1": K1 / math.pi if K1 is not None else None, "periods": periods.tolist(), "T_n_mean_first3": float(np.mean(periods[:3])) if len(periods) else None,
            "peaks": pk.tolist(), "zeta_per_cycle": zeta, "zeta_first": zeta[0] if zeta else None,
            "swing_mean_amp_and_loss": swing}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case", choices=["decay", "waves"])
    ap.add_argument("--mode", choices=list(MODES), default="roll_hinged")
    ap.add_argument("--dx", type=float, default=0.005)
    ap.add_argument("--c-lat", type=float, default=0.05)
    ap.add_argument("--air", type=float, default=0.15)
    ap.add_argument("--smagorinsky", type=float, default=0.17)
    ap.add_argument("--period", type=float, default=0.93)
    ap.add_argument("--height", type=float, default=0.016)
    ap.add_argument("--roll0", type=float, default=15.0)
    ap.add_argument("--heave0", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=6.0)
    ap.add_argument("--window", type=float, nargs=2, default=(14.0, 20.0))
    ap.add_argument("--up-lambda", type=float, default=4.0, help="paddle to box in wavelengths")
    ap.add_argument("--down-lambda", type=float, default=2.0, help="box to the absorbing layer in wavelengths")
    ap.add_argument("--added", type=float, nargs=6, default=None, help="Soding added-mass estimate (diagonal, per slice)")
    ap.add_argument("--coupling", choices=["explicit", "implicit"], default="explicit")
    ap.add_argument("--n-c", type=int, default=8, help="lattice steps per control (coupling) step")
    ap.add_argument("--wm", action="store_true", help="wall model on (lattice and force)")
    ap.add_argument("--decay-gap", type=float, default=1.0, help="decay tests: box centre to the absorbing layers [m]")
    ap.add_argument("--tag", default="")
    run(ap.parse_args())
