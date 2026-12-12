#!/usr/bin/env python
"""Rigid Panda pours sand (or gravel) from a cup, or grabs into a pile with its fingers (native MLS-MPM).

Default scene (``--scene pour``): the Panda holds a glass cup of sand between its pads (side grasp),
lifts it off the table, moves it aside and tips it, quickly to 60 degrees and then slowly (about 14
degrees per second) to 125 degrees, about an axis 40 degrees from the finger axis so that the front
corner of the rim is lowest: the top layer avalanches to that corner and falls in a narrow stream that
builds a conical heap on the table at the material's angle of repose. The panel reads the load of
the sand on the gripper (force of the material on the cup, from the MPM grid) next to the weight of
the sand still in the cup. ``--scene grab``: the open fingers are pushed down into a pile, close until
the mean pad force reaches ``--grip-force`` and lift: dry sand is mostly pushed aside and flows off
the pads (cohesionless material cannot be picked up between two flat pads; ``--cohesion`` makes it
moist and clumping).

Engine: MLS-MPM with APIC transfers and Drucker-Prager sand (Klar et al. 2016), C++ / OpenMP
(``src/mpm``). Coupling: the cup plates and the finger links are kinematic oriented boxes set every
10 ms control step with the twist that carries them to their next pose; Coulomb friction ``--mu``.
Resolution by backend (see ``src/grasp/granular_scene.py``): on an NVIDIA GPU (``--backend warp``,
the default there) a 2 mm grid (gravel 2.5 mm), on the CPU a 4 mm grid (gravel 5 mm), so it stays
usable; 8 particles per cell, seeded at random points of their sub-cells. Young's modulus 1/7 of the
preset (sand 0.05 MPa, gravel 0.1 MPa; the explicit time step grows with dx / sqrt(E)); the pour and
the heap come out the same with the preset modulus (``--E 3.5e5``) at 2.9 times the run time. With Klar's Drucker-Prager cone (the presets) a poured pile stands at the set friction
angle (``scripts/mpm_lbm/validate_mpm_repose.py``: sand 33.5 deg for 33, gravel 39 deg for 40, 2 mm grid).

Drawing (display only, the physics is unchanged): every MPM particle stands for a cube of material
(1 mm for a 2 mm grid) and is drawn as several small grains (sand: 0.64 mm mean diameter, gravel: 2.8
mm, a subset of the particles) with random offsets, sizes and colours; ``--no-grains`` draws one bead
per particle.

    python examples/mpm_sand/mpm.py                                # sand poured from a cup
    python examples/mpm_sand/mpm.py --material gravel              # gravel (40 deg friction angle, 5 mm grid)
    python examples/mpm_sand/mpm.py --interactive                  # live window
    python examples/mpm_sand/mpm.py --video                        # states, clips, video_clean.mp4 and video_detailed.mp4
    python examples/mpm_sand/mpm.py --scene grab                   # fingers into a sand pile
    python examples/mpm_sand/mpm.py --backend cpu                  # CPU engine (4 mm grid, softer)
    python examples/mpm_sand/mpm.py --E 3.5e5 --dx 0.003           # preset modulus, finer grid (slower)

Materials: sand (phi 33 deg, rho 1600 kg/m3), gravel (phi 40 deg, rho 1750 kg/m3).
"""

from __future__ import annotations

import argparse

import numpy as np
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # shared helpers in examples/
from _material_common import (action_badge, base_parser, beside_panel, cup_case, cup_options, default_threads, force_axes,
                              run_material, shade_phases)

from src.grasp.granular_scene import SCENES, GranularSettings, GranularSim
from src.rendering.scene_renderer import FreeCamera

G = 9.81


def make_sim(args) -> GranularSim:
    s = GranularSettings(scene=args.scene, material=args.material, E=args.E, dx=args.dx, ppc=args.ppc, mu=args.mu,
                         cohesion=args.cohesion, threads=args.threads or default_threads(),
                         backend=args.backend, grains=args.grains, integrator=args.integrator,
                         arm=args.arm, arm_dt=args.arm_dt,
                       cup=args.cup, grip_force=args.cup_grip_force, rigid_contact=args.rigid_contact,
                       **cup_options(args))
    if args.cfl is not None:
        s.cfl = args.cfl
    if args.max_dt is not None:
        s.max_dt = args.max_dt
    if args.pour_angle is not None:
        s.pour_angle_deg = args.pour_angle
    if args.fill_height is not None:
        s.fill_height = args.fill_height
    if args.grip_force is not None:
        s.grip_force = args.grip_force
    return GranularSim(s)


def camera(sim) -> FreeCamera:
    if sim.settings.scene == "pour":
        x, y = sim.settings.cup_xy
        return FreeCamera(lookat=np.array([x + 0.01, y, 0.06]), distance=0.36, azimuth=-112.0, elevation=-24.0)
    x, y = sim.settings.pile_center
    return FreeCamera(lookat=np.array([x, y, 0.04]), distance=0.32, azimuth=-125.0, elevation=-28.0)


def _mod(E: float) -> str:
    return f"{E / 1e6:.3g} MPa"


def rows(sim: GranularSim, frame) -> list:
    from src.rendering.material_rows import particle_rows
    from src.rendering.status_panel import DIM_RGB, Cell, Row

    d = sim.describe()
    action, rgb = action_badge(sim.phase)
    out = [Row("Time", [Cell(f"{sim.t:.2f} s")]),
           Row("Action", [Cell(action, badge=rgb)]),
           Row("Material", [Cell(f"{d['material']} · φ {d['friction_angle_deg']:g}° · ρ {d['density']:g} kg/m³")],
               rule=True),
           Row("Model", [Cell("MLS-MPM, Drucker-Prager")],
               note=f"E {_mod(d['E'])} (preset {_mod(d['E_preset'])}) · dx {1e3 * d['dx']:g} mm"),
           Row("Backend", [Cell(d["backend_label"])])]
    if frame is not None and frame.particles:
        if sim.grains is not None:
            g = sim.grains
            out += [Row(d["material"].capitalize(), [Cell(f"{sim.n_particles:,} MPM particles".replace(",", " ")),
                                                     Cell(f"{len(g):,} grains drawn".replace(",", " "), DIM_RGB,
                                                          font="small")], rule=True),
                    Row("Mass", [Cell(f"{1e3 * sim.mass:.3g} g")])]
        else:
            out += particle_rows(frame.particles[0], mass=sim.mass)
    held = sim.log["held_mass"][-1]
    load = sim.log["load"][-1]
    if sim.settings.scene == "pour":
        out += [Row("Sand in cup", [Cell(f"{1e3 * held:.1f} g"), Cell(f"weight {G * held:.3f} N", DIM_RGB, font="small")],
                    rule=True),
                Row("Load on gripper", [Cell(f"{load:.3f} N"), Cell("vertical, from the MPM grid", DIM_RGB, font="small")])]
    else:
        gl, gr = sim.log["grip_left"][-1], sim.log["grip_right"][-1]
        out += [Row("Grip force", [Cell(f"{0.5 * (gl + gr):.2f} N"),
                                   Cell(f"target {sim.settings.grip_force:.2f} N", DIM_RGB, font="small")], rule=True),
                Row("Jaw gap", [Cell(f"{1e3 * sim.gap:.1f} mm")]),
                Row("Between fingers", [Cell(f"{1e3 * held:.1f} g")]),
                Row("Load on fingers", [Cell(f"{load:.3f} N"), Cell("vertical", DIM_RGB, font="small")])]
    return out


def summary(sim: GranularSim) -> dict:
    L = sim.arrays()
    ph = np.asarray(L["phase"])
    held = L["held_mass"]
    out = {"mass_total_g": 1e3 * sim.mass, "held_mass_final_g": 1e3 * float(held[-1]),
           "held_mass_max_g": 1e3 * float(held.max())}
    if sim.settings.scene == "pour":
        carry = np.isin(ph, ("move",))
        load, W = L["load"][carry], G * held[carry]
        out.update({"load_while_carried_N": float(load.mean()) if carry.any() else 0.0,
                    "weight_in_cup_while_carried_N": float(W.mean()) if carry.any() else 0.0,
                    "load_vs_weight_rel": float(load.mean() / W.mean() - 1.0) if carry.any() and W.mean() > 0 else 0.0})
        X = sim.mpm.positions
        heap = X[X[:, 2] < 0.05]
        if len(heap) > 10:
            from src.mpm.analysis import heap_shape

            c = heap.mean(0)
            r90 = float(np.percentile(np.hypot(heap[:, 0] - c[0], heap[:, 1] - c[1]), 90))
            h99 = float(np.percentile(heap[:, 2], 99))
            sh = heap_shape(heap, sim.dx)
            out.update({"heap_height_mm": 1e3 * sh["height"], "heap_radius_mm": 1e3 * sh["radius"],
                        "heap_repose_deg": sh["angle_deg"], "heap_repose_local_deg": sh["angle_gradient_deg"],
                        "heap_slope_simple_deg": sh["angle_simple_deg"],
                        "heap_height_p99_mm": 1e3 * h99, "heap_radius_p90_mm": 1e3 * r90,
                        "heap_slope_deg": float(np.degrees(np.arctan2(h99, r90)))})
    else:
        sq = ph == "squeeze"
        g = 0.5 * (L["grip_left"] + L["grip_right"])
        out.update({"grip_force_max_N": float(g.max()), "gap_final_mm": 1e3 * float(L["gap"][-1]),
                    "grip_force_reached": bool(g[sq].max() >= sim.settings.grip_force) if sq.any() else False})
    return out


def plot(path, sim: GranularSim) -> None:
    import matplotlib.pyplot as plt

    L = {k: v[1:] for k, v in sim.arrays().items()}  # from the first step on
    t = L["t"]
    d = sim.describe()
    fig, ax = force_axes(2, f"MLS-MPM {d['material']}, {d['scene']}: φ {d['friction_angle_deg']:g}°, "
                            f"E {d['E'] / 1e6:.3g} MPa, dx {1e3 * d['dx']:g} mm")
    a = ax[0]
    a.plot(t, L["load"], color="k", lw=1.6, label="load on gripper (MPM grid)")
    a.plot(t, G * L["held_mass"], color="0.55", lw=1.2, ls="--",
           label="weight of the sand in the cup" if d["scene"] == "pour" else "weight between the fingers")
    if d["scene"] == "grab":
        a.plot(t, 0.5 * (L["grip_left"] + L["grip_right"]), color="k", lw=1.0, ls=":", label="grip force (mean pad)")
    a.set_xlabel("time [s]")
    a.set_ylabel("force [N]")
    a.legend(frameon=False, fontsize=9)
    shade_phases(a, t, L["phase"])
    a = ax[1]
    a.plot(t, 1e3 * L["held_mass"], color="k", lw=1.6)
    a.set_xlabel("time [s]")
    a.set_ylabel("sand in the cup [g]" if d["scene"] == "pour" else "material between the fingers [g]")
    shade_phases(a, t, L["phase"])
    fig.savefig(path, dpi=130)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    p = base_parser("mpm", __doc__, example_file=__file__)
    p.add_argument("--scene", default="pour", choices=SCENES)
    p.add_argument("--material", default="sand", choices=["sand", "gravel"])
    p.add_argument("--dx", type=float, default=None,
                   help="MPM grid spacing [m] (default: Warp sand 0.002, gravel 0.0025; CPU sand 0.004, gravel 0.005)")
    p.add_argument("--E", type=float, default=None, help="Young's modulus [Pa] (default 1/7 of the preset)")
    p.add_argument("--grains", action=argparse.BooleanOptionalAction, default=True,
                   help="draw several small grains per MPM particle (display only; default on)")
    p.add_argument("--ppc", type=int, default=2, help="particles per cell along each axis")
    p.add_argument("--mu", type=float, default=0.5, help="friction of the cup and the fingers on the material")
    p.add_argument("--cohesion", type=float, default=None, help="cohesion [Pa] (default 0: dry)")
    p.add_argument("--pour-angle", type=float, default=None, help="pour scene: final tipping angle [deg] (default 145)")
    p.add_argument("--fill-height", type=float, default=None, help="pour scene: sand depth in the cup [m] (default 0.026)")
    p.add_argument("--grip-force", type=float, default=None, help="grab scene: target mean pad force [N] (default 2)")
    p.add_argument("--integrator", default="explicit", choices=["explicit", "implicit"],
                   help="MPM time integrator: explicit (default; time step from the elastic wave speed) or implicit "
                        "(backward Euler, time step from the material speed; Warp backend only)")
    p.add_argument("--cfl", type=float, default=None, help="CFL number of the MPM time step (default 0.3)")
    p.add_argument("--max-dt", type=float, default=None, help="upper bound of the MPM time step [s] (default 0.001)")
    return p


def main(argv=None):
    p = build_parser()
    args = p.parse_args(argv)
    sim = make_sim(args)
    d = sim.describe()
    case = f"{args.scene}_{args.material}"
    for k, v, dflt in (("E", args.E, None), ("dx", args.dx, None), ("mu", args.mu, 0.5), ("cfl", args.cfl, None),
                       ("maxdt", args.max_dt, None)):
        if v is not None and v != dflt:
            case += f"_{k}{v:g}"
    if args.integrator != "explicit":
        case += f"_{args.integrator}"
    if args.arm == "dynamic":
        case += "_dynarm"
        if args.cup == "floating":
            case += "_floatcup"
        elif args.rigid_contact:
            case += "_rc"
    case += cup_case(args)
    print(f"[mpm] {args.scene}, {args.material}: {d['particles']} particles ({1e3 * d['mass']:.1f} g), "
          f"dx {1e3 * d['dx']:g} mm, E {d['E'] / 1e6:.3g} MPa (preset {d['E_preset'] / 1e6:.3g} MPa), "
          f"{d['integrator']} integrator, backend {d['backend_label']}")
    return run_material("mpm", args, sim, example_dir=_Path(__file__).resolve().parent, case=case, camera=beside_panel(camera(sim)), rows=rows, summary=summary, plot=plot)


if __name__ == "__main__":
    main()
