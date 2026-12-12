#!/usr/bin/env python
"""Validation of the self-verifying dynamic grasp ROM (src/grasp/adaptive_dynamic.py) against the full model.

Runs the grasp of examples/linear_fem (or nonlinear_fem) with the full model (FOM), the pure ROM, the ROM with the
check monitored only and the FOM solving every step from the ROM's start state (true local errors: effectivity of
the bound), and the adaptive ROM. Results: results/validation/adaptive_rom/dynamic_grasp/<case>_<mode>.json.

    python scripts/mechanics/validate_adaptive_dynamic.py --shape cylinder --material rubber --mode fom
    python scripts/mechanics/validate_adaptive_dynamic.py --shape cylinder --material rubber --mode monitor
    python scripts/mechanics/validate_adaptive_dynamic.py --shape cylinder --material rubber --mode adaptive
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))

OUT = ROOT / "results" / "validation" / "adaptive_rom" / "dynamic_grasp"


def make(model, shape, material, mode, args):
    from src.grasp.adaptive_dynamic import AdaptiveSettings
    from src.grasp.fem_dynamic import DynamicFEMObject
    from src.grasp.fem_object import SolverOptions

    if model == "linear":
        from linear_fem.linear_fem import MATERIALS
    else:
        from nonlinear_fem.nonlinear_fem import MATERIALS
    mat = MATERIALS[material]
    opts = SolverOptions(time_budget_s=600.0)
    ad = None
    if mode in ("monitor", "adaptive", "adaptive_ref"):
        ad = AdaptiveSettings(force_ref=args.target, adapt=mode != "monitor", reference_local=mode in ("monitor", "adaptive_ref"),
                              decision=args.decision, wrench=args.wrench, as_max_iter=args.as_max_iter)
    if mode == "fom":
        rom = None
    elif model == "linear":
        rom = args.rom_r or 40
    else:
        rom = "auto"
    kw = dict(model=model, rom=rom, options=opts, adaptive=ad)
    if args.training != "static" and mode != "fom":
        kw["rom_training"] = args.training
    if args.method == "substructured" and mode != "fom":
        kw.update(rom="substructured", rom_method="substructured", rom_r=args.rom_r)
    return DynamicFEMObject(shape, mat, **kw)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="linear", choices=["linear", "nonlinear"])
    p.add_argument("--shape", default="cylinder")
    p.add_argument("--material", default="rubber")
    p.add_argument("--mode", default="adaptive", choices=["fom", "rom", "monitor", "adaptive", "adaptive_ref"])
    p.add_argument("--method", default="default", choices=["default", "substructured"])
    p.add_argument("--rom-r", type=int, default=None)
    p.add_argument("--mu", type=float, default=0.5)
    p.add_argument("--restitution", type=float, default=0.5)
    p.add_argument("--release-s", type=float, default=1.5)
    p.add_argument("--t-max", type=float, default=30.0)
    p.add_argument("--tag", default="")
    p.add_argument("--training", default="static", choices=["static", "extended"], help="CMS-POD training loads")
    p.add_argument("--decision", default="linearised", choices=["linearised", "goal", "energy"])
    p.add_argument("--as-max-iter", type=int, default=8, help="active-set iterations of the linearised check")
    p.add_argument("--wrench", action="store_true")
    p.add_argument("--load-span", action="store_true", help="write the training load span of the basis if missing")
    args = p.parse_args(argv)
    from _common import SHAPE_FACTOR
    from src.grasp.object_grasp import GraspSettings, ObjectGraspSim

    if args.model == "linear":
        from linear_fem.linear_fem import BASE_FORCE
    else:
        from nonlinear_fem.nonlinear_fem import BASE_FORCE
    args.target = BASE_FORCE[args.material] * SHAPE_FACTOR[args.shape]
    t0 = time.perf_counter()
    phys = make(args.model, args.shape, args.material, args.mode, args)
    sim = ObjectGraspSim(phys, GraspSettings(force_target=args.target, mu=args.mu, release_s=args.release_s))
    from dataclasses import replace

    e = args.restitution
    sim.pads.restitution = e
    sim.support0 = replace(sim.support0, restitution=e)
    sim.support = replace(sim.support, restitution=e)
    c = phys.contact
    c.faces = [replace(f, restitution=e) for f in c.faces]
    c.targets = [replace(f, restitution=e) for f in c.targets]
    ad = getattr(phys, "_adaptive", None)
    if ad is not None:
        fc = ad.fom.contact
        fc.faces = [replace(f, restitution=e) for f in fc.faces]
        fc.targets = [replace(f, restitution=e) for f in fc.targets]
    if args.load_span and getattr(phys, "load_span", None) is None and hasattr(phys, "build_load_span") and phys.reduced:
        phys.build_load_span()
    t_setup = time.perf_counter() - t0
    log = {"t": [], "phase": [], "grip": [], "left": [], "right": [], "support": [], "wall": [], "lift": [],
           "deformation_max": [], "ft_left": [], "ft_right": [], "fvec_left": [], "fvec_right": []}
    while not sim.done and sim.t < args.t_max:
        t1 = time.perf_counter()
        sim.step()
        log["wall"].append(time.perf_counter() - t1)
        st = phys.state
        log["t"].append(float(sim.t))
        log["phase"].append(sim.phase)
        log["grip"].append(float(sim.grip_force()))
        for k in ("left", "right", "support"):
            b = st.forces.get(k)
            log[k].append(float(b.normal) if b is not None else 0.0)
            if k != "support" and b is not None:
                log[f"ft_{k}"].append(float(np.linalg.norm(b.tangential)))
                log[f"fvec_{k}"].append(np.asarray(b.force, float).tolist())
        log["lift"].append(float(sim.lift_height()))
        log["deformation_max"].append(float(st.deformation_max))
    wall = np.array(log["wall"])
    out = {"args": {k: v for k, v in vars(args).items()}, "name": phys.name, "n_dof": int(phys.solid.n_dof),
           "setup_s": t_setup, "steps": len(wall), "sim_time_s": float(len(wall) * sim.dt),
           "wall_s": float(wall.sum()), "rtf": float(len(wall) * sim.dt / wall.sum()), "success": bool(sim.success), "failed": sim.failed,
           "load_avg": os.getloadavg(), "log": log}
    if ad is not None:
        out["adaptive"] = ad.summary()
        out["records"] = ad.records
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"{args.model}_{args.shape}_{args.material}" + (f"_{args.method}" if args.method != "default" else "") \
        + (f"_mu{args.mu:g}" if args.mu != 0.5 else "") + (f"_e{args.restitution:g}" if args.restitution != 0.5 else "") \
        + (f"_{args.tag}" if args.tag else "") + f"_{args.mode}.json"
    (OUT / name).write_text(json.dumps(out, default=float))
    print(f"{name}: steps {len(wall)}, rtf {out['rtf']:.2f}, success {out['success']}, failed {sim.failed}, "
          + (json.dumps(out.get("adaptive")) if ad is not None else ""))


if __name__ == "__main__":
    main()
