"""Shared frame of the physics examples: command line, grasp settings, headless run, live window, recording.

    python examples/<physics>/<physics>.py                  # headless → examples/<physics>/results/<shape>_<material>/
    python examples/<physics>/<physics>.py --interactive    # live window (T: real time / fast, Space: pause, Esc: close)
    python examples/<physics>/<physics>.py --video          # recording of the rendered scene (mp4) + summary

Every example uses the same Panda with its rigid fingers, the same renderer and the same grasp loop
(:mod:`src.grasp.object_grasp`); only the object physics (:mod:`src.grasp.object_physics`) differs.

With ``--rom``, a reduced model that is not built yet for the object is built first
(:mod:`src.grasp.rom_builder`), with a progress line on the command line; in the live window the
window opens at once on the initial scene, the status panel shows the progress, and the reduced-model
run starts in the same window when the basis is ready (Esc cancels and stops the child processes).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.grasp.object_grasp import GraspSettings, ObjectGraspSim, grasp_rotation  # noqa: E402

SHAPES = ("sphere", "cylinder", "box")
# grip force targets: material base × shape factor (flat faces need more force for a comparable squeeze)
SHAPE_FACTOR = {"sphere": 1.0, "cylinder": 2.0, "box": 3.0}
RESULTS = Path(__file__).resolve().parent   # examples/<name>/results/<case>


def argument_parser(name: str, materials: dict, default_material: str, doc: str) -> argparse.ArgumentParser:
    from src.grasp.panda_demo import add_realtime_args

    p = argparse.ArgumentParser(prog=f"examples/{name}.py", description=doc,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shape", default="cylinder" if name == "linear_fem" else "sphere", choices=SHAPES)
    p.add_argument("--material", default=default_material, choices=sorted(materials))
    p.add_argument("--rom", action="store_true", help="reduced-order model instead of the full FEM model")
    p.add_argument("--quasi-static", action="store_true",
                   help="quasi-static reference model instead of implicit dynamics (examples that offer both)")
    p.add_argument("--rom-method", choices=["default", "substructured"], default="default",
                   help="reduced basis: default (linear: CMS-POD; nonlinear: POD + ECSW of full grasp runs) or "
                        "substructured (METIS subdomains trained in parallel, built at the first placement)")
    p.add_argument("--parts", type=int, default=None, help="subdomains of the substructured basis (default 8)")
    p.add_argument("--rom-r", type=int, default=None, help="number of POD modes (linear FEM: static CMS-POD modes, default 40; nonlinear FEM: default all stored; substructured: modes in all, default 120 linear / 60 nonlinear)")
    p.add_argument("--no-adaptive", action="store_true",
                   help="with --rom: pure reduced model, without the self-verification against the full model "
                        "(default: every step is checked; a step over the accepted error is solved by the full model and "
                        "enriches the basis, src/grasp/adaptive_dynamic.py)")
    p.add_argument("--rom-force-tol", type=float, default=None,
                   help="with --rom: accepted grip-force error of a step, fraction of the target (default 0.02: a quarter "
                        "of the force controller's band)")
    p.add_argument("--force", type=float, default=None, help="grip force target per pad [N] (default per material/shape)")
    p.add_argument("--mu", type=float, default=0.5, help="pad friction coefficient (0: the object slips)")
    p.add_argument("--release-s", type=float, default=1.5,
                   help="after the hold the jaws open and the object falls and bounces for this long [s] "
                        "(implicit dynamics only; 0: the run ends after the hold)")
    p.add_argument("--restitution", type=float, default=0.5,
                   help="legacy option, ignored for FEM objects")
    p.add_argument("--tangential-damping-time", type=float, default=None,
                   help="time constant of the dashpot on the friction stick spring [s] (default: the contact's default, 0: no dashpot)")
    p.add_argument("--drag-coefficient", type=float, default=0.0,
                   help="air drag coefficient C_d of the object (default 0: no air drag)")
    p.add_argument("--rayleigh-alpha", type=float, default=0.0,
                   help="mass-proportional Rayleigh damping alpha [1/s] (default 0: the rigid motion is not damped)")
    p.add_argument("--interactive", action="store_true", help="live window instead of the headless run")
    p.add_argument("--video", "--record", dest="video", action="store_true",
                   help="also record video_clean.mp4 (the view only) and video_detailed.mp4 (with the status panel)")
    p.add_argument("--rom-compress", choices=["window", "pod"], default="window",
                   help="with --rom: the online basis over its cap is rebuilt from the newest full-model states "
                        "(window, default) or recompressed by mass-weighted POD back to the cap (pod)")
    p.add_argument("--rom-r-max", type=int, default=None,
                   help="with --rom: cap of the basis (offline + online directions; default 120 linear, 60 nonlinear)")
    p.add_argument("--async-workers", type=int, default=0,
                   help="with --rom: check the steps in this many worker processes while the main process runs ahead "
                        "(asynchronous verification, src/grasp/async_verify.py; 0: inline checks, the default)")
    p.add_argument("--async-threads", type=int, default=None,
                   help="threads per worker (default: the free physical cores shared equally)")
    p.add_argument("--async-window", type=int, default=32,
                   help="largest number of control steps the main process runs ahead of the verified ones")
    add_realtime_args(p)
    p.add_argument("--deform-scale", type=float, default=None,
                   help="drawn deformation × this factor (display only; default: ×1, or chosen so that a "
                        "deformation below 0.2 mm is drawn ≈ 1 mm)")
    p.add_argument("--time-budget", type=float, default=180.0, help="wall time per control step before giving up [s]")
    p.add_argument("--out", default=None, help="output folder (default examples/<physics>/results/<case>)")
    p.add_argument("--save-states", action="store_true", help="store the object state of every solved step (ROM training)")
    p.add_argument("--progress-file", default=None,
                   help="write the progress (sim time, phase; basis build: stage) to this JSON file while running")
    p.add_argument("--prepare-only", action="store_true",
                   help="with --rom: build the reduced model of the object if it is missing, then exit")
    p.add_argument("--arm", choices=["kinematic", "dynamic"], default="kinematic",
                   help="kinematic (default): the planned joints are set directly; dynamic: our own rigid-body dynamics "
                        "of the Panda (src/robot), joint controller at 1 kHz and the force-limited hand, two-way coupled "
                        "to the object (src/grasp/dynamic_grasp.py; implicit-dynamics objects only)")
    p.add_argument("--arm-dt", type=float, default=1e-3, help="with --arm dynamic: arm step = coupled step [s]")
    p.add_argument("--rigid-contact", action="store_true",
                   help="with --arm dynamic (Phase 3): rigid contact of the arm with the table, self-collision and the "
                        "joint limits (Moreau-Jean, src/robot/nonsmooth.py)")
    p.add_argument("--coupling", choices=["python", "native"], default="native",
                   help="with --arm dynamic: the object side of the interface iteration in one native call per iteration "
                        "(default; deferred commit, pad wrench and interface tangent from the object step's own end state; "
                        "reduced models without --rigid-contact, else the Python path) or in Python (the reference)")
    p.add_argument("--video-settings", action="store_true",
                   help="the grasp settings of the --video scenario (grip hold 4.5 s, lift 0.10 m) without recording")
    return p


class SetupProgress:
    """``progress(stage, fraction)`` of an object being set up (placement, settling under gravity,
    factorisation, reduced basis): a status line on the command line, and ``on_update(stage, fraction)``
    (e.g. the status panel of the live window). :meth:`close` ends the line with the total time."""

    def __init__(self, name: str, on_update=None) -> None:
        from src.utils.progress import ProgressLine

        self.name, self.on_update = name, on_update
        self.line = ProgressLine(every=2.0)
        self.t0 = time.perf_counter()
        self.stage = None

    def __call__(self, stage: str, fraction: float | None = None) -> None:
        from src.utils.progress import fmt_duration, text_bar

        new = stage != self.stage
        self.stage = stage
        bar = f" {text_bar(fraction, 16)}" if fraction is not None else ""
        self.line.update(f"[{self.name}] setup: {stage}{bar} | {fmt_duration(time.perf_counter() - self.t0)}", force=new)
        if self.on_update is not None:
            self.on_update(stage, fraction)

    def close(self) -> None:
        self.line.close(keep=False)


def built_with_progress(name: str, physics, args, base_force: float, color_max: float, on_update=None):
    """:func:`build_sim` with the setup stages of ``physics`` shown on the command line (and passed to
    ``on_update``); a progress callback already set on ``physics`` (a basis build) is kept."""
    if getattr(physics, "progress", None) is not None:
        return build_sim(physics, args, base_force, color_max)
    prog = SetupProgress(name, on_update)
    physics.progress = prog
    try:
        return build_sim(physics, args, base_force, color_max)
    finally:
        physics.progress = None
        prog.close()


def rom_child_args(args) -> tuple:
    """Command-line options a child process needs to build the same reduced basis as this run."""
    out = ()
    if args.rom_r:
        out += ("--rom-r", str(args.rom_r))
    if args.rom_method != "default":
        out += ("--rom-method", args.rom_method)
    if args.parts:
        out += ("--parts", str(args.parts))
    return out


def case_name(args) -> str:
    s = f"{args.shape}_{args.material}" + ("_rom" if args.rom else "")
    if args.rom and getattr(args, "no_adaptive", False):
        s += "_pure"
    if args.rom and args.rom_method != "default":
        s += "_sub"
    if args.mu != 0.5:
        s += f"_mu{args.mu:g}"
    if args.force is not None:
        s += f"_F{args.force:g}"
    if getattr(args, "tangential_damping_time", None) is not None:
        s += f"_tauT{args.tangential_damping_time:g}"
    if getattr(args, "drag_coefficient", 0.0):
        s += f"_cd{args.drag_coefficient:g}"
    if getattr(args, "rayleigh_alpha", 0.0):
        s += f"_alpha{args.rayleigh_alpha:g}"
    if getattr(args, "arm", "kinematic") == "dynamic":
        s += "_dynarm" + ("" if getattr(args, "arm_dt", 1e-3) == 1e-3 else f"{1e3 * args.arm_dt:g}ms")
        if getattr(args, "rigid_contact", False):
            s += "_rc"
    return s


def adaptive_settings(args, base_force: dict):
    """Self-verifying ROM of the implicit-dynamics objects (default with ``--rom``; ``--no-adaptive``: off): the
    accepted grip-force error is ``--rom-force-tol`` (default 2 %) of the grip target."""
    if not getattr(args, "rom", False) or getattr(args, "no_adaptive", False) or getattr(args, "quasi_static", False):
        return None
    from src.grasp.adaptive_dynamic import FORCE_TOL_REL, AdaptiveSettings

    target = float(args.force) if args.force is not None else base_force[args.material] * SHAPE_FACTOR[args.shape]
    tol = FORCE_TOL_REL if getattr(args, "rom_force_tol", None) is None else float(args.rom_force_tol)
    return AdaptiveSettings(force_ref=target, force_tol_rel=tol, compress=getattr(args, "rom_compress", "window"),
                            r_max=getattr(args, "rom_r_max", None))


def dynamics_kwargs(args) -> dict:
    """Damping options of the implicit-dynamics objects (:class:`~src.grasp.fem_dynamic.DynamicFEMObject`)
    from the command line: Rayleigh alpha, air drag coefficient, friction dashpot time."""
    kw = {"alpha": float(getattr(args, "rayleigh_alpha", 0.0)),
          "drag_coefficient": float(getattr(args, "drag_coefficient", 0.0))}
    if getattr(args, "tangential_damping_time", None) is not None:
        kw["tangential_damping_time"] = float(args.tangential_damping_time)
    return kw


def apply_contact_options(sim, args) -> None:
    """Compatibility hook for existing grasp scripts. FEM uses its constitutive contact law."""


GRIP_HOLD_S = 4.5   # [s] video: hold after the grip = 0.25 s, camera in 1 s, close-up 2 s, camera out 1 s, 0.25 s


def grasp_settings(args, base_force: float) -> GraspSettings:
    target = float(args.force) if args.force is not None else base_force * SHAPE_FACTOR[args.shape]
    kw = {}
    if getattr(args, "video", False) or getattr(args, "video_settings", False):   # the video scenario: a hold after the grip (close-up), then a lift that reads in the wide main view
        kw = dict(grip_hold_s=GRIP_HOLD_S, lift_height=0.10, lift_speed=0.03, lift_accel=0.01)
    return GraspSettings(force_target=target, mu=float(args.mu), release_s=float(getattr(args, "release_s", 1.5)), **kw)


def build_sim(physics, args, base_force: float, color_max: float) -> ObjectGraspSim:
    if getattr(args, "arm", "kinematic") == "dynamic":   # our own arm dynamics, two-way coupled (opt-in)
        from src.grasp.dynamic_grasp import DynamicArmGraspSim

        sim = DynamicArmGraspSim(physics, grasp_settings(args, base_force), arm_dt=float(args.arm_dt),
                                 rigid_contact=bool(getattr(args, "rigid_contact", False)),
                                 native_coupling=getattr(args, "coupling", "python") == "native")
        sim.color_max = color_max
        return sim
    sim = ObjectGraspSim(physics, grasp_settings(args, base_force))
    sim.color_max = color_max
    return sim


def run_example(name: str, args, make_physics, base_force: dict, color_max: dict) -> dict:
    """Build the example and run it as asked by ``args`` (headless, live window or recording). With
    ``--rom`` and the reduced model of the object missing, it is built first (:func:`prepare_rom`; in
    the live window while the window is open, :func:`run_live_preparing`)."""
    report = None
    if args.progress_file:  # a child run of a reduced-model preparation
        from src.grasp.rom_builder import follow_parent, grasp_progress

        follow_parent()
        if not args.prepare_only:
            report = grasp_progress(args.progress_file)
    t0 = time.perf_counter()
    physics = make_physics(args)
    cmax = color_max[args.material] * SHAPE_FACTOR[args.shape] ** 0.5
    kind = None
    if args.rom:
        from src.grasp.rom_builder import missing_rom

        kind = missing_rom(physics, grasp_rotation(grasp_settings(args, base_force[args.material])))
    if args.prepare_only:
        if kind is None:
            print(f"[{name}] {args.shape}, {args.material}: " + ("reduced model already built" if args.rom
                                                                 else "nothing to prepare without --rom"))
        else:
            prepare_rom(name, args, physics, kind, base_force[args.material], cmax)
        return {}
    if kind is not None and args.interactive:
        return run_live_preparing(name, args, make_physics, physics, kind, base_force[args.material], cmax)
    sim = None
    if kind is not None:
        sim = prepare_rom(name, args, physics, kind, base_force[args.material], cmax)
        if sim is None:
            t0 = time.perf_counter()  # setup of the run after the preparation
    if sim is None:
        sim = built_with_progress(name, physics, args, base_force[args.material], cmax)
    t_setup = time.perf_counter() - t0
    print(f"[{name}] {args.shape}, {args.material}: {physics.name}, {physics.n_dof} DOF"
          + (f", r = {physics.Phi.shape[1]}" if physics.reduced else "")
          + f"; width {1e3 * sim.width:.1f} mm, mass {1e3 * physics.mass:.2f} g, target {sim.force_target:.2f} N "
          f"(setup {t_setup:.1f} s)")
    if args.interactive:
        return run_live(sim, args)
    run_dir = Path(args.out) if args.out else RESULTS / name / "results" / case_name(args)
    run_dir.mkdir(parents=True, exist_ok=True)
    states = [] if args.save_states else None
    last = {"phase": None}

    def progress(s):
        if report is not None:
            report(s)
        if s.phase != last["phase"]:
            print(f"  t = {s.t:5.2f} s  {s.phase:11s} grip {s.grip_force():.3f} N  max def {1e3 * s.state.deformation_max:.3f} mm"
                  f"  lift {1e3 * s.lift_height():.2f} mm", flush=True)
            last["phase"] = s.phase
        if states is not None and s.log["solved"][-1]:
            states.append(s.physics.deformation_mesh_frame())

    t1 = time.perf_counter()
    if args.video:
        from src.grasp.object_view import make_renderer, record

        rend = make_renderer(sim)
        scale = deform_scale_for(args, sim)
        rec = record(run_dir / "video.mp4", sim, rend, deform_scale=scale, callback=progress, stills_dir=run_dir,
                     closeup=True)  # magnified slow-motion close-up of the first contact with strain-coloured mesh lines
        print(f"  video → {rec['path']} ({rec['frames']} frames, render {rec['render_s']:.1f} s)")
        if "closeup" in rec:
            print(f"  close-up: {rec['closeup']}")
            (run_dir / "closeup.json").write_text(json.dumps(rec["closeup"], indent=1, default=float))
    else:
        ad = getattr(sim.physics, "_adaptive", None)
        if getattr(args, "async_workers", 0) and ad is not None:  # asynchronous verification (opt-in)
            from src.grasp.async_verify import AsyncVerifier, run_async

            ver = AsyncVerifier(ad, n_workers=args.async_workers, threads=args.async_threads, window=args.async_window)
            run_async(sim, ver, callback=progress)
            sim.async_summary = ver.summary()
        else:
            sim.run(callback=progress)
    t_run = time.perf_counter() - t1
    if report is not None:
        report(sim, final=True)
    summary = write_outputs(run_dir, name, sim, args, t_setup, t_run)
    if states is not None:
        np.savez_compressed(run_dir / "states.npz", U=np.asarray(states, np.float32))
    status = "lifted" if summary["lifted"] else ("FAILED: " + summary["failure"] if summary["failure"] else "not lifted")
    print(f"[{name}] {status}; max deformation {summary['max_deformation_mm']:.3f} mm, grip {summary['grip_force_hold_N']:.3f} N, "
          f"{summary['control_steps']} control steps ({summary['solved_steps']} solved), "
          f"{summary['wall_per_solved_step_s']:.3f} s per solved step, total {t_run:.1f} s → {run_dir}")
    return summary


def prepare_rom(name: str, args, physics, kind: str, base_force: float, color_max: float):
    """Build the missing reduced model of the object on the command line, with a progress line
    (:class:`~src.utils.progress.ProgressLine`). ``kind`` as :func:`~src.grasp.rom_builder.missing_rom`:
    ``"snapshots"``: the training runs (parallel child processes) and POD + ECSW, as
    ``scripts/build/build_example_rom.py`` does for this object; returns None. ``"cms"``: the linear dynamic
    model's basis, built when the object is placed; returns the placed sim."""
    from src.grasp.rom_builder import BasisProgress, RomPreparation, status_line
    from src.utils.progress import ProgressLine, fmt_duration

    line = ProgressLine()
    if kind == "cms":
        label = "substructured POD basis" if physics.rom_method == "substructured" else "CMS-POD basis"
        print(f"[{name}] {args.shape}, {args.material}: {label} not built yet for this object; building it "
              "(first run only, then cached)", flush=True)
        last = {"stage": None}

        def show(b):
            line.update(b.line(), force=b.stage != last["stage"])
            last["stage"] = b.stage

        physics.progress = BasisProgress(args.progress_file, on_update=show, stages=physics.basis_stages, label=label)
        try:
            sim = build_sim(physics, args, base_force, color_max)
        finally:
            physics.progress = None
            line.close()
        return sim
    prep = RomPreparation(physics.model, args.shape, args.material, kind)
    print(f"[{name}] {args.shape}, {args.material}: reduced model not built yet; building it now: {prep.describe()}",
          flush=True)
    last = {"stage": None}

    def update(p):
        snap = p.snapshot()
        if snap["stage"] != "done":
            line.update(status_line(snap, width=line.width), force=snap["stage"] != last["stage"])
        last["stage"] = snap["stage"]

    try:
        ok = prep.run(on_update=update, on_event=line.print)
    finally:
        line.close(keep=False)  # the finished runs and the build have their own lines
    if not ok:
        raise SystemExit(f"[{name}] the reduced model could not be built: {prep.error or prep.stage}")
    print(f"[{name}] reduced model built in {fmt_duration(time.time() - prep.t0)}", flush=True)
    return None


def deform_scale_for(args, sim) -> float:
    """Drawn deformation factor: ``--deform-scale``, else 1, or for stiff objects (expected deformation
    below 0.2 mm, the top of the colour scale) the factor that draws it ≈ 1 mm, rounded."""
    if args.deform_scale is not None:
        return float(args.deform_scale)
    cmax = float(getattr(sim, "color_max", 1.0))
    if cmax >= 2e-4:
        return 1.0
    k = 1e-3 / cmax
    return float(f"{k:.0e}") if k >= 10 else float(round(k))


def write_outputs(run_dir: Path, name: str, sim, args, t_setup: float, t_run: float) -> dict:
    L = sim.arrays()
    ph = np.asarray(L["phase"])
    solved = L["solved"].astype(bool)
    wall = L["wall_s"]
    hold = ph == "hold"
    F = 0.5 * (L["F_left"] + L["F_right"])
    loaded = np.minimum(L["F_left"], L["F_right"]) > 0.1 * sim.force_target  # both pads well in contact
    sym = float(np.max(np.abs(L["F_left"] - L["F_right"])[loaded] / F[loaded])) if loaded.any() else 0.0
    ft = np.stack([L["Ft_left"], L["Ft_right"]])  # (2, n, 3)
    held = hold & (L["F_support"] <= 1e-9)
    summary = {
        "example": name, "case": case_name(args), "object": sim.physics.describe(),
        "settings": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(sim.settings).items()},
        "weight_N": sim.weight, "success": bool(sim.success()), "lifted": bool(sim.success()),
        "released": sim.phase == "release",
        "final_phase": sim.phase, "message": sim.message, "failure": sim.failed or "",
        "lift_height_mm": 1e3 * float(sim.hold_lift if sim.hold_lift is not None else sim.lift_height()),
        "max_deformation_mm": 1e3 * float(np.max(L["deformation"])),
        "grip_force_hold_N": float(np.mean(F[hold])) if hold.any() else float(F[-1]),
        "max_grip_force_N": float(F.max()),
        "friction_hold_N": float(np.mean(ft[:, held, 2].sum(axis=0))) if held.any() else 0.0,
        "control_steps": int(len(ph) - 1), "solved_steps": int(solved[1:].sum()),
        "newton_iterations": int(L["iterations"][1:].sum()), "cuts": int(L["cuts"][1:].sum()),
        "wall_setup_s": t_setup, "wall_run_s": t_run, "wall_physics_s": float(wall[1:].sum()),
        "wall_per_control_step_s": float(t_run / max(len(ph) - 1, 1)),
        "wall_per_solved_step_s": float(wall[1:][solved[1:]].mean()) if solved[1:].any() else 0.0,
        "wall_max_step_s": float(wall[1:].max()) if len(wall) > 1 else 0.0,
        "force_balance_max_rel": float(np.max(L["balance"][ph != "release"])),  # the falling object is not balanced
        "left_right_asymmetry_rel": sym,
        "phase_wall_s": {p: float(wall[ph == p].sum()) for p in ("squeeze", "lift", "hold", "release", "drop")},
    }
    if hasattr(sim, "landing_impact"):   # first landing impact after the release, at substep resolution
        imp = sim.landing_impact()
        if imp is not None:
            summary["landing_impact"] = imp
            np.savez_compressed(run_dir / "substep_log.npz", rows=sim.substep_log(),
                                faces=np.asarray(getattr(sim, "substep_faces", []), dtype="U16"))
    if getattr(sim, "async_summary", None) is not None:  # asynchronous verification (--async-workers)
        summary["async"] = sim.async_summary
    if hasattr(sim, "dyn_arrays"):   # --arm dynamic: tracking, torques, gripper, coupling interface
        from src.grasp.dynamic_grasp import dynamic_summary

        D = sim.dyn_arrays()
        summary["dynamic_arm"] = dynamic_summary(sim, D)
        np.savez_compressed(run_dir / "dyn_log.npz", **D)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    np.savez_compressed(run_dir / "log.npz", **{k: (np.asarray(v) if k != "phase" else np.asarray(v, dtype="U16"))
                                                for k, v in L.items()})
    plot_force_displacement(run_dir / "force_displacement.png", sim, L)
    o = summary["object"]
    lines = [f"# {name}: {args.shape}, {args.material}", "",
             f"* model: {o['model']} ({o['formulation']}), {o['n_dof']} DOF" + (f", r = {o['rom_r']}" if o.get("rom_r") else ""),
             f"* material: E = {o['E']:.4g} Pa, ν = {o['nu']}, ρ = {o['density']} kg/m³, mass {1e3 * o['mass']:.2f} g "
             f"(weight {sim.weight:.4f} N)",
             f"* grip force target {sim.force_target:.3f} N per pad, μ = {sim.settings.mu}",
             f"* result: {'lifted' if summary['lifted'] else 'not lifted'} ({sim.phase}), lift {summary['lift_height_mm']:.2f} mm"
             + (f"; {sim.message}" if sim.message else ""),
             f"* max deformation {summary['max_deformation_mm']:.3f} mm, grip force in hold {summary['grip_force_hold_N']:.3f} N",
             f"* force balance max |ΣF + W|/W = {summary['force_balance_max_rel']:.1e}, left/right asymmetry "
             f"{summary['left_right_asymmetry_rel']:.1e}",
             f"* {summary['control_steps']} control steps (dt {sim.dt} s), {summary['solved_steps']} solved, "
             f"{summary['newton_iterations']} Newton iterations, {summary['cuts']} load-increment cuts",
             f"* wall time: setup {t_setup:.1f} s, run {t_run:.1f} s, {summary['wall_per_solved_step_s']:.3f} s per solved "
             f"step (max {summary['wall_max_step_s']:.2f} s), {summary['wall_per_control_step_s']:.3f} s per control step"]
    if summary["failure"]:
        lines.append(f"* FAILURE: {summary['failure']}")
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n")
    return summary


def plot_force_displacement(path: Path, sim, L: dict) -> None:
    """Grip force vs time, grip force vs jaw closure since first touch, lift height vs time (ground truth: black)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = L["t"]
    ph = np.asarray(L["phase"])
    plt.rcParams.update({"font.size": 11})
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
    for a in ax:
        for s in a.spines.values():
            s.set_color("0.6")
        a.grid(True, color="0.9", lw=0.6)
    a = ax[0]
    a.plot(t, L["F_left"], color="k", lw=1.6, label="left pad")
    a.plot(t, L["F_right"], color="k", lw=1.6, ls="--", label="right pad")
    a.plot(t, L["F_support"], color="0.55", lw=1.2, label="support")
    a.axhline(sim.force_target, color="0.6", lw=1.0, ls=":", label="target")
    a.set_xlabel("time [s]")
    a.set_ylabel("normal force [N]")
    a.legend(frameon=False, fontsize=9)
    sq = (ph == "squeeze") & (L["F_left"] + L["F_right"] > 0)
    a = ax[1]
    if sq.any():
        g0 = L["gap"][np.flatnonzero(sq)[0] - 1] if np.flatnonzero(sq)[0] > 0 else L["gap"][sq][0]
        closure = 1e3 * (g0 - L["gap"][sq])
        a.plot(closure, L["F_left"][sq], color="k", lw=1.6, marker="o", ms=3, label="left pad")
        a.plot(closure, L["F_right"][sq], color="k", lw=1.0, ls="--", label="right pad")
        a.legend(frameon=False, fontsize=9)
    a.set_xlabel("jaw closure since first touch [mm]")
    a.set_ylabel("normal force [N]")
    a = ax[2]
    a.plot(t, 1e3 * L["lift"], color="k", lw=1.6, label="object centroid")
    a.plot(t, 1e3 * (L["pad_z"] - L["pad_z"][0]), color="0.55", lw=1.2, ls="--", label="pads")
    a.set_xlabel("time [s]")
    a.set_ylabel("height change [mm]")
    a.legend(frameon=False, fontsize=9)
    o = sim.physics.describe()
    fig.suptitle(f"{o['model']}: {o['shape']}, {o['material']} (E = {o['E']:.3g} Pa, ν = {o['nu']})", fontsize=12)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run_live(sim, args, stepper=None) -> dict:
    """Live window of ``sim`` (or of ``stepper``, a :class:`~src.grasp.object_view.PreparingStepper` whose
    sim is replaced once the reduced model is ready)."""
    from src.grasp.object_view import (PANEL, BackgroundStepper, grasp_camera, make_renderer, object_frame,
                                       preparation_rows, scene_info, status_rows)
    from src.grasp.panda_demo import run_interactive

    stepper = BackgroundStepper(sim) if stepper is None else stepper
    sim = stepper.sim
    rend = make_renderer(sim)
    scale = deform_scale_for(args, sim)
    infos = {}

    def info(s) -> dict:
        if id(s) not in infos:
            infos[id(s)] = scene_info(s)
        return infos[id(s)]

    def rows(st):
        if st.__dict__.get("waiting"):
            return preparation_rows(st, info(st.sim))
        return status_rows(st.sim, info(st.sim), deform_scale=scale)

    live_kw = {"frame_fn": lambda st: object_frame(st.sim, deform_scale=scale), "rows_fn": rows,
               "panel": PANEL, "column_titles": None}
    # the window stays open on the final state until the user closes it (Esc or the close button)
    try:
        run_interactive(stepper, rend, args, info(sim), view=grasp_camera(sim), title="Robotics simulator",
                        live_kw=live_kw, keep_open=True)
    finally:
        stepper.join()  # a preparation still running is cancelled here
    if stepper.error is not None:
        print(f"physics error: {stepper.error}")
    if stepper.__dict__.get("waiting"):
        print(f"reduced model not ready: {stepper.wait_text}" + (f" ({stepper.prep_error})" if stepper.prep_error else "")
              + "; child processes of the preparation stopped")
        return {"success": False, "cancelled": stepper.prep.cancelled}
    return {"success": stepper.sim.success()}


def run_live_preparing(name: str, args, make_physics, physics, kind: str, base_force: float, color_max: float) -> dict:
    """Live window while the missing reduced model is built: the preparation starts at once
    (:class:`~src.grasp.rom_builder.RomPreparation`, child processes), the window shows the initial
    scene (gripper at its start pose, the object at rest on the support: the full model placed, a few
    seconds) and the progress in the status panel, then the reduced-model run in the same window.
    Esc before the end cancels the preparation (its child processes are terminated)."""
    from src.grasp.object_view import PreparingStepper
    from src.grasp.rom_builder import RomPreparation

    extra = rom_child_args(args) if kind == "cms" else ()
    prep = RomPreparation(physics.model, args.shape, args.material, kind, extra_args=extra)
    prep.start()  # the child runs work while the preview is set up
    try:
        t0 = time.perf_counter()
        full = argparse.Namespace(**{**vars(args), "rom": False})
        preview = built_with_progress(f"{name} preview", make_physics(full), args, base_force, color_max)
        print(f"[{name}] {args.shape}, {args.material}: reduced model not built yet; building it in the background "
              f"({prep.describe()}); the window shows the initial scene meanwhile (set up in "
              f"{time.perf_counter() - t0:.1f} s). Esc cancels.", flush=True)

        from src.grasp.rom_builder import status_line
        from src.utils.progress import ProgressLine

        line = ProgressLine(every=5.0)  # the preparation on the command line too (bars, elapsed, ETA)
        holder = {}

        def on_update(p):
            line.update(status_line(p.snapshot(), width=line.width))

        def make_sim():
            line.close(keep=False)

            def setup_stage(stage, fraction):
                if "stepper" in holder:
                    holder["stepper"].setup_stage = (stage, fraction)

            sim = built_with_progress(name, physics, args, base_force, color_max, on_update=setup_stage)
            print(f"[{name}] reduced model ready: {physics.name}, r = {physics.Phi.shape[1]}; the run starts", flush=True)
            return sim

        stepper = PreparingStepper(preview, prep, make_sim, on_event=line.print, on_update=on_update)
        holder["stepper"] = stepper
    except BaseException:
        prep.cancel()
        raise
    return run_live(None, args, stepper=stepper)
