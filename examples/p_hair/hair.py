#!/usr/bin/env python
"""Hair: the dynamic Panda holds a hair tress by its clamp, lifts it, swings it sideways and holds it still while it settles.

    python examples/p_hair/hair.py                    # straight tress, headless -> examples/p_hair/results/straight/
    python examples/p_hair/hair.py --hair curly       # curly tress -> examples/p_hair/results/curly/
    python examples/p_hair/hair.py --hair long        # long tress of uneven fibres that touch -> examples/p_hair/results/long/
    python examples/p_hair/hair.py --hair long --engine gpu   # dense long tress on the GPU (Warp) -> results/long_gpu/
    python examples/p_hair/hair.py --video            # + states, clips, video_clean.mp4, video_detailed.mp4, close-up pair
    python examples/p_hair/hair.py --interactive      # live window (T: real time / fast, Space: pause, Esc: close)
    python examples/p_hair/run_timed.py [--hair curly] # physics-only timing run (alone, idle machine) -> timing.json
    python examples/p_hair/hair_clips.py [run_dir]    # steps 2 and 3 only, from the saved states
    python examples/p_hair/validate.py                # Miller et al. 2014 checks, drag law

Fibres: 32 (straight), 16 (curly) or 14 (long) real hair fibres, 100 for the long tress on the GPU (--engine gpu);
a cosmetic tress has about 2000 (see README "Limits").
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from src.rod.hair_scene import PHASES, HairScene, HairSettings  # noqa: E402
from src.rod.video import StateRecorder  # noqa: E402

DEFAULT_FIBRES = {"straight": 32, "curly": 16, "long": 14}
GPU_FIBRES = 100              # default fibres of the GPU long tress (research.md section 8: the real-time count)
GPU_ROOT_GAP = 1.0e-4         # [m] smallest root spacing of the dense GPU tress (fibres up to 85 um: roots do not overlap)


def settings_of(args) -> HairSettings:
    gpu = getattr(args, "engine", "cpu") == "gpu"
    nf = args.fibres or (GPU_FIBRES if gpu and args.hair == "long" else DEFAULT_FIBRES[args.hair])
    s = HairSettings(variant=args.hair, n_fibres=nf, threads=args.threads, native=False if args.python else None)
    if gpu:
        s.engine = "gpu"
        s.gpu_substeps = args.gpu_substeps
        s.gpu_sweeps = args.gpu_sweeps
        if args.hair == "long":
            s.root_min_gap = GPU_ROOT_GAP
    if args.t_end:
        s.t_end = args.t_end
    return s


def frame_arrays(sc: HairScene) -> dict:
    if sc.s.engine == "gpu":
        nodes = sc.rods.all_nodes()
        strain = sc.deformation_all()
    else:
        nodes = np.stack([sc.rods.x_of(k) for k in range(len(sc.rods.rods))])
        strain = np.stack([sc.deformation(k) for k in range(len(sc.rods.rods))])
    return {"z": sc.robot.z.copy(), "nodes": nodes, "strain": strain, "clamp_F": np.asarray(sc.W[0]),
            "n_rr": np.array([sc.log["n_rr"][-1]], float), "pen_rr": np.array([sc.log["pen_rr"][-1]])}


def run(args) -> Path:
    s = settings_of(args)
    case = s.variant + ("_gpu" if s.engine == "gpu" else "")
    run_dir = Path(args.out) if args.out else HERE / "results" / case
    run_dir.mkdir(parents=True, exist_ok=True)
    sc = HairScene(s)
    sc.plan()
    sc.settle()
    rec = StateRecorder(run_dir / "states", s.fps_states) if (args.video or args.states) else None
    wall = 0.0
    n = int(round(s.t_end / s.dt))
    for k in range(n):
        t0 = time.perf_counter()
        info = sc.step()
        wall += time.perf_counter() - t0
        sc.record_log(info)
        if rec is not None and rec.due(sc.t - s.dt):
            rec.add(sc.t, PHASES.index(sc.phase(sc.t)), frame_arrays(sc))
    L = sc.log
    F = np.array(L["clamp_F"])
    w_hair = sc.hair_weight()
    pl = sc.clamp_payload()
    summ = {"scene": "hair", "variant": s.variant, "settings": {k: v for k, v in vars(s).items()}, "native": bool(hasattr(sc.rods, "eng")),
            "fibres": s.n_fibres, "edges_per_fibre": sc.n_edges, "fibre_lengths_m": sc.lengths.tolist(),
            "fibre_diameters_m": [2 * r["radius"] for r in sc.rods.rods], "fibre_kappa_bar_1_m": sc.kappa.tolist(), "fibre": {"radius_m": sc.par.radius, "EI_Nm2": sc.rods.rods[0]["EI"],
                                                                         "GJ_Nm2": sc.rods.rods[0]["GJ"], "rhoA_kg_m": sc.rods.rods[0]["rhoA"]},
            "hair_weight_N": w_hair, "clamp_mass_kg": pl["mass"], "clamp_force_z_mean_N": float(F[:, 2].mean()),
            "clamp_force_max_N": float(np.linalg.norm(F, axis=1).max()),
            "fibre_contacts_max": int(np.max(L["n_rr"])), "fibre_contacts_mean": float(np.mean(L["n_rr"])),
            "pen_rr_max_m": float(np.max(L["pen_rr"])), "newton_iters_mean": float(np.mean(L["iters"])),
            "newton_iters_max": int(np.max(L["iters"])), "ik_err_max": sc.ik_err, "phase_times": sc.phase_times,
            "engine": s.engine}
    if s.engine == "gpu":
        r = np.asarray(L["res_final"])
        summ["gpu"] = {"substeps": s.gpu_substeps, "sweeps": s.gpu_sweeps, "cut_retries": sc.rods.n_cut_retries,
                       "list_retries": sc.rods.n_list_retries, "res_final_median_N": float(np.median(r)),
                       "res_final_p99_N": float(np.percentile(r, 99)), "res_final_max_N": float(r.max()),
                       "root_min_gap_m": s.root_min_gap}
    try:
        from src.robot.franka_limits import robot_limits_summary

        summ["robot_limits"] = robot_limits_summary(sc.robot)
    except Exception as e:  # noqa: BLE001
        summ["robot_limits"] = f"not checked: {e}"
    (run_dir / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    np.savez_compressed(run_dir / "log.npz", **{k: np.asarray(v) for k, v in L.items() if k != "phase"}, phase=np.asarray(L["phase"]))
    if args.timing_out:
        Path(args.timing_out).write_text(json.dumps({"physics_wall_s": wall, "sim_s": float(sc.t)}))
    if rec is not None:
        meta = {"variant": s.variant, "case": case, "engine": s.engine, "gpu_substeps": s.gpu_substeps,
                "gpu_sweeps": s.gpu_sweeps, "fibres": s.n_fibres, "edges": sc.n_edges, "radius": sc.par.radius, "length": s.length,
                "phase_times": sc.phase_times, "clamp_size": list(s.clamp_size), "hand_offset": sc.hand_offset,
                "clamp_below": s.clamp_below, "lengths": sc.lengths.tolist(),
                "diameters": [2 * r["radius"] for r in sc.rods.rods]}
        rec.close(PHASES, meta)
    print(f"[hair {s.variant}] {sc.t:.2f} s simulated; {s.n_fibres} fibres; results in {run_dir}", flush=True)
    return run_dir


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hair", choices=("straight", "curly", "long"), default="straight")
    ap.add_argument("--fibres", type=int, default=None, help="number of fibres (default 32 straight, 16 curly, 14 long, 100 long GPU)")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--states", action="store_true")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--t-end", type=float, default=None)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--python", action="store_true", help="the Python reference engine (slow)")
    ap.add_argument("--engine", choices=("cpu", "gpu"), default="cpu", help="gpu: the Warp solver (src/rod/hair_gpu.py)")
    ap.add_argument("--gpu-substeps", type=int, default=HairSettings.gpu_substeps)
    ap.add_argument("--gpu-sweeps", type=int, default=HairSettings.gpu_sweeps)
    ap.add_argument("--timing-out", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.interactive:
        from live import run_live

        return run_live(settings_of(args))
    run_dir = run(args)
    if args.video:
        import hair_clips

        hair_clips.render_clips(run_dir)
        print(hair_clips.assemble(run_dir), flush=True)


if __name__ == "__main__":
    main()
