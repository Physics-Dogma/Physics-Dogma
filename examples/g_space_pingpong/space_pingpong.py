#!/usr/bin/env python
"""Space ping-pong: the Franka Panda keeps a ping-pong ball bouncing on a rigid paddle on Earth, on Mars, on the Moon and in orbit.

    python examples/g_space_pingpong/space_pingpong.py                    # Earth, headless -> examples/g_space_pingpong/results/earth/
    python examples/g_space_pingpong/space_pingpong.py --env mars         # earth | mars | moon | orbit | all
    python examples/g_space_pingpong/space_pingpong.py --env all --video  # four runs, their videos and the 2 x 2 comparison (results/comparison/)
    python examples/g_space_pingpong/space_pingpong.py --interactive      # live window (T: real time / fast, Space: pause, Esc: close)
    python examples/g_space_pingpong/validate.py                          # ITTF drop, terminal velocity, angular momentum, pressures
    python examples/g_space_pingpong/space_pingpong.py --env all --arm dynamic --tag dyn1115   # dynamic arm -> results/<env>_dyn1115/

``--arm dynamic``: the torque-controlled Featherstone Panda with the bat as a payload of the hand and every impact impulse applied back to
the hand (``src/grasp/space_pingpong_dynamic.py``); fixed base on Earth, Mars and the Moon, a free-floating base in orbit.

The ball is the 600 element ABS shell FEM of beer pong with the corrections of 2026-11-14 (rigid-body projection, real spin, sealed air as an
enclosed gas, temperature dependent ABS); its yield stress is calibrated to the ITTF drop test (``data/calibration.json``). Environment presets with
their sources: ``src/grasp/pingpong_env.py`` (``ENVIRONMENTS``); scene and controller: ``src/grasp/space_pingpong_scene.py``.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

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

from src.grasp.pingpong_env import ENVIRONMENTS, describe, hoop_stress, radiative_cooling_rate  # noqa: E402
from src.grasp.space_pingpong_scene import QD_MAX, QDD_MAX, QDDD_MAX, Settings, SpacePingPong  # noqa: E402
from src.robot.franka_limits import motion_limits  # noqa: E402
from src.utils import machine_state as ms  # noqa: E402
from src.utils import video_pipeline as vp  # noqa: E402

CAL = HERE / "data" / "calibration.json"


def make_settings(env: str, args) -> Settings:
    cal = json.loads(CAL.read_text())
    return Settings(env=env, sigma_y_cal=float(cal["sigma_y_Pa"]), apex=args.apex, t_end=args.t_end, shell_threads=args.threads,
                    record_closeup=bool(args.video), magnus=not args.no_magnus)


def run(env: str, args) -> Path:
    s = make_settings(env, args)
    dynamic = getattr(args, "arm", "kinematic") == "dynamic"
    if dynamic:
        from src.grasp.space_pingpong_dynamic import DynamicSettings, DynamicSpacePingPong

        sim = DynamicSpacePingPong(s, DynamicSettings(fb_integrator=args.fb_integrator))
    else:
        sim = SpacePingPong(s)
    name = f"{env}_{args.tag}" if getattr(args, "tag", None) else env
    run_dir = Path(args.out) / name if args.out else HERE / "results" / name
    if getattr(args, "tag", None) and run_dir.exists():
        raise SystemExit(f"{run_dir} exists: result folders are never overwritten")
    run_dir.mkdir(parents=True, exist_ok=True)
    fps = s.fps
    T, Q, X, Vv, A, QD, QDD, BASE = [], [], [], [], [], [], [], []
    T1k, Q1k, J1k = [], [], []

    def record():
        q = sim.q_actual if dynamic else sim.traj.eval(sim.t)[0]
        T.append(sim.t)
        Q.append(q)
        X.append(sim.x.copy())
        Vv.append(sim.v.copy())
        A.append(sim.aero_now())
        if dynamic and sim.arm.floating:
            BASE.append(np.concatenate([sim.arm.s.p, sim.arm.s.R.ravel()]))

    m0 = ms.snapshot()
    record()
    n = int(round(s.t_end * fps))
    wall_rec = 0.0
    for k in range(n):
        t_prev = sim.t
        sim.step(1.0 / fps)
        t0 = time.perf_counter()
        record()
        if not dynamic:
            for f in np.linspace(0.0, 1.0, 9, endpoint=False):              # joint speed and acceleration sampled at 540 Hz
                _, qd, qdd = sim.traj.eval(sim.t - f / fps)
                QD.append(np.abs(qd) / QD_MAX)
                QDD.append(np.abs(qdd) / QDD_MAX)
            for j in range(int(np.floor(t_prev * 1e3 + 1e-9)) + 1, int(np.floor(sim.t * 1e3 + 1e-9)) + 1):   # the 1 kHz reference
                T1k.append(j * 1e-3)
                Q1k.append(sim.traj.eval(j * 1e-3)[0])
                J1k.append(np.abs(sim.traj.jerk(j * 1e-3)) / QDDD_MAX)
        wall_rec += time.perf_counter() - t0
        if sim.failed:
            print(f"  [{env}] {sim.failed}", flush=True)
            break
    ms.save(run_dir, m0, ms.snapshot())
    if dynamic:
        from src.grasp.space_pingpong_dynamic import dynamic_summary

        QD, QDD = np.abs(np.diff(Q, axis=0)) / np.diff(T)[:, None] / QD_MAX, np.zeros((1, 7))   # unused for the dynamic arm (see dynamic_arm)
    summ = summary(sim, np.array(T), np.array(X), np.array(A), np.array(QD), np.array(QDD))
    summ["wall_recording_s"] = wall_rec
    summ["argv"] = sys.argv
    summ["arm"] = "dynamic" if dynamic else "kinematic"
    summ["planning"] = {"plans": len(sim.plans), "replanned_for_limits": sum(1 for p in sim.plans if p.get("hit_lower_m", 0.0) or p.get("vz_scale", 1.0) != 1.0),
                        "replanned_hit_lower": sum(1 for p in sim.plans if p.get("hit_lower_m", 0.0)),
                        "replanned_vz_lowered": sum(1 for p in sim.plans if p.get("vz_scale", 1.0) != 1.0),
                        "passive_blocks": sum(1 for p in sim.plans if p.get("vz_scale", 1.0) < 0.0),
                        "all_within_limits": all(p.get("limits_ok", True) for p in sim.plans if not p.get("rejected", False)),
                        "rejected_no_feasible_plan": sum(1 for p in sim.plans if p.get("rejected", False)),
                        "first_rejection_t": next((p["t_plan"] for p in sim.plans if p.get("rejected", False)), None),
                        "plan_acc_fraction_max": max((p["limits"]["acc"] for p in sim.plans if "limits" in p and not p.get("rejected")), default=None),
                        "plan_jerk_fraction_max": max((p["limits"]["jerk"] for p in sim.plans if "limits" in p and not p.get("rejected")), default=None),
                        "plans_all": [{k: v for k, v in p.items() if k not in ("q_hit", "qd_hit")} for p in sim.plans]}
    if dynamic:
        summ["dynamic_arm"] = dynamic_summary(sim)
        summ["system"] = summ["system"].replace("Franka Panda (kinematic, joint position control)", "Franka Panda (dynamic: Featherstone, computed torque at 1 kHz, "
                                                + ("free-floating base" if sim.arm.floating else "fixed base") + ", 80.8 g wooden bat as payload)")
        summ["dynamic_arm"]["hits"] = sim.hit_log
        summ["panda"] = {"note": "dynamic arm: the limit check of the 1 kHz reference and of the measured joints is dynamic_arm.franka_limits"}
        summ["wall_physics_s"] = sim.wall_total + sim.wall_arm                  # ball, shell, planner (wall_total) and the arm steps
        summ["physics_rtf"] = sim.t / summ["wall_physics_s"]
        summ["physics_rtf_note"] = "machine loaded (other jobs running), not a timing"
    else:
        summ["panda"]["franka_limits_1kHz_reference"] = motion_limits(np.array(T1k), np.array(Q1k)) if len(T1k) > 4 else None
        summ["panda"]["max_joint_jerk_over_limit_analytic"] = float(np.max(J1k)) if J1k else None
        summ["panda"]["joint_acc_limits_rad_s2"] = QDD_MAX.tolist()
        summ["panda"]["joint_jerk_limits_rad_s3"] = QDDD_MAX.tolist()
    (run_dir / "summary.json").write_text(json.dumps(summ, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))
    static, meta = {}, {"env": env, "radius": sim.R, "paddle_offset": s.paddle_offset, "paddle_radius": s.paddle_radius, "home": list(s.home),
                        "z_wall": sim.z_wall}
    first = next((i for i in sim.impacts if i.surface == "paddle" and i.record is not None), None)
    if first is not None:
        rc = first.record
        static.update(snaps=np.asarray(rc["snapshots"], np.float32), snap_t=np.asarray(rc["times"], float), X0=sim.shell.X0, Q=sim.shell.Q)
        meta["closeup"] = {"t": first.t, "tau_first": float(rc["t_first_contact"]), "x_hit": first.pos.tolist(), "R": np.asarray(rc["R"]).tolist(),
                           "v_rel": np.asarray(rc["v_rel"]).tolist(), "u": first.u.tolist(), "radius": sim.R, "thickness": rc["thickness"]}
    arrays = {"q": np.array(Q, np.float32), "ball": np.array(X, np.float32), "vel": np.array(Vv, np.float32), "aero": np.array(A, np.float32)}
    units = {"q": "rad", "ball": "m", "vel": "m/s", "aero": "N, N, -"}
    if BASE:
        arrays["base"] = np.array(BASE, np.float32)
        units["base"] = "m (origin), - (rotation base->world, row-major)"
        meta["floating_base"] = True
    meta["arm"] = "dynamic" if dynamic else "kinematic"
    vp.save_states(run_dir / "states", arrays, times=T, static=static, meta=meta, units=units)
    if dynamic:
        L = sim.log
        np.savez_compressed(run_dir / "arm_log.npz", t=np.array(L["t"]), q=np.array(L["q"]), qd=np.array(L["qd"]), q_ref=np.array(L["q_ref"]),
                            tau=np.array(L["tau"]), base_p=np.array(L["base_p"]) if L["base_p"] else np.zeros((0, 3)),
                            base_R=np.array(L["base_R"]) if L["base_R"] else np.zeros((0, 3, 3)),
                            H=np.array(L["H"]) if L["H"] else np.zeros((0, 4)), L=np.array(L["L"]) if L["L"] else np.zeros((0, 4)))
    print(f"[{env}] {'kept the ball' if not sim.failed else 'LOST the ball'}: {summ['paddle_impacts']} paddle impacts in {sim.t:.2f} s, "
          f"apex {summ['apex_mean_after_2_m']}, airtime {summ['airtime_mean_s']}, physics {summ['physics_rtf']:.2f}x real time -> {run_dir}", flush=True)
    return run_dir


def summary(sim: SpacePingPong, T, X, A, QD, QDD) -> dict:
    env, b, s = sim.env, sim.ball, sim.s
    pi = [i for i in sim.impacts if i.surface == "paddle"]
    ti = [i.t for i in pi]
    air = np.diff(ti) if len(ti) > 1 else np.array([])
    pre = sim.shell.preloaded_engine(1e-4)[2]
    dp = b.p_gas - env.p
    rm = b.radius - 0.5 * sim.shell.thickness
    apex = [a for a in sim.apexes]
    rises = np.array([a[2] for a in apex])
    flying = np.linalg.norm(X - np.asarray(s.home) - [0, 0, sim.R], axis=1) > 0.005
    g_eff = env.g
    vac_air = 2 * np.sqrt(2 * s.apex / g_eff) if g_eff > 0 else None
    weight = b.mass * max(g_eff, 1e-12)
    U = np.linalg.norm(np.diff(X, axis=0), axis=1) / np.maximum(np.diff(T), 1e-12)
    out = {
        "example": "space_pingpong", "env_key": env.name,
        "system": "Franka Panda (kinematic, joint position control) with a rigid flat blade keeps a 40 mm 2.7 g ping-pong ball bouncing; ball: "
                  "ABS shell FEM 600 BLT elements (C++), rigid-body projection, sealed air as an enclosed adiabatic gas; flight: rigid ball with "
                  "drag Cd(Re), Magnus (Loth 2008), buoyancy, added mass",
        "environment": {"name": env.label, "g": env.g, "p_Pa": env.p, "T_air_K": env.T_air, "rho_kg_m3": env.rho, "mu_Pa_s": env.mu,
                        "sound_speed_m_s": env.sound_speed, "T_ball_K": env.T_ball, "notes": env.notes},
        "settings": {"apex": s.apex, "home": list(s.home), "t_end": s.t_end, "paddle_radius": s.paddle_radius, "mu": s.mu, "h": s.h,
                     "sigma_y_cal_Pa": s.sigma_y_cal, "magnus": s.magnus, "shell_threads": s.shell_threads, "start_offset": list(s.start_offset)},
        "ball": {"T_K": b.T, "radius_mm": 1e3 * b.radius, "wall_mm": 1e3 * sim.shell.thickness, "E_GPa": b.E / 1e9, "E_ratio_to_23C": b.E_ratio,
                 "sigma_y_MPa": b.sigma_y / 1e6, "mass_shell_g": 1e3 * b.mass_shell, "mass_gas_mg": 1e6 * b.mass_gas, "p_gas_kPa": b.p_gas / 1e3,
                 "overpressure_kPa": dp / 1e3, "hoop_stress_MPa": hoop_stress(dp, rm, sim.shell.thickness) / 1e6,
                 "hoop_stress_model_MPa": pre.get("hoop_stress_mean", 0.0) / 1e6, "hoop_over_yield": hoop_stress(dp, rm, sim.shell.thickness) / b.sigma_y,
                 "radial_growth_um": 1e6 * pre.get("radial_growth", 0.0),
                 "inertia_model_kg_m2": float(np.trace(sim.shell.model_inertia()) / 3.0),
                 "radiative_cooling_K_per_s_in_shade": radiative_cooling_rate(env.T_ball) if env.vacuum else None},
        "kept_ball": sim.failed is None, "failure": sim.failed, "sim_time_s": sim.t,
        "paddle_impacts": len(pi), "wall_impacts": sum(1 for i in sim.impacts if i.surface == "wall"),
        "paddle_impact_times": ti,
        "impacts": [{"t": i.t, "surface": i.surface, "v_in": i.v_in.tolist(), "v_out": i.v_out.tolist(), "omega_out": i.omega_out.tolist(),
                     "u": i.u.tolist(), "n": i.n.tolist(), "e": i.e, "t_contact_ms": 1e3 * i.t_contact, "peak_force_N": i.peak_force,
                     "strain_max": i.strain_max, "gas_p_max_kPa": i.gas_p_max / 1e3, "plastic_mJ": 1e3 * i.plastic_J,
                     "viscous_mJ": 1e3 * i.viscous_J, "wall_s": i.wall_s}
                    for i in sim.impacts],
        "e_paddle_mean": float(np.mean([i.e for i in pi])) if pi else None,
        "impact_speed_mean": float(np.mean([np.linalg.norm(i.v_in - i.u) for i in pi])) if pi else None,
        "peak_force_mean_N": float(np.mean([i.peak_force for i in pi])) if pi else None,
        "t_contact_mean_ms": float(1e3 * np.mean([i.t_contact for i in pi])) if pi else None,
        "spin_max_rad_s": float(max((np.linalg.norm(i.omega_out) for i in sim.impacts), default=0.0)),
        "apex_events": apex, "apex_mean_after_2_m": float(rises[2:].mean()) if len(rises) > 2 else None,
        "apex_std_after_2_m": float(rises[2:].std()) if len(rises) > 2 else None,
        "airtime_mean_s": float(air[2:].mean()) if len(air) > 2 else None, "airtime_std_s": float(air[2:].std()) if len(air) > 2 else None,
        "airtime_vacuum_formula_s": vac_air,
        "drag_max_N": float(A[:, 0].max()), "drag_mean_in_flight_N": float(A[flying, 0].mean()) if flying.any() else 0.0,
        "drag_max_over_weight": float(A[:, 0].max() / weight) if env.g > 0 else None,
        "magnus_max_N": float(A[:, 1].max()), "Re_max": float(A[:, 2].max()), "Mach_max": float(U.max() / env.sound_speed) if not env.vacuum else 0.0,
        "flight_time_fraction_Re_above_2000": float((A[:, 2] > 2000).mean()),
        "panda": {"max_joint_speed_over_limit": float(QD.max()), "max_joint_acc_over_limit": float(QDD.max()),
                  "joint_speed_limits_rad_s": QD_MAX.tolist(), "joint_acc_limits_rad_s2": QDD_MAX.tolist()},
        "wall_physics_s": sim.wall_total, "wall_shell_s": sim.wall_shell, "physics_rtf": sim.t / sim.wall_total,
        "plans": sim.plans[-3:], "e_estimate_final": sim.e_est, "kz_final": sim.kz,
        "Re_at_impact_speed": describe(env, 2.4)["Re"] if not env.vacuum else 0.0,
    }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="examples/g_space_pingpong/space_pingpong.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", default="earth", choices=list(ENVIRONMENTS) + ["all"])
    ap.add_argument("--t-end", type=float, default=12.0, help="simulated time [s]")
    ap.add_argument("--apex", type=float, default=0.30, help="target rise of the ball centre above the impact [m] (orbit: the wall distance)")
    ap.add_argument("--threads", type=int, default=4, help="OpenMP threads of the C++ shell engine during an impact")
    ap.add_argument("--no-magnus", action="store_true")
    ap.add_argument("--video", action="store_true", help="also render the clips and the videos (and, with --env all, the 2 x 2 comparison)")
    ap.add_argument("--no-render", action="store_true", help="with --video: only simulate and save the states (with the close-up snapshots); "
                                                             "render later with space_pingpong_clips.py (run_timed.py does this)")
    ap.add_argument("--interactive", action="store_true", help="live window instead of the headless run")
    ap.add_argument("--out", default=None, help="output root (default examples/g_space_pingpong/results)")
    ap.add_argument("--arm", default="kinematic", choices=["kinematic", "dynamic"], help="kinematic (perfect tracking) or the dynamic arm")
    ap.add_argument("--fb-integrator", default="rk4", choices=["rk4", "euler"], help="orbit, dynamic arm: integrator of the floating base")
    ap.add_argument("--tag", default=None, help="results go to <out>/<env>_<tag> (never overwritten)")
    args = ap.parse_args(argv)
    envs = list(ENVIRONMENTS) if args.env == "all" else [args.env]
    if args.arm == "dynamic" and args.interactive:
        ap.error("--interactive runs the kinematic arm only")
    if args.arm == "dynamic" and args.video and not args.no_render and "orbit" in envs:
        ap.error("the clip renderer does not draw the floating base of orbit yet: use --no-render (the states hold the base pose)")
    if args.interactive:
        from live import run_live

        return run_live(make_settings(envs[0], args))
    dirs = {e: run(e, args) for e in envs}
    if args.video and not args.no_render:
        import space_pingpong_clips as sc

        for e, d in dirs.items():
            t0 = time.perf_counter()
            sc.render_clips(d)
            sc.assemble(d)
            print(f"  [{e}] videos -> {d} ({time.perf_counter() - t0:.0f} s)", flush=True)
        if len(dirs) == 4:
            print(sc.assemble_grid(dirs, (Path(args.out) if args.out else HERE / "results") / "comparison"))
    return dirs


if __name__ == "__main__":
    main()
