#!/usr/bin/env python
"""Cloth example: the dynamic Panda pinches a cotton handkerchief hanging over a steel rail, pulls it off, carries it and lays it
down on the table, where it folds onto itself (model, sources, validation and limits: examples/m_cloth/README.md).

    python examples/m_cloth/cloth.py                  # headless run -> examples/m_cloth/results/handkerchief/ (summary.json, log.npz)
    python examples/m_cloth/cloth.py --video          # + states/ (step 1), clips/ (step 2), video_clean.mp4 and video_detailed.mp4 (step 3)
    python examples/m_cloth/cloth.py --interactive    # live window (T: real time / fast, Space: pause, Esc: close)
    python examples/m_cloth/cloth_clips.py examples/m_cloth/results/handkerchief   # steps 2 and 3 again from the saved states

Options: ``--solver`` (default ``mujoco``: MuJoCo's algorithm; ``ipc-newton`` the converged IPC solver; ``vbd``), ``--N`` nodes per side
(default 61: 4.17 mm elements, README "Mesh"), ``--contact`` and ``--flex-radius`` (MuJoCo's contact parameters), ``--h`` cloth step
(default 1 ms for mujoco and vbd, 5 ms for ipc-newton), ``--tol-v`` / ``--tol-f`` Newton tolerances (ipc-newton),
``--python`` (the Python reference engine, slow), ``--t-end``, ``--out``. The initial state (the cloth settled on the rail, 2 s of the
same model with the robot at rest) is computed once and kept in ``examples/m_cloth/data/settled_<N>.npy``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from src.cloth.check import edge_triangle_intersections, layered_fraction  # noqa: E402
from src.cloth.scene import ClothScene, SceneSettings  # noqa: E402
from src.utils import machine_state as ms  # noqa: E402
from src.utils import video_pipeline as vp  # noqa: E402

PHASES = ["Idle", "Approach", "Insert", "Close", "Hold", "Lift", "Carry", "Lay out", "Fold", "Release", "Retreat"]


def engine_name(sc) -> str:
    s, n = sc.s, type(sc.cloth).__name__
    if s.solver == "isaac":
        return "Isaac Sim / PhysX 5 surface deformable GPU (Warp)" if n == "IsaacClothWarp" else "Isaac Sim / PhysX 5 surface deformable Python reference"
    if s.solver == "mujoco":
        return "MuJoCo algorithm C++" if n == "ClothMJ" else "MuJoCo algorithm Python reference"
    if s.solver == "vbd":
        return "VBD GPU (Warp)" if n == "ClothVBD" else "VBD Python reference"
    return "IPC Newton C++" if hasattr(sc.cloth, "e") else "IPC Newton Python reference"


def settings_from(a) -> SceneSettings:
    s = SceneSettings()
    s.N = a.N
    s.solver = a.solver
    s.iterations = a.iterations
    s.h = a.h if a.h is not None else (1.0e-3 if a.solver in ("vbd", "mujoco") else 1.0 / 60.0 if a.solver == "isaac" else 5.0e-3)
    s.isaac_iters = a.isaac_iters
    s.pad_contact = a.pad_contact
    s.mj_contact = a.mj_contact
    s.flex_radius = a.flex_radius
    s.mj_gripper = a.mj_gripper
    s.tol_v = a.tol_v
    s.integrator = a.integrator
    if a.threads:
        s.threads = a.threads
    s.native = False if a.python else None
    if a.t_end is not None:
        s.t_end = a.t_end
    return s


def settled_state(s: SceneSettings, refresh: bool = False) -> np.ndarray:
    """Cloth settled on the rail (``settle_s`` of the same model, the robot at rest away from it), cached per mesh."""
    f = HERE / "data" / (f"settled_mj_{s.mj_contact}_r{1e6 * s.flex_radius:.0f}um_{s.N}.npy" if s.solver == "mujoco" else
                         f"settled_isaac_{s.N}_it{s.isaac_iters}.npy" if s.solver == "isaac" else f"settled_{s.N}.npy")
    if f.exists() and not refresh:
        x = np.load(f)
        if x.shape == (s.N * s.N, 3):
            return x
    print(f"[cloth] settling the cloth on the rail ({s.settle_s:.1f} s of simulated time) -> {f}", flush=True)
    sc = ClothScene(s)
    x = sc.settle()
    f.parent.mkdir(exist_ok=True)
    np.save(f, x)
    return x


def make_scene(s: SceneSettings, tol_f: float | None = None) -> ClothScene:
    if tol_f is not None:
        s.tol_f = tol_f
    sc = ClothScene(s, settled=settled_state(s))
    sc.plan()
    return sc


def run(sc: ClothScene, frames: list | None = None, progress: float = 0.5, step_times: list | None = None) -> dict:
    """Simulate to ``t_end`` (physics only inside the timed loop); every step's state is appended to ``frames`` when given."""
    s = sc.s
    wall = 0.0
    t_next = progress
    n = 0
    while sc.t < s.t_end - 1e-9:
        t0 = time.perf_counter()
        sc.step()
        elapsed = time.perf_counter() - t0
        wall += elapsed
        if step_times is not None:
            step_times.append(elapsed)
        n += 1
        if frames is not None:
            frames.append(dict(x=sc.cloth.x.astype(np.float32), q=sc.robot.z[:7].copy(), s=float(sc.robot.z[7]), F=sc.F.copy(),
                               phase=PHASES.index(sc.log["phase"][-1])))
        if progress and sc.t >= t_next - 1e-9:
            L = sc.log
            print(f"  t {sc.t:5.2f} s  {L['phase'][-1]:9s} newton {np.mean(L['newton'][-20:]):4.1f}  interface {np.mean(L['iface'][-20:]):.2f}  "
                  f"contacts {L['contacts'][-1]:4d}  pinch {np.abs(sc.F[:, 0]).mean():5.2f} N  physics wall {wall:6.1f} s", flush=True)
            t_next += progress
    return dict(wall_s=wall, steps=n)


def _candidate_pairs(x, m, e) -> int:
    """Number of edge-triangle candidates of the crossing check (src/cloth/check.py) for the state x (its cost)."""
    from scipy.spatial import cKDTree
    cen = x[m.tris].mean(axis=1)
    rad = np.linalg.norm(x[m.tris] - cen[:, None, :], axis=2).max()
    mid = 0.5 * (x[e[:, 0]] + x[e[:, 1]])
    half = 0.5 * np.linalg.norm(x[e[:, 1]] - x[e[:, 0]], axis=1).max()
    return int(cKDTree(cen).query_ball_point(mid, float(rad + half), return_length=True).sum())


def summarize(sc: ClothScene, res: dict, frames: list | None) -> dict:
    L = {k: np.asarray(v) for k, v in sc.log.items() if k not in ("phase", "grip_state")}
    ph = np.asarray(sc.log["phase"])
    m = sc.mesh
    x = sc.cloth.x
    e = m.edges
    l0 = np.linalg.norm(m.X[e[:, 1]] - m.X[e[:, 0]], axis=1)
    strain = [float(np.abs(np.linalg.norm(f["x"][e[:, 1]] - f["x"][e[:, 0]], axis=1) / l0 - 1).max()) for f in frames] if frames else []
    held = np.isin(ph, ["Hold", "Lift", "Carry"])
    Fz = L["F"][:, :, 2].sum(axis=1)
    # crossing check every 20th frame; frames with an edge stretched beyond 10 x its rest length (a cloth torn apart, e.g. the isaac
    # solver with few iterations; limit 3 x) or with more than 1e6 edge-triangle candidates (a crumpled cloth) are skipped: the check's neighbour search grows with the longest edge (crossing_frames_skipped)
    sel = [f for f in frames[::20]] if frames else []
    ok = [f for f in sel if (np.linalg.norm(f["x"][e[:, 1]] - f["x"][e[:, 0]], axis=1) / l0).max() < 3.0 and _candidate_pairs(f["x"], m, e) < 1e6]
    checks = [edge_triangle_intersections(f["x"], m.tris, e) for f in ok]
    S = dict(case="handkerchief", settings=asdict(sc.s), fabric=sc.params.fabric.name, nodes=int(m.n), triangles=int(len(m.tris)),
             edge_length_mm=round(1e3 * float(l0.mean()), 3), cloth_mass_g=round(1e3 * float(sc.cloth.m.sum()), 3),
             sim_s=float(sc.t), physics_wall_s=float(res["wall_s"]), steps=int(res["steps"]),
             newton_mean=float(L["newton"].mean()), newton_max=int(L["newton"].max()), interface_mean=float(L["iface"].mean()),
             interface_max=int(L["iface"].max()), cut_depth_max=int(L["cut"].max()), steps_cut=int((L["cut"] > 0).sum()),
             cloth_steps=int(sc.n_cloth_steps), pinch_force_N=dict(mean_held=float(np.abs(L["F"][held, :, 0]).mean()) if held.any() else None),
             vertical_pad_force_held_N=dict(mean=float(Fz[held].mean()) if held.any() else None, cloth_weight=float(sc.cloth.m.sum() * 9.80665)),
             edge_strain_max=max(strain) if strain else None, edge_strain_p99=float(np.percentile(strain, 99)) if strain else None,
             layered_fraction_end=layered_fraction(x, m.X), intersections_checked_frames=len(checks), crossing_frames_skipped=len(sel) - len(ok),
             intersections_found=int(sum(checks)), ik_error_m=float(sc.ik_err),
             wall_arm_s=float(sc.wall["arm"]), wall_cloth_s=float(sc.wall["cloth"]))
    return S


def save_states(out: Path, sc: ClothScene, frames: list) -> dict:
    m = sc.mesh
    s = sc.s
    arrays = dict(x=np.stack([f["x"] for f in frames]), q=np.stack([f["q"] for f in frames]), s=np.array([f["s"] for f in frames]),
                  F=np.stack([f["F"] for f in frames]), newton=np.asarray(sc.log["newton"]), contacts=np.asarray(sc.log["contacts"]))
    rc, ax = np.asarray(s.rail_c), np.array([0.0, 0.5 * s.rail_len, 0.0])
    static = dict(tris=m.tris, edges=m.edges, X_rest=m.X, uv=m.uv, rail=np.array([rc - ax, rc + ax]), rail_r=np.array(s.rail_r),
                  table_lo=np.array(s.table_lo), table_hi=np.array(s.table_hi), pad_half=np.array(sc.pads.half),
                  x0=np.asarray(frames[0]["x"]))
    meta = dict(settings=asdict(s), fabric=sc.params.fabric.name, phases=[asdict(p) | dict(p0=None, p1=None) for p in sc.phases],
                h=s.h, L=s.L, N=s.N, grip_force=s.grip_force)
    times = np.asarray(sc.log["t"])
    return vp.save_states(out / "states", arrays, times=times, phases=PHASES, phase_ids=[f["phase"] for f in frames], static=static,
                          meta=meta, units=dict(x="m (world)", q="rad", s="m (each finger)", F="N (force of the cloth on the left, right pad)"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--N", type=int, default=61)
    ap.add_argument("--solver", choices=["mujoco", "vbd", "ipc-newton", "isaac"], default="mujoco",
                    help="mujoco: MuJoCo's algorithm (C++, default, README); ipc-newton: the converged IPC / Newton solver (C++); "
                         "vbd: Vertex Block Descent on the GPU as in "
                         "NVIDIA Newton (not converged for the measured cotton, README 'Fast solver'); isaac: Isaac Sim / PhysX 5 "
                         "surface deformable (FEM cloth) on the GPU with Isaac's defaults (README 'Isaac solver')")
    ap.add_argument("--isaac-iters", type=int, default=16, help="isaac: solver position iterations (TGS sub-steps; Isaac default 16)")
    ap.add_argument("--contact", dest="mj_contact", choices=["step", "default", "resolved", "hard", "pads-rigid"], default="step",
                    help="mujoco: MuJoCo contact parameters (SceneSettings.mj_contact; README): step (default), default, resolved, hard, pads-rigid")
    ap.add_argument("--pad-contact", choices=["rigid", "default"], default="rigid",
                    help="mujoco with --contact default: the finger pads in the rigid limit or with the defaults")
    ap.add_argument("--gripper", dest="mj_gripper", choices=["menagerie", "mesh", "padbox", "box"], default=SceneSettings.mj_gripper,
                    help="mujoco: collision geoms of the Franka Hand (README 'Gripper'): the Menagerie's own collision set (finger_0.obj hull, "
                         "its five fingertip boxes, hand.stl hull), the hulls of the real meshes (finger_1.obj pad, finger_0.obj, hand.stl), "
                         "the real pad's bounding box with the two hulls (padbox), or the earlier bounding boxes")
    ap.add_argument("--flex-radius", type=float, default=SceneSettings.flex_radius, help="mujoco: flex radius (collision half thickness) [m]")
    ap.add_argument("--iterations", type=int, default=10, help="VBD iterations per step (Newton SolverVBD default 10)")
    ap.add_argument("--h", type=float, default=None, help="cloth step [s] (default 1 ms for vbd, 5 ms for ipc-newton)")
    ap.add_argument("--tol-v", type=float, default=1e-3)
    ap.add_argument("--tol-f", type=float, default=None)
    ap.add_argument("--integrator", choices=["bdf2", "euler"], default="bdf2")
    ap.add_argument("--threads", type=int, default=None, help="OpenMP threads (results are bit-identical for any number)")
    ap.add_argument("--t-end", type=float, default=None)
    ap.add_argument("--python", action="store_true", help="Python reference engine (slow)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--states", action="store_true", help="save the states (step 1) without rendering")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--no-render", action="store_true", help="with --video: only the states")
    a = ap.parse_args(argv)
    s = settings_from(a)
    if a.interactive:
        import cloth_live
        cloth_live.run_live(make_scene(s, a.tol_f))
        return 0
    out = Path(a.out) if a.out else HERE / "results" / ("handkerchief_isaac" if (a.solver == "isaac" and a.N == 61 and a.isaac_iters == 16)
                                                     else f"handkerchief_isaac_N{a.N}_it{a.isaac_iters}" if a.solver == "isaac" else
                                                     "handkerchief" if (a.N == 61 and a.solver == "mujoco" and a.mj_contact == "step"
                                                                 and abs(a.flex_radius - SceneSettings.flex_radius) < 1e-12) else f"handkerchief_{a.solver}_N{a.N}")
    out.mkdir(parents=True, exist_ok=True)
    sc = make_scene(s, a.tol_f)
    eng = engine_name(sc)
    _unused = ("MuJoCo algorithm C++" if type(sc.cloth).__name__ == "ClothMJ" else "MuJoCo algorithm Python reference") \
        if s.solver == "mujoco" else ("VBD GPU (Warp)" if type(sc.cloth).__name__ == "ClothVBD" else "VBD Python reference") if s.solver == "vbd" else \
        ("IPC Newton C++" if hasattr(sc.cloth, "e") else "IPC Newton Python reference")
    print(f"[cloth] {sc.mesh.n} nodes, {len(sc.mesh.tris)} triangles, h {s.h * 1e3:.1f} ms, {eng}"
          f"{f', {s.iterations} iterations' if s.solver == 'vbd' else ''}{f', {s.isaac_iters} position iterations' if s.solver == 'isaac' else ''} -> {out}", flush=True)
    frames: list = []
    m0 = ms.snapshot()
    res = run(sc, frames)
    ms.save(out, m0, ms.snapshot())
    S = summarize(sc, res, frames)
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=float))
    np.savez_compressed(out / "log.npz", **{k: np.asarray(v) for k, v in sc.log.items() if k not in ("phase", "grip_state")},
                        phase=np.asarray(sc.log["phase"]), grip_state=np.asarray(sc.log["grip_state"]))
    print(f"[cloth] done: {S['sim_s']:.2f} s simulated, Newton {S['newton_mean']:.1f} per step (max {S['newton_max']}), "
          f"interface {S['interface_mean']:.2f}, largest edge strain {S['edge_strain_max']:.2e}, layered {S['layered_fraction_end']:.2f}, "
          f"intersections {S['intersections_found']} in {S['intersections_checked_frames']} frames", flush=True)
    if a.video or a.states:
        idx = save_states(out, sc, frames)
        print(f"[cloth] states: {idx['n_frames']} frames, {idx['mb']} MB", flush=True)
        if a.video and not a.no_render:
            subprocess.run([sys.executable, str(HERE / "cloth_clips.py"), str(out)], check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
