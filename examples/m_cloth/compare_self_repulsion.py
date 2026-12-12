"""Paired 1 ms cloth contact benchmark from archived grasp and fold states."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from cloth import HERE, SceneSettings, make_scene
from src.cloth.check import edge_triangle_intersections, layered_fraction

DATA = HERE / "results" / "handkerchief"
OUTPUT = HERE / "results" / "self_repulsion"
H = 0.001


def positions(index, count):
    chunks = json.loads((DATA / "states/index.json").read_text())["chunks"]
    result = []
    for chunk in chunks:
        left = max(index, chunk["start"])
        right = min(index + count, chunk["end"])
        if right > left:
            with np.load(DATA / "states" / chunk["file"]) as f:
                result.extend(f["x"][left - chunk["start"]:right - chunk["start"]].astype(float))
    assert len(result) == count
    return result


def restore(start):
    sc = make_scene(SceneSettings(solver="mujoco", h=H, threads=8, books=False))
    idx = start - 1
    prev2, prev, curr = positions(idx - 2, 3)
    sc.tick = start * sc.TICKS
    sc.t = sc.cloth.t = start * H
    sc.cloth.x, sc.cloth.v = curr, (curr - prev) / H
    with np.load(DATA / "log.npz") as log:
        r = sc.robot
        r.z, r.zd, r.tau = (log[key][idx].copy() for key in ("z", "zd", "tau"))
        r.ctrl.tau_prev = r.tau[:7].copy()
        assert log["grip_state"][idx] == "pressing"
        r.ctrl.grip_mode, r.ctrl.grasp_state = "grasp", "pressing"
        r.ctrl.v_grip = -sc.s.grasp_speed
        sc.cloth.qacc_warm = np.r_[((curr - 2 * prev + prev2) / H**2).ravel(),
                                     (r.zd - log["zd"][idx - 1]) / H]
    return sc


def pad_markers(sc, markers=None):
    # Track the same material points in the two initial pad footprints.
    pads = [g for g in sc.mj_geoms() if g.name.endswith("_pad")]
    assert len(pads) == 2
    coords, selected = [], []
    x = sc.cloth.x
    for i, g in enumerate(pads):
        local = (x - g.pos) @ g.R
        thin = int(np.argmin(g.size))
        plane = np.arange(3) != thin
        if markers is None:
            inside = np.all(np.abs(local[:, plane]) < 0.8 * np.array(g.size)[plane], axis=1)
            face_distance = np.abs(np.abs(local[:, thin]) - g.size[thin])
            ids = np.flatnonzero(inside & (face_distance < 0.001))
            if not len(ids):
                raise RuntimeError(f"No markers at pad {g.name}")
        else:
            ids = markers[i]
        selected.append(ids)
        coords.append(local[ids][:, plane])
    return selected, np.concatenate(coords)


def sample(phase, start, steps, gain):
    # Both solvers start with the same warm-up, using Newton until the fork.
    sc = restore(start - 10)
    for _ in range(10):
        sc.step()
    sc.cloth.e.self_repulsion_gain = gain
    ids, local0 = pad_markers(sc)
    ms = []
    self_pairs = []
    overlaps = []
    crossings = []
    iterations = []
    normal_force = []
    slip = []
    for i in range(steps):
        begin = perf_counter()
        info = sc.step()
        ms.append(1000 * (perf_counter() - begin))
        if not info.converged:
            raise RuntimeError(f"Step failed at {sc.t}")
        self_pairs.append(info.n_self)
        iterations.append(info.newton)
        overlaps.append(-1000 * sc.log["pen_geom"][-1][-1])
        normal_force.append(np.abs(sc.F[:, 0]).mean())
        if (i + 1) % 25 == 0 or i == steps - 1:
            x = sc.cloth.x
            if not np.isfinite(x).all():
                raise FloatingPointError(f"Nonfinite positions at {sc.t}")
            crossings.append(edge_triangle_intersections(x, sc.mesh.tris, sc.mesh.edges))
            _, local = pad_markers(sc, ids)
            slip.append(float(np.mean(np.linalg.norm(local - local0, axis=1)) * 1000))
    metrics = dict(phase=phase, start_s=start * H, duration_s=steps * H, gain=gain,
                   ms_step=float(np.mean(ms)), rtf=steps / sum(ms), mean_self_pairs=float(np.mean(self_pairs)),
                   peak_overlap_mm=max(overlaps), crossing_frames=sum(c > 0 for c in crossings),
                   checked_frames=len(crossings), max_crossing_pairs=max(crossings),
                   peak_mean_pad_slip_mm=max(slip), marker_count=len(local0),
                   mean_pinch_N=float(np.mean(normal_force)), newton_iterations=float(np.mean(iterations)),
                   final_layered_fraction=layered_fraction(x, sc.mesh.X))
    return metrics, x


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--gains", type=float, nargs="+", default=[0.0, 0.25, 0.75])
    ap.add_argument("--out", type=Path, default=OUTPUT / "windows.json")
    args = ap.parse_args()
    if args.steps <= 0 or args.gains[0] != 0 or not all(np.isfinite(g) and g >= 0 for g in args.gains):
        ap.error("require positive steps and a Newton baseline (first gain = 0)")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for phase, start in (("lift", 7000), ("fold", 12000)):
        for gain in args.gains:
            record, end = sample(phase, start, args.steps, gain)
            if gain == 0:
                baseline = end
            record["end_rms_from_newton_mm"] = float(1000 * np.sqrt(np.mean(np.sum((end - baseline) ** 2, axis=1))))
            records.append(record)
            args.out.write_text(json.dumps(records, indent=2) + "\n")
            print(record, flush=True)


if __name__ == "__main__":
    main()
