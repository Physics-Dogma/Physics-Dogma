"""Paper fold with the coupon contact solver; also measure pad slip from the archived CPU states."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np


from cloth import make_scene, SceneSettings
from compare_self_repulsion import DATA, pad_markers


OUT = Path(__file__).resolve().parent / "results/fold_7200_gpu"


def cpu_archive():
    sc = make_scene(SceneSettings(books=False))
    with np.load(DATA / "log.npz") as f:
        phase, z, force = (f[k] for k in ("phase", "z", "F"))
    idx = json.loads((DATA / "states/index.json").read_text())
    ids = None
    rows = []
    for chunk in idx["chunks"]:
        if chunk["end"] < 4700 or chunk["start"] >= 12600:
            continue
        with np.load(DATA / "states" / chunk["file"]) as f:
            frames = f["x"]
        for k in range(max(4699, chunk["start"]), min(12600, chunk["end"])):
            if (k + 1 - 4700) % 10:
                continue
            sc.robot.z = z[k].copy()
            sc.cloth.x = frames[k - chunk["start"]]
            ids, xy = pad_markers(sc, ids)
            if not rows:
                base = xy.copy()
            delta = np.linalg.norm(xy - base, axis=1) * 1000
            rows.append([k + 1, *np.abs(force[k, :, 0]), delta.mean(), delta.max()])
    result = {
        "marker_ids": [v.tolist() for v in ids],
        "columns": ["step", "left_N", "right_N", "mean_slip_mm", "max_slip_mm"],
    }
    np.savetxt(
        OUT / "cpu_markers.csv",
        rows,
        delimiter=",",
        header=",".join(result["columns"]),
        comments="",
    )
    result["max_marker_mean_mm"] = max(r[-2] for r in rows)
    result["fold_end"] = rows[-1]
    result["rtf"] = json.loads((DATA / "timing.json").read_text())["rtf"]
    (OUT / "cpu.json").write_text(json.dumps(result, indent=2))


def gpu():
    import torch
    from compare_self_repulsion import restore

    sc = restore(args.start) if args.start else make_scene(SceneSettings(books=False))
    existing = sc.cloth

    def factory(model, geoms, opt, flex, self_collide, drag, pinned, arm_diag, native):
        from fold_sparse_gpu import FoldGPU

        e = FoldGPU(model, geoms, opt, flex, self_collide, drag, pinned, arm_diag)
        e.set_levels(sc.mesh.nx, len(arm_diag))
        return e

    with patch("src.cloth.mj_native.make_mj_cloth", factory):
        sc.cloth = sc._make_mj_cloth()
    sc.cloth.x, sc.cloth.v, sc.cloth.t = existing.x, existing.v, sc.t
    if args.start:
        sc.cloth.qacc_warm = existing.qacc_warm
    elapsed = 0.0
    rows = []
    base = None
    ids = [
        np.array(a) for a in json.loads((OUT / "cpu.json").read_text())["marker_ids"]
    ]
    # Always compare the same material points on each finger, including in checkpoint probes.
    if args.start >= 4700:
        _, base = pad_markers(sc, ids)
    tracked = []

    def save(status):
        data = dict(
            start=args.start,
            completed=len(rows),
            elapsed=elapsed,
            rows=rows,
            status=status,
            marker_ids=[v.tolist() for v in ids],
            tracked=tracked,
        )
        target = OUT / (name + ".json")
        temp = target.with_suffix(".tmp")
        temp.write_text(json.dumps(data))
        temp.replace(target)

    name = "full" if not args.start else "probe_" + str(args.start)
    try:
        for k in range(args.start, min(14500, args.start + args.steps)):
            tic = perf_counter()
            info = sc.step()
            torch.cuda.synchronize()
            elapsed += perf_counter() - tic
            if not info.converged:
                raise RuntimeError("nonconvergence")
            slip = None
            if 4700 <= k + 1 <= 12600 and (k + 1 - 4700) % 10 == 0:
                ids, xy = pad_markers(sc, ids)
                if base is None:
                    base = xy.copy()
                slip = float(np.linalg.norm(xy - base, axis=1).mean() * 1000)
                tracked.append([k + 1, xy.tolist()])
            rows.append([k + 1, elapsed, *np.abs(sc.F[:, 0]), slip])
            if len(rows) <= 3 or len(rows) % 10 == 0:
                save("running")
            if len(rows) <= 3 or len(rows) % 100 == 0:
                print(rows[-1], flush=True)
    finally:
        import sys

        exc = sys.exc_info()[1]
        save(type(exc).__name__ + ": " + str(exc) if exc is not None else "complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=["cpu", "gpu"])
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--steps", type=int, default=14500)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    cpu_archive() if args.backend == "cpu" else gpu()
