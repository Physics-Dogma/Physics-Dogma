"""Measure the two hybrid routes and ablate only the per-step conflict test."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np
import warp as wp
import dent_cell_refinement as d
from dent_compact_profile import sample, timed_graph
from dent_contact_islands import check_candidates


def detector(e, shell):
    islands = shell.islands
    state = wp.empty_like(islands.state)
    ids = wp.empty_like(islands.active_ids)
    masks = wp.empty_like(islands.masks)
    fail = wp.zeros_like(islands.failed)
    count = state[:1]
    graphs = {}
    for mode in ("production", "list_full_clear", "list_count_clear", "mask_only"):
        with wp.ScopedCapture(device=e.dev) as cap:
            for _ in range(16):
                if mode in ("production", "list_full_clear"):
                    state.zero_()
                elif mode == "list_count_clear":
                    count.zero_()
                wp.launch(
                    check_candidates,
                    e.N,
                    [
                        e.x,
                        e.v,
                        e.dt_arr,
                        e.node_thick,
                        islands.included,
                        islands.master,
                        e.pp,
                        e.pn,
                        e.bp,
                        e.br,
                        e.bR,
                        e.bh,
                        e.P,
                        e.NB,
                        islands.reach,
                        fail,
                        True,
                        masks,
                        mode != "mask_only",
                        shell.support,
                        shell.weight,
                        state,
                        ids,
                        mode == "production",
                        False,
                    ],
                    device=e.dev,
                )
        graphs[mode] = cap.graph
    # Interleave the controls, giving each the same warm-cache treatment.
    times = {mode: [] for mode in graphs}
    modes = list(graphs)
    for k in range(8):
        for mode in modes[k % 4 :] + modes[: k % 4]:
            wp.capture_launch(graphs[mode])
            times[mode].append(timed_graph(e, graphs[mode], 8) / 16)
    return {k: float(np.median(v)) for k, v in times.items()}


def run(kind, out):
    world, dirs, times, travel = d.scene()
    e = world.eng
    e.graph_blocks = 1
    shell = d.CellShell(world, 2, kind) if kind in ("hybrid", "fused") else None
    sample_ids = set(((np.arange(40) + 0.5) * len(times) / 40).astype(int))
    intervals = []
    samples = []
    check = 0.0005
    with TemporaryDirectory() as tmp:
        for i, (t, h, ds) in enumerate(
            zip(times, np.diff(times, prepend=0.0), np.diff(travel, prepend=0.0))
        ):
            e.set_body_velocities(dirs * (ds / h))
            limit = e.stable_dt(1.0)
            if shell:
                limit = min(limit, shell.skin.stable_dt(1.0))
            n = 100 * max(1, int(np.ceil(h / (100 * 0.9 * limit) - 1.0e-10)))
            e.set_dt(h / n)
            e.reset_body_impulse()
            if i in sample_ids:
                row = sample(e, None, n, Path(tmp) / "trace.json")
                if shell:
                    row["detector_us"] = detector(e, shell)
                    row["route_end"] = int(shell.islands.routes.numpy()[3])
                samples.append(dict(interval=i, **row))
                wall = None
            else:
                tic = perf_counter()
                e.step(n)
                e.synchronize()
                wall = (perf_counter() - tic) * 1e6
            intervals.append([n, wall])
            if t >= check:
                if shell:
                    shell.islands.verify()
                    shell.mark(1.0, t)
                    shell.islands.update(shell)
                check += 0.0005
    result = dict(intervals=intervals, samples=samples)
    if shell:
        shell.islands.verify()
        counts = shell.islands.routes.numpy().tolist()
        assert sum(counts[:2]) == sum(x[0] for x in intervals)
        result["routes"] = counts
    out.write_text(json.dumps(result))
    print(kind, len(intervals), len(samples), result.get("routes"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["hybrid", "uniform", "fused"])
    args = parser.parse_args()
    run(
        args.kind,
        Path(__file__).parent
        / "results"
        / ("cell_refine_fused" if args.kind == "fused" else "cell_refine_hybrid")
        / ("route_profile_" + args.kind + ".json"),
    )
