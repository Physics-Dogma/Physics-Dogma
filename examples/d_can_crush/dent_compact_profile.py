"""Profile unmodified CUDA graphs at equally spaced intervals of the can replay."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from torch.profiler import profile, ProfilerActivity
import warp as wp

import dent_cell_refinement as d


def timed_graph(e, graph, count):
    start = wp.Event(device=e.dev, enable_timing=True)
    end = wp.Event(device=e.dev, enable_timing=True)
    stream = wp.get_stream(e.dev)
    stream.record_event(start)
    for _ in range(count):
        wp.capture_launch(graph)
    stream.record_event(end)
    return 1000 * wp.get_event_elapsed_time(start, end) / count


def empty_sweeps(e, launch):
    # Keep the same group count, launch geometry and grid barriers. Empty all
    # ranges on device after synchronizing. Restore before the replay continues.
    offsets = wp.clone(launch.offsets)
    launch.offsets.zero_()
    try:
        with wp.ScopedCapture(device=e.dev) as cap:
            for _ in range(32):
                launch.run()
        wp.capture_launch(cap.graph)
        return float(np.median([timed_graph(e, cap.graph, 8) / 32 for _ in range(3)]))
    finally:
        wp.copy(launch.offsets, offsets)
        e.synchronize()


def sample(e, shell, n, tracefile):
    if e._graph is None:
        with wp.ScopedCapture(device=e.dev) as cap:
            e._block()
        e._graph = cap.graph
    half = n // 2
    assert half % e.block == 0
    ordinary = timed_graph(e, e._graph, half // e.block) / e.block
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        e.step(half)
        e.synchronize()
    prof.export_chrome_trace(str(tracefile))
    records = [
        x
        for x in json.loads(tracefile.read_text())["traceEvents"]
        if x.get("cat") in ("kernel", "gpu_memset", "gpu_memcpy")
    ]
    kernels = defaultdict(float)
    counts = defaultdict(int)
    for x in records:
        name = x["name"]
        kernels[name] += x["dur"] / half
        counts[name] += 1
    assert sum(v for k, v in counts.items() if "element" in k) == half, counts
    span = (
        max(x["ts"] + x["dur"] for x in records) - min(x["ts"] for x in records)
    ) / half
    row = dict(
        ordinary_gpu_us=ordinary,
        traced_span_us=span,
        kernels_us=dict(kernels),
        counts=dict(counts),
    )
    if shell:
        row.update(shell.islands.samples[-1])
        if shell.contact_method == "active":
            active = shell.islands.active
            ids = active.order.numpy()
            included = shell.islands.masks.numpy()[ids] != 0
            neighbors = active.next.numpy()[included]
            remaining = active.degree.numpy().reshape(2, len(ids))[:, included]
            if np.any(remaining != 0):
                raise AssertionError("Unreleased dependency on an active contact")
            row.update(
                active_candidates=int(included.sum()),
                independent_candidates=int(np.all(neighbors < 0, axis=1).sum()),
                shared_master_edges=int((neighbors >= 0).sum()),
                roots=int(active.count.numpy()[0]),
            )
        else:
            row["empty_cooperative_us"] = empty_sweeps(e, shell.islands.compact)
    return row


def contact_controls(e, shell, n):
    """Time one actual pre-correction state, using only private writable arrays."""
    from dent_cooperative_contact import ContactLaunch
    from unittest.mock import patch

    e.step(n - e.block)
    e._rebuild()
    production = shell.islands.compact
    result = {}

    def diagnostic():
        inputs = shell.contact_inputs()
        for j in (4, 11, 19, 20):
            inputs[j] = wp.clone(inputs[j])
        sizes = np.diff(production.offsets.numpy()).tolist()
        clone = ContactLaunch(
            shell,
            inputs,
            production.order,
            sizes,
            shell.islands.reach,
            wp.zeros_like(production.failures),
        )

        def bench(name, groups, bodies, planes, reach, sweeps):
            for idx, val in [
                (2, groups),
                (3, sweeps),
                (5, reach),
                (19, planes),
                (28, bodies),
            ]:
                clone.cmd.set_param_at_index(idx, val)
            with wp.ScopedCapture(device=e.dev) as cap:
                for _ in range(16):
                    wp.copy(inputs[4], e.v)
                    if groups:
                        clone.run()
            wp.capture_launch(cap.graph)
            result[name] = float(
                np.median([timed_graph(e, cap.graph, 4) / 16 for _ in range(5)])
            )

        g = len(sizes)
        r = shell.islands.reach
        bench("reset", 0, 0, 0, 0.0, 0)
        bench("production", g, e.NB, e.P, r, 2)
        bench("one_sweep", g, e.NB, e.P, r, 1)
        bench("no_post_velocity_check", g, e.NB, e.P, 0.0, 2)
        bench("planes_only", g, 0, e.P, r, 2)
        bench("no_geometry", g, 0, 0, r, 2)
        result.update(groups=g, candidates=sum(sizes), bodies=e.NB, planes=e.P)
        production_run()

    production_run = production.run
    with patch.object(production, "run", diagnostic):
        e._one_step()
    for _ in range(e.block - 1):
        e._one_step()
    e.synchronize()
    return result


def run(kind, out, controls=False):
    world, dirs, times, travel = d.scene()
    e = world.eng
    e.graph_blocks = 1
    shell = (
        d.CellShell(world, 2, kind) if kind in ("compact", "masked", "active") else None
    )
    rows = []
    sample_indices = set(((np.arange(40) + 0.5) * len(times) / 40).astype(int))
    if controls:
        sample_indices = {int(np.searchsorted(times, s)) for s in (0.006, 0.028, 0.068)}
    next_check = 0.0005
    clean_elapsed = 0.0
    clean_steps = 0
    total_steps = 0
    with TemporaryDirectory() as folder:
        for i, (end, h, ds, s) in enumerate(
            zip(
                times, np.diff(times, prepend=0.0), np.diff(travel, prepend=0.0), travel
            )
        ):
            e.set_body_velocities(dirs * (ds / h))
            limit = e.stable_dt(1.0)
            if shell:
                limit = min(limit, shell.skin.stable_dt(1.0))
            n = 100 * max(1, int(np.ceil(h / (100 * 0.9 * limit) - 1.0e-10)))
            total_steps += n
            e.set_dt(h / n)
            e.reset_body_impulse()
            if i in sample_indices:
                row = (
                    contact_controls(e, shell, n)
                    if controls
                    else sample(e, shell, n, Path(folder) / "trace.json")
                )
                if kind == "masked":
                    ids = shell.islands.compact.order.numpy()
                    masks = shell.islands.masks.numpy()[ids]
                    row["candidates_with_reachable_obstacle"] = int(
                        np.count_nonzero(masks)
                    )
                    row["reachable_rigid_pairs"] = sum(
                        int(m >> e.P).bit_count() for m in masks
                    )
                    row["all_rigid_pairs"] = len(ids) * e.NB
                rows.append(
                    dict(
                        interval=i,
                        shell_ms=end * 1000,
                        travel_mm=s * 1000,
                        steps=n,
                        **row,
                    )
                )
                if controls or len(rows) in (1, 20, 40):
                    print(kind, len(rows), row, flush=True)
            else:
                tic = perf_counter()
                e.step(n)
                e.synchronize()
                clean_elapsed += perf_counter() - tic
                clean_steps += n
            if controls and i == max(sample_indices):
                break
            if end >= next_check:
                if shell:
                    shell.islands.verify()
                    shell.mark(1.0, end)
                    shell.islands.update(shell)
                next_check += 0.0005
    if shell:
        shell.islands.verify()
    result = dict(
        total_steps=total_steps,
        unprofiled_steps=clean_steps,
        unprofiled_integration_us=clean_elapsed * 1e6 / clean_steps,
        samples=rows,
    )
    out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["compact", "masked", "active", "uniform"])
    parser.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    if args.controls and args.kind != "compact":
        parser.error("Contact controls require the compact solver")
    suffix = "_controls" if args.controls else ""
    run(
        args.kind,
        Path(__file__).parent
        / "results"
        / (
            "cell_refine_" + args.kind
            if args.kind in ("masked", "active")
            else "cell_refine_compact"
        )
        / ("timing_" + args.kind + suffix + ".json"),
        args.controls,
    )
