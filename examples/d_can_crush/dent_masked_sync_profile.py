"""Decompose masked contact on private copies at the original 40 replay samples."""

from copy import copy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp

import dent_compact_profile as replay
import dent_cooperative_contact as coop
from dent_cell_refinement import apply_rigid_contact

wp.set_module_options(
    {
        "enable_backward": False,
        "extra_build_options": coop.contact_sweeps.module.options[
            "extra_build_options"
        ],
    }
)


@wp.func_native(
    'unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t;'
)
def timestamp() -> wp.uint64: ...


@wp.func_native("__syncthreads();")
def block_fence(): ...


@wp.kernel(enable_backward=False)
def probe(
    order: wp.array(dtype=int),
    offsets: wp.array(dtype=int),
    groups: int,
    stride: int,
    ticks: wp.array3d(dtype=wp.uint64),
    record: bool,
    barrier: bool,
    masks: wp.array(dtype=int),
    reach: float,
    failures: wp.array(dtype=int),
    support: wp.array2d(dtype=int),
    weights: wp.array2d(dtype=float),
    mass: wp.array(dtype=float),
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    thick: wp.array(dtype=float),
    dt: wp.array(dtype=float),
    pp: wp.array(dtype=wp.vec3),
    pn: wp.array(dtype=wp.vec3),
    pv: wp.array(dtype=wp.vec3),
    pmu: wp.array(dtype=float),
    pf: wp.array(dtype=wp.vec3),
    planes: int,
    bp: wp.array(dtype=wp.vec3),
    rot: wp.array(dtype=wp.mat33),
    half: wp.array(dtype=wp.vec3),
    br: wp.array(dtype=float),
    bv: wp.array(dtype=wp.vec3),
    bmu: wp.array(dtype=float),
    bf: wp.array(dtype=wp.vec3),
    bm: wp.array(dtype=wp.vec3),
    bodies: int,
):
    t = wp.tid()
    block = t // 128
    for sweep in range(2):
        for g in range(groups):
            phase = sweep * groups + g
            if record and t % 128 == 0:
                ticks[phase, block, 0] = timestamp()
            for k in range(offsets[g] + t, offsets[g + 1], stride):
                i = order[k]
                changed = apply_rigid_contact(
                    i,
                    support,
                    weights,
                    mass,
                    x,
                    v,
                    thick,
                    dt,
                    pp,
                    pn,
                    pv,
                    pmu,
                    pf,
                    planes,
                    bp,
                    rot,
                    half,
                    br,
                    bv,
                    bmu,
                    bf,
                    bm,
                    bodies,
                    v,
                    False,
                    masks[i],
                    reach,
                )
                if changed:
                    for j in range(4):
                        if (
                            weights[i, j] > 0.0
                            and wp.length(v[support[i, j]]) * dt[0] >= reach
                        ):
                            wp.atomic_max(failures, 0, 1)
            if record:
                block_fence()
                if t % 128 == 0:
                    ticks[phase, block, 1] = timestamp()
            if barrier and phase + 1 < 2 * groups:
                coop.sync_grid()
            if record and t % 128 == 0:
                ticks[phase, block, 2] = timestamp()


def decompose(e, shell, n, unused):
    e.step(n - e.block)
    e._rebuild()
    original = shell.islands.compact
    advance = original.run
    results = {}

    def benchmark():
        inputs = shell.contact_inputs()
        for i in (4, 11, 19, 20):
            inputs[i] = wp.clone(inputs[i])
        sizes = np.diff(original.offsets.numpy()).tolist()
        groups = len(sizes)
        flags = wp.zeros_like(original.failures)
        blank = wp.zeros_like(original.masks)
        clone = coop.ContactLaunch(
            shell,
            inputs,
            original.order,
            sizes,
            shell.islands.reach,
            flags,
            original.masks,
        )
        assert clone.block_dim == 128 and shell.sweeps == 2
        stride = clone.blocks * clone.block_dim
        ticks = wp.empty((2 * groups, clone.blocks, 3), dtype=wp.uint64, device=e.dev)

        def measure(name, launch):
            with wp.ScopedCapture(device=e.dev) as cap:
                for _ in range(12):
                    wp.copy(inputs[4], e.v)
                    if launch:
                        launch.run()
            wp.capture_launch(cap.graph)
            return float(
                np.median([replay.timed_graph(e, cap.graph, 4) / 12 for _ in range(5)])
            )

        reset = measure("reset", None)

        def trial(name, launch):
            results[name] = measure(name, launch) - reset

        trial("production", clone)
        clone.cmd.set_param_at_index(19, 0)
        clone.cmd.set_param_at_index(28, 0)
        trial("no_geometry", clone)
        clone.cmd.set_param_at_index(19, e.P)
        clone.cmd.set_param_at_index(28, e.NB)
        clone.cmd.set_param_at_index(30, blank)
        trial("zero_masks", clone)

        def variant(record, barrier, masks):
            # Removing barriers is safe only with all-zero masks (no writes).
            assert barrier or masks is blank
            v = copy(clone)
            v.cmd = wp.launch(
                probe,
                stride,
                [
                    original.order,
                    original.offsets,
                    groups,
                    stride,
                    ticks,
                    record,
                    barrier,
                    masks,
                    shell.islands.reach,
                    flags,
                    *inputs,
                ],
                device=e.dev,
                block_dim=clone.block_dim,
                record_cmd=True,
            )
            return v

        trial("probe_zero_sync", variant(False, True, blank))
        trial("probe_zero_no_sync", variant(False, False, blank))
        trial("probe_loaded", variant(False, True, original.masks))
        timed = variant(True, True, original.masks)
        stamps = []
        for _ in range(12):
            wp.copy(inputs[4], e.v)
            timed.run()
            a = ticks.numpy().astype(np.int64)
            # Wall time on the critical path after the last block arrives.
            critical = (
                a[:-1, :, 2].max(axis=1) - a[:-1, :, 1].max(axis=1)
            ).sum() / 1000
            # Mean block waiting time also includes unequal group workloads.
            waiting = (a[:-1, :, 2] - a[:-1, :, 1]).mean(axis=1).sum() / 1000
            stamps.append(
                (critical, waiting, (a[-1, :, 2].max() - a[0, :, 0].min()) / 1000)
            )
        (
            results["loaded_critical_barrier_us"],
            results["mean_block_wait_us"],
            results["instrumented_span_us"],
        ) = np.median(stamps, axis=0).tolist()
        results.update(
            groups=groups,
            barriers=2 * groups - 1,
            candidates=sum(sizes),
            reset_us=reset,
        )
        advance()

    with patch.object(original, "run", benchmark):
        e._one_step()
    for _ in range(e.block - 1):
        e._one_step()
    e.synchronize()
    return results


if __name__ == "__main__":
    out = (
        Path(__file__).parent / "results" / "cell_refine_masked" / "sync_breakdown.json"
    )
    with patch.object(replay, "sample", decompose):
        replay.run("masked", out)
