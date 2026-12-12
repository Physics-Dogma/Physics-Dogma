"""Time the production contact kernels during the recorded can pinch."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp

import dent_cell_refinement as d


def event(e):
    return wp.Event(device=e.dev, enable_timing=True)


def us(start, end):
    return 1000 * wp.get_event_elapsed_time(start, end)


def rigid_controls(shell, launch_args):
    """Same coordinates and tool poses. Private outputs protect the replay."""
    e = shell.e
    idx = np.arange(e.N, dtype=np.int32)
    weight = np.zeros((e.N, 4), np.float32)
    weight[:, 0] = 1
    support = shell.array(np.repeat(idx[:, None], 4, axis=1), int)
    weights = shell.array(weight, float)
    order = shell.array(idx, int)
    args = list(launch_args)
    for i in (6, 13, 21, 22):
        args[i] = wp.clone(args[i])
    original_v = wp.clone(e.v)
    data = {}

    def measure(name, groups):
        with wp.ScopedCapture(device=e.dev) as cap:
            wp.copy(args[6], original_v)
            for _ in range(2):
                offset = 0
                for count in groups:
                    args[1] = offset
                    wp.launch(d.rigid_contacts, count, args, device=e.dev)
                    offset += count
        start, end = event(e), event(e)
        wp.capture_launch(cap.graph)
        samples = []
        for _ in range(7):
            wp.record_event(start)
            for _ in range(32):
                wp.capture_launch(cap.graph)
            wp.record_event(end)
            samples.append(us(start, end) / 32)
        data[name] = float(np.median(samples))

    measure('coupled_colored', shell.sizes)
    args[2:5] = [support, weights, e.mass]
    measure('identity_colored', shell.sizes)
    args[0] = order
    measure('identity_all_points', [e.N])
    args[0] = shell.masters
    measure('identity_master_points', [len(shell.masters)])
    # A hanging interface node is a slave that is also a corner of an
    # active fine element. Other slaves only sample the coarse shell.
    layout = shell.layout
    hanging = np.setdiff1d(np.unique(layout['q']), layout['masters'])
    mixed_support = layout['support'].copy()
    mixed_weights = layout['weight'].copy()
    mixed_support[hanging] = np.repeat(hanging[:, None], 4, axis=1)
    mixed_weights[hanging] = [1., 0., 0., 0.]
    mixed_mass = np.bincount(
        mixed_support.ravel(), (shell.grid.m.mass[:, None] * mixed_weights).ravel(),
        minlength=e.N,
    )
    batches = d.colors(dict(support=mixed_support, weight=mixed_weights))
    args[0] = shell.array(np.concatenate(batches), int)
    args[2:5] = [shell.array(mixed_support, int), shell.array(mixed_weights, float),
                 shell.array(mixed_mass, float)]
    measure('only_interface_untied', list(map(len, batches)))
    data['untied_interface_points'] = len(hanging)
    data['colors_after_untying_interface'] = len(batches)
    return data


def profile_interval(e, shell, n):
    marks = []
    rigid_args = []
    stream = wp.get_stream(e.dev)

    def mark(name):
        ev = event(e)
        stream.record_event(ev, external=True)
        marks.append((name, ev))

    real_launch = wp.launch

    def timed_launch(kernel, *args, **kwargs):
        if kernel == d.rigid_contacts and not rigid_args:
            rigid_args.append(list(args[1]))
        if kernel in (d.sh.contact_pairs, d.gather, d.move, d.interpolate, d.sh.node_kernel):
            mark(kernel.key)
        if kernel == d.rigid_contacts and args[1][1] == 0:
            mark('rigid_sweep')
        return real_launch(kernel, *args, **kwargs)

    with wp.ScopedCapture(device=e.dev) as cap:
        mark('rebuild')
        e._rebuild()
        mark('after_rebuild')
        for j in range(e.block):
            if j == e.block // 2:
                mark('element_and_clear')
                with patch.object(wp, 'launch', timed_launch):
                    e._one_step()
                mark('end_step')
            else:
                e._one_step()

    samples = {}
    if e._graph is None:
        with wp.ScopedCapture(device=e.dev) as normal:
            e._block()
        e._graph = normal.graph
    start, end = event(e), event(e)
    blocks = n // e.block
    assert blocks >= 2 and n % e.block == 0
    ordinary = blocks // 2
    stream.record_event(start)
    for _ in range(ordinary):
        wp.capture_launch(e._graph)
    stream.record_event(end)
    normal_us = us(start, end) / (ordinary * e.block)
    for _ in range(blocks - ordinary):
        wp.capture_launch(cap.graph)
        e.synchronize()
        elapsed = {}
        for (key, a), (_, b) in zip(marks, marks[1:]):
            if key not in ('after_rebuild', 'end_step'):
                elapsed[key] = elapsed.get(key, 0) + us(a, b)
        for key, val in elapsed.items():
            samples.setdefault(key, []).append(val / e.block if key == 'rebuild' else val)
    return dict(
        gpu_us_per_step=normal_us, timed_us={k: float(np.median(v)) for k, v in samples.items()},
        cells=shell.skin.E if shell else e.E, contact_points=e.N,
        master_points=len(shell.masters) if shell else e.N, colors=shell.sizes if shell else [],
        controls_us=rigid_controls(shell, rigid_args[0]) if shell else {},
    )


def run(kind, output, sample_times):
    world, dirs, times, travel = d.scene()
    e = world.eng
    e.graph_blocks = 1
    shell = d.CellShell(world, 2) if kind == 'adaptive' else None
    samples = []
    targets = iter(sample_times)
    target = next(targets)
    check = 0.0005
    for end, h, ds, s in zip(times, np.diff(times, prepend=0.), np.diff(travel, prepend=0.), travel):
        e.set_body_velocities(dirs * (ds / h))
        limit = e.stable_dt(1.)
        if shell:
            limit = min(limit, shell.skin.stable_dt(1.))
        n = 100 * max(1, int(np.ceil(h / (100 * .9 * limit) - 1.e-10)))
        e.set_dt(h / n)
        e.reset_body_impulse()
        if end >= target:
            row = dict(shell_s=end, travel_mm=1000*s, **profile_interval(e, shell, n))
            samples.append(row)
            print(kind, row, flush=True)
            output.write_text(json.dumps(samples, indent=2))
            target = next(targets, None)
            if target is None:
                break
        else:
            e.step(n)
        if end >= check:
            if shell:
                shell.mark(1., end)
            check += .0005


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=['uniform', 'adaptive'])
    parser.add_argument('--interface-check', action='store_true')
    args = parser.parse_args()
    suffix = '_interface' if args.interface_check else ''
    times = [0.006, 0.028] if args.interface_check else [0.006, 0.028, 0.054, 0.068, 0.077]
    run(args.case, Path(__file__).parent / 'results' / 'cell_refine_dent' / ('profile_' + args.case + suffix + '.json'), times)
