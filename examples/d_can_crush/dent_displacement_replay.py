"""Replay a two-finger displacement trace on the fine shell and locally reduced shells.

Use --recorded-grid to reproduce the paper run's 7,012 boundary updates; its
100 microsteps per update are subdivided only if the stability limit requires it.
Without the flag, collinear input segments can be combined for a sensitivity test.

The same archived piecewise-linear boundary motion drives every mesh. Contact
forces are outputs. Timings include synchronized GPU integration and report
whole replay time separately. The last part of the recorded trace is unloaded.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import can_crush as can

ROOT = Path(__file__).resolve().parent
TRACE = ROOT / 'results/kernel_2026-11-21/timing/dent_new_0/log.npz'
OUT = ROOT / 'results/dent_displacement_replay'
CASES = {
    'fine': None,
    'identity': '17:65:1:1',  # Full sampling, to check the reduction kernels at unit weights.
    'adaptive': '17:65:2:1,99:139:2:1',
    'sampled': '17:65:2:1,99:139:2:1',
    'lid': '145:161:1:2',
    'contact_band': '17:65:2:2,99:139:2:2,145:161:1:2',
}


def warm(eng):
    # Warm both GPU graph sizes without advancing the model.
    import warp as wp
    with wp.ScopedCapture(device=eng.dev) as cap:
        eng._block()
    eng._graph = cap.graph
    with wp.ScopedCapture(device=eng.dev) as cap:
        for _ in range(eng.graph_blocks):
            eng._block()
    eng._graph_big = cap.graph
    eng.synchronize()


def build_refined(sim, opts, bands, reference):
    from dent_sampled_shell import SampledShell
    grading = ','.join(f'{a}:{b}:2:1' for a,b in bands) or None
    world = can.ShellWorld('dent', sim.geom, sim.arm.arm, sim.arm.q, dict(opts, mesh_grading=grading))
    world.split_dir = sim.R_main[:, 1].copy()
    if bands:
        world.eng = SampledShell(world.m, reference, world.n_circ)
    return world


def run(case, repeat, recorded_grid=False, load_rate=1.0, pair_interval=10, audit=False, taper_mm=None, *, options=None, configure=None, observe=None, output=None, observe_force=None):
    if taper_mm is not None and (not 0 <= taper_mm[0] < taper_mm[1] or load_rate <= 1):
        raise ValueError('Specify two increasing loading displacements and a load rate above one')
    if load_rate != 1 and (case != "fine" or not recorded_grid or not np.isfinite(load_rate) or load_rate < 1):
        raise ValueError("Load-rate studies require the recorded grid and the full FEM.")
    opts = dict(can.DEFAULTS, mesh_grading=CASES[case])
    if options:
        opts.update(options)
    sim = can.Sim('dent', opts)
    world = sim.world
    if case in ('sampled', 'adaptive', 'identity'):
        from dent_sampled_shell import SampledShell
        ref, _ = can.cr.build_can_model(1e-3, 1e-3, 1., opts['target_dt'], .1, 'random',
            opts['seed'], opts['mu_table'], opts['mu_self'], (.02,.05,.05), foot_height=.010, nip=opts['nip'])
        world.eng = SampledShell(world.m, ref, world.n_circ)
    eng = world.eng
    if pair_interval not in (10, 20, 25, 50, 100) or (pair_interval != 10 and (case != 'fine' or not recorded_grid)):
        raise ValueError('Unsupported pair interval or case')
    if pair_interval != 10:
        eng.block = pair_interval
        eng.graph_blocks = max(1, 100 // eng.block)
    monitor = None
    if audit:
        from dent_contact_audit import ContactAudit
        monitor = ContactAudit(eng)
    assert world.backend == 'warp'
    inputs = {}

    def intercept(name, direction, rotation, contact, **kwargs):
        inputs.update(kwargs['grasp'])
        yield None

    sim.contact_phase = intercept
    for _ in sim.gen:
        if inputs:
            break
    world.place_hand(sim.arm.arm, sim.arm.q, inputs['d0'])
    dirs = inputs['dirs']
    with np.load(TRACE) as trace:
        times = np.r_[0., trace['t']]
        travel = np.r_[0., trace['s']]
    # The original velocity is constant over long stretches. Coalesce only
    # collinear segments, capped at 0.25 ms to recheck the stability bound.
    stops = [0]
    velocities = np.diff(travel) / np.diff(times)
    for j in range(1, len(velocities)):
        if abs(velocities[j] - velocities[stops[-1]]) > 1e-9 or times[j] - times[stops[-1]] >= 0.00025:
            stops.append(j)
    stops.append(len(times) - 1)
    if recorded_grid:
        stops = range(len(times))
    sim_time = 0.
    kernel_wall = 0.
    force = []
    filtered = 0.
    steps = 0
    model = world.m
    if configure is not None:
        configure(world, eng)
    warm(eng)
    initial_elements = eng.E
    bands = [(17,41), (41,65), (99,119), (119,139)]
    changes = []
    last_check = 0.
    peak_index = int(np.argmax(travel))
    start = time.perf_counter()
    for lo, hi in zip(stops[:-1], stops[1:]):
        recorded_duration = times[hi] - times[lo]
        rate = load_rate
        if taper_mm is not None:
            lower, upper = taper_mm
            midpoint_mm = 500 * (travel[hi] + travel[lo])
            ramp = np.clip((midpoint_mm - lower) / (upper - lower), 0., 1.)
            smooth = ramp * ramp * (3. - 2. * ramp)
            rate = 1. + (load_rate - 1.) * (1. - smooth) if hi <= peak_index else 1.
        duration = recorded_duration / rate
        velocity = (travel[hi] - travel[lo]) / duration
        for b, direction in enumerate(dirs):
            eng.set_body_velocity(b, direction * velocity)
        limit = min(eng.stable_dt(model.dt_safety), model.dt)
        if not np.isfinite(limit) or limit < 1e-9:
            raise RuntimeError(f'Collapsed element at shell time {sim_time:.6g} s (stable dt {limit})')
        nsteps = int(np.ceil(duration / (eng.block * limit) - 1e-10)) * eng.block
        if recorded_grid:
            # Replay the original 100 microsteps exactly if still below 90% of
            # the instantaneous critical step. Otherwise subdivide that interval.
            safe_limit = min(model.dt / model.dt_safety, limit / model.dt_safety) * .90
            chunk = max(eng.block, round(opts['chunk'] / (rate * eng.block)) * eng.block)
            if taper_mm is None:
                nsteps = chunk * max(1, int(np.ceil(duration / (chunk * safe_limit))))
            else:
                nsteps = max(chunk, eng.block * int(np.ceil(duration / (eng.block * safe_limit))))
        eng.set_dt(duration / nsteps)
        eng.reset_body_impulse()
        eng.synchronize()
        t0 = time.perf_counter()
        eng.step(nsteps)
        eng.synchronize()
        kernel_wall += time.perf_counter() - t0
        impulse, _ = eng.body_impulse_total()
        force_left = -(impulse[0] + impulse[1]) @ dirs[0] / duration
        force_right = -(impulse[2] + impulse[3]) @ dirs[2] / duration
        measured = float((force_left + force_right) * .5)
        filtered += (measured - filtered) * -np.expm1(-recorded_duration / opts['tau_filter'])
        force.append([times[hi], travel[hi], measured, filtered])
        sim_time += duration
        steps += nsteps
        if observe_force is not None:
            observe_force(world, eng, hi-1, filtered)
        if observe is not None:
            observe(world, eng, times[hi], travel[hi])
        if case == 'adaptive' and bands and sim_time - last_check >= .002:
            last_check = sim_time
            yielded = eng.ep.numpy().reshape(eng.E, eng.nip).max(axis=1) > .002
            keep = [(a,b) for a,b in bands if yielded[(eng.macro_rows>=a) & (eng.macro_rows<b)].mean() < .02]
            if keep != bands:
                new = build_refined(sim, opts, keep, ref)
                eng.transfer_to(new.eng)
                warm(new.eng)
                world, model, eng = new, new.m, new.eng
                changes.append(dict(t=sim_time, elements=eng.E, coarse_bands=keep))
                bands = keep
    elapsed = time.perf_counter() - start
    ids = model.grading['ref_node'] if getattr(model, 'grading', None) else np.arange(model.n_nodes)
    pos = eng.positions()
    if not np.isfinite(pos).all() or not np.isfinite(force).all():
        raise ValueError('nonfinite state')
    summary = dict(initial_elements=initial_elements, refinements=changes, case=case, replicate=repeat, elements=model.n_elem, steps=steps,
                   elapsed_s=elapsed, physics_s=kernel_wall, shell_s=sim_time,
                   load_rate=load_rate, rtf=25*times[-1]/kernel_wall, final=world.deform(pos),
                   final_force_N=force[-1][3], max_force_N=max(row[3] for row in force))
    out = (OUT/'recorded_grid' if recorded_grid else OUT) / f'{case}_{repeat}'
    if load_rate != 1:
        out = OUT/'load_rate'/f'rate_{load_rate:g}_{repeat}'
    if taper_mm is not None:
        label = '_'.join(f'{x:g}' for x in taper_mm)
        out = OUT/'load_rate'/f'taper_{label}_rate_{load_rate:g}_{repeat}'
        summary['taper_mm'] = list(taper_mm)
    if pair_interval != 10 or audit:
        suffix = '_audit' if audit else ''
        out = OUT/'pair_refresh'/f'interval_{pair_interval}_rate_{load_rate:g}_{repeat}{suffix}'
        summary['pair_interval'] = pair_interval
        if monitor:
            summary['contact_audit'] = monitor.result(eng)
    if output is not None:
        out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'trace.npz', force=force, ref_node=ids, displacement=pos-world.x_init)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=CASES)
    parser.add_argument('replicate', type=int)
    parser.add_argument('--recorded-grid', action='store_true')
    parser.add_argument('--load-rate', type=float, default=1.0, help='Additional shell loading rate multiplier in the fixed-displacement full FEM replay')
    parser.add_argument('--pair-interval', type=int, default=10)
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--taper-mm', nargs=2, type=float, metavar=('START','END'),
                        help='Smoothly return to the reference loading speed over this interval and unload at reference speed')
    args = parser.parse_args()
    run(args.case, args.replicate, args.recorded_grid, args.load_rate, args.pair_interval, args.audit, args.taper_mm)
