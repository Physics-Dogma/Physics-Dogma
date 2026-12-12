"""Interleaved closed-loop comparison of contact-Hessian factorization policies."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark_warm_start import checked_step, scene_at
from compare_self_repulsion import H, pad_markers
from src.cloth.check import edge_triangle_intersections

OUT = Path(__file__).resolve().parent / "results" / "factor_reuse"


def compare(start, steps, variants, changed):
    scenes, markers, metrics = {}, {}, {}
    for key, interval in variants.items():
        sc, _ = scene_at(start, changed)
        sc.cloth.e.factor_reuse_interval = interval
        scenes[key] = sc
        markers[key] = pad_markers(sc)
        metrics[key] = dict(ms=[], factor_ms=[], factors=[], corrections=[], pinch=[], crossings=[], slip=[], rms=[],
                            overlap_mm=0.)
    keys = list(variants)
    for step in range(steps):
        for key in keys[step % len(keys):] + keys[:step % len(keys)]:
            sc, m = scenes[key], metrics[key]
            tic = perf_counter()
            info = checked_step(sc)
            m['ms'].append(1000 * (perf_counter() - tic))
            m['factor_ms'].append(1000 * info.prof['factor'])
            m['factors'].append(info.prof['n_factor'])
            m['corrections'].append(info.newton)
            m['pinch'].append(float(np.abs(sc.F[:, 0]).mean()))
            m['overlap_mm'] = max(m['overlap_mm'], -1000 * float(sc.log['pen_geom'][-1][-1]))
        if (step+1) % 20 == 0 or step+1 == steps:
            ref = scenes['Newton'].cloth.x
            for key in keys:
                sc, m = scenes[key], metrics[key]
                ids, initial = markers[key]
                _, local = pad_markers(sc, ids)
                x = sc.cloth.x
                m['slip'].append(float(1000 * np.mean(np.linalg.norm(local-initial, axis=1))))
                m['rms'].append(float(1000 * np.sqrt(np.mean(np.sum((x-ref)**2, axis=1)))))
                m['crossings'].append(edge_triangle_intersections(x, sc.mesh.tris, sc.mesh.edges))
    result = {}
    for key,m in metrics.items():
        mean = np.mean(m['ms'])
        result[key] = dict(ms_step=mean, rtf=1000*H/mean, factor_ms=np.mean(m['factor_ms']),
                           factors_per_step=np.mean(m['factors']), newton_corrections=np.mean(m['corrections']),
                           mean_pinch_N=np.mean(m['pinch']), max_mean_slip_mm=max(m['slip']),
                           max_sampled_rms_delta_mm=max(m['rms']), peak_self_overlap_mm=m['overlap_mm'],
                           max_intersections=max(m['crossings']), checked_frames=len(m['crossings']))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', type=int, default=12000)
    parser.add_argument('--steps', type=int, default=120)
    parser.add_argument('--nominal', action='store_true')
    args = parser.parse_args()
    policies = {'Newton': 1, 'reuse_2': 2, 'reuse_3': 3}
    result = compare(args.start, args.steps, policies, not args.nominal)
    OUT.mkdir(exist_ok=True, parents=True)
    output = OUT / f"{args.start}_{args.steps}_{'nominal' if args.nominal else 'modified'}.json"
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(output, result, flush=True)
