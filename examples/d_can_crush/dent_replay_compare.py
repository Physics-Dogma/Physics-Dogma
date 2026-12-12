"""Summarize wall time, reaction force and unloaded shape in the replay study."""
import argparse
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from dent_displacement_replay import OUT, can


def align(candidate, ref):
    a, b = candidate - candidate.mean(axis=0), ref - ref.mean(axis=0)
    u, _, vt = np.linalg.svd(a.T @ b)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    return a @ (u @ vt) + ref.mean(axis=0)


def aligned_rms(candidate, ref):
    error = align(candidate, ref) - ref
    return np.sqrt(np.mean(np.sum(error**2, axis=1))) * 1e3


def main(recorded_grid):
    cases = ['fine', 'sampled', 'adaptive', 'contact_band', 'lid']
    labels = ['Full FEM', 'Fixed sampling', 'Adaptive sampling', 'Graded FEM', 'Graded lid']
    colors = ['#2755aa', '#e98924', '#bd3132', '#008577', '#6b598d']
    out = OUT
    if recorded_grid:
        out = OUT / 'recorded_grid'
        cases = ['fine', 'adaptive']
        labels = ['Full FEM', 'Adaptive sampling']
        colors = [colors[0], colors[2]]
    rows = []
    common = None
    runs = {}
    for case in cases:
        group = []
        for i in range(1,4):
            folder = out / f'{case}_{i}'
            summary = json.loads((folder/'summary.json').read_text())
            with np.load(folder/'trace.npz') as f:
                run = (summary, f['ref_node'], f['displacement'], f['force'])
            group.append(run)
            common = run[1] if common is None else np.intersect1d(common,run[1])
        runs[case] = group
    m, info = can.cr.build_can_model(.001,.001,1.,1.5e-7,.1,'random',1,.2,.2,(.02,.05,.05),foot_height=.01)
    base = m.x0[common]
    def position(run):
        return base + run[2][np.searchsorted(run[1],common)]
    t, travel = runs['fine'][0][3][:,:2].T
    dt = np.diff(np.r_[0., t])
    reference = np.mean([r[3][:,3] for r in runs['fine']],axis=0)
    ref_wall = np.median([r[0]['elapsed_s'] for r in runs['fine']])
    ref_shapes = [position(r) for r in runs['fine']]
    n_circ = info["n_circ"]
    ring_number = np.argmin(abs(m.x0[::n_circ,2] - can.cm.H_CAN/2))
    ring = common // n_circ == ring_number
    fig, axs = plt.subplots(1,3,figsize=(12,3.45),gridspec_kw={'width_ratios':[1.2,1,1]})
    for case,label,color in zip(cases,labels,colors):
        batch = runs[case]
        times = [r[0]['elapsed_s'] for r in batch]
        force = np.array([r[3][:,3] for r in batch])
        for r in batch:
            np.testing.assert_array_equal(r[3][:,:2], np.column_stack([t,travel]))
        rms_f = np.sqrt(np.average((force-reference)**2,axis=1,weights=dt))
        shape_error = [np.mean([aligned_rms(position(r),ref_shape) for j,ref_shape in enumerate(ref_shapes)
                                 if case != 'fine' or j != i]) for i,r in enumerate(batch)]
        rows.append(dict(case=case, replicates=len(batch),wall_median_s=np.median(times),wall_min_s=min(times),
                         wall_max_s=max(times),speedup=ref_wall/np.median(times),
                         peak_force_mean_N=force.max(axis=1).mean(),force_rmse_mean_N=rms_f.mean(),
                         unloaded_shape_rms_mean_mm=np.mean(shape_error),shared_nodes=len(common),
                         final_force_max_abs_N=max(abs(r[0]['final_force_N']) for r in batch)))
        cut = np.argmax(travel)+1
        axs[0].plot(travel[:cut]*1e3, force.mean(axis=0)[:cut],label=label,color=color,lw=1.45)
        xy = align(position(batch[0]),ref_shapes[0])[ring,:2]*1000
        xy = np.vstack((xy,xy[0]))
        axs[1].plot(xy[:,0],xy[:,1],color=color,lw=1.4)
        axs[2].barh(label,np.median(times),color=color)
    axs[0].set(xlabel='Finger travel (mm)',ylabel='Reaction per finger (N)')
    axs[1].set(xlabel='x (mm)', ylabel='y (mm)',title='Unloaded mid-height section',aspect='equal')
    axs[2].set_xlabel('Replay time (s)')
    axs[2].invert_yaxis()
    for ax in axs:
        ax.spines[['right','top']].set_visible(False)
    axs[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out/'comparison.png',dpi=180)
    with (out/'comparison.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recorded-grid', action='store_true')
    main(parser.parse_args().recorded_grid)
