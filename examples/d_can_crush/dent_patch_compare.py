"""Compare local POD and positive quadrature against the nominal grip full FEM."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from dent_local_study import STUDY, can
from dent_replay_compare import align


def compare():
    full = np.load(STUDY/'full_1/trace.npz')
    world = can.Sim('dent',dict(can.DEFAULTS)).world
    x = world.x_init
    ref_shape = x + full['displacement']
    ref_force = full['force']
    t, travel = ref_force[:,:2].T
    dt = np.diff(np.r_[0.,t])
    loading = slice(0,np.argmax(travel)+1)
    act = np.load(STUDY/'reference/activity.npz')
    mask = act['mask']
    basis = np.load(STUDY/'patch_basis_12.npz')
    free = np.zeros(len(x),bool)
    free[basis['nodes']] = True
    patch_element = free[world.m.quads].any(1)
    never_cubature = basis['weights'] == 1.
    info = dict(activity_median=float(np.median(act['stats'][:,3])),activity_union=mask.any(axis=0).mean(),
                activity_max=act['stats'][:,3].max(),nominal_active_fraction_touching_POD=(mask & patch_element).sum()/mask.sum(),
                nominal_active_fraction_full_weight=(mask & never_cubature).sum()/mask.sum())
    ring_idx = np.argmin(abs(world.ax0[::world.n_circ]-can.cm.H_CAN/2))
    ring = slice(ring_idx*world.n_circ,(ring_idx+1)*world.n_circ)
    cases = [('full','Full FEM','#2855a5'),('pod','Local POD','#009478'),
             ('ecm','POD + strict cubature','#9453ae'),('ecm12','POD + capped cubature','#cf4932')]
    fig,axes=plt.subplots(1,3,figsize=(12,3.35))
    axes[0].plot(act['time']*1000,act['stats'][:,3]*100,color='#2855a5',label='Active elements')
    axes[0].plot(act['time']*1000,np.maximum.accumulate(mask,axis=0).mean(1)*100,color='#cf4932',label='Active at least once')
    axes[0].set(xlabel='Shell time (ms)',ylabel='Share of all elements (%)')
    axes[0].legend(frameon=False,fontsize=8)
    cases.append(('identity','All modes (control)','#4b5463'))
    report={}
    for name,label,color in cases:
        runs=sorted(STUDY.glob(name+'_[0-9]*'))
        if not runs:
            continue
        summaries=[]
        for j,folder in enumerate(runs):
            if not (folder/'summary.json').is_file():
                continue
            s=json.loads((folder/'summary.json').read_text())
            a=np.load(folder/'trace.npz')
            f=a['force']
            np.testing.assert_array_equal(f[:,:2],ref_force[:,:2])
            aligned=align(x+a['displacement'],ref_shape)
            dist=np.linalg.norm(aligned-ref_shape,axis=1)*1000
            summaries.append(dict(wall_s=s['elapsed_s'],physics_s=s['physics_s'],steps=s['steps'],peak_N=s['max_force_N'],
                force_rmse_N=np.sqrt(np.average((f[:,3]-ref_force[:,3])**2,weights=dt)),
                unloaded_rms_mm=np.sqrt(np.mean(dist**2)),unloaded_p95_mm=np.percentile(dist,95),final_N=s['final_force_N']))
            if j==0 and name!='identity':
                axes[1].plot(travel[loading]*1000,f[loading,3],color=color,label=label,lw=1.4)
                section=aligned[ring,:2]*1000
                axes[2].plot(*np.vstack([section,section[0]]).T,color=color,lw=1.25)
        if summaries:
            report[name]=summaries
    axes[1].set(xlabel='Finger travel (mm)',ylabel='Reaction per finger (N)')
    axes[1].legend(frameon=False,fontsize=7)
    axes[2].set(xlabel='x (mm)',ylabel='y (mm)',title='Mid-height section after retraction',aspect='equal')
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(STUDY/'comparison.png',dpi=175)
    (STUDY/'comparison.json').write_text(json.dumps(dict(activity=info,runs=report),indent=2)+'\n')
    print(info)
    for case,rows in report.items():
        print(case,len(rows),{k:round(float(np.median([r[k] for r in rows])),4) for k in rows[0]})

if __name__=='__main__':
    compare()
