"""Summarize common-time and first-slip observables; plot measured trajectories."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parents[1]/'results'/'shell_pullout'
def summarize():
    report={}
    fig,axes=plt.subplots(2,2,figsize=(10,6.6),layout='constrained')
    colors={'fem':'#282828','fd':'#075eaa','sph':'#bd552a'}
    for row,case in enumerate(['coupon','sheet']):
        pair={}
        runs={}
        for method in ['fem','fd','sph']:
            for device in ['cpu','gpu']:
                key=f'{case}_{method}_{device}'; path=OUT/(key+'.json')
                if not path.exists():continue
                meta=json.loads(path.read_text())
                if meta['status']!='complete':continue
                a=np.loadtxt(OUT/(key+'.csv'),delimiter=',',skiprows=1)
                runs[(method,device)]=a
                longer=OUT/(key+'_extended.json')
                if longer.exists() and json.loads(longer.read_text())['status']=='complete':
                    longcurve=np.loadtxt(longer.with_suffix('.csv'),delimiter=',',skiprows=1)
                else:longcurve=a
                lim=longcurve[:,0]>.08
                sensors={}
                for event,th in [('local',.01),('gross',.99)]:
                    # Contact load on the cone, not node displacement alone.
                    ix=np.where(lim & (longcurve[:,8]>=th))[0]
                    sensors[event]=(dict(time_s=longcurve[ix[0],0],pull_N=longcurve[ix[0],4],relative_mm=longcurve[ix[0],7],pad_normals_N=longcurve[ix[0],2:4].tolist(),pad_shear_N=longcurve[ix[0],5],peak_pull_through_event_N=float(np.max(longcurve[:ix[0]+1,4]))) if len(ix) else None)
                ix=np.where(lim & (longcurve[:,7]>=4.5))[0]
                sensors['marker_4p5mm']=(dict(time_s=longcurve[ix[0],0],pull_N=longcurve[ix[0],4]) if len(ix) else None)
                common=(a[:,0]>=.08)&(a[:,0]<=.24000001)
                j=np.argmin(abs(a[:,0]-.24))
                if len(longcurve)<len(a): raise ValueError(f'incomplete extension for {key}')
                result=dict(**meta,**sensors,extension_prefix_force_difference_N=float(np.max(np.abs(longcurve[:len(a),4]-a[:,4]))),rtf_physics=len(a)*.001/meta['step_s'],
                    mean_normals_N=a[common,2:4].mean(0).tolist(),relative_at_240_mm=a[j,7],pull_at_240_N=a[j,4],
                    last_observed_s=longcurve[-1,0],end_relative_mm=longcurve[-1,7],max_sliding_fraction_after_pull=float(np.max(longcurve[lim,8])))
                report[key]=result
                name={'fd':'Finite difference','sph':'Shell SPH','fem':'Reference FEM'}[method]
                for col,k in [(0,4),(1,7)]:
                    ax=axes[row,col]
                    if device=='cpu':
                        ax.plot(longcurve[lim,6],longcurve[lim,k],color=colors[method],lw=1.1 if method=='fem' else 2.,ls=(0,(3,3)) if method=='fem' else '-',zorder=3 if method=='fem' else 2,label=name)
                    else:
                        ax.plot(longcurve[lim,6][::20],longcurve[lim,k][::20],marker='o',ls='none',ms=3.6,mfc='none',color=colors[method],
                                label='GPU samples' if method=='fd' else None)
        ref=runs.get(('fem','cpu'))
        for method in ['fd','sph']:
            if (method,'cpu') not in runs or (method,'gpu') not in runs:continue
            a,b=runs[(method,'cpu')],runs[(method,'gpu')]
            n=min(len(a),len(b))
            pair[method]=dict(max_CPU_GPU_force_N=float(np.max(abs(a[:n,2:6]-b[:n,2:6]))),
                              max_CPU_GPU_marker_mm=float(np.max(abs(a[:n,7]-b[:n,7]))))
            if ref is not None:
                n=min(len(a),len(ref),240)
                pair[method].update(pull_rmse_FEM_240ms_N=float(np.mean((a[:n,4]-ref[:n,4])**2)**.5),
                                    marker_rmse_FEM_240ms_mm=float(np.mean((a[:n,7]-ref[:n,7])**2)**.5))
        report[case+'_checks']=pair
        for col in range(2):
            ax=axes[row,col];ax.grid(alpha=.18);ax.spines[['top','right']].set_visible(False)
            ax.axvline(9.03,color='0.55',ls=':',lw=1.,zorder=0,label='RTF window ends' if row==0 and col==0 else None)
            ax.set(xlabel='Driven-edge travel (mm)',ylabel=['Pull force (N)','Cloth motion relative to pad (mm)'][col])
            ax.set_title(['20 × 40 mm coupon · 45 points','250 × 250 mm sheet · 3,721 points'][row],loc='left',fontsize=11)
    axes[0,0].legend(frameon=False,fontsize=8);fig.savefig(OUT/'pullout.png',dpi=170);plt.close(fig)
    (OUT/'comparison.json').write_text(json.dumps(report,indent=2))
    return report
if __name__=='__main__':summarize()
