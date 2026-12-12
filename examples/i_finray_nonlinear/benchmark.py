"""Run on one CPU thread. Outputs results.json and comparison.png next to this file.

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 2 python benchmark.py
"""
from pathlib import Path
from time import perf_counter
import json,os
import numpy as np
from mechanics import Finger,GAPS
from full_runs import run as full_run
from reduced import Reduced,cms_basis,quadrature
from video_baseline import prepare,run as video_run

HERE = Path(__file__).resolve().parent


def measure(function,count=3):
    function()  # warm-up
    runs=[function() for _ in range(count)]
    return runs[-1],np.array([v['times'] for v in runs])


def deformation(m,free_states):
    field=np.zeros((len(free_states),m.ndof))
    field[:,m.free]=free_states
    return field.reshape(len(field),-1,3)


def gradient_checks(m,reference):
    u=reference['u'][-1]
    rng=np.random.default_rng(2034)
    v=rng.normal(size=len(u));v/=np.linalg.norm(v)
    zero=np.zeros(len(u));_,_,K0=m.internal(zero)
    e0=float(abs(K0-m.K).max()/abs(m.K).max())
    h=1e-7
    _,res,K=m.internal(u)
    ep,rp,_=m.internal(u+h*v,False);em,rm,_=m.internal(u-h*v,False)
    fd=(rp-rm)/(2*h)
    tangent=float(np.linalg.norm(fd-K@v)/np.linalg.norm(fd))
    energy=float(abs((ep-em)/(2*h)-res@v)/max(abs(res@v),1e-9))
    assert e0<1e-10 and tangent<1e-5 and energy<1e-4,(e0,tangent,energy)
    return {'initial_tangent_vs_linear':e0,'energy_directional_error':energy,'tangent_directional_error':tangent}


def summarize(m,run,times,ref,contact):
    U=deformation(m,run['u'])
    truth=deformation(m,ref['u'])
    loads=np.asarray(run['force'])
    reference=np.asarray(ref['force'])
    delta=U-truth
    norm=np.linalg.norm(U[-1],axis=1)
    return {
        'median_grasp_ms':float(np.median(times.sum(axis=1))*1e3),
        'grasp_repeat_ms':(times.sum(axis=1)*1e3).tolist(),
        'median_contact_step_ms':float(1000*np.median(times[:,contact])),
        'p95_contact_step_ms':float(1000*np.percentile(times[:,contact],95)),
        'final_grip_per_finger_N':float(loads[-1]),
        'force_curve_normalized_max_error_percent':float(100*np.max(abs(loads-reference))/reference.max()),
        'final_displacement_relative_l2_percent':float(100*np.linalg.norm(delta[-1])/np.linalg.norm(truth[-1])),
        'max_nodal_error_all_gaps_mm':float(1000*np.linalg.norm(delta,axis=2).max()),
        'max_displacement_final_mm':float(1000*norm.max()),
        'max_penetration_mm':float(1000*max(run['penetration'])) if 'penetration' in run else None,
        'reaction_N':loads.tolist(),
    }


def make_plot(results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,(ax,bar)=plt.subplots(1,2,figsize=(10,3.9),gridspec_kw={'width_ratios':[1.2,1]})
    names=['video_linear','matched_linear','full_neo_hookean','cms_pod_full_integration','cms_pod_cubature']
    labels=['Video linear','Matched linear','Full neo-Hookean','CMS+POD','CMS+POD + cubature']
    colors=['#7c828d','#939fa1','#17375b','#6889c4','#cc6136']
    x=(GAPS[0]-GAPS)*1000
    for name,label,color,style in zip(names,labels,colors,['--',':','-','-.','--']):
        ax.plot(x,results['methods'][name]['reaction_N'],style,label=label,color=color,lw=2)
    ax.set(xlabel='Inward travel per finger (mm)',ylabel='Normal reaction per finger (N)')
    ax.legend(frameon=False,fontsize=8);ax.grid(alpha=.2)
    times=[results['methods'][k]['median_grasp_ms'] for k in names]
    bar.barh(labels,times,color=colors);bar.invert_yaxis();bar.set_xscale('log')
    bar.set_xlabel('29-step grasp time (ms, log scale)')
    for i,t in enumerate(times):bar.text(t*1.07,i,f'{t:,.0f}',va='center',fontsize=9)
    bar.set_xlim(right=max(times)*2.3)
    fig.tight_layout();fig.savefig(HERE/'comparison.png',dpi=165);plt.close(fig)


def main():
    start=perf_counter();m=Finger();mesh_time=perf_counter()-start
    zero=np.zeros(len(m.free));m.internal(zero);m.internal(zero,False)
    off=perf_counter()
    training=[full_run(m,x,GAPS) for x in (.067,.075)]
    training_time=perf_counter()-off
    S=np.hstack([np.array(v['u']).T for v in training])
    off=perf_counter();V=cms_basis(m,S,8,6);rom=Reduced(m,V)
    basis_time=perf_counter()-off
    for tangent in (True,False):
        quadrature(np.zeros(V.shape[1]),rom.D[:1],rom.w[:1],m.mu,m.lam,tangent,True)
    video_start=perf_counter();video_args=prepare(m);video_setup=perf_counter()-video_start
    runs={}
    runs['video_linear']=measure(lambda:video_run(m,*video_args),5)
    runs['matched_linear']=measure(lambda:full_run(m,.071,GAPS,True))
    runs['full_neo_hookean']=measure(lambda:full_run(m,.071,GAPS))
    runs['cms_pod_full_integration']=measure(rom.run)
    off=perf_counter();info=rom.compress(S);ec_time=perf_counter()-off
    runs['cms_pod_cubature']=measure(rom.run,5)
    ref=runs['full_neo_hookean'][0]
    contact=np.array(ref['force'])>1e-4
    checks=gradient_checks(m,ref)
    checks['minimum_J_test_trajectory']={}
    for name in ('full_neo_hookean','cms_pod_full_integration','cms_pod_cubature'):
        U=deformation(m,runs[name][0]['u'])
        minimum=1.
        for field in U:
            F=np.eye(3)+np.einsum('eni,eqnj->eqij',field[m.conn],m.grad,optimize=True)
            minimum=min(minimum,float(np.linalg.det(F).min()))
        checks['minimum_J_test_trajectory'][name]=minimum
        assert minimum>0
    results={
        'hardware':next(l.split(':')[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if 'model name' in l),
        'cpu_affinity':sorted(os.sched_getaffinity(0)),'blas_threads':1,
        'geometry':'Video H20 Fin Ray; one of two symmetric fingers against a rigid 20 mm-radius cylinder.',
        'material':m.model.material.to_dict(),'elements':len(m.conn),'free_dofs':len(m.free),'reduced_dofs':V.shape[1],
        'components':3,'train_centers_mm':[67,75],'test_center_mm':71,'half_gaps_mm':(1000*GAPS).tolist(),
        'contact_steps':int(contact.sum()),'penalty_N_per_m_per_node':200000,
        'quadrature_points':int(m.weight.size),'retained_points':len(rom.w),
        'cubature_training_relative_residual':float(info['rel_residual']),
        'offline_seconds':{'common_mesh_and_linear_model':mesh_time,'linear_unit_load_responses':video_setup,
                           'nonlinear_training_grasps':training_time,'CMS_POD_and_projected_gradients':basis_time,
                           'cubature_fit':ec_time},
        'checks':checks,
        'methods':{k:summarize(m,data,times,ref,contact) for k,(data,times) in runs.items()}
    }
    (HERE/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    make_plot(results)
    for k,v in results['methods'].items():print(k,v['median_grasp_ms'],v['final_grip_per_finger_N'],flush=True)


if __name__=='__main__':
    if os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        raise ValueError("Set OPENBLAS_NUM_THREADS=1 for a single-thread benchmark.")
    main()
