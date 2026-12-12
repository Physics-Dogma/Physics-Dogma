"""Summarize saved 0--1 s responses. Run after sandwich_release.py and sandwich_release_theory.py."""
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sandwich_release import OUT
p=np.load(OUT/'primary.npz'); an=np.load(OUT/'theory.npz'); d=json.loads((OUT/'primary.json').read_text()); ad=json.loads((OUT/'theory.json').read_text())
ref=p['full']; t=p['t']; scale=np.array([1e3,1e-3]); assert len(ref)==100001 and np.isclose(t[-1],1.)
def metrics(est,reference):
    delta=est-reference
    return [*list(np.sqrt(np.mean(delta**2,axis=0))*scale),*list(np.linalg.norm(delta,axis=0)/np.linalg.norm(reference,axis=0)*100),*list(np.max(abs(delta),axis=0)*scale)]
rows=[]
for tag,z,wall in [('full FEM',ref,d['full_wall_s'])]+[(f'ROM {r}',p['rom'+r],np.median(v)) for r,v in d['rom_wall_s'].items()]+[('Timoshenko 256',an['256'],np.median(ad['wall_s']))]:
    assert z.shape==ref.shape and np.isfinite(z).all()
    rows.append([tag,wall,1/wall,*metrics(z,ref)])
with (OUT/'comparison.csv').open('w') as f:
    writer=csv.writer(f);writer.writerow(['model','online_wall_s','rtf','rmse_tip_mm','rmse_core_kPa','relative_rms_tip_pct','relative_rms_core_pct','max_abs_tip_error_mm','max_abs_core_error_kPa']);writer.writerows(rows)
print((OUT/'comparison.csv').read_text())
T=1/d['eig_hz'][0]; sel=t<=T
quality={'analytical_first_cycle_vs_full':metrics(an['256'][sel],ref[sel]),'theory_128_vs_256':metrics(an['128'],an['256']),
         'dt_half_vs_main_10ms':metrics(p['timecheck'][::2],ref[:1001]),'fundamental_Hz_full_Newmark':np.arctan(np.pi*d['eig_hz'][0]*d['dt_s'])/(np.pi*d['dt_s'])}
if (OUT/'refined.npz').exists():
    refined=np.load(OUT/'refined.npz')['full'];quality['refined_spatial_vs_main_10ms']=metrics(refined,ref[:len(refined)])
(OUT/'checks.json').write_text(json.dumps(quality,indent=2));print(quality)
fig,axes=plt.subplots(2,2,figsize=(10.8,5.8),sharey='row',layout='constrained')
for j,(lo,hi) in enumerate([(0,.012),(.988,1.)]):
    s=(t>=lo)&(t<=hi)
    for i,title in enumerate(['Tip displacement (mm)','Core shear stress (kPa)']):
        ax=axes[i,j]
        for z,label,color,ls in [(ref,'Full FEM','#162126','-'),(p['rom1'],'1 mode','#cd8741',':'),(p['rom64'],'64 modes','#217faa','--'),(an['256'],'Beam theory','#b03c62','-.')]:
            ax.plot(t[s]*1000,z[s,i]*scale[i],ls,color=color,lw=1.25,label=label)
        ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False);ax.set_xlim(lo*1000,hi*1000)
        if j==0: ax.set_ylabel(title)
        if i==1: ax.set_xlabel('Time after release (ms)')
for j,title in enumerate(['First 12 ms','Final 12 ms']): axes[0,j].set_title(title,loc='left')
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside upper center',ncol=4,frameon=False)
fig.savefig(OUT/'waveforms.png',dpi=180);plt.close(fig)
