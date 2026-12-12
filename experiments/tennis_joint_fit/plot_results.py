"""Plot the measured drop fits and the separate, known-truth recovery tests."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiment import HERE, UNITS, SAMPLE, fit, simulate
import json
import numpy as np


def plot():
    report = json.loads((HERE/'results.json').read_text())
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10.7,4.25),layout='constrained')
    for a in (ax,bx):
        a.spines[['right','top']].set_visible(False)
        a.grid(axis='y',color='#e3e9ee')
        a.set_axisbelow(True)
    ax.scatter(SAMPLE,fit['obs']*1000,facecolors='white',edgecolors='#242c34',s=41,
               label='Recorded positions',zorder=3)
    styles=['-',(0,(5,3)),(0,(1,3))]
    colors=['#167b77','#d27129','#355586']
    for j,(record,color,style) in enumerate(zip(report['filmed_height_trials'],colors,styles)):
        values=np.array(record['estimate'])
        heights=simulate(tuple(np.log(values/UNITS)))[0][:len(SAMPLE)]
        ax.plot(SAMPLE,heights*1000,color=color,linestyle=style,lw=2.4,
                label=f"Fit {j+1}  ·  {values[1]:,.0f} kg/m³")
    ax.set(xlabel='Time after impact (s)',ylabel='Ball rise (mm)',title='One recorded rebound, three fits')
    ax.legend(frameon=False,fontsize=9,loc='lower center')
    for i,(mode,name,color,marker) in enumerate([
        ('trajectory','Heights only','#ca6d2c','o'),
        ('trajectory_force_mass','Heights + force + mass','#177b75','s')]):
        rows=[r for r in report['trials'] if r['mode']==mode and r['seed'] is None]
        for j,r in enumerate(rows):
            bx.scatter(np.arange(3)+(i-.5)*.22+(j-1)*.035,r['error_percent'],s=48,
                       color=color,marker=marker,alpha=.9,label=name if j==0 else None,zorder=3)
    bx.axhline(0,color='#687580',ls=':',lw=1.2)
    bx.set(xticks=np.arange(3),xticklabels=['Modulus','Density','Damping'],ylabel='Error from known value (%)',
           title='Synthetic recovery from three starts',ylim=(-18,18),xlim=(-.42,2.42))
    bx.legend(frameon=False,loc='upper right',fontsize=9)
    fig.savefig(HERE/'recovery.png',dpi=180)

if __name__=='__main__':
    plot()
