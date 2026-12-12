"""Compare the two complete runs at common times in the table frame. No registration."""
from pathlib import Path
import sys,json
import numpy as np
from PIL import Image,ImageDraw
from scipy.spatial import cKDTree
from matplotlib import pyplot as plt,colors
from matplotlib.collections import PolyCollection
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from src.cloth.mesh import grid_sheet
from src.cloth.check import layered_fraction
O=Path(__file__).resolve().parents[1]/'results/shell_fold'
mesh=grid_sheet(.25,.25,61,61); tri=mesh.tris
def crossings(x):
    # Vectorized version of the paper's independent segment/triangle test, at final positions.
    x=np.asarray(x,dtype=float)
    e=mesh.edges; p=x[tri]; center=p.mean(1);r=np.linalg.norm(p-center[:,None],axis=2).max()
    mid=x[e].mean(1);half=np.linalg.norm(x[e[:,0]]-mid,axis=1)
    groups=cKDTree(center).query_ball_point(mid,half+r);ei=np.repeat(np.arange(len(e)),[len(z) for z in groups]);ti=np.concatenate(groups).astype(int)
    a,b=e[ei].T
    m=~np.any((tri[ti]==a[:,None])|(tri[ti]==b[:,None]),axis=1)
    a,b,ti=a[m],b[m],ti[m]
    q=p[ti];u=q[:,1]-q[:,0];v=q[:,2]-q[:,0];d=x[b]-x[a];s=x[a]-q[:,0]
    dot=lambda a,b:np.einsum('ij,ij->i',a,b)
    h=np.cross(d,v);det=dot(u,h);ok=np.abs(det)>=1e-12
    inv=np.divide(1.,det,out=np.zeros_like(det),where=ok)
    U=inv*dot(s,h);Q=np.cross(s,u);V=inv*dot(d,Q);t=inv*dot(v,Q)
    return int((ok&(U>=0)&(U<=1)&(V>=0)&(U+V<=1)&(t>=0)&(t<=1)).sum())
def write():
    ds={};metrics={}
    for k in ('fem','fd'):
        r=np.load(O/k/'run.npz');assert len(r['ms'])==14500 and json.loads((O/k/'progress.json').read_text())['status']=='complete'
        ds[k]=r; x=r['final'];m=r['ms'];f=np.abs(r['F'][:,:,0]);n=r['n_self'];dr=r['drift'];hold=np.isin(r['phase'],['Hold','Lift','Carry'])
        assert np.isfinite(x).all() and np.all(np.isfinite(m))
        metrics[k]={'seconds_wall':float(m.sum()/1000),'rtf':float(14500/m.sum()),'mean_normal_held_N':f[hold].mean(0).tolist(),
                    'mean_normal_fold_N':f[r['phase']=='Fold'].mean(0).tolist(),
                    'peak_marker_mean_mm':float(dr[:,1].max()),'peak_any_marker_mm':float(dr[:,2].max()),'end_grasp_mean_mm':float(dr[-1,1]),
                    'layered_percent':100*layered_fraction(x,mesh.X),'self_contact_steps':int((n>0).sum()),'max_self_pairs':int(n.max()),
                    'end_intersections':crossings(x),'z_range_mm':(x[:,2]*1000).ptp().item() if np.__version__.startswith('1.') else float(np.ptp(x[:,2])*1000),
                    'max_z_mm':float(x[:,2].max()*1000),'phase_RTF':{p:float(1./m[r['phase']==p].mean()) for p in dict.fromkeys(r['phase'])}}
        checks=[crossings(xx) for xx in r['frames']]
        metrics[k].update(checked_frames=len(checks),crossing_frames=int(np.count_nonzero(checks)),max_crossings_any_frame=max(checks),first_crossing_s=None if not any(checks) else float((np.flatnonzero(checks)[0]+1)*.02))
    archive=O.parent/'handkerchief'
    chunks=json.loads((archive/'states/index.json').read_text())['chunks']
    archived=np.load(archive/'states'/chunks[-1]['file'])['x'][-1]
    metrics['paper_archive']={'rtf':json.loads((archive/'timing.json').read_text())['rtf'],
        'final_node_RMS_from_current_FEM_mm':float(1000*np.sqrt(np.mean(np.sum((archived-ds['fem']['final'])**2,axis=1)))),
        'final_node_RMS_from_current_FD_mm':float(1000*np.sqrt(np.mean(np.sum((archived-ds['fd']['final'])**2,axis=1))))}
    with np.load(O/'fem/initial.npz') as a,np.load(O/'fd/initial.npz') as b:
        assert all(np.array_equal(a[k],b[k]) for k in a.files)
    x,y=[ds[k]['final']*1000 for k in ('fem','fd')]
    delta=y-x;dist=np.linalg.norm(delta,axis=1)
    allpts=np.concatenate([x,y]);lo=np.floor(allpts[:,:2].min(0)-6);hi=np.ceil(allpts[:,:2].max(0)+6);pixel=.25
    shape=np.ceil((hi-lo)/pixel).astype(int)+1
    masks=[]
    for pts in [x,y]:
        img=Image.new('L',tuple(shape));draw=ImageDraw.Draw(img);xy=np.rint((pts[:,:2]-lo)/pixel).astype(int)
        for tr in tri:draw.polygon([tuple(v) for v in xy[tr]],fill=1)
        masks.append(np.asarray(img)>0)
    j=np.logical_and(*masks).sum()/np.logical_or(*masks).sum()
    metrics['comparison']={'equal_initial_and_commanded_trajectory':True,'gpu_over_cpu_speed':metrics['fd']['rtf']/metrics['fem']['rtf'],
        'node_RMS_mm':float(np.sqrt(np.mean(dist**2))),'node_median_mm':float(np.median(dist)),'node_p95_mm':float(np.percentile(dist,95)),
        'node_max_mm':float(dist.max()),'footprint_IoU':j,'footprint_pixel_mm':pixel,'centroid_shift_mm':np.linalg.norm(delta.mean(0)),
        'frame_rms_mm_at_seconds':{str(k/1000):float(1000*np.sqrt(np.mean(np.sum((ds['fd']['frames'][k//20-1].astype(float)-ds['fem']['frames'][k//20-1].astype(float))**2,axis=1)))) for k in (4700,5300,7500,9000,11000,12600,13100,14500)},
        'max_actual_arm_joint_difference_rad':float(np.abs(ds['fd']['z'][:,:7]-ds['fem']['z'][:,:7]).max())}
    (O/'comparison.json').write_text(json.dumps(metrics,indent=2))
    fig,axs=plt.subplots(3,2,figsize=(9.6,10.8),layout='constrained')
    norm=colors.Normalize(0,allpts[:,2].max()); cmap=plt.get_cmap('viridis'); levels=np.linspace(0,1,61)
    for ax,pts,title in zip(axs[0],[x,y],['CPU FEM','GPU finite difference']):
        z=pts[tri,2].mean(1);order=np.argsort(z); fc=cmap(norm(z[order])); polygons=pts[tri[order],:2]
        collection=PolyCollection(polygons,facecolors=fc,edgecolors=fc,linewidths=.34);ax.add_collection(collection)
        ax.set_title(title+' · after release',loc='left');ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),aspect='equal',xlabel='Table x (mm)',ylabel='Table y (mm)')
    from matplotlib.cm import ScalarMappable
    fig.colorbar(ScalarMappable(norm,cmap),ax=axs[0],shrink=.83,label='Height above table (mm)')
    for ax,pts in zip(axs[1],[x,y]):
        order=np.argsort(pts[tri,1].mean(1))[::-1]
        polygons=pts[tri[order]][:,:,[0,2]]
        fc=cmap(norm(pts[tri[order],2].mean(1)))
        ax.add_collection(PolyCollection(polygons,facecolors=fc,edgecolors=fc,linewidths=.34))
        ax.axhline(0,linewidth=.7,color='0.4')
        ax.set(xlim=(lo[0],hi[0]),ylim=(-5,allpts[:,2].max()+5),aspect='equal',xlabel='Table x (mm)',ylabel='Height (mm)')
        ax.set_title('Side view at 14.5 s',loc='left')
    ax=axs[2,0]; z=np.zeros((shape[1],shape[0],3))+1
    c1='#356897';c2='#d66a28';both='#453f53'
    for m,c in [(masks[0],c1),(masks[1],c2),(masks[0]&masks[1],both)]:z[m]=colors.to_rgb(c)
    ax.imshow(z,origin='lower',extent=(lo[0]-.5*pixel,lo[0]+(shape[0]-.5)*pixel,lo[1]-.5*pixel,lo[1]+(shape[1]-.5)*pixel))
    from matplotlib.patches import Patch
    ax.set_title('Final footprints in the same table frame',loc='left');ax.set(xlabel='Table x (mm)',ylabel='Table y (mm)')
    ax.legend(handles=[Patch(color=c,label=lbl) for c,lbl in [(c1,'FEM only'),(c2,'FD only'),(both,'Both')]],loc='upper right',fontsize=8)
    ax=axs[2,1]
    for k,c,name in [('fem',c1,'CPU FEM'),('fd',c2,'GPU FD')]:
        a=ds[k]['drift'];ax.plot(.001*a[:,0],a[:,1],label=name,color=c)
    ax.set(xlabel='Robot time (s)',ylabel='Mean drift of material markers (mm)');ax.set_title('Cloth slip in the pad frame',loc='left');ax.grid(alpha=.22);ax.legend()
    fig.savefig(O/'fold_comparison.png',dpi=160);plt.close(fig)
    return metrics
if __name__=='__main__':write()
