"""Time all 14500 coupled arm/cloth steps; sample material-point drift outside the timer."""
from pathlib import Path
import argparse,importlib.util,sys,json,time,os
import numpy as np
D=Path(__file__).resolve().parent; E=D.parent;R=E.parents[1]
sys.path[:0]=[str(R),str(E),str(E/'shell_pullout')]
ap=argparse.ArgumentParser();ap.add_argument('method',choices=['fd','fem']);ap.add_argument('--steps',type=int,default=14500);a=ap.parse_args()
out=E/'results/shell_fold'/((a.method if a.steps==14500 else a.method+'_smoke'));out.mkdir(parents=True,exist_ok=True)
if a.method=='fd':
    import src.cloth
    name='src.cloth._cloth_mj_native'
    path=next((R/'build/cloth_fd_fold/lib').glob('_cloth_mj_native*.so'))
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module);setattr(src.cloth,'_cloth_mj_native',module)
from cloth import make_scene,SceneSettings
from compare_self_repulsion import pad_markers
from src.cloth import mj_native
sc=make_scene(SceneSettings(books=False))
assert sc.s.N==61 and sc.s.h==.001 and sc.s.grip_force==30.
if a.method=='fd':
    import warp as wp
    from operators import Shell,assemble
    op=Shell(sc.mesh,'fd','cuda:0')
    def inject(e):
        op.pos.assign(np.ascontiguousarray(e.x))
        op.f.zero_();op.k.zero_()
        wp.launch(assemble,op.nq,inputs=[op.pos,*op.inputs,op.f,op.k],device=op.device)
        e.e.fd_values(op.f.numpy(),op.k.numpy())
    from unittest.mock import patch
    class FD(mj_native.ClothMJ):
        def step(self,*args):
            inject(self)
            return super().step(*args)
    def factory(model,geoms,opt,flex,self_collide,drag,pinned,armdiag,native):
        assert self_collide and drag is not None and pinned is None
        model.Q=op.qb.copy()
        e=FD(model,geoms,opt,flex,self_collide,drag,pinned,armdiag)
        e.e.fd_pattern(np.repeat(np.arange(e.n,dtype='i'),np.diff(op.p)),op.c)
        return e
    x=sc.cloth.x;v=sc.cloth.v
    with patch.object(mj_native,'make_mj_cloth',factory):sc.cloth=sc._make_mj_cloth()
    sc.cloth.x=x;sc.cloth.v=v;sc.cloth.threads=sc.s.threads
    inject(sc.cloth) # compile Warp before starting timer
assert sc.cloth.e.opt.self_collide
marks=[np.asarray(g) for g in json.loads((E/'results/fold_7200_gpu/cpu.json').read_text())['marker_ids']]
frames=[];step_ms=[];pair=[];drift=[];local_base=None;status='running'
def progress():
    tmp=out/'progress.tmp';tmp.write_text(json.dumps(dict(status=status,steps=len(step_ms),physics_wall_s=sum(step_ms)/1000)));tmp.replace(out/'progress.json')
np.savez(out/'initial.npz',x=sc.cloth.x,v=sc.cloth.v,z=sc.robot.z,refs=np.asarray([sc.ref(k*.001)[0] for k in range(a.steps)]))
try:
    for k in range(1,a.steps+1):
        t=time.perf_counter(); info=sc.step();elapsed=time.perf_counter()-t
        if not info.converged:raise RuntimeError(f'Newton did not converge at step {k}')
        step_ms.append(elapsed*1000)
        pair.append(info.n_self)
        if k%20==0 or k==a.steps:frames.append(sc.cloth.x.copy().astype('f'))
        if 4700<=k<=12600 and k%10==0:
            _,xy=pad_markers(sc,marks)
            if local_base is None:local_base=xy.copy()
            ds=np.linalg.norm(xy-local_base,axis=1)*1000
            drift.append((k,ds.mean(),ds.max()))
        if k==1 or k%250==0:progress(); print(k,sc.log['phase'][-1],round(sum(step_ms)/1000,2),info.n_self,sc.F[:,0],flush=True)
    status='complete'
except BaseException as ex:
    status=repr(ex);raise
finally:
    progress()
    np.savez(out/'run.npz',final=sc.cloth.x,frames=np.asarray(frames),ms=step_ms,n_self=pair,drift=drift,**{k:np.asarray(sc.log[k]) for k in ['t','z','F','phase','grip_state','pen_geom','newton']})
