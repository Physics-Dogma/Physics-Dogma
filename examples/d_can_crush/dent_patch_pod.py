"""Experimental local shell POD with positive quadrature for inactive patch interiors.

Train with the two offset grips from dent_local_study before replaying the nominal grip.
A patch is four axial by eight circumferential nodes. Elements spanning patches,
floor-adjacent nodes, and patches touching training activity stay fully integrated.
"""
import argparse
import copy
import json
import time

import numpy as np
from scipy.optimize import nnls
import warp as wp

from dent_local_study import STUDY, can, run

RANK = 6


def basis(values, weights, xyz):
    weights = weights / weights.mean()
    root = np.sqrt(weights)
    coords = xyz - xyz.mean(0)
    # Constant plus two leading spatial gradients permit translation and smooth tilt.
    geom = np.column_stack([np.ones(len(xyz)), np.linalg.svd(coords, full_matrices=False)[0][:,:2]])
    q = np.linalg.qr(root[:,None]*geom)[0]
    y = root[:,None] * values
    residual = y - q @ (q.T @ y)
    _, modes = np.linalg.eigh(residual @ residual.T)
    q = np.linalg.qr(np.column_stack([q,modes[:,-(RANK-3):]]))[0]
    return q / root[:,None], q * root[:,None]


def quadrature(generalized, cap):
    # Each column is an element's force/moment projected onto the local test basis.
    blocks = [g.reshape(-1,21) for g in generalized]
    blocks = [a / max(np.linalg.norm(a),1e-30) for a in blocks]
    a = np.vstack([*blocks, np.ones((1,21))/21])
    target = a.sum(axis=1)
    norms = np.maximum(np.linalg.norm(a,axis=0),1e-20)
    residual = target.copy()
    chosen = []
    for _ in range(cap):
        score = a.T @ residual / norms
        score[chosen] = -np.inf
        chosen.append(int(np.argmax(score)))
        w = nnls(a[:,chosen],target)[0]
        residual = target - a[:,chosen] @ w
        if np.linalg.norm(residual) <= .035*np.linalg.norm(target):
            break
    weights = np.zeros(21)
    weights[chosen] = w
    return weights, np.linalg.norm(residual)/np.linalg.norm(target)


def train(world, cap):
    start = time.perf_counter()
    folders = [STUDY/'train_high',STUDY/'train_low']
    activity = [np.load(f/'activity.npz')['mask'] for f in folders]
    active = np.concatenate(activity).any(0)
    m = world.m
    q = m.quads
    protected = np.zeros(m.n_nodes,bool)
    protected[q[active].ravel()] = True
    protected |= m.x0[:,2] < m.x0[:,2].min()+.006
    protected |= np.any(m.free_v != 1,axis=1) | np.any(m.free_w != 1,axis=1)
    def snapshots(name):
        return np.concatenate([np.load(f/(name+'.npy'),mmap_mode='r')[:len(mask):4]
                               for f,mask in zip(folders,activity)])
    vel, spin, forces = [snapshots(name) for name in ['v','w','fem']]
    nc = world.n_circ
    nrows = m.n_nodes // nc
    grid = np.arange(m.n_nodes).reshape(nrows,nc)
    ew = np.ones(len(q))
    fit_errors=[]
    patch_nodes, phi_test, phi_trial = [],[],[]
    for row in range(0,nrows-3,4):
        for col in range(0,nc,8):
            nodes = grid[row:row+4,col:col+8]
            if protected[nodes].any():
                continue
            elements = nodes[:-1,:-1].ravel()
            node = nodes.ravel()
            uv, tv = basis(vel[:,node,:].transpose(1,0,2).reshape(32,-1),m.mass[node],m.x0[node])
            uw, tw = basis(spin[:,node,:].transpose(1,0,2).reshape(32,-1),m.inertia[node],m.x0[node])
            # The element index matches the index of its lower-left node.
            corner = np.searchsorted(node,q[elements])
            assert np.array_equal(node[corner],q[elements])
            local = forces[:,:,elements].reshape(len(forces),4,6,21).astype(float)
            modal = [np.einsum('tcde,eck->tdke',local[:,:,sl,:],u[corner],optimize=True)
                     for u,sl in [(uv,slice(0,3)),(uw,slice(3,6))]]
            ew[elements], error = quadrature(modal, cap)
            fit_errors.append(error)
            patch_nodes.append(node)
            phi_trial.append(np.stack([uv.T,uw.T]))
            phi_test.append(np.stack([tv.T,tw.T]))
    np.savez(STUDY/f'patch_basis_{cap}.npz',nodes=patch_nodes,trial=phi_trial,test=phi_test,weights=ew)
    info = dict(patches=len(patch_nodes),rank=RANK, max_samples_per_patch=cap,
                median_patch_training_residual=float(np.median(fit_errors)),protected_training_elements=int(active.sum()),
                reduced_nodes=32*len(patch_nodes),sampled_elements=int((ew>1e-9).sum()),
                total_elements=len(q),offline_fit_s=time.perf_counter()-start)
    (STUDY/f'basis_summary_{cap}.json').write_text(json.dumps(info,indent=2))
    print(info,flush=True)


@wp.func_native("""
#ifdef __CUDA_ARCH__
for (int delta=16; delta; delta/=2) val += __shfl_xor_sync(0xffffffff,val,delta);
#endif
return val;
""")
def warp_sum(val: float) -> float: ...


@wp.func
def sum_vec(v: wp.vec3):
    return wp.vec3(warp_sum(v[0]),warp_sum(v[1]),warp_sum(v[2]))


@wp.kernel(enable_backward=False)
def project(ids:wp.array2d(dtype=int), trial:wp.array4d(dtype=float),test:wp.array4d(dtype=float),
            v:wp.array(dtype=wp.vec3), w:wp.array(dtype=wp.vec3), x:wp.array(dtype=wp.vec3),
            oldv:wp.array(dtype=wp.vec3),oldw:wp.array(dtype=wp.vec3),oldx:wp.array(dtype=wp.vec3),dt:wp.array(dtype=float)):
    idx=wp.tid()
    p=idx//32
    l=idx%32
    n=ids[p,l]
    dv=v[n]-oldv[idx]
    dw=w[n]-oldw[idx]
    projected_v=wp.vec3(0.0)
    projected_w=wp.vec3(0.0)
    for k in range(trial.shape[2]):
        projected_v=projected_v+trial[p,0,k,l]*sum_vec(test[p,0,k,l]*dv)
        projected_w=projected_w+trial[p,1,k,l]*sum_vec(test[p,1,k,l]*dw)
    # Applying the correction to the full update makes an identity basis exact,
    # including the original float32 position rounding during slow loading.
    correction=projected_v-dv
    vn=v[n]+correction
    wn=w[n]+(projected_w-dw)
    v[n]=vn
    w[n]=wn
    xn=x[n]
    if correction[0]!=0.0 or correction[1]!=0.0 or correction[2]!=0.0:
        xn=oldx[idx]+dt[0]*vn
    x[n]=xn
    oldx[idx]=xn
    oldv[idx]=vn
    oldw[idx]=wn


@wp.kernel(enable_backward=False)
def scale_forces(ids:wp.array(dtype=int),weights:wp.array(dtype=float),f:wp.array2d(dtype=float)):
    c,i=wp.tid()
    f[c,ids[i]]=f[c,ids[i]]*weights[i]


def install(world, e, cubature, cap, identity=False):
    if e.x64_on:
        raise ValueError('This pilot uses the production float32 nodal update.')
    with np.load(STUDY/f'patch_basis_{cap}.npz') as data:
        nodes=data['nodes']
        trial,test,weights=[data[n] for n in ['trial','test','weights']]
    def gpu(a, dtype):
        return wp.array(np.ascontiguousarray(a),dtype=dtype,device=e.dev)
    if identity:
        trial = test = np.broadcast_to(np.eye(32),(len(nodes),2,32,32))
    ids=gpu(nodes,wp.int32)
    trial=gpu(trial,wp.float32)
    test=gpu(test,wp.float32)
    oldx=gpu(e.x.numpy()[nodes.ravel()],wp.vec3)
    oldv=gpu(e.v.numpy()[nodes.ravel()],wp.vec3)
    oldw=gpu(e.w.numpy()[nodes.ravel()],wp.vec3)
    s=copy.copy(e)
    kept=np.flatnonzero(weights>1e-9) if cubature else np.arange(e.E)
    varied=np.flatnonzero(np.abs(weights[kept]-1)>1e-8) if cubature else np.empty(0,int)
    if cubature:
        q=world.m.quads[kept]
        s.E=len(q)
        s.quads=gpu(q.ravel(),wp.int32)
        s.e1p=gpu(e.e1p.numpy()[kept],wp.vec3)
        s.thick=gpu(world.m.thick[kept],wp.float32)
        s.mat=gpu(world.m.mat[kept],wp.int32)
        # History arrays start at zero. Their prefix indexes selected elements.
        corners=q.ravel()
        e.node_list=gpu(np.argsort(corners,kind='stable'),wp.int32)
        e.node_ptr=gpu(np.r_[0,np.bincount(corners,minlength=e.N).cumsum()],wp.int32)
        wids=gpu(varied,wp.int32)
        scalar=gpu(weights[kept[varied]],wp.float32)
    def step():
        s._element_step()
        if len(varied):
            wp.launch(scale_forces,dim=(24,len(varied)),inputs=[wids,scalar,e.fem],device=e.dev)
        e._contact_node_step()
        wp.launch(project,dim=nodes.size,inputs=[ids,trial,test,e.v,e.w,e.x,oldv,oldw,oldx,e.dt_arr],device=e.dev,block_dim=128)
    e._one_step=step


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['train','full','pod','ecm','identity'])
    p.add_argument('--repeat',type=int,default=1)
    p.add_argument('--cap', type=int, choices=range(1,22), default=21)
    args=p.parse_args()
    if args.mode=='train':
        train(can.Sim('dent',dict(can.DEFAULTS)).world,args.cap)
    else:
        configure=None if args.mode=='full' else lambda w,e:install(w,e,args.mode=='ecm',args.cap,args.mode=='identity')
        run('fine',args.repeat,True,configure=configure,output=STUDY/(f'{args.mode}_{args.repeat}' if args.cap==21 else f'{args.mode}{args.cap}_{args.repeat}'))
