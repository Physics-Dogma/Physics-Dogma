"""Flip a sealed hourglass using the Robotics_simulator Panda and a Warp DEM solver."""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import warp as wp

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(HERE.parent)]
from src.robot.panda import PandaKinematics
from src.ssdem import warp_hourglass as dem
from src.utils import video_pipeline as vp
import _material_clips as clips

PROFILE=np.array([[.033,-.068],[.033,-.045],[.0065,-.002],[.0065,.002],[.033,.045],[.033,.068]])
Q0=np.array([0.,.68,0.,-1.55,0.,.68+1.55-np.pi/2,np.pi/4])
R=.0012
T_START=.48
T_FLIP=2.40

def angles(t):
    u=np.clip((t-T_START)/T_FLIP,0,1)
    return np.pi*u**3*(10-15*u+6*u*u), np.pi*30*u*u*(1-u)**2/T_FLIP

def packing(n):
    rng=np.random.default_rng(42)
    pitch=2.08*R
    layers=[]
    for z in np.arange(-.068+1.10*R,-.003,pitch):
        grid=np.mgrid[-14:15,-14:15].reshape(2,-1).T*pitch
        grid+=rng.uniform(-.012*R,.012*R,grid.shape)
        grid=grid[np.linalg.norm(grid,axis=1)<np.interp(z,PROFILE[:,1],PROFILE[:,0])-1.5*R]
        rng.shuffle(grid)
        layers.extend(np.c_[grid,z+rng.uniform(-.012*R,.012*R,len(grid))])
    if not 0<n<=len(layers): raise ValueError(f'capacity {len(layers)}')
    return np.asarray(layers[:n],np.float32)

def simulate(out,n,sub):
    out.mkdir(parents=True,exist_ok=True)
    if sub<2 or sub%2: raise ValueError('substeps must be even')
    wp.init()
    dev=wp.get_device('cuda:0')
    wp.set_device(dev)
    arm=PandaKinematics()
    R0,p0=arm.hand(Q0)
    np.testing.assert_allclose(R0[:,2],[-1,0,0],atol=1.e-10)
    center=p0+.181*R0[:,2]
    dt=.02/sub
    start=clips.machine_state()
    t=np.arange(501*sub+1)*dt
    a,om=angles(t)
    pose=wp.array(np.c_[np.cos(a),np.sin(a),om].astype('f'),dtype=wp.vec3)
    prof=wp.array(PROFILE.astype('f'),dtype=wp.vec2)
    init=packing(n)
    vec=lambda:wp.zeros(n,dtype=wp.vec3)
    pos=[wp.array(init,dtype=wp.vec3),vec()]
    v=[vec(),vec()]
    spin=[vec(),vec()]
    heads=wp.full(32*64*64,-1,dtype=int)
    nxt=wp.zeros(n,dtype=int)
    stamp=wp.full(n*(n+3),-1,dtype=int)
    slip=wp.zeros(n*(n+3),dtype=wp.vec3)
    tick=wp.zeros(1,dtype=int)
    wp.load_module(module=dem,device=dev)
    wp.synchronize()
    with wp.ScopedCapture(device=dev) as cap:
        for s in range(sub):
            k=s%2
            wp.launch(dem.insert,n,[pos[k],heads,nxt])
            wp.launch(dem.step,n,[pos[k],v[k],spin[k],pos[1-k],v[1-k],spin[1-k],
                                  heads,nxt,stamp,slip,tick,pose,prof,n,dt])
            wp.launch(dem.clear_cells,n,[pos[k],heads])
            wp.launch(dem.advance,1,[tick])
    xyz=[init]; counts=[0]; wall=[]; leaks=0; full=None
    for i in range(1,501):
        t0=time.perf_counter()
        wp.capture_launch(cap.graph)
        wp.synchronize_device(dev)
        wall.append(time.perf_counter()-t0)
        p=pos[0].numpy()
        if not np.isfinite(p).all(): raise RuntimeError('nonfinite grain')
        xyz.append(p)
        co,si=np.cos(a[i*sub]),np.sin(a[i*sub])
        yl=co*p[:,1]+si*p[:,2]
        zl=-si*p[:,1]+co*p[:,2]
        rr=np.hypot(p[:,0],yl)
        leaks=max(leaks,int(np.sum((rr>np.interp(zl,PROFILE[:,1],PROFILE[:,0]))|(abs(zl)>.068))))
        num=int(np.sum(zl>.002+R))
        counts.append(num)
        if i*.02>T_START+T_FLIP and num==n:
            if full is None: full=i
            if i-full>=15: break
        else: full=None
    total=len(wall)*.02
    times=np.arange(len(xyz))*.02
    qs=np.tile(Q0,(len(times),1))
    ai,_=angles(times)
    qs[:,-1]-=ai
    Rs,ps=arm.hand_batch(qs)
    rot=Rs@R0.T
    centers=ps+.181*Rs[:,:,2]
    np.testing.assert_allclose(centers,np.broadcast_to(center,centers.shape),atol=1.e-10)
    np.testing.assert_allclose(rot[:,2,1],np.sin(ai),atol=1.e-10)
    np.testing.assert_allclose(rot[:,1,1],np.cos(ai),atol=1.e-10)
    meta=dict(backend='NVIDIA Warp',gpu=dev.name,dt_s=dt,n=n,fps=50,sim_time_s=total,wall_physics_s=sum(wall),
              physics_rtf=total/sum(wall),crossed_final=counts[-1],outside_max_sampled=leaks,
              drained_time_s=full*.02 if full is not None else None,machine_start=start,machine_end=clips.machine_state())
    (out/'summary.json').write_text(json.dumps(meta,indent=2))
    np.savetxt(out/'flow.csv',np.c_[times,counts,[0.,*wall]],fmt=['%.2f','%d','%.8f'],delimiter=',',header='time_s,opposite_chamber,physics_wall_s',comments='')
    print(meta,flush=True)
    if full is None or leaks: raise RuntimeError('incomplete transfer or escaped grains')
    vp.save_states(out/'states',dict(xyz=np.asarray(xyz[:-1])+center,rot=rot[:-1],q=qs[:-1],center=centers[:-1],b=np.array(counts[:-1])),times=times[:-1],meta=meta)

def render(out):
    from src.rendering.meshes import cylinder,merge,box
    from src.rendering.iso_surface import FluidSurface
    from src.rendering.scene_renderer import PandaFrame,FreeCamera,PandaSceneRenderer,PandaSceneLayout,SurfaceMesh
    from src.rendering.particles import ParticleSet
    from src.rendering.status_panel import Row,Cell
    # Render the transparent wall with the same mesh pass used for the beer-pong goblet.
    # Round the outside of the glass while keeping all solid glass outside the DEM cavity.
    z=np.linspace(PROFILE[0,1],PROFILE[-1,1],145)
    inner=np.interp(z,PROFILE[:,1],PROFILE[:,0])
    kernel=np.hanning(19)
    radius=np.convolve(np.pad(inner,9,mode='edge'),kernel/kernel.sum(),mode='valid')+.0014
    assert np.all(radius>inner)
    phi=np.arange(112)*2*np.pi/112
    cs,sn=np.cos(phi),np.sin(phi)
    def rings(rad,heights):
        return np.stack([rad[:,None]*cs,rad[:,None]*sn,np.broadcast_to(heights[:,None],(len(rad),len(cs)))],axis=-1)
    V=rings(radius,z).reshape(-1,3)
    slope=np.gradient(radius,z)
    N=rings(np.ones_like(z),-slope).reshape(-1,3)
    N/=np.linalg.norm(N,axis=1,keepdims=True)
    ix=np.arange(len(V)).reshape(len(z),-1)
    lo,hi=ix[:-1],ix[1:]
    ne=np.roll(lo,-1,axis=1)
    F=np.stack((lo,ne,hi,ne,np.roll(hi,-1,axis=1),hi),axis=-1).reshape(-1,3)
    glass_mesh=(V,F,N)
    brass=(.75,.56,.31)
    caps=merge([cylinder([0,0,sign*.0678],[0,0,sign*.0702],.0352,n=112) for sign in [-1,1]])
    collar=cylinder([0,0,-.0016],[0,0,.0016],radius[len(z)//2]+.0010,n=112,caps=False)
    stem=cylinder([.0086,0,0],[.057,0,0],.0036,n=40)
    handle=box([.066,0,0],[.031,.014,.014])
    meshes=[(caps,brass),(merge([collar,stem]),brass),(handle,(.27,.32,.36))]
    class Scene:
        def build_frame(self,state):
            empty=np.empty((0,3))
            surfaces=[SurfaceMesh(m.vertices@state['rot'].T+state['center'],m.faces,rgb=color,smooth=False) for m,color in meshes]
            grains=ParticleSet(state['xyz'],radius=R,rgb=(.93,.57,.17),color_jitter=.14,min_pixels=0)
            return PandaFrame(state['q'],empty,empty,np.empty(0),np.empty(0),np.zeros(3),np.eye(3),np.ones(3),
                             draw_object=False,finger_opening=.014,surfaces=surfaces,particles=[grains],
                             fluids=[FluidSurface(mesh=glass_mesh,pose=(state['rot'],state['center']),
                                      rgb=(.72,.89,.92),opacity=.15,specular=.68,shininess=88.,name='Glass')])
    def cam(i,t):
        u=np.clip((t-.1)/1.23,0.,1.)
        u=u*u*(3-2*u)
        return FreeCamera([.25+.077*u,0,.34-.071*u],1.18-.87*u,69-32*u,-14+8*u,38)
    def panel(i,ctx):
        return [Row('Grains',[Cell(str(ctx['meta']['n']))]),Row('Transferred',[Cell(str(int(ctx['state']['b'])))]),*clips.speed_rows(ctx['meta'])]
    size=(1280,720)
    clips.render_clips(out,Scene(),panel,cam,lambda:PandaSceneRenderer(None,PandaSceneLayout(pedestal_height=0),panda_fingers=True,shadow_res=2048),size=size)
    clips.assemble_videos(out,size=size)

if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--particles',type=int,default=3468)
    arg.add_argument('--substeps',type=int,default=140)
    arg.add_argument('--out',type=Path,default=None)
    arg.add_argument('--video',action='store_true')
    arg.add_argument('--render-only',action='store_true')
    args=arg.parse_args()
    if args.out is None: args.out=HERE/'results'/f'robot_flip_{args.particles}'
    if not args.render_only: simulate(args.out,args.particles,args.substeps)
    if args.video or args.render_only: render(args.out)
