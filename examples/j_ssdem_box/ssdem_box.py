"""Run the Panda SSDEM pour and optionally record it with the simulator's scene renderer."""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE.parent)]
import numpy as np
import _material_clips as clips
from src.utils import video_pipeline as vp


Q_START = np.array([0, .68, 0, -1.55, 0, .68+1.55-np.pi/2, np.pi/4])
DEFAULT_COUNT = 3468
CAPACITY = {"grid":1960,"compact":2475,"hcp":3205,"fine":4096,"small":3072,"small_dense":3468}

def build_solver(backend="cpu", packing="grid", galton=False):
    gpu = backend == "cuda"
    binary = ROOT / ("build/ssdem/pour_cuda" if gpu else "build/ssdem/pour")
    if gpu and packing.startswith("small"):
        binary = binary.with_name("pour_cuda_small")
    if galton:
        if not gpu: raise ValueError("Galton board requires CUDA")
        binary=binary.with_name("galton")
    binary.parent.mkdir(parents=True, exist_ok=True)
    sources = [HERE / "pour.cpp", ROOT / "cpp/ssdem/ssdem.hpp"]
    if gpu:
        sources.append(ROOT / "cpp/ssdem/ssdem_cuda.cuh")
    if galton: sources.append(ROOT / "cpp/ssdem/galton.cuh")
    if not binary.exists() or max(p.stat().st_mtime for p in sources) > binary.stat().st_mtime:
        if gpu:
            nvcc = os.getenv("CUDACXX") or shutil.which("nvcc")
            if not nvcc:
                raise RuntimeError("Set CUDACXX to nvcc or put the CUDA toolkit on PATH")
            compiler = [nvcc, "-arch=native", "--expt-relaxed-constexpr", "-DSSDEM_CUDA", "-x", "cu"]
            if galton: compiler += ["-DGALTON_BOARD"]
            if packing.startswith("small"):
                compiler += ["-DGROUP_SIZE=4"]
            if os.getenv("CUDAHOSTCXX"):
                compiler += ["-ccbin", os.environ["CUDAHOSTCXX"]]
        else:
            compiler = ["c++"]
        subprocess.run([*compiler,"-O3","-std=c++17",str(sources[0]),"-o",str(binary)],check=True)
    return binary


def simulate(out, count, backend="cpu", packing="grid", diameter_mm=13.6, sub=100, galton=False):
    from src.robot.panda import PandaKinematics
    arm = PandaKinematics()
    start_q = np.array([0., .5860957946329185, 0., -1.5115647952297786, 0., .5268642630678007, np.pi/4]) if galton else Q_START
    hand_R, pivot = arm.hand(start_q)
    np.testing.assert_allclose(hand_R[:, 2], [-1, 0, 0], atol=1e-12)
    binary = build_solver(backend,packing,galton)
    start = clips.machine_state()
    subprocess.run([str(binary), str(out), str(count), *map(str, pivot), str(sub), packing, str(diameter_mm)], check=True)
    end = clips.machine_state()
    summary = dict(line.split() for line in (out / "summary.txt").read_text().splitlines())
    n = int(summary["particles"])
    times, angles, outside = np.loadtxt(out / "poses.txt", unpack=True)
    xyz = np.fromfile(out / "positions.f32", np.float32).reshape(len(times), n, 3)
    qs = np.tile(start_q, (len(times), 1))
    qs[:, -1] -= angles
    # Verify that the box in the contact solver is rigidly attached to the rendered hand.
    rotations, positions = arm.hand_batch(qs)
    rel = rotations @ hand_R.T
    np.testing.assert_allclose(rel[:,2,1], np.sin(angles), atol=1e-10)
    np.testing.assert_allclose(rel[:,1,1], np.cos(angles), atol=1e-10)
    np.testing.assert_allclose(positions, np.broadcast_to(pivot, positions.shape), atol=1e-10)
    centers = positions + (.135+float(summary["box_width_m"])/2)*rotations[:,:,2]
    assert np.allclose(np.diff(times), .02)
    vp.save_states(out / "states", {"xyz": xyz[:-1], "center": centers[:-1], "rot":rel[:-1],
                   "q":qs[:-1], "outside":outside[:-1].astype(int)}, times=times[:-1],
                   units={"xyz":"m","center":"m","q":"rad"}, meta=dict(galton=galton,board_width_m=.308 if galton else None,board_depth_m=.032 if galton else None,backend=backend,packing=packing,dt_s=float(summary["dt_s"]),fps=50, sim_time_s=times[-1],
                   wall_physics_s=float(summary["wall_physics_s"]), physics_rtf=float(summary["rtf"]),
                   machine_start=start, machine_end=end, width=float(summary["box_width_m"]),
                   height=float(summary["box_height_m"]),radius=float(summary["radius"])))


def render(out):
    from src.rendering.meshes import box, merge
    from src.rendering.particles import ParticleSet
    from src.rendering.scene_renderer import FreeCamera, PandaFrame, PandaSceneLayout, PandaSceneRenderer, SurfaceMesh
    from src.rendering.status_panel import Cell, Row
    from _material_common import beside_panel

    meta = vp.StateReader(out / "states").index["meta"]
    w,h,r = (meta[k] for k in ("width","height","radius"))
    t=.003
    # The bottom and far side are solid. Outline the other sides to see the grains.
    pieces = [box([0,0,-(h+t)/2], [w+2*t,w+2*t,t]),
              box([0,(w+t)/2,0],[w,t,h]),
              box([(w+t)/2,0,0],[t,w,h]),
              box([w/2+.026,0,0],[.05,.028,.024])]  # handle between Panda pads
    for a in [-1,1]:
        for b in [-1,1]:
            pieces.append(box([a*(w+t)/2,b*(w+t)/2,0],[t,t,h]))
        pieces += [box([a*(w+t)/2,0,h/2],[t,w+2*t,t]), box([0,a*(w+t)/2,h/2],[w+2*t,t,t])]
    mesh=merge(pieces)
    def surface(m, color):
        return SurfaceMesh(m.vertices,m.faces,rgb=color,smooth=False)
    trayparts=[box([.3775,-.03,-.003],[.651,.706,.006])]
    for x in [.0535,.7015]:
        trayparts.append(box([x,-.03,.016],[.003,.706,.032]))
    for y in [-.3815,.3215]:
        trayparts.append(box([.3775,y,.016],[.645,.003,.032]))
    tray=surface(merge(trayparts),(.51,.61,.66))
    fixtures=[]
    if meta.get("galton"):
        from src.rendering.meshes import cylinder
        new=meta.get("board_width_m")==.308
        wide=new or meta.get("board_width_m")==.330
        lift=.050 if new else 0.
        left,right=(.176,.484) if new else ((.165,.495) if wide else (.209,.451))
        half_depth=meta.get("board_depth_m",.048)/2
        front,back=-.056-half_depth,-.056+half_depth
        pitch=(right-left)/11
        lip=(.071 if wide else .055)+lift
        mid=(front+back)/2; depth=back-front
        pins=[]
        for row in range(7):
            for j in range(11):
                x=left+(.5 if row%2 else 1)*pitch+j*pitch
                if x<right-1e-6:
                    z=.163+lift-row*(.014 if wide else .016)
                    pins.append(cylinder([x,front,z],[x,back,z],.0026,n=14))
        walls=[box([x,mid,(.174+lift)/2],[.002,depth,.174+lift]) for x in (left-.001,right+.001)]
        walls += [box([left+j*pitch,mid,lip/2],[.0016,depth,lip]) for j in range(1,11)]
        # Rim and end rails show the two transparent guide plates without obscuring the pins.
        for sign,y0 in [(-1,front-.001),(1,back+.001)]:
            y1=y0+(-.045 if sign<0 else .077)
            walls.append(box([(left+right)/2,y1,.210+lift],[right-left,.002,.002]))
            for x in (left,right):
                walls.append(cylinder([x,y0,.174+lift],[x,y1,.210+lift],.001,n=12))
        fixtures=[surface(merge(pins),(.21,.55,.70)),surface(merge(walls),(.43,.49,.57))]
    cam=beside_panel(FreeCamera([.32,-.06,.245],1.42,82,-22,40),frac=.09)
    def camera(i, time):
        if not meta.get("packing","").startswith("small"):
            return cam
        ease=lambda u:(u*u*(3-2*u))
        if meta.get("board_width_m")==.308:
            a=ease(np.clip((time-.12)/.85,0,1))
            b=ease(np.clip((time-1.45)/1.05,0,1))
            return FreeCamera([.32+.01*a,-.055,.235+.005*a-.155*b],1.32-.69*a-.28*b,80+10*b,-20+13*b,36)
        z=ease(np.clip((time-.15)/.75,0,1))*(1-ease(np.clip((time-2.55)/1.,0,1)))
        return beside_panel(FreeCamera([.32+.015*z,-.06-.005*z,.245-.085*z],1.42-.74*z,82,-22,40),frac=.09)
    class Scene:
        def build_frame(self, state):
            empty=np.empty((0,3))
            grains=ParticleSet(state["xyz"], radius=r,rgb=(.91,.60,.21),color_jitter=.16,min_pixels=0)
            container=SurfaceMesh(mesh.vertices@state["rot"].T+state["center"],mesh.faces,
                                  rgb=(.18,.44,.50),smooth=False)
            return PandaFrame(state["q"],empty,empty,np.empty(0),np.empty(0),np.zeros(3),np.eye(3),np.ones(3),
                             finger_opening=.014,draw_object=False,particles=[grains],surfaces=[tray,container,*fixtures])
    def rows(i, ctx):
        state = ctx["state"]
        return [Row("Model",[Cell("Soft-sphere DEM")]),Row("Time",[Cell(f'{ctx["reader"].index["times"][i]:.2f} s')]),
                Row("Spheres",[Cell(str(len(state["xyz"])))]),
                Row("Outside box",[Cell(str(int(state["outside"])))])] + clips.speed_rows(ctx["meta"])
    size = (1280,720)
    clips.render_clips(out,Scene(),rows,camera,
                       lambda:PandaSceneRenderer(None,PandaSceneLayout(pedestal_height=0),panda_fingers=True,shadow_res=2048),size=size)
    clips.assemble_videos(out,size=size)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--video", action="store_true", help="simulate, then render clean and detailed videos")
    g.add_argument("--render-only", action="store_true", help="render existing saved states")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--particles", type=int, default=None, metavar="N")
    p.add_argument("--backend", choices=("cpu","cuda"), default="cuda")
    p.add_argument("--packing", choices=CAPACITY, default="small_dense")
    p.add_argument("--diameter-mm", type=float, default=None, help="sphere diameter in mm (5 for fine, 13.6 for legacy fills)")
    p.add_argument("--substeps", type=int, help="DEM steps per 20 ms of physical time")
    p.add_argument("--galton", action="store_true", help="add stationary board and bins (CUDA, 5 mm small dense fill)")
    args = p.parse_args()
    if args.galton and (args.backend!="cuda" or args.packing!="small_dense" or args.diameter_mm not in (5,None)): p.error("--galton requires CUDA, small_dense and 5 mm")
    if args.particles is None:
        args.particles=DEFAULT_COUNT if args.packing=="small_dense" else 1960
    diameter = args.diameter_mm if args.diameter_mm is not None else (5.0 if args.packing in ("fine","small","small_dense") else 13.6)
    if not 3 <= diameter <= 13.6 or (args.packing not in ("fine","small","small_dense") and diameter!=13.6):
        p.error("use --packing fine for smaller diameters (3..13.6 mm)")
    sub = args.substeps if args.substeps is not None else (round((850 if args.packing=="small_dense" else 875)/diameter) if args.packing in ("fine","small","small_dense") else 100)
    if args.galton and args.substeps is None: sub=200
    if sub < 1: p.error("substeps must be positive")
    if args.out is None:
        suffix = f"_{diameter:g}mm_{sub}sub" if args.packing in ("fine","small","small_dense") else (f"_{sub}sub" if sub!=100 else "")
        if args.galton: suffix += "_galton_308x32mm"
        args.out = HERE / "results" / f"{args.backend}_{args.packing}_{args.particles}{suffix}"
    limit=5202 if args.galton else CAPACITY[args.packing]
    if not 1 <= args.particles <= limit:
        p.error(f"{args.packing} supports 1..{limit} particles")
    if not args.render_only:
        simulate(args.out, args.particles, args.backend, args.packing, diameter, sub, args.galton)
    if args.video or args.render_only:
        render(args.out)
