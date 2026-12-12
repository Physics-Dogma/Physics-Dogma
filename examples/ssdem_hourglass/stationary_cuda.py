"""Run the GPU hourglass from any working directory."""
from pathlib import Path
import argparse,os,shutil,sys,subprocess as sp
here=Path(__file__).resolve().parent; root=here.parents[1]
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--preset',choices=['standard','speed'],default='standard');p.add_argument('--out',type=Path);p.add_argument('--video',action='store_true');a=p.parse_args()
n,sub=(3468,128) if a.preset=='standard' else (1600,132)
out=a.out or here/'results'/('latest_'+a.preset)
target=root/'build/ssdem/hourglass_standard';target.parent.mkdir(parents=True,exist_ok=True)
src=here/'hourglass.cu';headers=[root/'cpp/ssdem'/f for f in ('ssdem_cuda.cuh','hourglass.cuh','ssdem.hpp')]
if not target.exists() or max(f.stat().st_mtime for f in [src,*headers])>target.stat().st_mtime:
 nv=os.getenv('CUDACXX') or shutil.which('nvcc')
 if not nv: p.error('Set CUDACXX to the CUDA compiler or add nvcc to PATH.')
 args=[nv,'-arch=native','--expt-relaxed-constexpr','-DSSDEM_HOURGLASS','-DGROUP_SIZE=2','-O3','-std=c++17']
 if os.getenv('CUDAHOSTCXX'):args.extend(['-ccbin',os.environ['CUDAHOSTCXX']])
 sp.run([*args,str(src),'-o',str(target)],check=True)
sp.run([str(target),str(out),str(sub),str(n)],check=True)
if a.video:sp.run([sys.executable,str(here/'render.py'),str(out)],check=True)
