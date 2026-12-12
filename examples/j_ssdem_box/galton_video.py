"""Overlay a front projection and measured live bin counts on the saved Panda recording."""
from pathlib import Path
import sys, subprocess, shutil,json,csv
import numpy as np
import cv2
D=Path(sys.argv[1]); xyz=np.fromfile(D/'positions.f32','float32').reshape(-1,3468,3)
t=np.loadtxt(D/'poses.txt')[:,0]; assert len(t)==len(xyz)==211
edges=np.linspace(.209,.451,12); N=3468
def bins(q):
 x,y,z=q.T; take=(x>=edges[0])&(x<edges[-1])&(y>=-.080)&(y<=-.032)&(z>=0)&(z<.055)
 return np.histogram(x[take],edges)[0]
series=np.array([bins(q) for q in xyz]); assert series[-1].sum()==N
np.savetxt(D/'bin_history.csv',np.c_[t,series],fmt=['%.2f']+['%d']*11,delimiter=',',header='time_s,'+','.join(f'bin_{i}' for i in range(1,12)),comments='')
W,H=1600,800
cap=cv2.VideoCapture(str(D/'video_clean.mp4'));assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==210
proc=subprocess.Popen([shutil.which('ffmpeg') or str(Path(sys.executable).with_name('ffmpeg')),'-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-r','50','-s',f'{W}x{H}','-i','-','-c:v','libx264','-preset','fast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(D/'galton_board.mp4')],stdin=subprocess.PIPE)
def txt(im,s,x,y,size=.65,c=(237,233,219),th=1):
 cv2.putText(im,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,c,th,cv2.LINE_AA)
def X(x):return int(994+(x-.209)*2260)
def Z(z):return int(558-z*2260)
base=np.full((H,W,3),(42,34,27),np.uint8)
txt(base,'Galton board',32,58,1.45,th=3);txt(base,'Panda wrist pour   /   3,468 spheres   /   5 mm',33,99,.73)
txt(base,'Front projection',994,55,.95,th=2);txt(base,'7 staggered pin rows   /   11 bins',995,88,.65)
txt(base,'Number of spheres in each bin',994,612,.74,th=2)
for i in range(211):
 if i<210:
  ret,img=cap.read();assert ret
 out=base.copy();out[176:698,18:946]=cv2.resize(img,(928,522))
 q=xyz[i];j=np.argsort(q[:,1])[::-1]; xx=(994+(q[j,0]-.209)*2260).astype(int);zz=(558-q[j,2]*2260).astype(int)
 for x,z in zip(xx,zz):
  if 100<=z<=558:cv2.circle(out,(x,z),5,(63,164,232),-1,cv2.LINE_AA)
 for row in range(7):
  for k in range(11):
   x=.209+(.5 if row%2 else 1)*.022+k*.022
   if x<.451-1e-6:cv2.circle(out,(X(x),Z(.163-row*.016)),6,(182,113,47),-1,cv2.LINE_AA)
 cv2.line(out,(X(.209),Z(0)),(X(.451),Z(0)),(180,165,144),2)
 for j,x in enumerate(edges):cv2.line(out,(X(x),Z(0)),(X(x),Z(.174 if j in (0,11) else .055)),(180,165,144),2)
 for j,n in enumerate(series[i]):
  x=X((edges[j]+edges[j+1])/2); y=722-int(75*n/max(series.max(),1));cv2.rectangle(out,(x-15,y),(x+15,722),(98,171,91),-1)
  txt(out,str(n),x-len(str(n))*5,y-7,.52);txt(out,str(j+1),x-6,751,.46)
 txt(out,f'{t[i]:.2f} s    |    In bins: {series[i].sum():,} / {N:,}',30,752,.9,th=2)
 proc.stdin.write(out.tobytes())
 if i==80: cv2.imwrite(str(D/'drop.jpg'),out)
 if i==210:
  cv2.imwrite(str(D/'final_bins.jpg'),out)
  for _ in range(99):proc.stdin.write(out.tobytes())
proc.stdin.close();assert proc.wait()==0
print(series[-1])
