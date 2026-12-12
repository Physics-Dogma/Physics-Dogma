"""Animate a zero-based histogram directly from the recorded grain coordinates."""
from pathlib import Path
import sys, subprocess, shutil
import cv2
import numpy as np
D=Path(sys.argv[1]);xyz=np.fromfile(D/'positions.f32','float32').reshape(-1,3468,3)
edges=np.linspace(.165,.495,12)
def counts(q):
 x,y,z=q.T;return np.histogram(x[(y>=-.080)&(y<=-.032)&(z>=0)&(z<.071)],edges)[0]
a=np.array([counts(q) for q in xyz]);assert a[-1].sum()==3468
np.savetxt(D/'bin_history.csv',np.column_stack([np.arange(len(a))*.02,a]),fmt=['%.2f']+['%d']*11,delimiter=',',header='time_s,'+','.join(f'bin_{j}' for j in range(1,12)),comments='')
cap=cv2.VideoCapture(str(D/'video_clean.mp4')); assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==210
ff=shutil.which('ffmpeg') or str(Path(sys.executable).with_name('ffmpeg'))
pipe=subprocess.Popen([ff,'-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-r','50','-s','1440x810','-i','-','-c:v','libx264','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(D/'galton_distribution.mp4')],stdin=subprocess.PIPE)
def txt(im,s,x,y,k=.8,c=(226,232,234),w=1,align=False):
 if align:x-=cv2.getTextSize(s,0,k,w)[0][0]//2
 cv2.putText(im,s,(int(x),int(y)),0,k,c,w,cv2.LINE_AA)
ceiling=100*int(np.ceil(a.max()/100)); peak=a[-1].argmax(); central=100*a[-1,4:7].sum()/3468
for i in range(340):
 if i<210:ok,img=cap.read();assert ok
 v=a[min(i,210)]
 out=np.full((810,1440,3),(33,28,21),np.uint8)
 # Shift emphasis to the distribution after the pour. The axes start at zero throughout.
 e=np.clip((i-135)/50,0,1); e=e*e*(3-2*e)
 x=int(650-440*e); y=int(200-40*e); bottom=637; right=1380
 txt(out,'Where do the grains land?',46,75,1.55,w=3)
 txt(out,'GALTON BOARD    /    3,468 GRAINS    /    11 BINS',48,118,.68,(172,187,191))
 w=int(550-420*e);h=round(w*9/16); yy=int(234+400*e)
 if i<185:
  roi=out[yy:yy+h,30:30+w];alpha=min(1.,(185-i)/16);roi[:]=cv2.addWeighted(cv2.resize(img,(w,h)),alpha,roi,1-alpha,0)
 txt(out,'Grains per bin',x,y-22,.73)
 for value in range(0,ceiling+1,100):
  py=round(bottom-(bottom-y)*value/ceiling);cv2.line(out,(x,py),(right,py),(61,58,49),1)
  txt(out,str(value),x-48,py+5,.55,(165,178,180))
 step=(right-x)/11
 for j,n in enumerate(v):
  cx=int(x+(j+.5)*step); bw=int(.39*step); by=round(bottom-(bottom-y)*n/ceiling)
  if n:cv2.rectangle(out,(cx-bw,by),(cx+bw,bottom),(64,175,228),-1)
  if n:txt(out,str(n),cx,by-9,.64,w=1,align=True)
  txt(out,str(j+1),cx,bottom+30,.66,align=True)
 txt(out,'Bin number',(x+right)//2,bottom+67,.65,align=True)
 if i<185:txt(out,f'{min(i*.02,4.2):.2f} s    |    {v.sum():,} grains in bins',46,765,.8)
 else:txt(out,f'{v.sum():,} grains in bins' + (f'     /     Middle three bins: {central:.1f}%' if i>=210 else ''),x,765,.82)
 pipe.stdin.write(out.tobytes())
 if i==212:cv2.imwrite(str(D/'distribution.jpg'),out)
pipe.stdin.close();assert pipe.wait()==0
