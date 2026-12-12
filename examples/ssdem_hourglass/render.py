"""Render saved 3-D grain centers. Front view, with depth sorting, spherical shading and a transparent vessel."""
from pathlib import Path
import sys,shutil,subprocess
import numpy as np
import cv2
d=Path(sys.argv[1]); stats=dict(l.split() for l in (d/'summary.txt').read_text().splitlines()); n=int(stats['n'])
q=np.fromfile(d/'positions.f32','f4').reshape(-1,n,3); assert np.isfinite(q).all()
rs=np.array([.033,.033,.0065,.0065,.033,.033]); zs=np.array([0,.022,.065,.069,.112,.136]);rad=.0012
assert (np.hypot(q[:,:,0],q[:,:,1])<=np.interp(q[:,:,2],zs,rs)+1e-6).all()
assert (q[:,:,2]>=0).all() and (q[:,:,2]<=zs[-1]).all() and (q[-1,:,2]+rad<.065).all()
w,h=960,720; cx,bot=480,638; s=3910
yy,xx=np.mgrid[:h,:w]; glow=np.exp(-((xx-470)/440)**2-((yy-370)/380)**2)
bg=np.uint8(np.array([15,13,10])+glow[:,:,None]*[42,31,20]);cv2.ellipse(bg,(cx,674),(212,13),0,0,360,(17,17,15),-1,cv2.LINE_AA)
def pt(x,z):return (round(cx+x*s),round(bot-z*s))
def glassrad(z):return np.interp(z,zs,rs)
Z=np.linspace(0,.136,250)
outline=np.array([pt(-glassrad(z),z) for z in Z]+[pt(glassrad(z),z) for z in Z[::-1]],np.int32)
cv2.fillPoly(bg,[outline],(62,50,39),cv2.LINE_AA)
def brass_plate(z):
 y=pt(0,z)[1];hw=158
 for j in range(13):
  color=(38+j,73+2*j,107+3*j);cv2.line(bg,(cx-hw,y+j),(cx+hw,y+j),color,1,cv2.LINE_AA)
 cv2.ellipse(bg,(cx,y),(hw,8),0,0,360,(92,143,180),-1,cv2.LINE_AA);cv2.ellipse(bg,(cx,y),(hw,8),0,0,360,(124,183,220),1,cv2.LINE_AA)
for x in [cx-148,cx+148]:
 for j in range(-4,5):
  c=1-abs(j+1)/6;cv2.line(bg,(x+j,99),(x+j,649),tuple(int(v*(.45+.55*c)) for v in (79,142,193)),1)
brass_plate(-.0025);brass_plate(.139)
for sign in (-1,1):
 for scale,col,wd in [(1.,(149,151,143),2),(.971,(100,109,106),1),(.907,(83,79,65),2)]:
  cv2.polylines(bg,[np.array([pt(sign*glassrad(z)*scale,z) for z in Z])],False,col,wd,cv2.LINE_AA)
# Fixed grain colors; y determines occlusion in the front view.
rng=np.random.default_rng(29);index=rng.integers(0,12,n);sprites=[]
Y,X=np.mgrid[-5:6,-5:6];u=X/(s*rad);v=Y/(s*rad);rr=u*u+v*v;mask=rr<=1;normal=np.sqrt(np.maximum(0,1-rr));lit=np.clip(-.42*u-.60*v+.68*normal,0,1)
for k in range(12):
 color=np.array([88+2*k,168+2*k,214+2*k]);sprite=np.uint8(np.clip((.42+.64*lit[:,:,None])*color+19*(lit[:,:,None]**12),0,255));sprites.append(sprite)
ff=shutil.which('ffmpeg') or str(Path(sys.executable).with_name('ffmpeg'))
p=subprocess.Popen([ff,'-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-r','50','-i','-','-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(d/'hourglass.mp4')],stdin=subprocess.PIPE)
for i,a in enumerate(q):
 im=bg.copy();xs=np.rint(cx+s*a[:,0]).astype(int);ys=np.rint(bot-s*(a[:,2]+.032*a[:,1])).astype(int)
 for j in np.argsort(-a[:,1]):
  x,y=xs[j],ys[j];tile=im[y-5:y+6,x-5:x+6];np.copyto(tile,sprites[index[j]],where=mask[:,:,None])
 if i==len(q)//2:cv2.imwrite(str(d/'flow.jpg'),im)
 for _ in range(1+(18 if i==0 else 45 if i==len(q)-1 else 0)):p.stdin.write(im.tobytes())
p.stdin.close(); assert p.wait()==0
