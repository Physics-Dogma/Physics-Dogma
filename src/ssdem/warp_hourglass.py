"""Warp soft-sphere DEM in a closed glass vessel rotating about the world x axis.
Coordinates are in SI relative to the fixed wrist axis. Gravity stays world-fixed.
"""
import warp as wp

R = wp.constant(0.0012)
D = wp.constant(0.0024)
KN_M = wp.constant(2.e7)
KT_M = wp.constant(2.e7 / 3.)

@wp.func
def cell(x: wp.vec3):
    return wp.vec3i(int(wp.floor(x[0]/D)),int(wp.floor(x[1]/D)),int(wp.floor(x[2]/D)))

@wp.func
def key(c: wp.vec3i):
    return (c[0] & 31) + 32 * ((c[1] & 63) + 64*(c[2] & 63))

@wp.kernel
def clear_cells(x: wp.array[wp.vec3], heads: wp.array[int]):
    # Multiple particles may occupy one cell.
    wp.atomic_exch(heads,key(cell(x[wp.tid()])), -1)

@wp.kernel
def insert(x: wp.array[wp.vec3], heads: wp.array[int], nxt: wp.array[int]):
    i=wp.tid()
    nxt[i]=wp.atomic_exch(heads,key(cell(x[i])),i)

@wp.func
def contact(norm:wp.vec3, depth:float, rel:wp.vec3, mu:float, mass_ratio:float,
            sid:int, tick:int, dt:float, stamps:wp.array[int], slip:wp.array[wp.vec3]):
    vn=wp.dot(rel,norm)
    vt=rel-vn*norm
    last=wp.vec3(0.)
    if stamps[sid]==tick:
        last=slip[sid]
    d=last-norm*wp.dot(last,norm)+dt*vt
    fn=wp.max(0.,KN_M*depth-0.60*wp.sqrt(KN_M*mass_ratio)*vn)
    damp=0.4*wp.sqrt(KT_M*mass_ratio)
    ft=-KT_M*d-damp*vt
    mag=wp.length(ft)
    if mag>mu*fn:
        ft*=mu*fn/wp.max(mag,1.e-15)
        d=-(ft+damp*vt)/KT_M
    slip[sid]=d
    stamps[sid]=tick+1
    return fn*norm+ft

@wp.kernel
def advance(tick:wp.array[int]):
    tick[0]+=1

@wp.kernel
def step(x:wp.array[wp.vec3],v:wp.array[wp.vec3],spin:wp.array[wp.vec3],
         xx:wp.array[wp.vec3],vv:wp.array[wp.vec3],ww:wp.array[wp.vec3],
         heads:wp.array[int],nxt:wp.array[int],stamps:wp.array[int],slip:wp.array[wp.vec3],
         clock:wp.array[int], pose:wp.array[wp.vec3], prof:wp.array[wp.vec2], n:int, dt:float):
    i=wp.tid()
    p=x[i]
    u=v[i]
    w=spin[i]
    c=cell(p)
    tick=clock[0]
    ac=wp.vec3(0.,0.,-9.81)
    al=wp.vec3(0.)
    for a in range(-1,2):
        for b in range(-1,2):
            for e in range(-1,2):
                j=heads[key(c+wp.vec3i(a,b,e))]
                while j>=0:
                    if j!=i:
                        sep=p-x[j]
                        l2=wp.dot(sep,sep)
                        if l2<D*D and l2>1.e-18:
                            l=wp.sqrt(l2)
                            normal=sep/l
                            arm=-R*normal
                            rel=u-v[j]+wp.cross(w+spin[j],arm)
                            f=contact(normal,D-l,rel,.45,.5,i*(n+3)+j,tick,dt,stamps,slip)
                            ac+=f
                            al+=wp.cross(arm,f)
                    j=nxt[j]
    co=pose[tick][0]
    si=pose[tick][1]
    omega=pose[tick][2]
    # Cylindrical coordinates in the glass frame.
    y=co*p[1]+si*p[2]
    z=-si*p[1]+co*p[2]
    rho=wp.sqrt(p[0]*p[0]+y*y)
    point=wp.vec2(rho,z)
    best=float(1.e2)
    inward=wp.vec2(0.)
    for k in range(5):
        start=prof[k]
        seg=prof[k+1]-start
        frac=wp.clamp(wp.dot(point-start,seg)/wp.dot(seg,seg),0.,1.)
        delta=point-(start+frac*seg)
        dsq=wp.dot(delta,delta)
        if dsq<best:
            best=dsq
            inward=delta/wp.sqrt(wp.max(1.e-20,dsq))
    for k in range(3):
        depth=R-wp.sqrt(best)
        ln=wp.vec3(inward[0]*p[0]/wp.max(rho,1.e-12),inward[0]*y/wp.max(rho,1.e-12),inward[1])
        if k==1:
            depth=R-(z+.068)
            ln=wp.vec3(0.,0.,1.)
        if k==2:
            depth=R-(.068-z)
            ln=wp.vec3(0.,0.,-1.)
        if depth>0.:
            normal=wp.vec3(ln[0],co*ln[1]-si*ln[2],si*ln[1]+co*ln[2])
            arm=-R*normal
            rel=u+wp.cross(w,arm)-wp.cross(wp.vec3(omega,0.,0.),p+arm)
            f=contact(normal,depth,rel,.22,1.,i*(n+3)+n+k,tick,dt,stamps,slip)
            ac+=f
            al+=wp.cross(arm,f)
    uu=u+dt*ac
    xx[i]=p+dt*uu
    vv[i]=uu
    ww[i]=w+dt*(2.5/(R*R))*al
