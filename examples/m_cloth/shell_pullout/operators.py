"""Reference-coordinate shell quadratures and Warp assembly (SI, FP64).
A rotation-invariant StVK membrane, plus the quadratic material Laplacian
bending energy used in the reference cloth. Triangles are only used for contact.
"""
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
import warp as wp
from src.cloth.params import Fabric

def operators(mesh,method):
    uv=mesh.uv
    nx,ny=mesh.nx,mesh.ny
    dx,dy=uv[ny,0]-uv[0,0],uv[1,1]-uv[0,1]
    # Tensor-product trapezoidal material integration. Same total area in both methods.
    def axis(n):
        w=np.ones(n);w[[0,-1]]=0.5
        return w
    area=(axis(nx)[:,None]*axis(ny)*dx*dy).ravel()
    data=[];br=[];bc=[];bv=[];bw=[]
    tree=cKDTree(uv)
    for i,p in enumerate(uv):
        ix,iy=divmod(i,ny)
        inside=0<ix<nx-1 and 0<iy<ny-1
        if method=='fd':
            xs=[s for s in [-1,1] if 0<=ix+s<nx]
            ys=[s for s in [-1,1] if 0<=iy+s<ny]
            for sx in xs:
                for sy in ys:
                    du=sx/dx; dv=sy/dy
                    data.append(([i,i+sx*ny,i+sy],[-du,du,0],[-dv,0,dv],area[i]/(len(xs)*len(ys))))
            if inside:
                ids=[i,i-ny,i+ny,i-1,i+1]
                lap=np.array([-2/dx**2-2/dy**2,1/dx**2,1/dx**2,1/dy**2,1/dy**2])
        elif method=='sph':
            # Total-Lagrangian SPH. Correct the first moment of the reference
            # Wendland C2 kernel gradient, including truncated boundary supports.
            radius=2.1*max(dx,dy)
            ids=np.array(sorted(tree.query_ball_point(p,radius)))
            rel=uv[ids]-p
            q=np.linalg.norm(rel,axis=1)/radius
            w=(1-q)**3*area[ids]  # grad W is proportional to (1-q)^3 * rel
            g=(rel*w[:,None])@np.linalg.inv(rel.T@(rel*w[:,None]))
            g[ids==i]-=g.sum(axis=0)
            data.append((ids,g[:,0],g[:,1],area[i]))
            if inside:
                # Kernel-weighted, quadratic-reproducing material Laplacian.
                xy=rel/radius; x,y=xy.T
                basis=np.stack([1+x*0,x,y,x*x,x*y,y*y],axis=1)
                weight=area[ids]*(1-q)**4*(1+4*q)
                lap=(weight[:,None]*basis)@np.linalg.solve(basis.T@(weight[:,None]*basis),[0,0,0,2,0,2])/radius**2
        else: raise ValueError(method)
        if inside:
            br.extend([len(bw)]*len(ids));bc.extend(ids);bv.extend(lap);bw.append(area[i])
    L=sparse.csr_matrix((bv,(br,bc)),shape=(len(bw),mesh.n))
    qb=(L.T@sparse.diags(np.asarray(bw)*Fabric().B)@L).tocsr()
    return data,qb

@wp.kernel
def assemble(pos:wp.array[wp.vec3d], ptr:wp.array[int], ids:wp.array[int],
             ab:wp.array[wp.vec2d], quadr:wp.array[wp.float64], ks:wp.vec4d, block:wp.array[int],
             offsets:wp.array[int], forces:wp.array[wp.vec3d], stiff:wp.array[wp.mat33d]):
    q=wp.tid()
    u=wp.vec3d();v=wp.vec3d()
    start=ptr[q]; stop=ptr[q+1]
    for j in range(start,stop):
        u+=ab[j][0]*pos[ids[j]]
        v+=ab[j][1]*pos[ids[j]]
    one=wp.float64(1.0);half=wp.float64(.5);zero=wp.float64(0.0)
    e=(wp.dot(u,u)-one)*half;f=(wp.dot(v,v)-one)*half
    tu=ks[0]*e+ks[2]*f;tv=ks[1]*f+ks[2]*e;ts=ks[3]*wp.dot(u,v)
    # Positive eigenspace of the in-plane stress in the solver metric only.
    mid=half*(tu+tv); d=half*(tu-tv); r=wp.sqrt(d*d+ts*ts)
    l1=wp.max(mid+r,zero); l2=wp.max(mid-r,zero)
    sc=half*(l1-l2)/wp.max(r,wp.float64(1.e-30))
    gu=half*(l1+l2)+sc*d; gv=half*(l1+l2)-sc*d; gs=sc*ts
    eye=wp.identity(n=3,dtype=wp.float64)
    for j in range(start,stop):
        a=ab[j][0];b=ab[j][1]
        s1=a*u;s2=b*v;s3=b*u+a*v
        wp.atomic_add(forces,ids[j],-quadr[q]*(tu*s1+tv*s2+ts*s3))
        for k in range(start,stop):
            c=ab[k][0];h=ab[k][1]
            H=wp.outer(ks[0]*s1+ks[2]*s2,c*u)+wp.outer(ks[1]*s2+ks[2]*s1,h*v)+wp.outer(ks[3]*s3,h*u+c*v)
            H=H+(gu*a*c+gv*b*h+gs*(a*h+b*c))*eye
            wp.atomic_add(stiff,block[offsets[q]+(j-start)*(stop-start)+k-start],quadr[q]*H)

class Shell:
    def __init__(self,mesh,method,device):
        data,self.qb=operators(mesh,method)
        self.device=device
        ids=np.concatenate([entry[0] for entry in data]).astype('i')
        ns=np.array([len(e[0]) for e in data],dtype='i')
        rows=np.concatenate([np.repeat(e[0],len(e[0])) for e in data])
        cols=np.concatenate([np.tile(e[0],len(e[0])) for e in data])
        keys,bid=np.unique(rows.astype('int64')*mesh.n+cols,return_inverse=True)
        self.c=(keys%mesh.n).astype('i')
        self.p=np.r_[0,np.cumsum(np.bincount(keys//mesh.n,minlength=mesh.n))].astype('i')
        arr=lambda x,t:wp.array(x,dtype=t,device=device)
        self.inputs=[arr(np.r_[0,np.cumsum(ns)],int),arr(ids,int),arr(np.c_[np.concatenate([e[1] for e in data]),np.concatenate([e[2] for e in data])],wp.vec2d),
                     arr([e[3] for e in data],wp.float64),wp.vec4d(*Fabric().C()),arr(bid,int),arr(np.r_[0,np.cumsum(ns*ns)],int)]
        self.pos=wp.zeros(mesh.n,dtype=wp.vec3d,device=device);self.f=wp.zeros_like(self.pos)
        self.k=wp.zeros(len(keys),dtype=wp.mat33d,device=device)
        self.n=mesh.n;self.nq=len(data);self.mass=mesh.masses(Fabric().rho_A)
        self.M=sparse.diags(np.repeat(self.mass,3)).tocsr();self.B=sparse.kron(self.qb,sparse.eye(3),format='csr')
    def smooth(self,x,v,h):
        self.pos.assign(np.ascontiguousarray(x));self.f.zero_();self.k.zero_()
        wp.launch(assemble,self.nq,inputs=[self.pos,*self.inputs,self.f,self.k],device=self.device)
        K=sparse.bsr_matrix((self.k.numpy(),self.c,self.p),shape=(3*self.n,3*self.n)).tocsr()+self.B
        F=self.f.numpy()-self.qb@x
        return self.M+h*h*K, F.ravel()-h*(K@v.ravel())
