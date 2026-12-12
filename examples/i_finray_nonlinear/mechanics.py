"""Quasi-static Fin Ray grasp on the H20 mesh used in the cylinder video (SI units)."""
from pathlib import Path
import sys
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from numba import njit
import yaml

SIM = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SIM))
from src.fem.finger_model import FingerFEMModel
from src.fem.elements import HEX20, element_dof_indices
from src.nonlinear.hyperelastic import NeoHookeanMaterial

GAPS = np.linspace(.036, .008, 29)
RADIUS = .020
PENALTY = 2e5  # N/m per contacting face node


@njit(cache=True)
def element_response(ue, grad, weight, mu, lam, tangent):
    ne,nq,nn,_ = grad.shape
    energy = 0.
    forces = np.zeros((ne,nn,3))
    blocks = np.zeros((ne if tangent else 0,nn*3,nn*3))
    for el in range(ne):
        for q in range(nq):
            g = grad[el,q]
            F = np.eye(3) + ue[el].T @ g
            J = np.linalg.det(F)
            if J <= 0:
                return np.inf,forces,blocks
            H = np.linalg.inv(F).T
            logJ = np.log(J)
            a = lam*logJ-mu
            w = weight[el,q]
            energy += w*(.5*mu*((F*F).sum()-3)-mu*logJ+.5*lam*logJ**2)
            forces[el] += w*(g @ (mu*F+a*H).T)
            if tangent:
                v = g @ H.T
                for i in range(nn):
                    for j in range(nn):
                        diagonal = w*mu*(g[i,0]*g[j,0]+g[i,1]*g[j,1]+g[i,2]*g[j,2])
                        for k in range(3):
                            blocks[el,3*i+k,3*j+k] += diagonal
                            for l in range(3):
                                blocks[el,3*i+k,3*j+l] += w*(lam*v[i,k]*v[j,l]-a*v[j,k]*v[i,l])
    return energy,forces,blocks


class Finger:
    def __init__(self):
        cfg = yaml.safe_load((SIM/'configs/fem_finray.yaml').read_text())
        cfg['mesh'].update(element_size=.003,n_wall=1,nz=2)
        self.model = m = FingerFEMModel.from_config(cfg)
        material = NeoHookeanMaterial.from_config(cfg)
        self.mu,self.lam = material.mu,material.lam
        self.X = m.mesh.nodes
        self.free = m.partition.free_dofs
        self.conn, = m.mesh.element_blocks
        self.dofs = element_dof_indices(self.conn)
        self.ndof = self.X.size
        self.K = m.fem.K_ff
        self.front = np.flatnonzero(np.isclose(self.X[:,1],m.geometry.width) & (self.X[:,0]>.01))
        self.xy = self.X[self.front,:2]
        self.contact_dofs = np.searchsorted(self.free,3*self.front[:,None]+np.arange(2))
        _,dN = HEX20.evaluate()
        jac = np.einsum('eni,qnj->eqij',self.X[self.conn],dN)
        self.grad = np.ascontiguousarray(np.einsum('qnj,eqji->eqni',dN,np.linalg.inv(jac)))
        self.weight = np.linalg.det(jac)*HEX20.quad_weights
        ids = (self.dofs[:,:,None]*self.ndof+self.dofs[:,None,:]).ravel()
        keys,self.scatter = np.unique(ids,return_inverse=True)
        self.indices = (keys%self.ndof).astype(np.int32)
        self.indptr = np.r_[0,np.cumsum(np.bincount(keys//self.ndof,minlength=self.ndof))].astype(np.int32)

    def internal(self,u,tangent=True):
        full = np.zeros(self.ndof)
        full[self.free] = u
        energy,force,blocks = element_response(full[self.dofs].reshape(-1,20,3),self.grad,
                                              self.weight,self.mu,self.lam,tangent)
        r = np.bincount(self.dofs.ravel(),force.ravel(),minlength=self.ndof)[self.free]
        K = None
        if tangent and np.isfinite(energy):
            data = np.bincount(self.scatter,blocks.ravel(),minlength=len(self.indices))
            K = sp.csr_matrix((data,self.indices,self.indptr),shape=(self.ndof,self.ndof))[self.free][:,self.free]
        return energy,r,K

    def contact(self,local,center,gap):
        delta = self.xy + local - [center,.030+gap]
        radius = np.linalg.norm(delta,axis=1)
        active = np.flatnonzero(radius<RADIUS)
        depth = RADIUS-radius[active]
        normals = delta[active]/radius[active,None]
        grad = -PENALTY*depth[:,None]*normals
        nn = normals[:,:,None]*normals[:,None,:]
        K = PENALTY*(nn-depth[:,None,None]/radius[active,None,None]*(np.eye(2)-nn))
        return .5*PENALTY*(depth@depth),active,grad,K,depth.max(initial=0.)

    def full(self,u,center,gap,tangent,linear=False):
        if linear:
            r = self.K@u
            energy,K = .5*u@r,self.K
        else:
            energy,r,K = self.internal(u,tangent)
        ec,idx,rc,kc,penetration = self.contact(u[self.contact_dofs],center,gap)
        ids = self.contact_dofs[idx]
        r[ids] += rc
        if tangent and len(ids) and K is not None:
            rows = np.broadcast_to(ids[:,:,None],kc.shape)
            cols = np.broadcast_to(ids[:,None,:],kc.shape)
            K = K+sp.coo_matrix((kc.ravel(),(rows.ravel(),cols.ravel())),shape=K.shape).tocsr()
        return energy+ec,r,K,rc[:,1].sum(),penetration


def equilibrium(fun,x):
    for iteration in range(70):
        energy,r,K,force,depth = fun(x,True)
        if np.linalg.norm(r,np.inf)<2e-7:
            return x,force,depth,iteration
        step = spsolve(K,-r) if sp.issparse(K) else np.linalg.solve(K,-r)
        descent = r@step
        if descent>=0:
            raise ArithmeticError('Tangent is indefinite along Newton step')
        for n in range(24):
            scale = 0.5**n
            updated = x+scale*step
            if fun(updated,False)[0] <= energy+1e-4*scale*descent+1e-12*max(1.,abs(energy)):
                x = updated
                break
        else:
            raise ArithmeticError('Line search failed')
    raise ArithmeticError('Newton iterations exhausted')
