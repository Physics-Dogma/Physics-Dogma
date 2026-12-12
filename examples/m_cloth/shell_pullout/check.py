"""Material patch checks in SI, independently of the gripper or slip threshold."""
from pathlib import Path
import json,sys
sys.path[:0]=[str(Path(__file__).resolve().parents[3])]
import numpy as np
from operators import operators
from src.cloth.mesh import grid_sheet
from src.cloth.params import Fabric
from scipy.spatial.transform import Rotation

def test():
    out={}
    for case,nx,ny,l,w in [('coupon',5,9,.02,.04),('sheet',61,61,.25,.25)]:
        mesh=grid_sheet(l,w,nx,ny)
        for method in ['fd','sph']:
            qs,B=operators(mesh,method)
            # Individually check each derivative, at edges as well as in the interior.
            err=0
            alt=(-1.)**np.indices((nx,ny)).sum(0).ravel()
            pert=np.c_[np.zeros(mesh.n),alt,np.zeros(mesh.n)]
            alt_energy=0.0
            patch_energy=0.0
            affine=mesh.X@np.array([[1.01,.015,0],[0,1.02,0],[0,0,1.]])
            def energy(g):
                u,v=g
                return .5*(Fabric().E1*((u@u-1)/2)**2+Fabric().E2*((v@v-1)/2)**2+Fabric().G12*(u@v)**2)
            exact=energy(np.array([[1.01,.015,0],[0,1.02,0]]))*l*w
            for ids,g1,g2,a in qs:
                G=np.c_[g1,g2]
                patch_energy+=a*energy(G.T@affine[ids])
                gr=G.T@pert[ids]
                alt_energy+=a*.5*(Fabric().E2*gr[1,1]**2+Fabric().G12*gr[0,1]**2)
                deriv=G.T@mesh.uv[ids]; err=max(err,np.max(np.abs(deriv-np.eye(2))),max(abs(G.sum(axis=0))))
            assert err<1e-9 and abs(patch_energy/exact-1)<1e-10
            rigid=mesh.X@Rotation.from_rotvec([.2,-.5,.8]).as_matrix().T+.012
            # Test an actual cylindrical bend. Normalise by the inner quadrature
            # area, since free-boundary samples carry no curvature quadrature.
            u,v=mesh.uv.T;radius=.12
            cyl=np.c_[radius*np.sin(u/radius),v,radius*(1-np.cos(u/radius))]
            interior=(nx-2)*(ny-2)*l/(nx-1)*w/(ny-1)
            ratio=float(np.sum(cyl*(B@cyl))*radius**2/(Fabric().B*interior))
            assert abs(ratio-1)<.01,ratio
            assert np.max(np.abs(B@rigid))<1e-9
            out[f'{case}_{method}']=dict(affine_energy_ratio=patch_energy/exact,checkerboard_linear_energy_per_squared_amplitude=alt_energy,affine_grad_max_error=err,cylinder_energy_ratio=ratio,max_rigid_bending_force_N=float(np.max(abs(B@rigid))))
    print(json.dumps(out,indent=2))
    return out
if __name__=='__main__':test()
