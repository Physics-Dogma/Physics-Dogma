"""Projective Dynamics material projections and regularized Coulomb contacts for the fold."""
from pathlib import Path
import importlib.util
import sys
from unittest.mock import patch

import numpy as np

from src.cloth import mj_native

HERE = Path(__file__).resolve().parent
BUILD = HERE.parents[3] / "build/cloth_pd_contact/lib"
MODULE_NAME = "_rsim_cloth_pd"

def native_module():
    if MODULE_NAME in sys.modules:
        return sys.modules[MODULE_NAME]
    libs = list(BUILD.glob(f"{MODULE_NAME}*.so"))
    if len(libs) != 1:
        raise ImportError(f"Build the isolated PD module with {HERE/'build.py'}")
    spec = importlib.util.spec_from_file_location(MODULE_NAME, libs[0])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[MODULE_NAME] = module
    return module

def triangle_basis(uv, triangles):
    coordinates = uv[triangles]
    edges = np.stack([coordinates[:, 1] - coordinates[:, 0],
                      coordinates[:, 2] - coordinates[:, 0]], axis=2)
    gradients = np.linalg.inv(edges)
    gradients = np.concatenate([-gradients.sum(axis=1, keepdims=True), gradients], axis=1)
    areas = .5 * np.abs(np.linalg.det(edges))
    return np.ascontiguousarray(np.column_stack((areas, gradients[:, :, 0], gradients[:, :, 1])))

class ProjectiveCloth(mj_native.ClothMJ):
    def checkpoint_state(self):
        keys, impulses, lipschitz = self.e.checkpoint_pd_history()
        return {
            "keys": np.asarray(keys, dtype=np.int32).reshape(-1, 5),
            "world_impulses": np.asarray(impulses, dtype=np.float64).reshape(-1, 3),
            "lipschitz": np.asarray(lipschitz, dtype=np.float64),
        }

    def restore_checkpoint_state(self, history):
        keys = np.asarray(history["keys"])
        if keys.dtype != np.int32:
            raise ValueError("PD checkpoint keys must be int32")
        self.e.restore_pd_history(np.ascontiguousarray(keys),
                                  np.ascontiguousarray(history["world_impulses"], dtype=np.float64),
                                  float(np.asarray(history["lipschitz"]).item()))

    def membrane_energy(self):
        points = self.x[self.mdl.tris]
        u = np.einsum("ti,tij->tj", self._basis[:, 1:4], points)
        v = np.einsum("ti,tij->tj", self._basis[:, 4:7], points)
        warp, weft, shear = self._stiffness
        density = .5 * warp * (np.linalg.norm(u, axis=1) - 1.)**2
        density += .5 * weft * (np.linalg.norm(v, axis=1) - 1.)**2
        density += .25 * shear * (np.linalg.norm(u + v, axis=1) - np.linalg.norm(u - v, axis=1))**2
        return float(self._basis[:, 0] @ density)

def install(sc):
    """Attach the PD integrator to the scene's current state and collision geoms."""
    old = sc.cloth
    fabric = sc.params.fabric
    if fabric.nu12 != 0:
        raise ValueError("The directional projection mapping requires zero Poisson coupling")
    library = native_module()
    inertia, _ = sc.robot.dyn.terms(sc.robot.z, np.zeros_like(sc.robot.z))
    drag = (sc.params.air.rho, sc.params.air.Cd) if sc.params.drag else None
    # Native wrapper constructs its Specs and scene collision structures in this module's type domain.
    with patch.object(mj_native, "_cm", library):
        new = ProjectiveCloth(old.mdl, old.geoms, old.opt, old.flex_spec, True, drag,
                                None, np.diag(inertia))
    new.threads = old.threads
    new.x, new.v, new.t = old.x, old.v, old.t
    new.qacc_warm = old.qacc_warm
    new._basis = triangle_basis(old.mdl.uv, old.mdl.tris)
    new._stiffness = (fabric.E1, fabric.E2, fabric.G12)
    new.e.configure_pd(new._basis, sc.s.h, *new._stiffness)
    sc.cloth = new
    return new
