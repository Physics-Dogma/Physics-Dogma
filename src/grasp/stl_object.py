"""Grasped objects meshed from an STL: thin wrappers of the FEM objects for the shape 'stl'.

:class:`STLFEMObject` (quasi-static, :class:`~src.grasp.fem_object.FEMObject`) and :class:`STLDynamicFEMObject`
(implicit dynamics, :class:`~src.grasp.fem_dynamic.DynamicFEMObject`) take the mesh parameters of
:func:`src.nonlinear.stl_mesher.make_stl_object_mesh` (``path``, ``h``, ``units``, ``scale``, ``rotation``,
``curved``, ``hex_dominant``, ...). The STL is meshed in the grasp frame: its mesh frame is taken as the
grasp frame (x along the fingers, y the jaw axis, z up), so orient the STL with ``rotation`` (the shape
'stl' is registered with the identity in :data:`~src.grasp.fem_object.MESH_TO_GRASP`). No symmetry and no
canonical rotation is used: the full model.

Hex-dominant meshes (H20 + T10 with hanging-node ties) get the mixed solid with the ties eliminated
(:mod:`src.nonlinear.mixed_solid`); the displacement state then lives in the reduced coordinates ``ũ``
(``u = T ũ``; equal to ``u`` on every node but the interior hanging nodes), see :meth:`physical_displacement`.
The reduced bases of the dynamic object are written under ``basis_dir`` (default: results/stl_mesh/rom),
not with the bases of the primitive shapes.

Registering 'stl' in :data:`~src.grasp.fem_object.MESHES` / ``MESH_TO_GRASP`` happens when this module is
imported; it adds a key and changes nothing for the primitives.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from ..nonlinear.mixed_solid import linear_solid_for_mesh, solid_for_mesh
from ..utils.config import PROJECT_ROOT
from .fem_dynamic import DynamicFEMObject
from .fem_object import MESH_TO_GRASP, MESHES, FEMObject

MESHES.setdefault("stl", {})  # mesh parameters must be given (``mesh={"path": ..., "h": ...}``)
MESH_TO_GRASP.setdefault("stl", np.eye(3))
BASIS_DIR = PROJECT_ROOT / "results" / "stl_mesh" / "rom"


class _STLMixin:
    def _build_solid(self, X: np.ndarray):
        om = self.om
        if om.mesh.n_hexes == 0 and om.mesh.n_ties == 0:
            return super()._build_solid(X)
        from copy import copy

        om2 = copy(om)
        fe = copy(om.mesh)
        fe.nodes = X
        om2.mesh = fe
        if self.model == "linear":
            return linear_solid_for_mesh(om2, self.material)
        return solid_for_mesh(om2, self.material, self.formulation)

    @property
    def mass(self) -> float:
        if self.placed:
            return float(self.material.density * self.solid.nodal_volumes().sum())
        return float(self.material.density * self.om.mesh.total_volume())

    def physical_displacement(self, z: np.ndarray | None = None) -> np.ndarray:
        """Physical nodal displacement (N, 3) of the state (ties expanded)."""
        u = self.displacement(z)
        T = getattr(self.solid, "T", None)
        return (u if T is None else T @ u).reshape(-1, 3)

    def max_principal_strain(self) -> float:
        """Largest |principal Green-Lagrange strain| over the quadrature points (rigid motion has none)."""
        u = self.physical_displacement().reshape(-1)
        parts = getattr(getattr(self.solid, "solid", self.solid), "parts", None)
        from ..nonlinear.solid import HyperelasticSolid

        if parts is None:
            s = self.solid
            parts = [s] if isinstance(s, HyperelasticSolid) else [HyperelasticSolid(self.X, self.om.tets, _nh(self.material))]
            if self.om.mesh.n_hexes:
                parts.append(HyperelasticSolid(self.X, self.om.mesh.hexes, _nh(self.material)))
        e = 0.0
        for p in parts:
            F = p.deformation_gradients(u)
            E = 0.5 * (np.einsum("...ki,...kj->...ij", F, F) - np.eye(3))
            e = max(e, float(np.abs(np.linalg.eigvalsh(E)).max()))
        return e


def _nh(mat):
    from ..nonlinear.hyperelastic import NeoHookeanMaterial

    return NeoHookeanMaterial(mat.youngs_modulus, mat.poisson_ratio, getattr(mat, "density", 0.0))


class STLFEMObject(_STLMixin, FEMObject):
    """Quasi-static FEM object of an STL (``mesh``: parameters of the STL mesher)."""

    def __init__(self, model: str, material, *, mesh: dict, **kw) -> None:
        super().__init__(model, "stl", material, mesh=mesh, **kw)


class STLDynamicFEMObject(_STLMixin, DynamicFEMObject):
    """Implicit-dynamics FEM object of an STL; T10 meshes only for the reduced models (the CMS-POD basis
    and the lumped mass use the T10 connectivity)."""

    def __init__(self, material, *, mesh: dict, basis_dir: Path | None = None, **kw) -> None:
        self.basis_dir = Path(basis_dir) if basis_dir is not None else BASIS_DIR
        super().__init__("stl", material, mesh=mesh, **kw)
        if self.om.mesh.n_hexes:
            raise NotImplementedError("the dynamic object needs a T10 mesh (lumped mass, CMS basis)")

    def _basis_path(self, R_obj: np.ndarray | None = None) -> Path:
        p = super()._basis_path(R_obj)
        return self.basis_dir / "linear_dynamic" / p.name

    def _sub_basis_path(self, R_obj: np.ndarray | None = None) -> Path:
        p = super()._sub_basis_path(R_obj)
        return self.basis_dir / "substructured" / p.name


def stl_file_hash(path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:12]
