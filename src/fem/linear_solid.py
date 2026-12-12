"""Small-strain linear elastic T10 solid with the interface of :class:`src.nonlinear.solid.HyperelasticSolid`.

The stiffness comes from the linear FEM of this package (:func:`src.fem.assembly.assemble_global_stiffness`,
the same T10 element and 4-point rule as the finger model), so ``assemble(u)`` returns the energy
``½ uᵀ K u``, the internal force ``K u`` and the constant ``K``. The quasi-static solvers, contact and
reduced models of :mod:`src.nonlinear` therefore run on it unchanged; only the internal force is
linear. Rigid translations give zero force exactly; rigid rotations only to first order (small strain).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..nonlinear.solid import rigid_body_constraint_matrix, rigid_body_mode_matrix
from .assembly import assemble_global_stiffness
from .material import LinearElasticMaterial


class LinearElasticSolid:
    """Linear elastic solid on a T10 mesh: ``nodes`` (N, 3) [m], ``tets`` (M, 10), ``material``."""

    formulation = "linear"

    def __init__(self, nodes: np.ndarray, tets: np.ndarray, material: LinearElasticMaterial) -> None:
        self.nodes = np.ascontiguousarray(nodes, dtype=float)
        self.tets = np.ascontiguousarray(tets, dtype=np.int64)
        self.material = material
        K, data = assemble_global_stiffness(self.nodes, self.tets, material, return_element_data=True)
        self.K = sp.csr_matrix(0.5 * (K + K.T))
        self._m = np.bincount(self.tets.reshape(-1), weights=data.mass_shares[0].reshape(-1), minlength=self.n_nodes)

    @property
    def n_nodes(self) -> int:
        return int(self.nodes.shape[0])

    @property
    def n_dof(self) -> int:
        return 3 * self.n_nodes

    @property
    def n_elements(self) -> int:
        return int(self.tets.shape[0])

    def assemble(self, u: np.ndarray, tangent: bool = True, weights=None):
        if weights is not None:
            raise ValueError("element weights are not supported by the linear solid")
        f = self.K @ np.asarray(u, float)
        return 0.5 * float(u @ f), f, (self.K if tangent else None)

    def energy(self, u: np.ndarray) -> float:
        return self.assemble(u, tangent=False)[0]

    def internal_force(self, u: np.ndarray) -> np.ndarray:
        return self.K @ np.asarray(u, float)

    def nodal_volumes(self) -> np.ndarray:
        """∫ N_a dV per node (N,)."""
        return self._m

    def gravity_force(self, gvec=(0.0, 0.0, -9.81)) -> np.ndarray:
        m = self.material.density * self._m
        return (m[:, None] * np.asarray(gvec, float)[None, :]).reshape(-1)

    def rigid_body_constraints(self, center=None) -> np.ndarray:
        return rigid_body_constraint_matrix(self.nodes, self._m, center)

    def rigid_body_modes(self) -> np.ndarray:
        return rigid_body_mode_matrix(self.nodes, self._m)
