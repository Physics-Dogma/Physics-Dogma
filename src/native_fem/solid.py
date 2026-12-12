"""Native T10 neo-Hookean element kernel and global assembly of a :class:`~src.nonlinear.solid.HyperelasticSolid`.

``element_contributions`` and ``assemble`` take the arguments and return the results of the methods
of the same name of the solid (same CSR pattern), computed in C++ (the assembly in parallel with
OpenMP, summed in the order of ``np.bincount`` of the reference).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..nonlinear.solid import HyperelasticSolid, InvertedElementError
from . import native


def kernel(solid: HyperelasticSolid, elements=None):
    """Native element kernel of ``solid`` (all elements, or the subset ``elements`` renumbered 0..)."""
    idx = slice(None) if elements is None else np.asarray(elements, np.int64)
    m = solid.material
    return native.Hyperelastic(np.ascontiguousarray(solid.g[idx]), np.ascontiguousarray(solid.w[idx]),
                               np.ascontiguousarray(solid.V[idx]), float(m.mu), float(m.lam), float(m.kappa),
                               m.form == "coupled", solid.formulation == "mean_dilatation")


class NativeSolid:
    """Element contributions and assembly of ``solid`` in C++ (interface of the solid's methods)."""

    def __init__(self, solid: HyperelasticSolid) -> None:
        self.solid = solid
        self.kernel = kernel(solid)
        self.assembler = native.Assembler(self.kernel, solid.n_nodes, np.ascontiguousarray(solid.tets, np.int64))
        self.indptr, self.indices = self.assembler.pattern()

    def element_contributions(self, u, elements=None, tangent: bool = True, ue=None):
        if ue is None:
            idx = slice(None) if elements is None else np.asarray(elements)
            ue = np.asarray(u, float)[self.solid.dofs[idx]]
        ue = np.ascontiguousarray(np.asarray(ue, float).reshape(-1, 30))
        el = None if elements is None else np.ascontiguousarray(elements, np.int64)
        try:
            return self.kernel.element_contributions(ue, el, bool(tangent))
        except native.InvertedElementError as e:
            raise InvertedElementError(str(e)) from None

    def assemble(self, u, tangent: bool = True):
        try:
            E, f, data = self.assembler.assemble(np.ascontiguousarray(u, float), bool(tangent))
        except native.InvertedElementError as e:
            raise InvertedElementError(str(e)) from None
        if not tangent:
            return E, f, None
        n = self.solid.n_dof
        return E, f, sp.csr_matrix((data, self.indices, self.indptr), shape=(n, n))
