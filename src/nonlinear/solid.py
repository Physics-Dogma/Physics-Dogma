"""Total Lagrangian T10 hyperelastic solid: energy, internal force and consistent tangent.

Kinematics
----------
Reference gradients ``g_a = ∂N_a/∂X`` (M, G, 10, 3) and weights ``w = w_g det(∂X/∂ξ)``
(M, G) are computed once on the undeformed mesh with the 4-point rule of
:data:`src.fem.elements.TET10`. With element displacements ``u_a`` (10, 3)

    F_ij = δ_ij + Σ_a u_ai g_aj,       f_ai = Σ_g w P_ij g_aj,
    K_(ai)(bk) = Σ_g w g_aj A_ijkl g_bl.

DOF ordering ``3 * node + component`` as in :mod:`src.fem.elements`.

Formulations
------------
``'displacement'``: W̃(Ī1, J) evaluated pointwise (standard T10).

``'mean_dilatation'``: the volume ratio entering W̃ is replaced by the element mean

    θ_e = v_e / V_e = (1/V_e) Σ_g w J_g,      Π_e = Σ_g w W̃(Ī1_g, θ_e),

i.e. the statically condensed u/p mixed element with element-constant pressure (P2/P0,
Simo–Taylor–Pister mean dilatation). Π_e is a potential of the nodal displacements, so
the tangent

    K_e = Σ_g w Gᵀ[W̃_11 ∂Ī1⊗∂Ī1 + W̃_1 ∂²Ī1 + (S_J/V_e) ∂²J] G
          + h⊗∇θ + ∇θ⊗h + S_JJ ∇θ⊗∇θ,
    ∇θ = (1/V_e) Σ_g w Gᵀ∂J,  h = Σ_g w W̃_1J Gᵀ∂Ī1,  S_J = Σ_g w W̃_J,  S_JJ = Σ_g w W̃_JJ

is symmetric. With the decoupled law W̃_1J = 0 and this is exactly the classical mean
dilatation method; with the coupled law it is its F-bar-type generalisation.

Element subsets and weights
---------------------------
Every routine takes optional ``elements`` (indices) and ``weights`` so that the same
kernel evaluates the full model (all elements, weight 1) and the ECSW hyper-reduced
model (sampled elements, ECSW weights).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from ..fem.elements import element_dof_indices, element_type_for
from .hyperelastic import NeoHookeanMaterial, invariants_and_derivatives, stress_and_tangent


class InvertedElementError(FloatingPointError):
    """Raised when J ≤ 0 at a quadrature point (or θ ≤ 0 for mean dilatation)."""


def reference_gradients(nodes: np.ndarray, tets: np.ndarray):
    """``g (M, G, n, 3)``, ``w (M, G)`` and nodal volume shares ``m (M, n)`` = ∫ N_a dV.

    ``tets`` is a T10 (n = 10, 4-point rule) or H20 (n = 20, 3×3×3 Gauss) connectivity block
    (:func:`src.fem.elements.element_type_for`)."""
    et = element_type_for(tets)
    x = nodes[np.asarray(tets, dtype=np.int64)]
    N, dN = et.evaluate()
    G = dN.shape[0]
    M = x.shape[0]
    g = np.empty((M, G, et.n_nodes, 3))
    w = np.empty((M, G))
    for q in range(G):
        Jac = np.einsum("mni,nj->mij", x, dN[q])
        det = np.linalg.det(Jac)
        if np.any(det <= 0):
            raise ValueError("non-positive reference Jacobian")
        g[:, q] = np.einsum("nj,mji->mni", dN[q], np.linalg.inv(Jac))
        w[:, q] = et.quad_weights[q] * det
    m = np.einsum("qn,mq->mn", N, w)
    return g, w, m


def _gtag(A: np.ndarray, g: np.ndarray) -> np.ndarray:
    """``K_(ai)(bk) = Σ_jl g_aj A_ijkl g_bl`` for batches: A (B,3,3,3,3), g (B,n,3) -> (B, 3n, 3n)."""
    B, n, _ = g.shape
    X = A.reshape(B, 27, 3) @ g.transpose(0, 2, 1)  # (B, ijk, b)
    X = X.reshape(B, 3, 3, 3, n).transpose(0, 2, 1, 3, 4).reshape(B, 3, 9 * n)  # (B, j, (i k b))
    K = (g @ X).reshape(B, n, 3, 3, n)  # (B, a, i, k, b)
    return K.transpose(0, 1, 2, 4, 3).reshape(B, 3 * n, 3 * n)


def _gtp(P: np.ndarray, g: np.ndarray) -> np.ndarray:
    """``f_ai = Σ_j P_ij g_aj``: P (B,3,3), g (B,n,3) -> (B, 3n)."""
    return np.einsum("bij,baj->bai", P, g).reshape(P.shape[0], -1)


@dataclass
class HyperelasticSolid:
    """Nonlinear T10 solid on a fixed reference mesh.

    Parameters
    ----------
    nodes : (N, 3) reference coordinates [m]
    tets : (M, 10) T10 connectivity (positively oriented), or (M, 20) H20 (VTK order): one element
        block of a single type (:mod:`src.nonlinear.mixed_solid` combines blocks and ties)
    material : NeoHookeanMaterial
    formulation : 'displacement' | 'mean_dilatation'
    """

    nodes: np.ndarray
    tets: np.ndarray
    material: NeoHookeanMaterial
    formulation: str = "displacement"
    g: np.ndarray = field(init=False, repr=False)
    w: np.ndarray = field(init=False, repr=False)
    volume_shares: np.ndarray = field(init=False, repr=False)
    dofs: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.formulation not in ("displacement", "mean_dilatation"):
            raise ValueError("formulation must be 'displacement' or 'mean_dilatation'")
        self.nodes = np.ascontiguousarray(self.nodes, dtype=float)
        self.tets = np.ascontiguousarray(self.tets, dtype=np.int64)
        self.g, self.w, self.volume_shares = reference_gradients(self.nodes, self.tets)
        self.V = self.w.sum(axis=1)
        self.dofs = element_dof_indices(self.tets)
        self._pattern = None

    # ------------------------------------------------------------ sizes
    @property
    def nen(self) -> int:
        """Nodes per element (10: T10, 20: H20)."""
        return int(self.tets.shape[1])

    @property
    def n_nodes(self) -> int:
        return int(self.nodes.shape[0])

    @property
    def n_dof(self) -> int:
        return 3 * self.n_nodes

    @property
    def n_elements(self) -> int:
        return int(self.tets.shape[0])

    # ------------------------------------------------------------ element kernel
    def deformation_gradients(self, u: np.ndarray, elements=None) -> np.ndarray:
        """F (M_s, G, 3, 3) for the flat displacement vector ``u`` (3N,)."""
        idx = slice(None) if elements is None else np.asarray(elements)
        ue = np.asarray(u, float)[self.dofs[idx]].reshape(-1, self.nen, 3)
        return np.eye(3) + np.einsum("mai,mgaj->mgij", ue, self.g[idx])

    def element_contributions(self, u: np.ndarray, elements=None, tangent: bool = True, ue=None):
        """Element energies (M_s,), forces (M_s, 30) and tangents (M_s, 30, 30) or None.

        ``ue`` (M_s, 30) may be given instead of the global ``u`` (reduced models evaluate
        the element displacements as Φ_e q directly).
        """
        idx = slice(None) if elements is None else np.asarray(elements)
        g = self.g[idx]
        w = self.w[idx]
        if ue is None:
            ue = np.asarray(u, float)[self.dofs[idx]]
        n = self.nen
        ue = ue.reshape(-1, n, 3)
        F = np.eye(3) + np.einsum("mai,mgaj->mgij", ue, g)
        Ms, G = w.shape
        if self.formulation == "displacement":
            J = np.linalg.det(F)
            if np.any(J <= 0.0):
                raise InvertedElementError("J <= 0 at a quadrature point")
            W, P, A = stress_and_tangent(self.material, F, tangent)
            We = (w * W).sum(axis=1)
            Pw = P * w[..., None, None]
            fe = _gtp(Pw.reshape(-1, 3, 3), g.reshape(-1, n, 3)).reshape(Ms, G, 3 * n).sum(axis=1)
            if not tangent:
                return We, fe, None
            Aw = (A * w[..., None, None, None, None]).reshape(-1, 3, 3, 3, 3)
            Ke = _gtag(Aw, g.reshape(-1, n, 3)).reshape(Ms, G, 3 * n, 3 * n).sum(axis=1)
            return We, fe, Ke
        # ---- mean dilatation
        I1b, J, dI, dJ, d2I, d2J = invariants_and_derivatives(F, second=tangent)
        if np.any(J <= 0.0):
            raise InvertedElementError("J <= 0 at a quadrature point")
        V = self.V if elements is None else self.V[idx]
        theta = (w * J).sum(axis=1) / V  # (Ms,)
        th = np.broadcast_to(theta[:, None], J.shape)
        W, W1, WJ, W11, W1J, WJJ = self.material.energy_derivatives(I1b, th)
        We = (w * W).sum(axis=1)
        gb = g.reshape(-1, n, 3)
        gI = _gtp(dI.reshape(-1, 3, 3), gb).reshape(Ms, G, 3 * n)  # Gᵀ ∂Ī1
        gJ = _gtp(dJ.reshape(-1, 3, 3), gb).reshape(Ms, G, 3 * n)  # Gᵀ ∂J
        grad_theta = np.einsum("mg,mga->ma", w, gJ) / V[:, None]
        SJ = (w * WJ).sum(axis=1)
        fe = np.einsum("mg,mga->ma", w * W1, gI) + SJ[:, None] * grad_theta
        if not tangent:
            return We, fe, None
        e = (..., None, None, None, None)
        A = W1[e] * d2I + (SJ / V)[:, None, None, None, None, None] * d2J
        if np.any(W11 != 0.0):
            A = A + W11[e] * np.einsum("...ij,...kl->...ijkl", dI, dI)
        Aw = (A * w[e]).reshape(-1, 3, 3, 3, 3)
        Ke = _gtag(Aw, gb).reshape(Ms, G, 3 * n, 3 * n).sum(axis=1)
        h = np.einsum("mg,mga->ma", w * W1J, gI)
        SJJ = (w * WJJ).sum(axis=1)
        Ke += np.einsum("ma,mb->mab", h, grad_theta) + np.einsum("ma,mb->mab", grad_theta, h)
        Ke += SJJ[:, None, None] * np.einsum("ma,mb->mab", grad_theta, grad_theta)
        return We, fe, Ke

    # ------------------------------------------------------------ assembly
    def _csr_pattern(self):
        if self._pattern is None:
            d = self.dofs
            n = d.shape[1]
            rows = np.repeat(d[:, :, None], n, axis=2).reshape(-1)
            cols = np.repeat(d[:, None, :], n, axis=1).reshape(-1)
            keys = rows * self.n_dof + cols
            uniq, inv = np.unique(keys, return_inverse=True)
            r = uniq // self.n_dof
            c = uniq % self.n_dof
            indptr = np.zeros(self.n_dof + 1, dtype=np.int64)
            np.add.at(indptr, r + 1, 1)
            indptr = np.cumsum(indptr)
            self._pattern = (indptr, c.astype(np.int64), inv.reshape(-1), len(uniq))
        return self._pattern

    def assemble(self, u: np.ndarray, tangent: bool = True, weights=None):
        """Global energy, internal force (3N,) and sparse tangent (CSR) or None.

        ``weights`` (M,) scales each element (ECSW evaluation on the full mesh).
        """
        We, fe, Ke = self.element_contributions(u, tangent=tangent)
        if weights is not None:
            We = We * weights
            fe = fe * weights[:, None]
            if Ke is not None:
                Ke = Ke * weights[:, None, None]
        f = np.bincount(self.dofs.reshape(-1), weights=fe.reshape(-1), minlength=self.n_dof)
        if not tangent:
            return float(We.sum()), f, None
        indptr, indices, inv, nnz = self._csr_pattern()
        data = np.bincount(inv, weights=Ke.reshape(-1), minlength=nnz)
        K = sp.csr_matrix((data, indices, indptr), shape=(self.n_dof, self.n_dof))
        return float(We.sum()), f, K

    def energy(self, u: np.ndarray) -> float:
        return float(self.element_contributions(u, tangent=False)[0].sum())

    def internal_force(self, u: np.ndarray) -> np.ndarray:
        return self.assemble(u, tangent=False)[1]

    # ------------------------------------------------------------ loads / constraints
    def nodal_volumes(self) -> np.ndarray:
        """∫ N_a dV per node (N,) (negative at T10 corners; Σ = volume)."""
        return np.bincount(self.tets.reshape(-1), weights=self.volume_shares.reshape(-1), minlength=self.n_nodes)

    def gravity_force(self, gvec=(0.0, 0.0, -9.81)) -> np.ndarray:
        """Consistent body force ρ g ∫ N_a dV (3N,)."""
        m = self.material.density * self.nodal_volumes()
        return (m[:, None] * np.asarray(gvec, float)[None, :]).reshape(-1)

    def rigid_body_constraints(self, center=None) -> np.ndarray:
        """(6, 3N) constraint matrix C with ``C u = 0``  ⇔  ∫ u dV = 0 and ∫ (X - X_c) × u dV = 0.

        These fix the mean translation and the (linearised) mean rotation, i.e. they define
        a floating frame in which only deformation remains; the reaction to them is zero when
        the applied forces are in equilibrium.
        """
        return rigid_body_constraint_matrix(self.nodes, self.nodal_volumes(), center)

    def rigid_body_modes(self) -> np.ndarray:
        """(3N, 6) translations and infinitesimal rotations about the centroid."""
        return rigid_body_mode_matrix(self.nodes, self.nodal_volumes())


def rigid_body_constraint_matrix(nodes: np.ndarray, m: np.ndarray, center=None) -> np.ndarray:
    """(6, 3N) floating-frame constraints for nodes ``(N, 3)`` with nodal volume shares ``m`` (N,)."""
    Xc = (m[:, None] * nodes).sum(0) / m.sum() if center is None else np.asarray(center, float)
    r = nodes - Xc
    n = len(nodes)
    C = np.zeros((6, n, 3))
    for i in range(3):
        C[i, :, i] = m
    # (r × u)_i = ε_ijk r_j u_k
    C[3, :, 1], C[3, :, 2] = -m * r[:, 2], m * r[:, 1]
    C[4, :, 0], C[4, :, 2] = m * r[:, 2], -m * r[:, 0]
    C[5, :, 0], C[5, :, 1] = -m * r[:, 1], m * r[:, 0]
    C = C.reshape(6, -1)
    return C / np.linalg.norm(C, axis=1, keepdims=True)


def rigid_body_mode_matrix(nodes: np.ndarray, m: np.ndarray) -> np.ndarray:
    """(3N, 6) translations and infinitesimal rotations about the volume centroid."""
    Xc = (m[:, None] * nodes).sum(0) / m.sum()
    r = nodes - Xc
    n = len(nodes)
    R = np.zeros((n, 3, 6))
    for i in range(3):
        R[:, i, i] = 1.0
    for i in range(3):
        e = np.zeros(3)
        e[i] = 1.0
        R[:, :, 3 + i] = np.cross(e[None, :], r)
    return R.reshape(-1, 6)
