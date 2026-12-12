"""Static (Guyan) condensation of the finger onto its exterior nodes.

The free DOFs split into kept DOFs ``m`` (exterior nodes, where contacts act and the camera
looks) and condensed DOFs ``s`` (ribs, base plate, wall interior)::

    [K_mm  K_ms] [u_m]   [f_m]
    [K_sm  K_ss] [u_s] = [f_s]

    u_s = K_ss⁻¹ (f_s − K_sm u_m)
    K̂ = K_mm − K_ms K_ss⁻¹ K_sm,     f̂ = f_m − K_ms K_ss⁻¹ f_s,     K̂ u_m = f̂

This is exact for a static linear solve, not an approximation: contact loads act on kept
DOFs only, and a body load on the condensed DOFs (self-weight) enters through ``f̂``.
Clamped (Dirichlet) DOFs are assumed to be prescribed to zero.

Only one sparse LU of ``K_ss`` is formed at build time. Products ``K̂ X`` (e.g. the reduced
stiffness ``Φᵀ K̂ Φ`` of a POD basis on the kept DOFs) cost one ``K_ss`` solve per column of
``X``. The dense ``K̂`` (n_m solves, minutes for ~5k kept DOFs) is formed only on request by
:meth:`dense`; until then :meth:`solve_kept` uses the full FEM factorisation, which gives the
same ``u_m``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .boundary import node_dofs
from .solver import LinearFEM


@dataclass
class ExteriorCondensation:
    fem: LinearFEM
    kept_nodes: np.ndarray  # mesh node ids that survive
    m: np.ndarray  # kept global DOFs (free only)
    s: np.ndarray  # condensed global DOFs
    _ops: dict = field(default_factory=dict, repr=False)

    @classmethod
    def build(cls, fem: LinearFEM, kept_nodes) -> "ExteriorCondensation":
        if fem.T is not None:
            raise NotImplementedError("condensation with hanging-node ties is not supported")
        if np.any(fem.partition.prescribed != 0.0):
            raise NotImplementedError("non-zero prescribed displacements are not supported")
        kept_nodes = np.unique(np.asarray(kept_nodes, dtype=np.int64))
        free = fem.partition.free_dofs
        is_kept = np.zeros(fem.n_dof, dtype=bool)
        is_kept[node_dofs(kept_nodes)] = True
        m, s = free[is_kept[free]], free[~is_kept[free]]
        K = fem.K.tocsr()
        ops = {"K_mm": K[m][:, m].tocsr(), "K_ms": K[m][:, s].tocsr(), "K_sm": K[s][:, m].tocsc(),
               "lu_ss": spla.splu(K[s][:, s].tocsc())}
        return cls(fem, kept_nodes, m, s, ops)

    # ------------------------------------------------------------ sizes
    @property
    def n_kept(self) -> int:
        return int(len(self.m))

    @property
    def n_condensed(self) -> int:
        return int(len(self.s))

    # ------------------------------------------------------------ operators
    def apply(self, X: np.ndarray) -> np.ndarray:
        """``K̂ X`` for a (n_m,) vector or (n_m, k) matrix, without forming ``K̂``."""
        o = self._ops
        X = np.asarray(X, dtype=float)
        return o["K_mm"] @ X - o["K_ms"] @ o["lu_ss"].solve(np.asarray(o["K_sm"] @ X))

    def reduced_stiffness(self, Phi_m: np.ndarray) -> np.ndarray:
        """``Φᵀ K̂ Φ`` for a basis on the kept DOFs (n_m, r), symmetrised."""
        Kr = Phi_m.T @ self.apply(Phi_m)
        return 0.5 * (Kr + Kr.T)

    def dense(self, block: int = 512) -> np.ndarray:
        """Dense ``K̂`` (n_m × n_m), formed once and cached together with its Cholesky factor."""
        if "K_hat" not in self._ops:
            n = self.n_kept
            K_hat = np.empty((n, n))
            for j0 in range(0, n, block):
                E = np.zeros((n, min(block, n - j0)))
                E[np.arange(j0, j0 + E.shape[1]), np.arange(E.shape[1])] = 1.0
                K_hat[:, j0:j0 + E.shape[1]] = self.apply(E)
            K_hat = 0.5 * (K_hat + K_hat.T)
            self._ops["K_hat"], self._ops["chol"] = K_hat, sla.cho_factor(K_hat)
        return self._ops["K_hat"]

    # ------------------------------------------------------------ maps
    def condense_load(self, f: np.ndarray) -> np.ndarray:
        """``f̂ = f_m − K_ms K_ss⁻¹ f_s`` for a flat (3N,) load."""
        f = np.asarray(f, dtype=float).reshape(-1)
        fs = f[self.s]
        if not np.any(fs):
            return f[self.m].copy()
        return f[self.m] - self._ops["K_ms"] @ self._ops["lu_ss"].solve(fs)

    def recover(self, u_m: np.ndarray, f: np.ndarray | None = None) -> np.ndarray:
        """Full flat (3N,) displacement from kept values (condensed DOFs rebuilt exactly)."""
        u = np.zeros(self.fem.n_dof)
        u[self.m] = u_m
        rhs = -(self._ops["K_sm"] @ u_m)
        if f is not None:
            rhs = rhs + np.asarray(f, dtype=float).reshape(-1)[self.s]
        u[self.s] = self._ops["lu_ss"].solve(rhs)
        return u

    # ------------------------------------------------------------ solve
    def solve_kept(self, f: np.ndarray) -> np.ndarray:
        """Kept-DOF displacement ``u_m = K̂⁻¹ f̂`` (dense Cholesky if :meth:`dense` ran)."""
        if "chol" in self._ops:
            return sla.cho_solve(self._ops["chol"], self.condense_load(f))
        return self.fem.solve(f).u.reshape(-1)[self.m]

    def solve(self, f: np.ndarray) -> np.ndarray:
        """Full (N, 3) displacement through the condensed system."""
        return self.recover(self.solve_kept(f), f).reshape(-1, 3)


# --------------------------------------------------------------------------- #
# rigorous lower bound of the smallest eigenvalue (for residual-based error bounds)
# --------------------------------------------------------------------------- #
def _spd_by_inertia(A) -> tuple[bool, dict]:
    """Is the symmetric sparse matrix ``A`` positive definite? Decided by Sylvester's law of inertia.

    ``A`` is factorised by SuperLU with symmetric (diagonal) pivoting only (``diag_pivot_thresh = 0``,
    symmetric ordering ``MMD_AT_PLUS_A``, ``SymmetricMode``). If the row and column permutations agree, the
    factorisation is ``P A Pᵀ = L U`` with unit lower ``L``; for symmetric ``A`` this is ``L D Lᵀ`` with
    ``D = diag(U)``, and the inertia of ``A`` is that of ``D`` (Sylvester): ``A`` is positive definite iff
    every pivot is positive. If SuperLU had to pivot off the diagonal the test is inconclusive (``False``).
    """
    lu = spla.splu(sp.csc_matrix(A), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                   options={"SymmetricMode": True})
    symmetric_pivots = bool(np.array_equal(lu.perm_r, lu.perm_c))
    d = lu.U.diagonal()
    n_nonpos = int(np.sum(d <= 0.0))
    return symmetric_pivots and n_nonpos == 0, {"symmetric_pivots": symmetric_pivots, "n_nonpositive_pivots": n_nonpos,
                                               "min_pivot": float(d.min())}


def coercivity_lower_bound(K_ff, solve, idx=None, weight=None, safety: float = 0.95, tol: float = 1e-10,
                           max_halvings: int = 20) -> tuple[float, dict]:
    """Certified ``σ`` with ``K̂ - σ P ≻ 0``, i.e. ``λ_min(K̂, P) > σ``, for residual-based error bounds.

    ``K_ff`` is the SPD stiffness on the free DOFs, ``solve(x)`` applies ``K_ff⁻¹`` (its factorisation),
    ``idx`` the free-DOF positions on which the residual lives (``None``: all) and ``K̂`` the Schur
    complement of ``K_ff`` onto them (the exterior condensation when ``idx`` are the kept DOFs; ``K̂⁻¹`` is
    the ``idx`` block of ``K_ff⁻¹``). ``P = diag(weight)`` (``None``: identity). With such a ``σ``,

        ‖r‖²_{K̂⁻¹} = rᵀ K̂⁻¹ r ≤ rᵀ P⁻¹ r / σ      for every r on the ``idx`` DOFs.

    1. Estimate: ``θ = 1 / μ_max`` with ``μ_max`` the largest eigenvalue of ``P^{1/2} K̂⁻¹ P^{1/2}``
       (Lanczos, ``scipy.sparse.linalg.eigsh``; a Ritz value, so only an estimate).
    2. Certificate: ``σ = safety · θ``; ``K_ff - σ E P Eᵀ`` (``E`` the injection of the ``idx`` DOFs) is
       checked to be positive definite by its inertia (:func:`_spd_by_inertia`). Because ``K_ss ≻ 0`` (the
       other DOFs), the inertia of the full matrix is that of ``K_ss`` plus that of its Schur complement
       ``K̂ - σ P`` (Haynsworth 1968, inertia additivity), so ``K̂ - σ P ≻ 0``. If the check fails,
       ``σ`` is halved until it passes. The certificate holds up to the backward error of the
       factorisation (of order of the machine precision times ``‖K‖``), far below the 5 % margin
       ``(1 - safety) θ`` for the matrices here (stated in the returned info).
    """
    n_free = K_ff.shape[0]
    idx = np.arange(n_free) if idx is None else np.asarray(idx, dtype=np.int64)
    n = idx.size
    P = np.ones(n) if weight is None else np.asarray(weight, float).reshape(n)
    if np.any(P <= 0.0):
        raise ValueError("weight must be positive")
    sq = np.sqrt(P)

    def mv(x):
        z = np.zeros(n_free)
        z[idx] = sq * np.asarray(x, float).reshape(-1)
        return sq * solve(z)[idx]

    op = spla.LinearOperator((n, n), matvec=mv, dtype=float)
    mu = float(spla.eigsh(op, k=1, which="LA", tol=tol, return_eigenvectors=False)[0])
    theta = 1.0 / mu
    sigma = float(safety) * theta
    info = {"theta_estimate": theta, "safety": float(safety), "halvings": 0}
    K = sp.csc_matrix(K_ff)
    for h in range(max_halvings + 1):
        S = sp.csc_matrix((sigma * P, (idx, idx)), shape=K.shape)
        ok, ii = _spd_by_inertia(K - S)
        info.update(ii)
        if ok:
            info["halvings"] = h
            info["certified"] = True
            return sigma, info
        sigma *= 0.5
    raise RuntimeError(f"could not certify a coercivity lower bound ({info})")
