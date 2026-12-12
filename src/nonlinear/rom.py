"""POD-Galerkin reduced model of the nonlinear object with ECSW hyper-reduction and reduced contact.

Reduced kinematics
------------------
The object displacement in its floating frame is ``u ≈ Φ q`` with an orthonormal POD basis
``Φ`` (3N × r) of deformation snapshots. The snapshots come from full solves with the
floating-frame constraints ``C u = 0`` (zero mean translation and mean linearised rotation,
:meth:`HyperelasticSolid.rigid_body_constraints`), so every column of Φ satisfies ``C Φ = 0``:
rigid-body motion is not in the basis and is left to a separate rigid-body state (the grasp
loop). The constraint reactions ``Cᵀλ`` drop out of the Galerkin projection because
``Φᵀ Cᵀ = 0``. The basis is not mean-centred (``u = 0`` must be representable).

Contact location and the canonical frame
----------------------------------------
Plate contact produces deformation localised around the contact patches, so a single POD basis over
all grasp directions generalises poorly to unseen contact locations (the patch has to be transported,
which a linear subspace cannot do). The shapes' symmetries are therefore used
(:func:`src.nonlinear.scenarios.canonical_rotation`): every grasp is mapped by a symmetry ``Q`` of the
object (any rotation for the sphere, rotations about the axis and the half turn for the cylinder,
the three mirror planes for the box) into a canonical set (sphere: squeeze along z; cylinder:
direction in the x-z half plane; box: positive octant), the reduced model is trained and solved there
with the plates mapped by ``Q`` (:func:`src.nonlinear.scenarios.transform_planes`), and the
result is mapped back (``u(X) = Qᵀ u'(Q X)``; contact forces are invariant).

Galerkin system (Newton on q)
-----------------------------
    r(q) = Φᵀ f_int(Φ q) - Φ_cᵀ f_c(Φ_c q, t) = 0,    K_r = Φᵀ K_int Φ - Φ_cᵀ K_c Φ_c

``Φ_c`` are the rows of Φ at the nodes of the candidate contact faces, so the contact
operator only touches those nodes.

ECSW (Farhat, Chapman & Avery 2014)
-----------------------------------
The reduced internal force is a sum over elements, ``Φᵀ f_int = Σ_e Φ_eᵀ f_e(Φ_e q)``. ECSW
replaces it by ``Σ_{e∈E} ξ_e Φ_eᵀ f_e(Φ_e q)`` with a sparse set ``E`` and weights ``ξ ≥ 0``
from the non-negative least-squares problem

    min_ξ≥0 ‖G ξ - b‖,   G[(s, :), e] = Φ_eᵀ f_e(Φ_e q_s) / ‖b_s‖,   b = G 1,

over training states ``q_s = Φᵀ u_s``, stopped (Lawson–Hanson active set, greedy) when
``‖G ξ - b‖ ≤ τ ‖b‖``. With ``ξ ≥ 0`` the reduced tangent stays a weighted sum of element
tangents (symmetric, positive at rest), which is the energy-conserving property.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .contact import PenaltyContact, RigidPlane
from .solid import HyperelasticSolid, InvertedElementError
from .static import NewtonOptions


# --------------------------------------------------------------------------- #
# NNLS with tolerance (Lawson–Hanson, greedy stop)
# --------------------------------------------------------------------------- #
def _chol_update(L: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Lower Cholesky factor of ``L Lᵀ + x xᵀ`` (rank-1 update, O(k²))."""
    L = L.copy()
    x = x.copy()
    k = len(x)
    for i in range(k):
        r = np.hypot(L[i, i], x[i])
        c, s = r / L[i, i], x[i] / L[i, i]
        L[i, i] = r
        if i + 1 < k:
            L[i + 1:, i] = (L[i + 1:, i] + s * x[i + 1:]) / c
            x[i + 1:] = c * x[i + 1:] - s * L[i + 1:, i]
    return L


def _chol_delete(L: np.ndarray, t: int) -> np.ndarray:
    """Cholesky factor of the Gram matrix with row / column ``t`` removed."""
    k = L.shape[0]
    out = np.zeros((k - 1, k - 1))
    out[:t, :t] = L[:t, :t]
    out[t:, :t] = L[t + 1:, :t]
    if t < k - 1:
        out[t:, t:] = _chol_update(L[t + 1:, t + 1:], L[t + 1:, t])
    return out


def nnls_tolerance(G: np.ndarray, b: np.ndarray, tol: float, max_active: int | None = None, verbose: bool = False,
                   init=None):
    """Sparse non-negative solution of ``G ξ ≈ b`` with ``‖Gξ - b‖ ≤ tol ‖b‖`` (Lawson–Hanson).

    The least-squares problems on the active set are solved through the normal equations with a
    Cholesky factor that is extended by one row per added column (O(m k) per step instead of a
    fresh O(m k²) solve); a column leaving the set removes its row and column from the Cholesky
    factor by a rank-1 downdate (O(k²)). Returns ``(ξ, info)``.

    Warm start (``init``: indices of an earlier solution's support, e.g. the ECSW element set of the
    previous basis): the passive set starts as ``init`` instead of empty. Its least-squares solution
    is computed; indices with non-positive coefficients are removed and the solve is repeated until
    all coefficients are positive, which gives a feasible point of the Lawson–Hanson iteration (the
    least-squares solution on its passive set, positive there, zero elsewhere); the main loop then
    continues unchanged from it (same stopping test). This is the initialisation of the active set
    method by the previous support used by Agouzal & Taddei (2024, arXiv:2401.07108, progressive
    empirical quadrature). ``info["iterations"]`` counts the least-squares solves on the passive set,
    ``info["outer_iterations"]`` the columns added by the main loop.
    """
    from scipy.linalg import cho_solve, solve_triangular

    m, n = G.shape
    max_active = n if max_active is None else int(max_active)
    x = np.zeros(n)
    idx: list[int] = []
    L = np.zeros((0, 0))
    c = np.zeros(0)
    banned = np.zeros(n, dtype=bool)
    r = b.copy()
    nb = np.linalg.norm(b)
    it = 0
    outer = 0
    col_norm2 = np.einsum("ij,ij->j", G, G)

    def solve(L_, c_):
        return cho_solve((L_, True), c_) if len(c_) else np.zeros(0)

    def append(j: int) -> bool:
        """Add column ``j`` to the passive set (Cholesky row append); False if numerically dependent."""
        nonlocal L, c
        gj = G[:, j]
        v = (G.T @ gj)[idx] if idx else np.zeros(0)
        l = solve_triangular(L, v, lower=True) if idx else np.zeros(0)
        d2 = col_norm2[j] - l @ l
        if d2 <= 1e-12 * col_norm2[j]:  # numerically dependent on the active columns
            banned[j] = True
            return False
        k = len(idx)
        L2 = np.zeros((k + 1, k + 1))
        L2[:k, :k] = L
        L2[k, :k] = l
        L2[k, k] = np.sqrt(d2)
        L, c = L2, np.append(c, gj @ b)
        idx.append(j)
        return True

    n_init = 0
    if init is not None and len(init):
        for j in np.unique(np.asarray(init, dtype=np.int64)):
            if 0 <= j < n and col_norm2[j] > 0:
                append(int(j))
        n_init = len(idx)
        while idx:
            it += 1
            z = solve(L, c)
            if np.all(z > 0):
                x[idx] = z
                break
            for t in np.flatnonzero(z <= 0)[::-1]:
                L = _chol_delete(L, int(t))
            keep = z > 0
            idx = [ii for ii, kk in zip(idx, keep) if kk]
            c = c[keep]
        r = b - G @ x

    while np.linalg.norm(r) > tol * nb and len(idx) < max_active:
        wgrad = G.T @ r
        if idx:
            wgrad[idx] = -np.inf
        wgrad[banned] = -np.inf
        j = int(np.argmax(wgrad))
        if not np.isfinite(wgrad[j]) or wgrad[j] <= 0:
            break
        k = len(idx)
        if not append(j):
            continue
        outer += 1
        while True:
            it += 1
            z = solve(L, c)
            xa = x[idx]
            if np.all(z > 0):
                x[idx] = z
                break
            neg = z <= 0
            alpha = np.min(xa[neg] / (xa[neg] - z[neg]))
            xa = xa + alpha * (z - xa)
            keep = xa > 1e-14 * max(1.0, xa.max(initial=0.0))
            for t in np.flatnonzero(~keep):
                x[idx[t]] = 0.0
            if not keep[-1] and len(idx) and xa[-1] <= 0 and k == len(idx) - 1:
                banned[idx[-1]] = True
            x[np.asarray(idx)[keep]] = xa[keep]
            for t in np.flatnonzero(~keep)[::-1]:
                L = _chol_delete(L, int(t))
            idx = [ii for ii, kk in zip(idx, keep) if kk]
            c = c[keep]
        r = b - G @ x
        if verbose and it % 50 == 0:
            print(f"    nnls it {it}: |E| = {len(idx)}, rel res {np.linalg.norm(r) / nb:.3e}")
    return x, {"rel_residual": float(np.linalg.norm(r) / nb), "iterations": it, "outer_iterations": outer,
               "n_elements": int((x > 0).sum()), "warm_start_size": int(len(init)) if init is not None else 0,
               "warm_start_kept": int((x[np.asarray(init, dtype=np.int64)] > 0).sum()) if init is not None and len(init) else 0,
               "warm_start_independent": n_init}


def ecsw_training_matrix(solid: HyperelasticSolid, Phi: np.ndarray, Q: np.ndarray):
    """``G`` ((S r) × M) and ``b`` of the ECSW problem for training coordinates ``Q`` (r × S)."""
    r, S = Q.shape
    M = solid.n_elements
    G = np.empty((S * r, M))
    Phi_e = Phi[solid.dofs]  # (M, 30, r)
    for s in range(S):
        u = Phi @ Q[:, s]
        _, fe, _ = solid.element_contributions(u, tangent=False)
        c = np.einsum("mar,ma->rm", Phi_e, fe)  # (r, M)
        bs = c.sum(axis=1)
        G[s * r:(s + 1) * r] = c / max(np.linalg.norm(bs), 1e-300)
    return G, G.sum(axis=1)


def ecsw_reduce(solid: HyperelasticSolid, Phi: np.ndarray, Q: np.ndarray, tol: float, max_rows: int = 8000, seed: int = 0):
    """ECSW element set and weights for basis ``Phi`` from training coordinates ``Q`` (r × S).

    Snapshots are subsampled so that ``S r ≤ max_rows``. Returns ``(elements, weights, info)``.
    """
    r, S = Q.shape
    if S * r > max_rows:
        keep = np.sort(np.random.default_rng(seed).choice(S, max(1, max_rows // r), replace=False))
        Q = Q[:, keep]
    t0 = time.perf_counter()
    G, b = ecsw_training_matrix(solid, Phi, Q)
    t1 = time.perf_counter()
    xi, info = nnls_tolerance(G, b, tol)
    E = np.flatnonzero(xi > 0)
    info.update({"tol": tol, "n_training": int(Q.shape[1]), "time_matrix_s": t1 - t0, "time_nnls_s": time.perf_counter() - t1})
    return E, xi[E], info


# --------------------------------------------------------------------------- #
# reduced model
# --------------------------------------------------------------------------- #
@dataclass
class ReducedObjectModel:
    """Galerkin ROM ``u = Φ q`` of a :class:`HyperelasticSolid` (optionally ECSW hyper-reduced).

    ``elements``/``weights`` = None evaluates the unreduced POD-Galerkin model (all elements,
    via the sparse tangent ``Φᵀ K Φ``).
    """

    solid: HyperelasticSolid
    Phi: np.ndarray
    elements: np.ndarray | None = None
    weights: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.Phi = np.ascontiguousarray(self.Phi, dtype=float)
        if self.elements is not None:
            self.elements = np.asarray(self.elements, dtype=np.int64)
            self.weights = np.asarray(self.weights, dtype=float)
            self.Phi_e = np.ascontiguousarray(self.Phi[self.solid.dofs[self.elements]])  # (|E|, 30, r)
            self._Phi_flat = self.Phi_e.reshape(-1, self.Phi.shape[1])  # (30 |E|, r)
            self._w_rep = np.repeat(self.weights, self.Phi_e.shape[1])

    @property
    def r(self) -> int:
        return int(self.Phi.shape[1])

    @property
    def hyper_reduced(self) -> bool:
        return self.elements is not None

    def truncate(self, r: int) -> "ReducedObjectModel":
        return ReducedObjectModel(self.solid, self.Phi[:, :r], self.elements, self.weights)

    def reconstruct(self, q: np.ndarray) -> np.ndarray:
        return self.Phi @ q

    def internal(self, q: np.ndarray, tangent: bool = True):
        """Reduced energy, force (r,) and tangent (r, r)."""
        if not self.hyper_reduced:
            u = self.Phi @ q
            E, f, K = self.solid.assemble(u, tangent=tangent)
            fr = self.Phi.T @ f
            if not tangent:
                return E, fr, None
            Kr = self.Phi.T @ (K @ self.Phi)
            return E, fr, 0.5 * (Kr + Kr.T)
        r = self.Phi.shape[1]
        ue = (self._Phi_flat @ q).reshape(len(self.elements), -1)
        We, fe, Ke = self.solid.element_contributions(None, elements=self.elements, tangent=tangent, ue=ue)
        w = self.weights
        fr = self._Phi_flat.T @ (self._w_rep * fe.reshape(-1))
        if not tangent:
            return float(w @ We), fr, None
        KP = np.matmul(Ke, self.Phi_e).reshape(-1, r)  # (30 |E|, r)
        Kr = (self._Phi_flat * self._w_rep[:, None]).T @ KP  # one GEMM over all sampled elements
        return float(w @ We), fr, 0.5 * (Kr + Kr.T)


def candidate_faces(nodes: np.ndarray, tris: np.ndarray, planes: list[RigidPlane], t_max: float = 1.0,
                    margin: float = 0.0) -> np.ndarray:
    """Indices of the faces that can touch any plane up to load factor ``t_max``: some node's reference
    gap to the plane position at ``t_max`` is below ``margin``."""
    keep = np.zeros(len(tris), dtype=bool)
    Xf = nodes[tris]  # (F, 6, 3)
    for p in planes:
        g = (Xf - p.position(t_max)) @ p.normal
        keep |= g.min(axis=1) < margin
    return np.flatnonzero(keep)


class ReducedContact:
    """Penalty contact evaluated on ``u = Φ q`` restricted to the candidate faces' nodes."""

    def __init__(self, contact: PenaltyContact, Phi: np.ndarray):
        self.contact = contact
        self.Phi_c = np.ascontiguousarray(Phi[contact.local_dofs])  # (3 n_loc, r)

    def evaluate(self, q: np.ndarray, t: float, tangent: bool = True):
        """Reduced contact force and tangent; the gaps are evaluated on all candidate faces, the
        projections only on the DOFs of the faces in contact."""
        ul = self.Phi_c @ q
        fl, Kl, e = self.contact.evaluate_local(ul, t, tangent)
        act = np.flatnonzero(fl)
        if tangent and Kl.nnz:
            act = np.union1d(act, np.unique(Kl.indices))
        Pa = self.Phi_c[act]
        fr = Pa.T @ fl[act]
        if not tangent:
            return fr, None, e
        if act.size == 0:
            return fr, np.zeros((self.Phi_c.shape[1],) * 2), e
        Ka = Kl[act][:, act]
        return fr, Pa.T @ (Ka @ Pa), e

    def commit(self, q: np.ndarray, t: float) -> None:
        self.contact.commit(self.Phi_c @ q, t)


@dataclass
class ReducedStaticProblem:
    """Quasi-static Newton on the reduced coordinates (dense r × r solves), same globalisation as
    :class:`src.nonlinear.static.StaticProblem`."""

    model: ReducedObjectModel
    contacts: list[ReducedContact] = field(default_factory=list)
    options: NewtonOptions = field(default_factory=NewtonOptions)

    def __post_init__(self) -> None:
        self.stats = {"newton_iterations": 0, "time_internal": 0.0, "time_contact": 0.0, "time_solve": 0.0,
                      "cuts": 0, "residual_evaluations": 0}

    def residual(self, q: np.ndarray, t: float, tangent: bool = True):
        t0 = time.perf_counter()
        _, R, K = self.model.internal(q, tangent)
        t1 = time.perf_counter()
        R = R.copy()
        scale = np.linalg.norm(R)
        for c in self.contacts:
            fc, Kc, _ = c.evaluate(q, t, tangent)
            R -= fc
            scale = max(scale, np.linalg.norm(fc))
            if tangent:
                K = K - Kc
        self.stats["time_internal"] += t1 - t0
        self.stats["time_contact"] += time.perf_counter() - t1
        self.stats["residual_evaluations"] += 1
        return R, K, scale

    def newton(self, q0: np.ndarray, t: float):
        opts = self.options
        q = np.array(q0, float)
        try:
            R, K, scale = self.residual(q, t)
        except InvertedElementError:
            return q, False, 0, np.inf
        res = np.linalg.norm(R)
        for it in range(1, opts.max_iter + 1):
            if res <= max(opts.atol, opts.rtol * scale):
                return q, True, it - 1, res
            t1 = time.perf_counter()
            dq = np.linalg.solve(K, -R)
            self.stats["time_solve"] += time.perf_counter() - t1
            alpha, ok = 1.0, False
            for _ in range(opts.max_backtracks + 1):
                qt = q + alpha * dq
                try:
                    Rt, Kt, st = self.residual(qt, t)
                    rt = np.linalg.norm(Rt)
                except InvertedElementError:
                    rt = np.inf
                if np.isfinite(rt) and (rt <= (1 - 1e-4 * alpha) * res or rt <= max(opts.atol, opts.rtol * st)):
                    ok = True
                    break
                alpha *= 0.5
            self.stats["newton_iterations"] += 1
            if not ok:
                return q, False, it, res
            q, R, K, scale, res = qt, Rt, Kt, st, rt
        return q, res <= max(opts.atol, opts.rtol * scale), opts.max_iter, res

    def solve_path(self, t_targets, q0=None, callback=None):
        q = np.zeros(self.model.r) if q0 is None else np.array(q0, float)
        t_cur = 0.0
        out = []
        for tt in t_targets:
            dt = tt - t_cur
            cuts = 0
            while t_cur < tt - 1e-14:
                t_try = min(tt, t_cur + dt)
                qn, ok, nit, res = self.newton(q, t_try)
                if ok:
                    q, t_cur = qn, t_try
                    for c in self.contacts:
                        c.commit(q, t_cur)
                else:
                    cuts += 1
                    self.stats["cuts"] += 1
                    if cuts > self.options.max_cuts:
                        return q, out, False
                    dt *= 0.5
            if callback is not None:
                out.append(callback(tt, q, self))
        return q, out, True


# --------------------------------------------------------------------------- #
# offline products
# --------------------------------------------------------------------------- #
def save_offline(path_basis: Path, path_ecsw: Path, Phi: np.ndarray, singular_values: np.ndarray, elements, weights, meta: dict) -> None:
    """Basis (large, ``.npz``) and ECSW set (small, ``.json`` with the mesh parameters) for the grasp loop."""
    path_basis = Path(path_basis)
    path_basis.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path_basis, Phi=Phi.astype(np.float32), singular_values=singular_values, meta=np.array(json.dumps(meta)))
    path_ecsw = Path(path_ecsw)
    path_ecsw.parent.mkdir(parents=True, exist_ok=True)
    path_ecsw.write_text(json.dumps({**meta, "ecsw_elements": np.asarray(elements).tolist(),
                                     "ecsw_weights": np.asarray(weights).tolist(),
                                     "singular_values": np.asarray(singular_values[: max(1, Phi.shape[1] * 2)]).tolist()}, indent=1))


def load_offline(path_basis: Path, path_ecsw: Path | None = None):
    """Inverse of :func:`save_offline`: ``(Phi, singular_values, meta, elements, weights)``."""
    with np.load(Path(path_basis), allow_pickle=False) as z:
        Phi = z["Phi"].astype(float)
        sv = z["singular_values"]
        meta = json.loads(str(z["meta"]))
    E = w = None
    if path_ecsw is not None:
        d = json.loads(Path(path_ecsw).read_text())
        E = np.asarray(d["ecsw_elements"], dtype=np.int64)
        w = np.asarray(d["ecsw_weights"], dtype=float)
    return Phi, sv, meta, E, w
