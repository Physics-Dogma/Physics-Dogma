"""Online adaptive POD-Galerkin + ECSW reduced model that verifies itself against the full model.

Loop per load step (quasi-static: a "step" is a load increment ``t_prev -> t``)
------------------------------------------------------------------------------
1. ROM step: Newton on the reduced coordinates (:class:`src.nonlinear.rom.ReducedStaticProblem`).
2. Error indicator at the reconstructed state ``u = Φ q`` (:meth:`StaticFullOrder.indicator`):

       η = ‖P⊥ R_f(Φ q, t)‖ / s,     s = max(‖f_c(Φ q, t)‖, t ‖f_ext‖)  (reaction / load scale),

   ``R_f`` the full-order residual on the free DOFs (internal minus contact minus external force,
   all elements and all contact faces) and ``P⊥`` the orthogonal projector that removes the
   range of the floating-frame constraint rows ``C_fᵀ`` (the multipliers ``λ`` are eliminated by least
   squares, which is what the full Newton converges to). Because ``C Φ = 0`` (rigid motion is not in
   the basis) and the Galerkin ROM solves ``Φᵀ f_int^ECSW(q) = Φᵀ f_c(Φ q)``, the residual splits into

       Φᵀ R = Φᵀ f_int(Φq) - f_int^ECSW(q)      (hyper-reduction error, ``eta_hr``)
       R - Φ Φᵀ R                              (what the basis cannot represent, ``eta_basis``)

   with ``η² = eta_hr² + eta_basis²`` (Euclidean-orthonormal Φ). Stability / convergence checks:
   the reduced Newton converged without exhausting its step cuts, no inverted element was met at the
   accepted state, and the reduced tangent ``K_r = Φᵀ (K_int - K_c) Φ`` is positive definite (the
   floating frame removes the rigid modes, so an SPD ``K_r`` is the condition for a stable equilibrium
   of the reduced model; checked by a Cholesky factorisation of the r × r matrix).
3. Threshold: the step is accepted if all checks pass and ``η ≤ η_tol``; ``η_tol`` is calibrated
   against the true error on separate load cases (``scripts/mechanics/validate_adaptive_rom.py``).
4. Otherwise the full model re-solves the step (full Newton from ``Φ q`` as initial guess, multipliers
   from least squares; if that fails, load-step cutting from the last accepted state), the converged
   full state ``u_F`` is added to the basis by a rank-one thin-SVD update (Brand 2002, 2006,
   :class:`IncrementalPOD`), the ECSW element set is checked on the augmented training set and
   re-solved by NNLS if it no longer meets its tolerance (Farhat et al. 2014, :func:`ecsw_update`),
   and the ROM continues from ``q = Φ_newᵀ u_F`` (exact when the cap of the basis size is not reached,
   because ``u_F`` is then in the span of the new basis).

Additions (2026-11-12, results/validation/adaptive_rom/quasi_static_nonlinear.md)
-------------------------------------------------------------------------------
* Goal-oriented decision: with ``estimator`` (:class:`src.nonlinear.dwr.GoalOrientedEstimator`) the
  step is accepted when the dual-weighted-residual estimates of the grip-force and centre-of-pressure
  errors are within their accepted errors (2 % of the grip force, 2 % of the contact patch radius);
  the residual indicator is still computed (it provides the residual) and recorded.
* Friction history: at a fallback the full step starts from the anchors / stick-slip states the
  reduced contact had committed at the previous step (:func:`history_to_full`: candidate faces
  copied, other faces without history at the committed state), and the reduced contact continues from
  the history the full model committed (:func:`history_to_sub`; faces in contact outside the
  candidate set are added to it). The reduced model commits a step only once it is accepted.
* ECSW update: warm-started Lawson-Hanson NNLS from the current element set, cached element forces
  of the training snapshots (exact reuse when the projection is unchanged), optional window of
  online training snapshots; basis bound by Brand truncation (``r_max``) or by POD compression of
  the recent accepted states (:meth:`IncrementalPOD.compress`, Etter & Carlberg 2020).

What this follows: the residual-triggered full correction and basis enrichment of Kerfriden,
Gosselet, Adhikari & Bordas (2011, CMAME 200, 850-866: ROM Newton, check of the full residual norm
relative to the external force, full-model correction, orthonormalised vector added to the basis)
and the full-residual refinement criterion of Carlberg (2015, IJNME 102, 1192-1210) and Etter &
Carlberg (2020, CMAME 364, 112931). Unlike Kerfriden et al. (2011), who add a few projected-CG
iterations of the linearised full system, the correction here is the converged full Newton solve,
so the state after a fallback is the full-order solution and the added vector is a true snapshot.

Inner product
-------------
The nonlinear ROM of :mod:`src.nonlinear.rom` is Euclidean-orthonormal (``Φ`` from ``numpy.linalg.svd``
of the snapshot matrix, ``q = Φᵀ u``). :class:`IncrementalPOD` takes an optional SPD weight ``W``
(e.g. a mass matrix for the linear CMS-POD models) and then keeps ``Φᵀ W Φ = I`` and ``q = Φᵀ W u``.

Generic wrapper
---------------
:class:`AdaptiveROM` only talks to a full-order stepper and a reduced-order stepper through the small
interfaces :class:`FullOrderStepper` / :class:`ReducedOrderStepper` (solve a step, evaluate the
indicator, replace the basis). The adapters here are for the quasi-static nonlinear solid
(:class:`StaticFullOrder`, :class:`ECSWReducedStatic`); a linear CMS-POD or floating-frame dynamic ROM
needs its own pair of adapters (state = displacement, velocity, acceleration; residual = the full
dynamic residual of the time integrator), the driver stays the same.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import scipy.linalg as sla

from .contact import PenaltyContact
from .rom import ReducedContact, ReducedObjectModel, ReducedStaticProblem, ecsw_training_matrix, nnls_tolerance
from .solid import HyperelasticSolid, InvertedElementError
from .static import NewtonOptions, StaticProblem


# --------------------------------------------------------------------------- #
# basis: thin SVD of the snapshot matrix, rank-one updates (Brand 2002, 2006)
# --------------------------------------------------------------------------- #
class IncrementalPOD:
    """Thin SVD ``U ≈ Φ diag(σ) Vᵀ`` of the snapshot matrix in the ``W`` inner product.

    ``Φ`` (n × r) is ``W``-orthonormal. :meth:`add` appends one snapshot column by the rank-one
    update of Brand (2002, ECCV, LNCS 2350, 707-720; 2006, Linear Algebra Appl 415, 20-30):

        m = Φᵀ W u,   p = u - Φ m  (projected twice: classical Gram-Schmidt with one
                                    reorthogonalisation, "twice is enough"),   ρ = ‖p‖_W,
        K = [[diag σ, m], [0, ρ]] = U_K diag(σ') V_Kᵀ,    Φ' = [Φ, p/ρ] U_K.

    The right singular vectors are not needed and not kept. Truncation rule: directions with
    ``σ'_i ≤ rank_tol σ'_1`` are dropped (numerical rank; with ``ρ ≤ rank_tol ‖u‖_W`` the snapshot is
    in the span and the dimension is unchanged), and at most ``r_max`` directions are kept (the ones
    with the largest σ'). With the cap active the newest snapshot may not be represented exactly;
    :meth:`add` reports its relative projection error after the update. ``Φ`` is re-orthonormalised
    (Cholesky QR in the ``W`` product) when ``‖Φᵀ W Φ - I‖_max`` exceeds ``orth_tol``.
    """

    def __init__(self, Phi: np.ndarray, sigma: np.ndarray, W=None, r_max: int | None = None,
                 rank_tol: float = 1e-10, orth_tol: float = 1e-10):
        self.Phi = np.array(Phi, float)
        self.sigma = np.array(sigma, float)
        self.W = W
        self.r_max = r_max
        self.rank_tol = float(rank_tol)
        self.orth_tol = float(orth_tol)
        self.n_added = 0
        self.history: list[dict] = []

    # ------------------------------------------------------------ helpers
    def _w(self, x: np.ndarray) -> np.ndarray:
        return x if self.W is None else self.W @ x

    def norm(self, x: np.ndarray) -> float:
        return float(np.sqrt(max(float(x @ self._w(x)), 0.0)))

    def project(self, u: np.ndarray) -> np.ndarray:
        """Reduced coordinates ``q = Φᵀ W u`` (the ``W``-orthogonal projection)."""
        return self.Phi.T @ self._w(u)

    def orthonormality_error(self) -> float:
        G = self.Phi.T @ (self._w(self.Phi) if self.W is not None else self.Phi)
        return float(np.abs(G - np.eye(G.shape[0])).max()) if G.size else 0.0

    @property
    def r(self) -> int:
        return int(self.Phi.shape[1])

    @classmethod
    def from_snapshots(cls, U: np.ndarray, energy_tol: float, W=None, r_max: int | None = None, **kw) -> "IncrementalPOD":
        """POD of the snapshot columns ``U`` (n × S): the smallest ``r`` with
        ``Σ_{i>r} σ_i² ≤ energy_tol Σ σ_i²`` (and ``r ≤ r_max``). With ``W`` the method of snapshots
        (eigenvectors of ``Uᵀ W U``) gives the ``W``-orthonormal modes."""
        U = np.asarray(U, float)
        if W is None:
            Phi, s, _ = np.linalg.svd(U, full_matrices=False)
        else:
            lam, V = np.linalg.eigh(U.T @ (W @ U))
            order = np.argsort(lam)[::-1]
            lam, V = np.clip(lam[order], 0.0, None), V[:, order]
            s = np.sqrt(lam)
            keep = s > 1e-14 * max(s[0], 1e-300)
            Phi, s = U @ (V[:, keep] / s[keep]), s[keep]
        e = np.cumsum(s[::-1] ** 2)[::-1]  # e[i] = Σ_{j>=i} σ_j²
        tail = np.append(e[1:], 0.0) / max(e[0], 1e-300)  # energy left out with i + 1 modes
        r = int(np.argmax(tail <= energy_tol)) + 1
        if r_max is not None:
            r = min(r, int(r_max))
        out = cls(Phi[:, :r], s[:r], W=W, r_max=r_max, **kw)
        out.discarded_energy = float(tail[r - 1])
        out.all_singular_values = s
        return out

    # ------------------------------------------------------------ update
    def add(self, u: np.ndarray) -> dict:
        t_add0 = time.perf_counter()
        u = np.asarray(u, float)
        nu = self.norm(u)
        m = self.project(u)
        p = u - self.Phi @ m
        m2 = self.project(p)  # second Gram-Schmidt pass
        p = p - self.Phi @ m2
        m = m + m2
        rho = self.norm(p)
        r = self.r
        if rho <= self.rank_tol * max(nu, 1e-300):
            K = np.concatenate([np.diag(self.sigma), m[:, None]], axis=1)  # r × (r + 1)
            Uk, sk, _ = np.linalg.svd(K, full_matrices=False)
            Phi_new = self.Phi @ Uk
        else:
            K = np.zeros((r + 1, r + 1))
            K[:r, :r] = np.diag(self.sigma)
            K[:r, r] = m
            K[r, r] = rho
            Uk, sk, _ = np.linalg.svd(K)
            Phi_new = np.concatenate([self.Phi, (p / rho)[:, None]], axis=1) @ Uk
        keep = sk > self.rank_tol * sk[0]
        n_keep = int(keep.sum())
        if self.r_max is not None:
            n_keep = min(n_keep, int(self.r_max))
        dropped_energy = float(np.sum(sk[n_keep:] ** 2) / np.sum(sk ** 2))
        self.Phi, self.sigma = Phi_new[:, :n_keep], sk[:n_keep]
        orth = self.orthonormality_error()
        reorth = False
        if orth > self.orth_tol:  # Cholesky QR in the W product
            L = np.linalg.cholesky(self.Phi.T @ self._w(self.Phi))
            self.Phi = sla.solve_triangular(L, self.Phi.T, lower=True).T
            orth, reorth = self.orthonormality_error(), True
        self.n_added += 1
        proj_err = self.norm(u - self.Phi @ self.project(u)) / max(nu, 1e-300)
        t_add = time.perf_counter() - t_add0
        info = {"r_before": r, "r_after": self.r, "rho_rel": float(rho / max(nu, 1e-300)), "dropped_energy": dropped_energy,
                "cap_active": bool(self.r_max is not None and self.r == self.r_max and dropped_energy > 0),
                "snapshot_projection_error": float(proj_err), "orthonormality_error": orth, "reorthonormalised": reorth,
                "time_s": t_add}
        self.history.append(info)
        return info


    # ------------------------------------------------------------ compression
    def compress(self, Y: np.ndarray, energy_tol: float = 1e-8, r_new: int | None = None) -> dict:
        """Replace the basis by the POD of the states ``Y`` (n × m) within the current span.

        Online compression in the manner of Etter & Carlberg (2020, CMAME 364, 112931: periodic POD of
        the enriched basis on the solution history, with an operation count independent of the full
        dimension except for the final rotation): ``Y_r = Φᵀ W Y`` (r × m), ``Y_r = U_y Σ V_yᵀ``,
        ``Φ' = Φ U_y[:, :k]`` with the smallest ``k`` whose discarded energy share of ``Σ`` is at most
        ``energy_tol`` (and ``k ≤ r_new``). The singular values become those of the compressed state
        set, so later Brand updates continue the SVD of that set. Cost O(r² m) + O(n r k)."""
        t0 = time.perf_counter()
        Yr = self.project(np.asarray(Y, float))
        Uy, sy, _ = np.linalg.svd(Yr, full_matrices=False)
        e = np.cumsum(sy[::-1] ** 2)[::-1]
        tail = np.append(e[1:], 0.0) / max(e[0], 1e-300)
        k = int(np.argmax(tail <= energy_tol)) + 1
        if r_new is not None:
            k = min(k, int(r_new))
        r_old = self.r
        self.Phi, self.sigma = self.Phi @ Uy[:, :k], sy[:k]
        info = {"r_before": r_old, "r_after": k, "discarded_energy": float(tail[k - 1]), "n_states": int(Yr.shape[1]),
                "orthonormality_error": self.orthonormality_error(), "time_s": time.perf_counter() - t0}
        self.history.append({"compress": info})
        return info


# --------------------------------------------------------------------------- #
# ECSW on the augmented training set
# --------------------------------------------------------------------------- #
def ecsw_residual(G: np.ndarray, b: np.ndarray, elements: np.ndarray, weights: np.ndarray) -> float:
    """Relative ECSW training residual ``‖G ξ - b‖ / ‖b‖`` of a given element set."""
    return float(np.linalg.norm(G[:, elements] @ weights - b) / max(np.linalg.norm(b), 1e-300))


def ecsw_update(solid: HyperelasticSolid, Phi: np.ndarray, U_train: np.ndarray, elements, weights, tol: float,
                max_rows: int = 8000, n_keep_last: int = 0, seed: int = 0, warm_start: bool = False, cache: dict | None = None,
                col_ids=None, compare_cold: bool = False):
    """ECSW set for the (new) basis ``Phi`` on the training snapshots ``U_train`` (n × S, full states).

    The training coordinates are the projections ``q_s = Φᵀ u_s`` as in :func:`src.nonlinear.rom.ecsw_reduce`.
    The current set ``(elements, weights)`` is kept if it still meets the ECSW criterion
    ``‖G ξ - b‖ ≤ tol ‖b‖`` on the augmented training matrix (that inequality is the criterion
    the set was built for; Farhat, Avery, Chapman & Cortial 2014, IJNME 98, 625-662); otherwise the
    NNLS is re-solved on the augmented set (:func:`src.nonlinear.rom.nnls_tolerance`), from an empty
    passive set (default) or, with ``warm_start``, from the current element set (the Lawson-Hanson
    iteration started at the least-squares solution on the previous support; same stopping test,
    so the same tolerance is met).
    If ``S r > max_rows`` the older snapshots are subsampled at random; the last ``n_keep_last``
    columns (the snapshots added online) are always kept.

    ``cache`` (a dict owned by the caller, keyed by ``col_ids`` or the column index of ``U_train``) keeps the element
    forces ``f_e(Φ Φᵀ u_s)`` of every training snapshot together with the projected state they were
    computed at. A column is re-evaluated only if its projection on the new basis differs from the
    cached one by more than 1e-12 (relative); otherwise only the contraction ``Φ_eᵀ f_e`` with the
    new basis is done. With the basis update of :class:`IncrementalPOD` (the old span is contained
    in the new one below the cap) the projections of snapshots in the old span do not change, so
    the training matrix is exact and its cost drops from S element-force evaluations to one.
    Returns ``(elements, weights, info)``.
    """
    U_train = np.asarray(U_train, float)
    S = U_train.shape[1]
    r = Phi.shape[1]
    cols = np.arange(S)
    if S * r > max_rows:
        n_new = min(n_keep_last, S)
        n_old = max(1, max_rows // r - n_new)
        old = np.sort(np.random.default_rng(seed).choice(S - n_new, min(n_old, S - n_new), replace=False))
        cols = np.concatenate([old, np.arange(S - n_new, S)])
    Q = Phi.T @ U_train[:, cols]
    t0 = time.perf_counter()
    n_eval = len(cols)
    if cache is None:
        G, b = ecsw_training_matrix(solid, Phi, Q)
    else:
        M = solid.n_elements
        G = np.empty((len(cols) * r, M))
        Phi_e = Phi[solid.dofs]  # (M, 30, r)
        n_eval = 0
        ids = np.arange(S) if col_ids is None else np.asarray(col_ids)
        for i, (s_, q) in enumerate(zip(cols, Q.T)):
            u = Phi @ q
            key = int(ids[s_])
            hit = cache.get(key)
            if hit is None or np.linalg.norm(u - hit[0]) > 1e-12 * max(np.linalg.norm(u), 1e-300):
                _, fe, _ = solid.element_contributions(u, tangent=False)
                cache[key] = (u, fe)
                n_eval += 1
            else:
                fe = hit[1]
            c = np.einsum("mar,ma->rm", Phi_e, fe)
            G[i * r:(i + 1) * r] = c / max(np.linalg.norm(c.sum(axis=1)), 1e-300)
        b = G.sum(axis=1)
    t1 = time.perf_counter()
    info = {"tol": tol, "n_training": int(len(cols)), "time_matrix_s": t1 - t0, "n_force_evaluations": int(n_eval),
            "warm_start": bool(warm_start)}
    if elements is not None and len(elements):
        res_old = ecsw_residual(G, b, np.asarray(elements), np.asarray(weights))
        info["rel_residual_old_set"] = res_old
        if res_old <= tol:
            info.update({"resolved": False, "rel_residual": res_old, "n_elements": int(len(elements)), "time_nnls_s": 0.0,
                         "iterations": 0})
            return np.asarray(elements), np.asarray(weights), info
    init = np.asarray(elements) if (warm_start and elements is not None and len(elements)) else None
    xi, ninfo = nnls_tolerance(G, b, tol, init=init)
    E = np.flatnonzero(xi > 0)
    info.update({"resolved": True, **ninfo, "time_nnls_s": time.perf_counter() - t1})
    if compare_cold and init is not None:  # diagnostics: the same NNLS from an empty passive set
        t2 = time.perf_counter()
        _, cinfo = nnls_tolerance(G, b, tol)
        info["cold"] = {**cinfo, "time_nnls_s": time.perf_counter() - t2}
    return E, xi[E], info


# --------------------------------------------------------------------------- #
# friction history (anchors, stick / slip state) between reduced and full contact
# --------------------------------------------------------------------------- #
def contact_history(c: PenaltyContact) -> dict:
    """Copy of the committed friction history of a contact object (anchors and states per plate)."""
    return {"anchor": [a.copy() for a in c.anchor], "state": [s.copy() for s in c.state]}


def set_contact_history(c: PenaltyContact, hist: dict) -> None:
    c.anchor = [a.copy() for a in hist["anchor"]]
    c.state = [s.copy() for s in hist["state"]]


def face_map(full: PenaltyContact, sub: PenaltyContact) -> np.ndarray:
    """Index ``m`` with ``sub.tris[i] == full.tris[m[i]]`` (the sub face set is a subset of the full one)."""
    key = {tuple(r): i for i, r in enumerate(full.tris.tolist())}
    try:
        return np.array([key[tuple(r)] for r in sub.tris.tolist()], dtype=np.int64)
    except KeyError as exc:
        raise ValueError("the reduced contact faces are not a subset of the full contact faces") from exc


def fresh_anchors(c: PenaltyContact, u: np.ndarray, t: float) -> list[np.ndarray]:
    """Anchors of points without history: the current quadrature point positions in each plate's frame
    (what :meth:`PenaltyContact.commit` stores for a point that is not in contact)."""
    u = np.asarray(u, float).reshape(-1, 3)
    if u.shape[0] == c.n_global_nodes:
        u = u[c.node_ids]
    xq = np.einsum("qa,fai->fqi", c.N, c.X[c.tris_local] + u[c.tris_local])
    return [xq - p.displacement(t) for p in c.planes]


def history_to_full(full: PenaltyContact, sub: PenaltyContact, hist_sub: dict, u: np.ndarray, t: float) -> None:
    """Friction history of the full contact (all faces) from the reduced one (candidate faces).

    Candidate faces take the reduced model's committed anchors and states; the other faces had no
    contact in the reduced model (it does not evaluate them), so their points get the history of a
    point out of contact at the committed state ``(u, t)``: anchor = current position, state 0."""
    m = face_map(full, sub)
    anchors = fresh_anchors(full, u, t)
    states = [np.zeros_like(s) for s in full.state]
    for k in range(len(full.planes)):
        anchors[k][m] = hist_sub["anchor"][k]
        states[k][m] = hist_sub["state"][k]
    full.anchor, full.state = anchors, states


def history_to_sub(full: PenaltyContact, sub: PenaltyContact) -> np.ndarray:
    """Copy the full contact's committed history onto the candidate faces of ``sub``.

    Returns the full-face indices that are in contact (state > 0) in the full history but are not
    candidate faces of ``sub`` (the reduced contact cannot represent them; the caller enlarges the
    candidate set, :meth:`ECSWReducedStatic.load_history`)."""
    m = face_map(full, sub)
    sub.anchor = [a[m].copy() for a in full.anchor]
    sub.state = [s[m].copy() for s in full.state]
    in_contact = np.zeros(full.n_faces, dtype=bool)
    for s in full.state:
        in_contact |= (s > 0).any(axis=1)
    in_contact[m] = False
    return np.flatnonzero(in_contact)


# --------------------------------------------------------------------------- #
# interfaces of the generic driver
# --------------------------------------------------------------------------- #
class FullOrderStepper(Protocol):
    def indicator(self, u: np.ndarray, t: float, Phi: np.ndarray) -> dict: ...  # must contain 'eta'
    def solve(self, u0: np.ndarray, t: float, u_prev: np.ndarray, t_prev: float) -> tuple[np.ndarray, bool, dict]: ...
    def commit(self, u: np.ndarray, t: float) -> None: ...


class ReducedOrderStepper(Protocol):
    Phi: np.ndarray
    def solve(self, q_prev: np.ndarray, t_prev: float, t: float) -> tuple[np.ndarray, bool, dict]: ...
    def check_stability(self, q: np.ndarray, t: float) -> dict: ...  # must contain 'stable'
    def set_basis(self, Phi: np.ndarray, snapshots: np.ndarray, n_online: int) -> dict: ...
    def commit(self, q: np.ndarray, t: float) -> None: ...


# --------------------------------------------------------------------------- #
# adapters: quasi-static nonlinear solid
# --------------------------------------------------------------------------- #
class StaticFullOrder:
    """Full-order side: residual indicator at a reconstructed state and the fallback solve."""

    def __init__(self, problem: StaticProblem):
        self.problem = problem
        f = problem.free
        self.free = f
        self.Qc = None
        if problem.C is not None:  # orthonormal basis of range(C_fᵀ) for the least-squares multipliers
            self.Qc = np.linalg.qr(problem.C[:, f].T)[0]
        self.stats = {"indicator_calls": 0, "indicator_time_s": 0.0, "fom_calls": 0, "fom_time_s": 0.0,
                      "fom_newton_iterations": 0}

    def indicator(self, u: np.ndarray, t: float, Phi: np.ndarray) -> dict:
        t0 = time.perf_counter()
        pb = self.problem
        try:
            _, fint, _ = pb.solid.assemble(u, tangent=False)
        except InvertedElementError:
            self.stats["indicator_calls"] += 1
            return {"eta": np.inf, "eta_hr": np.inf, "eta_basis": np.inf, "scale": np.nan, "inverted": True,
                    "time_s": time.perf_counter() - t0}
        R = fint.copy()
        fc_norm = 0.0
        for c in pb.contacts:
            fc, _, _ = c.evaluate(u, t, tangent=False)
            R -= fc
            fc_norm = max(fc_norm, float(np.linalg.norm(fc)))
        fext_norm = 0.0
        if pb.f_ext is not None:
            R -= t * pb.f_ext
            fext_norm = float(t * np.linalg.norm(pb.f_ext))
        Rf = R[self.free]
        if self.Qc is not None:
            Rf = Rf - self.Qc @ (self.Qc.T @ Rf)
        scale = max(fc_norm, fext_norm)
        if scale <= 0.0:
            scale = float(np.linalg.norm(fint))
        Pf = Phi[self.free]
        g = Pf.T @ Rf  # = Φᵀ R (C Φ = 0, Φ = 0 on Dirichlet DOFs)
        nR = float(np.linalg.norm(Rf))
        nh = float(np.linalg.norm(g))
        nb = float(np.sqrt(max(nR ** 2 - nh ** 2, 0.0)))
        out = {"eta": nR / scale if scale > 0 else 0.0, "eta_hr": nh / scale if scale > 0 else 0.0,
               "eta_basis": nb / scale if scale > 0 else 0.0, "scale": scale, "residual_norm": nR, "inverted": False,
               "residual_free": R[self.free]}  # full residual on the free DOFs (for the goal-oriented estimate)
        dt = time.perf_counter() - t0
        out["time_s"] = dt
        self.stats["indicator_calls"] += 1
        self.stats["indicator_time_s"] += dt
        return out

    def _lsq_multipliers(self, u: np.ndarray, t: float) -> np.ndarray | None:
        pb = self.problem
        if pb.C is None:
            return None
        R, _, _ = pb.residual(u, t, tangent=False)
        Cf = pb.C[:, self.free]
        return -np.linalg.lstsq(Cf.T, R[self.free], rcond=None)[0]

    def _merit(self, u: np.ndarray, t: float) -> float:
        """Norm of the full residual on the free DOFs with least-squares multipliers (inf if inverted)."""
        try:
            R, _, _ = self.problem.residual(u, t, tangent=False)
        except InvertedElementError:
            return np.inf
        Rf = R[self.free]
        if self.Qc is not None:
            Rf = Rf - self.Qc @ (self.Qc.T @ Rf)
        return float(np.linalg.norm(Rf))

    def solve(self, u0, t: float, u_prev: np.ndarray, t_prev: float):
        """Full Newton at ``t``; on failure, load-step cutting from ``(u_prev, t_prev)``.

        ``u0`` is one initial guess or a dict ``{label: guess}``; with several, Newton starts from the
        one with the smallest full residual (they are only initial guesses: the converged state is the
        same equilibrium, to the Newton tolerance)."""
        pb = self.problem
        t0 = time.perf_counter()
        it0 = pb.stats["newton_iterations"]
        guesses = u0 if isinstance(u0, dict) else {"rom_state": u0}
        merits = {k: self._merit(v, t) for k, v in guesses.items()}
        start = min(merits, key=merits.get)
        u0 = guesses[start]
        info = {"start": start, "cuts": 0, "start_merits": merits}
        ok = False
        lam = None
        try:
            lam0 = self._lsq_multipliers(u0, t)
            u, lam, ok, nit, res = pb.newton(u0, t, lam0)
        except InvertedElementError:
            ok = False
        if not ok:  # cut the increment from the last accepted state
            info["start"] = "previous_state"
            u, tc, dt = np.array(u_prev, float), t_prev, t - t_prev
            lam = self._lsq_multipliers(u, tc) if pb.C is not None else None
            while tc < t - 1e-14 and info["cuts"] <= pb.options.max_cuts:
                tt = min(t, tc + dt)
                un, ln, okk, nit, res = pb.newton(u, tt, lam)
                if okk:
                    u, lam, tc = un, ln, tt
                    pb.commit(u, tc)
                else:
                    info["cuts"] += 1
                    dt *= 0.5
            ok = tc >= t - 1e-14
        if ok and lam is not None:
            pb.lam = lam
        dtw = time.perf_counter() - t0
        self.stats["fom_calls"] += 1
        self.stats["fom_time_s"] += dtw
        self.stats["fom_newton_iterations"] += pb.stats["newton_iterations"] - it0
        info.update({"time_s": dtw, "newton_iterations": pb.stats["newton_iterations"] - it0, "ok": bool(ok)})
        return u, ok, info

    def commit(self, u: np.ndarray, t: float) -> None:
        self.problem.commit(u, t)

    def history(self) -> list[dict]:
        return [contact_history(c) for c in self.problem.contacts]

    def load_history(self, rom_contacts: list[PenaltyContact], hists: list[dict], u: np.ndarray, t: float) -> None:
        """Start the next full step from the friction history the reduced model had committed at ``(u, t)``
        (``rom_contacts[i]`` holds a subset of the faces of ``problem.contacts[i]``, same plates)."""
        for full, sub, h in zip(self.problem.contacts, rom_contacts, hists):
            history_to_full(full, sub, h, u, t)


class ECSWReducedStatic:
    """Reduced side: POD-Galerkin + ECSW model with reduced penalty contact on candidate faces.

    ``contacts`` are :class:`PenaltyContact` objects on the candidate faces; they are kept when the
    basis changes (only ``Φ_c`` is rebuilt), so contact history (friction anchors) is not lost.
    """

    def __init__(self, solid: HyperelasticSolid, Phi: np.ndarray, elements, weights, contacts: list[PenaltyContact],
                 ecsw_tol: float, options: NewtonOptions | None = None, max_rows: int = 8000, warm_start: bool = True,
                 cache_forces: bool = True, n_online_max: int | None = None, compare_cold: bool = False):
        self.solid = solid
        self.contacts_full = list(contacts)
        self.ecsw_tol = float(ecsw_tol)
        self.options = options or NewtonOptions()
        self.max_rows = max_rows
        self.warm_start = bool(warm_start)  # warm-started NNLS from the current element set
        self.cache = {} if cache_forces else None  # element forces of the training snapshots
        self.n_online_max = n_online_max  # ECSW training set: offline snapshots + the last n_online_max online ones
        self.compare_cold = bool(compare_cold)  # diagnostics: also solve the NNLS cold and record it
        self.stats = {"rom_steps": 0, "rom_time_s": 0.0, "rom_newton_iterations": 0, "update_time_s": 0.0,
                      "ecsw_resolves": 0, "ecsw_matrix_s": 0.0, "ecsw_nnls_s": 0.0, "ecsw_nnls_iterations": 0,
                      "candidate_enlargements": 0}
        self._build(Phi, elements, weights)

    def _build(self, Phi, elements, weights) -> None:
        self.Phi = np.ascontiguousarray(Phi)
        self.elements, self.weights = np.asarray(elements), np.asarray(weights)
        self.model = ReducedObjectModel(self.solid, self.Phi, self.elements, self.weights)
        self.rcontacts = [ReducedContact(c, self.Phi) for c in self.contacts_full]
        self.problem = ReducedStaticProblem(self.model, self.rcontacts, self.options)

    def solve(self, q_prev: np.ndarray, t_prev: float, t: float):
        """Newton at ``t`` from ``q_prev``, halving the increment on failure (as the full model)."""
        t0 = time.perf_counter()
        pb = self.problem
        it0 = pb.stats["newton_iterations"]
        q, tc, dt, cuts = np.array(q_prev, float), t_prev, t - t_prev, 0
        while tc < t - 1e-14:
            tt = min(t, tc + dt)
            qn, ok, nit, res = pb.newton(q, tt)
            if ok:
                q, tc = qn, tt
                if tc < t - 1e-14:  # intermediate state of a cut step: commit; the final one is committed
                    for c in self.rcontacts:  # by the driver once the step is accepted (commit())
                        c.commit(q, tc)
            else:
                cuts += 1
                if cuts > self.options.max_cuts:
                    break
                dt *= 0.5
        ok = tc >= t - 1e-14
        dtw = time.perf_counter() - t0
        self.stats["rom_steps"] += 1
        self.stats["rom_time_s"] += dtw
        self.stats["rom_newton_iterations"] += pb.stats["newton_iterations"] - it0
        return q, ok, {"cuts": cuts, "newton_iterations": pb.stats["newton_iterations"] - it0, "time_s": dtw,
                       "t_reached": float(tc)}

    def check_stability(self, q: np.ndarray, t: float) -> dict:
        """Positive definiteness of the reduced tangent at ``q`` (Cholesky of the symmetric part)."""
        try:
            R, K, _ = self.problem.residual(q, t, tangent=True)
        except InvertedElementError:
            return {"stable": False, "inverted": True, "min_eig_ratio": np.nan}
        Ks = 0.5 * (K + K.T)
        try:
            np.linalg.cholesky(Ks)
            stable = True
        except np.linalg.LinAlgError:
            stable = False
        ev = np.linalg.eigvalsh(Ks)
        return {"stable": stable, "inverted": False, "min_eig_ratio": float(ev[0] / max(abs(ev[-1]), 1e-300))}

    def set_basis(self, Phi: np.ndarray, snapshots: np.ndarray, n_online: int) -> dict:
        """New basis: check / re-solve ECSW on the training snapshots, rebuild the reduced operators.

        Training set: the offline snapshots and the online ones (all, or the last ``n_online_max``)."""
        t0 = time.perf_counter()
        S = snapshots.shape[1]
        ids = np.arange(S)
        if self.n_online_max is not None and n_online > self.n_online_max:
            ids = np.concatenate([np.arange(S - n_online), np.arange(S - self.n_online_max, S)])
        n_keep = min(n_online, len(ids) - (S - n_online))
        E, w, info = ecsw_update(self.solid, Phi, snapshots[:, ids], self.elements, self.weights, self.ecsw_tol,
                                 self.max_rows, n_keep_last=n_keep, warm_start=self.warm_start, cache=self.cache, col_ids=ids,
                                 compare_cold=self.compare_cold)
        if self.cache is not None:  # drop the cached forces of snapshots that left the training window
            for k in [k for k in self.cache if k not in set(ids.tolist())]:
                del self.cache[k]
        if info["resolved"]:
            self.stats["ecsw_resolves"] += 1
            self.stats["ecsw_nnls_iterations"] += int(info.get("iterations", 0))
        self.stats["ecsw_matrix_s"] += info["time_matrix_s"]
        self.stats["ecsw_nnls_s"] += info["time_nnls_s"]
        self._build(Phi, E, w)
        info["time_s"] = time.perf_counter() - t0
        info["n_training_window"] = int(len(ids))
        self.stats["update_time_s"] += info["time_s"]
        return info

    def commit(self, q: np.ndarray, t: float) -> None:
        for c in self.rcontacts:
            c.commit(q, t)

    # ------------------------------------------------------------ friction history
    def history(self) -> list[dict]:
        """Committed friction history of the reduced contacts (candidate faces)."""
        return [contact_history(c) for c in self.contacts_full]

    def load_history(self, full_contacts: list[PenaltyContact]) -> dict:
        """Continue from the history the full model committed. Faces in contact in the full model but
        outside the candidate set are added to the candidate set (with their history), so the reduced
        contact represents every point the full model has in contact."""
        added = 0
        new_contacts = []
        for full, sub in zip(full_contacts, self.contacts_full):
            missing = history_to_sub(full, sub)
            if missing.size:
                m = face_map(full, sub)
                faces = np.union1d(m, missing)
                sub = PenaltyContact(self.solid.nodes, full.tris[faces], full.planes, full.eps_n, full.eps_t)
                history_to_sub(full, sub)
                added += int(missing.size)
            new_contacts.append(sub)
        if added:
            self.contacts_full = new_contacts
            self.stats["candidate_enlargements"] += 1
            self._build(self.Phi, self.elements, self.weights)
        return {"faces_added": added}


# --------------------------------------------------------------------------- #
# generic driver
# --------------------------------------------------------------------------- #
@dataclass
class AdaptiveROM:
    """ROM step, self-check, full-model fallback and basis / hyper-reduction update.

    Parameters
    ----------
    rom, fom : the reduced / full steppers (see the interfaces above)
    pod : IncrementalPOD holding the current basis (``rom.Phi`` must equal ``pod.Phi``)
    snapshots : (n, S) full snapshots the hyper-reduction is trained on (grows online)
    eta_tol : threshold on the residual indicator ``η`` (``inf``: not used, e.g. with an estimator)
    check_every : evaluate ``η`` every k-th step (the convergence / stability checks run every step;
                  a failed check always triggers the full model)
    adapt : False gives the pure ROM with the indicator only monitored (calibration runs)
    estimator : optional goal-oriented estimator (:class:`src.nonlinear.dwr.GoalOrientedEstimator`):
                evaluated with the indicator; a step whose estimate is over its accepted output
                errors (or invalid) triggers the full model; after every full call it takes the
                factorised tangent of the full Newton (the dual operator)
    transfer_history : hand the friction history between the models at a fallback (when both
                adapters support it): the full step starts from the anchors / states the reduced
                model had committed at the previous step, and the reduced model continues from the
                ones the full model committed
    compress_window : with ``pod.r_max`` set: when the basis is full, compress it first to the POD of
                the last ``compress_window`` accepted states and the new full snapshot
                (:meth:`IncrementalPOD.compress`, energy ``compress_energy_tol``), then add the
                snapshot; without it the Brand update truncates to ``r_max`` (drops the smallest σ)
    """

    rom: ReducedOrderStepper
    fom: FullOrderStepper
    pod: IncrementalPOD
    snapshots: np.ndarray
    eta_tol: float
    check_every: int = 1
    adapt: bool = True
    records: list = field(default_factory=list)
    estimator: object = None
    transfer_history: bool = True
    compress_window: int | None = None
    compress_energy_tol: float = 1e-8

    def __post_init__(self) -> None:
        self.snapshots = np.array(self.snapshots, float)
        self.n_online = 0
        self.q = np.zeros(self.pod.r)
        self.t = 0.0
        self.u = np.zeros(self.pod.Phi.shape[0])
        self.u_pp, self.t_pp = None, None  # accepted state before the last one (for the predictor)
        self.u_candidate = None  # ROM state of the last step before any fallback (diagnostics)
        self.n_steps = 0
        self.accepted: list[np.ndarray] = []  # last accepted states (for the compression)
        self.hist_prev = None
        self.last_estimate = None

    @property
    def _transfer(self) -> bool:
        return bool(self.transfer_history and hasattr(self.rom, "history") and hasattr(self.fom, "load_history"))

    def step(self, t: float) -> dict:
        t0 = time.perf_counter()
        rec: dict = {"t": float(t), "r": self.pod.r}
        hist_prev = self.rom.history() if self._transfer else None  # committed at the previous step
        self.hist_prev = hist_prev
        q, ok, sinfo = self.rom.solve(self.q, self.t, t)
        rec.update({"rom_ok": bool(ok), "rom_cuts": sinfo["cuts"], "rom_newton": sinfo["newton_iterations"],
                    "rom_time_s": sinfo["time_s"]})
        stab = self.rom.check_stability(q, t) if ok else {"stable": False, "inverted": False, "min_eig_ratio": np.nan}
        rec.update({"stable": bool(stab["stable"]), "min_eig_ratio": stab["min_eig_ratio"]})
        u_rom = self.rom.Phi @ q
        self.u_candidate = u_rom
        due = (self.n_steps % max(1, self.check_every) == 0)
        ind = self.fom.indicator(u_rom, t, self.rom.Phi) if (due or not ok or not stab["stable"]) else None
        if ind is not None:
            rec.update({k: ind[k] for k in ("eta", "eta_hr", "eta_basis", "time_s") if k in ind})
            rec["indicator_time_s"] = rec.pop("time_s", 0.0)
        reasons = []
        if not ok:
            reasons.append("rom_newton_failed")
        if ok and not stab["stable"]:
            reasons.append("inverted_element" if stab.get("inverted") else "reduced_tangent_not_spd")
        if ind is not None and not ind.get("inverted", False) and ind["eta"] > self.eta_tol:
            reasons.append("residual_over_threshold")
        if ind is not None and ind.get("inverted", False):
            reasons.append("inverted_element")
        est = None
        if self.estimator is not None and ind is not None and not ind.get("inverted", False) and ok:
            est = self.estimator.estimate(u_rom, t, ind.get("residual_free"))
            rec.update({"est_" + k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in est.items()})
            if not est["accept"]:
                reasons.append("goal_estimate_over_tolerance" if est.get("valid", True) else "goal_estimate_invalid")
        self.last_estimate = est
        rec["reasons"] = reasons
        rec["fom_called"] = False
        if reasons and self.adapt:
            # initial guesses of the full Newton: the ROM state and the linear extrapolation of the
            # last two accepted states (the predictor of StaticProblem.solve_path)
            guesses = {"rom_state": u_rom} if ok else {"previous_state": self.u}
            if self.u_pp is not None and self.t > self.t_pp:
                guesses["extrapolation"] = self.u + (self.u - self.u_pp) * (t - self.t) / (self.t - self.t_pp)
            if self._transfer:  # the full step starts from the reduced model's committed friction history
                self.fom.load_history(self.rom.contacts_full, hist_prev, self.u, self.t)
            uF, fok, finfo = self.fom.solve(guesses, t, self.u, self.t)
            rec.update({"fom_called": True, "fom_ok": bool(fok), "fom_time_s": finfo["time_s"],
                        "fom_newton": finfo["newton_iterations"], "fom_start": finfo["start"]})
            if not fok:
                rec["wall_s"] = time.perf_counter() - t0
                self.records.append(rec)
                raise RuntimeError(f"full model failed at t = {t}")
            tu = time.perf_counter()
            if self.compress_window and self.pod.r_max is not None and self.pod.r >= self.pod.r_max:
                Y = np.stack(self.accepted[-self.compress_window:] + [uF], axis=1)
                cinfo = self.pod.compress(Y, self.compress_energy_tol, r_new=self.pod.r_max - 1)
                rec["compression"] = cinfo
            binfo = self.pod.add(uF)
            self.snapshots = np.concatenate([self.snapshots, uF[:, None]], axis=1)
            self.n_online += 1
            hinfo = self.rom.set_basis(self.pod.Phi, self.snapshots, self.n_online)
            rec.update({"r": self.pod.r, "rho_rel": binfo["rho_rel"], "snapshot_projection_error": binfo["snapshot_projection_error"],
                        "orthonormality_error": binfo["orthonormality_error"], "cap_active": binfo["cap_active"],
                        "ecsw_resolved": hinfo["resolved"], "ecsw_elements": int(len(self.rom.elements)),
                        "ecsw_rel_residual": hinfo["rel_residual"], "update_time_s": time.perf_counter() - tu,
                        "basis_update_s": binfo.get("time_s", 0.0),
                        "ecsw_info": {k: hinfo[k] for k in ("iterations", "outer_iterations", "time_matrix_s", "time_nnls_s",
                                                             "n_force_evaluations", "n_training", "cold", "warm_start_size",
                                                             "warm_start_kept", "n_elements", "time_s") if k in hinfo}})
            q = self.pod.project(uF)
            self.u_pp, self.t_pp = self.u, self.t
            self.u = uF
            self.fom.commit(uF, t)
            if self.estimator is not None:
                self.estimator.update_from_problem()
            if self._transfer:  # the reduced model continues from the full model's committed history
                rec["candidate_faces_added"] = self.rom.load_history(self.fom.problem.contacts)["faces_added"]
            else:
                self.rom.commit(q, t)
        else:
            self.u_pp, self.t_pp = self.u, self.t
            self.u = u_rom
            self.rom.commit(q, t)
        self.q, self.t = q, float(t)
        if self.compress_window:
            self.accepted.append(self.u.copy())
            self.accepted = self.accepted[-self.compress_window:]
        self.n_steps += 1
        rec["wall_s"] = time.perf_counter() - t0
        self.records.append(rec)
        return rec

    def run(self, t_targets, callback=None) -> list:
        out = []
        for tt in t_targets:
            rec = self.step(tt)
            if callback is not None:
                out.append(callback(tt, self.u, self.q, self, rec))
        return out
