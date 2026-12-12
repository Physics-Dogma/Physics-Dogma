"""Quasi-static equilibrium of the nonlinear object: Newton–Raphson with line search and load-step cutting.

Problem
-------
For a load factor ``t`` (plate positions, prescribed displacements and external loads
scale with ``t``) find ``u`` with

    R(u) = f_int(u) - f_c(u, t) - t f_ext + Cᵀ λ = 0,      C u = 0,      u_D = t ū_D,

``f_c`` the penalty contact forces (:mod:`src.nonlinear.contact`) and ``C`` optional linear
constraints (the floating-frame rigid-body constraints of
:meth:`src.nonlinear.solid.HyperelasticSolid.rigid_body_constraints`). Each Newton step solves

    [K_ff  C_fᵀ] [Δu_f]   [-R_f]
    [C_f   0   ] [Δλ  ] = [-C u ],     K = K_int - K_c,

with a sparse LU (SuperLU, symmetric mode with minimum-degree ordering on A + Aᵀ; the slip
tangent of friction is unsymmetric and is factorised with the same ordering and threshold partial
pivoting, see :func:`_splu`). :class:`BorderedFactor` keeps a factorisation for repeated (and
transposed) solves; with ``keep_factor`` the problem keeps the one of its last Newton iteration.

Globalisation: backtracking on the residual norm (α = 1, 1/2, …); a trial state with an
inverted element counts as a failed trial. If Newton does not converge the load increment is
halved (step cutting) and the step is retried from the last converged state.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .contact import PenaltyContact
from .solid import HyperelasticSolid, InvertedElementError


@dataclass
class NewtonOptions:
    rtol: float = 1e-8  # ||R_f|| <= rtol * max(||f_int||, ||f_c||, ||f_ext||)
    atol: float = 1e-12  # absolute floor [N]
    max_iter: int = 30
    max_backtracks: int = 8
    max_cuts: int = 8
    verbose: bool = False


def _splu(K: sp.spmatrix, symmetric: bool):
    """SuperLU factor of ``K`` (CSC).

    Symmetric structure and values: minimum degree on ``A + Aᵀ``, symmetric mode, diagonal pivots.
    Unsymmetric values (the slip tangent of friction): the same symmetric-mode ordering with threshold
    partial pivoting (a diagonal pivot is accepted while ``|a_jj| >= 0.1 max_i |a_ij|``, otherwise an
    off-diagonal pivot is taken). The SuperLU Users' Guide (Li, Demmel, Gilbert et al., section
    "Symmetric mode") recommends symmetric mode with a small diagonal pivot threshold and an
    ``AᵀA``-type ordering for matrices that are diagonally dominant or nearly so; the tangent here is
    the SPD elastic plus normal-penalty stiffness with a small unsymmetric friction part. The earlier
    choice (classical partial pivoting, threshold 1) gave 4 to 5 times the fill and 20 times the
    factorisation time on the 14 739-DOF sphere. Both solve the Newton system to round-off (checked:
    relative residual 1e-13 on a slipping box tangent), so the converged state does not depend on it.
    """
    K = K.tocsc()
    if symmetric:
        return spla.splu(K, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
    return spla.splu(K, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.1, options=dict(SymmetricMode=True))


def sparse_solve(K: sp.spmatrix, rhs: np.ndarray, symmetric: bool = True) -> np.ndarray:
    """Solve ``K x = rhs`` with SuperLU (symmetric mode for symmetric structure)."""
    return _splu(K, symmetric).solve(rhs)


class BorderedFactor:
    """Factorisation of the saddle-point operator ``A = [K Cᵀ; C 0]`` kept for repeated solves.

    ``C`` (c × n, dense, low rank) may be None (then ``A = K``). The construction is that of
    :func:`solve_bordered` (augmented Lagrangian ``K + ρ CᵀC`` applied through the Woodbury identity
    around the sparse, non-singular ``K_p = K + ρ Σ_s e_s e_sᵀ``), so only ``K_p`` is factorised.
    :meth:`solve` solves ``A [x; y] = [a; b]``, :meth:`solve_transpose` solves ``Aᵀ [x; y] = [a; b]``
    with the same LU factor (SuperLU ``trans='T'``); the latter is the dual (adjoint) system of a
    goal-oriented error estimate (:mod:`src.nonlinear.dwr`).
    """

    def __init__(self, K: sp.spmatrix, C: np.ndarray | None = None, pins: np.ndarray | None = None, symmetric: bool = True):
        self.n = K.shape[0]
        self.symmetric = bool(symmetric)
        self.C = None if C is None else np.asarray(C, float)
        t0 = time.perf_counter()
        if self.C is None:
            self.lu = _splu(K, symmetric)
            self.time_s = time.perf_counter() - t0
            return
        n = self.n
        self.rho = rho = float(np.abs(K.diagonal()).max())
        E = np.zeros((n, len(pins)))
        E[pins, np.arange(len(pins))] = 1.0
        Kp = (K + sp.csr_matrix((np.full(len(pins), rho), (pins, pins)), shape=(n, n))).tocsc()
        self.lu = _splu(Kp, symmetric)
        self.V = np.concatenate([self.C.T, E], axis=1)
        self.Dinv = np.diag(np.concatenate([np.full(self.C.shape[0], 1.0 / rho), np.full(len(pins), -1.0 / rho)]))
        self._parts = {}
        self._parts["N"] = self._prepare("N")
        self.time_s = time.perf_counter() - t0

    def _prepare(self, trans: str):
        Z = self.lu.solve(self.V, trans=trans)
        cap = self.Dinv + self.V.T @ Z

        def Ainv(r):
            y0 = self.lu.solve(r, trans=trans)
            return y0 - Z @ np.linalg.solve(cap, self.V.T @ y0)

        AiCT = np.stack([Ainv(self.C[i]) for i in range(self.C.shape[0])], axis=1)
        S = self.C @ AiCT
        return Ainv, AiCT, S

    def _solve(self, a: np.ndarray, b: np.ndarray | None, trans: str) -> np.ndarray:
        if self.C is None:
            return self.lu.solve(np.asarray(a, float), trans=trans)
        if trans not in self._parts:
            self._parts[trans] = self._prepare(trans)
        Ainv, AiCT, S = self._parts[trans]
        b = np.zeros(self.C.shape[0]) if b is None else np.asarray(b, float)
        ap = a + self.rho * (self.C.T @ b)
        Aia = Ainv(ap)
        y = np.linalg.solve(S, self.C @ Aia - b)
        x = Aia - AiCT @ y
        return np.concatenate([x, y])

    def solve(self, a: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
        """``[x; y]`` with ``K x + Cᵀ y = a``, ``C x = b`` (only ``x`` without ``C``)."""
        return self._solve(a, b, "N")

    def solve_transpose(self, a: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
        """``[x; y]`` with ``Kᵀ x + Cᵀ y = a``, ``C x = b``."""
        return self._solve(a, b, "N" if self.symmetric else "T")


def solve_bordered(K: sp.spmatrix, C: np.ndarray, a: np.ndarray, b: np.ndarray, pins: np.ndarray,
                   symmetric: bool = True) -> np.ndarray:
    """Solve the saddle-point system ``[K Cᵀ; C 0] [x; y] = [a; b]`` with a dense, low-rank ``C`` (c × n).

    ``K`` may be singular in the directions fixed by ``C`` (free floating body). The system is
    rewritten in augmented-Lagrangian form with ``A = K + ρ CᵀC`` and ``A`` is applied through
    the Woodbury identity around the sparse, non-singular ``K_p = K + ρ Σ_s e_s e_sᵀ`` (springs
    on the ``pins``, a statically determinate 3-2-1 support), so only ``K_p`` is factorised and
    no dense rows enter the sparse LU:

        A = K_p + V D Vᵀ,   V = [Cᵀ, E_s],   D = diag(ρ I, -ρ I)
        S y = C A⁻¹ a' - b,   S = C A⁻¹ Cᵀ,   x = A⁻¹ (a' - Cᵀ y),   a' = a + ρ Cᵀ b.

    Returns the concatenated ``[x, y]`` (:class:`BorderedFactor` keeps the factorisation).
    """
    return BorderedFactor(K, C, pins, symmetric).solve(a, b)


@dataclass
class StaticProblem:
    """Full-order quasi-static problem.

    Parameters
    ----------
    solid : HyperelasticSolid
    contacts : list of PenaltyContact
    dirichlet_dofs : (D,) constrained DOFs
    dirichlet_values : (D,) their values at ``t = 1`` (scaled by ``t``)
    constraints : (c, 3N) dense matrix C (``C u = 0``) or None
    f_ext : (3N,) external load at ``t = 1`` (scaled by ``t``) or None
    """

    solid: HyperelasticSolid
    contacts: list[PenaltyContact] = field(default_factory=list)
    dirichlet_dofs: np.ndarray | None = None
    dirichlet_values: np.ndarray | None = None
    constraints: np.ndarray | None = None
    f_ext: np.ndarray | None = None
    options: NewtonOptions = field(default_factory=NewtonOptions)

    def __post_init__(self) -> None:
        n = self.solid.n_dof
        self.dirichlet_dofs = np.zeros(0, np.int64) if self.dirichlet_dofs is None else np.asarray(self.dirichlet_dofs, np.int64)
        self.dirichlet_values = (np.zeros(len(self.dirichlet_dofs)) if self.dirichlet_values is None
                                 else np.broadcast_to(np.asarray(self.dirichlet_values, float), self.dirichlet_dofs.shape).copy())
        free = np.ones(n, dtype=bool)
        free[self.dirichlet_dofs] = False
        self.free = np.flatnonzero(free)
        self.C = None if self.constraints is None else np.asarray(self.constraints, float)
        self.lam = np.zeros(0 if self.C is None else self.C.shape[0])
        self.stats = {"newton_iterations": 0, "factorizations": 0, "time_assembly": 0.0, "time_solve": 0.0,
                      "cuts": 0}
        self.keep_factor = False  # True: keep the factorised tangent of the last Newton iteration
        self.last_factor, self.last_factor_state = None, None

    @property
    def frictional(self) -> bool:
        return any(p.mu > 0 for c in self.contacts for p in c.planes)

    # ------------------------------------------------------------ residual
    def residual(self, u: np.ndarray, t: float, tangent: bool = True):
        """Full residual R (3N,) (without the constraint term), tangent K (CSR) and a force scale."""
        t0 = time.perf_counter()
        _, fint, K = self.solid.assemble(u, tangent=tangent)
        R = fint.copy()
        scale = np.linalg.norm(fint)
        for c in self.contacts:
            fc, Kc, _ = c.evaluate(u, t, tangent)
            R -= fc
            scale = max(scale, np.linalg.norm(fc))
            if tangent:
                K = K - Kc
        if self.f_ext is not None:
            R -= t * self.f_ext
            scale = max(scale, t * np.linalg.norm(self.f_ext))
        self.stats["time_assembly"] += time.perf_counter() - t0
        return R, K, scale

    def _merit(self, R: np.ndarray, u: np.ndarray, lam: np.ndarray) -> float:
        r = R + (self.C.T @ lam if self.C is not None else 0.0)
        return float(np.linalg.norm(r[self.free]))  # C u = 0 is linear: exact after the first full step

    def _pins(self) -> np.ndarray:
        """Six free-DOF positions (3-2-1 support) used only to regularise the bordered solve."""
        if getattr(self, "_pin_idx", None) is None:
            X = self.solid.nodes
            c = X.mean(axis=0)
            a = int(np.argmin(np.linalg.norm(X - c, axis=1)))
            b = int(np.argmax(X[:, 0] - X[a, 0]))
            d = int(np.argmax(X[:, 1] - X[a, 1]))
            # the z pin of d fixes the rotation about the line a-b only through the z motion of d under that rotation,
            # |(u x (X_d - X_a))_z| (as in LinearContactSolver, round 2026-11-15i). On every structured box the node of
            # the largest y has none (b and d are corners with (u x (X_d - X_a))_z = 0 exactly), K_p is singular and the
            # Woodbury solve wrong (2026-11-15j); then d is the node of the largest such motion. A node with at least
            # half of the largest motion is kept, so the pins of the other meshes are unchanged.
            u = (X[b] - X[a]) / np.linalg.norm(X[b] - X[a])
            lever = np.abs(np.cross(u, X - X[a])[:, 2])
            if lever[d] < 0.5 * lever.max():
                d = int(np.argmax(lever))
            dofs = np.array([3 * a, 3 * a + 1, 3 * a + 2, 3 * b + 1, 3 * b + 2, 3 * d + 2])
            pos = np.searchsorted(self.free, dofs)
            if np.any(pos >= len(self.free)) or np.any(self.free[np.minimum(pos, len(self.free) - 1)] != dofs):
                raise ValueError("pin DOFs for the bordered solve must be free")
            self._pin_idx = pos
        return self._pin_idx

    # ------------------------------------------------------------ Newton
    def newton(self, u0: np.ndarray, t: float, lam0: np.ndarray | None = None):
        """Newton solve at fixed ``t`` starting from ``u0`` (Dirichlet values are imposed first).

        Returns ``(u, lam, converged, n_iter, residual_norm)``.
        """
        opts = self.options
        u = np.array(u0, float)
        u[self.dirichlet_dofs] = t * self.dirichlet_values
        lam = self.lam.copy() if lam0 is None else np.array(lam0, float)
        f = self.free
        try:
            R, K, scale = self.residual(u, t)
        except InvertedElementError:
            return u, lam, False, 0, np.inf
        res = self._merit(R, u, lam)
        for it in range(1, opts.max_iter + 1):
            tol = max(opts.atol, opts.rtol * scale)
            if res <= tol and (self.C is None or np.linalg.norm(self.C @ u) <= 1e-12 * max(1.0, np.linalg.norm(u))):
                return u, lam, True, it - 1, res
            t1 = time.perf_counter()
            Kff = K[f][:, f]
            rhs = -(R + (self.C.T @ lam if self.C is not None else 0.0))[f]
            fac = BorderedFactor(Kff, None if self.C is None else self.C[:, f], self._pins() if self.C is not None else None,
                                 symmetric=not self.frictional)
            sol = fac.solve(rhs, None if self.C is None else -(self.C @ u))
            if self.keep_factor:  # tangent at the last Newton iterate (the dual operator of src.nonlinear.dwr)
                self.last_factor, self.last_factor_state = fac, (u.copy(), float(t))
            self.stats["factorizations"] += 1
            self.stats["time_solve"] += time.perf_counter() - t1
            du = np.zeros_like(u)
            du[f] = sol[: len(f)]
            dlam = sol[len(f):] if self.C is not None else lam[:0]
            alpha = 1.0
            accepted = False
            for _ in range(opts.max_backtracks + 1):
                ut = u + alpha * du
                lt = lam + alpha * dlam
                try:
                    Rt, Kt, st = self.residual(ut, t)
                    rt = self._merit(Rt, ut, lt)
                except InvertedElementError:
                    rt = np.inf
                if np.isfinite(rt) and (rt <= (1.0 - 1e-4 * alpha) * res or rt <= max(opts.atol, opts.rtol * st)):
                    accepted = True
                    break
                alpha *= 0.5
            self.stats["newton_iterations"] += 1
            if opts.verbose:
                print(f"    it {it:2d}  |R| {res:.3e} -> {rt:.3e}  alpha {alpha:.3g}")
            if not accepted:
                return u, lam, False, it, res
            u, lam, R, K, scale, res = ut, lt, Rt, Kt, st, rt
        tol = max(opts.atol, opts.rtol * scale)
        return u, lam, res <= tol, opts.max_iter, res

    def commit(self, u: np.ndarray, t: float) -> None:
        for c in self.contacts:
            c.commit(u, t)

    def solve_path(self, t_targets, u0: np.ndarray | None = None, callback: Callable | None = None,
                   max_dt: float | None = None):
        """March through the load factors ``t_targets`` (increasing), cutting steps on failure.

        ``callback(t, u, problem)`` is called after every converged *target* (and its return
        value collected). Intermediate states from step cutting are converged too but not
        reported. Returns ``(u, list_of_callback_results, ok)``.
        """
        u = np.zeros(self.solid.n_dof) if u0 is None else np.array(u0, float)
        t_prev = 0.0
        out = []
        u_prev = u.copy()
        for tt in t_targets:
            t_cur = t_prev
            dt = tt - t_prev if max_dt is None else min(tt - t_prev, max_dt)
            cuts = 0
            while t_cur < tt - 1e-14:
                t_try = min(tt, t_cur + dt)
                # linear extrapolation of the predictor from the last two converged states
                u_guess = u.copy()
                if t_cur > 0 and (t_cur - t_prev_state) > 0:
                    u_guess = u + (u - u_prev) * (t_try - t_cur) / (t_cur - t_prev_state)
                u_new, lam_new, ok, nit, res = self.newton(u_guess, t_try)
                if not ok and t_cur > 0:  # retry without the extrapolated predictor
                    u_new, lam_new, ok, nit, res = self.newton(u, t_try)
                if self.options.verbose:
                    print(f"  t = {t_try:.4f}  {'ok' if ok else 'FAILED'}  ({nit} it, |R| {res:.2e})")
                if ok:
                    u_prev, t_prev_state = u, t_cur
                    u, self.lam, t_cur = u_new, lam_new, t_try
                    self.commit(u, t_cur)
                    if max_dt is not None:
                        dt = min(max_dt, 1.5 * dt)
                else:
                    cuts += 1
                    self.stats["cuts"] += 1
                    if cuts > self.options.max_cuts:
                        return u, out, False
                    dt *= 0.5
                if t_cur == 0.0:
                    t_prev_state = 0.0
            t_prev = tt
            if callback is not None:
                out.append(callback(tt, u, self))
        return u, out, True
