"""Goal-oriented (dual-weighted residual) error estimate of a reduced state for the grasp outputs.

Outputs (quantities of interest)
--------------------------------
For every rigid plate ``k`` of a :class:`src.nonlinear.contact.PenaltyContact` (evaluated on all
outer faces, :func:`plate_outputs`):

* grip force ``P_k = Σ_qp p dA`` (normal force of the plate on the object; ``p = ε_N ⟨-g⟩``; it
  equals ``n_k · F_k`` because the friction traction is tangential),
* centre of pressure ``c_k = (M_k / P_k - x_p(t)) · (t_1, t_2)`` with ``M_k = Σ_qp p x dA`` (2 in-plane
  coordinates in the tangent frame ``t_1, t_2`` of the plate, relative to the plate point ``x_p``).

Their derivatives with respect to the nodal displacements are exact for the penalty law (piecewise
smooth: the active set of quadrature points is the one of the evaluation state).

Estimate (dual-weighted residual)
---------------------------------
The full equilibrium is ``R(u) + Cᵀλ = 0, C u = 0`` (:class:`src.nonlinear.static.StaticProblem`).
For a reduced state ``u_r`` (with the same committed friction anchors as the full step) the error
``e = u - u_r`` satisfies, by one Newton linearisation at ``u_r``,

    [K  Cᵀ] [e ]   [-R(u_r)]
    [C  0 ] [δλ] = [   0   ],      K = ∂R/∂u,

and the output error is ``J(u) - J(u_r) = J'(u_r) e + O(‖e‖²)``. With the dual (adjoint) solution
``[K Cᵀ; C 0]ᵀ [z; μ] = [J'(u_r)ᵀ; 0]`` this is the dual-weighted residual
``J'(u_r) e = -zᵀ R(u_r)`` (Becker & Rannacher 2001, Acta Numerica 10, 1-102; for POD reduced models
Meyer & Matthies 2003, Comput Mech 31, 179-191). The term ``Cᵀλ`` drops out (``C z = 0``), so any
multiplier estimate gives the same number. Both forms give the same number for the same operator;
here the primal form is used (one solve for all 3 outputs of every plate instead of one dual solve
per output): ``Δ̂J = J'(u_r) K_*⁻¹ (-R(u_r))``. What makes it cheap is the operator ``K_*``:

* ``mode='stale'``: ``K_*`` = the full tangent factorised in the last Newton iteration of the last
  full-model call (kept by :class:`src.nonlinear.static.StaticProblem` with ``keep_factor``), reused
  until the next call. Cost per reduced step: one forward / backward substitution with the stored
  LU and the output gradients (one contact evaluation). First-order accurate only: the operator is
  not the tangent at ``u_r`` (different deformation, different contact set).
* ``mode='current'``: ``K_* = K(u_r)``, the tangent at the reduced state, assembled (no
  factorisation) and solved by GMRES (residual below 1e-6 of the right-hand side or below the full
  Newton tolerance, whichever is larger; at most 30 iterations, no restart)
  preconditioned with the stored LU. Then ``Δ̂J`` is the output change of one exact Newton step
  from ``u_r``, and ``J(u) - J(u_r) - Δ̂J = O(‖e‖²)`` (the property tested in
  tests/test_adaptive_rom.py). Cost: one tangent assembly plus a few GMRES iterations (one sparse
  matrix-vector product and one LU substitution each). If GMRES does not converge, the stored LU is
  too far from ``K(u_r)``: ``K(u_r)`` is factorised (one Newton iteration's cost), used, and kept as
  the new stored operator.
* ``mode='exact'``: factorise ``K(u_r)`` (tests and diagnostics only; a full Newton iteration's cost).

This is an estimate, not a bound: the neglected term is quadratic in the error, and the penalty
contact law is only piecewise smooth (points entering or leaving contact between ``u_r`` and ``u``
are not in the linearisation). Its quality is measured (effectivity, failure rate) by
scripts/mechanics/validate_goal_oriented_rom.py.
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .contact import PenaltyContact
from .scenarios import orthonormal_tangents
from .solid import InvertedElementError
from .static import BorderedFactor, StaticProblem


# --------------------------------------------------------------------------- #
# outputs and their derivatives
# --------------------------------------------------------------------------- #
def plate_outputs(contact: PenaltyContact, u: np.ndarray, t: float, gradients: bool = True) -> dict:
    """Grip force and centre of pressure of every plate at the global displacement ``u`` (3N,).

    Returns ``{"P": (k,), "cop": (k, 2), "area": (k,), "radius": (k,), "dP": (k, 3N), "dcop": (k, 2, 3N)}``
    (gradients only with ``gradients``); ``radius = sqrt(A / π)`` of the contact area ``A`` (reference
    area of the active quadrature points), the scale of the centre-of-pressure tolerance.
    """
    u = np.asarray(u, float).reshape(-1, 3)
    ul = u[contact.node_ids]
    xf = contact.X[contact.tris_local] + ul[contact.tris_local]
    xq = np.einsum("qa,fai->fqi", contact.N, xf)
    w = contact.dA
    n_glob = 3 * contact.n_global_nodes
    ld = contact.local_dofs
    nk = len(contact.planes)
    out = {"P": np.zeros(nk), "cop": np.zeros((nk, 2)), "area": np.zeros(nk), "radius": np.zeros(nk)}
    if gradients:
        out["dP"] = np.zeros((nk, n_glob))
        out["dcop"] = np.zeros((nk, 2, n_glob))

    def scatter(d):  # per-quadrature-point row vectors (F, Q, 3) -> global gradient (3N,)
        g = np.einsum("qa,fqi->fai", contact.N, d)
        gl = np.bincount(contact.tris_local.reshape(-1).repeat(3) * 3 + np.tile(np.arange(3), 6 * contact.n_faces),
                         weights=g.reshape(-1), minlength=3 * contact.n_local)
        full = np.zeros(n_glob)
        full[ld] = gl
        return full

    for k, plane in enumerate(contact.planes):
        n = plane.normal
        t1, t2 = orthonormal_tangents(n)
        g = (xq - plane.position(t)) @ n
        act = g < 0.0
        p = np.where(act, -contact.eps_n * g, 0.0)
        P = float(np.sum(w * p))
        M = np.einsum("fq,fqi->i", w * p, xq)
        out["P"][k] = P
        out["area"][k] = float(w[act].sum())
        out["radius"][k] = float(np.sqrt(out["area"][k] / np.pi))
        if P <= 0.0:
            continue
        c3 = M / P - plane.position(t)
        out["cop"][k] = [c3 @ t1, c3 @ t2]
        if not gradients:
            continue
        dpdx = np.where(act[..., None], -contact.eps_n * n, 0.0)  # ∂p/∂x at each point (F, Q, 3)
        dP = w[..., None] * dpdx
        out["dP"][k] = scatter(dP)
        for j, tj in enumerate((t1, t2)):
            # ∂(t_j·M)/∂x = w (p t_j + (t_j·x) ∂p/∂x);  ∂c_j = (∂(t_j·M) - (t_j·M/P) ∂P) / P
            dM = w[..., None] * (p[..., None] * tj + (xq @ tj)[..., None] * dpdx)
            out["dcop"][k, j] = scatter((dM - (M @ tj / P) * dP) / P)
    return out


# --------------------------------------------------------------------------- #
# estimator
# --------------------------------------------------------------------------- #
class GoalOrientedEstimator:
    """Dual-weighted residual estimate of the grip-force and centre-of-pressure errors of a reduced state.

    Parameters
    ----------
    problem : the full :class:`StaticProblem` (its contacts and constraints define ``R`` and ``K``)
    contact : the full-surface :class:`PenaltyContact` whose plates define the outputs
    force_tol : accepted relative grip-force error (default 0.02, reason in quasi_static_nonlinear.md:
                a quarter of the ±8 % band of the grasp force controller, GraspSettings.force_tol)
    cop_tol : accepted centre-of-pressure error as a fraction of the contact patch radius
    mode : 'stale' | 'current' | 'exact' (see the module docstring)
    rule : 'max' (default): decide on the larger of the linear DWR estimate and the output change to
           the corrected state ``u + e``; 'lin': on the linear DWR estimate alone (see
           quasi_static_nonlinear.md for what each did on the validation runs)
    """

    def __init__(self, problem: StaticProblem, contact: PenaltyContact, force_tol: float = 0.02, cop_tol: float = 0.02,
                 mode: str = "current", gmres_rtol: float = 1e-6, gmres_maxiter: int = 30, rule: str = "max"):
        if mode not in ("stale", "current", "exact"):
            raise ValueError(mode)
        if rule not in ("max", "lin"):
            raise ValueError(rule)
        self.rule = rule  # 'max': larger of the linear DWR and the corrected-state estimate; 'lin': DWR alone
        self.problem = problem
        self.contact = contact
        self.force_tol = float(force_tol)
        self.cop_tol = float(cop_tol)
        self.mode = mode
        self.gmres_rtol = float(gmres_rtol)
        self.gmres_maxiter = int(gmres_maxiter)
        self.free = problem.free
        self.Cf = None if problem.C is None else problem.C[:, problem.free]
        self.factor: BorderedFactor | None = None
        self.factor_state = None
        problem.keep_factor = True
        self.stats = {"calls": 0, "time_s": 0.0, "time_tangent_s": 0.0, "time_solve_s": 0.0, "gmres_iterations": 0,
                      "gmres_failures": 0, "factorizations": 0, "time_factor_s": 0.0}

    # ------------------------------------------------------------ dual operator
    def factorise_at(self, u: np.ndarray, t: float) -> None:
        """Assemble and factorise the full tangent at ``u`` (the set-up operator, before any full call)."""
        t0 = time.perf_counter()
        self.factor = self._factor(u, t)
        self.factor_state = (np.array(u, float), float(t))
        self.stats["factorizations"] += 1
        self.stats["time_factor_s"] += time.perf_counter() - t0

    def _factor(self, u, t) -> BorderedFactor:
        pb = self.problem
        _, K, _ = pb.residual(u, t, tangent=True)
        f = self.free
        return BorderedFactor(K[f][:, f], self.Cf, pb._pins() if self.Cf is not None else None, symmetric=not pb.frictional)

    def update_from_problem(self) -> bool:
        """Take the factorisation of the last Newton iteration of the full problem (after a full call)."""
        pb = self.problem
        if pb.last_factor is None:
            return False
        self.factor, self.factor_state = pb.last_factor, pb.last_factor_state
        return True

    # ------------------------------------------------------------ linearised error
    def _correction(self, u: np.ndarray, t: float, R_free: np.ndarray) -> tuple[np.ndarray, dict]:
        """``e_f`` with ``[K_* Cᵀ; C 0] [e; δλ] = [-R; 0]`` on the free DOFs."""
        info = {"gmres_iterations": 0, "gmres_converged": True}
        nf = len(self.free)
        c = 0 if self.Cf is None else self.Cf.shape[0]
        rhs = -np.asarray(R_free, float)
        if self.mode == "exact":
            t0 = time.perf_counter()
            fac = self._factor(u, t)
            self.stats["factorizations"] += 1
            self.stats["time_factor_s"] += time.perf_counter() - t0
            return fac.solve(rhs, None if c == 0 else np.zeros(c))[:nf], info
        if self.factor is None:  # no full call yet: factorise once at the first state estimated (set-up cost)
            self.factorise_at(u, t)
        if self.mode == "stale":
            t0 = time.perf_counter()
            e = self.factor.solve(rhs, None if c == 0 else np.zeros(c))[:nf]
            self.stats["time_solve_s"] += time.perf_counter() - t0
            return e, info
        # current: GMRES on the bordered tangent at u, preconditioned by the stale factorisation
        t0 = time.perf_counter()
        _, K, scale = self.problem.residual(u, t, tangent=True)
        f = self.free
        Kff = K[f][:, f].tocsr()
        # absolute floor: a residual below the full Newton tolerance (rtol times the force scale) is
        # converged for the full model too; without it a reduced state at equilibrium to round-off
        # (relative GMRES target on a near-zero right-hand side) would never meet the relative test
        atol = self.problem.options.rtol * scale
        t1 = time.perf_counter()
        self.stats["time_tangent_s"] += t1 - t0
        Cf = self.Cf

        def mv(v):
            x = v[:nf]
            if c == 0:
                return Kff @ x
            return np.concatenate([Kff @ x + Cf.T @ v[nf:], Cf @ x])

        def pc(v):
            return self.factor.solve(v[:nf], None if c == 0 else v[nf:])

        A = spla.LinearOperator((nf + c, nf + c), matvec=mv, dtype=float)
        Mp = spla.LinearOperator((nf + c, nf + c), matvec=pc, dtype=float)
        b = np.concatenate([rhs, np.zeros(c)])
        x0 = pc(b)
        count = [0]

        def cb(_):
            count[0] += 1

        # GMRES cycles (SciPy tests the preconditioned residual inside a cycle and the true one at its
        # end): restart from the last iterate until the true residual meets the test or the total of
        # inner iterations reaches gmres_maxiter
        x, flag = x0, 1
        target = max(self.gmres_rtol * np.linalg.norm(b), atol)
        while count[0] < self.gmres_maxiter:
            if np.linalg.norm(mv(x) - b) <= target:
                flag = 0
                break
            n0 = count[0]
            x, _ = spla.gmres(A, b, x0=x, M=Mp, rtol=self.gmres_rtol, atol=atol, restart=self.gmres_maxiter - count[0],
                              maxiter=1, callback=cb, callback_type="pr_norm")
            if count[0] == n0:  # no progress possible (breakdown)
                break
        if flag != 0 and np.linalg.norm(mv(x) - b) <= target:
            flag = 0
        info["gmres_iterations"] = count[0]
        info["gmres_rel_residual"] = float(np.linalg.norm(mv(x) - b) / max(np.linalg.norm(b), 1e-300))
        self.stats["gmres_iterations"] += count[0]
        self.stats["time_solve_s"] += time.perf_counter() - t1
        if flag != 0:
            # the stored factorisation is too far from K(u) to precondition it: factorise K(u)
            # (the cost of one full Newton iteration) and keep it as the new operator
            self.stats["gmres_failures"] += 1
            t2 = time.perf_counter()
            pb = self.problem
            self.factor = BorderedFactor(Kff, Cf, pb._pins() if Cf is not None else None, symmetric=not pb.frictional)
            self.factor_state = (np.array(u, float), float(t))
            self.stats["factorizations"] += 1
            self.stats["time_factor_s"] += time.perf_counter() - t2
            x = self.factor.solve(rhs, None if c == 0 else np.zeros(c))
            info["refactorised"] = True
            info["gmres_rel_residual"] = float(np.linalg.norm(mv(x) - b) / max(np.linalg.norm(b), 1e-300))
        info["gmres_converged"] = True
        return x[:nf], info

    def estimate(self, u: np.ndarray, t: float, R_free: np.ndarray | None = None) -> dict:
        """Estimated output errors ``J(u_full) - J(u)`` and the accept decision.

        ``R_free`` is the full residual on the free DOFs at ``u`` (any multiplier term; recomputed if None).
        Returns the outputs at ``u``, the linear (DWR) estimates ``dP = J'e``, ``dcop`` and the output
        change to the corrected state ``u + e`` (``dP_nl = P(u + e) - P(u)``, ``dcop_nl``; the same
        quantity to first order, but it sees quadrature points that enter or leave contact, which the
        linearisation at ``u`` cannot). Relative measures (max over the plates):
        ``force_est_lin = |dP_k| / |P_k|``, ``cop_est_lin = |dc_k| / a_k`` and the same for ``_nl``.
        The decision uses the larger of the two (``force_est``, ``cop_est``): where they differ the
        linear error model is outside its range and the larger value is the cautious one.
        """
        t0 = time.perf_counter()
        if R_free is None:
            R, _, _ = self.problem.residual(u, t, tangent=False)
            R_free = R[self.free]
        out = plate_outputs(self.contact, u, t, gradients=True)
        try:
            e_f, sinfo = self._correction(u, t, R_free)
        except InvertedElementError:
            e_f, sinfo = None, {"gmres_converged": False, "inverted": True}
        res = {"P": out["P"], "cop": out["cop"], "radius": out["radius"], **sinfo}
        if e_f is None or not np.all(np.isfinite(e_f)):
            res.update({"accept": False, "force_est": np.inf, "cop_est": np.inf, "valid": False})
        else:
            f = self.free
            dP = out["dP"][:, f] @ e_f
            dc = np.einsum("kjn,n->kj", out["dcop"][:, :, f], e_f)
            e = np.zeros(self.problem.solid.n_dof)
            e[f] = e_f
            oc = plate_outputs(self.contact, u + e, t, gradients=False)
            loaded = out["P"] > 0
            Pabs = np.where(loaded, np.abs(out["P"]), 1.0)
            rad = np.where(out["radius"] > 0, out["radius"], 1.0)
            dP_nl = oc["P"] - out["P"]
            dc_nl = oc["cop"] - out["cop"]
            fl, fn = np.abs(dP) / Pabs, np.abs(dP_nl) / Pabs
            cl, cn = np.linalg.norm(dc, axis=1) / rad, np.linalg.norm(dc_nl, axis=1) / rad
            # a plate without contact at u: the error is zero if the corrected state has none either,
            # otherwise the relative error is unbounded (the reduced state misses a contact)
            miss = (~loaded) & (oc["P"] > 0)
            for a in (fl, fn, cl, cn):
                a[~loaded] = 0.0
                a[miss] = np.inf
            res.update({"dP": dP, "dcop": dc, "dP_nl": dP_nl, "dcop_nl": dc_nl, "P_corr": oc["P"], "cop_corr": oc["cop"],
                        "force_est_lin": float(fl.max()), "force_est_nl": float(fn.max()),
                        "cop_est_lin": float(cl.max()), "cop_est_nl": float(cn.max()),
                        "force_est": float(np.maximum(fl, fn).max()), "cop_est": float(np.maximum(cl, cn).max()),
                        "e_norm_rel": float(np.linalg.norm(e_f) / max(np.linalg.norm(np.asarray(u)[f]), 1e-300)),
                        "valid": bool(sinfo.get("gmres_converged", True))})
            fe_d, ce_d = ((res["force_est"], res["cop_est"]) if self.rule == "max" else (res["force_est_lin"], res["cop_est_lin"]))
            res["accept"] = bool(res["valid"] and fe_d <= self.force_tol and ce_d <= self.cop_tol)
        dt = time.perf_counter() - t0
        res["time_s"] = dt
        self.stats["calls"] += 1
        self.stats["time_s"] += dt
        return res
