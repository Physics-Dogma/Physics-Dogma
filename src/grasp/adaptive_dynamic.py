"""Self-verifying reduced model of the implicit-dynamics FEM objects (:class:`~src.grasp.fem_dynamic.DynamicFEMObject`).

Every control step of the reduced model (ROM) is checked against the equations of the full model (FOM); a step that
fails the check is solved again by the FOM from the full state consistent with the reduced state, the FOM state
enriches the basis and the ROM continues from it. The examples that use it: linear_fem / nonlinear_fem (grasp ROMs:
CMS-POD, POD + ECSW, substructured POD), tennis_ball (POD of impact runs) and the drone delivery parcel (CMS-POD).

Time integrator (identical in ROM and FOM)
------------------------------------------
Both models are the same :class:`DynamicFEMObject` code: backward Euler substeps, generalized-alpha substeps during
impacts (Chung & Hulbert 1993, ``rho_inf``), the same substep rules (impact control on the dyadic ladder
``dt 2^-k``, rotation limit of the floating frame), the same Rayleigh damping ``C = alpha M + beta(h) K``
(``beta = h / 2``), the same contact law and history (:mod:`src.nonlinear.face_contact`), the same floating body
frame. The ROM is its Galerkin projection on ``u = B z``, ``B = [R6, Phi]`` (``Phi`` mass-orthonormal and
mass-orthogonal to the rigid modes ``R6``, projection ``z = (B^T M B)^-1 B^T M u``). The nonlinear FOM is expressed in
the ROM's body frame of the control step (an exact rigid change of coordinates for the Total Lagrangian solid; the
frame stands still within the step).

Check of a substep (:meth:`AdaptiveDynamicROM.check_substep`)
-------------------------------------------------------------
The substep solves ``R(D) = c_m M D + ... + f_int(x0 + c_e D) - f_c(x0 + c_e D) - b = 0`` for the increment ``D``.
The full residual ``r = R_FOM(B D_r)`` is evaluated at the lifted ROM substep (start state ``B x0``, ``B v0``,
``B a0``; contact with the ROM's committed history and the target face poses of the step, both in the body frame of
the step start; all elements). ``B^T r = 0`` (Galerkin), so ``r`` is what the basis (and, nonlinear, the ECSW
quadrature) cannot represent. The operator ``A`` of the check is the FOM's own factorised substep operator (shared,
not factorised twice).

Linear models: energy-norm bound. With ``A = c_m M + (beta c_V + c_e) K`` (SPD: lumped ``M > 0``, ``K >= 0``) the FOM
substep from the same start state solves ``A D - c_e-scaled f_c(x0 + c_e D) = b``. If ``-f_c`` is monotone (convex
penalty energy: frictionless points on the flat part of a face, no velocity-dependent normal damping), the error
``e = D_r - D_FOM`` satisfies ``(A + K_s) e = r`` with the secant contact stiffness ``K_s >= 0`` whatever the active
sets of the two states, so

    ||e||_A <= ||e||_{A + K_s} <= ||r||_{A^-1} =: eta_E                       (energy norm of the substep)

(the coercive-operator bound of the reduced-basis literature, Rozza, Huynh & Patera 2008, Arch. Comput. Methods
Eng. 15, 229-275, with the exact Riesz representer, extended to a monotone nonlinearity). ``eta_E`` is evaluated
exactly without forming ``r`` (offline / online decomposition, :meth:`_dual_norm`).

Energy output bound (kept for comparison, ``bound_F_energy``): the normal force of face ``k`` is
``F_k = sum_p eps_k dA_p <-g_p>``; by Cauchy-Schwarz ``|dF_k| <= sqrt(k_k) eta_E / sqrt(c_e)``, ``k_k`` the summed
normal penalty stiffness of every point within ``CANDIDATE_MARGIN`` element sizes of face ``k``.

Certified-point output bound (``bound_F_goal``, ``decision="goal"``; :meth:`_goal`)
--------------------------------------------------------------------------------
Derivation (in the spirit of the primal-dual output bounds of Grepl & Patera 2005, M2AN 39, 157-181, and of the
reduced-basis bounds for variational inequalities of Haasdonk, Salomon & Wohlmuth 2012, SINUM 50, 2656-2676; my own
derivation for this penalty law, checked numerically in ``tests/test_adaptive_dynamic.py``). Backward Euler
(``c_e = 1``), linear solid, monotone contact (frictionless, no damping, flat part of the faces). Per quadrature
point ``p`` of face ``k`` (stiffness ``k_p = eps_k dA_p``, normal ``n``, point displacement ``N_p x``, gap
``g_p = n^T (N_p x) - c``, ``w_p = N_p^T n``) the secant slope of ``<-g>`` between the two states is ``s_p in [0, 1]``,
so ``(A + K_s) e = r`` with ``K_s = sum_p k_p s_p w_p w_p^T``.

1. Certification. ``|w_p^T e| <= ||e||_A ||w_p||_{A^-1} <= R ||w_p||_{A^-1}`` for any valid radius ``R >= ||e||_A``
   (first ``R = eta_E``). A point with ROM penetration ``-g_p > R ||w_p||_{A^-1}`` (and inside the flat part of the
   face by more than ``R sqrt(trace(N_p^T A^-1 N_p))``, and above the depth cut by the same margin) is active in both
   states: ``s_p = 1`` exactly (set ``C1``); one with ``g_p > R ||w_p||_{A^-1}`` (or outside the face by that margin)
   is inactive in both: ``s_p = 0``. The rest is uncertain (set ``U``). Points away from every face by more than the
   candidate margin are certified inactive by ``|N_p^T e| <= R sum_a |N_a| sqrt(tr (A^-1)_aa)`` (:meth:`_far_ok`).
2. Sharper energy norm. With ``K1 = sum_{C1} k_p w_p w_p^T`` (known) and ``K_U = sum_U k_p s_p w_p w_p^T >= 0``,
   ``A + K_s = A + K1 + K_U >= A + K1``, hence ``||e||_{A + K1} <= ||e||_{A + K_s} <= ||r||_{(A + K1)^-1} =: R1``.
   ``R1`` is computed exactly by the Woodbury identity from the cached data (``(A + E K E^T)^-1 = A^-1 - A^-1 E Z
   E^T A^-1``, ``Z = (I + K W)^-1 K``, ``W = E^T A^-1 E`` on the contact DOFs). ``R1 <= eta_E``, and step 1 is
   repeated once with ``R = R1`` (more points certified).
3. One-step adjoint. The output error is ``dF_k = l1^T e + l_U^T e`` with ``l1 = -sum_{C1 cap k} k_p w_p`` and
   ``l_U = -sum_{U cap k} k_p s_p w_p``. With ``psi1 = (A + K1)^-1 l1``:
   ``l1^T e = psi1^T (A + K1) e = psi1^T r - psi1^T K_U e`` and ``|psi1^T K_U e| <= ||psi1||_{K3} ||e||_{K_U}``,
   ``K3 = sum_U k_p w_p w_p^T >= K_U``; ``|l_U^T e| <= sqrt(k3_k) ||e||_{K_U}``, ``k3_k = sum_{U cap k} k_p``
   (Cauchy-Schwarz over the uncertain points of face ``k``). With ``||e||_{K_U} <= ||e||_{A + K_s} <= R1``:

       |dF_k - psi1^T r| <= (||psi1||_{K3} + sqrt(k3_k)) R1,
       |F_k,ROM - F_k,FOM| <= |psi1^T r| + (||psi1||_{K3} + sqrt(k3_k)) R1 =: bound_F,k.

   ``psi1^T r`` is evaluated exactly (not estimated): ``l1^T (I - W Z) t``, ``t = E^T A^-1 r``. When every point near
   the face is certified (``U`` empty) the bound is the exact output error of the substep.

It is a bound only under the conditions above (``rigorous`` in the record: backward Euler, frictionless faces with
candidate points, no Hunt-Crossley damping, no uncertain point that can reach the rounded edge band or the depth
cut, far points certified). Otherwise the same formula with ``K1`` the ROM's contact tangent of the certified points
(normal penalty, and the stick spring ``eps_T (1 + tau_T / h) P_T`` of sticking points) and ``K3`` including the
tangential spring of the uncertain and slipping points is an estimate (Coulomb friction is non-associated; the
generalized-alpha substeps evaluate the contact at ``x0 + c_e D`` and the output at the end of the substep).
Tangential force and moment about the centre of mass of each face (``wrench``) are estimated with the same adjoint
machinery (linearised lever arm), labelled estimates. Measured (README, revision 2): with the stiff penalty the
penetrations (1e-5 m) are far below the radius ``R ||w_p||_{A^-1}``, so hardly any point is certified and this bound
is about as pessimistic as the energy bound (effectivity 70 to 500). It is kept as the rigorous reference.

Linearised error and active-set certificate (the decision quantity, ``decision="linearised"``; :meth:`_linearised`)
------------------------------------------------------------------------------------------------------------------
The FOM substep from the ROM's start state is a nonlinear problem only in the contact DOFs (linear solid). With the
contact tangent of the ROM state, ``e = (A + c_e K_c)^-1 r`` is one Newton step of the FOM from the lifted ROM state;
it is computed in the contact-DOF subspace by the Woodbury identity from the cached ``W = A^-1`` on the contact DOFs
(no solve with the full operator), and the output errors follow as ``F_ROM - F_FOM`` of the contact forces at
``x_ROM`` and ``x_ROM - e``. A primal-dual active-set iteration (predicted contact on / off, cone of the sticking
points, repeat until no point changes; Hintermueller, Ito & Kunisch 2002, SIAM J. Optim. 13, 865-888) makes it the
exact FOM solution of the substep when the law is piecewise linear there (``solves_fom``: no slip, no Hunt-Crossley
damping, active points on the flat part of their face, backward Euler, linear solid, far points certified); otherwise
it is a first-order estimate. A step is accepted on it only when the iteration converged (``consistent``). This is the
grip-force error of the step itself, not a bound; its effectivity on the monitor runs is in the README.

Nonlinear models: the same quantities with ``A`` the FOM's factorised reference operator (tangent at its last
refactorisation), an estimator, not a bound.

Global error: the local bounds control the defect of every step relative to the FOM step from the ROM's own start
state. For backward Euler on the linear contact-free problem the FOM step map is non-expansive in the energy norm
``||(e_u, e_v)||^2 = e_v^T M e_v + e_u^T K e_u``, and the global error after n steps is bounded by
``sum_k ||r_k||_{A_k^-1}`` (Haasdonk & Ohlberger 2011, Math. Comput. Model. Dyn. Syst. 17, 145-161, Prop. 1 with
stability constant 1; derivation in the README). That sum is reported (``global_bound``); with contact or
generalized-alpha substeps it is not a bound. The check runs at every step (no step is skipped or accepted without
it); the trigger quantities of the record (active-set change, slip fraction, ``|Ft| / (mu Fn)``, approach speed,
specific force of the body) are recorded for the analysis only.

Decision and threshold
----------------------
A control step is accepted if every substep has ``max_k |dF_k| <= tol_F`` on a consistent active set
(``decision="linearised"``; ``"goal"``: ``max_k bound_F_goal,k <= tol_F``), ``tol_F = force_tol_rel * force_ref``.
Default ``force_tol_rel = 0.02`` of the grip target (``force_ref``, set by the scene): the grasp controller holds
the force in a +-8 % band (``GraspSettings.force_tol``) and enters it at 4 %, so with a model error of 2 % a force
the controller regards as inside the band is truly within 6 %, still inside the 8 % band. ``decision = "energy"``
uses the energy output bound instead (the rule of revision 1).

Fallback (:meth:`AdaptiveDynamicROM._fallback`): the FOM solves the whole control step (its own substeps) from
``u = B z0``, ``v = B v0``, ``a = B a0`` (all three: the generalized-alpha substeps need the acceleration), the same
frame, the same contact history (anchors, stick / slip states, damping history, committed and target face poses,
face selection: :meth:`FaceContact.snapshot` / ``restore``, both models share the surface and its quadrature
points) and the same impact-control state. After the step the FOM's contact history and impact-control state go
back to the ROM; the deformation parts (rigid part and offline basis removed M-orthogonally, twice) of the FOM's
``u``, ``v``, ``a`` are appended to the basis as new mass-orthonormal directions (Gram-Schmidt in the M product,
twice; the same span as the Brand rank-one update without truncation, but the old directions stay as they are, so
every reduced operator and the dual-norm data are updated by bordering, :meth:`_set_basis`, :meth:`_dual_data`),
and ``z``, ``v_r``, ``a_r`` are the M-orthogonal projections of the FOM state (exact while the cap is not reached).
"""

from __future__ import annotations

import copy
import time
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial.transform import Rotation

from ..nonlinear.solid import InvertedElementError
from .object_physics import PhysicsStepError

FORCE_TOL_REL = 0.02       # accepted grip-force error of a step, fraction of force_ref (module docstring)
CANDIDATE_MARGIN = 2.0     # [element sizes] points within this distance of a face count as candidates of the
                           # output bound (the margin of the contact's own face selection, DynamicFEMObject.step)
R_MAX_LINEAR = 120         # largest deformation basis: r = 120 is the size of the production substructured linear
                           # ROM, which runs faster than real time (README "Reduced-order models")
R_MAX_NONLINEAR = 60       # the same for the nonlinear ROM (production substructured nonlinear r = 60)
ECSW_WINDOW = 40           # online training states of the ECSW update (most recent accepted / FOM states)
DUAL_CACHE_MAX = 6         # substep sizes whose operators and dual-norm data are kept (least recently used out)
COMPRESS_KEEP = 0.5        # a compression of the online basis keeps this fraction of the online cap (the newest
                           # FOM states), so the next compression is several fallbacks away (slack)
GOAL_STOP = 0.25           # Newton of the condensed check stops when the last output increment is below this fraction
                           # of the distance of the output error to the tolerance (superlinear convergence: the
                           # remaining correction is smaller than the last increment; factor 4 of margin)
AFTER_FALLBACK_STEPS = 5   # steps after a fallback labelled "after_fallback" in the records (statistics only)


@dataclass
class AdaptiveSettings:
    """Options of :class:`AdaptiveDynamicROM` (see the module docstring for the reasons of the defaults)."""

    force_tol_rel: float = FORCE_TOL_REL
    force_ref: float | None = None   # [N] reference force of the tolerance (None: the object's weight)
    r_max: int | None = None         # None: R_MAX_LINEAR / R_MAX_NONLINEAR
    adapt: bool = True               # False: monitor only (pure ROM with the check, for validation)
    output_faces: tuple | None = None  # rigid faces whose normal force is the output (None: every face except
                                     # "support": the grip forces of the pads, the floor force of the tennis ball)
    reference_local: bool = False    # validation: also solve every step with the FOM from the ROM's start state
                                     # (true local error of the outputs; costs a FOM step per step)
    decision: str = "linearised"     # "linearised": linearised output error on a consistent active set (default);
                                     # "goal": certified-point output bound; "energy": energy output bound
    wrench: bool = False             # also decide on the tangential force and the moment of each output face
                                     # and on the support release event (estimates, module docstring)
    as_max_iter: int = 8             # Newton iterations of the condensed FOM substep (1: one step with the ROM tangent)
    nl_dual_every: int = 10          # nonlinear models: the full dual norm (one back substitution) every this many
                                     # steps and at every trigger (contact set change, slip change, impact, after a
                                     # fallback); in between the adjoint output estimate psi^T r alone (estimate)
    compress: str = "window"         # online basis over its cap (r_max): "window" (rebuilt from the newest FOM
                                     # states, COMPRESS_KEEP of the cap; the default) or "pod" (mass-weighted POD of
                                     # all FOM snapshots back to the cap, the newest FOM state kept exactly;
                                     # :meth:`AdaptiveDynamicROM._enrich_pod`)
    verbose: bool = False


def _rotvec(R: np.ndarray) -> np.ndarray:
    return Rotation.from_matrix(R).as_rotvec()


class _Factor:
    """Own factorisation of the check operator (only when the FOM's factor cannot be shared: a native FOM built
    without the operator access of ``FullStepper``): native supernodal Cholesky, else SuperLU."""

    def __init__(self, A: sp.spmatrix, cand: np.ndarray) -> None:
        self.native = None
        try:
            from ..native_fem import enabled, native

            if enabled():
                Acsr = sp.csr_matrix(A)
                Acsr.sort_indices()
                self.native = native.LowRankOperator(Acsr.data, Acsr.indices.astype(np.int32),
                                                     Acsr.indptr.astype(np.int32), A.shape[0],
                                                     np.asarray(cand, np.int64))
        except Exception:  # pragma: no cover - native module missing or failing: SuperLU below
            self.native = None
        if self.native is None:
            self.lu = spla.splu(sp.csc_matrix(A), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                                options=dict(SymmetricMode=True))

    def solve_block(self, P: np.ndarray) -> np.ndarray:
        if self.native is not None:
            return np.asarray(self.native.solve_block(np.ascontiguousarray(P, float)))
        return self.lu.solve(np.asarray(P, float))

    def solve(self, b: np.ndarray) -> np.ndarray:
        return self.solve_block(np.asarray(b, float)[:, None])[:, 0]

    def release(self) -> None:
        pass


class _FomOperator:
    """The FOM's own factorised operator of a substep ``(h, scheme)``: ``A = c_m M + beta(h) c_V K0 + c_e K_ref``
    (linear: ``K_ref = K0 = K``), from the native ``FullStepper`` (its operator cache, keyed as here) or from the
    Python reference (:meth:`DynamicFEMObject._op`, ``FactorizedLowRank``)."""

    def __init__(self, fom, sch: dict) -> None:
        self.fom, self.sch = fom, dict(sch)
        self.h, self.ga = float(sch["h"]), bool(sch["ga"])

    def _stepper(self):
        nat = getattr(self.fom, "_native", None)
        return None if nat is None else nat.stepper

    def _py_op(self):
        fom = self.fom
        saved = fom._sch
        fom._sch = self.sch
        try:
            return fom._op(self.h)
        finally:
            fom._sch = saved

    def solve_block(self, P: np.ndarray) -> np.ndarray:
        st = self._stepper()
        if st is not None:
            return np.asarray(st.operator_solve_block(self.h, self.ga, np.ascontiguousarray(P, float)))
        return self._py_op().lu.solve(np.asarray(P, float))

    def solve(self, b: np.ndarray) -> np.ndarray:
        return self.solve_block(np.asarray(b, float)[:, None])[:, 0]

    def release(self) -> None:
        st = self._stepper()
        if st is not None:
            st.erase_operator(self.h, self.ga)
        else:
            self.fom._ops.pop((round(self.h, 15), self.ga), None)


class _InverseBlock:
    """Dense ``A^-1`` restricted to a growing set of contact DOFs (local numbering of the contact, rows of
    ``cand``), from columns of the operator computed once per DOF (capacity doubled when it grows)."""

    def __init__(self, fac, cand: np.ndarray, n: int, full: bool = False) -> None:
        self.fac, self.cand, self.n = fac, np.asarray(cand, np.int64), int(n)
        self.pos = -np.ones(self.cand.size, np.int64)
        self.dofs = np.zeros(0, np.int64)
        self.W = np.zeros((0, 0))
        self.full = bool(full)  # also keep the whole columns (n rows): (A^-1 r)_S = F_S^T r without a solve
        self.FT = np.zeros((0, self.n)) if full else None  # rows: columns of A^-1
        self.n_solves = 0

    def ensure(self, loc: np.ndarray) -> int:
        loc = np.unique(np.asarray(loc, np.int64))
        miss = loc[self.pos[loc] < 0]
        if not miss.size:
            return 0
        n0 = self.dofs.size
        alld = np.concatenate([self.dofs, miss])
        n1 = alld.size
        if n1 > self.W.shape[0]:
            cap = max(n1, 2 * self.W.shape[0], 256)
            Wn = np.zeros((cap, cap))
            Wn[:n0, :n0] = self.W[:n0, :n0]
            self.W = Wn
            if self.full:
                Fn = np.zeros((cap, self.n))
                Fn[:n0] = self.FT[:n0]
                self.FT = Fn
        n = self.n
        rows = self.cand[alld]
        for k0 in range(0, miss.size, 256):
            mk = miss[k0:k0 + 256]
            E = np.zeros((n, mk.size))
            E[self.cand[mk], np.arange(mk.size)] = 1.0
            Zf = self.fac.solve_block(E)
            Z = Zf[rows]  # (n1, mk)
            j = n0 + k0 + np.arange(mk.size)
            self.W[:n1, j] = Z
            self.W[j, :n1] = Z.T
            if self.full:
                self.FT[j] = Zf.T
        jj = np.arange(n0, n1)
        blk = self.W[np.ix_(jj, jj)]
        self.W[np.ix_(jj, jj)] = 0.5 * (blk + blk.T)  # symmetric to round-off
        self.pos[miss] = jj
        self.dofs = alld
        self.n_solves += int(miss.size)
        return int(miss.size)

    def block(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return self.W[np.ix_(self.pos[a], self.pos[b])]

    def apply_t(self, S: np.ndarray, r: np.ndarray) -> np.ndarray:
        """``(A^-1 r)`` on the contact DOFs ``S`` (local numbering, already ensured) from the whole columns."""
        y = self.FT[:self.dofs.size] @ r  # one pass over the stored columns
        return y[self.pos[S]]


class AdaptiveDynamicROM:
    """Check, fallback and basis update of a placed reduced :class:`DynamicFEMObject` ``rom`` (module docstring).

    ``fom`` is a placed full-order object of the same shape, material, mesh and dynamics options (made by the
    caller, :func:`make_full_order`)."""

    def __init__(self, rom, fom, settings: AdaptiveSettings | None = None) -> None:
        self.rom, self.fom = rom, fom
        self.s = settings or AdaptiveSettings()
        self.linear = rom.model == "linear"
        self.inside = False
        n = rom.solid.n_dof
        self.m3 = rom.m3
        if self.linear:
            self.K = rom.K.tocsr()
        else:  # FOM reference tangent (the damping operator K0 and the estimator's A)
            self.K = fom.K.tocsr()
        # offline basis (never truncated) and the online enrichment in its M-orthogonal complement
        self.R6 = rom.R6
        self.Phi0 = rom.Phi.copy()
        r_cap = self.s.r_max or (R_MAX_LINEAR if self.linear else R_MAX_NONLINEAR)
        self.r_online_max = max(0, int(r_cap) - self.Phi0.shape[1])
        self.online = np.zeros((n, 0))  # online directions (M-orthonormal, appended in order)
        self._window: list[list[np.ndarray]] = []
        self._dual: OrderedDict = OrderedDict()
        self._nref = int(getattr(fom, "n_refactor", 0))
        self._op_sig = None
        self._epoch = 0  # basis epoch: within an epoch the basis only grows by appended columns
        self._KB = (self.K @ rom.B) if self.linear else None
        self.cand_dofs = rom.contact.local_dofs
        self.ind_contact = _contact_copy(fom.contact)
        # rigorous far-point radius: |N_p^T e| <= ||e||_A max_p ||N_p||_M^-1 / sqrt(c_m) (A >= c_m M)
        c = self.ind_contact
        mloc = self.m3[self.cand_dofs[0::3]]
        self._far = float(np.sqrt(np.max(np.einsum("qa,fa->fq", c.N ** 2, 1.0 / mloc[c.tris_local]))))
        self.records: list[dict] = []
        self.global_bound = 0.0
        self.stats = {"steps": 0, "fom_calls": 0, "substeps_checked": 0, "exact_solves": 0, "check_s": 0.0,
                      "rom_s": 0.0, "fom_s": 0.0, "update_s": 0.0, "python_reruns": 0, "reference_s": 0.0}
        self.ecsw_states: list[np.ndarray] = []
        self.dim0 = n
        self._last_fallback = -10 ** 9
        self._prev_active = None
        self.L_ref = 0.5 * float(np.ptp(rom.X, axis=0).max())  # moment tolerance lever (module docstring)
        if self.s.compress not in ("window", "pod"):
            raise ValueError("compress must be 'window' or 'pod'")
        self._pod_hist = np.zeros((n, 0))  # compress="pod": compressed snapshot history (weighted directions)
        self._pod_new: list[np.ndarray] = []  # compress="pod": normalized snapshots since the last compression
        self.async_verifier = None  # asynchronous verification (src/grasp/async_verify.py), None: inline

    # ------------------------------------------------------------ operators
    def force_ref(self) -> float:
        if self.s.force_ref is not None:
            return float(self.s.force_ref)
        return float(self.rom.mass_total * np.linalg.norm(self.rom.gravity))

    def _sync_fom_dynamics(self) -> None:
        """A scene may change the control step (drone hand-off): the FOM follows, cached operators are dropped."""
        rom, fom = self.rom, self.fom
        if fom.dt != rom.dt or fom.beta != rom.beta:
            fom.dt, fom.beta, fom.beta_auto = rom.dt, rom.beta, rom.beta_auto
            fom._ops = {}
            if fom._native is not None:
                from ..native_fem.accelerate import accelerator

                fom._native = accelerator(fom)
            self._dual.clear()

    def _make_factor(self, sch: dict):
        fom = self.fom
        nat = getattr(fom, "_native", None)
        if nat is None or hasattr(nat.stepper, "operator_solve_block"):
            return _FomOperator(fom, sch)
        rom = self.rom  # pragma: no cover - native FOM built without the operator access: own factorisation
        c_m = sch["cI"] + rom.alpha * sch["cV"]
        Kref = self.K if self.linear else fom.K_ref
        A = sp.diags(c_m * self.m3) + (rom._beta(sch["h"]) * sch["cV"]) * self.K + sch["ce"] * Kref
        return _Factor(A, self.cand_dofs)

    def _entry(self, sch: dict) -> dict:
        """Cache entry of a substep size and scheme (operator, dual-norm data, inverse on the contact DOFs), LRU."""
        self._sync_fom_dynamics()
        nref = int(getattr(self.fom, "n_refactor", 0))
        if nref != self._nref:  # nonlinear FOM refactorised: its operators are new (A4)
            self._dual.clear()
            self._nref = nref
        key = (round(float(sch["h"]), 15), bool(sch["ga"]))
        dd = self._dual.get(key)
        if dd is None:
            fac = self._make_factor(sch)
            Wi = _InverseBlock(fac, self.cand_dofs, self.dim0, full=not self.linear)
            dd = {"fac": fac, "Winv": Wi, "nz": 0, "epoch": -1, "zcache": None}
            self._dual[key] = dd
            while len(self._dual) > DUAL_CACHE_MAX:
                _, old = self._dual.popitem(last=False)
                old["fac"].release()
        else:
            self._dual.move_to_end(key)
        return dd

    def _factor(self, sch: dict):
        return self._entry(sch)["fac"]

    # ------------------------------------------------------------ the check of one substep
    def check_substep(self, rec: dict) -> dict:
        """Energy-norm bound and output bounds of a recorded ROM substep (module docstring).

        Linear models: ``r = M B a_M + K B a_K - f_c`` with the reduced vectors ``a_M = abar + alpha vbar - e_T (g_b
        + F_d / m)`` (gravity and drag are mass-proportional translations, in the span of ``M B``) and
        ``a_K = beta vbar + x_e`` (the lifting is linear, so the kinematics are evaluated in reduced
        coordinates), and ``f_c`` lives on the contact DOFs. ``||r||^2_{A^-1}`` is then evaluated exactly without
        forming ``r``: ``c^T G c - 2 c^T H_L^T f_L + f_L^T W_LL f_L`` with ``P = [M B, K B]``, ``G = P^T A^-1 P``,
        ``H = (A^-1 P)`` on the contact DOFs and ``W_LL`` the block of ``A^-1`` of the contact DOFs that carry
        force (cached; the offline / online decomposition of the residual dual norm of the reduced-basis method,
        Rozza, Huynh & Patera 2008, Sect. 4.2, with the non-affine contact term on its few DOFs)."""
        t0 = time.perf_counter()
        rom = self.rom
        sch = rec["sch"]
        h, ce = sch["h"], sch["ce"]
        x0, v0, d = rec["x0"], rec["v0"], rec["D"]
        if sch["ga"]:
            a0 = rec["a0"]
            a1 = (d - h * v0 - h * h * (0.5 - sch["bet"]) * a0) / (sch["bet"] * h * h)
            v1 = v0 + h * ((1.0 - sch["gam"]) * a0 + sch["gam"] * a1)
            abar, vbar = (1.0 - sch["am"]) * a1 + sch["am"] * a0, (1.0 - sch["af"]) * v1 + sch["af"] * v0
        else:
            abar, vbar = (d - h * v0) / h ** 2, d / h
        xe = x0 + ce * d
        c = self.ind_contact
        self._sync_options(c)
        c.restore(rec["contact"])
        c.sel = None if rec["sel"] is None else np.array(rec["sel"])
        ul = rom.Bc @ xe
        fl, _, _ = c.evaluate_local(ul, ce * rec["tl"], False, h=ce * h)
        fl = np.asarray(fl, float).reshape(-1)
        info = c.last_info
        F_d = np.zeros(3)
        if rom.drag_coefficient > 0.0:
            vc = rom.drag_T @ v0
            sp_ = float(np.linalg.norm(vc))
            if sp_ > 0.0:
                F_d = -0.5 * rom.air_density * rom.drag_coefficient * rom.drag_area_for(vc) * sp_ * vc
        beta = rom._beta(h)
        if not self.linear:
            return self._check_nonlinear(rec, t0, x0, v0, d, abar, vbar, xe, fl, F_d, sch, ul, info)
        aM = abar + rom.alpha * vbar
        aM[:3] -= np.asarray(rec["gb"], float) + F_d / rom.mass_total
        aK = beta * vbar + xe
        cvec = np.concatenate([aM, aK])
        dd = self._dual_data(sch)
        eta, L = self._dual_norm(dd, cvec, fl)
        tS = lambda S: dd["H"][S] @ cvec - (dd["Winv"].block(S, L) @ fl[L] if L.size else 0.0)
        return self._finish_check(rec, t0, sch, eta, ul, info, dd, tS, xe, extra=self._load_pattern(fl))

    def _finish_check(self, rec, t0, sch, eta, ul, info, dd, tS, xe, extra=None) -> dict:
        """Energy output bound, goal-oriented output bound and the record of a checked substep."""
        rom, c = self.rom, self.ind_contact
        ce = sch["ce"]
        sel = c.sel
        xq = c._xq(c._as_local(ul), sel)
        kk = np.zeros(len(c.faces))
        for k in self._output_index(c):
            rows = c._rows(xq, k, ce * rec["tl"], CANDIDATE_MARGIN * rom.h)
            if rows.size:
                kk[k] = float(c.eps_n[k] * c.dA[rows if sel is None else sel[rows]].sum())
        tol_F = self.s.force_tol_rel * self.force_ref()
        n_slip = [int(x) for x in info.get("n_slip", [0])]
        n_act = [int(x) for x in info.get("n_active", [0])]
        damped = c.tangential_damping_time > 0 and sum(n_act) > 0
        bound_E = (np.sqrt(kk) * eta / np.sqrt(ce)).tolist() if eta is not None else [float("nan")] * len(kk)
        out = {"eta_E": float("nan") if eta is None else eta, "exact": eta is not None, "bound_F_energy": bound_E, "k_cand": kk.tolist(), "tol_F": tol_F,
               "n_active": int(sum(n_act)), "n_slip": int(sum(n_slip)), "n_active_f": n_act, "n_slip_f": n_slip,
               "monotone": bool(self.linear and sum(n_slip) == 0 and not damped and not sch["ga"]), "h": h_of(sch),
               "ga": bool(sch["ga"]), "inverted": False}
        out["force_f"] = [np.asarray(f, float).tolist() for f in info.get("force", [])]
        out["normal_f"] = [np.asarray(f, float).tolist() for f in info.get("normal", [])]
        if extra:
            out.update(extra)
        pts = self._points(rec, sch, ul)
        tl0 = time.perf_counter()
        lin = self._linearised(rec, sch, pts, dd, tS, eta)
        tg0 = time.perf_counter()
        go = self._goal(rec, sch, ul, eta, dd, tS, xe, pts) if self.s.decision in ("goal", "all") or \
            self.s.reference_local else {}
        out["lin_s"], out["goal_s"] = tg0 - tl0, time.perf_counter() - tg0
        out.update(go)
        out.update(lin)
        if self.s.decision == "energy":
            out["bound_F"] = bound_E
            ok = float(np.max(bound_E, initial=0.0)) <= tol_F
        elif self.s.decision == "goal":
            out["bound_F"] = go["bound_F_goal"]
            ok = float(np.max(out["bound_F"], initial=0.0)) <= tol_F
            if self.s.wrench:
                ok = ok and go["wrench_ok"]
        else:  # "linearised": the linearised output error, on a consistent active set only
            out["bound_F"] = lin["dF_lin"]
            ok = (bool(lin["consistent"]) or int(self.s.as_max_iter) <= 1) and \
                float(np.max(lin["dF_lin"], initial=0.0)) <= tol_F
            if self.s.wrench:
                ok = ok and max(lin["dFt_lin"], default=0.0) <= tol_F and max(lin["dM_lin"], default=0.0) <= tol_F * self.L_ref
        out["accept"] = bool(ok)
        return self._record_check(rec, t0, out=out)

    def _load_pattern(self, fl: np.ndarray) -> dict:
        """Trigger quantity (recorded only): part of the contact force outside the span of the training contact
        loads, ``||(I - Q_f Q_f^T) f_c|| / ||f_c||`` on the contact DOFs, also for the nodal force components along
        the jaw axis of the grasp frame (the pad normal: "normal") and across it ("tangential") separately."""
        Q = getattr(self.rom, "load_span", None)
        nf = float(np.linalg.norm(fl))
        if Q is None or nf <= 0.0:
            return {}
        res = lambda f: float(np.linalg.norm(f - Q @ (Q.T @ f)) / max(np.linalg.norm(f), 1e-300))
        out = {"rho_f": res(fl)}
        ax = getattr(self, "_jaw_axis", None)
        if ax is None:
            from .fem_object import MESH_TO_GRASP

            rom = self.rom
            ax = (rom.R_obj @ MESH_TO_GRASP[rom.shape].T)[:, 1] if hasattr(rom, "R_obj") and rom.shape in MESH_TO_GRASP \
                else np.array([0.0, 1.0, 0.0])
            self._jaw_axis = ax
        f3 = fl.reshape(-1, 3)
        fn = (f3 @ ax)[:, None] * ax[None, :]
        if np.linalg.norm(fn) > 0:
            out["rho_f_n"] = res(fn.reshape(-1))
        if np.linalg.norm(f3 - fn) > 0:
            out["rho_f_t"] = res((f3 - fn).reshape(-1))
        return out

    def _sync_options(self, c) -> None:
        """Contact parameters a scene may change after the placement (penalties, friction damping time) follow the
        ROM's contact in the check contact and the FOM."""
        rc = self.rom.contact
        c.eps_n, c.eps_t = rc.eps_n.copy(), rc.eps_t.copy()
        c.tangential_damping_time = rc.tangential_damping_time

    def _output_index(self, c) -> list:
        names = [f.name for f in c.targets]
        want = self.s.output_faces
        return [k for k, n in enumerate(names) if (n in want if want is not None else n != "support")]

    # ------------------------------------------------------------ dual norm (linear models)
    def _dual_data(self, sch: dict) -> dict:
        """``G = P^T A^-1 P`` and ``H = (A^-1 P)`` on the contact DOFs for the current basis (cache entry of the
        substep). Within a basis epoch the basis only grows by appended columns ``Delta``; then only
        ``Y_d = A^-1 [M Delta, K Delta]`` is solved and ``G`` is bordered: ``[[G, P^T Y_d], [Y_d^T P, P_d^T Y_d]]``
        (``P^T Y_d = Y^T P_d`` by the symmetry of ``A``)."""
        dd = self._entry(sch)
        B, m = self.rom.B, self.m3
        nz = B.shape[1]
        if dd["epoch"] != self._epoch or dd["nz"] > nz or dd["nz"] == 0:
            P = np.concatenate([m[:, None] * B, self._KB], axis=1)
            Y = dd["fac"].solve_block(P)
            dd.update({"G": P.T @ Y, "H": np.ascontiguousarray(Y[self.cand_dofs]), "nz": nz, "epoch": self._epoch})
            self.stats["exact_solves"] += 2 * nz
        elif dd["nz"] < nz:
            no = dd["nz"]
            nd = nz - no
            Dl = B[:, no:]
            Pd = np.concatenate([m[:, None] * Dl, self._KB[:, no:]], axis=1)
            Yd = dd["fac"].solve_block(Pd)
            Po = np.concatenate([m[:, None] * B[:, :no], self._KB[:, :no]], axis=1)
            cross = Po.T @ Yd
            corner = Pd.T @ Yd
            iMo, iMn = np.arange(no), np.arange(no, nz)
            old = np.concatenate([iMo, nz + iMo])
            new = np.concatenate([iMn, nz + iMn])
            G = np.empty((2 * nz, 2 * nz))
            G[np.ix_(old, old)] = dd["G"]
            G[np.ix_(old, new)] = cross
            G[np.ix_(new, old)] = cross.T
            G[np.ix_(new, new)] = 0.5 * (corner + corner.T)
            H = np.empty((self.cand_dofs.size, 2 * nz))
            H[:, old] = dd["H"]
            H[:, new] = Yd[self.cand_dofs]
            dd.update({"G": G, "H": H, "nz": nz})
            self.stats["exact_solves"] += 2 * nd
        return dd

    def _dual_norm(self, dd: dict, cvec: np.ndarray, fl: np.ndarray):
        """``||r||_{A^-1}`` and the contact DOFs that carry force (local numbering)."""
        L = np.flatnonzero(fl)
        val = float(cvec @ (dd["G"] @ cvec))
        if L.size:
            fL = fl[L]
            val -= 2.0 * float(cvec @ (dd["H"][L].T @ fL))
            self.stats["exact_solves"] += dd["Winv"].ensure(L)
            val += float(fL @ (dd["Winv"].block(L, L) @ fL))
        return float(np.sqrt(max(val, 0.0))), L

    def residual_full(self, rec: dict) -> np.ndarray:
        """The full residual vector of a recorded substep, formed explicitly (tests and validation only)."""
        rom = self.rom
        sch, B = rec["sch"], rom.B
        h, ce = sch["h"], sch["ce"]
        X0, V0, D = B @ rec["x0"], B @ rec["v0"], B @ rec["D"]
        if sch["ga"]:
            A0 = B @ rec["a0"]
            a1 = (D - h * V0 - h * h * (0.5 - sch["bet"]) * A0) / (sch["bet"] * h * h)
            v1 = V0 + h * ((1.0 - sch["gam"]) * A0 + sch["gam"] * a1)
            abar, vbar = (1.0 - sch["am"]) * a1 + sch["am"] * A0, (1.0 - sch["af"]) * v1 + sch["af"] * V0
        else:
            abar, vbar = (D - h * V0) / h ** 2, D / h
        xe = X0 + ce * D
        c = self.ind_contact
        c.restore(rec["contact"])
        c.sel = None if rec["sel"] is None else np.array(rec["sel"])
        fc, _, _ = c.evaluate(xe, ce * rec["tl"], False, h=ce * h)
        f_g = self.m3 * np.tile(rec["gb"], self.m3.size // 3)
        return self.m3 * (abar + rom.alpha * vbar) + self.K @ (rom._beta(h) * vbar + xe) - fc - f_g

    # ------------------------------------------------------------ goal-oriented output bound
    def _points(self, rec, sch, ul):
        """Quadrature points within the candidate margin of every face at the ROM substep state: per face the
        selected surface faces, gap, in-plane coordinates, ROM stick / slip state and friction traction."""
        rom, c = self.rom, self.ind_contact
        ce, h = sch["ce"], sch["h"]
        t = ce * rec["tl"]
        sel = c.sel
        xq = c._xq(c._as_local(ul), sel)
        margin = CANDIDATE_MARGIN * rom.h
        out = []
        for k in range(len(c.faces)):
            rows = c._rows(xq, k, t, margin)
            if not rows.size:
                continue
            gl = rows if sel is None else sel[rows]
            cp, Rp = c.pose(k, t)
            d = xq[rows] - cp
            # the ROM's contact law at the substep state: traction tangent with the damping of the substep (the
            # operator of the error equation) and without it (the outputs: forces of the committed state, no damping)
            tau, D, _, state, tT, w, _ = c._traction(xq[rows], k, t, True, gl, ce * h)
            tau_el, D_el, _, _, _, _, _ = c._traction(xq[rows], k, t, True, gl, None)
            tl = c.tris_local[gl]
            out.append({"k": k, "gl": gl, "xq": xq[rows], "g": d @ Rp[:, 2], "xi1": d @ Rp[:, 0], "xi2": d @ Rp[:, 1],
                        "R": Rp, "n": Rp[:, 2], "c": cp, "face": c.targets[k], "state": state, "tT": tT, "dA": c.dA[gl],
                        "D": D, "D_el": D_el, "w": w, "tau": tau, "tau_el": tau_el, "anchor": c.anchor[k][gl],
                        "dofs": (3 * tl[:, :, None] + np.arange(3)).reshape(len(gl), 18)})
        return out

    def _linearised(self, rec, sch, pts, dd, tS, eta) -> dict:
        """Local output error of the substep by a Newton iteration of the FOM substep in the contact-DOF subspace
        (the decision quantity, module docstring "Linearised error and active-set certificate").

        The FOM substep from the ROM's start state is nonlinear only through the contact force (linear solid): with
        ``e = D_ROM - D_FOM`` its equation is ``R(e) = r - A e - f_c(x_e,ROM - c_e e) + f_c(x_e,ROM) = 0``. Newton:
        ``(A + c_e K_c(x_k)) d = R(e_k)``, ``e_{k+1} = e_k + d``, with the true contact law (Hunt-Crossley damping,
        Coulomb stick / slip, edge band, active set) evaluated at every iterate ``x_k`` on the candidate points. Only
        contact-DOF quantities are needed: ``A^-1 R(e_k) = A^-1 r - e_k + A^-1 (f_c(x_r) - f_c(x_k))`` on the contact
        DOFs from the cached ``W = A^-1`` there, and the Newton step by the Woodbury identity on the active DOFs
        (``d_S = (I + c_e W_SS K) ^-1 y_S``). The first iterate (``dF_lin1``) is the linearised error with the ROM's
        tangent; the converged one (``dF_lin``) is the FOM's own local output error to the Newton tolerance, for the
        backward-Euler substep of the linear solid exactly the FOM solution when the far points are certified
        (``solves_fom``; uniqueness: strictly monotone frictionless law; with friction a solution of the regularised
        law). Not converged (``consistent`` False): the step is not accepted on it. Generalized-alpha substeps: the
        outputs are evaluated at ``x0 + c_e D`` (an estimate of the end state). Nonlinear solid: ``A`` is the
        reference operator, an estimate."""
        rom, c = self.rom, self.ind_contact
        ce, h = sch["ce"], sch["h"]
        t = ce * rec["tl"]
        nf = len(c.faces)
        outs = self._output_index(c)
        N = c.N
        Wi = dd["Winv"]
        hh = ce * h
        res = {"dF_lin": [0.0] * nf, "dFt_lin": [0.0] * nf, "dM_lin": [0.0] * nf, "consistent": True, "solves_fom": False,
               "n_active_lin": 0, "n_changed": 0, "as_iterations": 0}
        c_m = sch["cI"] + rom.alpha * sch["cV"]
        if not pts:
            res.update({"dF_lin1": [0.0] * nf, "dFt_lin1": [0.0] * nf, "dM_lin1": [0.0] * nf})
            res["solves_fom"] = bool(eta is not None and not sch["ga"] and self.linear and self._far_ok(dd, eta, c_m))
            return res
        alld = np.unique(np.concatenate([p["dofs"].reshape(-1) for p in pts]))
        self.stats["exact_solves"] += Wi.ensure(alld)
        pos_all = Wi.pos[alld]
        n1 = Wi.dofs.size
        Wv = Wi.W[:n1, :n1]

        def Wmul(vals):  # (A^-1)_{all, all} vals by one product with the stored block (no sub-block copy)
            u = np.zeros(n1)
            u[pos_all] = vals
            return (Wv @ u)[pos_all]

        t_all = np.asarray(tS(alld), float)
        for p in pts:
            p["loc"] = np.searchsorted(alld, p["dofs"])
        cx = rom.Xc + rom.drag_T @ rec["x0"] + ce * (rom.drag_T @ rec["D"])

        def law(e_all, damped=True):
            """Tractions, tangents and states of the candidate points at x_e,ROM - c_e e (true contact law)."""
            out = []
            for p in pts:
                de = ce * np.einsum("qa,fai->fqi", N, e_all[p["loc"]].reshape(-1, 6, 3))
                tau, D, _, state, _, _, _ = c._traction(p["xq"] - de, p["k"], t, True, p["gl"], hh if damped else None)
                out.append((tau, D, state))
            return out

        def assemble_force(vals):  # sum_q N_qa dA tau per point -> contact DOFs (alld numbering)
            f = np.zeros(alld.size)
            for p, v in zip(pts, vals):
                el = np.einsum("qa,fq,fqi->fai", N, p["dA"], v).reshape(-1, 18)
                f += np.bincount(p["loc"].reshape(-1), weights=el.reshape(-1), minlength=alld.size)
            return f

        def outputs(e_all):
            el = law(e_all, damped=False)
            dF = np.zeros((7, nf))
            for p, (tau_f, _, _) in zip(pts, el):
                k, n = p["k"], p["n"]
                if k not in outs:
                    continue
                df = (p["tau_el"] - tau_f) * p["dA"][..., None]
                fn = df @ n
                dF[0, k] = float(fn.sum())
                dF[1:4, k] = (df - fn[..., None] * n).sum(axis=(0, 1))
                dF[4:7, k] = np.cross(p["xq"] - cx, df).sum(axis=(0, 1))
            return dF

        f_r = assemble_force([p["tau"] for p in pts])
        e = np.zeros(alld.size)
        states_prev = None
        converged, dF1, n_it, n_S = False, None, 0, 0
        dF_prev, settled = None, False
        tol_F = self.s.force_tol_rel * self.force_ref()
        max_it = max(1, int(self.s.as_max_iter))
        for it in range(max_it):
            lw = law(e)
            states = [st for _, _, st in lw]
            y = t_all - e + Wmul(f_r - assemble_force([tau for tau, _, _ in lw]))  # A^-1 R(e_k) on the contact DOFs
            act_rows = [(st > 0).any(axis=1) for st in states]
            dl = [p["dofs"][r].reshape(-1) for p, r in zip(pts, act_rows)]
            S = np.unique(np.concatenate(dl)) if any(x.size for x in dl) else np.zeros(0, np.int64)
            if S.size:
                s = S.size
                K1 = np.zeros(s * s)
                for p, r, (_, D, _) in zip(pts, act_rows, lw):
                    if not r.any():
                        continue
                    Kp = -(p["dA"][r][..., None, None] * D[r])
                    Ke = np.einsum("qa,qb,fqij->faibj", N, N, Kp).reshape(-1, 18, 18)
                    idx = np.searchsorted(S, p["dofs"][r])
                    K1 += np.bincount((idx[:, :, None] * s + idx[:, None, :]).reshape(-1), weights=Ke.reshape(-1),
                                      minlength=s * s)
                K1 = ce * K1.reshape(s, s)
                iS = np.searchsorted(alld, S)
                G = Wi.block(S, S)
                dS = np.linalg.solve(np.eye(s) + G @ K1, y[iS])
                v = np.zeros(alld.size)
                v[iS] = K1 @ dS
                d = y - Wmul(v)
                n_S = s
            else:
                d = y
            e = e + d
            n_it += 1
            dF = outputs(e)
            if it == 0:
                dF1 = dF
            same = states_prev is not None and all(np.array_equal(a, b) for a, b in zip(states, states_prev))
            small = float(np.abs(d).max()) <= 1e-9 * max(float(np.abs(e).max()), 1e-12)
            states_prev = states
            if same and small:
                converged = True
                break
            # goal-oriented stop: the Newton increment of the outputs bounds what the remaining (superlinearly
            # converging) iterations can still change; stop once it cannot move an output across the tolerance
            if dF_prev is not None:
                dmax = float(np.abs(dF[0]).max())
                inc = float(np.abs(dF[0] - dF_prev[0]).max())
                if inc <= GOAL_STOP * abs(tol_F - dmax):
                    converged, settled = True, True
                    break
            dF_prev = dF
        # ||e||_A of the converged substep: A e = r + f_c(x_r) - f_c(x_FOM), e^T A e = (r + df)^T A^-1 (r + df)
        eA = None
        if eta is not None and converged:
            dfv = f_r - assemble_force([tau for tau, _, _ in law(e)])
            eA = float(np.sqrt(max(eta * eta + 2.0 * float(dfv @ t_all) + float(dfv @ Wmul(dfv)), 0.0)))
        n_act = sum(int((st > 0).sum()) for st in states_prev)
        n_changed = sum(int(((st > 0) != (p["state"] > 0)).sum()) for st, p in zip(states_prev, pts))
        res.update({"dF_lin": [float(abs(dF[0, k])) for k in range(nf)],
                    "dFt_lin": [float(np.linalg.norm(dF[1:4, k])) for k in range(nf)],
                    "dM_lin": [float(np.linalg.norm(dF[4:7, k])) for k in range(nf)],
                    "dF_lin1": [float(abs(dF1[0, k])) for k in range(nf)],
                    "dFt_lin1": [float(np.linalg.norm(dF1[1:4, k])) for k in range(nf)],
                    "dM_lin1": [float(np.linalg.norm(dF1[4:7, k])) for k in range(nf)],
                    "dF_lin_signed": dF[0].tolist(), "consistent": bool(converged), "n_changed": int(n_changed),
                    "as_iterations": int(n_it), "n_active_lin": int(n_act), "e_A": eA, "n_S": int(n_S),
                    "settled": bool(settled)})
        res["solves_fom"] = bool(converged and not settled and not sch["ga"] and self.linear and eA is not None
                                 and self._far_ok(dd, eA, c_m))
        return res

    def _goal(self, rec, sch, ul, eta, dd, tS, xe, pts) -> dict:
        """Goal-oriented one-step bound of the normal force of every output face (module docstring, steps 1-3), and
        estimates of the tangential force and of the moment about the centre of mass."""
        rom, c = self.rom, self.ind_contact
        ce, h = sch["ce"], sch["h"]
        hh = ce * h
        tau_t = float(getattr(c, "tangential_damping_time", 0.0) or 0.0)
        tfac = 1.0 + tau_t / hh if (hh > 0.0 and tau_t > 0.0) else 1.0
        tol_F = self.s.force_tol_rel * self.force_ref()
        nf = len(c.faces)
        outs = self._output_index(c)
        res = {"bound_F_goal": [0.0] * nf, "psi_r": [0.0] * nf, "R1": float("nan") if eta is None else eta,
               "estimate_only": eta is None, "n_cert": 0, "n_unc": 0,
               "rigorous": False, "far_certified": True, "bound_Ft": [0.0] * nf, "bound_M": [0.0] * nf,
               "wrench_ok": True, "support_event_ok": True}
        c_m = sch["cI"] + rom.alpha * sch["cV"]
        pts = list(pts)
        if not pts:
            res["far_certified"] = bool(eta is not None and not sch["ga"] and self._far_ok(dd, eta, c_m))
            res["rigorous"] = bool(res["far_certified"] and not sch["ga"])
            return res
        Wi = dd["Winv"]
        self.stats["exact_solves"] += Wi.ensure(np.concatenate([p["dofs"].reshape(-1) for p in pts]))
        N = c.N  # (7, 6)
        for p in pts:
            pos = Wi.pos[p["dofs"]]
            Wt = Wi.W[pos[:, :, None], pos[:, None, :]].reshape(-1, 6, 3, 6, 3)
            Bp = np.einsum("qa,qb,faibj->fqij", N, N, Wt)
            n = p["n"]
            p["qn"] = np.sqrt(np.maximum(np.einsum("i,fqij,j->fq", n, Bp, n), 0.0))
            p["qf"] = np.sqrt(np.maximum(np.einsum("fqii->fq", Bp), 0.0))
        cx = rom.Xc + rom.drag_T @ xe  # centre of mass at the substep state (body frame; drag_T: mass-weighted mean)

        def classify(R):
            nc = nu = 0
            nonmono = False
            for p in pts:
                f = p["face"]
                rn, rf = R * p["qn"], R * p["qf"]
                g = p["g"]
                if f.finite and f.band >= 0.0:
                    a1, a2, b = float(f.half[0]), float(f.half[1]), float(f.band)
                    flat = (np.abs(p["xi1"]) + rf <= a1 - b) & (np.abs(p["xi2"]) + rf <= a2 - b)
                    outside = (np.abs(p["xi1"]) >= a1 + rf) | (np.abs(p["xi2"]) >= a2 + rf)
                else:
                    flat = np.ones_like(g, bool)
                    outside = np.zeros_like(g, bool)
                depth = float(f.depth)
                act = (-g > rn) & flat & (g - rn > -depth)
                inact = (g > rn) | outside | (g + rn < -depth)
                unc = ~act & ~inact
                p["act"], p["unc"] = act, unc
                p["nonmono"] = int((unc & (~flat | (g - rn <= -depth))).sum())
                nonmono |= p["nonmono"] > 0
                nc += int(act.sum())
                nu += int(unc.sum())
            return nc, nu, nonmono

        def stiffness(p, which):
            """Per point 3 x 3 contact stiffness of the set ``which``: normal penalty, and the stick spring of the
            ROM's sticking points (friction faces)."""
            f, k = p["face"], p["k"]
            n = p["n"]
            nn = np.outer(n, n)
            Kp = (c.eps_n[k] * p["dA"] * which)[..., None, None] * nn
            if float(f.mu) > 0.0:
                stick = which & (p["state"] == 1)
                Kp = Kp + (c.eps_t[k] * tfac * p["dA"] * stick)[..., None, None] * (np.eye(3) - nn)
            return Kp

        def assemble(R):
            """Classify with the radius ``R`` and return the certified DOFs ``S``, ``Z = (I + K1 W)^-1 K1`` and
            ``W = (A^-1)_SS`` (``Z`` reused when ``K1`` is exactly the one of the last call of this step size)."""
            cls = classify(R)
            dof_list = [p["dofs"][p["act"].any(axis=1)].reshape(-1) for p in pts]
            S = np.unique(np.concatenate(dof_list)) if any(d.size for d in dof_list) else np.zeros(0, np.int64)
            if not S.size:
                return S, None, None, cls
            s = S.size
            K1 = np.zeros(s * s)
            for p in pts:
                rows = p["act"].any(axis=1)
                if not rows.any():
                    continue
                Kp = stiffness(p, p["act"])[rows]
                Ke = np.einsum("qa,qb,fqij->faibj", N, N, Kp).reshape(-1, 18, 18)
                idx = np.searchsorted(S, p["dofs"][rows])
                K1 += np.bincount((idx[:, :, None] * s + idx[:, None, :]).reshape(-1), weights=Ke.reshape(-1),
                                  minlength=s * s)
            K1 = ce * K1.reshape(s, s)
            K1 = 0.5 * (K1 + K1.T)
            zc = dd.get("zcache")
            if zc is not None and zc[0].size == s and np.array_equal(zc[0], S) and np.array_equal(zc[1], K1):
                return S, zc[2], zc[3], cls
            G = Wi.block(S, S)
            Z = np.linalg.solve(np.eye(s) + K1 @ G, K1)
            Z = 0.5 * (Z + Z.T)
            dd["zcache"] = (S, K1, Z, G)
            return S, Z, G, cls

        radius = lambda S, Z, t_S: float(np.sqrt(max(eta * eta - float(t_S @ (Z @ t_S)), 0.0)))
        # step 1 with eta_E, step 2, then step 1 once more with the sharper radius (the certified sets only grow)
        S, Z, G, cls = assemble(0.0 if eta is None else eta)  # no dual norm: the ROM active set (estimate)
        R1, t_S = (0.0 if eta is None else eta), None
        if S.size and eta is None:
            t_S = np.asarray(tS(S), float)
        elif S.size:
            t_S = np.asarray(tS(S), float)
            R1 = radius(S, Z, t_S)
            S, Z, G, cls = assemble(R1)
            t_S = np.asarray(tS(S), float)
            R1 = min(R1, radius(S, Z, t_S))
        nc, nu, nonmono = cls
        res.update({"R1": float("nan") if eta is None else R1, "n_cert": int(nc), "n_unc": int(nu)})
        # output functionals on S (certified points of each output face): normal force, tangential force (3),
        # moment about the centre of mass (3), all linearised at the ROM state
        n_out = 7
        Lf = np.zeros((S.size, n_out * nf))
        k3 = np.zeros((n_out, nf))
        U_dofs, U_pts = [], []
        for p in pts:
            f, k = p["face"], p["k"]
            n = p["n"]
            nn = np.outer(n, n)
            PT = np.eye(3) - nn
            dA = p["dA"]
            act, unc = p["act"], p["unc"]
            stick = act & (p["state"] == 1) & (float(f.mu) > 0.0)
            slip = act & (p["state"] == 2) & (float(f.mu) > 0.0)
            # point force derivatives dtau/dx (3 x 3) of the certified points
            J = -(c.eps_n[k] * dA * act)[..., None, None] * nn - (c.eps_t[k] * tfac * dA * stick)[..., None, None] * PT
            nt = np.linalg.norm(p["tT"], axis=-1)
            e = np.divide(p["tT"], nt[..., None], out=np.zeros_like(p["tT"]), where=nt[..., None] > 0)
            J = J - (float(f.mu) * c.eps_n[k] * dA * slip)[..., None, None] * np.einsum("fqi,j->fqij", e, n)
            if S.size and act.any() and k in outs:
                rows = act.any(axis=1)
                idx = np.searchsorted(S, p["dofs"][rows])
                # normal force F = n . f (compressive positive: f along n is a push on the object)
                gn = np.einsum("fqij,i->fqj", J[rows], n)  # dF/dx_p
                gt = np.einsum("ij,fqjk->fqik", PT, J[rows])  # d(P_T f)/dx_p
                r = p["xq"][rows] - cx
                rx = np.zeros(r.shape + (3,))
                rx[..., 0, 1], rx[..., 0, 2], rx[..., 1, 0] = -r[..., 2], r[..., 1], r[..., 2]
                rx[..., 1, 2], rx[..., 2, 0], rx[..., 2, 1] = -r[..., 0], -r[..., 1], r[..., 0]
                gm = np.einsum("fqij,fqjk->fqik", rx, J[rows])
                fun = [gn[..., None, :]] + [gt[..., i:i + 1, :] for i in range(3)] + [gm[..., i:i + 1, :] for i in range(3)]
                for j, gj in enumerate(fun):
                    el = np.einsum("qa,fqi->fai", N, gj[..., 0, :]).reshape(-1, 18)
                    Lf[:, j * nf + k] += ce * np.bincount(idx.reshape(-1), weights=el.reshape(-1), minlength=S.size)
            if unc.any() or slip.any():
                kn = c.eps_n[k] * dA
                kt = c.eps_t[k] * tfac * dA if float(f.mu) > 0.0 else np.zeros_like(dA)
                if k in outs:
                    k3[0, k] += float(kn[unc].sum())
                    lip_t = np.maximum(kt, float(f.mu) * kn)
                    k3[1:4, k] += float(lip_t[unc | slip].sum())
                    rr = np.sum((p["xq"] - cx) ** 2, axis=-1)
                    k3[4:7, k] += float(((kn + kt) * rr)[unc | slip].sum())
                rows = (unc | slip).any(axis=1)
                K3p = (kn * unc)[..., None, None] * nn + (kt * (unc | slip))[..., None, None] * PT
                U_dofs.append(p["dofs"][rows])
                U_pts.append(K3p[rows])
        # psi^T r and ||psi||_K3 of every functional
        psi_r = np.zeros(n_out * nf)
        psiK3 = np.zeros(n_out * nf)
        if S.size and t_S is not None:
            psi_r = Lf.T @ (t_S - G @ (Z @ t_S))
            if U_dofs:
                Ud = np.concatenate(U_dofs)  # (nU, 18)
                Kq = np.concatenate(U_pts)    # (nU, 7, 3, 3)
                Uu = np.unique(Ud.reshape(-1))
                self.stats["exact_solves"] += Wi.ensure(Uu)
                psiU = Wi.block(Uu, S) @ (Lf - Z @ (G @ Lf))  # (|Uu|, n_fun)
                loc = np.searchsorted(Uu, Ud)  # (nU, 18)
                ps = psiU[loc].reshape(Ud.shape[0], 6, 3, -1)
                pq = np.einsum("qa,faiz->fqiz", N, ps)  # psi at the uncertain points
                psiK3 = np.sqrt(np.maximum(np.einsum("fqiz,fqij,fqjz->z", pq, Kq, pq), 0.0))
        bnd = np.abs(psi_r) + (psiK3 + np.sqrt(k3.reshape(-1))) * R1
        bnd = bnd.reshape(n_out, nf)
        res["bound_F_goal"] = [float(bnd[0, k]) if k in outs else 0.0 for k in range(nf)]
        res["psi_r"] = [float(psi_r.reshape(n_out, nf)[0, k]) for k in range(nf)]
        res["bound_Ft"] = [float(np.linalg.norm(bnd[1:4, k])) if k in outs else 0.0 for k in range(nf)]
        res["bound_M"] = [float(np.linalg.norm(bnd[4:7, k])) if k in outs else 0.0 for k in range(nf)]
        touching = [p for p in pts if bool((p["act"] | p["unc"]).any())]  # faces that can carry force in a model
        res["nonmono_points"] = {p["face"].name: int(p.get("nonmono", 0)) for p in pts if p.get("nonmono", 0)}
        frictionless = all(float(p["face"].mu) == 0.0 for p in touching)
        damped = not frictionless and c.tangential_damping_time > 0
        others_ok = bool(not sch["ga"] and frictionless and not damped and not nonmono and eta is not None)
        res["far_certified"] = bool(others_ok and self._far_ok(dd, R1, c_m))  # (costly: only when it matters)
        res["rigorous"] = bool(others_ok and res["far_certified"])
        res["not_rigorous_because"] = [w for w, bad in (("generalized-alpha", sch["ga"]), ("friction", not frictionless),
                                                       ("damping", damped), ("edge band or depth cut", nonmono),
                                                       ("far points", not res["far_certified"])) if bad]
        res["wrench_ok"] = bool(max(res["bound_Ft"], default=0.0) <= tol_F
                                and max(res["bound_M"], default=0.0) <= tol_F * self.L_ref)
        # release event of the support (held = no support force): certain when every support point is certified
        names = [f.name for f in c.targets]
        if "support" in names:
            ks = names.index("support")
            res["support_event_ok"] = not any(p["k"] == ks and bool(p["unc"].any()) for p in pts)
            res["wrench_ok"] = res["wrench_ok"] and res["support_event_ok"]
        return res

    def _far_ok(self, dd, R: float, c_m: float) -> bool:
        """Are the points outside the candidate set (farther than the candidate margin from every face) certified
        to stay out of contact in both models? ``|N_p^T e| <= sum_a |N_a| |e_a| <= R sum_a |N_a| sqrt(tr (A^-1)_aa)``
        (Cauchy-Schwarz per DOF, ``R >= ||e||_A``). First the cheap bound ``(A^-1)_jj <= 1 / (c_m m_j)``, then the
        exact diagonal of ``A^-1`` on the contact DOFs (block solves once per step size, kept with the operator)."""
        margin = CANDIDATE_MARGIN * self.rom.h
        if R * self._far / np.sqrt(c_m) < margin:
            return True
        if "far_rad" not in dd:
            cand, n = self.cand_dofs, self.dim0
            diag = np.empty(cand.size)
            for k0 in range(0, cand.size, 256):
                j = cand[k0:k0 + 256]
                E = np.zeros((n, j.size))
                E[j, np.arange(j.size)] = 1.0
                diag[k0:k0 + j.size] = dd["fac"].solve_block(E)[j, np.arange(j.size)]
            self.stats["exact_solves"] += int(cand.size)
            c = self.ind_contact
            sumN = float(np.abs(c.N).sum(axis=1).max())
            dd["far_rad"] = sumN * float(np.sqrt(np.maximum(diag, 0.0).reshape(-1, 3).sum(axis=1).max()))
        return bool(R * dd["far_rad"] < margin)

    def _record_check(self, rec, t0, out=None, inverted=False):
        if out is None:
            out = {"eta_E": np.inf, "exact": False, "bound_F": [np.inf], "bound_F_energy": [np.inf], "accept": False,
                   "inverted": inverted, "monotone": False, "rigorous": False}
        dt = time.perf_counter() - t0
        out["check_s"] = dt
        self.stats["check_s"] += dt
        self.stats["substeps_checked"] += 1
        return out

    # ------------------------------------------------------------ control step
    def _state(self) -> dict:
        rom = self.rom
        c = rom.contact
        return {"z": rom.z.copy(), "vr": rom.vr.copy(), "ar": rom.ar.copy(), "Q": rom.frame_Q.copy(),
                "p": rom.frame_p.copy(), "contact": c.snapshot(), "sel": None if c.sel is None else c.sel.copy(),
                "missed": c.missed, "h_cap": rom._h_cap, "h_ref": rom._h_ref, "in_impact": rom._in_impact,
                "stats": copy.deepcopy(rom.stats), "dyn_stats": copy.deepcopy(rom.dyn_stats)}

    def _start_state(self, pads, support) -> dict:
        """State at the start of a control step with the target face poses of the step already set (in the body
        frame of the step start), as the Python reference has them when it records its substeps."""
        rom = self.rom
        rom.contact.set_targets(rom.body_faces(pads, support))
        return self._state()

    def _restore(self, s: dict, stats: bool = False) -> None:
        rom = self.rom
        rom.z, rom.vr, rom.ar = s["z"].copy(), s["vr"].copy(), s["ar"].copy()
        rom.frame_Q, rom.frame_p = s["Q"].copy(), s["p"].copy()
        rom._set_gravity()
        rom.contact.restore(s["contact"])
        rom.contact.sel = None if s["sel"] is None else s["sel"].copy()
        rom.contact.missed = s["missed"]
        rom._h_cap, rom._h_ref, rom._in_impact = s["h_cap"], s["h_ref"], s["in_impact"]
        if stats:
            rom.stats, rom.dyn_stats = copy.deepcopy(s["stats"]), copy.deepcopy(s["dyn_stats"])

    def _single_substep_record(self, s0: dict) -> dict:
        """The record of a native control step that took one substep (the native step rebased the frame after it:
        the rigid part ``(t, a)`` of the end state is recovered from the frame change, ``t = Q0^T (p1 - p0)``,
        ``exp([a]x) = Q0^T Q1``, and the rigid velocity / acceleration coordinates are turned back). ``s0`` is the
        start state with the targets of the step set (:meth:`_start_state`); the face selection is the one the
        native step made (``contact.sel`` after the step)."""
        rom = self.rom
        z1, v1, a1 = rom.z.copy(), rom.vr.copy(), rom.ar.copy()
        if rom.floating:
            Ra = s0["Q"].T @ rom.frame_Q
            for w in (v1, a1):
                w[:3], w[3:6] = Ra @ w[:3], Ra @ w[3:6]
        sch = rom._scheme(rom.dt, bool(s0["in_impact"]) and rom.impact_integrator == "generalized-alpha")
        h = sch["h"]
        D = z1 - s0["z"]  # deformation coordinates: unchanged by the rebase
        # rigid coordinates of the increment from the integrator's kinematics (the rebase moved them into the frame)
        if sch["ga"]:
            D[:6] = (h * s0["vr"] + h * h * ((0.5 - sch["bet"]) * s0["ar"] + sch["bet"] * a1))[:6]
        else:
            D[:6] = h * v1[:6]
        sel = rom.contact.sel
        return {"x0": s0["z"], "v0": s0["vr"], "a0": s0["ar"], "D": D, "tl": 1.0, "sch": sch,
                "gb": s0["Q"].T @ np.asarray(rom.gravity, float), "contact": s0["contact"],
                "sel": None if sel is None else np.array(sel)}

    def step(self, pads, support=None):
        """One control step with the self-verification; ``info["wall_s"]`` of the returned state is the wall time of
        the whole verified step (ROM, check, FOM fallback, basis update), ``info["wall_rom_s"]`` the ROM step alone.
        With an asynchronous verifier attached (:mod:`src.grasp.async_verify`) the step is taken there."""
        if self.async_verifier is not None:
            return self.async_verifier.step(pads, support)
        t_all = time.perf_counter()
        st = self._step(pads, support)
        info = getattr(st, "info", None)
        if isinstance(info, dict):
            info["wall_rom_s"] = info.get("wall_s", 0.0)
            info["wall_s"] = time.perf_counter() - t_all
        return st

    def _step(self, pads, support=None):
        """One control step: ROM, check of every substep, FOM fallback and basis update if a check fails."""
        rom = self.rom
        self.inside = True
        try:
            s0 = self._start_state(pads, support)
            t0 = time.perf_counter()
            native = rom._native
            st = None
            rom_failed = None
            try:
                if native is not None:
                    st = _base_step(rom, pads, support)
                    n_sub = int(st.info.get("substeps", 1))
                    recs = [self._single_substep_record(s0)] if n_sub == 1 else None
                else:
                    recs = None
                if recs is None:  # Python step with every substep recorded (native multi-substep steps are re-run:
                    if st is not None:  # the Python reference gives the same substeps to round-off)
                        self._restore(s0, stats=True)
                        self.stats["python_reruns"] += 1
                    rom._native, rom._substep_record = None, []
                    try:
                        st = _base_step(rom, pads, support)
                    finally:
                        recs, rom._substep_record, rom._native = rom._substep_record, None, native
            except (PhysicsStepError, InvertedElementError) as e:  # the ROM step itself failed: a failed check
                rom_failed = str(e)
                rom._native, rom._substep_record = native, None
                self._restore(s0, stats=True)
            self.stats["rom_s"] += time.perf_counter() - t0
            if rom_failed is not None:
                rec = {"t_step": self.stats["steps"], "substeps": 0, "accept": False, "fom_called": False,
                       "eta_E": np.inf, "bound_F": np.inf, "bound_F_energy": np.inf,
                       "tol_F": self.s.force_tol_rel * self.force_ref(), "monotone": False, "rigorous": False,
                       "n_slip": 0, "exact": False, "check_s": 0.0, "r": int(rom.Phi.shape[1]),
                       "global_bound": self.global_bound, "rom_failed": rom_failed, "regime": "rom_failed"}
                self.stats["rom_failures"] = self.stats.get("rom_failures", 0) + 1
                st = self._fallback(s0, pads, support, rec)
                self.records.append(rec)
                self.stats["steps"] += 1
                return st
            if self.s.adapt and self.s.decision == "linearised" and not self.s.reference_local \
                    and any(rc["sch"]["ga"] for rc in recs):
                # impact substeps go to the FOM in any case (trigger below: no certificate for generalized-alpha
                # substeps), so they are not checked; recorded as an impact trigger
                rec = {"t_step": self.stats["steps"], "substeps": len(recs), "accept": False, "fom_called": False,
                       "eta_E": np.nan, "bound_F": np.inf, "bound_F_energy": np.nan, "tol_F": self.s.force_tol_rel
                       * self.force_ref(), "monotone": False, "rigorous": False, "solves_fom": False, "n_slip": 0,
                       "exact": False, "check_s": 0.0, "r": int(rom.Phi.shape[1]), "global_bound": self.global_bound,
                       "ga": True, "regime": "impact", "trigger_fallback": "impact"}
                st = self._fallback(s0, pads, support, rec)
                self.records.append(rec)
                self.stats["steps"] += 1
                return st
            checks = [self.check_substep(rc) for rc in recs]
            accept, rec = self._assemble_record(checks, s0)
            if self.s.reference_local:  # validation: FOM step from the same start state (true local error)
                tr = time.perf_counter()
                ref = self._fom_from(s0, pads, support)
                self.stats["reference_s"] += time.perf_counter() - tr
                rec["force_fom_local"] = {k: float(b.normal) for k, b in self.fom.state.forces.items()}
                rec["force_rom"] = {k: float(b.normal) for k, b in st.forces.items()}
                Qf = np.eye(3) if self.linear else s0["Q"]  # the nonlinear FOM works in the ROM's body frame
                rec["fvec_fom_local"] = {k: (Qf @ np.asarray(b.force, float)).tolist()
                                         for k, b in self.fom.state.forces.items()}
                rec["fvec_rom"] = {k: np.asarray(b.force, float).tolist() for k, b in st.forces.items()}
                rec["moment_fom_local"] = self._moments(self.fom, s0["Q"] if not self.linear else None)
                rec["moment_rom"] = self._moments(rom)
                rec["deformation_fom_local"] = float(self.fom.state.deformation_max)
                rec["deformation_rom"] = float(st.deformation_max)
                rec["fom_local_substeps"] = int(self.fom.state.info.get("substeps", 1))
            else:
                ref = None
            if not accept and self.s.adapt:
                st = self._fallback(s0, pads, support, rec, pre=ref)
            elif not self.linear and self.stats["steps"] % 10 == 0:  # ECSW training sample (accepted ROM state)
                self.ecsw_states.append(rom.B @ rom.z)
                self.ecsw_states = self.ecsw_states[-ECSW_WINDOW:]
            self.records.append(rec)
            self.stats["steps"] += 1
            return st
        finally:
            self.inside = False

    def _assemble_record(self, checks: list, s0: dict) -> tuple:
        """Decision and record of a control step from the checks of its substeps (accept, triggers, record); used by
        the inline step and, in step order, by the asynchronous verification (:mod:`src.grasp.async_verify`)."""
        rom = self.rom
        accept = all(c["accept"] for c in checks)
        self.global_bound += float(np.nansum([c["eta_E"] for c in checks]))
        nfc = max(len(c.get("bound_F", [])) for c in checks)
        per_face = lambda key: [float(max((c[key][k] if k < len(c.get(key, [])) else 0.0) for c in checks))
                                for k in range(nfc)] if all(isinstance(c.get(key), list) for c in checks) else None
        rec = {"t_step": self.stats["steps"], "substeps": len(checks), "accept": accept, "fom_called": False,
               "eta_E": float(np.nanmax([c["eta_E"] for c in checks] + [-np.inf])),
               "R1": float(np.nanmax([c.get("R1", np.inf) for c in checks] + [-np.inf])),
               "dual_norm": all(c.get("dual_norm", True) for c in checks),
               "assemble_s": sum(c.get("assemble_s", 0.0) for c in checks),
               "solve_s": sum(c.get("solve_s", 0.0) for c in checks),
               "bound_F": float(max(max(c["bound_F"], default=0.0) for c in checks)),
               "bound_F_energy": float(max(max(c["bound_F_energy"], default=0.0) for c in checks)),
               "bound_F_f": per_face("bound_F"), "bound_F_energy_f": per_face("bound_F_energy"),
               "bound_F_goal_f": per_face("bound_F_goal"),
               "bound_Ft_f": per_face("bound_Ft"), "bound_M_f": per_face("bound_M"),
               "tol_F": checks[0].get("tol_F"), "tol_M": checks[0].get("tol_F", 0.0) * self.L_ref,
               "monotone": all(c["monotone"] for c in checks),
               "rigorous": all(c.get("rigorous", False) for c in checks),
               "not_rigorous_because": sorted({w for c in checks for w in c.get("not_rigorous_because", [])}),
               "n_slip": max(c.get("n_slip", 0) for c in checks),
               "n_active": max(c.get("n_active", 0) for c in checks),
               "n_cert": max(c.get("n_cert", 0) for c in checks), "n_unc": max(c.get("n_unc", 0) for c in checks),
               "exact": any(c["exact"] for c in checks), "check_s": sum(c["check_s"] for c in checks),
               "dF_lin_f": per_face("dF_lin"), "dFt_lin_f": per_face("dFt_lin"), "dM_lin_f": per_face("dM_lin"),
               "dF_lin1_f": per_face("dF_lin1"), "dFt_lin1_f": per_face("dFt_lin1"), "dM_lin1_f": per_face("dM_lin1"),
               "consistent": all(c.get("consistent", False) for c in checks),
               "solves_fom": all(c.get("solves_fom", False) for c in checks),
               "dF_lin_signed_f": checks[-1].get("dF_lin_signed"),
               "n_changed": int(sum(c.get("n_changed", 0) for c in checks)),
               "n_changed_last": int(sum(c.get("n_changed_last", 0) for c in checks)),
               "as_it": int(max(c.get("as_iterations", 0) for c in checks)),
               "n_S": int(max(c.get("n_S", 0) for c in checks)),
               "lin_s": sum(c.get("lin_s", 0.0) for c in checks), "goal_s": sum(c.get("goal_s", 0.0) for c in checks),
               "r": int(rom.Phi.shape[1]), "global_bound": self.global_bound,
               "ga": any(c.get("ga", False) for c in checks),
               "wrench_ok": all(c.get("wrench_ok", True) for c in checks),
               "support_event_ok": all(c.get("support_event_ok", True) for c in checks),
               **{key: float(np.nanmax([c.get(key, np.nan) for c in checks] + [-np.inf]))
                  for key in ("rho_f", "rho_f_n", "rho_f_t") if any(key in c for c in checks)}}
        rec.update(self._triggers(checks, s0))
        # triggers (OR logic, they can only send a step to the FOM): an impact substep or a change of the faces
        # in contact is accepted only on the certificate (the linearised check is an estimate there: the
        # generalized-alpha output is taken at x0 + c_e D, and an onset / release is where the law has its kink)
        if self.s.decision == "linearised" and accept and not rec["solves_fom"] \
                and (rec["ga"] or rec["onset"] or rec["release"]):
            accept = False
            rec["accept"] = False
            rec["trigger_fallback"] = "impact" if rec["ga"] else ("onset" if rec["onset"] else "release")
        return accept, rec

    def _triggers(self, checks, s0) -> dict:
        """Regime of the step and the trigger quantities (recorded for the analysis, never used to accept)."""
        rom = self.rom
        nf = len(self.ind_contact.faces)
        na = np.max([c.get("n_active_f", [0] * nf) for c in checks], axis=0)
        ns = np.max([c.get("n_slip_f", [0] * nf) for c in checks], axis=0)
        act = na > 0
        onset = release = False
        if self._prev_active is not None and len(self._prev_active) == len(act):
            onset = bool((act & ~self._prev_active).any())
            release = bool((~act & self._prev_active).any())
        self._prev_active = act
        frac = [float(s / a) if a > 0 else 0.0 for a, s in zip(na, ns)]
        ratio = []
        c0 = checks[-1]
        for k, (fv, nv) in enumerate(zip(c0.get("force_f", []), c0.get("normal_f", []))):
            fv, nv = np.asarray(fv), np.asarray(nv)
            fn = float(fv @ nv)
            mu = float(getattr(self.ind_contact.targets[k], "mu", 0.0))
            ratio.append(float(np.linalg.norm(fv - fn * nv) / (mu * abs(fn))) if mu > 0 and abs(fn) > 0 else 0.0)
        vc = rom.drag_T @ s0["vr"]
        ac = rom.drag_T @ s0["ar"]
        gb = s0["Q"].T @ np.asarray(rom.gravity, float)
        since = self.stats["steps"] - self._last_fallback
        if any(c.get("ga", False) for c in checks) or s0["in_impact"]:
            regime = "impact"
        elif onset or release:
            regime = "onset" if onset else "release"
        elif 0 < since <= AFTER_FALLBACK_STEPS:
            regime = "after_fallback"
        elif not act.any():
            regime = "free"
        elif max(frac) == 0.0:
            regime = "stick"
        elif max(frac) < 1.0:
            regime = "partial_slip"
        else:
            regime = "slip"
        return {"regime": regime, "active_f": act.tolist(), "slip_frac_f": frac, "ft_ratio_f": ratio,
                "onset": onset, "release": release, "speed": float(np.linalg.norm(vc)),
                "specific_force": float(np.linalg.norm(ac - gb)), "steps_since_fallback": int(since)}

    def _moments(self, obj, Q=None) -> dict:
        """Moment of each face's contact force about the centre of mass of ``obj`` at its committed state (world
        axes; ``Q`` the frame of a non-floating FOM in the ROM's body frame)."""
        c = self.ind_contact
        c.restore(obj.contact.snapshot())
        c.sel = None
        ul = c._as_local(obj._local_u(obj.z))
        xq = c._xq(ul)
        x = obj.X + (obj.B @ obj.z if obj.reduced else obj.z).reshape(-1, 3)
        m = self.m3[::3]
        com = (m[:, None] * x).sum(0) / m.sum()
        Qw = Q if Q is not None else (obj.frame_Q if getattr(obj, "floating", False) else np.eye(3))
        out = {}
        for k, f in enumerate(c.targets):
            rows = c._rows(xq, k, 0.0)
            M = np.zeros(3)
            if rows.size:
                tau = c._traction(xq[rows], k, 0.0, False, rows, None)[0]
                M = np.einsum("fq,fqi->i", c.dA[rows], np.cross(xq[rows] - com, tau))
            out[f.name] = (Qw @ M).tolist()
        return out

    # ------------------------------------------------------------ fallback
    def _fom_from(self, s0: dict, pads, support):
        """The FOM solves the control step from the full state consistent with the reduced start state ``s0``
        (``u = B z0``, ``v = B v0``, ``a = B a0``), the same frame, contact history and impact-control state.
        Returns ``(u, v, a, Q1, p1, faces_map)`` at the end of the step."""
        rom, fom = self.rom, self.fom
        self._sync_options(fom.contact)
        self._sync_fom_dynamics()
        fom.z, fom.v, fom.a = rom.B @ s0["z"], rom.B @ s0["vr"], rom.B @ s0["ar"]
        fom.contact.restore(s0["contact"])
        fom.contact.sel = None if s0["sel"] is None else s0["sel"].copy()
        fom.contact.missed = 0
        fom._h_cap, fom._h_ref, fom._in_impact = s0["h_cap"], s0["h_ref"], s0["in_impact"]
        fom._D_prev = fom._h_prev = None
        if self.linear:
            fom.frame_Q, fom.frame_p = s0["Q"].copy(), s0["p"].copy()
            fom._set_gravity()
            _base_step(fom, pads, support)
            return fom.z.copy(), fom.v.copy(), fom.a.copy(), fom.frame_Q.copy(), fom.frame_p.copy(), None
        return self._nonlinear_full_step(s0, pads, support)

    def _fallback(self, s0: dict, pads, support, rec: dict, pre=None):
        rom, fom = self.rom, self.fom
        t0 = time.perf_counter()
        u, v, a, Q1, p1, faces_map = pre if pre is not None else self._fom_from(s0, pads, support)
        self.stats["fom_s"] += time.perf_counter() - t0
        self.stats["fom_calls"] += 1
        fom_sub = int(fom.state.info.get("substeps", 1))
        tu = time.perf_counter()
        snap = fom.contact.snapshot()
        if faces_map is not None:
            snap["faces"], snap["targets"] = faces_map(snap["faces"]), faces_map(snap["targets"])
        rom.contact.restore(snap)
        rom.contact.sel = None if fom.contact.sel is None else fom.contact.sel.copy()
        rom._h_cap, rom._h_ref, rom._in_impact = fom._h_cap, fom._h_ref, fom._in_impact
        rom.frame_Q, rom.frame_p = Q1, p1
        if not self.linear:
            self.ecsw_states.append(u.copy())
        info = self._enrich([u, v, a])
        rom.z, rom.vr, rom.ar = self._project(u), self._project(v), self._project(a)
        rom._set_gravity()
        proj = [float(np.sqrt(np.sum(self.m3 * (rom.B @ self._project(w) - w) ** 2)) /
                      max(np.sqrt(np.sum(self.m3 * w * w)), 1e-300)) for w in (u, v, a)]
        self.stats["update_s"] += time.perf_counter() - tu
        rec.update({"fom_called": True, "fom_s": time.perf_counter() - t0, "r": int(rom.Phi.shape[1]),
                    "reprojection_error": proj, "fom_substeps": fom_sub, **info})
        self.global_bound = 0.0  # restarted from a FOM state
        self._last_fallback = self.stats["steps"]
        # the forces of the returned state are evaluated at the projected state in the ROM's (new) body frame and
        # turned to the world once (DynamicFEMObject._finish_step)
        return rom._finish_step({"solved": True, "iterations": 0, "cuts": fom_sub - 1, "substeps": fom_sub,
                                 "fom_fallback": True})

    def _nonlinear_full_step(self, s0, pads, support):
        """Nonlinear FOM step in the ROM's body frame of the step start: gravity ``Q0^T g`` (lumped), faces in the
        body frame; native full stepper when it has the gravity setter (``set_gravity_load``), else the Python
        reference. Then the rigid motion of the end state is moved into the frame exactly: mass-weighted best
        rotation (Kabsch / polar factor) ``R`` and centre ``c``, new frame ``p1 = p0 + Q0 (c - X_c)``, ``Q1 = Q0 R``,
        body coordinates ``y' = X_c + R^T (x - c)``, velocities and accelerations turned by ``R^T``, the committed
        contact faces mapped the same way."""
        rom, fom = self.rom, self.fom
        Q0 = s0["Q"]
        fom.f_g = self.m3 * np.tile(Q0.T @ np.asarray(rom.gravity, float), self.m3.size // 3)
        Qs, ps = rom.frame_Q, rom.frame_p
        rom.frame_Q, rom.frame_p = Q0, s0["p"]
        pads_b = [rom._to_body(f) for f in pads]
        sup_b = None if support is None else rom._to_body(support)
        rom.frame_Q, rom.frame_p = Qs, ps
        nat = fom._native
        if nat is not None and hasattr(nat.stepper, "set_gravity_load"):
            nat.stepper.set_gravity_load(np.ascontiguousarray(fom.f_g, float))
            _base_step(fom, pads_b, sup_b)
        else:
            fom._native = None
            try:
                _base_step(fom, pads_b, sup_b)
            finally:
                fom._native = nat
        X, Xc, m = rom.X, rom.Xc, self.m3[::3]
        x = X + fom.z.reshape(-1, 3)
        c = (m[:, None] * x).sum(0) / m.sum()
        H = ((x - c) * m[:, None]).T @ (X - Xc)
        U, _, Vt = np.linalg.svd(H)
        R = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        u = (Xc + (x - c) @ R - X).reshape(-1)
        v = (fom.v.reshape(-1, 3) @ R).reshape(-1)
        a = (fom.a.reshape(-1, 3) @ R).reshape(-1)
        Q1, p1 = Q0 @ R, s0["p"] + Q0 @ (c - Xc)
        faces_map = lambda faces: [f.moved(Xc + R.T @ (np.asarray(f.center, float) - c), R.T @ np.asarray(f.R, float))
                                   for f in faces]
        return u, v, a, Q1, p1, faces_map

    def _check_nonlinear(self, rec, t0, x0, v0, d, abar, vbar, xe, fl, F_d, sch, ul, info):
        """Nonlinear models: the full residual (all elements: the ECSW error is in it) at the lifted substep and the
        same norms as the linear check with the FOM's factorised reference operator: an estimator, not a bound."""
        rom, fom, B = self.rom, self.fom, self.rom.B
        h = sch["h"]
        X0, D, Xe, Vb = B @ x0, B @ d, B @ xe, B @ vbar
        try:
            _, fint, _ = self._assemble(Xe)
        except InvertedElementError:
            return self._record_check(rec, t0, inverted=True)
        P = fom._rigid_projection(X0 + 0.5 * D)
        f_c = np.zeros(self.dim0)
        f_c[self.cand_dofs] = fl
        aM = abar + rom.alpha * vbar
        aM[:3] -= np.asarray(rec["gb"], float) + F_d / rom.mass_total
        r = self.m3 * (B @ aM) + rom._beta(h) * fom._beta_term(Vb, P) + fint - f_c
        tp = time.perf_counter()
        dd = self._entry(sch)
        due = self._dual_due(sch, info)
        if due:  # full dual norm: one back substitution with the reference operator
            x = dd["fac"].solve(r)
            eta = float(np.sqrt(max(float(r @ x), 0.0)))
            self.stats["exact_solves"] += 1
            xc = x[self.cand_dofs]
            tS = lambda S: xc[S]
        else:  # adjoint estimate only: (A^-1 r) on the contact DOFs from the stored columns, no solve
            eta = None
            tS = lambda S: dd["Winv"].apply_t(S, r)
        prof = {"assemble_s": tp - t0, "solve_s": time.perf_counter() - tp}
        out = self._finish_check(rec, t0, sch, eta, ul, info, dd, tS, xe,
                                 extra={"r_norm": float(np.linalg.norm(r)), "dual_norm": bool(due), **prof,
                                        **self._load_pattern(fl)})
        out["monotone"] = False
        out["rigorous"] = False
        return out

    def _dual_due(self, sch, info) -> bool:
        """Nonlinear models: is the full dual norm computed in this substep? Every ``nl_dual_every`` steps and at
        every trigger (OR): generalized-alpha substep, a change of the active faces or of the slipping faces since
        the last checked substep, the steps just after a fallback, the first step."""
        act = tuple(int(a) > 0 for a in info.get("n_active", []))
        slp = tuple(int(s) > 0 for s in info.get("n_slip", []))
        prev = getattr(self, "_nl_prev_sets", None)
        self._nl_prev_sets = (act, slp)
        every = max(1, int(self.s.nl_dual_every))
        since = self.stats["steps"] - self._last_fallback
        return bool(sch["ga"] or prev is None or prev != (act, slp) or 0 <= since <= AFTER_FALLBACK_STEPS
                    or self.stats["steps"] % every == 0)

    def _assemble(self, u):
        if not hasattr(self, "_nsolid"):
            self._nsolid = None
            try:
                from ..native_fem import enabled
                from ..native_fem.solid import NativeSolid

                if enabled():
                    self._nsolid = NativeSolid(self.fom.solid)
            except Exception:  # pragma: no cover
                self._nsolid = None
        return (self._nsolid or self.fom.solid).assemble(u, tangent=False)

    def _set_basis_nonlinear(self, Phi):
        """Nonlinear ROM: ECSW on the online training states (FOM states of the fallbacks and sampled accepted
        states, the last ECSW_WINDOW), warm-started Lawson-Hanson NNLS from the current element set
        (:func:`src.nonlinear.adaptive_rom.ecsw_update`); damping operator ``Kd = Phi^T K0 Phi`` (the Galerkin
        projection of the FOM's ``beta K0``)."""
        from ..nonlinear.adaptive_rom import ecsw_update
        from ..nonlinear.rom import ReducedObjectModel
        from .rom_builder import ECSW_TOL

        rom = self.rom
        U = np.stack(self.ecsw_states[-ECSW_WINDOW:], axis=1)
        U = np.concatenate([self._deformation_only(U[:, j])[:, None] for j in range(U.shape[1])], axis=1)
        # ecsw_update projects with Phi^T (Euclidean); the ROM's coordinates are the M-orthogonal projection
        # q = (Phi^T M Phi)^-1 Phi^T M u: pass U' = Phi (Phi^T Phi)^-1 q, for which Phi^T U' = q exactly
        m = self.m3
        Qm = np.linalg.solve(Phi.T @ (m[:, None] * Phi), Phi.T @ (m[:, None] * U))
        U = Phi @ np.linalg.solve(Phi.T @ Phi, Qm)
        E0, w0 = rom.rint.elements, rom.rint.weights
        if not hasattr(self, "_ecsw_cache"):
            self._ecsw_cache = {}
        E, w, info = ecsw_update(rom.solid, Phi, U, E0, w0, ECSW_TOL, warm_start=True, cache=self._ecsw_cache)
        self.last_ecsw = {k: v for k, v in info.items() if isinstance(v, (int, float, bool, str))}
        rom.rint = ReducedObjectModel(rom.solid, Phi, np.asarray(E, np.int64), np.asarray(w, float))
        rom.ecsw = (rom.rint.elements, rom.rint.weights)
        Kd = Phi.T @ (self.K @ Phi)
        nz = 6 + Phi.shape[1]
        rom.Kd = np.zeros((nz, nz))
        rom.Kd[6:, 6:] = 0.5 * (Kd + Kd.T)

    def _deformation_only(self, w: np.ndarray) -> np.ndarray:
        R6, m = self.R6, self.m3
        return w - R6 @ np.linalg.solve(R6.T @ (m[:, None] * R6), R6.T @ (m * w))

    # ------------------------------------------------------------ basis
    def _deformation(self, w: np.ndarray) -> np.ndarray:
        """Part of ``w`` M-orthogonal to the rigid modes and to the offline basis (the online direction; the
        offline basis need not be mass-orthonormal: the nonlinear grasp POD is Euclidean)."""
        if not hasattr(self, "_B0"):
            self._B0 = np.concatenate([self.R6, self.Phi0], axis=1)
            self._G0 = np.linalg.cholesky(self._B0.T @ (self.m3[:, None] * self._B0))
        B0, m = self._B0, self.m3
        y = np.linalg.solve(self._G0.T, np.linalg.solve(self._G0, B0.T @ (m * w)))
        w = w - B0 @ y
        return w - B0 @ np.linalg.solve(self._G0.T, np.linalg.solve(self._G0, B0.T @ (m * w)))  # twice is enough

    def _append(self, w: np.ndarray):
        """Append the online direction of the state ``w`` (Gram-Schmidt in the M product against the offline and
        online basis, twice); returns ``||p||_M / ||w||_M`` or None if ``w`` is in the span (to round-off)."""
        m = self.m3
        nw = float(np.sqrt(np.sum(m * w * w)))
        if nw <= 0.0:
            return None
        Ph = self.online
        # Gram-Schmidt against the whole basis [R6, Phi0, online], repeated while a pass still cancels a large part
        # of the vector (Kahan's criterion, "twice is enough" only without heavy cancellation): with residual norms
        # of 1e-8 of the state, projecting against the offline part and then the online part once each let the
        # online directions drift away from M-orthogonality to Phi0 (1e-9 at the 2nd fallback, 0.5 at the 8th:
        # a near-rigid soft mode, the cylinder lift blew up; README revision 2)
        d, nprev = w, nw
        for _ in range(6):
            d = self._deformation(d)
            for _ in range(2):
                if Ph.shape[1]:
                    d = d - Ph @ (Ph.T @ (m * d))
            nd = float(np.sqrt(np.sum(m * d * d)))
            if nd >= np.sqrt(0.5) * nprev or nd <= 1e-10 * nw:
                break
            nprev = nd
        rho = nd
        if rho <= 1e-10 * nw:
            return None
        col = d / rho
        B0 = self._B0
        self.orth_error = max(getattr(self, "orth_error", 0.0), float(np.abs(B0.T @ (m * col)).max()),
                              float(np.abs(Ph.T @ (m * col)).max()) if Ph.shape[1] else 0.0)
        self.online = np.concatenate([Ph, col[:, None]], axis=1)
        return rho / nw

    def _enrich(self, states) -> dict:
        """Add the online directions of the FOM states to the basis and update the reduced operators.

        Bounded growth: when the new directions would exceed the online cap ``r_online_max``, the online basis is
        rebuilt from the most recent FOM states (u, v, a) only, newest first, up to ``COMPRESS_KEEP`` of the cap
        (the newest state always in full), so the current FOM state is represented exactly and the next
        compression is several fallbacks away (Brand truncation by singular value, tried first, dropped directions
        of the newest state and gave re-projection errors of 25 to 65 %, README attempt 2; a window of the recent
        snapshots is the compression of Etter & Carlberg 2020 / Kerfriden et al. 2011)."""
        if self.s.compress == "pod":
            return self._enrich_pod(states)
        self._window = (self._window + [list(states)])[-max(1, self.r_online_max // 3 + 1):]
        r_now = self.online.shape[1]
        compressed = False
        added, rho = 0, []
        if r_now + len(states) > self.r_online_max:
            compressed = True
            keep = max(len(states), int(COMPRESS_KEEP * self.r_online_max))
            self.online = np.zeros((self.dim0, 0))
            kept = []
            for trip in reversed(self._window):
                if kept and self.online.shape[1] + len(trip) > keep:
                    break
                for w in trip:
                    rr = self._append(w)
                    if rr is not None:
                        added += 1
                        if not kept:
                            rho.append(rr)
                kept.insert(0, trip)
            self._window = kept
        else:
            for w in states:
                rr = self._append(w)
                if rr is not None:
                    added += 1
                    rho.append(rr)
        if added or compressed:
            Phi = np.concatenate([self.Phi0, self.online], axis=1)
            self._set_basis(Phi, appended=None if compressed else added)
        if compressed:
            self.stats["compressions"] = self.stats.get("compressions", 0) + 1
        return {"added": added, "rho_rel": rho, "r_online": int(self.online.shape[1]), "compressed": compressed}

    def _enrich_pod(self, states) -> dict:
        """Bounded online basis by POD (``compress="pod"``). Below the cap the online directions of the FOM states
        are appended as in :meth:`_enrich` (bordered operators). When they would exceed the cap ``r_online_max``,
        the online basis is rebuilt with exactly ``r_online_max`` directions: first the newest FOM state (u, v, a),
        exactly (so the restart of the ROM from it has no re-projection error), then the leading modes of the
        mass-weighted POD of every earlier FOM snapshot (method of snapshots on ``S^T M S``), in the M-orthogonal
        complement of the offline basis and of the newest state. A snapshot ``w`` enters as its online part
        relative to the whole state, ``p = P_off w / ||w||_M`` (``P_off`` the M-orthogonal projection out of
        ``[R6, Phi0]``), so u, v and a weigh the same whatever their units, and a state the offline basis already
        represents weighs nothing. The snapshot history is then replaced by its projection on the new online
        basis (``V_on U_c Sigma_c`` from the SVD of ``V_on^T M [S, p_new]``): what the truncation dropped is gone,
        as in any POD truncation (incremental POD, Brand 2006 / Oxberry et al. 2017, with the newest snapshots
        enforced)."""
        m = self.m3
        snaps = []
        for w in states:
            nw = float(np.sqrt(np.sum(m * w * w)))
            if nw > 0.0:
                snaps.append(self._deformation(w) / nw)
        r_now = self.online.shape[1]
        added, rho = 0, []
        if r_now + len(states) <= self.r_online_max:
            for w in states:
                rr = self._append(w)
                if rr is not None:
                    added += 1
                    rho.append(rr)
            self._pod_new.extend(snaps)
            if added:
                self._set_basis(np.concatenate([self.Phi0, self.online], axis=1), appended=added)
            return {"added": added, "rho_rel": rho, "r_online": int(self.online.shape[1]), "compressed": False}
        S = np.concatenate([self._pod_hist] + [p[:, None] for p in self._pod_new], axis=1)
        self.online = np.zeros((self.dim0, 0))
        for w in states:  # the newest FOM state, exactly
            rr = self._append(w)
            if rr is not None:
                added += 1
                rho.append(rr)
        n_keep = self.r_online_max - self.online.shape[1]
        energy = 1.0
        if S.shape[1] and n_keep > 0:
            B0, G0 = self._B0, self._G0
            P = S
            for _ in range(2):  # out of [R6, Phi0] and the newest state, M-orthogonally (twice is enough)
                P = P - B0 @ np.linalg.solve(G0.T, np.linalg.solve(G0, B0.T @ (m[:, None] * P)))
                if self.online.shape[1]:
                    P = P - self.online @ (self.online.T @ (m[:, None] * P))
            lam, V = np.linalg.eigh(P.T @ (m[:, None] * P))
            lam, V = lam[::-1], V[:, ::-1]
            pos = lam > 0.0
            lam, V = lam[pos], V[:, pos]
            energy = float(lam[:n_keep].sum() / lam.sum()) if lam.size else 1.0
            for j in range(min(n_keep, lam.size)):
                self._append(P @ (V[:, j] / np.sqrt(lam[j])))
        allS = np.concatenate([S] + [p[:, None] for p in snaps], axis=1)
        C = self.online.T @ (m[:, None] * allS)
        Uc, sc, _ = np.linalg.svd(C, full_matrices=False)
        self._pod_hist = self.online @ (Uc * sc)
        self._pod_new = []
        self._set_basis(np.concatenate([self.Phi0, self.online], axis=1), appended=None)
        self.stats["compressions"] = self.stats.get("compressions", 0) + 1
        return {"added": added, "rho_rel": rho, "r_online": int(self.online.shape[1]), "compressed": True,
                "pod_energy_kept": energy}

    def _project(self, w: np.ndarray) -> np.ndarray:
        rom = self.rom
        return np.linalg.solve(rom.Mr, rom.B.T @ (self.m3 * w))

    def _set_basis(self, Phi: np.ndarray, appended: int | None = None) -> None:
        """New deformation basis: the reduced operators of :meth:`DynamicFEMObject._setup_rom_dynamic`. With
        ``appended`` (linear models) the old columns are unchanged and the operators are bordered with the new
        columns only (``Kr``, ``Mr``, gravity and drag maps, contact rows, ``K B``); otherwise rebuilt (new epoch)."""
        rom = self.rom
        m = self.m3
        Bo = rom.B
        nzo = Bo.shape[1]
        border = bool(appended) and self.linear and nzo + appended == 6 + Phi.shape[1] \
            and self._KB is not None and self._KB.shape[1] == nzo
        if border:
            Dl = Phi[:, -appended:]
            MD, KD = m[:, None] * Dl, self.K @ Dl
            nzn = nzo + appended

            def bordered(Ao, X, Y):
                An = np.empty((nzn, nzn))
                An[:nzo, :nzo] = Ao
                An[:nzo, nzo:] = X
                An[nzo:, :nzo] = X.T
                An[nzo:, nzo:] = 0.5 * (Y + Y.T)
                return An

            rom.Kr = bordered(rom.Kr, Bo.T @ KD, Dl.T @ KD)
            rom.Mr = bordered(rom.Mr, Bo.T @ MD, Dl.T @ MD)
            rom.Phi = Phi
            rom.B = np.concatenate([Bo, Dl], axis=1)
            rom.Bc = np.ascontiguousarray(rom.B[rom.contact.local_dofs])
            sumd = MD.reshape(-1, 3, appended).sum(axis=0)  # (3, k): sum over the nodes of m D per component
            rom._G3 = np.concatenate([rom._G3, sumd.T], axis=0)
            rom.drag_T = np.concatenate([rom.drag_T, sumd / rom.mass_total], axis=1)
            self._KB = np.concatenate([self._KB, KD], axis=1)
        else:
            rom.Phi = Phi
            rom.B = np.concatenate([rom.R6, Phi], axis=1)
            rom.Bc = np.ascontiguousarray(rom.B[rom.contact.local_dofs])
            rom.Mr = rom.B.T @ (m[:, None] * rom.B)
            rom._G3 = np.stack([rom.B.T @ (m * np.tile(e, m.size // 3)) for e in np.eye(3)], axis=1)
            rom.drag_T = np.stack([(m[c::3, None] * rom.B[c::3]).sum(axis=0) for c in range(3)]) / rom.mass_total
            if self.linear:
                self._KB = self.K @ rom.B
                rom.Kr = rom.B.T @ self._KB
                rom.Kr = 0.5 * (rom.Kr + rom.Kr.T)
            else:
                self._set_basis_nonlinear(Phi)
            self._epoch += 1  # the dual-norm data of every cached step size are rebuilt when next used
        rom._r = Phi.shape[1]
        rom.z, rom.vr, rom.ar = np.zeros(rom.B.shape[1]), np.zeros(rom.B.shape[1]), np.zeros(rom.B.shape[1])
        rom._set_gravity()
        if rom._native is not None:
            from ..native_fem.accelerate import accelerator

            rom._native = accelerator(rom)

    def summary(self) -> dict:
        recs = self.records
        names = [f.name for f in self.ind_contact.targets]
        return {**self.stats, "r_final": int(self.rom.Phi.shape[1]), "r_offline": int(self.Phi0.shape[1]),
                "faces": names, "outputs": [names[k] for k in self._output_index(self.ind_contact)],
                "decision": self.s.decision, "wrench": bool(self.s.wrench),
                "orth_error": float(getattr(self, "orth_error", 0.0)),
                "accepted_without_fom": int(sum(1 for r in recs if r["accept"])),
                "monotone_steps": int(sum(1 for r in recs if r["monotone"])),
                "rigorous_steps": int(sum(1 for r in recs if r.get("rigorous"))),
                "exact_steps": int(sum(1 for r in recs if r["exact"])),
                "consistent_steps": int(sum(1 for r in recs if r.get("consistent"))),
                "solves_fom_steps": int(sum(1 for r in recs if r.get("solves_fom")))}


def h_of(sch: dict) -> float:
    return float(sch["h"])


def _base_step(obj, pads, support):
    """``DynamicFEMObject.step`` itself (a subclass's wrapper, e.g. the tennis ball's restitution, runs once
    around the whole self-verified step, not inside it)."""
    from .fem_dynamic import DynamicFEMObject

    return DynamicFEMObject.step(obj, pads, support)


def _contact_copy(c):
    """Independent Python :class:`FaceContact` with the same surface (for evaluations that must not touch the
    object's contact history)."""
    from ..nonlinear.face_contact import FaceContact

    out = FaceContact.__new__(FaceContact)
    out.__dict__.update({k: v for k, v in c.__dict__.items() if not k.startswith("_native")})
    out.anchor, out.state = list(c.anchor), list(c.state)
    for name in ("gap0", "vimp", "sprev"):
        setattr(out, name, list(getattr(c, name)))
    out.faces, out.targets = list(c.faces), list(c.targets)
    out.last_info = {}
    return out
