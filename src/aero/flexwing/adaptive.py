"""Self-verifying (adaptive) modal reduced model of the elastic wing, with a rigorous a posteriori error bound of
the structural subproblem.

Reduced model: the clamped modal basis of :class:`~src.aero.flexwing.structure.ElasticWing` (the first
``n_modes`` mass-normalised modes per half), coupled with the 6-DoF rigid body and the unsteady vortex lattice
by :class:`~src.aero.flexwing.aircraft.FlexibleAircraft`; the elastic rows are integrated with the Newmark average
acceleration (trapezoidal) rule, ``gamma = 1/2``, ``beta = 1/4``. The full model is the same aircraft with the
full FE beam (identity basis, 100 DOFs per half), the same integrator and the same loads.

Every step (:meth:`AdaptiveFlexibleAircraft.step`)
---------------------------------------------------
1. ROM step (unchanged reduced coupled solve).
2. Residual of the FULL FE beam equations at the lifted end state ``u = Phi eta``, ``v = Phi eta_d``,
   ``a = Phi eta_dd`` (Newmark kinematics hold exactly for the lifted state, the basis is linear):

       r = g - M_s a - C v - K u,     g = Q_aero + M_et g_b + A_et (w x v_b) - (M_er + A_er) acc_rigid,

   with the aerodynamic, gravity and apparent-mass loads of the step (evaluated at the start of the step, as the
   integrator does) and the rigid-body accelerations the ROM produced, all in the full FE coordinates.
   ``M_s = M + A_ee`` (beam plus apparent mass, SPD), ``C`` the modal damping of the full beam (PSD), ``K`` the
   clamped beam stiffness (SPD). Galerkin: ``Phi^T r = 0`` to round-off (checked in the tests).
3. Exact local error (one full FE step from the lifted start state with the same loads minus the ROM step):
   ``delta_a = S^-1 r``, ``delta_u = dt^2/4 delta_a``, ``delta_v = dt/2 delta_a`` with ``S = M_s + dt/2 C + dt^2/4 K``,
   hence in the energy norm of the step operator ``A = 4/dt^2 S = 4/dt^2 M_s + 2/dt C + K``

       ||delta_u||_A = ||r||_{A^-1}            (equality, computed exactly with the factorised full beam S),

   and for a linear output ``l`` (root bending moment, tip deflection) the exact local output error
   ``l . delta_u`` and its bound ``|l . delta_u| <= ||l||_{A^-1} ||r||_{A^-1}`` (Cauchy-Schwarz in the A product,
   the output bound of Rozza, Huynh & Patera 2008).
4. Global bound (accumulated over the run) of the structural subproblem: the error ``e`` between the full FE beam
   driven by the same load sequence ``g_k`` from the same lifted initial state and the lifted ROM obeys the
   trapezoidal rule with the forcing ``r``; the homogeneous trapezoidal map is a contraction in the energy norm
   ``||(u, v)||_H^2 = u^T K u + v^T M_s v`` (C PSD), which gives

       ||e_N||_H <= sum_{k=1..N} ||r_{k-1} + r_k||_{A^-1}   (r_0 = 0)   <= 2 sum_k ||delta_u_k||_A,
       |l(e_u,N)| <= ||l||_{K^-1} ||e_N||_H.

   (Derivation in ``results/validation/adaptive_rom/flexible_wing.md``.)
5. Decision (an estimator, not a bound): the quasi-static (mode-acceleration) estimate of the accumulated output error
   ``l . K^-1 r`` (dual-weighted residual with the static adjoint ``K^-1 l``; the truncated modes are far above the load
   frequencies, so their error is the static response to the residual) and the exact one-step output error; a fallback
   is called when either exceeds the accepted error (:class:`AdaptiveSettings`, 0.25 % of the 1 g trim root bending
   moment and tip deflection: the discretisation uncertainty of the full FE beam).
6. Fallback: the step is re-solved with the full FE beam coupled with the rigid body (same aero loads: they are
   linear in the basis and therefore identical at the lifted state), from the lifted start state (u, v, a), the
   full end displacement of each half is added to that half's basis in the mass inner product (the first
   ``n_modes`` clamped modes are kept, the enrichment is the incremental POD, Brand 2002/2006, of the snapshot
   components M-orthogonal to the modes, capped at ``r_max`` per half with Brand's truncation), the reduced
   matrices are rebuilt (Galerkin projections of the full beam, lattice and coupling matrices) and the state
   (u, v, a) is re-projected M-orthogonally. Below the cap the full end state lies in the new span (u, v and a
   differ from the lifted ROM state only by multiples of the one full acceleration correction), so the
   re-projection is exact and the residual of that step is zero.

Not covered by the bound: the two-way coupling. The aero loads and the rigid-body accelerations depend on the
elastic state, so the full coupled model would see other loads than the ROM; the bound is for the structural
subproblem under the load sequence the ROM run produced.
"""

from __future__ import annotations

import dataclasses
import math
import time
from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla

from ...nonlinear.adaptive_rom import IncrementalPOD
from ..dynamics import G
from .aircraft import FlexibleAircraft, FlexState, GliderControls
from .beam import NDOF
from .structure import ElasticWing


@dataclass
class AdaptiveSettings:
    """Accepted errors and limits of the adaptive modal wing (reasons in ``results/validation/adaptive_rom/flexible_wing.md``)."""

    fallback: bool = True          # False: pure modal ROM, bounds only monitored
    tol_root_moment: float = 0.0025  # [-] accepted root bending moment error, fraction of the 1 g trim moment
    tol_tip: float = 0.0025          # [-] accepted tip deflection error, fraction of the 1 g trim tip deflection
    r_max: int = 24                # basis size cap per half, modes included
    rank_tol: float = 1e-10        # snapshot in the span below this relative M-norm of its new component
    reference: bool = False        # validation only: integrate the full FE beam under the ROM's loads alongside


class AdaptiveFlexibleAircraft(FlexibleAircraft):
    """:class:`FlexibleAircraft` with a modal wing that checks every step against the full FE beam."""

    def __init__(self, config, *, settings: AdaptiveSettings | None = None, M_ref: float | None = None,
                 tip_ref: float | None = None, **kw) -> None:
        if config.wing is None or config.wing.full:
            raise ValueError("the adaptive model needs a modal wing (n_modes not None)")
        super().__init__(config, **kw)
        self.settings = settings or AdaptiveSettings()
        wing = self.wing
        self.n_modes = list(wing.sizes)
        self.V0 = [h["Phi"].copy() for h in wing.halves]          # the clamped modes (kept)
        self.pods = [IncrementalPOD(np.zeros((b.ndof, 0)), np.zeros(0), W=b.M,
                                    r_max=max(self.settings.r_max - m, 0), rank_tol=self.settings.rank_tol)
                     for b, m in zip(wing.beams, self.n_modes)]
        # full model: same aircraft, identity basis
        wing_full = ElasticWing(wing.beams, wing.frames, n_modes=None, zeta=wing.zeta)
        self.cfg_full = dataclasses.replace(config, wing=wing_full)
        self.full = FlexibleAircraft(self.cfg_full, **kw)
        F, aF = self.full, self.full.aero
        nd = [b.ndof for b in wing.beams]
        self.nd = nd
        self.sl = [slice(0, nd[0]), slice(nd[0], nd[0] + nd[1])]
        dt = self.dt
        MF = F.M_total
        self.MF_ee, self.MF_er = MF[6:, 6:], MF[6:, :6]
        self.KF, self.CF = F.K, F.C
        SF = self.MF_ee + 0.5 * dt * self.CF + 0.25 * dt * dt * self.KF
        off = max(np.abs(SF[self.sl[0], self.sl[1]]).max(), np.abs(SF[self.sl[1], self.sl[0]]).max())
        if off != 0.0:
            raise RuntimeError("full step operator is not block-diagonal per half")
        # per half: the step operator S_h (inverse, SPD) and the stiffness (for the output norms)
        self.SF_inv = []
        self.KF_inv = []
        self.L_inv = np.zeros((sum(nd), sum(nd)))   # S = L L^T per half: ||r||_{S^-1} = ||L^-1 r||
        for h in range(2):
            Sh = SF[self.sl[h], self.sl[h]]
            Sh = 0.5 * (Sh + Sh.T)
            Lc = np.linalg.cholesky(Sh)
            Li = sla.solve_triangular(Lc, np.eye(nd[h]), lower=True)
            self.L_inv[self.sl[h], self.sl[h]] = Li
            self.SF_inv.append(Li.T @ Li)
            self.KF_inv.append(np.linalg.inv(self.KF[self.sl[h], self.sl[h]]))
        # full elastic load map: Q = G_all [F_strip, M_camber, L_rate, M_rate] of the wing strips
        wing_strips = np.flatnonzero(aF.half >= 0)
        self.wing_strips = (slice(int(wing_strips[0]), int(wing_strips[-1]) + 1)
                            if np.all(np.diff(wing_strips) == 1) else wing_strips)
        ws = wing_strips
        self.G_all = np.vstack([aF.Phi_M[ws].reshape(3 * len(ws), -1), aF.TH[ws].reshape(3 * len(ws), -1),
                                aF.Jh[ws][:, 6:], aF.Ja[ws][:, 6:]]).T
        self.Met_F = wing_full.M_er_t                    # (200, 3) gravity map
        self.Aet_F = aF.M_app[6:, :3]                    # apparent-mass relative-acceleration term
        # outputs: root bending moment and tip deflection of each half (linear functionals of the free DOFs)
        self.l_root, self.l_tip = [], []
        for b in wing.beams:
            ke, _ = b._element(b.s[0], b.s[1])
            f = b.full_vector(np.eye(b.ndof))
            self.l_root.append((ke @ f[:2 * NDOF])[1])
            self.l_tip.append(b.nodal(np.eye(b.ndof))[-1, 0])
        self.lA_root = [0.5 * dt * math.sqrt(l @ Si @ l) for l, Si in zip(self.l_root, self.SF_inv)]
        self.lA_tip = [0.5 * dt * math.sqrt(l @ Si @ l) for l, Si in zip(self.l_tip, self.SF_inv)]
        self.lK_root = [math.sqrt(l @ Ki @ l) for l, Ki in zip(self.l_root, self.KF_inv)]
        self.lK_tip = [math.sqrt(l @ Ki @ l) for l, Ki in zip(self.l_tip, self.KF_inv)]
        # static adjoints K^-1 l: quasi-static (mode-acceleration) estimate l . K^-1 r of the accumulated output error
        self.w_root = [Ki @ l for l, Ki in zip(self.l_root, self.KF_inv)]
        self.w_tip = [Ki @ l for l, Ki in zip(self.l_tip, self.KF_inv)]
        c = 0.25 * dt * dt
        self.D = [np.stack([c * Si @ lr, c * Si @ lt, wr, wt]) for Si, lr, lt, wr, wt in
                  zip(self.SF_inv, self.l_root, self.l_tip, self.w_root, self.w_tip)]
        self.D_all = np.zeros((8, sum(nd)))       # rows: half 0 (root, tip, est root, est tip), half 1 (same)
        for h in range(2):
            self.D_all[4 * h:4 * h + 4, self.sl[h]] = self.D[h]
        # reference values of the accepted errors: the 1 g trim root bending moment [N m] and tip deflection [m]
        self.M_ref = M_ref
        self.tip_ref = tip_ref
        self._basis_products()
        # bookkeeping
        self.y_prev = np.zeros(sum(nd))          # whitened residual L^-1 r of the previous step
        self.bound_H = 0.0          # global bound of ||e||_H
        self.fom_steps = 0
        self.basis_updates = 0
        self.indicator_wall = 0.0
        self.fallback_wall = 0.0
        self._log: list[tuple] = []
        self._ref_log: list[tuple] = []
        self.events: list[dict] = []
        self.ref = None
        if self.settings.reference:
            self.ref = self._lift(self.state)

    # ------------------------------------------------------------ basis helpers
    def _basis_products(self) -> None:
        """Full-coordinate products of the current basis (for the residual) and the full basis matrix."""
        B = self.wing.basis()
        self.B = B
        self.MB = self.MF_ee @ B
        self.CB = self.CF @ B
        self.KB = self.KF @ B
        # the residual is linear in v = [F_strip, M_camber, L_rate, M_rate (wing strips), g_b, w x v_b, acc_rigid,
        # eta_dd, eta_d, eta]: r = R v. Per step only the whitened residual y = L^-1 r = (L^-1 R) v (the energy
        # norms are ||y||) and the outputs D r = (D R) v are formed.
        R = np.hstack([self.G_all, self.Met_F, self.Aet_F, -self.MF_er, -self.MB, -self.CB, -self.KB])
        self.R_all = R
        self.LR = np.ascontiguousarray(self.L_inv @ R)
        self.DR = np.ascontiguousarray(self.D_all @ R)

    def _lift(self, s: FlexState) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.B @ s.eta, self.B @ s.eta_d, self.B @ s.eta_dd

    def full_eta(self) -> np.ndarray:
        """Current elastic state in the full FE free DOFs of both halves (for drawing and logging)."""
        return self.B @ self.state.eta

    def sizes(self) -> list[int]:
        return list(self.wing.sizes)

    def reset_bookkeeping(self) -> None:
        """Start the global bound and the reference at the current state (after the caller set the initial state)."""
        self.y_prev = np.zeros(sum(self.nd))
        self.bound_H = 0.0
        if self.settings.reference:
            self.ref = self._lift(self.state)

    # ------------------------------------------------------------ residual
    def full_elastic_load(self, s: FlexState, out, v_b: np.ndarray) -> np.ndarray:
        """Elastic rows of :meth:`loads` in the full FE coordinates (aero, gravity, apparent-mass term)."""
        R = s.R if not self.clamped else self.R_clamped
        w_b = s.w if not self.clamped else np.zeros(3)
        g_b = R.T @ np.array([0.0, 0.0, -G * self.g_scale]) if self.gravity else np.zeros(3)
        ws = self.wing_strips
        vec = np.concatenate([out.F_strip[ws].ravel(), out.M_camber[ws].ravel(), out.L_rate[ws], out.M_rate[ws]])
        return self.G_all @ vec + self.Met_F @ g_b + self.Aet_F @ np.cross(w_b, v_b)

    def residual(self, gF: np.ndarray, acc_r: np.ndarray, s: FlexState) -> np.ndarray:
        return gF - self.MF_er @ acc_r - self.MB @ s.eta_dd - self.CB @ s.eta_d - self.KB @ s.eta

    def residual_vector(self, s_start: FlexState, out, v_b: np.ndarray, acc_r: np.ndarray, s: FlexState) -> np.ndarray:
        """The vector ``v`` of the step with ``r = R v`` (start-of-step loads, end state ``s``)."""
        R = s_start.R if not self.clamped else self.R_clamped
        w, v = (s_start.w if not self.clamped else (0.0, 0.0, 0.0)), v_b
        gs = -G * self.g_scale if self.gravity else 0.0
        common = np.empty(12)
        common[:3] = gs * R[2]                     # R^T [0, 0, -g n]
        common[3] = w[1] * v[2] - w[2] * v[1]      # w x v_b
        common[4] = w[2] * v[0] - w[0] * v[2]
        common[5] = w[0] * v[1] - w[1] * v[0]
        common[6:] = acc_r
        ws = self.wing_strips
        return np.concatenate([out.F_strip[ws].ravel(), out.M_camber[ws].ravel(), out.L_rate[ws], out.M_rate[ws],
                               common, s.eta_dd, s.eta_d, s.eta])

    def residual_fast(self, s_start: FlexState, out, v_b: np.ndarray, acc_r: np.ndarray, s: FlexState) -> np.ndarray:
        """Same residual as :meth:`residual` through the stacked matrix (tests)."""
        return self.R_all @ self.residual_vector(s_start, out, v_b, acc_r, s)

    def _solve_S(self, r: np.ndarray) -> np.ndarray:
        z = np.empty_like(r)
        for h in range(2):
            z[self.sl[h]] = self.SF_inv[h] @ r[self.sl[h]]
        return z

    # ------------------------------------------------------------ step
    LOG_KEYS = ("t", "local_A", "local_root", "local_tip", "local_root_bound", "local_tip_bound", "est_root",
                "est_tip", "bound_H", "fallback", "r0", "r1")

    def step(self, ctrl: GliderControls, wind_world: np.ndarray | None = None) -> None:
        t0 = time.perf_counter()
        set_ = self.settings
        s = self.state
        dt = self.dt
        if wind_world is None:
            wind_world = np.zeros((self.aero.n, 3))
        rhs, out, v_b, T, V = self.loads(s, ctrl, wind_world)
        s_start = s.copy()
        acc = self.accelerations(s, rhs)
        self.advance(s, acc, out, V)
        t1 = time.perf_counter()
        vec = self.residual_vector(s_start, out, v_b, acc[:6], s)
        o = np.abs(self.DR @ vec)     # half 0: local root, local tip (exact), estimate root, estimate tip; half 1
        tol_root, tol_tip = set_.tol_root_moment * self.M_ref, set_.tol_tip * self.tip_ref
        over = max(o[0], o[2], o[4], o[6]) > tol_root or max(o[1], o[3], o[5], o[7]) > tol_tip
        fell_back = False
        fb_dt = 0.0
        gF = None
        if over and set_.fallback:
            t2 = time.perf_counter()
            fell_back = True
            gF = self.full_elastic_load(s_start, out, v_b)
            r, acc = self._fallback(s_start, rhs, gF, out, V, o.reshape(2, 4))
            y = self.L_inv @ r
            o = np.abs(self.D_all @ r)
            fb_dt = time.perf_counter() - t2
            self.fallback_wall += fb_dt
        else:
            y = self.LR @ vec
        # local energy-norm error ||r||_{A^-1} = dt/2 ||L^-1 r|| and the global bound sum ||r_{k-1} + r_k||_{A^-1}
        hdt = 0.5 * self.dt
        ys = y + self.y_prev
        self.bound_H += hdt * math.sqrt(float(ys @ ys))
        self.y_prev = y
        n0 = self.nd[0]
        l0, l1 = hdt * math.sqrt(float(y[:n0] @ y[:n0])), hdt * math.sqrt(float(y[n0:] @ y[n0:]))
        self._log.append((self.t + self.dt, math.hypot(l0, l1), max(o[0], o[4]), max(o[1], o[5]),
                          max(self.lA_root[0] * l0, self.lA_root[1] * l1), max(self.lA_tip[0] * l0, self.lA_tip[1] * l1),
                          max(o[2], o[6]), max(o[3], o[7]), self.bound_H, fell_back, self.wing.sizes[0],
                          self.wing.sizes[1]))
        if self.ref is not None:
            self._reference_step(self.full_elastic_load(s_start, out, v_b) if gF is None else gF, acc[:6])
        self.indicator_wall += time.perf_counter() - t1 - fb_dt   # includes the validation reference if on
        self._finish(t0, rhs, out, v_b, T, wind_world, acc[:3])

    def _outputs(self, r: np.ndarray) -> np.ndarray:
        """|exact local output errors| and |quasi-static estimates| of both halves from the residual: by the
        symmetry of S and K, ``l . delta_u = (dt^2/4 S^-1 l) . r`` and ``l . K^-1 r = (K^-1 l) . r``."""
        return np.abs(np.stack([self.D[h] @ r[sl] for h, sl in enumerate(self.sl)]))

    @property
    def log(self) -> dict:
        """Per-step record as arrays (bounds, estimates, fallbacks, basis sizes; ``ref_*`` with the validation reference)."""
        A = np.array(self._log, float).reshape(-1, len(self.LOG_KEYS))
        out = {k: A[:, i] for i, k in enumerate(self.LOG_KEYS)}
        out["fallback"] = out["fallback"].astype(bool)
        out["bound_root"] = max(self.lK_root) * out["bound_H"]
        out["bound_tip"] = max(self.lK_tip) * out["bound_H"]
        if self._ref_log:
            R = np.array(self._ref_log, float)
            out.update(ref_H=R[:, 0], ref_root=R[:, 1], ref_tip=R[:, 2])
        return out

    def _reference_step(self, gF: np.ndarray, acc_r: np.ndarray) -> None:
        """Validation: full FE beam (structure only) under the ROM's load sequence, and its error to the lifted ROM."""
        u, v, a = self.ref
        dt = self.dt
        g = gF - self.MF_er @ acc_r
        rhs = g - self.CF @ (v + 0.5 * dt * a) - self.KF @ (u + dt * v + 0.25 * dt * dt * a)
        a1 = self._solve_S(rhs)
        u = u + dt * v + 0.25 * dt * dt * (a + a1)
        v = v + 0.5 * dt * (a + a1)
        self.ref = (u, v, a1)
        uR, vR, _ = self._lift(self.state)
        eu, ev = u - uR, v - vR
        self._ref_log.append((math.sqrt(max(float(eu @ (self.KF @ eu) + ev @ (self.MF_ee @ ev)), 0.0)),
                              max(abs(float(self.l_root[h] @ eu[self.sl[h]])) for h in range(2)),
                              max(abs(float(self.l_tip[h] @ eu[self.sl[h]])) for h in range(2))))

    def _fallback(self, s_start: FlexState, rhs, gF, out, V, o):
        """Full FE beam step from the lifted start state, basis update, re-projection; returns the residual at the
        re-projected state and the accelerations of the accepted (full) step."""
        u0, v0, a0 = self._lift(s_start)
        sF = FlexState(s_start.p, s_start.v, s_start.q, s_start.w, u0, v0, a0, s_start.lag)
        rhs_full = np.concatenate([rhs[:6], gF])
        accF = self.accelerations(sF, rhs_full, S_inv=self.full.S_inv, C=self.CF, K=self.KF)
        self.advance(sF, accF, out, V)
        self.fom_steps += 1
        uF, vF, aF = sF.eta, sF.eta_d, sF.eta_dd
        infos = []
        Phis = []
        for h, b in enumerate(self.wing.beams):
            sl = self.sl[h]
            V0 = self.V0[h]
            p = uF[sl] - V0 @ (V0.T @ (b.M @ uF[sl]))        # component M-orthogonal to the modes
            infos.append(self.pods[h].add(p))
            Psi = self.pods[h].Phi
            Psi = Psi - V0 @ (V0.T @ (b.M @ Psi))             # round-off: keep the enrichment M-orthogonal to the modes
            Phis.append(np.hstack([V0, Psi]))
        self.wing.set_basis(Phis)
        self.rebuild()
        self._basis_products()
        self.basis_updates += 1
        # re-projection in the mass inner product of each half
        eta, eta_d, eta_dd = [], [], []
        for h, b in enumerate(self.wing.beams):
            sl, Phi = self.sl[h], Phis[h]
            P = Phi.T @ b.M
            eta.append(P @ uF[sl])
            eta_d.append(P @ vF[sl])
            eta_dd.append(P @ aF[sl])
        s = self.state
        s.p, s.v, s.q, s.w, s.lag = sF.p, sF.v, sF.q, sF.w, sF.lag
        s.eta, s.eta_d, s.eta_dd = np.concatenate(eta), np.concatenate(eta_d), np.concatenate(eta_dd)
        r = self.residual(gF, accF[:6], s)
        uR = self.B @ s.eta
        self.events.append({"t": self.t + self.dt, "local_root_Nm": float(o[:, 0].max()), "local_tip_m": float(o[:, 1].max()),
                            "estimate_root_Nm": float(o[:, 2].max()), "estimate_tip_m": float(o[:, 3].max()),
                            "sizes": list(self.wing.sizes), "reprojection_error_rel": float(
                                np.linalg.norm(uR - uF) / max(np.linalg.norm(uF), 1e-300)),
                            "cap_active": [bool(i["cap_active"]) for i in infos],
                            "rho_rel": [float(i["rho_rel"]) for i in infos]})
        return r, accF

    def summary(self) -> dict:
        L = self.log
        return {"fom_steps": self.fom_steps, "basis_updates": self.basis_updates, "sizes": list(self.wing.sizes),
                "steps": self.steps, "bound_H_final": self.bound_H,
                "bound_root_final_Nm": max(self.lK_root) * self.bound_H,
                "bound_tip_final_m": max(self.lK_tip) * self.bound_H,
                "local_root_max_Nm": float(L["local_root"].max()) if len(L["t"]) else 0.0,
                "local_tip_max_m": float(L["local_tip"].max()) if len(L["t"]) else 0.0,
                "estimate_root_max_Nm": float(L["est_root"].max()) if len(L["t"]) else 0.0,
                "estimate_tip_max_m": float(L["est_tip"].max()) if len(L["t"]) else 0.0,
                "indicator_wall_s": self.indicator_wall, "fallback_wall_s": self.fallback_wall,
                "tol_root_Nm": self.settings.tol_root_moment * self.M_ref, "tol_tip_m": self.settings.tol_tip * self.tip_ref,
                "r_max": self.settings.r_max}
