"""Linear elastic FEM object with implicit dynamics and DEM-style contact, full or reduced.

The object of :class:`~src.grasp.fem_object.FEMObject` (T10 mesh, linear elastic, penalty contact with
regularised Coulomb friction against the rigid pads and the support), integrated in time instead of
solved quasi-statically:

    M a + C v + K u = f_c(u, v) + f_g + f_d,      C = α M + β K   (Rayleigh damping),

with backward Euler over the control step ``dt``: ``u₁ = u₀ + Δ``, ``v₁ = Δ / dt``, so each step solves

    R(Δ) = M (Δ - dt v₀) / dt² + C Δ / dt + K (u₀ + Δ) - f_c(u₀ + Δ) - f_g = 0

by Newton. The default ``α = 0``: the mass-proportional term would damp the rigid-body motion (a free
object would slow down as in a viscous medium); ``β K₀`` acts on the deformation only. Dissipation of
the rigid motion comes from the contact (friction and an optional dashpot on the friction stick
spring, off by default, :mod:`src.nonlinear.face_contact`; the contact gets the substep ``h`` and evaluates the point
velocities ``(x₁ - x₀) / h``) and from an optional air drag ``f_d`` (``drag_coefficient``, explicit,
on the mass-weighted mean velocity, see :meth:`DynamicFEMObject._drag_force`). Backward Euler is unconditionally stable, so ``dt`` is the control step for every
material (foam to stiff plastic); vibrations faster than ``1 / dt`` are damped out, which suits a
grasp. The mass makes the operator ``A = M / dt² + C / dt + K`` regular even for the free object, so
the support releasing or the object hanging in the pads needs no special treatment.

Contact is the DEM (Cundall-Strack) law already used by the quasi-static model: a normal spring on
the penetration, a tangential spring on the sliding since the last committed state, capped at the
effective friction coefficient times the normal force (stick below the cap, slip at it).

Impacts (:meth:`DynamicFEMObject._impact_control`): while a contact point is in an impact (active with a
normal speed ``|δ̇| > V_IMPACT``), the substep is limited to ``T_c / N_c``, ``T_c = π √(M / k_n)`` the
contact time of the object's mass ``M`` on the summed normal penalty stiffness ``k_n`` of the active
points and ``N_c = impact_substeps`` (default 20); a converged substep coarser than that is rejected and
repeated. Approaching points (predicted time to contact ``g / δ̇``) shorten the substeps towards the
touch. Substep sizes are powers of two of ``dt`` (the full model keeps one factorised operator per size).

Gravity is the lumped-mass load ``f_g = m ⊗ g`` (free fall exactly at ``g``; the quasi-static settle of
the rest state still uses the consistent load). In the full nonlinear model the stiffness-proportional
damping acts on the non-rigid part of the increment only, ``β/h K₀ P Δ``, ``P = I - R₆ (R₆ᵀ M R₆)⁻¹ R₆ᵀ M``
with the rigid modes ``R₆`` of the midpoint configuration ``u₀ + Δ/2`` of the substep (where a finite
rotation increment is exactly rigid), so a spinning object is not braked (K₀ annihilates the rigid modes
of the reference configuration only).

Floating frame (reduced models and the full linear model): the state lives in body coordinates ``y`` with
``x = p + Q (y - X_c)`` in the world; the rigid modes of these models are linearised (a rotation ``a``
moves a point by ``a × r``, which stretches the body by ``√(1 + |a|²)``, and the linear stiffness takes a
finite rotation for a strain), so after every committed substep the rigid part of the state (translation
``t``, rotation ``a``) moves into the frame, ``p ← p + Q t``, ``Q ← Q exp([a]×)``, and the state, its
velocity and the contact faces are expressed in the new body coordinates (:meth:`DynamicFEMObject._rebase`).
Within a substep the frame stands still (no fictitious forces); a substep turns the body by at most
``FRAME_THETA_MAX``, so the linearisation error is below ``θ²/2`` of the size. The pads and the support
are mapped into the body coordinates, gravity is ``Qᵀ g``, and the state given out (centre, rotation,
forces, surface) is mapped back to the world. The full nonlinear model (Total Lagrangian) is exact for
any rotation and stays in the world frame.

Full model (``rom=None``): ``A`` is constant per ``dt``, factorised once; a Newton iteration corrects
it on the DOFs of the active contact faces only (:class:`FactorizedLowRank`). Reduced model
(``rom=r``): ``u = R₆ a + Φ q`` with the six rigid-body modes and a component-mode-synthesis (CMS)
based POD basis, built at setup so no offline data are needed: the object is condensed onto the
surface the pads and the support can touch (Guyan), static contact solutions of rigid pads on that
surface give snapshots, a mass-weighted POD keeps ``r`` of them, and fixed-interface modes (Craig-
Bampton) add the interior dynamics (:meth:`DynamicFEMObject._setup_rom_dynamic`). Every matrix is then
small and dense.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .fem_object import MESH_TO_GRASP, ROM_BASIS_DIR, FEMObject, SolverOptions
from .panda_pads import pad_rectangle
from ..nonlinear.face_contact import V_IMPACT
from ..nonlinear.solid import InvertedElementError
from .object_physics import BodyForce, PhysicsState, PhysicsStepError


BASIS_STAGES = ("condensation", "snapshots", "POD", "fixed-interface modes")  # reported while the basis is built


def _basis_source(f) -> str:
    """Source of a basis function for the basis hash, without its progress-report lines (``self._report(...)``,
    which do not change the basis), so adding or moving a report keeps the stored bases valid."""
    lines = inspect.getsource(f).splitlines(keepends=True)
    # lines marked "hook:extended" do nothing for the static training (the extended training hashes its own code and
    # flag, DynamicFEMObject._basis_path), so the stored static bases stay valid
    return "".join(ln for ln in lines if not ln.lstrip().startswith("self._report(") and "# hook:extended" not in ln)


def lumped_mass_t10(nodes: np.ndarray, tets: np.ndarray, density: float, volumes: np.ndarray) -> np.ndarray:
    """Positive lumped nodal masses of a T10 mesh (HRZ fractions of a straight-sided T10: 1/32 of the
    element mass on each corner node, 7/48 on each mid-edge node; the row-sum lumping of T10 gives
    negative corner masses)."""
    m = np.zeros(nodes.shape[0])
    me = density * np.asarray(volumes, float)
    np.add.at(m, tets[:, :4].reshape(-1), np.repeat(me / 32.0, 4))
    np.add.at(m, tets[:, 4:].reshape(-1), np.repeat(7.0 * me / 48.0, 6))
    return m


def rotation_matrix(a: np.ndarray) -> np.ndarray:
    """``exp([a]×)`` of a rotation vector ``a`` (Rodrigues; ``(1 - cos θ)/θ²`` as ``2 sin²(θ/2)/θ²``)."""
    th = float(np.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]))
    if th == 0.0:
        return np.eye(3)
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    s = np.sin(0.5 * th)
    return np.eye(3) + (np.sin(th) / th) * K + (2.0 * s * s / (th * th)) * (K @ K)


GMRES_MAX_ITER = 40      # Krylov iterations of a nonlinear Newton step before the tangent is factorised
GMRES_REFACTOR_ITER = 20  # more iterations than this: the reference tangent has drifted, refactorise
GMRES_RTOL = 1e-6         # GMRES tolerance of a Newton step (relative, preconditioned estimate)
GMRES_ACCEPT = 1e-3       # accept the step if it reduces the linearised residual by this factor
IMPACT_MAX_LEVEL = 20     # impact substeps: at least dt 2^-20
IMPACT_MAX_REJECTS = 30   # impact substeps: rejected substeps per control step at most
FRAME_THETA_MAX = 0.02    # [rad] floating frame: largest rotation of the body in one substep
# extended CMS-POD training (rom_training="extended", DynamicFEMObject._extend_training): Coulomb coefficient of the
# partial-slip load cases (the grasp default GraspSettings.mu) and the magnitude of the body loads [in g]
EXTENDED_TRAINING = {"mu": 0.5, "body_load_g": 1.0}
NEWTON_STEP_MAX = 1.0    # a Newton step moves a contact node at most this fraction of the mesh size (in a
                          # slip state the tangent is soft along the slip and a full step can throw the object
                          # out of the pads, a spurious solution of the residual)


class FactorizedLowRank:
    """``(A - E_S M E_Sᵀ)⁻¹ b`` with the sparse ``A`` factorised once and ``M`` dense on a small DOF set
    ``S`` (the active contact DOFs): ``x = A⁻¹ (b + E_S y)``, ``(I - M G) y = M (A⁻¹ b)_S``, ``G = (A⁻¹)_SS``.
    Columns of ``A⁻¹`` (rows: the candidate DOFs) are computed when a DOF first enters ``S`` and kept."""

    def __init__(self, A: sp.spmatrix, cand_dofs: np.ndarray) -> None:
        self.lu = spla.splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                            options=dict(SymmetricMode=True))
        self.n = A.shape[0]
        self.cand = np.unique(np.asarray(cand_dofs, np.int64))
        self.row = -np.ones(self.n, np.int64)
        self.row[self.cand] = np.arange(self.cand.size)
        self.col: dict[int, int] = {}
        self.cols = np.zeros((self.cand.size, 0))

    def _columns(self, S: np.ndarray) -> np.ndarray:
        miss = np.array([j for j in S if int(j) not in self.col], np.int64)
        for k0 in range(0, miss.size, 256):
            m = miss[k0:k0 + 256]
            E = np.zeros((self.n, m.size))
            E[m, np.arange(m.size)] = 1.0
            Z = self.lu.solve(E)
            base = self.cols.shape[1]
            self.cols = np.concatenate([self.cols, Z[self.cand]], axis=1)
            for k, j in enumerate(m):
                self.col[int(j)] = base + k
        return self.cols[np.ix_(self.row[S], [self.col[int(j)] for j in S])]

    def solve(self, b: np.ndarray, Kc: sp.spmatrix) -> np.ndarray:
        x0 = self.lu.solve(b)
        Kc = Kc.tocsr()
        if Kc.nnz == 0:
            return x0
        S = np.unique(Kc.indices)
        M = np.asarray(Kc[S][:, S].todense())
        G = self._columns(S)
        y = np.linalg.solve(np.eye(S.size) - M @ G, M @ x0[S])
        rhs = np.array(b, float)
        rhs[S] += y
        return self.lu.solve(rhs)


class DynamicFEMObject(FEMObject):
    """Linear elastic object with implicit dynamics (see the module docstring).

    Parameters
    ----------
    shape, material : as :class:`~src.grasp.fem_object.FEMObject` (linear elastic material)
    rom : None (full model) or the number of static POD modes of the CMS reduced model
    n_fixed : number of fixed-interface (interior) modes added to the reduced model
    dt : time step [s] (the control step of the grasp loop)
    alpha, beta : Rayleigh damping ``C = α M + β K`` [1/s], [s] (default α = 0: no damping of the rigid
        motion; default β = None: ``β = h / 2`` of each substep ``h``, numerical damping of the vibrations
        faster than about ``1 / h`` (``dt / 2`` at the control step), not a material property; a value given
        here is a fixed β)
    drag_coefficient, air_density, drag_area : air drag ``F = -½ ρ C_d A |v_c| v_c`` on the mass-weighted
        mean velocity (default C_d = 0: off; ρ = 1.2 kg/m³; A: given [m²] or the projected area of the
        object's bounding box normal to ``v_c``), see :meth:`_drag_force`
    impact_substeps : ``N_c``, substeps per estimated contact time during an impact
    impact_integrator, rho_inf : integrator of the impact substeps, 'generalized-alpha' (Chung & Hulbert
        1993, spectral radius ``rho_inf``, default 0.8) or 'backward-euler' (dissipates most of a bounce
        unless the substeps are very short)
    tangential_damping_time : ``τ_T`` of the friction dashpot of the contact [s] (None: the contact's default)
    progress : optional ``progress(stage, fraction)`` called while the reduced basis is built (stage
        names :data:`BASIS_STAGES`, fraction of the stage or None); also settable as an attribute
    """

    dynamic = True

    def __new__(cls, *args, **kw):
        obj = super().__new__(cls)
        obj._ctor_args = (args, dict(kw))  # the full-order twin of the self-verifying ROM is built from these
        return obj

    def __init__(self, shape: str, material, *, model: str = "linear", rom=None, dt: float = 0.01,
                 alpha: float = 0.0, beta: float | None = None, max_iter: int = 25, max_substep_depth: int = 6,
                 n_fixed: int = 10, progress=None, rom_method: str | None = None, n_parts: int | None = None,
                 drag_coefficient: float = 0.0, air_density: float = 1.2, drag_area: float | None = None,
                 impact_substeps: int = 20, impact_integrator: str = "generalized-alpha", rho_inf: float = 0.8,
                 tangential_damping_time: float | None = None, adaptive=None, rom_training: str = "static",
                 **kw) -> None:
        # self-verifying ROM (src/grasp/adaptive_dynamic.py): None / False off, True or AdaptiveSettings on
        self.adaptive_settings = adaptive if adaptive is not None and adaptive is not False else None
        # CMS-POD training load cases: "static" (rigid sticking pads, gravity) or "extended" (also body loads along
        # every grasp axis and Coulomb partial slip, :meth:`_extend_training`)
        if rom_training not in ("static", "extended"):
            raise ValueError("rom_training must be 'static' or 'extended'")
        self.rom_training = rom_training
        self._adaptive = None
        self._substep_record = None
        self.rom_method = rom_method if rom is not None else None
        self.n_parts = int(n_parts) if n_parts else None
        if self.rom_method == "substructured":  # built at the placement, both models (:meth:`_setup_rom_substructured`)
            super().__init__(model, shape, material, rom=None, **kw)
            self.rom_modes = None
        elif model == "linear":
            super().__init__("linear", shape, material, rom=None, **kw)
            self.rom_modes = None if rom is None else int(rom)
        else:  # nonlinear: the stored POD + ECSW basis (``rom="auto"`` or a file), as the quasi-static model
            super().__init__(model, shape, material, rom=rom, **kw)
            self.rom_modes = None
        self.dt = float(dt)
        self.alpha = float(alpha)
        self.beta_auto = beta is None  # β = h / 2 of each substep (= dt / 2 at the control step)
        self.beta = 0.5 * self.dt if beta is None else float(beta)
        self.max_iter = int(max_iter)
        self.max_substep_depth = int(max_substep_depth)
        self.n_fixed = int(n_fixed)
        self.progress = progress
        self.drag_coefficient = float(drag_coefficient)
        self.air_density = float(air_density)
        self.drag_area = None if drag_area is None else float(drag_area)
        self.impact_substeps = int(impact_substeps)
        if impact_integrator not in ("generalized-alpha", "backward-euler"):
            raise ValueError("impact_integrator must be 'generalized-alpha' or 'backward-euler'")
        self.impact_integrator = impact_integrator
        self.rho_inf = float(rho_inf)
        self.tangential_damping_time = None if tangential_damping_time is None else float(tangential_damping_time)
        if self.rom_method == "substructured":
            self.name = f"{model} FEM, implicit dynamics (substructured POD)"
        elif model == "linear":
            self.name = "linear FEM, implicit dynamics" + (" (CMS-POD)" if rom else "")
        else:
            self.name = f"{model} FEM, implicit dynamics" + (" (POD + ECSW)" if rom is not None else "")

    # ------------------------------------------------------------ setup
    def _nodal_masses(self) -> np.ndarray:
        """Lumped nodal masses (N,) (hook: a subclass with a non-uniform density returns its own)."""
        return lumped_mass_t10(self.X, self.om.tets, self.material.density, self.solid_volumes)

    def place(self, support, pads, position_xy, R_grasp) -> PhysicsState:
        """Rest state under gravity (the quasi-static solve of the full model), then the dynamic model."""
        super().place(support, pads, position_xy, R_grasp)
        self._report("mass and damping")
        self.solid_volumes = self._element_volumes()
        self.m3 = np.repeat(self._nodal_masses(), 3)
        self.v = np.zeros(self.solid.n_dof)
        self._ops: dict[float, FactorizedLowRank] = {}
        if self.model == "linear":
            self.K = self.solid.K.tocsr()
        if self.rom_method == "substructured":
            self._setup_rom_substructured()
        if self.model == "linear":
            if self.rom_modes:
                self._setup_rom_dynamic()
        elif self.reduced:  # damping on the tangent at the rest state, ``C = α M + β K₀`` (reduced)
            self.Mr = self.B.T @ (self.m3[:, None] * self.B)
            _, _, Kq = self.rint.internal(self.z[6:], True)
            self.Kd = np.zeros_like(self.Mr)
            self.Kd[6:, 6:] = 0.5 * (Kq + Kq.T)
            self.vr = np.zeros(self._nz)
        else:  # damping on the tangent at the rest state, ``C = α M + β K₀``; K₀ is also the first reference
            self._report("reference tangent")
            _, _, K0 = self.solid.assemble(self.z, tangent=True)
            self.K = K0.tocsr()
            self.K_ref = self.K
        self.n_refactor = 0
        self.dyn_stats = {"steps": 0, "newton": 0, "substeps": 0, "gmres": 0, "wall_s": 0.0, "impact_cuts": 0,
                          "impact_substeps": 0}
        if self.tangential_damping_time is not None:
            self.contact.tangential_damping_time = self.tangential_damping_time
        # air drag: mass-weighted mean velocity v_c = T_m v (T_m: 3 x n_z), M the mass, bounding box extents
        self.mass_total = float(self.m3.sum() / 3.0)
        Bm = self.B if self.reduced else None
        if Bm is not None:
            self.drag_T = np.stack([(self.m3[c::3, None] * Bm[c::3]).sum(axis=0) for c in range(3)]) / self.mass_total
        else:
            self.drag_T = None
        self.extents = np.ptp(self.X, axis=0)
        self._f_drag = 0.0
        self._h_cap = None  # impact control: largest next substep [s] (None: no limit)
        self._h_ref = None  # impact control: substep of the current impact [s]
        self._in_impact = False  # the last substep ended in an impact (next substeps: impact_integrator)
        # substep plan (see step): None, or (fractions of dt, generalized-alpha flags) to follow; last_plan: taken
        self.substep_plan = None
        self.last_plan = None
        # substep monitor (off by default, :meth:`set_substep_monitor`): per accepted substep of a step the end time,
        # size, integrator, largest nodal deformation and per face the normal force and active points
        self.substep_monitor = False
        self.last_substep_log = None
        self.a = np.zeros(self.solid.n_dof)  # acceleration (generalized-α substeps)
        if self.reduced:
            self.ar = np.zeros(self._nz)
        self._sch = self._scheme(self.dt, False)
        self._a0 = None
        # gravity from the lumped mass (after the basis setup: the stored bases used the consistent load)
        self.f_g = self.m3 * np.tile(self.gravity, self.m3.size // 3)
        # floating frame (reduced models, full linear model): body coordinates y, world x = p + Q (y - X_c)
        self.floating = bool(self.reduced or self.model == "linear")
        self.frame_Q, self.frame_p = np.eye(3), self.Xc.copy()
        if self.reduced:  # B^T (m ⊗ e_k): the reduced gravity load is G3 (Q^T g)
            self._G3 = np.stack([self.B.T @ (self.m3 * np.tile(e, self.m3.size // 3)) for e in np.eye(3)], axis=1)
        else:  # rigid coordinates (t, a) = P6 u of a full state, as rigid_coordinates
            self._P6 = np.linalg.solve(self._CR, self._C)
        self._set_gravity()
        self._rigid_P = None  # full nonlinear model: rigid projection of β K₀ of the substep (see _rigid_projection)
        self._D_prev, self._h_prev = None, None  # last accepted increment and its substep
        from ..native_fem.accelerate import accelerator  # native C++ step, or None: the Python step below

        self._native = accelerator(self)
        if self._native is not None and self.substep_monitor:
            self._native.set_monitor(True)
        if self.reduced and self.adaptive_settings is not None:
            self._setup_adaptive(support, pads, position_xy, R_grasp)
        return self.state

    def _setup_adaptive(self, support, pads, position_xy, R_grasp) -> None:
        """Self-verifying ROM: the full-order twin (same class, constructor arguments, placement), the check
        of every substep and the fallback (:mod:`src.grasp.adaptive_dynamic`)."""
        from .adaptive_dynamic import AdaptiveDynamicROM, AdaptiveSettings

        args, kw = self._ctor_args
        kw = {**kw, "rom": None, "adaptive": None, "rom_method": None, "progress": None}
        self._report("full-order twin")
        fom = type(self)(*args, **kw)
        fom.place(support, pads, position_xy, R_grasp)
        st = self.adaptive_settings
        self._adaptive = AdaptiveDynamicROM(self, fom, st if isinstance(st, AdaptiveSettings) else None)

    # ------------------------------------------------------------ floating frame
    def _set_gravity(self) -> None:
        """Gravity load in the body coordinates, ``g_b = Qᵀ g`` (lumped mass; reduced: ``G3 g_b``). The nodal load
        ``f_g`` (a full-mesh array) is formed when it is read (the reduced step needs only ``Bg``)."""
        gb = self.frame_Q.T @ np.asarray(self.gravity, float) if self.floating else np.asarray(self.gravity, float)
        self.__dict__["_f_g"] = None
        self.__dict__["_gb"] = gb
        if self.reduced:
            self.Bg = self._G3 @ gb

    @property
    def f_g(self) -> np.ndarray:
        if self.__dict__.get("_f_g") is None:
            self.__dict__["_f_g"] = self.m3 * np.tile(self.__dict__["_gb"], self.m3.size // 3)
        return self.__dict__["_f_g"]

    @f_g.setter
    def f_g(self, value) -> None:
        self.__dict__["_f_g"] = value

    def _to_body(self, face):
        """A rigid face given in the world, in the body coordinates ``y = X_c + Qᵀ (x - p)``."""
        if not self.floating:
            return face
        Q = self.frame_Q
        return face.moved(self.Xc + Q.T @ (np.asarray(face.center, float) - self.frame_p), Q.T @ np.asarray(face.R, float))

    def body_faces(self, pads, support=None) -> list:
        """Target faces of a step in the body coordinates (support None: the committed one stays)."""
        return [self._to_body(f) for f in pads] + [self.contact.faces[-1] if support is None else self._to_body(support)]

    def _angular_speed(self, v: np.ndarray) -> float:
        """|ω| of the rigid part of the velocity (reduced ``v[3:6]``, full ``(P6 v)[3:]``)."""
        w = v[3:6] if self.reduced else (self._P6 @ v)[3:]
        return float(np.sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]))

    def _rebase(self) -> None:
        """Move the rigid part of the state (translation ``t``, linearised rotation ``a``) into the frame:
        ``p ← p + Q t``, ``Q ← Q R_a`` (``R_a = exp([a]×)``), new body coordinates ``y' = X_c + R_aᵀ (y - X_c - t)``
        for the contact faces (committed and target poses), the deformation turned with the body
        (reduced: ``q`` kept, rigid coordinates zero; full: ``R_aᵀ`` on each node of ``u - R₆ (t, a)``) and the
        velocity and acceleration turned: their rigid coordinates by ``R_aᵀ`` (the rigid modes then belong to the
        turned body), the rest (reduced ``q̇``, full ``v - R₆ P₆ v``) kept, full: ``R_aᵀ`` on each node. The
        contact history is in face coordinates and stays."""
        ta = self.z[:6].copy() if self.reduced else self._P6 @ self.z
        t = ta[:3]
        Ra = rotation_matrix(ta[3:])
        if self.reduced:
            self.z = self.z.copy()
            self.z[:6] = 0.0
            self.vr, self.ar = self.vr.copy(), self.ar.copy()
            for w in (self.vr, self.ar):
                w[:3], w[3:6] = Ra.T @ w[:3], Ra.T @ w[3:6]
        else:
            self.z = ((self.z - self.R6 @ ta).reshape(-1, 3) @ Ra).reshape(-1)
            turned = []
            for w in (self.v, self.a):
                wr = self._P6 @ w
                wd = ((w - self.R6 @ wr).reshape(-1, 3) @ Ra).reshape(-1)
                turned.append(wd + self.R6 @ np.concatenate([Ra.T @ wr[:3], Ra.T @ wr[3:]]))
            self.v, self.a = turned
        Xc = self.Xc
        c = self.contact
        move = lambda f: f.moved(Xc + Ra.T @ (np.asarray(f.center, float) - Xc - t), Ra.T @ np.asarray(f.R, float))
        c.faces = [move(f) for f in c.faces]
        c.targets = [move(f) for f in c.targets]
        self.frame_p = self.frame_p + self.frame_Q @ t
        self.frame_Q = self.frame_Q @ Ra
        self._set_gravity()

    def to_world(self, y: np.ndarray) -> np.ndarray:
        """Points (n, 3) in the body coordinates, in the world."""
        if not getattr(self, "floating", False):
            return y
        return self.frame_p + (np.asarray(y, float) - self.Xc) @ self.frame_Q.T

    def world_positions(self) -> np.ndarray:
        """(N, 3) node positions in the world."""
        return self.to_world(self.X + self.displacement().reshape(-1, 3))

    def world_velocity(self) -> np.ndarray:
        """(N, 3) node velocities in the world."""
        v = (self.B @ self.vr if self.reduced else self.v).reshape(-1, 3)
        return v @ self.frame_Q.T if getattr(self, "floating", False) else v

    def set_world_velocity(self, vel: np.ndarray) -> None:
        """Full model: node velocities (N, 3) given in the world."""
        vel = np.asarray(vel, float).reshape(-1, 3)
        self.v = (vel @ self.frame_Q if self.floating else vel).reshape(-1)

    def surface(self, deform_scale: float = 1.0):
        V, T, um = super().surface(deform_scale)
        return self.to_world(V), T, um

    def native_finish(self):
        """The native accelerator's finish (:meth:`~src.native_fem.accelerate.ReducedAccelerator.finish`) when it applies:
        reduced model, native step, ``FEM_NATIVE_FINISH`` not 0; else None (the Python finish)."""
        nat = getattr(self, "_native", None)
        if nat is None or not hasattr(nat, "finish") or not self.reduced:
            return None
        from ..native_fem.accelerate import native_finish_enabled

        return nat.finish if native_finish_enabled() else None

    def _finish_step(self, info: dict) -> PhysicsState:
        light = getattr(self, "light_finish", False) and getattr(self, "state", None) is not None
        fin = None if light else self.native_finish()
        if fin is not None:   # FEMObject._finish_step (full finish) with its contact evaluation and deformation native
            from .fem_object import _rodrigues

            # report_deformation False (set by a caller that reads the largest deformation only from the last inner step of
            # its control step, e.g. the drone hand-over): the value of the last finish that formed it is kept (a full-mesh
            # product skipped); the forces, centre and rotation are always those of this step
            want = getattr(self, "report_deformation", True) or getattr(self, "state", None) is None
            dmax = fin(dmax=True) if want else (fin(dmax=False), float(self.state.deformation_max))[1]
            c = self.contact
            forces = {d["name"]: BodyForce(d["name"], d["force"], d["normal"], d["tangential"], d["n_active"], d["n_slip"])
                      for d in c.face_forces()}
            a = self.rigid_coordinates()
            st = PhysicsState(forces, self.Xc + a[:3], _rodrigues(a[3:]), dmax,
                              {**info, "max_penetration": max(c.last_info["max_penetration"])})
            self.state = st
        else:
            st = super()._finish_step(info)
        if not getattr(self, "floating", False):
            return st
        Q = self.frame_Q
        # (light finish: the forces kept from the last full finish are already in the world)
        forces = st.forces if light else {k: BodyForce(b.name, Q @ b.force, b.normal, Q @ b.tangential, b.n_active,
                                                       b.n_slip) for k, b in st.forces.items()}
        self.state = PhysicsState(forces, self.frame_p + Q @ (st.center - self.Xc), Q @ st.R, st.deformation_max,
                                  st.info)
        return self.state

    def _element_volumes(self) -> np.ndarray:
        x = self.X[self.om.tets[:, :4]]
        return np.abs(np.einsum("mi,mi->m", x[:, 1] - x[:, 0], np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]))) / 6.0

    def _candidate_nodes(self) -> np.ndarray:
        """Surface nodes the pads (the sides facing the jaws) or the support (the bottom) can touch."""
        d = self.X[self.contact.node_ids] - self.Xc
        R_g = self.R_obj @ MESH_TO_GRASP[self.shape].T  # grasp frame (along fingers, jaw axis, up) in the world
        dy, dz = d @ R_g[:, 1], d @ R_g[:, 2]
        side = np.abs(dy) >= 0.6 * np.abs(dy).max()
        bottom = dz <= -0.6 * np.abs(dz).max()
        return self.contact.node_ids[side | bottom]

    def _setup_rom_dynamic(self) -> None:
        """Reduced model ``u = B z``, ``B = [R₆, Φ]``: the CMS-POD basis ``Φ`` (:meth:`_cms_pod_basis`) is
        read from the basis file when one was built for the same mesh, material, settings and code
        (as the stored POD basis of the visual-force-sensing finger), otherwise built and saved."""
        path = self._basis_path()
        Phi = None
        if path.exists():
            self._report("loading the reduced basis")
            with np.load(path, allow_pickle=False) as d:
                Phi_mesh, info = d["Phi_mesh"], json.loads(str(d["info"]))
            Phi = np.einsum("ij,njr->nir", self.R_obj, Phi_mesh.reshape(self.om.n_nodes, 3, -1)).reshape(Phi_mesh.shape)
            info["loaded_from"] = str(path)
        if Phi is None:
            Phi, info = self._cms_pod_basis()
            path.parent.mkdir(parents=True, exist_ok=True)
            Phi_mesh = np.einsum("ji,njr->nir", self.R_obj, Phi.reshape(self.om.n_nodes, 3, -1)).reshape(Phi.shape)
            tmp = path.with_name(path.name + ".tmp")
            with open(tmp, "wb") as fh:  # written aside, then renamed: an interrupted build leaves no broken file
                np.savez(fh, Phi_mesh=Phi_mesh, info=json.dumps(info))
            tmp.replace(path)
            info["saved_to"] = str(path)
            self._save_load_span(path)
        self.load_span = self._read_load_span(path)
        Mv = self.m3
        self.Phi = Phi
        self.B = np.concatenate([self.R6, Phi], axis=1)
        self.Bc = np.ascontiguousarray(self.B[self.contact.local_dofs])
        self.Bg = self.B.T @ self.f_g
        self.Mr = self.B.T @ (Mv[:, None] * self.B)
        self.Kr = self.B.T @ (self.K @ self.B)
        self.Kr = 0.5 * (self.Kr + self.Kr.T)
        self._r = Phi.shape[1]
        self.rom_spec = "dynamic"  # makes FEMObject.reduced true: surface(), deformation() use B
        self.z = np.linalg.solve(self.Mr, self.B.T @ (Mv * self.z))
        self.vr = np.zeros(self.B.shape[1])
        self.rom_info = info
        self.pod_energy = info["pod_energy"]
        self.name = (f"linear FEM, implicit dynamics (CMS-POD, {info['static_modes']} static + "
                     f"{info['fixed_interface_modes']} interior modes)")

    @staticmethod
    def _load_span_path(path: Path) -> Path:
        return path.with_name(path.stem + ".loads.npz")

    def _save_load_span(self, path: Path) -> None:
        """Orthonormal basis ``Q_f`` of the contact forces of the training load cases on the contact DOFs (the
        body load of each case removed: on an interior node the column is ``m b``), stored next to the basis in
        the mesh frame (``<basis>.loads.npz``): the load-pattern trigger ``||(I - Q_f Q_f^T) f_c|| / ||f_c||`` of
        the self-verifying ROM (recorded, never used to accept a step)."""
        F = getattr(self, "_train_loads", None)
        if F is None:
            return
        N = self.om.n_nodes
        interior = np.setdiff1d(np.arange(N), self.contact.node_ids)
        if not interior.size:
            return
        i = int(interior[0])
        b = F[3 * i:3 * i + 3] / self.m3[3 * i]  # (3, S) body acceleration of each case
        Fc = F - self.m3[:, None] * np.tile(b, (N, 1))
        Fl = Fc[self.contact.local_dofs]
        U, s, _ = np.linalg.svd(Fl, full_matrices=False)
        Q = U[:, s > 1e-10 * max(s[0], 1e-300)]
        ln = self.contact.node_ids.size
        Q_mesh = np.einsum("ji,njr->nir", self.R_obj, Q.reshape(ln, 3, -1)).reshape(Q.shape)
        p = self._load_span_path(path)
        tmp = p.with_name(p.name + ".tmp")
        with open(tmp, "wb") as fh:
            np.savez(fh, Q_mesh=Q_mesh, node_ids=self.contact.node_ids)
        tmp.replace(p)
        del self._train_loads

    def _read_load_span(self, path: Path):
        p = self._load_span_path(path)
        if not p.exists():
            return None
        with np.load(p, allow_pickle=False) as d:
            Q_mesh, ids = d["Q_mesh"], d["node_ids"]
        if not np.array_equal(ids, self.contact.node_ids):
            return None
        return np.einsum("ij,njr->nir", self.R_obj, Q_mesh.reshape(ids.size, 3, -1)).reshape(Q_mesh.shape)

    def build_load_span(self) -> None:
        """Rebuild the training loads of the stored basis (the basis itself is not changed) to write the load-span
        file of a basis built before it existed (validation only; costs one basis build)."""
        path = self._basis_path()
        self._cms_pod_basis()
        self._save_load_span(path)
        self.load_span = self._read_load_span(path)

    @property
    def basis_stages(self) -> tuple:
        """Stage names reported while the reduced basis of this object is built."""
        from .substructure_rom import STAGES

        return STAGES if self.rom_method == "substructured" else BASIS_STAGES

    def _sub_basis_path(self, R_obj: np.ndarray | None = None) -> Path:
        """Substructured basis file named by a hash of what it depends on (mesh, material, model, parts,
        pad size, grasp axes and gravity in the mesh frame, the basis code)."""
        from . import substructure_rom

        R_obj = self.R_obj if R_obj is None else R_obj
        h = hashlib.sha1()
        for a in (self.om.nodes, self.om.tets, MESH_TO_GRASP[self.shape],
                  np.asarray(self.gravity, float) @ R_obj, np.asarray(pad_rectangle()["half_xz"], float)):
            h.update(np.ascontiguousarray(np.round(np.asarray(a, float), 12)).tobytes())
        m = self.material
        h.update(repr((self.model, self.formulation, float(m.youngs_modulus), float(m.poisson_ratio), float(m.density),
                       self.n_parts, self.rom_r)).encode())
        h.update(Path(substructure_rom.__file__).read_bytes())
        for f in (DynamicFEMObject._candidate_nodes, lumped_mass_t10):
            h.update(_basis_source(f).encode())
        return ROM_BASIS_DIR / "substructured" / f"{self.model}_{self.shape}_{h.hexdigest()[:16]}.npz"

    def _setup_rom_substructured(self) -> None:
        """Reduced model ``u = B z``, ``B = [R₆, Φ]`` with the substructured POD basis
        (:mod:`src.grasp.substructure_rom`; nonlinear model: with its ECSW elements), read from the basis
        file when one was built for the same object, settings and code, otherwise built and saved."""
        from ..nonlinear.rom import ReducedObjectModel
        from .substructure_rom import PARTS, build_basis

        path = self._sub_basis_path()
        N = self.om.n_nodes
        E = w = None
        if path.exists():
            self._report("loading the reduced basis")
            with np.load(path, allow_pickle=False) as d:
                Phi_mesh, info = d["Phi_mesh"], json.loads(str(d["info"]))
                if "ecsw_elements" in d:
                    E, w = d["ecsw_elements"], d["ecsw_weights"]
            Phi = np.einsum("ij,njr->nir", self.R_obj, Phi_mesh.reshape(N, 3, -1)).reshape(Phi_mesh.shape)
            info["loaded_from"] = str(path)
        else:
            K0 = self.K if self.model == "linear" else self.solid.assemble(np.zeros(self.solid.n_dof), tangent=True)[2]
            cand = self._candidate_nodes()
            R_g = self.R_obj @ MESH_TO_GRASP[self.shape].T
            Phi, info, ecsw = build_basis(
                self.model, self.X, self.om.tets, self.material, self.formulation, K0.tocsr(), self.m3, self.R6,
                cand, R_g, pad_rectangle()["half_xz"], self.width, n_parts=self.n_parts or PARTS, report=self._report,
                settings={"modes": int(self.rom_r)} if self.rom_r else None)
            path.parent.mkdir(parents=True, exist_ok=True)
            Phi_mesh = np.einsum("ji,njr->nir", self.R_obj, Phi.reshape(N, 3, -1)).reshape(Phi.shape)
            extra = {} if ecsw is None else {"ecsw_elements": ecsw[0], "ecsw_weights": ecsw[1]}
            tmp = path.with_name(path.name + ".tmp")
            with open(tmp, "wb") as fh:  # written aside, then renamed: an interrupted build leaves no broken file
                np.savez(fh, Phi_mesh=Phi_mesh, info=json.dumps(info), **extra)
            tmp.replace(path)
            if ecsw is not None:
                E, w = ecsw
            info["saved_to"] = str(path)
        Mv = self.m3
        self.Phi = Phi
        self.B = np.concatenate([self.R6, Phi], axis=1)
        self.Bc = np.ascontiguousarray(self.B[self.contact.local_dofs])
        self.Bg = self.B.T @ self.f_g
        self._r = Phi.shape[1]
        self.rom_spec = "substructured"  # makes FEMObject.reduced true: surface(), deformation() use B
        self.Mr = self.B.T @ (Mv[:, None] * self.B)
        if self.model == "linear":
            self.Kr = self.B.T @ (self.K @ self.B)
            self.Kr = 0.5 * (self.Kr + self.Kr.T)
        else:
            self.ecsw = None if E is None else (np.asarray(E, np.int64), np.asarray(w, float))
            self.rint = ReducedObjectModel(self.solid, Phi, *(self.ecsw or (None, None)))
        self.z = np.linalg.solve(self.Mr, self.B.T @ (Mv * self.z))
        self.vr = np.zeros(self.B.shape[1])
        self.rom_info = info
        self.name = (f"{self.model} FEM, implicit dynamics (substructured POD, {info['parts']} parts, r = {self._r}"
                     + (f", ECSW {len(E)} elements" if E is not None else "") + ")")

    def _report(self, stage: str, fraction: float | None = None) -> None:
        """Progress of the basis build to ``self.progress`` (lines calling this are left out of the basis hash)."""
        if self.progress is not None:
            self.progress(stage, fraction)

    def basis_path(self, R_grasp: np.ndarray) -> Path:
        """Basis file of this object for the grasp frame ``R_grasp`` (as :meth:`_basis_path` /
        :meth:`_sub_basis_path`), known before :meth:`place`: tells whether the first placement will
        build the basis."""
        R_obj = np.asarray(R_grasp, float) @ MESH_TO_GRASP[self.shape]
        return self._sub_basis_path(R_obj) if self.rom_method == "substructured" else self._basis_path(R_obj)

    def _basis_path(self, R_obj: np.ndarray | None = None) -> Path:
        """Basis file named by a hash of everything the basis depends on, in the mesh frame: mesh, material,
        mode counts, pad size, grasp axes and gravity direction, and the source of the basis code."""
        R_obj = self.R_obj if R_obj is None else R_obj
        h = hashlib.sha1()
        for a in (self.om.nodes, self.om.tets, MESH_TO_GRASP[self.shape],
                  np.asarray(self.gravity, float) @ R_obj, np.asarray(pad_rectangle()["half_xz"], float)):
            h.update(np.ascontiguousarray(np.round(np.asarray(a, float), 12)).tobytes())
        m = self.material
        h.update(repr((float(m.youngs_modulus), float(m.poisson_ratio), float(m.density), self.rom_modes, self.n_fixed)).encode())
        if getattr(self, "rom_training", "static") == "extended":  # new hash: the static bases stay as they are
            h.update(("extended" + _basis_source(DynamicFEMObject._extend_training)
                      + repr(EXTENDED_TRAINING)).encode())
        for f in (DynamicFEMObject._cms_pod_basis, DynamicFEMObject._boundary_snapshots,
                  DynamicFEMObject._candidate_nodes, lumped_mass_t10):
            h.update(_basis_source(f).encode())
        return ROM_BASIS_DIR / "linear_dynamic" / f"{self.shape}_{h.hexdigest()[:16]}.npz"

    def _cms_pod_basis(self):
        """CMS-based POD basis ``B = [R₆, Φ_s, Φ_fi]`` (Craig-Bampton split of the object, as the Guyan
        condensation + POD of the visual-force-sensing finger):

        * boundary ``b`` = the surface nodes the pads (sides facing the jaws) or the support (bottom) can
          touch; interior = the rest;
        * static part ``Φ_s``: the object is condensed onto ``b`` (Guyan, exact for static loads on ``b``):
          the boundary flexibility ``G_bb`` (free body with inertia relief) is formed once, the static
          contact solutions of a family of rigid flat pads pressing on ``b`` are solved in the boundary
          coordinates (snapshots, :meth:`_boundary_snapshots`), expanded to the whole object and
          compressed by a mass-weighted POD. Unlike point loads, rigid pads give the edge-concentrated
          pressure and the local indentation under the pad that a grasp produces;
        * dynamic part ``Φ_fi``: the lowest fixed-interface modes (interior vibration with ``b`` clamped),
          ``K_II φ = ω² M_II φ``;
        * all made mass orthogonal to the rigid modes and to each other.
        ``rom`` (the constructor argument) is the number of static POD modes; ``n_fixed`` interior modes
        are added."""
        self._report("condensation", 0.0)
        N = self.om.n_nodes
        n = 3 * N
        R6, Mv = self.R6, self.m3
        Pm = R6.T * Mv
        rigid_out = lambda U: U - R6 @ np.linalg.solve(Pm @ R6, Pm @ U)
        bnd_nodes = self._candidate_nodes()
        bd = np.concatenate([3 * bnd_nodes[:, None] + np.arange(3)[None, :]], axis=0).reshape(-1)
        kreg = 1e-6 * float(self.K.diagonal().mean())
        lu = spla.splu((self.K + sp.diags(kreg * Mv / Mv.mean())).tocsc(), permc_spec="MMD_AT_PLUS_A",
                       diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        # Guyan condensation onto b: boundary flexibility (rigid motion removed, i.e. inertia relief)
        t0 = time.perf_counter()
        G = np.empty((bd.size, bd.size))

        def block(k0):
            cols = bd[k0:k0 + 256]
            E = np.zeros((n, cols.size))
            E[cols, np.arange(cols.size)] = 1.0
            G[:, k0:k0 + cols.size] = rigid_out(lu.solve(E))[bd]
            self._report("condensation", (k0 + cols.size) / bd.size)

        with ThreadPoolExecutor(4) as pool:  # SuperLU back-substitution releases the GIL
            list(pool.map(block, range(0, bd.size, 256)))
        G = 0.5 * (G + G.T)
        g_full = rigid_out(lu.solve(self.f_g))
        t1 = time.perf_counter()
        self._report("snapshots", 0.0)
        Fb, Fx = self._boundary_snapshots(bnd_nodes, G, g_full[bd])
        t2 = time.perf_counter()
        F = np.zeros((n, Fb.shape[1]))
        F[bd] = Fb
        F += self.f_g[:, None] * Fx[None, :]
        F = self._extend_training(F, bnd_nodes, G, lu, rigid_out)  # hook:extended (F unchanged for "static")
        self._train_loads = F  # hook:extended (training loads, kept for the load-pattern trigger; not the basis)
        self._report("POD")
        U = rigid_out(lu.solve(F))
        sq = np.sqrt(Mv)
        Uq, s, _ = np.linalg.svd(U * sq[:, None], full_matrices=False)
        r_s = min(int(self.rom_modes), int((s > 1e-10 * s[0]).sum()))
        Phi_s = Uq[:, :r_s] / sq[:, None]
        pod_energy = float((s[:r_s] ** 2).sum() / (s ** 2).sum())
        # fixed-interface modes: interior eigenproblem with the boundary DOFs clamped
        bd = np.sort(np.concatenate([3 * bnd_nodes + k for k in range(3)]))
        it = np.setdiff1d(np.arange(n), bd)
        K_II = self.K[it][:, it].tocsc()
        M_II = sp.diags(Mv[it]).tocsc()
        t3 = time.perf_counter()
        self._report("fixed-interface modes")
        k_fi = int(self.n_fixed)
        Phi_fi = np.zeros((n, 0))
        fi_hz = []
        if k_fi > 0:
            w2, V = spla.eigsh(K_II, k=k_fi, M=M_II, sigma=0.0, which="LM")
            Phi_fi = np.zeros((n, k_fi))
            Phi_fi[it] = V
            fi_hz = (np.sqrt(np.maximum(w2, 0.0)) / (2.0 * np.pi)).tolist()
        t4 = time.perf_counter()
        Phi = np.concatenate([Phi_s, Phi_fi], axis=1)
        Phi = Phi - R6 @ np.linalg.solve(Pm @ R6, Pm @ Phi)
        Q, _ = np.linalg.qr(Phi * sq[:, None])  # mass-orthonormal deformation modes
        Phi = Q / sq[:, None]
        info = {"static_modes": r_s, "fixed_interface_modes": k_fi, "snapshots": F.shape[1],
                "boundary_nodes": int(bnd_nodes.size), "pod_energy": pod_energy,
                "fixed_interface_hz": fi_hz,
                "time_s": {"condensation": round(t1 - t0, 1), "snapshots": round(t2 - t1, 1),
                           "pod": round(t3 - t2, 1), "fixed_interface": round(t4 - t3, 1)}}
        return Phi, info

    def _boundary_snapshots(self, bnd_nodes: np.ndarray, G: np.ndarray, g_b: np.ndarray):
        """Static contact solutions of rigid flat pads on the boundary, in boundary coordinates.

        Cases (all with sticking contact, unilateral by an active-set loop):
        the two pads squeezing at a grid of positions over the jaw-facing sides at two depths; the same
        pads holding the object against gravity; the support plane carrying the weight; the support
        plus the squeezing pads. Unknowns are the nodal contact forces ``f_P`` on the touching nodes and
        a rigid motion ``α``: ``G_PP f_P + R_P α = ū_P - g_P`` (prescribed pad displacement ``ū``,
        ``g`` the gravity response), ``R_Pᵀ f_P = -R₆ᵀ f_g x`` (equilibrium; ``x`` = 1 when gravity
        acts). Returns ``(F_b, x)``: boundary forces (3 n_b, S) and the gravity factor per case."""
        R_g = self.R_obj @ MESH_TO_GRASP[self.shape].T
        ax = [R_g[:, 0], R_g[:, 1], R_g[:, 2]]
        Xb = self.X[bnd_nodes]
        d = Xb - self.Xc
        c0, c1, c2 = d @ ax[0], d @ ax[1], d @ ax[2]
        side_p = c1 >= 0.6 * np.abs(c1).max()
        side_m = c1 <= -0.6 * np.abs(c1).max()
        bottom = c2 <= -0.6 * np.abs(c2).max()
        hx, hz = pad_rectangle()["half_xz"]
        nb = bnd_nodes.size
        R6b = self.R6.reshape(self.om.n_nodes, 3, 6)[bnd_nodes]  # (nb, 3, 6)
        Rf_g = self.R6.T @ self.f_g
        g_b = g_b.reshape(nb, 3)
        gap0 = 0.02 * max(self.width, 1e-3)  # reference indentation; the response is rescaled below

        def plane(sel, coord, outward, depth):
            """Nodes of ``sel`` (the pad footprint), their displacement onto a plane pushed ``depth`` into
            the body along ``-outward`` (tangential part zero: sticking), and which start in contact."""
            idx = np.flatnonzero(sel)
            gap = coord[idx] - (coord[idx].max() - depth)
            return idx, -gap[:, None] * outward[None, :], outward, gap > 0.0

        def solve(groups, grav):
            """groups: list of (node idx, prescribed displacement (k,3), outward normal)."""
            idx = [g[0] for g in groups]
            ub = [g[1] for g in groups]
            nrm = [np.repeat(g[2][None, :], len(g[0]), axis=0) for g in groups]
            act = [g[3].copy() for g in groups]
            fb = np.zeros((nb, 3))
            for _ in range(12):
                I = np.concatenate([i[a] for i, a in zip(idx, act)])
                if I.size == 0:
                    return None
                Ub = np.concatenate([u[a] for u, a in zip(ub, act)])
                dof = (3 * I[:, None] + np.arange(3)).reshape(-1)
                Rp = R6b[I].reshape(-1, 6)
                A = np.block([[G[np.ix_(dof, dof)], Rp], [Rp.T, np.zeros((6, 6))]])
                rhs = np.concatenate([Ub.reshape(-1) - grav * g_b[I].reshape(-1), -grav * Rf_g])
                try:
                    sol = np.linalg.solve(A, rhs)
                    # numerically singular without an exception (too few or nearly collinear touching nodes, the
                    # rigid motion not fixed): the solution is garbage, as an exact singularity would be
                    if not np.isfinite(sol).all() or np.linalg.norm(A @ sol - rhs) > 1e-8 * max(np.linalg.norm(rhs), 1e-300):
                        raise np.linalg.LinAlgError("numerically singular")
                except np.linalg.LinAlgError:  # too few touching nodes to fix the rigid motion
                    sol = np.linalg.lstsq(A, rhs, rcond=1e-12)[0]
                fP = sol[:-6].reshape(-1, 3)
                fb[:] = 0.0
                fb[I] = fP
                # unilateral: release pulling nodes, add penetrating ones
                ub_all = (G @ fb.reshape(-1)).reshape(nb, 3) + grav * g_b + (R6b @ sol[-6:])
                changed = False
                k = 0
                for gi, (i, u, nv) in enumerate(zip(idx, ub, nrm)):
                    a = act[gi]
                    fn = -(fb[i] * nv).sum(1)  # compressive > 0 (force points into the body)
                    pen = ((ub_all[i] - u) * nv).sum(1) > 1e-9 * gap0  # moved outward past the pad
                    new = (a & (fn >= 0.0)) | (~a & pen)
                    changed |= bool((new != a).any())
                    act[gi] = new
                if not changed:
                    break
            return fb.reshape(-1).copy()

        out_f, out_x = [], []
        zs = c2[side_p | side_m]
        xs = c0[side_p | side_m]
        z_lo, z_hi = zs.min() + 0.5 * hz, zs.max() - 0.5 * hz
        zc = np.linspace(z_lo, z_hi, max(3, int(np.ceil((z_hi - z_lo) / (0.25 * hz))) + 1)) if z_hi > z_lo else [0.5 * (zs.min() + zs.max())]
        xc = [0.0, -0.5 * hx, 0.5 * hx] if (xs.max() - xs.min()) > 2.0 * hx else [0.0]
        floor = plane(bottom, -c2, -ax[2], gap0) if bottom.any() else None
        seen = set()
        for z0 in zc:
            for x0 in xc:
                self._report("snapshots", len(out_f) / (6 * len(zc) * len(xc)))
                foot = (np.abs(c0 - x0) <= hx) & (np.abs(c2 - z0) <= hz)
                key = np.flatnonzero(foot).tobytes()
                if not (foot & side_p).any() or not (foot & side_m).any() or key in seen:
                    continue
                seen.add(key)
                for depth in (0.25 * gap0, gap0):
                    pads = [plane(foot & side_p, c1, ax[1], depth), plane(foot & side_m, -c1, -ax[1], depth)]
                    for grav, extra in ((0.0, []), (1.0, []), (1.0, [floor] if floor else [])):
                        f = solve(pads + extra, grav)
                        if f is not None:
                            out_f.append(f)
                            out_x.append(grav)
        if floor is not None:
            for depth in (0.25 * gap0, gap0):
                f = solve([plane(bottom, -c2, -ax[2], depth)], 1.0)
                if f is not None:
                    out_f.append(f)
                    out_x.append(1.0)
        return np.stack(out_f, axis=1), np.array(out_x)

    def _extend_training(self, F: np.ndarray, bnd_nodes: np.ndarray, G: np.ndarray, lu, rigid_out) -> np.ndarray:
        """Extra training loads of the CMS-POD basis (``rom_training="extended"``; ``F`` unchanged otherwise).

        The static training (:meth:`_boundary_snapshots`) has rigid pads that stick and gravity along its direction
        at the placement. In a grasp the body also carries inertial loads ``m (g - a)`` in the body frame along any
        direction (lift, hold, carry, sway of the body in the grip turns ``g`` in the body frame), and near the
        edges of the contact patch the pads slip (Coulomb). Extra cases, all static equilibria of the free body
        (inertia relief) in contact with rigid flat pads, solved in the boundary coordinates as the static cases:

        * the two pads at every footprint of the static training, depth ``gap0``, sticking, and a uniform body load
          ``m b`` with ``b = +-|g| e_i`` along each grasp axis ``e_i`` (six cases per footprint);
        * the same pads holding the body against gravity with Coulomb friction (``EXTENDED_TRAINING["mu"]``):
          active set with stick / slip per node (a slipping node carries ``f_n (-n + mu s)``, ``s`` the direction of
          its tangential force when it left the cone), so the partial-slip traction of the patch edges is in the set.

        Returns the force columns ``[F, F_extra]`` (boundary forces plus the body load of each case)."""
        if getattr(self, "rom_training", "static") != "extended":
            return F
        mu = float(EXTENDED_TRAINING["mu"])
        gm = float(EXTENDED_TRAINING["body_load_g"]) * float(np.linalg.norm(self.gravity))
        Mv = self.m3
        bd = (3 * bnd_nodes[:, None] + np.arange(3)[None, :]).reshape(-1)
        R_g = self.R_obj @ MESH_TO_GRASP[self.shape].T
        ax = [R_g[:, 0], R_g[:, 1], R_g[:, 2]]
        d = self.X[bnd_nodes] - self.Xc
        c0, c1, c2 = d @ ax[0], d @ ax[1], d @ ax[2]
        side_p = c1 >= 0.6 * np.abs(c1).max()
        side_m = c1 <= -0.6 * np.abs(c1).max()
        hx, hz = pad_rectangle()["half_xz"]
        nb = bnd_nodes.size
        R6b = self.R6.reshape(self.om.n_nodes, 3, 6)[bnd_nodes]
        gap0 = 0.02 * max(self.width, 1e-3)
        # body loads: unit-acceleration responses (rigid part removed) on the boundary, and their resultants
        loads = [s * gm * e for e in ax for s in (1.0, -1.0)] + [np.asarray(self.gravity, float)]
        resp, fbody = [], []
        for b in loads:
            fb_ = Mv * np.tile(b, Mv.size // 3)
            fbody.append(fb_)
            resp.append(rigid_out(lu.solve(fb_))[bd].reshape(nb, 3))

        def plane(sel, coord, outward, depth):
            idx = np.flatnonzero(sel)
            gap = coord[idx] - (coord[idx].max() - depth)
            return idx, -gap[:, None] * outward[None, :], outward, gap > 0.0

        def solve(groups, jl, coulomb):
            """Pads ``groups`` (node idx, prescribed displacement, outward normal, initially touching), body load
            ``jl``; ``coulomb``: stick / slip active set, else sticking. Returns the boundary forces (3 n_b,)."""
            idx = np.concatenate([g[0] for g in groups])
            ub = np.concatenate([g[1] for g in groups])
            nv = np.concatenate([np.repeat(g[2][None, :], len(g[0]), axis=0) for g in groups])
            state = np.concatenate([g[3] for g in groups]).astype(np.int8)  # 0 off, 1 stick, 2 slip
            sdir = np.zeros((idx.size, 3))
            gb, Rf = resp[jl], self.R6.T @ fbody[jl]
            fb = np.zeros((nb, 3))
            for _ in range(30):
                on = np.flatnonzero(state > 0)
                if on.size == 0:
                    return None
                # unknowns: 3 force components per sticking node, the normal force of each slipping node; local
                # maps D (unknowns -> nodal forces) and C (nodal displacements -> constraint rows), block diagonal
                k = on.size
                blocksD, blocksC, crhs = [], [], []
                for j in on:
                    i = idx[j]
                    if state[j] == 1:
                        blocksD.append(np.eye(3))
                        blocksC.append(np.eye(3))
                        crhs += list(ub[j] - gb[i])
                    else:
                        blocksD.append((-nv[j] + mu * sdir[j])[:, None])
                        blocksC.append(nv[j][None, :])
                        crhs.append(float(nv[j] @ (ub[j] - gb[i])))
                from scipy.linalg import block_diag

                Dl, Cl = block_diag(*blocksD), block_diag(*blocksC)
                ad = (3 * idx[on][:, None] + np.arange(3)[None, :]).reshape(-1)
                Rl = R6b[idx[on]].reshape(-1, 6)
                A = np.block([[Cl @ G[np.ix_(ad, ad)] @ Dl, Cl @ Rl], [Rl.T @ Dl, np.zeros((6, 6))]])
                rhs = np.concatenate([np.asarray(crhs), -Rf])
                try:
                    sol = np.linalg.solve(A, rhs)
                except np.linalg.LinAlgError:
                    sol = np.linalg.lstsq(A, rhs, rcond=1e-12)[0]
                fb = np.zeros((nb, 3))
                fb[idx[on]] = (Dl @ sol[:-6]).reshape(k, 3)
                u_all = (G @ fb.reshape(-1)).reshape(nb, 3) + gb + (R6b @ sol[-6:])
                f_n = -(fb[idx] * nv).sum(1)                       # compressive > 0
                f_t = fb[idx] + f_n[:, None] * nv                    # tangential part
                pen = ((u_all[idx] - ub) * nv).sum(1) > 1e-9 * gap0  # moved outward past the pad
                new = state.copy()
                new[(state > 0) & (f_n < 0.0)] = 0
                new[(state == 0) & pen] = 1
                if coulomb:
                    tn = np.linalg.norm(f_t, axis=1)
                    go = (new == 1) & (state == 1) & (tn > mu * f_n * (1.0 + 1e-9))
                    sdir[go] = f_t[go] / tn[go, None]
                    new[go] = 2
                if np.array_equal(new, state):
                    return fb.reshape(-1).copy()
                state = new
            return fb.reshape(-1).copy()

        zs, xs = c2[side_p | side_m], c0[side_p | side_m]
        z_lo, z_hi = zs.min() + 0.5 * hz, zs.max() - 0.5 * hz
        zc = np.linspace(z_lo, z_hi, max(3, int(np.ceil((z_hi - z_lo) / (0.25 * hz))) + 1)) if z_hi > z_lo \
            else [0.5 * (zs.min() + zs.max())]
        xc = [0.0, -0.5 * hx, 0.5 * hx] if (xs.max() - xs.min()) > 2.0 * hx else [0.0]
        out, seen = [], set()
        for z0 in zc:
            for x0 in xc:
                foot = (np.abs(c0 - x0) <= hx) & (np.abs(c2 - z0) <= hz)
                key = np.flatnonzero(foot).tobytes()
                if not (foot & side_p).any() or not (foot & side_m).any() or key in seen:
                    continue
                seen.add(key)
                pads = [plane(foot & side_p, c1, ax[1], gap0), plane(foot & side_m, -c1, -ax[1], gap0)]
                for jl in range(len(loads)):
                    coulomb = jl == len(loads) - 1  # gravity with Coulomb friction; the axis loads sticking
                    fbv = solve(pads, jl, coulomb)
                    if fbv is not None:
                        col = fbody[jl].copy()
                        col[bd] += fbv
                        out.append(col)
        if not out:
            return F
        return np.concatenate([F, np.stack(out, axis=1)], axis=1)

    # ------------------------------------------------------------ one step
    def mean_velocity(self, v: np.ndarray) -> np.ndarray:
        """Mass-weighted mean velocity ``v_c`` (3,) of the state velocity ``v`` (full ``3N`` or reduced ``n_z``)."""
        if self.drag_T is not None:
            return self.drag_T @ v
        return (self.m3 * v).reshape(-1, 3).sum(axis=0) / self.mass_total

    def drag_area_for(self, vc: np.ndarray) -> float:
        """Reference area of the drag: ``drag_area`` if given, else the projected area normal to ``v_c`` of the
        object's axis-aligned (world frame) bounding box at placement, ``Ly Lz |u_x| + Lx Lz |u_y| + Lx Ly |u_z|``."""
        if self.drag_area is not None:
            return self.drag_area
        L = self.extents
        u = np.abs(vc) / max(float(np.linalg.norm(vc)), 1e-300)
        return float(L[1] * L[2] * u[0] + L[0] * L[2] * u[1] + L[0] * L[1] * u[2])

    def _drag_force(self, v0: np.ndarray):
        """Air drag of a substep (explicit, from the velocity ``v0`` at its start): ``F = -½ ρ C_d A |v_c| v_c``
        on the mass-weighted mean velocity ``v_c``, distributed by nodal mass, ``f_i = m_i F / M`` (full), or
        projected, ``Bᵀ f = T_mᵀ F`` (reduced). 0.0 when off or at rest."""
        if self.drag_coefficient <= 0.0:
            return 0.0
        vc = self.mean_velocity(v0)
        speed = float(np.linalg.norm(vc))
        if speed <= 0.0:
            return 0.0
        F = -0.5 * self.air_density * self.drag_coefficient * self.drag_area_for(vc) * speed * vc
        if self.drag_T is not None:
            return self.drag_T.T @ F
        return self.m3 * np.tile(F, self.m3.size // 3) / self.mass_total

    def _beta(self, h: float) -> float:
        """Stiffness-proportional damping ``β`` of a substep ``h``: ``h / 2`` by default, or the fixed ``beta``
        given to the constructor. The default is numerical high-frequency damping (vibrations faster than
        about ``1 / h`` are damped within the substep, ``dt / 2`` at the control step as before), not a
        material property. Tying it to the substep keeps it from dominating an impact resolved by short
        substeps: a Kelvin-Voigt time of ``dt / 2`` = 5 ms absorbs a bounce lasting a few ms (a stiff
        sphere bounced with e = 0.001 for a contact restitution of 1). Consequence: during impact substeps
        the body itself is nearly undamped, so a soft object on the stiff default penalty (rubber sphere,
        E = 1 MPa) bounces with e ≈ 0.94 to 0.96 whatever the contact restitution (the penalty layer holds
        little of the energy); a physical loss factor of the material would be needed for that."""
        return 0.5 * h if self.beta_auto else self.beta

    def _impact_info(self, v1: np.ndarray, v0: np.ndarray, h: float, t: float):
        """From the last contact evaluation (at the converged state of a substep ``h`` from the velocity ``v0``
        to ``v1``, reaching the load factor ``t``): whether the object is in an impact, the summed
        normal penalty stiffness ``k_n`` and the smallest predicted time to contact ``t_hit`` over all faces.

        Impact: an active point with ``|δ̇| > V_IMPACT`` (``n_impact``), or a face ``k`` with active points
        (normal ``n``, centre velocity ``v_f = (c(t) - c₀) / h``) for which the mass-weighted mean velocity
        ``v_c = T_m v1`` either moves relative to the face faster than ``V_IMPACT``,
        ``|n · (v_c - v_f)| > V_IMPACT``, or changes so fast that it would change by more than ``V_IMPACT``
        within a control step, ``|n · (v_c - v_c0)| dt / h > V_IMPACT`` (``v_c0 = T_m v0``; this keeps the
        impact on at the turning point). The penalty layer stops the contact points long before the body
        has turned round, so the point rates alone do not tell."""
        info = self.contact.last_info
        impact = int(sum(info.get("n_impact", [0]))) > 0
        if not impact:
            vc = self.mean_velocity(v1)
            dvc = (vc - self.mean_velocity(v0)) * (self.dt / h)
            for k, na in enumerate(info.get("n_active", [])):
                if na > 0:
                    n = np.asarray(info["normal"][k])
                    vf = (self.contact.pose(k, t)[0] - self.contact.faces[k].center) / h
                    if abs(float(n @ (vc - vf))) > V_IMPACT or abs(float(n @ dvc)) > V_IMPACT:
                        impact = True
                        break
        k_n = float(sum(info.get("k_n", [0.0])))
        t_hit = float(min(info.get("t_hit", [np.inf]) or [np.inf]))
        return impact, k_n, t_hit

    def _dyadic_floor(self, h: float) -> float:
        """Largest ``dt 2^-k`` (k = 0 .. IMPACT_MAX_LEVEL) not above ``h`` (at least ``dt 2^-IMPACT_MAX_LEVEL``)."""
        if h >= self.dt:
            return self.dt
        k = min(IMPACT_MAX_LEVEL, int(np.ceil(np.log2(self.dt / max(h, 1e-300)) - 1e-12)))
        return self.dt * 2.0 ** (-k)

    def _impact_control(self, v1: np.ndarray, v0: np.ndarray, h: float, t: float):
        """Impact rule after a converged substep ``h`` [s]: returns ``(reject, h_impact)``. With a point in an
        impact, ``h_impact`` = dyadic floor of ``π √(M / k_n) / N_c``; the substep is rejected if it is
        larger. Sets the cap of the next substeps (``_h_cap``): ``h_impact`` during an impact; while points
        approach a face after an impact of this kind, the larger of the impact substep and the dyadic floor
        of the predicted time to contact; otherwise none."""
        impact, k_n, t_hit = self._impact_info(v1, v0, h, t)
        self._in_impact = bool(impact and k_n > 0.0)
        if impact and k_n > 0.0:
            h_imp = self._dyadic_floor(np.pi * np.sqrt(self.mass_total / k_n) / max(self.impact_substeps, 1))
            if h > h_imp * (1.0 + 1e-9):
                self._h_ref = h_imp
                return True, h_imp
            self._h_ref = h_imp
            self._h_cap = h_imp
            return False, h_imp
        if np.isfinite(t_hit) and self._h_ref is not None:
            self._h_cap = max(self._h_ref, self._dyadic_floor(t_hit))
        else:
            self._h_cap = None
            if not np.isfinite(t_hit):
                self._h_ref = None
        return False, None

    def _rigid_projection(self, u: np.ndarray):
        """Full nonlinear model: rigid modes ``R₆`` (3N, 6) of the configuration ``X + u`` (translations, then
        rotations ``e_k × (x - x_c)`` about the lumped-mass centre); returns ``(R₆, G)``,
        ``G = (R₆ᵀ M R₆)⁻¹ R₆ᵀ M`` (6, 3N), the projection ``P = I - R₆ G``. At the midpoint ``u₀ + Δ/2`` of the
        substep a finite rigid rotation increment is exactly in the span of the modes (the chord of a
        rotation is perpendicular to the bisector); at the start it would not be (its second-order radial
        part would be damped as a strain)."""
        x = self.X + u.reshape(-1, 3)
        m = self.m3[::3]
        r = x - (m[:, None] * x).sum(0) / m.sum()
        N = x.shape[0]
        R6 = np.zeros((N, 3, 6))
        for k in range(3):
            R6[:, k, k] = 1.0
            ek = np.zeros(3)
            ek[k] = 1.0
            R6[:, :, 3 + k] = np.cross(ek, r)
        R6 = R6.reshape(-1, 6)
        MR = self.m3[:, None] * R6
        G = np.linalg.solve(R6.T @ MR, MR.T)
        return R6, G

    def _beta_term(self, y: np.ndarray, P=None) -> np.ndarray:
        """``Pᵀ K₀ P y`` of the full nonlinear model with the projection ``P = I - R₆ G`` (default: the one of
        the substep, ``_rigid_P``), see :meth:`_rigid_projection`. ``Pᵀ y = y - Gᵀ (R₆ᵀ y)``. The symmetric form
        keeps the damping operator positive semi-definite in the turned configuration (``K₀ P`` alone is
        not, and gave a spurious Newton root that stopped a spinning body)."""
        R6, G = self._rigid_P if P is None else P
        f = self.K @ (y - R6 @ (G @ y))
        return f - G.T @ (R6.T @ f)

    # ------------------------------------------------------------ time integration of a substep
    def _scheme(self, h: float, ga: bool) -> dict:
        """Coefficients of a substep ``h``: backward Euler (``ga`` False) or generalized-α (Chung & Hulbert
        1993, spectral radius ``rho_inf``: ``α_m = (2ρ - 1)/(ρ + 1)``, ``α_f = ρ/(ρ + 1)``, ``γ = ½ - α_m + α_f``,
        ``β_N = ¼ (1 - α_m + α_f)²``). The residual is written for the increment ``Δ`` as

            R = M ā + C v̄ + f_int(x₀ + c_e Δ) - f_c(x₀ + c_e Δ) - f_g - f_d,

        BE: ``ā = (Δ - h v₀)/h²``, ``v̄ = Δ/h``, ``c_e = 1``; generalized-α: ``a₁ = (Δ - h v₀ - h² (½ - β_N) a₀)/(β_N h²)``,
        ``v₁ = v₀ + h ((1 - γ) a₀ + γ a₁)``, ``ā = (1 - α_m) a₁ + α_m a₀``, ``v̄ = (1 - α_f) v₁ + α_f v₀``,
        ``c_e = 1 - α_f`` (the contact is evaluated at the time ``c_e h`` of the substep: face pose at the
        load factor ``c_e t``, rates over ``c_e h``). Tangent ``∂R/∂Δ = c_I M + c_V C + c_e (K_t - K_c)``."""
        if not ga:
            return {"ga": False, "h": h, "cI": 1.0 / h**2, "cV": 1.0 / h, "ce": 1.0}
        rho = self.rho_inf
        am, af = (2.0 * rho - 1.0) / (rho + 1.0), rho / (rho + 1.0)
        gam = 0.5 - am + af
        bet = 0.25 * (1.0 - am + af) ** 2
        return {"ga": True, "h": h, "am": am, "af": af, "gam": gam, "bet": bet,
                "cI": (1.0 - am) / (bet * h**2), "cV": (1.0 - af) * gam / (bet * h), "ce": 1.0 - af}

    def _kinematics(self, D: np.ndarray, v0: np.ndarray, a0):
        """``(ā, v̄, v₁, a₁)`` of the increment ``D`` for the scheme of the substep (:meth:`_scheme`)."""
        sc = self._sch
        h = sc["h"]
        if not sc["ga"]:
            v1 = D / h
            return (D - h * v0) / h**2, v1, v1, (v1 - v0) / h
        a1 = (D - h * v0 - h * h * (0.5 - sc["bet"]) * a0) / (sc["bet"] * h * h)
        v1 = v0 + h * ((1.0 - sc["gam"]) * a0 + sc["gam"] * a1)
        return (1.0 - sc["am"]) * a1 + sc["am"] * a0, (1.0 - sc["af"]) * v1 + sc["af"] * v0, v1, a1

    def _op(self, h: float) -> FactorizedLowRank:
        """Factorised ``A = (c_I + α c_V) M + β c_V K₀ + c_e K_ref`` for the substep ``h`` and its scheme (BE:
        ``(1/h² + α/h) M + (β/h) K₀ + K_ref``; linear model: ``K_ref = K₀ = K``, the exact operator; nonlinear
        model: ``K_ref`` the tangent at the last refactorisation, used as the preconditioner of the Newton
        solves)."""
        sc = self._sch
        key = (round(h, 15), sc["ga"])
        if key not in self._ops:
            c_m = sc["cI"] + self.alpha * sc["cV"]
            K_ref = self.K if self.model == "linear" else self.K_ref
            A = sp.diags(c_m * self.m3) + (self._beta(h) * sc["cV"]) * self.K + sc["ce"] * K_ref
            self._ops[key] = FactorizedLowRank(A, self.contact.local_dofs)
        return self._ops[key]

    def _refactor(self, K_t: sp.spmatrix) -> None:
        """Nonlinear model: the current tangent becomes the reference (all substep operators rebuilt)."""
        self.K_ref = K_t.tocsr()
        self._ops = {}
        self.n_refactor += 1

    def _solve_nonlinear(self, h: float, R: np.ndarray, T) -> np.ndarray:
        """Newton step of the full nonlinear model: ``J dD = -R``, ``J = c_m M + β c_V K₀ P + c_e (K_t - K_c)``
        (BE: ``c_m = 1/h² + α/h``, ``c_V = 1/h``, ``c_e = 1``), by GMRES preconditioned with the factorised
        reference operator (the contact part exact through its low-rank correction), so the tangent is
        factorised again only when the reference has drifted too far (GMRES slow): then ``K_ref = K_t`` and
        GMRES runs once more with the new preconditioner."""
        K_t, K_c = T
        sc = self._sch
        c_m = sc["cI"] + self.alpha * sc["cV"]
        cb, ce = self._beta(h) * sc["cV"], sc["ce"]
        n = R.size
        J = spla.LinearOperator((n, n), dtype=float, matvec=lambda x: c_m * self.m3 * x
                                + cb * self._beta_term(x) + ce * (K_t @ x - K_c @ x))
        Kc_s = ce * K_c
        count = [0]

        def gmres():
            op = self._op(h)
            P = spla.LinearOperator((n, n), dtype=float, matvec=lambda b: op.solve(b, Kc_s))
            count[0] = 0
            x, _ = spla.gmres(J, -R, M=P, rtol=GMRES_RTOL, atol=0.0, restart=GMRES_MAX_ITER, maxiter=1,
                              callback=lambda _: count.__setitem__(0, count[0] + 1), callback_type="pr_norm")
            self.dyn_stats["gmres"] += count[0]
            return x

        x = gmres()
        # inexact Newton: the step only has to reduce the linearised residual well (the line search
        # takes care of the rest); the preconditioned estimate GMRES stops on can be optimistic with the
        # stiff contact penalty, so the true residual is checked
        lin = float(np.linalg.norm(J @ x + R)) / max(float(np.linalg.norm(R)), 1e-300)
        if lin <= GMRES_ACCEPT and count[0] <= GMRES_REFACTOR_ITER:
            return x
        self._refactor(K_t)
        return gmres()  # the factorised operator lacks the rigid projection of β K₀: GMRES on the exact J

    def _residual_dyn(self, D: np.ndarray, x0: np.ndarray, v0: np.ndarray, h: float, t: float, tangent: bool):
        """Residual of a substep (scheme ``self._sch``, :meth:`_scheme`), its tangent (reduced: dense;
        full linear: the contact tangent scaled by ``c_e``; full nonlinear: ``(K_t, K_c)``) and the force scale."""
        if self.model != "linear":
            return self._residual_nonlinear(D, x0, v0, h, t, tangent)
        sc = self._sch
        ce = sc["ce"]
        abar, vbar, _, _ = self._kinematics(D, v0, self._a0)
        xe = x0 + ce * D
        if self.reduced:
            fl, Kb, _ = self.contact.evaluate_local(self.Bc @ xe, ce * t, tangent, blocks=True, h=ce * h)
            R = self.Mr @ abar + self.alpha * (self.Mr @ vbar) + self._beta(h) * (self.Kr @ vbar) \
                + self.Kr @ xe - self.Bc.T @ fl - self.Bg - self._f_drag
            scale = max(float(np.linalg.norm(self.Bc.T @ fl)), float(np.linalg.norm(self.Bg)))
            if not tangent:
                return R, None, scale
            T = (sc["cI"] + self.alpha * sc["cV"]) * self.Mr + (self._beta(h) * sc["cV"] + ce) * self.Kr
            return R, T - ce * self._reduced_contact_tangent(Kb), scale
        fc, Kc, _ = self.contact.evaluate(xe, ce * t, tangent, h=ce * h)
        R = self.m3 * abar + self.alpha * self.m3 * vbar + self._beta(h) * (self.K @ vbar) \
            + self.K @ xe - fc - self.f_g - self._f_drag
        scale = max(float(np.linalg.norm(fc)), float(np.linalg.norm(self.f_g)))
        return R, ((ce * Kc) if tangent else None), scale

    def _reduced_contact_tangent(self, Kb) -> np.ndarray:
        """``Σ_e B_eᵀ K_e B_e`` over the active contact faces (element blocks of the contact tangent,
        ``B_e`` the rows of ``B_c`` at the 18 DOFs of face ``e``)."""
        dofs, Ke = Kb
        if len(dofs) == 0:
            return 0.0
        Be = self.Bc[dofs]  # (n_f, 18, n_z)
        return np.einsum("fpi,fpq,fqj->ij", Be, Ke, Be, optimize=True)

    def _residual_nonlinear(self, D, x0, v0, h: float, t: float, tangent: bool):
        """Residual of the hyperelastic object, ``M ā + C v̄ + f_int(x₀ + c_e Δ) - f_c - f_g - f_d`` with
        ``C = α M + β K₀`` (full model: ``β K₀ P``); tangent: reduced dense, full ``(K_t, K_c)``."""
        sc = self._sch
        ce = sc["ce"]
        abar, vbar, _, _ = self._kinematics(D, v0, self._a0)
        xe = x0 + ce * D
        if self.reduced:
            fl, Kb, _ = self.contact.evaluate_local(self.Bc @ xe, ce * t, tangent, blocks=True, h=ce * h)
            _, fq, Kq = self.rint.internal(xe[6:], tangent)
            fc = self.Bc.T @ fl
            R = self.Mr @ abar + self.alpha * (self.Mr @ vbar) + self._beta(h) * (self.Kd @ vbar) - fc - self.Bg \
                - self._f_drag
            R[6:] += fq
            scale = max(float(np.linalg.norm(fq)), float(np.linalg.norm(fc)), float(np.linalg.norm(self.Bg)))
            if not tangent:
                return R, None, scale
            T = (sc["cI"] + self.alpha * sc["cV"]) * self.Mr + (self._beta(h) * sc["cV"]) * self.Kd
            T[6:, 6:] += ce * Kq
            return R, T - ce * self._reduced_contact_tangent(Kb), scale
        _, fint, K_t = self.solid.assemble(xe, tangent=tangent)
        fc, K_c, _ = self.contact.evaluate(xe, ce * t, tangent, h=ce * h)
        R = self.m3 * abar + self.alpha * self.m3 * vbar + self._beta(h) * self._beta_term(vbar) + fint - fc \
            - self.f_g - self._f_drag
        scale = max(float(np.linalg.norm(fint)), float(np.linalg.norm(fc)), float(np.linalg.norm(self.f_g)))
        return R, ((K_t, K_c) if tangent else None), scale

    def _newton_dyn(self, x0, v0, h: float, t: float, D0, deadline: float):
        o = self.options
        D = np.array(D0, float)
        try:
            R, _, scale = self._residual_dyn(D, x0, v0, h, t, False)
        except InvertedElementError:  # the predictor inverts an element: start from the last state
            D = np.zeros_like(D)
            R, _, scale = self._residual_dyn(D, x0, v0, h, t, False)
        res = float(np.linalg.norm(R))
        T = None  # the tangent is formed only when a Newton step is needed
        for it in range(1, self.max_iter + 1):
            tol = max(self._atol, o.rtol * max(scale, 1e-300))
            if res <= tol:
                return D, True, it - 1, res
            if time.perf_counter() > deadline:
                return D, False, it - 1, res
            if T is None:
                R, T, scale = self._residual_dyn(D, x0, v0, h, t, True)
            try:
                if self.reduced:
                    dD = np.linalg.solve(T, -R)
                elif self.model == "linear":
                    dD = self._op(h).solve(-R, T)
                else:
                    dD = self._solve_nonlinear(h, R, T)
            except (RuntimeError, np.linalg.LinAlgError):
                return D, False, it - 1, res
            dmax = float(np.sqrt((self._local_u(dD).reshape(-1, 3) ** 2).sum(axis=1).max(initial=0.0)))
            if dmax > NEWTON_STEP_MAX * self.h:
                dD = dD * (NEWTON_STEP_MAX * self.h / dmax)
            alpha = 1.0
            for _ in range(8):  # backtracking on the residual norm (tangent only at the accepted point)
                Dt = D + alpha * dD
                try:
                    Rt, _, st = self._residual_dyn(Dt, x0, v0, h, t, False)
                    rt = float(np.linalg.norm(Rt))
                except InvertedElementError:  # the trial inverts an element: shorter step
                    rt, st = np.inf, scale
                if rt <= (1.0 - 1e-4 * alpha) * res or (alpha == 1.0 and rt <= 10.0 * res and it <= 3):
                    break
                alpha *= 0.5
            self.dyn_stats["newton"] += 1
            if not np.isfinite(rt):
                return D, False, it, res
            D, res, scale = Dt, rt, st
            if res <= max(self._atol, o.rtol * max(scale, 1e-300)):
                return D, True, it, res
            R, T, scale = self._residual_dyn(D, x0, v0, h, t, True)
        tol = max(self._atol, o.rtol * max(scale, 1e-300))
        return D, res <= tol, self.max_iter, res

    def _rigid_predictor(self, x0: np.ndarray, v0: np.ndarray, h: float) -> np.ndarray:
        """Predicted increment ``D₀`` of a substep ``h`` of the full nonlinear model (the Newton start; its
        midpoint ``u₀ + D₀/2`` carries the rigid projection of ``β K₀``): ``h v₀`` with its rigid part replaced
        by the rigid motion of the previous increment ``D_p`` (substep ``h_p``) continued on the circle.
        With the modes ``R_p`` at the midpoint of ``D_p`` and ``a = G(u₀ - D_p/2) D_p`` (translation ``a_t``,
        rotation ``a_r``; ``a_r = 2 tan(θ/2) ω̂`` exactly for a rigid increment), ``θ = 2 atan(|a_r|/2) h/h_p``
        about ``â_r`` and

            D₀ = h v₀ - (h/h_p) R_p a + [x_c + a_t h/h_p + Rot(θ) (x₀ - x_c) - x₀]

        (``x_c`` the lumped-mass centre of ``X + u₀``, ``Rot`` by Rodrigues). Without a previous increment
        ``D₀ = h v₀``."""
        D0 = h * v0
        if self._D_prev is None:
            return D0
        Dp, hp = self._D_prev, self._h_prev
        Rp, Gp = self._rigid_projection(x0 - 0.5 * Dp)
        a = Gp @ Dp
        x = self.X + x0.reshape(-1, 3)
        m = self.m3[::3]
        xc = (m[:, None] * x).sum(0) / m.sum()
        nr = float(np.linalg.norm(a[3:]))
        th = 2.0 * np.arctan(0.5 * nr) * (h / hp)
        r0 = x - xc
        r = r0
        if nr > 0.0:
            k = a[3:] / nr
            r = r0 * np.cos(th) + np.cross(k, r0) * np.sin(th) + np.outer(r0 @ k, k) * (1.0 - np.cos(th))
        rigid = (a[:3] * (h / hp) + r - r0).reshape(-1)
        return D0 - (h / hp) * (Rp @ a) + rigid

    SUBSTEP_LOG_COLUMNS = ("t_end", "h", "ga", "d_max")  # then per face: normal force f . n [N], active points

    def set_substep_monitor(self, on: bool = True) -> None:
        """Substep monitor: with ``on`` every step leaves in :attr:`last_substep_log` one row per accepted substep,
        ``(t_end, h, ga, d_max, f_n[0], n_active[0], ..., f_n[K-1], n_active[K-1])``: the end of the substep as a
        fraction of the control step, its size [s], 1 for a generalized-alpha substep, the largest nodal
        deformation norm with the rigid motion removed (:meth:`deformation`, the measure of
        ``PhysicsState.deformation_max``) on the state after the substep, and per rigid face (the order of
        :meth:`body_faces`: pads, then the support) the normal contact force of the substep's final evaluation
        (``f . n``, compressive positive, as :meth:`FaceContact.face_forces`) and its active points. The monitor only
        reads the state (the native step computes the same rows, ``SubstepMonitor`` in ``cpp/fem``)."""
        self.substep_monitor = bool(on)
        self.last_substep_log = None
        nat = getattr(self, "_native", None)
        if nat is not None:
            nat.set_monitor(self.substep_monitor)

    def _monitor_row(self, t_end: float, h: float, ga: bool) -> list:
        info = self.contact.last_info
        row = [float(t_end), float(h), 1.0 if ga else 0.0,
               float(np.linalg.norm(self.deformation(self.z), axis=1).max())]
        for k in range(len(info.get("force", []))):
            row += [float(np.asarray(info["force"][k]) @ np.asarray(info["normal"][k])), float(info["n_active"][k])]
        return row

    def step(self, pads, support=None) -> PhysicsState:
        ad = getattr(self, "_adaptive", None)
        if ad is not None and not ad.inside:  # self-verifying ROM: check, fallback, basis update
            return ad.step(pads, support)
        if getattr(self, "_native", None) is not None:  # the whole step in C++ (src/native_fem)
            return self._native.step(pads, support)
        t_start = time.perf_counter()
        deadline = t_start + self.options.time_budget_s
        self.contact.set_targets(self.body_faces(pads, support))
        # contact is evaluated on the faces near the pads and the support only: within two element
        # sizes plus the distance the surface can travel in the step at its present speed (x 2)
        ld = self.contact.local_dofs
        v_loc = (self.Bc @ self.vr) if self.reduced else self.v[ld]
        speed = float(np.linalg.norm(v_loc.reshape(-1, 3), axis=1).max()) if v_loc.size else 0.0
        self.contact.prepare(self._local_u(self.z), 2.0 * self.h + 2.0 * speed * self.dt)
        remaining, h_frac, depth, its, sub, rejects = 1.0, 1.0, 0, 0, 0, 0
        # substep plan: free (substep_plan None) the substeps are chosen below and recorded; frozen they are taken from
        # the plan, split where the rules below need a finer substep and switched to the impact integrator where
        # they need it (refined, never coarsened); the native step does the same (SubstepPlan in cpp/fem)
        frozen = self.substep_plan is not None
        if frozen:
            p_h = [float(x) for x in self.substep_plan[0]]
            p_ga = [bool(x) for x in self.substep_plan[1]]
        else:
            p_h, p_ga = [], []
        ip, splits = 0, 0
        mon = [] if getattr(self, "substep_monitor", False) else None
        # after a rejected (impact under-resolved) substep the substeps grow by at most 2x per accepted substep until an
        # accepted substep is in the impact: a rejected substep shows an impact inside it, and when the repeated, short
        # substep does not reach it yet (a slow approach, no predicted time to contact) jumping back to the whole
        # remainder only repeats the rejection (cycles of reject / short substep, 2026-11-15i)
        limited = False

        def split(lim):
            nonlocal splits
            p = p_h[ip]
            n = max(2, int(np.ceil(p / lim - 1e-9)))
            p_h[ip:ip + 1] = [p / n] * n
            p_ga[ip:ip + 1] = [p_ga[ip]] * n
            splits += 1

        while remaining > 1e-12:
            lim = np.inf  # the impact / approach cap and the rotation limit
            if self._h_cap is not None:
                lim = self._h_cap / self.dt
            if self.floating:  # the body turns at most FRAME_THETA_MAX in a substep
                w = self._angular_speed(self.vr if self.reduced else self.v)
                if w > 0.0:
                    lim = min(lim, self._dyadic_floor(FRAME_THETA_MAX / w) / self.dt)
            rule_ga = self._in_impact and self.impact_integrator == "generalized-alpha"
            if frozen:
                if ip >= len(p_h):  # round-off of the fractions
                    p_h.append(remaining)
                    p_ga.append(False)
                if p_h[ip] > lim * (1.0 + 1e-12):
                    split(lim)
                hf = min(p_h[ip], remaining)
                p_ga[ip] = p_ga[ip] or rule_ga
                ga = p_ga[ip]
            else:
                hf = min(min(h_frac, remaining), lim)
                ga = rule_ga
            tl = hf / remaining
            h = self.dt * hf
            x0 = self.z
            v0 = self.vr if self.reduced else self.v
            self._a0 = self.ar if self.reduced else self.a
            self._sch = self._scheme(h, ga)
            D0 = h * v0
            self._f_drag = self._drag_force(v0)
            if self.model != "linear" and not self.reduced:
                # rigid projection of β K₀, frozen for the Newton solve (residual and tangent share it, Newton
                # stays exact): modes at the midpoint of the predicted increment (:meth:`_rigid_predictor`),
                # which is also the Newton start
                D0 = self._rigid_predictor(x0, v0, h)
                self._rigid_P = self._rigid_projection(x0 + 0.5 * D0)
            D, ok, nit, res = self._newton_dyn(x0, v0, h, tl, D0, deadline)
            its += nit
            if ok:
                _, _, v1, a1 = self._kinematics(D, v0, self._a0)
                reject, h_imp = self._impact_control(v1, v0, h, tl)
                if reject and rejects >= IMPACT_MAX_REJECTS:  # never accept an under-resolved impact substep
                    self.dyn_stats["plan_splits"] = self.dyn_stats.get("plan_splits", 0) + splits
                    raise PhysicsStepError(f"dynamic step: impact not resolved after {rejects} rejected substeps "
                                           f"(substep {hf:.3g} of the step, impact substep {h_imp:.3g} s)")
                if reject:  # impact under-resolved: repeat with the impact substep
                    rejects += 1
                    limited = True
                    self.dyn_stats["impact_cuts"] += 1
                    if frozen:
                        split(h_imp / self.dt)
                    else:
                        h_frac = h_imp / self.dt
                    continue
                if h_imp is not None:
                    self.dyn_stats["impact_substeps"] += 1
                    limited = False
                if frozen:
                    ip += 1
                else:
                    p_h.append(hf)
                    p_ga.append(bool(ga))
                x1 = x0 + D
                if self._substep_record is not None:  # self-verifying ROM: the substep as solved, before the commit
                    c = self.contact
                    self._substep_record.append({
                        "x0": x0.copy(), "v0": v0.copy(), "a0": None if self._a0 is None else np.array(self._a0),
                        "D": D.copy(), "tl": tl, "sch": dict(self._sch), "contact": c.snapshot(),
                        "sel": None if c.sel is None else c.sel.copy(),
                        "gb": (self.frame_Q.T if self.floating else np.eye(3)) @ np.asarray(self.gravity, float)})
                self._D_prev, self._h_prev = D, h
                self.contact.commit(self._local_u(x1), tl, h=h)
                if self.reduced:
                    self.vr, self.ar = v1, a1
                else:
                    self.v, self.a = v1, a1
                self.z = x1
                if self.floating:
                    self._rebase()
                remaining -= hf
                sub += 1
                if mon is not None:
                    mon.append(self._monitor_row(1.0 - remaining, h, ga))
                h_frac = min(remaining, 2.0 * hf) if (depth or limited) else remaining
                depth = max(0, depth - 1)
            else:
                depth += 1
                if time.perf_counter() > deadline or depth > self.max_substep_depth:
                    self.dyn_stats["plan_splits"] = self.dyn_stats.get("plan_splits", 0) + splits
                    raise PhysicsStepError(f"dynamic step: no convergence (substep {hf:.3g} of the step, "
                                           f"|R| = {res:.2e})")
                if frozen:
                    split(0.5 * hf)
                else:
                    h_frac = hf / 2.0
        self.last_plan = (np.array(p_h, float), np.array(p_ga, float))
        self.dyn_stats["plan_splits"] = self.dyn_stats.get("plan_splits", 0) + splits
        if mon is not None:
            self.last_substep_log = np.array(mon, float)
        wall = time.perf_counter() - t_start
        self.dyn_stats["steps"] += 1
        self.dyn_stats["substeps"] += sub
        self.dyn_stats["wall_s"] += wall
        self.stats["steps"] += 1
        self.stats["solved_steps"] += 1
        self.stats["newton_iterations"] += its
        return self._finish_step({"solved": True, "iterations": its, "cuts": sub - 1, "substeps": sub, "wall_s": wall})

    def describe(self) -> dict:
        d = super().describe()
        d["model"] = self.name
        if self.placed and self.reduced:
            d["rom_r"] = int(self._r)
        return d
