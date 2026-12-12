"""FEM object physics for the examples: linear elastic or neo-Hookean T10 object, full or reduced.

The object is a T10 mesh of :mod:`src.nonlinear.mesher` (sphere, cylinder or box) placed on the
support in the world frame. Its response to the rigid pads and the support is quasi-static:

    f_int(u) = f_c(u) + f_g,

``f_int`` the internal force of a :class:`~src.nonlinear.solid.HyperelasticSolid` (neo-Hookean,
Total Lagrangian) or a :class:`~src.fem.linear_solid.LinearElasticSolid` (small strain), ``f_c`` the
penalty contact with friction against the moving rigid faces (:class:`~src.nonlinear.face_contact.FaceContact`)
and ``f_g`` the consistent self-weight. ``u`` is the total displacement, rigid motion included
(translations are exact in both models; the object is held by contact and friction only, so no
rigid-body constraint is imposed).

Reduced model (``rom=``): ``u = R₆ a + Φ q`` with the six rigid-body modes ``R₆`` (translations and
linearised rotations about the centroid) and a POD basis ``Φ`` of deformation snapshots (rigid part
removed, ``C Φ = 0``). The internal force acts on the deformation coordinates only,
``r_q = Φᵀ f_int(Φ q)`` (nonlinear: ECSW hyper-reduced; linear: constant ``Φᵀ K Φ``), contact and
gravity on all coordinates. The basis is stored in the object's mesh frame and rotated to the placed
pose, so it does not depend on where the object stands.

Each :meth:`FEMObject.step` solves from the committed pad poses to the new ones: Newton with
backtracking line search, the best of three predictors (unchanged, extrapolated, rigidly carried
with the pads), halving of the load increment on failure (at most ``max_cuts``), and a wall-time
budget per step; a step that fails raises :class:`~src.grasp.object_physics.PhysicsStepError` with
the cause.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..fem.linear_solid import LinearElasticSolid
from ..fem.material import LinearElasticMaterial
from ..nonlinear.face_contact import FaceContact
from ..nonlinear.hyperelastic import NeoHookeanMaterial
from ..nonlinear.mesher import make_object_mesh
from ..nonlinear.rom import ReducedObjectModel
from ..nonlinear.scenarios import mesh_size
from ..nonlinear.solid import HyperelasticSolid, InvertedElementError
from ..utils.config import PROJECT_ROOT
from .object_physics import BodyForce, ObjectPhysics, PhysicsState, PhysicsStepError

G = 9.80665

# production meshes of the nonlinear-object stages (≈ 15k DOFs)
MESHES = {
    "sphere": {"radius": 0.012, "n_diam": 8},
    "cylinder": {"radius": 0.012, "length": 0.030, "n_diam": 8, "n_len": 10},
    "box": {"size": [0.030, 0.024, 0.020], "n": [10, 8, 6]},
}
# mesh axes in the grasp frame (columns; grasp frame: x along the fingers, y the jaw axis, z up). The
# axis the plate squeezes of the nonlinear-object stages (sphere z, cylinder x, box y) is the jaw axis.
MESH_TO_GRASP = {
    "box": np.eye(3),
    "cylinder": np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
    "sphere": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]),
}
ROM_BASIS_DIR = PROJECT_ROOT / "results" / "rom"
ROM_DATA_DIR = PROJECT_ROOT / "data" / "examples"


def rom_paths(model: str, shape: str, material: str) -> tuple[Path, Path]:
    """Basis (large, regenerable) and the small JSON with the mesh / ECSW data of a reduced model."""
    key = f"{model}_{shape}_{material}"
    return ROM_BASIS_DIR / f"{key}_basis.npz", ROM_DATA_DIR / f"{key}_rom.json"


def surface_triangles(tris6: np.ndarray) -> np.ndarray:
    """Split tri6 faces ``[c0 c1 c2 m01 m12 m02]`` into 4 linear triangles each (orientation kept)."""
    t = np.asarray(tris6, np.int64)
    return np.concatenate([t[:, [0, 3, 5]], t[:, [3, 1, 4]], t[:, [5, 4, 2]], t[:, [3, 4, 5]]])


def _rodrigues(theta: np.ndarray) -> np.ndarray:
    a = float(np.linalg.norm(theta))
    if a < 1e-15:
        return np.eye(3)
    k = theta / a
    Kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(a) * Kx + (1.0 - np.cos(a)) * Kx @ Kx


@dataclass
class SolverOptions:
    rtol: float = 1e-6            # |R| ≤ rtol · force scale
    atol: float = 1e-10           # [N]; raised to 1e-12 E h² (round-off of the stiff materials)
    max_iter: int = 15            # Newton iterations per (sub)increment
    max_backtracks: int = 6
    nonmonotone_factor: float = 10.0  # a full Newton step may raise |R| by this factor ...
    nonmonotone_steps: int = 3        # ... this many times per Newton solve (active-set changes)
    max_cuts: int = 12            # depth of the load-increment halving: smallest increment 2^-max_cuts of the step
    time_budget_s: float = 180.0  # wall time per control step before giving up
    verbose: bool = False


class LinearContactSolver:
    """Exact Newton solves of the linear full model, ``(K - K_c + K_pins) dz = b``, with ``K`` factorised once.

    ``K`` (free object, six rigid modes) is regularised by springs ``κ`` on six interior DOFs (3-2-1 on
    three interior nodes): ``A = K + κ E_fix E_fixᵀ``, factorised once. The tangent of a Newton
    iteration differs from ``A`` only on a small DOF set ``S`` (the fixing DOFs, the DOFs of the active
    contact faces and the settling pins): ``K_t = A - U M Uᵀ``, ``U = E_S``. With ``y = M Uᵀ dz`` the
    solution is ``dz = A⁻¹ (b + U y)``, ``(I - M G) y = M (A⁻¹ b)_S``, ``G = (A⁻¹)_SS``, so an iteration
    costs two back-substitutions and one dense solve of size ``|S|``. Columns of ``A⁻¹`` are computed
    once per DOF when it first enters ``S`` and kept (rows: the candidate DOFs that can enter ``S``)."""

    def __init__(self, K: sp.spmatrix, X: np.ndarray, contact_dofs: np.ndarray, kappa: float) -> None:
        N = X.shape[0]
        n = 3 * N
        cand_nodes = np.unique(np.asarray(contact_dofs) // 3)
        interior = np.setdiff1d(np.arange(N), cand_nodes)
        pool = interior if interior.size >= 3 else np.arange(N)
        c = X.mean(axis=0)
        d = X[pool] - c
        a = pool[int(np.argmin(np.linalg.norm(d, axis=1)))]
        b = pool[int(np.argmax(d[:, 0]))]
        # the third node: the largest z motion under a rotation about the line a-b, |(u x (X - X_a))_z|, so that the
        # three nodes fix every rigid mode (before 2026-11-15i the node of the largest y, which can lie on the line a-b:
        # on the coarse 4 x 3 x 3 box it was the mirror of b through a, A was singular and the Woodbury solve wrong)
        u = (X[b] - X[a]) / np.linalg.norm(X[b] - X[a])
        cc = pool[int(np.argmax(np.abs(np.cross(u, X[pool] - X[a])[:, 2])))]
        self.fix = np.array([3 * a, 3 * a + 1, 3 * a + 2, 3 * b + 1, 3 * b + 2, 3 * cc + 2])
        self.kappa = float(kappa)
        A = (K + sp.csr_matrix((np.full(6, self.kappa), (self.fix, self.fix)), shape=(n, n))).tocsc()
        self.lu = spla.splu(A, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        self.n = n
        self.cand = np.unique(np.concatenate([np.asarray(contact_dofs, np.int64), self.fix]))
        self.row = -np.ones(n, np.int64)
        self.row[self.cand] = np.arange(self.cand.size)
        self.col = {}          # DOF -> column index in self.cols
        self.cols = np.zeros((self.cand.size, 0))
        self.n_back = 0

    def add_candidates(self, dofs: np.ndarray) -> None:
        """Extra DOFs that may enter ``S`` (e.g. the settling pins); drops the column cache."""
        new = np.setdiff1d(np.asarray(dofs, np.int64), self.cand)
        if new.size:
            self.cand = np.concatenate([self.cand, new])
            self.row[:] = -1
            self.row[self.cand] = np.arange(self.cand.size)
            self.col, self.cols = {}, np.zeros((self.cand.size, 0))

    def _columns(self, S: np.ndarray) -> np.ndarray:
        miss = np.array([j for j in S if j not in self.col], np.int64)
        if miss.size:
            for k0 in range(0, miss.size, 256):
                m = miss[k0:k0 + 256]
                E = np.zeros((self.n, m.size))
                E[m, np.arange(m.size)] = 1.0
                Z = self.lu.solve(E)
                self.n_back += m.size
                base = self.cols.shape[1]
                self.cols = np.concatenate([self.cols, Z[self.cand]], axis=1)
                for k, j in enumerate(m):
                    self.col[int(j)] = base + k
        return self.cols[np.ix_(self.row[S], [self.col[int(j)] for j in S])]

    def solve(self, b: np.ndarray, Kc_glob: sp.spmatrix, pins=None) -> np.ndarray:
        """``(K - Kc_glob + K_pins)⁻¹ b`` (``pins`` = (dofs, k) springs, as in :meth:`FEMObject._residual`)."""
        Kc = Kc_glob.tocsr()
        act = np.unique(Kc.indices) if Kc.nnz else np.zeros(0, np.int64)
        parts = [self.fix, act] + ([np.asarray(pins[0], np.int64)] if pins is not None else [])
        S = np.unique(np.concatenate(parts))
        M = np.asarray(Kc[S][:, S].todense())
        loc = {int(j): k for k, j in enumerate(S)}
        for j in self.fix:
            M[loc[int(j)], loc[int(j)]] += self.kappa
        if pins is not None:
            for j in np.asarray(pins[0], np.int64):
                M[loc[int(j)], loc[int(j)]] -= float(pins[1])
        x0 = self.lu.solve(b)
        G = self._columns(S)
        y = np.linalg.solve(np.eye(S.size) - M @ G, M @ x0[S])
        rhs = np.array(b, float)
        rhs[S] += y
        self.n_back += 2
        return self.lu.solve(rhs)


class FEMObject(ObjectPhysics):
    """Quasi-static FEM object (see the module docstring).

    Parameters
    ----------
    model : 'linear' | 'nonlinear'
    shape : 'sphere' | 'cylinder' | 'box'
    material : LinearElasticMaterial (linear) or NeoHookeanMaterial (nonlinear), with density
    mesh : mesher parameters (default: :data:`MESHES`)
    formulation : nonlinear only: 'displacement' | 'mean_dilatation' (default: mean dilatation for ν ≥ 0.45)
    rom : None (full model), or a dict ``{"Phi": (3N, r) mesh-frame basis, "elements", "weights"}``,
          or ``"auto"`` to load the stored offline products (:func:`rom_paths`)
    rom_r : number of POD modes used (default: all stored)
    penalty_alpha : contact penalty ``ε_N = α E / h``
    """

    def __init__(self, model: str, shape: str, material, *, mesh: dict | None = None, formulation: str | None = None,
                 rom=None, rom_r: int | None = None, penalty_alpha: float = 200.0, tangential_factor: float = 0.1,
                 support_factor: float = 0.1,
                 gravity=(0.0, 0.0, -G),
                 options: SolverOptions | None = None) -> None:
        if model not in ("linear", "nonlinear"):
            raise ValueError("model must be 'linear' or 'nonlinear'")
        if shape not in MESHES:
            raise ValueError(f"shape must be one of {sorted(MESHES)}")
        if model == "linear" and not isinstance(material, LinearElasticMaterial):
            raise TypeError("the linear model needs a LinearElasticMaterial")
        if model == "nonlinear" and not isinstance(material, NeoHookeanMaterial):
            raise TypeError("the nonlinear model needs a NeoHookeanMaterial")
        self.model, self.shape, self.material = model, shape, material
        self.mesh_params = dict(MESHES[shape] if mesh is None else mesh)
        self.om = make_object_mesh(shape, **self.mesh_params)
        if formulation is None:
            formulation = "linear" if model == "linear" else (
                "mean_dilatation" if material.poisson_ratio >= 0.45 else "displacement")
        self.formulation = formulation
        self.penalty_alpha = float(penalty_alpha)
        self.tangential_factor = float(tangential_factor)
        self.support_factor = float(support_factor)
        self.gravity = np.asarray(gravity, float)
        self.options = options or SolverOptions()
        self.rom_spec, self.rom_r = rom, rom_r
        self.h = mesh_size(self.om)
        self.name = f"{model} FEM" + (" (reduced)" if rom is not None else "")
        self.placed = False
        self.progress = None  # optional progress(stage, fraction) while the object is set up

    # ------------------------------------------------------------ object data
    @property
    def E(self) -> float:
        return float(self.material.youngs_modulus)

    @property
    def mass(self) -> float:
        m = self.om.nodes  # reference volume from the solid once placed, else from the mesh
        if self.placed:
            return float(self.material.density * self.solid.nodal_volumes().sum())
        return float(self.material.density * _mesh_volume(m, self.om.tets))

    def extent_grasp(self) -> np.ndarray:
        """Extents of the object along the grasp-frame axes (along fingers, jaw axis, up) [m]."""
        Xg = self.om.nodes @ MESH_TO_GRASP[self.shape].T
        return Xg.max(axis=0) - Xg.min(axis=0)

    @property
    def width(self) -> float:
        return float(self.extent_grasp()[1])

    @property
    def height(self) -> float:
        return float(self.extent_grasp()[2])

    @property
    def n_dof(self) -> int:
        return int(self.om.n_dofs)

    @property
    def reduced(self) -> bool:
        return self.rom_spec is not None

    def describe(self) -> dict:
        d = {"model": self.name, "shape": self.shape, "material": getattr(self.material, "name", ""),
             "E": self.E, "nu": float(self.material.poisson_ratio), "density": float(self.material.density),
             "mass": self.mass, "n_dof": self.n_dof, "formulation": self.formulation, "h": self.h}
        if self.placed and self.reduced:
            d["rom_r"] = int(self.Phi.shape[1])
            d["ecsw_elements"] = None if self.ecsw is None else int(len(self.ecsw[0]))
        return d

    # ------------------------------------------------------------ setup
    def _build_solid(self, X: np.ndarray):
        """The solid of the placed mesh (hook: a subclass with a non-uniform material returns its own)."""
        if self.model == "linear":
            return LinearElasticSolid(X, self.om.tets, self.material)
        return HyperelasticSolid(X, self.om.tets, self.material, self.formulation)

    def _report(self, stage: str, fraction: float | None = None) -> None:
        """Progress of the setup to ``self.progress`` (lines calling this are left out of the basis hash)."""
        if self.progress is not None:
            self.progress(stage, fraction)

    def place(self, support, pads, position_xy, R_grasp) -> PhysicsState:
        """Object on ``support`` (inward normal up), grasp frame ``R_grasp`` (columns: along the fingers,
        jaw axis, up), centroid above ``position_xy``; solves the rest state under gravity."""
        R_obj = np.asarray(R_grasp, float) @ MESH_TO_GRASP[self.shape]
        X = self.om.nodes @ R_obj.T
        n = support.normal
        c = np.array([position_xy[0], position_xy[1], 0.0])
        X = X - X.mean(axis=0) * np.array([1.0, 1.0, 0.0]) + c * np.array([1.0, 1.0, 0.0])
        X = X - (((X - support.center) @ n).min()) * n  # bottom touching the support
        self.R_obj = R_obj
        self._report("assembling the stiffness")
        self.solid = self._build_solid(X)
        self.X = X
        self.eps_n = self.penalty_alpha * self.E / self.h
        self.faces_names = [f.name for f in pads] + [support.name]
        eps = np.array([(self.support_factor if getattr(f, "support", False) else 1.0) * self.eps_n for f in pads]
                       + [self.support_factor * self.eps_n])
        from ..native_fem import enabled as native_enabled  # C++ contact (src/native_fem) when built

        contact_cls = FaceContact
        if native_enabled():
            from ..native_fem.contact import NativeFaceContact as contact_cls
        self.contact = contact_cls(X, self.om.contact_tris, list(pads) + [support], eps, self.tangential_factor * eps)
        self.fast = None
        if self.model == "linear" and not self.reduced:  # K factorised once (see LinearContactSolver)
            self._report("factorising the stiffness")
            self.fast = LinearContactSolver(self.solid.K, X, self.contact.local_dofs, self.E * self.h)
        self.f_g = self.solid.gravity_force(self.gravity)
        self.R6 = self.solid.rigid_body_modes()
        C = self.solid.rigid_body_constraints()
        self._C, self._CR = C, C @ self.R6
        m = self.solid.nodal_volumes()
        self.Xc = (m[:, None] * X).sum(0) / m.sum()
        self.surf_nodes = np.unique(self.om.mesh.surface_tris)
        loc = -np.ones(self.om.n_nodes, np.int64)
        loc[self.surf_nodes] = np.arange(len(self.surf_nodes))
        self.surf_tris = loc[surface_triangles(self.om.mesh.surface_tris)]
        self.ecsw = None
        self._gfac = 1.0
        self._pins = None
        self._energy = 0.0
        self._energy_merit = False
        self._support_loaded = True
        if self.reduced:
            self._report("loading the reduced basis")
            self._setup_rom()
        self.z = np.zeros(self._nz)
        self.dz_last = None
        self.placed = True
        self.stats = {"steps": 0, "solved_steps": 0, "newton_iterations": 0, "cuts": 0, "factorizations": 0,
                      "wall_s": 0.0, "residual_evaluations": 0}
        self._settle()
        return self.state

    def _setup_rom(self) -> None:
        spec = self.rom_spec
        if isinstance(spec, (str, Path)):
            spec = load_rom(self.model, self.shape, self.material.name) if str(spec) == "auto" else load_rom_file(spec)
        Phi_m = np.asarray(spec["Phi"], float)
        if self.rom_r is not None:
            Phi_m = Phi_m[:, : int(self.rom_r)]
        N = self.om.n_nodes
        Phi = np.einsum("ij,njr->nir", self.R_obj, Phi_m.reshape(N, 3, -1)).reshape(3 * N, -1)
        self.Phi = Phi
        self.B = np.concatenate([self.R6, Phi], axis=1)
        self.Bc = np.ascontiguousarray(self.B[self.contact.local_dofs])
        self.Bg = self.B.T @ self.f_g
        r = Phi.shape[1]
        if self.model == "linear":
            self.Kr = Phi.T @ (self.solid.K @ Phi)
            self.Kr = 0.5 * (self.Kr + self.Kr.T)
            self.rint = None
        else:
            E, w = spec.get("elements"), spec.get("weights")
            if E is not None and w is not None:
                self.ecsw = (np.asarray(E, np.int64), np.asarray(w, float))
            self.rint = ReducedObjectModel(self.solid, Phi, *(self.ecsw or (None, None)))
        self._r = r

    @property
    def _nz(self) -> int:
        return 6 + self._r if self.reduced else self.solid.n_dof

    # ------------------------------------------------------------ kinematics of the state
    def displacement(self, z: np.ndarray | None = None) -> np.ndarray:
        z = self.z if z is None else z
        return self.B @ z if self.reduced else z

    def _local_u(self, z: np.ndarray) -> np.ndarray:
        return self.Bc @ z if self.reduced else z.reshape(-1, 3)[self.contact.node_ids].reshape(-1)

    def rigid_coordinates(self, z: np.ndarray | None = None) -> np.ndarray:
        """Rigid-body coordinates ``a`` (translation of the centroid, linearised rotation)."""
        z = self.z if z is None else z
        if self.reduced:
            return z[:6].copy()
        return np.linalg.solve(self._CR, self._C @ z)

    def deformation(self, z: np.ndarray | None = None) -> np.ndarray:
        """(N, 3) displacement with the rigid motion removed."""
        z = self.z if z is None else z
        if self.reduced:
            return (self.Phi @ z[6:]).reshape(-1, 3)
        return (z - self.R6 @ self.rigid_coordinates(z)).reshape(-1, 3)

    def deformation_mesh_frame(self) -> np.ndarray:
        """Deformation (rigid motion removed) in the object's mesh frame, flat (3N,) (ROM snapshots)."""
        return (self.deformation() @ self.R_obj).reshape(-1)

    def surface(self, deform_scale: float = 1.0):
        """Vertices (surface nodes incl. mid-edge nodes), triangles and |u| (rigid motion removed)."""
        idx = self.surf_nodes
        if self.reduced:
            B = self.B.reshape(-1, 3, self._nz)[idx]
            u = B @ self.z
            ud = B[:, :, 6:] @ self.z[6:]
        else:
            u = self.z.reshape(-1, 3)[idx]
            ud = self.deformation()[idx]
        if deform_scale != 1.0:
            u = u + (float(deform_scale) - 1.0) * ud
        return self.X[idx] + u, self.surf_tris, np.linalg.norm(ud, axis=1)

    # ------------------------------------------------------------ residual
    def _residual(self, z: np.ndarray, t: float, tangent: bool = True):
        self.stats["residual_evaluations"] += 1
        if self.reduced:
            q = z[6:]
            nz = self._nz
            R = np.zeros(nz)
            K = np.zeros((nz, nz)) if tangent else None
            if self.model == "linear":
                R[6:] = self.Kr @ q
                Eint = 0.5 * float(q @ R[6:])
                if tangent:
                    K[6:, 6:] = self.Kr
            else:
                Eint, fr, Kr = self.rint.internal(q, tangent)
                R[6:] = fr
                if tangent:
                    K[6:, 6:] = Kr
            scale = float(np.linalg.norm(R))
            fl, Kl, Ec = self.contact.evaluate_local(self.Bc @ z, t, tangent)
            self._energy = Eint + Ec - self._gfac * float(self.Bg @ z)
            fr_c = self.Bc.T @ fl
            R -= fr_c + self._gfac * self.Bg
            scale = max(scale, float(np.linalg.norm(fr_c)), float(np.linalg.norm(self.Bg)))
            if tangent and Kl.nnz:
                act = np.unique(Kl.indices)
                Ba = self.Bc[act]
                K -= Ba.T @ (Kl[act][:, act] @ Ba)
            if self._pins is not None:
                idx, kp = self._pins
                R[idx] += kp * z[idx]
                self._energy += 0.5 * kp * float(z[idx] @ z[idx])
                if tangent:
                    K[idx, idx] += kp
            return R, K, scale
        Eint, fint, Kint = self.solid.assemble(z, tangent=tangent)
        fc, Kc, Ec = self.contact.evaluate(z, t, tangent)
        self._energy = Eint + Ec - self._gfac * float(self.f_g @ z)
        R = fint - fc - self._gfac * self.f_g
        scale = max(float(np.linalg.norm(fint)), float(np.linalg.norm(fc)), float(np.linalg.norm(self.f_g)))
        if self.fast is not None:  # linear: the tangent is K (factorised once) corrected on the contact DOFs
            if self._pins is not None:
                idx, kp = self._pins
                R[idx] += kp * z[idx]
                self._energy += 0.5 * kp * float(z[idx] @ z[idx])
            return R, (("lowrank", Kc, self._pins) if tangent else None), scale
        K = (Kint - Kc) if tangent else None
        if self._pins is not None:
            idx, kp = self._pins
            R[idx] += kp * z[idx]
            self._energy += 0.5 * kp * float(z[idx] @ z[idx])
            if tangent:
                K = K + sp.csr_matrix((np.full(len(idx), kp), (idx, idx)), shape=K.shape)
        return R, (K.tocsc() if tangent else None), scale

    def _solve(self, K, rhs: np.ndarray) -> np.ndarray:
        if isinstance(K, tuple) and K[0] == "lowrank":
            return self.fast.solve(rhs, K[1], K[2])
        self.stats["factorizations"] += 1
        if self.reduced:
            return np.linalg.solve(K, rhs)
        # The friction tangent is unsymmetric but its structure is symmetric and its diagonal dominant:
        # SuperLU's symmetric mode (minimum degree on A + Aᵀ, diagonal pivots) keeps the fill of the
        # symmetric case (≈ 1 s for 15k DOFs; partial pivoting with the same ordering fills 5× more and
        # takes 20 s). Checked by the residual; COLAMD with partial pivoting is the fallback.
        lu = spla.splu(K, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        x = lu.solve(rhs)
        if np.all(np.isfinite(x)) and np.linalg.norm(K @ x - rhs) <= 1e-8 * max(np.linalg.norm(rhs), 1e-300):
            return x
        return spla.splu(K, permc_spec="COLAMD").solve(rhs)

    @property
    def _atol(self) -> float:
        return max(self.options.atol, 1e-12 * self.E * self.h**2)

    def _newton(self, z0: np.ndarray, t: float, deadline: float, first=None):
        o = self.options
        atol = self._atol
        z = np.array(z0, float)
        try:
            R, K, scale = first if first is not None else self._residual(z, t)
        except InvertedElementError:
            return z, False, 0, np.inf, "inverted element at the predictor"
        res = float(np.linalg.norm(R))
        energy = self._energy
        nonmono = 0
        for it in range(1, o.max_iter + 1):
            tol = max(atol, o.rtol * scale)
            if res <= tol:
                return z, True, it - 1, res, ""
            if time.perf_counter() > deadline:
                return z, False, it - 1, res, "time budget exceeded"
            try:
                dz = self._solve(K, -R)
            except (RuntimeError, np.linalg.LinAlgError) as e:
                return z, False, it - 1, res, f"singular tangent ({e})"
            if not np.all(np.isfinite(dz)):
                return z, False, it - 1, res, "non-finite Newton step"
            alpha, accepted = 1.0, False
            slope = float(R @ dz)  # directional derivative of the energy (frictionless problems)
            use_energy = self._energy_merit and slope < 0.0
            for _ in range(o.max_backtracks + (8 if use_energy else 0) + 1):
                zt = z + alpha * dz
                try:
                    Rt, Kt, st = self._residual(zt, t)
                    rt = float(np.linalg.norm(Rt))
                except InvertedElementError:
                    rt = np.inf
                if np.isfinite(rt) and rt <= max(atol, o.rtol * st):
                    accepted = True
                    break
                if use_energy:  # Armijo on the potential energy
                    if np.isfinite(rt) and self._energy <= energy + 1e-4 * alpha * slope:
                        accepted = True
                        break
                    alpha *= 0.5
                    continue
                if np.isfinite(rt) and rt <= (1.0 - 1e-4 * alpha) * res:
                    accepted = True
                    break
                # non-monotone: a full step that only changes the contact active set may raise |R| for an
                # iteration (the new points had no stiffness in the tangent); accept a few of them
                if alpha == 1.0 and np.isfinite(rt) and rt <= o.nonmonotone_factor * res and nonmono < o.nonmonotone_steps:
                    nonmono += 1
                    accepted = True
                    break
                alpha *= 0.5
            self.stats["newton_iterations"] += 1
            if o.verbose:
                a = self.rigid_coordinates(alpha * dz) if not self.reduced else alpha * dz[:6]
                print(f"      it {it:2d}  |R| {res:.3e} -> {rt:.3e}  alpha {alpha:.3g}  active {self.contact.last_info['n_active']}"
                      f"  rigid step {np.array2string(a, precision=2)}  |du_def| {np.abs(alpha*dz).max():.2e}")
            if not accepted:
                return z, False, it, res, "line search failed"
            z, R, K, scale, res, energy = zt, Rt, Kt, st, rt, self._energy
        tol = max(atol, o.rtol * scale)
        return z, res <= tol, o.max_iter, res, "" if res <= tol else "no convergence within the iteration limit"

    def _carry(self, z: np.ndarray, d: np.ndarray) -> np.ndarray:
        """``z`` translated rigidly by ``d`` (3,)."""
        z = z.copy()
        if self.reduced:
            z[:3] += d
        else:
            z.reshape(-1, 3)[:] += d
        return z

    def _carry_with_pads(self, z: np.ndarray, t: float) -> np.ndarray:
        """``z`` moved by the rigid motion of the pads from their committed poses to load factor ``t``
        (the object held by stick friction follows it)."""
        k_pads = range(len(self.contact.faces) - 1)
        c_old = np.mean([self.contact.faces[k].center for k in k_pads], axis=0)
        new = [self.contact.pose(k, t) for k in k_pads]
        c_new = np.mean([c for c, _ in new], axis=0)
        R_rel = new[0][1] @ self.contact.faces[0].R.T
        z = z.copy()
        if self.reduced:
            from scipy.spatial.transform import Rotation

            centroid = self.Xc + z[:3]
            z[:3] += c_new + R_rel @ (centroid - c_old) - centroid
            z[3:6] += Rotation.from_matrix(R_rel).as_rotvec()
            return z
        x = self.X + z.reshape(-1, 3)
        return ((x - c_old) @ R_rel.T + c_new - self.X).reshape(-1)

    def _advance(self, *, carry: bool = False, label: str = "step") -> dict:
        """Solve from the committed face poses to the targets (load increment with step cutting)."""
        o = self.options
        atol = self._atol
        t_start = time.perf_counter()
        deadline = t_start + o.time_budget_s
        remaining, h, cuts, its, sub = 1.0, 1.0, 0, 0, 0
        last_msg, last_res = "", np.nan
        while remaining > 1e-12:
            hh = min(h, remaining)
            tl = hh / remaining
            cands = []
            if carry:
                cands.append(self._carry_with_pads(self.z, tl))
            d_sup = self.contact.pose(len(self.contact.faces) - 1, tl)[0] - self.contact.faces[-1].center
            if np.any(d_sup != 0.0) and self._support_loaded:
                # moving, loaded support: the object resting on it moves along. This keeps the contact
                # active set of a flat face; the other predictors lose it and Newton then crawls through it.
                cands = [self._carry(self.z, d_sup)]
            else:
                cands.append(self.z)
                if self.dz_last is not None:
                    cands.append(self.z + self.dz_last[0] * (hh / self.dz_last[1]))
            best = None
            for zc in cands:
                try:
                    Rc = self._residual(zc, tl, tangent=False)
                except InvertedElementError:
                    continue
                r = float(np.linalg.norm(Rc[0]))
                if best is None or r < best[0]:
                    best = (r, zc)
                if r <= max(atol, o.rtol * Rc[2]):  # already in equilibrium (e.g. carried rigidly)
                    break
            if best is None:
                z_new, ok, nit, res, msg = self.z, False, 0, np.inf, "inverted element at every predictor"
            else:
                z_new, ok, nit, res, msg = self._newton(best[1], tl, deadline)
            its += nit
            if ok:
                self._commit_equilibrium(z_new, tl)
                self.dz_last = (z_new - self.z, hh)
                self.z = z_new
                remaining -= hh
                sub += 1
                h = min(remaining, 2.0 * hh) if cuts else remaining
            else:
                cuts += 1
                self.stats["cuts"] += 1
                last_msg, last_res = msg, res
                if time.perf_counter() > deadline:
                    raise PhysicsStepError(f"{label}: time budget of {o.time_budget_s:.0f} s exceeded after {cuts} "
                                           f"load-increment cuts ({msg}, |R| = {res:.2e})")
                if hh <= 2.0 ** -o.max_cuts * (1.0 + 1e-9):  # failed at the smallest increment
                    raise PhysicsStepError(f"{label}: no convergence at the smallest load increment "
                                           f"({hh:.3g} of the step, {cuts} cuts; {msg}, |R| = {res:.2e})")
                h = hh / 2.0
        wall = time.perf_counter() - t_start
        self.stats["wall_s"] += wall
        return {"solved": True, "iterations": its, "cuts": cuts, "substeps": sub, "wall_s": wall,
                "residual": last_res if cuts else np.nan, "last_failure": last_msg}

    def _commit_equilibrium(self, z: np.ndarray, t: float) -> None:
        """Commit an accepted subincrement, while its incoming friction history is available."""
        self.contact.commit(self._local_u(z), t)

    def _settle(self) -> None:
        """Rest state under gravity. Settled on a frictionless support (in-plane friction forces vanish
        at rest by symmetry, and friction against the spreading contact patch only slows Newton down),
        with springs on the in-plane rigid modes (centre node: x, y; a node on the mirror plane: the
        rotation about the vertical), whose reaction is zero by symmetry. The object starts just in
        contact (lowest quadrature point 1e-4 h below the support) and the gravity load is ramped up,
        the increment shrinking on failure. Then friction is switched on with the anchors at the
        settled state (stick, no traction), and the springs are removed."""
        sup = self.contact.faces[-1]
        mu = sup.mu
        self.contact.faces[-1] = sup.moved(sup.center, sup.R)
        self.contact.faces[-1].mu = 0.0
        self.contact.targets = list(self.contact.faces)
        self._set_pins()
        self._energy_merit = True  # frictionless: a potential-energy minimisation
        g_min = float(((self.contact.Xq - sup.center) @ sup.normal).min())
        self.z = self._carry(self.z, -(g_min + 1e-4 * self.h) * sup.normal)
        info = {"solved": True, "iterations": 0, "cuts": 0, "wall_s": 0.0}
        level, dl, fails = 0.0, 1.0, 0
        self._report("settling under gravity", 0.0)
        try:
            while level < 1.0 - 1e-12:
                trial = min(1.0, level + dl)
                self._gfac = trial
                try:
                    r = self._advance(label=f"rest state on the support (gravity × {trial:.3g})")
                except PhysicsStepError:
                    fails += 1
                    if fails > 8:
                        raise
                    dl /= 4.0
                    continue
                level = trial
                self._report("settling under gravity", level)
                for k in ("iterations", "cuts", "wall_s"):
                    info[k] += r[k]
                dl = min(1.0 - level, 2.0 * dl)
        finally:
            self._gfac = 1.0
            self._pins = None
            self._energy_merit = False
        self.contact.commit(self._local_u(self.z), 0.0)  # frictionless: anchors at the settled positions
        f = self.contact.faces[-1].moved(self.contact.faces[-1].center, self.contact.faces[-1].R)
        f.mu = mu
        self.contact.faces[-1] = f
        self.contact.targets = list(self.contact.faces)
        self.dz_last = None
        self._finish_step(info)

    def _set_pins(self) -> None:
        """Springs on three coordinates that fix the in-plane rigid modes (see :meth:`_settle`)."""
        k = self.E * self.h
        if self.reduced:
            self._pins = (np.array([0, 1, 5]), k)
            return
        X = self.X
        d = X - self.Xc
        a = int(np.argmin(np.linalg.norm(d, axis=1)))
        on_plane = np.abs(d[:, 1]) < 1e-9 * self.h + np.abs(d[a, 1])
        b = int(np.flatnonzero(on_plane)[np.argmax(d[on_plane, 0])])
        self._pins = (np.array([3 * a, 3 * a + 1, 3 * b + 1]), k)
        if self.fast is not None:
            self.fast.add_candidates(self._pins[0])

    # ------------------------------------------------------------ step
    def step(self, pads, support=None) -> PhysicsState:
        t0 = time.perf_counter()
        faces = list(pads) + [self.contact.faces[-1] if support is None else support]
        old = self.contact.faces
        self.contact.set_targets(faces)
        self.stats["steps"] += 1
        if not self.contact.moving():
            self.state.info = {"solved": False, "iterations": 0, "cuts": 0, "wall_s": time.perf_counter() - t0}
            return self.state
        # pads alone moving, out of contact before and after: nothing changes in the object
        support_moves = support is not None and (np.abs(support.center - old[-1].center).max() > 0
                                                 or np.abs(support.R - old[-1].R).max() > 0)
        if not support_moves and not self._pads_touch(0.0) and not self._pads_touch(1.0):
            self.contact.commit(self._local_u(self.z), 1.0)
            self.state.info = {"solved": False, "iterations": 0, "cuts": 0, "wall_s": time.perf_counter() - t0}
            return self.state
        # carried by the pads (support unloaded): the rigid motion of the pads is the natural predictor
        held = self.state.forces[self.faces_names[-1]].normal <= 1e-9
        self._support_loaded = not held
        info = self._advance(carry=held)
        self.stats["solved_steps"] += 1
        info["wall_s"] = time.perf_counter() - t0
        return self._finish_step(info)

    def _pads_touch(self, t: float) -> bool:
        self.contact.evaluate_local(self._local_u(self.z), t, tangent=False)
        return any(n > 0 for n in self.contact.last_info["n_active"][:-1])

    def _finish_step(self, info: dict) -> PhysicsState:
        if getattr(self, "light_finish", False) and getattr(self, "state", None) is not None:
            # the caller's choice (the dynamic arm's inner steps, src/grasp/dynamic_grasp.py): the reported contact forces
            # and the largest deformation are kept from the last full finish (they are read once per control step);
            # the centre and rotation are updated
            a = self.rigid_coordinates()
            st = self.state
            self.state = PhysicsState(st.forces, self.Xc + a[:3], _rodrigues(a[3:]), st.deformation_max,
                                      {**info, "max_penetration": st.info.get("max_penetration", 0.0)})
            return self.state
        self.contact.evaluate_local(self._local_u(self.z), 0.0, tangent=False)  # committed = target poses
        forces = {}
        for k, d in enumerate(self.contact.face_forces()):
            forces[d["name"]] = BodyForce(d["name"], d["force"], d["normal"], d["tangential"], d["n_active"], d["n_slip"])
        a = self.rigid_coordinates()
        dmax = float(np.linalg.norm(self.deformation(), axis=1).max())
        self.state = PhysicsState(forces, self.Xc + a[:3], _rodrigues(a[3:]), dmax,
                                  {**info, "max_penetration": max(self.contact.last_info["max_penetration"])})
        return self.state

    def residual_indicator(self) -> float:
        """Relative full-order residual ``|R(u)| / force scale`` of the current state (reduced model:
        the error indicator; full model: the solver tolerance)."""
        u = self.displacement()
        _, fint, _ = self.solid.assemble(u, tangent=False)
        fc, _, _ = self.contact.evaluate(u, 0.0, tangent=False)
        R = fint - fc - self.f_g
        return float(np.linalg.norm(R) / max(np.linalg.norm(fc), np.linalg.norm(self.f_g), 1e-300))


def _mesh_volume(nodes: np.ndarray, tets: np.ndarray) -> float:
    x = nodes[tets[:, :4]]
    return float(np.abs(np.einsum("mi,mi->m", x[:, 1] - x[:, 0], np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]))).sum() / 6.0)


# ------------------------------------------------------------------ offline products
def save_rom(model: str, shape: str, material: str, Phi_mesh: np.ndarray, singular_values: np.ndarray,
             meta: dict, elements=None, weights=None) -> tuple[Path, Path]:
    """Store a reduced model: the basis (mesh frame, float32) under ``results/rom/`` and the
    small JSON (mesh, material, r, ECSW elements and weights, training data) under ``data/examples/``."""
    pb, pj = rom_paths(model, shape, material)
    pb.parent.mkdir(parents=True, exist_ok=True)
    pj.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pb, Phi=Phi_mesh.astype(np.float32), singular_values=np.asarray(singular_values))
    d = dict(meta)
    d["r"] = int(Phi_mesh.shape[1])
    d["singular_values"] = [float(s) for s in np.asarray(singular_values)[: 2 * Phi_mesh.shape[1]]]
    if elements is not None:
        d["ecsw_elements"] = np.asarray(elements).astype(int).tolist()
        d["ecsw_weights"] = np.asarray(weights, float).tolist()
    pj.write_text(json.dumps(d, indent=1))
    return pb, pj


def load_rom(model: str, shape: str, material: str) -> dict:
    pb, pj = rom_paths(model, shape, material)
    return load_rom_file(pb, pj)


def load_rom_file(path_basis, path_json=None) -> dict:
    path_basis = Path(path_basis)
    if path_json is None:
        path_json = ROM_DATA_DIR / path_basis.name.replace("_basis.npz", "_rom.json")
    if not path_basis.exists() or not Path(path_json).exists():
        raise FileNotFoundError(f"reduced model not found ({path_basis}, {path_json}); build it with "
                                "python scripts/build/build_example_rom.py")
    with np.load(path_basis) as z:
        Phi = z["Phi"].astype(float)
    d = json.loads(Path(path_json).read_text())
    return {"Phi": Phi, "elements": d.get("ecsw_elements"), "weights": d.get("ecsw_weights"), "meta": d}
