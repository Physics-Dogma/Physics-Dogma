"""The cloth as a MuJoCo 2D flex: membrane and bending in MuJoCo's form, built from our mesh and the measured parameters.

MuJoCo (3.16, ``flexcomp dim="2"`` with ``<elasticity elastic2d="both">``) models a cloth as

* **membrane**: Saint Venant-Kirchhoff on constant-strain triangles, written per triangle as a quadratic form in the
  squared-edge-length differences ``s_e = l_e^2 - L_e^2`` of its three edges, ``W = 1/4 s^T K s`` (``mj_stretchElasticity``,
  engine_core_util.h; the metric ``K`` is compiled by ``ComputeStiffness`` / ``MetricTensor`` in user_flexcomp.cc). The
  Green strain of a constant-strain triangle is a linear function of the three ``s_e``, so every StVK law (isotropic or
  not) has exactly this form. MuJoCo builds ``K`` from an isotropic law (``young``, ``poisson``, ``thickness``); the measured
  cotton poplin is orthotropic (warp 6.3e3 N/m, weft 8.3e3 N/m, in-plane shear 51 N/m, 1/120 of the tensile stiffness),
  which no isotropic law can represent. :func:`membrane_metric` therefore builds ``K`` from the orthotropic plane-stress
  stiffness of :mod:`src.cloth.params` (the same energy as :mod:`src.cloth.reference`), and :func:`mujoco_isotropic_metric`
  is the exact port of MuJoCo's isotropic compile (used to check the form against MuJoCo, tests/test_cloth_mj_vs_mujoco.py).
  Note: MuJoCo's compile uses the 3D Lame parameter ``E nu / ((1 + nu)(1 - 2 nu))`` (its docs state the plane-stress
  ``E nu / (1 - nu^2)``); identical for the cloth's ``nu = 0``.
* **bending**: a constant 4 x 4 stencil per interior edge (the cotangent operator of Wardetzky et al. 2007, "Discrete
  quadratic curvature energies", plus the curved-reference term of Garg et al. 2007, "Cubic shells", zero for a flat rest
  state), ``ComputeBending`` in user_flexcomp.cc, force ``-b x`` (``mj_flexPassiveBend``). MuJoCo derives the rigidity from
  the plate formula ``D = E t^3 / (12 (1 - nu^2))``; a woven fabric is far softer in bending than a solid plate of its
  thickness and tensile stiffness (with the poplin's 7.3e3 N/m and 0.18 mm the plate formula gives 2e-5 N m, 26 times the
  measured 7.55e-7 N m), so :func:`mujoco_bending` takes the measured rigidity ``B`` directly with MuJoCo 4.0's per-edge
  factor ``rigidity / (A0 + A1)``.
  MuJoCo versions: in 3.16 (installed here) the 2D membrane used a quarter of the shear modulus (the energy is 1/4 of the
  StVK energy of ``young * thickness``; a uniaxial sheet stretches 3.98 times the textbook elongation, measured with
  MuJoCo 3.16 itself) and the bending ``3/4 (1 - nu) D``; MuJoCo 4.0.0 fixed both (changelog 4.0.0, item 11: "Fixed the
  elastic constants of non-interpolated flexes ... now match young, poisson and thickness as documented"). Our membrane
  (:func:`membrane_metric`, the textbook StVK energy) and bending factor follow the corrected form; the exact 3.16 ports
  (:func:`mujoco_isotropic_metric`, :func:`mujoco_bending` with ``B=None``) reproduce the installed MuJoCo's compiled
  arrays to round-off and are used when our engine is compared with MuJoCo 3.16.
  On our mesh (alternating diagonals) this edge-based stencil is anisotropic and too stiff (research.md section 3, and
  MuJoCo's own benchmark: plate sag 42 to 44 % too small on grid meshes), so the cloth uses by default the vertex-based
  form of the same cotangent operator with the mixed Voronoi areas of Meyer et al. 2003 (:meth:`ClothMesh.bending_matrix`,
  validated against the elastica); both are constant quadratic energies ``1/2 x^T Q x`` and enter MuJoCo's algorithm in
  the same way (force ``-Q x``, Hessian ``Q`` in the discrete integrator's metric). ``bending="mujoco"`` selects MuJoCo's
  stencil (the comparisons with MuJoCo use it).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

MJ_EDGES = ((1, 2), (2, 0), (0, 1))     # mj_stretchEdges[0]: local edge e of a triangle joins vertices MJ_EDGES[e]


# ------------------------------------------------------------------------------------------------ membrane
def membrane_metric(uv: np.ndarray, tris: np.ndarray, C) -> np.ndarray:
    """(T, 3, 3) metric ``K`` of each triangle, ``W = 1/4 s^T K s``, ``s`` in MuJoCo's local edge order, for the plane-stress
    orthotropic StVK energy ``W = A0 (1/2 C11 E11^2 + 1/2 C22 E22^2 + C12 E11 E22 + 1/2 C33 (2 E12)^2)`` in the material axes
    (``uv``: material coordinates of the flat rest state; ``C = (C11, C22, C12, C33)`` stiffness per unit width, N/m)."""
    C11, C22, C12, C33 = C
    a, b, c = (uv[tris[:, k]] for k in range(3))
    Dm = np.stack([b - a, c - a], axis=2)                         # (T, 2, 2), columns = edges 01, 02
    Dinv = np.linalg.inv(Dm)
    A0 = 0.5 * np.abs(np.linalg.det(Dm))
    # Ds^T Ds - Dm^T Dm = [[s01, (s01 + s02 - s12)/2], [., s02]];  E = 1/2 Dm^-T (.) Dm^-1 = sum_e s_e B_e
    G = {(1, 2): np.array([[0.0, -0.5], [-0.5, 0.0]]),            # s12
         (2, 0): np.array([[0.0, 0.5], [0.5, 1.0]]),              # s02
         (0, 1): np.array([[1.0, 0.5], [0.5, 0.0]])}              # s01
    V = np.zeros((len(tris), 3, 3))                               # Voigt (E11, E22, 2 E12) of each edge's B_e
    for e, ed in enumerate(MJ_EDGES):
        Be = 0.5 * np.einsum("tji,jk,tkl->til", Dinv, G[ed], Dinv)
        V[:, 0, e], V[:, 1, e], V[:, 2, e] = Be[:, 0, 0], Be[:, 1, 1], 2.0 * Be[:, 0, 1]
    Cv = np.array([[C11, C12, 0.0], [C12, C22, 0.0], [0.0, 0.0, C33]])
    return 2.0 * A0[:, None, None] * np.einsum("tve,vw,twf->tef", V, Cv, V)


def mujoco_isotropic_metric(X: np.ndarray, tris: np.ndarray, young: float, poisson: float, thickness: float) -> np.ndarray:
    """Exact port of MuJoCo's ``ComputeStiffness<Stencil2D>`` / ``MetricTensor`` (user_flexcomp.cc, 3.16): (T, 3, 3) metric of
    the isotropic StVK membrane from ``young``, ``poisson``, ``thickness`` (rest positions ``X`` in 3D)."""
    out = np.zeros((len(tris), 3, 3))
    face = ((1, 2), (2, 0), (0, 1))
    edge2face = ((1, 2), (2, 0), (0, 1))
    for t, v in enumerate(tris):
        x = X[v]
        vol = 0.5 * np.linalg.norm(np.cross(x[1] - x[0], x[2] - x[0]))
        mu = young / (2 * (1 + poisson)) * abs(vol) / 4 * thickness
        la = young * poisson / ((1 + poisson) * (1 - 2 * poisson)) * abs(vol) / 4 * thickness
        basis = []
        for e in range(3):
            fL, fR = face[edge2face[e][0]], face[edge2face[e][1]]
            eL = x[fL[0]] - x[fL[1]]
            eR = x[fR[1]] - x[fR[0]]
            nrm = np.cross(eR, eL)
            nrm /= np.linalg.norm(nrm)
            bL, bR = np.cross(nrm, eL), np.cross(eR, nrm)
            basis.append((np.outer(bL, bR) + np.outer(bR, bL)) / (8 * vol * vol))
        trE = [np.trace(B) for B in basis]
        for e1 in range(3):
            for e2 in range(3):
                out[t, e1, e2] = mu * np.trace(basis[e1] @ basis[e2]) + la * trE[e1] * trE[e2]
    return out


def pack_metric(K: np.ndarray) -> np.ndarray:
    """(T, 6) upper triangle (row-major) as in ``flex_stiffness`` (the first 6 of MuJoCo's 21 numbers per triangle)."""
    iu = np.triu_indices(3)
    return K[:, iu[0], iu[1]]


# ------------------------------------------------------------------------------------------------ bending
def flap_stencils(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """MuJoCo's ``CreateFlapStencil``: edges in order of first appearance (triangles in order, local edges (1,2), (2,0), (0,1)),
    each as (min vertex, max vertex, opposite vertex of the first triangle, of the second or -1). Returns (edges (E, 2),
    flaps (E, 4))."""
    index = {}
    flaps = []
    for v in tris:
        for e0, e1 in MJ_EDGES:
            key = (min(v[e0], v[e1]), max(v[e0], v[e1]))
            opp = v[(e1 + 1) % 3]
            if key not in index:
                index[key] = len(flaps)
                flaps.append([key[0], key[1], opp, -1])
            else:
                flaps[index[key]][3] = opp
    F = np.array(flaps, dtype=np.int64)
    return F[:, :2].copy(), F


def _cot(x, v0, v1, v2):
    e1, e2 = x[v1] - x[v0], x[v2] - x[v0]
    return float(e1 @ e2 / np.linalg.norm(np.cross(e1, e2)))


def _area(x, v0, v1, v2):
    return 0.5 * float(np.linalg.norm(np.cross(x[v1] - x[v0], x[v2] - x[v0])))


def mujoco_bending(X: np.ndarray, flaps: np.ndarray, B: float | None = None, young: float = 0.0, poisson: float = 0.0,
                   thickness: float = 0.0) -> np.ndarray:
    """Port of MuJoCo's ``ComputeBending`` (user_flexcomp.cc, 3.16): (E, 17) per edge (4 x 4 stencil row-major and the
    curved-reference coefficient), zero for boundary edges. The rigidity is the measured ``B`` (MuJoCo 4.0's factor
    ``B / (A0 + A1)``, module docstring) or, with ``B=None``, MuJoCo 3.16's ``3 mu t^3 / 24`` from ``young``, ``poisson``,
    ``thickness``."""
    out = np.zeros((len(flaps), 17))
    for e, v in enumerate(flaps):
        if v[3] < 0:
            continue
        a01 = _cot(X, v[0], v[1], v[2])
        a02 = _cot(X, v[0], v[3], v[1])
        a03 = _cot(X, v[1], v[2], v[0])
        a04 = _cot(X, v[1], v[0], v[3])
        c = np.array([a03 + a04, a01 + a02, -(a01 + a03), -(a02 + a04)])
        vol = _area(X, v[0], v[1], v[2]) + _area(X, v[1], v[0], v[3])
        if B is None:
            mu = young / (2 * (1 + poisson))
            stiff = 3 * mu * thickness ** 3 / (24 * vol)
        else:
            stiff = B / vol
        x0, x1, x2, x3 = X[v[0]], X[v[1]], X[v[2]], X[v[3]]
        e0, e1, e2, e3, e4 = x1 - x0, x2 - x0, x3 - x0, x2 - x1, x3 - x1
        t0 = -(a03 * e1 + a01 * e3)
        t1 = -(a04 * e2 + a02 * e4)
        sqr = float(e0 @ e0)
        cos_theta = -float(t0 @ t1) / sqr
        out[e, :16] = (np.outer(c, c) * cos_theta * stiff).ravel()
        nn = np.cross(e0, e1)
        out[e, 16] = float(nn @ e2) * (a01 - a03) * (a04 - a02) * stiff / (sqr * np.sqrt(sqr))
    return out


def stencil_matrix(n: int, flaps: np.ndarray, b: np.ndarray) -> sp.csr_matrix:
    """Scalar (n x n) matrix of the bending stencils (convex stencils only, as ``flexBendConvex`` keeps in the metric; all
    stencils of a flat rest state are convex): energy ``1/2 sum_d x_d^T Q x_d``."""
    rows, cols, vals = [], [], []
    for e, v in enumerate(flaps):
        if v[3] < 0:
            continue
        s = b[e, :16].reshape(4, 4)
        if np.trace(s) < 0:
            continue
        for i in range(4):
            for j in range(4):
                rows.append(v[i])
                cols.append(v[j])
                vals.append(s[i, j])
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, n))


# ------------------------------------------------------------------------------------------------ model
class MJClothModel:
    """Everything constant of the flex: masses, triangles, packed membrane metric, bending matrix, rest edge lengths."""

    def __init__(self, X: np.ndarray, uv: np.ndarray, tris: np.ndarray, masses: np.ndarray, *, C=None, iso=None,
                 B: float | None = None, bending: str = "voronoi", mesh=None, radius: float = 0.09e-3) -> None:
        """``C``: orthotropic stiffness (C11, C22, C12, C33) [N/m] (MuJoCo-form metric of the measured law), or ``iso``:
        (young, poisson, thickness) for MuJoCo's own isotropic compile. ``B``: bending rigidity [N m] (None with ``iso``: MuJoCo's
        plate formula). ``bending``: "voronoi" (vertex form, :meth:`ClothMesh.bending_matrix`, needs ``mesh``) or "mujoco"
        (MuJoCo's edge stencil). ``radius``: the flex radius (collision half thickness) [m]."""
        self.X = np.asarray(X, float)
        self.uv = np.asarray(uv, float)
        self.tris = np.asarray(tris, np.int64)
        self.m = np.asarray(masses, float)
        self.n = len(self.X)
        self.radius = float(radius)
        if C is not None:
            self.K = membrane_metric(self.uv, self.tris, C)
        elif iso is not None:
            self.K = mujoco_isotropic_metric(self.X, self.tris, *iso)
        else:
            self.K = np.zeros((len(self.tris), 3, 3))
        # rest squared lengths of each triangle's local edges (MuJoCo order)
        self.L2 = np.stack([np.sum((self.X[self.tris[:, i]] - self.X[self.tris[:, j]]) ** 2, axis=1) for i, j in MJ_EDGES], axis=1)
        self.edges, self.flaps = flap_stencils(self.tris)
        self.bending = bending
        if bending == "mujoco":
            if B is None and iso is not None:
                self.bend = mujoco_bending(self.X, self.flaps, None, *iso)
            else:
                self.bend = mujoco_bending(self.X, self.flaps, B, poisson=0.0 if iso is None else iso[1])
            self.Q = stencil_matrix(self.n, self.flaps, self.bend)
        elif bending == "voronoi":
            if mesh is None:
                raise ValueError("bending='voronoi' needs the ClothMesh")
            self.Q = mesh.bending_matrix(B).tocsr()
            self.bend = None
        elif bending == "none":
            self.Q = sp.csr_matrix((self.n, self.n))
            self.bend = None
        else:
            raise ValueError(f"unknown bending {bending!r}")
        self.Q.sort_indices()

    # -------------------------------------------------------------- membrane
    def membrane(self, x: np.ndarray):
        """Membrane energy, forces (n, 3) and per-triangle data for the metric: edge vectors (T, 3, 3), tensions (T, 3)."""
        tris = self.tris
        ev = np.stack([x[tris[:, i]] - x[tris[:, j]] for i, j in MJ_EDGES], axis=1)     # (T, 3 edges, 3)
        s = np.einsum("tek,tek->te", ev, ev) - self.L2
        ten = np.einsum("tef,tf->te", self.K, s)
        W = 0.25 * np.einsum("te,te->", s, ten)
        f = np.zeros_like(x)
        for e, (i, j) in enumerate(MJ_EDGES):
            np.add.at(f, tris[:, i], -ten[:, e, None] * ev[:, e])
            np.add.at(f, tris[:, j], ten[:, e, None] * ev[:, e])
        return W, f, ev, ten

    def membrane_hessian_blocks(self, ev: np.ndarray, ten: np.ndarray) -> np.ndarray:
        """(T, 3, 3, 3, 3) Hessian blocks [t, a, b] (vertex a, vertex b, 3 x 3) of MuJoCo's solver metric: the material term and
        the tensile geometric term (``mj_stretchStiffnessBlock`` with the tension clamped to its positive part)."""
        T = len(self.tris)
        tp = np.maximum(ten, 0.0)
        H = np.zeros((T, 3, 3, 3, 3))
        sgn = np.zeros((3, 3))                     # sgn[a, e]: +1 if vertex a is edge e's first endpoint, -1 if its second
        for e, (i, j) in enumerate(MJ_EDGES):
            sgn[i, e], sgn[j, e] = 1.0, -1.0
        # material: sum_ab 2 K_ef sa sb e_e e_f^T ; geometric: sum_e ten_e sa_e sb_e I
        W = 2.0 * self.K                                                            # (T, e, f)
        for a in range(3):
            for b in range(3):
                w = W * sgn[a][None, :, None] * sgn[b][None, None, :]
                H[:, a, b] = np.einsum("tef,tei,tfj->tij", w, ev, ev)
                g = np.einsum("te,e,e->t", tp, sgn[a], sgn[b])
                H[:, a, b] += g[:, None, None] * np.eye(3)
        return H


def model_from_mesh(mesh, params, bending: str = "voronoi", radius: float = 0.09e-3) -> MJClothModel:
    """The flex of our cloth mesh with the measured parameters (:mod:`src.cloth.params`): area-lumped masses, orthotropic
    membrane in MuJoCo's form, bending rigidity B."""
    f = params.fabric
    return MJClothModel(mesh.X, mesh.uv, mesh.tris, mesh.masses(f.rho_A), C=f.C(), B=f.B, bending=bending, mesh=mesh,
                        radius=radius)
