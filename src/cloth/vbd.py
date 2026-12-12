"""Vertex Block Descent (VBD) cloth step: the Python reference of the GPU solver :mod:`src.cloth.vbd_warp`.

Method: Chen, Liu, Yang, Yuksel 2024, "Vertex Block Descent", ACM TOG 43(4) 116, as implemented in NVIDIA Newton's
``SolverVBD`` (newton/_src/solvers/vbd, read at commit f39d8199, 2026-11-21; see examples/m_cloth/survey.md), with the contact
truncation of Chen, Hsu, Ayman, Macklin 2026, "Divide and Truncate" (DAT, SIGGRAPH 2026), also as in Newton. The solver
minimises the same implicit Euler incremental potential as the converged reference :class:`src.cloth.reference.ClothReference`
(``integrator="euler"``):

    E(x) = 1/(2 h^2) |x - y|_M^2 + Psi(x) + h D((x - x_n)/h) + barrier(x) + friction(x),   y = x_n + h v_n + h^2 g,

with the energies of :mod:`src.cloth.reference` unchanged (orthotropic StVK membrane with the measured fabric parameters,
quadratic isometric bending, lagged quadratic air drag, IPC log barrier with the edge-edge mollifier, lagged smoothed Coulomb
friction; parameters in :mod:`src.cloth.params`). Only the way the minimum is sought differs:

* Block coordinate descent over the vertices (VBD): in each iteration every free vertex takes one Newton step of its own 3 x 3
  block, ``dx_i = -H_ii^-1 g_i``, with the other vertices frozen at their current values. ``H_ii`` is the diagonal block of
  the reference's Newton matrix (inertia, membrane with the positive part of the stress in the geometric term, bending,
  drag, Gauss-Newton barrier, friction in the tangent plane): positive definite.
* Vertices are coloured so that no two vertices of one colour share an energy element (a triangle or a bending stencil; the
  bending energy of an interior node couples its closed one-ring, so the colouring is a distance-2 colouring of the mesh):
  Gauss-Seidel across colours, Jacobi inside a colour (contact pairs are not part of the colouring; two vertices of one colour
  in contact see each other's value from the start of the iteration, as in Newton).
* A fixed number of iterations per step (Newton default 10), no convergence test (as in Newton); what the last iteration leaves
  becomes the velocity ``v = (x - x_n) / h``. Unlike Newton, vertices with contact pairs take a backtracking (Armijo) line
  search on their local incremental potential (without it a vertex at a finger edge oscillated across the 1 um stick zone of
  the lagged friction indefinitely; research.md 14.3).
* Optional rigid finger blocks (``set_pads``, ``step(..., pad_Ginv=...)``): the two fingers of the gripper as translational
  blocks with the arm's one-step inertia ``1/2 d^T G^-1 d``, solved first in every iteration (as Newton's rigid blocks), with
  the point-against-finger pairs condensed into their Newton matrix (two-way coupling, src/cloth/scene.py ``_try_vbd``).
* Start: the inertial prediction ``y`` (Newton ``forward_step``), truncated.
* Contact detection (pairs within the query distance ``r_q`` of their offset surfaces: cloth point-triangle and edge-edge,
  cloth points against the convex obstacles and the capsule axes, cloth edges against obstacle edges, obstacle corners
  against cloth triangles: the pair set of the reference) at the start of the step and after the initialisation (Newton's
  default schedule: before and after the forward step), and once more each time the moving obstacles could not reach their
  targets. Friction is lagged at the start of the step (normal force, tangent basis, closest-point weights), as in the
  reference.
* DAT truncation, as in Newton: for every detected pair a separating plane is placed between its two primitives at the
  detection-time positions (normal from the closest points), splitting the gap in proportion to how far each side wants to move
  towards the other, each side keeping at least 5 % (``place_dat_division_plane``); every vertex's displacement since the
  detection is scaled by the largest factor ``t <= 1`` that keeps it within ``relax`` times its share (``planar_truncation_t``,
  ``dat_conservative_bound_relaxation`` 0.85), then its length is capped at ``0.5 relax (r_q - dhat)`` (radius truncation; the
  ``- dhat`` makes sure that a pair outside the query distance at detection cannot come within the barrier's reach before the
  next detection, so every active barrier pair is always in the list and the energy is the reference's). Moving rigid obstacles
  (the fingers) move towards their prescribed end-of-step pose by the largest fraction their planes allow. No pair can reach its
  offset surface (no penetration by construction).

Not copied from Newton (non-physical stabilisation, examples/m_cloth/survey.md): the contact damping ``soft_contact_kd``, the
membrane / bending damping ``tri_kd`` / ``edge_kd``; Newton's membrane (isotropic stable Neo-Hookean) and dihedral-angle bending
are replaced by the measured orthotropic StVK membrane and the reference's bending (the measured shear stiffness is 1/120 of the
tensile one, which an isotropic law cannot represent), and its quadratic-penalty contact law by the reference's barrier, so that
the solver can be validated against the converged reference. Friction smoothing: 1 cm/s on the fingers (Newton's default), the
reference's 1 mm/s on table, rail and cloth.

Status (research.md 14.5): with the measured cotton on meshes that resolve the bending length this solver is far from converged
at Newton's 10 iterations (and at 100 to 300); see examples/m_cloth/README.md, "Fast solver".
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .mesh import ClothMesh
from .params import ClothParams, force_tolerance
from .reference import (PAD, SELF, TABLE, Obstacle, StepInfo, barrier, ee_closest, ee_mollifier, pair_weights,  # noqa: F401
                        pt_closest)

# pair kinds (members are indices into the combined vertex array: cloth 0..n-1, obstacle vertices n + global index)
PT, EE, PS, PO = 0, 1, 2, 3      # point-triangle, edge-edge, point-segment (capsule axis), point vs convex obstacle (as a whole)


# ------------------------------------------------------------------------------------------------ topology
@dataclass
class Topology:
    colors: list                 # list of index arrays (vertices of each colour)
    color_of: np.ndarray         # (n,) colour of each vertex
    vt_off: np.ndarray           # CSR vertex -> incident triangles
    vt_tri: np.ndarray
    vt_loc: np.ndarray           # local index (0, 1, 2) of the vertex in that triangle
    q_off: np.ndarray            # CSR rows of the scalar bending matrix Qs
    q_col: np.ndarray
    q_val: np.ndarray
    q_diag: np.ndarray


def build_topology(mesh: ClothMesh, Qs) -> Topology:
    """Vertex-triangle incidence, the bending matrix rows and a greedy colouring of the graph of shared energy elements
    (triangles and bending stencils: ``Qs_ij != 0`` or i, j in one triangle). Deterministic."""
    n = mesh.n
    Qs = Qs.tocsr()
    Qs.sort_indices()
    T = mesh.tris
    inc = [[] for _ in range(n)]
    for t, tri in enumerate(T):
        for k in range(3):
            inc[int(tri[k])].append((t, k))
    vt_off = np.zeros(n + 1, np.int64)
    vt_off[1:] = np.cumsum([len(a) for a in inc])
    vt_tri = np.array([t for a in inc for t, _ in a], np.int64)
    vt_loc = np.array([k for a in inc for _, k in a], np.int64)
    nb = [set() for _ in range(n)]
    for tri in T:
        for a in tri:
            for b in tri:
                if a != b:
                    nb[int(a)].add(int(b))
    for i in range(n):
        for j in Qs.indices[Qs.indptr[i]:Qs.indptr[i + 1]]:
            if j != i:
                nb[i].add(int(j))
                nb[int(j)].add(i)
    order = sorted(range(n), key=lambda i: (-len(nb[i]), i))
    col = -np.ones(n, np.int64)
    for i in order:
        used = {col[j] for j in nb[i] if col[j] >= 0}
        c = 0
        while c in used:
            c += 1
        col[i] = c
    colors = [np.nonzero(col == c)[0] for c in range(int(col.max()) + 1)]
    return Topology(colors, col, vt_off, vt_tri, vt_loc, Qs.indptr.astype(np.int64), Qs.indices.astype(np.int64),
                    Qs.data.astype(float), Qs.diagonal().astype(float))


# ------------------------------------------------------------------------------------------------ geometry helpers
def seg_closest_t(p, a, b):
    e = b - a
    return min(max(float((p - a) @ e / (e @ e)), 0.0), 1.0)


def tangent_basis(nrm):
    a = np.array([1.0, 0.0, 0.0]) if abs(nrm[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    t1 = np.cross(nrm, a)
    t1 /= np.linalg.norm(t1)
    return np.stack([t1, np.cross(nrm, t1)], axis=1)


def friction_f(y, eps):
    """f0, f1(y)/y, f1'(y) of the smoothed Coulomb potential of Li et al. 2020 (reference.py)."""
    if y < eps:
        return -y ** 3 / (3 * eps ** 2) + y ** 2 / eps + eps / 3.0, 2.0 / eps - y / eps ** 2, 2.0 / eps - 2.0 * y / eps ** 2
    return y, 1.0 / y, 0.0


@dataclass
class Pair:
    kind: int
    idx: np.ndarray        # (4,) member indices into the combined vertex array (PO: [i, i, i, i])
    typ: int               # SELF / TABLE / PAD
    ob: int                # obstacle id (-1: self-contact)
    xi: float
    kap: float
    eps_x: float = 0.0     # edge-edge mollifier threshold
    n: np.ndarray | None = None     # DAT plane normal (from side B to side A)
    cA: float = 0.0        # allowed approach of side A (members with positive weight) and of side B
    cB: float = 0.0


@dataclass
class VBDSettings:
    """Solver settings: Newton SolverVBD defaults where Newton has the parameter (iterations 10, DAT relaxation 0.85, 5 %
    minimum share of the gap); the query distance is ours (numerical: large enough for the cloth's speeds, see vbd.py)."""
    iterations: int = 10           # Newton SolverVBD default
    relax: float = 0.85            # dat_conservative_bound_relaxation (Newton default)
    min_share: float = 0.05        # each side keeps at least 5 % of the gap (Newton place_dat_division_plane)
    r_query: float = 2.0e-3        # [m] detection distance beyond the offset surfaces (numerical)
    friction_epsilon: float = 1.0e-3   # [m/s] friction smoothing velocity, self-contact, table, rail (the reference's eps_v)
    friction_epsilon_pad: float = 1.0e-2   # [m/s] on the finger pads: Newton SolverVBD's default friction_epsilon (see vbd.py)
    max_cycles: int = 4            # detection cycles per step while moving obstacles have not arrived
    min_cycles: int = 1            # detection cycles per step at least (each followed by ``iterations`` iterations)
    cap_per_vertex: int = 512      # pair list capacity per vertex (GPU)


# ------------------------------------------------------------------------------------------------ the solver
class ClothVBDPython:
    """VBD cloth step (Python reference of the GPU solver; slow, for tests on small meshes). Same interface as
    :class:`src.cloth.reference.ClothReference` (``x``, ``v``, ``t``, ``obstacles``, ``step``, ``condensed_tangent``)."""

    def __init__(self, mesh: ClothMesh, params: ClothParams | None = None, obstacles: list | None = None,
                 self_contact: bool = True, settings: VBDSettings | None = None) -> None:
        self.mesh = mesh
        self.p = params or ClothParams()
        self.vs = settings or VBDSettings()
        f = self.p.fabric
        self.n = mesh.n
        self.m = mesh.masses(f.rho_A)
        self.Dm_inv = mesh.Dm_inv()
        self.A0 = mesh.tri_areas()
        self.C = f.C()
        self.Qs = mesh.bending_matrix(f.B).tocsr()
        self.topo = build_topology(mesh, self.Qs)
        self.x = mesh.X.astype(float).copy()
        self.v = np.zeros_like(self.x)
        self.obstacles = list(obstacles or [])
        self.self_contact = self_contact
        self.g = np.asarray(self.p.solver.gravity, float)
        self.t = 0.0
        self.fixed = np.zeros(self.n, bool)
        self.last = StepInfo()
        self.hist = None                       # implicit Euler: no history (kept for the scene's state save / restore)
        self.tol_f = force_tolerance(self.p, mesh)
        self.rest_len2 = np.sum((mesh.X[mesh.edges[:, 0]] - mesh.X[mesh.edges[:, 1]]) ** 2, axis=1)
        self._edge_id = {(int(a), int(b)): k for k, (a, b) in enumerate(mesh.edges)}
        self._pairs: list[Pair] = []
        self._fric: list = []
        self._vpairs: list = [[] for _ in range(self.n)]
        self._vfric: list = [[] for _ in range(self.n)]
        self.pad_of = {}                       # obstacle id -> finger 0 / 1 (set_pads)

    def set_pads(self, obstacles, fingers) -> None:
        """The obstacles ``obstacles`` are parts of the fingers ``fingers`` (0 / 1): see :meth:`step` (``pad_Ginv``)."""
        self.pad_of = {int(o): int(a) for o, a in zip(obstacles, fingers)}

    def set_fixed(self, idx) -> None:
        self.fixed = np.zeros(self.n, bool)
        self.fixed[np.atleast_1d(idx).astype(int)] = True

    # -------------------------------------------------------------- layout
    def _offs(self):
        offs, k = [], self.n
        for o in self.obstacles:
            offs.append(k)
            k += len(o.V)
        return offs

    def _cparams(self, typ, ob):
        c = self.p.contact
        if typ == SELF:
            return c.xi_self, c.kappa_self, c.mu_self
        r = self.obstacles[ob].radius
        if typ == TABLE:
            return c.xi_obst + r, c.kappa_table, c.mu_table
        return c.xi_obst + r, c.kappa_pad, c.mu_pad

    # -------------------------------------------------------------- pair geometry
    def _po_resolve(self, i, ob, Xall):
        """Point i against convex obstacle ob as a whole: the point-triangle pair of its nearest triangle (first minimum)."""
        off = self._offs()[ob]
        best = None
        for t in self.obstacles[ob].tris:
            ii = np.array([i, t[0] + off, t[1] + off, t[2] + off])
            w = pair_weights(0, Xall[ii])
            d = float(np.linalg.norm(w @ Xall[ii]))
            if best is None or d < best[2]:
                best = (ii, w, d)
        return best

    def _geom(self, pr: Pair, Xall):
        """(members (4,), weights (4,), r, d) of a pair at Xall."""
        if pr.kind == PO:
            ii, w, d = self._po_resolve(int(pr.idx[0]), pr.ob, Xall)
            return ii, w, w @ Xall[ii], d
        kind = PS if pr.kind == PS else pr.kind
        w = pair_weights(kind, Xall[pr.idx])
        r = w @ Xall[pr.idx]
        return pr.idx, w, r, float(np.linalg.norm(r))

    def _side_members(self, pr: Pair):
        """(side A members, side B members) for the DAT planes: the primitives' vertices (a convex obstacle as a whole: all its
        vertices)."""
        if pr.kind == PO:
            off = self._offs()[pr.ob]
            return [int(pr.idx[0])], list(range(off, off + len(self.obstacles[pr.ob].V)))
        if pr.kind == PT:
            return [int(pr.idx[0])], [int(k) for k in pr.idx[1:]]
        if pr.kind == EE:
            return [int(k) for k in pr.idx[:2]], [int(k) for k in pr.idx[2:]]
        return [int(pr.idx[0])], [int(pr.idx[1]), int(pr.idx[2])]       # PS

    # -------------------------------------------------------------- detection
    def _detect(self, Xall):
        """All pairs whose gap (distance minus offset) is below the query distance, in a deterministic order."""
        n, rq = self.n, self.vs.r_query
        mesh = self.mesh
        offs = self._offs()
        out = []
        c = self.p.contact
        if self.self_contact:
            for i in range(n):                                           # cloth points against cloth triangles
                for tri in mesh.tris:
                    if i in tri:
                        continue
                    ii = np.array([i, *tri])
                    d = float(np.linalg.norm(pair_weights(0, Xall[ii]) @ Xall[ii]))
                    if d - c.xi_self < rq:
                        out.append(Pair(PT, ii, SELF, -1, c.xi_self, c.kappa_self))
            E = mesh.edges
            for a in range(len(E)):                                      # cloth edge pairs (a < b)
                for b in range(a + 1, len(E)):
                    ea, eb = E[a], E[b]
                    if ea[0] in eb or ea[1] in eb:
                        continue
                    ii = np.array([*ea, *eb])
                    d = float(np.linalg.norm(pair_weights(1, Xall[ii]) @ Xall[ii]))
                    if d - c.xi_self < rq:
                        out.append(Pair(EE, ii, SELF, -1, c.xi_self, c.kappa_self,
                                        eps_x=1e-3 * self.rest_len2[a] * self.rest_len2[b]))
        for ob, (o, off) in enumerate(zip(self.obstacles, offs)):
            xi, kap, _ = self._cparams(o.kind, ob)
            for i in range(n):                                           # cloth points against the obstacle
                if len(o.tris):
                    d = self._po_resolve(i, ob, Xall)[2]
                    if d - xi < rq:
                        out.append(Pair(PO, np.array([i, i, i, i]), o.kind, ob, xi, kap))
                else:
                    for e in o.edges:
                        ii = np.array([i, e[0] + off, e[1] + off, e[1] + off])
                        d = float(np.linalg.norm(pair_weights(2, Xall[ii]) @ Xall[ii]))
                        if d - xi < rq:
                            out.append(Pair(PS, ii, o.kind, ob, xi, kap))
            for ka, ea in enumerate(mesh.edges):                         # cloth edges against obstacle edges
                for e in o.edges:
                    ii = np.array([ea[0], ea[1], e[0] + off, e[1] + off])
                    d = float(np.linalg.norm(pair_weights(1, Xall[ii]) @ Xall[ii]))
                    if d - xi < rq:
                        lo = float(np.sum((Xall[ii[2]] - Xall[ii[3]]) ** 2))
                        out.append(Pair(EE, ii, o.kind, ob, xi, kap, eps_x=1e-3 * self.rest_len2[ka] * lo))
            if len(o.tris):                                              # obstacle corners against cloth triangles
                for kv in range(len(o.V)):
                    for tri in mesh.tris:
                        ii = np.array([kv + off, *tri])
                        d = float(np.linalg.norm(pair_weights(0, Xall[ii]) @ Xall[ii]))
                        if d - xi < rq:
                            out.append(Pair(PT, ii, o.kind, ob, xi, kap))
        return out

    def _planes(self, pairs, Xall, want):
        """DAT plane of every pair (``want``: (N, 3) wanted displacement of every vertex of the combined array)."""
        vs = self.vs
        for pr in pairs:
            _, w, r, d = self._geom(pr, Xall)
            gap = d - pr.xi
            pr.n = r / d
            A, B = self._side_members(pr)
            aA = max(0.0, max(float(-want[k] @ pr.n) for k in A))
            aB = max(0.0, max(float(want[k] @ pr.n) for k in B))
            tiny = 1e-6 * gap                                # wanted approaches below a micro-fraction of the gap: none
            aA = aA if aA >= tiny else 0.0
            aB = aB if aB >= tiny else 0.0
            lam = 0.5                                        # share of side B (distance of the plane from side B)
            if aA + aB > 0.0:
                lam = aB / (aA + aB)
            lam = min(max(lam, vs.min_share), 1.0 - vs.min_share)
            pr.cA = vs.relax * (1.0 - lam) * gap
            pr.cB = vs.relax * lam * gap

    def _lists(self, pairs):
        n = self.n
        vp = [[] for _ in range(n)]
        for k, pr in enumerate(pairs):
            mem = [int(pr.idx[0])] if pr.kind == PO else sorted({int(j) for j in pr.idx if j < n})
            for j in mem:
                vp[j].append(k)
        return vp

    def _lag_friction(self, pairs, Xall):
        dhat = self.p.contact.dhat
        fr = []
        for pr in pairs:
            mu = self._cparams(pr.typ, pr.ob)[2]
            ii, w, r, d = self._geom(pr, Xall)
            if d - pr.xi >= dhat or mu <= 0.0:
                continue
            mol = ee_mollifier(Xall[ii], pr.eps_x)[0] if pr.kind == EE else 1.0
            lam = -pr.kap * barrier(d - pr.xi, dhat)[1] * mol
            ev = self.vs.friction_epsilon_pad if pr.typ == PAD else self.vs.friction_epsilon
            fr.append((np.array(ii), w.copy(), tangent_basis(r / d), mu * lam, ev, pr.kind))
        vf = [[] for _ in range(self.n)]
        for k, (ii, w, T, ml, _ev, _kd) in enumerate(fr):
            for j in sorted({int(a) for a, ww in zip(ii, w) if a < self.n and ww != 0.0}):
                vf[j].append(k)
        return fr, vf

    # -------------------------------------------------------------- per-vertex terms
    def _membrane_blocks(self, x):
        """Gradient (n, 3) and the diagonal 3 x 3 blocks (n, 3, 3) of the membrane energy at x."""
        C11, C22, C12, C33 = self.C
        tris, Dm, A0 = self.mesh.tris, self.Dm_inv, self.A0
        Ds = np.stack([x[tris[:, 1]] - x[tris[:, 0]], x[tris[:, 2]] - x[tris[:, 0]]], axis=2)
        F = Ds @ Dm
        Cg = np.einsum("tki,tkj->tij", F, F)
        E11, E22, E12 = 0.5 * (Cg[:, 0, 0] - 1.0), 0.5 * (Cg[:, 1, 1] - 1.0), 0.5 * Cg[:, 0, 1]
        S = np.zeros((len(tris), 2, 2))
        S[:, 0, 0] = C11 * E11 + C12 * E22
        S[:, 1, 1] = C12 * E11 + C22 * E22
        S[:, 0, 1] = S[:, 1, 0] = 2.0 * C33 * E12
        P = F @ S
        w, U = np.linalg.eigh(S)
        Sp = np.einsum("tij,tj,tkj->tik", U, np.maximum(w, 0.0), U)
        r = np.stack([-(Dm[:, 0, :] + Dm[:, 1, :]), Dm[:, 0, :], Dm[:, 1, :]], axis=1)   # (T, 3, 2)
        g = np.zeros((self.n, 3))
        H = np.zeros((self.n, 3, 3))
        for a in range(3):
            ra = r[:, a, :]
            ga = A0[:, None] * np.einsum("tij,tj->ti", P, ra)
            a0 = ra[:, 0, None] * F[:, :, 0]
            a1 = ra[:, 1, None] * F[:, :, 1]
            a2 = 0.5 * (ra[:, 1, None] * F[:, :, 0] + ra[:, 0, None] * F[:, :, 1])
            Ha = (C11 * np.einsum("ti,tj->tij", a0, a0) + C22 * np.einsum("ti,tj->tij", a1, a1)
                  + C12 * (np.einsum("ti,tj->tij", a0, a1) + np.einsum("ti,tj->tij", a1, a0))
                  + 4.0 * C33 * np.einsum("ti,tj->tij", a2, a2))
            Ha += np.einsum("ti,tij,tj->t", ra, Sp, ra)[:, None, None] * np.eye(3)
            Ha *= A0[:, None, None]
            np.add.at(g, tris[:, a], ga)
            np.add.at(H, tris[:, a], Ha)
        return g, H

    def _drag_blocks(self, x, x_n, h):
        g = np.zeros((self.n, 3))
        H = np.zeros((self.n, 3, 3))
        if self._drag is None:
            return g, H
        nrm, A = self._drag
        a = self.p.air
        tris = self.mesh.tris
        vbar = ((x - x_n) / h)[tris].mean(axis=1)
        s = np.einsum("ij,ij->i", vbar, nrm)
        c = a.rho * a.Cd * A
        gf = (c / 6.0 * s * np.abs(s))[:, None] * nrm
        hf = (c * np.abs(s) / (9.0 * h))[:, None, None] * np.einsum("ti,tj->tij", nrm, nrm)
        for k in range(3):
            np.add.at(g, tris[:, k], gf)
            np.add.at(H, tris[:, k], hf)
        return g, H

    def _contact_vertex(self, i, Xall, Xall_n, h, pairs, vpairs, fric, vfric):
        """Gradient and Hessian block of vertex i from its barrier and friction pairs."""
        c = self.p.contact
        g = np.zeros(3)
        H = np.zeros((3, 3))
        for k in vpairs[i]:
            pr = pairs[k]
            ii, w, r, d = self._geom(pr, Xall)
            s = d - pr.xi
            if s >= c.dhat:
                continue
            b, b1, b2 = barrier(s, c.dhat)
            if pr.kind == EE:
                mol, dm, dcm = ee_mollifier(Xall[ii], pr.eps_x)
            else:
                mol, dm, dcm = 1.0, 0.0, None
            u = r / d
            for slot in range(4):
                if ii[slot] != i:
                    continue
                g += mol * pr.kap * b1 * w[slot] * u
                if dm != 0.0:
                    g += pr.kap * b * dm * dcm[slot]
                H += mol * pr.kap * b2 * w[slot] ** 2 * np.outer(u, u)
        eps = self.vs.friction_epsilon * h
        for k in vfric[i]:
            ii, w, T, ml, ev = fric[k][:5]
            du = T.T @ (w @ (Xall[ii] - Xall_n[ii]))
            y = float(np.linalg.norm(du))
            _, f1y, f1p = friction_f(y, ev * h)
            uh = du / y if y > 0 else np.zeros(2)
            Ht = ml * (f1p * np.outer(uh, uh) + f1y * (np.eye(2) - np.outer(uh, uh)))
            gt = T @ (ml * f1y * du)
            for slot in range(4):
                if ii[slot] != i:
                    continue
                g += w[slot] * gt
                H += w[slot] ** 2 * (T @ Ht @ T.T)
        return g, H

    def _all(self, x, XO):
        return np.vstack([x] + list(XO)) if XO else x.copy()

    # -------------------------------------------------------------- truncation
    def _truncate(self, i, D, vpairs, pairs):
        t = 1.0
        for k in vpairs[i]:
            pr = pairs[k]
            A, _ = self._side_members(pr)
            if i in A:
                ap, cap = float(-D @ pr.n), pr.cA
            else:
                ap, cap = float(D @ pr.n), pr.cB
            if ap > cap:
                t = min(t, cap / ap)
        D = t * D
        cap = 0.5 * self.vs.relax * (self.vs.r_query - self.p.contact.dhat)
        L = float(np.linalg.norm(D))
        if L > cap:
            D = D * (cap / L)
        return D

    def _advance_obstacles(self, pairs, XO_ref, XO_t):
        """Largest fraction of the remaining motion of each obstacle that its planes and the radius cap allow."""
        n = self.n
        offs = self._offs()
        cap = 0.5 * self.vs.relax * (self.vs.r_query - self.p.contact.dhat)
        alpha = []
        for ob in range(len(self.obstacles)):
            dV = XO_t[ob] - XO_ref[ob]
            m = float(np.max(np.linalg.norm(dV, axis=1))) if len(dV) else 0.0
            alpha.append(1.0 if m <= cap else cap / m)
        for pr in pairs:
            if pr.ob < 0:
                continue
            A, B = self._side_members(pr)
            ob, off = pr.ob, offs[pr.ob]
            for side, sgn, cside in ((A, -1.0, pr.cA), (B, 1.0, pr.cB)):
                ap = max([sgn * float((XO_t[ob][k - off] - XO_ref[ob][k - off]) @ pr.n) for k in side if k >= n], default=0.0)
                if ap > cside:
                    alpha[ob] = min(alpha[ob], cside / ap)
        XO = [V + a * (Vt - V) for V, Vt, a in zip(XO_ref, XO_t, alpha)]
        arrived = all(a >= 1.0 for a in alpha)
        return XO, arrived, alpha

    # -------------------------------------------------------------- one step
    def _cycle(self, x, XO, XO_t, y):
        """Detection, planes and obstacle advance at (x, XO); returns pairs, lists, XO_ref, new XO, arrived."""
        Xall = self._all(x, XO)
        pairs = self._detect(Xall)
        want = np.vstack([y - x] + [Vt - V for Vt, V in zip(XO_t, XO)]) if XO else y - x
        self._planes(pairs, Xall, want)
        vp = self._lists(pairs)
        XO_ref = [V.copy() for V in XO]
        XO_new, arrived, _ = self._advance_obstacles(pairs, XO_ref, XO_t)
        return pairs, vp, XO_new, arrived

    def _local_energy(self, i, xi, x, XO, x_n, XO_n, h, pairs, vp, fric, vf):
        """Membrane, drag, barrier and friction energy of the terms of vertex i with the vertex at xi (the quadratic inertia
        and bending parts are added exactly by the caller)."""
        c = self.p.contact
        C11, C22, C12, C33 = self.C
        x = x.copy()
        x[i] = xi
        e = 0.0
        tris = self.mesh.tris
        T = self.topo.vt_tri[self.topo.vt_off[i]:self.topo.vt_off[i + 1]]
        Ds = np.stack([x[tris[T, 1]] - x[tris[T, 0]], x[tris[T, 2]] - x[tris[T, 0]]], axis=2)
        F = Ds @ self.Dm_inv[T]
        Cg = np.einsum("tki,tkj->tij", F, F)
        E11, E22, E12 = 0.5 * (Cg[:, 0, 0] - 1.0), 0.5 * (Cg[:, 1, 1] - 1.0), 0.5 * Cg[:, 0, 1]
        e += float(np.sum(self.A0[T] * (0.5 * C11 * E11 ** 2 + 0.5 * C22 * E22 ** 2 + C12 * E11 * E22 + 2.0 * C33 * E12 ** 2)))
        if self._drag is not None:
            nrm, A = self._drag
            vbar = ((x - x_n) / h)[tris[T]].mean(axis=1)
            sv = np.einsum("ij,ij->i", vbar, nrm[T])
            e += float(np.sum(h * self.p.air.rho * self.p.air.Cd * A[T] / 6.0 * np.abs(sv) ** 3))
        Xall, Xall_n = self._all(x, XO), self._all(x_n, XO_n)
        for k in vp[i]:
            pr = pairs[k]
            ii, w, r, d = self._geom(pr, Xall)
            s_ = d - pr.xi
            if s_ >= c.dhat:
                continue
            if s_ <= 0.0:
                return math.inf
            mol = ee_mollifier(Xall[ii], pr.eps_x)[0] if pr.kind == EE else 1.0
            e += mol * pr.kap * barrier(s_, c.dhat)[0]
        eps = self.vs.friction_epsilon * h
        for k in vf[i]:
            ii, w, T_, ml, ev = fric[k][:5]
            du = T_.T @ (w @ (Xall[ii] - Xall_n[ii]))
            e += ml * friction_f(float(np.linalg.norm(du)), ev * h)[0]
        return e

    def _pad_block(self, x, XO, XO_ref, XO_t, XO_free, Ginv, pairs, fric, h):
        """Newton step of the 6-dof finger block (see vbd_warp.k_pad_solve), new targets, obstacle advance."""
        c = self.p.contact
        n = self.n
        offs = self._offs()
        Xall = self._all(x, XO)
        F = np.zeros((2, 3))
        K = np.zeros((2, 3, 3))
        own = {}
        for ob, a in self.pad_of.items():
            for j in range(len(self.obstacles[ob].V)):
                own[offs[ob] + j] = a
        for pr in pairs:
            if pr.ob not in self.pad_of:
                continue
            a = self.pad_of[pr.ob]
            ii, w, r, d = self._geom(pr, Xall)
            s_ = d - pr.xi
            if s_ >= c.dhat:
                continue
            b, b1, b2 = barrier(s_, c.dhat)
            if pr.kind == EE:
                mol, dm, dcm = ee_mollifier(Xall[ii], pr.eps_x)
            else:
                mol, dm, dcm = 1.0, 0.0, None
            u = r / d
            wo = 0.0
            for sl in range(4):
                if ii[sl] >= n and not (pr.kind == PS and sl == 3):
                    G = mol * pr.kap * b1 * w[sl] * u + (pr.kap * b * dm * dcm[sl] if dm != 0.0 else 0.0)
                    F[a] -= G
                    wo += w[sl]
            K[a] += wo * wo * mol * pr.kap * b2 * np.outer(u, u)
        eps = self.vs.friction_epsilon * h
        Xall_n = self._all(self._xn_cur, self._XOn_cur)
        for ii, w, T_, ml, ev, _kd in fric:
            obs = {own[j] for j in ii if j in own}
            if not obs:
                continue
            a = obs.pop()
            du = T_.T @ (w @ (Xall[ii] - Xall_n[ii]))
            y_ = float(np.linalg.norm(du))
            _, f1y, f1p = friction_f(y_, ev * h)
            uh = du / y_ if y_ > 0 else np.zeros(2)
            Ht = ml * (f1p * np.outer(uh, uh) + f1y * (np.eye(2) - np.outer(uh, uh)))
            gt = T_ @ (ml * f1y * du)
            wo = sum(w[sl] for sl in range(4) if ii[sl] >= n)
            F[a] -= wo * gt
            K[a] += wo * wo * (T_ @ Ht @ T_.T)
        # condensed stiffness: K (direct, block diagonal) minus sum_i K_fi H_ii^-1 K_if over the cloth vertices in contact
        Kfull = np.zeros((6, 6))
        Kfull[:3, :3], Kfull[3:, 3:] = K[0], K[1]
        Kci = {}
        for pr in pairs:
            if pr.ob not in self.pad_of:
                continue
            a = self.pad_of[pr.ob]
            ii, w, r, d = self._geom(pr, Xall)
            s_ = d - pr.xi
            if s_ >= c.dhat:
                continue
            mol = ee_mollifier(Xall[ii], pr.eps_x)[0] if pr.kind == EE else 1.0
            u = r / d
            Hl = mol * pr.kap * barrier(s_, c.dhat)[2] * np.outer(u, u)
            if pr.kind != PO:                # only the point-against-finger pairs are condensed (one cloth member)
                continue
            wo = sum(w[sl] for sl in range(4) if ii[sl] >= n and not (pr.kind == PS and sl == 3))
            for i in {int(j) for j in ii if j < n}:
                wi = sum(w[sl] for sl in range(4) if ii[sl] == i)
                Kci.setdefault(i, np.zeros((3, 6)))[:, 3 * a:3 * a + 3] += wi * wo * Hl
        for ii, w, T_, ml, ev, kd in fric:
            obs = {own[j] for j in ii if j in own}
            if not obs or kd != PO:
                continue
            a = obs.pop()
            du = T_.T @ (w @ (Xall[ii] - Xall_n[ii]))
            y_ = float(np.linalg.norm(du))
            _, f1y, f1p = friction_f(y_, ev * h)
            uh = du / y_ if y_ > 0 else np.zeros(2)
            Ht = T_ @ (ml * (f1p * np.outer(uh, uh) + f1y * (np.eye(2) - np.outer(uh, uh)))) @ T_.T
            wo = sum(w[sl] for sl in range(4) if ii[sl] >= n)
            for i in {int(j) for j in ii if j < n}:
                wi = sum(w[sl] for sl in range(4) if ii[sl] == i)
                Kci.setdefault(i, np.zeros((3, 6)))[:, 3 * a:3 * a + 3] += wi * wo * Ht
        if Kci:
            gm, Hm = self._membrane_blocks(x)
            gd, Hd = self._drag_blocks(x, self._xn_cur, h)
            for i, Kc in sorted(Kci.items()):
                if self.fixed[i]:
                    continue
                Hi = (self.m[i] / h ** 2 + self.topo.q_diag[i]) * np.eye(3) + Hm[i] + Hd[i]
                Hi = Hi + self._contact_vertex(i, Xall, Xall_n, h, pairs, self._vp_cur, fric, self._vf_cur)[1]
                Kfull -= Kc.T @ np.linalg.solve(Hi, Kc)
        dlt = np.zeros((2, 3))
        cnt = np.zeros(2)
        for ob, a in self.pad_of.items():
            dlt[a] += (XO[ob] - XO_free[ob]).sum(axis=0)
            cnt[a] += len(XO[ob])
        dlt /= cnt[:, None]
        A = Ginv + Kfull
        sol = np.linalg.solve(A, Ginv @ dlt.ravel() - F.ravel())
        new = dlt - sol.reshape(2, 3)
        for ob, a in self.pad_of.items():
            XO_t[ob] = XO_free[ob] + new[a]
        XO2, _, _ = self._advance_obstacles(pairs, XO_ref, XO_t)
        return XO2

    def _iterate(self, x, XO, x_n, XO_n, y, h, pairs, vp, fric, vf, xref, K, XO_ref=None, XO_t=None, pads=None):
        m = self.m
        for _ in range(K):
            if pads is not None:
                self._vp_cur, self._vf_cur = vp, vf
                XO = self._pad_block(x, XO, XO_ref, XO_t, pads[0], pads[1], pairs, fric, h)
            for col in self.topo.colors:
                Xall = self._all(x, XO)
                Xall_n = self._all(x_n, XO_n)
                gm, Hm = self._membrane_blocks(x)
                gb = self.Qs @ x
                gd, Hd = self._drag_blocks(x, x_n, h)
                new = {}
                for i in col:
                    if self.fixed[i]:
                        continue
                    gq = m[i] / h ** 2 * (x[i] - y[i]) + gb[i]
                    gi = gq + gm[i] + gd[i]
                    Hi = (m[i] / h ** 2 + self.topo.q_diag[i]) * np.eye(3) + Hm[i] + Hd[i]
                    gc, Hc = self._contact_vertex(i, Xall, Xall_n, h, pairs, vp, fric, vf)
                    gi = gi + gc
                    Hi = Hi + Hc
                    dx = -np.linalg.solve(Hi, gi)
                    Dc = x[i] - xref[i]
                    step = self._truncate(i, Dc + dx, vp, pairs) - Dc
                    if vp[i] or vf[i]:               # backtracking line search on the local incremental potential
                        e0 = self._local_energy(i, x[i], x, XO, x_n, XO_n, h, pairs, vp, fric, vf)
                        cq = 0.5 * (m[i] / h ** 2 + self.topo.q_diag[i]) * float(step @ step)
                        lq, slope = float(gq @ step), float(gi @ step)
                        alpha, ok = 1.0, False
                        for _it in range(8):
                            e1 = self._local_energy(i, x[i] + alpha * step, x, XO, x_n, XO_n, h, pairs, vp, fric, vf)
                            if e1 - e0 + alpha * lq + alpha * alpha * cq <= 1e-4 * alpha * slope:
                                ok = True
                                break
                            alpha *= 0.5
                        step = alpha * step if ok else 0.0 * step
                    new[i] = x[i] + step
                for i, xi in new.items():
                    x[i] = xi
        return x, XO

    def step(self, h: float | None = None, obstacle_targets: list | None = None, ref_points: list | None = None,
             pad_Ginv=None) -> StepInfo:
        sp_ = self.p.solver
        h = sp_.h if h is None else float(h)
        vs = self.vs
        x_n, v_n = self.x.copy(), self.v.copy()
        v_n[self.fixed] = 0.0
        y = x_n + h * v_n + h * h * self.g
        y[self.fixed] = x_n[self.fixed]
        XO_n = [o.V.copy() for o in self.obstacles]
        XO_t = [np.asarray(t, float).copy() for t in obstacle_targets] if obstacle_targets is not None else [V.copy() for V in XO_n]
        self._drag_setup(x_n)
        # cycle 0 at the start of the step: lagged friction, planes for the initialisation
        x = x_n.copy()
        Xall_n = self._all(x_n, XO_n)
        pairs, vp, XO, arrived = self._cycle(x, XO_n, XO_t, y)
        fric, vf = self._lag_friction(pairs, Xall_n)
        xref = x_n.copy()
        for i in range(self.n):                                  # initialisation: the inertial prediction, truncated
            if not self.fixed[i]:
                x[i] = xref[i] + self._truncate(i, y[i] - xref[i], vp, pairs)
        cycles = 0
        pads = None
        if pad_Ginv is not None and self.pad_of:
            pads = ([V.copy() for V in XO_t], np.asarray(pad_Ginv, float))
        self._xn_cur, self._XOn_cur = x_n, XO_n
        while True:
            cycles += 1
            XO_ref_c = [V.copy() for V in XO]
            pairs, vp, XO, arrived = self._cycle(x, XO, XO_t, y)
            xref = x.copy()
            x, XO = self._iterate(x, XO, x_n, XO_n, y, h, pairs, vp, fric, vf, xref, vs.iterations, XO_ref_c, XO_t, pads)
            alpha = self._advance_obstacles(pairs, XO_ref_c, XO_t)[2]
            arrived = all(a >= 1.0 for k, a in enumerate(alpha) if not (pads is not None and k in self.pad_of))
            if (arrived and cycles >= vs.min_cycles) or cycles >= vs.max_cycles:
                break
        info = StepInfo()
        info.newton = vs.iterations * cycles - 1               # iterations done (the scene adds 1)
        info.blocked = not arrived
        info.converged = arrived
        self._pairs, self._vpairs, self._fric, self._vfric = pairs, vp, fric, vf
        self._x_n, self._XO_n, self._y, self._h = x_n, XO_n, y, h
        self.v = (x - x_n) / h
        self.x = x
        for o, V in zip(self.obstacles, XO):
            o.V = V
        self.t += h
        g_all = self._gradient_all(x, XO, x_n, XO_n, y, h)
        info.force_residual = float(np.max(np.linalg.norm(np.where(self.fixed[:, None], 0.0, g_all[:self.n]), axis=1)))
        info.residual = 0.0
        offs = self._offs()
        for k, (o, off) in enumerate(zip(self.obstacles, offs)):
            F = -g_all[off: off + len(o.V)]
            info.obstacle_force.append(F.sum(axis=0))
            cc = o.V.mean(axis=0) if ref_points is None else np.asarray(ref_points[k], float)
            info.obstacle_moment.append(np.cross(o.V - cc, F).sum(axis=0))
        info.n_contacts = sum(1 for pr in pairs if self._geom(pr, self._all(x, XO))[3] - pr.xi < self.p.contact.dhat)
        info.cycles = cycles
        self.last = info
        return info

    def _drag_setup(self, x_n):
        if not self.p.drag:
            self._drag = None
            return
        tris = self.mesh.tris
        nrm = np.cross(x_n[tris[:, 1]] - x_n[tris[:, 0]], x_n[tris[:, 2]] - x_n[tris[:, 0]])
        A = 0.5 * np.linalg.norm(nrm, axis=1)
        self._drag = (nrm / (2.0 * A[:, None]), A)

    def _gradient_all(self, x, XO, x_n, XO_n, y, h):
        """Gradient of the incremental potential over all vertices (cloth and obstacles) at the end of the step."""
        c = self.p.contact
        Xall, Xall_n = self._all(x, XO), self._all(x_n, XO_n)
        g = np.zeros_like(Xall)
        gm, _ = self._membrane_blocks(x)
        gd, _ = self._drag_blocks(x, x_n, h)
        g[:self.n] = self.m[:, None] / h ** 2 * (x - y) + gm + self.Qs @ x + gd
        for pr in self._pairs:
            ii, w, r, d = self._geom(pr, Xall)
            s = d - pr.xi
            if s >= c.dhat:
                continue
            b, b1, _ = barrier(s, c.dhat)
            if pr.kind == EE:
                mol, dm, dcm = ee_mollifier(Xall[ii], pr.eps_x)
            else:
                mol, dm, dcm = 1.0, 0.0, None
            g[ii] += mol * pr.kap * b1 * np.outer(w, r / d)
            if dm != 0.0:
                g[ii] += pr.kap * b * dm * dcm
        eps = self.vs.friction_epsilon * h
        for ii, w, T, ml, ev, _kd in self._fric:
            du = T.T @ (w @ (Xall[ii] - Xall_n[ii]))
            y_ = float(np.linalg.norm(du))
            f1y = friction_f(y_, ev * h)[1]
            g[ii] += np.outer(w, T @ (ml * f1y * du))
        return g

    # -------------------------------------------------------------- coupling
    def condensed_tangent(self, ks) -> np.ndarray:
        """(3m, 3m) stiffness of the forces of the cloth on the obstacles ``ks`` against rigid translations of each, at the end of
        the last step: the Schur complement ``K_oo - K_oc K_cc^-1 K_co`` of the pair Hessians (Gauss-Newton barrier, friction)
        with ``K_cc`` replaced by its 3 x 3 vertex blocks (the VBD blocks ``H_ii``; no global matrix exists in VBD). Used only to
        linearise the force for the arm's step (the interface iteration of the scene checks the force itself)."""
        ks = [int(k) for k in np.atleast_1d(ks)]
        offs = self._offs()
        n = self.n
        c = self.p.contact
        x, XO = self.x, [o.V for o in self.obstacles]
        Xall, Xall_n = self._all(x, XO), self._all(self._x_n, self._XO_n)
        h = self._h
        owner = {}
        for a, k in enumerate(ks):
            for j in range(len(self.obstacles[k].V)):
                owner[offs[k] + j] = a
        m3 = 3 * len(ks)
        Koo = np.zeros((m3, m3))
        Kco = {}

        def add(ii, w, Hloc):
            for p_, ip in enumerate(ii):
                for q_, iq in enumerate(ii):
                    blk = w[p_] * w[q_] * Hloc
                    if ip in owner and iq in owner:
                        Koo[3 * owner[ip]:3 * owner[ip] + 3, 3 * owner[iq]:3 * owner[iq] + 3] += blk
                    elif ip < n and iq in owner:
                        Kco.setdefault(int(ip), np.zeros((3, m3)))[:, 3 * owner[iq]:3 * owner[iq] + 3] += blk

        for pr in self._pairs:
            if pr.ob not in ks:
                continue
            ii, w, r, d = self._geom(pr, Xall)
            s = d - pr.xi
            if s >= c.dhat:
                continue
            b2 = barrier(s, c.dhat)[2]
            mol = ee_mollifier(Xall[ii], pr.eps_x)[0] if pr.kind == EE else 1.0
            u = r / d
            add(ii, w, mol * pr.kap * b2 * np.outer(u, u))
        eps = self.vs.friction_epsilon * h
        for ii, w, T, ml, ev, _kd in self._fric:
            if not any(int(j) in owner for j in ii):
                continue
            du = T.T @ (w @ (Xall[ii] - Xall_n[ii]))
            y = float(np.linalg.norm(du))
            _, f1y, f1p = friction_f(y, ev * h)
            uh = du / y if y > 0 else np.zeros(2)
            Ht = ml * (f1p * np.outer(uh, uh) + f1y * (np.eye(2) - np.outer(uh, uh)))
            add(ii, w, T @ Ht @ T.T)
        S = Koo.copy()
        if Kco:
            _, Hm = self._membrane_blocks(x)
            _, Hd = self._drag_blocks(x, self._x_n, h)
            for i, K in sorted(Kco.items()):
                if self.fixed[i]:
                    continue
                Hi = (self.m[i] / h ** 2 + self.topo.q_diag[i]) * np.eye(3) + Hm[i] + Hd[i]
                Hi = Hi + self._contact_vertex(i, Xall, Xall_n, h, self._pairs, self._vpairs, self._fric, self._vfric)[1]
                S -= K.T @ np.linalg.solve(Hi, K)
        return S

    def energies(self) -> dict:
        x, v, m = self.x, self.v, self.m
        C11, C22, C12, C33 = self.C
        tris, Dm, A0 = self.mesh.tris, self.Dm_inv, self.A0
        F = np.stack([x[tris[:, 1]] - x[tris[:, 0]], x[tris[:, 2]] - x[tris[:, 0]]], axis=2) @ Dm
        Cg = np.einsum("tki,tkj->tij", F, F)
        E11, E22, E12 = 0.5 * (Cg[:, 0, 0] - 1.0), 0.5 * (Cg[:, 1, 1] - 1.0), 0.5 * Cg[:, 0, 1]
        mem = float(np.sum(A0 * (0.5 * C11 * E11 ** 2 + 0.5 * C22 * E22 ** 2 + C12 * E11 * E22 + 2.0 * C33 * E12 ** 2)))
        return dict(kinetic=0.5 * float(np.sum(m[:, None] * v * v)), gravity=-float(np.sum(m[:, None] * self.g[None, :] * x)),
                    membrane=mem, bending=0.5 * float(np.einsum("id,id->", x, self.Qs @ x)))
