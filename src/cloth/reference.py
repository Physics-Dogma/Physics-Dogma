"""Python reference of the cloth solver (the C++ engine ``cpp/cloth`` must reproduce it to solver tolerance).

Model (parameters and sources in :mod:`src.cloth.params`):

* thin shell made of constant-strain triangles: membrane = orthotropic Saint Venant-Kirchhoff law in the material (warp,
  weft) axes, ``psi = A0 (1/2 C11 E11^2 + 1/2 C22 E22^2 + C12 E11 E22 + 2 C33 E12^2)`` with the Green strain ``E`` of the
  3 x 2 deformation gradient; bending = the quadratic isometric bending energy ``1/2 x^T Q x`` of :mod:`src.cloth.mesh`;
* lumped mass, gravity, quadratic air drag on every face normal to it (lagged face normal and area, implicit in the
  velocity): ``f = -1/2 rho Cd A (v.n)|v.n| n`` shared equally by the three nodes (v the mean velocity of the face);
* contact (self-contact point-triangle and edge-edge, and the cloth against rigid obstacle meshes: table, finger pads):
  log barrier of Li et al. 2020 (Incremental Potential Contact) on the unsigned distance ``d`` minus a thickness offset
  ``xi`` (Codimensional IPC, Li, Kaufman, Jiang 2021): ``kappa b(d - xi)``, ``b(s) = -(s - dhat)^2 ln(s / dhat)`` for
  ``s < dhat``, edge-edge terms multiplied by the IPC mollifier (smooth when edges become parallel); a point against a rigid
  convex obstacle (table, finger boxes) uses its distance to the obstacle as a whole (one term per point and obstacle); continuous collision detection (additive CCD of Li et al. 2021) in the line search keeps every distance
  above ``xi`` (no penetration by construction); friction = the lagged, smoothed Coulomb potential of Li et al. 2020
  (normal force and tangent basis from the start of the step, smoothing velocity ``eps_v``).

Time integration: implicit (backward) Euler as the minimisation of the incremental potential
``E(x) = 1/(2 h^2) |x - x_n - h v_n|_M^2 + Psi(x) + h D((x - x_n)/h)`` (D: drag dissipation potential), solved by Newton's
method with a backtracking (Armijo) line search, iterated until ``|p|_inf / h < tol_v`` (p the Newton step) and the force residual of every node is below ``tol_f``. The Hessian is
exact for gravity, inertia, bending and drag, exact for the membrane in tension (the geometric term uses the stress clamped
to its positive part, so it is positive definite in compression), and Gauss-Newton for the barrier (``b'' grad d grad d^T``)
and exact for friction in the tangent plane; the converged state solves the implicit Euler equations to the tolerance
whatever the Hessian approximation (it only changes the path of the iterations).

Prescribed obstacles (finger pads) move from their pose at ``t_n`` to the one at ``t_n+1`` inside the Newton loop: each
iteration solves for the cloth step linearised about the remaining obstacle motion and moves both by the step length the
CCD allows; once the obstacles have arrived, the plain Newton iterations with the line search follow.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .mesh import ClothMesh
from .params import ClothParams, force_tolerance

SELF, TABLE, PAD = 0, 1, 2


# ------------------------------------------------------------------------------------------------ geometry
def pt_closest(p, a, b, c):
    """Closest point of triangle abc to p (Ericson, Real-Time Collision Detection, 5.1.5): barycentric (b0, b1, b2)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = ab @ ap, ac @ ap
    if d1 <= 0.0 and d2 <= 0.0:
        return 1.0, 0.0, 0.0
    bp = p - b
    d3, d4 = ab @ bp, ac @ bp
    if d3 >= 0.0 and d4 <= d3:
        return 0.0, 1.0, 0.0
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        return 1.0 - v, v, 0.0
    cp = p - c
    d5, d6 = ab @ cp, ac @ cp
    if d6 >= 0.0 and d5 <= d6:
        return 0.0, 0.0, 1.0
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        return 1.0 - w, 0.0, w
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return 0.0, 1.0 - w, w
    den = 1.0 / (va + vb + vc)
    v, w = vb * den, vc * den
    return 1.0 - v - w, v, w


def ee_closest(p1, q1, p2, q2):
    """Closest points of segments p1q1 and p2q2 (Ericson 5.1.9): parameters (s, t)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    c = d1 @ r
    b = d1 @ d2
    den = a * e - b * b
    s = min(max((b * f - c * e) / den, 0.0), 1.0) if den > 1e-30 * a * e else 0.0
    t = (b * s + f) / e
    if t < 0.0:
        t = 0.0
        s = min(max(-c / a, 0.0), 1.0)
    elif t > 1.0:
        t = 1.0
        s = min(max((b - c) / a, 0.0), 1.0)
    return s, t


def pair_weights(kind: int, X4):
    """Weights ``w`` (4,) with ``r = sum_i w_i x_i`` the vector between the closest points (point / first edge minus
    triangle / second edge / segment): the distance is ``|r|`` and its exact gradient ``d|r|/dx_i = w_i r / |r|`` (envelope
    theorem). Kinds: 0 point-triangle, 1 edge-edge, 2 point-segment (the fourth index repeats the third, weight 0); 3, a point against a
    convex obstacle, is resolved to the point-triangle pair of its nearest triangle (ClothReference._resolve)."""
    if kind == 2:
        e = X4[2] - X4[1]
        t = min(max(float((X4[0] - X4[1]) @ e / (e @ e)), 0.0), 1.0)
        return np.array([1.0, -(1.0 - t), -t, 0.0])
    if kind == 0:
        b0, b1, b2 = pt_closest(X4[0], X4[1], X4[2], X4[3])
        return np.array([1.0, -b0, -b1, -b2])
    s, t = ee_closest(X4[0], X4[1], X4[2], X4[3])
    return np.array([1.0 - s, s, -(1.0 - t), -t])


def distance(kind: int, X4) -> float:
    w = pair_weights(kind, X4)
    return float(np.linalg.norm(w @ X4))


def barrier(s, dhat):
    """b, b', b'' of b(s) = -(s - dhat)^2 ln(s / dhat) for 0 < s < dhat (0 beyond)."""
    if s >= dhat:
        return 0.0, 0.0, 0.0
    L = math.log(s / dhat)
    e = s - dhat
    return -e * e * L, -2.0 * e * L - e * e / s, -2.0 * L - 4.0 * e / s + e * e / (s * s)


def ee_mollifier(X4, eps_x):
    """Edge-edge mollifier of Li et al. 2020 (IPC, sec. 4.3): c = |e0 x e1|^2, m = -c^2/eps_x^2 + 2 c/eps_x below eps_x, else 1.
    Returns m, dm/dc and the gradient of c (4, 3)."""
    e0, e1 = X4[1] - X4[0], X4[3] - X4[2]
    nn = np.cross(e0, e1)
    c = float(nn @ nn)
    g1, g3 = 2.0 * np.cross(e1, nn), 2.0 * np.cross(nn, e0)
    dc = np.array([-g1, g1, -g3, g3])
    if c >= eps_x:
        return 1.0, 0.0, dc
    r = c / eps_x
    return -r * r + 2.0 * r, (-2.0 * r + 2.0) / eps_x, dc


def accd(kind: int, X4, P4, xi: float, s: float = 0.1, tmax: float = 1.0) -> float:
    """Additive CCD (Li, Kaufman, Jiang 2021, Alg. 1): largest t <= tmax such that the distance of the pair moving by t P4
    stays above xi + s (d0 - xi) (a conservative time of impact)."""
    P = P4 - P4.mean(axis=0)
    n = np.linalg.norm(P, axis=1)
    lp = n[0] + n[1:].max() if kind != 1 else max(n[0], n[1]) + max(n[2], n[3])
    if lp <= 0.0:
        return tmax
    X = X4.copy()
    d = distance(kind, X)
    g = s * (d - xi)
    t = 0.0
    tl = (1.0 - s) * (d - xi) / lp
    for _ in range(100000):
        X = X + tl * P
        d = distance(kind, X)
        if t > 0.0 and d - xi < g:
            break
        t += tl
        if t >= tmax:
            return tmax
        tl = 0.9 * (d - xi) / lp
    return t


# ------------------------------------------------------------------------------------------------ obstacles
@dataclass
class Obstacle:
    """Rigid obstacle mesh with prescribed vertex positions (table, finger pad)."""

    V: np.ndarray                      # (k, 3) current vertex positions
    tris: np.ndarray                   # (t, 3)
    edges: np.ndarray                  # (e, 2) edges used in edge-edge contact (the mesh's real edges)
    kind: int = TABLE
    name: str = ""
    radius: float = 0.0               # > 0: a capsule (round bar) given by its axis segment(s), the radius adds to the offset


def box_vertices(lo, hi, radius=0.0, R=None, p=None) -> np.ndarray:
    """(8, 3) vertices (index 4 ix + 2 iy + iz) of the core of a box ``[lo, hi]`` (local frame) shrunk by ``radius`` (the rounded box is
    the core plus a sphere of that radius), placed by rotation ``R`` and origin ``p``."""
    lo, hi = np.asarray(lo, float) + radius, np.asarray(hi, float) - radius
    V = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    return V if R is None else V @ np.asarray(R, float).T + np.asarray(p, float)


def box_obstacle(lo, hi, name="table", radius=0.0, R=None, p=None, kind=TABLE) -> Obstacle:
    """Box (rounded by ``radius``: contact with the core box offset by the radius) in the frame (R, p)."""
    V = box_vertices(lo, hi, radius, R, p)
    # vertex index = 4 ix + 2 iy + iz
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    tris = np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))], dtype=np.int64)
    edges = np.array(sorted({tuple(sorted((q[k], q[(k + 1) % 4]))) for q in quads for k in range(4)}), dtype=np.int64)
    return Obstacle(V, tris, edges, kind, name, float(radius))


def capsule_obstacle(p0, p1, radius, name="rail") -> Obstacle:
    """Round bar of ``radius`` around the segment p0-p1 (contact with its axis segment, offset by the radius)."""
    return Obstacle(np.array([p0, p1], float), np.zeros((0, 3), np.int64), np.array([[0, 1]], np.int64), TABLE, name, float(radius))


def rect_obstacle(center, R, half, name="pad") -> Obstacle:
    """Rectangle ``center + s1 e1 + s2 e2`` (|s_i| <= half_i), ``R`` columns (e1, e2, n)."""
    c, R = np.asarray(center, float), np.asarray(R, float)
    a1, a2 = half
    V = np.array([c + s1 * a1 * R[:, 0] + s2 * a2 * R[:, 1] for s1, s2 in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    tris = np.array([(0, 1, 2), (0, 2, 3)], dtype=np.int64)
    edges = np.array([(0, 1), (1, 2), (2, 3), (0, 3)], dtype=np.int64)
    return Obstacle(V, tris, edges, PAD, name)


# ------------------------------------------------------------------------------------------------ the solver
@dataclass
class StepInfo:
    newton: int = 0
    converged: bool = False
    blocked: bool = False             # the obstacles could not reach their prescribed end positions
    roundoff: bool = False            # stopped at the round-off of the incremental potential (step within tolerance)
    bdf2: bool = False                 # the step used BDF2 (else implicit Euler)
    E_start: float = 0.0               # system energy (kinetic, gravity, membrane, bending, barrier) at the start / end [J]
    E_end: float = 0.0
    W_drag: float = 0.0                # work of the air drag over the step [J]
    W_slip: float = 0.0                # work of the friction forces on all bodies (minus the frictional dissipation) [J]
    W_obst: float = 0.0                # work of the moving obstacles on the cloth (barrier and friction) [J]
    residual: float = 0.0              # |p|_inf / h at the end [m/s]
    force_residual: float = 0.0        # largest nodal force residual at the end [N]
    n_contacts: int = 0
    alpha_min: float = 1.0
    obstacle_force: list = field(default_factory=list)   # (3,) force of the cloth on each obstacle [N]
    obstacle_moment: list = field(default_factory=list)  # (3,) moment about the obstacle's reference point [N m]


class ClothReference:
    """Cloth on its own or with obstacles. ``x``, ``v``: (n, 3) state."""

    def __init__(self, mesh: ClothMesh, params: ClothParams | None = None, obstacles: list | None = None,
                 self_contact: bool = True) -> None:
        self.mesh = mesh
        self.p = params or ClothParams()
        f = self.p.fabric
        self.n = mesh.n
        self.m = mesh.masses(f.rho_A)
        self.Dm_inv = mesh.Dm_inv()
        self.A0 = mesh.tri_areas()
        self.C = f.C()
        self.Qs = mesh.bending_matrix(f.B).tocsr()
        self.x = mesh.X.astype(float).copy()
        self.v = np.zeros_like(self.x)
        self.obstacles = list(obstacles or [])
        self.self_contact = self_contact
        self.g = np.asarray(self.p.solver.gravity, float)
        self.t = 0.0
        self.last = StepInfo()
        self._lu = None
        self.fixed = np.zeros(self.n, bool)    # clamped nodes (Dirichlet: position held)
        self.tol_f = force_tolerance(self.p, mesh)
        self.hist = None                       # BDF2 history (x, v, obstacle vertices, h) of the previous step

    def set_fixed(self, idx) -> None:
        self.fixed = np.zeros(self.n, bool)
        self.fixed[np.atleast_1d(idx).astype(int)] = True

    # -------------------------------------------------------------- combined vertex set (cloth + obstacles)
    def _layout(self):
        offs, n = [], self.n
        for o in self.obstacles:
            offs.append(n)
            n += len(o.V)
        return offs, n

    def _all_positions(self, x, XO):
        return np.vstack([x] + list(XO)) if XO else x.copy()

    def _primitives(self):
        """Points, triangles and edges of all bodies with their body id (-1 cloth, k obstacle k)."""
        offs, _ = self._layout()
        P = [(np.arange(self.n), -1)]
        T = [(self.mesh.tris, -1)]
        E = [(self.mesh.edges, -1)]
        for k, (o, off) in enumerate(zip(self.obstacles, offs)):
            if len(o.tris):                           # capsule axis ends (no triangles) are not surface points
                P.append((np.arange(len(o.V)) + off, k))
            T.append((np.asarray(o.tris, np.int64).reshape(-1, 3) + off, k))
            E.append((o.edges + off, k))
        return P, T, E

    def _pairs(self, Xa, Xb=None, margin=0.0):
        """Candidate contact pairs whose boxes (over the positions Xa and, for a sweep, Xb) are closer than ``margin``:
        list of (kind, idx(4), body type, obstacle id)."""
        P, T, E = self._primitives()
        lo = Xa if Xb is None else np.minimum(Xa, Xb)
        hi = Xa if Xb is None else np.maximum(Xa, Xb)
        out = []
        tri_all = np.vstack([t for t, _ in T])
        tri_body = np.concatenate([np.full(len(t), b) for t, b in T])
        trad = np.array([self.obstacles[b].radius if b >= 0 else 0.0 for b in tri_body])[:, None]   # rounded obstacles
        tlo, thi = lo[tri_all].min(axis=1) - trad, hi[tri_all].max(axis=1) + trad
        for pts, pb in P:
            rp = self.obstacles[pb].radius if pb >= 0 else 0.0
            for i in pts:
                cand = np.nonzero(np.all((lo[i] - rp <= thi + margin) & (hi[i] + rp >= tlo - margin), axis=1))[0]
                for j in cand:
                    tb = tri_body[j]
                    if pb >= 0 and tb >= 0:
                        continue                          # obstacle-obstacle
                    if pb == -1 and tb == -1 and not self.self_contact:
                        continue
                    if pb == -1 and tb >= 0:
                        continue                          # cloth point against an obstacle: as a whole (kind 3, below)
                    tri = tri_all[j]
                    if i in tri:
                        continue
                    ob = max(pb, tb)
                    typ = SELF if ob < 0 else self.obstacles[ob].kind
                    out.append((0, np.array([i, *tri]), typ, ob))
        # cloth points against each convex obstacle as a whole: distance to its surface = smallest point-triangle distance (one
        # barrier per point and obstacle; no double count at face diagonals and box edges)
        offs, _ = self._layout()
        for k, (o, off) in enumerate(zip(self.obstacles, offs)):
            if not len(o.tris):
                continue
            ol, oh = lo[off: off + len(o.V)].min(axis=0) - o.radius, hi[off: off + len(o.V)].max(axis=0) + o.radius
            for i in range(self.n):
                if np.all((lo[i] <= oh + margin) & (hi[i] >= ol - margin)):
                    out.append((3, np.array([i, i, i, i]), o.kind, k))
        ed_all = np.vstack([e for e, _ in E])
        ed_body = np.concatenate([np.full(len(e), b) for e, b in E])
        rad = np.array([self.obstacles[b].radius if b >= 0 else 0.0 for b in ed_body])[:, None]
        elo, ehi = lo[ed_all].min(axis=1) - rad, hi[ed_all].max(axis=1) + rad
        caps = np.array([b >= 0 and len(self.obstacles[b].tris) == 0 for b in ed_body])
        for i in range(self.n):                       # cloth points against capsule axes
            for j in np.nonzero(caps)[0]:
                if np.all((lo[i] <= ehi[j] + margin) & (hi[i] >= elo[j] - margin)):
                    a, b = ed_all[j]
                    out.append((2, np.array([i, a, b, b]), self.obstacles[ed_body[j]].kind, int(ed_body[j])))
        nE = len(ed_all)
        for a in range(nE):
            if ed_body[a] >= 0:
                continue
            bs = np.arange(a + 1, nE)
            ok = np.all((elo[a] <= ehi[bs] + margin) & (ehi[a] >= elo[bs] - margin), axis=1)
            for b in bs[ok]:
                eb = ed_body[b]
                if eb == -1 and not self.self_contact:
                    continue
                ea, ebb = ed_all[a], ed_all[b]
                if ea[0] in ebb or ea[1] in ebb:
                    continue
                typ = SELF if eb < 0 else self.obstacles[eb].kind
                out.append((1, np.array([*ea, *ebb]), typ, int(eb)))
        return out

    def _resolve(self, kind, idx, ob, X):
        """(kind, idx, w, d) of a pair at the positions X; kind 3 (point against a convex obstacle) becomes the point-triangle pair
        of the obstacle triangle with the smallest distance."""
        if kind != 3:
            w = pair_weights(kind, X[idx])
            return kind, idx, w, float(np.linalg.norm(w @ X[idx]))
        off = self._layout()[0][ob]
        best = None
        for t in self.obstacles[ob].tris:
            ii = np.array([idx[0], t[0] + off, t[1] + off, t[2] + off])
            w = pair_weights(0, X[ii])
            d = float(np.linalg.norm(w @ X[ii]))
            if best is None or d < best[3]:
                best = (0, ii, w, d)
        return best

    def _ee_eps(self, idx, X):
        """1e-3 |e0|^2 |e1|^2 with rest lengths (cloth edges) or current lengths (rigid obstacle edges)."""
        def len2(a, b):
            P = self.mesh.X if (a < self.n and b < self.n) else X
            return float(np.sum((P[a] - P[b]) ** 2))
        return 1e-3 * len2(idx[0], idx[1]) * len2(idx[2], idx[3])

    def _mollifier(self, kind, idx, X):
        if kind != 1:
            return 1.0, 0.0, None
        return ee_mollifier(X[idx], self._ee_eps(idx, X))

    def _cparams(self, typ, ob=-1):
        c = self.p.contact
        if typ == SELF:
            return c.xi_self, c.kappa_self, c.mu_self
        r = self.obstacles[ob].radius if ob >= 0 else 0.0
        if typ == TABLE:
            return c.xi_obst + r, c.kappa_table, c.mu_table
        return c.xi_obst + r, c.kappa_pad, c.mu_pad

    # -------------------------------------------------------------- energies
    def _membrane(self, x, grad=True, hess=True):
        C11, C22, C12, C33 = self.C
        tris, Dm, A0 = self.mesh.tris, self.Dm_inv, self.A0
        Ds = np.stack([x[tris[:, 1]] - x[tris[:, 0]], x[tris[:, 2]] - x[tris[:, 0]]], axis=2)   # (T, 3, 2)
        F = Ds @ Dm
        Cg = np.einsum("tki,tkj->tij", F, F)
        E11, E22, E12 = 0.5 * (Cg[:, 0, 0] - 1.0), 0.5 * (Cg[:, 1, 1] - 1.0), 0.5 * Cg[:, 0, 1]
        psi = A0 * (0.5 * C11 * E11 ** 2 + 0.5 * C22 * E22 ** 2 + C12 * E11 * E22 + 2.0 * C33 * E12 ** 2)
        if not grad:
            return psi.sum()
        S = np.zeros((len(tris), 2, 2))
        S[:, 0, 0] = C11 * E11 + C12 * E22
        S[:, 1, 1] = C12 * E11 + C22 * E22
        S[:, 0, 1] = S[:, 1, 0] = 2.0 * C33 * E12
        P = F @ S
        G = A0[:, None, None] * P @ np.transpose(Dm, (0, 2, 1))   # (T, 3, 2) = dpsi/dDs
        g = np.zeros_like(x)
        np.add.at(g, tris[:, 1], G[:, :, 0])
        np.add.at(g, tris[:, 2], G[:, :, 1])
        np.add.at(g, tris[:, 0], -G[:, :, 0] - G[:, :, 1])
        if not hess:
            return psi.sum(), g
        # positive part of S for the geometric term
        w, U = np.linalg.eigh(S)
        Sp = np.einsum("tij,tj,tkj->tik", U, np.maximum(w, 0.0), U)
        r = np.stack([-(Dm[:, 0, :] + Dm[:, 1, :]), Dm[:, 0, :], Dm[:, 1, :]], axis=1)   # (T, 3 nodes, 2)
        geo = np.einsum("tai,tij,tbj->tab", r, Sp, r)                                   # (T, 3, 3)
        # material term: dE for (node a, dir k): Voigt (f_k0 r_a0, f_k1 r_a1, 1/2 (f_k0 r_a1 + f_k1 r_a0))
        f = F                                                                           # f_k = F[k, :]
        dE = np.zeros((len(tris), 3, 3, 3))                                             # (T, a, k, voigt)
        dE[..., 0] = r[:, :, None, 0] * f[:, None, :, 0]
        dE[..., 1] = r[:, :, None, 1] * f[:, None, :, 1]
        dE[..., 2] = 0.5 * (f[:, None, :, 0] * r[:, :, None, 1] + f[:, None, :, 1] * r[:, :, None, 0])
        Cv = np.array([[C11, C12, 0.0], [C12, C22, 0.0], [0.0, 0.0, 4.0 * C33]])
        H = np.einsum("takv,vw,tblw->takbl", dE, Cv, dE)
        H += geo[:, :, None, :, None] * np.eye(3)[None, None, :, None, :]
        H *= A0[:, None, None, None, None]
        return psi.sum(), g, H.reshape(len(tris), 9, 9)

    def _drag_setup(self, x_n):
        if not self.p.drag:
            self._drag = None
            return
        tris = self.mesh.tris
        nrm = np.cross(x_n[tris[:, 1]] - x_n[tris[:, 0]], x_n[tris[:, 2]] - x_n[tris[:, 0]])
        A = 0.5 * np.linalg.norm(nrm, axis=1)
        self._drag = (nrm / (2.0 * A[:, None]), A)

    def _drag_terms(self, x, x_n, h, hess=True):
        if self._drag is None:
            return 0.0, np.zeros_like(x), None
        n, A = self._drag
        a = self.p.air
        tris = self.mesh.tris
        vbar = ((x - x_n) / h)[tris].mean(axis=1)
        s = np.einsum("ij,ij->i", vbar, n)
        c = a.rho * a.Cd * A
        e = (h * c / 6.0 * np.abs(s) ** 3).sum()
        gf = (c / 6.0 * s * np.abs(s))[:, None] * n
        g = np.zeros_like(x)
        for k in range(3):
            np.add.at(g, tris[:, k], gf)
        if not hess:
            return e, g, None
        hf = (c * np.abs(s) / (9.0 * h))[:, None, None] * np.einsum("ti,tj->tij", n, n)
        return e, g, hf

    # -------------------------------------------------------------- contacts
    def _lag_friction(self, Xall):
        """Lagged friction data at the start of the step: per active pair the normal force, the tangent basis and weights."""
        dhat = self.p.contact.dhat
        self._fric = []
        for kind, idx, typ, ob in self._pairs(Xall, margin=dhat + self.p.contact.xi_self):
            xi, kap, mu = self._cparams(typ, ob)
            kind, idx, w, d = self._resolve(kind, idx, ob, Xall)
            r = w @ Xall[idx]
            if d - xi >= dhat or mu <= 0.0:
                continue
            lam = -kap * barrier(d - xi, dhat)[1] * self._mollifier(kind, idx, Xall)[0]
            nrm = r / d
            a = np.array([1.0, 0.0, 0.0]) if abs(nrm[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            t1 = np.cross(nrm, a)
            t1 /= np.linalg.norm(t1)
            T = np.stack([t1, np.cross(nrm, t1)], axis=1)
            self._fric.append((idx, w, T, mu * lam))

    def _contact_terms(self, Xall, Xall_n, h, hess=True):
        """Barrier + friction energy, gradient (all vertices) and the local Hessians [(idx, 12x12)]."""
        c = self.p.contact
        e = 0.0
        g = np.zeros_like(Xall)
        Hl = []
        n_act = 0
        for kind, idx, typ, ob in self._pairs(Xall, margin=c.dhat + c.xi_self):
            xi, kap, mu = self._cparams(typ, ob)
            kind, idx, w, d = self._resolve(kind, idx, ob, Xall)
            r = w @ Xall[idx]
            s = d - xi
            if s >= c.dhat:
                continue
            if s <= 0.0:
                return math.inf, None, None, 0
            b, b1, b2 = barrier(s, c.dhat)
            mol, dm, dcm = self._mollifier(kind, idx, Xall)
            n_act += 1
            u = r / d
            e += mol * kap * b
            gw = np.outer(w, u)
            g[idx] += mol * kap * b1 * gw
            if dm != 0.0:
                g[idx] += kap * b * dm * dcm
            if hess:
                J = gw.ravel()
                Hl.append((idx, mol * kap * b2 * np.outer(J, J)))
        eps = c.eps_v * h
        for idx, w, T, ml in self._fric:
            du = T.T @ (w @ (Xall[idx] - Xall_n[idx]))
            y = float(np.linalg.norm(du))
            if y < eps:
                f0 = -y ** 3 / (3 * eps ** 2) + y ** 2 / eps + eps / 3.0
                f1y = 2.0 / eps - y / eps ** 2                       # f1(y) / y
                f1p = 2.0 / eps - 2.0 * y / eps ** 2                 # f1'(y)
            else:
                f0, f1y, f1p = y, 1.0 / y, 0.0
            e += ml * f0
            gt = ml * f1y * du                                       # gradient in the tangent plane
            g[idx] += np.outer(w, T @ gt)
            if hess:
                uh = du / y if y > 0 else np.zeros(2)
                Ht = ml * (f1p * np.outer(uh, uh) + f1y * (np.eye(2) - np.outer(uh, uh)))
                H3 = T @ Ht @ T.T
                Hl.append((idx, np.kron(np.outer(w, w), H3)))
        return e, g, Hl, n_act

    # -------------------------------------------------------------- total incremental potential
    def _energy(self, x, XO, x_n, XO_n, xt, h, hess=True):
        m = self.m
        Xall = self._all_positions(x, XO)
        Xall_n = self._all_positions(x_n, XO_n)
        ec, gc, Hl, n_act = self._contact_terms(Xall, Xall_n, h, hess)
        if not np.isfinite(ec):
            return math.inf, None, None
        dx = x - xt
        e = 0.5 / h ** 2 * np.sum(m[:, None] * dx * dx) - np.sum(m[:, None] * self.g[None, :] * x)
        g = m[:, None] * dx / h ** 2 - m[:, None] * self.g[None, :]
        e += 0.5 * np.einsum("id,id->", x, self.Qs @ x)
        g += self.Qs @ x
        if hess:
            em, gm, Hm = self._membrane(x)
        else:
            em, gm = self._membrane(x, hess=False)
        e += em
        g += gm
        ed, gd, Hd = self._drag_terms(x, x_n, h, hess)
        e += ed + ec
        g += gd
        gall = gc.copy()
        gall[: self.n] += g
        self.n_active = n_act
        if not hess:
            return e, gall, None
        nA = len(Xall)
        rows, cols, vals = [], [], []
        # inertia, bending
        D = 3 * nA
        Qc = self.Qs.tocoo()
        for k in range(3):
            rows.append(3 * Qc.row + k)
            cols.append(3 * Qc.col + k)
            vals.append(Qc.data)
        dm = np.repeat(m / h ** 2, 3)
        rows.append(np.arange(3 * self.n))
        cols.append(np.arange(3 * self.n))
        vals.append(dm)
        tris = self.mesh.tris
        dof = (3 * tris[:, :, None] + np.arange(3)).reshape(-1, 9)
        rows.append(np.repeat(dof, 9, axis=1).ravel())
        cols.append(np.tile(dof, (1, 9)).ravel())
        vals.append(Hm.ravel())
        if Hd is not None:
            for a in range(3):
                for b in range(3):
                    da = (3 * tris[:, a, None] + np.arange(3))
                    db = (3 * tris[:, b, None] + np.arange(3))
                    rows.append(np.repeat(da, 3, axis=1).ravel())
                    cols.append(np.tile(db, (1, 3)).ravel())
                    vals.append(Hd.ravel())
        for idx, Hloc in Hl:
            d = (3 * idx[:, None] + np.arange(3)).ravel()
            rows.append(np.repeat(d, 12))
            cols.append(np.tile(d, 12))
            vals.append(Hloc.ravel())
        H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(D, D))
        return e, gall, H

    # -------------------------------------------------------------- CCD over all pairs
    def _ccd(self, Xall, Pall):
        alpha = 1.0
        for kind, idx, typ, ob in self._pairs(Xall, Xall + Pall, margin=self.p.contact.xi_self):
            xi = self._cparams(typ, ob)[0]
            if kind == 3:
                alpha = min(alpha, self._accd_convex(idx[0], ob, Xall, Pall, xi, alpha))
                continue
            t = accd(kind, Xall[idx], Pall[idx], xi, tmax=alpha)
            alpha = min(alpha, t)
        return alpha

    def _accd_convex(self, i, ob, X, P, xi, tmax, s=0.1):
        """Additive CCD of point i against the moving convex obstacle ob (bound |P_i| + max |P_vertex|)."""
        off = self._layout()[0][ob]
        o = self.obstacles[ob]
        lp = float(np.linalg.norm(P[i])) + float(np.max(np.linalg.norm(P[off: off + len(o.V)], axis=1)))
        if lp <= 0.0:
            return tmax

        def dist(tt):
            return min(distance(0, np.array([X[i] + tt * P[i]] + [X[t_ + off] + tt * P[t_ + off] for t_ in tri])) for tri in o.tris)

        d = dist(0.0)
        g = s * (d - xi)
        t = 0.0
        tl = (1.0 - s) * (d - xi) / lp
        for _ in range(100000):
            d = dist(t + tl)
            if t > 0.0 and d - xi < g:
                break
            t += tl
            if t >= tmax:
                return tmax
            tl = 0.9 * (d - xi) / lp
        return t

    # -------------------------------------------------------------- one step
    def step(self, h: float | None = None, obstacle_targets: list | None = None, ref_points: list | None = None) -> StepInfo:
        """One implicit Euler step of ``h``. ``obstacle_targets``: vertex positions (k_i, 3) of each obstacle at the end of the
        step (default: unchanged). ``ref_points``: points about which the obstacle moments are given."""
        sp_ = self.p.solver
        h = sp_.h if h is None else float(h)
        n = self.n
        x_n, v_n = self.x.copy(), self.v.copy()
        v_n[self.fixed] = 0.0                    # clamped nodes stay where they are
        fd = np.repeat(self.fixed, 3)
        Dfree = sp.diags((~fd).astype(float))
        XO_n = [o.V.copy() for o in self.obstacles]
        XO_t = [np.asarray(t, float).copy() for t in obstacle_targets] if obstacle_targets is not None else [V.copy() for V in XO_n]
        XO = [V.copy() for V in XO_n]
        # implicit Euler or variable-step BDF2 (see cpp/cloth/src/cloth.cpp, Engine::step): x_hat, x_tilde, h_eff
        hist = self.hist
        bdf2 = self.p.solver.integrator == "bdf2" and hist is not None and h / hist[3] <= 2.0 + 1e-12
        if bdf2:
            xp, vp, XOp, hp = hist
            w = h / hp
            heff = (1.0 + w) / (1.0 + 2.0 * w) * h
            ca, cb = (1.0 + w) * (1.0 + w) / (1.0 + 2.0 * w), w * w / (1.0 + 2.0 * w)
            vp = vp.copy()
            vp[self.fixed] = 0.0
            x_hat = ca * x_n - cb * xp
            xt = x_hat + heff * (ca * v_n - cb * vp)
            XO_hat = [ca * V - cb * Vp for V, Vp in zip(XO_n, XOp)]
        else:
            heff, x_hat, XO_hat = h, x_n, XO_n
            xt = x_n + h * v_n
        info_bdf2 = bdf2
        Xall_n = self._all_positions(x_n, XO_n)
        self._lag_friction(Xall_n)
        self._drag_setup(x_n)
        # predictor: inertial motion and the obstacles' motion, as far as the CCD allows
        x = x_n.copy()
        P0 = np.vstack([h * v_n] + [t - V for t, V in zip(XO_t, XO)]) if XO else h * v_n
        a0 = self._ccd(Xall_n, P0)
        x = x + a0 * h * v_n
        XO = [V + a0 * (t - V) for t, V in zip(XO_t, XO)]
        info = StepInfo()
        info.alpha_min = a0
        n_short = 0
        for it in range(sp_.max_newton):
            e, g, H = self._energy(x, XO, x_hat, XO_hat, xt, heff)
            dxo = np.concatenate([(t - V).ravel() for t, V in zip(XO_t, XO)]) if XO else np.zeros(0)
            arrived = not XO or np.max(np.abs(dxo)) == 0.0
            Hcc = H[:3 * n, :3 * n].tocsc()
            g[:n][self.fixed] = 0.0
            if fd.any():                          # clamped nodes: identity rows and columns, zero step
                Hcc = (Dfree @ Hcc @ Dfree + sp.diags(fd.astype(float))).tocsc()
            rhs = -g[: n].ravel()
            if not arrived:
                rhs = rhs - H[:3 * n, 3 * n:] @ dxo
            rhs[fd] = 0.0
            lu = spla.splu(Hcc)
            p = lu.solve(rhs).reshape(n, 3)
            self._lu, self._H = lu, H
            res = float(np.max(np.abs(p))) / h
            gmax = float(np.max(np.linalg.norm(g[:n], axis=1)))
            info.newton = it
            info.residual = res
            info.force_residual = gmax
            if arrived and res < sp_.tol_v and gmax < self.tol_f:
                info.converged = True
                break
            Pall = np.vstack([p] + [(t - V) for t, V in zip(XO_t, XO)]) if XO else p
            Xall = self._all_positions(x, XO)
            alpha = self._ccd(Xall, Pall)
            info.alpha_min = min(info.alpha_min, alpha)
            # the prescribed obstacle motion is blocked (it would push the cloth through something): the CCD step stays short
            # while the obstacles have not arrived; give up (the caller cuts the step)
            n_short = n_short + 1 if (not arrived and alpha < 0.05) else 0
            if not arrived and (alpha < 1e-6 or n_short >= 3):
                info.blocked = True
                break
            if arrived:
                gp = float(g[:n].ravel() @ p.ravel())
                ok = True
                while True:
                    e1 = self._energy(x + alpha * p, XO, x_hat, XO_hat, xt, heff, hess=False)[0]
                    if e1 <= e + 1e-4 * alpha * gp:
                        break
                    if alpha < 1e-12:
                        ok = False
                        break
                    alpha *= 0.5
                # no decrease of the incremental potential is resolvable any more (the line search fails, or the decrease it
                # finds is at the round-off of the potential): converged at round-off when the Newton step is within tolerance
                if res < sp_.tol_v and (not ok or e - e1 <= 1e-12 * abs(e)):
                    info.converged = info.roundoff = True
                    break
            x = x + alpha * p
            XO = [V + alpha * (t - V) for t, V in zip(XO_t, XO)]
            if not arrived and alpha == 1.0:
                XO = [t.copy() for t in XO_t]
        # energy books (see the C++ engine): drag, frictional slip, work of the moving obstacles; the rest is numerical
        info.bdf2 = info_bdf2
        info.E_start = self._system_energy(x_n, v_n, XO_n)
        v_new = (x - x_hat) / heff
        gd, gf, gb = self._work_parts(x, XO, x_hat, XO_hat, heff)
        Xe, Xs = self._all_positions(x, XO), self._all_positions(x_n, XO_n)
        info.W_drag = -float(np.sum(gd * (x - x_n)))
        info.W_slip = -float(np.sum(gf * (Xe - Xs)))
        gb0 = self._work_parts(x_n, XO_n, x_n, XO_n, h)[2]       # barrier at the start: trapezoidal rule for the obstacles' work
        info.W_obst = float(np.sum((0.5 * (gb0[n:] + gb[n:]) + gf[n:]) * (Xe[n:] - Xs[n:])))
        self.hist = (x_n.copy(), v_n.copy(), [V.copy() for V in XO_n], h)
        self.v = v_new
        self.x = x
        for o, V in zip(self.obstacles, XO):
            o.V = V
        self.t += h
        # force of the cloth on each obstacle (minus the contact gradient on its vertices) and its moment
        _, g_end, _ = self._energy(x, XO, x_hat, XO_hat, xt, heff, hess=False)
        offs, _ = self._layout()
        for k, (o, off) in enumerate(zip(self.obstacles, offs)):
            F = -g_end[off: off + len(o.V)]
            info.obstacle_force.append(F.sum(axis=0))
            c = o.V.mean(axis=0) if ref_points is None else np.asarray(ref_points[k], float)
            info.obstacle_moment.append(np.cross(o.V - c, F).sum(axis=0))
        info.n_contacts = self.n_active
        info.E_end = self._system_energy(self.x, self.v, XO)
        self.last = info
        return info

    def condensed_tangent(self, ks) -> np.ndarray:
        """(3m, 3m) joint stiffness ``S`` of the forces of the cloth on the obstacles ``ks`` against rigid translations ``t_k`` of
        each, the cloth in equilibrium of the step (Schur complement of the last Newton Hessian): ``F(t) ~ F* - S (t - t*)``."""
        ks = [int(k) for k in np.atleast_1d(ks)]
        offs, _ = self._layout()
        n3 = 3 * self.n
        H = self._H
        rows, cols = [], []
        for a, k in enumerate(ks):
            for i in range(len(self.obstacles[k].V)):
                rows.append(3 * (offs[k] + i) + np.arange(3))
                cols.append(3 * a + np.arange(3))
        Tm = sp.csr_matrix((np.ones(sum(len(r) for r in rows)), (np.concatenate(rows), np.concatenate(cols))), shape=(H.shape[0], 3 * len(ks)))
        Koo = (Tm.T @ H @ Tm).toarray()
        Kco = (H[:n3] @ Tm).toarray()
        Kco[np.repeat(self.fixed, 3)] = 0.0
        return Koo - Kco.T @ self._lu.solve(Kco)

    def _system_energy(self, x, v, XO) -> float:
        """Kinetic + gravity + membrane + bending + contact barrier."""
        c = self.p.contact
        Xall = self._all_positions(x, XO)
        e = 0.5 * float(np.sum(self.m[:, None] * v * v)) - float(np.sum(self.m[:, None] * self.g[None, :] * x))
        e += float(self._membrane(x, grad=False)) + 0.5 * float(np.einsum("id,id->", x, self.Qs @ x))
        for kind, idx, typ, ob in self._pairs(Xall, margin=c.dhat + c.xi_self):
            xi, kap, _ = self._cparams(typ, ob)
            kind, idx, _, d_ = self._resolve(kind, idx, ob, Xall)
            s_ = d_ - xi
            if 0.0 < s_ < c.dhat:
                e += self._mollifier(kind, idx, Xall)[0] * kap * barrier(s_, c.dhat)[0]
        return e

    def _work_parts(self, x, XO, x_hat, XO_hat, heff):
        """Gradients of the drag dissipation (cloth), the friction potential and the barrier (all vertices) at x."""
        c = self.p.contact
        Xall, Xhat = self._all_positions(x, XO), self._all_positions(x_hat, XO_hat)
        gf, gb = np.zeros_like(Xall), np.zeros_like(Xall)
        for kind, idx, typ, ob in self._pairs(Xall, margin=c.dhat + c.xi_self):
            xi, kap, _ = self._cparams(typ, ob)
            kind, idx, w, d = self._resolve(kind, idx, ob, Xall)
            r = w @ Xall[idx]
            if 0.0 < d - xi < c.dhat:
                b, b1, _ = barrier(d - xi, c.dhat)
                mol, dm, dcm = self._mollifier(kind, idx, Xall)
                gb[idx] += mol * kap * b1 * np.outer(w, r / d)
                if dm != 0.0:
                    gb[idx] += kap * b * dm * dcm
        eps = c.eps_v * heff
        for idx, w, T, ml in self._fric:
            du = T.T @ (w @ (Xall[idx] - Xhat[idx]))
            y = float(np.linalg.norm(du))
            f1y = 2.0 / eps - y / eps ** 2 if y < eps else 1.0 / y
            gf[idx] += np.outer(w, T @ (ml * f1y * du))
        _, gd, _ = self._drag_terms(x, x_hat, heff, hess=False)
        return gd, gf, gb

    # -------------------------------------------------------------- diagnostics
    def energies(self) -> dict:
        x, v, m = self.x, self.v, self.m
        return dict(kinetic=0.5 * float(np.sum(m[:, None] * v * v)), gravity=-float(np.sum(m[:, None] * self.g[None, :] * x)),
                    membrane=float(self._membrane(x, grad=False)), bending=0.5 * float(np.einsum("id,id->", x, self.Qs @ x)))
