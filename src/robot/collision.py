"""Collision geometry and narrow phase for the rigid-contact time stepping of Phase 3 (:mod:`src.robot.nonsmooth`).

Primitive shapes (all convex): ``sphere`` (radius), ``capsule`` (segment along the local ``z`` axis of half length
``half``, radius), ``box`` (half extents) and ``plane`` (the half space ``z <= 0`` of its local frame, outward
normal ``+z``: a table or an inclined plane; static only). A :class:`Geom` is a shape with its pose in the frame of
its owner (a tree body of the arm, a free rigid body or the world).

The narrow phase returns, for a pair ``(A, B)``, contact points with

* ``p``: world point midway between the two surfaces,
* ``n``: unit normal from ``A`` to ``B`` (the direction in which ``B`` may move away from ``A``),
* ``g``: signed gap along ``n`` (negative: penetration),

for every candidate with ``g <= margin``; the activation of a contact (will it close within the step) is decided by
the time stepper from the gap and the predicted normal velocity. Pairs and methods:

* plane-sphere, plane-capsule (both end spheres), plane-box (the eight corners): exact;
* sphere-sphere, sphere-capsule, capsule-capsule (closest points of the segments, Ericson, *Real-Time Collision
  Detection*, 2005, sec. 5.1.9; for near-parallel segments also the end points, so a capsule lying on another has a
  two-point manifold): exact;
* sphere-box, capsule-box: signed distance of the segment to the box (the signed distance of a convex set is convex,
  so its minimum along the segment is found by golden-section search), plus the segment end points: exact to the
  search tolerance (1e-9 of the segment);
* hull (a convex mesh as its core, the faces offset inward by ``delta``, swept by a sphere of radius ``delta``:
  the mesh with its edges and corners rounded by ``delta``): plane-hull from the core vertices (all within the
  margin, reduced to at most four spread points); hull against sphere, capsule, box or hull by the GJK distance of
  the cores minus the radii (:mod:`src.robot.gjk`), one point per pair and step; overlapping cores (penetration
  deeper than the radii) by the separating axis of least overlap among the face normals;
* box-box: separating-axis test on the 15 axes, then the contact manifold by clipping the incident face against the
  side planes of the reference face (Sutherland-Hodgman), or for an edge-edge axis the closest points of the two
  edges; the method of ODE's ``dBoxBox`` and of D. Gregorius, "Robust contact creation for physics simulations",
  GDC 2015. Face axes are preferred over edge axes unless an edge axis separates more by ``EDGE_BIAS``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

USE_COMPILED = True  # box-box by the compiled path (src/robot/gjk.box_box_nb); False: the Python reference below
EDGE_BIAS = 1e-5     # [m] an edge-edge axis is taken only if it separates this much more than the best face axis
_GOLD = 0.5 * (np.sqrt(5.0) - 1.0)


@dataclass
class Geom:
    """A convex primitive fixed to an owner frame. ``kind``: ``sphere``, ``capsule``, ``box``, ``plane``;
    ``size``: radius (sphere), ``(half length, radius)`` (capsule), half extents (box), unused (plane);
    ``R``, ``p``: pose of the geom in its owner's frame; ``material``: key of the pair table of the world
    (friction and restitution are properties of the pair)."""

    kind: str
    size: tuple = ()
    R: np.ndarray = field(default_factory=lambda: np.eye(3))
    p: np.ndarray = field(default_factory=lambda: np.zeros(3))
    material: str = "default"
    name: str = ""
    verts: np.ndarray | None = None     # hull: core vertices in the geom frame (size = (delta,))
    normals: np.ndarray | None = None   # hull: unit face normals of the core (geom frame), for the overlap fallback

    def __post_init__(self) -> None:
        self.R = np.asarray(self.R, float).reshape(3, 3).copy()
        self.p = np.asarray(self.p, float).reshape(3).copy()
        self.size = tuple(float(s) for s in np.atleast_1d(self.size))
        if self.kind not in ("sphere", "capsule", "box", "plane", "hull"):
            raise ValueError(self.kind)
        if self.kind == "hull":
            self.verts = np.ascontiguousarray(self.verts, float)
            self.normals = np.ascontiguousarray(self.normals, float)
            lo, hi = self.verts.min(axis=0), self.verts.max(axis=0)   # box of the core (geom frame), for rejection
            self.box_c, self.box_h = 0.5 * (lo + hi), 0.5 * (hi - lo) + self.size[0]

    @property
    def bound(self) -> float:
        """Radius of a sphere about the geom origin that contains it (inf for a plane)."""
        if self.kind == "sphere":
            return self.size[0]
        if self.kind == "capsule":
            return self.size[0] + self.size[1]
        if self.kind == "box":
            return float(np.linalg.norm(self.size))
        if self.kind == "hull":
            return float(np.linalg.norm(self.verts, axis=1).max()) + self.size[0]
        return np.inf


@dataclass
class Contact:
    p: np.ndarray
    n: np.ndarray
    g: float
    feature: int = 0


# ----------------------------------------------------------------------------- helpers
def closest_segment_segment(p1, q1, p2, q2):
    """Closest points ``c1 = p1 + s (q1 - p1)``, ``c2 = p2 + t (q2 - p2)`` of two segments (Ericson 5.1.9)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    eps = 1e-18
    if a <= eps and e <= eps:
        return p1, p2, 0.0, 0.0
    if a <= eps:
        s, t = 0.0, np.clip(f / e, 0.0, 1.0)
    else:
        c = d1 @ r
        if e <= eps:
            t, s = 0.0, np.clip(-c / a, 0.0, 1.0)
        else:
            b = d1 @ d2
            den = a * e - b * b
            s = np.clip((b * f - c * e) / den, 0.0, 1.0) if den > eps * a * e else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t, s = 0.0, np.clip(-c / a, 0.0, 1.0)
            elif t > 1.0:
                t, s = 1.0, np.clip((b - c) / a, 0.0, 1.0)
    return p1 + s * d1, p2 + t * d2, float(s), float(t)


def point_box(x, c, R, h):
    """Signed distance of the world point ``x`` to the box ``(c, R, h)``, the closest surface point and the outward
    unit normal there (inside: the nearest face)."""
    q = R.T @ (x - c)
    out = np.abs(q) - h
    if np.any(out > 0.0):
        qc = np.clip(q, -h, h)
        d = q - qc
        dist = float(np.linalg.norm(d))
        return dist, c + R @ qc, R @ (d / dist)
    k = int(np.argmax(out))
    s = 1.0 if q[k] >= 0.0 else -1.0
    qc = q.copy()
    qc[k] = s * h[k]
    nl = np.zeros(3)
    nl[k] = s
    return float(out[k]), c + R @ qc, R @ nl


def _capsule_ends(R, p, size):
    a = R[:, 2] * size[0]
    return p - a, p + a


def box_corners(c, R, h) -> np.ndarray:
    s = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    return c + (s * h) @ R.T


# ----------------------------------------------------------------------------- pair functions (world poses)
def plane_sphere(Rp, pp, c, r, margin):
    n = Rp[:, 2]
    d = float(n @ (c - pp)) - r
    if d > margin:
        return []
    return [Contact(c - n * (r + 0.5 * d), n.copy(), d)]


def plane_capsule(Rp, pp, Rc, pc, size, margin):
    out = []
    for k, e in enumerate(_capsule_ends(Rc, pc, size)):
        for ct in plane_sphere(Rp, pp, e, size[1], margin):
            ct.feature = k
            out.append(ct)
    return out


def plane_box(Rp, pp, c, R, h, margin):
    n = Rp[:, 2]
    V = box_corners(c, R, h)
    d = (V - pp) @ n
    return [Contact(V[k] - 0.5 * d[k] * n, n.copy(), float(d[k]), k) for k in np.nonzero(d <= margin)[0]]


def sphere_sphere(c1, r1, c2, r2, margin):
    d = c2 - c1
    L = float(np.linalg.norm(d))
    g = L - r1 - r2
    if g > margin:
        return []
    n = d / L if L > 1e-15 else np.array([0.0, 0.0, 1.0])
    return [Contact(c1 + n * (r1 + 0.5 * g), n, g)]


def sphere_capsule(c, r, Rc, pc, size, margin, flip=False):
    a, b = _capsule_ends(Rc, pc, size)
    ab = b - a
    t = np.clip((c - a) @ ab / max(ab @ ab, 1e-30), 0.0, 1.0)
    x = a + t * ab
    out = sphere_sphere(c, r, x, size[1], margin)
    if flip:
        for ct in out:
            ct.n = -ct.n
    return out


def capsule_capsule(R1, p1, s1, R2, p2, s2, margin):
    a1, b1 = _capsule_ends(R1, p1, s1)
    a2, b2 = _capsule_ends(R2, p2, s2)
    r1, r2 = s1[1], s2[1]
    c1, c2, _, _ = closest_segment_segment(a1, b1, a2, b2)
    out = sphere_sphere(c1, r1, c2, r2, margin)
    u1, u2 = R1[:, 2], R2[:, 2]
    if out and abs(u1 @ u2) > 1.0 - 1e-6:   # near parallel: the overlap's end points as a two-point manifold
        for k, e in enumerate((a1, b1)):
            t = np.clip((e - a2) @ (b2 - a2) / max((b2 - a2) @ (b2 - a2), 1e-30), 0.0, 1.0)
            for ct in sphere_sphere(e, r1, a2 + t * (b2 - a2), r2, margin):
                if np.linalg.norm(ct.p - out[0].p) > 1e-6:
                    ct.feature = 1 + k
                    out.append(ct)
    return out


def sphere_box(c, r, cb, Rb, hb, margin, flip=False):
    """Sphere ``A`` and box ``B`` (``flip``: box ``A``, sphere ``B``)."""
    d, xs, nb = point_box(c, cb, Rb, hb)
    g = d - r
    if g > margin:
        return []
    n = -nb      # from the sphere to the box
    ct = Contact(xs + nb * (0.5 * g), n, g)
    if flip:
        ct.n = -ct.n
    return [ct]


def capsule_box(Rc, pc, size, cb, Rb, hb, margin, flip=False):
    """Capsule ``A`` and box ``B``: minimum of the signed distance along the segment (golden section; convex), plus the
    end points (a capsule lying on a face gets two points)."""
    a, b = _capsule_ends(Rc, pc, size)
    r = size[1]
    f = lambda t: point_box(a + t * (b - a), cb, Rb, hb)[0]
    lo, hi = 0.0, 1.0
    x1, x2 = hi - _GOLD * (hi - lo), lo + _GOLD * (hi - lo)
    f1, f2 = f(x1), f(x2)
    while hi - lo > 1e-9:
        if f1 <= f2:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - _GOLD * (hi - lo)
            f1 = f(x1)
        else:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + _GOLD * (hi - lo)
            f2 = f(x2)
    ts = [0.5 * (lo + hi), 0.0, 1.0]
    out = []
    for k, t in enumerate(ts):
        for ct in sphere_box(a + t * (b - a), r, cb, Rb, hb, margin):
            if all(np.linalg.norm(ct.p - o.p) > 1e-6 for o in out):
                ct.feature = k
                out.append(ct)
    if out and len(out) > 1:   # keep the end points only where the capsule lies along the face (same normal)
        out = [out[0]] + [o for o in out[1:] if o.n @ out[0].n > 1.0 - 1e-3]
    if flip:
        for ct in out:
            ct.n = -ct.n
    return out


def _clip(poly, n, d):
    """Sutherland-Hodgman: keep the part of the polygon with ``n . x <= d``."""
    out = []
    m = len(poly)
    for i in range(m):
        P, Q = poly[i], poly[(i + 1) % m]
        dp, dq = n @ P - d, n @ Q - d
        if dp <= 0.0:
            out.append(P)
        if dp * dq < 0.0:
            out.append(P + (dp / (dp - dq)) * (Q - P))
    return out


def _face(c, R, h, k, s):
    """Centre, normal and the 4 corners (counter-clockwise about the normal) of face ``s e_k`` of a box."""
    i, j = (k + 1) % 3, (k + 2) % 3
    n = s * R[:, k]
    fc = c + n * h[k]
    ei, ej = R[:, i] * h[i], R[:, j] * h[j]
    return fc, n, [fc + ei + ej, fc - ei + ej, fc - ei - ej, fc + ei - ej]


def box_box(c1, R1, h1, c2, R2, h2, margin):
    d = c2 - c1
    best_face, best_s = None, -np.inf
    for box, (R, oR) in enumerate(((R1, R2), (R2, R1))):
        for k in range(3):
            a = R[:, k]
            rA = h1 @ np.abs(R1.T @ a)
            rB = h2 @ np.abs(R2.T @ a)
            s = abs(d @ a) - rA - rB
            if s > margin:
                return []
            if s > best_s + 1e-12:
                best_s, best_face = s, (box, k)
    best_edge, se = None, -np.inf
    for i in range(3):
        for j in range(3):
            a = np.cross(R1[:, i], R2[:, j])
            L = np.linalg.norm(a)
            if L < 1e-6:
                continue
            a = a / L
            s = abs(d @ a) - h1 @ np.abs(R1.T @ a) - h2 @ np.abs(R2.T @ a)
            if s > margin:
                return []
            if s > se:
                se, best_edge = s, (i, j, a)
    if best_edge is not None and se > best_s + EDGE_BIAS:
        i, j, a = best_edge
        n = a if d @ a > 0.0 else -a           # from box 1 to box 2
        e1 = c1 + sum((np.sign(n @ R1[:, k]) or 1.0) * h1[k] * R1[:, k] for k in range(3) if k != i)
        e2 = c2 - sum((np.sign(n @ R2[:, k]) or 1.0) * h2[k] * R2[:, k] for k in range(3) if k != j)
        p1, q1 = e1 - h1[i] * R1[:, i], e1 + h1[i] * R1[:, i]
        p2, q2 = e2 - h2[j] * R2[:, j], e2 + h2[j] * R2[:, j]
        x1, x2, _, _ = closest_segment_segment(p1, q1, p2, q2)
        return [Contact(0.5 * (x1 + x2), n, float(se), 100)]
    box, k = best_face
    if box == 0:
        cr, Rr, hr, ci, Ri, hi, sgn = c1, R1, h1, c2, R2, h2, 1.0
    else:
        cr, Rr, hr, ci, Ri, hi, sgn = c2, R2, h2, c1, R1, h1, -1.0
    dd = ci - cr
    s_ref = 1.0 if dd @ Rr[:, k] > 0.0 else -1.0
    fc, nr, _ = _face(cr, Rr, hr, k, s_ref)            # reference face, normal towards the incident box
    dots = Ri.T @ nr
    m = int(np.argmax(np.abs(dots)))
    _, _, poly = _face(ci, Ri, hi, m, -np.sign(dots[m]) or -1.0)
    for a in ((k + 1) % 3, (k + 2) % 3):
        for s in (1.0, -1.0):
            ax = s * Rr[:, a]
            poly = _clip(poly, ax, ax @ cr + hr[a])
            if not poly:
                return []
    out = []
    for q, P in enumerate(poly):
        g = float(nr @ (P - fc))
        if g <= margin:
            out.append(Contact(P - 0.5 * g * nr, sgn * nr, g, 10 * (box + 1) + q))
    return out


# ----------------------------------------------------------------------------- dispatch
def collide(gA: Geom, RA, pA, gB: Geom, RB, pB, margin: float) -> list[Contact]:
    """Contacts of geom ``gA`` at the world pose ``(RA, pA)`` of the geom and ``gB`` at ``(RB, pB)`` (normals from A to
    B). Planes may only be ``A``."""
    ka, kb = gA.kind, gB.kind
    if kb == "plane" and ka != "plane":
        out = collide(gB, RB, pB, gA, RA, pA, margin)
        for ct in out:
            ct.n = -ct.n
        return out
    if ka == "plane" and kb == "hull":
        return plane_hull(RA, pA, gB, RB, pB, margin)
    if ka == "hull" or kb == "hull":
        return hull_any(gA, RA, pA, gB, RB, pB, margin)
    if ka == "plane":
        if kb == "sphere":
            return plane_sphere(RA, pA, pB, gB.size[0], margin)
        if kb == "capsule":
            return plane_capsule(RA, pA, RB, pB, gB.size, margin)
        if kb == "box":
            return plane_box(RA, pA, pB, RB, np.asarray(gB.size), margin)
        return []
    if ka == "sphere":
        if kb == "sphere":
            return sphere_sphere(pA, gA.size[0], pB, gB.size[0], margin)
        if kb == "capsule":
            return sphere_capsule(pA, gA.size[0], RB, pB, gB.size, margin)
        return sphere_box(pA, gA.size[0], pB, RB, np.asarray(gB.size), margin)
    if ka == "capsule":
        if kb == "sphere":
            return sphere_capsule(pB, gB.size[0], RA, pA, gA.size, margin, flip=True)
        if kb == "capsule":
            return capsule_capsule(RA, pA, gA.size, RB, pB, gB.size, margin)
        return capsule_box(RA, pA, gA.size, pB, RB, np.asarray(gB.size), margin)
    # box
    if kb == "sphere":
        return sphere_box(pB, gB.size[0], pA, RA, np.asarray(gA.size), margin, flip=True)
    if kb == "capsule":
        return capsule_box(RB, pB, gB.size, pA, RA, np.asarray(gA.size), margin, flip=True)
    if USE_COMPILED:
        from .gjk import box_box_nb

        P, n, g, f = box_box_nb(pA, np.ascontiguousarray(RA), np.asarray(gA.size), pB, np.ascontiguousarray(RB),
                                np.asarray(gB.size), float(margin), EDGE_BIAS)
        return [Contact(P[k], n.copy(), float(g[k]), int(f[k])) for k in range(len(g))]
    return box_box(pA, RA, np.asarray(gA.size), pB, RB, np.asarray(gB.size), margin)


def _core(g: Geom, R, p):
    """World core points and sweep radius of a geom for GJK."""
    if g.kind == "hull":
        return g.verts @ R.T + p, g.size[0]
    if g.kind == "sphere":
        return p.reshape(1, 3).copy(), g.size[0]
    if g.kind == "capsule":
        a, b = _capsule_ends(R, p, g.size)
        return np.stack([a, b]), g.size[1]
    return box_corners(p, R, np.asarray(g.size)), 0.0


def _axes(g: Geom, R):
    if g.kind == "hull":
        return g.normals @ R.T
    if g.kind == "box":
        return R.T.copy()
    return np.zeros((0, 3))


def _box_of(g: Geom, R, p):
    """A box containing the geom (centre, rotation, half extents), or None for a sphere / capsule."""
    if g.kind == "hull":
        return p + R @ g.box_c, R, g.box_h
    if g.kind == "box":
        return p, R, np.asarray(g.size, float)
    return None


def hull_any(gA, RA, pA, gB, RB, pB, margin):
    from .gjk import boxes_separated, gjk, sat_fallback

    bA, bB = _box_of(gA, RA, pA), _box_of(gB, RB, pB)
    if bA is not None and bB is not None:   # exact rejection by the separating axes of the two containing boxes
        if boxes_separated(bA[0], np.ascontiguousarray(bA[1]), bA[2], bB[0], np.ascontiguousarray(bB[1]), bB[2],
                           float(margin)):
            return []

    VA, dA = _core(gA, RA, pA)
    VB, dB = _core(gB, RB, pB)
    dist, cA, cB, status = gjk(VA, VB)
    if status != 1 and dist > 1e-9:
        g = dist - dA - dB
        if g > margin:
            return []
        n = (cB - cA) / dist
        return [Contact(cA + n * (dA + 0.5 * g), n, float(g), 200)]
    axes = np.vstack([_axes(gA, RA), _axes(gB, RB), (pB - pA)[None, :] / max(np.linalg.norm(pB - pA), 1e-12)])
    o, n, x = sat_fallback(VA, VB, axes)
    return [Contact(x, n, float(-o - dA - dB), 201)]


def plane_hull(Rp, pp, g, R, p, margin):
    n = Rp[:, 2]
    V = g.verts @ R.T + p
    d = (V - pp) @ n - g.size[0]
    idx = np.nonzero(d <= margin)[0]
    if len(idx) > 4:   # reduce to four spread points: the deepest, the farthest from it, the farthest from that line,
        P = V[idx]     # and the farthest from the triangle's plane trace on the other side
        k0 = int(np.argmin(d[idx]))
        k1 = int(np.argmax(np.linalg.norm(P - P[k0], axis=1)))
        e = P[k1] - P[k0]
        e = e - (e @ n) * n
        e /= max(np.linalg.norm(e), 1e-15)
        side = np.cross(n, e)
        off = (P - P[k0]) @ side
        k2, k3 = int(np.argmax(off)), int(np.argmin(off))
        idx = idx[list(dict.fromkeys([k0, k1, k2, k3]))]
    return [Contact(V[k] - n * (g.size[0] + 0.5 * d[k]), n.copy(), float(d[k]), int(k)) for k in idx]


def hull_core(vertices, delta: float):
    """Core of the convex hull of ``vertices`` for the sweep radius ``delta``: the hull's face planes moved inward by
    ``delta`` (halfspace intersection), its vertices and unit face normals; the sphere-swept core is the hull with its
    edges and corners rounded by ``delta``."""
    from scipy.spatial import ConvexHull, HalfspaceIntersection

    V = np.asarray(vertices, float)
    H = ConvexHull(V)
    eq = H.equations.copy()             # n . x + c <= 0 inside, |n| = 1
    eq[:, 3] += delta
    c = V.mean(axis=0)
    hs = HalfspaceIntersection(eq, c)
    C = ConvexHull(hs.intersections)
    Vc = hs.intersections[C.vertices]
    nrm = np.unique(np.round(C.equations[:, :3], 9), axis=0)
    return Vc, nrm


def tangent_basis(n) -> tuple[np.ndarray, np.ndarray]:
    """Two unit tangents ``(t1, t2)`` with ``(n, t1, t2)`` right-handed (a deterministic function of ``n``)."""
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.6 else np.array([0.0, 1.0, 0.0])
    t1 = a - (a @ n) * n
    t1 /= np.sqrt(t1 @ t1)
    return t1, np.array([n[1] * t1[2] - n[2] * t1[1], n[2] * t1[0] - n[0] * t1[2], n[0] * t1[1] - n[1] * t1[0]])
