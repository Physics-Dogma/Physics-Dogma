"""MuJoCo 3.16's convex collision of a mesh geom with a 2D flex element, ported (Python reference of ``cpp/cloth_mj/src/ccd.hpp``).

MuJoCo collides a mesh geom with a flex triangle in ``mjc_GeomElem`` (engine_collision_flex.c) through its general convex path
``mjc_ConvexElem`` -> ``mjc_penetration`` -> ``mjc_ccd`` (engine_collision_gjk.c: native GJK with the ``gjkIntersect`` fallback,
then EPA on the polytope built from GJK's simplex). The mesh is its convex hull (support point: the hull vertex of largest
projection, ``mjc_meshSupport``); the element is the triangle inflated by the flex radius (``mjc_flexSupport``: the triangle vertex
of largest projection plus radius times the unit direction). One contact per pair (``mjc_ConvexElem`` asks for one), at the
midpoint of the two witness points, normal from the geom to the element, ``dist = margin + `` the (negative) witness distance;
``mjc_fixNormal`` does nothing for a mesh and a flex element. Defaults ``ccd_iterations`` 35, ``ccd_tolerance`` 1e-6.

The functions keep MuJoCo's names, branches, constants and order of floating-point operations, so that a pair gives MuJoCo's
contact to round-off (tests/test_cloth_mj_vs_mujoco.py) and the C++ engine gives this module's (tests/test_cloth_mj.py).
Differences without effect on the result: the hull vertices are searched exhaustively (MuJoCo's ``mjc_meshSupport``; meshes of
10 vertices or more use ``mjc_hillclimbSupport`` on the hull graph in MuJoCo, which ends at the same vertex: on a convex hull a
local maximum of the projection is the global one, only exact ties may be broken differently); vertices in double in the geom
frame (MuJoCo: float32 in the mesh's inertial frame); the sphere / capsule shrinking, distance queries and multi-contact paths
are not ported (not reachable for this pair).

MuJoCo is Copyright 2021-2026 DeepMind Technologies Limited, Apache License 2.0; this module is a derivative of its
engine_collision_gjk.c and engine_collision_convex.c.
"""

from __future__ import annotations

import math

mjMINVAL = 1e-15
mjMAXVAL = 1e10
mjMINVAL2 = mjMINVAL * mjMINVAL
mjMAXVAL2 = mjMAXVAL * mjMAXVAL
mjMINDIST2 = mjMINDIST3 = mjMINDIST4 = mjMINVAL2
mjMINEPATOL = mjMINVAL
mjMAX_LIMIT = 1.7976931348623157e308
FLT_MAX = 3.4028234663852886e38

(mjEPA_NOCONTACT, mjEPA_SUCCESS, mjEPA_P2_INVALID_FACES, mjEPA_P2_NONCONVEX, mjEPA_P2_ORIGIN_ON_FACE, mjEPA_P3_BAD_NORMAL,
 mjEPA_P3_INVALID_V4, mjEPA_P3_INVALID_V5, mjEPA_P3_MISSING_ORIGIN, mjEPA_P3_ORIGIN_ON_FACE, mjEPA_P4_MISSING_ORIGIN) = range(-1, 10)


# ------------------------------------------------------------------------------------------------ vector utils (MuJoCo's order)
def add3(a, b):
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]


def sub3(a, b):
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def dot3(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def norm3(v):
    return math.sqrt(dot3(v, v))


def scl3(v, s):
    return [s * v[0], s * v[1], s * v[2]]


def cross3(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def det3(v1, v2, v3):
    return (v1[0] * (v2[1] * v3[2] - v2[2] * v3[1]) + v1[1] * (v2[2] * v3[0] - v2[0] * v3[2])
            + v1[2] * (v2[0] * v3[1] - v2[1] * v3[0]))


def mul_mat_vec3(m, v):
    return [m[0] * v[0] + m[1] * v[1] + m[2] * v[2], m[3] * v[0] + m[4] * v[1] + m[5] * v[2], m[6] * v[0] + m[7] * v[1] + m[8] * v[2]]


def lincomb(coef, n, vs):
    if n == 0:
        return [0.0, 0.0, 0.0]
    if n == 1:
        v1 = vs[0]
        return [coef[0] * v1[0], coef[0] * v1[1], coef[0] * v1[2]]
    if n == 2:
        v1, v2 = vs[0], vs[1]
        return [coef[0] * v1[0] + coef[1] * v2[0], coef[0] * v1[1] + coef[1] * v2[1], coef[0] * v1[2] + coef[1] * v2[2]]
    if n == 3:
        v1, v2, v3 = vs[0], vs[1], vs[2]
        return [coef[0] * v1[0] + coef[1] * v2[0] + coef[2] * v3[0], coef[0] * v1[1] + coef[1] * v2[1] + coef[2] * v3[1],
                coef[0] * v1[2] + coef[1] * v2[2] + coef[2] * v3[2]]
    v1, v2, v3, v4 = vs[0], vs[1], vs[2], vs[3]
    return [coef[0] * v1[0] + coef[1] * v2[0] + coef[2] * v3[0] + coef[3] * v4[0],
            coef[0] * v1[1] + coef[1] * v2[1] + coef[2] * v3[1] + coef[3] * v4[1],
            coef[0] * v1[2] + coef[1] * v2[2] + coef[2] * v3[2] + coef[3] * v4[2]]


# ------------------------------------------------------------------------------------------------ objects
class _Mesh:
    """obj1: hull vertices (geom frame), geom position and row-major rotation, margin."""

    is_mesh = True

    def __init__(self, verts, pos, mat, margin):
        self.v = verts
        self.pos = pos
        self.mat = mat
        self.margin = margin
        self.vertindex = -1


class _Elem:
    """obj2: triangle vertices, radius, margin, element AABB centre."""

    is_mesh = False

    def __init__(self, tv, radius, margin):
        self.tv = tv
        self.radius = radius
        self.margin = margin
        self.vertindex = -1
        self.center = [0.5 * (max(t[k] for t in tv) + min(t[k] for t in tv)) for k in range(3)]


def mesh_support(obj: _Mesh, d):
    m = obj.mat
    ld = [m[0] * d[0] + m[3] * d[1] + m[6] * d[2], m[1] * d[0] + m[4] * d[1] + m[7] * d[2], m[2] * d[0] + m[5] * d[1] + m[8] * d[2]]
    mx = -FLT_MAX
    imax = 0
    V = obj.v
    if obj.vertindex >= 0:
        imax = obj.vertindex
        p = V[imax]
        mx = ld[0] * p[0] + ld[1] * p[1] + ld[2] * p[2]
    for i, p in enumerate(V):
        vdot = ld[0] * p[0] + ld[1] * p[1] + ld[2] * p[2]
        if vdot > mx:
            mx = vdot
            imax = i
    obj.vertindex = imax
    p = V[imax]
    r = [m[0] * p[0] + m[1] * p[1] + m[2] * p[2], m[3] * p[0] + m[4] * p[1] + m[5] * p[2], m[6] * p[0] + m[7] * p[1] + m[8] * p[2]]
    return [r[0] + obj.pos[0], r[1] + obj.pos[1], r[2] + obj.pos[2]]


def flex_support(obj: _Elem, d):
    res = list(obj.tv[0])
    best = dot3(res, d)
    for i in (1, 2):
        dt = dot3(obj.tv[i], d)
        if dt > best:
            best = dt
            res = list(obj.tv[i])
    s = obj.radius + 0.5 * obj.margin
    return [res[0] + d[0] * s, res[1] + d[1] * s, res[2] + d[2] * s]


def _obj_support(obj, d):
    return mesh_support(obj, d) if obj.is_mesh else flex_support(obj, d)


class Vertex:
    __slots__ = ("vert", "vert1", "vert2", "index1", "index2")

    def __init__(self, vert=None, vert1=None, vert2=None, index1=-1, index2=-1):
        self.vert, self.vert1, self.vert2, self.index1, self.index2 = vert, vert1, vert2, index1, index2

    def copy(self):
        return Vertex(self.vert, self.vert1, self.vert2, self.index1, self.index2)


def support(obj1, obj2, d, dn) -> Vertex:
    v1 = _obj_support(obj1, d)
    if obj1.margin > 0 and obj1.is_mesh:
        mg = 0.5 * obj1.margin
        v1 = [v1[0] + d[0] * mg, v1[1] + d[1] * mg, v1[2] + d[2] * mg]
    v2 = _obj_support(obj2, dn)
    if obj2.margin > 0 and obj2.is_mesh:
        mg = 0.5 * obj2.margin
        v2 = [v2[0] + dn[0] * mg, v2[1] + dn[1] * mg, v2[2] + dn[2] * mg]
    return Vertex(sub3(v1, v2), v1, v2, obj1.vertindex if obj1.is_mesh else -1, obj2.vertindex if obj2.is_mesh else -1)


def gjk_support(obj1, obj2, x_k, x_norm) -> Vertex:
    dn = scl3(x_k, 1 / x_norm)
    d = scl3(dn, -1)
    return support(obj1, obj2, d, dn)


def gjk_intersect_support(obj1, obj2, d) -> Vertex:
    return support(obj1, obj2, d, [-d[0], -d[1], -d[2]])


def signed_distance(v1: Vertex, v2: Vertex, v3: Vertex):
    n = cross3(sub3(v3.vert, v1.vert), sub3(v2.vert, v1.vert))
    norm2 = dot3(n, n)
    if mjMINVAL2 < norm2 < mjMAXVAL2:
        n = scl3(n, 1 / math.sqrt(norm2))
        return dot3(n, v1.vert), n
    return mjMAX_LIMIT, n


class Status:
    def __init__(self, max_iterations=35, tolerance=1e-6):
        self.separated = 0
        self.dist = 0.0
        self.x1 = [0.0, 0.0, 0.0]
        self.x2 = [0.0, 0.0, 0.0]
        self.nx = 0
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.dist_cutoff = 0.0
        self.gjk_iterations = 0
        self.epa_iterations = 0
        self.epa_status = mjEPA_NOCONTACT
        self.simplex = [Vertex([0.0] * 3, [0.0] * 3, [0.0] * 3) for _ in range(4)]
        self.nsimplex = 0


def gjk_intersect(st: Status, obj1, obj2) -> int:
    simplex = [v.copy() for v in st.simplex]
    s = [0, 1, 2, 3]
    k, kmax = st.gjk_iterations, st.max_iterations
    while k < kmax:
        d0, n0 = signed_distance(simplex[s[2]], simplex[s[1]], simplex[s[3]])
        d1, n1 = signed_distance(simplex[s[0]], simplex[s[2]], simplex[s[3]])
        d2, n2 = signed_distance(simplex[s[1]], simplex[s[0]], simplex[s[3]])
        d3, n3 = signed_distance(simplex[s[0]], simplex[s[1]], simplex[s[2]])
        dist = [d0, d1, d2, d3]
        normals = [n0, n1, n2, n3]
        if not d3 or not d2 or not d1 or not d0:
            st.gjk_iterations = k
            return -1
        i = 0 if dist[0] < dist[1] else 1
        j = 2 if dist[2] < dist[3] else 3
        index = i if dist[i] < dist[j] else j
        if dist[index] > 0:
            st.nsimplex = 4
            st.simplex = [simplex[s[0]].copy(), simplex[s[1]].copy(), simplex[s[2]].copy(), simplex[s[3]].copy()]
            st.gjk_iterations = k
            return 1
        simplex[s[index]] = gjk_intersect_support(obj1, obj2, normals[index])
        if dot3(normals[index], simplex[s[index]].vert) < 0:
            st.nsimplex = 0
            st.gjk_iterations = k
            return 0
        i = (index + 1) & 3
        j = (index + 2) & 3
        s[i], s[j] = s[j], s[i]
        k += 1
    st.gjk_iterations = k
    return -1


def project_origin_plane(v1, v2, v3):
    """(failed, res)"""
    diff21, diff31, diff32 = sub3(v2, v1), sub3(v3, v1), sub3(v3, v2)
    n = cross3(diff32, diff21)
    nv, nn = dot3(n, v2), dot3(n, n)
    if nn == 0:
        return 1, None
    if nv != 0 and nn > mjMINVAL:
        return 0, scl3(n, nv / nn)
    n = cross3(diff21, diff31)
    nv, nn = dot3(n, v1), dot3(n, n)
    if nn == 0:
        return 1, None
    if nv != 0 and nn > mjMINVAL:
        return 0, scl3(n, nv / nn)
    n = cross3(diff31, diff32)
    nv, nn = dot3(n, v3), dot3(n, n)
    return 0, scl3(n, nv / nn)


def project_origin_line(v1, v2):
    diff = sub3(v2, v1)
    scl = -(dot3(v2, diff) / dot3(diff, diff))
    return [v2[0] + scl * diff[0], v2[1] + scl * diff[1], v2[2] + scl * diff[2]]


def same_sign2(a, b) -> int:
    if a > 0 and b > 0:
        return 1
    if a < 0 and b < 0:
        return -1
    return 0


def S1D(s1, s2):
    p_o = project_origin_line(s1, s2)
    mu = s1[0] - s2[0]
    mu_max = mu
    index = 0
    mu = s1[1] - s2[1]
    if abs(mu) >= abs(mu_max):
        mu_max, index = mu, 1
    mu = s1[2] - s2[2]
    if abs(mu) >= abs(mu_max):
        mu_max, index = mu, 2
    C1 = p_o[index] - s2[index]
    C2 = s1[index] - p_o[index]
    same = same_sign2(mu_max, C1) and same_sign2(mu_max, C2)
    return [C1 / mu_max if same else 0.0, C2 / mu_max if same else 1.0]


def S2D(s1, s2, s3):
    fail, p_o = project_origin_plane(s1, s2, s3)
    if fail:
        lam = S1D(s1, s2)
        return [lam[0], lam[1], 0.0]
    M_14 = s2[1] * s3[2] - s2[2] * s3[1] - s1[1] * s3[2] + s1[2] * s3[1] + s1[1] * s2[2] - s1[2] * s2[1]
    M_24 = s2[0] * s3[2] - s2[2] * s3[0] - s1[0] * s3[2] + s1[2] * s3[0] + s1[0] * s2[2] - s1[2] * s2[0]
    M_34 = s2[0] * s3[1] - s2[1] * s3[0] - s1[0] * s3[1] + s1[1] * s3[0] + s1[0] * s2[1] - s1[1] * s2[0]
    mu1, mu2, mu3 = abs(M_14), abs(M_24), abs(M_34)
    if mu1 >= mu2 and mu1 >= mu3:
        M_max, a, b = M_14, 1, 2
    elif mu2 >= mu3:
        M_max, a, b = M_24, 0, 2
    else:
        M_max, a, b = M_34, 0, 1
    s1x, s1y, s2x, s2y, s3x, s3y, px, py = s1[a], s1[b], s2[a], s2[b], s3[a], s3[b], p_o[a], p_o[b]
    C31 = px * s2y + py * s3x + s2x * s3y - px * s3y - py * s2x - s3x * s2y
    C32 = px * s3y + py * s1x + s3x * s1y - px * s1y - py * s3x - s1x * s3y
    C33 = px * s1y + py * s2x + s1x * s2y - px * s2y - py * s1x - s2x * s1y
    comp1, comp2, comp3 = same_sign2(M_max, C31), same_sign2(M_max, C32), same_sign2(M_max, C33)
    if comp1 and comp2 and comp3:
        return [C31 / M_max, C32 / M_max, C33 / M_max]
    lam = [0.0, 0.0, 0.0]
    dmin = mjMAX_LIMIT
    if not comp1:
        l1 = S1D(s2, s3)
        x = lincomb(l1, 2, (s2, s3))
        lam = [0.0, l1[0], l1[1]]
        dmin = dot3(x, x)
    if not comp2:
        l1 = S1D(s1, s3)
        x = lincomb(l1, 2, (s1, s3))
        d = dot3(x, x)
        if d < dmin:
            lam = [l1[0], 0.0, l1[1]]
            dmin = d
    if not comp3:
        l1 = S1D(s1, s2)
        x = lincomb(l1, 2, (s1, s2))
        d = dot3(x, x)
        if d < dmin:
            lam = [l1[0], l1[1], 0.0]
    return lam


def S3D(s1, s2, s3, s4):
    C41 = -det3(s2, s3, s4)
    C42 = det3(s1, s3, s4)
    C43 = -det3(s1, s2, s4)
    C44 = det3(s1, s2, s3)
    m_det = C41 + C42 + C43 + C44
    c1, c2, c3, c4 = same_sign2(m_det, C41), same_sign2(m_det, C42), same_sign2(m_det, C43), same_sign2(m_det, C44)
    if c1 and c2 and c3 and c4:
        return [C41 / m_det, C42 / m_det, C43 / m_det, C44 / m_det]
    lam = [0.0, 0.0, 0.0, 0.0]
    dmin = mjMAX_LIMIT
    if not c1:
        l2 = S2D(s2, s3, s4)
        x = lincomb(l2, 3, (s2, s3, s4))
        lam = [0.0, l2[0], l2[1], l2[2]]
        dmin = dot3(x, x)
    if not c2:
        l2 = S2D(s1, s3, s4)
        x = lincomb(l2, 3, (s1, s3, s4))
        d = dot3(x, x)
        if d < dmin:
            lam = [l2[0], 0.0, l2[1], l2[2]]
            dmin = d
    if not c3:
        l2 = S2D(s1, s2, s4)
        x = lincomb(l2, 3, (s1, s2, s4))
        d = dot3(x, x)
        if d < dmin:
            lam = [l2[0], l2[1], 0.0, l2[2]]
            dmin = d
    if not c4:
        l2 = S2D(s1, s2, s3)
        x = lincomb(l2, 3, (s1, s2, s3))
        d = dot3(x, x)
        if d < dmin:
            lam = [l2[0], l2[1], l2[2], 0.0]
    return lam


def subdistance(n, simplex):
    if n == 4:
        return S3D(simplex[0].vert, simplex[1].vert, simplex[2].vert, simplex[3].vert)
    if n == 3:
        return S2D(simplex[0].vert, simplex[1].vert, simplex[2].vert) + [0.0]
    if n == 2:
        return S1D(simplex[0].vert, simplex[1].vert) + [0.0, 0.0]
    return [1.0, 0.0, 0.0, 0.0]


def gjk(st: Status, obj1, obj2) -> None:
    get_dist = st.dist_cutoff > 0
    backup_gjk = not get_dist
    simplex = st.simplex
    n = 0
    k = 0
    kmax = st.max_iterations
    lam = [0.0, 0.0, 0.0, 0.0]
    tol2 = st.tolerance * st.tolerance
    st.separated = 0
    epsilon = 0.5 * tol2                  # the flex element is never discrete
    min_norm = mjMINVAL if get_dist else st.tolerance
    x_k = sub3(st.x1, st.x2)
    x_norm, x_norm_prev = norm3(x_k), 0.0
    while k < kmax:
        if x_norm < min_norm or abs(x_norm_prev - x_norm) < mjMINVAL:
            break
        simplex[n] = gjk_support(obj1, obj2, x_k, x_norm)
        s_k = simplex[n].vert
        diff = [x_k[0] - s_k[0], x_k[1] - s_k[1], x_k[2] - s_k[2]]
        if dot3(x_k, diff) < epsilon:
            break
        lower = dot3(x_k, s_k)
        if not get_dist:
            if lower > 0:
                st.separated, st.gjk_iterations, st.nsimplex, st.nx, st.dist = 1, k, 0, 0, mjMAX_LIMIT
                return
        if n == 3 and backup_gjk:
            st.gjk_iterations = k
            ret = gjk_intersect(st, obj1, obj2)
            if ret != -1:
                st.nx = 0
                st.separated = int(ret == 0)
                st.dist = 0.0 if ret > 0 else mjMAX_LIMIT
                return
            k = st.gjk_iterations
            backup_gjk = False
        lam = subdistance(n + 1, simplex)
        n = 0
        for i in range(4):
            if not lam[i]:
                continue
            simplex[n] = simplex[i]
            lam[n] = lam[i]
            n += 1
        if n < 1:
            st.gjk_iterations, st.nsimplex, st.nx, st.dist, st.separated = k, 0, 0, mjMAX_LIMIT, 1
            return
        x_k = lincomb(lam, n, [v.vert for v in simplex])
        x_norm_prev = x_norm
        x_norm = norm3(x_k)
        if n == 4:
            break
        k += 1
    if n > 0:
        st.x1 = lincomb(lam, n, [v.vert1 for v in simplex])
        st.x2 = lincomb(lam, n, [v.vert2 for v in simplex])
    tmp = gjk_support(obj1, obj2, x_k, x_norm)
    if dot3(x_k, tmp.vert) > 0:
        st.separated = 1
    st.nx = 1
    st.gjk_iterations = k
    st.nsimplex = n
    st.dist = 0.0 if (n == 4 and not st.separated) else x_norm


# ------------------------------------------------------------------------------------------------ EPA
class Face:
    __slots__ = ("verts", "adj", "v", "dist2", "index")

    def __init__(self):
        self.verts, self.adj, self.v, self.dist2, self.index = 0, [0, 0, 0], [0.0, 0.0, 0.0], 0.0, -1


class Polytope:
    def __init__(self, N):
        self.verts = [None] * (5 + N)
        self.nverts = 0
        self.faces = [Face() for _ in range(6 * N)]
        self.nfaces = 0
        self.maxfaces = 6 * N
        self.center = [0.0, 0.0, 0.0]
        self.map = [None] * (6 * N)
        self.nmap = 0
        self.maxedges = 24 + (N - 35 if N > 35 else 0)
        self.hindices = [0] * self.maxedges
        self.hedges = [0] * self.maxedges
        self.nedges = 0
        self.w = None


def _vexpand(n):
    return [n & 0x3FF, (n >> 10) & 0x3FF, (n >> 20) & 0x3FF]


def epa_support(pt: Polytope, obj1, obj2, d, dnorm) -> int:
    dr, dn = [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]
    if dnorm > mjMINVAL:
        dr = [d[0] / dnorm, d[1] / dnorm, d[2] / dnorm]
        dn = scl3(dr, -1)
    n = pt.nverts
    pt.nverts += 1
    pt.verts[n] = support(obj1, obj2, dr, dn)
    return n


def insert_vertex(pt: Polytope, v: Vertex) -> int:
    n = pt.nverts
    pt.nverts += 1
    pt.verts[n] = v.copy()
    return n


def delete_face(pt: Polytope, face: Face) -> None:
    if face.index >= 0:
        pt.nmap -= 1
        pt.map[face.index] = pt.map[pt.nmap]
        pt.map[face.index].index = face.index
    face.index = -2


def attach_face(pt: Polytope, v1, v2, v3, adj1, adj2, adj3) -> float:
    face = pt.faces[pt.nfaces]
    pt.nfaces += 1
    face.verts = v1 + (v2 << 10) + (v3 << 20)
    face.adj = [adj1, adj2, adj3]
    fail, fv = project_origin_plane(pt.verts[v3].vert, pt.verts[v2].vert, pt.verts[v1].vert)
    if fail:
        return 0.0
    outward = sub3(pt.verts[v1].vert, pt.center)
    if dot3(fv, outward) < 0:
        fv = scl3(fv, -1)
    face.v = fv
    face.dist2 = dot3(fv, fv)
    face.index = -1
    return face.dist2


def replace_simplex3(pt: Polytope, st: Status, v1, v2, v3) -> None:
    st.nsimplex = 3
    st.simplex[0], st.simplex[1], st.simplex[2] = pt.verts[v1].copy(), pt.verts[v2].copy(), pt.verts[v3].copy()
    pt.nfaces = pt.nverts = pt.nmap = 0


def same_side(p0, p1, p2, p3) -> int:
    n = cross3(sub3(p1, p0), sub3(p2, p0))
    dot1 = dot3(n, sub3(p3, p0))
    dot2 = dot3(n, scl3(p0, -1))
    if dot1 > 0 and dot2 > 0:
        return 1
    if dot1 < 0 and dot2 < 0:
        return 1
    return 0


def test_tetra(p0, p1, p2, p3) -> int:
    return int(bool(same_side(p0, p1, p2, p3) and same_side(p1, p2, p3, p0) and same_side(p2, p3, p0, p1)
                    and same_side(p3, p0, p1, p2)))


def rotmat(axis):
    n = norm3(axis)
    u1, u2, u3 = axis[0] / n, axis[1] / n, axis[2] / n
    sn, cs = 0.86602540378, -0.5
    return [cs + u1 * u1 * (1 - cs), u1 * u2 * (1 - cs) - u3 * sn, u1 * u3 * (1 - cs) + u2 * sn,
            u2 * u1 * (1 - cs) + u3 * sn, cs + u2 * u2 * (1 - cs), u2 * u3 * (1 - cs) - u1 * sn,
            u1 * u3 * (1 - cs) - u2 * sn, u2 * u3 * (1 - cs) + u1 * sn, cs + u3 * u3 * (1 - cs)]


def ray_triangle(v1, v2, v3, v4, v5) -> int:
    d12, d13, d14, d15 = sub3(v2, v1), sub3(v3, v1), sub3(v4, v1), sub3(v5, v1)
    vol1, vol2, vol3 = det3(d13, d14, d12), det3(d14, d15, d12), det3(d15, d13, d12)
    if vol1 >= 0 and vol2 >= 0 and vol3 >= 0:
        return 1
    if vol1 <= 0 and vol2 <= 0 and vol3 <= 0:
        return -1
    return 0


def tri_affine_coord(v1, v2, v3, p):
    M_14 = v2[1] * v3[2] - v2[2] * v3[1] - v1[1] * v3[2] + v1[2] * v3[1] + v1[1] * v2[2] - v1[2] * v2[1]
    M_24 = v2[0] * v3[2] - v2[2] * v3[0] - v1[0] * v3[2] + v1[2] * v3[0] + v1[0] * v2[2] - v1[2] * v2[0]
    M_34 = v2[0] * v3[1] - v2[1] * v3[0] - v1[0] * v3[1] + v1[1] * v3[0] + v1[0] * v2[1] - v1[1] * v2[0]
    mu1, mu2, mu3 = abs(M_14), abs(M_24), abs(M_34)
    if mu1 >= mu2 and mu1 >= mu3:
        M_max, x, y = M_14, 1, 2
    elif mu2 >= mu3:
        M_max, x, y = M_24, 0, 2
    else:
        M_max, x, y = M_34, 0, 1
    C31 = p[x] * v2[y] + p[y] * v3[x] + v2[x] * v3[y] - p[x] * v3[y] - p[y] * v2[x] - v3[x] * v2[y]
    C32 = p[x] * v3[y] + p[y] * v1[x] + v3[x] * v1[y] - p[x] * v1[y] - p[y] * v3[x] - v1[x] * v3[y]
    C33 = p[x] * v1[y] + p[y] * v2[x] + v1[x] * v2[y] - p[x] * v2[y] - p[y] * v1[x] - v2[x] * v1[y]
    return [C31 / M_max, C32 / M_max, C33 / M_max]


def tri_point_intersect(v1, v2, v3, p) -> int:
    lam = tri_affine_coord(v1, v2, v3, p)
    if lam[0] < 0 or lam[1] < 0 or lam[2] < 0:
        return 0
    pr = [v1[0] * lam[0] + v2[0] * lam[1] + v3[0] * lam[2], v1[1] * lam[0] + v2[1] * lam[1] + v3[1] * lam[2],
          v1[2] * lam[0] + v2[2] * lam[1] + v3[2] * lam[2]]
    return int(norm3(sub3(pr, p)) < mjMINVAL)


def _populate_map(pt: Polytope, nf: int) -> None:
    for i in range(nf):
        pt.map[i] = pt.faces[i]
        pt.faces[i].index = i
    pt.nmap = nf


def polytope3(pt: Polytope, st: Status, obj1, obj2) -> int:
    v1, v2, v3 = st.simplex[0].vert, st.simplex[1].vert, st.simplex[2].vert
    pt.center = scl3(add3(add3(v1, v2), v3), 1.0 / 3.0)
    n = cross3(sub3(v2, v1), sub3(v3, v1))
    n_norm = norm3(n)
    if n_norm < mjMINVAL:
        return mjEPA_P3_BAD_NORMAL
    n_neg = scl3(n, -1)
    v1i = insert_vertex(pt, st.simplex[0])
    v2i = insert_vertex(pt, st.simplex[1])
    v3i = insert_vertex(pt, st.simplex[2])
    v5i = epa_support(pt, obj1, obj2, n_neg, n_norm)
    v4i = epa_support(pt, obj1, obj2, n, n_norm)
    v4, v5 = pt.verts[v4i].vert, pt.verts[v5i].vert
    if tri_point_intersect(v1, v2, v3, v4):
        return mjEPA_P3_INVALID_V4
    if tri_point_intersect(v1, v2, v3, v5):
        return mjEPA_P3_INVALID_V5
    d4, d5 = sub3(v4, v1), sub3(v5, v1)
    if dot3(n, d4) < mjMINEPATOL * n_norm or dot3(n_neg, d5) < mjMINEPATOL * n_norm:
        return mjEPA_P3_ORIGIN_ON_FACE
    if st.dist > 10 * mjMINVAL and not test_tetra(v1, v2, v3, v4) and not test_tetra(v1, v2, v3, v5):
        return mjEPA_P3_MISSING_ORIGIN
    for f in ((v4i, v1i, v2i, 1, 3, 2), (v4i, v3i, v1i, 2, 4, 0), (v4i, v2i, v3i, 0, 5, 1), (v5i, v2i, v1i, 5, 0, 4),
              (v5i, v1i, v3i, 3, 1, 5), (v5i, v3i, v2i, 4, 2, 3)):
        if attach_face(pt, *f) < mjMINDIST3:
            return mjEPA_P3_ORIGIN_ON_FACE
    _populate_map(pt, 6)
    return 0


def polytope2(pt: Polytope, st: Status, obj1, obj2) -> int:
    v1, v2 = st.simplex[0].vert, st.simplex[1].vert
    pt.center = scl3(add3(v1, v2), 0.5)
    diff = sub3(v2, v1)
    value, index = mjMAX_LIMIT, 0
    for i in range(3):
        if abs(diff[i]) < value:
            value, index = abs(diff[i]), i
    e = [0.0, 0.0, 0.0]
    e[index] = 1.0
    d1 = cross3(e, diff)
    R = rotmat(diff)
    d2 = mul_mat_vec3(R, d1)
    d3 = mul_mat_vec3(R, d2)
    v1i = insert_vertex(pt, st.simplex[0])
    v2i = insert_vertex(pt, st.simplex[1])
    v3i = epa_support(pt, obj1, obj2, d1, norm3(d1))
    v4i = epa_support(pt, obj1, obj2, d2, norm3(d2))
    v5i = epa_support(pt, obj1, obj2, d3, norm3(d3))
    v3, v4, v5 = pt.verts[v3i].vert, pt.verts[v4i].vert, pt.verts[v5i].vert
    for f in ((v1i, v3i, v4i, 1, 3, 2), (v1i, v5i, v3i, 2, 4, 0), (v1i, v4i, v5i, 0, 5, 1), (v2i, v4i, v3i, 5, 0, 4),
              (v2i, v3i, v5i, 3, 1, 5), (v2i, v5i, v4i, 4, 2, 3)):
        if attach_face(pt, *f) < mjMINDIST2:
            replace_simplex3(pt, st, f[0], f[1], f[2])
            return polytope3(pt, st, obj1, obj2)
    if not ray_triangle(v1, v2, v3, v4, v5):
        return mjEPA_P2_NONCONVEX
    _populate_map(pt, 6)
    return 0


def polytope4(pt: Polytope, st: Status, obj1, obj2) -> int:
    v1 = insert_vertex(pt, st.simplex[0])
    v2 = insert_vertex(pt, st.simplex[1])
    v3 = insert_vertex(pt, st.simplex[2])
    v4 = insert_vertex(pt, st.simplex[3])
    c = add3(pt.verts[v1].vert, pt.verts[v2].vert)
    c = add3(c, pt.verts[v3].vert)
    c = add3(c, pt.verts[v4].vert)
    pt.center = scl3(c, 0.25)
    for f in ((v1, v2, v3, 1, 3, 2), (v1, v4, v2, 2, 3, 0), (v1, v3, v4, 0, 3, 1), (v4, v3, v2, 2, 0, 1)):
        if attach_face(pt, *f) < mjMINDIST4:
            replace_simplex3(pt, st, f[0], f[1], f[2])
            return polytope3(pt, st, obj1, obj2)
    if not test_tetra(pt.verts[v1].vert, pt.verts[v2].vert, pt.verts[v3].vert, pt.verts[v4].vert):
        return mjEPA_P4_MISSING_ORIGIN
    _populate_map(pt, 4)
    return 0


def add_edge(pt: Polytope, index, edge) -> int:
    i = pt.nedges
    pt.nedges += 1
    if i < pt.maxedges:
        pt.hedges[i] = edge
        pt.hindices[i] = index
        return 1
    return 0


def get_edge(face: Face, vertex) -> int:
    v = _vexpand(face.verts)
    if v[0] == vertex:
        return 0
    if v[1] == vertex:
        return 1
    return 2


def horizon_rec(pt: Polytope, face: Face, e) -> int:
    if dot3(face.v, pt.w) - face.dist2 > mjMINVAL:
        verts = _vexpand(face.verts)
        delete_face(pt, face)
        ret = 1
        for k in (1, 2):
            i = (e + k) % 3
            adj = pt.faces[face.adj[i]]
            if adj.index > -2:
                adj_edge = get_edge(adj, verts[(i + 1) % 3])
                r = horizon_rec(pt, adj, adj_edge)
                if r < 0 or (not r and not add_edge(pt, face.adj[i], adj_edge)):
                    ret = -1
        return ret
    return 0


def horizon(pt: Polytope, face: Face) -> int:
    delete_face(pt, face)
    verts = _vexpand(face.verts)
    ret = 0
    for i in range(3):
        adj = pt.faces[face.adj[i]]
        if adj.index > -2:
            adj_edge = get_edge(adj, verts[(i + 1) % 3])
            r = horizon_rec(pt, adj, adj_edge)
            if r < 0 or (not r and not add_edge(pt, face.adj[i], adj_edge)):
                ret = -1
    return ret


def epa_witness(pt: Polytope, face: Face, st: Status) -> float:
    v = _vexpand(face.verts)
    V1, V2, V3 = pt.verts[v[0]], pt.verts[v[1]], pt.verts[v[2]]
    lam = tri_affine_coord(V1.vert, V2.vert, V3.vert, face.v)
    st.x1 = lincomb(lam, 3, (V1.vert1, V2.vert1, V3.vert1))
    st.x2 = lincomb(lam, 3, (V1.vert2, V2.vert2, V3.vert2))
    return -math.sqrt(face.dist2)


def epa(st: Status, pt: Polytope, obj1, obj2):
    upper = upper2 = mjMAX_LIMIT
    face = pface = None
    tolerance = st.tolerance                 # not discrete
    kmax = min(st.max_iterations, 1000)
    k = 0
    while k < kmax:
        pface = face
        lower2 = mjMAX_LIMIT
        for i in range(pt.nmap):
            if pt.map[i].dist2 < lower2:
                face = pt.map[i]
                lower2 = face.dist2
        if lower2 > upper2 or face is None:
            face = pface
            break
        if lower2 <= 0:
            break
        lower = math.sqrt(lower2)
        wi = epa_support(pt, obj1, obj2, face.v, lower)
        w = pt.verts[wi]
        upper_k = dot3(face.v, w.vert) / lower
        if upper_k < upper:
            upper = upper_k
            upper2 = upper * upper
        if upper - lower < tolerance:
            if k == 0 and upper < lower - 1e-10:
                face = None
                st.epa_status = mjEPA_NOCONTACT
            break
        pt.w = w.vert
        if horizon(pt, face) < 0:
            face = None
            break
        if pt.nedges < 3:
            face = None
            break
        nfaces, nedges = pt.nfaces, pt.nedges
        if nedges > pt.maxfaces - pt.nfaces:
            break
        hzi, hze = pt.hindices[0], pt.hedges[0]
        hf = pt.faces[hzi]
        hv = _vexpand(hf.verts)
        v1, v2 = hv[hze], hv[(hze + 1) % 3]
        hf.adj[hze] = nfaces
        dist2 = attach_face(pt, wi, v2, v1, nfaces + nedges - 1, hzi, nfaces + 1)
        if dist2 == 0:
            face = None
            break
        if lower2 <= dist2 <= upper2:
            pt.map[pt.nmap] = pt.faces[pt.nfaces - 1]
            pt.map[pt.nmap].index = pt.nmap
            pt.nmap += 1
        for i in range(1, nedges):
            cur = nfaces + i
            nxt = nfaces + (i + 1) % nedges
            hzi, hze = pt.hindices[i], pt.hedges[i]
            hf = pt.faces[hzi]
            hv = _vexpand(hf.verts)
            v1, v2 = hv[hze], hv[(hze + 1) % 3]
            hf.adj[hze] = cur
            dist2 = attach_face(pt, wi, v2, v1, cur - 1, hzi, nxt)
            if dist2 == 0:
                face = None
                break
            if lower2 <= dist2 <= upper2:
                pt.map[pt.nmap] = pt.faces[pt.nfaces - 1]
                pt.map[pt.nmap].index = pt.nmap
                pt.nmap += 1
        pt.nedges = 0
        if not pt.nmap or face is None:
            break
        k += 1
    st.epa_iterations = k
    if face is not None:
        st.dist = epa_witness(pt, face, st)
        st.nx = 1
    else:
        st.nx = 0
        st.dist = 0.0
    return face


def ccd(st: Status, obj1: _Mesh, obj2: _Elem, max_iterations=35, tolerance=1e-6) -> float:
    """``mjc_ccd`` for a mesh and a flex element (one contact, no distance query)."""
    st.x1 = list(obj1.pos)
    st.x2 = list(obj2.center)
    st.gjk_iterations = st.epa_iterations = 0
    st.epa_status = mjEPA_NOCONTACT
    st.tolerance, st.max_iterations = tolerance, max_iterations
    st.dist_cutoff = 0.0
    gjk(st, obj1, obj2)
    if st.dist <= tolerance and st.nsimplex > 1 and not st.separated:
        st.dist = 0.0
        pt = Polytope(max_iterations)
        if st.nsimplex == 2:
            ret = polytope2(pt, st, obj1, obj2)
        elif st.nsimplex == 3:
            ret = polytope3(pt, st, obj1, obj2)
        else:
            ret = polytope4(pt, st, obj1, obj2)
        st.epa_status = ret
        if not ret:
            epa(st, pt, obj1, obj2)
    return st.dist


def mesh_triangle(verts, gpos, gmat, t1, t2, t3, rt, margin=0.0, iterations=35, tolerance=1e-6):
    """``mjc_ConvexElem`` for a mesh geom (hull ``verts`` in the geom frame, position ``gpos``, rotation ``gmat`` 3 x 3) and the
    flex triangle (t1, t2, t3) with radius ``rt``: ``[(dist, pos, normal)]`` (normal from the geom to the element) or ``[]``."""
    import numpy as np

    V = [tuple(map(float, p)) for p in np.asarray(verts, float)] if not isinstance(verts, list) else verts
    mat = [float(a) for a in np.asarray(gmat, float).reshape(9)]
    o1 = _Mesh(V, [float(a) for a in gpos], mat, float(margin))
    o2 = _Elem([[float(a) for a in t1], [float(a) for a in t2], [float(a) for a in t3]], float(rt), float(margin))
    st = Status(iterations, tolerance)
    d = ccd(st, o1, o2, iterations, tolerance)
    if not (d < 0) or st.nx < 1:
        return []
    dist = margin + st.dist
    pos = scl3(add3(st.x1, st.x2), 0.5)
    nrm = sub3(st.x1, st.x2)
    nn = norm3(nrm)
    if nn < mjMINVAL:
        nrm = [1.0, 0.0, 0.0]
    else:
        inv = 1 / nn
        nrm = [nrm[0] * inv, nrm[1] * inv, nrm[2] * inv]
    return [(dist, np.array(pos), np.array(nrm))]
