"""Vertex Block Descent cloth step on the GPU through NVIDIA Warp (float64): the fast path of :class:`src.cloth.vbd.ClothVBDPython`.

Same algorithm, same energies, same pair set and truncation as the Python reference (module docstring of :mod:`src.cloth.vbd`);
``tests/test_cloth_vbd.py`` checks that the two agree to round-off. Differences of implementation only:

* contact candidates come from bounding volume hierarchies (``wp.Bvh``, float32 boxes inflated conservatively) instead of the
  reference's brute force; the distances are evaluated in float64;
* pairs are appended with atomics; every vertex's list is then sorted by the pair's key (kind, members), so that the sums over
  pairs are in a deterministic order (results do not depend on the thread schedule); the forces on the obstacles and the
  condensed tangent are reduced over fixed chunks of vertices and summed on the host in chunk order.

Float64 because the measured membrane stiffness (6.3e3 N/m) against the strains of a hanging handkerchief (1e-5) cannot be
resolved by float32 positions (relative precision 6e-8 of 0.5 m world coordinates on 3 mm edges is a strain of 1e-5); Newton
uses float32 and recommends against measured stiffnesses for this reason (examples/m_cloth/survey.md).
"""

from __future__ import annotations

import numpy as np
import warp as wp

from .mesh import ClothMesh
from .params import ClothParams, force_tolerance
from .reference import SELF, TABLE, StepInfo
from .vbd import EE, PO, PS, PT, VBDSettings, build_topology

wp.config.quiet = True
wp.config.enable_backward = False

f64 = wp.float64
vec3d = wp.vec3d
mat33d = wp.mat33d
vec4i = wp.types.vector(length=4, dtype=wp.int32)
vec4d = wp.types.vector(length=4, dtype=wp.float64)

NCHUNK = 128                    # fixed chunks of the deterministic reductions


@wp.struct
class Cloth:
    n: int
    x: wp.array(dtype=vec3d)
    x_old: wp.array(dtype=vec3d)
    x_n: wp.array(dtype=vec3d)
    y: wp.array(dtype=vec3d)
    xref: wp.array(dtype=vec3d)
    v: wp.array(dtype=vec3d)
    m: wp.array(dtype=f64)
    fixed: wp.array(dtype=wp.int32)
    color_of: wp.array(dtype=wp.int32)
    tris: wp.array2d(dtype=wp.int32)
    Dm: wp.array(dtype=wp.mat22d)
    A0: wp.array(dtype=f64)
    Dm32: wp.array(dtype=wp.mat22)
    A032: wp.array(dtype=float)
    dl: wp.array(dtype=wp.vec3)        # x - x_n in float32 (kept with every write of x)
    yd: wp.array(dtype=wp.vec3)        # y - x_n in float32
    En1: wp.array(dtype=wp.vec3)       # triangle edges at the start of the step, float32 from float64 differences
    En2: wp.array(dtype=wp.vec3)
    bn: wp.array(dtype=wp.vec3)        # bending gradient Qs x_n at the start of the step (float64 sum, stored float32)
    vt_off: wp.array(dtype=wp.int32)
    vt_tri: wp.array(dtype=wp.int32)
    vt_loc: wp.array(dtype=wp.int32)
    q_off: wp.array(dtype=wp.int32)
    q_col: wp.array(dtype=wp.int32)
    q_val: wp.array(dtype=f64)
    q_val32: wp.array(dtype=float)
    q_diag: wp.array(dtype=f64)
    dn: wp.array(dtype=vec3d)
    dA: wp.array(dtype=f64)
    dn32: wp.array(dtype=wp.vec3)
    dA32: wp.array(dtype=float)
    edges: wp.array2d(dtype=wp.int32)
    rl2: wp.array(dtype=f64)
    C11: f64
    C22: f64
    C12: f64
    C33: f64
    C11f: float
    C22f: float
    C12f: float
    C33f: float
    rho_cd: f64
    rho_cdf: float
    drag: int
    g: vec3d
    h: wp.array(dtype=f64)          # [1] step


@wp.struct
class Obst:
    nob: int
    V: wp.array(dtype=vec3d)
    Vref: wp.array(dtype=vec3d)
    Vt: wp.array(dtype=vec3d)
    Vn: wp.array(dtype=vec3d)
    v_obj: wp.array(dtype=wp.int32)
    v_off: wp.array(dtype=wp.int32)
    v_cnt: wp.array(dtype=wp.int32)
    t_off: wp.array(dtype=wp.int32)
    t_cnt: wp.array(dtype=wp.int32)
    tris: wp.array2d(dtype=wp.int32)
    e_off: wp.array(dtype=wp.int32)
    e_cnt: wp.array(dtype=wp.int32)
    edges: wp.array2d(dtype=wp.int32)
    xi: wp.array(dtype=f64)
    kap: wp.array(dtype=f64)
    mu: wp.array(dtype=f64)
    ev: wp.array(dtype=f64)             # friction smoothing velocity against each obstacle [m/s]
    lo: wp.array(dtype=vec3d)
    hi: wp.array(dtype=vec3d)
    alpha: wp.array(dtype=f64)


@wp.struct
class Pairs:
    cap: int
    count: wp.array(dtype=wp.int32)
    overflow: wp.array(dtype=wp.int32)
    kind: wp.array(dtype=wp.int32)
    ob: wp.array(dtype=wp.int32)
    idx: wp.array(dtype=vec4i)
    xi: wp.array(dtype=f64)
    kap: wp.array(dtype=f64)
    eps: wp.array(dtype=f64)
    nrm: wp.array(dtype=vec3d)
    cA: wp.array(dtype=f64)
    cB: wp.array(dtype=f64)
    vc: int
    vcnt: wp.array(dtype=wp.int32)
    vlist: wp.array(dtype=wp.int32)


@wp.struct
class Fric:
    cap: int
    count: wp.array(dtype=wp.int32)
    kind: wp.array(dtype=wp.int32)
    ob: wp.array(dtype=wp.int32)
    idx: wp.array(dtype=vec4i)
    w: wp.array(dtype=vec4d)
    t1: wp.array(dtype=vec3d)
    t2: wp.array(dtype=vec3d)
    ml: wp.array(dtype=f64)
    ev: wp.array(dtype=f64)             # friction smoothing velocity of the record [m/s]
    vc: int
    vcnt: wp.array(dtype=wp.int32)
    vlist: wp.array(dtype=wp.int32)


@wp.struct
class Sett:
    dhat: f64
    eps_v: f64
    rq: f64
    relax: f64
    min_share: f64
    cap_len: f64
    xi_self: f64
    kap_self: f64
    mu_self: f64
    self_contact: int


mat66d = wp.types.matrix(shape=(6, 6), dtype=wp.float64)
vec6d = wp.types.vector(length=6, dtype=wp.float64)


@wp.struct
class Pad:
    """Fingers as rigid translational VBD blocks (two-way coupling with the arm, see ClothVBD.step): each finger a = 0, 1 is
    the set of obstacles with ``pad_of == a``; its block energy is the arm's one-step inertia 1/2 d^T Ginv d, d (6) the
    translation of the two fingers from their free (no contact force) pose."""
    on: wp.array(dtype=wp.int32)
    pad_of: wp.array(dtype=wp.int32)       # per obstacle: finger 0 / 1, or -1
    Vfree: wp.array(dtype=vec3d)           # per obstacle vertex: free pose (the step targets)
    fv: wp.array(dtype=wp.int32)           # obstacle vertices of finger 0, then of finger 1
    fv_off: wp.array(dtype=wp.int32)       # (3,)
    Ginv: wp.array(dtype=f64)              # (36,) row-major
    delta: wp.array(dtype=vec3d)           # (2,) target translation of each finger
    Pv: wp.array2d(dtype=vec3d)            # (n, 2) per vertex: force of its pairs on each finger
    Kv: wp.array2d(dtype=mat33d)           # (n, 2) and their stiffness against the finger's translation
    Pp: wp.array2d(dtype=vec3d)            # chunk partials
    Kp: wp.array2d(dtype=mat33d)
    flag: wp.array(dtype=wp.int32)         # (n,) 1: the vertex has pairs or friction records with a finger
    slot: wp.array(dtype=wp.int32)         # (n,) inclusive scan of flag: slot = scan - 1 of a flagged vertex


# ------------------------------------------------------------------------------------------------ geometry
@wp.func
def pt_bary(p: vec3d, a: vec3d, b: vec3d, c: vec3d):
    """Closest point of triangle abc to p (Ericson 5.1.5): barycentric weights."""
    zero = f64(0.0)
    one = f64(1.0)
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = wp.dot(ab, ap)
    d2 = wp.dot(ac, ap)
    if d1 <= zero and d2 <= zero:
        return vec3d(one, zero, zero)
    bp = p - b
    d3 = wp.dot(ab, bp)
    d4 = wp.dot(ac, bp)
    if d3 >= zero and d4 <= d3:
        return vec3d(zero, one, zero)
    vc = d1 * d4 - d3 * d2
    if vc <= zero and d1 >= zero and d3 <= zero:
        v = d1 / (d1 - d3)
        return vec3d(one - v, v, zero)
    cp = p - c
    d5 = wp.dot(ab, cp)
    d6 = wp.dot(ac, cp)
    if d6 >= zero and d5 <= d6:
        return vec3d(zero, zero, one)
    vb = d5 * d2 - d1 * d6
    if vb <= zero and d2 >= zero and d6 <= zero:
        w = d2 / (d2 - d6)
        return vec3d(one - w, zero, w)
    va = d3 * d6 - d5 * d4
    if va <= zero and (d4 - d3) >= zero and (d5 - d6) >= zero:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return vec3d(zero, one - w, w)
    den = one / (va + vb + vc)
    v = vb * den
    w = vc * den
    return vec3d(one - v - w, v, w)


@wp.func
def ee_st(p1: vec3d, q1: vec3d, p2: vec3d, q2: vec3d):
    """Closest points of segments p1q1 and p2q2 (Ericson 5.1.9): (s, t)."""
    zero = f64(0.0)
    one = f64(1.0)
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = wp.dot(d1, d1)
    e = wp.dot(d2, d2)
    f = wp.dot(d2, r)
    c = wp.dot(d1, r)
    b = wp.dot(d1, d2)
    den = a * e - b * b
    s = zero
    if den > f64(1e-30) * a * e:
        s = wp.clamp((b * f - c * e) / den, zero, one)
    t = (b * s + f) / e
    if t < zero:
        t = zero
        s = wp.clamp(-c / a, zero, one)
    elif t > one:
        t = one
        s = wp.clamp((b - c) / a, zero, one)
    return s, t


@wp.func
def pt_bary32(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3):
    """Closest point of triangle abc to p (Ericson 5.1.5), float32 (on coordinates relative to a nearby member)."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = wp.dot(ab, ap)
    d2 = wp.dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return wp.vec3(1.0, 0.0, 0.0)
    bp = p - b
    d3 = wp.dot(ab, bp)
    d4 = wp.dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return wp.vec3(0.0, 1.0, 0.0)
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        return wp.vec3(1.0 - v, v, 0.0)
    cp = p - c
    d5 = wp.dot(ab, cp)
    d6 = wp.dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return wp.vec3(0.0, 0.0, 1.0)
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        return wp.vec3(1.0 - w, 0.0, w)
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return wp.vec3(0.0, 1.0 - w, w)
    den = 1.0 / (va + vb + vc)
    v = vb * den
    w = vc * den
    return wp.vec3(1.0 - v - w, v, w)


@wp.func
def ee_st32(p1: wp.vec3, q1: wp.vec3, p2: wp.vec3, q2: wp.vec3):
    """Closest points of segments p1q1 and p2q2 (Ericson 5.1.9), float32: (s, t)."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = wp.dot(d1, d1)
    e = wp.dot(d2, d2)
    f = wp.dot(d2, r)
    c = wp.dot(d1, r)
    b = wp.dot(d1, d2)
    den = a * e - b * b
    s = float(0.0)
    if den > 1e-12 * a * e:
        s = wp.clamp((b * f - c * e) / den, 0.0, 1.0)
    t = (b * s + f) / e
    if t < 0.0:
        t = 0.0
        s = wp.clamp(-c / a, 0.0, 1.0)
    elif t > 1.0:
        t = 1.0
        s = wp.clamp((b - c) / a, 0.0, 1.0)
    return s, t


@wp.func
def v32(d: vec3d):
    return wp.vec3(float(d[0]), float(d[1]), float(d[2]))


@wp.func
def v64(d: wp.vec3):
    return vec3d(f64(d[0]), f64(d[1]), f64(d[2]))


@wp.func
def barrier3f(s: float, dhat: float):
    """b, b', b'' of b(s) = -(s - dhat)^2 ln(s / dhat) (float32)."""
    if s >= dhat:
        return 0.0, 0.0, 0.0
    L = wp.log(s / dhat)
    e = s - dhat
    return -e * e * L, -2.0 * e * L - e * e / s, -2.0 * L - 4.0 * e / s + e * e / (s * s)


@wp.func
def barrier3(s: f64, dhat: f64):
    b, b1, b2 = barrier3f(float(s), float(dhat))
    return f64(b), f64(b1), f64(b2)


@wp.func
def getpos(j: int, c: int, cl: Cloth, ob: Obst):
    """Position of member j of the combined array (cloth 0..n-1, obstacle n + k); a cloth vertex of colour c (the colour
    being solved) is read from the snapshot of the iteration start (Jacobi inside a colour)."""
    if j < cl.n:
        if c >= 0:
            if cl.color_of[j] == c:
                return cl.x_old[j]
        return cl.x[j]
    return ob.V[j - cl.n]


@wp.func
def getpos_o(j: int, c: int, cl: Cloth, ob: Obst, oi: int, oX: vec3d):
    """getpos with member oi placed at oX (trial positions of the line search)."""
    if j == oi:
        return oX
    return getpos(j, c, cl, ob)


@wp.func
def getpos_n(j: int, cl: Cloth, ob: Obst):
    if j < cl.n:
        return cl.x_n[j]
    return ob.Vn[j - cl.n]


@wp.func
def po_resolve(p: vec3d, o: int, cl: Cloth, ob: Obst, pi: int):
    """Point p (index pi) against convex obstacle o as a whole: members, weights and distance of its nearest triangle (first
    minimum; float32 on coordinates relative to p)."""
    best = float(1e30)
    ii = vec4i(pi, pi, pi, pi)
    w = vec4d(f64(1.0), f64(0.0), f64(0.0), f64(0.0))
    z = wp.vec3(0.0)
    t0 = ob.t_off[o]
    for k in range(ob.t_cnt[o]):
        a = ob.tris[t0 + k, 0]
        b = ob.tris[t0 + k, 1]
        c = ob.tris[t0 + k, 2]
        Va = v32(ob.V[a] - p)
        Vb = v32(ob.V[b] - p)
        Vc = v32(ob.V[c] - p)
        bc = pt_bary32(z, Va, Vb, Vc)
        d = wp.length(bc[0] * Va + bc[1] * Vb + bc[2] * Vc)
        if d < best:
            best = d
            ii = vec4i(pi, cl.n + a, cl.n + b, cl.n + c)
            w = vec4d(f64(1.0), f64(-bc[0]), f64(-bc[1]), f64(-bc[2]))
    return ii, w, f64(best)


@wp.func
def pair_geom_o(kind: int, idx: vec4i, o: int, c: int, cl: Cloth, ob: Obst, oi: int, oX: vec3d):
    """(members, weights, r, d) of a pair; r = sum w_k X_k points from side B to side A. Float32 on the coordinates of the
    members relative to the first one (float64 differences): distances to about 1e-10 m."""
    zero = f64(0.0)
    one = f64(1.0)
    X0 = getpos_o(idx[0], c, cl, ob, oi, oX)
    ii = idx
    w = vec4d(one, zero, zero, zero)
    if kind == 3:
        ii, w, dd = po_resolve(X0, o, cl, ob, idx[0])
        r = (float(w[1]) * v32(ob.V[ii[1] - cl.n] - X0) + float(w[2]) * v32(ob.V[ii[2] - cl.n] - X0)
             + float(w[3]) * v32(ob.V[ii[3] - cl.n] - X0))
        rr = v64(r)
        return ii, w, rr, f64(wp.length(r))
    Y1 = v32(getpos_o(idx[1], c, cl, ob, oi, oX) - X0)
    Y2 = v32(getpos_o(idx[2], c, cl, ob, oi, oX) - X0)
    if kind == 2:
        e = Y2 - Y1
        t = wp.clamp(wp.dot(-Y1, e) / wp.dot(e, e), 0.0, 1.0)
        w = vec4d(one, -(one - f64(t)), f64(-t), zero)
        r = -((1.0 - t) * Y1 + t * Y2)
        return ii, w, v64(r), f64(wp.length(r))
    Y3 = v32(getpos_o(idx[3], c, cl, ob, oi, oX) - X0)
    z = wp.vec3(0.0)
    r = wp.vec3(0.0)
    if kind == 0:
        bc = pt_bary32(z, Y1, Y2, Y3)
        w = vec4d(one, f64(-bc[0]), f64(-bc[1]), f64(-bc[2]))
        r = -(bc[0] * Y1 + bc[1] * Y2 + bc[2] * Y3)
    else:
        s, t = ee_st32(z, Y1, Y2, Y3)
        w = vec4d(one - f64(s), f64(s), -(one - f64(t)), f64(-t))
        r = s * Y1 - (1.0 - t) * Y2 - t * Y3
    return ii, w, v64(r), f64(wp.length(r))


@wp.func
def pair_geom(kind: int, idx: vec4i, o: int, c: int, cl: Cloth, ob: Obst):
    return pair_geom_o(kind, idx, o, c, cl, ob, -1, vec3d(f64(0.0), f64(0.0), f64(0.0)))


@wp.func
def mollifier_o(kind: int, ii: vec4i, eps: f64, c: int, cl: Cloth, ob: Obst, oi: int, oX: vec3d):
    """Edge-edge mollifier of Li et al. 2020: m, dm/dc, and the gradient of c = |e0 x e1|^2 with respect to the four members
    (float32 edges from float64 differences)."""
    one = f64(1.0)
    z = vec3d(f64(0.0), f64(0.0), f64(0.0))
    if kind != 1:
        return one, f64(0.0), z, z, z, z
    e0 = v32(getpos_o(ii[1], c, cl, ob, oi, oX) - getpos_o(ii[0], c, cl, ob, oi, oX))
    e1 = v32(getpos_o(ii[3], c, cl, ob, oi, oX) - getpos_o(ii[2], c, cl, ob, oi, oX))
    nn = wp.cross(e0, e1)
    cc = wp.dot(nn, nn)
    g1 = v64(2.0 * wp.cross(e1, nn))
    g3 = v64(2.0 * wp.cross(nn, e0))
    ef = float(eps)
    if cc >= ef:
        return one, f64(0.0), -g1, g1, -g3, g3
    r = cc / ef
    return f64(-r * r + 2.0 * r), f64((-2.0 * r + 2.0) / ef), -g1, g1, -g3, g3


@wp.func
def mollifier(kind: int, ii: vec4i, eps: f64, c: int, cl: Cloth, ob: Obst):
    return mollifier_o(kind, ii, eps, c, cl, ob, -1, vec3d(f64(0.0), f64(0.0), f64(0.0)))


@wp.func
def vsel(k: int, a: vec3d, b: vec3d, c: vec3d, d: vec3d):
    if k == 0:
        return a
    if k == 1:
        return b
    if k == 2:
        return c
    return d


@wp.func
def friction_f(y: f64, eps: f64):
    if y < eps:
        return f64(2.0) / eps - y / (eps * eps), f64(2.0) / eps - f64(2.0) * y / (eps * eps)
    return f64(1.0) / y, f64(0.0)


@wp.func
def sym_pos_quad(S00: f64, S01: f64, S11: f64, r0: f64, r1: f64):
    """r^T S+ r with S+ the positive part of the symmetric 2 x 2 matrix S."""
    zero = f64(0.0)
    if S01 == zero:
        return wp.max(S00, zero) * r0 * r0 + wp.max(S11, zero) * r1 * r1
    tr = f64(0.5) * (S00 + S11)
    dd = wp.sqrt(f64(0.25) * (S00 - S11) * (S00 - S11) + S01 * S01)
    l1 = tr + dd
    l2 = tr - dd
    if l2 >= zero:
        return S00 * r0 * r0 + f64(2.0) * S01 * r0 * r1 + S11 * r1 * r1
    if l1 <= zero:
        return zero
    ax = S01
    ay = l1 - S00
    bx = l1 - S11
    by = S01
    qx = ax
    qy = ay
    if bx * bx + by * by > ax * ax + ay * ay:
        qx = bx
        qy = by
    nq = qx * qx + qy * qy
    pr = qx * r0 + qy * r1
    return l1 * pr * pr / nq


# ------------------------------------------------------------------------------------------------ the vertex block
@wp.func
def sym_pos_quad32(S00: float, S01: float, S11: float, r0: float, r1: float):
    """r^T S+ r with S+ the positive part of the symmetric 2 x 2 matrix S (float32)."""
    if S01 == 0.0:
        return wp.max(S00, 0.0) * r0 * r0 + wp.max(S11, 0.0) * r1 * r1
    tr = 0.5 * (S00 + S11)
    dd = wp.sqrt(0.25 * (S00 - S11) * (S00 - S11) + S01 * S01)
    l1 = tr + dd
    l2 = tr - dd
    if l2 >= 0.0:
        return S00 * r0 * r0 + 2.0 * S01 * r0 * r1 + S11 * r1 * r1
    if l1 <= 0.0:
        return 0.0
    ax = S01
    ay = l1 - S00
    bx = l1 - S11
    by = S01
    qx = ax
    qy = ay
    if bx * bx + by * by > ax * ax + ay * ay:
        qx = bx
        qy = by
    pr = qx * r0 + qy * r1
    return l1 * pr * pr / (qx * qx + qy * qy)


@wp.func
def membrane_term(i: int, k: int, cl: Cloth):
    """Gradient and diagonal Hessian block (float32) at vertex i of the membrane (orthotropic StVK) and drag of its incident
    triangle k. Edges = the start-of-step edges (float64 differences, stored float32) plus the float32 displacements of the
    step: absolute error about 1e-10 m, a strain resolution of about 3e-8 (the strains of the cloth are 1e-5 and more)."""
    t = cl.vt_tri[k]
    a = cl.vt_loc[k]
    d0 = cl.dl[cl.tris[t, 0]]
    d1 = cl.dl[cl.tris[t, 1]]
    d2 = cl.dl[cl.tris[t, 2]]
    e1 = cl.En1[t] + (d1 - d0)
    e2 = cl.En2[t] + (d2 - d0)
    Dm = cl.Dm32[t]
    f0 = e1 * Dm[0, 0] + e2 * Dm[1, 0]
    f1 = e1 * Dm[0, 1] + e2 * Dm[1, 1]
    E11 = 0.5 * (wp.dot(f0, f0) - 1.0)
    E22 = 0.5 * (wp.dot(f1, f1) - 1.0)
    E12 = 0.5 * wp.dot(f0, f1)
    S00 = cl.C11f * E11 + cl.C12f * E22
    S11 = cl.C12f * E11 + cl.C22f * E22
    S01 = 2.0 * cl.C33f * E12
    r0 = float(0.0)
    r1 = float(0.0)
    if a == 0:
        r0 = -(Dm[0, 0] + Dm[1, 0])
        r1 = -(Dm[0, 1] + Dm[1, 1])
    elif a == 1:
        r0 = Dm[0, 0]
        r1 = Dm[0, 1]
    else:
        r0 = Dm[1, 0]
        r1 = Dm[1, 1]
    A0 = cl.A032[t]
    # gradient A0 P r with P = F S
    g = A0 * (f0 * (S00 * r0 + S01 * r1) + f1 * (S01 * r0 + S11 * r1))
    # material Hessian A0 [C11 a0 a0^T + C22 a1 a1^T + C12 (a0 a1^T + a1 a0^T) + 4 C33 a2 a2^T], a0 = r0 f0, a1 = r1 f1,
    # a2 = (r1 f0 + r0 f1) / 2, written as alpha f0 f0^T + beta f1 f1^T + gamma (f0 f1^T + f1 f0^T)
    al = cl.C11f * r0 * r0 + cl.C33f * r1 * r1
    be = cl.C22f * r1 * r1 + cl.C33f * r0 * r0
    ga = (cl.C12f + cl.C33f) * r0 * r1
    Hm = al * wp.outer(f0, f0) + be * wp.outer(f1, f1) + ga * (wp.outer(f0, f1) + wp.outer(f1, f0))
    Hm = Hm + sym_pos_quad32(S00, S01, S11, r0, r1) * wp.identity(n=3, dtype=float)
    Hm = A0 * Hm
    if cl.drag != 0:
        hf = float(cl.h[0])
        nrm = cl.dn32[t]
        vbar = (d0 + d1 + d2) / (3.0 * hf)
        sv = wp.dot(vbar, nrm)
        cc = cl.rho_cdf * cl.dA32[t]
        g = g + (cc / 6.0 * sv * wp.abs(sv)) * nrm
        Hm = Hm + (cc * wp.abs(sv) / (9.0 * hf)) * wp.outer(nrm, nrm)
    return g, Hm


@wp.func
def pair_term(i: int, p: int, c: int, cl: Cloth, ob: Obst, pr: Pairs, st: Sett):
    """Barrier gradient and Gauss-Newton Hessian block at vertex i of pair p (float32)."""
    g = wp.vec3(0.0)
    H = wp.mat33(0.0)
    kind = pr.kind[p]
    ii, w, r, d = pair_geom(kind, pr.idx[p], pr.ob[p], c, cl, ob)
    s = float(d - pr.xi[p])
    dh = float(st.dhat)
    if s < dh:
        b, b1, b2 = barrier3f(s, dh)
        mol, dm, dc0, dc1, dc2, dc3 = mollifier(kind, ii, pr.eps[p], c, cl, ob)
        u = v32(r) / float(d)
        kap = float(pr.kap[p])
        m = float(mol)
        for sl in range(4):
            if ii[sl] == i:
                ws = float(w[sl])
                g = g + (m * kap * b1 * ws) * u
                if dm != f64(0.0):
                    g = g + (kap * b * float(dm)) * v32(vsel(sl, dc0, dc1, dc2, dc3))
                H = H + (m * kap * b2 * ws * ws) * wp.outer(u, u)
    return g, H


@wp.func
def getdisp(j: int, c: int, cl: Cloth, ob: Obst):
    """Displacement of member j since the start of the step (float32), with the colour rule of getpos."""
    if j < cl.n:
        if c >= 0:
            if cl.color_of[j] == c:
                return v32(cl.x_old[j] - cl.x_n[j])
        return cl.dl[j]
    return v32(ob.V[j - cl.n] - ob.Vn[j - cl.n])


@wp.func
def fric_eval32(q: int, c: int, cl: Cloth, ob: Obst, fr: Fric, st: Sett):
    """Lagged friction pair q (float32): the tangential gradient vector gt (to be weighted per member) and the tangent Hessian."""
    eps = float(fr.ev[q] * cl.h[0])
    ii = fr.idx[q]
    w = fr.w[q]
    dX = wp.vec3(0.0)
    for sl in range(4):
        if w[sl] != f64(0.0):
            dX = dX + float(w[sl]) * getdisp(ii[sl], c, cl, ob)
    t1 = v32(fr.t1[q])
    t2 = v32(fr.t2[q])
    du0 = wp.dot(t1, dX)
    du1 = wp.dot(t2, dX)
    yy = wp.sqrt(du0 * du0 + du1 * du1)
    f1y = 1.0 / wp.max(yy, 1e-30)
    f1p = float(0.0)
    if yy < eps:
        f1y = 2.0 / eps - yy / (eps * eps)
        f1p = 2.0 / eps - 2.0 * yy / (eps * eps)
    ml = float(fr.ml[q])
    gt = (ml * f1y) * (du0 * t1 + du1 * t2)
    Ht = (ml * f1y) * (wp.outer(t1, t1) + wp.outer(t2, t2))
    if yy > 0.0:
        uh = (du0 * t1 + du1 * t2) / yy
        Ht = Ht + (ml * (f1p - f1y)) * wp.outer(uh, uh)
    return gt, Ht


@wp.func
def m64(A: wp.mat33):
    return mat33d(f64(A[0, 0]), f64(A[0, 1]), f64(A[0, 2]), f64(A[1, 0]), f64(A[1, 1]), f64(A[1, 2]), f64(A[2, 0]), f64(A[2, 1]),
                  f64(A[2, 2]))


@wp.func
def fric_eval(q: int, c: int, cl: Cloth, ob: Obst, fr: Fric, st: Sett):
    gt, Ht = fric_eval32(q, c, cl, ob, fr, st)
    return v64(gt), m64(Ht)


@wp.func
def fric_term(i: int, q: int, c: int, cl: Cloth, ob: Obst, fr: Fric, st: Sett):
    gt, Ht = fric_eval32(q, c, cl, ob, fr, st)
    g = wp.vec3(0.0)
    H = wp.mat33(0.0)
    ii = fr.idx[q]
    w = fr.w[q]
    for sl in range(4):
        if ii[sl] == i:
            ws = float(w[sl])
            g = g + ws * gt
            H = H + (ws * ws) * Ht
    return g, H


@wp.func
def membrane_energy(i: int, k: int, cl: Cloth, di: wp.vec3):
    """Membrane and drag energy of the incident triangle k of vertex i with vertex i displaced by di (float32)."""
    t = cl.vt_tri[k]
    i0 = cl.tris[t, 0]
    i1 = cl.tris[t, 1]
    i2 = cl.tris[t, 2]
    d0 = cl.dl[i0]
    d1 = cl.dl[i1]
    d2 = cl.dl[i2]
    if i0 == i:
        d0 = di
    elif i1 == i:
        d1 = di
    else:
        d2 = di
    e1 = cl.En1[t] + (d1 - d0)
    e2 = cl.En2[t] + (d2 - d0)
    Dm = cl.Dm32[t]
    f0 = e1 * Dm[0, 0] + e2 * Dm[1, 0]
    f1 = e1 * Dm[0, 1] + e2 * Dm[1, 1]
    E11 = 0.5 * (wp.dot(f0, f0) - 1.0)
    E22 = 0.5 * (wp.dot(f1, f1) - 1.0)
    E12 = 0.5 * wp.dot(f0, f1)
    e = cl.A032[t] * (0.5 * cl.C11f * E11 * E11 + 0.5 * cl.C22f * E22 * E22 + cl.C12f * E11 * E22 + 2.0 * cl.C33f * E12 * E12)
    if cl.drag != 0:
        hf = float(cl.h[0])
        sv = wp.dot((d0 + d1 + d2) / (3.0 * hf), cl.dn32[t])
        e = e + hf * cl.rho_cdf * cl.dA32[t] / 6.0 * wp.abs(sv) * sv * sv
    return e


@wp.func
def pair_energy(i: int, p: int, c: int, Xi: vec3d, cl: Cloth, ob: Obst, pr: Pairs, st: Sett):
    kind = pr.kind[p]
    ii, w, r, d = pair_geom_o(kind, pr.idx[p], pr.ob[p], c, cl, ob, i, Xi)
    s = float(d - pr.xi[p])
    dh = float(st.dhat)
    if s >= dh:
        return float(0.0)
    if s <= 0.0:
        return float(1e30)
    b, b1, b2 = barrier3f(s, dh)
    mol, dm, dc0, dc1, dc2, dc3 = mollifier_o(kind, ii, pr.eps[p], c, cl, ob, i, Xi)
    return float(mol) * float(pr.kap[p]) * b


@wp.func
def fric_energy(i: int, q: int, c: int, di: wp.vec3, cl: Cloth, ob: Obst, fr: Fric, st: Sett):
    eps = float(fr.ev[q] * cl.h[0])
    ii = fr.idx[q]
    w = fr.w[q]
    dX = wp.vec3(0.0)
    for sl in range(4):
        if w[sl] != f64(0.0):
            if ii[sl] == i:
                dX = dX + float(w[sl]) * di
            else:
                dX = dX + float(w[sl]) * getdisp(ii[sl], c, cl, ob)
    du0 = wp.dot(v32(fr.t1[q]), dX)
    du1 = wp.dot(v32(fr.t2[q]), dX)
    yy = wp.sqrt(du0 * du0 + du1 * du1)
    f0 = yy
    if yy < eps:
        f0 = -yy * yy * yy / (3.0 * eps * eps) + yy * yy / eps + eps / 3.0
    return float(fr.ml[q]) * f0


@wp.func
def lane_energy(i: int, c: int, lane: int, nlanes: int, Xi: vec3d, di: wp.vec3, cl: Cloth, ob: Obst, pr: Pairs, fr: Fric,
                st: Sett):
    """Partial local energy of vertex i at the trial position Xi (displacement di since the step start) over the lane's
    terms: membrane and drag of the incident triangles, barrier pairs, friction pairs (the quadratic inertia and bending
    parts are added exactly by the caller)."""
    e = float(0.0)
    t0 = cl.vt_off[i]
    nt = cl.vt_off[i + 1] - t0
    npr = wp.min(pr.vcnt[i], pr.vc)
    nfr = wp.min(fr.vcnt[i], fr.vc)
    for k in range(lane, nt + npr + nfr, nlanes):
        if k < nt:
            e = e + membrane_energy(i, t0 + k, cl, di)
        elif k < nt + npr:
            e = e + pair_energy(i, pr.vlist[i * pr.vc + k - nt], c, Xi, cl, ob, pr, st)
        else:
            e = e + fric_energy(i, fr.vlist[i * fr.vc + k - nt - npr], c, di, cl, ob, fr, st)
    return e


@wp.func
def lane_quad_grad(i: int, lane: int, nlanes: int, cl: Cloth):
    """Partial gradient of the quadratic (inertia and bending) part at vertex i."""
    g = wp.vec3(0.0)
    if lane == 0:
        h = float(cl.h[0])
        g = float(cl.m[i]) / (h * h) * (cl.dl[i] - cl.yd[i]) + cl.bn[i]
    q0 = cl.q_off[i]
    di = cl.dl[i]
    for k in range(lane, cl.q_off[i + 1] - q0, nlanes):
        g = g + cl.q_val32[q0 + k] * (cl.dl[cl.q_col[q0 + k]] - di)
    return g


@wp.func
def lane_terms(i: int, c: int, lane: int, nlanes: int, cl: Cloth, ob: Obst, pr: Pairs, fr: Fric, st: Sett):
    """Partial gradient and Hessian block of vertex i over the terms ``lane, lane + nlanes, ...`` (membrane and drag of the
    incident triangles, bending row, barrier pairs, friction pairs; inertia on lane 0). Summed over the lanes: the block.
    All in float32 on float64 differences (step displacements, coordinates relative to a pair member)."""
    g32 = wp.vec3(0.0)
    H32 = wp.mat33(0.0)
    if lane == 0:
        h = float(cl.h[0])
        mh = float(cl.m[i]) / (h * h)
        g32 = mh * (cl.dl[i] - cl.yd[i]) + cl.bn[i]
        H32 = (mh + float(cl.q_diag[i])) * wp.identity(n=3, dtype=float)
    t0 = cl.vt_off[i]
    nt = cl.vt_off[i + 1] - t0
    q0 = cl.q_off[i]
    nq = cl.q_off[i + 1] - q0
    npr = wp.min(pr.vcnt[i], pr.vc)
    nfr = wp.min(fr.vcnt[i], fr.vc)
    tot = nt + nq + npr + nfr
    di = cl.dl[i]
    for k in range(lane, tot, nlanes):
        if k < nt:
            gm, Hm = membrane_term(i, t0 + k, cl)
            g32 = g32 + gm
            H32 = H32 + Hm
        elif k < nt + nq:
            kk = q0 + k - nt
            g32 = g32 + cl.q_val32[kk] * (cl.dl[cl.q_col[kk]] - di)     # Qs x = Qs x_n + sum_j Q_ij (dl_j - dl_i)
        elif k < nt + nq + npr:
            gk, Hk = pair_term(i, pr.vlist[i * pr.vc + k - nt - nq], c, cl, ob, pr, st)
            g32 = g32 + gk
            H32 = H32 + Hk
        else:
            gf, Hf = fric_term(i, fr.vlist[i * fr.vc + k - nt - nq - npr], c, cl, ob, fr, st)
            g32 = g32 + gf
            H32 = H32 + Hf
    return g32, H32


@wp.func
def set_x(i: int, X: vec3d, cl: Cloth):
    cl.x[i] = X
    d = X - cl.x_n[i]
    cl.dl[i] = wp.vec3(float(d[0]), float(d[1]), float(d[2]))


@wp.kernel
def k_step_setup(cl: Cloth):
    """Per vertex at the start of the step: dl = 0, yd = y - x_n, the bending gradient Qs x_n (float64)."""
    i = wp.tid()
    cl.dl[i] = wp.vec3(0.0)
    yy = cl.y[i] - cl.x_n[i]
    cl.yd[i] = wp.vec3(float(yy[0]), float(yy[1]), float(yy[2]))
    b = vec3d(f64(0.0), f64(0.0), f64(0.0))
    xi = cl.x_n[i]
    for k in range(cl.q_off[i], cl.q_off[i + 1]):
        b = b + cl.q_val[k] * (cl.x_n[cl.q_col[k]] - xi)
    cl.bn[i] = wp.vec3(float(b[0]), float(b[1]), float(b[2]))


@wp.kernel
def k_tri_setup(cl: Cloth):
    t = wp.tid()
    a = cl.x_n[cl.tris[t, 0]]
    e1 = cl.x_n[cl.tris[t, 1]] - a
    e2 = cl.x_n[cl.tris[t, 2]] - a
    cl.En1[t] = wp.vec3(float(e1[0]), float(e1[1]), float(e1[2]))
    cl.En2[t] = wp.vec3(float(e2[0]), float(e2[1]), float(e2[2]))


@wp.func
def vertex_block(i: int, c: int, cl: Cloth, ob: Obst, pr: Pairs, fr: Fric, st: Sett):
    """Gradient g_i and the 3 x 3 Hessian block H_ii of the incremental potential at vertex i (serial)."""
    g, H = lane_terms(i, c, 0, 1, cl, ob, pr, fr, st)
    return v64(g), m64(H)


@wp.func
def plane_t(i: int, k: int, D: wp.vec3, pr: Pairs):
    """Largest factor t <= 1 keeping the displacement D (float32) of vertex i on its side of the plane of its k-th pair."""
    p = pr.vlist[i * pr.vc + k]
    kind = pr.kind[p]
    idx = pr.idx[p]
    sideA = idx[0] == i
    if kind == 1:
        sideA = idx[0] == i or idx[1] == i
    ap = wp.dot(D, v32(pr.nrm[p]))
    cap = float(pr.cB[p])
    if sideA:
        ap = -ap
        cap = float(pr.cA[p])
    t = float(1.0)
    if ap > cap:
        t = cap / ap
    return t


@wp.func
def set_x(i: int, X: vec3d, cl: Cloth):
    cl.x[i] = X
    d = X - cl.x_n[i]
    cl.dl[i] = wp.vec3(float(d[0]), float(d[1]), float(d[2]))


@wp.kernel
def k_step_setup(cl: Cloth):
    """Per vertex at the start of the step: dl = 0, yd = y - x_n, the bending gradient Qs x_n (float64)."""
    i = wp.tid()
    cl.dl[i] = wp.vec3(0.0)
    yy = cl.y[i] - cl.x_n[i]
    cl.yd[i] = wp.vec3(float(yy[0]), float(yy[1]), float(yy[2]))
    b = vec3d(f64(0.0), f64(0.0), f64(0.0))
    xi = cl.x_n[i]
    for k in range(cl.q_off[i], cl.q_off[i + 1]):
        b = b + cl.q_val[k] * (cl.x_n[cl.q_col[k]] - xi)
    cl.bn[i] = wp.vec3(float(b[0]), float(b[1]), float(b[2]))


@wp.kernel
def k_tri_setup(cl: Cloth):
    t = wp.tid()
    a = cl.x_n[cl.tris[t, 0]]
    e1 = cl.x_n[cl.tris[t, 1]] - a
    e2 = cl.x_n[cl.tris[t, 2]] - a
    cl.En1[t] = wp.vec3(float(e1[0]), float(e1[1]), float(e1[2]))
    cl.En2[t] = wp.vec3(float(e2[0]), float(e2[1]), float(e2[2]))


@wp.func
def vertex_block(i: int, c: int, cl: Cloth, ob: Obst, pr: Pairs, fr: Fric, st: Sett):
    """Gradient g_i and the 3 x 3 Hessian block H_ii of the incremental potential at vertex i (serial)."""
    g, H = lane_terms(i, c, 0, 1, cl, ob, pr, fr, st)
    return v64(g), m64(H)


@wp.func
def plane_t(i: int, k: int, D: vec3d, pr: Pairs):
    """Largest factor t <= 1 keeping the displacement D of vertex i on its side of the plane of its k-th pair."""
    p = pr.vlist[i * pr.vc + k]
    kind = pr.kind[p]
    idx = pr.idx[p]
    sideA = idx[0] == i
    if kind == 1:
        sideA = idx[0] == i or idx[1] == i
    ap = wp.dot(D, pr.nrm[p])
    cap = pr.cB[p]
    if sideA:
        ap = -ap
        cap = pr.cA[p]
    t = f64(1.0)
    if ap > cap:
        t = cap / ap
    return t


@wp.func
def truncate(i: int, D: wp.vec3, cl: Cloth, pr: Pairs, st: Sett):
    """DAT: planar truncation over the vertex's pairs (largest factor t <= 1), then the radius cap (float32 displacement)."""
    t = float(1.0)
    for k in range(wp.min(pr.vcnt[i], pr.vc)):
        t = wp.min(t, plane_t(i, k, D, pr))
    D = t * D
    L = wp.length(D)
    cap = float(st.cap_len)
    if L > cap:
        D = D * (cap / L)
    return D


# ------------------------------------------------------------------------------------------------ kernels: step setup
@wp.kernel
def k_forward(cl: Cloth):
    i = wp.tid()
    h = cl.h[0]
    cl.x_n[i] = cl.x[i]
    if cl.fixed[i] != 0:
        cl.v[i] = vec3d(f64(0.0), f64(0.0), f64(0.0))
        cl.y[i] = cl.x[i]
    else:
        cl.y[i] = cl.x[i] + h * cl.v[i] + (h * h) * cl.g


@wp.kernel
def k_drag_setup(cl: Cloth):
    t = wp.tid()
    a = cl.x_n[cl.tris[t, 0]]
    nr = wp.cross(cl.x_n[cl.tris[t, 1]] - a, cl.x_n[cl.tris[t, 2]] - a)
    A = f64(0.5) * wp.length(nr)
    cl.dA[t] = A
    cl.dn[t] = nr / (f64(2.0) * A)
    nn = nr / (f64(2.0) * A)
    cl.dA32[t] = float(A)
    cl.dn32[t] = wp.vec3(float(nn[0]), float(nn[1]), float(nn[2]))


@wp.kernel
def k_copy_v3(src: wp.array(dtype=vec3d), dst: wp.array(dtype=vec3d)):
    i = wp.tid()
    dst[i] = src[i]


@wp.kernel
def k_velocity(cl: Cloth):
    i = wp.tid()
    cl.v[i] = (cl.x[i] - cl.x_n[i]) / cl.h[0]


# ------------------------------------------------------------------------------------------------ kernels: detection
@wp.kernel
def k_tri_boxes(cl: Cloth, lo: wp.array(dtype=wp.vec3), hi: wp.array(dtype=wp.vec3)):
    t = wp.tid()
    a = cl.x[cl.tris[t, 0]]
    b = cl.x[cl.tris[t, 1]]
    c = cl.x[cl.tris[t, 2]]
    mn = wp.min(wp.min(a, b), c)
    mx = wp.max(wp.max(a, b), c)
    e = float(1e-6)
    lo[t] = wp.vec3(float(mn[0]) - e, float(mn[1]) - e, float(mn[2]) - e)
    hi[t] = wp.vec3(float(mx[0]) + e, float(mx[1]) + e, float(mx[2]) + e)


@wp.kernel
def k_edge_boxes(cl: Cloth, lo: wp.array(dtype=wp.vec3), hi: wp.array(dtype=wp.vec3)):
    k = wp.tid()
    a = cl.x[cl.edges[k, 0]]
    b = cl.x[cl.edges[k, 1]]
    mn = wp.min(a, b)
    mx = wp.max(a, b)
    e = float(1e-6)
    lo[k] = wp.vec3(float(mn[0]) - e, float(mn[1]) - e, float(mn[2]) - e)
    hi[k] = wp.vec3(float(mx[0]) + e, float(mx[1]) + e, float(mx[2]) + e)


@wp.func
def add_pair(pr: Pairs, kind: int, idx: vec4i, o: int, xi: f64, kap: f64, eps: f64):
    s = wp.atomic_add(pr.count, 0, 1)
    if s < pr.cap:
        pr.kind[s] = kind
        pr.idx[s] = idx
        pr.ob[s] = o
        pr.xi[s] = xi
        pr.kap[s] = kap
        pr.eps[s] = eps
    else:
        wp.atomic_add(pr.overflow, 0, 1)


@wp.kernel
def k_detect_vt(cl: Cloth, ob: Obst, pr: Pairs, st: Sett, bvh: wp.uint64, R: float):
    i = wp.tid()
    p = cl.x[i]
    lo = wp.vec3(float(p[0]) - R, float(p[1]) - R, float(p[2]) - R)
    hi = wp.vec3(float(p[0]) + R, float(p[1]) + R, float(p[2]) + R)
    q = wp.bvh_query_aabb(bvh, lo, hi)
    t = int(0)
    while wp.bvh_query_next(q, t):
        a = cl.tris[t, 0]
        b = cl.tris[t, 1]
        c = cl.tris[t, 2]
        if a == i or b == i or c == i:
            continue
        Ya = v32(cl.x[a] - p)
        Yb = v32(cl.x[b] - p)
        Yc = v32(cl.x[c] - p)
        bc = pt_bary32(wp.vec3(0.0), Ya, Yb, Yc)
        d = f64(wp.length(bc[0] * Ya + bc[1] * Yb + bc[2] * Yc))
        if d - st.xi_self < st.rq:
            add_pair(pr, 0, vec4i(i, a, b, c), -1, st.xi_self, st.kap_self, f64(0.0))


@wp.kernel
def k_detect_ee(cl: Cloth, ob: Obst, pr: Pairs, st: Sett, bvh: wp.uint64, R: float):
    k = wp.tid()
    i0 = cl.edges[k, 0]
    i1 = cl.edges[k, 1]
    a = cl.x[i0]
    b = cl.x[i1]
    mn = wp.min(a, b)
    mx = wp.max(a, b)
    lo = wp.vec3(float(mn[0]) - R, float(mn[1]) - R, float(mn[2]) - R)
    hi = wp.vec3(float(mx[0]) + R, float(mx[1]) + R, float(mx[2]) + R)
    q = wp.bvh_query_aabb(bvh, lo, hi)
    j = int(0)
    while wp.bvh_query_next(q, j):
        if j <= k:
            continue
        j0 = cl.edges[j, 0]
        j1 = cl.edges[j, 1]
        if j0 == i0 or j0 == i1 or j1 == i0 or j1 == i1:
            continue
        Y1 = v32(b - a)
        Y2 = v32(cl.x[j0] - a)
        Y3 = v32(cl.x[j1] - a)
        s, t = ee_st32(wp.vec3(0.0), Y1, Y2, Y3)
        rr = s * Y1 - (1.0 - t) * Y2 - t * Y3
        if f64(wp.length(rr)) - st.xi_self < st.rq:
            add_pair(pr, 1, vec4i(i0, i1, j0, j1), -1, st.xi_self, st.kap_self, f64(1e-3) * cl.rl2[k] * cl.rl2[j])


@wp.kernel
def k_obst_boxes(ob: Obst):
    o = wp.tid()
    v0 = ob.v_off[o]
    mn = ob.V[v0]
    mx = ob.V[v0]
    for k in range(1, ob.v_cnt[o]):
        mn = wp.min(mn, ob.V[v0 + k])
        mx = wp.max(mx, ob.V[v0 + k])
    ob.lo[o] = mn
    ob.hi[o] = mx


@wp.func
def near_box(p: vec3d, lo: vec3d, hi: vec3d, R: f64):
    return p[0] >= lo[0] - R and p[0] <= hi[0] + R and p[1] >= lo[1] - R and p[1] <= hi[1] + R and p[2] >= lo[2] - R and p[2] <= hi[2] + R


@wp.kernel
def k_detect_obst_points(cl: Cloth, ob: Obst, pr: Pairs, st: Sett):
    i = wp.tid()
    p = cl.x[i]
    for o in range(ob.nob):
        xi = ob.xi[o]
        if not near_box(p, ob.lo[o], ob.hi[o], st.rq + xi + f64(1e-9)):
            continue
        if ob.t_cnt[o] > 0:
            ii, w, d = po_resolve(p, o, cl, ob, i)
            if d - xi < st.rq:
                add_pair(pr, 3, vec4i(i, i, i, i), o, xi, ob.kap[o], f64(0.0))
        else:
            for k in range(ob.e_cnt[o]):
                a = ob.edges[ob.e_off[o] + k, 0]
                b = ob.edges[ob.e_off[o] + k, 1]
                Va = ob.V[a]
                Vb = ob.V[b]
                e = Vb - Va
                t = wp.clamp(wp.dot(p - Va, e) / wp.dot(e, e), f64(0.0), f64(1.0))
                d = wp.length(p - Va - t * e)
                if d - xi < st.rq:
                    add_pair(pr, 2, vec4i(i, cl.n + a, cl.n + b, cl.n + b), o, xi, ob.kap[o], f64(0.0))


@wp.kernel
def k_detect_obst_edges(cl: Cloth, ob: Obst, pr: Pairs, st: Sett):
    k = wp.tid()
    i0 = cl.edges[k, 0]
    i1 = cl.edges[k, 1]
    A = cl.x[i0]
    B = cl.x[i1]
    for o in range(ob.nob):
        xi = ob.xi[o]
        R = st.rq + xi + f64(1e-9)
        lo = ob.lo[o]
        hi = ob.hi[o]
        if wp.min(A[0], B[0]) > hi[0] + R or wp.max(A[0], B[0]) < lo[0] - R:
            continue
        if wp.min(A[1], B[1]) > hi[1] + R or wp.max(A[1], B[1]) < lo[1] - R:
            continue
        if wp.min(A[2], B[2]) > hi[2] + R or wp.max(A[2], B[2]) < lo[2] - R:
            continue
        for m in range(ob.e_cnt[o]):
            a = ob.edges[ob.e_off[o] + m, 0]
            b = ob.edges[ob.e_off[o] + m, 1]
            Y1 = v32(B - A)
            Y2 = v32(ob.V[a] - A)
            Y3 = v32(ob.V[b] - A)
            s, t = ee_st32(wp.vec3(0.0), Y1, Y2, Y3)
            rr = s * Y1 - (1.0 - t) * Y2 - t * Y3
            if f64(wp.length(rr)) - xi < st.rq:
                lob = wp.length_sq(ob.V[a] - ob.V[b])
                add_pair(pr, 1, vec4i(i0, i1, cl.n + a, cl.n + b), o, xi, ob.kap[o], f64(1e-3) * cl.rl2[k] * lob)


@wp.kernel
def k_detect_obst_corners(cl: Cloth, ob: Obst, pr: Pairs, st: Sett):
    t = wp.tid()
    a = cl.tris[t, 0]
    b = cl.tris[t, 1]
    c = cl.tris[t, 2]
    Xa = cl.x[a]
    Xb = cl.x[b]
    Xc = cl.x[c]
    mn = wp.min(wp.min(Xa, Xb), Xc)
    mx = wp.max(wp.max(Xa, Xb), Xc)
    for o in range(ob.nob):
        if ob.t_cnt[o] == 0:
            continue
        xi = ob.xi[o]
        R = st.rq + xi + f64(1e-9)
        lo = ob.lo[o]
        hi = ob.hi[o]
        if mn[0] > hi[0] + R or mx[0] < lo[0] - R or mn[1] > hi[1] + R or mx[1] < lo[1] - R or mn[2] > hi[2] + R or mx[2] < lo[2] - R:
            continue
        for k in range(ob.v_cnt[o]):
            kv = ob.v_off[o] + k
            P = ob.V[kv]
            Ya = v32(Xa - P)
            Yb = v32(Xb - P)
            Yc = v32(Xc - P)
            bc = pt_bary32(wp.vec3(0.0), Ya, Yb, Yc)
            d = f64(wp.length(bc[0] * Ya + bc[1] * Yb + bc[2] * Yc))
            if d - xi < st.rq:
                add_pair(pr, 0, vec4i(cl.n + kv, a, b, c), o, xi, ob.kap[o], f64(0.0))


@wp.kernel
def k_planes(cl: Cloth, ob: Obst, pr: Pairs, st: Sett):
    """DAT plane of every pair (Newton place_dat_division_plane): normal from side B to side A at the detection positions, the
    gap split in proportion to the wanted approaches (cloth: y - x, obstacles: target - current), each side >= min_share."""
    p = wp.tid()
    if p >= wp.min(pr.count[0], pr.cap):
        return
    zero = f64(0.0)
    kind = pr.kind[p]
    o = pr.ob[p]
    idx = pr.idx[p]
    ii, w, r, d = pair_geom(kind, idx, o, -1, cl, ob)
    gap = d - pr.xi[p]
    nrm = r / d
    aA = zero
    aB = zero
    nA = 1
    if kind == 1:
        nA = 2
    for sl in range(4):
        j = idx[sl]
        if kind == 3 and sl > 0:
            continue
        if kind == 2 and sl == 3:
            continue
        wnt = vec3d(zero, zero, zero)
        if j < cl.n:
            wnt = cl.y[j] - cl.x[j]
        else:
            wnt = ob.Vt[j - cl.n] - ob.V[j - cl.n]
        if sl < nA:
            aA = wp.max(aA, -wp.dot(wnt, nrm))
        else:
            aB = wp.max(aB, wp.dot(wnt, nrm))
    if kind == 3:
        for k in range(ob.v_cnt[o]):
            kv = ob.v_off[o] + k
            aB = wp.max(aB, wp.dot(ob.Vt[kv] - ob.V[kv], nrm))
    tiny = f64(1e-6) * gap               # wanted approaches below a micro-fraction of the gap count as none (round-off)
    if aA < tiny:
        aA = zero
    if aB < tiny:
        aB = zero
    lam = f64(0.5)
    if aA + aB > zero:
        lam = aB / (aA + aB)
    lam = wp.clamp(lam, st.min_share, f64(1.0) - st.min_share)
    pr.nrm[p] = nrm
    pr.cA[p] = st.relax * (f64(1.0) - lam) * gap
    pr.cB[p] = st.relax * lam * gap


@wp.kernel
def k_lists(cl: Cloth, pr: Pairs):
    p = wp.tid()
    if p >= wp.min(pr.count[0], pr.cap):
        return
    idx = pr.idx[p]
    kind = pr.kind[p]
    for sl in range(4):
        j = idx[sl]
        if j >= cl.n:
            continue
        if kind == 3 and sl > 0:
            continue
        dup = bool(False)
        for s2 in range(sl):
            if idx[s2] == j:
                dup = True
        if dup:
            continue
        s = wp.atomic_add(pr.vcnt, j, 1)
        if s < pr.vc:
            pr.vlist[j * pr.vc + s] = p
        else:
            wp.atomic_add(pr.overflow, 0, 1)


@wp.func
def key_less(ka: int, ia: vec4i, oa: int, kb: int, ib: vec4i, ob_: int):
    """Order of pairs (kind, members, obstacle): deterministic sums over a vertex's pairs."""
    if ka != kb:
        return ka < kb
    for s in range(4):
        if ia[s] != ib[s]:
            return ia[s] < ib[s]
    return oa < ob_


@wp.kernel
def k_sort_pairs(pr: Pairs):
    i = wp.tid()
    base = i * pr.vc
    nl = wp.min(pr.vcnt[i], pr.vc)
    for a in range(1, nl):
        pa = pr.vlist[base + a]
        b = a - 1
        while b >= 0:
            pb = pr.vlist[base + b]
            if key_less(pr.kind[pa], pr.idx[pa], pr.ob[pa], pr.kind[pb], pr.idx[pb], pr.ob[pb]):
                pr.vlist[base + b + 1] = pb
                b -= 1
            else:
                break
        pr.vlist[base + b + 1] = pa


@wp.kernel
def k_sort_fric(fr: Fric):
    i = wp.tid()
    base = i * fr.vc
    nl = wp.min(fr.vcnt[i], fr.vc)
    for a in range(1, nl):
        pa = fr.vlist[base + a]
        b = a - 1
        while b >= 0:
            pb = fr.vlist[base + b]
            if key_less(fr.kind[pa], fr.idx[pa], fr.ob[pa], fr.kind[pb], fr.idx[pb], fr.ob[pb]):
                fr.vlist[base + b + 1] = pb
                b -= 1
            else:
                break
        fr.vlist[base + b + 1] = pa


@wp.kernel
def k_lag_friction(cl: Cloth, ob: Obst, pr: Pairs, fr: Fric, st: Sett, ovf: wp.array(dtype=wp.int32)):
    """Lagged friction data of the pairs active at the start of the step (normal force, tangent basis, weights)."""
    p = wp.tid()
    if p >= wp.min(pr.count[0], pr.cap):
        return
    kind = pr.kind[p]
    o = pr.ob[p]
    mu = st.mu_self
    if o >= 0:
        mu = ob.mu[o]
    ii, w, r, d = pair_geom(kind, pr.idx[p], o, -1, cl, ob)
    s = d - pr.xi[p]
    if s >= st.dhat or mu <= f64(0.0):
        return
    b, b1, b2 = barrier3(s, st.dhat)
    mol, dm, dc0, dc1, dc2, dc3 = mollifier(kind, ii, pr.eps[p], -1, cl, ob)
    lam = -pr.kap[p] * b1 * mol
    nrm = r / d
    aa = vec3d(f64(1.0), f64(0.0), f64(0.0))
    if wp.abs(nrm[0]) >= f64(0.9):
        aa = vec3d(f64(0.0), f64(1.0), f64(0.0))
    t1 = wp.normalize(wp.cross(nrm, aa))
    t2 = wp.cross(nrm, t1)
    q = wp.atomic_add(fr.count, 0, 1)
    if q >= fr.cap:
        wp.atomic_add(ovf, 0, 1)
        return
    fr.kind[q] = kind
    fr.ob[q] = o
    fr.idx[q] = ii
    fr.w[q] = w
    fr.t1[q] = t1
    fr.t2[q] = t2
    fr.ml[q] = mu * lam
    if o >= 0:
        fr.ev[q] = ob.ev[o]
    else:
        fr.ev[q] = st.eps_v
    for sl in range(4):
        j = ii[sl]
        if j >= cl.n or w[sl] == f64(0.0):
            continue
        dup = bool(False)
        for s2 in range(sl):
            if ii[s2] == j:
                dup = True
        if dup:
            continue
        k = wp.atomic_add(fr.vcnt, j, 1)
        if k < fr.vc:
            fr.vlist[j * fr.vc + k] = q
        else:
            wp.atomic_add(ovf, 0, 1)


# ------------------------------------------------------------------------------------------------ kernels: obstacles
@wp.kernel
def k_alpha_cap(ob: Obst, st: Sett):
    o = wp.tid()
    m = f64(0.0)
    for k in range(ob.v_cnt[o]):
        kv = ob.v_off[o] + k
        m = wp.max(m, wp.length(ob.Vt[kv] - ob.Vref[kv]))
    a = f64(1.0)
    if m > st.cap_len:
        a = st.cap_len / m
    ob.alpha[o] = a


@wp.kernel
def k_alpha_pairs(cl: Cloth, ob: Obst, pr: Pairs):
    p = wp.tid()
    if p >= wp.min(pr.count[0], pr.cap):
        return
    o = pr.ob[p]
    if o < 0:
        return
    kind = pr.kind[p]
    idx = pr.idx[p]
    nrm = pr.nrm[p]
    zero = f64(0.0)
    aA = zero
    aB = zero
    nA = 1
    if kind == 1:
        nA = 2
    for sl in range(4):
        j = idx[sl]
        if j < cl.n:
            continue
        if kind == 2 and sl == 3:
            continue
        dv = ob.Vt[j - cl.n] - ob.Vref[j - cl.n]
        if sl < nA:
            aA = wp.max(aA, -wp.dot(dv, nrm))
        else:
            aB = wp.max(aB, wp.dot(dv, nrm))
    if kind == 3:
        for k in range(ob.v_cnt[o]):
            kv = ob.v_off[o] + k
            aB = wp.max(aB, wp.dot(ob.Vt[kv] - ob.Vref[kv], nrm))
    if aA > pr.cA[p]:
        wp.atomic_min(ob.alpha, o, pr.cA[p] / aA)
    if aB > pr.cB[p]:
        wp.atomic_min(ob.alpha, o, pr.cB[p] / aB)


@wp.kernel
def k_obst_move(ob: Obst):
    k = wp.tid()
    a = ob.alpha[ob.v_obj[k]]
    ob.V[k] = ob.Vref[k] + a * (ob.Vt[k] - ob.Vref[k])


# ------------------------------------------------------------------------------------------------ kernels: iterations
@wp.kernel
def k_init(cl: Cloth, pr: Pairs, st: Sett):
    i = wp.tid()
    if cl.fixed[i] != 0:
        return
    D = truncate(i, v32(cl.y[i] - cl.xref[i]), cl, pr, st)
    set_x(i, cl.xref[i] + v64(D), cl)


TILE = 16                        # lanes per vertex in the tiled solve (a block of threads per vertex, as Newton's tile solve)


@wp.kernel
def k_solve(ids: wp.array(dtype=wp.int32), c: int, cl: Cloth, ob: Obst, pr: Pairs, fr: Fric, st: Sett):
    """One VBD block step of every vertex of colour c: the lanes of a block share the vertex's terms, the block sums them
    (fixed reduction tree: deterministic); Newton step of the 3 x 3 block, DAT truncation, and for vertices with contact pairs
    a backtracking (Armijo) line search on the vertex's local incremental potential."""
    blk, lane = wp.tid()
    i = ids[blk]
    g, H = lane_terms(i, c, lane, TILE, cl, ob, pr, fr, st)
    gs = wp.tile_sum(wp.tile(g, preserve_type=True))
    Hs = wp.tile_sum(wp.tile(H, preserve_type=True))
    G = gs[0]
    dx = -(wp.inverse(Hs[0]) * G)
    Dc = v32(cl.x[i] - cl.xref[i])
    D = Dc + dx
    t = float(1.0)
    for k in range(lane, wp.min(pr.vcnt[i], pr.vc), TILE):
        t = wp.min(t, plane_t(i, k, D, pr))
    tm = wp.tile_min(wp.tile(t))
    D = tm[0] * D
    L = wp.length(D)
    cap = float(st.cap_len)
    if L > cap:
        D = D * (cap / L)
    step = D - Dc
    if pr.vcnt[i] + fr.vcnt[i] > 0:
        # line search (uniform over the block): E(alpha) - E(0) <= 1e-4 alpha g.step
        Xi = cl.x[i]
        di = cl.dl[i]
        e0 = wp.tile_sum(wp.tile(lane_energy(i, c, lane, TILE, Xi, di, cl, ob, pr, fr, st)))
        gq = wp.tile_sum(wp.tile(lane_quad_grad(i, lane, TILE, cl), preserve_type=True))
        h = float(cl.h[0])
        cq = 0.5 * (float(cl.m[i]) / (h * h) + float(cl.q_diag[i])) * wp.dot(step, step)
        lq = wp.dot(gq[0], step)
        slope = wp.dot(G, step)
        alpha = float(1.0)
        ok = int(0)
        for it in range(8):                      # the test result is the same on all lanes (block sums): uniform exit
            e1 = wp.tile_sum(wp.tile(lane_energy(i, c, lane, TILE, Xi + v64(alpha * step), di + alpha * step, cl, ob, pr, fr, st)))
            dE = e1[0] - e0[0] + alpha * lq + alpha * alpha * cq
            if dE <= 1.0e-4 * alpha * slope:
                ok = 1
                break
            alpha = 0.5 * alpha
        if ok == 0:
            alpha = 0.0
        step = alpha * step
    if lane == 0 and cl.fixed[i] == 0:
        set_x(i, cl.x[i] + v64(step), cl)


@wp.kernel
def k_residual(cl: Cloth, ob: Obst, pr: Pairs, fr: Fric, st: Sett, out: wp.array(dtype=f64)):
    i, lane = wp.tid()
    g, H = lane_terms(i, -1, lane, TILE, cl, ob, pr, fr, st)
    gs = wp.tile_sum(wp.tile(g, preserve_type=True))
    if lane == 0:
        if cl.fixed[i] != 0:
            out[i] = f64(0.0)
        else:
            out[i] = f64(wp.length(gs[0]))


@wp.kernel
def k_count_active(cl: Cloth, ob: Obst, pr: Pairs, st: Sett, cnt: wp.array(dtype=wp.int32)):
    p = wp.tid()
    if p >= wp.min(pr.count[0], pr.cap):
        return
    ii, w, r, d = pair_geom(pr.kind[p], pr.idx[p], pr.ob[p], -1, cl, ob)
    if d - pr.xi[p] < st.dhat:
        wp.atomic_add(cnt, 0, 1)


# ------------------------------------------------------------------------------------------------ kernels: outputs
@wp.func
def owner(ii: vec4i, w: vec4d, n: int):
    """Lowest cloth member with a nonzero weight (the vertex that reports the pair's force on the obstacle)."""
    o = int(1 << 30)
    for s in range(4):
        if ii[s] < n and w[s] != f64(0.0):
            o = wp.min(o, ii[s])
    return o


@wp.kernel
def k_obst_force(cl: Cloth, ob: Obst, pr: Pairs, fr: Fric, st: Sett, Fv: wp.array2d(dtype=vec3d), Mv: wp.array2d(dtype=vec3d)):
    """Per vertex: the force of its pairs (those it owns) on each obstacle and the sum of V x F over the obstacle vertices."""
    i = wp.tid()
    zero = f64(0.0)
    z = vec3d(zero, zero, zero)
    for o in range(ob.nob):
        Fv[i, o] = z
        Mv[i, o] = z
    for k in range(wp.min(pr.vcnt[i], pr.vc)):
        p = pr.vlist[i * pr.vc + k]
        o = pr.ob[p]
        if o < 0:
            continue
        kind = pr.kind[p]
        ii, w, r, d = pair_geom(kind, pr.idx[p], o, -1, cl, ob)
        if owner(ii, vec4d(f64(1.0), f64(1.0), f64(1.0), f64(1.0)), cl.n) != i:
            continue
        s = d - pr.xi[p]
        if s >= st.dhat:
            continue
        b, b1, b2 = barrier3(s, st.dhat)
        mol, dm, dc0, dc1, dc2, dc3 = mollifier(kind, ii, pr.eps[p], -1, cl, ob)
        u = r / d
        kap = pr.kap[p]
        for sl in range(4):
            j = ii[sl]
            if j < cl.n:
                continue
            if kind == 2 and sl == 3:
                continue
            G = (mol * kap * b1 * w[sl]) * u
            if dm != zero:
                G = G + (kap * b * dm) * vsel(sl, dc0, dc1, dc2, dc3)
            Fv[i, o] = Fv[i, o] - G
            Mv[i, o] = Mv[i, o] - wp.cross(ob.V[j - cl.n], G)
    for k in range(wp.min(fr.vcnt[i], fr.vc)):
        q = fr.vlist[i * fr.vc + k]
        o = fr.ob[q]
        if o < 0:
            continue
        ii = fr.idx[q]
        w = fr.w[q]
        if owner(ii, w, cl.n) != i:
            continue
        gt, Ht = fric_eval(q, -1, cl, ob, fr, st)
        for sl in range(4):
            j = ii[sl]
            if j < cl.n or w[sl] == zero:
                continue
            G = w[sl] * gt
            Fv[i, o] = Fv[i, o] - G
            Mv[i, o] = Mv[i, o] - wp.cross(ob.V[j - cl.n], G)


@wp.kernel
def k_reduce_v3(src: wp.array2d(dtype=vec3d), n: int, chunk: int, dst: wp.array2d(dtype=vec3d)):
    """dst[ch, o] = sum of src[i, o] over the fixed vertex chunk ch, in index order (deterministic)."""
    ch, o = wp.tid()
    acc = vec3d(f64(0.0), f64(0.0), f64(0.0))
    for i in range(ch * chunk, wp.min((ch + 1) * chunk, n)):
        acc = acc + src[i, o]
    dst[ch, o] = acc


@wp.kernel
def k_reduce_m3(src: wp.array3d(dtype=mat33d), n: int, chunk: int, dst: wp.array3d(dtype=mat33d)):
    ch, a, b = wp.tid()
    acc = mat33d()
    for i in range(ch * chunk, wp.min((ch + 1) * chunk, n)):
        acc = acc + src[i, a, b]
    dst[ch, a, b] = acc


@wp.func
def kpick(a: int, K0: mat33d, K1: mat33d, K2: mat33d, K3: mat33d):
    if a == 0:
        return K0
    if a == 1:
        return K1
    if a == 2:
        return K2
    return K3


@wp.kernel
def k_tangent(cl: Cloth, ob: Obst, pr: Pairs, fr: Fric, st: Sett, slot: wp.array(dtype=wp.int32), S: wp.array3d(dtype=mat33d)):
    """Per vertex: its contributions to the vertex-block Schur complement K_oo - K_oi H_ii^-1 K_io (4 x 4 blocks of 3 x 3,
    obstacle slots given by ``slot``)."""
    i = wp.tid()
    zero = f64(0.0)
    Z = mat33d()
    for a0 in range(4):
        for b0 in range(4):
            S[i, a0, b0] = Z
    if cl.fixed[i] != 0:
        return
    K0 = Z
    K1 = Z
    K2 = Z
    K3 = Z
    any_ = bool(False)
    for k in range(wp.min(pr.vcnt[i], pr.vc)):
        p = pr.vlist[i * pr.vc + k]
        o = pr.ob[p]
        if o < 0:
            continue
        a = slot[o]
        if a < 0:
            continue
        kind = pr.kind[p]
        ii, w, r, d = pair_geom(kind, pr.idx[p], o, -1, cl, ob)
        s = d - pr.xi[p]
        if s >= st.dhat:
            continue
        b, b1, b2 = barrier3(s, st.dhat)
        mol, dm, dc0, dc1, dc2, dc3 = mollifier(kind, ii, pr.eps[p], -1, cl, ob)
        u = r / d
        Hl = (mol * pr.kap[p] * b2) * wp.outer(u, u)
        wi = zero
        wo = zero
        for sl in range(4):
            if ii[sl] == i:
                wi = wi + w[sl]
            if ii[sl] >= cl.n and not (kind == 2 and sl == 3):
                wo = wo + w[sl]
        Kio = (wi * wo) * Hl
        if a == 0:
            K0 = K0 + Kio
        elif a == 1:
            K1 = K1 + Kio
        elif a == 2:
            K2 = K2 + Kio
        else:
            K3 = K3 + Kio
        any_ = True
        if owner(ii, vec4d(f64(1.0), f64(1.0), f64(1.0), f64(1.0)), cl.n) == i:
            S[i, a, a] = S[i, a, a] + (wo * wo) * Hl
    for k in range(wp.min(fr.vcnt[i], fr.vc)):
        q = fr.vlist[i * fr.vc + k]
        o = fr.ob[q]
        if o < 0:
            continue
        a = slot[o]
        if a < 0:
            continue
        ii = fr.idx[q]
        w = fr.w[q]
        gt, Ht = fric_eval(q, -1, cl, ob, fr, st)
        wi = zero
        wo = zero
        for sl in range(4):
            if ii[sl] == i:
                wi = wi + w[sl]
            if ii[sl] >= cl.n:
                wo = wo + w[sl]
        Kio = (wi * wo) * Ht
        if a == 0:
            K0 = K0 + Kio
        elif a == 1:
            K1 = K1 + Kio
        elif a == 2:
            K2 = K2 + Kio
        else:
            K3 = K3 + Kio
        any_ = True
        if owner(ii, w, cl.n) == i:
            S[i, a, a] = S[i, a, a] + (wo * wo) * Ht
    if not any_:
        return
    g, Hii = vertex_block(i, -1, cl, ob, pr, fr, st)
    Hinv = wp.inverse(Hii)
    for a1 in range(4):
        Ka = kpick(a1, K0, K1, K2, K3)
        for b1_ in range(4):
            S[i, a1, b1_] = S[i, a1, b1_] - wp.transpose(Ka) * Hinv * kpick(b1_, K0, K1, K2, K3)


@wp.kernel
def k_pad_flag(pr: Pairs, fr: Fric, pd: Pad):
    i = wp.tid()
    f = int(0)
    if pd.on[0] != 0:
        for k in range(wp.min(pr.vcnt[i], pr.vc)):
            o = pr.ob[pr.vlist[i * pr.vc + k]]
            if o >= 0:
                if pd.pad_of[o] >= 0:
                    f = 1
        for k in range(wp.min(fr.vcnt[i], fr.vc)):
            o = fr.ob[fr.vlist[i * fr.vc + k]]
            if o >= 0:
                if pd.pad_of[o] >= 0:
                    f = 1
    pd.flag[i] = f


@wp.kernel
def k_pad_accum(cl: Cloth, ob: Obst, pr: Pairs, fr: Fric, st: Sett, pd: Pad):
    """Per vertex: force of its pairs on each finger (pairs it owns), and its contribution to the stiffness of the finger block:
    the pairs' stiffness against the fingers' translation, with the point-against-finger pairs (one cloth member) condensed,
    K_ff - K_fi H_ii^-1 K_if (2 x 2 blocks of 3 x 3; H_ii the vertex's VBD block, which contains those pairs, so the
    condensed term stays positive semi-definite): the finger block's Newton matrix accounts for the cloth vertices that move
    with the fingers (a better block Hessian; the minimum is unchanged)."""
    iv = wp.tid()
    if pd.flag[iv] == 0:
        return
    i = iv
    sl_out = pd.slot[iv] - 1
    zero = f64(0.0)
    z = vec3d(zero, zero, zero)
    Z = mat33d()
    pd.Pv[sl_out, 0] = z
    pd.Pv[sl_out, 1] = z
    for q4 in range(4):
        pd.Kv[sl_out, q4] = Z
    if cl.fixed[i] != 0:
        return
    K0 = Z
    K1 = Z
    any_ = bool(False)
    for k in range(wp.min(pr.vcnt[i], pr.vc)):
        p = pr.vlist[i * pr.vc + k]
        o = pr.ob[p]
        if o < 0:
            continue
        a = pd.pad_of[o]
        if a < 0:
            continue
        kind = pr.kind[p]
        ii, w, r, d = pair_geom(kind, pr.idx[p], o, -1, cl, ob)
        s = d - pr.xi[p]
        if s >= st.dhat:
            continue
        b, b1, b2 = barrier3(s, st.dhat)
        mol, dm, dc0, dc1, dc2, dc3 = mollifier(kind, ii, pr.eps[p], -1, cl, ob)
        u = r / d
        kap = pr.kap[p]
        wo = zero
        wi = zero
        Fo = z
        for sl in range(4):
            if ii[sl] == i:
                wi = wi + w[sl]
            if ii[sl] < cl.n:
                continue
            if kind == 2 and sl == 3:
                continue
            G = (mol * kap * b1 * w[sl]) * u
            if dm != zero:
                G = G + (kap * b * dm) * vsel(sl, dc0, dc1, dc2, dc3)
            Fo = Fo - G
            wo = wo + w[sl]
        Hl = (mol * kap * b2) * wp.outer(u, u)
        if kind == 3:                       # point against the finger as a whole: condensed onto the finger (one member)
            if a == 0:
                K0 = K0 + (wi * wo) * Hl
            else:
                K1 = K1 + (wi * wo) * Hl
            any_ = True
        if owner(ii, vec4d(f64(1.0), f64(1.0), f64(1.0), f64(1.0)), cl.n) == i:
            pd.Pv[sl_out, a] = pd.Pv[sl_out, a] + Fo
            pd.Kv[sl_out, 3 * a] = pd.Kv[sl_out, 3 * a] + (wo * wo) * Hl
    for k in range(wp.min(fr.vcnt[i], fr.vc)):
        q = fr.vlist[i * fr.vc + k]
        o = fr.ob[q]
        if o < 0:
            continue
        a = pd.pad_of[o]
        if a < 0:
            continue
        ii = fr.idx[q]
        w = fr.w[q]
        gt, Ht = fric_eval(q, -1, cl, ob, fr, st)
        wo = zero
        wi = zero
        for sl in range(4):
            if ii[sl] == i:
                wi = wi + w[sl]
            if ii[sl] >= cl.n:
                wo = wo + w[sl]
        if fr.kind[q] == 3:
            if a == 0:
                K0 = K0 + (wi * wo) * Ht
            else:
                K1 = K1 + (wi * wo) * Ht
            any_ = True
        if owner(ii, w, cl.n) == i:
            pd.Pv[sl_out, a] = pd.Pv[sl_out, a] - wo * gt
            pd.Kv[sl_out, 3 * a] = pd.Kv[sl_out, 3 * a] + (wo * wo) * Ht
    if not any_:
        return
    g, Hii = vertex_block(i, -1, cl, ob, pr, fr, st)
    Hinv = wp.inverse(Hii)
    pd.Kv[sl_out, 0] = pd.Kv[sl_out, 0] - wp.transpose(K0) * Hinv * K0
    pd.Kv[sl_out, 1] = pd.Kv[sl_out, 1] - wp.transpose(K0) * Hinv * K1
    pd.Kv[sl_out, 2] = pd.Kv[sl_out, 2] - wp.transpose(K1) * Hinv * K0
    pd.Kv[sl_out, 3] = pd.Kv[sl_out, 3] - wp.transpose(K1) * Hinv * K1


@wp.kernel
def k_reduce_m33(src: wp.array2d(dtype=mat33d), n: int, chunk: int, dst: wp.array2d(dtype=mat33d)):
    ch, o = wp.tid()
    acc = mat33d()
    for i in range(ch * chunk, wp.min((ch + 1) * chunk, n)):
        acc = acc + src[i, o]
    dst[ch, o] = acc


@wp.func
def gblock(G: wp.array(dtype=f64), r: int, c: int):
    return mat33d(G[6 * r + c], G[6 * r + c + 1], G[6 * r + c + 2], G[6 * (r + 1) + c], G[6 * (r + 1) + c + 1],
                  G[6 * (r + 1) + c + 2], G[6 * (r + 2) + c], G[6 * (r + 2) + c + 1], G[6 * (r + 2) + c + 2])


PADT = 32                      # threads of the finger block reduction


@wp.kernel
def k_pad_solve(ob: Obst, pd: Pad, n: int):
    """Sum of the per-vertex finger forces and condensed stiffness (one block, each lane a fixed strided set of vertices, then
    the block's fixed reduction tree: deterministic), then one Newton step of the 6-dof finger block:
    (Ginv + S) s = Ginv d - F, d the fingers' current translation from the free pose, F the cloth's force on them; the new
    target translation is d - s."""
    blk, lane = wp.tid()
    zero = f64(0.0)
    f0 = vec3d(zero, zero, zero)
    f1 = vec3d(zero, zero, zero)
    k00 = mat33d()
    k01 = mat33d()
    k10 = mat33d()
    k11 = mat33d()
    m = pd.slot[n - 1]
    if pd.on[0] != 0:
        for i in range(lane, m, PADT):
            f0 = f0 + pd.Pv[i, 0]
            f1 = f1 + pd.Pv[i, 1]
            k00 = k00 + pd.Kv[i, 0]
            k01 = k01 + pd.Kv[i, 1]
            k10 = k10 + pd.Kv[i, 2]
            k11 = k11 + pd.Kv[i, 3]
    tf0 = wp.tile_sum(wp.tile(f0, preserve_type=True))
    tf1 = wp.tile_sum(wp.tile(f1, preserve_type=True))
    t00 = wp.tile_sum(wp.tile(k00, preserve_type=True))
    t01 = wp.tile_sum(wp.tile(k01, preserve_type=True))
    t10 = wp.tile_sum(wp.tile(k10, preserve_type=True))
    t11 = wp.tile_sum(wp.tile(k11, preserve_type=True))
    if lane != 0 or pd.on[0] == 0:
        return
    F0 = tf0[0]
    F1 = tf1[0]
    K00 = t00[0]
    K01 = t01[0]
    K10 = t10[0]
    K11 = t11[0]
    d0 = vec3d(zero, zero, zero)
    d1 = vec3d(zero, zero, zero)
    for k in range(pd.fv_off[0], pd.fv_off[1]):
        d0 = d0 + (ob.V[pd.fv[k]] - pd.Vfree[pd.fv[k]])
    for k in range(pd.fv_off[1], pd.fv_off[2]):
        d1 = d1 + (ob.V[pd.fv[k]] - pd.Vfree[pd.fv[k]])
    d0 = d0 / f64(pd.fv_off[1] - pd.fv_off[0])
    d1 = d1 / f64(pd.fv_off[2] - pd.fv_off[1])
    # 6 x 6 system in 3 x 3 blocks (block elimination; Ginv + S is symmetric positive definite)
    G00 = gblock(pd.Ginv, 0, 0)
    G01 = gblock(pd.Ginv, 0, 3)
    G10 = gblock(pd.Ginv, 3, 0)
    G11 = gblock(pd.Ginv, 3, 3)
    b0 = G00 * d0 + G01 * d1 - F0
    b1 = G10 * d0 + G11 * d1 - F1
    A00 = G00 + K00
    A01 = G01 + K01
    A10 = G10 + K10
    A11 = G11 + K11
    A00i = wp.inverse(A00)
    Sc = A11 - A10 * A00i * A01
    x1 = wp.inverse(Sc) * (b1 - A10 * (A00i * b0))
    x0 = A00i * (b0 - A01 * x1)
    pd.delta[0] = d0 - x0
    pd.delta[1] = d1 - x1


@wp.kernel
def k_pad_targets(ob: Obst, pd: Pad):
    k = wp.tid()
    if pd.on[0] == 0:
        return
    a = pd.pad_of[ob.v_obj[k]]
    if a >= 0:
        ob.Vt[k] = pd.Vfree[k] + pd.delta[a]


# ------------------------------------------------------------------------------------------------ the solver
def _f64(a):
    return wp.array(np.ascontiguousarray(a, float), dtype=f64)


def _i32(a):
    return wp.array(np.ascontiguousarray(a, np.int32), dtype=wp.int32)


def _v3(a):
    return wp.array(np.ascontiguousarray(np.asarray(a, float).reshape(-1, 3)), dtype=vec3d)


class ClothVBD:
    """VBD cloth step on the GPU (Warp, float64). Interface of :class:`src.cloth.reference.ClothReference`."""

    def __init__(self, mesh: ClothMesh, params: ClothParams | None = None, obstacles: list | None = None,
                 self_contact: bool = True, settings: VBDSettings | None = None, device: str | None = None,
                 pair_cap_per_vertex: int = 96, diagnostics: bool = True, use_graphs: bool | None = None) -> None:
        self.mesh = mesh
        self.p = params or ClothParams()
        self.vs = settings or VBDSettings()
        self.device = device or ("cuda:0" if wp.is_cuda_available() else "cpu")
        self.diagnostics = diagnostics
        self.use_graphs = (self.device.startswith("cuda") if use_graphs is None else bool(use_graphs))
        self.with_pads = False                # set by set_pads(): the finger blocks are part of the captured iterations
        self._graphs = {}
        f, c = self.p.fabric, self.p.contact
        self.n = n = mesh.n
        self.m = mesh.masses(f.rho_A)
        Qs = mesh.bending_matrix(f.B).tocsr()
        self.topo = topo = build_topology(mesh, Qs)
        self.obstacles = list(obstacles or [])
        self.self_contact = self_contact
        self.fixed = np.zeros(n, bool)
        self.last = StepInfo()
        self.hist = None
        self.tol_f = force_tolerance(self.p, mesh)
        self.t = 0.0
        with wp.ScopedDevice(self.device):
            cl = Cloth()
            cl.n = n
            X = np.asarray(mesh.X, float)
            for nm in ("x", "x_old", "x_n", "y", "xref"):
                setattr(cl, nm, _v3(X))
            cl.v = _v3(np.zeros_like(X))
            cl.m = _f64(self.m)
            cl.fixed = _i32(np.zeros(n))
            cl.color_of = _i32(topo.color_of)
            cl.tris = wp.array(np.ascontiguousarray(mesh.tris, np.int32), dtype=wp.int32)
            cl.Dm = wp.array(np.ascontiguousarray(mesh.Dm_inv(), float), dtype=wp.mat22d)
            cl.A0 = _f64(mesh.tri_areas())
            cl.Dm32 = wp.array(np.ascontiguousarray(mesh.Dm_inv(), np.float32), dtype=wp.mat22)
            cl.A032 = wp.array(mesh.tri_areas().astype(np.float32), dtype=float)
            cl.dl, cl.yd, cl.bn = (wp.zeros(n, dtype=wp.vec3) for _ in range(3))
            cl.En1, cl.En2 = wp.zeros(len(mesh.tris), dtype=wp.vec3), wp.zeros(len(mesh.tris), dtype=wp.vec3)
            cl.vt_off, cl.vt_tri, cl.vt_loc = _i32(topo.vt_off), _i32(topo.vt_tri), _i32(topo.vt_loc)
            cl.q_off, cl.q_col = _i32(topo.q_off), _i32(topo.q_col)
            cl.q_val, cl.q_diag = _f64(topo.q_val), _f64(topo.q_diag)
            cl.q_val32 = wp.array(topo.q_val.astype(np.float32), dtype=float)
            T = len(mesh.tris)
            cl.dn = _v3(np.zeros((T, 3)))
            cl.dA = _f64(np.zeros(T))
            cl.dn32 = wp.zeros(T, dtype=wp.vec3)
            cl.dA32 = wp.zeros(T, dtype=float)
            cl.edges = wp.array(np.ascontiguousarray(mesh.edges, np.int32), dtype=wp.int32)
            cl.rl2 = _f64(np.sum((mesh.X[mesh.edges[:, 0]] - mesh.X[mesh.edges[:, 1]]) ** 2, axis=1))
            C11, C22, C12, C33 = f.C()
            cl.C11, cl.C22, cl.C12, cl.C33 = f64(C11), f64(C22), f64(C12), f64(C33)
            cl.C11f, cl.C22f, cl.C12f, cl.C33f = float(C11), float(C22), float(C12), float(C33)
            cl.rho_cd = f64(self.p.air.rho * self.p.air.Cd)
            cl.rho_cdf = float(self.p.air.rho * self.p.air.Cd)
            cl.drag = 1 if self.p.drag else 0
            cl.g = vec3d(*[float(v) for v in self.p.solver.gravity])
            cl.h = _f64([self.p.solver.h])
            self.cl = cl
            self._build_obstacles()
            st = Sett()
            st.dhat, st.eps_v, st.rq = f64(c.dhat), f64(self.vs.friction_epsilon), f64(self.vs.r_query)
            st.relax, st.min_share = f64(self.vs.relax), f64(self.vs.min_share)
            st.cap_len = f64(0.5 * self.vs.relax * (self.vs.r_query - c.dhat))
            st.xi_self, st.kap_self, st.mu_self = f64(c.xi_self), f64(c.kappa_self), f64(c.mu_self)
            st.self_contact = 1 if self_contact else 0
            self.st = st
            VC = int(self.vs.cap_per_vertex)
            pr = Pairs()
            pr.cap = int(pair_cap_per_vertex * n + 4096)
            pr.count, pr.overflow = wp.zeros(1, dtype=wp.int32), wp.zeros(1, dtype=wp.int32)
            pr.kind, pr.ob = wp.zeros(pr.cap, dtype=wp.int32), wp.zeros(pr.cap, dtype=wp.int32)
            pr.idx = wp.zeros(pr.cap, dtype=vec4i)
            pr.xi, pr.kap, pr.eps = (wp.zeros(pr.cap, dtype=f64) for _ in range(3))
            pr.nrm = wp.zeros(pr.cap, dtype=vec3d)
            pr.cA, pr.cB = wp.zeros(pr.cap, dtype=f64), wp.zeros(pr.cap, dtype=f64)
            pr.vc = VC
            pr.vcnt = wp.zeros(n, dtype=wp.int32)
            pr.vlist = wp.zeros(n * VC, dtype=wp.int32)
            self.pr = pr
            fr = Fric()
            fr.cap = int(pair_cap_per_vertex * n // 2 + 4096)
            fr.count = wp.zeros(1, dtype=wp.int32)
            fr.kind, fr.ob = wp.zeros(fr.cap, dtype=wp.int32), wp.zeros(fr.cap, dtype=wp.int32)
            fr.idx = wp.zeros(fr.cap, dtype=vec4i)
            fr.w = wp.zeros(fr.cap, dtype=vec4d)
            fr.t1, fr.t2 = wp.zeros(fr.cap, dtype=vec3d), wp.zeros(fr.cap, dtype=vec3d)
            fr.ml = wp.zeros(fr.cap, dtype=f64)
            fr.ev = wp.zeros(fr.cap, dtype=f64)
            fr.vc = VC
            fr.vcnt = wp.zeros(n, dtype=wp.int32)
            fr.vlist = wp.zeros(n * VC, dtype=wp.int32)
            self.fr = fr
            self.fr_ovf = wp.zeros(1, dtype=wp.int32)
            self.colors = [_i32(cc) for cc in topo.colors]
            self.tri_lo, self.tri_hi = wp.zeros(T, dtype=wp.vec3), wp.zeros(T, dtype=wp.vec3)
            E = len(mesh.edges)
            self.edge_lo, self.edge_hi = wp.zeros(E, dtype=wp.vec3), wp.zeros(E, dtype=wp.vec3)
            wp.launch(k_tri_boxes, T, inputs=[cl, self.tri_lo, self.tri_hi])
            wp.launch(k_edge_boxes, E, inputs=[cl, self.edge_lo, self.edge_hi])
            self.bvh_t = wp.Bvh(self.tri_lo, self.tri_hi)
            self.bvh_e = wp.Bvh(self.edge_lo, self.edge_hi)
            self.nch = NCHUNK
            self.chunk = (n + NCHUNK - 1) // NCHUNK
            nob1 = max(self.ob.nob, 1)
            self.Fv, self.Mv = wp.zeros((n, nob1), dtype=vec3d), wp.zeros((n, nob1), dtype=vec3d)
            self.Fp, self.Mp = wp.zeros((NCHUNK, nob1), dtype=vec3d), wp.zeros((NCHUNK, nob1), dtype=vec3d)
            self.Sv = wp.zeros((n, 4, 4), dtype=mat33d)
            self.Sp = wp.zeros((NCHUNK, 4, 4), dtype=mat33d)
            pd = Pad()
            pd.on = wp.zeros(1, dtype=wp.int32)
            pd.pad_of = _i32(-np.ones(nob1))
            pd.Vfree = wp.zeros(max(self.nv_obst, 1), dtype=vec3d)
            pd.fv = wp.zeros(max(self.nv_obst, 1), dtype=wp.int32)
            pd.fv_off = _i32([0, 0, 0])
            pd.Ginv = _f64(np.zeros(36))
            pd.delta = wp.zeros(2, dtype=vec3d)
            pd.Pv, pd.Kv = wp.zeros((n, 2), dtype=vec3d), wp.zeros((n, 4), dtype=mat33d)
            pd.Pp, pd.Kp = wp.zeros((NCHUNK, 2), dtype=vec3d), wp.zeros((NCHUNK, 4), dtype=mat33d)
            pd.flag = wp.zeros(n, dtype=wp.int32)
            pd.slot = wp.zeros(n, dtype=wp.int32)
            self.pd = pd
            self._pad_key = None
            self.res = wp.zeros(n, dtype=f64)
            self.nact = wp.zeros(1, dtype=wp.int32)

    # -------------------------------------------------------------- obstacles
    def _build_obstacles(self):
        c = self.p.contact
        V, vobj, voff, vcnt, toff, tcnt, tris, eoff, ecnt, edges, xi, kap, mu = [], [], [], [], [], [], [], [], [], [], [], [], []
        nv = nt = ne = 0
        for k, o in enumerate(self.obstacles):
            V.append(np.asarray(o.V, float))
            vobj += [k] * len(o.V)
            voff.append(nv)
            vcnt.append(len(o.V))
            tt = np.asarray(o.tris, np.int64).reshape(-1, 3)
            toff.append(nt)
            tcnt.append(len(tt))
            tris.append(tt + nv)
            ee = np.asarray(o.edges, np.int64).reshape(-1, 2)
            eoff.append(ne)
            ecnt.append(len(ee))
            edges.append(ee + nv)
            r = float(o.radius)
            if o.kind == TABLE:
                xi.append(c.xi_obst + r), kap.append(c.kappa_table), mu.append(c.mu_table)
            else:
                xi.append(c.xi_obst + r), kap.append(c.kappa_pad), mu.append(c.mu_pad)
            nv += len(o.V)
            nt += len(tt)
            ne += len(ee)
        ob = Obst()
        ob.nob = len(self.obstacles)
        Va = np.vstack(V) if V else np.zeros((1, 3))
        ob.V, ob.Vref, ob.Vt, ob.Vn = (_v3(Va) for _ in range(4))
        ob.v_obj = _i32(vobj or [0])
        ob.v_off, ob.v_cnt = _i32(voff or [0]), _i32(vcnt or [0])
        ob.t_off, ob.t_cnt = _i32(toff or [0]), _i32(tcnt or [0])
        ob.tris = wp.array(np.ascontiguousarray(np.vstack(tris) if nt else np.zeros((1, 3)), np.int32), dtype=wp.int32)
        ob.e_off, ob.e_cnt = _i32(eoff or [0]), _i32(ecnt or [0])
        ob.edges = wp.array(np.ascontiguousarray(np.vstack(edges) if ne else np.zeros((1, 2)), np.int32), dtype=wp.int32)
        ob.xi, ob.kap, ob.mu = _f64(xi or [0]), _f64(kap or [0]), _f64(mu or [0])
        ob.ev = _f64([self.vs.friction_epsilon if o.kind == TABLE else self.vs.friction_epsilon_pad for o in self.obstacles] or [0])
        ob.lo, ob.hi = _v3(np.zeros((max(ob.nob, 1), 3))), _v3(np.zeros((max(ob.nob, 1), 3)))
        ob.alpha = _f64(np.ones(max(ob.nob, 1)))
        self.ob = ob
        self.nv_obst = nv
        self._voff = voff

    def _obst_all(self, Vlist):
        return np.vstack([np.asarray(V, float) for V in Vlist]) if Vlist else np.zeros((1, 3))

    def set_obstacle(self, k: int, V) -> None:
        V = np.asarray(V, float)
        a = self.ob.V.numpy()
        a[self._voff[k]: self._voff[k] + len(V)] = V
        self.ob.V.assign(a)
        self.obstacles[k].V = V.copy()

    # -------------------------------------------------------------- state
    @property
    def x(self) -> np.ndarray:
        return self.cl.x.numpy().copy()

    @x.setter
    def x(self, a) -> None:
        self.cl.x.assign(np.ascontiguousarray(a, float))

    @property
    def v(self) -> np.ndarray:
        return self.cl.v.numpy().copy()

    @v.setter
    def v(self, a) -> None:
        self.cl.v.assign(np.ascontiguousarray(a, float))

    def set_fixed(self, idx) -> None:
        self.fixed = np.zeros(self.n, bool)
        self.fixed[np.atleast_1d(idx).astype(int)] = True
        self.cl.fixed.assign(self.fixed.astype(np.int32))

    # -------------------------------------------------------------- step pieces
    def _detect(self):
        cl, ob, pr, st = self.cl, self.ob, self.pr, self.st
        n, T, E = self.n, len(self.mesh.tris), len(self.mesh.edges)
        pr.count.zero_()
        pr.vcnt.zero_()
        R = float(self.vs.r_query + self.p.contact.xi_self) * (1.0 + 1e-6) + 1e-7
        if self.self_contact:
            wp.launch(k_tri_boxes, T, inputs=[cl, self.tri_lo, self.tri_hi])
            wp.launch(k_edge_boxes, E, inputs=[cl, self.edge_lo, self.edge_hi])
            self.bvh_t.refit()
            self.bvh_e.refit()
            wp.launch(k_detect_vt, n, inputs=[cl, ob, pr, st, self.bvh_t.id, R])
            wp.launch(k_detect_ee, E, inputs=[cl, ob, pr, st, self.bvh_e.id, R])
        if ob.nob:
            wp.launch(k_obst_boxes, ob.nob, inputs=[ob])
            wp.launch(k_detect_obst_points, n, inputs=[cl, ob, pr, st])
            wp.launch(k_detect_obst_edges, E, inputs=[cl, ob, pr, st])
            wp.launch(k_detect_obst_corners, T, inputs=[cl, ob, pr, st])
        wp.launch(k_planes, pr.cap, inputs=[cl, ob, pr, st])
        wp.launch(k_lists, pr.cap, inputs=[cl, pr])
        wp.launch(k_sort_pairs, n, inputs=[pr])
        if self.with_pads:                    # vertices touching a finger, compacted in index order
            wp.launch(k_pad_flag, n, inputs=[pr, self.fr, self.pd])
            wp.utils.array_scan(self.pd.flag, self.pd.slot, inclusive=True)

    def _advance(self):
        cl, ob, pr, st = self.cl, self.ob, self.pr, self.st
        if not ob.nob:
            return
        wp.copy(ob.Vref, ob.V)
        wp.launch(k_alpha_cap, ob.nob, inputs=[ob, st])
        wp.launch(k_alpha_pairs, pr.cap, inputs=[cl, ob, pr])
        wp.launch(k_obst_move, self.nv_obst, inputs=[ob])

    def _pad_block(self):
        """Finger block of the VBD iteration (rigid blocks first, as in Newton): accumulate the cloth's force and stiffness on
        the fingers, one Newton step of the 6-dof block, then move the fingers towards the new pose as far as the DAT planes
        allow."""
        cl, ob, pr, fr, st, pd = self.cl, self.ob, self.pr, self.fr, self.st, self.pd
        wp.launch(k_pad_accum, self.n, inputs=[cl, ob, pr, fr, st, pd])
        wp.launch_tiled(k_pad_solve, dim=[1], inputs=[ob, pd, self.n], block_dim=PADT)
        wp.launch(k_pad_targets, self.nv_obst, inputs=[ob, pd])
        wp.launch(k_alpha_cap, ob.nob, inputs=[ob, st])
        wp.launch(k_alpha_pairs, pr.cap, inputs=[cl, ob, pr])
        wp.launch(k_obst_move, self.nv_obst, inputs=[ob])

    def _iterate(self, K):
        cl, ob, pr, fr, st = self.cl, self.ob, self.pr, self.fr, self.st
        for k in range(K):
            if self.with_pads:
                self._pad_block()
            wp.copy(cl.x_old, cl.x)
            for c, ids in enumerate(self.colors):
                wp.launch_tiled(k_solve, dim=[len(ids)], inputs=[ids, c, cl, ob, pr, fr, st], block_dim=TILE)


    def _phase_start(self):
        """Inertial prediction, lagged drag, cycle 0 (detection at the start, lagged friction, obstacle advance) and the
        truncated initialisation."""
        cl, ob, pr, fr, st = self.cl, self.ob, self.pr, self.fr, self.st
        n = self.n
        wp.launch(k_forward, n, inputs=[cl])
        wp.launch(k_step_setup, n, inputs=[cl])
        wp.launch(k_tri_setup, len(self.mesh.tris), inputs=[cl])
        if cl.drag:
            wp.launch(k_drag_setup, len(self.mesh.tris), inputs=[cl])
        wp.copy(cl.xref, cl.x_n)
        self._detect()
        fr.count.zero_()
        fr.vcnt.zero_()
        self.fr_ovf.zero_()
        wp.launch(k_lag_friction, pr.cap, inputs=[cl, ob, pr, fr, st, self.fr_ovf])
        wp.launch(k_sort_fric, n, inputs=[fr])
        self._advance()
        wp.launch(k_init, n, inputs=[cl, pr, st])

    def _phase_cycle(self):
        """One detection cycle: detection, DAT planes, obstacle advance, then the VBD iterations."""
        self._detect()
        wp.copy(self.cl.xref, self.cl.x)
        self._advance()
        self._iterate(self.vs.iterations)

    def _phase_end(self):
        cl, ob, pr, fr, st = self.cl, self.ob, self.pr, self.fr, self.st
        wp.launch(k_velocity, self.n, inputs=[cl])
        if ob.nob:
            wp.launch(k_obst_force, self.n, inputs=[cl, ob, pr, fr, st, self.Fv, self.Mv])
            wp.launch(k_reduce_v3, (self.nch, ob.nob), inputs=[self.Fv, self.n, self.chunk, self.Fp])
            wp.launch(k_reduce_v3, (self.nch, ob.nob), inputs=[self.Mv, self.n, self.chunk, self.Mp])
        if self.diagnostics:
            wp.launch_tiled(k_residual, dim=[self.n], inputs=[cl, ob, pr, fr, st, self.res], block_dim=TILE)
            self.nact.zero_()
            wp.launch(k_count_active, pr.cap, inputs=[cl, ob, pr, st, self.nact])

    def set_pads(self, obstacles, fingers) -> None:
        """Declare the obstacles ``obstacles`` (ids) as parts of the two fingers ``fingers`` (0 / 1 for each): from then on a
        step can take the fingers as rigid translational blocks (``step(..., pad_Ginv=...)``)."""
        pad_of = -np.ones(max(self.ob.nob, 1), np.int32)
        fv = [[], []]
        for o, a in zip(obstacles, fingers):
            pad_of[int(o)] = int(a)
            fv[int(a)] += list(range(self._voff[int(o)], self._voff[int(o)] + len(self.obstacles[int(o)].V)))
        with wp.ScopedDevice(self.device):
            self.pd.pad_of.assign(pad_of)
            self.pd.fv.assign(np.array(fv[0] + fv[1] + [0] * (self.pd.fv.shape[0] - len(fv[0]) - len(fv[1])), np.int32))
            self.pd.fv_off.assign(np.array([0, len(fv[0]), len(fv[0]) + len(fv[1])], np.int32))
        if not self.with_pads:
            self.with_pads = True
            self._graphs = {}                   # recapture with the finger block in the iterations

    def step(self, h: float | None = None, obstacle_targets: list | None = None, ref_points: list | None = None,
             pad_Ginv=None) -> StepInfo:
        """One VBD step. ``obstacle_targets``: obstacle vertices at the end of the step (for the fingers declared by
        :meth:`set_pads`: their free pose). ``pad_Ginv`` (6, 6): with it the two fingers are VBD blocks with the energy
        ``1/2 d^T Ginv d`` (d their translation from the free pose; Ginv the inverse of the arm's one-step compliance
        G = dt^2 J A^-1 J^T at the pad centres, src/cloth/scene.py), solved with the cloth (two-way implicit coupling)."""
        h = self.p.solver.h if h is None else float(h)
        cl, ob, pr = self.cl, self.ob, self.pr
        with wp.ScopedDevice(self.device):
            if self.use_graphs and not self._graphs:
                self._capture_all()
            cl.h.assign(np.array([h]))
            if ob.nob:
                Vn = self._obst_all([o.V for o in self.obstacles])
                Vt = self._obst_all(obstacle_targets) if obstacle_targets is not None else Vn
                ob.Vn.assign(Vn)
                ob.V.assign(Vn)
                ob.Vt.assign(Vt)
            on = pad_Ginv is not None and self.with_pads
            self.pd.on.assign(np.array([1 if on else 0], np.int32))
            if on:
                self.pd.Vfree.assign(Vt)
                self.pd.Ginv.assign(np.ascontiguousarray(pad_Ginv, float).ravel())
                self.pd.delta.zero_()
            self._alpha_hist = []
            self._launch("start")
            cycles = 0
            while True:
                cycles += 1
                self._launch("cycle")
                self._launch("end")
                if ob.nob:
                    alpha = ob.alpha.numpy()[: ob.nob]
                    if on:                          # free finger blocks: wherever the energy and the planes put them
                        alpha = alpha[self.pd.pad_of.numpy()[: ob.nob] < 0]
                    arrived = bool(np.all(alpha >= 1.0)) and cycles >= self.vs.min_cycles
                    self._alpha_hist.append(alpha.copy())
                else:
                    arrived = True
                if arrived or cycles >= self.vs.max_cycles:
                    break
            ovf = int(pr.overflow.numpy()[0]) + int(self.fr_ovf.numpy()[0])
            if ovf:
                raise RuntimeError(f"VBD contact buffers overflowed ({ovf} entries; pairs {int(pr.count.numpy()[0])} of {pr.cap}, "
                                   f"longest vertex list {int(pr.vcnt.numpy().max())} of {pr.vc}, friction pairs "
                                   f"{int(self.fr.count.numpy()[0])} of {self.fr.cap}, longest {int(self.fr.vcnt.numpy().max())})")
            info = StepInfo()
            info.newton = self.vs.iterations * cycles - 1
            info.blocked = not arrived
            info.converged = arrived
            info.cycles = cycles
            if ob.nob:
                F = self.Fp.numpy().sum(axis=0)
                MV = self.Mp.numpy().sum(axis=0)
                V = ob.V.numpy()
                for k, o in enumerate(self.obstacles):
                    o.V = V[self._voff[k]: self._voff[k] + len(o.V)].copy()
                    cc = o.V.mean(axis=0) if ref_points is None else np.asarray(ref_points[k], float)
                    info.obstacle_force.append(F[k].copy())
                    info.obstacle_moment.append(MV[k] - np.cross(cc, F[k]))
            if self.diagnostics:
                info.force_residual = float(self.res.numpy().max())
                info.n_contacts = int(self.nact.numpy()[0])
                info.n_pairs = int(pr.count.numpy()[0])
        self.t += h
        self.last = info
        return info

    def _launch(self, name):
        if self.use_graphs:
            wp.capture_launch(self._graphs[name])
        else:
            getattr(self, "_phase_" + name)()

    def _capture_all(self):
        """Capture the three phases as CUDA graphs on a scratch copy of the state (the capture itself does not run them;
        Warp loads the modules first by one uncaptured run on saved state, which is then restored)."""
        cl, ob = self.cl, self.ob
        save = [a.numpy().copy() for a in (cl.x, cl.v, ob.V, ob.Vn, ob.Vt)]
        h = cl.h.numpy().copy()
        for nm in ("start", "cycle", "end"):
            getattr(self, "_phase_" + nm)()          # module load and BVH warm-up
        for nm in ("start", "cycle", "end"):
            with wp.ScopedCapture(force_module_load=False) as cap:
                getattr(self, "_phase_" + nm)()
            self._graphs[nm] = cap.graph
        for a, v in zip((cl.x, cl.v, ob.V, ob.Vn, ob.Vt), save):
            a.assign(v)
        cl.h.assign(h)

    def condensed_tangent(self, ks) -> np.ndarray:
        """Vertex-block Schur complement of the pair Hessians (see :meth:`src.cloth.vbd.ClothVBDPython.condensed_tangent`)."""
        ks = [int(k) for k in np.atleast_1d(ks)]
        if len(ks) > 4:
            raise ValueError("at most 4 obstacles")
        slot = -np.ones(max(self.ob.nob, 1), np.int32)
        for a, k in enumerate(ks):
            slot[k] = a
        with wp.ScopedDevice(self.device):
            wp.launch(k_tangent, self.n, inputs=[self.cl, self.ob, self.pr, self.fr, self.st, _i32(slot), self.Sv])
            wp.launch(k_reduce_m3, (self.nch, 4, 4), inputs=[self.Sv, self.n, self.chunk, self.Sp])
            B = self.Sp.numpy().sum(axis=0)          # (4, 4, 3, 3)
        m = len(ks)
        S = np.zeros((3 * m, 3 * m))
        for a in range(m):
            for b in range(m):
                S[3 * a:3 * a + 3, 3 * b:3 * b + 3] = B[a, b]
        return S

    def energies(self) -> dict:
        x, v, m = self.x, self.v, self.m
        f = self.p.fabric
        C11, C22, C12, C33 = f.C()
        tris = self.mesh.tris
        F = np.stack([x[tris[:, 1]] - x[tris[:, 0]], x[tris[:, 2]] - x[tris[:, 0]]], axis=2) @ self.mesh.Dm_inv()
        Cg = np.einsum("tki,tkj->tij", F, F)
        E11, E22, E12 = 0.5 * (Cg[:, 0, 0] - 1.0), 0.5 * (Cg[:, 1, 1] - 1.0), 0.5 * Cg[:, 0, 1]
        A0 = self.mesh.tri_areas()
        mem = float(np.sum(A0 * (0.5 * C11 * E11 ** 2 + 0.5 * C22 * E22 ** 2 + C12 * E11 * E22 + 2.0 * C33 * E12 ** 2)))
        Qs = self.mesh.bending_matrix(f.B)
        g = np.asarray(self.p.solver.gravity, float)
        return dict(kinetic=0.5 * float(np.sum(m[:, None] * v * v)), gravity=-float(np.sum(m[:, None] * g[None, :] * x)),
                    membrane=mem, bending=0.5 * float(np.einsum("id,id->", x, Qs @ x)))
