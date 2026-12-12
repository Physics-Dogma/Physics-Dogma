"""Isaac Sim / PhysX 5 surface deformable on the GPU through NVIDIA Warp: the fast path of :class:`src.cloth.isaac_reference.IsaacClothRef`.

Same algorithm, same kernels and the same order as the reference (module docstring of :mod:`src.cloth.isaac_reference`, the
port of PhysX's GPU cloth), float32 as PhysX. One Warp kernel per PhysX kernel launch: integration, the partitions of the
non-shared triangles, the 8 combined partitions of the shared and of the non-shared triangle pairs (vertex copies chained
through ``remapOutput``) and their averaging, the rigid-cloth contact passes (reference count, solve, apply), the
self-collision passes (vertex-triangle and edge-edge: count, solve, apply), the velocity iteration and the finalisation.
Differences of implementation only: the self-collision midphase queries a ``wp.Bvh`` of the triangles (PhysX: its BV32 tree),
the sums of contact deltas use atomics (as PhysX), so the results agree with the reference to float32 round-off and not bit
for bit (``tests/test_cloth_isaac.py``).

The coupled articulation (our DynamicPanda) stays on the host: between the sub-steps the GPU hands the impulses of the finger
contacts to the arm and receives the fingers' velocities and accumulated displacements (a few hundred bytes per sub-step).
"""

from __future__ import annotations

import math

import numpy as np
import warp as wp

from .isaac_reference import (BOX, CAPSULE, SPHERE, IsaacSettings, RigidScene, StepStats, build_topology)

wp.config.quiet = True
wp.config.enable_backward = False

vec4 = wp.vec4
vec3 = wp.vec3
vec2 = wp.vec2
vec4i = wp.types.vector(length=4, dtype=wp.int32)

THRESH = wp.constant(1.0e-14)
HALF_PI = wp.constant(1.57079632679489661923)
TWO_PI = wp.constant(6.28318530717958647692)
NFALL = wp.constant(1.0e-10)
BT = wp.constant(1.0e-6)
MAXC = 4096 * 64


# ================================================================================================ constraint functions
@wp.func
def rot2d(f0: vec2, f1: vec2):
    s0 = wp.dot(f0, f0)
    s1 = wp.dot(f1, f1)
    s2 = wp.dot(f0, f1)
    det = s0 * s1 - s2 * s2
    r0 = vec2(1.0, 0.0)
    r1 = vec2(0.0, 1.0)
    if det >= THRESH:
        sq = wp.sqrt(det)
        t = wp.sqrt(s0 + s1 + 2.0 * sq)
        if t >= THRESH:
            ti = 1.0 / t
            a = (s0 + sq) * ti
            b = (s1 + sq) * ti
            c = s2 * ti
            sd = a * b - c * c
            if sd >= THRESH:
                si = 1.0 / sd
                i0 = b * si
                i1 = a * si
                i2 = -c * si
                r0 = i0 * f0 + i2 * f1
                r1 = i2 * f0 + i1 * f1
    return r0, r1


@wp.func
def membrane(x0: vec3, x1: vec3, x2: vec3, w0: float, w1: float, w2: float, q: vec4, dt: float,
             E: float, nu: float, th: float):
    """membraneEnergySolvePerTriangle (TGS: multipliers start at 0)."""
    if E < THRESH:
        return x0, x1, x2
    x01 = x1 - x0
    x02 = x2 - x0
    ax0 = wp.normalize(x01)
    nrm = wp.cross(x01, x02)
    ax1 = wp.normalize(wp.cross(nrm, ax0))
    dt2 = dt * dt
    det = q[0] * q[3] - q[1] * q[2]
    area = 1.0 / (2.0 * det)
    vol = area * th
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    xp01 = vec2(wp.dot(ax0, x01), wp.dot(ax1, x01))
    xp02 = vec2(wp.dot(ax0, x02), wp.dot(ax1, x02))
    al0 = 1.0 / (2.0 * mu * vol * dt2)
    d0 = vec2(0.0, 0.0)
    d1 = vec2(0.0, 0.0)
    d2 = vec2(0.0, 0.0)
    f0 = q[0] * xp01 + q[1] * xp02
    f1 = q[2] * xp01 + q[3] * xp02
    r0, r1 = rot2d(f0, f1)
    a0 = f0 - r0
    a1 = f1 - r1
    C = wp.sqrt(wp.dot(a0, a0) + wp.dot(a1, a1))
    if C > THRESH:
        ci = 1.0 / C
        p0 = ci * a0
        p1 = ci * a1
        g1 = q[0] * p0 + q[2] * p1
        g2 = q[1] * p0 + q[3] * p1
        g0 = -g1 - g2
        den = (w0 * wp.dot(g0, g0) + w1 * wp.dot(g1, g1) + w2 * wp.dot(g2, g2)) + al0
        dl = float(0.0)
        if den >= THRESH:
            dl = (-C - al0 * 0.0) / den
        d0 = d0 + w0 * dl * g0
        d1 = d1 + w1 * dl * g1
        d2 = d2 + w2 * dl * g2
    if nu > THRESH:
        al1 = float(0.0)
        if nu < 0.5 - THRESH:
            al1 = 1.0 / (lam * vol * dt2)
        xp01 = xp01 + d1 - d0
        xp02 = xp02 + d2 - d0
        cr = xp01[0] * xp02[1] - xp01[1] * xp02[0]
        ai = 1.0 / area
        Ca = 0.5 * cr * ai - 1.0
        g1 = vec2(0.5 * ai * xp02[1], -0.5 * ai * xp02[0])
        g2 = vec2(-0.5 * ai * xp01[1], 0.5 * ai * xp01[0])
        g0 = -g1 - g2
        den = (w0 * wp.dot(g0, g0) + w1 * wp.dot(g1, g1) + w2 * wp.dot(g2, g2)) + al1
        dl = float(0.0)
        if den >= THRESH:
            dl = (-Ca - al1 * 0.0) / den
        d0 = d0 + w0 * dl * g0
        d1 = d1 + w1 * dl * g1
        d2 = d2 + w2 * dl * g2
    n0 = x0 + d0[0] * ax0 + d0[1] * ax1
    n1 = x1 + d1[0] * ax0 + d1[1] * ax1
    n2 = x2 + d2[0] * ax0 + d2[1] * ax1
    return n0, n1, n2


@wp.func
def pair_membrane(a: vec3, b: vec3, c: vec3, wa: float, wb: float, wc: float, L: float, e0: float, e1: float, dt: float,
                  E: float, nu: float, th: float):
    det = L * e1
    if wp.abs(det) > THRESH:
        q = vec4(e1, 0.0, -e0, L) / det
        return membrane(a, b, c, wa, wb, wc, q, dt, E, nu, th)
    return a, b, c


@wp.func
def bending(x0: vec3, x1: vec3, x2: vec3, x3: vec3, w0: float, w1: float, w2: float, w3: float, ang0: float, kinv: float,
            dt: float):
    """bendingEnergySolvePerTrianglePair (TGS)."""
    x02 = x2 - x0
    x03 = x3 - x0
    x13 = x3 - x1
    x12 = x2 - x1
    x23 = x3 - x2
    L = wp.length(x23)
    if L < THRESH or kinv <= 0.0:
        return x0, x1, x2, x3
    xn = x23 / L
    sn0 = wp.cross(x02, x03)
    sn1 = wp.cross(x13, x12)
    i0 = 1.0 / wp.length(sn0)
    i1 = 1.0 / wp.length(sn1)
    n0 = sn0 * i0
    n1 = sn1 * i1
    ca = wp.dot(n0, n1)
    sa = wp.dot(wp.cross(n0, n1), xn)
    ang = wp.atan2(sa, ca)
    dti = 1.0 / dt
    alpha = kinv * dti * dti
    C = ang - ang0
    if wp.abs(C + TWO_PI) < wp.abs(C):
        C = C + TWO_PI
    elif wp.abs(C - TWO_PI) < wp.abs(C):
        C = C - TWO_PI
    C = wp.clamp(C, -HALF_PI, HALF_PI)
    t0 = n0 * i0
    t1 = n1 * i1
    g0 = -L * t0
    g1 = -L * t1
    g2 = wp.dot(x03, xn) * t0 + wp.dot(x13, xn) * t1
    g3 = -(wp.dot(x02, xn) * t0 + wp.dot(x12, xn) * t1)
    den = (w0 * wp.dot(g0, g0) + w1 * wp.dot(g1, g1) + w2 * wp.dot(g2, g2) + w3 * wp.dot(g3, g3)) + alpha
    dl = float(0.0)
    if den >= THRESH:
        dl = (-C - alpha * 0.0) / den
    return x0 + w0 * dl * g0, x1 + w1 * dl * g1, x2 + w2 * dl * g2, x3 + w3 * dl * g3


# ================================================================================================ integration kernels
@wp.kernel
def k_preint(v: wp.array(dtype=vec3), w: wp.array(dtype=float), acc: wp.array(dtype=vec3), g: vec3, dt: float, damp: float,
             apply: int):
    i = wp.tid()
    if apply == 1 and w[i] != 0.0:
        vv = v[i] + g * dt
        v[i] = vv * (1.0 - wp.min(1.0, damp * dt))
    acc[i] = vec3(0.0, 0.0, 0.0)


@wp.kernel
def k_integrate(x: wp.array(dtype=vec3), v: wp.array(dtype=vec3), w: wp.array(dtype=float), acc: wp.array(dtype=vec3),
                g: vec3, dts: float, damp: float, ext: int):
    i = wp.tid()
    if w[i] == 0.0:
        return
    vv = v[i]
    if ext == 1:
        vv = (vv + g * dts) * (1.0 - wp.min(1.0, damp * dts))
        v[i] = vv
    d = vv * dts
    x[i] = x[i] + d
    acc[i] = acc[i] + d


@wp.kernel
def k_nst(start: int, tris: wp.array(dtype=wp.vec3i), qinv: wp.array(dtype=vec4), x: wp.array(dtype=vec3),
          v: wp.array(dtype=vec3), acc: wp.array(dtype=vec3), w: wp.array(dtype=float), dt: float, E: float, nu: float,
          th: float):
    j = wp.tid() + start
    t = tris[j]
    a = x[t[0]]
    b = x[t[1]]
    c = x[t[2]]
    na, nb, nc = membrane(a, b, c, w[t[0]], w[t[1]], w[t[2]], qinv[j], dt, E, nu, th)
    idt = 1.0 / dt
    da = na - a
    db = nb - b
    dc = nc - c
    x[t[0]] = na
    x[t[1]] = nb
    x[t[2]] = nc
    v[t[0]] = v[t[0]] + da * idt
    v[t[1]] = v[t[1]] + db * idt
    v[t[2]] = v[t[2]] + dc * idt
    acc[t[0]] = acc[t[0]] + da
    acc[t[1]] = acc[t[1]] + db
    acc[t[2]] = acc[t[2]] + dc


@wp.func
def slot_read(sl: int, vi: int, hp: wp.array(dtype=wp.int32), slots: wp.array(dtype=vec3), x: wp.array(dtype=vec3)):
    if hp[sl] == 1:
        return slots[sl]
    return x[vi]


@wp.kernel
def k_pairs(start: int, npair: int, shared: int, V: wp.array(dtype=vec4i), redges: wp.array(dtype=vec4),
            rlen: wp.array(dtype=float), bend: wp.array(dtype=vec2), remap: wp.array(dtype=wp.int32),
            hp: wp.array(dtype=wp.int32), counts: wp.array(dtype=float), slots: wp.array(dtype=vec3),
            x: wp.array(dtype=vec3), w: wp.array(dtype=float), dt: float, E: float, nu: float, th: float):
    j = wp.tid() + start
    vv = V[j]
    x0 = slot_read(j, vv[0], hp, slots, x)
    x1 = slot_read(j + npair, vv[1], hp, slots, x)
    x2 = slot_read(j + 2 * npair, vv[2], hp, slots, x)
    x3 = slot_read(j + 3 * npair, vv[3], hp, slots, x)
    w0 = counts[vv[0]] * w[vv[0]]
    w1 = counts[vv[1]] * w[vv[1]]
    w2 = counts[vv[2]] * w[vv[2]]
    w3 = counts[vv[3]] * w[vv[3]]
    if shared == 1:
        re = redges[j]
        L = rlen[j]
        x2, x3, x0 = pair_membrane(x2, x3, x0, w2, w3, w0, L, re[0], re[1], dt, E, nu, th)
        x2, x3, x1 = pair_membrane(x2, x3, x1, w2, w3, w1, L, re[2], re[3], dt, E, nu, th)
    bd = bend[j]
    x0, x1, x2, x3 = bending(x0, x1, x2, x3, w0, w1, w2, w3, bd[0], bd[1], dt)
    slots[remap[j]] = x0
    slots[remap[j + npair]] = x1
    slots[remap[j + 2 * npair]] = x2
    slots[remap[j + 3 * npair]] = x3


@wp.kernel
def k_average(x: wp.array(dtype=vec3), v: wp.array(dtype=vec3), acc: wp.array(dtype=vec3), w: wp.array(dtype=float),
              slots: wp.array(dtype=vec3), accc: wp.array(dtype=wp.int32), base: int, idt: float):
    i = wp.tid()
    s0 = int(0)
    if i > 0:
        s0 = accc[i - 1]
    s1 = accc[i]
    c = s1 - s0
    if w[i] == 0.0 or c == 0:
        return
    p = x[i]
    diff = slots[base + s0] - p
    for j in range(s0 + 1, s1):
        diff = diff + (slots[base + j] - p)
    d = diff * (1.0 / float(c))
    x[i] = p + d
    v[i] = v[i] + d * idt
    acc[i] = acc[i] + d


@wp.kernel
def k_finalize(v: wp.array(dtype=vec3), acc: wp.array(dtype=vec3), w: wp.array(dtype=float), dt: float, settle: float,
               sleep: float, sdamp: float, always: int, awake: wp.array(dtype=wp.int32)):
    i = wp.tid()
    if w[i] == 0.0:
        return
    idt = 1.0 / dt
    st = settle * dt
    tol = sleep * dt
    sd = 1.0 - wp.min(1.0, sdamp * dt)
    d = acc[i]
    m2 = wp.dot(d, d)
    scale = float(1.0)
    aw = int(1)
    if m2 < st * st:
        if m2 < tol * tol:
            aw = 0
        scale = sd
    if aw == 1:
        wp.atomic_add(awake, 0, 1)
    if always == 1 or scale != 1.0:
        vv = v[i]
        if always == 1:
            dv = d * idt
            a = wp.dot(dv, dv)
            b = wp.dot(vv, vv)
            if a < b:
                vv = vv * wp.sqrt(a / b)
        v[i] = scale * vv


@wp.kernel
def k_apply_delta(x: wp.array(dtype=vec3), v: wp.array(dtype=vec3), acc: wp.array(dtype=vec3), dlt: wp.array(dtype=vec4),
                  dt: float, vel: int):
    i = wp.tid()
    d = dlt[i]
    if d[3] != 0.0:
        sc = 1.0 / d[3]
        dd = vec3(d[0], d[1], d[2]) * sc
        v[i] = v[i] + dd * (1.0 / dt)
        if vel == 0:
            x[i] = x[i] + dd
            acc[i] = acc[i] + dd
        dlt[i] = vec4(0.0, 0.0, 0.0, 0.0)


@wp.kernel
def k_minmax(x: wp.array(dtype=vec3), out: wp.array(dtype=vec3), vmax: wp.array(dtype=float), v: wp.array(dtype=vec3)):
    i = wp.tid()
    p = x[i]
    wp.atomic_min(out, 0, p)
    wp.atomic_max(out, 1, p)
    wp.atomic_max(vmax, 0, wp.length(v[i]))


# ================================================================================================ narrowphase helpers
@wp.func
def cpt_tri(p: vec3, a: vec3, b: vec3, c: vec3):
    """closestPtPointTriangle: returns (point, s, t)."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = wp.dot(ab, ap)
    d2 = wp.dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return a, 0.0, 0.0
    bp = p - b
    d3 = wp.dot(ab, bp)
    d4 = wp.dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return b, 1.0, 0.0
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        vv = d1 / (d1 - d3)
        return a + vv * ab, vv, 0.0
    cp = p - c
    d5 = wp.dot(ab, cp)
    d6 = wp.dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return c, 0.0, 1.0
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        ww = d2 / (d2 - d6)
        return a + ww * ac, 0.0, ww
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        ww = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return b + ww * (c - b), 1.0 - ww, ww
    den = 1.0 / (va + vb + vc)
    vv = vb * den
    ww = vc * den
    return a + ab * vv + ac * ww, vv, ww


@wp.func
def seg_seg(p0: vec3, d0: vec3, p1: vec3, d1: vec3):
    r = p0 - p1
    a = wp.dot(d0, d0)
    e = wp.dot(d1, d1)
    b = wp.dot(d0, d1)
    c = wp.dot(d0, r)
    f = wp.dot(d1, r)
    den = a * e - b * b
    s = float(0.0)
    if den > 1.0e-12:
        s = wp.clamp((b * f - c * e) / den, 0.0, 1.0)
    t = float(0.0)
    if e > 1.0e-12:
        t = (b * s + f) / e
    if t < 0.0:
        t = 0.0
        s = 0.0
        if a > 1.0e-12:
            s = wp.clamp(-c / a, 0.0, 1.0)
    elif t > 1.0:
        t = 1.0
        s = 0.0
        if a > 1.0e-12:
            s = wp.clamp((b - c) / a, 0.0, 1.0)
    return s, t


@wp.func
def vbary(v: float, w: float):
    return v >= -1.0e-6 and v <= 1.0 + 1.0e-6 and w >= -1.0e-6 and w <= 1.0 + 1.0e-6 and v + w <= 1.0 + 1.0e-6


@wp.func
def seg_tri(p: vec3, q: vec3, a: vec3, b: vec3, c: vec3):
    """distanceSegmentTriangleSquared: (sqDist, t, u, v)."""
    pq = q - p
    ab = b - a
    ac = c - a
    bc = c - b
    ap = p - a
    aq = q - a
    d00 = wp.dot(ab, ab)
    d01 = wp.dot(ab, ac)
    d11 = wp.dot(ac, ac)
    td = d00 * d11 - d01 * d01
    bden = float(3.4e38)
    if td > 0.0:
        bden = 1.0 / td
    n = wp.normalize(wp.cross(ab, ac))
    dist3 = wp.dot(ap, n)
    dist4 = wp.dot(aq, n)
    if dist3 * dist4 <= 0.0:
        t0 = -wp.dot(n, ap) / wp.dot(n, pq)
        ip = p + pq * t0
        v2 = ip - a
        d20 = wp.dot(v2, ab)
        d21 = wp.dot(v2, ac)
        v00 = (d11 * d20 - d01 * d21) * bden
        w00 = (d00 * d21 - d01 * d20) * bden
        if vbary(v00, w00):
            return 0.0, t0, v00, w00
    pv = p - n * dist3 - a
    v0 = (d11 * wp.dot(pv, ab) - d01 * wp.dot(pv, ac)) * bden
    w0 = (d00 * wp.dot(pv, ac) - d01 * wp.dot(pv, ab)) * bden
    con0 = vbary(v0, w0)
    qv = q - n * dist4 - a
    v1 = (d11 * wp.dot(qv, ab) - d01 * wp.dot(qv, ac)) * bden
    w1 = (d00 * wp.dot(qv, ac) - d01 * wp.dot(qv, ab)) * bden
    con1 = vbary(v1, w1)
    if con0 and con1:
        if dist4 * dist4 > dist3 * dist3:
            return dist3 * dist3, 0.0, v0, w0
        return dist4 * dist4, 1.0, v1, w1
    t00, t10 = seg_seg(p, pq, a, ab)
    t01, t11 = seg_seg(p, pq, b, bc)
    t02, t12 = seg_seg(p, pq, a, ac)
    e0 = p + pq * t00 - (a + ab * t10)
    e1 = p + pq * t01 - (b + bc * t11)
    e2 = p + pq * t02 - (a + ac * t12)
    sq0 = wp.dot(e0, e0)
    sq1 = wp.dot(e1, e1)
    sq2 = wp.dot(e2, e2)
    pe = sq2
    ue = float(0.0)
    ve = t12
    ts = t02
    if sq1 > sq0 and sq2 > sq0:
        pe = sq0
        ue = t10
        ve = 0.0
        ts = t00
    elif sq2 > sq1:
        pe = sq1
        ue = 1.0 - t11
        ve = t11
        ts = t01
    if con0:
        if pe > dist3 * dist3:
            return dist3 * dist3, 0.0, v0, w0
        return pe, ts, ue, ve
    if con1:
        if pe > dist4 * dist4:
            return dist4 * dist4, 1.0, v1, w1
        return pe, ts, ue, ve
    return pe, ts, ue, ve


@wp.struct
class Contacts:
    count: wp.array(dtype=wp.int32)
    shape: wp.array(dtype=wp.int32)
    body: wp.array(dtype=wp.int32)
    isv: wp.array(dtype=wp.int32)
    elem: wp.array(dtype=wp.int32)
    bary: wp.array(dtype=vec3)
    point: wp.array(dtype=vec3)
    normal: wp.array(dtype=vec3)
    pen: wp.array(dtype=float)
    rest: wp.array(dtype=float)
    key: wp.array(dtype=wp.int64)


@wp.func
def emit(C: Contacts, s: int, body: int, isv: int, e: int, bc: vec3, p: vec3, n: vec3, pen: float, rest: float, key: wp.int64):
    k = wp.atomic_add(C.count, 0, 1)
    if k < C.shape.shape[0]:
        C.shape[k] = s
        C.body[k] = body
        C.isv[k] = isv
        C.elem[k] = e
        C.bary[k] = bc
        C.point[k] = p
        C.normal[k] = n
        C.pen[k] = pen
        C.rest[k] = rest
        C.key[k] = key


@wp.kernel
def k_box_vertex(x: wp.array(dtype=vec3), R: wp.mat33, p: vec3, h: vec3, cd: float, s: int, body: int, rest: float, C: Contacts):
    i = wp.tid()
    xl = wp.transpose(R) @ (x[i] - p)
    cl = vec3(wp.clamp(xl[0], -h[0], h[0]), wp.clamp(xl[1], -h[1], h[1]), wp.clamp(xl[2], -h[2], h[2]))
    d = xl - cl
    l2 = wp.dot(d, d)
    if l2 < cd * cd:
        pen = float(0.0)
        nl = vec3(0.0, 0.0, 0.0)
        if wp.abs(xl[0]) <= h[0] and wp.abs(xl[1]) <= h[1] and wp.abs(xl[2]) <= h[2]:
            ds = vec3(h[0] - wp.abs(cl[0]), h[1] - wp.abs(cl[1]), h[2] - wp.abs(cl[2]))
            if ds[0] <= ds[1] and ds[0] <= ds[2]:
                nl = vec3(wp.sign(cl[0]) if cl[0] != 0.0 else 1.0, 0.0, 0.0)
                pen = -ds[0]
            elif ds[1] <= ds[2]:
                nl = vec3(0.0, wp.sign(cl[1]) if cl[1] != 0.0 else 1.0, 0.0)
                pen = -ds[1]
            else:
                nl = vec3(0.0, 0.0, wp.sign(cl[2]) if cl[2] != 0.0 else 1.0)
                pen = -ds[2]
        else:
            ln = wp.sqrt(l2)
            nl = d / ln
            pen = ln
        nw = R @ nl
        emit(C, s, body, 1, i, vec3(1.0, 0.0, 0.0), x[i] - pen * nw, nw, pen, rest,
             wp.int64(s) * wp.int64(1 << 40) + wp.int64(i) * wp.int64(64))


@wp.kernel
def k_capsule_tri(x: wp.array(dtype=vec3), T: wp.array(dtype=wp.vec3i), R: wp.mat33, p: vec3, hh: float, r: float, cd: float,
                  s: int, body: int, rest: float, lo: vec3, hi: vec3, C: Contacts):
    t = wp.tid()
    tv = T[t]
    a = x[tv[0]]
    b = x[tv[1]]
    c = x[tv[2]]
    tlo = wp.min(wp.min(a, b), c)
    thi = wp.max(wp.max(a, b), c)
    if thi[0] < lo[0] or thi[1] < lo[1] or thi[2] < lo[2] or tlo[0] > hi[0] or tlo[1] > hi[1] or tlo[2] > hi[2]:
        return
    ax = vec3(R[0, 0], R[1, 0], R[2, 0])
    P0 = p + ax * hh
    Q0 = p - ax * hh
    infl = r + cd
    sq, ts, u, v = seg_tri(P0, Q0, a, b, c)
    if infl * infl > sq:
        ps = P0 + (Q0 - P0) * ts
        ww = 1.0 - u - v
        pt = a * ww + b * u + c * v
        d = pt - ps
        ln = wp.length(d)
        nrm = vec3(0.0, 0.0, 0.0)
        if ln > 0.0:
            nrm = d / ln
        emit(C, s, body, 0, t, vec3(ww, u, v), ps + r * nrm, nrm, wp.sqrt(sq) - r, rest,
             wp.int64(s) * wp.int64(1 << 40) + wp.int64(t) * wp.int64(64) + wp.int64(32))


@wp.kernel
def k_sphere_tri(x: wp.array(dtype=vec3), T: wp.array(dtype=wp.vec3i), p: vec3, r: float, cd: float, s: int, body: int,
                 rest: float, lo: vec3, hi: vec3, C: Contacts):
    t = wp.tid()
    tv = T[t]
    a = x[tv[0]]
    b = x[tv[1]]
    c = x[tv[2]]
    tlo = wp.min(wp.min(a, b), c)
    thi = wp.max(wp.max(a, b), c)
    if thi[0] < lo[0] or thi[1] < lo[1] or thi[2] < lo[2] or tlo[0] > hi[0] or tlo[1] > hi[1] or tlo[2] > hi[2]:
        return
    cp, ss, tt = cpt_tri(p, a, b, c)
    d = cp - p
    sq = wp.dot(d, d)
    infl = r + cd
    if infl * infl > sq:
        dist = wp.sqrt(sq)
        nrm = vec3(0.0, 0.0, 0.0)
        if dist > 1.0e-8:
            nrm = d / dist
        else:
            nrm = wp.normalize(wp.cross(b - a, c - a))
        emit(C, s, body, 0, t, vec3(1.0 - ss - tt, ss, tt), p + nrm * r, nrm, dist - r, rest,
             wp.int64(s) * wp.int64(1 << 40) + wp.int64(t) * wp.int64(64) + wp.int64(32))


# box-triangle: convexTriangleContactGen (face SAT, reference faces, polyClip4) in the box frame
@wp.func
def box_face_n(f: int):
    if f == 0:
        return vec3(1.0, 0.0, 0.0)
    if f == 1:
        return vec3(-1.0, 0.0, 0.0)
    if f == 2:
        return vec3(0.0, 1.0, 0.0)
    if f == 3:
        return vec3(0.0, -1.0, 0.0)
    if f == 4:
        return vec3(0.0, 0.0, 1.0)
    return vec3(0.0, 0.0, -1.0)


@wp.func
def box_face_v(f: int, j: int, h: vec3):
    """Corner j of face f (counter-clockwise seen from outside, as _box_face_polygon of the reference)."""
    n = box_face_n(f)
    ax = f // 2
    su = -1.0
    sv = -1.0
    if j == 1:
        su = 1.0
    elif j == 2:
        su = 1.0
        sv = 1.0
    elif j == 3:
        sv = 1.0
    p = vec3(0.0, 0.0, 0.0)
    if ax == 0:
        p = vec3(n[0] * h[0], su * h[1], sv * h[2])
    elif ax == 1:
        p = vec3(su * h[0], n[1] * h[1], sv * h[2])
    else:
        p = vec3(su * h[0], sv * h[1], n[2] * h[2])
    return p


@wp.func
def box_face_flip(f: int, h: vec3):
    p0 = box_face_v(f, 0, h)
    p1 = box_face_v(f, 1, h)
    p2 = box_face_v(f, 2, h)
    return wp.dot(wp.cross(p1 - p0, p2 - p0), box_face_n(f)) < 0.0


@wp.func
def box_poly(f: int, j: int, h: vec3):
    if box_face_flip(f, h):
        return box_face_v(f, 3 - j, h)
    return box_face_v(f, j, h)


@wp.func
def edge_faces(e: int):
    a = int(0)
    b = int(0)
    if e == 0:
        a, b = 0, 2
    elif e == 1:
        a, b = 0, 3
    elif e == 2:
        a, b = 0, 4
    elif e == 3:
        a, b = 0, 5
    elif e == 4:
        a, b = 1, 2
    elif e == 5:
        a, b = 1, 3
    elif e == 6:
        a, b = 1, 4
    elif e == 7:
        a, b = 1, 5
    elif e == 8:
        a, b = 2, 4
    elif e == 9:
        a, b = 2, 5
    elif e == 10:
        a, b = 3, 4
    else:
        a, b = 3, 5
    return a, b


@wp.func
def rot_from_z(to: vec3):
    e = to[2]
    if wp.abs(e) <= 0.9999:
        vx = -to[1]
        vy = to[0]
        hh = 1.0 / (1.0 + e)
        hvx = hh * vx
        hvxy = hvx * vy
        return wp.mat33(e + hvx * vx, hvxy, -vy, hvxy, e + hh * vy * vy, vx, vy, -vx, e)
    u = vec3(0.0, 1.0, -1.0)
    v = vec3(0.0, 1.0, 0.0) - to
    c1 = -(2.0 / wp.dot(u, u))
    c2 = -(2.0 / wp.dot(v, v))
    c3 = c1 * c2 * wp.dot(u, v)
    m = wp.mat33(0.0)
    for k in range(3):
        col = u * (c3 * v[k]) + v * (c2 * v[k]) + u * (c1 * u[k])
        col[k] = col[k] + 1.0
        m[0, k] = col[0]
        m[1, k] = col[1]
        m[2, k] = col[2]
    return m


@wp.func
def contains3(a: vec3, b: vec3, c: vec3, p: vec3):
    eps = 1.192092896e-07
    cnt = int(0)
    for i in range(3):
        s = a
        e = b
        if i == 1:
            s = b
            e = c
        elif i == 2:
            s = c
            e = a
        miny = wp.min(e[1], s[1])
        maxy = wp.max(e[1], s[1])
        if miny != maxy and p[1] >= miny and p[1] <= maxy:
            jix = s[0] - e[0]
            jiy = s[1] - e[1]
            jty = p[1] - e[1]
            tmp = jty * jix + (e[0] + eps) * jiy
            part3 = p[0] * jiy
            c1 = part3
            c2 = tmp
            if jiy > 0.0:
                c1 = tmp
                c2 = part3
            if c1 >= c2:
                cnt += 1
    return cnt % 2 == 1


@wp.func
def sarea(a: vec3, b: vec3, c: vec3):
    ca = a - c
    cb = b - c
    return ca[0] * cb[1] - ca[1] * cb[0]


@wp.func
def bary_ok(a: vec3, b: vec3, c: vec3, p: vec3):
    v0 = b - a
    v1 = c - a
    v2 = p - a
    d00 = wp.dot(v0, v0)
    d01 = wp.dot(v0, v1)
    d11 = wp.dot(v1, v1)
    d20 = wp.dot(v2, v0)
    d21 = wp.dot(v2, v1)
    den = d00 * d11 - d01 * d01
    vv = (d11 * d20 - d01 * d21) / den
    ww = (d00 * d21 - d01 * d20) / den
    uu = 1.0 - vv - ww
    ok = uu >= -1.0e-4 and uu <= 1.0 + 1.0e-4 and vv >= -1.0e-4 and vv <= 1.0 + 1.0e-4 and ww >= -1.0e-4 and ww <= 1.0 + 1.0e-4
    return ok, vec3(uu, vv, ww)


@wp.func
def box_tri_candidate(k: int, f: int, h: vec3, ta: vec3, tb: vec3, tc: vec3, tn: vec3, rot: wp.mat33, cd: float):
    """Candidate k (0..3: face corner k inside the triangle; 4..15: crossing of triangle edge (k-4)//4 with face edge
    (k-4)%4) of reference face f: (valid, point on triangle, normal, separation, barycentric)."""
    n0 = box_face_n(f)
    ok = False
    cp = vec3(0.0, 0.0, 0.0)
    nrm = vec3(0.0, 0.0, 0.0)
    sep = float(0.0)
    a2 = rot @ ta
    b2 = rot @ tb
    c2 = rot @ tc
    if k < 4:
        v0 = box_poly(f, k, h)
        if contains3(a2, b2, c2, rot @ v0):
            proj = v0 - tn * wp.dot(v0 - ta, tn)
            dr = v0 - proj
            sq = wp.dot(dr, dr)
            if wp.dot(dr, n0) < 0.0:
                if sq <= cd * cd:
                    ok = True
                    cp = proj
                    nrm = -dr / wp.sqrt(sq)
                    sep = wp.sqrt(sq)
            else:
                ok = True
                cp = proj
                nrm = n0
                if sq > 0.0:
                    nrm = dr / wp.sqrt(sq)
                sep = -wp.sqrt(sq)
    else:
        r = (k - 4) // 4
        j = (k - 4) % 4
        rA = a2
        rB = c2
        if r == 1:
            rA = b2
            rB = a2
        elif r == 2:
            rA = c2
            rB = b2
        iA = rot @ box_poly(f, j, h)
        iB = rot @ box_poly(f, (j + 1) % 4, h)
        rmin = wp.min(rA, rB)
        rmax = wp.max(rA, rB)
        imin = wp.min(iA, iB)
        imax = wp.max(iA, iB)
        if not (imin[0] > rmax[0] or rmin[0] > imax[0] or imin[1] > rmax[1] or rmin[1] > imax[1]):
            s1 = sarea(rA, rB, iA)
            s2 = sarea(rA, rB, iB)
            if s1 * s2 < 0.0:
                s3 = sarea(iA, iB, rA)
                s4 = sarea(iA, iB, rB)
                if s3 * s4 < 0.0:
                    t0 = s1 / (s2 - s1)
                    t1 = s3 / (s4 - s3)
                    pA = wp.transpose(rot) @ (iA - t0 * (iB - iA))
                    q = wp.transpose(rot) @ (rA - t1 * (rB - rA))
                    dr = pA - q
                    sq = wp.dot(dr, dr)
                    if wp.dot(dr, n0) < 0.0:
                        if sq <= cd * cd:
                            ok = True
                            cp = q
                            nrm = -dr / wp.sqrt(sq)
                            sep = wp.sqrt(sq)
                    else:
                        ok = True
                        cp = q
                        nrm = n0
                        if sq > 0.0:
                            nrm = dr / wp.sqrt(sq)
                        sep = -wp.sqrt(sq)
    bc = vec3(0.0, 0.0, 0.0)
    if ok:
        good, bc = bary_ok(ta, tb, tc, cp)
        ok = good
    return ok, cp, nrm, sep, bc



@wp.func
def popcount16(m: int):
    c = int(0)
    for k in range(16):
        if (m & (1 << k)) != 0:
            c += 1
    return c


@wp.func
def cand_point_sep(k: int, f: int, h: vec3, ta: vec3, tb: vec3, tc: vec3, tn: vec3, rot: wp.mat33, cd: float):
    ok, cp, nrm, sp, bc = box_tri_candidate(k, f, h, ta, tb, tc, tn, rot, cd)
    return cp, sp


@wp.func
def contact_reduce5_mask(valid: int, f: int, h: vec3, ta: vec3, tb: vec3, tc: vec3, tn: vec3, rot: wp.mat33, cd: float, mn: vec3):
    """PhysX's contactReduce<TClustering = false, TKeepAnotherDeepestForPCM = true, TMaxPoints = 5, TDoDupeTest = true>
    (contactReduction.cuh) over the valid candidates (bitmask, lanes = candidate index): duplicates within 1e-4 m of a deeper
    candidate dropped, then p0 = largest separation, p1 = farthest from p0 in the plane normal to mn, the extreme candidates on
    either side of p0 p1, the deepest of the rest; ties to the lowest lane (maxIndex / minIndex of nputils.cuh)."""
    alive = valid
    dupes = int(0)
    for me in range(16):
        if (alive & (1 << me)) == 0:
            continue
        pm, sm = cand_point_sep(me, f, h, ta, tb, tc, tn, rot, cd)
        for i in range(16):
            if (alive & (1 << i)) == 0:
                continue
            pi, si = cand_point_sep(i, f, h, ta, tb, tc, tn, rot, cd)
            dd = wp.length_sq(pi - pm)
            if dd < 1.0e-8 and (si < sm or (si == sm and i > me)):
                dupes = dupes | (1 << me)
    alive = alive & (~dupes)
    if popcount16(alive) <= 5:
        return alive
    # p0: largest separation
    i0 = int(-1)
    best = float(-3.4e38)
    for k in range(16):
        if (alive & (1 << k)) != 0:
            pk, sk = cand_point_sep(k, f, h, ta, tb, tc, tn, rot, cd)
            if sk > best:
                best = sk
                i0 = k
    mask = 1 << i0
    p0, s0 = cand_point_sep(i0, f, h, ta, tb, tc, tn, rot, cd)
    q0 = p0 - mn * wp.dot(p0, mn)
    i1 = int(-1)
    best = float(-3.4e38)
    for k in range(16):
        if (alive & (1 << k)) != 0 and (mask & (1 << k)) == 0:
            pk, sk = cand_point_sep(k, f, h, ta, tb, tc, tn, rot, cd)
            dk = wp.length((pk - mn * wp.dot(pk, mn)) - q0)
            if dk > best:
                best = dk
                i1 = k
    mask = mask | (1 << i1)
    p1, s1 = cand_point_sep(i1, f, h, ta, tb, tc, tn, rot, cd)
    q1 = p1 - mn * wp.dot(p1, mn)
    dr = wp.cross(mn, q1 - q0)
    fk = int(-1)
    best = float(-3.4e38)
    for k in range(16):
        if (alive & (1 << k)) != 0 and (mask & (1 << k)) == 0:
            pk, sk = cand_point_sep(k, f, h, ta, tb, tc, tn, rot, cd)
            dk = wp.dot(dr, (pk - mn * wp.dot(pk, mn)) - q0)
            if dk > best:
                best = dk
                fk = k
    mask = mask | (1 << fk)
    gk = int(-1)
    best = float(3.4e38)
    for k in range(16):
        if (alive & (1 << k)) != 0 and (mask & (1 << k)) == 0:
            pk, sk = cand_point_sep(k, f, h, ta, tb, tc, tn, rot, cd)
            dk = wp.dot(dr, (pk - mn * wp.dot(pk, mn)) - q0)
            if dk < best:
                best = dk
                gk = k
    mask = mask | (1 << gk)
    # the deepest of the rest (TKeepAnotherDeepestForPCM, then the fill to 5)
    while popcount16(mask) < 5:
        ik = int(-1)
        best = float(3.4e38)
        for k in range(16):
            if (alive & (1 << k)) != 0 and (mask & (1 << k)) == 0:
                pk, sk = cand_point_sep(k, f, h, ta, tb, tc, tn, rot, cd)
                if sk < best:
                    best = sk
                    ik = k
        mask = mask | (1 << ik)
    return mask


@wp.kernel
def k_box_tri(x: wp.array(dtype=vec3), T: wp.array(dtype=wp.vec3i), R: wp.mat33, p: vec3, h: vec3, cd: float, s: int,
              body: int, rest: float, lo: vec3, hi: vec3, C: Contacts):
    t = wp.tid()
    tv = T[t]
    wa = x[tv[0]]
    wb = x[tv[1]]
    wc = x[tv[2]]
    tlo = wp.min(wp.min(wa, wb), wc)
    thi = wp.max(wp.max(wa, wb), wc)
    if thi[0] < lo[0] or thi[1] < lo[1] or thi[2] < lo[2] or tlo[0] > hi[0] or tlo[1] > hi[1] or tlo[2] > hi[2]:
        return
    Rt = wp.transpose(R)
    ta = Rt @ (wa - p)
    tb = Rt @ (wb - p)
    tc = Rt @ (wc - p)
    tn = wp.normalize(wp.cross(tb - ta, tc - ta))
    sep = float(-3.4e38)
    feat = int(-1)
    mn = vec3(0.0, 0.0, 0.0)
    for f in range(6):
        n = box_face_n(f)
        max0 = wp.abs(n[0]) * h[0] + wp.abs(n[1]) * h[1] + wp.abs(n[2]) * h[2]
        min0 = -max0
        d0 = wp.dot(ta, n)
        d1 = wp.dot(tb, n)
        d2 = wp.dot(tc, n)
        dmin = wp.min(d0, wp.min(d1, d2))
        dmax = wp.max(d0, wp.max(d1, d2))
        if dmin > max0 + cd or min0 > dmax + cd:
            return
        if dmin - max0 > sep:
            sep = dmin - max0
            feat = f
            mn = n
    tp = wp.dot(tn, ta)
    pmin = float(3.4e38)
    pmax = float(-3.4e38)
    for k in range(8):
        cx = h[0]
        cy = h[1]
        cz = h[2]
        if k & 4 == 0:
            cx = -h[0]
        if k & 2 == 0:
            cy = -h[1]
        if k & 1 == 0:
            cz = -h[2]
        pr = wp.dot(vec3(cx, cy, cz), tn)
        pmin = wp.min(pmin, pr)
        pmax = wp.max(pmax, pr)
    if pmin > tp + cd or tp > pmax + cd:
        return
    if pmin - tp > sep:
        sep = pmin - tp
        feat = 6
        mn = -tn
    f1 = feat
    f2 = int(-1)
    if feat == 6:
        best = float(-3.4e38)
        for f in range(6):
            pr = wp.dot(box_face_n(f), mn)
            if pr > best:
                best = pr
                f1 = f
        maxdp = best * best
        maxdp2 = float(-10.0)
        be = int(-1)
        for e in range(12):
            a, b = edge_faces(e)
            en = box_face_n(a) + box_face_n(b)
            dp = wp.dot(en, mn)
            if (a == f1 or b == f1) and dp * dp > maxdp2:
                maxdp2 = dp * dp
                if a == f1:
                    f2 = b
                else:
                    f2 = a
            if dp > 0.0 and dp * dp > maxdp * wp.dot(en, en):
                maxdp = dp * dp / wp.dot(en, en)
                be = e
        if be >= 0:
            a, b = edge_faces(be)
            if wp.dot(box_face_n(a), mn) > wp.dot(box_face_n(b), mn):
                f1 = a
                f2 = b
            else:
                f1 = b
                f2 = a
    rot = rot_from_z(mn)
    for fi in range(2):
        f = f1
        if fi == 1:
            f = f2
        if f < 0:
            continue
        # valid candidates; with more than 5, PhysX's contactReduce<false, true, 5> (reference: contact_reduce5)
        valid = int(0)
        for k in range(16):
            ok, cp, nrm, sp, bc = box_tri_candidate(k, f, h, ta, tb, tc, tn, rot, cd)
            if ok:
                valid = valid | (1 << k)
        keepmask = valid
        if popcount16(valid) > 5:
            keepmask = contact_reduce5_mask(valid, f, h, ta, tb, tc, tn, rot, cd, mn)
        for k in range(16):
            ok, cp, nrm, sp, bc = box_tri_candidate(k, f, h, ta, tb, tc, tn, rot, cd)
            if not ok:
                continue
            keep = (keepmask & (1 << k)) != 0
            if keep:
                emit(C, s, body, 0, t, bc, R @ cp + p, R @ nrm, sp, rest,
                     wp.int64(s) * wp.int64(1 << 40) + wp.int64(t) * wp.int64(64) + wp.int64(fi * 16 + k + 32))


# ================================================================================================ rigid-cloth contact solve
@wp.struct
class RC:
    """Prepared rigid-cloth contacts (prepareRigidDbContact)."""
    n: int
    body: wp.array(dtype=wp.int32)
    isv: wp.array(dtype=wp.int32)
    tv: wp.array(dtype=wp.vec3i)        # vertex indices (vertex contact: (v, v, v) with bc (1, 0, 0))
    bc: wp.array(dtype=vec3)
    nrm: wp.array(dtype=vec3)
    init_pen: wp.array(dtype=float)
    t0: wp.array(dtype=vec3)
    raXn: wp.array(dtype=vec3)
    raXnF0: wp.array(dtype=vec3)
    raXnF1: wp.array(dtype=vec3)
    resp: wp.array(dtype=float)
    respF0: wp.array(dtype=float)
    respF1: wp.array(dtype=float)
    invm: wp.array(dtype=float)
    clamp: wp.array(dtype=float)
    fric: wp.array(dtype=float)
    comb: wp.array(dtype=wp.int32)
    applied: wp.array(dtype=vec2)
    active: wp.array(dtype=wp.int32)


@wp.struct
class Bodies:
    v: wp.array(dtype=vec3)
    w: wp.array(dtype=vec3)
    dl: wp.array(dtype=vec3)
    da: wp.array(dtype=vec3)
    count: wp.array(dtype=wp.int32)
    imp: wp.array(dtype=float)          # (nb * 6): linear, angular impulse of the pass


@wp.func
def body_state(b: int, B: Bodies):
    if b < 0:
        z = vec3(0.0, 0.0, 0.0)
        return z, z, z, z
    return B.v[b], B.w[b], B.dl[b], B.da[b]


@wp.func
def db_read(i: int, c: RC, acc: wp.array(dtype=vec3), v: wp.array(dtype=vec3), vel: int, dt: float):
    tv = c.tv[i]
    bc = c.bc[i]
    pos = acc[tv[0]] * bc[0] + acc[tv[1]] * bc[1] + acc[tv[2]] * bc[2]
    lin = pos
    if vel == 1:
        lin = (v[tv[0]] * bc[0] + v[tv[1]] * bc[1] + v[tv[2]] * bc[2]) * dt
    return pos, lin


@wp.func
def rc_cn(i: int, c: RC, B: Bodies, pos: vec3, lin: vec3, vel: int, dt: float):
    vb, wb, dl, da = body_state(c.body[i], B)
    n = c.nrm[i]
    sep = c.init_pen[i] + wp.dot(dl, n) + wp.dot(da, c.raXn[i]) - wp.dot(pos, n)
    rld = dl
    if vel == 1:
        rld = vec3(0.0, 0.0, 0.0)
    rl = rld - lin
    nv = wp.dot(vb, n) + wp.dot(wb, c.raXn[i])
    idt = 1.0 / dt
    CN = float(0.0)
    if vel == 1:
        CN = nv + (wp.max(0.0, sep) + wp.dot(rl, n)) * idt
    else:
        CN = nv + wp.max(c.clamp[i], sep * idt)
    return CN, rl


@wp.kernel
def k_rc_query(c: RC, B: Bodies, acc: wp.array(dtype=vec3), v: wp.array(dtype=vec3), dlt: wp.array(dtype=vec4), vel: int,
               dt: float):
    i = wp.tid()
    pos, lin = db_read(i, c, acc, v, vel, dt)
    if c.active[i] == 0:
        CN, rl = rc_cn(i, c, B, pos, lin, vel, dt)
        if CN < 0.0:
            c.active[i] = 1
    if c.active[i] == 1:
        tv = c.tv[i]
        bc = c.bc[i]
        if c.isv[i] == 1:
            wp.atomic_add(dlt, tv[0], vec4(0.0, 0.0, 0.0, 1.0))
        else:
            for q in range(3):
                if wp.abs(bc[q]) > 1.0e-3:
                    wp.atomic_add(dlt, tv[q], vec4(0.0, 0.0, 0.0, 1.0))
        b = c.body[i]
        if b >= 0:
            wp.atomic_add(B.count, b, 1)


@wp.func
def combine(a: float, b: float, mode: int):
    if mode == 1:
        return wp.min(a, b)
    if mode == 2:
        return a * b
    if mode == 3:
        return wp.max(a, b)
    return 0.5 * (a + b)


@wp.kernel
def k_rc_solve(c: RC, B: Bodies, acc: wp.array(dtype=vec3), v: wp.array(dtype=vec3), w: wp.array(dtype=float),
               dlt: wp.array(dtype=vec4), vel: int, dt: float, fric_db: float):
    i = wp.tid()
    if c.active[i] == 0:
        return
    pos, lin = db_read(i, c, acc, v, vel, dt)
    CN, rl = rc_cn(i, c, B, pos, lin, vel, dt)
    vb, wb, dl, da = body_state(c.body[i], B)
    tv = c.tv[i]
    bc = c.bc[i]
    ws = vec3(0.0, 0.0, 0.0)
    if c.isv[i] == 1:
        ws = vec3(w[tv[0]] * dlt[tv[0]][3], 0.0, 0.0)
    else:
        ws = vec3(w[tv[0]] * dlt[tv[0]][3], w[tv[1]] * dlt[tv[1]][3], w[tv[2]] * dlt[tv[2]][3])
    dinv = bc[0] * bc[0] * ws[0] + bc[1] * bc[1] * ws[1] + bc[2] * bc[2] * ws[2]
    b = c.body[i]
    rcount = float(1.0)
    if b >= 0:
        rcount = float(wp.max(B.count[b], 1))
    ur = rcount * c.resp[i] + dinv
    inv = float(0.0)
    if ur > 0.0:
        inv = 1.0 / ur
    ap = c.applied[i]
    accn = ap[0]
    dln = wp.max(-CN * inv, -accn)
    accn = accn + dln
    n = c.nrm[i]
    f0 = c.t0[i]
    f1 = wp.cross(n, f0)
    rad = da
    if vel == 1:
        rad = vec3(0.0, 0.0, 0.0)
    idt = 1.0 / dt
    CT0 = (wp.dot(f0, rl) + wp.dot(rad, c.raXnF0[i])) * idt + wp.dot(vb, f0) + wp.dot(wb, c.raXnF0[i])
    CT1 = (wp.dot(f1, rl) + wp.dot(rad, c.raXnF1[i])) * idt + wp.dot(vb, f1) + wp.dot(wb, c.raXnF1[i])
    rt = CT0 * f0 + CT1 * f1
    t2 = wp.dot(rt, rt)
    dlt_t = float(0.0)
    tang = vec3(0.0, 0.0, 0.0)
    raXt = vec3(0.0, 0.0, 0.0)
    if t2 > THRESH:
        tang = rt / wp.sqrt(t2)
        raXt = wp.dot(tang, f0) * c.raXnF0[i] + wp.dot(tang, f1) * c.raXnF1[i]
        u0 = rcount * c.respF0[i] + dinv
        u1 = rcount * c.respF1[i] + dinv
        i0 = float(0.0)
        i1 = float(0.0)
        if u0 > 0.0:
            i0 = 1.0 / u0
        if u1 > 0.0:
            i1 = 1.0 / u1
        l0 = CT0 * i0
        l1 = CT1 * i1
        mu = combine(c.fric[i], fric_db, c.comb[i])
        req = -wp.sqrt(l0 * l0 + l1 * l1)
        tgt = wp.max(ap[1] + req, -mu * accn)
        dlt_t = tgt - ap[1]
    if dln == 0.0 and dlt_t == 0.0:
        return
    d = -(dln * n + dlt_t * tang) * dt
    c.applied[i] = vec2(accn, ap[1] + dlt_t)
    if c.isv[i] == 1:
        if ws[0] > 0.0:
            wp.atomic_add(dlt, tv[0], vec4(d[0], d[1], d[2], 0.0) * ws[0])
    else:
        for q in range(3):
            wq = ws[q] * bc[q]
            if wq > 0.0:
                wp.atomic_add(dlt, tv[q], vec4(d[0], d[1], d[2], 0.0) * wq)
    if b >= 0 and c.invm[i] != 0.0:
        P = (n * dln + tang * dlt_t) * c.invm[i]
        A = c.raXn[i] * dln + raXt * dlt_t
        for q in range(3):
            wp.atomic_add(B.imp, b * 6 + q, P[q])
            wp.atomic_add(B.imp, b * 6 + 3 + q, A[q])


# ================================================================================================ self-collision
@wp.kernel
def k_tri_bounds(x: wp.array(dtype=vec3), T: wp.array(dtype=wp.vec3i), pad: float, lo: wp.array(dtype=vec3),
                 hi: wp.array(dtype=vec3)):
    t = wp.tid()
    tv = T[t]
    a = x[tv[0]]
    b = x[tv[1]]
    c = x[tv[2]]
    e = vec3(pad, pad, pad)
    lo[t] = wp.min(wp.min(a, b), c) - e
    hi[t] = wp.max(wp.max(a, b), c) + e


@wp.kernel
def k_vt_mid(x: wp.array(dtype=vec3), X: wp.array(dtype=vec3), T: wp.array(dtype=wp.vec3i), bvh: wp.uint64, cd: float,
             fd2: float, out: wp.array(dtype=wp.vec2i), cnt: wp.array(dtype=wp.int32)):
    """ClothTreeVertexTraverser + the exact rest-distance filter of cloth_clothContactPrepareLaunch."""
    v = wp.tid()
    p = x[v]
    e = vec3(cd, cd, cd)
    q = wp.bvh_query_aabb(bvh, p - e, p + e)
    t = int(0)
    while wp.bvh_query_next(q, t):
        tv = T[t]
        if v == tv[0] or v == tv[1] or v == tv[2]:
            continue
        a = x[tv[0]]
        b = x[tv[1]]
        c = x[tv[2]]
        lo = wp.min(wp.min(a, b), c) - e
        hi = wp.max(wp.max(a, b), c) + e
        if p[0] < lo[0] or p[1] < lo[1] or p[2] < lo[2] or p[0] > hi[0] or p[1] > hi[1] or p[2] > hi[2]:
            continue
        cp, s, tt = cpt_tri(p, a, b, c)
        d = p - cp
        d2 = wp.dot(d, d)
        if not (d2 < cd * cd and d2 > 1.0e-14):
            continue
        r0 = X[v]
        rd = wp.min(wp.length_sq(X[tv[0]] - r0), wp.min(wp.length_sq(X[tv[1]] - r0), wp.length_sq(X[tv[2]] - r0)))
        if rd <= fd2:
            continue
        rc, s2, t2 = cpt_tri(r0, X[tv[0]], X[tv[1]], X[tv[2]])
        if wp.length_sq(r0 - rc) <= fd2:
            continue
        k = wp.atomic_add(cnt, 0, 1)
        if k < out.shape[0]:
            out[k] = wp.vec2i(v, t)


@wp.func
def line_line(x0: vec3, x1: vec3, x2: vec3, x3: vec3):
    """closestPtLineLine: (valid, s, t, distSq)."""
    r0 = x1 - x0
    r1 = x3 - x2
    d = x2 - x0
    l0 = wp.dot(r0, r0)
    l1 = wp.dot(r1, r1)
    if l0 < 1.0e-18 or l1 < 1.0e-18:
        return False, 0.0, 0.0, wp.dot(d, d)
    L0 = wp.sqrt(l0)
    L1 = wp.sqrt(l1)
    u0 = r0 / L0
    u1 = r1 / L1
    if wp.abs(wp.dot(u0, u1)) > 0.9999:
        tp = wp.dot(x0 - x2, r1) / l1
        p1 = x2 + r1 * tp
        return False, 0.0, tp, wp.dot(p1 - x0, p1 - x0)
    a01 = -wp.dot(u0, u1)
    b0 = wp.dot(u0, d) / L0
    b1 = -wp.dot(u1, d) / L1
    det = 1.0 - a01 * a01
    if det < 1.0e-9:
        return False, 0.0, 0.0, wp.dot(d, d)
    inv = 1.0 / det
    s = (b0 - b1 * a01) * inv
    t = (b1 - a01 * b0) * inv
    pp = x2 + t * r1 - (x0 + s * r0)
    return True, s, t, wp.dot(pp, pp)


@wp.func
def pt_edge(v: vec3, a: vec3, b: vec3):
    r = b - a
    dd = wp.dot(r, r)
    if dd > 0.0:
        return wp.clamp(wp.dot(r, v - a) / dd, 0.0, 1.0)
    return 0.5


@wp.func
def edge_edge_d2(x0: vec3, x1: vec3, x2: vec3, x3: vec3):
    valid, s, t, d2 = line_line(x0, x1, x2, x3)
    if not valid:
        return d2
    if s < 0.0 or s > 1.0 or t < 0.0 or t > 1.0:
        best = float(3.4e38)
        for k in range(4):
            sc = float(0.0)
            tc = float(0.0)
            if k == 0:
                tc = pt_edge(x0, x2, x3)
            elif k == 1:
                sc = 1.0
                tc = pt_edge(x1, x2, x3)
            elif k == 2:
                sc = pt_edge(x2, x0, x1)
            else:
                sc = pt_edge(x3, x0, x1)
                tc = 1.0
            pp = (x0 * (1.0 - sc) + x1 * sc) - (x2 * (1.0 - tc) + x3 * tc)
            best = wp.min(best, wp.dot(pp, pp))
        return best
    return d2


@wp.kernel
def k_ee_mid(x: wp.array(dtype=vec3), X: wp.array(dtype=vec3), T: wp.array(dtype=wp.vec3i), own: wp.array(dtype=wp.int32),
             owned: wp.array(dtype=wp.int32), bvh: wp.uint64, cd: float, fd2: float, out: wp.array(dtype=vec4i),
             cnt: wp.array(dtype=wp.int32)):
    """ClothTreeEdgeTraverser + the exact rest-distance filter."""
    t0 = owned[wp.tid()]
    tv0 = T[t0]
    a = x[tv0[0]]
    b = x[tv0[1]]
    c = x[tv0[2]]
    e = vec3(cd, cd, cd)
    lo0 = wp.min(wp.min(a, b), c) - e
    hi0 = wp.max(wp.max(a, b), c) + e
    q = wp.bvh_query_aabb(bvh, lo0, hi0)
    t1 = int(0)
    while wp.bvh_query_next(q, t1):
        if not (t0 > t1):
            continue
        tv1 = T[t1]
        p0 = x[tv1[0]]
        p1 = x[tv1[1]]
        p2 = x[tv1[2]]
        lo1 = wp.min(wp.min(p0, p1), p2)
        hi1 = wp.max(wp.max(p0, p1), p2)
        if hi1[0] < lo0[0] or hi1[1] < lo0[1] or hi1[2] < lo0[2] or lo1[0] > hi0[0] or lo1[1] > hi0[1] or lo1[2] > hi0[2]:
            continue
        for e1 in range(3):
            if (own[t1] >> e1) & 1 == 0:
                continue
            i2 = tv1[e1]
            i3 = tv1[(e1 + 1) % 3]
            for e0 in range(3):
                if (own[t0] >> e0) & 1 == 0:
                    continue
                i0 = tv0[e0]
                i1 = tv0[(e0 + 1) % 3]
                if i0 == i2 or i0 == i3 or i1 == i2 or i1 == i3:
                    continue
                valid, s, t, d2 = line_line(x[i0], x[i1], x[i2], x[i3])
                if s < BT or s > 1.0 - BT or t < BT or t > 1.0 - BT:
                    continue
                if not (d2 < cd * cd and d2 > 1.0e-14):
                    continue
                rd = wp.min(wp.min(wp.length_sq(X[i0] - X[i2]), wp.length_sq(X[i0] - X[i3])),
                            wp.min(wp.length_sq(X[i1] - X[i2]), wp.length_sq(X[i1] - X[i3])))
                if rd <= fd2:
                    continue
                if edge_edge_d2(X[i0], X[i1], X[i2], X[i3]) <= fd2:
                    continue
                k = wp.atomic_add(cnt, 0, 1)
                if k < out.shape[0]:
                    out[k] = vec4i(t0, e0, t1, e1)


@wp.func
def vt_geom(v0: int, t: int, x: wp.array(dtype=vec3), T: wp.array(dtype=wp.vec3i), rd: float):
    tv = T[t]
    x0 = x[v0]
    x1 = x[tv[0]]
    x2 = x[tv[1]]
    x3 = x[tv[2]]
    cp, s, tt = cpt_tri(x0, x1, x2, x3)
    r = 1.0 - s - tt
    W = vec4(1.0, -r, -s, -tt)
    disp = x0 - r * x1 - s * x2 - tt * x3
    d2 = wp.dot(disp, disp)
    ok = d2 <= rd * rd
    nrm = vec3(0.0, 0.0, 0.0)
    if d2 < NFALL:
        tn = wp.cross(x2 - x1, x3 - x1)
        tl = wp.dot(tn, tn)
        if tl < THRESH:
            ok = False
        else:
            tn = tn / wp.sqrt(tl)
            if wp.dot(tn, x0 - x1) < 0.0:
                tn = -tn
            nrm = tn
    else:
        nrm = disp / wp.sqrt(d2)
    return ok, W, nrm, disp


@wp.func
def ee_geom(i0: int, i1: int, i2: int, i3: int, x: wp.array(dtype=vec3), rd: float):
    x0 = x[i0]
    x1 = x[i1]
    x2 = x[i2]
    x3 = x[i3]
    valid, s, t, d2 = line_line(x0, x1, x2, x3)
    W = vec4(1.0 - s, s, -(1.0 - t), -t)
    disp = W[0] * x0 + W[1] * x1 + W[2] * x2 + W[3] * x3
    nrm = vec3(0.0, 0.0, 0.0)
    ok = True
    if s < BT or s > 1.0 - BT or t < BT or t > 1.0 - BT:
        ok = False
    if wp.dot(disp, disp) > rd * rd:
        ok = False
    if d2 < NFALL:
        if not valid:
            ok = False
        en = wp.cross(x1 - x0, x3 - x2)
        el = wp.dot(en, en)
        if el < THRESH:
            ok = False
        else:
            nrm = en / wp.sqrt(el)
    elif d2 > 0.0:
        nrm = disp / wp.sqrt(d2)
    if not valid:
        W = vec4(0.5, 0.5, -0.5, -0.5)
    return ok, W, nrm, disp


@wp.func
def ee_idx(e: vec4i, T: wp.array(dtype=wp.vec3i)):
    a = T[e[0]]
    b = T[e[2]]
    return a[e[1]], a[(e[1] + 1) % 3], b[e[3]], b[(e[3] + 1) % 3]


@wp.kernel
def k_cc_count(ee: int, vt: wp.array(dtype=wp.vec2i), eep: wp.array(dtype=vec4i), x: wp.array(dtype=vec3),
               T: wp.array(dtype=wp.vec3i), rd: float, dlt: wp.array(dtype=vec4), act: wp.array(dtype=wp.int32)):
    k = wp.tid()
    ok = False
    W = vec4(0.0)
    i0 = int(0)
    i1 = int(0)
    i2 = int(0)
    i3 = int(0)
    if ee == 0:
        p = vt[k]
        tv = T[p[1]]
        i0 = p[0]
        i1 = tv[0]
        i2 = tv[1]
        i3 = tv[2]
        ok, W, nrm, disp = vt_geom(p[0], p[1], x, T, rd)
    else:
        i0, i1, i2, i3 = ee_idx(eep[k], T)
        ok, W, nrm, disp = ee_geom(i0, i1, i2, i3, x, rd)
    act[k] = 0
    if ok:
        act[k] = 1
        if wp.abs(W[0]) > 1.0e-3:
            wp.atomic_add(dlt, i0, vec4(0.0, 0.0, 0.0, wp.abs(W[0])))
        if wp.abs(W[1]) > 1.0e-3:
            wp.atomic_add(dlt, i1, vec4(0.0, 0.0, 0.0, wp.abs(W[1])))
        if wp.abs(W[2]) > 1.0e-3:
            wp.atomic_add(dlt, i2, vec4(0.0, 0.0, 0.0, wp.abs(W[2])))
        if wp.abs(W[3]) > 1.0e-3:
            wp.atomic_add(dlt, i3, vec4(0.0, 0.0, 0.0, wp.abs(W[3])))


@wp.kernel
def k_cc_solve(ee: int, vt: wp.array(dtype=wp.vec2i), eep: wp.array(dtype=vec4i), x: wp.array(dtype=vec3),
               v: wp.array(dtype=vec3), prev: wp.array(dtype=vec4), w: wp.array(dtype=float), T: wp.array(dtype=wp.vec3i),
               rd: float, dlt: wp.array(dtype=vec4), act: wp.array(dtype=wp.int32), vel: int, dt: float, clamp: float,
               mu: float):
    k = wp.tid()
    if act[k] == 0:
        return
    W = vec4(0.0)
    nfd = vec3(0.0)
    disp = vec3(0.0)
    ok = False
    i0 = int(0)
    i1 = int(0)
    i2 = int(0)
    i3 = int(0)
    if ee == 0:
        p = vt[k]
        tv = T[p[1]]
        i0 = p[0]
        i1 = tv[0]
        i2 = tv[1]
        i3 = tv[2]
        ok, W, nfd, disp = vt_geom(p[0], p[1], x, T, rd)
    else:
        i0, i1, i2, i3 = ee_idx(eep[k], T)
        ok, W, nfd, disp = ee_geom(i0, i1, i2, i3, x, rd)
    if not ok:
        return
    nrm = -nfd
    # bc and inflated inverse masses of the two sides (VT: vertex | triangle; EE: edge | edge)
    b0 = vec4(1.0, 0.0, 0.0, 0.0)
    b1 = vec4(0.0, -W[1], -W[2], -W[3])
    if ee == 1:
        b0 = vec4(W[0], W[1], 0.0, 0.0)
        b1 = vec4(0.0, 0.0, -W[2], -W[3])
    m = vec4(dlt[i0][3] * w[i0], dlt[i1][3] * w[i1], dlt[i2][3] * w[i2], dlt[i3][3] * w[i3])
    l0 = vec3(0.0)
    l1 = vec3(0.0)
    p0 = vec3(0.0)
    p1 = vec3(0.0)
    init = float(0.0)
    if vel == 0:
        d0 = x[i0] - vec3(prev[i0][0], prev[i0][1], prev[i0][2])
        d1 = x[i1] - vec3(prev[i1][0], prev[i1][1], prev[i1][2])
        d2 = x[i2] - vec3(prev[i2][0], prev[i2][1], prev[i2][2])
        d3 = x[i3] - vec3(prev[i3][0], prev[i3][1], prev[i3][2])
        l0 = b0[0] * d0 + b0[1] * d1 + b0[2] * d2 + b0[3] * d3
        l1 = b1[0] * d0 + b1[1] * d1 + b1[2] * d2 + b1[3] * d3
        rel = W[0] * d0 + W[1] * d1 + W[2] * d2 + W[3] * d3
        init = wp.dot(disp - rel, nfd) - rd
        p0 = l0
        p1 = l1
    else:
        init = wp.dot(disp, nfd) - rd
        l0 = (b0[0] * v[i0] + b0[1] * v[i1] + b0[2] * v[i2] + b0[3] * v[i3]) * dt
        l1 = (b1[0] * v[i0] + b1[1] * v[i1] + b1[2] * v[i2] + b1[3] * v[i3]) * dt
    rl = l1 - l0
    sep = init + wp.dot(p1 - p0, nrm)
    idt = 1.0 / dt
    CN = float(0.0)
    if vel == 1:
        CN = (wp.max(0.0, sep) + wp.dot(rl, nrm)) * idt
    else:
        CN = wp.max(clamp, sep * idt)
    if not (CN < 0.0):
        return
    ur = b0[0] * b0[0] * m[0] + b0[1] * b0[1] * m[1] + b1[1] * b1[1] * m[1] + b1[2] * b1[2] * m[2] + b1[3] * b1[3] * m[3]
    if ee == 1:
        ur = b0[0] * b0[0] * m[0] + b0[1] * b0[1] * m[1] + b1[2] * b1[2] * m[2] + b1[3] * b1[3] * m[3]
    inv = float(0.0)
    if ur > 1.0e-16:
        inv = 1.0 / ur
    dln = -CN * inv
    tdir = rl - nrm * wp.dot(rl, nrm)
    tl = wp.length(tdir)
    if tl > 0.0:
        tdir = tdir / tl
    dlt_t = wp.max(-tl * idt * inv, -dln * mu)
    if dln == 0.0 and dlt_t == 0.0:
        return
    d = -(dln * nrm + dlt_t * tdir) * dt
    dd = vec4(d[0], d[1], d[2], 0.0)
    if ee == 0:
        if m[0] > 0.0:
            wp.atomic_add(dlt, i0, dd * m[0])
        if m[1] * b1[1] > 0.0:
            wp.atomic_sub(dlt, i1, dd * (m[1] * b1[1]))
        if m[2] * b1[2] > 0.0:
            wp.atomic_sub(dlt, i2, dd * (m[2] * b1[2]))
        if m[3] * b1[3] > 0.0:
            wp.atomic_sub(dlt, i3, dd * (m[3] * b1[3]))
    else:
        if m[0] * b0[0] > 0.0:
            wp.atomic_add(dlt, i0, dd * (m[0] * b0[0]))
        if m[1] * b0[1] > 0.0:
            wp.atomic_add(dlt, i1, dd * (m[1] * b0[1]))
        if m[2] * b1[2] > 0.0:
            wp.atomic_sub(dlt, i2, dd * (m[2] * b1[2]))
        if m[3] * b1[3] > 0.0:
            wp.atomic_sub(dlt, i3, dd * (m[3] * b1[3]))


@wp.kernel
def k_moved(x: wp.array(dtype=vec3), prev: wp.array(dtype=vec4), co2: float, flag: wp.array(dtype=wp.int32)):
    i = wp.tid()
    p = prev[i]
    d = x[i] - vec3(p[0], p[1], p[2])
    if p[3] == 0.0 or wp.dot(d, d) > co2:
        flag[0] = 1


@wp.kernel
def k_set_prev(x: wp.array(dtype=vec3), prev: wp.array(dtype=vec4)):
    i = wp.tid()
    p = x[i]
    prev[i] = vec4(p[0], p[1], p[2], 1.0)


@wp.kernel
def k_keys_vt(p: wp.array(dtype=wp.vec2i), nt: int, keys: wp.array(dtype=wp.int32), vals: wp.array(dtype=wp.int32)):
    k = wp.tid()
    keys[k] = p[k][0] * nt + p[k][1]
    vals[k] = k


@wp.kernel
def k_keys_ee(p: wp.array(dtype=vec4i), nt: int, keys: wp.array(dtype=wp.int32), vals: wp.array(dtype=wp.int32)):
    k = wp.tid()
    e = p[k]
    keys[k] = (e[0] * 3 + e[1]) * nt * 3 + e[2] * 3 + e[3]
    vals[k] = k


@wp.kernel
def k_gather_vt(src: wp.array(dtype=wp.vec2i), idx: wp.array(dtype=wp.int32), dst: wp.array(dtype=wp.vec2i)):
    k = wp.tid()
    dst[k] = src[idx[k]]


@wp.kernel
def k_gather_ee(src: wp.array(dtype=vec4i), idx: wp.array(dtype=wp.int32), dst: wp.array(dtype=vec4i)):
    k = wp.tid()
    dst[k] = src[idx[k]]


# ================================================================================================ host side
class _PrepShim:
    """The fields of the cloth that the reference's contact prep reads (TGS: the accumulated delta is zero at prep)."""

    def __init__(self, n, tris, clamp, scene):
        self.acc = np.zeros((n, 3), np.float32)
        self.tris = tris
        self.pen_bias_clamp = clamp
        self._scene = scene


class IsaacClothWarp:
    """GPU engine with the interface of :class:`src.cloth.isaac_reference.IsaacClothRef` (``x``, ``v``, ``step``)."""

    def __init__(self, X_rest, tris, s: IsaacSettings | None = None, x0=None, inv_mass=None, topo=None, device="cuda:0",
                 max_contacts: int = 400000, max_pairs: int = 400000):
        from .isaac_reference import IsaacClothRef
        self.s = s = s or IsaacSettings()
        self.device = device
        ref = IsaacClothRef(X_rest, tris, s, x0=x0, inv_mass=inv_mass, topo=topo)     # host data (topology, masses)
        self.topo = tp = ref.topo
        self.n = ref.n
        self.tris = ref.tris
        self.X = ref.X
        self.rest_offset, self.contact_offset = ref.rest_offset, ref.contact_offset
        self.filter_dist, self.pen_bias_clamp = ref.filter_dist, ref.pen_bias_clamp
        self.area_total = ref.area_total
        d = device
        f = np.float32
        self.w_np = ref.w.copy()
        self._x = wp.array(ref.x, dtype=vec3, device=d)
        self._v = wp.zeros(self.n, dtype=vec3, device=d)
        self._acc = wp.zeros(self.n, dtype=vec3, device=d)
        self._w = wp.array(ref.w, dtype=float, device=d)
        self._dlt = wp.zeros(self.n, dtype=vec4, device=d)
        self._prev = wp.zeros(self.n, dtype=vec4, device=d)
        self._X = wp.array(self.X, dtype=vec3, device=d)
        self._T = wp.array(self.tris.astype(np.int32), dtype=wp.vec3i, device=d)
        self._own = wp.array(tp.own.astype(np.int32), dtype=wp.int32, device=d)
        self._owned = wp.array(tp.tris_owned.astype(np.int32), dtype=wp.int32, device=d)
        self._nst = wp.array(tp.nst_tris.astype(np.int32).reshape(-1, 3), dtype=wp.vec3i, device=d)
        self._nstq = wp.array(tp.nst_qinv.astype(f).reshape(-1, 4), dtype=vec4, device=d)
        self._pairs = {}
        for key, V, ends, remap, hp, accc, bend in (("sp", tp.sp_v, tp.sp_part_end, tp.sp_remap, tp.sp_has_pred, tp.sp_acc_copies, tp.sp_bend),
                                                    ("np", tp.np_v, tp.np_part_end, tp.np_remap, tp.np_has_pred, tp.np_acc_copies, tp.np_bend)):
            npair = len(V)
            if npair == 0:
                continue
            counts = np.diff(np.r_[0, accc]).astype(f)
            self._pairs[key] = dict(
                n=npair, ends=list(ends), V=wp.array(V.astype(np.int32), dtype=vec4i, device=d),
                remap=wp.array(remap.astype(np.int32), dtype=wp.int32, device=d), hp=wp.array(hp.astype(np.int32), dtype=wp.int32, device=d),
                accc=wp.array(accc.astype(np.int32), dtype=wp.int32, device=d), counts=wp.array(counts, dtype=float, device=d),
                bend=wp.array(bend.astype(f).reshape(-1, 2), dtype=vec2, device=d),
                slots=wp.zeros(len(remap), dtype=vec3, device=d))
        if "sp" in self._pairs:
            self._pairs["sp"]["redges"] = wp.array(tp.sp_rest_edges.astype(f), dtype=vec4, device=d)
            self._pairs["sp"]["rlen"] = wp.array(tp.sp_rest_len.astype(f), dtype=float, device=d)
        self._dummy4 = wp.zeros(1, dtype=vec4, device=d)
        # contacts
        C = Contacts()
        C.count = wp.zeros(1, dtype=wp.int32, device=d)
        C.shape = wp.zeros(max_contacts, dtype=wp.int32, device=d)
        C.body = wp.zeros(max_contacts, dtype=wp.int32, device=d)
        C.isv = wp.zeros(max_contacts, dtype=wp.int32, device=d)
        C.elem = wp.zeros(max_contacts, dtype=wp.int32, device=d)
        C.bary = wp.zeros(max_contacts, dtype=vec3, device=d)
        C.point = wp.zeros(max_contacts, dtype=vec3, device=d)
        C.normal = wp.zeros(max_contacts, dtype=vec3, device=d)
        C.pen = wp.zeros(max_contacts, dtype=float, device=d)
        C.rest = wp.zeros(max_contacts, dtype=float, device=d)
        C.key = wp.zeros(max_contacts, dtype=wp.int64, device=d)
        self._C = C
        self.rc = None
        self.contacts = None
        # self-collision
        self._vt_raw = wp.zeros(max_pairs, dtype=wp.vec2i, device=d)
        self._ee_raw = wp.zeros(max_pairs, dtype=vec4i, device=d)
        self._vt = wp.zeros(max_pairs, dtype=wp.vec2i, device=d)
        self._ee = wp.zeros(max_pairs, dtype=vec4i, device=d)
        self._keys = wp.zeros(2 * max_pairs, dtype=wp.int32, device=d)
        self._vals = wp.zeros(2 * max_pairs, dtype=wp.int32, device=d)
        self._cnt = wp.zeros(2, dtype=wp.int32, device=d)
        self._act = wp.zeros(max_pairs, dtype=wp.int32, device=d)
        self._flag = wp.zeros(1, dtype=wp.int32, device=d)
        self.n_vt = self.n_ee = 0
        self._tlo = wp.zeros(len(self.tris), dtype=vec3, device=d)
        self._thi = wp.zeros(len(self.tris), dtype=vec3, device=d)
        self._bvh = None
        self._awake = wp.zeros(1, dtype=wp.int32, device=d)
        self._mm = wp.zeros(2, dtype=vec3, device=d)
        self._vmax = wp.zeros(1, dtype=float, device=d)
        self.wake_counter = s.sleep_reset_counter
        self.asleep = False
        self.bp_lag = 2
        self._bounds = None             # the bound of the actor at insertion: set at the first step
        self.t = 0.0
        self.stats = StepStats()
        self.n_bodies = 0
        self._B = None

    # ---------------------------------------------------------------------------------------------- state access
    @property
    def x(self) -> np.ndarray:
        return self._x.numpy()

    @x.setter
    def x(self, val):
        self._x.assign(np.asarray(val, np.float32))

    @property
    def v(self) -> np.ndarray:
        return self._v.numpy()

    @v.setter
    def v(self, val):
        self._v.assign(np.asarray(val, np.float32))

    @property
    def w(self) -> np.ndarray:
        return self.w_np

    @property
    def mass(self) -> np.ndarray:
        with np.errstate(divide="ignore"):
            return np.where(self.w_np > 0, 1.0 / self.w_np.astype(np.float64), np.inf)

    def _root_bound(self, expansion, vmax=0.0):
        self._mm.assign(np.array([[3e38] * 3, [-3e38] * 3], np.float32))
        self._vmax.zero_()
        wp.launch(k_minmax, self.n, inputs=[self._x, self._mm, self._vmax, self._v], device=self.device)
        mm = self._mm.numpy()
        return mm[0] - expansion, mm[1] + expansion

    # ---------------------------------------------------------------------------------------------- pieces
    def _shell(self, dts):
        s, d = self.s, self.device
        E, nu, th = float(s.youngs), float(s.poissons), float(s.thickness)
        st = 0
        for e in self.topo.nst_part_end:
            if e > st:
                wp.launch(k_nst, int(e - st), inputs=[int(st), self._nst, self._nstq, self._x, self._v, self._acc, self._w,
                                                       float(dts), E, nu, th], device=d)
            st = e
        for key in ("sp", "np"):
            P = self._pairs.get(key)
            if P is None or (key == "np" and not self.topo.np_active_bending):
                continue
            st = 0
            red = P.get("redges", self._dummy4)
            rl = P.get("rlen", P["counts"])
            for e in P["ends"]:
                if e > st:
                    wp.launch(k_pairs, int(e - st), inputs=[int(st), P["n"], 1 if key == "sp" else 0, P["V"], red, rl, P["bend"],
                                                             P["remap"], P["hp"], P["counts"], P["slots"], self._x, self._w,
                                                             float(dts), E, nu, th], device=d)
                st = e
            wp.launch(k_average, self.n, inputs=[self._x, self._v, self._acc, self._w, P["slots"], P["accc"], 4 * P["n"],
                                                 float(1.0 / dts)], device=d)

    def _apply(self, dt, vel):
        wp.launch(k_apply_delta, self.n, inputs=[self._x, self._v, self._acc, self._dlt, float(dt), 1 if vel else 0], device=self.device)

    def narrowphase(self, scene: RigidScene, arm=None):
        """Contact generation of the step on the GPU, sorted on the host (deterministic order), prepared with the reference's
        ``prepareRigidDbContact`` port; returns the reference's :class:`RigidContacts`."""
        from .isaac_reference import RigidContacts
        s, d = self.s, self.device
        C = self._C
        C.count.zero_()
        co_c, ro_c = float(self.contact_offset), float(self.rest_offset)
        for k, sh in enumerate(scene.shapes):
            R, p = scene.world_pose(k, arm)
            R = R.astype(np.float32)
            p = p.astype(np.float32)
            so = sh.resolved_contact_offset(s.dt)
            cd = co_c + so
            if sh.kind == BOX:
                ext = np.abs(R) @ np.asarray(sh.half, np.float32)
            else:
                ext = np.abs(R[:, 0]) * sh.half_height + sh.radius
            if self.bp_bound is not None:
                blo, bhi = self.bp_bound
                if np.any(bhi < p - ext - so) or np.any(blo > p + ext + so):
                    continue
            lo, hi = vec3(*(p - ext - cd)), vec3(*(p + ext + cd))
            rest = ro_c + sh.rest_offset
            Rm = wp.mat33(*R.ravel().tolist())
            pv = vec3(*p.tolist())
            if sh.kind == BOX:
                h = vec3(*np.asarray(sh.half, np.float32).tolist())
                wp.launch(k_box_vertex, self.n, inputs=[self._x, Rm, pv, h, float(cd), k, sh.body, float(rest), C], device=d)
                wp.launch(k_box_tri, len(self.tris), inputs=[self._x, self._T, Rm, pv, h, float(cd), k, sh.body, float(rest), lo, hi, C], device=d)
            elif sh.kind == CAPSULE:
                wp.launch(k_capsule_tri, len(self.tris), inputs=[self._x, self._T, Rm, pv, float(sh.half_height), float(sh.radius),
                                                                  float(cd), k, sh.body, float(rest), lo, hi, C], device=d)
            elif sh.kind == SPHERE:
                wp.launch(k_sphere_tri, len(self.tris), inputs=[self._x, self._T, pv, float(sh.radius), float(cd), k, sh.body,
                                                                 float(rest), lo, hi, C], device=d)
        nk = min(int(C.count.numpy()[0]), C.shape.shape[0])
        g = lambda a: a.numpy()[:nk]
        key = g(C.key)
        o = np.argsort(key, kind="stable")
        c = RigidContacts(shape=g(C.shape)[o].astype(np.int64), body=g(C.body)[o].astype(np.int64), is_vertex=g(C.isv)[o].astype(bool),
                          elem=g(C.elem)[o].astype(np.int64), bary=g(C.bary)[o], point=g(C.point)[o], normal=g(C.normal)[o],
                          pen=g(C.pen)[o], rest=g(C.rest)[o])
        c.wakes = bool(nk and (c.body >= 0).any())
        return c

    def _upload_rc(self, c):
        d = self.device
        k = c.count
        rc = RC()
        rc.n = k
        tv = np.where(c.is_vertex[:, None], np.repeat(c.elem[:, None], 3, 1), self.tris[np.where(c.is_vertex, 0, c.elem)])
        bc = np.where(c.is_vertex[:, None], np.array([1.0, 0.0, 0.0], np.float32), c.bary).astype(np.float32)
        A = lambda a, dt: wp.array(np.ascontiguousarray(a), dtype=dt, device=d)
        rc.body = A(c.body.astype(np.int32), wp.int32)
        rc.isv = A(c.is_vertex.astype(np.int32), wp.int32)
        rc.tv = A(tv.astype(np.int32).reshape(-1, 3), wp.vec3i)
        rc.bc = A(bc.reshape(-1, 3), vec3)
        rc.nrm = A(c.n.reshape(-1, 3), vec3)
        rc.init_pen = A(c.init_pen, float)
        rc.t0 = A(c.t0.reshape(-1, 3), vec3)
        rc.raXn = A(c.raXn.reshape(-1, 3), vec3)
        rc.raXnF0 = A(c.raXnF0.reshape(-1, 3), vec3)
        rc.raXnF1 = A(c.raXnF1.reshape(-1, 3), vec3)
        rc.resp = A(c.resp, float)
        rc.respF0 = A(c.respF0, float)
        rc.respF1 = A(c.respF1, float)
        rc.invm = A(c.inv_mass0, float)
        rc.clamp = A(c.clamp, float)
        rc.fric = A(c.fric_r, float)
        rc.comb = A(c.comb.astype(np.int32), wp.int32)
        rc.applied = wp.zeros(max(k, 1), dtype=vec2, device=d)
        rc.active = wp.zeros(max(k, 1), dtype=wp.int32, device=d)
        self.rc = rc

    def _bodies(self, arm):
        nb = max(1, self.n_bodies)
        if self._B is None or self._B.v.shape[0] != nb:
            B = Bodies()
            d = self.device
            B.v = wp.zeros(nb, dtype=vec3, device=d)
            B.w = wp.zeros(nb, dtype=vec3, device=d)
            B.dl = wp.zeros(nb, dtype=vec3, device=d)
            B.da = wp.zeros(nb, dtype=vec3, device=d)
            B.count = wp.zeros(nb, dtype=wp.int32, device=d)
            B.imp = wp.zeros(nb * 6, dtype=float, device=d)
            self._B = B
        B = self._B
        if arm is not None and self.n_bodies:
            st = np.array([np.concatenate(arm.body_state(b)) for b in range(self.n_bodies)], np.float32)
            B.v.assign(st[:, 0:3])
            B.w.assign(st[:, 3:6])
            B.dl.assign(st[:, 6:9])
            B.da.assign(st[:, 9:12])
        B.count.zero_()
        B.imp.zero_()
        return B

    def _rigid_pass(self, arm, dt, vel):
        rc = self.rc
        if rc is None or rc.n == 0:
            return
        d = self.device
        B = self._bodies(arm)
        wp.launch(k_rc_query, rc.n, inputs=[rc, B, self._acc, self._v, self._dlt, 1 if vel else 0, float(dt)], device=d)
        wp.launch(k_rc_solve, rc.n, inputs=[rc, B, self._acc, self._v, self._w, self._dlt, 1 if vel else 0, float(dt),
                                            float(self.s.dynamic_friction)], device=d)
        self._apply(dt, vel)
        if arm is not None and self.n_bodies:
            imp = B.imp.numpy().reshape(-1, 6).astype(np.float64)
            out = {b: imp[b] for b in range(self.n_bodies) if np.any(imp[b])}
            if out:
                arm.apply_impulses(out)
                for b, P in out.items():
                    self.stats.link_impulse[b] = self.stats.link_impulse.get(b, np.zeros(6)) + P

    def _self_midphase(self):
        d = self.device
        cd = float(2.0 * self.contact_offset)
        fd2 = float(self.filter_dist) ** 2
        wp.launch(k_tri_bounds, len(self.tris), inputs=[self._x, self._T, 0.0, self._tlo, self._thi], device=d)
        if self._bvh is None:
            self._bvh = wp.Bvh(self._tlo, self._thi)
        else:
            self._bvh.refit()
        self._cnt.zero_()
        cv = self._cnt[0:1]
        ce = self._cnt[1:2]
        wp.launch(k_vt_mid, self.n, inputs=[self._x, self._X, self._T, self._bvh.id, cd, fd2, self._vt_raw, cv], device=d)
        wp.launch(k_ee_mid, len(self.topo.tris_owned), inputs=[self._x, self._X, self._T, self._own, self._owned, self._bvh.id,
                                                              cd, fd2, self._ee_raw, ce], device=d)
        cnt = self._cnt.numpy()
        mp = self._vt.shape[0]
        self.n_vt, self.n_ee = min(int(cnt[0]), mp), min(int(cnt[1]), mp)
        nt = len(self.tris)
        for n, raw, dst, kk, gk in ((self.n_vt, self._vt_raw, self._vt, k_keys_vt, k_gather_vt),
                                     (self.n_ee, self._ee_raw, self._ee, k_keys_ee, k_gather_ee)):
            if n == 0:
                continue
            wp.launch(kk, n, inputs=[raw, nt, self._keys, self._vals], device=d)
            wp.utils.radix_sort_pairs(self._keys, self._vals, n)
            wp.launch(gk, n, inputs=[raw, self._vals, dst], device=d)

    def _cc(self, dt, vel):
        d = self.device
        rd = float(2.0 * self.rest_offset)
        for ee, n in ((0, self.n_vt), (1, self.n_ee)):
            if n == 0:
                continue
            wp.launch(k_cc_count, n, inputs=[ee, self._vt, self._ee, self._x, self._T, rd, self._dlt, self._act], device=d)
            wp.launch(k_cc_solve, n, inputs=[ee, self._vt, self._ee, self._x, self._v, self._prev, self._w, self._T, rd,
                                             self._dlt, self._act, 1 if vel else 0, float(dt), float(self.pen_bias_clamp),
                                             float(self.s.dynamic_friction)], device=d)
            self._apply(dt, vel)

    def _self_position(self, it, dts):
        s = self.s
        if s.pair_updates() == 0:
            self._flag.zero_()
            wp.launch(k_moved, self.n, inputs=[self._x, self._prev, float(self.contact_offset) ** 2, self._flag], device=self.device)
            update = bool(self._flag.numpy()[0])
        else:
            update = it % max(1, int(math.ceil(s.pos_iters / s.pair_updates()))) == 0
        if update:
            wp.launch(k_set_prev, self.n, inputs=[self._x, self._prev], device=self.device)
            self._self_midphase()
            self.stats.pair_updates += 1
        self.stats.vt_pairs, self.stats.ee_pairs = self.n_vt, self.n_ee
        for _ in range(max(1, s.collision_substeps)):
            self._cc(dts, False)

    # ---------------------------------------------------------------------------------------------- one step
    def step(self, scene=None, arm=None):
        """One PhysX step (the reference's ``IsaacClothRef.step``, same order)."""
        s, d = self.s, self.device
        st = self.stats = StepStats()
        dts = s.dt / s.pos_iters
        if self._bounds is None:
            self._bounds = [self._root_bound(float(self.contact_offset))]
        self.bp_bound = self._bounds[max(0, len(self._bounds) - self.bp_lag)]
        if arm is not None:
            arm.begin_step(s.dt, s.pos_iters)
            self.n_bodies = arm.n_bodies
        if scene is not None:
            self.contacts = self.narrowphase(scene, arm)
            if self.asleep and self.contacts.wakes:
                self.asleep = False
                self.wake_counter = s.sleep_reset_counter
        if self.asleep:
            if arm is not None:
                for _ in range(s.pos_iters):
                    arm.substep_velocity(dts)
                    arm.substep_integrate(dts)
                arm.end_step()
            st.asleep = True
            self.t += s.dt
            return st
        g = vec3(*[float(a) for a in s.gravity])
        ext = 1 if s.external_forces_every_iteration else 0
        wp.launch(k_preint, self.n, inputs=[self._v, self._w, self._acc, g, float(s.dt), float(s.linear_damping), 1 - ext], device=d)
        # broadphase bound refit (cloth_refitBoundLaunch)
        lo, hi = self._root_bound(0.0)
        vmax = float(self._vmax.numpy()[0])
        spec = vmax * s.dt if s.pair_updates() == 0 else 0.0
        e = max(s.pair_updates(), 1) * (float(self.contact_offset) + spec)
        self._bounds = (self._bounds + [(lo - e, hi + e)])[-8:]
        if self.contacts is not None:
            from .isaac_reference import _prep_rigid
            shim = _PrepShim(self.n, self.tris, self.pen_bias_clamp, scene)
            _prep_rigid(shim, self.contacts, arm)
            self._upload_rc(self.contacts)
        else:
            self.rc = None
        for it in range(s.pos_iters):
            if arm is not None:
                arm.substep_velocity(dts)
            wp.launch(k_integrate, self.n, inputs=[self._x, self._v, self._w, self._acc, g, float(dts), float(s.linear_damping), ext], device=d)
            if s.self_collision:
                self._self_position(it, dts)
            self._shell(dts)
            self._rigid_pass(arm, dts, False)
            if arm is not None:
                arm.substep_integrate(dts)
        for it in range(s.vel_iters):
            if s.self_collision:
                self._cc(dts, True)
            self._rigid_pass(arm, dts, True)
        if arm is not None:
            arm.end_step()
        self._awake.zero_()
        always = 1 if (s.solver == "TGS" and not s.external_forces_every_iteration) else 0
        wp.launch(k_finalize, self.n, inputs=[self._v, self._acc, self._w, float(s.dt), float(s.settling_threshold),
                                              float(s.sleep_threshold), float(s.settling_damping), always, self._awake], device=d)
        if s.sleeping:
            if int(self._awake.numpy()[0]) > 0:
                self.wake_counter = s.sleep_reset_counter
            else:
                self.wake_counter = max(0.0, self.wake_counter - float(s.dt))
            self.asleep = self.wake_counter <= 0.0
        if self.rc is not None and self.rc.n:
            st.rigid_contacts = self.rc.n
            st.rigid_active = int(self.rc.active.numpy()[: self.rc.n].sum())
        self.t += s.dt
        st.asleep = self.asleep
        return st
