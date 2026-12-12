"""Experimental co-rotational Q4: 2x2 surface quadrature, MITC4 edge-tied shear,
five through-thickness plane-stress J2 points. Reuses the can's mass and contact.
"""

import numpy as np
import warp as wp
from src.shell.warp_engine import mat43, frame, return_map, pre_step, pre_step_bodies


@wp.func
def rotate_stress(s: wp.vec3, c: float, b: float):
    return wp.vec3(
        c * c * s[0] - 2.0 * c * b * s[2] + b * b * s[1],
        b * b * s[0] + 2.0 * c * b * s[2] + c * c * s[1],
        b * c * (s[0] - s[1]) + (c * c - b * b) * s[2],
    )


@wp.kernel(enable_backward=False)
def evaluate(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    w: wp.array(dtype=wp.vec3),
    q: wp.array(dtype=int),
    th: wp.array(dtype=float),
    mat: wp.array(dtype=int),
    young: wp.array(dtype=float),
    poisson: wp.array(dtype=float),
    tab: wp.array(dtype=float),
    dep: wp.array(dtype=float),
    ntab: int,
    xi: wp.array(dtype=float),
    wi: wp.array(dtype=float),
    kap: float,
    dtarr: wp.array(dtype=float),
    sig: wp.array(dtype=wp.vec3),
    ep: wp.array(dtype=float),
    shear: wp.array(dtype=wp.vec2),
    axis: wp.array(dtype=wp.vec3),
    corner: wp.array2d(dtype=float),
):
    g = wp.tid()
    e = g // 4
    r = float(2 * (g % 2) - 1) * 0.57735026919
    s = float(2 * ((g // 2) % 2) - 1) * 0.57735026919
    X = mat43()
    for i in range(4):
        p = x[q[4 * e + i]]
        for j in range(3):
            X[i, j] = p[j]
    a, b, n = frame(X)
    base = x[q[4 * e]]
    xl = wp.mat44f()
    j00 = float(0.0)
    j01 = float(0.0)
    j10 = float(0.0)
    j11 = float(0.0)
    for i in range(4):
        sx = float(1 if i == 1 or i == 2 else -1)
        sy = float(1 if i >= 2 else -1)
        p = x[q[4 * e + i]] - base
        xx = wp.dot(p, a)
        yy = wp.dot(p, b)
        xl[i, 0] = xx
        xl[i, 1] = yy
        dr = 0.25 * sx * (1.0 + sy * s)
        ds = 0.25 * sy * (1.0 + sx * r)
        j00 += dr * xx
        j01 += dr * yy
        j10 += ds * xx
        j11 += ds * yy
    det = j00 * j11 - j01 * j10
    inv = wp.mat22(j11 / det, -j01 / det, -j10 / det, j00 / det)
    grad = wp.mat44f()
    byrot = wp.mat44f()
    bzrot = wp.mat44f()
    membrane = wp.vec3(0.0)
    bend = wp.vec3(0.0)
    dshear = wp.vec2(0.0)
    spin = float(0.0)
    for i in range(4):
        sx = float(1 if i == 1 or i == 2 else -1)
        sy = float(1 if i >= 2 else -1)
        wr = 0.5 * (1.0 + sy * s)
        ws = 0.5 * (1.0 + sx * r)
        d = inv * wp.vec2(0.5 * sx * wr, 0.5 * sy * ws)
        # In-plane tangents evaluated at the midpoint of each tying edge.
        l = 3 if i >= 2 else 0
        h = 2 if i >= 2 else 1
        bot = 1 if i == 1 or i == 2 else 0
        top = 2 if i == 1 or i == 2 else 3
        tang_r = 0.5 * wp.vec2(xl[h, 0] - xl[l, 0], xl[h, 1] - xl[l, 1])
        tang_s = 0.5 * wp.vec2(xl[top, 0] - xl[bot, 0], xl[top, 1] - xl[bot, 1])
        rx = inv * wp.vec2(-0.5 * wr * tang_r[1], -0.5 * ws * tang_s[1])
        ry = inv * wp.vec2(0.5 * wr * tang_r[0], 0.5 * ws * tang_s[0])
        u = v[q[4 * e + i]]
        rot = w[q[4 * e + i]]
        ux = wp.dot(a, u)
        uy = wp.dot(b, u)
        tx = wp.dot(a, rot)
        ty = wp.dot(b, rot)
        membrane += wp.vec3(d[0] * ux, d[1] * uy, d[1] * ux + d[0] * uy)
        bend += wp.vec3(d[0] * ty, -d[1] * tx, d[1] * ty - d[0] * tx)
        spin += 0.5 * (d[0] * uy - d[1] * ux)
        dshear += d * wp.dot(n, u) + rx * tx + ry * ty
        grad[i, 0] = d[0]
        grad[i, 1] = d[1]
        byrot[i, 0] = rx[0]
        byrot[i, 1] = rx[1]
        bzrot[i, 0] = ry[0]
        bzrot[i, 1] = ry[1]
    old = axis[g]
    c0 = wp.dot(old, a)
    s0 = wp.dot(old, b)
    h0 = wp.sqrt(c0 * c0 + s0 * s0)
    dt = dtarr[0]
    cs = wp.cos(dt * spin)
    ss = wp.sin(dt * spin)
    c = (cs * c0 - ss * s0) / h0
    sn = (cs * s0 + ss * c0) / h0
    axis[g] = a
    mi = mat[e]
    E = young[mi]
    nu = poisson[mi]
    G = E / (2.0 * (1.0 + nu))
    D = E / (1.0 - nu * nu)
    t = th[e]
    N = wp.vec3(0.0)
    M = wp.vec3(0.0)
    for k in range(5):
        z = 0.5 * t * xi[k]
        de = dt * (membrane + z * bend)
        idx = 5 * g + k
        trial = rotate_stress(sig[idx], c, sn) + wp.vec3(
            D * (de[0] + nu * de[1]), D * (de[1] + nu * de[0]), G * de[2]
        )
        f0, f1, f2, new_ep, unused = return_map(
            trial[0], trial[1], trial[2], ep[idx], tab, mi * ntab, ntab, dep[mi], E, nu
        )
        stress = wp.vec3(f0, f1, f2)
        sig[idx] = stress
        ep[idx] = new_ep
        N += t * wi[k] * stress
        M += t * wi[k] * z * stress
    prev = shear[g]
    Q = wp.vec2(c * prev[0] - sn * prev[1], sn * prev[0] + c * prev[1]) + dt * kap * G * t * dshear
    shear[g] = Q
    for i in range(4):
        dx = grad[i, 0]
        dy = grad[i, 1]
        F = det * ((dx * N[0] + dy * N[2]) * a + (dx * N[2] + dy * N[1]) * b + (dx * Q[0] + dy * Q[1]) * n)
        mx = -dy * M[1] - dx * M[2] + byrot[i, 0] * Q[0] + byrot[i, 1] * Q[1]
        my = dx * M[0] + dy * M[2] + bzrot[i, 0] * Q[0] + bzrot[i, 1] * Q[1]
        torque = det * (mx * a + my * b)
        for j in range(3):
            corner[6 * i + j, g] = F[j]
            corner[6 * i + 3 + j, g] = torque[j]


@wp.kernel(enable_backward=False)
def assemble(gp: wp.array2d(dtype=float), f: wp.array2d(dtype=float)):
    i, e = wp.tid()
    f[i, e] = gp[i, 4 * e] + gp[i, 4 * e + 1] + gp[i, 4 * e + 2] + gp[i, 4 * e + 3]


def install(e):
    assert e.nip == 5
    d = e.dev
    ng = e.E * 4
    stress = wp.zeros(5 * ng, wp.vec3, device=d)
    ep = wp.zeros(5 * ng, wp.float32, device=d)
    shear = wp.zeros(ng, wp.vec2, device=d)
    axis = wp.array(np.repeat(e.e1p.numpy(), 4, axis=0), wp.vec3, device=d)
    corner = wp.empty((24, ng), wp.float32, device=d)

    def element():
        wp.launch(pre_step, max(e.P, 1), [e.pp, e.pv, e.dt_arr, e.plast, e.pimp, e.dtl, e.P, e.cpot], device=d)
        wp.launch(
            pre_step_bodies,
            e.NB,
            [e.bp, e.bpd, e.bv, e.dt_arr, e.blf, e.blm, e.bimp, e.bimpm, e.bdtl],
            device=d,
        )
        wp.launch(
            evaluate,
            ng,
            [
                e.x,
                e.v,
                e.w,
                e.quads,
                e.thick,
                e.mat,
                e.matE,
                e.matNu,
                e.tab,
                e.dep,
                e.ntab,
                e.xi,
                e.wi,
                float(e.m.kappa_s),
                e.dt_arr,
                stress,
                ep,
                shear,
                axis,
                corner,
            ],
            device=d,
        )
        wp.launch(assemble, (24, e.E), [corner, e.fem], device=d)

    e.screen_plastic_state = ep
    e._element_step = element
