"""Warp kernels of :class:`src.lbm.scalar.WarpScalar` (module level: Warp kernels need their annotations at import, so this file has no
``from __future__ import annotations``)."""

import warp as wp


@wp.func
def live(flags: wp.array(dtype=wp.uint8), n: int):
    return (int(flags[n]) & 3) != 0


@wp.func
def minmod(x: float, y: float):
    if x * y > 0.0:
        if wp.abs(x) < wp.abs(y):
            return x
        return y
    return 0.0


@wp.func
def nb_index(n: int, k: int, NX: int, NY: int):
    # k = 0..5: -x, +x, -y, +y, -z, +z
    m = int(n)
    if k == 0:
        m = n - 1
    elif k == 1:
        m = n + 1
    elif k == 2:
        m = n - NX
    elif k == 3:
        m = n + NX
    elif k == 4:
        m = n - NX * NY
    else:
        m = n + NX * NY
    return m


@wp.kernel
def k_diffusivity(u: wp.array(dtype=float), flags: wp.array(dtype=wp.uint8), dD: wp.array(dtype=float), stat: wp.array(dtype=float),
                  NX: int, NY: int, N: int, coef: float):
    z0, y0, x0 = wp.tid()
    n = (x0 + 1) + NX * ((y0 + 1) + NY * (z0 + 1))
    if not live(flags, n):
        dD[n] = 0.0
        return
    g = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    um = float(0.0)
    for c in range(3):
        um = wp.max(um, wp.abs(u[c * N + n]))
        for ax in range(3):
            up = float(0.0)
            dn = float(0.0)
            if live(flags, nb_index(n, 2 * ax + 1, NX, NY)):
                up = u[c * N + nb_index(n, 2 * ax + 1, NX, NY)]
            if live(flags, nb_index(n, 2 * ax, NX, NY)):
                dn = u[c * N + nb_index(n, 2 * ax, NX, NY)]
            g[c, ax] = 0.5 * (up - dn)
    S2 = float(0.0)
    for c in range(3):
        S2 += 2.0 * g[c, c] * g[c, c]
        for ax in range(c + 1, 3):
            s = g[c, ax] + g[ax, c]
            S2 += s * s
    d = coef * wp.sqrt(S2)
    dD[n] = d
    wp.atomic_max(stat, 0, um)
    wp.atomic_max(stat, 1, d)


@wp.kernel
def k_fill(c_in: wp.array(dtype=float), c_out: wp.array(dtype=float), flags: wp.array(dtype=wp.uint8), kn_in: wp.array(dtype=wp.uint8),
           kn_out: wp.array(dtype=wp.uint8), NX: int, NY: int):
    # one pass of the fill rule: a liquid cell without a known concentration (it was not liquid at the last call) takes the mean of its liquid
    # face neighbours that have one; repeated, so that a film of new cells (spray, a splash sheet) gets the concentration of the liquid it came from
    z0, y0, x0 = wp.tid()
    n = (x0 + 1) + NX * ((y0 + 1) + NY * (z0 + 1))
    if not live(flags, n):
        c_out[n] = 0.0
        kn_out[n] = wp.uint8(0)
    elif kn_in[n] != wp.uint8(0):
        c_out[n] = c_in[n]
        kn_out[n] = wp.uint8(1)
    else:
        s = float(0.0)
        k = int(0)
        for q in range(6):
            m = nb_index(n, q, NX, NY)
            if live(flags, m) and kn_in[m] != wp.uint8(0):
                s += c_in[m]
                k += 1
        if k > 0:
            c_out[n] = s / float(k)
            kn_out[n] = wp.uint8(1)
        else:
            c_out[n] = 0.0
            kn_out[n] = wp.uint8(0)


@wp.func
def face_c(c: wp.array(dtype=float), flags: wp.array(dtype=wp.uint8), u: wp.array(dtype=float), N: int, p: int, q: int, step: int,
           comp: int, dtau: float):
    # advective increment of cell p through its face with q = p + step: - v_out (c_face - c_p); v_out > 0 leaves p
    v = 0.5 * (u[comp * N + p] + u[comp * N + q]) * dtau
    cp = c[p]
    cq = c[q]
    cf = float(cp)
    if v > 0.0:
        cf = cp
        if live(flags, p - step):
            sl = minmod(cp - c[p - step], cq - cp)
            cf = cp + 0.5 * (1.0 - wp.abs(v)) * sl
    else:
        cf = cq
        if live(flags, q + step):
            sl = minmod(cq - c[q + step], cp - cq)
            cf = cq + 0.5 * (1.0 - wp.abs(v)) * sl
    return -v * (cf - cp)


@wp.func
def face_c_minus(c: wp.array(dtype=float), flags: wp.array(dtype=wp.uint8), u: wp.array(dtype=float), N: int, p: int, q: int, step: int,
                 comp: int, dtau: float):
    # the same for cell q through its face with p = q - step: outward velocity is -v
    v = -0.5 * (u[comp * N + p] + u[comp * N + q]) * dtau
    cq = c[q]
    cp = c[p]
    cf = float(cq)
    if v > 0.0:
        cf = cq
        if live(flags, q + step):
            sl = minmod(cq - c[q + step], cp - cq)
            cf = cq + 0.5 * (1.0 - wp.abs(v)) * sl
    else:
        cf = cp
        if live(flags, p - step):
            sl = minmod(cp - c[p - step], cq - cp)
            cf = cp + 0.5 * (1.0 - wp.abs(v)) * sl
    return -v * (cf - cq)


@wp.kernel
def k_substep(c_in: wp.array(dtype=float), c_out: wp.array(dtype=float), flags: wp.array(dtype=wp.uint8), u: wp.array(dtype=float),
              dD: wp.array(dtype=float), NX: int, NY: int, N: int, dtau: float):
    z0, y0, x0 = wp.tid()
    n = (x0 + 1) + NX * ((y0 + 1) + NY * (z0 + 1))
    if not live(flags, n):
        c_out[n] = 0.0
        return
    d = float(0.0)
    cn = c_in[n]
    for ax in range(3):
        st = int(1)
        if ax == 1:
            st = NX
        elif ax == 2:
            st = NX * NY
        hi = n + st
        lo = n - st
        if live(flags, hi):
            d += face_c(c_in, flags, u, N, n, hi, st, ax, dtau)
            d += 0.5 * (dD[n] + dD[hi]) * (c_in[hi] - cn) * dtau
        if live(flags, lo):
            d += face_c_minus(c_in, flags, u, N, lo, n, st, ax, dtau)
            d += 0.5 * (dD[n] + dD[lo]) * (c_in[lo] - cn) * dtau
    c_out[n] = wp.min(wp.max(cn + d, 0.0), 1.0)


@wp.kernel
def k_zero_acc(acc: wp.array(dtype=wp.float64)):
    acc[0] = wp.float64(0.0)
    acc[1] = wp.float64(0.0)
    acc[2] = wp.float64(0.0)


@wp.func
def _q34(a: float) -> wp.float64:
    """Rounded to a multiple of 2^-34 (6e-11 of a cell volume): the atomic sums below (at most 4e5 cells, below 2^19) are then exact in float64 and do not depend on
    the order of the threads (bitwise reproducible runs, 2026-11-11b)."""
    return wp.floor(wp.float64(a) * wp.float64(17179869184.0) + wp.float64(0.5)) / wp.float64(17179869184.0)


@wp.kernel
def k_sums(c: wp.array(dtype=float), phi: wp.array(dtype=float), flags: wp.array(dtype=wp.uint8), NX: int, NY: int,
           out: wp.array(dtype=wp.float64)):
    # out[0] = sum over liquid cells of phi c (tracer volume), out[1] = same weights over interface cells for raising c (phi (1 - c)),
    # out[2] = phi c over interface cells (for lowering)
    z0, y0, x0 = wp.tid()
    n = (x0 + 1) + NX * ((y0 + 1) + NY * (z0 + 1))
    if live(flags, n):
        wp.atomic_add(out, 0, _q34(phi[n] * c[n]))
        if (int(flags[n]) & 2) != 0:
            wp.atomic_add(out, 1, _q34(phi[n] * (1.0 - c[n])))
            wp.atomic_add(out, 2, _q34(phi[n] * c[n]))


@wp.kernel
def k_delta(acc: wp.array(dtype=wp.float64), target: wp.array(dtype=wp.float64), out: wp.array(dtype=float), idx: int):
    # out[2 idx] = x, the fraction by which c is raised (x > 0) or lowered (x < 0) in the interface cells; out[2 idx + 1] = (target - S) / target
    D = target[0] - acc[0]
    x = float(0.0)
    if D > wp.float64(0.0):
        if acc[1] > wp.float64(1.0e-9):
            x = float(D / acc[1])
    else:
        if acc[2] > wp.float64(1.0e-9):
            x = float(D / acc[2])
    out[2 * idx] = x
    dr = float(0.0)
    if target[0] > wp.float64(0.0):
        dr = float(D / target[0])
    out[2 * idx + 1] = dr


@wp.kernel
def k_correct(c: wp.array(dtype=float), flags: wp.array(dtype=wp.uint8), NX: int, NY: int, dlog: wp.array(dtype=float), idx: int):
    z0, y0, x0 = wp.tid()
    n = (x0 + 1) + NX * ((y0 + 1) + NY * (z0 + 1))
    if live(flags, n) and (int(flags[n]) & 2) != 0:
        x = dlog[2 * idx]
        if x > 0.0:
            c[n] = wp.min(c[n] + x * (1.0 - c[n]), 1.0)
        else:
            c[n] = wp.max(c[n] + x * c[n], 0.0)


@wp.kernel
def k_store_live(flags: wp.array(dtype=wp.uint8), prev: wp.array(dtype=wp.uint8), N: int):
    n = wp.tid()
    if (int(flags[n]) & 3) != 0:
        prev[n] = wp.uint8(1)
    else:
        prev[n] = wp.uint8(0)
