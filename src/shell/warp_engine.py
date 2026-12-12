"""Warp (CUDA) engine of the shell solver, float32, same algorithm as :mod:`.reference`.

One thread per element for the stress update, one per node for the update and the plane contact, one per
node-triangle pair for self contact. The pair list is rebuilt every ``contact_rebuild`` steps with a uniform grid
(linked cell lists built with atomic exchange). A block of ``contact_rebuild`` steps (pair rebuild included) is
captured in a CUDA graph and replayed; the time step, the load factor and the plane velocities live in device
arrays so changing them does not need a new graph. The host only synchronises when a result is read.

Speed-up of 2026-11-15 (README of examples/can_crush, results bitwise equal to the earlier engine apart from the order of
the float atomics): the element kernel writes the corner forces component-major (``fem``, coalesced) and the Gauss point
state through shared-memory tiles, and starts the step (the former ``pre_step`` / ``pre_step_bodies`` launches); the node
kernel skips exactly-zero external load and damping terms; the pair kernel runs a fixed number of threads over the pairs
found; the pair search uses eight threads per triangle; one CUDA graph holds 100 steps. A step is 3 kernels.

2026-11-21 (README "step cost: occupancy and kernels"): the element kernel keeps the through-thickness loop rolled and is
limited to 128 registers per thread, 256 threads per block; it then fits the whole 1 x 1 mm can in one wave on the 70 SMs of
the RTX 5070 Ti (the 2026-11-15 kernel used 223 registers and needed 1.87 waves). Results bitwise equal.

Float32 means results agree with the double precision reference to about 1e-4 relative over short runs; the
float atomics of the scatter (self contact, plane forces) make runs reproducible only to round-off.
Energy accumulators are float64 (one slot per element / node, summed on request).

Optional float64 node positions (``model.position_f64 = True``, default off): the node kernel accumulates the positions
in float64 and takes the contact gaps from them; the element kernel keeps the float32 copy (its strain increments come from
the velocities, the positions only give the element frame). For slow loading, where a step moves a node by less than
the float32 spacing of its coordinate (README of examples/can_crush, 2026-11-12).
"""

from __future__ import annotations

import numpy as np

from ..native.warp_util import device_label, warp

wp = warp()

mat43 = wp.types.matrix(shape=(4, 3), dtype=wp.float32)
vec4f = wp.types.vector(length=4, dtype=wp.float32)

HGV0 = 1.0


@wp.func
def hmul(a: float, b: float):
    return a * b


@wp.func
def return_map(sxx: float, syy: float, sxy: float, ep: float, tab: wp.array(dtype=float), off: int, ntab: int, dep: float,
               E: float, nu: float):
    G = E / (2.0 * (1.0 + nu))
    a = E / (1.0 - nu)
    s6 = 6.0 * G
    p = 0.5 * (sxx + syy)
    q = 0.5 * (sxx - syy)
    r = sxy
    seq = wp.sqrt(p * p + 3.0 * (q * q + r * r))
    x = ep / dep
    i = int(wp.floor(x))
    i = wp.min(wp.max(i, 0), ntab - 2)
    sy0 = tab[off + i] + (x - float(i)) * (tab[off + i + 1] - tab[off + i])
    wpl = float(0.0)
    if seq > sy0 * (1.0 + 1.0e-6):
        g = float(0.0)
        for it in range(40):
            dp_ = 1.0 + a * g
            dq_ = 1.0 + s6 * g
            pp = p / dp_
            qq = q / dq_
            rr = r / dq_
            se = wp.sqrt(pp * pp + 3.0 * (qq * qq + rr * rr))
            epn = ep + 2.0 * g * se
            xx = epn / dep
            ii = int(wp.floor(xx))
            ii = wp.min(wp.max(ii, 0), ntab - 2)
            lo = tab[off + ii]
            hi = tab[off + ii + 1]
            sy = lo + (xx - float(ii)) * (hi - lo)
            H = (hi - lo) / dep
            F = se - sy
            if wp.abs(F) <= 1.0e-6 * wp.max(sy, 1.0):
                break
            dsq = -2.0 * pp * pp * a / dp_ - 6.0 * (qq * qq + rr * rr) * s6 / dq_
            dse = dsq / (2.0 * se)
            dF = dse * (1.0 - 2.0 * g * H) - 2.0 * H * se
            g = wp.max(g - F / dF, 0.0)
        dp_ = 1.0 + a * g
        dq_ = 1.0 + s6 * g
        pp = p / dp_
        qq = q / dq_
        rr = r / dq_
        se = wp.sqrt(pp * pp + 3.0 * (qq * qq + rr * rr))
        sxx = pp + qq
        syy = pp - qq
        sxy = rr
        de = 2.0 * g * se
        ep = ep + de
        wpl = de * se
    return sxx, syy, sxy, ep, wpl


@wp.func
def frame(xe: mat43):
    d1 = wp.vec3(xe[2, 0] - xe[0, 0], xe[2, 1] - xe[0, 1], xe[2, 2] - xe[0, 2])
    d2 = wp.vec3(xe[3, 0] - xe[1, 0], xe[3, 1] - xe[1, 1], xe[3, 2] - xe[1, 2])
    n = wp.normalize(wp.cross(d1, d2))
    s = wp.vec3(xe[1, 0] - xe[0, 0] + xe[2, 0] - xe[3, 0], xe[1, 1] - xe[0, 1] + xe[2, 1] - xe[3, 1],
                xe[1, 2] - xe[0, 2] + xe[2, 2] - xe[3, 2])
    e1 = wp.normalize(s - wp.dot(s, n) * n)
    e2 = wp.cross(n, e1)
    return e1, e2, n


@wp.kernel
def element_kernel(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), w: wp.array(dtype=wp.vec3),
                   quads: wp.array(dtype=wp.int32), thick: wp.array(dtype=float), mat: wp.array(dtype=wp.int32),
                   matE: wp.array(dtype=float), matNu: wp.array(dtype=float), tab: wp.array(dtype=float),
                   depm: wp.array(dtype=float), ntab: int, xi: wp.array(dtype=float), wi: wp.array(dtype=float), nip: int,
                   kappa_s: float, eps_t: float, eps_w: float, eps_r: float, dt_arr: wp.array(dtype=float),
                   sig: wp.array(dtype=wp.vec3), epa: wp.array(dtype=float), qs: wp.array(dtype=wp.vec2),
                   hgt: wp.array(dtype=wp.vec2), hgz: wp.array(dtype=float), hgr: wp.array(dtype=wp.vec2),
                   e1p: wp.array(dtype=wp.vec3), fe: wp.array(dtype=wp.vec3), me: wp.array(dtype=wp.vec3),
                   eel: wp.array2d(dtype=wp.float64)):
    e = wp.tid()
    dt = dt_arr[0]
    xe = mat43()
    ve = mat43()
    we = mat43()
    qn = wp.vec4i(0, 0, 0, 0)
    for I in range(4):
        n_ = quads[4 * e + I]
        qn[I] = n_
        xx = x[n_]
        vv = v[n_]
        ww = w[n_]
        for k in range(3):
            xe[I, k] = xx[k]
            ve[I, k] = vv[k]
            we[I, k] = ww[k]
    e1, e2, n = frame(xe)
    cen = wp.vec3(0.0, 0.0, 0.0)
    for I in range(4):
        cen = cen + 0.25 * wp.vec3(xe[I, 0], xe[I, 1], xe[I, 2])
    xl = wp.mat44f()  # columns: x, y
    vl = mat43()
    wl = mat43()
    for I in range(4):
        r = wp.vec3(xe[I, 0], xe[I, 1], xe[I, 2]) - cen
        vI = wp.vec3(ve[I, 0], ve[I, 1], ve[I, 2])
        wI = wp.vec3(we[I, 0], we[I, 1], we[I, 2])
        xl[I, 0] = wp.dot(r, e1)
        xl[I, 1] = wp.dot(r, e2)
        vl[I, 0] = wp.dot(vI, e1)
        vl[I, 1] = wp.dot(vI, e2)
        vl[I, 2] = wp.dot(vI, n)
        wl[I, 0] = wp.dot(wI, e1)
        wl[I, 1] = wp.dot(wI, e2)
        wl[I, 2] = wp.dot(wI, n)
    A = 0.5 * ((xl[2, 0] - xl[0, 0]) * (xl[3, 1] - xl[1, 1]) - (xl[3, 0] - xl[1, 0]) * (xl[2, 1] - xl[0, 1]))
    bx = vec4f((xl[1, 1] - xl[3, 1]) / (2.0 * A), (xl[2, 1] - xl[0, 1]) / (2.0 * A), (xl[3, 1] - xl[1, 1]) / (2.0 * A),
               (xl[0, 1] - xl[2, 1]) / (2.0 * A))
    by = vec4f((xl[3, 0] - xl[1, 0]) / (2.0 * A), (xl[0, 0] - xl[2, 0]) / (2.0 * A), (xl[1, 0] - xl[3, 0]) / (2.0 * A),
               (xl[2, 0] - xl[0, 0]) / (2.0 * A))
    ep_ = e1p[e]
    c0 = wp.dot(ep_, e1)
    s0 = wp.dot(ep_, e2)
    hh = wp.sqrt(c0 * c0 + s0 * s0)
    c0 = c0 / hh
    s0 = s0 / hh
    spin = 0.0
    for I in range(4):
        spin += bx[I] * vl[I, 1] - by[I] * vl[I, 0]
    spin = spin * 0.5 * dt
    cm = wp.cos(spin)
    sm = wp.sin(spin)
    c = c0 * cm - s0 * sm
    sn = s0 * cm + c0 * sm
    cc = c * c
    ss = sn * sn
    cs = c * sn
    dmx = float(0.0)
    dmy = float(0.0)
    dmxy = float(0.0)
    kx = float(0.0)
    ky = float(0.0)
    kxy = float(0.0)
    gx = float(0.0)
    gy = float(0.0)
    for I in range(4):
        dmx += bx[I] * vl[I, 0]
        dmy += by[I] * vl[I, 1]
        dmxy += by[I] * vl[I, 0] + bx[I] * vl[I, 1]
        kx += bx[I] * wl[I, 1]
        ky += -by[I] * wl[I, 0]
        kxy += by[I] * wl[I, 1] - bx[I] * wl[I, 0]
        gx += bx[I] * vl[I, 2] + 0.25 * wl[I, 1]
        gy += by[I] * vl[I, 2] - 0.25 * wl[I, 0]
    t = thick[e]
    mi = mat[e]
    Em = matE[mi]
    nu = matNu[mi]
    G = Em / (2.0 * (1.0 + nu))
    f = Em / (1.0 - nu * nu)
    N0 = float(0.0)
    N1 = float(0.0)
    N2 = float(0.0)
    M0 = float(0.0)
    M1 = float(0.0)
    M2 = float(0.0)
    wplast = float(0.0)
    pe_gp = float(0.0)
    for k in range(nip):
        sg = sig[e * nip + k]
        sxx = sg[0]
        syy = sg[1]
        sxy = sg[2]
        s0_ = cc * sxx - 2.0 * cs * sxy + ss * syy
        s1_ = ss * sxx + 2.0 * cs * sxy + cc * syy
        s2_ = cs * (sxx - syy) + (cc - ss) * sxy
        z = 0.5 * t * xi[k]
        de0 = (dmx + z * kx) * dt
        de1 = (dmy + z * ky) * dt
        de2 = (dmxy + z * kxy) * dt
        so0 = s0_
        so1 = s1_
        so2 = s2_
        s0_ += f * (de0 + nu * de1)
        s1_ += f * (de1 + nu * de0)
        s2_ += G * de2
        a0, a1, a2, epn, wpp = return_map(s0_, s1_, s2_, epa[e * nip + k], tab, mi * ntab, ntab, depm[mi], Em, nu)
        sig[e * nip + k] = wp.vec3(a0, a1, a2)
        epa[e * nip + k] = epn
        wt = t * wi[k]
        pe_gp += A * wt * (0.5 * (so0 + a0) * de0 + 0.5 * (so1 + a1) * de1 + 0.5 * (so2 + a2) * de2)
        N0 += wt * a0
        N1 += wt * a1
        N2 += wt * a2
        M0 += wt * z * a0
        M1 += wt * z * a1
        M2 += wt * z * a2
        wplast += A * wt * wpp
    qv = qs[e]
    q0 = c * qv[0] - sn * qv[1]
    q1 = sn * qv[0] + c * qv[1]
    ks = kappa_s * G * t
    q0 += dt * ks * gx
    q1 += dt * ks * gy
    qo0 = c * qv[0] - sn * qv[1]
    qo1 = sn * qv[0] + c * qv[1]
    qs[e] = wp.vec2(q0, q1)
    sx = float(0.0)
    sy_ = float(0.0)
    for I in range(4):
        hv = 1.0 - 2.0 * float(I % 2)
        sx += hv * xl[I, 0]
        sy_ += hv * xl[I, 1]
    gam = vec4f(0.0, 0.0, 0.0, 0.0)
    for I in range(4):
        hv = 1.0 - 2.0 * float(I % 2)
        gam[I] = hv - bx[I] * sx - by[I] * sy_
    Emb = Em / (1.0 - nu * nu)
    D = Emb * t * t * t / 12.0
    kt = eps_t * Emb * t
    kz = eps_w * D / A
    kr = eps_r * D
    qt0 = float(0.0)
    qt1 = float(0.0)
    qz = float(0.0)
    qr0 = float(0.0)
    qr1 = float(0.0)
    for I in range(4):
        qt0 += gam[I] * vl[I, 0]
        qt1 += gam[I] * vl[I, 1]
        qz += gam[I] * vl[I, 2]
        qr0 += gam[I] * wl[I, 0]
        qr1 += gam[I] * wl[I, 1]
    hv_ = hgt[e]
    to0 = c * hv_[0] - sn * hv_[1]
    to1 = sn * hv_[0] + c * hv_[1]
    t0 = to0 + dt * kt * qt0
    t1 = to1 + dt * kt * qt1
    hgt[e] = wp.vec2(t0, t1)
    hzo = hgz[e]
    hz = hzo + dt * kz * qz
    hgz[e] = hz
    hr_ = hgr[e]
    ro0 = c * hr_[0] - sn * hr_[1]
    ro1 = sn * hr_[0] + c * hr_[1]
    r0 = ro0 + dt * kr * qr0
    r1 = ro1 + dt * kr * qr1
    hgr[e] = wp.vec2(r0, r1)
    for I in range(4):
        fx = A * (bx[I] * N0 + by[I] * N2) + gam[I] * t0
        fy = A * (by[I] * N1 + bx[I] * N2) + gam[I] * t1
        fz = A * (bx[I] * q0 + by[I] * q1) + gam[I] * hz
        my = A * (bx[I] * M0 + by[I] * M2 + 0.25 * q0) + gam[I] * r1
        mx = -A * (by[I] * M1 + bx[I] * M2 + 0.25 * q1) + gam[I] * r0
        fe[4 * e + I] = fx * e1 + fy * e2 + fz * n
        me[4 * e + I] = mx * e1 + my * e2
    pe = pe_gp + dt * A * (0.5 * (qo0 + q0) * gx + 0.5 * (qo1 + q1) * gy)
    ph = 0.5 * (to0 + t0) * qt0 + 0.5 * (to1 + t1) * qt1 + 0.5 * (hzo + hz) * qz + 0.5 * (ro0 + r0) * qr0 + 0.5 * (ro1 + r1) * qr1
    eel[e, 0] += wp.float64(pe)
    eel[e, 1] += wp.float64(dt * ph)
    eel[e, 2] += wp.float64(wplast)
    e1p[e] = e1


_ELEMENT_TILED = {}


def element_tiled_kernel(nip: int, block: int, rolled: int = 0, maxreg: int = 0):
    """The element kernel of a step (2026-11-15): ``element_kernel``'s arithmetic line for line (results bitwise equal), with
    the memory traffic and launches changed:

    * corner forces and moments go to ``fem[6 I + c, e]`` (component c of corner I): consecutive elements write consecutive
      addresses; the vec3 stores ``fe[4 e + I]`` of ``element_kernel`` were partial writes 48 bytes apart across a warp and
      took a third of its time;
    * tiled launch of ``block`` threads (one element per thread): the Gauss point stresses and plastic strains of the block
      are stored through a shared-memory tile as contiguous rows of ``sig`` / ``ep`` (same arrays, same layout) instead of 20
      strided 4-byte stores per thread; the through-thickness loop is unrolled (``nip`` known at compile time);
    * threads i < npl and i < nb also start the step as ``pre_step`` and ``pre_step_bodies`` did (two launches less per step;
      the engine launches those kernels instead when there are more planes or bodies than elements).

    2026-11-21 (README "step cost: occupancy and kernels"): ``rolled = 1`` (the engine default) keeps the through-thickness
    loop rolled (runtime ``nip``, as ``element_kernel``) and each lane writes its Gauss point state into shared tiles
    (``sig`` through a (E, nip) vec3 view); ``maxreg`` caps the registers per thread (``cuda_max_registers``; 128 gives 2
    blocks of 256 threads per SM without spilling, one wave of the 33,488-element can on 70 SMs). ``rolled = 0`` is the
    unrolled kernel of 2026-11-15 (223 registers, 2 blocks of 128 per SM). Same arithmetic in both, results bitwise equal.
    """
    if int(rolled) not in (0, 1):
        raise ValueError("rolled must be 0 (unrolled, 2026-11-15) or 1 (rolled, 2026-11-21)")
    key = (int(nip), int(block), int(rolled), int(maxreg))
    kern = _ELEMENT_TILED.get(key)
    if kern is not None:
        return kern
    BLK = int(block)
    NIP = int(nip)
    ROLLED = int(rolled)          # 1: rolled through-thickness loop (default since 2026-11-21), 0: unrolled (2026-11-15)
    vecS = wp.types.vector(length=3 * int(nip), dtype=wp.float32)
    vecN = wp.types.vector(length=int(nip), dtype=wp.float32)
    SIGT = wp.vec3 if ROLLED > 0 else wp.float32

    def element_tiled(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), w: wp.array(dtype=wp.vec3),
                       quads: wp.array(dtype=wp.int32), thick: wp.array(dtype=float), mat: wp.array(dtype=wp.int32),
                       matE: wp.array(dtype=float), matNu: wp.array(dtype=float), tab: wp.array(dtype=float),
                       depm: wp.array(dtype=float), ntab: int, xi: wp.array(dtype=float), wi: wp.array(dtype=float), nip: int,
                       kappa_s: float, eps_t: float, eps_w: float, eps_r: float, dt_arr: wp.array(dtype=float),
                       sig: wp.array(dtype=wp.vec3), epa: wp.array(dtype=float), qs: wp.array(dtype=wp.vec2),
                       hgt: wp.array(dtype=wp.vec2), hgz: wp.array(dtype=float), hgr: wp.array(dtype=wp.vec2),
                       e1p: wp.array(dtype=wp.vec3), fem: wp.array2d(dtype=float), eel: wp.array2d(dtype=wp.float64),
                       npl: int, pp: wp.array(dtype=wp.vec3), pv: wp.array(dtype=wp.vec3), plast: wp.array(dtype=wp.vec3),
                       pimp: wp.array(dtype=wp.vec3d), dtl: wp.array(dtype=float), cpot: wp.array(dtype=wp.float64),
                       nb: int, bp: wp.array(dtype=wp.vec3), bpd: wp.array(dtype=wp.vec3d), bv: wp.array(dtype=wp.vec3),
                       blf: wp.array(dtype=wp.vec3), blm: wp.array(dtype=wp.vec3), bimp: wp.array(dtype=wp.vec3d),
                       bimpm: wp.array(dtype=wp.vec3d), bdtl: wp.array(dtype=float), nel: int,
                       sig2: wp.array2d(dtype=float), ep2: wp.array2d(dtype=float)):
        blk, lane = wp.tid()
        e = blk * BLK + lane
        ok = e < nel
        dt = dt_arr[0]
        if e < npl:
            fpl = plast[e]
            pimp[e] = pimp[e] + wp.vec3d(wp.float64(fpl[0]), wp.float64(fpl[1]), wp.float64(fpl[2])) * wp.float64(dtl[e])
            dtl[e] = dt_arr[0]
            pp[e] = pp[e] + dt_arr[0] * pv[e]
            plast[e] = wp.vec3(0.0, 0.0, 0.0)
        if e == 0:
            cpot[0] = wp.float64(0.0)
        if e < nb:
            fbd = blf[e]
            mbd = blm[e]
            dbd = wp.float64(bdtl[e])
            bimp[e] = bimp[e] + wp.vec3d(wp.float64(fbd[0]), wp.float64(fbd[1]), wp.float64(fbd[2])) * dbd
            bimpm[e] = bimpm[e] + wp.vec3d(wp.float64(mbd[0]), wp.float64(mbd[1]), wp.float64(mbd[2])) * dbd
            bdtl[e] = dt_arr[0]
            vb = bv[e]
            bpd[e] = bpd[e] + wp.vec3d(wp.float64(vb[0]), wp.float64(vb[1]), wp.float64(vb[2])) * wp.float64(dt_arr[0])
            qb = bpd[e]
            bp[e] = wp.vec3(wp.float32(qb[0]), wp.float32(qb[1]), wp.float32(qb[2]))
            blf[e] = wp.vec3(0.0, 0.0, 0.0)
            blm[e] = wp.vec3(0.0, 0.0, 0.0)
        if not ok:
            e = nel - 1  # the threads past the last element of the last block compute a copy of it and store nothing
        xe = mat43()
        ve = mat43()
        we = mat43()
        qn = wp.vec4i(0, 0, 0, 0)
        for I in range(4):
            n_ = quads[4 * e + I]
            qn[I] = n_
            xx = x[n_]
            vv = v[n_]
            ww = w[n_]
            for k in range(3):
                xe[I, k] = xx[k]
                ve[I, k] = vv[k]
                we[I, k] = ww[k]
        e1, e2, n = frame(xe)
        cen = wp.vec3(0.0, 0.0, 0.0)
        for I in range(4):
            cen = cen + 0.25 * wp.vec3(xe[I, 0], xe[I, 1], xe[I, 2])
        xl = wp.mat44f()  # columns: x, y
        vl = mat43()
        wl = mat43()
        for I in range(4):
            r = wp.vec3(xe[I, 0], xe[I, 1], xe[I, 2]) - cen
            vI = wp.vec3(ve[I, 0], ve[I, 1], ve[I, 2])
            wI = wp.vec3(we[I, 0], we[I, 1], we[I, 2])
            xl[I, 0] = wp.dot(r, e1)
            xl[I, 1] = wp.dot(r, e2)
            vl[I, 0] = wp.dot(vI, e1)
            vl[I, 1] = wp.dot(vI, e2)
            vl[I, 2] = wp.dot(vI, n)
            wl[I, 0] = wp.dot(wI, e1)
            wl[I, 1] = wp.dot(wI, e2)
            wl[I, 2] = wp.dot(wI, n)
        A = 0.5 * ((xl[2, 0] - xl[0, 0]) * (xl[3, 1] - xl[1, 1]) - (xl[3, 0] - xl[1, 0]) * (xl[2, 1] - xl[0, 1]))
        bx = vec4f((xl[1, 1] - xl[3, 1]) / (2.0 * A), (xl[2, 1] - xl[0, 1]) / (2.0 * A), (xl[3, 1] - xl[1, 1]) / (2.0 * A),
                   (xl[0, 1] - xl[2, 1]) / (2.0 * A))
        by = vec4f((xl[3, 0] - xl[1, 0]) / (2.0 * A), (xl[0, 0] - xl[2, 0]) / (2.0 * A), (xl[1, 0] - xl[3, 0]) / (2.0 * A),
                   (xl[2, 0] - xl[0, 0]) / (2.0 * A))
        ep_ = e1p[e]
        c0 = wp.dot(ep_, e1)
        s0 = wp.dot(ep_, e2)
        hh = wp.sqrt(c0 * c0 + s0 * s0)
        c0 = c0 / hh
        s0 = s0 / hh
        spin = 0.0
        for I in range(4):
            spin += bx[I] * vl[I, 1] - by[I] * vl[I, 0]
        spin = spin * 0.5 * dt
        cm = wp.cos(spin)
        sm = wp.sin(spin)
        c = c0 * cm - s0 * sm
        sn = s0 * cm + c0 * sm
        cc = c * c
        ss = sn * sn
        cs = c * sn
        dmx = float(0.0)
        dmy = float(0.0)
        dmxy = float(0.0)
        kx = float(0.0)
        ky = float(0.0)
        kxy = float(0.0)
        gx = float(0.0)
        gy = float(0.0)
        for I in range(4):
            dmx += bx[I] * vl[I, 0]
            dmy += by[I] * vl[I, 1]
            dmxy += by[I] * vl[I, 0] + bx[I] * vl[I, 1]
            kx += bx[I] * wl[I, 1]
            ky += -by[I] * wl[I, 0]
            kxy += by[I] * wl[I, 1] - bx[I] * wl[I, 0]
            gx += bx[I] * vl[I, 2] + 0.25 * wl[I, 1]
            gy += by[I] * vl[I, 2] - 0.25 * wl[I, 0]
        t = thick[e]
        mi = mat[e]
        Em = matE[mi]
        nu = matNu[mi]
        G = Em / (2.0 * (1.0 + nu))
        f = Em / (1.0 - nu * nu)
        N0 = float(0.0)
        N1 = float(0.0)
        N2 = float(0.0)
        M0 = float(0.0)
        M1 = float(0.0)
        M2 = float(0.0)
        wplast = float(0.0)
        pe_gp = float(0.0)
        if wp.static(ROLLED == 1):
            # (2026-11-21) the through-thickness loop not unrolled (runtime nip): fewer registers, one wave of the can on
            # 70 SMs; each lane writes its Gauss point state into shared tiles, stored as rows after the loop
            sgs = wp.tile_empty(shape=(BLK, NIP), dtype=wp.vec3, storage="shared")
            eps = wp.tile_empty(shape=(BLK, NIP), dtype=float, storage="shared")
            for k in range(nip):
                sg = sig[e * nip + k]
                sxx = sg[0]
                syy = sg[1]
                sxy = sg[2]
                s0_ = cc * sxx - 2.0 * cs * sxy + ss * syy
                s1_ = ss * sxx + 2.0 * cs * sxy + cc * syy
                s2_ = cs * (sxx - syy) + (cc - ss) * sxy
                z = 0.5 * t * xi[k]
                de0 = (dmx + z * kx) * dt
                de1 = (dmy + z * ky) * dt
                de2 = (dmxy + z * kxy) * dt
                so0 = s0_
                so1 = s1_
                so2 = s2_
                s0_ += f * (de0 + nu * de1)
                s1_ += f * (de1 + nu * de0)
                s2_ += G * de2
                a0, a1, a2, epn, wpp = return_map(s0_, s1_, s2_, epa[e * nip + k], tab, mi * ntab, ntab, depm[mi], Em, nu)
                sgs[lane, k] = wp.vec3(a0, a1, a2)
                eps[lane, k] = epn
                wt = t * wi[k]
                pe_gp += A * wt * (0.5 * (so0 + a0) * de0 + 0.5 * (so1 + a1) * de1 + 0.5 * (so2 + a2) * de2)
                N0 += wt * a0
                N1 += wt * a1
                N2 += wt * a2
                M0 += wt * z * a0
                M1 += wt * z * a1
                M2 += wt * z * a2
                wplast += A * wt * wpp
            # Gauss point state of the block stored row by row from the shared tiles
            wp.tile_store(sig2, sgs, offset=(blk * BLK, 0))
            wp.tile_store(ep2, eps, offset=(blk * BLK, 0))
        else:
            sgv = vecS()
            epv = vecN()
            for k in range(NIP):
                sg = sig[e * nip + k]
                sxx = sg[0]
                syy = sg[1]
                sxy = sg[2]
                s0_ = cc * sxx - 2.0 * cs * sxy + ss * syy
                s1_ = ss * sxx + 2.0 * cs * sxy + cc * syy
                s2_ = cs * (sxx - syy) + (cc - ss) * sxy
                z = 0.5 * t * xi[k]
                de0 = (dmx + z * kx) * dt
                de1 = (dmy + z * ky) * dt
                de2 = (dmxy + z * kxy) * dt
                so0 = s0_
                so1 = s1_
                so2 = s2_
                s0_ += f * (de0 + nu * de1)
                s1_ += f * (de1 + nu * de0)
                s2_ += G * de2
                a0, a1, a2, epn, wpp = return_map(s0_, s1_, s2_, epa[e * nip + k], tab, mi * ntab, ntab, depm[mi], Em, nu)
                sgv[3 * k] = a0
                sgv[3 * k + 1] = a1
                sgv[3 * k + 2] = a2
                epv[k] = epn
                wt = t * wi[k]
                pe_gp += A * wt * (0.5 * (so0 + a0) * de0 + 0.5 * (so1 + a1) * de1 + 0.5 * (so2 + a2) * de2)
                N0 += wt * a0
                N1 += wt * a1
                N2 += wt * a2
                M0 += wt * z * a0
                M1 += wt * z * a1
                M2 += wt * z * a2
                wplast += A * wt * wpp
            # Gauss point state of the block stored row by row (coalesced; per-thread stores of sig[e * nip + k] are strided)
            wp.tile_store(sig2, wp.tile_transpose(wp.tile(sgv)), offset=(blk * BLK, 0))
            wp.tile_store(ep2, wp.tile_transpose(wp.tile(epv)), offset=(blk * BLK, 0))
        qv = qs[e]
        q0 = c * qv[0] - sn * qv[1]
        q1 = sn * qv[0] + c * qv[1]
        ks = kappa_s * G * t
        q0 += dt * ks * gx
        q1 += dt * ks * gy
        qo0 = c * qv[0] - sn * qv[1]
        qo1 = sn * qv[0] + c * qv[1]
        if ok:
            qs[e] = wp.vec2(q0, q1)
        sx = float(0.0)
        sy_ = float(0.0)
        for I in range(4):
            hv = 1.0 - 2.0 * float(I % 2)
            sx += hv * xl[I, 0]
            sy_ += hv * xl[I, 1]
        gam = vec4f(0.0, 0.0, 0.0, 0.0)
        for I in range(4):
            hv = 1.0 - 2.0 * float(I % 2)
            gam[I] = hv - bx[I] * sx - by[I] * sy_
        Emb = Em / (1.0 - nu * nu)
        D = Emb * t * t * t / 12.0
        kt = eps_t * Emb * t
        kz = eps_w * D / A
        kr = eps_r * D
        qt0 = float(0.0)
        qt1 = float(0.0)
        qz = float(0.0)
        qr0 = float(0.0)
        qr1 = float(0.0)
        for I in range(4):
            qt0 += gam[I] * vl[I, 0]
            qt1 += gam[I] * vl[I, 1]
            qz += gam[I] * vl[I, 2]
            qr0 += gam[I] * wl[I, 0]
            qr1 += gam[I] * wl[I, 1]
        hv_ = hgt[e]
        to0 = c * hv_[0] - sn * hv_[1]
        to1 = sn * hv_[0] + c * hv_[1]
        t0 = to0 + dt * kt * qt0
        t1 = to1 + dt * kt * qt1
        if ok:
            hgt[e] = wp.vec2(t0, t1)
        hzo = hgz[e]
        hz = hzo + dt * kz * qz
        if ok:
            hgz[e] = hz
        hr_ = hgr[e]
        ro0 = c * hr_[0] - sn * hr_[1]
        ro1 = sn * hr_[0] + c * hr_[1]
        r0 = ro0 + dt * kr * qr0
        r1 = ro1 + dt * kr * qr1
        if ok:
            hgr[e] = wp.vec2(r0, r1)
        for I in range(4):
            fx = A * (bx[I] * N0 + by[I] * N2) + gam[I] * t0
            fy = A * (by[I] * N1 + bx[I] * N2) + gam[I] * t1
            fz = A * (bx[I] * q0 + by[I] * q1) + gam[I] * hz
            my = A * (bx[I] * M0 + by[I] * M2 + 0.25 * q0) + gam[I] * r1
            mx = -A * (by[I] * M1 + bx[I] * M2 + 0.25 * q1) + gam[I] * r0
            fv = fx * e1 + fy * e2 + fz * n
            mv = mx * e1 + my * e2
            if ok:
                fem[6 * I, e] = fv[0]
                fem[6 * I + 1, e] = fv[1]
                fem[6 * I + 2, e] = fv[2]
                fem[6 * I + 3, e] = mv[0]
                fem[6 * I + 4, e] = mv[1]
                fem[6 * I + 5, e] = mv[2]
        pe = pe_gp + dt * A * (0.5 * (qo0 + q0) * gx + 0.5 * (qo1 + q1) * gy)
        ph = 0.5 * (to0 + t0) * qt0 + 0.5 * (to1 + t1) * qt1 + 0.5 * (hzo + hz) * qz + 0.5 * (ro0 + r0) * qr0 + 0.5 * (ro1 + r1) * qr1
        if ok:
            eel[e, 0] += wp.float64(pe)
            eel[e, 1] += wp.float64(dt * ph)
            eel[e, 2] += wp.float64(wplast)
            e1p[e] = e1

    # the rolled variant stores vec3 rows: (E, nip) vec3 view of sig (annotation set here, the closure type is not visible
    # to the string annotations of this module)
    element_tiled.__annotations__["sig2"] = wp.array2d(dtype=SIGT)
    opt = dict(cuda_max_registers=int(maxreg)) if maxreg else {}
    kern = wp.kernel(element_tiled, module="unique", enable_backward=False, **opt)
    _ELEMENT_TILED[key] = kern
    return kern



@wp.func
def tri_weights(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3):
    ab = b - a
    ac = c - a
    ap = p - a
    bp = p - b
    cp = p - c
    d1 = wp.dot(ab, ap)
    d2 = wp.dot(ac, ap)
    d3 = wp.dot(ab, bp)
    d4 = wp.dot(ac, bp)
    d5 = wp.dot(ab, cp)
    d6 = wp.dot(ac, cp)
    if d1 <= 0.0 and d2 <= 0.0:
        return wp.vec3(1.0, 0.0, 0.0)
    if d3 >= 0.0 and d4 <= d3:
        return wp.vec3(0.0, 1.0, 0.0)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        t = d1 / (d1 - d3)
        return wp.vec3(1.0 - t, t, 0.0)
    if d6 >= 0.0 and d5 <= d6:
        return wp.vec3(0.0, 0.0, 1.0)
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        t = d2 / (d2 - d6)
        return wp.vec3(1.0 - t, 0.0, t)
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        t = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return wp.vec3(0.0, 1.0 - t, t)
    den = va + vb + vc
    if wp.abs(den) < 1.0e-30:
        den = 1.0e-30
    v_ = vb / den
    w_ = vc / den
    return wp.vec3(1.0 - v_ - w_, v_, w_)


@wp.kernel
def pre_step(pp: wp.array(dtype=wp.vec3), pv: wp.array(dtype=wp.vec3), dt_arr: wp.array(dtype=float), plast: wp.array(dtype=wp.vec3),
             pimp: wp.array(dtype=wp.vec3d), dtl: wp.array(dtype=float), npl: int, cpot: wp.array(dtype=wp.float64)):
    """Start of a step: book the plane force of the previous step into the impulse, advance the planes, clear the plane
    force and the contact potential (one kernel; the node kernel only adds the force with float32 atomics)."""
    i = wp.tid()
    if i < npl:
        f = plast[i]
        pimp[i] = pimp[i] + wp.vec3d(wp.float64(f[0]), wp.float64(f[1]), wp.float64(f[2])) * wp.float64(dtl[i])
        dtl[i] = dt_arr[0]
        pp[i] = pp[i] + dt_arr[0] * pv[i]
        plast[i] = wp.vec3(0.0, 0.0, 0.0)
    if i == 0:
        cpot[0] = wp.float64(0.0)


@wp.func
def body_sdf(x: wp.vec3, p: wp.vec3, R: wp.mat33, h: wp.vec3, r: float):
    """Signed distance of the rounded box (see reference.py body_sdf); returns (distance, outward unit normal)."""
    q = wp.transpose(R) * (x - p)
    a = wp.vec3(wp.abs(q[0]) - h[0], wp.abs(q[1]) - h[1], wp.abs(q[2]) - h[2])
    am = wp.vec3(wp.max(a[0], 0.0), wp.max(a[1], 0.0), wp.max(a[2], 0.0))
    out = wp.length(am)
    sg = wp.vec3(1.0, 1.0, 1.0)
    for k in range(3):
        if q[k] < 0.0:
            sg[k] = -1.0
    nl = wp.vec3(0.0, 0.0, 0.0)
    sd = float(0.0)
    if out <= 1.0e-30:
        # largest component (first one on ties), written with selects instead of a run-time vector index (which puts the
        # vectors in local memory); same values as nl[ax] = sg[ax], sd = a[ax] - r
        if a[1] > a[0]:
            if a[2] > a[1]:
                nl = wp.vec3(0.0, 0.0, sg[2])
                sd = a[2] - r
            else:
                nl = wp.vec3(0.0, sg[1], 0.0)
                sd = a[1] - r
        else:
            if a[2] > a[0]:
                nl = wp.vec3(0.0, 0.0, sg[2])
                sd = a[2] - r
            else:
                nl = wp.vec3(sg[0], 0.0, 0.0)
                sd = a[0] - r
    else:
        nl = wp.vec3(sg[0] * am[0] / out, sg[1] * am[1] / out, sg[2] * am[2] / out)
        sd = out - r
    return sd, R * nl


@wp.kernel
def pre_step_bodies(bp: wp.array(dtype=wp.vec3), bpd: wp.array(dtype=wp.vec3d), bv: wp.array(dtype=wp.vec3), dt_arr: wp.array(dtype=float),
                    blf: wp.array(dtype=wp.vec3), blm: wp.array(dtype=wp.vec3), bimp: wp.array(dtype=wp.vec3d),
                    bimpm: wp.array(dtype=wp.vec3d), bdtl: wp.array(dtype=float)):
    """Book the body force / moment of the previous step into the impulse, advance the bodies, clear the force."""
    i = wp.tid()
    f = blf[i]
    m = blm[i]
    d = wp.float64(bdtl[i])
    bimp[i] = bimp[i] + wp.vec3d(wp.float64(f[0]), wp.float64(f[1]), wp.float64(f[2])) * d
    bimpm[i] = bimpm[i] + wp.vec3d(wp.float64(m[0]), wp.float64(m[1]), wp.float64(m[2])) * d
    bdtl[i] = dt_arr[0]
    # the position is accumulated in float64 (a step of 1e-8 m is below the float32 resolution at 0.3 m)
    v = bv[i]
    bpd[i] = bpd[i] + wp.vec3d(wp.float64(v[0]), wp.float64(v[1]), wp.float64(v[2])) * wp.float64(dt_arr[0])
    q = bpd[i]
    bp[i] = wp.vec3(wp.float32(q[0]), wp.float32(q[1]), wp.float32(q[2]))
    blf[i] = wp.vec3(0.0, 0.0, 0.0)
    blm[i] = wp.vec3(0.0, 0.0, 0.0)


@wp.kernel
def node_kernel(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), w: wp.array(dtype=wp.vec3),
                fem: wp.array2d(dtype=float), node_ptr: wp.array(dtype=wp.int32),
                node_list: wp.array(dtype=wp.int32), has_ext: int, fc: wp.array(dtype=wp.vec3), mass: wp.array(dtype=float),
                inertia: wp.array(dtype=float), node_thick: wp.array(dtype=float), free_v: wp.array(dtype=wp.vec3),
                free_w: wp.array(dtype=wp.vec3), ext_f: wp.array(dtype=wp.vec3), ext_m: wp.array(dtype=wp.vec3),
                load: wp.array(dtype=float), damping: float, dt_arr: wp.array(dtype=float), npl: int,
                pp: wp.array(dtype=wp.vec3), pn: wp.array(dtype=wp.vec3), pv: wp.array(dtype=wp.vec3),
                pmu: wp.array(dtype=float), plast: wp.array(dtype=wp.vec3), nerg: wp.array2d(dtype=wp.float64), nb: int,
                bp: wp.array(dtype=wp.vec3), bR: wp.array(dtype=wp.mat33), bh: wp.array(dtype=wp.vec3), br: wp.array(dtype=float),
                bv: wp.array(dtype=wp.vec3), bmu: wp.array(dtype=float), blf: wp.array(dtype=wp.vec3), blm: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    dt = dt_arr[0]
    fi = wp.vec3(0.0, 0.0, 0.0)
    mi = wp.vec3(0.0, 0.0, 0.0)
    for jj in range(node_ptr[i], node_ptr[i + 1]):  # corners of the node in the order of node_list (as before)
        c = node_list[jj]
        ce = c // 4
        r6 = 6 * (c - 4 * ce)
        fi = fi + wp.vec3(fem[r6, ce], fem[r6 + 1, ce], fem[r6 + 2, ce])
        mi = mi + wp.vec3(fem[r6 + 3, ce], fem[r6 + 4, ce], fem[r6 + 5, ce])
    m = mass[i]
    J = inertia[i]
    vi = v[i]
    wi = w[i]
    # The external load and the damping terms are skipped when they are exactly zero (has_ext == 0: all ext_f, ext_m zero;
    # damping == 0): adding a zero force and a zero energy increment leaves every value unchanged.
    ft = -fi + fc[i]
    mt = -mi
    fx = wp.vec3(0.0, 0.0, 0.0)
    mx = wp.vec3(0.0, 0.0, 0.0)
    if has_ext != 0:
        fx = ext_f[i] * load[0]
        mx = ext_m[i] * load[0]
        ft = ft + fx
        mt = mt + mx
        nerg[i, 1] += wp.float64(dt * (wp.dot(fx, vi) + wp.dot(mx, wi)))
    if damping != 0.0:
        ft = ft - damping * m * vi
        mt = mt - damping * J * wi
        nerg[i, 0] += wp.float64(dt * damping * (m * wp.dot(vi, vi) + J * wp.dot(wi, wi)))
    fc[i] = wp.vec3(0.0, 0.0, 0.0)  # cleared for the next step (the contact kernel accumulates into it)
    fv = free_v[i]
    fw = free_w[i]
    vfree = vi + dt * wp.cw_mul(ft / m, fv)
    w[i] = wi + dt * wp.cw_mul(mt / J, fw)
    xi_ = x[i]
    for p in range(npl):
        nrm = pn[p]
        g = wp.dot(xi_ + dt * vfree - pp[p], nrm) - 0.5 * node_thick[i]
        if g < 0.0:
            dvn = -g / dt
            vc = vfree + dvn * nrm
            vrel = vc - pv[p]
            vt = vrel - wp.dot(vrel, nrm) * nrm
            vtn = wp.length(vt)
            dvt = wp.min(vtn, pmu[p] * dvn)
            sc = dvt / wp.max(vtn, 1.0e-30)
            vnew = vc - sc * vt
            dv = vnew - vfree
            wp.atomic_add(plast, p, -m * dv / dt)
            vmid = 0.5 * (vi + vnew)
            nerg[i, 2] += wp.float64(m * wp.dot(dv, pv[p]))
            nerg[i, 3] += wp.float64(m * wp.dot(dv, pv[p] - vmid))
            vfree = vnew
    for b in range(nb):
        sd, nrm = body_sdf(xi_ + dt * vfree, bp[b], bR[b], bh[b], br[b])
        g = sd - 0.5 * node_thick[i]
        if g < 0.0:
            dvn = -g / dt
            vc = vfree + dvn * nrm
            vrel = vc - bv[b]
            vt = vrel - wp.dot(vrel, nrm) * nrm
            vtn = wp.length(vt)
            dvt = wp.min(vtn, bmu[b] * dvn)
            sc = dvt / wp.max(vtn, 1.0e-30)
            vnew = vc - sc * vt
            dv = vnew - vfree
            fb = -m * dv / dt
            wp.atomic_add(blf, b, fb)
            wp.atomic_add(blm, b, wp.cross(xi_ - bp[b], fb))
            vmid = 0.5 * (vi + vnew)
            nerg[i, 2] += wp.float64(m * wp.dot(dv, bv[b]))
            nerg[i, 3] += wp.float64(m * wp.dot(dv, bv[b] - vmid))
            vfree = vnew
    v[i] = vfree
    x[i] = xi_ + dt * vfree


@wp.kernel
def node_kernel_x64(x: wp.array(dtype=wp.vec3), x64: wp.array(dtype=wp.vec3d), v: wp.array(dtype=wp.vec3), w: wp.array(dtype=wp.vec3),
                    fem: wp.array2d(dtype=float), node_ptr: wp.array(dtype=wp.int32),
                    node_list: wp.array(dtype=wp.int32), has_ext: int, fc: wp.array(dtype=wp.vec3), mass: wp.array(dtype=float),
                    inertia: wp.array(dtype=float), node_thick: wp.array(dtype=float), free_v: wp.array(dtype=wp.vec3),
                    free_w: wp.array(dtype=wp.vec3), ext_f: wp.array(dtype=wp.vec3), ext_m: wp.array(dtype=wp.vec3),
                    load: wp.array(dtype=float), damping: float, dt_arr: wp.array(dtype=float), npl: int,
                    pp: wp.array(dtype=wp.vec3), pn: wp.array(dtype=wp.vec3), pv: wp.array(dtype=wp.vec3),
                    pmu: wp.array(dtype=float), plast: wp.array(dtype=wp.vec3), nerg: wp.array2d(dtype=wp.float64), nb: int,
                    bpd: wp.array(dtype=wp.vec3d), bR: wp.array(dtype=wp.mat33), bh: wp.array(dtype=wp.vec3), br: wp.array(dtype=float),
                    bv: wp.array(dtype=wp.vec3), bmu: wp.array(dtype=float), blf: wp.array(dtype=wp.vec3), blm: wp.array(dtype=wp.vec3)):
    """``node_kernel`` with the node positions accumulated in float64 (``x64``; ``x`` is its float32 copy for the element
    kernel). Same algorithm; the contact gaps use the float64 position relative to the plane point / body centre. Needed when
    the displacement increment of a step is below the float32 resolution of the coordinate (slow loading: at 0.02 m/s and
    1.2e-7 s a step moves a node 2.4e-9 m, the float32 spacing is 3.7e-9 m at 0.04 m and 7.5e-9 m at 0.12 m)."""
    i = wp.tid()
    dt = dt_arr[0]
    fi = wp.vec3(0.0, 0.0, 0.0)
    mi = wp.vec3(0.0, 0.0, 0.0)
    for jj in range(node_ptr[i], node_ptr[i + 1]):  # corners of the node in the order of node_list (as before)
        c = node_list[jj]
        ce = c // 4
        r6 = 6 * (c - 4 * ce)
        fi = fi + wp.vec3(fem[r6, ce], fem[r6 + 1, ce], fem[r6 + 2, ce])
        mi = mi + wp.vec3(fem[r6 + 3, ce], fem[r6 + 4, ce], fem[r6 + 5, ce])
    m = mass[i]
    J = inertia[i]
    vi = v[i]
    wi = w[i]
    # The external load and the damping terms are skipped when they are exactly zero (has_ext == 0: all ext_f, ext_m zero;
    # damping == 0): adding a zero force and a zero energy increment leaves every value unchanged.
    ft = -fi + fc[i]
    mt = -mi
    fx = wp.vec3(0.0, 0.0, 0.0)
    mx = wp.vec3(0.0, 0.0, 0.0)
    if has_ext != 0:
        fx = ext_f[i] * load[0]
        mx = ext_m[i] * load[0]
        ft = ft + fx
        mt = mt + mx
        nerg[i, 1] += wp.float64(dt * (wp.dot(fx, vi) + wp.dot(mx, wi)))
    if damping != 0.0:
        ft = ft - damping * m * vi
        mt = mt - damping * J * wi
        nerg[i, 0] += wp.float64(dt * damping * (m * wp.dot(vi, vi) + J * wp.dot(wi, wi)))
    fc[i] = wp.vec3(0.0, 0.0, 0.0)
    fv = free_v[i]
    fw = free_w[i]
    vfree = vi + dt * wp.cw_mul(ft / m, fv)
    w[i] = wi + dt * wp.cw_mul(mt / J, fw)
    xd = x64[i]
    for p in range(npl):
        nrm = pn[p]
        ppd = pp[p]
        rel = wp.vec3(wp.float32(xd[0] - wp.float64(ppd[0])), wp.float32(xd[1] - wp.float64(ppd[1])), wp.float32(xd[2] - wp.float64(ppd[2])))
        g = wp.dot(rel + dt * vfree, nrm) - 0.5 * node_thick[i]
        if g < 0.0:
            dvn = -g / dt
            vc = vfree + dvn * nrm
            vrel = vc - pv[p]
            vt = vrel - wp.dot(vrel, nrm) * nrm
            vtn = wp.length(vt)
            dvt = wp.min(vtn, pmu[p] * dvn)
            sc = dvt / wp.max(vtn, 1.0e-30)
            vnew = vc - sc * vt
            dv = vnew - vfree
            wp.atomic_add(plast, p, -m * dv / dt)
            vmid = 0.5 * (vi + vnew)
            nerg[i, 2] += wp.float64(m * wp.dot(dv, pv[p]))
            nerg[i, 3] += wp.float64(m * wp.dot(dv, pv[p] - vmid))
            vfree = vnew
    for b in range(nb):
        bd = bpd[b]
        rel = wp.vec3(wp.float32(xd[0] - bd[0]), wp.float32(xd[1] - bd[1]), wp.float32(xd[2] - bd[2]))
        sd, nrm = body_sdf(rel + dt * vfree, wp.vec3(0.0, 0.0, 0.0), bR[b], bh[b], br[b])
        g = sd - 0.5 * node_thick[i]
        if g < 0.0:
            dvn = -g / dt
            vc = vfree + dvn * nrm
            vrel = vc - bv[b]
            vt = vrel - wp.dot(vrel, nrm) * nrm
            vtn = wp.length(vt)
            dvt = wp.min(vtn, bmu[b] * dvn)
            sc = dvt / wp.max(vtn, 1.0e-30)
            vnew = vc - sc * vt
            dv = vnew - vfree
            fb = -m * dv / dt
            wp.atomic_add(blf, b, fb)
            wp.atomic_add(blm, b, wp.cross(rel, fb))
            vmid = 0.5 * (vi + vnew)
            nerg[i, 2] += wp.float64(m * wp.dot(dv, bv[b]))
            nerg[i, 3] += wp.float64(m * wp.dot(dv, bv[b] - vmid))
            vfree = vnew
    v[i] = vfree
    xn = xd + wp.float64(dt) * wp.vec3d(wp.float64(vfree[0]), wp.float64(vfree[1]), wp.float64(vfree[2]))
    x64[i] = xn
    x[i] = wp.vec3(wp.float32(xn[0]), wp.float32(xn[1]), wp.float32(xn[2]))


@wp.func
def rel32(a: wp.vec3d, o: wp.vec3d):
    return wp.vec3(wp.float32(a[0] - o[0]), wp.float32(a[1] - o[1]), wp.float32(a[2] - o[2]))


@wp.kernel
def contact_pairs_x64(x64: wp.array(dtype=wp.vec3d), v: wp.array(dtype=wp.vec3), tri: wp.array(dtype=wp.int32), nelem: int,
                      thick: wp.array(dtype=float), node_thick: wp.array(dtype=float), mass: wp.array(dtype=float),
                      pnode: wp.array(dtype=wp.int32), ptri: wp.array(dtype=wp.int32), cnt: wp.array(dtype=wp.int32), cap: int, nthr: int,
                      alpha: float, mu: float, vreg: float, dt_arr: wp.array(dtype=float), fc: wp.array(dtype=wp.vec3),
                      pot: wp.array(dtype=wp.float64), sfric: wp.array(dtype=wp.float64)):
    """``contact_pairs`` with the node-triangle geometry taken from the float64 positions (relative to the node, then float32)."""
    # a fixed number of threads (nthr) loops over the pairs found at the last rebuild (instead of one thread per slot of
    # the whole capacity); every pair is computed as before
    k = wp.tid()
    n = wp.min(cnt[0], cap)
    dt = dt_arr[0]
    while k < n:
        ni = pnode[k]
        t = ptri[k]
        n0 = tri[3 * t]
        n1 = tri[3 * t + 1]
        n2 = tri[3 * t + 2]
        xo = x64[ni]
        a = rel32(x64[n0], xo)
        b = rel32(x64[n1], xo)
        c = rel32(x64[n2], xo)
        xi_ = wp.vec3(0.0, 0.0, 0.0)
        wgt = tri_weights(xi_, a, b, c)
        dv = xi_ - (wgt[0] * a + wgt[1] * b + wgt[2] * c)
        d = wp.length(dv)
        thr = 0.5 * (node_thick[ni] + thick[t % nelem])
        pen = thr - d
        if pen > 0.0 and d > 1.0e-14:
            nh = dv / d
            mi = mass[ni]
            ms = 1.0 / (wgt[0] * wgt[0] / mass[n0] + wgt[1] * wgt[1] / mass[n1] + wgt[2] * wgt[2] / mass[n2])
            mu_ = mi * ms / (mi + ms)
            kk = alpha * mu_ / (dt * dt)
            Fn = kk * pen
            F = Fn * nh
            if mu > 0.0:
                vs = wgt[0] * v[n0] + wgt[1] * v[n1] + wgt[2] * v[n2]
                vr = v[ni] - vs
                vt = vr - wp.dot(vr, nh) * nh
                vtn = wp.length(vt)
                sc = wp.tanh(vtn / vreg) / wp.max(vtn, 1.0e-30)
                Ft = -(mu * Fn * sc) * vt
                wp.atomic_add(sfric, 0, wp.float64(dt * wp.dot(-Ft, vt)))
                F = F + Ft
            wp.atomic_add(pot, 0, wp.float64(0.5 * kk * pen * pen))
            wp.atomic_add(fc, ni, F)
            wp.atomic_add(fc, n0, -wgt[0] * F)
            wp.atomic_add(fc, n1, -wgt[1] * F)
            wp.atomic_add(fc, n2, -wgt[2] * F)
        k += nthr


@wp.kernel
def zero_f64(a: wp.array(dtype=wp.float64)):
    a[0] = wp.float64(0.0)


@wp.kernel
def grid_reset(head: wp.array(dtype=wp.int32), cnt: wp.array(dtype=wp.int32)):
    head[wp.tid()] = -1
    if wp.tid() == 0:
        cnt[0] = 0


@wp.kernel
def grid_fill(x: wp.array(dtype=wp.vec3), head: wp.array(dtype=wp.int32), nxt: wp.array(dtype=wp.int32), lo: wp.vec3, cs: float,
              dim: wp.vec3i):
    i = wp.tid()
    p = x[i] - lo
    cx = wp.min(wp.max(int(wp.floor(p[0] / cs)), 0), dim[0] - 1)
    cy = wp.min(wp.max(int(wp.floor(p[1] / cs)), 0), dim[1] - 1)
    cz = wp.min(wp.max(int(wp.floor(p[2] / cs)), 0), dim[2] - 1)
    cell = (cx * dim[1] + cy) * dim[2] + cz
    nxt[i] = wp.atomic_exch(head, cell, i)


@wp.kernel
def pair_build(x: wp.array(dtype=wp.vec3), tri: wp.array(dtype=wp.int32), quads: wp.array(dtype=wp.int32), nelem: int,
               thick: wp.array(dtype=float), node_thick: wp.array(dtype=float), head: wp.array(dtype=wp.int32),
               nxt: wp.array(dtype=wp.int32), lo: wp.vec3, cs: float, dim: wp.vec3i, thr_max: float, skin: float,
               pnode: wp.array(dtype=wp.int32), ptri: wp.array(dtype=wp.int32), cnt: wp.array(dtype=wp.int32), cap: int):
    t = wp.tid()
    a = x[tri[3 * t]]
    b = x[tri[3 * t + 1]]
    c = x[tri[3 * t + 2]]
    cen = (a + b + c) / 3.0
    rad = wp.max(wp.length(a - cen), wp.max(wp.length(b - cen), wp.length(c - cen)))
    R = rad + thr_max
    el = t % nelem
    lo_c = cen - wp.vec3(R, R, R) - lo
    hi_c = cen + wp.vec3(R, R, R) - lo
    x0 = wp.max(int(wp.floor(lo_c[0] / cs)), 0)
    y0 = wp.max(int(wp.floor(lo_c[1] / cs)), 0)
    z0 = wp.max(int(wp.floor(lo_c[2] / cs)), 0)
    x1 = wp.min(int(wp.floor(hi_c[0] / cs)), dim[0] - 1)
    y1 = wp.min(int(wp.floor(hi_c[1] / cs)), dim[1] - 1)
    z1 = wp.min(int(wp.floor(hi_c[2] / cs)), dim[2] - 1)
    for ix in range(x0, x1 + 1):
        for iy in range(y0, y1 + 1):
            for iz in range(z0, z1 + 1):
                ni = head[(ix * dim[1] + iy) * dim[2] + iz]
                while ni >= 0:
                    if wp.length(x[ni] - cen) <= R:
                        own = (ni == quads[4 * el]) or (ni == quads[4 * el + 1]) or (ni == quads[4 * el + 2]) or (ni == quads[4 * el + 3])
                        if not own:
                            wgt = tri_weights(x[ni], a, b, c)
                            cp = wgt[0] * a + wgt[1] * b + wgt[2] * c
                            d = wp.length(x[ni] - cp)
                            thr = 0.5 * (node_thick[ni] + thick[el]) + skin
                            if d < thr:
                                k = wp.atomic_add(cnt, 0, 1)
                                if k < cap:
                                    pnode[k] = ni
                                    ptri[k] = t
                    ni = nxt[ni]


@wp.func
def scan_cell(ni: int, x: wp.array(dtype=wp.vec3), nxt: wp.array(dtype=wp.int32), a: wp.vec3, b: wp.vec3, c: wp.vec3, cen: wp.vec3,
              R: float, q: wp.vec4i, thk: float, node_thick: wp.array(dtype=float), skin: float, t: int,
              pnode: wp.array(dtype=wp.int32), ptri: wp.array(dtype=wp.int32), cnt: wp.array(dtype=wp.int32), cap: int):
    """The node list of one cell against one triangle (the test of ``pair_build``)."""
    while ni >= 0:
        if wp.length(x[ni] - cen) <= R:
            own = (ni == q[0]) or (ni == q[1]) or (ni == q[2]) or (ni == q[3])
            if not own:
                wgt = tri_weights(x[ni], a, b, c)
                cp = wgt[0] * a + wgt[1] * b + wgt[2] * c
                d = wp.length(x[ni] - cp)
                thr = 0.5 * (node_thick[ni] + thk) + skin
                if d < thr:
                    k = wp.atomic_add(cnt, 0, 1)
                    if k < cap:
                        pnode[k] = ni
                        ptri[k] = t
        ni = nxt[ni]
    return 0


@wp.kernel
def pair_build8(x: wp.array(dtype=wp.vec3), tri: wp.array(dtype=wp.int32), quads: wp.array(dtype=wp.int32), nelem: int,
                thick: wp.array(dtype=float), node_thick: wp.array(dtype=float), head: wp.array(dtype=wp.int32),
                nxt: wp.array(dtype=wp.int32), lo: wp.vec3, cs: float, dim: wp.vec3i, thr_max: float, skin: float,
                pnode: wp.array(dtype=wp.int32), ptri: wp.array(dtype=wp.int32), cnt: wp.array(dtype=wp.int32), cap: int):
    """``pair_build`` with eight threads per triangle: thread j of the triangle scans cell j of the 2 x 2 x 2 corner block
    of the triangle's cell range (thread 0 also any cell beyond it, when a stretched triangle spans more than two cells
    along an axis). Same cells, same test, same pair set (each node is in one cell); the order of the list differs, as it
    already does from run to run (atomic counter)."""
    tid = wp.tid()
    t = tid // 8
    j = tid - 8 * t
    a = x[tri[3 * t]]
    b = x[tri[3 * t + 1]]
    c = x[tri[3 * t + 2]]
    cen = (a + b + c) / 3.0
    rad = wp.max(wp.length(a - cen), wp.max(wp.length(b - cen), wp.length(c - cen)))
    R = rad + thr_max
    el = t % nelem
    lo_c = cen - wp.vec3(R, R, R) - lo
    hi_c = cen + wp.vec3(R, R, R) - lo
    x0 = wp.max(int(wp.floor(lo_c[0] / cs)), 0)
    y0 = wp.max(int(wp.floor(lo_c[1] / cs)), 0)
    z0 = wp.max(int(wp.floor(lo_c[2] / cs)), 0)
    x1 = wp.min(int(wp.floor(hi_c[0] / cs)), dim[0] - 1)
    y1 = wp.min(int(wp.floor(hi_c[1] / cs)), dim[1] - 1)
    z1 = wp.min(int(wp.floor(hi_c[2] / cs)), dim[2] - 1)
    q = wp.vec4i(quads[4 * el], quads[4 * el + 1], quads[4 * el + 2], quads[4 * el + 3])
    thk = thick[el]
    ix = x0 + j % 2
    iy = y0 + (j // 2) % 2
    iz = z0 + j // 4
    if ix <= x1 and iy <= y1 and iz <= z1:
        scan_cell(head[(ix * dim[1] + iy) * dim[2] + iz], x, nxt, a, b, c, cen, R, q, thk, node_thick, skin, t, pnode, ptri, cnt, cap)
    if j == 0 and (x1 - x0 > 1 or y1 - y0 > 1 or z1 - z0 > 1):
        for jx in range(x0, x1 + 1):
            for jy in range(y0, y1 + 1):
                for jz in range(z0, z1 + 1):
                    if jx - x0 > 1 or jy - y0 > 1 or jz - z0 > 1:
                        scan_cell(head[(jx * dim[1] + jy) * dim[2] + jz], x, nxt, a, b, c, cen, R, q, thk, node_thick, skin, t, pnode,
                                  ptri, cnt, cap)


@wp.kernel
def contact_pairs(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), tri: wp.array(dtype=wp.int32), nelem: int,
                  thick: wp.array(dtype=float), node_thick: wp.array(dtype=float), mass: wp.array(dtype=float),
                  pnode: wp.array(dtype=wp.int32), ptri: wp.array(dtype=wp.int32), cnt: wp.array(dtype=wp.int32), cap: int, nthr: int,
                  alpha: float, mu: float, vreg: float, dt_arr: wp.array(dtype=float), fc: wp.array(dtype=wp.vec3),
                  pot: wp.array(dtype=wp.float64), sfric: wp.array(dtype=wp.float64)):
    # a fixed number of threads (nthr) loops over the pairs found at the last rebuild (instead of one thread per slot of
    # the whole capacity); every pair is computed as before
    k = wp.tid()
    n = wp.min(cnt[0], cap)
    dt = dt_arr[0]
    while k < n:
        ni = pnode[k]
        t = ptri[k]
        n0 = tri[3 * t]
        n1 = tri[3 * t + 1]
        n2 = tri[3 * t + 2]
        a = x[n0]
        b = x[n1]
        c = x[n2]
        xi_ = x[ni]
        wgt = tri_weights(xi_, a, b, c)
        dv = xi_ - (wgt[0] * a + wgt[1] * b + wgt[2] * c)
        d = wp.length(dv)
        thr = 0.5 * (node_thick[ni] + thick[t % nelem])
        pen = thr - d
        if pen > 0.0 and d > 1.0e-14:
            nh = dv / d
            mi = mass[ni]
            ms = 1.0 / (wgt[0] * wgt[0] / mass[n0] + wgt[1] * wgt[1] / mass[n1] + wgt[2] * wgt[2] / mass[n2])
            mu_ = mi * ms / (mi + ms)
            kk = alpha * mu_ / (dt * dt)
            Fn = kk * pen
            F = Fn * nh
            if mu > 0.0:
                vs = wgt[0] * v[n0] + wgt[1] * v[n1] + wgt[2] * v[n2]
                vr = v[ni] - vs
                vt = vr - wp.dot(vr, nh) * nh
                vtn = wp.length(vt)
                sc = wp.tanh(vtn / vreg) / wp.max(vtn, 1.0e-30)
                Ft = -(mu * Fn * sc) * vt
                wp.atomic_add(sfric, 0, wp.float64(dt * wp.dot(-Ft, vt)))
                F = F + Ft
            wp.atomic_add(pot, 0, wp.float64(0.5 * kk * pen * pen))
            wp.atomic_add(fc, ni, F)
            wp.atomic_add(fc, n0, -wgt[0] * F)
            wp.atomic_add(fc, n1, -wgt[1] * F)
            wp.atomic_add(fc, n2, -wgt[2] * F)
        k += nthr


@wp.kernel
def stable_dt_kernel(x: wp.array(dtype=wp.vec3), quads: wp.array(dtype=wp.int32), wave: wp.array(dtype=float),
                     out: wp.array(dtype=float)):
    e = wp.tid()
    xe = mat43()
    for I in range(4):
        xx = x[quads[4 * e + I]]
        for k in range(3):
            xe[I, k] = xx[k]
    e1, e2, n = frame(xe)
    cen = wp.vec3(0.0, 0.0, 0.0)
    for I in range(4):
        cen = cen + 0.25 * wp.vec3(xe[I, 0], xe[I, 1], xe[I, 2])
    xl = wp.mat44f()
    for I in range(4):
        r = wp.vec3(xe[I, 0], xe[I, 1], xe[I, 2]) - cen
        xl[I, 0] = wp.dot(r, e1)
        xl[I, 1] = wp.dot(r, e2)
    A = 0.5 * ((xl[2, 0] - xl[0, 0]) * (xl[3, 1] - xl[1, 1]) - (xl[3, 0] - xl[1, 0]) * (xl[2, 1] - xl[0, 1]))
    L = float(0.0)
    for a in range(2):
        L = wp.max(L, wp.length(wp.vec3(xe[a + 2, 0] - xe[a, 0], xe[a + 2, 1] - xe[a, 1], xe[a + 2, 2] - xe[a, 2])))
    for a in range(4):
        b = (a + 1) % 4
        L = wp.max(L, wp.length(wp.vec3(xe[b, 0] - xe[a, 0], xe[b, 1] - xe[a, 1], xe[b, 2] - xe[a, 2])))
    wp.atomic_min(out, 0, A / L / wave[e])


class WarpEngine:
    name = "warp"

    def __init__(self, model, use_graph: bool = True, pair_capacity: int | None = None):
        if getattr(model, 'projection', False) or getattr(model, 'gas', None) is not None or getattr(model, 'prony_tau', None) is not None:
            raise NotImplementedError('the Warp shell engine has no rigid-body projection, enclosed gas or viscoelastic branches; use cpp or python')
        from ..native.warp_util import device

        self.m = m = model
        self.dev = device()
        self.device = device_label()
        d = self.dev
        N, E = m.n_nodes, m.n_elem
        self.N, self.E = N, E
        f32, i32 = np.float32, np.int32
        A = lambda a, dt=wp.float32: wp.array(np.ascontiguousarray(a), dtype=dt, device=d)
        V = lambda a: wp.array(np.ascontiguousarray(a, np.float32), dtype=wp.vec3, device=d)
        self.x = V(m.x0)
        # optional float64 node positions (model attribute ``position_f64``, default off: the float32 path is unchanged)
        self.x64_on = bool(getattr(m, "position_f64", False))
        self.x64 = wp.array(np.ascontiguousarray(m.x0, np.float64), dtype=wp.vec3d, device=d) if self.x64_on else None
        self.v = wp.zeros(N, dtype=wp.vec3, device=d)
        self.w = wp.zeros(N, dtype=wp.vec3, device=d)
        self.quads = wp.array(m.quads.ravel().astype(i32), dtype=wp.int32, device=d)
        self.thick = A(m.thick.astype(f32))
        self.mat = wp.array(m.mat.astype(i32), dtype=wp.int32, device=d)
        self.matE = A(m.matE.astype(f32))
        self.matNu = A(m.matNu.astype(f32))
        self.tab = A(m.tab.astype(f32).ravel())
        self.ntab = int(m.tab.shape[1])
        self.dep = A(m.dep.astype(f32))
        self.xi = A(m.xi.astype(f32))
        self.wi = A(m.wi.astype(f32))
        self.nip = m.nip
        self.mass = A(m.mass.astype(f32))
        self.inertia = A(m.inertia.astype(f32))
        self.node_thick = A(m.node_thick.astype(f32))
        self.free_v = V(m.free_v)
        self.free_w = V(m.free_w)
        self.ext_f = V(m.ext_f)
        self.ext_m = V(m.ext_m)
        self.wave = A(m.wave_eff().astype(f32))
        # element state
        self.sig = wp.zeros(E * m.nip, dtype=wp.vec3, device=d)
        self.ep = wp.zeros(E * m.nip, dtype=wp.float32, device=d)
        self.qs = wp.zeros(E, dtype=wp.vec2, device=d)
        self.hgt = wp.zeros(E, dtype=wp.vec2, device=d)
        self.hgz = wp.zeros(E, dtype=wp.float32, device=d)
        self.hgr = wp.zeros(E, dtype=wp.vec2, device=d)
        from .model import element_geometry

        e1, _, _, _, _, _, _ = element_geometry(m.x0, m.quads)
        self.e1p = V(e1)
        self.fe = wp.zeros(4 * E, dtype=wp.vec3, device=d)
        self.me = wp.zeros(4 * E, dtype=wp.vec3, device=d)
        self.fc = wp.zeros(N, dtype=wp.vec3, device=d)
        self.eel = wp.zeros((E, 3), dtype=wp.float64, device=d)
        self.nerg = wp.zeros((N, 4), dtype=wp.float64, device=d)
        # node -> element corners
        order = np.argsort(m.quads.ravel(), kind="stable")
        ptr = np.zeros(N + 1, np.int64)
        np.add.at(ptr, m.quads.ravel() + 1, 1)
        ptr = np.cumsum(ptr)
        self.node_ptr = wp.array(ptr.astype(i32), dtype=wp.int32, device=d)
        self.node_list = wp.array(order.astype(i32), dtype=wp.int32, device=d)
        # corner forces and moments of the element kernel, component-major (row 6 I + c, column e: coalesced stores);
        # fe / me above stay for the reduced engine (rom_engine.py), which uses element_kernel
        self.fem = wp.zeros((24, E), dtype=wp.float32, device=d)
        # 2D float views of sig and ep (same memory, nothing copied) for the row stores of the element kernel; sig and ep must
        # not be rebound to new arrays (copy into them, as can_dynamic.WarpSnapshot does)
        fview = lambda a, cols: wp.array(ptr=a.ptr, shape=(E, cols), dtype=wp.float32, device=d, copy=False)
        self._sig2, self._ep2 = fview(self.sig, 3 * m.nip), fview(self.ep, m.nip)
        self._sig3 = wp.array(ptr=self.sig.ptr, shape=(E, m.nip), dtype=wp.vec3, device=d, copy=False)
        # external nodal loads present (else the node kernel skips them: adding exact zeros changes nothing)
        self.has_ext = int(bool(np.any(np.asarray(m.ext_f) != 0.0) or np.any(np.asarray(m.ext_m) != 0.0)))
        # scalars on the device
        self.dt_arr = wp.array([m.dt], dtype=wp.float32, device=d)
        self.load_arr = wp.array([1.0], dtype=wp.float32, device=d)
        self.dtmin = wp.array([1e30], dtype=wp.float32, device=d)
        self.dt = float(np.float32(m.dt))
        self.load = 1.0
        self.time = 0.0
        self.steps = 0
        # planes
        P = len(m.planes)
        self.P = P
        self.pp = V(np.array([p.point for p in m.planes]).reshape(P, 3)) if P else wp.zeros(1, dtype=wp.vec3, device=d)
        self.pn = V(np.array([np.asarray(p.normal) / np.linalg.norm(p.normal) for p in m.planes]).reshape(P, 3)) if P else wp.zeros(1, dtype=wp.vec3, device=d)
        self.pv = V(np.array([p.velocity for p in m.planes]).reshape(P, 3)) if P else wp.zeros(1, dtype=wp.vec3, device=d)
        self.pmu = A(np.array([p.friction for p in m.planes], f32)) if P else wp.zeros(1, dtype=wp.float32, device=d)
        self.plast = wp.zeros(max(P, 1), dtype=wp.vec3, device=d)
        self.pimp = wp.zeros(max(P, 1), dtype=wp.vec3d, device=d)
        B = len(m.bodies)
        self.NB = B
        self.bp = V(np.array([b.center for b in m.bodies]).reshape(B, 3)) if B else wp.zeros(1, dtype=wp.vec3, device=d)
        self.bpd = wp.array(np.array([b.center for b in m.bodies], np.float64).reshape(B, 3), dtype=wp.vec3d, device=d) if B else wp.zeros(1, dtype=wp.vec3d, device=d)
        self.bR = wp.array(np.array([b.R for b in m.bodies], f32).reshape(B, 3, 3), dtype=wp.mat33, device=d) if B else wp.zeros(1, dtype=wp.mat33, device=d)
        self.bh = V(np.array([b.half for b in m.bodies]).reshape(B, 3)) if B else wp.zeros(1, dtype=wp.vec3, device=d)
        self.br = A(np.array([b.radius for b in m.bodies], f32)) if B else wp.zeros(1, dtype=wp.float32, device=d)
        self.bv = V(np.array([b.velocity for b in m.bodies]).reshape(B, 3)) if B else wp.zeros(1, dtype=wp.vec3, device=d)
        self.bmu = A(np.array([b.friction for b in m.bodies], f32)) if B else wp.zeros(1, dtype=wp.float32, device=d)
        self.blf = wp.zeros(max(B, 1), dtype=wp.vec3, device=d)
        self.blm = wp.zeros(max(B, 1), dtype=wp.vec3, device=d)
        self.bimp = wp.zeros(max(B, 1), dtype=wp.vec3d, device=d)
        self.bimpm = wp.zeros(max(B, 1), dtype=wp.vec3d, device=d)
        self.bdtl = wp.zeros(max(B, 1), dtype=wp.float32, device=d)
        self.cpot = wp.zeros(1, dtype=wp.float64, device=d)
        self.dtl = wp.zeros(max(P, 1), dtype=wp.float32, device=d)
        # self contact
        self.sc = bool(m.self_contact)
        if self.sc:
            q = m.quads
            tri = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]).astype(i32)
            self.tri = wp.array(tri.ravel(), dtype=wp.int32, device=d)
            self.cap = int(pair_capacity or max(1 << 16, 24 * E))
            self.pair_threads = int(min(self.cap, 1 << 16))   # threads of the pair force kernel (each loops over the pairs)
            self.pnode = wp.zeros(self.cap, dtype=wp.int32, device=d)
            self.ptri = wp.zeros(self.cap, dtype=wp.int32, device=d)
            self.pcnt = wp.zeros(1, dtype=wp.int32, device=d)
            self.nxt = wp.zeros(N, dtype=wp.int32, device=d)
            self.sfric = wp.zeros(1, dtype=wp.float64, device=d)
            thr_max = 0.5 * (m.node_thick.max() + m.thick.max()) + m.contact_skin
            # grid box: bounding box of the initial mesh enlarged by 60 % (nodes outside are clamped to the border cells)
            lo = m.x0.min(0)
            hi = m.x0.max(0)
            span = hi - lo
            lo = lo - 0.6 * span - 4 * thr_max
            hi = hi + 0.6 * span + 4 * thr_max
            # triangles are larger than the node spacing: cell size from the longest triangle radius at start
            tr = m.x0[tri]
            cen = tr.mean(1)
            rmax = float(np.max(np.linalg.norm(tr - cen[:, None], axis=2)))
            self.cs = float(max(2.0 * (rmax + thr_max), 1e-9))
            dim = np.maximum(1, np.floor((hi - lo) / self.cs).astype(int) + 1)
            while int(np.prod(dim)) > 40_000_000:
                self.cs *= 1.5
                dim = np.maximum(1, np.floor((hi - lo) / self.cs).astype(int) + 1)
            self.glo = wp.vec3(*[float(a) for a in lo])
            self.gdim = wp.vec3i(*[int(a) for a in dim])
            self.head = wp.zeros(int(np.prod(dim)), dtype=wp.int32, device=d)
            self.thr_max = float(thr_max)
        self.use_graph = use_graph
        self._graph = None
        self.block = m.contact_rebuild if self.sc else 20
        self._since_rebuild = 0
        # a second graph of ``graph_blocks`` blocks (one launch per 100 steps by default; same steps, fewer graph launches)
        self.graph_blocks = max(1, 100 // self.block)
        self._graph_big = None
        # element kernel (2026-11-21, README "step cost: occupancy and kernels"): rolled through-thickness loop, at most 128
        # registers per thread (no spill: local memory 32 bytes as before), 256 threads per block: 2 blocks per SM, so the
        # 33,488 elements of the can run in one wave on 70 SMs (the unrolled kernel of 2026-11-15 used 223 registers, 2 blocks of
        # 128 per SM, 1.87 waves). Same arithmetic, results bitwise equal; elem_rolled = 0, elem_maxreg = 0, elem_block = 128
        # gives the kernel of 2026-11-15.
        self.elem_block = 256
        self.elem_rolled = 1
        self.elem_maxreg = 128
        self.pair_kernel = pair_build8

    # ---------------------------------------------------------------- launches
    def _rebuild(self):
        m = self.m
        d = self.dev
        wp.launch(grid_reset, dim=self.head.shape[0], inputs=[self.head, self.pcnt], device=d)
        wp.launch(grid_fill, dim=self.N, inputs=[self.x, self.head, self.nxt, self.glo, self.cs, self.gdim], device=d)
        wp.launch(self.pair_kernel, dim=(16 if self.pair_kernel is pair_build8 else 2) * self.E, inputs=[self.x, self.tri, self.quads, self.E, self.thick, self.node_thick, self.head,
                                                    self.nxt, self.glo, self.cs, self.gdim, self.thr_max, float(m.contact_skin),
                                                    self.pnode, self.ptri, self.pcnt, self.cap], device=d)

    def _one_step(self):
        self._element_step()
        self._contact_node_step()

    def _element_step(self):
        m = self.m
        d = self.dev
        # element kernel; its first threads also start the step (plane and body impulses and positions, cleared forces and
        # contact potential), unless there are more planes or bodies than elements
        fused = self.E >= max(self.P, self.NB)
        if not fused:
            wp.launch(pre_step, dim=max(self.P, 1), inputs=[self.pp, self.pv, self.dt_arr, self.plast, self.pimp, self.dtl, self.P, self.cpot], device=d)
            if self.NB:
                wp.launch(pre_step_bodies, dim=self.NB, inputs=[self.bp, self.bpd, self.bv, self.dt_arr, self.blf, self.blm, self.bimp, self.bimpm, self.bdtl], device=d)
        B_ = self.elem_block
        rl = int(self.elem_rolled)
        wp.launch_tiled(element_tiled_kernel(self.nip, B_, rl, self.elem_maxreg), dim=[(self.E + B_ - 1) // B_], inputs=[
        self.x, self.v, self.w, self.quads, self.thick, self.mat, self.matE, self.matNu, self.tab, self.dep, self.ntab,
        self.xi, self.wi, self.nip, float(m.kappa_s), float(m.eps_t), float(m.eps_w), float(m.eps_r), self.dt_arr, self.sig,
        self.ep, self.qs, self.hgt, self.hgz, self.hgr, self.e1p, self.fem, self.eel,
        self.P if fused else 0, self.pp, self.pv, self.plast, self.pimp, self.dtl, self.cpot,
        self.NB if fused else 0, self.bp, self.bpd, self.bv, self.blf, self.blm, self.bimp, self.bimpm, self.bdtl,
            self.E, self._sig3 if rl > 0 else self._sig2, self._ep2], device=d, block_dim=B_)

    def _contact_node_step(self):
        m = self.m
        d = self.dev
        if self.sc:
            wp.launch(contact_pairs_x64 if self.x64_on else contact_pairs, dim=self.pair_threads, inputs=[
                self.x64 if self.x64_on else self.x, self.v, self.tri, self.E, self.thick, self.node_thick, self.mass, self.pnode, self.ptri, self.pcnt,
                self.cap, self.pair_threads, float(m.contact_alpha), float(m.contact_friction), float(m.contact_vreg), self.dt_arr, self.fc,
                self.cpot, self.sfric], device=d)
        if self.x64_on:
            wp.launch(node_kernel_x64, dim=self.N, inputs=[
                self.x, self.x64, self.v, self.w, self.fem, self.node_ptr, self.node_list, self.has_ext, self.fc, self.mass, self.inertia,
                self.node_thick, self.free_v, self.free_w, self.ext_f, self.ext_m, self.load_arr, float(m.damping), self.dt_arr, self.P,
                self.pp, self.pn, self.pv, self.pmu, self.plast, self.nerg, self.NB,
                self.bpd, self.bR, self.bh, self.br, self.bv, self.bmu, self.blf, self.blm], device=d)
            return
        wp.launch(node_kernel, dim=self.N, inputs=[
            self.x, self.v, self.w, self.fem, self.node_ptr, self.node_list, self.has_ext, self.fc, self.mass, self.inertia,
            self.node_thick, self.free_v, self.free_w, self.ext_f, self.ext_m, self.load_arr, float(m.damping), self.dt_arr, self.P,
            self.pp, self.pn, self.pv, self.pmu, self.plast, self.nerg, self.NB,
            self.bp, self.bR, self.bh, self.br, self.bv, self.bmu, self.blf, self.blm], device=d)

    def _block(self):
        if self.sc:
            self._rebuild()
        for _ in range(self.block):
            self._one_step()

    def step(self, n=1):
        n = int(n)
        done = 0
        while done < n:
            if self.sc and self._since_rebuild != 0:
                # finish the current rebuild interval eagerly so that blocks start at a rebuild
                k = min(n - done, self.block - self._since_rebuild)
                for _ in range(k):
                    self._one_step()
                self._since_rebuild = (self._since_rebuild + k) % self.block
                done += k
                continue
            nb_big = self.block * self.graph_blocks
            if self.use_graph and self.graph_blocks > 1 and n - done >= nb_big:
                if self._graph_big is None:
                    with wp.ScopedCapture(device=self.dev) as cap:
                        for _ in range(self.graph_blocks):
                            self._block()
                    self._graph_big = cap.graph
                wp.capture_launch(self._graph_big)
                done += nb_big
            elif n - done >= self.block:
                if self.use_graph:
                    if self._graph is None:
                        with wp.ScopedCapture(device=self.dev) as cap:
                            self._block()
                        self._graph = cap.graph
                    wp.capture_launch(self._graph)
                else:
                    self._block()
                done += self.block
            else:
                k = n - done
                if self.sc:
                    self._rebuild()
                for _ in range(k):
                    self._one_step()
                self._since_rebuild = k % self.block if self.sc else 0
                done += k
        self.steps += n
        self.time += n * self.dt

    # ---------------------------------------------------------------- state access
    def synchronize(self):
        wp.synchronize_device(self.dev)

    def _np(self, a):
        return a.numpy().astype(np.float64)

    def positions(self):
        return self.x64.numpy() if self.x64_on else self._np(self.x)

    def velocities(self):
        return self._np(self.v)

    @property
    def sig_np(self):
        return self._np(self.sig).reshape(self.E, self.nip, 3)

    @property
    def x_np(self):
        return self.positions()

    def set_dt(self, dt):
        self.dt = float(np.float32(dt))
        self.dt_arr.assign(np.array([dt], np.float32))

    def stable_dt(self, safety=0.8):
        self.dtmin.fill_(1e30)
        wp.launch(stable_dt_kernel, dim=self.E, inputs=[self.x, self.quads, self.wave, self.dtmin], device=self.dev)
        return float(safety * self.dtmin.numpy()[0])

    def set_load(self, s):
        self.load = float(s)
        self.load_arr.assign(np.array([s], np.float32))

    def set_plane_velocity(self, i, vel):
        a = self.pv.numpy()
        a[i] = np.asarray(vel, np.float32)
        self.pv.assign(a)

    def set_body_pose(self, i, p, R):
        a = self.bp.numpy()
        a[i] = np.asarray(p, np.float32)
        self.bp.assign(a)
        ad = self.bpd.numpy()
        ad[i] = np.asarray(p, np.float64)
        self.bpd.assign(ad)
        r = self.bR.numpy()
        r[i] = np.asarray(R, np.float32).reshape(3, 3)
        self.bR.assign(r)

    def set_body_velocity(self, i, vel):
        a = self.bv.numpy()
        a[i] = np.asarray(vel, np.float32)
        self.bv.assign(a)

    def set_body_velocities(self, velocities):
        values = np.ascontiguousarray(velocities, dtype=np.float32)
        if values.shape != (self.NB, 3):
            raise ValueError("expected one velocity per body")
        if self.NB:
            self.bv.assign(values)

    def body_linear_impulse(self):
        dl = self.bdtl.numpy().astype(np.float64)[:, None]
        return (self.bimp.numpy().astype(np.float64) + self.blf.numpy().astype(np.float64) * dl)[:self.NB]

    def body_positions(self):
        return self.bpd.numpy().astype(np.float64)[: self.NB]

    def body_impulse_total(self):
        """Force and moment impulse (about the body centre) since the last reset; the last step's force is booked at the
        start of the next step, so it is added here."""
        dl = self.bdtl.numpy().astype(np.float64)[:, None]
        f = self.bimp.numpy().astype(np.float64) + self.blf.numpy().astype(np.float64) * dl
        mo = self.bimpm.numpy().astype(np.float64) + self.blm.numpy().astype(np.float64) * dl
        return f[: self.NB], mo[: self.NB]

    def reset_body_impulse(self):
        self.bimp.zero_()
        self.bimpm.zero_()
        self.bdtl.zero_()

    def set_free(self, free_v, free_w):
        self.free_v.assign(np.asarray(free_v, np.float32))
        self.free_w.assign(np.asarray(free_w, np.float32))

    def plane_positions(self):
        return self._np(self.pp)[: self.P]

    def plane_force(self):
        return self._np(self.plast)[: self.P]

    def plane_impulse_total(self):
        # the force of the last step is booked into the impulse at the start of the next step: add it here
        return (self.pimp.numpy().astype(np.float64) + self.plast.numpy().astype(np.float64) * self.dtl.numpy().astype(np.float64)[:, None])[: self.P]

    def reset_plane_impulse(self):
        self.pimp.zero_()
        self.dtl.zero_()  # forget the pending force of the last step

    @property
    def n_pairs(self):
        return int(self.pcnt.numpy()[0]) if self.sc else 0

    def energies(self):
        mm = self.m
        e = self.eel.numpy().sum(0)
        nn = self.nerg.numpy().sum(0)
        v = self.velocities()
        w = self._np(self.w)
        ke_t = 0.5 * float(np.sum(mm.mass[:, None] * v**2))
        ke_r = 0.5 * float(np.sum(mm.inertia[:, None] * w**2))
        sf = float(self.sfric.numpy()[0]) if self.sc else 0.0
        pot = float(self.cpot.numpy()[0]) if self.sc else 0.0
        return dict(kinetic=ke_t + ke_r, kinetic_trans=ke_t, kinetic_rot=ke_r, internal=e[0], plastic=e[2], hourglass=e[1],
                    damping=nn[0], plate_work=nn[2], contact_dissipation=nn[3] + sf, plane_dissipation=nn[3], self_friction=sf,
                    contact_potential=pot, external=nn[1] + nn[2])
