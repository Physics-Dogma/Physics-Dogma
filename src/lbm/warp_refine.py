"""Two-level grid refinement of the Warp free-surface LBM engine (same scheme as ``cpp/src/lbm_refine.cpp``).

See that file and ``src/lbm/amr_research.md`` for the scheme (volumetric 2:1 transfer of Rohde et al. 2006 / Schornbaum
and Ruede 2016, region rule of Thuerey and Ruede 2009, relaxation time floor next to the transition) and for the
validation. Layout: the fine lattice of the engine covers the whole domain; a coarse cell is a block of 2 x 2 x 2 fine
cells whose populations live in the coarse arrays ``fc`` (padded coarse grid, ``NCX = nx / 2 + 2`` ...); the fine cells
it covers stay in the fine arrays with the coarse density, velocity and mass (output and mass accounting) and
``cmask`` = 1 (first coarse layer, streams only), 2 (covered), +4 (fine cell near the coarse region: relaxation time
floor). Every second step the coarse level advances (:func:`_k_rf_coarse`), the region is re-adapted (erosion of the blocks
of plain liquid, closure of the diagonal links, entering blocks averaged, leaving blocks exploded) and the transition layer
is exploded again.
"""

from __future__ import annotations

from ..native.warp_util import warp

wp = warp()

Q = 19
_CX = (0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0)
_CY = (0, 0, 0, 1, -1, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 1, -1)
_CZ = (0, 0, 0, 0, 0, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0, -1, 1, -1, 1)
_W = (1 / 3,) + (1 / 18,) * 6 + (1 / 36,) * 12

vec19 = wp.types.vector(length=Q, dtype=wp.float32)
ivec19 = wp.types.vector(length=Q, dtype=wp.int32)
RCX = wp.constant(ivec19(*_CX))
RCY = wp.constant(ivec19(*_CY))
RCZ = wp.constant(ivec19(*_CZ))
RWQ = wp.constant(vec19(*_W))
RW0 = wp.constant(1.0 / 3.0)
FLC = 1  # liquid cell flag
TX, TY, TZ = 8, 4, 4  # active tile size of warp_engine (checked there)
TXr = wp.constant(TX)
TYr = wp.constant(TY)
TZr = wp.constant(TZ)


@wp.func
def _rf_feq_d(drho: float, ux: float, uy: float, uz: float) -> vec19:
    rho = 1.0 + drho
    usq = 1.5 * (ux * ux + uy * uy + uz * uz)
    f = vec19()
    f[0] = RW0 * drho - RW0 * rho * usq
    for i in range(1, Q, 2):
        cu = float(RCX[i]) * ux + float(RCY[i]) * uy + float(RCZ[i]) * uz
        sym = RWQ[i] * drho + RWQ[i] * rho * (4.5 * cu * cu - usq)
        anti = RWQ[i] * rho * 3.0 * cu
        f[i] = sym + anti
        f[i + 1] = sym - anti
    return f


@wp.func
def _rf_child(b: int, k: int, NX: int, NY: int) -> int:
    return b + (k & 1) + NX * ((k >> 1) & 1) + NX * NY * ((k >> 2) & 1)


@wp.func
def _rf_base(cx: int, cy: int, cz: int, NX: int, NY: int) -> int:
    return (2 * (cx - 1) + 1) + NX * ((2 * (cy - 1) + 1) + NY * (2 * (cz - 1) + 1))


@wp.func
def _rf_explode(c: int, cx: int, cy: int, cz: int, fc: wp.array(dtype=float), mask: wp.array(dtype=int), f0: wp.array(dtype=float),
                f1: wp.array(dtype=float), NX: int, NY: int, N: int, NC: int, NCX: int, NCY: int, linear: int, both: int):
    # coarse populations into the 8 children with a linear profile (offsets +-1/4 coarse cell, zero mean: exact mass),
    # slopes from the coarse neighbours in mask (centred, one-sided, or zero)
    b = _rf_base(cx, cy, cz, NX, NY)
    for i in range(Q):
        v = fc[i * NC + c]
        sx = float(0.0)
        sy = float(0.0)
        sz = float(0.0)
        if linear != 0:
            for a in range(3):
                st = int(1)
                if a == 1:
                    st = NCX
                elif a == 2:
                    st = NCX * NCY
                hp = mask[c + st] != 0
                hm = mask[c - st] != 0
                fp = v
                fm = v
                if hp:
                    fp = fc[i * NC + c + st]
                if hm:
                    fm = fc[i * NC + c - st]
                s = float(0.0)
                if hp and hm:
                    s = 0.5 * (fp - fm)
                elif hp:
                    s = fp - v
                elif hm:
                    s = v - fm
                if a == 0:
                    sx = s
                elif a == 1:
                    sy = s
                else:
                    sz = s
        for k in range(8):
            ox = float(2 * (k & 1) - 1)
            oy = float(2 * ((k >> 1) & 1) - 1)
            oz = float(2 * ((k >> 2) & 1) - 1)
            p = _rf_child(b, k, NX, NY)
            val = v + 0.25 * (ox * sx + oy * sy + oz * sz)
            f0[i * N + p] = val
            if both != 0:  # the other population buffer too (cells that are not streamed keep their value there)
                f1[i * N + p] = val


@wp.kernel
def _k_rf_ok(flags: wp.array(dtype=wp.uint8), ok: wp.array(dtype=int), NX: int, NY: int, NCX: int, NCY: int, hx: int,
             hy: int, hz: int):
    cz, cy, cx = wp.tid()
    c = cx + NCX * (cy + NCY * cz)
    v = int(0)
    if cx >= 1 and cx <= hx and cy >= 1 and cy <= hy and cz >= 1 and cz <= hz:
        v = 1
        b = _rf_base(cx, cy, cz, NX, NY)
        for k in range(8):
            if int(flags[_rf_child(b, k, NX, NY)]) != FLC:
                v = 0
    ok[c] = v


@wp.kernel
def _k_rf_erode(src: wp.array(dtype=int), dst: wp.array(dtype=int), NCX: int, NCY: int, NCZ: int, axis: int, r: int):
    cz, cy, cx = wp.tid()
    c = cx + NCX * (cy + NCY * cz)
    v = src[c]
    if v != 0:
        pos = cx
        ln = NCX
        st = int(1)
        if axis == 1:
            pos = cy
            ln = NCY
            st = NCX
        elif axis == 2:
            pos = cz
            ln = NCZ
            st = NCX * NCY
        for d in range(-r, r + 1):
            q = pos + d
            if q < 0 or q >= ln:
                v = 0
            elif src[c + d * st] == 0:
                v = 0
    dst[c] = v


@wp.kernel
def _k_rf_cand(e_new: wp.array(dtype=int), e_keep: wp.array(dtype=int), rcm: wp.array(dtype=int), cand: wp.array(dtype=int)):
    c = wp.tid()
    v = e_new[c]
    if rcm[c] != 0 and e_keep[c] != 0:
        v = 1
    cand[c] = v


@wp.kernel
def _k_rf_bad(cand: wp.array(dtype=int), bad: wp.array(dtype=int), NCX: int, NCY: int, NCZ: int):
    # cell X is bad when it takes part in a face-diagonal link of two coarse cells whose 2 x 2 rectangle is not complete
    cz, cy, cx = wp.tid()
    c = cx + NCX * (cy + NCY * cz)
    b = int(0)
    if cx >= 1 and cx < NCX - 1 and cy >= 1 and cy < NCY - 1 and cz >= 1 and cz < NCZ - 1 and cand[c] != 0:
        for i in range(1, Q):
            ax = RCX[i]
            ay = RCY[i]
            az = RCZ[i]
            if wp.abs(ax) + wp.abs(ay) + wp.abs(az) == 2:
                # axes of the two non-zero components: partner offsets p1, p2 (as strides)
                p1 = int(0)
                p2 = int(0)
                if ax != 0:
                    p1 = ax
                    if ay != 0:
                        p2 = ay * NCX
                    else:
                        p2 = az * NCX * NCY
                else:
                    p1 = ay * NCX
                    p2 = az * NCX * NCY
                co = ax + NCX * (ay + NCY * az)
                # X as C: source C - c_i
                if cand[c - co] != 0:
                    if cand[c - p1] == 0 or cand[c - p2] == 0:
                        b = 1
                # X as S: C = X + c_i
                if cand[c + co] != 0:
                    if cand[c + co - p1] == 0 or cand[c + co - p2] == 0:
                        b = 1
    bad[c] = b


@wp.kernel
def _k_rf_apply_bad(cand: wp.array(dtype=int), bad: wp.array(dtype=int), cnt: wp.array(dtype=int)):
    c = wp.tid()
    if bad[c] != 0:
        cand[c] = 0
        wp.atomic_add(cnt, 0, 1)


@wp.kernel
def _k_rf_cond(cnt: wp.array(dtype=int), cond: wp.array(dtype=int)):
    # loop condition of the closure: another pass while the last one removed a cell
    if cnt[0] > 0:
        cond[0] = 1
    else:
        cond[0] = 0
    cnt[0] = 0


@wp.kernel
def _k_rf_set(a: wp.array(dtype=int), v: int):
    a[0] = v


@wp.kernel
def _k_rf_leave(rcm: wp.array(dtype=int), cand: wp.array(dtype=int), fc: wp.array(dtype=float), f0: wp.array(dtype=float),
                f1: wp.array(dtype=float), NX: int, NY: int, N: int, NC: int, NCX: int, NCY: int, hx: int, hy: int, hz: int,
                linear: int):
    cz, cy, cx = wp.tid()
    c = cx + NCX * (cy + NCY * cz)
    if cx >= 1 and cx <= hx and cy >= 1 and cy <= hy and cz >= 1 and cz <= hz:
        if rcm[c] != 0 and cand[c] == 0:
            _rf_explode(c, cx, cy, cz, fc, rcm, f0, f1, NX, NY, N, NC, NCX, NCY, linear, 0)


@wp.kernel
def _k_rf_enter(rcm: wp.array(dtype=int), cand: wp.array(dtype=int), fc0: wp.array(dtype=float), fc1: wp.array(dtype=float),
                f: wp.array(dtype=float), rho: wp.array(dtype=float), u: wp.array(dtype=float), mass: wp.array(dtype=float),
                prm: wp.array(dtype=float), NX: int, NY: int, N: int, NC: int, NCX: int, NCY: int, hx: int, hy: int, hz: int,
                gscale: float):
    # blocks that enter the coarse region: populations = mean of the 8 children (exact in mass); children carry the density and velocity
    cz, cy, cx = wp.tid()
    c = cx + NCX * (cy + NCY * cz)
    if cx >= 1 and cx <= hx and cy >= 1 and cy <= hy and cz >= 1 and cz <= hz:
        if rcm[c] == 0 and cand[c] != 0:
            b = _rf_base(cx, cy, cz, NX, NY)
            drh = float(0.0)
            jx = float(0.0)
            jy = float(0.0)
            jz = float(0.0)
            for i in range(Q):
                s = float(0.0)
                for k in range(8):
                    s += f[i * N + _rf_child(b, k, NX, NY)]
                v = 0.125 * s
                fc0[i * NC + c] = v
                fc1[i * NC + c] = v
                drh += v
                jx += float(RCX[i]) * v
                jy += float(RCY[i]) * v
                jz += float(RCZ[i]) * v
            rh = 1.0 + drh
            ux = (jx + 0.5 * rh * gscale * prm[4]) / rh
            uy = (jy + 0.5 * rh * gscale * prm[5]) / rh
            uz = (jz + 0.5 * rh * gscale * prm[6]) / rh
            for k in range(8):
                p = _rf_child(b, k, NX, NY)
                rho[p] = rh
                mass[p] = rh
                u[p] = ux
                u[N + p] = uy
                u[2 * N + p] = uz


@wp.kernel
def _k_rf_copy(src: wp.array(dtype=int), dst: wp.array(dtype=int)):
    c = wp.tid()
    dst[c] = src[c]


@wp.kernel
def _k_rf_layers(rcm: wp.array(dtype=int), rca: wp.array(dtype=int), rce: wp.array(dtype=int), rnear: wp.array(dtype=int),
                 NCX: int, NCY: int, NCZ: int, stage: int):
    # stage 0: A = coarse cells with a D3Q19 neighbour that is not coarse; stage 1: E = A and the coarse neighbours of A;
    # stage 2: near = blocks that are not coarse but have a coarse D3Q19 neighbour
    cz, cy, cx = wp.tid()
    c = cx + NCX * (cy + NCY * cz)
    v = int(0)
    if cx >= 1 and cx < NCX - 1 and cy >= 1 and cy < NCY - 1 and cz >= 1 and cz < NCZ - 1:
        if stage == 0:
            if rcm[c] != 0:
                for i in range(1, Q):
                    if rcm[c + RCX[i] + NCX * (RCY[i] + NCY * RCZ[i])] == 0:
                        v = 1
        elif stage == 1:
            if rcm[c] != 0:
                v = rca[c]
                for i in range(1, Q):
                    if rca[c + RCX[i] + NCX * (RCY[i] + NCY * RCZ[i])] != 0:
                        v = 1
        else:
            if rcm[c] == 0:
                for i in range(1, Q):
                    if rcm[c + RCX[i] + NCX * (RCY[i] + NCY * RCZ[i])] != 0:
                        v = 1
    if stage == 0:
        rca[c] = v
    elif stage == 1:
        rce[c] = v
    else:
        rnear[c] = v


@wp.kernel
def _k_rf_cmask(rcm: wp.array(dtype=int), rca: wp.array(dtype=int), rnear: wp.array(dtype=int), cm: wp.array(dtype=wp.uint8),
                flags: wp.array(dtype=wp.uint8), mA: wp.array(dtype=int), NX: int, NY: int, NCX: int, NCY: int, ntx: int,
                nty: int, floor_on: int):
    # cell masks: 1 first coarse layer, 2 covered, 4 fine cell in a block next to the coarse region; every liquid cell that is
    # not deep inside the coarse region marks its tile for the lists of the next step (cells that leave the region)
    z0, y0, x0 = wp.tid()
    x = x0 + 1
    y = y0 + 1
    z = z0 + 1
    n = x + NX * (y + NY * z)
    c = ((x - 1) / 2 + 1) + NCX * (((y - 1) / 2 + 1) + NCY * ((z - 1) / 2 + 1))
    v = int(0)
    if rcm[c] != 0:
        v = 2
        if rca[c] != 0:
            v = 1
    elif rnear[c] != 0 and floor_on != 0:
        v = 4
    cm[n] = wp.uint8(v)
    if v != 2 and (int(flags[n]) & (FLC | 2)) != 0:
        mA[x0 / TXr + ntx * (y0 / TYr + nty * (z0 / TZr))] = 1


@wp.kernel
def _k_rf_explode_e(rce: wp.array(dtype=int), rca: wp.array(dtype=int), rcm: wp.array(dtype=int), fc: wp.array(dtype=float), f0: wp.array(dtype=float),
                    f1: wp.array(dtype=float), NX: int, NY: int, N: int, NC: int, NCX: int, NCY: int, hx: int, hy: int,
                    hz: int, linear: int):
    cz, cy, cx = wp.tid()
    c = cx + NCX * (cy + NCY * cz)
    if cx >= 1 and cx <= hx and cy >= 1 and cy <= hy and cz >= 1 and cz <= hz:
        if rce[c] != 0:
            both = int(1)
            if rca[c] != 0:  # the children of the first layer are rewritten by the streaming of the first fine step
                both = 0
            _rf_explode(c, cx, cy, cz, fc, rcm, f0, f1, NX, NY, N, NC, NCX, NCY, linear, both)


@wp.kernel
def _k_rf_ghost(src: wp.array(dtype=float), dst: wp.array(dtype=float), cm: wp.array(dtype=wp.uint8), NX: int, NY: int, N: int,
                dims: wp.vec3i, tl: wp.array(dtype=int), tc: wp.array(dtype=int), ci: int, cap: int, ntx: int, nty: int):
    # children of the first coarse layer only stream (pull, no collision)
    tid = wp.tid()
    TSc = TXr * TYr * TZr
    lane = tid % TSc
    j = tid / TSc
    cnt = tc[ci]
    while j < cnt:
        t = tl[j]
        tx = t % ntx
        r = t / ntx
        ty = r % nty
        tz = r / nty
        x0 = tx * TXr + lane % TXr
        y0 = ty * TYr + (lane / TXr) % TYr
        z0 = tz * TZr + lane / (TXr * TYr)
        if x0 < dims[0] and y0 < dims[1] and z0 < dims[2]:
            n = (x0 + 1) + NX * ((y0 + 1) + NY * (z0 + 1))
            if int(cm[n]) == 1:
                dst[n] = src[n]
                for i in range(1, Q):
                    dst[i * N + n] = src[i * N + n - (RCX[i] + NX * (RCY[i] + NY * RCZ[i]))]
        j += cap


@wp.kernel
def _k_rf_coarse(rcm: wp.array(dtype=int), src: wp.array(dtype=float), dst: wp.array(dtype=float), fine: wp.array(dtype=float),
                 rho: wp.array(dtype=float), u: wp.array(dtype=float), mass: wp.array(dtype=float), prm: wp.array(dtype=float),
                 NX: int, NY: int, N: int, NC: int, NCX: int, NCY: int, hx: int, hy: int, hz: int, gscale: float):
    # one coarse step: stream (coalescence of the fine children for the populations whose source is not coarse), TRT +
    # Smagorinsky collision with the coarse relaxation rates and 2 g; children get the density and velocity
    cz, cy, cx = wp.tid()
    c = cx + NCX * (cy + NCY * cz)
    if cx < 1 or cx > hx or cy < 1 or cy > hy or cz < 1 or cz > hz:
        return
    if rcm[c] == 0:
        return
    b = _rf_base(cx, cy, cz, NX, NY)
    tau_f = prm[0]
    cs_term = prm[1]
    lam = prm[3]
    u_clamp = prm[7]
    uc2 = u_clamp * u_clamp
    tau_0 = 0.5 + 0.5 * (tau_f - 0.5)
    gx = gscale * prm[4]
    gy = gscale * prm[5]
    gz = gscale * prm[6]
    fi = vec19()
    fi[0] = src[c]
    for i in range(1, Q):
        s = c - (RCX[i] + NCX * (RCY[i] + NCY * RCZ[i]))
        if rcm[s] != 0:
            fi[i] = src[i * NC + s]
        else:
            a = float(0.0)
            for k in range(8):
                a += fine[i * N + _rf_child(b, k, NX, NY)]
            fi[i] = 0.125 * a
    drh = float(0.0)
    jx = float(0.0)
    jy = float(0.0)
    jz = float(0.0)
    for i in range(Q):
        drh += fi[i]
        jx += float(RCX[i]) * fi[i]
        jy += float(RCY[i]) * fi[i]
        jz += float(RCZ[i]) * fi[i]
    rh = 1.0 + drh
    if rh < 1.0e-3:
        rh = 1.0e-3
        drh = rh - 1.0
    Fx = rh * gx
    Fy = rh * gy
    Fz = rh * gz
    ux = (jx + 0.5 * Fx) / rh
    uy = (jy + 0.5 * Fy) / rh
    uz = (jz + 0.5 * Fz) / rh
    usq = ux * ux + uy * uy + uz * uz
    if usq > uc2:
        scl = u_clamp / wp.sqrt(usq)
        ux *= scl
        uy *= scl
        uz *= scl
    feq = _rf_feq_d(drh, ux, uy, uz)
    seq = wp.float64(0.0)
    for i in range(1, Q):
        seq += wp.float64(feq[i])
    feq[0] = float(wp.float64(drh) - seq)
    tau = tau_0
    if cs_term > 0.0:
        pxx = float(0.0)
        pyy = float(0.0)
        pzz = float(0.0)
        pxy = float(0.0)
        pxz = float(0.0)
        pyz = float(0.0)
        for i in range(1, Q):
            d = fi[i] - feq[i]
            cxf = float(RCX[i])
            cyf = float(RCY[i])
            czf = float(RCZ[i])
            pxx += cxf * cxf * d
            pyy += cyf * cyf * d
            pzz += czf * czf * d
            pxy += cxf * cyf * d
            pxz += cxf * czf * d
            pyz += cyf * czf * d
        Qn = wp.sqrt(pxx * pxx + pyy * pyy + pzz * pzz + 2.0 * (pxy * pxy + pxz * pxz + pyz * pyz))
        tau = 0.5 * (tau_0 + wp.sqrt(tau_0 * tau_0 + cs_term * Qn / rh))
    wpl = 1.0 / tau
    wmi = wpl
    if prm[2] != 0.0:
        wmi = 1.0 / (0.5 + lam / (tau - 0.5))
    uF = ux * Fx + uy * Fy + uz * Fz
    for i in range(1, Q, 2):
        o = i + 1
        cxf = float(RCX[i])
        cyf = float(RCY[i])
        czf = float(RCZ[i])
        cu = cxf * ux + cyf * uy + czf * uz
        cF = cxf * Fx + cyf * Fy + czf * Fz
        fp = 0.5 * (fi[i] + fi[o])
        fm = 0.5 * (fi[i] - fi[o])
        ep = 0.5 * (feq[i] + feq[o])
        em = 0.5 * (feq[i] - feq[o])
        Sp = (1.0 - 0.5 * wpl) * RWQ[i] * (-3.0 * uF + 9.0 * cu * cF)
        Sm = (1.0 - 0.5 * wmi) * RWQ[i] * 3.0 * cF
        cp = -wpl * (fp - ep) + Sp
        cm = -wmi * (fm - em) + Sm
        dst[i * NC + c] = fi[i] + (cp + cm)
        dst[o * NC + c] = fi[o] + (cp - cm)
    dst[c] = fi[0] + (-wpl * (fi[0] - feq[0]) + (1.0 - 0.5 * wpl) * RW0 * (-3.0 * uF))
    for k in range(8):
        p = _rf_child(b, k, NX, NY)
        rho[p] = rh
        mass[p] = rh
        u[p] = ux
        u[N + p] = uy
        u[2 * N + p] = uz
