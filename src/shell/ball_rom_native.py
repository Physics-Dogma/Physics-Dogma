"""Compiled (numba) reduced bounce of the shell ball: the same algorithm as :meth:`src.shell.ball_rom.BallROM.bounce_reference` (numpy reference).

One call of :func:`run` integrates the whole bounce in compiled code (single thread, no OpenMP), so the Python overhead is paid once per
bounce. The element kernel is a port of :meth:`src.shell.rom.ElementBlock.step` (which equals the full model's element step,
``tests/test_shell_rom.py``) with the plastic work of the radial return added; the frictional kinematic contact is the projected
Gauss-Seidel of :meth:`BallROM._contact_reference`.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

HGV = np.array([1.0, -1.0, 1.0, -1.0])


@njit(cache=True, inline="always")
def _yield(tab, e, dep, ep):
    n = tab.shape[1]
    x = ep / dep
    i = int(math.floor(x))
    if i < 0:
        i = 0
    if i > n - 2:
        i = n - 2
    lo = tab[e, i]
    hi = tab[e, i + 1]
    return lo + (x - i) * (hi - lo), (hi - lo) / dep


@njit(cache=True, inline="always")
def _radial_return(s, ep, tab, e, dep, E, nu):
    """Plane-stress J2 radial return of one point (port of :func:`src.shell.reference.plane_stress_return`). ``s`` (3,) trial stress,
    changed in place. Returns (new ep, plastic work density increment)."""
    G = E / (2 * (1 + nu))
    a = E / (1 - nu)
    s6 = 6 * G
    p = 0.5 * (s[0] + s[1])
    q = 0.5 * (s[0] - s[1])
    r = s[2]
    seq = math.sqrt(p * p + 3 * (q * q + r * r))
    sy0, _ = _yield(tab, e, dep, ep)
    if not (seq > sy0 * (1 + 1e-12)):
        return ep, 0.0
    g = 0.0
    for _ in range(40):
        dp_ = 1 + a * g
        dq_ = 1 + s6 * g
        pp = p / dp_
        qq = q / dq_
        rr = r / dq_
        sq = pp * pp + 3 * (qq * qq + rr * rr)
        se = math.sqrt(sq)
        epn = ep + 2 * g * se
        sy, H = _yield(tab, e, dep, epn)
        F = se - sy
        if abs(F) <= 1e-13 * max(sy, 1.0):
            break
        dsq = -2 * pp * pp * a / dp_ - 6 * (qq * qq + rr * rr) * s6 / dq_
        dse = dsq / (2 * se)
        dF = dse * (1 - 2 * g * H) - 2 * H * se
        g = max(g - F / dF, 0.0)
    dp_ = 1 + a * g
    dq_ = 1 + s6 * g
    pp = p / dp_
    qq = q / dq_
    rr = r / dq_
    se = math.sqrt(pp * pp + 3 * (qq * qq + rr * rr))
    s[0] = pp + qq
    s[1] = pp - qq
    s[2] = rr
    d = 2 * g * se
    return ep + d, d * se


@njit(cache=True)
def element_forces(x, v, w, quads, thick, Em, num, tab, dep, xi, wi, kappa_s, eps_t, eps_w, eps_r, dt,
                   sig, ep, qs, hgt, hgz, hgr, e1p, fe, me):
    """Belytschko-Lin-Tsay element step of the elements ``quads`` (local node indices into ``x, v, w``) with their stress state (updated in
    place); nodal forces ``fe`` and moments ``me`` (M, 4, 3). Returns the plastic work of the step per element (M,)."""
    M = quads.shape[0]
    nip = xi.shape[0]
    wpl = np.zeros(M)
    xe = np.empty((4, 3))
    vl = np.empty((4, 3))
    wl = np.empty((4, 3))
    xl = np.empty((4, 2))
    bx = np.empty(4)
    by = np.empty(4)
    gam = np.empty(4)
    st = np.empty(3)
    n = np.empty(3)
    e1 = np.empty(3)
    e2 = np.empty(3)
    s3 = np.empty(3)
    for e in range(M):
        for k in range(4):
            for a in range(3):
                xe[k, a] = x[quads[e, k], a]
        d10 = xe[2, 0] - xe[0, 0]
        d11 = xe[2, 1] - xe[0, 1]
        d12 = xe[2, 2] - xe[0, 2]
        d20 = xe[3, 0] - xe[1, 0]
        d21 = xe[3, 1] - xe[1, 1]
        d22 = xe[3, 2] - xe[1, 2]
        n0 = d11 * d22 - d12 * d21
        n1 = d12 * d20 - d10 * d22
        n2 = d10 * d21 - d11 * d20
        nn = math.sqrt(n0 * n0 + n1 * n1 + n2 * n2)
        n[0] = n0 / nn
        n[1] = n1 / nn
        n[2] = n2 / nn
        for a in range(3):
            s3[a] = xe[1, a] - xe[0, a] + xe[2, a] - xe[3, a]
        sn = s3[0] * n[0] + s3[1] * n[1] + s3[2] * n[2]
        for a in range(3):
            e1[a] = s3[a] - sn * n[a]
        ne = math.sqrt(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2])
        for a in range(3):
            e1[a] = e1[a] / ne
        e2[0] = n[1] * e1[2] - n[2] * e1[1]
        e2[1] = n[2] * e1[0] - n[0] * e1[2]
        e2[2] = n[0] * e1[1] - n[1] * e1[0]
        cx = (xe[0, 0] + xe[1, 0] + xe[2, 0] + xe[3, 0]) / 4.0
        cy = (xe[0, 1] + xe[1, 1] + xe[2, 1] + xe[3, 1]) / 4.0
        cz = (xe[0, 2] + xe[1, 2] + xe[2, 2] + xe[3, 2]) / 4.0
        for k in range(4):
            rx = xe[k, 0] - cx
            ry = xe[k, 1] - cy
            rz = xe[k, 2] - cz
            xl[k, 0] = rx * e1[0] + ry * e1[1] + rz * e1[2]
            xl[k, 1] = rx * e2[0] + ry * e2[1] + rz * e2[2]
        A = 0.5 * ((xl[2, 0] - xl[0, 0]) * (xl[3, 1] - xl[1, 1]) - (xl[3, 0] - xl[1, 0]) * (xl[2, 1] - xl[0, 1]))
        bx[0] = (xl[1, 1] - xl[3, 1]) / (2 * A)
        bx[1] = (xl[2, 1] - xl[0, 1]) / (2 * A)
        bx[2] = (xl[3, 1] - xl[1, 1]) / (2 * A)
        bx[3] = (xl[0, 1] - xl[2, 1]) / (2 * A)
        by[0] = (xl[3, 0] - xl[1, 0]) / (2 * A)
        by[1] = (xl[0, 0] - xl[2, 0]) / (2 * A)
        by[2] = (xl[1, 0] - xl[3, 0]) / (2 * A)
        by[3] = (xl[2, 0] - xl[0, 0]) / (2 * A)
        for k in range(4):
            i = quads[e, k]
            vl[k, 0] = v[i, 0] * e1[0] + v[i, 1] * e1[1] + v[i, 2] * e1[2]
            vl[k, 1] = v[i, 0] * e2[0] + v[i, 1] * e2[1] + v[i, 2] * e2[2]
            vl[k, 2] = v[i, 0] * n[0] + v[i, 1] * n[1] + v[i, 2] * n[2]
            wl[k, 0] = w[i, 0] * e1[0] + w[i, 1] * e1[1] + w[i, 2] * e1[2]
            wl[k, 1] = w[i, 0] * e2[0] + w[i, 1] * e2[1] + w[i, 2] * e2[2]
            wl[k, 2] = w[i, 0] * n[0] + w[i, 1] * n[1] + w[i, 2] * n[2]
        c0 = e1p[e, 0] * e1[0] + e1p[e, 1] * e1[1] + e1p[e, 2] * e1[2]
        s0 = e1p[e, 0] * e2[0] + e1p[e, 1] * e2[1] + e1p[e, 2] * e2[2]
        h = math.hypot(c0, s0)
        c0 = c0 / h
        s0 = s0 / h
        sbv = 0.0
        sbu = 0.0
        for k in range(4):
            sbv += bx[k] * vl[k, 1]
            sbu += by[k] * vl[k, 0]
        spin = 0.5 * (sbv - sbu) * dt
        cm = math.cos(spin)
        sm = math.sin(spin)
        c = c0 * cm - s0 * sm
        s = s0 * cm + c0 * sm
        C = c * c
        S = s * s
        CS = c * s
        q0 = c * qs[e, 0] - s * qs[e, 1]
        q1 = s * qs[e, 0] + c * qs[e, 1]
        t0 = c * hgt[e, 0] - s * hgt[e, 1]
        t1 = s * hgt[e, 0] + c * hgt[e, 1]
        r0 = c * hgr[e, 0] - s * hgr[e, 1]
        r1 = s * hgr[e, 0] + c * hgr[e, 1]
        dmx = 0.0
        dmy = 0.0
        dmxy_a = 0.0
        dmxy_b = 0.0
        kx = 0.0
        ky = 0.0
        kxy_a = 0.0
        kxy_b = 0.0
        gx_a = 0.0
        gy_a = 0.0
        for k in range(4):
            dmx += bx[k] * vl[k, 0]
            dmy += by[k] * vl[k, 1]
            dmxy_a += by[k] * vl[k, 0]
            dmxy_b += bx[k] * vl[k, 1]
            kx += bx[k] * wl[k, 1]
            ky += by[k] * wl[k, 0]
            kxy_a += by[k] * wl[k, 1]
            kxy_b += bx[k] * wl[k, 0]
            gx_a += bx[k] * vl[k, 2]
            gy_a += by[k] * vl[k, 2]
        dmxy = dmxy_a + dmxy_b
        ky = -ky
        kxy = kxy_a - kxy_b
        gx = gx_a + (wl[0, 1] + wl[1, 1] + wl[2, 1] + wl[3, 1]) / 4.0
        gy = gy_a - (wl[0, 0] + wl[1, 0] + wl[2, 0] + wl[3, 0]) / 4.0
        t = thick[e]
        E_ = Em[e]
        nu_ = num[e]
        G_ = E_ / (2 * (1 + nu_))
        f = E_ / (1 - nu_ * nu_)
        N0 = 0.0
        N1 = 0.0
        N2 = 0.0
        M0 = 0.0
        M1 = 0.0
        M2 = 0.0
        wp_e = 0.0
        for g in range(nip):
            sxx = sig[e, g, 0]
            syy = sig[e, g, 1]
            sxy = sig[e, g, 2]
            nxx = C * sxx - 2 * CS * sxy + S * syy
            nyy = S * sxx + 2 * CS * sxy + C * syy
            nxy = CS * (sxx - syy) + (C - S) * sxy
            z = 0.5 * t * xi[g]
            de0 = (dmx + z * kx) * dt
            de1 = (dmy + z * ky) * dt
            de2 = (dmxy + z * kxy) * dt
            st[0] = nxx + f * (de0 + nu_ * de1)
            st[1] = nyy + f * (de1 + nu_ * de0)
            st[2] = nxy + G_ * de2
            epn, wpd = _radial_return(st, ep[e, g], tab, e, dep[e], E_, nu_)
            ep[e, g] = epn
            sig[e, g, 0] = st[0]
            sig[e, g, 1] = st[1]
            sig[e, g, 2] = st[2]
            wt = t * wi[g]
            N0 += wt * st[0]
            N1 += wt * st[1]
            N2 += wt * st[2]
            M0 += wt * z * st[0]
            M1 += wt * z * st[1]
            M2 += wt * z * st[2]
            wp_e += wt * wpd
        wpl[e] = A * wp_e
        ks = kappa_s * G_ * t
        q0 = q0 + dt * ks * gx
        q1 = q1 + dt * ks * gy
        sx = 0.0
        sy_ = 0.0
        for k in range(4):
            sx += HGV[k] * xl[k, 0]
            sy_ += HGV[k] * xl[k, 1]
        for k in range(4):
            gam[k] = HGV[k] - bx[k] * sx - by[k] * sy_
        Emod = E_ / (1 - nu_ * nu_)
        D = Emod * t ** 3 / 12.0
        kt_ = eps_t * Emod * t
        kz = eps_w * D / A
        kr = eps_r * D
        qt0 = 0.0
        qt1 = 0.0
        qz = 0.0
        qr0 = 0.0
        qr1 = 0.0
        for k in range(4):
            qt0 += gam[k] * vl[k, 0]
            qt1 += gam[k] * vl[k, 1]
            qz += gam[k] * vl[k, 2]
            qr0 += gam[k] * wl[k, 0]
            qr1 += gam[k] * wl[k, 1]
        t0 = t0 + dt * kt_ * qt0
        t1 = t1 + dt * kt_ * qt1
        hz = hgz[e] + dt * kz * qz
        r0 = r0 + dt * kr * qr0
        r1 = r1 + dt * kr * qr1
        for k in range(4):
            fx = A * (bx[k] * N0 + by[k] * N2) + gam[k] * t0
            fy = A * (by[k] * N1 + bx[k] * N2) + gam[k] * t1
            fz = A * (bx[k] * q0 + by[k] * q1) + gam[k] * hz
            my = A * (bx[k] * M0 + by[k] * M2 + 0.25 * q0) + gam[k] * r1
            mx = -A * (by[k] * M1 + bx[k] * M2 + 0.25 * q1) + gam[k] * r0
            for a in range(3):
                fe[e, k, a] = fx * e1[a] + fy * e2[a] + fz * n[a]
                me[e, k, a] = mx * e1[a] + my * e2[a]
        qs[e, 0] = q0
        qs[e, 1] = q1
        hgt[e, 0] = t0
        hgt[e, 1] = t1
        hgz[e] = hz
        hgr[e, 0] = r0
        hgr[e, 1] = r1
        for a in range(3):
            e1p[e, a] = e1[a]
    return wpl


@njit(cache=True)
def _mass_blocks(q, C0, C1, C2, D, A0, Isum, Y, J, Mwq):
    """Floating-frame inertia from the inertia shape integrals: ``Y_j = sum m y Pt_j^T = C1_j + sum_k q_k C2_kj`` (r, 3, 3), the body inertia
    ``J(q)`` and the rotation / elastic coupling ``Mwq(q)[:, j] = A0[:, j] + sum_k q_k D_kj``. An empty ``C2`` (shape (0, ...)) drops the
    terms of second order in ``q`` (``BallROM.second_order_inertia = False``)."""
    r = q.shape[0]
    Yf = Y.reshape(r * 9)
    C1f = C1.reshape(r * 9)
    for i in range(r * 9):
        Yf[i] = C1f[i]
    Mt = np.empty(3 * r)
    for j in range(r):
        for a in range(3):
            Mt[3 * j + a] = A0[a, j]
    for k in range(r):
        qk = q[k]
        if C2.shape[0] == r:
            C2k = C2[k].reshape(r * 9)
            for i in range(r * 9):
                Yf[i] += qk * C2k[i]
        Dk = D[k].reshape(3 * r)
        for i in range(3 * r):
            Mt[i] += qk * Dk[i]
    for j in range(r):
        for a in range(3):
            Mwq[a, j] = Mt[3 * j + a]
    # sum m y y^T = C0 + sum_j q_j (C1_j^T + Y_j)
    yy = np.empty((3, 3))
    for a in range(3):
        for b in range(3):
            s = C0[a, b]
            for j in range(r):
                s += q[j] * (C1[j, b, a] + Y[j, a, b])
            yy[a, b] = s
    tr = yy[0, 0] + yy[1, 1] + yy[2, 2]
    for a in range(3):
        for b in range(3):
            J[a, b] = -yy[a, b]
        J[a, a] += tr + Isum


@njit(cache=True)
def _inv3(A, out):
    a, b, c = A[0, 0], A[0, 1], A[0, 2]
    d, e, f = A[1, 0], A[1, 1], A[1, 2]
    g, h, i = A[2, 0], A[2, 1], A[2, 2]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    out[0, 0] = (e * i - f * h) / det
    out[0, 1] = (c * h - b * i) / det
    out[0, 2] = (b * f - c * e) / det
    out[1, 0] = (f * g - d * i) / det
    out[1, 1] = (a * i - c * g) / det
    out[1, 2] = (c * d - a * f) / det
    out[2, 0] = (d * h - e * g) / det
    out[2, 1] = (b * g - a * h) / det
    out[2, 2] = (a * e - b * d) / det


@njit(cache=True)
def _rotate_frame(R, a, Rs, Rn):
    """``R <- R exp([a]x)`` (Rodrigues), in place; ``Rs``, ``Rn`` (3, 3) work arrays."""
    th = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
    if th < 1e-12:
        s1, s2 = 1.0, 0.5
    else:
        s1, s2 = math.sin(th) / th, (1.0 - math.cos(th)) / th ** 2
    K00, K01, K02 = 0.0, -a[2], a[1]
    K10, K11, K12 = a[2], 0.0, -a[0]
    K20, K21, K22 = -a[1], a[0], 0.0
    Rs[0, 0] = 1.0 + s2 * (K00 * K00 + K01 * K10 + K02 * K20)
    Rs[0, 1] = s1 * K01 + s2 * (K00 * K01 + K01 * K11 + K02 * K21)
    Rs[0, 2] = s1 * K02 + s2 * (K00 * K02 + K01 * K12 + K02 * K22)
    Rs[1, 0] = s1 * K10 + s2 * (K10 * K00 + K11 * K10 + K12 * K20)
    Rs[1, 1] = 1.0 + s2 * (K10 * K01 + K11 * K11 + K12 * K21)
    Rs[1, 2] = s1 * K12 + s2 * (K10 * K02 + K11 * K12 + K12 * K22)
    Rs[2, 0] = s1 * K20 + s2 * (K20 * K00 + K21 * K10 + K22 * K20)
    Rs[2, 1] = s1 * K21 + s2 * (K20 * K01 + K21 * K11 + K22 * K21)
    Rs[2, 2] = 1.0 + s2 * (K20 * K02 + K21 * K12 + K22 * K22)
    for i in range(3):
        for j in range(3):
            Rn[i, j] = R[i, 0] * Rs[0, j] + R[i, 1] * Rs[1, j] + R[i, 2] * Rs[2, j]
    for i in range(3):
        for j in range(3):
            R[i, j] = Rn[i, j]


@njit(cache=True)
def _velocities(R, L, Mwq, p, Si, Om, qd):
    """[J Mwq; Mwq^T I] [Om; qd] = [R^T L; p] by the Schur complement ``S = J - Mwq Mwq^T`` (``Si`` its inverse)."""
    r = p.shape[0]
    h0 = R[0, 0] * L[0] + R[1, 0] * L[1] + R[2, 0] * L[2]
    h1 = R[0, 1] * L[0] + R[1, 1] * L[1] + R[2, 1] * L[2]
    h2 = R[0, 2] * L[0] + R[1, 2] * L[1] + R[2, 2] * L[2]
    for j in range(r):
        h0 -= Mwq[0, j] * p[j]
        h1 -= Mwq[1, j] * p[j]
        h2 -= Mwq[2, j] * p[j]
    for a in range(3):
        Om[a] = Si[a, 0] * h0 + Si[a, 1] * h1 + Si[a, 2] * h2
    for j in range(r):
        qd[j] = p[j] - (Mwq[0, j] * Om[0] + Mwq[1, j] * Om[1] + Mwq[2, j] * Om[2])


@njit(cache=True)
def _gen_velocity_change(lam, ws, k, yc, Ptc, R, Si, Mwq, mtot, dvc, dOm, dqd):
    """Change of the generalised velocities by the impulses ``lam`` (world) of the working-set nodes ``ws[:k]``."""
    r = Ptc.shape[2]
    dh = np.zeros(3)
    dp = np.zeros(r)
    for a in range(3):
        dvc[a] = 0.0
    lb = np.zeros(3)
    for ii in range(k):
        i = ws[ii]
        for a in range(3):
            dvc[a] += lam[i, a] / mtot
            lb[a] = R[0, a] * lam[i, 0] + R[1, a] * lam[i, 1] + R[2, a] * lam[i, 2]
        dh[0] += yc[i, 1] * lb[2] - yc[i, 2] * lb[1]
        dh[1] += yc[i, 2] * lb[0] - yc[i, 0] * lb[2]
        dh[2] += yc[i, 0] * lb[1] - yc[i, 1] * lb[0]
        for j in range(r):
            dp[j] += Ptc[i, 0, j] * lb[0] + Ptc[i, 1, j] * lb[1] + Ptc[i, 2, j] * lb[2]
    rhs = dh.copy()
    for j in range(r):
        rhs[0] -= Mwq[0, j] * dp[j]
        rhs[1] -= Mwq[1, j] * dp[j]
        rhs[2] -= Mwq[2, j] * dp[j]
    for a in range(3):
        dOm[a] = Si[a, 0] * rhs[0] + Si[a, 1] * rhs[1] + Si[a, 2] * rhs[2]
    for j in range(r):
        dqd[j] = dp[j] - (Mwq[0, j] * dOm[0] + Mwq[1, j] * dOm[1] + Mwq[2, j] * dOm[2])
    return dh, dp


@njit(cache=True)
def _node_velocity(i, yc, Ptc, R, vc, Om, qd, out):
    r = Ptc.shape[2]
    b0 = Om[1] * yc[i, 2] - Om[2] * yc[i, 1]
    b1 = Om[2] * yc[i, 0] - Om[0] * yc[i, 2]
    b2 = Om[0] * yc[i, 1] - Om[1] * yc[i, 0]
    for j in range(r):
        b0 += Ptc[i, 0, j] * qd[j]
        b1 += Ptc[i, 1, j] * qd[j]
        b2 += Ptc[i, 2, j] * qd[j]
    for a in range(3):
        out[a] = vc[a] + R[a, 0] * b0 + R[a, 1] * b1 + R[a, 2] * b2


@njit(cache=True)
def kinematic_contact(yc, xc, v, Ptc, PtPt, nthick, R, Si, Mwq, mtot, zp1, pv, mu, dt, lam, st, eps, tol, maxit, stats, W, am, bm, done, mir):
    """Frictional contact of the candidate nodes with the plane, implicit (backward Euler) penalty: see :meth:`BallROM._contact_reference`.
    ``lam`` (nc, 3) holds the impulses of the previous step on entry (warm start) and the new ones on exit, ``st`` (nc, 2) the elastic
    tangential displacement of the stick springs (updated), ``eps = 1 / (k dt^2)`` the compliance of the contact springs. ``v`` (nc, 3)
    are the candidates' velocities without contact. Returns True if any impulse is non-zero."""
    nc = yc.shape[0]
    r = Ptc.shape[2]
    g0 = np.empty(nc)
    inws = np.zeros(nc, np.bool_)
    ws = np.empty(nc, np.int64)
    k = 0
    crit = np.empty(nc, np.bool_)
    for i in range(nc):
        g0[i] = xc[i, 2] - zp1 - 0.5 * nthick[i]
        crit[i] = g0[i] + dt * v[i, 2] < 0.0 or lam[i, 2] > 0.0
    for i in range(nc):
        if crit[i] or crit[mir[i]]:
            inws[i] = True
            ws[k] = i
            k += 1
        else:
            for a in range(3):
                lam[i, a] = 0.0
            st[i, 0] = 0.0
            st[i, 1] = 0.0
    if k == 0:
        return False
    pvt = np.empty((nc, 2))
    for i in range(nc):
        pvt[i, 0] = pv[0] - st[i, 0] / dt
        pvt[i, 1] = pv[1] - st[i, 1] / dt
    # a_i = R c_i with c_i = -[y_i]x - Pt_i Mwq^T (body), b_i = a_i S^-1; Delassus blocks W_ij = b_i a_j^T + R (Pt_i Pt_j^T) R^T + 1/m
    # (computed for the nodes of the working set only, ``done`` marks them)
    for i in range(nc):
        done[i] = False
    dvc = np.empty(3)
    dOm = np.empty(3)
    dqd = np.empty(r)
    vtmp = np.empty(3)
    ls = np.empty((nc, 3))
    sweeps = 0
    tmp = np.empty((3, 3))
    cb = np.empty((3, 3))
    for outer in range(nc):
        # Delassus operator of the working set
        for aa in range(k):
            i = ws[aa]
            if done[i]:
                continue
            done[i] = True
            y0, y1, y2 = yc[i, 0], yc[i, 1], yc[i, 2]
            cb[0, 0] = 0.0
            cb[0, 1] = y2
            cb[0, 2] = -y1
            cb[1, 0] = -y2
            cb[1, 1] = 0.0
            cb[1, 2] = y0
            cb[2, 0] = y1
            cb[2, 1] = -y0
            cb[2, 2] = 0.0
            for a in range(3):
                for b in range(3):
                    s_ = 0.0
                    for j in range(r):
                        s_ += Ptc[i, a, j] * Mwq[b, j]
                    cb[a, b] -= s_
            for a in range(3):
                for b in range(3):
                    am[i, a, b] = R[a, 0] * cb[0, b] + R[a, 1] * cb[1, b] + R[a, 2] * cb[2, b]
            for a in range(3):
                for b in range(3):
                    bm[i, a, b] = am[i, a, 0] * Si[0, b] + am[i, a, 1] * Si[1, b] + am[i, a, 2] * Si[2, b]
        for aa in range(k):
            i = ws[aa]
            for bb in range(k):
                j = ws[bb]
                for a in range(3):
                    for b in range(3):
                        tmp[a, b] = R[a, 0] * PtPt[i, 0, j, b] + R[a, 1] * PtPt[i, 1, j, b] + R[a, 2] * PtPt[i, 2, j, b]
                for a in range(3):
                    for b in range(3):
                        wv = bm[i, a, 0] * am[j, b, 0] + bm[i, a, 1] * am[j, b, 1] + bm[i, a, 2] * am[j, b, 2]
                        wv += tmp[a, 0] * R[b, 0] + tmp[a, 1] * R[b, 1] + tmp[a, 2] * R[b, 2]
                        if a == b:
                            wv += 1.0 / mtot
                            if aa == bb:
                                wv += eps
                        W[3 * aa + a, 3 * bb + b] = wv
        u = np.empty(3 * k)
        for aa in range(k):
            for a in range(3):
                u[3 * aa + a] = v[ws[aa], a]
        for aa in range(k):
            for a in range(3):
                la = lam[ws[aa], a]
                if la != 0.0:
                    for bb in range(3 * k):
                        u[bb] += W[bb, 3 * aa + a] * la
        res = 0.0
        for it in range(maxit):
            sweeps += 1
            for aa in range(k):
                i = ws[aa]
                ia = 3 * aa
                ln = lam[i, 2] - (g0[i] / dt + u[ia + 2]) / W[ia + 2, ia + 2]
                if ln < 0.0:
                    ln = 0.0
                d = ln - lam[i, 2]
                if d != 0.0:
                    lam[i, 2] = ln
                    for bb in range(3 * k):
                        u[bb] += W[bb, ia + 2] * d
                # tangential: projected step with a scalar step length onto the Coulomb disk (its fixed point is exact Coulomb friction:
                # sticking, or sliding with the friction impulse opposite to the slip; a 2 x 2 block step followed by a radial scaling is not)
                rho = 2.0 / (W[ia, ia] + W[ia + 1, ia + 1])
                s0 = u[ia] - pvt[i, 0]
                s1 = u[ia + 1] - pvt[i, 1]
                lt0 = lam[i, 0] - rho * s0
                lt1 = lam[i, 1] - rho * s1
                nt = math.sqrt(lt0 * lt0 + lt1 * lt1)
                capv = mu * ln
                if nt > capv:
                    sc = capv / max(nt, 1e-300)
                    lt0 *= sc
                    lt1 *= sc
                d0 = lt0 - lam[i, 0]
                d1 = lt1 - lam[i, 1]
                lam[i, 0] = lt0
                lam[i, 1] = lt1
                if d0 != 0.0 or d1 != 0.0:
                    for bb in range(3 * k):
                        u[bb] += W[bb, ia] * d0 + W[bb, ia + 1] * d1
            # mirror symmetry of the impulses (lam_y changes sign); u follows
            for aa in range(k):
                i = ws[aa]
                j = mir[i]
                ls[aa, 0] = 0.5 * (lam[i, 0] + lam[j, 0])
                ls[aa, 1] = 0.5 * (lam[i, 1] - lam[j, 1])
                ls[aa, 2] = 0.5 * (lam[i, 2] + lam[j, 2])
            for aa in range(k):
                i = ws[aa]
                for a in range(3):
                    d = ls[aa, a] - lam[i, a]
                    if d != 0.0:
                        for bb in range(3 * k):
                            u[bb] += W[bb, 3 * aa + a] * d
                    lam[i, a] = ls[aa, a]
            # residual [m/s]: normal complementarity, sticking nodes at rest on the plane, sliding nodes slip against their friction
            res = 0.0
            for aa in range(k):
                i = ws[aa]
                ia = 3 * aa
                an = g0[i] / dt + u[ia + 2]
                rn = abs(an) if lam[i, 2] > 0.0 else max(0.0, -an)
                res = max(res, rn)
                if lam[i, 2] > 0.0:
                    s0 = u[ia] - pvt[i, 0]
                    s1 = u[ia + 1] - pvt[i, 1]
                    lt = math.sqrt(lam[i, 0] ** 2 + lam[i, 1] ** 2)
                    if lt < mu * lam[i, 2] * (1.0 - 1e-9):
                        rt = math.sqrt(s0 * s0 + s1 * s1)
                    else:
                        d0 = -lam[i, 0] / max(lt, 1e-300)
                        d1 = -lam[i, 1] / max(lt, 1e-300)
                        sd = max(s0 * d0 + s1 * d1, 0.0)
                        rt = math.sqrt((s0 - sd * d0) ** 2 + (s1 - sd * d1) ** 2)
                    res = max(res, rt)
            if res <= tol:
                break
        # nodes outside the working set must not end behind the plane
        _gen_velocity_change(lam, ws, k, yc, Ptc, R, Si, Mwq, mtot, dvc, dOm, dqd)
        added = False
        for i in range(nc):
            if not inws[i]:
                _node_velocity(i, yc, Ptc, R, dvc, dOm, dqd, vtmp)
                if g0[i] + dt * (v[i, 2] + vtmp[2]) < -tol * dt:
                    added = True
                    for jj in (i, mir[i]):
                        if not inws[jj]:
                            inws[jj] = True
                            ws[k] = jj
                            k += 1
        if not added:
            break
    stats[0] = sweeps
    stats[1] = res
    any_ = False
    for i in range(nc):
        if lam[i, 2] > 0.0:
            any_ = True
            st[i, 0] = -eps * dt * lam[i, 0]
            st[i, 1] = -eps * dt * lam[i, 1]
        else:
            st[i, 0] = 0.0
            st[i, 1] = 0.0
    return any_


@njit(cache=True)
def run(Xb, Pt, Pr, PtT, PrT, quads, wgt, thick, Em, num, tab, dep, xi, wi, kappa_s, eps_t, eps_w, eps_r, e1p0, Kfar,
        C0, C1, C2, D, A0, Isum, mtot, c_start, cand, cmir, nthick, PtPt, mu, pv, zp0, dt, n_skip, n_max, n_wait, eps, tol, maxit,
        t_hist, fz_hist, app_hist, q_hist, c_hist, R_hist, wp_hist, pgs_hist, fin):
    """Integrate the reduced bounce from step ``n_skip`` (the ball at rest before) for at most ``n_max`` steps; stop ``n_wait`` steps after the
    last contact once the centre of mass moves away from the table. ``Xb, Pt, Pr`` are the rows of the nodes the reduced model needs (the
    evaluated elements' nodes and the contact candidates ``cand``), ``quads`` the evaluated elements in these rows, ``wgt`` their weights,
    ``Kfar`` the reduced stiffness of the elements treated as linear. Histories per step; ``fin`` returns the final state
    ``[steps, t_first, t_last, peak, plastic, vc(3), Om(3), c(3), R(9), q(r), qd(r)]``."""
    nu_ = Xb.shape[0]
    r = Pt.shape[2]
    M = quads.shape[0]
    nc = cand.shape[0]
    nip = xi.shape[0]
    sig = np.zeros((M, nip, 3))
    ep = np.zeros((M, nip))
    qs = np.zeros((M, 2))
    hgt = np.zeros((M, 2))
    hgz = np.zeros(M)
    hgr = np.zeros((M, 2))
    e1p = e1p0.copy()
    fe = np.zeros((M, 4, 3))
    me = np.zeros((M, 4, 3))
    x = np.empty((nu_, 3))
    v = np.empty((nu_, 3))
    w = np.empty((nu_, 3))
    y = np.empty((nu_, 3))
    fn = np.empty((nu_, 3))
    mn = np.empty((nu_, 3))
    Y = np.empty((r, 3, 3))
    J = np.empty((3, 3))
    Mwq = np.empty((3, r))
    S = np.empty((3, 3))
    Si = np.empty((3, 3))
    Rs = np.empty((3, 3))
    c = c_start.copy()
    vc = np.zeros(3)
    L = np.zeros(3)
    R = np.eye(3)
    Om = np.zeros(3)
    q = np.zeros(r)
    qd = np.zeros(r)
    p = np.zeros(r)
    Q = np.empty(r)
    lam = np.zeros((nc, 3))
    stv = np.zeros((nc, 2))
    yc = np.empty((nc, 3))
    xc = np.empty((nc, 3))
    vcn = np.empty((nc, 3))
    Ptc = np.empty((nc, 3, r))
    for i in range(nc):
        Ptc[i] = Pt[cand[i]]
    stats = np.zeros(2)
    Wws = np.empty((3 * nc, 3 * nc))
    amw = np.empty((nc, 3, 3))
    bmw = np.empty((nc, 3, 3))
    donew = np.zeros(nc, np.bool_)
    hv = np.empty(3)
    Rn = np.empty((3, 3))
    t_first = -1.0
    t_last = -1.0
    peak = 0.0
    wp_tot = 0.0
    n_free = 0
    n = n_skip
    ns = 0
    while n < n_max:
        t = n * dt
        # reconstruction of the needed nodes: x = c + R y, v = vc + R (Om x y + Pt qd), w = R (Om + Pr qd)
        for i in range(nu_):
            for a in range(3):
                y[i, a] = Xb[i, a]
                fn[i, a] = 0.0     # temporary: Pt qd
                mn[i, a] = Om[a]   # temporary: Om + Pr qd
        for j in range(r):
            qj = q[j]
            dj = qd[j]
            for i in range(nu_):
                for a in range(3):
                    y[i, a] += PtT[j, i, a] * qj
                    fn[i, a] += PtT[j, i, a] * dj
                    mn[i, a] += PrT[j, i, a] * dj
        for i in range(nu_):
            b0 = Om[1] * y[i, 2] - Om[2] * y[i, 1] + fn[i, 0]
            b1 = Om[2] * y[i, 0] - Om[0] * y[i, 2] + fn[i, 1]
            b2 = Om[0] * y[i, 1] - Om[1] * y[i, 0] + fn[i, 2]
            for a in range(3):
                x[i, a] = c[a] + R[a, 0] * y[i, 0] + R[a, 1] * y[i, 1] + R[a, 2] * y[i, 2]
                v[i, a] = vc[a] + R[a, 0] * b0 + R[a, 1] * b1 + R[a, 2] * b2
                w[i, a] = R[a, 0] * mn[i, 0] + R[a, 1] * mn[i, 1] + R[a, 2] * mn[i, 2]
        wpl = element_forces(x, v, w, quads, thick, Em, num, tab, dep, xi, wi, kappa_s, eps_t, eps_w, eps_r, dt, sig, ep, qs, hgt, hgz, hgr, e1p, fe, me)
        for i in range(nu_):
            for a in range(3):
                fn[i, a] = 0.0
                mn[i, a] = 0.0
        for e in range(M):
            wp_tot += wgt[e] * wpl[e]
            for kk in range(4):
                i = quads[e, kk]
                for a in range(3):
                    fn[i, a] -= wgt[e] * fe[e, kk, a]
                    mn[i, a] -= wgt[e] * me[e, kk, a]
        fz = 0.0
        # generalised elastic force: projection of the body-frame nodal forces, linear far field, inertia terms
        for j in range(r):
            s = 0.0
            for k in range(r):
                s -= Kfar[j, k] * q[k]
            Q[j] = s
        for i in range(nu_):
            fb0 = R[0, 0] * fn[i, 0] + R[1, 0] * fn[i, 1] + R[2, 0] * fn[i, 2]
            fb1 = R[0, 1] * fn[i, 0] + R[1, 1] * fn[i, 1] + R[2, 1] * fn[i, 2]
            fb2 = R[0, 2] * fn[i, 0] + R[1, 2] * fn[i, 1] + R[2, 2] * fn[i, 2]
            mb0 = R[0, 0] * mn[i, 0] + R[1, 0] * mn[i, 1] + R[2, 0] * mn[i, 2]
            mb1 = R[0, 1] * mn[i, 0] + R[1, 1] * mn[i, 1] + R[2, 1] * mn[i, 2]
            mb2 = R[0, 2] * mn[i, 0] + R[1, 2] * mn[i, 1] + R[2, 2] * mn[i, 2]
            for j in range(r):
                Q[j] += Pt[i, 0, j] * fb0 + Pt[i, 1, j] * fb1 + Pt[i, 2, j] * fb2 + Pr[i, 0, j] * mb0 + Pr[i, 1, j] * mb1 + Pr[i, 2, j] * mb2
        _mass_blocks(q, C0, C1, C2, D, A0, Isum, Y, J, Mwq)
        om2 = Om[0] * Om[0] + Om[1] * Om[1] + Om[2] * Om[2]
        for j in range(r):
            tr = Y[j, 0, 0] + Y[j, 1, 1] + Y[j, 2, 2]
            qf = 0.0
            for a in range(3):
                for b in range(3):
                    qf += Om[a] * Y[j, a, b] * Om[b]
            Q[j] += om2 * tr - qf
        for k in range(r):
            dk = qd[k]
            for j in range(r):
                Q[j] -= dk * (Om[0] * D[k, j, 0] + Om[1] * D[k, j, 1] + Om[2] * D[k, j, 2])     # Coriolis, D_jk = -D_kj
        for j in range(r):
            p[j] += dt * Q[j]
        # free generalised velocities: [J Mwq; Mwq^T I] [Om; qd] = [R^T L; p]
        for a in range(3):
            for b in range(3):
                s = J[a, b]
                for j in range(r):
                    s -= Mwq[a, j] * Mwq[b, j]
                S[a, b] = s
        _inv3(S, Si)
        _velocities(R, L, Mwq, p, Si, Om, qd)
        # kinematic contact with the table at the end of the step
        for ii in range(nc):
            i = cand[ii]
            for a in range(3):
                yc[ii, a] = y[i, a]
                xc[ii, a] = x[i, a]
            _node_velocity(ii, yc, Ptc, R, vc, Om, qd, vcn[ii])
        zp1 = zp0 + pv[2] * (t + dt)
        if kinematic_contact(yc, xc, vcn, Ptc, PtPt, nthick, R, Si, Mwq, mtot, zp1, pv, mu, dt, lam, stv, eps, tol, maxit, stats,
                                          Wws, amw, bmw, donew, cmir):
            for ii in range(nc):
                for a in range(3):
                    vc[a] += lam[ii, a] / mtot
                rx0 = xc[ii, 0] - c[0]
                rx1 = xc[ii, 1] - c[1]
                rx2 = xc[ii, 2] - c[2]
                L[0] += rx1 * lam[ii, 2] - rx2 * lam[ii, 1]
                L[1] += rx2 * lam[ii, 0] - rx0 * lam[ii, 2]
                L[2] += rx0 * lam[ii, 1] - rx1 * lam[ii, 0]
                lb0 = R[0, 0] * lam[ii, 0] + R[1, 0] * lam[ii, 1] + R[2, 0] * lam[ii, 2]
                lb1 = R[0, 1] * lam[ii, 0] + R[1, 1] * lam[ii, 1] + R[2, 1] * lam[ii, 2]
                lb2 = R[0, 2] * lam[ii, 0] + R[1, 2] * lam[ii, 1] + R[2, 2] * lam[ii, 2]
                for j in range(r):
                    p[j] += Ptc[ii, 0, j] * lb0 + Ptc[ii, 1, j] * lb1 + Ptc[ii, 2, j] * lb2
                fz += lam[ii, 2] / dt
            _velocities(R, L, Mwq, p, Si, Om, qd)
        for j in range(r):
            q[j] += dt * qd[j]
        for a in range(3):
            hv[a] = dt * Om[a]
        _rotate_frame(R, hv, Rs, Rn)
        for a in range(3):
            c[a] += dt * vc[a]
        t_hist[ns] = t
        fz_hist[ns] = fz
        app_hist[ns] = zp1 - c[2]
        wp_hist[ns] = wp_tot
        pgs_hist[ns] = stats[0]
        for j in range(r):
            q_hist[ns, j] = q[j]
        for a in range(3):
            c_hist[ns, a] = c[a]
            for b in range(3):
                R_hist[ns, a, b] = R[a, b]
        stats[0] = 0.0
        ns += 1
        n += 1
        if fz > 0.0:
            if t_first < 0.0:
                t_first = t
            t_last = t
            peak = max(peak, fz)
            n_free = 0
        elif t_first >= 0.0:
            n_free += 1
            if n_free >= n_wait and vc[2] > 0.0:
                break
    fin[0] = ns
    fin[1] = t_first
    fin[2] = t_last
    fin[3] = peak
    fin[4] = wp_tot
    for a in range(3):
        fin[5 + a] = vc[a]
        fin[8 + a] = Om[a]
        fin[11 + a] = c[a]
    for a in range(9):
        fin[14 + a] = R[a // 3, a % 3]
    for j in range(r):
        fin[23 + j] = q[j]
        fin[23 + r + j] = qd[j]


@njit(cache=True)
def edge_strain_max(q_hist, dX0, PtE, l0, every):
    """Largest edge strain ``| |e| / l0 - 1 |`` over every ``every``-th step (rows of ``q_hist``): edge vectors ``dX0 + PtE q`` (body frame,
    (3 ne, r))."""
    S, r = q_hist.shape
    ne = l0.shape[0]
    best = 0.0
    ev = np.empty(3 * ne)
    for s in range(0, S, every):
        for i in range(3 * ne):
            ev[i] = dX0[i]
        for j in range(r):
            qj = q_hist[s, j]
            for i in range(3 * ne):
                ev[i] += PtE[i, j] * qj
        for e in range(ne):
            l = math.sqrt(ev[3 * e] ** 2 + ev[3 * e + 1] ** 2 + ev[3 * e + 2] ** 2)
            d = abs(l / l0[e] - 1.0)
            if d > best:
                best = d
    return best


@njit(cache=True)
def final_momentum(Xb, Pt, mass, q, qd, Om, R):
    """Angular momentum of the nodal translations about the centre of mass (world frame), as the full model's output: ``sum m (x - c) x (v - vc)``,
    ``x - c = R y``, ``v - vc = R (Om x y + Pt qd)``."""
    N = Xb.shape[0]
    r = q.shape[0]
    Lb = np.zeros(3)
    for i in range(N):
        y0, y1, y2 = Xb[i, 0], Xb[i, 1], Xb[i, 2]
        u0 = 0.0
        u1 = 0.0
        u2 = 0.0
        for j in range(r):
            y0 += Pt[i, 0, j] * q[j]
            y1 += Pt[i, 1, j] * q[j]
            y2 += Pt[i, 2, j] * q[j]
            u0 += Pt[i, 0, j] * qd[j]
            u1 += Pt[i, 1, j] * qd[j]
            u2 += Pt[i, 2, j] * qd[j]
        b0 = Om[1] * y2 - Om[2] * y1 + u0
        b1 = Om[2] * y0 - Om[0] * y2 + u1
        b2 = Om[0] * y1 - Om[1] * y0 + u2
        Lb[0] += mass[i] * (y1 * b2 - y2 * b1)
        Lb[1] += mass[i] * (y2 * b0 - y0 * b2)
        Lb[2] += mass[i] * (y0 * b1 - y1 * b0)
    L = np.zeros(3)
    for a in range(3):
        L[a] = R[a, 0] * Lb[0] + R[a, 1] * Lb[1] + R[a, 2] * Lb[2]
    return L
