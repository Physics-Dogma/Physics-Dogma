"""Distance between two convex point sets (GJK) for the convex collision meshes of the Panda (Phase 3).

E. G. Gilbert, D. W. Johnson and S. S. Keerthi, "A fast procedure for computing the distance between complex objects
in three-dimensional space", IEEE J. Robotics and Automation 4 (1988) 193-203; G. van den Bergen, *Collision Detection
in Interactive 3D Environments*, Morgan Kaufmann 2003 (ch. 4, the convex "core plus margin" representation: a shape
is the convex hull of its core points swept by a sphere of radius ``delta``; the distance of two such shapes is the
GJK distance of the cores minus both radii, valid while the cores do not overlap).

The closest point of the simplex to the origin is found by enumerating its faces (at most 15 for a tetrahedron) and
keeping the nearest affine projection with non-negative barycentric coordinates (exact, no special cases). When the
cores overlap (a penetration deeper than the two radii; the time stepper keeps penetrations far below that) the
separating-axis fallback over the given face normals is used (:func:`sat_fallback`). Runs as plain Python without
numba.
"""

from __future__ import annotations

import numpy as np

try:
    from numba import njit
except Exception:  # pragma: no cover
    def njit(*a, **k):
        if len(a) == 1 and callable(a[0]):
            return a[0]
        return lambda f: f


@njit(cache=True)
def _support(V, d):
    best, k = -1e300, 0
    for i in range(V.shape[0]):
        s = V[i, 0] * d[0] + V[i, 1] * d[1] + V[i, 2] * d[2]
        if s > best:
            best, k = s, i
    return k


@njit(cache=True)
def _closest(W, k, lam_out):
    """Barycentric coordinates (in ``lam_out``) of the point of the simplex ``W[:k]`` nearest to the origin; returns
    the squared distance."""
    best = 1e300
    for mask in range(1, 1 << k):
        idx = np.empty(4, np.int64)
        m = 0
        for i in range(k):
            if mask & (1 << i):
                idx[m] = i
                m += 1
        w0 = W[idx[0]]
        lam = np.zeros(4)
        if m == 1:
            lam[idx[0]] = 1.0
            x = w0.copy()
        else:
            D = np.empty((m - 1, 3))
            for j in range(1, m):
                D[j - 1] = W[idx[j]] - w0
            A = D @ D.T
            b = -(D @ w0)
            det = np.linalg.det(A)
            scale = 1.0
            for j in range(m - 1):
                scale *= max(A[j, j], 1e-300)
            if abs(det) <= 1e-12 * scale:
                continue
            mu = np.linalg.solve(A, b)
            ok = True
            s = 0.0
            for j in range(m - 1):
                if mu[j] < -1e-14:
                    ok = False
                s += mu[j]
            if not ok or 1.0 - s < -1e-14:
                continue
            lam[idx[0]] = 1.0 - s
            for j in range(1, m):
                lam[idx[j]] = mu[j - 1]
            x = w0 + D.T @ mu
        d2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2]
        if d2 < best:
            best = d2
            for i in range(4):
                lam_out[i] = lam[i]
    return best


@njit(cache=True)
def gjk(VA, VB, max_iter=64, eps=1e-12):
    """Distance of the convex hulls of the world points ``VA`` (nA, 3) and ``VB`` (nB, 3); returns ``(dist, cA, cB,
    status)`` with the closest points (status 0: separated, 1: overlapping, 2: iteration limit)."""
    W = np.zeros((4, 3))
    SA = np.zeros((4, 3))
    SB = np.zeros((4, 3))
    lam = np.zeros(4)
    d = VB[0] - VA[0]
    if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < 1e-30:
        d = np.array([1.0, 0.0, 0.0])
    ia = _support(VA, d)
    ib = _support(VB, -d)
    SA[0], SB[0] = VA[ia], VB[ib]
    W[0] = SA[0] - SB[0]
    k = 1
    v = W[0].copy()
    status = 2
    for _ in range(max_iter):
        vv = v[0] * v[0] + v[1] * v[1] + v[2] * v[2]
        if vv < 1e-24:
            status = 1
            break
        ia = _support(VA, -v)
        ib = _support(VB, v)
        a, b = VA[ia], VB[ib]
        w = a - b
        if vv - (v[0] * w[0] + v[1] * w[1] + v[2] * w[2]) <= eps * max(vv, 1e-18):
            status = 0
            break
        dup = False
        for i in range(k):
            dx = W[i] - w
            if dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2] < 1e-28:
                dup = True
        if dup:
            status = 0
            break
        W[k], SA[k], SB[k] = w, a, b
        k += 1
        _closest(W, k, lam)
        # keep the points with non-zero weight
        m = 0
        for i in range(k):
            if lam[i] > 0.0:
                W[m], SA[m], SB[m], lam[m] = W[i], SA[i], SB[i], lam[i]
                m += 1
        k = m
        v = np.zeros(3)
        for i in range(k):
            v += lam[i] * W[i]
        if k == 4:
            status = 1
            break
    cA = np.zeros(3)
    cB = np.zeros(3)
    if k == 1:
        cA, cB = SA[0].copy(), SB[0].copy()
    else:
        for i in range(k):
            cA += lam[i] * SA[i]
            cB += lam[i] * SB[i]
    dist = np.sqrt(max(v[0] * v[0] + v[1] * v[1] + v[2] * v[2], 0.0))
    if status == 1:
        dist = 0.0
    return dist, cA, cB, status


def sat_fallback(VA, VB, axes):
    """Overlapping cores: the axis of least overlap among ``axes`` (world unit vectors, both signs): normal from A to
    B, overlap depth and a contact point (midway between the deepest points)."""
    best = (np.inf, None, None)
    for a in axes:
        for s in (1.0, -1.0):
            n = s * a
            o = float((VA @ n).max() - (VB @ n).min())
            if o < best[0]:
                best = (o, n, 0.5 * (VA[np.argmax(VA @ n)] + VB[np.argmin(VB @ n)]))
    return best


# ----------------------------------------------------------------------------- box-box (compiled path of collision.box_box)
@njit(cache=True)
def _cr(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


@njit(cache=True)
def _seg_seg(p1, q1, p2, q2):
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    eps = 1e-18
    s, t = 0.0, 0.0
    if a <= eps and e <= eps:
        return p1, p2
    if a <= eps:
        t = min(max(f / e, 0.0), 1.0)
    else:
        c = d1 @ r
        if e <= eps:
            s = min(max(-c / a, 0.0), 1.0)
        else:
            b = d1 @ d2
            den = a * e - b * b
            s = min(max((b * f - c * e) / den, 0.0), 1.0) if den > eps * a * e else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t, s = 0.0, min(max(-c / a, 0.0), 1.0)
            elif t > 1.0:
                t, s = 1.0, min(max((b - c) / a, 0.0), 1.0)
    return p1 + s * d1, p2 + t * d2


@njit(cache=True)
def box_box_nb(c1, R1, h1, c2, R2, h2, margin, edge_bias):
    """Compiled box-box narrow phase, the same algorithm as :func:`src.robot.collision.box_box` (the Python reference):
    returns ``(points (k, 3), normal from box 1 to box 2, gaps (k,), feature codes (k,))``."""
    R1T, R2T = np.ascontiguousarray(R1.T), np.ascontiguousarray(R2.T)   # rows = the box axes
    d = c2 - c1
    best_s, bbox, bk = -1e300, 0, 0
    for box in range(2):
        RT = R1T if box == 0 else R2T
        for k in range(3):
            a = RT[k].copy()
            rA = h1[0] * abs(R1T[0] @ a) + h1[1] * abs(R1T[1] @ a) + h1[2] * abs(R1T[2] @ a)
            rB = h2[0] * abs(R2T[0] @ a) + h2[1] * abs(R2T[1] @ a) + h2[2] * abs(R2T[2] @ a)
            s = abs(d @ a) - rA - rB
            if s > margin:
                return np.zeros((0, 3)), np.zeros(3), np.zeros(0), np.zeros(0, np.int64)
            if s > best_s + 1e-12:
                best_s, bbox, bk = s, box, k
    se, ei, ej = -1e300, -1, -1
    ea = np.zeros(3)
    for i in range(3):
        for j in range(3):
            a = _cr(R1T[i].copy(), R2T[j].copy())
            L = np.sqrt(a @ a)
            if L < 1e-6:
                continue
            a = a / L
            rA = h1[0] * abs(R1T[0] @ a) + h1[1] * abs(R1T[1] @ a) + h1[2] * abs(R1T[2] @ a)
            rB = h2[0] * abs(R2T[0] @ a) + h2[1] * abs(R2T[1] @ a) + h2[2] * abs(R2T[2] @ a)
            s = abs(d @ a) - rA - rB
            if s > margin:
                return np.zeros((0, 3)), np.zeros(3), np.zeros(0), np.zeros(0, np.int64)
            if s > se:
                se, ei, ej, ea = s, i, j, a
    if ei >= 0 and se > best_s + edge_bias:
        n = ea if d @ ea > 0.0 else -ea
        e1 = c1.copy()
        e2 = c2.copy()
        for k in range(3):
            if k != ei:
                sg = np.sign(n @ R1T[k])
                e1 += (sg if sg != 0.0 else 1.0) * h1[k] * R1T[k]
            if k != ej:
                sg = np.sign(n @ R2T[k])
                e2 -= (sg if sg != 0.0 else 1.0) * h2[k] * R2T[k]
        x1, x2 = _seg_seg(e1 - h1[ei] * R1T[ei], e1 + h1[ei] * R1T[ei], e2 - h2[ej] * R2T[ej], e2 + h2[ej] * R2T[ej])
        P = np.empty((1, 3))
        P[0] = 0.5 * (x1 + x2)
        return P, n, np.array([se]), np.array([100], np.int64)
    if bbox == 0:
        cr, RrT, hr, ci, RiT, hi, sgn = c1, R1T, h1, c2, R2T, h2, 1.0
    else:
        cr, RrT, hr, ci, RiT, hi, sgn = c2, R2T, h2, c1, R1T, h1, -1.0
    k = bk
    s_ref = 1.0 if (ci - cr) @ RrT[k] > 0.0 else -1.0
    nr = s_ref * RrT[k]
    fc = cr + nr * hr[k]
    dots = RiT @ nr
    m = 0
    for q in range(1, 3):
        if abs(dots[q]) > abs(dots[m]):
            m = q
    sm = -np.sign(dots[m])
    if sm == 0.0:
        sm = -1.0
    i2, j2 = (m + 1) % 3, (m + 2) % 3
    nI = sm * RiT[m]
    fI = ci + nI * hi[m]
    eI, eJ = RiT[i2] * hi[i2], RiT[j2] * hi[j2]
    poly = np.empty((16, 3))
    poly[0], poly[1], poly[2], poly[3] = fI + eI + eJ, fI - eI + eJ, fI - eI - eJ, fI + eI - eJ
    npoly = 4
    buf = np.empty((16, 3))
    for a in ((k + 1) % 3, (k + 2) % 3):
        for sgn2 in (1.0, -1.0):
            ax = sgn2 * RrT[a]
            dd = ax @ cr + hr[a]
            nb = 0
            for q in range(npoly):
                P_, Q_ = poly[q], poly[(q + 1) % npoly]
                dp, dq = ax @ P_ - dd, ax @ Q_ - dd
                if dp <= 0.0:
                    buf[nb] = P_
                    nb += 1
                if dp * dq < 0.0:
                    buf[nb] = P_ + (dp / (dp - dq)) * (Q_ - P_)
                    nb += 1
            npoly = nb
            for q in range(nb):
                poly[q] = buf[q]
            if npoly == 0:
                return np.zeros((0, 3)), np.zeros(3), np.zeros(0), np.zeros(0, np.int64)
    pts = np.empty((npoly, 3))
    gs = np.empty(npoly)
    fs = np.empty(npoly, np.int64)
    cnt = 0
    for q in range(npoly):
        g = nr @ (poly[q] - fc)
        if g <= margin:
            pts[cnt] = poly[q] - 0.5 * g * nr
            gs[cnt] = g
            fs[cnt] = 10 * (bbox + 1) + q
            cnt += 1
    return pts[:cnt], sgn * nr, gs[:cnt], fs[:cnt]


@njit(cache=True)
def boxes_separated(c1, R1, h1, c2, R2, h2, margin):
    """True if the two boxes are separated by more than ``margin`` along one of the 15 separating axes (exact test;
    False does not mean contact)."""
    R1T, R2T = np.ascontiguousarray(R1.T), np.ascontiguousarray(R2.T)
    d = c2 - c1
    for box in range(2):
        RT = R1T if box == 0 else R2T
        for k in range(3):
            a = RT[k]
            rA = h1[0] * abs(R1T[0] @ a) + h1[1] * abs(R1T[1] @ a) + h1[2] * abs(R1T[2] @ a)
            rB = h2[0] * abs(R2T[0] @ a) + h2[1] * abs(R2T[1] @ a) + h2[2] * abs(R2T[2] @ a)
            if abs(d @ a) - rA - rB > margin:
                return True
    for i in range(3):
        for j in range(3):
            a = _cr(R1T[i].copy(), R2T[j].copy())
            L = np.sqrt(a @ a)
            if L < 1e-6:
                continue
            a = a / L
            rA = h1[0] * abs(R1T[0] @ a) + h1[1] * abs(R1T[1] @ a) + h1[2] * abs(R1T[2] @ a)
            rB = h2[0] * abs(R2T[0] @ a) + h2[1] * abs(R2T[1] @ a) + h2[2] * abs(R2T[2] @ a)
            if abs(d @ a) - rA - rB > margin:
                return True
    return False


@njit(cache=True)
def boxes_gap_lower_bound(c1, R1, h1, c2, R2, h2):
    """Largest separation of two boxes over the 15 separating axes: a lower bound of their distance (and of the
    distance of any shapes inside them); negative when they overlap on every axis."""
    R1T, R2T = np.ascontiguousarray(R1.T), np.ascontiguousarray(R2.T)
    d = c2 - c1
    best = -1e300
    for box in range(2):
        RT = R1T if box == 0 else R2T
        for k in range(3):
            a = RT[k]
            s = abs(d @ a) - (h1[0] * abs(R1T[0] @ a) + h1[1] * abs(R1T[1] @ a) + h1[2] * abs(R1T[2] @ a)) \
                - (h2[0] * abs(R2T[0] @ a) + h2[1] * abs(R2T[1] @ a) + h2[2] * abs(R2T[2] @ a))
            if s > best:
                best = s
    for i in range(3):
        for j in range(3):
            a = _cr(R1T[i].copy(), R2T[j].copy())
            L = np.sqrt(a @ a)
            if L < 1e-6:
                continue
            a = a / L
            s = abs(d @ a) - (h1[0] * abs(R1T[0] @ a) + h1[1] * abs(R1T[1] @ a) + h1[2] * abs(R1T[2] @ a)) \
                - (h2[0] * abs(R2T[0] @ a) + h2[1] * abs(R2T[1] @ a) + h2[2] * abs(R2T[2] @ a))
            if s > best:
                best = s
    return best
