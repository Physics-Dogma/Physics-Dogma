"""Compiled (numba) speed path of :mod:`src.robot.dynamics`: CRBA + RNEA bias in one pass, Cholesky solve.

Written independently of the reference (transforms kept as the pair ``(E, r)`` instead of 6 x 6
matrices, spatial products expanded by hand), so the agreement checked by ``tests/test_dynamics.py``
(round-off) also cross-checks the two implementations. Without numba the same code runs as Python.
"""

from __future__ import annotations

import numpy as np

try:
    from numba import njit
except Exception:  # pragma: no cover - numba is a dependency of the project, the fallback keeps the module importable
    def njit(*a, **k):
        if len(a) == 1 and callable(a[0]):
            return a[0]
        return lambda f: f


def pack(tree) -> tuple:
    """Contiguous arrays of a :class:`~src.robot.dynamics.TreeModel` for the kernels."""
    gb = tree.base_R.T @ tree.gravity
    return (np.ascontiguousarray(tree.parent, np.int64), np.ascontiguousarray(tree.jtype, np.int64),
            np.ascontiguousarray(tree.axis, float), np.ascontiguousarray(tree.R_tree, float),
            np.ascontiguousarray(tree.p_tree, float), np.ascontiguousarray(tree.I6, float),
            np.ascontiguousarray(tree.armature, float), np.ascontiguousarray(gb, float))


@njit(cache=True)
def _cross(a, b, out):
    out[0] = a[1] * b[2] - a[2] * b[1]
    out[1] = a[2] * b[0] - a[0] * b[2]
    out[2] = a[0] * b[1] - a[1] * b[0]


@njit(cache=True)
def _joint(i, qi, jtype, axis, R_tree, p_tree, E, r):
    """E = (parent -> body rotation) = (R_tree Rot(axis, qi))^T, r = body origin in parent coordinates."""
    ax, ay, az = axis[i, 0], axis[i, 1], axis[i, 2]
    if jtype[i] == 0:
        c, s = np.cos(qi), np.sin(qi)
        C = 1.0 - c
        Rj = np.empty((3, 3))
        Rj[0, 0] = c + ax * ax * C
        Rj[0, 1] = ax * ay * C - az * s
        Rj[0, 2] = ax * az * C + ay * s
        Rj[1, 0] = ay * ax * C + az * s
        Rj[1, 1] = c + ay * ay * C
        Rj[1, 2] = ay * az * C - ax * s
        Rj[2, 0] = az * ax * C - ay * s
        Rj[2, 1] = az * ay * C + ax * s
        Rj[2, 2] = c + az * az * C
        for a in range(3):
            for b in range(3):
                acc = 0.0
                for k in range(3):
                    acc += R_tree[i, a, k] * Rj[k, b]
                E[b, a] = acc
            r[a] = p_tree[i, a]
    else:
        for a in range(3):
            for b in range(3):
                E[b, a] = R_tree[i, a, b]
            r[a] = p_tree[i, a] + (R_tree[i, a, 0] * ax + R_tree[i, a, 1] * ay + R_tree[i, a, 2] * az) * qi


@njit(cache=True)
def _xmot(E, r, m, out):
    """out = X m (motion): w' = E w, v' = E (v - r x w)."""
    t = np.empty(3)
    t[0] = m[3] - (r[1] * m[2] - r[2] * m[1])
    t[1] = m[4] - (r[2] * m[0] - r[0] * m[2])
    t[2] = m[5] - (r[0] * m[1] - r[1] * m[0])
    for a in range(3):
        out[a] = E[a, 0] * m[0] + E[a, 1] * m[1] + E[a, 2] * m[2]
        out[3 + a] = E[a, 0] * t[0] + E[a, 1] * t[1] + E[a, 2] * t[2]


@njit(cache=True)
def _xtforce_add(E, r, f, out):
    """out += X^T f (force from body to parent): f_p = E^T f, n_p = E^T n + r x f_p."""
    fp = np.empty(3)
    npar = np.empty(3)
    for a in range(3):
        fp[a] = E[0, a] * f[3] + E[1, a] * f[4] + E[2, a] * f[5]
        npar[a] = E[0, a] * f[0] + E[1, a] * f[1] + E[2, a] * f[2]
    out[0] += npar[0] + r[1] * fp[2] - r[2] * fp[1]
    out[1] += npar[1] + r[2] * fp[0] - r[0] * fp[2]
    out[2] += npar[2] + r[0] * fp[1] - r[1] * fp[0]
    for a in range(3):
        out[3 + a] += fp[a]


@njit(cache=True)
def _crm(v, u, out):
    """out = v x u (motion)."""
    w = v[:3]
    vl = v[3:]
    t1 = np.empty(3)
    t2 = np.empty(3)
    t3 = np.empty(3)
    _cross(w, u[:3], t1)
    _cross(w, u[3:], t2)
    _cross(vl, u[:3], t3)
    for a in range(3):
        out[a] = t1[a]
        out[3 + a] = t2[a] + t3[a]


@njit(cache=True)
def _crf(v, f, out):
    """out = v x* f (force): [w x n + v x f; w x f]."""
    w = v[:3]
    vl = v[3:]
    t1 = np.empty(3)
    t2 = np.empty(3)
    t3 = np.empty(3)
    _cross(w, f[:3], t1)
    _cross(vl, f[3:], t2)
    _cross(w, f[3:], t3)
    for a in range(3):
        out[a] = t1[a] + t2[a]
        out[3 + a] = t3[a]


@njit(cache=True)
def terms(q, qd, fext, parent, jtype, axis, R_tree, p_tree, I6, armature, g_base):
    """``H(q) + diag(armature)`` (CRBA) and ``h = C qd + g - sum J^T w`` (RNEA with zero ``qdd``)."""
    n = q.shape[0]
    E = np.empty((n, 3, 3))
    r = np.empty((n, 3))
    v = np.zeros((n, 6))
    a = np.zeros((n, 6))
    f = np.zeros((n, 6))
    a0 = np.zeros(6)
    for k in range(3):
        a0[3 + k] = -g_base[k]
    tmp = np.empty(6)
    tmp2 = np.empty(6)
    S = np.zeros((n, 6))
    for i in range(n):
        _joint(i, q[i], jtype, axis, R_tree, p_tree, E[i], r[i])
        for k in range(3):
            S[i, k + 3 * jtype[i]] = axis[i, k]
    # RNEA forward pass
    for i in range(n):
        p = parent[i]
        if p >= 0:
            _xmot(E[i], r[i], v[p], v[i])
            _xmot(E[i], r[i], a[p], a[i])
        else:
            for k in range(6):
                v[i, k] = 0.0
            _xmot(E[i], r[i], a0, a[i])
        for k in range(6):
            v[i, k] += S[i, k] * qd[i]
            tmp[k] = S[i, k] * qd[i]
        _crm(v[i], tmp, tmp2)
        for k in range(6):
            a[i, k] += tmp2[k]
        # f = I a + v x* (I v) - fext
        Iv = np.zeros(6)
        for k in range(6):
            acc_a = 0.0
            acc_v = 0.0
            for l in range(6):
                acc_a += I6[i, k, l] * a[i, l]
                acc_v += I6[i, k, l] * v[i, l]
            f[i, k] = acc_a - fext[i, k]
            Iv[k] = acc_v
        _crf(v[i], Iv, tmp2)
        for k in range(6):
            f[i, k] += tmp2[k]
    h = np.zeros(n)
    for i in range(n - 1, -1, -1):
        acc = 0.0
        for k in range(6):
            acc += S[i, k] * f[i, k]
        h[i] = acc
        p = parent[i]
        if p >= 0:
            _xtforce_add(E[i], r[i], f[i], f[p])
    # CRBA: composite inertias Ic_p += X^T Ic X
    Ic = I6.copy()
    X = np.zeros((6, 6))
    T = np.empty((6, 6))
    for i in range(n - 1, -1, -1):
        p = parent[i]
        if p < 0:
            continue
        Ei, ri = E[i], r[i]
        for aa in range(3):
            for bb in range(3):
                X[aa, bb] = Ei[aa, bb]
                X[3 + aa, 3 + bb] = Ei[aa, bb]
                X[aa, 3 + bb] = 0.0
        # lower-left block -E r~
        for aa in range(3):
            X[3 + aa, 0] = -(Ei[aa, 1] * ri[2] - Ei[aa, 2] * ri[1])
            X[3 + aa, 1] = -(Ei[aa, 2] * ri[0] - Ei[aa, 0] * ri[2])
            X[3 + aa, 2] = -(Ei[aa, 0] * ri[1] - Ei[aa, 1] * ri[0])
        for aa in range(6):
            for bb in range(6):
                acc = 0.0
                for k in range(6):
                    acc += Ic[i, aa, k] * X[k, bb]
                T[aa, bb] = acc
        for aa in range(6):
            for bb in range(6):
                acc = 0.0
                for k in range(6):
                    acc += X[k, aa] * T[k, bb]
                Ic[p, aa, bb] += acc
    H = np.zeros((n, n))
    F = np.empty(6)
    for i in range(n):
        for k in range(6):
            acc = 0.0
            for l in range(6):
                acc += Ic[i, k, l] * S[i, l]
            F[k] = acc
        acc = 0.0
        for k in range(6):
            acc += S[i, k] * F[k]
        H[i, i] = acc + armature[i]
        j = i
        while parent[j] >= 0:
            for k in range(6):
                tmp[k] = 0.0
            _xtforce_add(E[j], r[j], F, tmp)
            for k in range(6):
                F[k] = tmp[k]
            j = parent[j]
            acc = 0.0
            for k in range(6):
                acc += F[k] * S[j, k]
            H[i, j] = acc
            H[j, i] = acc
    return H, h


@njit(cache=True)
def chol_solve(A, b):
    """Solve ``A x = b`` for symmetric positive definite ``A`` (Cholesky, in a copy)."""
    n = A.shape[0]
    L = np.zeros((n, n))
    for j in range(n):
        s = A[j, j]
        for k in range(j):
            s -= L[j, k] * L[j, k]
        if s <= 0.0:
            raise ValueError("matrix not positive definite")
        L[j, j] = np.sqrt(s)
        for i in range(j + 1, n):
            s = A[i, j]
            for k in range(j):
                s -= L[i, k] * L[j, k]
            L[i, j] = s / L[j, j]
    y = np.empty(n)
    for i in range(n):
        s = b[i]
        for k in range(i):
            s -= L[i, k] * y[k]
        y[i] = s / L[i, i]
    x = np.empty(n)
    for i in range(n - 1, -1, -1):
        s = y[i]
        for k in range(i + 1, n):
            s -= L[k, i] * x[k]
        x[i] = s / L[i, i]
    return x


@njit(cache=True)
def body_poses(q, parent, jtype, axis, R_tree, p_tree, base_R, base_p):
    """World rotation (body -> world) and origin of every tree body."""
    n = q.shape[0]
    Rw = np.empty((n, 3, 3))
    pw = np.empty((n, 3))
    E = np.empty((3, 3))
    r = np.empty(3)
    for i in range(n):
        _joint(i, q[i], jtype, axis, R_tree, p_tree, E, r)
        p = parent[i]
        for a in range(3):
            acc = 0.0
            for k in range(3):
                Rp = base_R[a, k] if p < 0 else Rw[p, a, k]
                acc += Rp * r[k]
            pw[i, a] = acc + (base_p[a] if p < 0 else pw[p, a])
            for b in range(3):
                s = 0.0
                for k in range(3):
                    Rp = base_R[a, k] if p < 0 else Rw[p, a, k]
                    s += Rp * E[b, k]   # R_local = E^T
                Rw[i, a, b] = s
    return Rw, pw
