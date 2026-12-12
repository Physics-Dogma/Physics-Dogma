"""Compiled (numba) speed path of :mod:`src.robot.floating_base`: floating-base CRBA + RNEA bias in one pass.

Built on the hand-expanded spatial products of :mod:`src.robot.dynamics_kernels` (transforms kept as the pair
``(E, r)``), independently of the 6 x 6 matrix reference, so the agreement checked by ``tests/test_floating_base.py``
(round-off) also cross-checks the two implementations. Without numba the same code runs as Python.
"""

from __future__ import annotations

import numpy as np

from .dynamics_kernels import _crf, _crm, _joint, _xmot, _xtforce_add, njit


@njit(cache=True)
def _xt_I_x_add(E, r, Ic, out):
    """out += X^T Ic X with X = [[E, 0], [-E r~, E]]."""
    X = np.zeros((6, 6))
    for aa in range(3):
        for bb in range(3):
            X[aa, bb] = E[aa, bb]
            X[3 + aa, 3 + bb] = E[aa, bb]
    for aa in range(3):
        X[3 + aa, 0] = -(E[aa, 1] * r[2] - E[aa, 2] * r[1])
        X[3 + aa, 1] = -(E[aa, 2] * r[0] - E[aa, 0] * r[2])
        X[3 + aa, 2] = -(E[aa, 0] * r[1] - E[aa, 1] * r[0])
    T = np.empty((6, 6))
    for aa in range(6):
        for bb in range(6):
            acc = 0.0
            for k in range(6):
                acc += Ic[aa, k] * X[k, bb]
            T[aa, bb] = acc
    for aa in range(6):
        for bb in range(6):
            acc = 0.0
            for k in range(6):
                acc += X[k, aa] * T[k, bb]
            out[aa, bb] += acc


@njit(cache=True)
def fb_terms(q, qd, V0, fext, fbase, parent, jtype, axis, R_tree, p_tree, I6, I0, armature, g_base):
    """Floating tree: ``M`` (6+n, armature on the joint diagonal) and ``h = C nu + g - J^T w`` (RNEA with zero base
    and joint accelerations), base rows first. ``V0``: base twist (base coordinates), ``g_base``: gravity in base
    coordinates, ``fbase``: spatial force on the base body."""
    n = q.shape[0]
    E = np.empty((n, 3, 3))
    r = np.empty((n, 3))
    S = np.zeros((n, 6))
    for i in range(n):
        _joint(i, q[i], jtype, axis, R_tree, p_tree, E[i], r[i])
        for k in range(3):
            S[i, k + 3 * jtype[i]] = axis[i, k]
    v = np.zeros((n, 6))
    a = np.zeros((n, 6))
    f = np.zeros((n, 6))
    a0 = np.zeros(6)
    for k in range(3):
        a0[3 + k] = -g_base[k]
    tmp = np.empty(6)
    tmp2 = np.empty(6)
    Iv = np.empty(6)
    for i in range(n):
        p = parent[i]
        if p >= 0:
            _xmot(E[i], r[i], v[p], v[i])
            _xmot(E[i], r[i], a[p], a[i])
        else:
            _xmot(E[i], r[i], V0, v[i])
            _xmot(E[i], r[i], a0, a[i])
        for k in range(6):
            v[i, k] += S[i, k] * qd[i]
            tmp[k] = S[i, k] * qd[i]
        _crm(v[i], tmp, tmp2)
        for k in range(6):
            a[i, k] += tmp2[k]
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
    # base body
    f0 = np.zeros(6)
    for k in range(6):
        acc_a = 0.0
        acc_v = 0.0
        for l in range(6):
            acc_a += I0[k, l] * a0[l]
            acc_v += I0[k, l] * V0[l]
        f0[k] = acc_a - fbase[k]
        Iv[k] = acc_v
    _crf(V0, Iv, tmp2)
    for k in range(6):
        f0[k] += tmp2[k]
    N = 6 + n
    h = np.zeros(N)
    for i in range(n - 1, -1, -1):
        acc = 0.0
        for k in range(6):
            acc += S[i, k] * f[i, k]
        h[6 + i] = acc
        p = parent[i]
        if p >= 0:
            _xtforce_add(E[i], r[i], f[i], f[p])
        else:
            _xtforce_add(E[i], r[i], f[i], f0)
    for k in range(6):
        h[k] = f0[k]
    # CRBA with the base as a 6-DOF joint
    Ic = I6.copy()
    Ic0 = I0.copy()
    for i in range(n - 1, -1, -1):
        p = parent[i]
        if p >= 0:
            _xt_I_x_add(E[i], r[i], Ic[i], Ic[p])
        else:
            _xt_I_x_add(E[i], r[i], Ic[i], Ic0)
    H = np.zeros((N, N))
    for aa in range(6):
        for bb in range(6):
            H[aa, bb] = 0.5 * (Ic0[aa, bb] + Ic0[bb, aa])   # symmetric exactly (round-off of X^T I X)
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
        H[6 + i, 6 + i] = acc + armature[i]
        j = i
        while True:
            for k in range(6):
                tmp[k] = 0.0
            _xtforce_add(E[j], r[j], F, tmp)
            for k in range(6):
                F[k] = tmp[k]
            j = parent[j]
            if j < 0:
                for k in range(6):
                    H[k, 6 + i] = F[k]
                    H[6 + i, k] = F[k]
                break
            acc = 0.0
            for k in range(6):
                acc += F[k] * S[j, k]
            H[6 + i, 6 + j] = acc
            H[6 + j, 6 + i] = acc
    return H, h
