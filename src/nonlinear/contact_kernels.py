"""Compiled (Numba) point kernel of :class:`~src.nonlinear.face_contact.FaceContact`.

One call evaluates the penalty traction with the rounded-edge window and the regularised Coulomb
friction of every quadrature point against one rigid face, and accumulates the nodal forces, the
element tangents, the energy and the per-face totals; the formulas are those of
:meth:`FaceContact._traction` (see the module docstring of :mod:`src.nonlinear.face_contact`). The
NumPy version stays the reference and the fallback when Numba is not installed.
"""

from __future__ import annotations

import numpy as np

try:
    from numba import njit

    HAVE_NUMBA = True
except ImportError:  # pragma: no cover - the NumPy path is used
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        return (lambda f: f) if not args or not callable(args[0]) else args[0]


@njit(cache=True, inline="always")
def _window(xi, a, b):
    """``φ(ξ; a, b)`` and its first two derivatives (:func:`~src.nonlinear.face_contact.edge_window`)."""
    if not np.isfinite(a):
        return 1.0, 0.0, 0.0
    if b <= 0.0:
        return (1.0 if abs(xi) <= a else 0.0), 0.0, 0.0
    s = (a - abs(xi)) / b
    sc = min(max(s, 0.0), 1.0)
    S = sc**3 * (10.0 - 15.0 * sc + 6.0 * sc * sc)
    if s <= 0.0 or s >= 1.0:
        return S, 0.0, 0.0
    dS = 30.0 * sc * sc * (sc - 1.0) ** 2
    d2S = 60.0 * sc * (2.0 * sc - 1.0) * (sc - 1.0)
    sg = 1.0 if xi > 0.0 else (-1.0 if xi < 0.0 else 0.0)
    return S, -sg * dS / b, d2S / (b * b)


@njit(cache=True)
def quadrature_points(N, X, u, tris):
    """Deformed positions (F, Q, 3) of the quadrature points of the tri6 faces ``tris`` (F, 6) (local node
    ids), shape functions ``N`` (Q, 6), reference coordinates ``X`` and displacements ``u`` (n_loc, 3)."""
    F = tris.shape[0]
    Q = N.shape[0]
    xq = np.zeros((F, Q, 3))
    for fi in range(F):
        for a in range(6):
            j = tris[fi, a]
            x0 = X[j, 0] + u[j, 0]
            x1 = X[j, 1] + u[j, 1]
            x2 = X[j, 2] + u[j, 2]
            for q in range(Q):
                Nqa = N[q, a]
                xq[fi, q, 0] += Nqa * x0
                xq[fi, q, 1] += Nqa * x1
                xq[fi, q, 2] += Nqa * x2
    return xq


@njit(cache=True)
def face_points(xq, dA, N, c, R, half0, half1, band, finite, depth, eps, epst, mu, slip_tol, anchor,
                tangent, f, Kf, active, state, tT, h, tau_t, gap0, sprev, v_impact):
    """Accumulate the contact of the points ``xq`` (F, Q, 3) with one rigid face (centre ``c``, axes the
    columns of ``R``: e1, e2, inward normal n) into ``f`` (F, 6, 3), ``Kf`` (F, 6, 3, 6, 3) if ``tangent``,
    ``active`` (F,) bool; write ``state`` (F, Q) (0 off, 1 stick, 2 slip) and the friction traction
    ``tT`` (F, Q, 3). ``anchor`` (F, Q, 3): friction anchors in face coordinates.

    Tangential damping uses the committed friction spring and the substep duration.
    The normal traction is the elastic penalty pressure.

    Returns the frictionless penalty energy, the total force (3,), the active and slipping point counts,
    the largest penetration, and (``h > 0``, else zeros / inf) the summed normal penalty stiffness
    ``Σ ε_N w dA`` of the active points, the number of active points with ``|δ̇| > v_impact`` and the
    smallest predicted time to contact ``g / δ̇`` of the points in front of the face (inside its extents)
    approaching faster than ``v_impact``."""
    F, Q = dA.shape
    e1 = R[:, 0]
    e2 = R[:, 1]
    n = R[:, 2]
    use_grad = finite and band > 0.0
    damp = h > 0.0
    tfac = 1.0 + (tau_t / h if damp else 0.0)
    energy = 0.0
    ftot = np.zeros(3)
    n_act = 0
    n_slip = 0
    max_pen = 0.0
    k_n = 0.0
    n_imp = 0
    t_hit = np.inf
    tau = np.zeros(3)
    D = np.zeros((3, 3))
    gw = np.zeros(3)
    dpc = np.zeros(3)
    for fi in range(F):
        for q in range(Q):
            state[fi, q] = 0
            tT[fi, q, 0] = 0.0
            tT[fi, q, 1] = 0.0
            tT[fi, q, 2] = 0.0
            d0 = xq[fi, q, 0] - c[0]
            d1 = xq[fi, q, 1] - c[1]
            d2 = xq[fi, q, 2] - c[2]
            g = d0 * n[0] + d1 * n[1] + d2 * n[2]
            if damp and g >= 0.0:  # in front of the face: approaching fast enough?
                gd = (gap0[fi, q] - g) / h
                if gd > v_impact:
                    inside = True
                    if finite:
                        wa = _window(d0 * e1[0] + d1 * e1[1] + d2 * e1[2], half0, band)[0]
                        wb = _window(d0 * e2[0] + d1 * e2[1] + d2 * e2[2], half1, band)[0]
                        inside = wa * wb > 0.0
                    if inside and g / gd < t_hit:
                        t_hit = g / gd
            if not (g < 0.0 and g > -depth):
                continue
            if finite:
                w1, dw1, d2w1 = _window(d0 * e1[0] + d1 * e1[1] + d2 * e1[2], half0, band)
                w2, dw2, d2w2 = _window(d0 * e2[0] + d1 * e2[1] + d2 * e2[2], half1, band)
            else:
                w1, dw1, d2w1, w2, dw2, d2w2 = 1.0, 0.0, 0.0, 1.0, 0.0, 0.0
            w = w1 * w2
            if w <= 0.0:
                continue
            p = -eps * g
            q2 = p * p / (2.0 * eps)
            for i in range(3):
                gw[i] = (dw1 * w2 * e1[i] + w1 * dw2 * e2[i]) if use_grad else 0.0
                tau[i] = p * w * n[i] - q2 * gw[i]
                dpc[i] = -eps * w * n[i] + p * gw[i]  # ∂(p w)/∂x
            if tangent:
                for i in range(3):
                    for k in range(3):
                        D[i, k] = -eps * w * n[i] * n[k]
                        if use_grad:
                            H = (d2w1 * w2 * e1[i] * e1[k] + w1 * d2w2 * e2[i] * e2[k]
                                 + dw1 * dw2 * (e1[i] * e2[k] + e2[i] * e1[k]))
                            D[i, k] += p * (n[i] * gw[k] + gw[i] * n[k]) - q2 * H
            if damp:
                gd = (gap0[fi, q] - g) / h
                k_n += eps * w * dA[fi, q]
                if abs(gd) > v_impact:
                    n_imp += 1
            st = 1
            if mu > 0.0:
                # anchor in the world: a = c + R a_loc; s = P_T (x - a), t_tr = -ε_T (s + τ_T ṡ)
                ax = c[0] + R[0, 0] * anchor[fi, q, 0] + R[0, 1] * anchor[fi, q, 1] + R[0, 2] * anchor[fi, q, 2]
                ay = c[1] + R[1, 0] * anchor[fi, q, 0] + R[1, 1] * anchor[fi, q, 1] + R[1, 2] * anchor[fi, q, 2]
                az = c[2] + R[2, 0] * anchor[fi, q, 0] + R[2, 1] * anchor[fi, q, 1] + R[2, 2] * anchor[fi, q, 2]
                r0 = xq[fi, q, 0] - ax
                r1 = xq[fi, q, 1] - ay
                r2 = xq[fi, q, 2] - az
                rn = r0 * n[0] + r1 * n[1] + r2 * n[2]
                s0 = r0 - rn * n[0]
                s1 = r1 - rn * n[1]
                s2 = r2 - rn * n[2]
                if damp and tau_t > 0.0:  # s_prev = R sprev (face coordinates at the commit)
                    sp0 = R[0, 0] * sprev[fi, q, 0] + R[0, 1] * sprev[fi, q, 1] + R[0, 2] * sprev[fi, q, 2]
                    sp1 = R[1, 0] * sprev[fi, q, 0] + R[1, 1] * sprev[fi, q, 1] + R[1, 2] * sprev[fi, q, 2]
                    sp2 = R[2, 0] * sprev[fi, q, 0] + R[2, 1] * sprev[fi, q, 1] + R[2, 2] * sprev[fi, q, 2]
                    t0 = -epst * (s0 + tau_t * (s0 - sp0) / h)
                    t1 = -epst * (s1 + tau_t * (s1 - sp1) / h)
                    t2 = -epst * (s2 + tau_t * (s2 - sp2) / h)
                else:
                    t0 = -epst * s0
                    t1 = -epst * s1
                    t2 = -epst * s2
                nt = np.sqrt(t0 * t0 + t1 * t1 + t2 * t2)
                pc = p * w
                slip = nt > mu * pc * (1.0 + slip_tol)
                if nt > 0.0:
                    ev0, ev1, ev2 = t0 / nt, t1 / nt, t2 / nt
                else:
                    ev0, ev1, ev2 = 0.0, 0.0, 0.0
                if slip:
                    st = 2
                    tT[fi, q, 0] = mu * pc * ev0
                    tT[fi, q, 1] = mu * pc * ev1
                    tT[fi, q, 2] = mu * pc * ev2
                else:
                    tT[fi, q, 0] = t0
                    tT[fi, q, 1] = t1
                    tT[fi, q, 2] = t2
                tau[0] += tT[fi, q, 0]
                tau[1] += tT[fi, q, 1]
                tau[2] += tT[fi, q, 2]
                if tangent:
                    ev = (ev0, ev1, ev2)
                    fac = mu * pc * epst * tfac / nt if nt > 0.0 else 0.0
                    for i in range(3):
                        for k in range(3):
                            PT = (1.0 if i == k else 0.0) - n[i] * n[k]
                            if slip:
                                D[i, k] += -fac * (PT - ev[i] * ev[k]) + mu * ev[i] * dpc[k]
                            else:
                                D[i, k] += -epst * tfac * PT
            state[fi, q] = st
            n_act += 1
            if st == 2:
                n_slip += 1
            if -g > max_pen:
                max_pen = -g
            wq = dA[fi, q]
            energy += 0.5 * eps * wq * w * g * g
            active[fi] = True
            for i in range(3):
                ftot[i] += wq * tau[i]
            for a in range(6):
                Na = N[q, a] * wq
                for i in range(3):
                    f[fi, a, i] += Na * tau[i]
                if tangent:
                    for b in range(6):
                        Nab = Na * N[q, b]
                        for i in range(3):
                            for k in range(3):
                                Kf[fi, a, i, b, k] += Nab * D[i, k]
    return energy, ftot, n_act, n_slip, max_pen, k_n, n_imp, t_hit
