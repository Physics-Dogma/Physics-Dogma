"""Projected Gauss-Seidel for the one-step contact problem of the Moreau-Jean scheme (:mod:`src.robot.nonsmooth`).

Problem (velocity level, per step): find impulses ``P`` and post-step relative velocities ``u = G P + c`` with, for
every contact block ``(n, t1, t2)`` with friction coefficient ``mu``,

    0 <= P_n  _|_  u_n >= 0                              (Signorini with the Newton impact law in ``c``),
    |P_t| <= mu P_n,  u_t = -lambda P_t, lambda >= 0,   lambda (mu P_n - |P_t|) = 0   (Coulomb, maximal dissipation),

and for every scalar unilateral block (a joint limit) ``0 <= P _|_ u >= 0``. ``G = J W^-1 J^T`` is the Delassus
operator and ``c`` the relative velocity of the free (unconstrained) step plus the restitution term.

Block Gauss-Seidel (non-smooth contact dynamics, M. Jean, "The non-smooth contact dynamics method", Comput. Methods
Appl. Mech. Engrg. 177 (1999) 235-257; V. Acary and B. Brogliato, *Numerical Methods for Nonsmooth Dynamical
Systems*, Springer 2008, ch. 13): the blocks are visited in order; each is solved with the others held. The local
problem of a contact is solved by alternating its exact normal update (``P_n = max(0, P_n - u_n / G_nn)``) and its
exact tangential update, the disk-constrained problem ``(G_tt + lambda I) P_t = -b`` with ``|P_t| = mu P_n`` when the
unconstrained solution lies outside the disk (``lambda`` by bisection), whose solution satisfies ``u_t = -lambda P_t``
exactly, i.e. Coulomb's law with maximal dissipation on the friction disk (not a pyramid). No over-relaxation.

The same code runs as plain Python without numba (it is the reference; ``tests/test_nonsmooth.py`` compares both).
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
def _row(G, c, P, i):
    s = c[i]
    for j in range(P.shape[0]):
        s += G[i, j] * P[j]
    return s


@njit(cache=True)
def _disk(a11, a12, a21, a22, b1, b2, r):
    """``P_t`` minimising the local tangential problem on the disk ``|P_t| <= r``: the unconstrained solution of
    ``A P_t = -b`` if inside, else ``(A + lambda I) P_t = -b`` with ``|P_t| = r`` (bisection on ``lambda``)."""
    if r <= 0.0:
        return 0.0, 0.0
    det = a11 * a22 - a12 * a21
    if det > 1e-300:
        x1 = (-b1 * a22 + b2 * a12) / det
        x2 = (-a11 * b2 + a21 * b1) / det
        if x1 * x1 + x2 * x2 <= r * r:
            return x1, x2
    nb = np.sqrt(b1 * b1 + b2 * b2)
    na = np.sqrt(a11 * a11 + a12 * a12 + a21 * a21 + a22 * a22)
    lo, hi = 0.0, nb / r + na
    x1, x2 = 0.0, 0.0
    for _ in range(80):
        lam = 0.5 * (lo + hi)
        d11, d22 = a11 + lam, a22 + lam
        dt = d11 * d22 - a12 * a21
        x1 = (-b1 * d22 + b2 * a12) / dt
        x2 = (-d11 * b2 + a21 * b1) / dt
        if x1 * x1 + x2 * x2 > r * r:
            lo = lam
        else:
            hi = lam
        if hi - lo <= 1e-15 * (1.0 + hi):
            break
    s = r / max(np.sqrt(x1 * x1 + x2 * x2), 1e-300)
    return x1 * s, x2 * s


@njit(cache=True)
def pgs(G, c, bstart, bsize, mu, P, max_iter, tol, local_iter, hist, vtol=-1.0, vhist=None):
    """Block projected Gauss-Seidel. ``P`` (warm start) is updated in place; returns the number of sweeps. ``hist[k]``:
    largest impulse change of sweep ``k`` relative to the largest impulse; stops when it is below ``tol`` or (``vtol``
    > 0) when the velocity residual (:func:`velocity_residual`, the motion's error; redundant contacts can keep their
    impulse split drifting long after the motion has converged) is below ``vtol``; ``vhist[k]``: that residual."""
    nb = bstart.shape[0]
    it = 0
    for it in range(max_iter):
        dmax = 0.0
        for k in range(nb):
            i = bstart[k]
            if bsize[k] == 1:
                u = _row(G, c, P, i)
                p_new = P[i] - u / G[i, i]
                if p_new < 0.0:
                    p_new = 0.0
                dmax = max(dmax, abs(p_new - P[i]))
                P[i] = p_new
                continue
            p0n, p0a, p0b = P[i], P[i + 1], P[i + 2]
            for _ in range(local_iter):
                un = _row(G, c, P, i)
                pn = P[i] - un / G[i, i]
                if pn < 0.0:
                    pn = 0.0
                P[i] = pn
                ua = _row(G, c, P, i + 1)
                ub = _row(G, c, P, i + 2)
                a11, a12, a21, a22 = G[i + 1, i + 1], G[i + 1, i + 2], G[i + 2, i + 1], G[i + 2, i + 2]
                b1 = ua - a11 * P[i + 1] - a12 * P[i + 2]
                b2 = ub - a21 * P[i + 1] - a22 * P[i + 2]
                ta, tb = _disk(a11, a12, a21, a22, b1, b2, mu[k] * pn)
                P[i + 1] = ta
                P[i + 2] = tb
            dmax = max(dmax, abs(P[i] - p0n), abs(P[i + 1] - p0a), abs(P[i + 2] - p0b))
        scale = 0.0
        for j in range(P.shape[0]):
            scale = max(scale, abs(P[j]))
        rel = dmax / max(scale, 1e-300)
        hist[it] = rel
        if rel <= tol or scale == 0.0:
            if vhist is not None:
                vhist[it] = velocity_residual(G, c, bstart, bsize, mu, P)
            return it + 1
        if vtol > 0.0:
            vr = velocity_residual(G, c, bstart, bsize, mu, P)
            if vhist is not None:
                vhist[it] = vr
            if vr <= vtol:
                return it + 1
    return max_iter


def residual(G, c, bstart, bsize, mu, P) -> float:
    """Natural-map residual of the one-step problem, relative to the largest impulse: per block the change of one
    exact local projection step with unit-free scaling (normal ``P_n - max(0, P_n - u_n / G_nn)``, tangent
    ``P_t - proj_disk(mu P_n)(P_t - u_t / G_tt,max)``)."""
    u = G @ P + c
    err = 0.0
    for k in range(len(bstart)):
        i = bstart[k]
        if bsize[k] == 1:
            err = max(err, abs(P[i] - max(0.0, P[i] - u[i] / G[i, i])))
            continue
        err = max(err, abs(P[i] - max(0.0, P[i] - u[i] / G[i, i])))
        rho = 1.0 / max(np.linalg.eigvalsh(0.5 * (G[i + 1:i + 3, i + 1:i + 3] + G[i + 1:i + 3, i + 1:i + 3].T)).max(), 1e-300)
        y = P[i + 1:i + 3] - rho * u[i + 1:i + 3]
        r = mu[k] * P[i]
        ny = np.linalg.norm(y)
        if ny > r:
            y = y * (r / ny) if ny > 0 else y
        err = max(err, float(np.abs(P[i + 1:i + 3] - y).max()))
    return err / max(float(np.abs(P).max()), 1e-300)


# ----------------------------------------------------------------------------- semismooth Newton (Alart-Curnier)
@njit(cache=True)
def _ac(G, c, bstart, bsize, mu, P, rho, jac):
    """Alart-Curnier function ``Phi(P)`` of the one-step problem and (``jac``) a generalised Jacobian (P. Alart and
    A. Curnier, "A mixed formulation for frictional contact problems prone to Newton like solution methods", Comput.
    Methods Appl. Mech. Engrg. 92 (1991) 353-375; as ``fc3d_nonsmooth_Newton_AlartCurnier`` of Siconos):

        Phi_n = P_n - max(0, P_n - rho u_n),   Phi_t = P_t - proj_{disk(mu max(0, P_n - rho u_n))}(P_t - rho u_t),

    ``u = G P + c``; ``Phi = 0`` exactly at a solution (Signorini and Coulomb with maximal dissipation)."""
    m = P.shape[0]
    u = G @ P + c
    Phi = np.zeros(m)
    Jf = np.zeros((m, m))
    for k in range(bstart.shape[0]):
        i = bstart[k]
        r = rho[k]
        xn = P[i] - r * u[i]
        if xn > 0.0:
            Phi[i] = r * u[i]
            if jac:
                Jf[i] = r * G[i]
        else:
            Phi[i] = P[i]
            if jac:
                Jf[i, i] = 1.0
        if bsize[k] == 1:
            continue
        xi = mu[k] * max(xn, 0.0)
        y0 = P[i + 1] - r * u[i + 1]
        y1 = P[i + 2] - r * u[i + 2]
        ny = np.sqrt(y0 * y0 + y1 * y1)
        if ny <= xi:      # stick (or both zero)
            Phi[i + 1] = r * u[i + 1]
            Phi[i + 2] = r * u[i + 2]
            if jac:
                Jf[i + 1] = r * G[i + 1]
                Jf[i + 2] = r * G[i + 2]
        else:
            yh0, yh1 = y0 / ny, y1 / ny
            Phi[i + 1] = P[i + 1] - xi * yh0
            Phi[i + 2] = P[i + 2] - xi * yh1
            if jac:
                dy0 = -r * G[i + 1]
                dy1 = -r * G[i + 2]
                dy0[i + 1] += 1.0
                dy1[i + 2] += 1.0
                dxi = np.zeros(m)
                if xn > 0.0:
                    dxi = mu[k] * (-r * G[i])
                    dxi[i] += mu[k]
                f = xi / ny
                # -(xi/|y|) (I - yh yh^T) dy - yh dxi^T, plus the identity of the P_t rows
                p00, p01, p11 = 1.0 - yh0 * yh0, -yh0 * yh1, 1.0 - yh1 * yh1
                Jf[i + 1] = -f * (p00 * dy0 + p01 * dy1) - yh0 * dxi
                Jf[i + 2] = -f * (p01 * dy0 + p11 * dy1) - yh1 * dxi
                Jf[i + 1, i + 1] += 1.0
                Jf[i + 2, i + 2] += 1.0
    return Phi, Jf


@njit(cache=True)
def velocity_residual(G, c, bstart, bsize, mu, P):
    """Largest violation of the one-step laws in velocity units: ``|Phi_k| / rho_k`` of the Alart-Curnier function with
    ``rho_k = 1 / G_nn`` (the velocity error a contact would need to be corrected by) [m/s or rad/s]."""
    nb = bstart.shape[0]
    rho = np.empty(nb)
    for k in range(nb):
        rho[k] = 1.0 / G[bstart[k], bstart[k]]
    Phi, _ = _ac(G, c, bstart, bsize, mu, P, rho, False)
    out = 0.0
    for k in range(nb):
        i = bstart[k]
        for j in range(bsize[k]):
            out = max(out, abs(Phi[i + j]) / rho[k])
    return out


@njit(cache=True)
def newton_ac(G, c, bstart, bsize, mu, P0, tol, max_iter):
    """Semismooth Newton on the Alart-Curnier function with an Armijo line search on ``|Phi|^2 / 2`` (least-squares
    steps where the generalised Jacobian is singular: redundant contacts). Returns ``(P, iterations, residual)``, the
    residual in velocity units (:func:`velocity_residual`)."""
    nb = bstart.shape[0]
    rho = np.empty(nb)
    for k in range(nb):
        rho[k] = 1.0 / G[bstart[k], bstart[k]]
    P = P0.copy()
    Phi, Jf = _ac(G, c, bstart, bsize, mu, P, rho, True)
    f = 0.5 * (Phi @ Phi)
    it = 0
    for it in range(1, max_iter + 1):
        if velocity_residual(G, c, bstart, bsize, mu, P) <= tol:
            return P, it - 1, velocity_residual(G, c, bstart, bsize, mu, P)
        d = np.linalg.lstsq(Jf, -Phi, 1e-12)[0]
        a = 1.0
        Pn, Phin, Jn, fn = P, Phi, Jf, f
        while a > 1e-12:
            Pn = P + a * d
            Phin, Jn = _ac(G, c, bstart, bsize, mu, Pn, rho, True)
            fn = 0.5 * (Phin @ Phin)
            if fn <= (1.0 - 1e-4 * a) * f:
                break
            a *= 0.5
        if a <= 1e-12:
            break
        P, Phi, Jf, f = Pn, Phin, Jn, fn
    return P, it, velocity_residual(G, c, bstart, bsize, mu, P)
