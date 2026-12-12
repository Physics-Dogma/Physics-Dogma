"""Linear finite-element beam of a wing half: bending in two planes and torsion about the elastic axis.

Element: two nodes, five degrees of freedom per node ``[w, w', v, v', phi]``: ``w`` bending out of the chord
plane (along the section normal ``e_n``, up), ``v`` bending in the chord plane (along ``e_f``, forward),
``phi`` twist about the elastic axis (nose up). Euler-Bernoulli bending with cubic Hermite shape functions,
torsion with linear shape functions (Przemieniecki, Theory of Matrix Structural Analysis, 1968, ch. 5 and 11).
Section properties may vary along the span (taper); element matrices by 4-point Gauss quadrature of

    K = int EI_n N_w''^T N_w'' + EI_f N_v''^T N_v'' + GJ N_p'^T N_p' ds,
    M = int m (N_w^T N_w + N_v^T N_v) + I_a N_p^T N_p - m d (N_w^T N_p + N_p^T N_w) ds,

with ``m`` the mass per span, ``I_a`` the polar mass moment of inertia per span about the elastic axis and
``d`` the distance of the section's centre of mass behind the elastic axis (a nose-up twist lowers it:
its normal displacement is ``w - d phi``). Rotary inertia of bending and shear deformation are neglected
(slender beam). The root node is clamped.

:func:`exact_coupled_frequencies`: the exact natural frequencies of a uniform cantilever with bending-torsion
inertial coupling (the transcendental equation of the coupled ODEs, solved by the transfer matrix of the
first-order system; cf. Banerjee, J. Sound Vib. 129 (1989) 1-15), for the validation of the elements.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla

NDOF = 5  # per node: w, w', v, v', phi
_GAUSS_X, _GAUSS_W = np.polynomial.legendre.leggauss(4)


def hermite(xi: np.ndarray, L: float):
    """Cubic Hermite shape functions on [0, 1] of an element of length ``L``: values, first and second
    derivatives with respect to ``s`` (columns: w0, w0', w1, w1')."""
    xi = np.asarray(xi, float)
    N = np.stack([1 - 3 * xi**2 + 2 * xi**3, L * (xi - 2 * xi**2 + xi**3), 3 * xi**2 - 2 * xi**3,
                  L * (-xi**2 + xi**3)], -1)
    dN = np.stack([(-6 * xi + 6 * xi**2) / L, 1 - 4 * xi + 3 * xi**2, (6 * xi - 6 * xi**2) / L,
                   -2 * xi + 3 * xi**2], -1)
    d2N = np.stack([(-6 + 12 * xi) / L**2, (-4 + 6 * xi) / L, (6 - 12 * xi) / L**2, (-2 + 6 * xi) / L], -1)
    return N, dN, d2N


@dataclass
class BeamProps:
    """Section properties as functions of the span coordinate ``s`` [m] from the root (vectorised callables
    or constants): ``EI_n``, ``EI_f``, ``GJ`` [N m^2], ``m`` [kg/m], ``I_a`` [kg m] about the elastic axis,
    ``d`` [m] centre of mass behind the elastic axis."""

    EI_n: object
    EI_f: object
    GJ: object
    m: object
    I_a: object
    d: object

    def at(self, s: np.ndarray) -> dict:
        s = np.asarray(s, float)
        return {k: (np.asarray(f(s), float) if callable(f) else np.full_like(s, float(f)))
                for k, f in self.__dict__.items()}


class Beam:
    """Clamped beam of ``n_el`` elements along ``s`` from 0 to ``L`` (node ``s`` positions ``s_nodes``)."""

    def __init__(self, L: float, props: BeamProps, n_el: int = 20, s_nodes: np.ndarray | None = None,
                 point_masses: list | None = None) -> None:
        """``point_masses``: ``[(s, mass, d, I_a), ...]`` lumped at the nearest node (``d`` behind the elastic
        axis, ``I_a`` its own polar inertia about the axis through its centre)."""
        self.L = float(L)
        self.s = np.linspace(0.0, self.L, n_el + 1) if s_nodes is None else np.asarray(s_nodes, float)
        self.n_el = len(self.s) - 1
        self.props = props
        n = NDOF * (self.n_el + 1)
        K = np.zeros((n, n))
        M = np.zeros((n, n))
        for e in range(self.n_el):
            ke, me = self._element(self.s[e], self.s[e + 1])
            idx = np.arange(NDOF * e, NDOF * (e + 2))
            K[np.ix_(idx, idx)] += ke
            M[np.ix_(idx, idx)] += me
        for s0, mass, d, Ia in point_masses or []:
            k = int(np.argmin(np.abs(self.s - s0)))
            i = NDOF * k
            M[i, i] += mass
            M[i + 2, i + 2] += mass
            M[i, i + 4] -= mass * d
            M[i + 4, i] -= mass * d
            M[i + 4, i + 4] += Ia + mass * d * d
        self.K_full, self.M_full = K, M
        self.free = np.arange(NDOF, n)  # root node clamped
        self.K = K[np.ix_(self.free, self.free)]
        self.M = M[np.ix_(self.free, self.free)]

    @property
    def ndof(self) -> int:
        return len(self.free)

    def _element(self, s0: float, s1: float):
        L = s1 - s0
        xi = 0.5 * (_GAUSS_X + 1.0)
        wq = 0.5 * _GAUSS_W * L
        p = self.props.at(s0 + xi * L)
        N, dN, d2N = hermite(xi, L)
        Np = np.stack([1 - xi, xi], -1)
        dNp = np.stack([-np.ones_like(xi), np.ones_like(xi)], -1) / L
        iw = np.array([0, 1, 5, 6])      # w, w' of both nodes in the element vector
        iv = np.array([2, 3, 7, 8])
        ip = np.array([4, 9])
        ke = np.zeros((10, 10))
        me = np.zeros((10, 10))
        for g in range(len(xi)):
            ke[np.ix_(iw, iw)] += wq[g] * p["EI_n"][g] * np.outer(d2N[g], d2N[g])
            ke[np.ix_(iv, iv)] += wq[g] * p["EI_f"][g] * np.outer(d2N[g], d2N[g])
            ke[np.ix_(ip, ip)] += wq[g] * p["GJ"][g] * np.outer(dNp[g], dNp[g])
            me[np.ix_(iw, iw)] += wq[g] * p["m"][g] * np.outer(N[g], N[g])
            me[np.ix_(iv, iv)] += wq[g] * p["m"][g] * np.outer(N[g], N[g])
            me[np.ix_(ip, ip)] += wq[g] * p["I_a"][g] * np.outer(Np[g], Np[g])
            c = -wq[g] * p["m"][g] * p["d"][g] * np.outer(N[g], Np[g])
            me[np.ix_(iw, ip)] += c
            me[np.ix_(ip, iw)] += c.T
        return ke, me

    # ------------------------------------------------------------ analyses
    def modes(self, n: int | None = None):
        """Natural frequencies [rad/s] and mass-normalised mode shapes (free DOFs, columns)."""
        w2, V = sla.eigh(self.K, self.M)
        if n is not None:
            w2, V = w2[:n], V[:, :n]
        return np.sqrt(np.maximum(w2, 0.0)), V

    def full_vector(self, x_free: np.ndarray) -> np.ndarray:
        """Nodal DOF vector(s) including the clamped root (zeros)."""
        x_free = np.asarray(x_free, float)
        out = np.zeros((NDOF * (self.n_el + 1),) + x_free.shape[1:])
        out[self.free] = x_free
        return out

    def nodal(self, x_free: np.ndarray) -> np.ndarray:
        """(n_nodes, 5, ...) nodal values [w, w', v, v', phi]."""
        f = self.full_vector(x_free)
        return f.reshape((self.n_el + 1, NDOF) + f.shape[1:])

    def static(self, f_free: np.ndarray) -> np.ndarray:
        return np.linalg.solve(self.K, f_free)

    def distributed_load(self, qw=None, qv=None, mt=None) -> np.ndarray:
        """Consistent nodal load vector (free DOFs) of distributed loads per span: ``qw(s)`` along ``e_n``,
        ``qv(s)`` along ``e_f`` [N/m], ``mt(s)`` nose-up torque [N m/m] (callables or constants)."""
        n = NDOF * (self.n_el + 1)
        f = np.zeros(n)
        xi = 0.5 * (_GAUSS_X + 1.0)
        for e in range(self.n_el):
            s0, s1 = self.s[e], self.s[e + 1]
            L = s1 - s0
            sg = s0 + xi * L
            wq = 0.5 * _GAUSS_W * L
            N, _, _ = hermite(xi, L)
            Np = np.stack([1 - xi, xi], -1)
            fe = np.zeros(10)
            for fun, idx, shp in ((qw, [0, 1, 5, 6], N), (qv, [2, 3, 7, 8], N), (mt, [4, 9], Np)):
                if fun is None:
                    continue
                val = fun(sg) if callable(fun) else np.full_like(sg, float(fun))
                fe[idx] += (wq * val) @ shp
            f[NDOF * e:NDOF * (e + 2)] += fe
        return f[self.free]

    def root_moments(self, x_free: np.ndarray) -> tuple[float, float]:
        """Root bending moment and torque from the stiffness of the first element (mode-displacement:
        ``K_e x``), (flapwise bending moment, torque) [N m]."""
        f = self.full_vector(x_free)
        ke, _ = self._element(self.s[0], self.s[1])
        r = ke @ f[:2 * NDOF]
        return float(r[1]), float(r[4])  # reaction moment on the root w' DOF and the torque on phi


# ----------------------------------------------------------------------------------------------------------
# Analytic references
# ----------------------------------------------------------------------------------------------------------
BETA_L = (1.875104068711961, 4.694091132974175, 7.854757438237613, 10.99554073487547)


def cantilever_bending(EI: float, m: float, L: float, n: int = 3) -> np.ndarray:
    """Natural frequencies [rad/s] of a uniform Euler-Bernoulli cantilever (Blevins, Formulas for Natural
    Frequency and Mode Shape, 1979, table 8-1)."""
    return np.array([(b**2) * math.sqrt(EI / (m * L**4)) for b in BETA_L[:n]])


def cantilever_torsion(GJ: float, Ia: float, L: float, n: int = 2) -> np.ndarray:
    return np.array([(2 * k - 1) * math.pi / (2 * L) * math.sqrt(GJ / Ia) for k in range(1, n + 1)])


def exact_coupled_frequencies(EI: float, GJ: float, m: float, Ia: float, d: float, L: float,
                              w_max: float, n_scan: int = 4000) -> np.ndarray:
    """Exact natural frequencies [rad/s] below ``w_max`` of a uniform clamped-free beam with bending-torsion
    inertial coupling (centre of mass ``d`` behind the elastic axis):

        EI w'''' = w^2 (m w - m d phi),      GJ phi'' = -w^2 (I_a phi - m d w).

    First-order system ``y = [w, w', w'', w''', phi, phi']``, ``y(L) = exp(A L) y(0)``; with the root clamped
    (``w = w' = phi = 0``) the tip conditions ``w'' = w''' = phi' = 0`` give a 3x3 determinant in the three
    unknown root values, whose sign changes are bracketed on a frequency scan and refined by bisection."""

    def det(om: float) -> float:
        o2 = om * om
        A = np.zeros((6, 6))
        A[0, 1] = A[1, 2] = A[2, 3] = 1.0
        A[3, 0] = o2 * m / EI
        A[3, 4] = -o2 * m * d / EI
        A[4, 5] = 1.0
        A[5, 4] = -o2 * Ia / GJ
        A[5, 0] = o2 * m * d / GJ
        T = sla.expm(A * L)
        sub = T[np.ix_([2, 3, 5], [2, 3, 5])]
        # scale columns so the determinant stays O(1)
        sub = sub / np.maximum(np.linalg.norm(sub, axis=0), 1e-300)
        return float(np.linalg.det(sub))

    ws = np.linspace(1e-3 * w_max, w_max, n_scan)
    ds = np.array([det(w) for w in ws])
    out = []
    for i in range(len(ws) - 1):
        if ds[i] == 0.0 or ds[i] * ds[i + 1] < 0.0:
            a, b, fa = ws[i], ws[i + 1], ds[i]
            for _ in range(60):
                c = 0.5 * (a + b)
                fc = det(c)
                if fa * fc <= 0.0:
                    b = c
                else:
                    a, fa = c, fc
            out.append(0.5 * (a + b))
    return np.array(out)
