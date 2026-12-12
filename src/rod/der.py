"""Discrete elastic rod: kinematics and elastic energies with exact gradients and Hessians (Python reference).

Discretisation (Bergou, Wardetzky, Robinson, Audoly, Grinspun, "Discrete elastic rods", ACM TOG 27(3), 2008;
Bergou, Audoly, Vouga, Wardetzky, Grinspun, "Discrete viscous threads", ACM TOG 29(4), 2010; notation and the
gradient / Hessian formulas of Jawed, Novelia, Reis, "A primer on the kinematics of discrete elastic rods",
Springer 2018): a rod of ``n`` edges has ``n + 1`` nodes ``x_i`` and one twist angle ``theta_j`` per edge, stored as

    q = [x_0, theta_0, x_1, theta_1, ..., x_{n-1}, theta_{n-1}, x_n]     (size 4 n + 3).

Each edge carries a reference frame ``(d1, d2, t)`` that is moved by time-parallel transport from the previous
configuration (Bergou 2010, Sec. 4.2) and the material frame ``m1 = cos(theta) d1 + sin(theta) d2``,
``m2 = -sin(theta) d1 + cos(theta) d2``. At an interior node ``i`` (between edges ``i - 1`` and ``i``):

* curvature binormal ``kb = 2 t_{i-1} x t_i / (1 + t_{i-1} . t_i)``;
* material curvatures ``kappa1 = 1/2 kb . (m2_{i-1} + m2_i)``, ``kappa2 = -1/2 kb . (m1_{i-1} + m1_i)``;
* twist ``m = theta_i - theta_{i-1} + ref_twist_i`` (``ref_twist`` the signed angle between the transported reference
  director of edge ``i - 1`` and that of edge ``i``).

Energies (isotropic circular section, Voronoi length ``l_i = (|e_{i-1}| + |e_i|) / 2`` of the rest configuration):

    E_s = 1/2 EA (|e_j| / |ebar_j| - 1)^2 |ebar_j|                              (stretching, per edge)
    E_b = 1/2 EI / l_i ((kappa1 - kbar1)^2 + (kappa2 - kbar2)^2)               (bending, natural curvature kbar)
    E_t = 1/2 GJ / l_i (m - mbar)^2                                            (twisting, natural twist mbar)

The discrete curvatures are integrated quantities (curvature times ``l_i``). Gradients and Hessians are those of
Jawed et al. 2018 (``gradEb_hessEb``, ``gradEt_hessEt``, ``gradEs_hessEs`` of their open code), checked here against
finite differences (``tests/test_rod_der.py``).
"""

from __future__ import annotations

import numpy as np

EPS_PT = 1e-14


def cross_mat(a) -> np.ndarray:
    return np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])


def parallel_transport(u, t1, t2) -> np.ndarray:
    """Transport ``u`` from the unit tangent ``t1`` to ``t2`` (rotation about ``t1 x t2``)."""
    b = np.cross(t1, t2)
    nb = np.linalg.norm(b)
    if nb < EPS_PT:
        return np.array(u, float)
    b = b / nb
    n1 = np.cross(t1, b)
    n2 = np.cross(t2, b)
    return np.dot(u, t1) * t2 + np.dot(u, n1) * n2 + np.dot(u, b) * b


def signed_angle(u, v, n) -> float:
    """Angle from ``u`` to ``v`` about the axis ``n`` (in (-pi, pi])."""
    w = np.cross(u, v)
    a = float(np.arctan2(np.linalg.norm(w), np.dot(u, v)))
    return -a if np.dot(n, w) < 0.0 else a


def rotate_axis_angle(v, z, theta) -> np.ndarray:
    """Rotate ``v`` about the unit axis ``z`` by ``theta`` (Rodrigues)."""
    if theta == 0.0:
        return np.array(v, float)
    c, s = np.cos(theta), np.sin(theta)
    return c * v + s * np.cross(z, v) + np.dot(z, v) * (1.0 - c) * z


# ------------------------------------------------------------------------------------------------ one rod
def positions(q) -> np.ndarray:
    n_nodes = (len(q) + 1) // 4
    return np.stack([q[4 * i:4 * i + 3] for i in range(n_nodes)])


def thetas(q) -> np.ndarray:
    n_e = (len(q) - 3) // 4
    return np.array([q[4 * j + 3] for j in range(n_e)])


def tangents(x) -> np.ndarray:
    e = x[1:] - x[:-1]
    return e / np.linalg.norm(e, axis=1)[:, None]


def transport_frames(d1_old, t_old, t_new) -> np.ndarray:
    """Time-parallel transport of the reference directors ``d1`` from the old tangents to the new ones; re-orthonormalised."""
    out = np.empty_like(d1_old)
    for j in range(len(d1_old)):
        d = parallel_transport(d1_old[j], t_old[j], t_new[j])
        d = d - np.dot(d, t_new[j]) * t_new[j]
        out[j] = d / np.linalg.norm(d)
    return out


def reference_twist(d1, t, ref_old) -> np.ndarray:
    """Reference twist at the interior nodes (index 0 unused), continued from ``ref_old`` (no jump by 2 pi)."""
    n_e = len(d1)
    out = np.zeros(n_e)
    for i in range(1, n_e):
        u = parallel_transport(d1[i - 1], t[i - 1], t[i])
        u = rotate_axis_angle(u, t[i], ref_old[i])
        out[i] = ref_old[i] + signed_angle(u, d1[i], t[i])
    return out


def material_frames(d1, t, theta):
    d2 = np.cross(t, d1)
    c, s = np.cos(theta)[:, None], np.sin(theta)[:, None]
    return c * d1 + s * d2, -s * d1 + c * d2


def curvatures(x, m1, m2) -> np.ndarray:
    """(n_e, 2) material curvatures at the interior nodes (row 0 unused)."""
    t = tangents(x)
    out = np.zeros((len(t), 2))
    for i in range(1, len(t)):
        kb = 2.0 * np.cross(t[i - 1], t[i]) / (1.0 + np.dot(t[i - 1], t[i]))
        out[i, 0] = 0.5 * np.dot(kb, m2[i - 1] + m2[i])
        out[i, 1] = -0.5 * np.dot(kb, m1[i - 1] + m1[i])
    return out


# ------------------------------------------------------------------------------------------------ stencils
def grad_hess_stretch(x0, x1, l_bar, EA):
    """Stretching energy of one edge: gradient (6,) and Hessian (6, 6) in (x0, x1)."""
    e = x1 - x0
    L = np.linalg.norm(e)
    t = e / L
    eps = L / l_bar - 1.0
    g1 = EA * eps * t
    H11 = EA * (np.outer(t, t) / l_bar + eps / L * (np.eye(3) - np.outer(t, t)))
    G = np.concatenate([-g1, g1])
    H = np.block([[H11, -H11], [-H11, H11]])
    return G, H, 0.5 * EA * eps * eps * l_bar


def grad_hess_bend(x0, x1, x2, m1e, m2e, m1f, m2f, kbar, l_i, EI):
    """Bending energy at the node ``x1`` (edges e = x1 - x0, f = x2 - x1): gradient (11,) and Hessian (11, 11) in
    (x0, theta_e, x1, theta_f, x2); Jawed et al. 2018, ``gradEb_hessEb``."""
    I3 = np.eye(3)
    ee, ef = x1 - x0, x2 - x1
    ne, nf = np.linalg.norm(ee), np.linalg.norm(ef)
    te, tf = ee / ne, ef / nf
    chi = 1.0 + np.dot(te, tf)
    tt = (te + tf) / chi
    d1t = (m1e + m1f) / chi
    d2t = (m2e + m2f) / chi
    kb = 2.0 * np.cross(te, tf) / chi
    k1 = 0.5 * np.dot(kb, m2e + m2f)
    k2 = -0.5 * np.dot(kb, m1e + m1f)

    Dk1De = (-k1 * tt + np.cross(tf, d2t)) / ne
    Dk1Df = (-k1 * tt - np.cross(te, d2t)) / nf
    Dk2De = (-k2 * tt - np.cross(tf, d1t)) / ne
    Dk2Df = (-k2 * tt + np.cross(te, d1t)) / nf
    gk1 = np.zeros(11)
    gk2 = np.zeros(11)
    gk1[0:3], gk1[4:7], gk1[8:11] = -Dk1De, Dk1De - Dk1Df, Dk1Df
    gk2[0:3], gk2[4:7], gk2[8:11] = -Dk2De, Dk2De - Dk2Df, Dk2Df
    gk1[3], gk1[7] = -0.5 * np.dot(kb, m1e), -0.5 * np.dot(kb, m1f)
    gk2[3], gk2[7] = -0.5 * np.dot(kb, m2e), -0.5 * np.dot(kb, m2f)

    ne2, nf2 = ne * ne, nf * nf
    tt_o_tt = np.outer(tt, tt)
    # kappa1
    a = np.outer(np.cross(tf, d2t), tt)
    b = np.outer(kb, m2e)
    D2k1De2 = (2 * k1 * tt_o_tt - a - a.T) / ne2 - k1 / (chi * ne2) * (I3 - np.outer(te, te)) + (b + b.T) / (4 * ne2)
    c = np.outer(np.cross(te, d2t), tt)
    d = np.outer(kb, m2f)
    D2k1Df2 = (2 * k1 * tt_o_tt + c + c.T) / nf2 - k1 / (chi * nf2) * (I3 - np.outer(tf, tf)) + (d + d.T) / (4 * nf2)
    D2k1DeDf = -k1 / (chi * ne * nf) * (I3 + np.outer(te, tf)) + (2 * k1 * tt_o_tt - a + c.T - cross_mat(d2t)) / (ne * nf)
    D2k1DfDe = D2k1DeDf.T
    # kappa2
    a2 = np.outer(np.cross(tf, d1t), tt)
    b2 = np.outer(kb, m1e)
    D2k2De2 = (2 * k2 * tt_o_tt + a2 + a2.T) / ne2 - k2 / (chi * ne2) * (I3 - np.outer(te, te)) - (b2 + b2.T) / (4 * ne2)
    c2 = np.outer(np.cross(te, d1t), tt)
    d2 = np.outer(kb, m1f)
    D2k2Df2 = (2 * k2 * tt_o_tt - c2 - c2.T) / nf2 - k2 / (chi * nf2) * (I3 - np.outer(tf, tf)) - (d2 + d2.T) / (4 * nf2)
    D2k2DeDf = -k2 / (chi * ne * nf) * (I3 + np.outer(te, tf)) + (2 * k2 * tt_o_tt + a2 - c2.T + cross_mat(d1t)) / (ne * nf)
    D2k2DfDe = D2k2DeDf.T

    D2k1Dthe2 = -0.5 * np.dot(kb, m2e)
    D2k1Dthf2 = -0.5 * np.dot(kb, m2f)
    D2k2Dthe2 = 0.5 * np.dot(kb, m1e)
    D2k2Dthf2 = 0.5 * np.dot(kb, m1f)
    D2k1DeDthe = (0.5 * np.dot(kb, m1e) * tt - np.cross(tf, m1e) / chi) / ne
    D2k1DeDthf = (0.5 * np.dot(kb, m1f) * tt - np.cross(tf, m1f) / chi) / ne
    D2k1DfDthe = (0.5 * np.dot(kb, m1e) * tt + np.cross(te, m1e) / chi) / nf
    D2k1DfDthf = (0.5 * np.dot(kb, m1f) * tt + np.cross(te, m1f) / chi) / nf
    D2k2DeDthe = (0.5 * np.dot(kb, m2e) * tt - np.cross(tf, m2e) / chi) / ne
    D2k2DeDthf = (0.5 * np.dot(kb, m2f) * tt - np.cross(tf, m2f) / chi) / ne
    D2k2DfDthe = (0.5 * np.dot(kb, m2e) * tt + np.cross(te, m2e) / chi) / nf
    D2k2DfDthf = (0.5 * np.dot(kb, m2f) * tt + np.cross(te, m2f) / chi) / nf

    def assemble(De2, Df2, DeDf, DfDe, The2, Thf2, DeThe, DeThf, DfThe, DfThf):
        H = np.zeros((11, 11))
        H[0:3, 0:3] = De2
        H[0:3, 4:7] = -De2 + DeDf
        H[0:3, 8:11] = -DeDf
        H[4:7, 0:3] = -De2 + DfDe
        H[4:7, 4:7] = De2 - DeDf - DfDe + Df2
        H[4:7, 8:11] = DeDf - Df2
        H[8:11, 0:3] = -DfDe
        H[8:11, 4:7] = DfDe - Df2
        H[8:11, 8:11] = Df2
        H[3, 3] = The2
        H[7, 7] = Thf2
        H[0:3, 3] = -DeThe
        H[4:7, 3] = DeThe - DfThe
        H[8:11, 3] = DfThe
        H[3, 0:3], H[3, 4:7], H[3, 8:11] = H[0:3, 3], H[4:7, 3], H[8:11, 3]
        H[0:3, 7] = -DeThf
        H[4:7, 7] = DeThf - DfThf
        H[8:11, 7] = DfThf
        H[7, 0:3], H[7, 4:7], H[7, 8:11] = H[0:3, 7], H[4:7, 7], H[8:11, 7]
        return H

    DDk1 = assemble(D2k1De2, D2k1Df2, D2k1DeDf, D2k1DfDe, D2k1Dthe2, D2k1Dthf2, D2k1DeDthe, D2k1DeDthf, D2k1DfDthe, D2k1DfDthf)
    DDk2 = assemble(D2k2De2, D2k2Df2, D2k2DeDf, D2k2DfDe, D2k2Dthe2, D2k2Dthf2, D2k2DeDthe, D2k2DeDthf, D2k2DfDthe, D2k2DfDthf)
    c0 = EI / l_i
    r1, r2 = k1 - kbar[0], k2 - kbar[1]
    G = c0 * (r1 * gk1 + r2 * gk2)
    H = c0 * (np.outer(gk1, gk1) + r1 * DDk1 + np.outer(gk2, gk2) + r2 * DDk2)
    return G, H, 0.5 * c0 * (r1 * r1 + r2 * r2)


def grad_hess_twist(x0, x1, x2, theta_e, theta_f, ref_twist, mbar, l_i, GJ):
    """Twisting energy at the node ``x1``: gradient (11,) and Hessian (11, 11); Jawed et al. 2018, ``gradEt_hessEt``."""
    ee, ef = x1 - x0, x2 - x1
    ne, nf = np.linalg.norm(ee), np.linalg.norm(ef)
    te, tf = ee / ne, ef / nf
    chi = 1.0 + np.dot(te, tf)
    tt = (te + tf) / chi
    kb = 2.0 * np.cross(te, tf) / chi
    g = np.zeros(11)
    g[0:3] = -0.5 / ne * kb
    g[8:11] = 0.5 / nf * kb
    g[4:7] = -(g[0:3] + g[8:11])
    g[3], g[7] = -1.0, 1.0
    a = np.outer(kb, te + tt)
    b = np.outer(kb, tf + tt)
    D2mDe2 = -0.25 / (ne * ne) * (a + a.T)
    D2mDf2 = -0.25 / (nf * nf) * (b + b.T)
    D2mDeDf = 0.5 / (ne * nf) * (2.0 / chi * cross_mat(te) - np.outer(kb, tt))
    D2mDfDe = D2mDeDf.T
    DD = np.zeros((11, 11))
    DD[0:3, 0:3] = D2mDe2
    DD[0:3, 4:7] = -D2mDe2 + D2mDeDf
    DD[4:7, 0:3] = -D2mDe2 + D2mDfDe
    DD[4:7, 4:7] = D2mDe2 - (D2mDeDf + D2mDfDe) + D2mDf2
    DD[0:3, 8:11] = -D2mDeDf
    DD[8:11, 0:3] = -D2mDfDe
    DD[8:11, 4:7] = D2mDfDe - D2mDf2
    DD[4:7, 8:11] = D2mDeDf - D2mDf2
    DD[8:11, 8:11] = D2mDf2
    m = theta_f - theta_e + ref_twist
    c0 = GJ / l_i
    r = m - mbar
    return c0 * r * g, c0 * (np.outer(g, g) + r * DD), 0.5 * c0 * r * r


# ------------------------------------------------------------------------------------------------ rest shape
def natural_strains(x_rest, d1_rest):
    """Natural curvatures (n_e, 2) and twist (n_e,) of a rest polyline with the material frame equal to the parallel
    (Bishop) frame grown from ``d1_rest`` of the first edge (theta = 0 everywhere): a curved rest shape with no
    natural twist when the rest polyline is planar."""
    t = tangents(x_rest)
    d1 = np.empty_like(t)
    d = np.asarray(d1_rest, float)
    d = d - np.dot(d, t[0]) * t[0]
    d1[0] = d / np.linalg.norm(d)
    for j in range(1, len(t)):
        u = parallel_transport(d1[j - 1], t[j - 1], t[j])
        u = u - np.dot(u, t[j]) * t[j]
        d1[j] = u / np.linalg.norm(u)
    m1, m2 = material_frames(d1, t, np.zeros(len(t)))
    kap = curvatures(x_rest, m1, m2)
    tw = reference_twist(d1, t, np.zeros(len(t)))
    return kap, tw, d1


def elastic_energy_rod(x, theta, d1, t, ref_twist, rest) -> float:
    """Total elastic energy of one rod for given frames (used by the finite-difference tests and the energy check)."""
    m1, m2 = material_frames(d1, t, theta)
    E = 0.0
    for j in range(len(t)):
        E += grad_hess_stretch(x[j], x[j + 1], rest["l_bar"][j], rest["EA"])[2]
    for i in range(1, len(t)):
        E += grad_hess_bend(x[i - 1], x[i], x[i + 1], m1[i - 1], m2[i - 1], m1[i], m2[i], rest["kbar"][i],
                            rest["l_vor"][i], rest["EI"])[2]
        E += grad_hess_twist(x[i - 1], x[i], x[i + 1], theta[i - 1], theta[i], ref_twist[i], rest["mbar"][i],
                             rest["l_vor"][i], rest["GJ"])[2]
    return E
