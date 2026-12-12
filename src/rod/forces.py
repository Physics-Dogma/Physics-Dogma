"""External forces on discrete elastic rods (Python reference): air drag, contact with rigid rounded boxes, rod-rod
contact, regularised Coulomb friction. Every function returns the force on the rod and the contribution of that force
to the Newton matrix (``-d force / d q``, velocities ``v = (x - x_start) / dt``).

**Air drag** (still air). Normal force per unit length of a circular cylinder in cross flow (independence principle:
only the velocity component normal to the axis counts), ``f_n = 1/2 rho_a d C_D(Re_n) |v_n| v_n``, with the drag
correlation of Sucker and Brauer, "Fluiddynamik bei quer angestroemten Zylindern", Waerme- und Stoffuebertragung 8,
149-158 (1975), valid from creeping flow to Re = 2e5:

    C_D = 1.18 + 6.8 Re^-0.89 + 1.96 Re^-0.5 - 0.0004 Re / (1 + 3.64e-7 Re^2),     Re = rho_a |v_n| d / mu_a.

Its low-Re end is checked against Lamb's Oseen solution ``C_D = 8 pi / (Re (2.002 - ln Re))`` in
``examples/p_hair/validate_drag.py``. Tangential force: half the normal law evaluated with the tangential velocity, the
ratio of the tangential to the normal resistance of a slender body in creeping flow (Cox, J. Fluid Mech. 44, 791-810,
1970); at the Reynolds numbers of the thread (up to about 10) this is an approximation (the axial drag is then skin
friction, smaller still), and it is the smallest of the forces. Drag is lumped on the nodes (Voronoi length, node
tangent the normalised sum of the adjacent edge tangents). The Newton matrix takes the exact derivative with respect
to the velocity at a fixed tangent.

**Contact with rigid bodies** (table, Panda finger pads): each body is a box with rounded edges (signed distance
``d(x)``, exact gradient and Hessian). The rod is a tube of radius ``r``; the gap is ``d - r`` along the rod. A line
penalty (energy per unit length ``1/2 k_l delta_+^2``, ``delta = r - d``) is integrated with the composite trapezoidal
rule, ``n_q`` intervals per edge (rest length measure; the nodes are quadrature points, so a rod end touching end-on is
caught): the contact pressure of a line pressed on a surface, the line-to-surface
penalty of beam contact (Wriggers and Zavarise, Comm. Num. Meth. Eng. 13, 1997; Wriggers, Computational Contact
Mechanics, 2006). ``delta_+`` is the smooth positive part ``log(1 + exp(K1 delta)) / K1`` of the implicit contact
model of Tong, Choi, Joo and Jawed, "A fully implicit method for robust frictional contact handling in elastic
rods", Extreme Mechanics Letters 58, 101924 (2023) (IMC), so the energy is twice continuously differentiable.

**Rod-rod contact** (IMC, Tong et al. 2023): every pair of non-adjacent edges within reach; ``Delta`` the minimum
distance of the two segments (closest points of Ericson, Real-Time Collision Detection, 2005, Sec. 5.1.9),
``delta = r_a + r_b - Delta``, energy ``1/2 k_c delta_+^2`` per pair. Gradient by the envelope theorem; Hessian exact
through the Schur complement of the closest-point problem in its free parameters.

**Friction** (IMC): ``F_fr = -mu f_n gamma(|v_T|) v_T / |v_T|`` with ``gamma(u) = tanh(K2 u / 2)``
(``= 2 / (1 + exp(-K2 u)) - 1`` of the paper), ``K2 = 15 / nu``, ``nu`` the slip-velocity tolerance: Coulomb's law
regularised in the sliding velocity; sticking contacts creep at a speed of order ``nu (|F_t| / mu f_n)``. The Newton
matrix takes the derivative with respect to the velocity and to the normal force at a fixed contact normal (an
approximate Jacobian; the residual is exact and is driven to the tolerance).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# ------------------------------------------------------------------------------------------------ smooth penalty
def softplus(K1, delta):
    z = K1 * delta
    if z > 30.0:
        sp = delta + np.log1p(np.exp(-z)) / K1
    else:
        sp = np.log1p(np.exp(z)) / K1
    sig = 1.0 / (1.0 + np.exp(-z)) if z > -700 else 0.0
    return sp, sig


# ------------------------------------------------------------------------------------------------ air drag
CD_A, CD_B, CD_PB, CD_C, CD_D, CD_E = 1.18, 6.8, 0.89, 1.96, 4.0e-4, 3.64e-7


def drag_phi(u, d, rho, mu):
    """Normal drag force per unit length ``phi(u) = 1/2 rho d C_D(Re) u^2`` and ``d phi / du`` (Sucker and Brauer)."""
    if u <= 0.0:
        return 0.0, 0.0
    a = rho * d / mu
    Re = a * u
    k = 0.5 * rho * d
    t1 = CD_A * u * u
    t2 = CD_B * a ** (-CD_PB) * u ** (2.0 - CD_PB)
    t3 = CD_C * a ** (-0.5) * u ** 1.5
    den = 1.0 + CD_E * Re * Re
    t4 = -CD_D * a * u ** 3 / den
    phi = k * (t1 + t2 + t3 + t4)
    dt1 = 2.0 * CD_A * u
    dt2 = (2.0 - CD_PB) * CD_B * a ** (-CD_PB) * u ** (1.0 - CD_PB)
    dt3 = 1.5 * CD_C * a ** (-0.5) * u ** 0.5
    dt4 = -CD_D * a * (3.0 * u * u * den - u ** 3 * 2.0 * CD_E * a * a * u) / (den * den)
    return phi, k * (dt1 + dt2 + dt3 + dt4)


def drag_cd(Re):
    return CD_A + CD_B * Re ** (-CD_PB) + CD_C * Re ** (-0.5) - CD_D * Re / (1.0 + CD_E * Re * Re)


def drag_node(v, t, L, d, rho, mu):
    """Drag force (3,) on a node of lumped length ``L`` with tangent ``t`` and velocity ``v``; and ``-d f / d v`` (3, 3)."""
    vt = np.dot(v, t)
    vn = v - vt * t
    f = np.zeros(3)
    K = np.zeros((3, 3))
    un = np.linalg.norm(vn)
    if un > 0.0:
        phi, dphi = drag_phi(un, d, rho, mu)
        uh = vn / un
        f -= L * phi * uh
        P = np.eye(3) - np.outer(t, t)
        K += L * (dphi * np.outer(uh, uh) + phi / un * (P - np.outer(uh, uh)))
    ut = abs(vt)
    if ut > 0.0:
        phi, dphi = drag_phi(ut, d, rho, mu)
        f -= 0.5 * L * phi * np.sign(vt) * t
        K += 0.5 * L * dphi * np.outer(t, t)
    return f, K


# ------------------------------------------------------------------------------------------------ rigid rounded box
@dataclass
class RigidBox:
    """Box with rounded edges: centre ``c``, rotation ``R`` (columns: box axes in the world), half extents ``half``
    (outer, including the rounding) and edge radius ``rounding``. Contact with the rods: line stiffness ``k_line``
    [N/m^2], friction coefficient ``mu``. The pose moves from ``(c0, R0)`` at the start of a step to ``(c, R)`` at its
    end (``set_pose``); the body's velocity in the friction law is that of this motion."""

    c: np.ndarray
    R: np.ndarray
    half: np.ndarray
    rounding: float
    k_line: float
    mu: float
    name: str = "body"
    c0: np.ndarray | None = None
    R0: np.ndarray | None = None
    active: bool = True
    nu: float = 0.0               # [m/s] slip-velocity tolerance of this body's friction (0: ContactParams.nu)

    def __post_init__(self) -> None:
        self.c = np.asarray(self.c, float).copy()
        self.R = np.asarray(self.R, float).copy()
        self.half = np.asarray(self.half, float).copy()
        if self.c0 is None:
            self.c0 = self.c.copy()
        if self.R0 is None:
            self.R0 = self.R.copy()

    def set_pose(self, c, R) -> None:
        self.c = np.asarray(c, float).copy()
        self.R = np.asarray(R, float).copy()

    def commit(self) -> None:
        self.c0 = self.c.copy()
        self.R0 = self.R.copy()


def sdf_round_box(p, half, r):
    """Signed distance of the local point ``p`` to the rounded box, its gradient and Hessian (local frame)."""
    s = np.where(p >= 0.0, 1.0, -1.0)
    e = half - r
    q = np.abs(p) - e
    pos = q > 0.0
    if pos.any():
        m = np.where(pos, q, 0.0)
        nm = np.linalg.norm(m)
        nmu = m / nm
        n = s * nmu
        H = np.zeros((3, 3))
        if pos.sum() >= 2:
            Mk = np.diag(pos.astype(float))
            H = (np.diag(s) @ (Mk - np.outer(nmu, nmu)) @ np.diag(s)) / nm
        return nm - r, n, H
    k = int(np.argmax(q))
    n = np.zeros(3)
    n[k] = s[k]
    return q[k] - r, n, np.zeros((3, 3))


def sdf_world(box: RigidBox, x, c=None, R=None):
    c = box.c if c is None else c
    R = box.R if R is None else R
    d, n, H = sdf_round_box(R.T @ (x - c), box.half, box.rounding)
    return d, R @ n, R @ H @ R.T


@dataclass
class ContactParams:
    """Numerical parameters of the contact and friction laws (see the module docstring)."""

    n_quad: int = 4               # quadrature points per edge against rigid bodies
    delta_s: float = 1e-6         # [m] smoothing width of delta_+ (K1 = 15 / delta_s)
    nu: float = 1e-3              # [m/s] slip-velocity tolerance of the regularised friction (K2 = 15 / nu)
    k_rod: float = 0.0            # [N/m] rod-rod penalty stiffness per edge pair (0: no rod-rod contact)
    mu_rod: float = 0.0           # rod-rod friction coefficient
    self_skip: int = 1            # rod self-contact: edges i, j with |i - j| <= self_skip are not paired
    reach: float = 0.0            # [m] extra pairing distance (broad phase margin)
    skin: float = 2e-4            # [m] skin of the native engine's Verlet list of edge pairs (exact, a cost parameter)

    @property
    def K1(self) -> float:
        return 15.0 / self.delta_s

    @property
    def K2(self) -> float:
        return 15.0 / self.nu


def friction(vrel, n, fn, dfn_dx, mu, K2, dt):
    """Regularised Coulomb force (3,) for the relative velocity ``vrel`` of the rod point, contact normal ``n``, normal
    force ``fn`` (``dfn_dx``: its gradient w.r.t. the point position, 3), and ``-dF/dx`` (3, 3) at fixed ``n``."""
    vT = vrel - np.dot(vrel, n) * n
    u = np.linalg.norm(vT)
    x = 0.5 * K2 * u
    g = np.tanh(x)
    gu = 0.5 * K2 * (1.0 - x * x / 3.0) if x < 1e-4 else g / u          # gamma(u) / u
    dg = 0.5 * K2 * (1.0 - g * g)                                       # gamma'(u)
    P = np.eye(3) - np.outer(n, n)
    if u > 0.0:
        vh = vT / u
        F = -mu * fn * g * vh
        dFdv = -mu * fn * ((dg - gu) * np.outer(vh, vh) + gu * P)
        dFdx = dFdv / dt - mu * g * np.outer(vh, dfn_dx)
    else:
        F = np.zeros(3)
        dFdx = -mu * fn * gu * P / dt
    return F, -dFdx


# ------------------------------------------------------------------------------------------------ segment distance
def closest_segments(p1, q1, p2, q2, eps=1e-14):
    """Closest points of the segments ``p1 q1`` and ``p2 q2`` (Ericson 2005, Sec. 5.1.9): parameters ``s, t`` and the
    flags of the parameters at a bound or set by the parallel fallback (not free)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = np.dot(d1, d1), np.dot(d2, d2), np.dot(d2, r)
    c = np.dot(d1, r)
    b = np.dot(d1, d2)
    den = a * e - b * b
    s_fixed = False
    if den > 1e-10 * a * e:
        s = min(max((b * f - c * e) / den, 0.0), 1.0)
    else:
        s = 0.0
        s_fixed = True
    t = (b * s + f) / e
    if t < 0.0:
        t = 0.0
        s = min(max(-c / a, 0.0), 1.0)
        s_fixed = False
    elif t > 1.0:
        t = 1.0
        s = min(max((b - c) / a, 0.0), 1.0)
        s_fixed = False
    s_free = (not s_fixed) and 0.0 < s < 1.0
    t_free = 0.0 < t < 1.0
    return s, t, s_free, t_free


def segment_distance(xa0, xa1, xb0, xb1):
    """Distance of two segments, its gradient (12,) and Hessian (12, 12) in (xa0, xa1, xb0, xb1), and the parameters."""
    s, t, sf, tf = closest_segments(xa0, xa1, xb0, xb1)
    ea, eb = xa1 - xa0, xb1 - xb0
    dvec = xa0 + s * ea - xb0 - t * eb
    D = np.linalg.norm(dvec)
    cw = np.array([1.0 - s, s, -(1.0 - t), -t])
    I3 = np.eye(3)
    fx = np.concatenate([2.0 * cw[k] * dvec for k in range(4)])
    fxx = 2.0 * np.kron(np.outer(cw, cw), I3)
    cols, Hy = [], []
    if sf:
        col = np.concatenate([2.0 * (cw[0] * ea - dvec), 2.0 * (cw[1] * ea + dvec), 2.0 * cw[2] * ea, 2.0 * cw[3] * ea])
        cols.append(col)
    if tf:
        col = np.concatenate([-2.0 * cw[0] * eb, -2.0 * cw[1] * eb, 2.0 * (-cw[2] * eb + dvec), 2.0 * (-cw[3] * eb - dvec)])
        cols.append(col)
    Vxx = fxx
    if cols:
        fyy = np.array([[2.0 * np.dot(ea, ea), -2.0 * np.dot(ea, eb)], [-2.0 * np.dot(ea, eb), 2.0 * np.dot(eb, eb)]])
        idx = [i for i, fr in enumerate((sf, tf)) if fr]
        Fy = fyy[np.ix_(idx, idx)]
        C = np.stack(cols, axis=1)
        Vxx = fxx - C @ np.linalg.solve(Fy, C.T)
    g = fx / (2.0 * D)
    H = Vxx / (2.0 * D) - np.outer(fx, fx) / (4.0 * D ** 3)
    return D, g, H, s, t, cw, dvec / D
