"""Unsteady aerodynamics of a flexible aircraft: vortex lattice on the deformed geometry, Wagner lag states per
strip, apparent mass of thin-airfoil theory.

Lattice (Katz and Plotkin, Low-Speed Aerodynamics, 2nd ed., 2001, sec. 12.3; the horseshoe elements of
:mod:`src.aero.airframe`): one chordwise panel per strip, bound vortex on the quarter chord, flow tangency at the
three-quarter-chord point, trailing legs along body -x. The aerodynamic influence matrix of the undeformed
geometry is inverted once; the deformation enters, as in linear aeroelastic panel methods, through the
boundary condition only: the strip normal turns with the section rotation (bending slope and twist), and the
control point's elastic velocity adds to its velocity relative to the air:

    b_j = (v_b + omega x r_j + u_dot_j - w_j) . (n_j + (theta_j + delta_j e_p,j) x n_j),

``w_j`` the wind at the strip, ``delta_j`` the control-surface incidence (flap effectiveness of thin-airfoil
theory times the deflection; Glauert), whose nose-down pitching moment of thin-airfoil theory is added about
the strip's quarter chord. ``AIC Gamma = b`` (``strip`` mode: the two-dimensional relation of each
strip alone, i.e. strip theory). Forces by Kutta-Joukowski on the bound segments, turned with the
deformation, with the local air velocity including the velocity induced by the lattice.

Unsteadiness (circulatory part): Wagner's indicial response in R. T. Jones' approximation (NACA Report 681,
1940), ``phi(s) = 1 - 0.165 e^(-0.0455 s) - 0.335 e^(-0.3 s)``, ``s = 2 V t / c``, applied to each strip's
three-quarter-chord normal wash (the quantity Theodorsen's ``C(k)`` multiplies) by two lag states:

    x_k' = -lambda_k x_k + b,  lambda_k = beta_k 2 V / c,   b_eff = (1 - A1 - A2) b + A1 lambda_1 x_1 + A2 lambda_2 x_2,

so that in two dimensions the lift and moment are Theodorsen's (NACA Report 496, 1935) circulatory terms with
Jones' ``C(k)``. Non-circulatory (apparent mass) terms per strip, about its elastic axis ``a`` semichords behind
mid-chord (Theodorsen; ``h`` up, ``alpha`` nose up):

    L_nc = pi rho b^2 (-h_ddot - b a alpha_ddot + V alpha_dot),
    M_nc = pi rho b^2 (-b a h_ddot - b^2 (1/8 + a^2) alpha_ddot - V b (1/2 - a) alpha_dot).

The acceleration terms form a constant added-mass matrix on all generalised coordinates (rigid and elastic);
the rate terms are evaluated each step. Viscous profile drag per strip ``c_d = c_d0 + k (c_l - c_l,md)^2`` along
the local air velocity, and the camber moment ``C_m0`` about each wing strip's quarter chord. Not modelled: stall
and other separated flow (the strip ``c_l`` is reported), the fuselage's lift and moments (its drag is a
``C_D A``), propeller slipstream.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..airframe import _horseshoe_velocity, _segment_velocity

JONES_A = (0.165, 0.335)
JONES_B = (0.0455, 0.300)


def flap_effectiveness(cf_over_c: float) -> float:
    """Thin-airfoil flap effectiveness d alpha_0 / d delta (Glauert): ``1 - (t_f - sin t_f) / pi``,
    ``cos t_f = 2 E - 1`` with ``E`` the flap chord fraction."""
    tf = math.acos(2.0 * cf_over_c - 1.0)
    return 1.0 - (tf - math.sin(tf)) / math.pi


def flap_moment(cf_over_c: float) -> float:
    """Thin-airfoil d C_m,c/4 / d delta of a plain flap (Glauert): ``-1/2 sin t_f (1 - cos t_f)`` with the hinge at
    ``x_h / c = (1 - cos t_f) / 2`` (a trailing-edge-down deflection pitches the section nose down)."""
    tf = math.acos(2.0 * cf_over_c - 1.0)
    return -0.5 * math.sin(tf) * (1.0 - math.cos(tf))


@dataclass
class Strip:
    """One lattice strip (body frame, FLU). ``A -> B`` bound vortex on the quarter chord, ``P`` control point,
    ``n0`` normal of the undeformed strip including its incidence (and camber as an incidence offset),
    ``e_p`` nose-up axis, ``E`` elastic-axis point at mid-span (apparent mass), ``a`` its position in semichords
    behind mid-chord, ``half`` the beam half carrying it (-1: rigid), ``controls`` = {name: d incidence / d
    deflection}."""

    A: np.ndarray
    B: np.ndarray
    P: np.ndarray
    n0: np.ndarray
    e_p: np.ndarray
    E: np.ndarray
    chord: float
    a: float
    group: str
    half: int = -1
    controls: dict = field(default_factory=dict)
    controls_cm: dict = field(default_factory=dict)   # {name: d C_m,c/4 / d deflection}
    cd0: float = 0.012
    cd_k: float = 0.01
    cl_md: float = 0.0
    cm0: float = 0.0


CONTROL_NAMES = ("aileron", "elevator", "rudder")


@dataclass
class AeroOut:
    F: np.ndarray            # body force [N]
    M: np.ndarray            # body moment about the origin [N m]
    Q: np.ndarray            # generalised elastic forces
    b: np.ndarray            # quasi-steady normal wash of each strip (lag input)
    gamma: np.ndarray
    cl: np.ndarray           # strip lift coefficients
    F_strip: np.ndarray
    M_camber: np.ndarray | None = None   # (n, 3) camber and flap moment of each strip (body axes)
    L_rate: np.ndarray | None = None     # (n,) apparent-mass rate lift of each strip
    M_rate: np.ndarray | None = None     # (n,) apparent-mass rate pitching moment of each strip


class UnsteadyVLM:
    """Aerodynamic model of a set of strips on an elastic structure (``wing``: :class:`ElasticWing` or None)."""

    def __init__(self, strips: list[Strip], wing=None, rho: float = 1.225, mode: str = "vlm",
                 far: float = 1.0e3, cda_body: float = 0.0, unsteady: bool = True) -> None:
        if mode not in ("vlm", "strip"):
            raise ValueError("mode must be vlm or strip")
        self.strips = strips
        self.wing = wing
        self.rho = float(rho)
        self.mode = mode
        self.unsteady = bool(unsteady)
        self.cda_body = float(cda_body)
        n = len(strips)
        self.n = n
        st = strips
        self.A = np.array([s.A for s in st])
        self.B = np.array([s.B for s in st])
        self.P = np.array([s.P for s in st])
        self.Mid = 0.5 * (self.A + self.B)
        self.N0 = np.array([s.n0 for s in st])
        self.EP = np.array([s.e_p for s in st])
        self.Ept = np.array([s.E for s in st])
        self.chord = np.array([s.chord for s in st])
        self.a_ea = np.array([s.a for s in st])
        self.L = self.B - self.A
        self.width = np.linalg.norm(self.L - (self.L @ np.array([1.0, 0, 0]))[:, None] * np.array([1.0, 0, 0]), axis=1)
        self.cd0 = np.array([s.cd0 for s in st])
        self.cd_k = np.array([s.cd_k for s in st])
        self.cl_md = np.array([s.cl_md for s in st])
        self.cm0 = np.array([s.cm0 for s in st])
        self.groups = np.array([s.group for s in st])
        self.half = np.array([s.half for s in st])
        # control incidence per unit deflection (n, 3)
        self.Cmat = np.array([[s.controls.get(c, 0.0) for c in CONTROL_NAMES] for s in st])
        self.CMmat = np.array([[s.controls_cm.get(c, 0.0) for c in CONTROL_NAMES] for s in st])
        # influence: normal wash at control points per unit circulation
        HP = _horseshoe_velocity(self.P, self.A, self.B, far)
        self.AIC = np.einsum("mnk,mk->mn", HP, self.N0)
        l_hat = self.L / np.linalg.norm(self.L, axis=1, keepdims=True)
        k2d = np.einsum("mk,mk->m", _segment_velocity(self.P, self.A - 1e3 * l_hat, self.B + 1e3 * l_hat)
                        .diagonal(axis1=0, axis2=1).T, self.N0)
        self.k2d = k2d
        if mode == "vlm":
            self.AIC_inv = np.linalg.inv(self.AIC)
            self.HM = _horseshoe_velocity(self.Mid, self.A, self.B, far)  # (n, n, 3) induced at bound midpoints
            self.HM2 = np.ascontiguousarray(self.HM.transpose(0, 2, 1)).reshape(3 * n, n)
        else:
            self.AIC_inv = np.diag(1.0 / k2d)
            self.HM = None
            self.HM2 = None
        self.set_wing(wing)
        self.lam_coef = np.array(JONES_B)[:, None] * 2.0 / self.chord[None, :]  # lambda = coef * V

    def set_wing(self, wing) -> None:
        """Elastic shapes of the strip points for the current basis of ``wing`` and the apparent-mass matrix
        (called again by the adaptive model after a basis change; everything here is linear in the basis)."""
        n = self.n
        self.wing = wing
        ne = 0 if wing is None else wing.n
        self.ne = ne
        self.Phi_P = np.zeros((n, 3, ne))
        self.Phi_M = np.zeros((n, 3, ne))
        self.Phi_E = np.zeros((n, 3, ne))
        self.TH = np.zeros((n, 3, ne))
        if wing is not None:
            for h in (0, 1):
                idx = np.flatnonzero(self.half == h)
                if idx.size == 0:
                    continue
                self.Phi_P[idx], _ = wing.point_shapes(h, self.P[idx])
                self.Phi_M[idx], self.TH[idx] = wing.point_shapes(h, self.Mid[idx])
                self.Phi_E[idx], _ = wing.point_shapes(h, self.Ept[idx])
        # flattened (3n, ne) versions for fast products
        self.Phi_P2 = self.Phi_P.reshape(3 * n, ne)
        self.Phi_M2 = self.Phi_M.reshape(3 * n, ne)
        self.TH2 = self.TH.reshape(3 * n, ne)
        # apparent mass: Jacobians of plunge (up) at the elastic axis and pitch rate on xi = [v_b, omega, eta_dot]
        nx = 6 + ne
        Jh = np.zeros((n, nx))
        Ja = np.zeros((n, nx))
        Jh[:, :3] = self.N0
        Jh[:, 3:6] = np.cross(self.Ept, self.N0)
        Jh[:, 6:] = np.einsum("mk,mkj->mj", self.N0, self.Phi_E)
        Ja[:, 3:6] = self.EP
        Ja[:, 6:] = np.einsum("mk,mkj->mj", self.EP, self.TH)
        self.Jh, self.Ja = Jh, Ja
        bs = 0.5 * self.chord
        ma = math.pi * self.rho * bs**2 * self.width
        a = self.a_ea
        self.M_app = (Jh.T * ma) @ Jh + (Jh.T * (ma * bs * a)) @ Ja + (Ja.T * (ma * bs * a)) @ Jh \
            + (Ja.T * (ma * bs**2 * (0.125 + a**2))) @ Ja
        self._ma, self._bs = ma, bs

    # ------------------------------------------------------------ lag states
    def lag_output(self, b: np.ndarray, x: np.ndarray, V: float) -> np.ndarray:
        if not self.unsteady:
            return b
        lam = self.lam_coef * V
        A1, A2 = JONES_A
        return (1.0 - A1 - A2) * b + A1 * lam[0] * x[0] + A2 * lam[1] * x[1]

    def lag_step(self, x: np.ndarray, b: np.ndarray, V: float, dt: float) -> np.ndarray:
        """Exact step of the lag states over ``dt`` with ``b`` held constant."""
        lam = np.maximum(self.lam_coef * V, 1e-9)
        e = np.exp(-lam * dt)
        return e * x + (1.0 - e) / lam * b[None, :]

    def lag_rate(self, x: np.ndarray, b: np.ndarray, V: float) -> np.ndarray:
        return -self.lam_coef * V * x + b[None, :]

    # ------------------------------------------------------------ forces
    def forces(self, v_b: np.ndarray, omega: np.ndarray, eta: np.ndarray, eta_d: np.ndarray, wind: np.ndarray,
               defl: np.ndarray, lag_x: np.ndarray, V_lag: float) -> AeroOut:
        """Aerodynamic loads at the current state. ``wind`` (n, 3) at the strips in body axes, ``defl`` the
        control deflections (aileron, elevator, rudder) [rad], ``lag_x`` (2, n) the lag states, ``V_lag`` the
        airspeed of the lag time constants."""
        n, rho = self.n, self.rho
        ne = self.ne
        if ne:
            uP = (self.Phi_P2 @ eta).reshape(n, 3)
            vP = (self.Phi_P2 @ eta_d).reshape(n, 3)
            uM = (self.Phi_M2 @ eta).reshape(n, 3)
            vM = (self.Phi_M2 @ eta_d).reshape(n, 3)
            th = (self.TH2 @ eta).reshape(n, 3)
        else:
            uP = vP = uM = vM = th = np.zeros((n, 3))
        rot = th + (self.Cmat @ defl)[:, None] * self.EP
        nrm = self.N0 + np.cross(rot, self.N0)
        VP = v_b[None, :] + np.cross(omega[None, :], self.P + uP) + vP - wind
        b = np.einsum("mk,mk->m", VP, nrm)
        b_eff = self.lag_output(b, lag_x, V_lag)
        gam = self.AIC_inv @ b_eff
        Vair = -(v_b[None, :] + np.cross(omega[None, :], self.Mid + uM) + vM) + wind
        if self.HM2 is not None:
            Vair = Vair + (self.HM2 @ gam).reshape(n, 3)
        lvec = self.L + np.cross(rot, self.L)
        Fs = rho * gam[:, None] * np.cross(Vair, lvec)
        # profile drag and lift coefficient of each strip
        V2 = np.einsum("mk,mk->m", Vair, Vair)
        qd = 0.5 * rho * V2
        area = self.chord * self.width
        cl = np.einsum("mk,mk->m", Fs, nrm) / np.maximum(qd * area, 1e-9)
        cd = self.cd0 + self.cd_k * (cl - self.cl_md) ** 2
        Vn = np.sqrt(np.maximum(V2, 1e-12))
        Fs = Fs + (qd * area * cd / Vn)[:, None] * Vair
        r = self.Mid + uM
        F = Fs.sum(axis=0)
        Mo = np.cross(r, Fs).sum(axis=0)
        # camber moment about the quarter chord (nose up positive)
        Mc = (qd * area * self.chord * (self.cm0 + self.CMmat @ defl))[:, None] * self.EP
        Mo = Mo + Mc.sum(axis=0)
        # apparent-mass rate terms: L = pi rho b^2 V alpha_dot, M = -pi rho b^3 V (1/2 - a) alpha_dot
        xi = np.concatenate([v_b, omega, eta_d]) if ne else np.concatenate([v_b, omega])
        ad = self.Ja[:, :6 + ne] @ xi
        Vs = Vn
        Lv = self._ma * Vs * ad
        Mv = -self._ma * self._bs * Vs * (0.5 - self.a_ea) * ad
        Qv = self.Jh.T @ Lv + self.Ja.T @ Mv  # generalised [force(3), moment(3), elastic]
        F = F + Qv[:3]
        Mo = Mo + Qv[3:6]
        # body drag (pod and boom)
        if self.cda_body > 0.0:
            va = -(v_b - wind.mean(axis=0))
            F = F + 0.5 * rho * self.cda_body * np.linalg.norm(va) * va
        Q = np.zeros(ne)
        if ne:
            Q = self.Phi_M2.T @ Fs.reshape(-1) + self.TH2.T @ Mc.reshape(-1) + Qv[6:]
        return AeroOut(F, Mo, Q, b, gam, cl, Fs, Mc, Lv, Mv)
