"""Propeller and electric motor of a marine thruster: one model shared by the WAM-V (src/marine/wamv_rom.py) and the
BlueROV2 Heavy (src/rov/thrusters.py), the chain marine engineers use:

    command -> motor drive (effective armature voltage) -> DC motor with the shaft speed as a state -> propeller open-water
    characteristics in four quadrants at the actual advance speed -> thrust and torque on the body at the propeller.

1. Blade geometry (``Blade``) from the real propeller mesh (``blade_sections``): at radii r, the mesh is cut by the cylinder
   of radius r, the cut of each blade unrolled to (r theta, axial) and its chord line (the two most distant points), nose-tail
   pitch angle, chord, maximum camber of the mean line and maximum thickness measured.

2. Open-water characteristics in all four quadrants by blade element momentum theory (BEMT), computed once per propeller
   (``four_quadrant``) and tabulated over the advance angle beta = atan2(V_A, 0.7 pi n D) (the four-quadrant representation
   of van Lammeren, van Manen & Oosterveld 1969, "The Wageningen B-screw series", Trans. SNAME 77; Carlton 2019, "Marine
   propellers and propulsion", 4th ed., Sect. 6.5):

       C_T*(beta) = T / (1/2 rho V_r^2 pi/4 D^2),   C_Q*(beta) = Q / (1/2 rho V_r^2 pi/4 D^3),   V_r^2 = V_A^2 + (0.7 pi n D)^2,

   which stay finite at n = 0 and V_A = 0 and cover forward and reverse shaft speed at positive and negative advance. In the
   first quadrant K_T = C_T* pi/8 (J^2 + 0.49 pi^2), J = V_A / (n D) (``kt_kq``).
   * Blade element (Glauert 1935; Leishman 2006, "Principles of helicopter aerodynamics", 2nd ed., Ch. 3): per annulus the
     section lift and drag at the local inflow angle; Prandtl's tip and hub loss factor.
   * Section coefficients over 360 deg of incidence (``section_polar``): thin-aerofoil theory in the attached range,
     C_L = k_a 2 pi (alpha - alpha_0) with the zero-lift angle alpha_0 = -2 k_c f/c of the measured camber (reversed flow, from
     the trailing edge, sees the camber with the opposite sign); the lift-slope and camber factors k_a, k_c and the stall
     angle are the empirical corrections of 2-D section theory on a propeller blade (lifting-surface effects, viscous
     decambering, stall delay by rotation), calibrated once against the Wageningen B-series (``BEMTSettings``); profile drag from the turbulent flat-plate friction (ITTC 1957)
     with Hoerner's (1965) thickness form factor; beyond stall the flat-plate normal-force model with
     C_D,max = 1.11 + 0.018 AR (Viterna & Corrigan 1982, "Fixed pitch rotor performance of large horizontal axis wind turbines",
     NASA CP-2230): C_L = C_D,max/2 sin 2 alpha, C_D = C_D,max sin^2 alpha + C_D0, blended over a few degrees.
   * Momentum, in the form valid in every axial flow state (Leishman 2006, Sect. 2.13 to 2.15): with the local hover induced
     velocity v_h = sqrt(dT / (4 pi r rho F dr)) and the axial inflow V_c relative to the thrust direction (climb > 0), the
     induced velocity is v_h f(V_c / v_h): momentum theory in the propeller (climb) state and in the windmill-brake state
     (V_c < -2 v_h); in between (vortex-ring and turbulent-wake states, where momentum theory has no valid solution) the
     empirical fit to measured rotor inflow, Leishman eq. 2.135, with kappa = 1 so that it joins momentum theory at both
     ends. The swirl from the angular momentum balance. Solved per annulus by bracketing the root of the axial balance
     (continuation in beta, so that the solution follows the branch the propeller is on).
   Checked against the Wageningen B-series regression of Oosterveld & van Oossanen (1975) (``bseries_kt_kq``;
   examples/n_boat/wamv_propeller.py and examples/o_rov/t200_propeller.py write the comparison).

3. DC motor (``DCMotor``): armature voltage V = k_e omega + R I, motor torque k_t I - Q_f (k_t = k_e in SI units; at zero
   command the drive is off and the armature open: the propeller turns freely, no dynamic braking), rotor inertia J_r: J_r d omega/dt = k_t (V - k_e omega) / R - Q_f - Q_prop(n, V_A). A brushless motor with its speed controller
   (ESC) is described by the same averaged model with the duty cycle setting V (the standard average model of a PWM drive);
   the bus current is the duty times the motor current. The shaft speed is the state; it is advanced by a linearly implicit
   Euler step (stable for the stiff electrical damping k_e^2 / (R J_r)).

4. Inflow: V_A = (1 - w) (v + omega x r - v_current) . e at the propeller centre (e: direction of positive thrust); the force
   T (1 - t) e and the reaction torque -h Q_m e of the motor on the body (h = +1 for a propeller that turns right-handed about
   e at positive thrust). The wake fraction w and the thrust deduction t are set per vehicle (each with its reasoning).

Runtime cost: the open-water evaluation is a lookup in the uniform beta table (vectorised); the BEMT is not run in the loop.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

TWO_PI = 2.0 * math.pi


# ------------------------------------------------------------------------------------------------ geometry
@dataclass
class Blade:
    Z: int                       # number of blades
    D: float                     # diameter [m]
    x: np.ndarray                # r / R of the measured sections
    c: np.ndarray                # chord / D
    PD: np.ndarray               # nose-tail pitch / D
    f: np.ndarray                # maximum camber of the mean line / chord (positive towards the forward (suction) face)
    t: np.ndarray                # maximum thickness / chord
    xh: float = 0.2              # hub radius / R
    source: str = ""

    def to_dict(self):
        d = asdict(self)
        for k in ("x", "c", "PD", "f", "t"):
            d[k] = np.asarray(d[k], float).tolist()
        return d

    @staticmethod
    def from_dict(d):
        d = dict(d)
        for k in ("x", "c", "PD", "f", "t"):
            d[k] = np.asarray(d[k], float)
        return Blade(**d)

    def EAR(self):
        """Expanded blade area ratio A_E / A_0 (the chord integrated over the radius, all blades)."""
        R = 0.5 * self.D
        xs = np.linspace(self.xh, 1.0, 400)
        c = np.interp(xs, self.x, self.c * self.D)
        return float(self.Z * np.trapezoid(c, xs * R) / (math.pi * R * R))

    def at(self, xs):
        return (np.interp(xs, self.x, self.c), np.interp(xs, self.x, self.PD), np.interp(xs, self.x, self.f), np.interp(xs, self.x, self.t))


def principal_axis(V, F):
    """Centre (area-weighted centroid of the surface) and rotation axis (direction of the smallest second moment of the
    surface: the propeller is thin along its axis) of a propeller mesh."""
    P = V[F]
    A = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
    C = P.mean(1)
    c0 = (C * A[:, None]).sum(0) / A.sum()
    X = C - c0
    I = (A[:, None, None] * np.einsum("ni,nj->nij", X, X)).sum(0)
    w, U = np.linalg.eigh(I)
    return c0, U[:, 0]


def blade_sections(V, F, centre, e_thrust, radii, Z):
    """Sections of the blades at the given radii. ``e_thrust``: unit vector of positive thrust (the blades push water towards
    -e). Returns a list of dicts (r, chord, pitch angle, camber/chord, thickness/chord, hand) with the values averaged over the
    blades, and the handedness h = +1 if positive thrust needs a right-handed rotation about e."""
    e = np.asarray(e_thrust, float) / np.linalg.norm(e_thrust)
    a1 = np.cross(e, [0.0, 0.0, 1.0])
    if np.linalg.norm(a1) < 1e-3:
        a1 = np.cross(e, [1.0, 0.0, 0.0])
    a1 /= np.linalg.norm(a1)
    a2 = np.cross(e, a1)
    X = np.asarray(V, float) - centre
    xa, y1, y2 = X @ e, X @ a1, X @ a2
    rho = np.hypot(y1, y2)
    th = np.arctan2(y2, y1)
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    E = np.unique(np.sort(E, axis=1), axis=0)
    out = []
    for r in radii:
        r0, r1 = rho[E[:, 0]], rho[E[:, 1]]
        k = (r0 - r) * (r1 - r) < 0
        if k.sum() < 6:
            continue
        s = (r - r0[k]) / (r1[k] - r0[k])
        i, j = E[k, 0], E[k, 1]
        # point on the cylinder: interpolate the axial coordinate and the angle (the short way round)
        dth = (th[j] - th[i] + np.pi) % (2 * np.pi) - np.pi
        tp = th[i] + s * dth
        xp = xa[i] + s * (xa[j] - xa[i])
        # group by blade: sort by angle, split at the Z largest gaps
        o = np.argsort(tp)
        tp, xp = tp[o], xp[o]
        gaps = np.diff(np.concatenate([tp, [tp[0] + 2 * np.pi]]))
        cut = np.sort(np.argsort(gaps)[-Z:])
        if gaps[cut].min() < 0.3:           # no clear gaps: the cut runs through the hub
            continue
        secs = []
        starts = (cut + 1) % len(tp)
        for b in range(Z):
            a, z = starts[b], cut[(b + 1) % Z]
            idx = np.arange(a, z + 1) if a <= z else np.concatenate([np.arange(a, len(tp)), np.arange(0, z + 1)])
            tb = np.unwrap(tp[idx])
            pts = np.stack([r * tb, xp[idx]], 1)           # (s = r theta, axial)
            if len(pts) < 4:
                continue
            d2 = ((pts[:, None] - pts[None]) ** 2).sum(-1)
            p, q = np.unravel_index(np.argmax(d2), d2.shape)
            A, B = pts[p], pts[q]
            if B[0] < A[0]:
                A, B = B, A
            ch = B - A
            c = float(np.linalg.norm(ch))
            tvec = ch / c
            nvec = np.array([-tvec[1], tvec[0]])
            if nvec[1] < 0:
                nvec = -nvec                                 # normal towards +axial (the forward face)
            xi = (pts - A) @ tvec
            eta = (pts - A) @ nvec
            nb = 12
            edges = np.linspace(0, c, nb + 1)
            mean, thick = [], []
            for m_ in range(1, nb - 1):
                sel = (xi >= edges[m_]) & (xi < edges[m_ + 1])
                if sel.sum() >= 2:
                    mean.append(0.5 * (eta[sel].max() + eta[sel].min()))
                    thick.append(eta[sel].max() - eta[sel].min())
            slope = ch[1] / ch[0]                            # d(axial)/d(r theta) of the chord line
            secs.append(dict(c=c, pitch=math.atan(abs(slope)), hand=float(np.sign(slope)),
                             f=float(max(mean, key=abs)) / c if mean else 0.0, t=float(max(thick)) / c if thick else 0.0))
        if len(secs) < Z:
            continue
        hand = float(np.sign(sum(s_["hand"] for s_ in secs)))
        out.append(dict(r=float(r), c=float(np.mean([s_["c"] for s_ in secs])), pitch=float(np.mean([s_["pitch"] for s_ in secs])),
                        f=float(np.mean([s_["f"] for s_ in secs])), t=float(np.mean([s_["t"] for s_ in secs])), hand=hand,
                        spread_c=float(np.std([s_["c"] for s_ in secs]))))
    hands = [s_["hand"] for s_ in out]
    return out, float(np.sign(sum(hands)))


# ------------------------------------------------------------------------------------------------ section coefficients
def ittc_cf(Re):
    Re = np.maximum(np.asarray(Re, float), 1e4)
    return 0.075 / (np.log10(Re) - 2.0) ** 2


def section_polar(alpha, f, tc, Re, AR, stall_deg=12.0, stall_rev_deg=8.0, blend_deg=3.0, slope=1.0):
    """Lift and drag coefficients of a thin cambered blade section over 360 deg of incidence (module docstring).
    ``alpha``: angle between the inflow and the nose-tail line [rad]; flow from the leading edge near 0, from the trailing edge
    near +-pi. ``f``: camber / chord (positive: towards the forward face); ``tc``: thickness / chord."""
    a = (np.asarray(alpha, float) + np.pi) % (2 * np.pi) - np.pi
    cd0 = 2.0 * ittc_cf(Re) * (1.0 + 2.0 * tc + 60.0 * tc ** 4)
    cdmax = 1.11 + 0.018 * AR
    ae_f = a + 2.0 * f                                     # incidence from zero lift, flow from the leading edge
    ar = (a - np.pi + np.pi) % (2 * np.pi) - np.pi           # a - pi, wrapped
    ae_r = ar - 2.0 * f                                    # reversed flow: the camber acts with the opposite sign
    s_f, s_r, bw = math.radians(stall_deg), math.radians(stall_rev_deg), math.radians(blend_deg)
    w_f = 0.5 * (1.0 - np.tanh((np.abs(ae_f) - s_f) / bw)) * (np.abs(a) < 0.5 * np.pi)
    w_r = 0.5 * (1.0 - np.tanh((np.abs(ae_r) - s_r) / bw)) * (np.abs(a) >= 0.5 * np.pi)
    cl_fp = 0.5 * cdmax * np.sin(2 * a)
    cd_fp = cdmax * np.sin(a) ** 2 + cd0
    cl = w_f * (slope * TWO_PI) * ae_f + w_r * (slope * TWO_PI) * ae_r + (1.0 - w_f - w_r) * cl_fp
    cd = (w_f + w_r) * cd0 + (1.0 - w_f - w_r) * cd_fp
    return cl, cd


# ------------------------------------------------------------------------------------------------ BEMT
def _f_inflow(x):
    """Induced velocity / local hover induced velocity against the axial inflow / v_h (climb > 0): momentum theory in climb and
    in the windmill-brake state, Leishman's (2006, eq. 2.135) empirical fit (kappa = 1) in the vortex-ring and turbulent-wake
    states between."""
    x = np.asarray(x, float)
    y = -x
    vrs = 1.0 + 1.125 * y - 1.372 * y ** 2 + 1.718 * y ** 3 - 0.655 * y ** 4
    climb = -0.5 * x + np.sqrt(0.25 * x * x + 1.0)
    wb = -0.5 * x - np.sqrt(np.maximum(0.25 * x * x - 1.0, 0.0))
    return np.where(x >= 0, climb, np.where(x > -2.0, vrs, wb))


@dataclass
class BEMTSettings:
    n_el: int = 30
    rho: float = 1000.0
    nu: float = 1.0e-6
    Vref: float = 10.0          # |V_r| of the table [m/s] (the coefficients are scale-free; Re of the sections from it)
    n_grid: int = 600
    swirl_iter: int = 6
    # empirical corrections of the 2-D section theory, calibrated once against the Wageningen B-series regression over
    # nine members (Z 3 and 4, A_E/A_0 0.35 to 0.85, P/D 0.6 to 1.4, J from 0 to K_T = 0; grid search, rms error 8.5 % of
    # K_T0 and K_Q0), not against any vessel data (examples/n_boat/wamv_propeller.py, research.md P2):
    stall_deg: float = 25.0     # stall from zero lift, flow from the leading edge (delayed on a rotating blade)
    stall_rev_deg: float = 17.0 # flow from the sharp trailing edge: two thirds of it (not calibrated: no reverse data)
    tip_loss: bool = True
    camber_factor: float = 0.3  # effective / geometric camber (lifting-surface camber correction, viscous decambering)
    slope_factor: float = 0.9   # lift slope / 2 pi (lifting-surface and viscous correction)


class BEMT:
    def __init__(self, blade: Blade, s: BEMTSettings | None = None):
        self.b = blade
        self.s = s or BEMTSettings()
        R = 0.5 * blade.D
        n = self.s.n_el
        # cosine spacing towards the hub and the tip
        e = blade.xh + (1.0 - blade.xh) * 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n + 1)))
        self.x = 0.5 * (e[1:] + e[:-1])
        self.r = self.x * R
        self.dr = np.diff(e) * R
        c, PD, f, t = blade.at(self.x)
        self.c = c * blade.D
        self.theta = np.arctan(PD * blade.D / (TWO_PI * self.r))
        self.f, self.tc = f * self.s.camber_factor, t
        self.R = R
        self.sig = blade.Z * self.c / (TWO_PI * self.r)          # local solidity
        cm = float(np.trapezoid(self.c, self.r) / (R - blade.xh * R))
        self.AR = (R - blade.xh * R) / cm

    def _loss(self, phi):
        if not self.s.tip_loss:
            return np.ones_like(phi)
        Z, R, r = self.b.Z, self.R, self.r
        sp = np.maximum(np.abs(np.sin(phi)), 1e-3)
        ft = Z * (R - r) / (2.0 * r * sp)
        fh = Z * (r - self.b.xh * R) / (2.0 * self.b.xh * R * sp)
        F = (2 / np.pi) ** 2 * np.arccos(np.clip(np.exp(-ft), 0, 1)) * np.arccos(np.clip(np.exp(-fh), 0, 1))
        return np.maximum(F, 1e-3)

    def _element(self, U, Wy, u):
        """Blade-element loads per unit radius for the axial induced velocity u (array (..., n_el)) at the tangential relative
        velocity Wy."""
        rho = self.s.rho
        Wx = U + u
        phi = np.arctan2(Wx, Wy)
        W2 = Wx * Wx + Wy * Wy
        Re = np.sqrt(W2) * self.c / self.s.nu
        cl, cd = section_polar(self.theta - phi, self.f, self.tc, Re, self.AR, self.s.stall_deg, self.s.stall_rev_deg,
                               slope=self.s.slope_factor)
        cn = cl * np.cos(phi) - cd * np.sin(phi)
        ct = cl * np.sin(phi) + cd * np.cos(phi)
        q = 0.5 * rho * W2 * self.b.Z * self.c
        return q * cn, q * ct * self.r, phi, Wx

    def _residual(self, U, Wy, u):
        dT, dQ, phi, Wx = self._element(U, Wy, u)
        F = self._loss(phi)
        vh = np.sqrt(np.abs(dT) / (4 * np.pi * self.r * self.s.rho * F))
        sg = np.where(dT >= 0, 1.0, -1.0)
        x = U * sg / np.maximum(vh, 1e-9)
        ureq = sg * vh * _f_inflow(x)
        return u - ureq, dT, dQ, F, Wx, vh

    def solve(self, U, Omega, u_prev=None):
        """Thrust and torque [N, N m] at the axial inflow U [m/s] (advance, flow from the front of the thrust direction) and
        the shaft speed Omega [rad/s] (positive: the sense that gives forward thrust). Returns T, Q, u (axial induced per
        annulus, for continuation)."""
        s = self.s
        Vy0 = Omega * self.r
        v = np.zeros_like(self.r)
        scale = max(abs(U), abs(Omega) * self.R, 1e-6)
        ug = np.linspace(-3.0 * scale, 3.0 * scale, s.n_grid)
        for it in range(s.swirl_iter):
            Wy = Vy0 - v
            res, *_ = self._residual(U, Wy[None, :], ug[:, None])   # (n_grid, n_el)
            sgn = np.sign(res)
            ch = (sgn[:-1] * sgn[1:] <= 0) & np.isfinite(res[:-1]) & np.isfinite(res[1:])
            # of the brackets of a root, the one nearest the previous solution (continuation in beta); then bisection
            ref = np.zeros(len(self.r)) if u_prev is None else u_prev
            mid = 0.5 * (ug[:-1] + ug[1:])
            dist = np.where(ch, np.abs(mid[:, None] - ref[None, :]), np.inf)
            ib = np.argmin(dist, axis=0)
            has = np.isfinite(dist[ib, np.arange(len(self.r))])
            a = ug[ib].copy()
            b = ug[ib + 1].copy()
            fa = res[ib, np.arange(len(self.r))]
            for _ in range(40):
                m = 0.5 * (a + b)
                fm = self._residual(U, Wy, m)[0]
                same = np.sign(fm) == np.sign(fa)
                a = np.where(same, m, a)
                fa = np.where(same, fm, fa)
                b = np.where(same, b, m)
            u = np.where(has, 0.5 * (a + b), ug[np.argmin(np.abs(res), axis=0)])
            r_, dT, dQ, F, Wx, vh = self._residual(U, Wy, u)
            Wm = np.maximum(np.abs(Wx), vh)
            v_new = dQ / (4 * np.pi * self.r ** 2 * s.rho * F * Wm)
            v_new = np.clip(v_new, -0.5 * np.abs(Vy0) - 0.5 * scale, 0.5 * np.abs(Vy0) + 0.5 * scale)
            if np.max(np.abs(v_new - v)) < 1e-4 * scale:
                v = v_new
                break
            v = 0.5 * v + 0.5 * v_new
            u_prev = u
        dT, dQ, phi, Wx = self._element(U, Vy0 - v, u)
        return float((dT * self.dr).sum()), float((dQ * self.dr).sum()), u


def four_quadrant(blade: Blade, n_beta: int = 361, s: BEMTSettings | None = None, verbose=False):
    """C_T*(beta) and C_Q*(beta) over beta in [-180, 180] deg (n_beta points, both ends included), by BEMT with continuation
    from the bollard points beta = 0 (forward) and +-180 deg (reverse) outwards."""
    bem = BEMT(blade, s)
    rho, Vr, D = bem.s.rho, bem.s.Vref, blade.D
    A = 0.25 * math.pi * D * D
    betas = np.linspace(-np.pi, np.pi, n_beta)
    CT = np.full(n_beta, np.nan)
    CQ = np.full(n_beta, np.nan)

    def run(order):
        up = None
        for i in order:
            b = betas[i]
            U = Vr * math.sin(b)
            n = Vr * math.cos(b) / (0.7 * math.pi * D)
            T, Q, up = bem.solve(U, TWO_PI * n, up)
            CT[i] = T / (0.5 * rho * Vr * Vr * A)
            CQ[i] = Q / (0.5 * rho * Vr * Vr * A * D)
            if verbose and i % 30 == 0:
                print(f"  beta {math.degrees(b):7.1f}  CT* {CT[i]:+.4f}  CQ* {CQ[i]:+.5f}", flush=True)

    i0 = n_beta // 2                                  # beta = 0
    q1 = (n_beta - 1) // 4                            # beta = -90 deg index offset
    run(range(i0, i0 + q1 + 1))                       # forward shaft, ahead: 0 .. 90
    run(range(i0, i0 - q1 - 1, -1))                   # forward shaft, astern: 0 .. -90
    run(range(n_beta - 1, n_beta - 1 - q1 - 1, -1))   # reverse shaft from beta = 180: 180 .. 90
    run(range(0, q1 + 1))                             # reverse shaft from beta = -180: -180 .. -90
    return betas, CT, CQ, bem


def fourier_fit(betas, y, n_harm: int = 20):
    """Least-squares Fourier series of a four-quadrant curve, A_0 + sum_k (A_k cos k beta + B_k sin k beta), k <= n_harm: the
    representation of the published four-quadrant data (van Lammeren, van Manen & Oosterveld 1969 use 20 harmonics); it also
    smooths the branch jumps of the BEMT solution in the vortex-ring and stall regions. Returns (coefficients, fitted values)."""
    b = np.asarray(betas, float)
    cols = [np.ones_like(b)] + [f(k * b) for k in range(1, n_harm + 1) for f in (np.cos, np.sin)]
    A = np.stack(cols, 1)
    ok = np.isfinite(y)
    c, *_ = np.linalg.lstsq(A[ok], np.asarray(y, float)[ok], rcond=None)
    return c, A @ c


def kt_kq(betas, CT, CQ, J):
    """First-quadrant K_T, K_Q at the advance ratios J from the four-quadrant table."""
    J = np.asarray(J, float)
    b = np.arctan2(J, 0.7 * math.pi)
    ct = np.interp(b, betas, CT)
    cq = np.interp(b, betas, CQ)
    k = math.pi / 8.0 * (J * J + (0.7 * math.pi) ** 2)
    return ct * k, cq * k


# ------------------------------------------------------------------------------------------------ Wageningen B-series
# Oosterveld & van Oossanen (1975), "Further computer-analyzed data of the Wageningen B-screw series", Int. Shipbuilding
# Progress 22, 251: K_T and K_Q regression at Rn = 2e6, terms C J^s (P/D)^t (A_E/A_0)^u Z^v
_BS_KT = [(0.00880496, 0, 0, 0, 0), (-0.204554, 1, 0, 0, 0), (0.166351, 0, 1, 0, 0), (0.158114, 0, 2, 0, 0), (-0.147581, 2, 0, 1, 0),
          (-0.481497, 1, 1, 1, 0), (0.415437, 0, 2, 1, 0), (0.0144043, 0, 0, 0, 1), (-0.0530054, 2, 0, 0, 1), (0.0143481, 0, 1, 0, 1),
          (0.0606826, 1, 1, 0, 1), (-0.0125894, 0, 0, 1, 1), (0.0109689, 1, 0, 1, 1), (-0.133698, 0, 3, 0, 0), (0.00638407, 0, 6, 0, 0),
          (-0.00132718, 2, 6, 0, 0), (0.168496, 3, 0, 1, 0), (-0.0507214, 0, 0, 2, 0), (0.0854559, 2, 0, 2, 0), (-0.0504475, 3, 0, 2, 0),
          (0.010465, 1, 6, 2, 0), (-0.00648272, 2, 6, 2, 0), (-0.00841728, 0, 3, 0, 1), (0.0168424, 1, 3, 0, 1), (-0.00102296, 3, 3, 0, 1),
          (-0.0317791, 0, 3, 1, 1), (0.018604, 1, 0, 2, 1), (-0.00410798, 0, 2, 2, 1), (-0.000606848, 0, 0, 0, 2), (-0.0049819, 1, 0, 0, 2),
          (0.0025983, 2, 0, 0, 2), (-0.000560528, 3, 0, 0, 2), (-0.00163652, 1, 2, 0, 2), (-0.000328787, 1, 6, 0, 2), (0.000116502, 2, 6, 0, 2),
          (0.000690904, 0, 0, 1, 2), (0.00421749, 0, 3, 1, 2), (0.0000565229, 3, 6, 1, 2), (-0.00146564, 0, 3, 2, 2)]
_BS_KQ = [(0.00379368, 0, 0, 0, 0), (0.00886523, 2, 0, 0, 0), (-0.032241, 1, 1, 0, 0), (0.00344778, 0, 2, 0, 0), (-0.0408811, 0, 1, 1, 0),
          (-0.108009, 1, 1, 1, 0), (-0.0885381, 2, 1, 1, 0), (0.188561, 0, 2, 1, 0), (-0.00370871, 1, 0, 0, 1), (0.00513696, 0, 1, 0, 1),
          (0.0209449, 1, 1, 0, 1), (0.00474319, 2, 1, 0, 1), (-0.00723408, 2, 0, 1, 1), (0.00438388, 1, 1, 1, 1), (-0.0269403, 0, 2, 1, 1),
          (0.0558082, 3, 0, 1, 0), (0.0161886, 0, 3, 1, 0), (0.00318086, 1, 3, 1, 0), (0.015896, 0, 0, 2, 0), (0.0471729, 1, 0, 2, 0),
          (0.0196283, 3, 0, 2, 0), (-0.0502782, 0, 1, 2, 0), (-0.030055, 3, 1, 2, 0), (0.0417122, 2, 2, 2, 0), (-0.0397722, 0, 3, 2, 0),
          (-0.00350024, 0, 6, 2, 0), (-0.0106854, 3, 0, 0, 1), (0.00110903, 3, 3, 0, 1), (-0.000313912, 0, 6, 0, 1), (0.0035985, 3, 0, 1, 1),
          (-0.00142121, 0, 6, 1, 1), (-0.00383637, 1, 0, 2, 1), (0.0126803, 0, 2, 2, 1), (-0.00318278, 2, 3, 2, 1), (0.00334268, 0, 6, 2, 1),
          (-0.00183491, 1, 1, 0, 2), (0.000112451, 3, 2, 0, 2), (-0.0000297228, 3, 6, 0, 2), (0.000269551, 1, 0, 1, 2), (0.00083265, 2, 0, 1, 2),
          (0.00155334, 0, 2, 1, 2), (0.000302683, 0, 6, 1, 2), (-0.0001843, 0, 0, 2, 2), (-0.000425399, 0, 3, 2, 2), (0.0000869243, 3, 3, 2, 2),
          (-0.0004689, 0, 6, 2, 2), (0.0000554194, 1, 6, 2, 2)]


def bseries_kt_kq(J, PD, EAR, Z):
    """K_T, K_Q of the Wageningen B-series (Oosterveld & van Oossanen 1975, Rn = 2e6); valid for 0.5 <= P/D <= 1.4,
    0.3 <= A_E/A_0 <= 1.05, Z = 2 to 7, in the first quadrant."""
    J = np.asarray(J, float)
    kt = sum(C * J ** s * PD ** t * EAR ** u * Z ** v for C, s, t, u, v in _BS_KT)
    kq = sum(C * J ** s * PD ** t * EAR ** u * Z ** v for C, s, t, u, v in _BS_KQ)
    return kt, kq


# Wageningen B-series blade outline: c Z / (D A_E/A_0) against r/R (Kuiper 1992, "The Wageningen propeller series", MARIN
# publication 92-001, Table 3.2, Z >= 3) and maximum thickness t / D = A_r - B_r Z
BS_X = np.array([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
BS_C = np.array([1.662, 1.882, 2.050, 2.152, 2.187, 2.144, 1.970, 1.582, 0.0])
BS_AR = np.array([0.0526, 0.0464, 0.0402, 0.0340, 0.0278, 0.0216, 0.0154, 0.0092, 0.0030])
BS_BR = np.array([0.0040, 0.0035, 0.0030, 0.0025, 0.0020, 0.0015, 0.0010, 0.0005, 0.0000])


def bseries_blade(Z, EAR, PD, D=1.0):
    """A Wageningen B-series blade for the BEMT check: chord and thickness from the series tables, constant pitch (the
    series has a reduced pitch at the root of the 4-bladed members, not modelled), the mean-line camber of the series'
    segmental (flat-faced, circular-arc back) sections, f/c = t/(2c) at the outer radii."""
    x = BS_X[:-1].copy()
    c = BS_C[:-1] * EAR / Z
    t = (BS_AR[:-1] - BS_BR[:-1] * Z) / c                     # t / c (thickness is given on D)
    x = np.append(x, 0.99)
    c = np.append(c, 0.25 * c[-1])
    t = np.append(t, t[-1])
    return Blade(Z=Z, D=D, x=x, c=c, PD=np.full_like(x, PD), f=0.5 * t, t=t, xh=0.167, source=f"Wageningen B{Z}-{int(round(100 * EAR))}, P/D {PD}")


# ------------------------------------------------------------------------------------------------ open-water table
class OpenWater:
    """Four-quadrant open-water characteristics, tabulated on a uniform beta grid; vectorised lookup."""

    def __init__(self, D, betas, CT, CQ, scale_T=(1.0, 1.0), scale_Q=(1.0, 1.0)):
        self.D = float(D)
        self.betas = np.asarray(betas, float)
        self.db = float(self.betas[1] - self.betas[0])
        b = self.betas
        # optional level corrections of the forward (|beta| < 90 deg) and reverse shaft halves (bollard data); blended over
        # +-15 deg about beta = +-90 deg (n = 0) so that the locked-propeller point stays continuous
        def blend(s):
            fw = 0.5 * (1 + np.tanh((np.radians(90.0) - np.abs(b)) / np.radians(5.0)))
            return fw * s[0] + (1 - fw) * s[1]
        self.CT = np.asarray(CT, float) * blend(scale_T)
        self.CQ = np.asarray(CQ, float) * blend(scale_Q)
        self.scale_T, self.scale_Q = tuple(scale_T), tuple(scale_Q)
        self.A = 0.25 * math.pi * self.D ** 2
        self.k07 = 0.7 * math.pi * self.D
        # fast lookups: slopes per interval, Python lists for the scalar path
        self.dCT = np.append(np.diff(self.CT), 0.0)
        self.dCQ = np.append(np.diff(self.CQ), 0.0)
        self._b0, self._idb, self._nm2 = float(self.betas[0]), 1.0 / self.db, len(self.betas) - 2
        self._lCT, self._ldCT = self.CT.tolist(), self.dCT.tolist()
        self._lCQ, self._ldCQ = self.CQ.tolist(), self.dCQ.tolist()

    def tt_scalar(self, n: float, Va: float, rho: float):
        """thrust_torque for one propeller (Python floats; the fast path of a two-thruster vessel)."""
        vt = self.k07 * n
        f = (math.atan2(Va, vt) - self._b0) * self._idb
        i = min(int(f), self._nm2)
        w = f - i
        q = 0.5 * rho * (Va * Va + vt * vt) * self.A
        return (self._lCT[i] + w * self._ldCT[i]) * q, (self._lCQ[i] + w * self._ldCQ[i]) * q * self.D

    def coeffs(self, beta):
        f = (np.asarray(beta, float) - self._b0) * self._idb
        i = np.minimum(f.astype(np.int64), self._nm2)
        w = f - i
        return self.CT[i] + w * self.dCT[i], self.CQ[i] + w * self.dCQ[i]

    def thrust_torque(self, n, Va, rho):
        """Thrust [N] (along the positive thrust direction) and the torque [N m] that resists positive rotation, at the shaft
        speed n [rev/s] (positive: the sense of forward thrust) and the advance speed Va [m/s]."""
        vt = self.k07 * n
        q = (0.5 * rho * self.A) * (Va * Va + vt * vt)
        f = (np.arctan2(Va, vt) - self._b0) * self._idb
        i = np.minimum(f.astype(np.int64), self._nm2)
        w = f - i
        return (self.CT[i] + w * self.dCT[i]) * q, (self.CQ[i] + w * self.dCQ[i]) * (q * self.D)

    def kt_kq(self, J):
        return kt_kq(self.betas, self.CT, self.CQ, J)

    def bollard(self):
        """K_T0, K_Q0 forward and reverse (beta = 0, +-180 deg)."""
        kf = (0.7 * math.pi) ** 2 * math.pi / 8
        i0 = int(np.argmin(np.abs(self.betas)))
        return {"KT0_fwd": float(self.CT[i0] * kf), "KQ0_fwd": float(self.CQ[i0] * kf),
                "KT0_rev": float(self.CT[0] * kf), "KQ0_rev": float(self.CQ[0] * kf)}


# ------------------------------------------------------------------------------------------------ motor
@dataclass
class DCMotor:
    ke: float                  # back-EMF constant = torque constant [V s/rad] = [N m/A]
    R: float                   # armature (+ drive, wiring, supply) resistance [ohm]
    Qf: float = 0.0            # friction torque [N m] (no-load current k_t I_0)
    J: float = 1e-5            # rotor + propeller inertia about the shaft [kg m^2]
    I_max: float | None = None # current limit of the drive [A] (None: none)
    source: str = ""

    def torque(self, V, omega):
        # zero command: the drive is off and the armature open (the motor and propeller turn freely; no dynamic braking)
        I = np.where(V == 0.0, 0.0, (V - self.ke * omega) * (1.0 / self.R))
        if self.I_max is not None:
            I = np.clip(I, -self.I_max, self.I_max)
        if self.Qf:
            return self.ke * I - self.Qf * np.tanh(omega / 2.0), I
        return self.ke * I, I


class Propulsor:
    """N thrusters of one kind: DC motor + open-water table, shaft speed as the state.

    ``step(V, Va, dt)``: advance the shaft speeds over dt with the armature voltages V and the advance speeds Va (both (N,)),
    returns thrust T and the motor torque Q_m (on the propeller, about its positive rotation; the body gets -h Q_m)."""

    def __init__(self, ow: OpenWater, motor: DCMotor, N: int, rho: float):
        self.ow, self.m, self.N, self.rho = ow, motor, N, float(rho)
        self.omega = np.zeros(N)
        self.T = np.zeros(N)
        self.Q = np.zeros(N)
        self.Qm = np.zeros(N)
        self.I = np.zeros(N)
        self.angle = np.zeros(N)     # shaft angle [rad] (for the drawing)

    @property
    def rpm(self):
        return self.omega * (60.0 / TWO_PI)

    def step(self, V, Va, dt):
        if self.N <= 4:
            return self._step_scalar(V, Va, dt)
        m, ow = self.m, self.ow
        w = self.omega
        _, Q = ow.thrust_torque(w * (1.0 / TWO_PI), Va, self.rho)
        Qm, I = m.torque(V, w)
        # linearly implicit Euler: d f / d omega = -(k_e^2 / R + d Q/d omega) / J, d Q / d omega ~ 2 |Q / omega| (Q ~ n^2)
        jac = (np.where(V == 0.0, 0.0, m.ke * m.ke / m.R) + 2.0 * np.abs(Q) / np.maximum(np.abs(w), 1.0)) * (dt / m.J)
        w1 = w + (Qm - Q) * (dt / m.J) / (1.0 + jac)
        self.angle = (self.angle + 0.5 * dt * (w + w1)) % TWO_PI
        self.omega = w1
        n1 = w1 * (1.0 / TWO_PI)
        self.T, self.Q = ow.thrust_torque(n1, Va, self.rho)
        self.Qm, self.I = m.torque(V, w1)
        return self.T, self.Qm

    def _step_scalar(self, V, Va, dt):
        """``step`` with Python floats per thruster (the same arithmetic; numpy's overhead dominates for two thrusters)."""
        m, ow, rho = self.m, self.ow, self.rho
        ke, R, J, Qf, Im = m.ke, m.R, m.J, m.Qf, m.I_max
        k2 = ke * ke / R
        T_, Q_, Qm_, I_, w_new, ang = [], [], [], [], [], []
        for i in range(self.N):
            w = float(self.omega[i])
            v, va = float(V[i]), float(Va[i])
            T, Q = ow.tt_scalar(w * (1.0 / TWO_PI), va, rho)
            I = (v - ke * w) / R if v != 0.0 else 0.0
            if Im is not None:
                I = min(max(I, -Im), Im)
            Qm = ke * I - (Qf * math.tanh(w / 2.0) if Qf else 0.0)
            jac = ((k2 if v != 0.0 else 0.0) + 2.0 * abs(Q) / max(abs(w), 1.0)) / J
            w1 = w + dt * (Qm - Q) / J / (1.0 + dt * jac)
            ang.append((float(self.angle[i]) + 0.5 * dt * (w + w1)) % TWO_PI)
            T, Q = ow.tt_scalar(w1 * (1.0 / TWO_PI), va, rho)
            I = (v - ke * w1) / R if v != 0.0 else 0.0
            if Im is not None:
                I = min(max(I, -Im), Im)
            T_.append(T); Q_.append(Q); I_.append(I); w_new.append(w1)
            Qm_.append(ke * I - (Qf * math.tanh(w1 / 2.0) if Qf else 0.0))
        self.omega = np.array(w_new)
        self.angle = np.array(ang)
        self.T, self.Q, self.Qm, self.I = np.array(T_), np.array(Q_), np.array(Qm_), np.array(I_)
        return self.T, self.Qm

    def steady(self, V, Va, iters=60):
        """Steady shaft speed for the voltages V and advance speeds Va (bisection on the torque balance, per thruster)."""
        V = np.broadcast_to(np.asarray(V, float), (self.N,)).copy()
        Va = np.broadcast_to(np.asarray(Va, float), (self.N,)).copy()
        lo = np.full(self.N, -4000.0)
        hi = np.full(self.N, 4000.0)
        for _ in range(iters):
            w = 0.5 * (lo + hi)
            Qm, _ = self.m.torque(V, w)
            _, Q = self.ow.thrust_torque(w / TWO_PI, Va, self.rho)
            g = Qm - Q                                   # decreasing in omega
            lo = np.where(g > 0, w, lo)
            hi = np.where(g > 0, hi, w)
        w = 0.5 * (lo + hi)
        self.omega = w
        self.T, self.Q = self.ow.thrust_torque(w / TWO_PI, Va, self.rho)
        self.Qm, self.I = self.m.torque(V, w)
        return w


def save_json(path, d):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(d, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))


def load_propulsion(path):
    """(OpenWater, DCMotor, dict) from a file written by examples/n_boat/wamv_propeller.py or examples/o_rov/t200_propeller.py."""
    d = json.loads(Path(path).read_text())
    t = d["table"]
    ow = OpenWater(d["blade"]["D"], t["beta"], t["CT"], t["CQ"], tuple(t.get("scale_T", (1, 1))), tuple(t.get("scale_Q", (1, 1))))
    mo = DCMotor(**{k: d["motor"][k] for k in ("ke", "R", "Qf", "J", "I_max", "source") if k in d["motor"]})
    return ow, mo, d
