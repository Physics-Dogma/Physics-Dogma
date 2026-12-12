"""Real-time airframe aerodynamics of the PX4 vehicles: interpolated force / moment coefficient tables.

The tables are trained offline in the LBM wind tunnel (:mod:`src.aero.wind_tunnel`, built by
``scripts/flight/build_aero_tables.py``); here they are only interpolated, so one call costs tens of microseconds
(reduced model of the LBM, see CLAUDE.md). Propellers are not included (``src.aero.propeller``).

Frames and conventions
----------------------
* Body frame = the SDF ``base_link`` frame: x forward, y left, z up (FLU); forces in N, moments in N m about the
  base_link origin (the centre of mass of both models).
* ``v_rel``: velocity of the vehicle relative to the air, in body axes (``v_body - wind_body``) [m/s];
  ``omega``: body angular velocity (p, q, r) about the FLU axes [rad/s].
* RC Cessna angles: ``alpha = atan2(-v_z, v_x)``, ``beta = asin(-v_y / V)`` (the aeronautical angles of the FRD
  frame expressed with FLU components); control deflections [rad]: ``elevator`` > 0 trailing edge down,
  ``aileron`` > 0 left trailing edge down / right up (right wing down), ``rudder`` > 0 trailing edge left (nose
  left), ``flap`` > 0 trailing edges down.
* Coefficients in body axes: ``C_X, C_Y, C_Z = F / (q S)``, ``C_l = M_x / (q S b)``, ``C_m = M_y / (q S c)``,
  ``C_n = M_z / (q S b)`` with ``q = rho V^2 / 2`` (RC Cessna: wing area S, span b, mean aerodynamic chord c;
  x500: reference area and length stored in the table file).

Models
------
* :class:`X500Airframe`: coefficients over the direction of the relative wind on the whole sphere, table in
  azimuth ``psi = atan2(v_y, v_x)`` and elevation ``theta = asin(v_z / V)`` (bilinear, periodic in psi), no rate
  terms (the rotating propellers dominate the angular damping of a multicopter; the frame's own rate damping
  is of order ``rho L^5 omega^2`` and negligible). The frame is a bluff body (Re-insensitive separated flow),
  so the LBM table is used, scaled by the grid correction of the build script.
* :class:`RcCessnaAirframe`: the LBM cannot resolve the attached boundary layers of the wing at the flight
  Reynolds number on a grid that fits the GPU (results/validation/wind_tunnel), so the attached flow is
  modelled with a vortex lattice of the measured planform (:func:`vortex_lattice`; Katz and Plotkin,
  Low-Speed Aerodynamics, 2nd ed., 2001, sec. 12.3; the approach of AVL): lift, side force and moments over
  alpha, their derivatives with respect to beta and the four control deflections, and the rate derivatives
  with respect to ``p b / 2V``, ``q c / 2V``, ``r b / 2V``; plus a viscous drag build-up at the flight Re and
  slender-body (Munk) fuselage moments. The attached lift rounds off to the stall peak given by a C_L,max
  criterion; past the stall (and in reversed flow) the model is the LBM table of the separated flow (one
  alpha row per sideslip value, monotone cubic in alpha within a row, between rows linear in sin^2(beta)
  for the even and in sin(beta) for the odd coefficients, mirror symmetry for beta < 0; LBM control
  increments). The full blend is documented in :class:`RcCessnaAirframe`. The rate derivatives of the wing
  and horizontal tail fade past the stall with the local LBM lift-curve slope (strip theory: the damping
  lift of a strip is proportional to its local slope, so roll damping may reverse). Quasi-steady: no
  unsteady (added-mass, dynamic-stall) effects.
"""

from __future__ import annotations

import bisect
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "aero"
RHO_AIR = 1.225  # [kg/m^3], ISA sea level

# sign of the body-axis coefficients (CX, CY, CZ, Cl, Cm, Cn) under the left-right mirror y -> -y (beta -> -beta)
MIRROR_Y = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])


# ----------------------------------------------------------------------------------------------------------
# Interpolation helpers
# ----------------------------------------------------------------------------------------------------------
def _bracket(nodes: np.ndarray, x: float) -> tuple[int, float]:
    """Index ``i`` and weight ``t`` with ``x = (1 - t) nodes[i] + t nodes[i + 1]`` (clamped to the ends)."""
    n = len(nodes)
    if n == 1:
        return 0, 0.0
    if x <= nodes[0]:
        return 0, 0.0
    if x >= nodes[-1]:
        return n - 2, 1.0
    i = int(np.searchsorted(nodes, x)) - 1
    return i, (x - nodes[i]) / (nodes[i + 1] - nodes[i])


def interp_row(nodes: np.ndarray, values: np.ndarray, x: float, periodic: bool) -> np.ndarray:
    """Linear interpolation of ``values`` (n, k) over ``nodes`` [deg]; periodic with period 360 when the row
    covers the circle (nodes from -180 to 180 with equal end values)."""
    if periodic:
        x = (x + 180.0) % 360.0 - 180.0
    i, t = _bracket(nodes, x)
    if len(nodes) == 1:
        return values[0]
    return (1.0 - t) * values[i] + t * values[i + 1]


def _wrap180(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


# ----------------------------------------------------------------------------------------------------------
# Vortex lattice
# ----------------------------------------------------------------------------------------------------------
@dataclass
class LiftingSurface:
    """Lifting surface for :func:`vortex_lattice`: leading-edge points (n, 3) along the span, chords (n,) and
    incidences (n,) [rad] (chord from the leading edge along ``(-cos i, 0, -sin i)``: positive incidence =
    leading edge up), ``group`` name (e.g. "wing", "htail", "vtail"). A vertical surface has its stations
    along z and zero incidence."""

    name: str
    le: np.ndarray
    chord: np.ndarray
    group: str
    incidence: np.ndarray | None = None


def _vlm_mesh(surfaces: list[LiftingSurface], n_chord: int, span_step: float):
    bound_a, bound_b, ctrl, normal, group = [], [], [], [], []
    for s in surfaces:
        le = np.asarray(s.le, dtype=np.float64)
        ch = np.asarray(s.chord, dtype=np.float64)
        inc = np.zeros(len(le)) if s.incidence is None else np.asarray(s.incidence, dtype=np.float64)
        cdir = np.stack([-np.cos(inc), np.zeros_like(inc), -np.sin(inc)], axis=1)
        for k in range(len(le) - 1):
            seg = np.linalg.norm(le[k + 1] - le[k])
            ns = max(1, int(math.ceil(seg / span_step)))
            for j in range(ns):
                t0, t1 = j / ns, (j + 1) / ns
                pa = le[k] + t0 * (le[k + 1] - le[k])
                pb = le[k] + t1 * (le[k + 1] - le[k])
                ca = (ch[k] + t0 * (ch[k + 1] - ch[k])) * (cdir[k] + t0 * (cdir[k + 1] - cdir[k]))
                cb = (ch[k] + t1 * (ch[k + 1] - ch[k])) * (cdir[k] + t1 * (cdir[k + 1] - cdir[k]))
                for i in range(n_chord):
                    f0, f1 = i / n_chord, (i + 1) / n_chord
                    # panel corners (chord vectors ca, cb from the leading edge)
                    a0 = pa + f0 * ca
                    b0 = pb + f0 * cb
                    a1 = pa + f1 * ca
                    b1 = pb + f1 * cb
                    qa = a0 + 0.25 * (a1 - a0)
                    qb = b0 + 0.25 * (b1 - b0)
                    cp = 0.5 * ((a0 + 0.75 * (a1 - a0)) + (b0 + 0.75 * (b1 - b0)))
                    n = np.cross(b1 - a0, a1 - b0)
                    n /= np.linalg.norm(n)
                    bound_a.append(qa)
                    bound_b.append(qb)
                    ctrl.append(cp)
                    normal.append(n)
                    group.append(s.group)
    return (np.array(bound_a), np.array(bound_b), np.array(ctrl), np.array(normal), np.array(group))


def _segment_velocity(p: np.ndarray, a: np.ndarray, b: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """Velocity at points ``p`` (m, 3) induced by unit-circulation segments ``a -> b`` (n, 3) (Biot-Savart),
    (m, n, 3)."""
    r1 = p[:, None, :] - a[None, :, :]
    r2 = p[:, None, :] - b[None, :, :]
    r0 = (b - a)[None, :, :]
    c = np.cross(r1, r2)
    c2 = np.sum(c * c, axis=-1)
    n1 = np.linalg.norm(r1, axis=-1)
    n2 = np.linalg.norm(r2, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.sum(r0 * (r1 / n1[..., None] - r2 / n2[..., None]), axis=-1) / (4.0 * math.pi * c2)
    k = np.where(c2 > eps * np.sum(r0 * r0, axis=-1), k, 0.0)
    return k[..., None] * c


def _horseshoe_velocity(p, a, b, far: float = 1.0e3):
    """Unit horseshoe vortices: bound segment a -> b, trailing legs to x = -far (downstream for forward flight)."""
    ainf = a.copy()
    ainf[:, 0] = -far
    binf = b.copy()
    binf[:, 0] = -far
    return _segment_velocity(p, ainf, a) + _segment_velocity(p, a, b) + _segment_velocity(p, b, binf)


_VLM_CACHE: dict = {}


def vortex_lattice(surfaces: list[LiftingSurface], v_rel: np.ndarray, omega: np.ndarray, rho: float = 1.0,
                   n_chord: int = 4, span_step: float = 0.02, controls: list | None = None) -> dict:
    """Horseshoe vortex lattice (Katz and Plotkin 2001, sec. 12.3): bound vortices on the panel quarter
    chords, trailing legs along body -x, flow tangency at the three-quarter-chord points with the local air
    velocity ``-(v_rel + omega x r)``, forces by Kutta-Joukowski on the bound segments with the local velocity
    including the induced velocity. ``controls``: list of ``(mask_fn, axis, angle)``; the normals of the panels
    with ``mask_fn(ctrl_points, groups)`` true are rotated by ``angle`` about ``axis`` (linearised control
    deflection, as in AVL). Returns the total force / moment (body axes, about the origin) and per surface
    group."""
    key = (tuple((s.name, np.asarray(s.le).tobytes(), np.asarray(s.chord).tobytes(),
                  None if s.incidence is None else np.asarray(s.incidence).tobytes()) for s in surfaces),
           n_chord, span_step)
    if key not in _VLM_CACHE:
        A, B, P, N, G = _vlm_mesh(surfaces, n_chord, span_step)
        _VLM_CACHE[key] = (A, B, P, N, G, _horseshoe_velocity(P, A, B), _horseshoe_velocity(0.5 * (A + B), A, B))
    A, B, P, N, G, HP, HM = _VLM_CACHE[key]
    if controls:
        N = N.copy()
        for mask_fn, axis, angle in controls:
            m = mask_fn(P, G)
            if np.any(m) and angle != 0.0:
                k = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
                K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
                Rm = np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * K @ K
                N[m] = N[m] @ Rm.T
    v_rel = np.asarray(v_rel, dtype=np.float64)
    omega = np.asarray(omega, dtype=np.float64)
    vin = -(v_rel[None, :] + np.cross(omega[None, :], P))
    aic = np.einsum("mnk,mk->mn", HP, N)
    gam = np.linalg.solve(aic, -np.sum(vin * N, axis=1))
    mid = 0.5 * (A + B)
    vloc = -(v_rel[None, :] + np.cross(omega[None, :], mid))
    vloc = vloc + np.einsum("mnk,n->mk", HM, gam)
    F = rho * gam[:, None] * np.cross(vloc, B - A)
    M = np.cross(mid, F)
    out = {"F": F.sum(axis=0), "M": M.sum(axis=0), "groups": {}}
    for g in np.unique(G):
        m = G == g
        out["groups"][str(g)] = (F[m].sum(axis=0), M[m].sum(axis=0))
    return out


def vlm_derivatives(surfaces: list[LiftingSurface], S: float, b: float, c: float, alphas_deg, d_hat: float = 0.01,
                    **kw) -> dict:
    """Rate derivatives of the six body-axis coefficients with respect to ``p b / 2V``, ``q c / 2V``,
    ``r b / 2V`` (central differences, V = 1) at the angles of attack ``alphas_deg``, per surface group, and
    the lift-curve slope ``dC_L / d alpha`` [1/rad] at alpha = 0. Returns ``{"alpha_deg", "groups",
    "D": (n_alpha, n_groups, 6, 3), "CLa"}``."""
    groups = sorted({s.group for s in surfaces})
    scale = np.array([1, 1, 1, b, c, b], dtype=np.float64)
    qs = 0.5 * S
    D = np.zeros((len(alphas_deg), len(groups), 6, 3))
    rate_ref = np.array([2.0 / b, 2.0 / c, 2.0 / b])
    for ia, a in enumerate(alphas_deg):
        ar = math.radians(a)
        v = np.array([math.cos(ar), 0.0, -math.sin(ar)])
        for k in range(3):
            res = []
            for sgn in (1.0, -1.0):
                om = np.zeros(3)
                om[k] = sgn * d_hat * rate_ref[k]
                res.append(vortex_lattice(surfaces, v, om, **kw)["groups"])
            for ig, g in enumerate(groups):
                f1, m1 = res[0][g]
                f0, m0 = res[1][g]
                D[ia, ig, :, k] = np.concatenate([f1 - f0, m1 - m0]) / (qs * scale) / (2.0 * d_hat)
    cl = []
    for a in (-1.0, 1.0):
        ar = math.radians(a)
        r = vortex_lattice(surfaces, np.array([math.cos(ar), 0.0, -math.sin(ar)]), np.zeros(3), **kw)
        F = r["F"] / qs
        cl.append(F[2] * math.cos(ar) + F[0] * math.sin(ar))  # lift, FLU direction (sin a, 0, cos a)
    return {"alpha_deg": np.asarray(alphas_deg, dtype=np.float64), "groups": groups, "D": D,
            "CLa": (cl[1] - cl[0]) / math.radians(2.0)}


# ----------------------------------------------------------------------------------------------------------
# x500
# ----------------------------------------------------------------------------------------------------------
class X500Airframe:
    """Drag force and moment of the x500 frame (no propellers) for relative wind from any direction.

    Table ``C (n_theta, n_psi, 6)`` of body-axis coefficients over elevation ``theta`` [-90, 90] deg and
    azimuth ``psi`` [-180, 180] deg of the relative velocity ``v_rel``. The force is interpolated as its drag
    component along the wind (a smooth scalar, rebuilt along the actual wind direction) plus the remaining
    cross-wind vector, both bilinear in (theta, psi); the moments bilinear. This keeps the drag magnitude
    between nodes (component-wise interpolation of a vector that turns with the wind shortens it).
    ``C`` carries the grid correction of the build script (6 mm table scaled by the 3 mm / 6 mm drag ratios
    of horizontal and vertical wind, blended with the elevation); ``raw=True`` uses the 6 mm LBM data."""

    def __init__(self, path: str | Path | None = None, rho: float = RHO_AIR, raw: bool = False):
        path = Path(path) if path is not None else DATA / "x500_airframe.npz"
        d = np.load(path)
        self.theta = d["theta_deg"].astype(np.float64)
        self.psi = d["psi_deg"].astype(np.float64)
        self.C = d["C_raw" if raw and "C_raw" in d else "C"].astype(np.float64)
        self.S = float(d["S_ref"])
        self.L = float(d["L_ref"])
        self.rho = float(rho)
        self._scale = np.array([1.0, 1.0, 1.0, self.L, self.L, self.L])
        th, ps = np.meshgrid(np.radians(self.theta), np.radians(self.psi), indexing="ij")
        dn = np.stack([np.cos(th) * np.cos(ps), np.cos(th) * np.sin(ps), np.sin(th)], axis=-1)
        drag = -np.sum(self.C[..., :3] * dn, axis=-1)
        # table of (drag, cross-wind force (3), moments (3))
        self._T = np.concatenate([drag[..., None], self.C[..., :3] + drag[..., None] * dn, self.C[..., 3:]], axis=-1)

    def coefficients(self, psi_deg: float, theta_deg: float) -> np.ndarray:
        it, tt = _bracket(self.theta, theta_deg)
        ip, tp = _bracket(self.psi, (psi_deg + 180.0) % 360.0 - 180.0)
        T = self._T
        r0 = (1 - tp) * T[it, ip] + tp * T[it, ip + 1]
        r1 = (1 - tp) * T[it + 1, ip] + tp * T[it + 1, ip + 1]
        t = (1 - tt) * r0 + tt * r1
        p, h = math.radians(psi_deg), math.radians(theta_deg)
        d = np.array([math.cos(h) * math.cos(p), math.cos(h) * math.sin(p), math.sin(h)])
        return np.concatenate([-t[0] * d + t[1:4], t[4:]])

    def wrench(self, v_rel, omega=None) -> tuple[np.ndarray, np.ndarray]:
        """Body-frame force [N] and moment [N m] (about the base_link origin) for the relative velocity
        ``v_rel`` [m/s] (body FLU). ``omega`` is accepted for interface symmetry and ignored."""
        vx, vy, vz = float(v_rel[0]), float(v_rel[1]), float(v_rel[2])
        V2 = vx * vx + vy * vy + vz * vz
        if V2 < 1e-12:
            return np.zeros(3), np.zeros(3)
        V = math.sqrt(V2)
        c = self.coefficients(math.degrees(math.atan2(vy, vx)), math.degrees(math.asin(max(-1.0, min(1.0, vz / V)))))
        qS = 0.5 * self.rho * V2 * self.S
        w = qS * c * self._scale
        return w[:3], w[3:]


# ----------------------------------------------------------------------------------------------------------
# RC Cessna
# ----------------------------------------------------------------------------------------------------------
CONTROLS = ("elevator", "aileron", "rudder", "flap")
# body-axis coefficients that are even under the left-right mirror (C_X, C_Z, C_m: the longitudinal channel)
_EVEN = MIRROR_Y > 0.0


def _smoothstep(x0: float, x1: float, x: float) -> float:
    """1 below x0, 0 above x1, cosine in between (zero slope at both ends)."""
    if x <= x0:
        return 1.0
    if x >= x1:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * (x - x0) / (x1 - x0)))


def pchip_slopes(x: np.ndarray, y: np.ndarray, periodic: bool) -> np.ndarray:
    """Node slopes of the monotone piecewise-cubic Hermite interpolant (Fritsch and Carlson 1980, the PCHIP
    weights of Fritsch and Butland 1984) of ``y`` (n, k) over ``x`` (n,): zero slope at local extrema of the
    data, so the curve has no overshoot between nodes. Periodic rows (equal end values) wrap the end slope."""
    n = len(x)
    m = np.zeros_like(y)
    if n < 2:
        return m
    h = np.diff(x)
    d = np.diff(y, axis=0) / h[:, None]
    if n == 2:
        m[:] = d[0]
        return m

    def inner(hl, hr, dl, dr):
        w1, w2 = 2.0 * hr + hl, hr + 2.0 * hl
        ok = dl * dr > 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (w1 + w2) / (w1 / np.where(ok, dl, 1.0) + w2 / np.where(ok, dr, 1.0))
        return np.where(ok, s, 0.0)

    m[1:-1] = inner(h[:-1, None], h[1:, None], d[:-1], d[1:])
    if periodic:
        m[0] = m[-1] = inner(h[-1], h[0], d[-1], d[0])
    else:
        m[0], m[-1] = d[0], d[-1]
    return m


class _Row:
    """One LBM alpha row: nodes [deg], coefficients (n, 6), PCHIP slopes, periodic flag."""

    __slots__ = ("x", "xl", "y", "m", "periodic")

    def __init__(self, x: np.ndarray, y: np.ndarray, periodic: bool):
        self.x, self.y, self.periodic = x, y, periodic
        self.xl = x.tolist()
        self.m = pchip_slopes(x, y, periodic)

    def __call__(self, a: float) -> np.ndarray:
        x = self.xl
        n = len(x)
        if n == 1:
            return self.y[0]
        if self.periodic:
            a = (a + 180.0) % 360.0 - 180.0
        if a <= x[0]:
            return self.y[0]
        if a >= x[-1]:
            return self.y[-1]
        i = bisect.bisect_right(x, a) - 1
        h = x[i + 1] - x[i]
        t = (a - x[i]) / h
        t2 = t * t
        t3 = t2 * t
        y, m = self.y, self.m
        return ((2.0 * t3 - 3.0 * t2 + 1.0) * y[i] + ((t3 - 2.0 * t2 + t) * h) * m[i]
                + (3.0 * t2 - 2.0 * t3) * y[i + 1] + ((t3 - t2) * h) * m[i + 1])


def _lerp_index(nodes: list, x: float) -> tuple[int, float]:
    """Clamped bracket of ``x`` in the sorted list ``nodes`` (index, weight)."""
    if x <= nodes[0]:
        return 0, 0.0
    if x >= nodes[-1]:
        return len(nodes) - 2, 1.0
    i = bisect.bisect_right(nodes, x) - 1
    return i, (x - nodes[i]) / (nodes[i + 1] - nodes[i])


class RcCessnaAirframe:
    """Airframe forces of the PX4 RC Cessna (see the module docstring): attached-flow model (vortex lattice,
    viscous drag build-up, slender-body fuselage moments) with a C_L,max stall criterion, blended into the
    LBM table of the separated flow.

    Pieces (body-axis coefficient vectors ``(C_X, C_Y, C_Z, C_l, C_m, C_n)``):

    * ``S(alpha, beta, delta) = C_LBM(alpha, beta) + Delta C_LBM(alpha, delta)``: the LBM table (raw, as
      measured) plus the LBM control increments; right for separated flow.
    * ``A(alpha, beta, delta)``: attached flow. Longitudinal part at beta = 0: vortex-lattice lift and induced
      drag evaluated at the effective angle ``alpha_e(alpha)`` (below), pitching moment of the lattice and the
      fuselage (Munk) at the true alpha, control increments of the lattice, viscous drag
      ``C_D0 + K C_L^2`` along the relative wind; lateral part linear in beta (lattice and Munk yaw moment).

    Blend, with the stall weight ``w_s(alpha)`` and the sideslip weight ``w_b(beta)``:

    * longitudinal channel (C_X, C_Z, C_m): ``C = S + w_s cos^2(beta) (A - S(alpha, 0, delta))``, i.e. the
      LBM table plus the attached-flow correction of the LBM measured at beta = 0, scaled by the dynamic
      pressure of the flow normal to the span (independence principle of yawed wings: alpha is already the
      angle in the plane normal to the span, so the stall angle does not change with sideslip). This keeps the
      sideslip effects the LBM resolves (fuselage cross flow) and the attached lift the LBM misses. ``S`` is
      the LBM table minus its friction-drag excess at every angle, ``Delta C_X = C_D0,excess u_x |u_x|``
      (``u_x`` the chordwise component of the flow direction): the coarse-grid LBM carries the same chordwise
      excess (-0.40 to -0.53) from -15 to +40 deg, attached or stalled, so the excess is a wall-resolution
      error and not a flow regime; broadside flow (``u_x = 0``) keeps the LBM value. A first version removed it
      only in attached flow and left a stalled wing at 20 deg with C_D 0.73 (about 0.3 expected) and tail-first
      flight with 0.42 (0.05 to 0.1 expected).
    * lateral channel (C_Y, C_l, C_n): ``C = S + w_s w_b (A - S)``.

    Stall criterion (``scripts/flight/build_aero_tables.py``, values in ``rc_cessna_airframe.json``): the wing
    lift of the lattice reaches ``C_L,max = 0.9 c_l,max`` (Raymer, Aircraft Design, 5th ed., 2012, ch. 12:
    clean maximum lift of an unswept wing of high aspect ratio) with ``c_l,max = 1.3`` (thin cambered
    section at the flight Re of 1.6e5; low-Re section data give 1.2 to 1.4) and ``C_L,min = 0.9 c_l,min``,
    ``c_l,min = -0.6`` (cambered sections stall early at negative incidence). Lift curve: ``alpha_e = alpha``
    between the onsets ``alpha_on-``, ``alpha_on+`` (85 % of the stall lift); beyond, ``alpha_e`` rounds
    off quadratically and stops at the peak angles ``alpha_s-``, ``alpha_s+`` (zero lift slope there,
    constant beyond), so the attached lift rises monotonically to its maximum (about +10 deg, total C_L 1.2;
    about -14 deg, C_L -0.66). ``w_s`` is 1 between the peaks and falls to 0 (cosine, zero slope at both
    ends) over 10 deg past each peak, so the lift peaks with a continuous slope and decays smoothly to the
    LBM post-stall level. ``w_b`` falls from 1 to 0 (cosine) over +-8 deg around the stall of the vertical
    tail (its Helmbold lift slope at 1.55 x the geometric aspect ratio reaching C_L,max = 1.0 of a
    low-aspect-ratio surface: about 19 deg), where the linear sideslip derivatives of the lattice stop being
    valid; beyond it the lateral coefficients are those of the LBM.

    Assumed: quasi-steady flow (no dynamic stall, no stall hysteresis), stall angles independent of the
    sideslip and of the control deflections (the control increments are added on top), the LBM resolves the
    separated flow on its 12 mm grid (its lift slope in attached flow is about 4x too low, which is why the
    attached model is used); the stall angles are uncertain by about +-2 deg (c_l,max +-0.1).
    ``lbm_only=True`` evaluates the LBM table alone (raw full-model data, ``S``, plus rate terms)."""

    def __init__(self, path: str | Path | None = None, rho: float = RHO_AIR, lbm_only: bool = False):
        path = Path(path) if path is not None else DATA / "rc_cessna_airframe.npz"
        d = np.load(path, allow_pickle=False)
        self.rho = float(rho)
        self.lbm_only = bool(lbm_only)
        self.S, self.b, self.c = float(d["S_ref"]), float(d["b_ref"]), float(d["c_ref"])
        self._scale = np.array([1.0, 1.0, 1.0, self.b, self.c, self.b])
        # LBM static rows: beta values (>= 0) and, per row, alpha nodes / coefficients (padded, with counts)
        self.beta_rows = d["beta_rows_deg"].astype(np.float64)
        self._sb = np.sin(np.radians(self.beta_rows)).tolist()
        self._sb2 = [s * s for s in self._sb]
        n = d["row_count"].astype(int)
        A = d["row_alpha_deg"].astype(np.float64)
        Cr = d["row_C"].astype(np.float64)
        self.rows = [_Row(A[k, : n[k]].copy(), Cr[k, : n[k]].copy(), bool(d["row_periodic"][k])) for k in range(len(n))]
        # LBM control increments at beta = 0: (alpha nodes, reference deflection [deg] per control, dC)
        self.lbm_ctrl_alpha = d["lbm_ctrl_alpha_deg"].astype(np.float64)
        self._lca = self.lbm_ctrl_alpha.tolist()
        self.lbm_ctrl_ref = d["lbm_ctrl_ref_deg"].astype(np.float64)  # (4,)
        self.lbm_ctrl_dC = d["lbm_ctrl_dC"].astype(np.float64)  # (4, n_alpha, 6)
        # attached-flow model over alpha: C0, dC/dbeta, dC/ddelta (4 controls), rate derivatives
        self.att_alpha = d["att_alpha_deg"].astype(np.float64)
        self._aa = self.att_alpha.tolist()
        self.att_C0 = d["att_C0"].astype(np.float64)
        self.att_Cb = d["att_Cbeta"].astype(np.float64)
        self.att_Cd = d["att_Cdelta"].astype(np.float64)  # (n, 4, 6)
        self.rate_D = d["rate_D"].astype(np.float64)  # (n, G, 6, 3)
        self.rate_scaled = d["rate_scaled"].astype(bool)  # (G,)
        self.CD0 = float(d["CD0"])
        self.Kp = float(d["K_profile"])
        self.munk = d["munk"].astype(np.float64)  # (dCm/dalpha, dCn/dbeta) of the fuselage, FLU, per rad
        # attached table in wind axes at beta = 0: lift, (induced) drag of the lattice and pitching moment
        ar = np.radians(self.att_alpha)
        C0 = self.att_C0
        self._attL = (C0[:, 2] * np.cos(ar) + C0[:, 0] * np.sin(ar)).tolist()
        self._attD = (-C0[:, 0] * np.cos(ar) + C0[:, 2] * np.sin(ar)).tolist()
        self._attCm = C0[:, 4].tolist()
        # stall: (negative peak, negative onset, positive onset, positive peak) [deg], post-stall band widths
        # (negative, positive) [deg], sideslip band (start, end) [deg]
        self.stall_alpha = d["stall_alpha_deg"].astype(np.float64)
        self.stall_band = d["stall_band_deg"].astype(np.float64)
        self.sideslip_band = d["sideslip_band_deg"].astype(np.float64)
        self._stall = tuple(float(x) for x in self.stall_alpha)
        self.k_alpha = d["slope_alpha_deg"].astype(np.float64)
        self.k_val = d["slope_factor"].astype(np.float64)
        self.cx_excess = float(d["lbm_cd0_excess"])

    # -------------------------------------------------------------- pieces
    def static_lbm(self, alpha_deg: float, beta_deg: float, raw: bool = False) -> np.ndarray:
        """LBM table at (alpha, beta), blockage-corrected. Unless ``raw``, minus the friction excess of the
        under-resolved boundary layers at every angle, ``Delta C_X = C_D0,excess u_x |u_x|`` (class docstring)."""
        c = self._static_lbm(alpha_deg, beta_deg)
        if not raw:
            ux = math.cos(math.radians(alpha_deg)) * math.cos(math.radians(beta_deg))
            c = c.copy()
            c[0] += self.cx_excess * ux * abs(ux)
        return c

    def _static_lbm(self, alpha_deg: float, beta_deg: float) -> np.ndarray:
        ab = min(abs(beta_deg), 90.0)
        s = math.sin(math.radians(ab))
        sb = self._sb
        j = min(bisect.bisect_right(sb, s) - 1, len(sb) - 1)
        c = self.rows[j](alpha_deg)
        if j + 1 < len(self.rows) and s > sb[j]:
            to = (s - sb[j]) / (sb[j + 1] - sb[j])
            te = (s * s - self._sb2[j]) / (self._sb2[j + 1] - self._sb2[j])
            c = c + np.where(_EVEN, te, to) * (self.rows[j + 1](alpha_deg) - c)
        return c if beta_deg >= 0.0 else c * MIRROR_Y

    def lbm_control_increment(self, alpha_deg: float, defl: np.ndarray) -> np.ndarray:
        """LBM control increments (beta = 0), linear in the deflection, mirror images for negative aileron /
        rudder, clamped outside the trained alpha range."""
        dc = np.zeros(6)
        if not np.any(defl):
            return dc
        i, t = _lerp_index(self._lca, (alpha_deg + 180.0) % 360.0 - 180.0)
        for k, v in enumerate(defl):
            if v == 0.0:
                continue
            row = (1 - t) * self.lbm_ctrl_dC[k, i] + t * self.lbm_ctrl_dC[k, i + 1]
            r = math.degrees(v) / self.lbm_ctrl_ref[k]
            if CONTROLS[k] in ("aileron", "rudder") and r < 0.0:
                dc += -r * row * MIRROR_Y
            else:
                dc += r * row
        return dc

    def effective_alpha(self, alpha_deg: float) -> float:
        """Angle at which the attached lift is evaluated: the true angle between the stall onsets, rounded off
        quadratically beyond them, constant past the peaks (zero lift slope at the peak)."""
        n_peak, n_on, p_on, p_peak = self._stall
        a = alpha_deg
        if a > p_on:
            d = p_peak - p_on
            x = min(a - p_on, d)
            return p_on + x - x * x / (2.0 * d)
        if a < n_on:
            d = n_on - n_peak
            x = min(n_on - a, d)
            return n_on - x + x * x / (2.0 * d)
        return a

    def weight(self, alpha_deg: float, beta_deg: float = 0.0) -> float:
        """Stall weight ``w_s(alpha)`` (1 = attached flow on the wing, 0 = separated); independent of the
        sideslip (``beta_deg`` unused) by the independence principle."""
        if self.lbm_only:
            return 0.0
        n_peak, _, _, p_peak = self._stall
        a = (alpha_deg + 180.0) % 360.0 - 180.0
        if a >= 0.5 * (n_peak + p_peak):
            return _smoothstep(p_peak, p_peak + self.stall_band[1], a)
        return _smoothstep(-n_peak, -n_peak + self.stall_band[0], -a)

    def sideslip_weight(self, beta_deg: float) -> float:
        """Validity weight ``w_b(beta)`` of the linear lateral derivatives of the lattice."""
        return _smoothstep(self.sideslip_band[0], self.sideslip_band[1], abs(beta_deg))

    def attached(self, alpha_deg: float, beta_deg: float, defl: np.ndarray) -> np.ndarray:
        """Attached-flow coefficients ``A``: longitudinal part at beta = 0 (lattice lift and induced drag at the
        effective angle, pitching moment, Munk moment, controls, viscous drag ``C_D0 + K C_L^2`` along the
        wind), lateral part linear in beta and the deflections."""
        a = alpha_deg
        i, t = _lerp_index(self._aa, a)
        ie, te = _lerp_index(self._aa, self.effective_alpha(a))
        L = (1 - te) * self._attL[ie] + te * self._attL[ie + 1]
        Di = (1 - te) * self._attD[ie] + te * self._attD[ie + 1]
        cm = (1 - t) * self._attCm[i] + t * self._attCm[i + 1] + self.munk[0] * math.radians(a)
        c = ((1 - t) * self.att_Cb[i] + t * self.att_Cb[i + 1]) * math.radians(beta_deg)
        if np.any(defl):
            c = c + defl @ ((1 - t) * self.att_Cd[i] + t * self.att_Cd[i + 1])
        c[5] += self.munk[1] * math.radians(beta_deg)
        ar = math.radians(a)
        ca, sa = math.cos(ar), math.sin(ar)
        cl = L + c[2] * ca + c[0] * sa  # lift including the control increments (FLU direction (sin a, 0, cos a))
        D = Di + self.CD0 + self.Kp * cl * cl
        c[0] += L * sa - D * ca
        c[2] += L * ca + D * sa
        c[4] += cm
        return c

    def slope_factor(self, alpha_deg: float) -> float:
        i, t = _bracket(self.k_alpha, _wrap180(alpha_deg))
        return float((1 - t) * self.k_val[i] + t * self.k_val[min(i + 1, len(self.k_val) - 1)])

    def rate_increment(self, alpha_deg: float, w: float, p_hat: float, q_hat: float, r_hat: float) -> np.ndarray:
        """Rate damping: VLM derivatives; the wing and horizontal-tail parts scale with
        ``w + (1 - w) k(alpha)``, k the LBM lift-curve slope relative to the attached slope."""
        a = float(np.clip(alpha_deg, self.att_alpha[0], self.att_alpha[-1]))
        i, t = _bracket(self.att_alpha, a)
        D = (1 - t) * self.rate_D[i] + t * self.rate_D[min(i + 1, len(self.att_alpha) - 1)]  # (G, 6, 3)
        k = w + (1.0 - w) * self.slope_factor(alpha_deg)
        sc = np.where(self.rate_scaled, k, 1.0)
        return np.einsum("g,gij,j->i", sc, D, np.array([p_hat, q_hat, r_hat]))

    # -------------------------------------------------------------- full model
    def coefficients(self, v_rel, omega=(0.0, 0.0, 0.0), aileron=0.0, elevator=0.0, rudder=0.0, flap=0.0):
        """Body-axis coefficients (C_X, C_Y, C_Z, C_l, C_m, C_n), alpha and beta [deg]."""
        vx, vy, vz = float(v_rel[0]), float(v_rel[1]), float(v_rel[2])
        V = math.sqrt(vx * vx + vy * vy + vz * vz)
        if V < 1e-9:
            return np.zeros(6), 0.0, 0.0
        alpha = math.degrees(math.atan2(-vz, vx))
        beta = math.degrees(math.asin(max(-1.0, min(1.0, -vy / V))))
        defl = np.array([elevator, aileron, rudder, flap], dtype=np.float64)
        dlbm = self.lbm_control_increment(alpha, defl)
        c = self.static_lbm(alpha, beta) + dlbm  # separated flow: LBM table less its friction excess
        ws = self.weight(alpha)
        if ws > 0.0:
            att = self.attached(alpha, beta, defl)
            if beta != 0.0:
                ref = np.where(_EVEN, self.static_lbm(alpha, 0.0) + dlbm, c)
                cb = math.cos(math.radians(beta))
                W = np.where(_EVEN, ws * cb * cb, ws * self.sideslip_weight(beta))
                c = c + W * (att - ref)
            else:
                c = c + ws * (att - c)
        p, q, r = float(omega[0]), float(omega[1]), float(omega[2])
        if p != 0.0 or q != 0.0 or r != 0.0:
            c = c + self.rate_increment(alpha, ws, p * self.b / (2 * V), q * self.c / (2 * V), r * self.b / (2 * V))
        return c, alpha, beta

    def wrench(self, v_rel, omega=(0.0, 0.0, 0.0), aileron: float = 0.0, elevator: float = 0.0,
               rudder: float = 0.0, flap: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Body-frame force [N] and moment [N m] about the base_link origin (FLU)."""
        c, _, _ = self.coefficients(v_rel, omega, aileron, elevator, rudder, flap)
        vx, vy, vz = float(v_rel[0]), float(v_rel[1]), float(v_rel[2])
        w = 0.5 * self.rho * (vx * vx + vy * vy + vz * vz) * self.S * c * self._scale
        return w[:3], w[3:]


def load_settings(vehicle: str) -> dict:
    """Training settings and statistics stored next to a table (``data/aero/<vehicle>_airframe.json``)."""
    return json.loads((DATA / f"{vehicle}_airframe.json").read_text())
