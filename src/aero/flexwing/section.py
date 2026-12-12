"""Wing sections of the flexible-wing glider: airfoil geometry and thin-walled section properties.

Airfoil: NACA 4-digit (Abbott and von Doenhoff, Theory of Wing Sections, 1959, sec. 6.4: thickness and
camber-line equations, closed trailing edge with the -0.1036 x^4 coefficient). Zero-lift angle and
moment coefficient about the quarter chord from thin-airfoil theory (Abbott and von Doenhoff sec. 4.3):

    alpha_L0 = -(1/pi) int_0^pi (dz/dx)(cos t - 1) dt,     C_m,c/4 = (pi/4) (A_2 - A_1),
    A_n = (2/pi) int_0^pi (dz/dx) cos(n t) dt,   x = (1 - cos t) / 2.

Structural section (per unit span, linear elastic, thin walled; Megson, Aircraft Structures for Engineering
Students, 5th ed., 2013, chapters 16 to 18):

* skin: closed contour of the airfoil surface with thickness ``t``, modulus ``E``, shear modulus ``G``;
* spar: either two caps (booms, top and bottom, area ``w t`` each) with a shear web between them (mass and
  bending only; left out of the torsion and shear-centre analysis, which treats the section as one cell), or a
  round tube on the camber line (bending about its own axis plus the offset, its own torsion cell added);
* foam core filling the airfoil (bending, torsion by Saint-Venant's approximation ``J = A^4 / (40 I_p)``,
  mass);
* extra non-structural masses (servos, covering) as point masses per unit span.

Results: flapwise and chordwise bending stiffness about the modulus-weighted centroid, the torsion stiffness
of the closed cell by Bredt-Batho ``GJ = 4 A^2 / oint ds / (G t)`` plus the foam and the tube, the shear centre
of the closed cell (open-section shear flow of a vertical shear force plus the constant flow that cancels the
twist, Megson sec. 17.3) averaged with the core's centroid and the tube's axis by their torsion stiffness (an
approximation for the parallel torsion paths), the mass, centre of mass and the polar mass moment of inertia
about the shear centre.

Section coordinates: ``x`` along the chord from the leading edge (aft positive) as a fraction of the chord,
``z`` up.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


# ----------------------------------------------------------------------------------------------------------
# Airfoil
# ----------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Naca4:
    """NACA 4-digit airfoil ``mptt``: max camber ``m`` (fraction of chord) at ``p``, thickness ``t``."""

    m: float = 0.02
    p: float = 0.4
    t: float = 0.09

    @classmethod
    def from_code(cls, code: str) -> "Naca4":
        return cls(int(code[0]) / 100.0, int(code[1]) / 10.0, int(code[2:]) / 100.0)

    @property
    def name(self) -> str:
        return f"NACA {round(100 * self.m):d}{round(10 * self.p):d}{round(100 * self.t):02d}"

    def thickness(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, float)
        return 5.0 * self.t * (0.2969 * np.sqrt(np.maximum(x, 0.0)) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3
                               - 0.1036 * x**4)

    def camber(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Camber line ``z_c(x)`` and slope ``dz_c/dx``."""
        x = np.asarray(x, float)
        m, p = self.m, self.p
        if m == 0.0:
            return np.zeros_like(x), np.zeros_like(x)
        fwd = x < p
        zc = np.where(fwd, m / p**2 * (2 * p * x - x**2), m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x**2))
        dz = np.where(fwd, 2 * m / p**2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
        return zc, dz

    def surface(self, n: int = 40) -> np.ndarray:
        """Closed contour (2n points, unit chord): from the trailing edge along the upper surface to the leading
        edge and back along the lower surface; points ``(x, z)``; cosine spacing."""
        beta = np.linspace(0.0, math.pi, n + 1)
        x = 0.5 * (1.0 - np.cos(beta))
        yt = self.thickness(x)
        zc, dz = self.camber(x)
        th = np.arctan(dz)
        xu, zu = x - yt * np.sin(th), zc + yt * np.cos(th)
        xl, zl = x + yt * np.sin(th), zc - yt * np.cos(th)
        upper = np.stack([xu, zu], 1)[::-1]          # TE -> LE
        lower = np.stack([xl, zl], 1)[1:-1]          # LE (excluded) -> TE (excluded, closed by the upper TE)
        return np.concatenate([upper, lower])

    def thin_airfoil(self, n: int = 4000) -> tuple[float, float]:
        """(alpha_L0 [rad], C_m about the quarter chord) of thin-airfoil theory."""
        t = (np.arange(n) + 0.5) * math.pi / n
        x = 0.5 * (1.0 - np.cos(t))
        _, dz = self.camber(x)
        dt = math.pi / n
        a0 = -float(np.sum(dz * (np.cos(t) - 1.0)) * dt) / math.pi
        A1 = 2.0 / math.pi * float(np.sum(dz * np.cos(t)) * dt)
        A2 = 2.0 / math.pi * float(np.sum(dz * np.cos(2 * t)) * dt)
        return a0, 0.25 * math.pi * (A2 - A1)


# ----------------------------------------------------------------------------------------------------------
# Materials and layout
# ----------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Material:
    name: str
    E: float       # [Pa] modulus along the span
    G: float       # [Pa] in-plane shear modulus
    rho: float     # [kg/m^3]


#: assumed typical values of the material classes (not measured here): pultruded carbon/epoxy (fibre volume
#: about 60 %), woven glass/epoxy and carbon/epoxy at +-45 deg (high shear, low spanwise modulus), laminating film (polyester with adhesive), expanded and extruded
#: polystyrene foam, balsa
CARBON_PULTRUDED = Material("pultruded carbon/epoxy", 130e9, 5e9, 1550.0)
GLASS_PM45 = Material("glass/epoxy +-45 deg skin", 12e9, 7e9, 1800.0)
CARBON_PM45 = Material("carbon/epoxy +-45 deg skin (thin spread tow)", 17e9, 33e9, 1500.0)
FILM = Material("laminating film covering", 3.0e9, 1.1e9, 1250.0)
XPS_FOAM = Material("extruded polystyrene foam", 20e6, 8e6, 33.0)
EPS_FOAM = Material("expanded polystyrene foam", 9e6, 4e6, 22.0)
BALSA = Material("balsa (grain vertical, shear web)", 0.15e9, 0.15e9, 160.0)


@dataclass
class SectionLayout:
    """Structural layout of a wing section (dimensions in m, except ``spar_x`` as a chord fraction). The spar is
    either a pair of caps with a shear web (``cap_w``, ``cap_t``, ``web_t``) or a round tube (``tube_od`` > 0,
    wall ``tube_t``) on the camber line; a zero dimension leaves the part out."""

    airfoil: Naca4 = field(default_factory=Naca4)
    skin_t: float = 0.12e-3
    skin: Material = GLASS_PM45
    spar_x: float = 0.28
    cap_w: float = 0.0          # spar-cap width (chordwise)
    cap_t: float = 0.0          # spar-cap thickness
    cap: Material = CARBON_PULTRUDED
    web_t: float = 0.0
    web: Material = BALSA
    tube_od: float = 0.0
    tube_t: float = 0.0
    tube: Material = CARBON_PULTRUDED
    core: Material | None = XPS_FOAM
    point_masses: tuple = ()    # ((mass per span [kg/m], x [chord fraction], z [chord fraction]), ...)
    n_contour: int = 60


@dataclass
class SectionProperties:
    """Per unit span (SI). Positions as chord fractions from the leading edge."""

    chord: float
    EI_flap: float      # [N m^2] bending out of the chord plane
    EI_chord: float     # [N m^2] bending in the chord plane
    GJ: float           # [N m^2]
    mass: float         # [kg/m]
    x_cg: float         # chord fraction
    z_cg: float
    x_sc: float         # shear centre (elastic axis), chord fraction
    z_sc: float
    I_sc: float         # [kg m] polar mass moment of inertia about the shear centre
    x_na: float         # modulus-weighted centroid
    z_na: float
    parts: dict = field(default_factory=dict)  # mass per span of each part [kg/m]


def _polygon_area_centroid(P: np.ndarray) -> tuple[float, np.ndarray, float]:
    """Signed area, centroid and polar second moment of area about the centroid of a closed polygon."""
    x, z = P[:, 0], P[:, 1]
    x1, z1 = np.roll(x, -1), np.roll(z, -1)
    cr = x * z1 - x1 * z
    A = 0.5 * cr.sum()
    cx = ((x + x1) * cr).sum() / (6 * A)
    cz = ((z + z1) * cr).sum() / (6 * A)
    Ixx = ((z * z + z * z1 + z1 * z1) * cr).sum() / 12.0   # about the origin
    Izz = ((x * x + x * x1 + x1 * x1) * cr).sum() / 12.0
    Ip = Ixx + Izz - A * (cx * cx + cz * cz)
    return A, np.array([cx, cz]), Ip


def closed_cell_shear_centre(P: np.ndarray, Etz_ds: np.ndarray, boom_Ez: dict, ds_over_Gt: np.ndarray) -> float:
    """Horizontal position of the shear centre of a one-cell closed section (contour ``P`` (n, 2), segment
    ``i`` from ``P[i]`` to ``P[i+1]``): ``Etz_ds[i] = E t (z - z_na) ds`` of segment ``i`` (direct-stress
    weight), ``boom_Ez = {segment: E A (z - z_na)}`` booms added at the end of a segment, ``ds_over_Gt`` the
    shear flexibility of each segment. A vertical shear force ``S_z`` produces the open-section shear flow
    ``q_b(s) = -(S_z / EI) int E t z ds`` (cut before segment 0) plus the constant ``q_0`` with zero twist,
    ``oint q ds / (G t) = 0``; the shear centre is where ``S_z`` has the moment of that flow. The sign is
    fixed by requiring the flow's vertical resultant to equal ``S_z``."""
    n = len(P)
    seg = np.roll(P, -1, axis=0) - P
    ds = np.linalg.norm(seg, axis=1)
    mid = P + 0.5 * seg
    run = np.cumsum(Etz_ds)
    for i, v in boom_Ez.items():
        run[i:] += v
    # flow on each segment: value at its midpoint (half its own increment)
    qm = run - 0.5 * Etz_ds
    for i, v in boom_Ez.items():
        qm[i] -= v  # a boom at the end of segment i acts after it
    qm = -qm
    q0 = -(qm * ds_over_Gt).sum() / ds_over_Gt.sum()
    q = qm + q0
    t_hat = seg / ds[:, None]
    Fz = (q * t_hat[:, 1] * ds).sum()
    if abs(Fz) < 1e-300:
        raise ValueError("degenerate section")
    q /= Fz  # unit upward resultant
    del n
    return float((q * (mid[:, 0] * t_hat[:, 1] - mid[:, 1] * t_hat[:, 0]) * ds).sum())


def section_properties(layout: SectionLayout, chord: float) -> SectionProperties:
    c = float(chord)
    af = layout.airfoil
    P = af.surface(layout.n_contour // 2) * c
    A_enc, cen, Ip_core = _polygon_area_centroid(P)
    if A_enc < 0.0:  # counter-clockwise in (x, z)
        P = P[::-1].copy()
        A_enc, cen, Ip_core = _polygon_area_centroid(P)
    seg = np.roll(P, -1, axis=0) - P
    ds = np.linalg.norm(seg, axis=1)
    mid = P + 0.5 * seg
    xs = layout.spar_x * c
    zc = float(af.camber(np.array([layout.spar_x]))[0][0]) * c
    yt = float(af.thickness(np.array([layout.spar_x]))[0]) * c
    # discrete direct-stress carriers: (EA, x, z, own EI about x-axis, own EI about z-axis)
    Et_s = layout.skin.E * layout.skin_t
    elems = [(Et_s * ds[i], mid[i, 0], mid[i, 1], Et_s * ds[i] * seg[i, 1] ** 2 / 12.0,
              Et_s * ds[i] * seg[i, 0] ** 2 / 12.0) for i in range(len(P))]
    booms = []
    if layout.cap_w > 0.0 and layout.cap_t > 0.0:
        z_top = zc + yt - 0.5 * layout.cap_t - layout.skin_t
        z_bot = zc - yt + 0.5 * layout.cap_t + layout.skin_t
        EAc = layout.cap.E * layout.cap_w * layout.cap_t
        for z in (z_top, z_bot):
            booms.append((EAc, xs, z))
            elems.append((EAc, xs, z, EAc * layout.cap_t**2 / 12.0, EAc * layout.cap_w**2 / 12.0))
        if layout.web_t > 0.0:
            h = max(z_top - z_bot - layout.cap_t, 0.0)
            Ew = layout.web.E * layout.web_t * h
            elems.append((Ew, xs, 0.5 * (z_top + z_bot), Ew * h * h / 12.0, Ew * layout.web_t**2 / 12.0))
    else:
        z_top = z_bot = zc
    tube_I = 0.0
    if layout.tube_od > 0.0 and layout.tube_t > 0.0:
        D, d = layout.tube_od, layout.tube_od - 2.0 * layout.tube_t
        At = 0.25 * math.pi * (D * D - d * d)
        tube_I = math.pi * (D**4 - d**4) / 64.0
        elems.append((layout.tube.E * At, xs, zc, layout.tube.E * tube_I, layout.tube.E * tube_I))
    if layout.core is not None:
        x, z = P[:, 0], P[:, 1]
        x1, z1 = np.roll(x, -1), np.roll(z, -1)
        cr = x * z1 - x1 * z
        Ixx0 = ((z * z + z * z1 + z1 * z1) * cr).sum() / 12.0 - A_enc * cen[1] ** 2
        Izz0 = ((x * x + x * x1 + x1 * x1) * cr).sum() / 12.0 - A_enc * cen[0] ** 2
        Ec = layout.core.E
        elems.append((Ec * A_enc, cen[0], cen[1], Ec * Ixx0, Ec * Izz0))
    E_ = np.array(elems)
    EA = E_[:, 0].sum()
    na = np.array([(E_[:, 0] * E_[:, 1]).sum(), (E_[:, 0] * E_[:, 2]).sum()]) / EA
    EIf = float((E_[:, 0] * (E_[:, 2] - na[1]) ** 2 + E_[:, 3]).sum())
    EIc = float((E_[:, 0] * (E_[:, 1] - na[0]) ** 2 + E_[:, 4]).sum())
    # torsion: Bredt-Batho of the skin cell + the core (Saint-Venant's approximation) + the tube (own cell)
    Gt = layout.skin.G * layout.skin_t
    GJ = 4.0 * A_enc**2 / (ds / Gt).sum()
    if layout.core is not None:
        GJ += layout.core.G * A_enc**4 / (40.0 * Ip_core)
    if tube_I > 0.0:
        GJ += layout.tube.G * 2.0 * tube_I
    # shear centre of the skin cell; the caps act as booms; the tube and the core lie near the neutral axis and
    # are left out of the shear flow
    boom_Ez = {}
    for EAb, xb, zb in booms:
        sgi = int(np.argmin(np.linalg.norm(mid - np.array([xb, zb]), axis=1)))
        boom_Ez[sgi] = boom_Ez.get(sgi, 0.0) + EAb * (zb - na[1])
    x_cell = closed_cell_shear_centre(P, Et_s * ds * (mid[:, 1] - na[1]), boom_Ez, ds / Gt)
    # torsion stiffness-weighted shear centre of the parallel torsion paths: the skin cell, the core (a solid
    # section twists about its centroid, approximately) and the tube (about its axis)
    GJ_cell = 4.0 * A_enc**2 / (ds / Gt).sum()
    GJ_core = layout.core.G * A_enc**4 / (40.0 * Ip_core) if layout.core is not None else 0.0
    GJ_tube = layout.tube.G * 2.0 * tube_I
    x_sc = (GJ_cell * x_cell + GJ_core * cen[0] + GJ_tube * xs) / (GJ_cell + GJ_core + GJ_tube)
    z_sc = float(af.camber(np.array([x_sc / c]))[0][0]) * c
    # mass and inertia
    parts = {"skin": float((layout.skin.rho * layout.skin_t * ds).sum())}
    pts, ms = [mid], [layout.skin.rho * layout.skin_t * ds]
    I_extra = 0.0
    if booms:
        mc = layout.cap.rho * layout.cap_w * layout.cap_t
        parts["spar caps"] = 2.0 * mc
        pts.append(np.array([[b[1], b[2]] for b in booms]))
        ms.append(np.full(len(booms), mc))
        if layout.web_t > 0.0:
            h = max(z_top - z_bot - layout.cap_t, 0.0)
            mw = layout.web.rho * layout.web_t * h
            parts["shear web"] = mw
            pts.append(np.array([[xs, 0.5 * (z_top + z_bot)]]))
            ms.append(np.array([mw]))
            I_extra += mw * h * h / 12.0
    if tube_I > 0.0:
        D, d = layout.tube_od, layout.tube_od - 2.0 * layout.tube_t
        mt = layout.tube.rho * 0.25 * math.pi * (D * D - d * d)
        parts["spar tube"] = mt
        pts.append(np.array([[xs, zc]]))
        ms.append(np.array([mt]))
        I_extra += mt * (D * D + d * d) / 8.0
    if layout.core is not None:
        mcore = layout.core.rho * A_enc
        parts["core"] = float(mcore)
        pts.append(cen[None])
        ms.append(np.array([mcore]))
        I_extra += layout.core.rho * Ip_core
    for k, (mpm, xf, zf) in enumerate(layout.point_masses):
        parts[f"point mass {k}"] = float(mpm)
        pts.append(np.array([[xf * c, zf * c]]))
        ms.append(np.array([float(mpm)]))
    Pm = np.concatenate(pts)
    Mm = np.concatenate(ms)
    mass = float(Mm.sum())
    cg = (Mm[:, None] * Pm).sum(0) / mass
    sc = np.array([x_sc, z_sc])
    I_sc = float((Mm * np.sum((Pm - sc) ** 2, axis=1)).sum() + I_extra)
    return SectionProperties(chord=c, EI_flap=EIf, EI_chord=EIc, GJ=float(GJ), mass=mass, x_cg=float(cg[0] / c),
                             z_cg=float(cg[1] / c), x_sc=float(x_sc / c), z_sc=float(z_sc / c), I_sc=I_sc,
                             x_na=float(na[0] / c), z_na=float(na[1] / c), parts=parts)
