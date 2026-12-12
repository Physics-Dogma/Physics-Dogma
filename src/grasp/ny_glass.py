"""The New York glass: a footed snifter-like glass of 62 mm rim, one body of revolution; the single source of its geometry for the examples
(``examples/soju_bomb``, ``examples/c_beer_pong``).

**Scale (2026-11-02, an estimate, not a measurement).** The video gives only ratios: the rim is 110 px wide in the frame at 0.5 s, so every length is a multiple of
the rim. The rim was first taken as 95 mm (from the ping-pong ball of the other video); the main session then set it to **62 mm** (0.5636 mm per px). Reasons: (1) the hand
holding the glass in the video fits a rim of 55 to 70 mm (62 is the middle); (2) the jar then is about 97 mm wide and 217 mm tall and holds about 0.92 L of beer, like a common
32 oz (946 ml) glass boba jar (about 8 in tall, 4 in wide); (3) the glass is then about 89 mm (3.5 in) tall, a usual height of a footed souvenir shot glass. None of the three is
measured. The wall is **1 mm** (the user), absolute: the rim lip and the bowl wall do not scale; the base under the bowl and the foot scale with the profile.

Profile read from the frame at 0.5 s and the frames of the glass lying in the jar (px, camera looking down by about 16 degrees, heights are row differences divided by
cos 16 deg). Bowl: widest 120 to 124 px; below the bowl there is a **short, thin stem** (waist about 34 px across, seen
as a thin rod when the glass lies in the beer, and between the printed bowl and the foot at 0.5 s, where the stem region is only a few px high) and a
**bell-shaped foot** of 106 to 108 px with a thick rim ring and a hollow underside (the dish under the foot looks clear, not amber, when the glass stands in beer).
The stem is solid (a thin pressed rod); the "stubby solid stem" of the first version was the foot's upper surface seen through the glass.

Guessed: the exact curve of the bowl bottom and the foot bell, the base thickness under the bowl (about 9 px), the depth of the underside dish (15 px), the density 2500 kg/m^3
(soda-lime glass).

Frame: z up, origin on the axis at the plane of the foot's resting ring (the foot bottom). Metres.

    from src.grasp.ny_glass import NYGlass
    g = NYGlass()
    g.outer_zr, g.inner_zr, g.under_zr      # (n, 2) arrays (z, r) in m: outer surface from the foot up to the rim; bowl cavity from its floor on the axis
                                            # up to the rim; underside dish from its apex on the axis down to the resting ring
    g.mass, g.volume, g.com_z, g.inertia    # kg, m^3, m, (Ixx, Iyy, Izz) about the centre of mass [kg m^2]
    g.cavity_volume(z)                      # bowl volume below the flat level z [m^3] (beer, soju); g.level_for_volume(V) is its inverse
    g.r_out(z), g.r_in(z), g.r_under(z), g.r_hole(z)
    V, F = g.mesh()                         # surface of revolution of the closed loop g.loop()
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MM_PER_PX = 62.0 / 110.0          # rim 62 mm (2026-11-02, estimate, see the module docstring); every length measured on the video frames is scaled by it
WALL_MM = 1.0                     # rim lip and bowl wall: absolute (the user), not scaled with the profile
WALL_PX = WALL_MM / MM_PER_PX
RHO_GLASS = 2500.0

# (z above the foot's resting plane, radius) in px of the video frame at 0.5 s, see the module docstring
OUTER_PX = [(0, 45), (2, 50), (5, 53), (9, 52), (13, 42), (17, 26), (21, 18), (27, 16.5), (31, 21), (36, 31), (42, 41), (48, 50.5), (58, 57), (68, 61),
            (78, 62), (95, 60.5), (115, 58), (135, 56), (150, 55), (158, 55)]
_OUTER_Z = np.array([p[0] for p in OUTER_PX], float)
_OUTER_R = np.array([p[1] for p in OUTER_PX], float)


def _wall(z):
    return float(np.interp(z, _OUTER_Z, _OUTER_R)) - WALL_PX


# bowl cavity: the base under the bowl (8 to 10 mm at the old scale, scaled with the profile) up to z = 58 px as measured, from z = 63 px up the wall is WALL_MM thick
INNER_PX = [(36.5, 0), (37, 8), (38.5, 16), (41, 26), (45, 35), (51, 43), (58, 52), (63, _wall(63)), (68, _wall(68)), (78, _wall(78)), (95, _wall(95)),
            (115, _wall(115)), (135, _wall(135)), (150, _wall(150)), (158, _wall(158))]
UNDER_PX = [(17, 0), (14, 18), (8, 32), (2, 40), (0, 44)]


def _m(profile):
    return np.array([(z * MM_PER_PX * 1e-3, r * MM_PER_PX * 1e-3) for z, r in profile])


@dataclass
class NYGlass:
    outer_zr: np.ndarray = field(default_factory=lambda: _m(OUTER_PX))
    inner_zr: np.ndarray = field(default_factory=lambda: _m(INNER_PX))
    under_zr: np.ndarray = field(default_factory=lambda: _m(UNDER_PX))
    density: float = RHO_GLASS

    def __post_init__(self):
        self.height = float(self.outer_zr[-1, 0])
        self._props = None

    # ------------------------------------------------------------------ profiles
    def r_out(self, z):
        return np.interp(z, self.outer_zr[:, 0], self.outer_zr[:, 1])

    def r_in(self, z):
        """Radius of the bowl cavity at height z (0 on the axis at the floor, -1 below the floor)."""
        z = np.asarray(z, float)
        return np.where(z < self.inner_zr[0, 0], -1.0, np.interp(z, self.inner_zr[:, 0], self.inner_zr[:, 1]))

    def r_under(self, z):
        """Radius of the dish under the foot at height z (-1 above its apex)."""
        z = np.asarray(z, float)
        zu, ru = self.under_zr[::-1, 0], self.under_zr[::-1, 1]       # increasing z
        return np.where(z > zu[-1], -1.0, np.interp(z, zu, ru))

    def r_hole(self, z):
        """Radius of whichever cavity the glass has at height z (the dish under the foot or the bowl), 0 or less where it is solid there."""
        z = np.asarray(z, float)
        return np.maximum(self.r_in(z), self.r_under(z))

    def loop(self):
        """Closed half cross-section of the glass (z, r): the underside dish from its apex on the axis, the outer surface up to the rim, the bowl
        cavity down to its floor on the axis."""
        return np.vstack([self.under_zr, self.outer_zr[1:], self.inner_zr[::-1]])

    @property
    def rim_outer_diameter(self):
        return 2.0 * float(self.outer_zr[-1, 1])

    @property
    def widest_diameter(self):
        return 2.0 * float(self.outer_zr[:, 1].max())

    @property
    def waist_diameter(self):
        z, r = self.outer_zr[:, 0], self.outer_zr[:, 1]
        m = (z > 0.012) & (z < 0.05)
        return 2.0 * float(r[m].min())

    @property
    def foot_diameter(self):
        return 2.0 * float(self.outer_zr[self.outer_zr[:, 0] < 0.012, 1].max())

    # ------------------------------------------------------------------ mass properties (Pappus on a fine grid)
    def _solid_grid(self, h=2.5e-4):
        from matplotlib.path import Path

        R = np.arange(0.5 * h, self.outer_zr[:, 1].max() + h, h)
        Z = np.arange(0.5 * h, self.height + h, h)
        RR, ZZ = np.meshgrid(R, Z, indexing="ij")
        loop = self.loop()
        inside = Path(np.c_[loop[:, 1], loop[:, 0]]).contains_points(np.c_[RR.ravel(), ZZ.ravel()]).reshape(RR.shape)
        return RR, ZZ, inside, h

    def _mass_props(self):
        if self._props is None:
            RR, ZZ, ins, h = self._solid_grid()
            dV = 2.0 * np.pi * RR * h * h * ins
            V = dV.sum()
            zc = (dV * ZZ).sum() / V
            Izz = self.density * (dV * RR ** 2).sum()
            Ixx = self.density * (dV * (0.5 * RR ** 2 + (ZZ - zc) ** 2)).sum()
            self._props = (float(V), float(zc), (float(Ixx), float(Ixx), float(Izz)))
        return self._props

    @property
    def volume(self) -> float:
        """Glass volume [m^3]."""
        return self._mass_props()[0]

    @property
    def mass(self) -> float:
        return self.density * self.volume

    @property
    def com_z(self) -> float:
        return self._mass_props()[1]

    @property
    def inertia(self):
        """(Ixx, Iyy, Izz) about the centre of mass [kg m^2] (z along the axis)."""
        return self._mass_props()[2]

    # ------------------------------------------------------------------ what the bowl holds
    def cavity_volume(self, z) -> float:
        """Volume of the bowl cavity below the flat level ``z`` [m^3] (z above the foot plane; beer, soju)."""
        zz = np.linspace(self.inner_zr[0, 0], min(float(z), self.height), 2000)
        if len(zz) < 2:
            return 0.0
        r = self.r_in(zz)
        return float(np.sum(np.pi * 0.5 * (r[1:] ** 2 + r[:-1] ** 2) * np.diff(zz)))

    beer_volume = cavity_volume

    def level_for_volume(self, V) -> float:
        """Height of the flat surface that holds the volume ``V`` in the bowl [m] (inverse of :meth:`cavity_volume`)."""
        zz = np.linspace(self.inner_zr[0, 0], self.height, 4000)
        r = self.r_in(zz)
        vol = np.concatenate([[0.0], np.cumsum(np.pi * 0.5 * (r[1:] ** 2 + r[:-1] ** 2) * np.diff(zz))])
        return float(np.interp(V, vol, zz))

    def rim_wall(self, z):
        """Mean radius and thickness of the bowl wall at height z."""
        ro, ri = float(self.r_out(z)), float(self.r_in(z))
        return 0.5 * (ro + ri), ro - ri

    # ------------------------------------------------------------------ mesh
    def mesh(self, n=96):
        """Vertices (m, z up) and triangles of the surface of revolution of :meth:`loop` (points on the axis repeat n times: merge them for STL)."""
        P = self.loop()
        th = np.linspace(0, 2 * np.pi, n, endpoint=False)
        V = np.stack([np.outer(P[:, 1], np.cos(th)), np.outer(P[:, 1], np.sin(th)), np.repeat(P[:, 0][:, None], n, 1)], -1).reshape(-1, 3)
        F = []
        m = len(P)
        for i in range(m):
            a, b = i, (i + 1) % m
            for j in range(n):
                k = (j + 1) % n
                F.append((a * n + j, a * n + k, b * n + j))
                F.append((a * n + k, b * n + k, b * n + j))
        return V, np.array(F)

    def to_dict(self) -> dict:
        return {"outer_zr_m": self.outer_zr.tolist(), "inner_zr_m": self.inner_zr.tolist(), "under_zr_m": self.under_zr.tolist(), "height_m": self.height,
                "rim_outer_diameter_m": self.rim_outer_diameter, "widest_diameter_m": self.widest_diameter, "waist_diameter_m": self.waist_diameter,
                "foot_diameter_m": self.foot_diameter, "bowl_floor_z_m": float(self.inner_zr[0, 0]), "volume_m3": self.volume, "mass_kg": self.mass,
                "com_z_m": self.com_z, "inertia_com_kg_m2": list(self.inertia), "density_kg_m3": self.density}
