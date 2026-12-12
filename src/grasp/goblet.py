"""Footed beer goblet of the beer pong video (its own shape; not the glass of the soju video): surface of revolution, profile in metres.

Frame: axis ``z`` up, ``z = 0`` the underside of the foot (it stands on the table), ``rho`` the distance from the axis.
Outer dimensions from ``examples/c_beer_pong/video_analysis`` (ping-pong ball 40 mm as the scale): rim 95 mm, widest bowl 105 mm
at 113 mm height, hollow lower cylinder 56 mm, foot 70 mm, total height 140 mm; glass 2.75 mm (guess), 8 mm thick base.
The profile is one polyline per surface; the same code feeds the CAD (STL, drawing), the lattice (solid cells), the ball
contact (distance to the glass section) and the renderer.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.interpolate import PchipInterpolator


@dataclass(frozen=True)
class GobletSpec:
    rim_d: float = 0.095
    bowl_d: float = 0.105
    bowl_z: float = 0.113          # height of the widest section
    cyl_d: float = 0.056           # hollow lower cylinder (outer)
    foot_d: float = 0.070
    height: float = 0.140
    cyl_top: float = 0.056         # bowl starts here (bowl = 60 % of the height)
    foot_top: float = 0.014        # foot ends here (10 %)
    wall: float = 0.00275
    floor: float = 0.008           # inner floor height (glass base)
    level_below_rim: float = 0.040  # beer surface (without balls)

    # anchor points of the outer bowl (z, rho) from the cylinder top to the rim, smooth by PCHIP
    def _bowl_anchors(self):
        rb, rr, rc = 0.5 * self.bowl_d, 0.5 * self.rim_d, 0.5 * self.cyl_d
        return np.array([[self.cyl_top, rc], [0.062, 0.0325], [0.072, 0.0405], [0.085, 0.0475], [0.100, 0.0515],
                         [self.bowl_z, rb], [0.126, 0.0515], [self.height, rr]])

    @lru_cache(maxsize=None)
    def outer_profile(self, n_bowl: int = 80) -> np.ndarray:
        """(N, 2) points (rho, z) of the outer surface from the foot's underside edge up to the rim."""
        rf, rc = 0.5 * self.foot_d, 0.5 * self.cyl_d
        foot = np.array([[rf - 0.004, 0.0], [rf - 0.0015, 0.0006], [rf, 0.002], [rf, 0.005], [rf - 0.002, 0.008],
                         [rf - 0.005, 0.0105], [rc + 0.0015, 0.0125], [rc, self.foot_top]])
        a = self._bowl_anchors()
        zs = np.linspace(a[0, 0], a[-1, 0], n_bowl)
        bowl = np.stack([PchipInterpolator(a[:, 0], a[:, 1])(zs), zs], axis=1)
        return np.vstack([foot, bowl])

    def rho_outer(self, z):
        p = self.outer_profile()
        return np.interp(z, p[:, 1], p[:, 0])

    @lru_cache(maxsize=None)
    def inner_profile(self) -> np.ndarray:
        """(N, 2) points (rho, z) of the inner surface from the floor up to the rim (offset of the outer bowl by the wall)."""
        p = self.outer_profile()
        sel = p[:, 1] >= self.cyl_top
        q = p[sel]
        dr = np.gradient(q[:, 0], q[:, 1])
        ri = q[:, 0] - self.wall * np.sqrt(1.0 + dr * dr)
        ri_c = 0.5 * self.cyl_d - self.wall
        inner = np.vstack([[0.0, self.floor], [ri_c - 0.002, self.floor], [ri_c, self.floor + 0.002], [ri_c, self.cyl_top],
                           np.stack([ri[1:], q[1:, 1]], axis=1)])
        inner[-1, 0] = max(inner[-1, 0], 0.5 * self.rim_d - self.wall)
        return inner

    def rho_inner(self, z):
        p = self.inner_profile()
        return np.interp(z, p[:, 1], p[:, 0])

    def glass_polygon(self) -> np.ndarray:
        """Closed counter-clockwise (rho, z) polygon of the glass section (touching the axis at the foot and the floor)."""
        o, i = self.outer_profile(), self.inner_profile()
        lip = np.array([[o[-1, 0] - 0.35 * self.wall, self.height + 0.0003], [i[-1, 0] + 0.35 * self.wall, self.height + 0.0003]])
        return np.vstack([[0.0, 0.0], o, lip, i[::-1]])

    @lru_cache(maxsize=None)
    def section_segments(self) -> np.ndarray:
        """(M, 2, 2) boundary segments of the glass section that a ball can touch (outer, lip, inner, floor), without the axis and
        the underside."""
        o, i = self.outer_profile(), self.inner_profile()
        lip = np.array([[o[-1, 0] - 0.35 * self.wall, self.height + 0.0003], [i[-1, 0] + 0.35 * self.wall, self.height + 0.0003]])
        pts = np.vstack([o, lip, i[::-1]])
        return np.stack([pts[:-1], pts[1:]], axis=1)

    @property
    def rim_z(self) -> float:
        return self.height

    @property
    def level_z(self) -> float:
        return self.height - self.level_below_rim

    def beer_volume(self, level: float | None = None) -> float:
        level = self.level_z if level is None else level
        z = np.linspace(self.floor, level, 400)
        r = self.rho_inner(z)
        return float(np.trapezoid(np.pi * r * r, z))

    def glass_mesh(self, sections: int = 96):
        import trimesh

        return trimesh.creation.revolve(self.glass_polygon(), sections=sections)

    def beer_mesh(self, level: float | None = None, sections: int = 96):
        import trimesh

        level = self.level_z if level is None else level
        z = np.linspace(self.floor, level, 120)
        poly = np.vstack([[0.0, self.floor], np.stack([self.rho_inner(z), z], axis=1), [0.0, level]])
        return trimesh.creation.revolve(poly, sections=sections)

    def contact(self, rho: float, z: float) -> tuple[float, np.ndarray]:
        """Distance from the point (rho, z) to the glass surface and the unit vector (d_rho, d_z) from the closest surface point to
        the point."""
        s = self.section_segments()
        a, b = s[:, 0], s[:, 1]
        ab = b - a
        p = np.array([rho, z])
        t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-18), 0.0, 1.0)
        q = a + t[:, None] * ab
        d = np.linalg.norm(p - q, axis=1)
        k = int(np.argmin(d))
        n = (p - q[k]) / max(d[k], 1e-12)
        return float(d[k]), n

    def inside_glass(self, rho, z):
        """Boolean mask of points inside the glass body (between the outer and inner surface, or in the base)."""
        rho, z = np.asarray(rho, float), np.asarray(z, float)
        ro, ri = self.rho_outer(z), np.where(z >= self.floor, self.rho_inner(z), 0.0)
        return (z >= 0) & (z <= self.height) & (((rho <= ro) & (rho >= ri) & (z >= self.floor)) | ((z < self.floor) & (rho <= ro)))

    def liquid_domain(self, level: float | None = None):
        """Volume enclosed by the inner surface below ``level`` [m^3]."""
        return self.beer_volume(level)
