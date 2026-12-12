"""Fin Ray compliant-finger geometry and structured all-hex (H20) meshing.

Profile (x–y plane), extruded through the thickness ``z ∈ [0, H]``::

    y = W  ──────────────────────────────────────────────┐   front (grasp) wall, t_f
           │base│   │rib│        │rib│        │rib│  ...│tip cap
    y = 0  ─────────────────────────────────────────┘ ...    back wall, t_b (slanted)
          x = 0                                        x = L

* ``x`` in ``[0, L]`` : finger length. The root ``x = 0`` is clamped (base plate ``t_base``).
* ``y`` : grasp direction. The front (inner grasp) face is the plane ``y = W``, as for the
  rectangular finger, so ``side_pos_y`` and the jaw code keep working. The back wall's outer
  line runs from ``(0, 0)`` to ``(L, W − w_tip)``.
* ``z`` in ``[0, H]`` : thickness, ``+z`` up.

Front and back walls are joined by ``n_ribs`` straight ribs parallel to the base (constant x,
classic Fin Ray), a solid base plate at the root and a solid tip cap. Everything else between
the walls is open.

Meshing: one structured grid over (column, row, layer). Column breakpoints follow the base,
ribs and tip cap. Rows: ``n_wall`` rows across the back wall, ``n_cavity`` rows across the
gap, ``n_wall`` across the front wall; each column is mapped linearly in y between the back
outer line and ``y = W`` (the wall thickness is measured along y, i.e. ``t cos θ`` normal to
the slanted back wall). Gap cells are kept only in solid columns (base, ribs, tip cap). All
cells are 20-node hexahedra; there are no tets and no hanging-node ties.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from .finger import FEMesh, _VTK_FROM_GRID, build_quadratic_mesh


@dataclass(frozen=True)
class FinRayGeometry:
    """Fin Ray finger dimensions in meters. ``width`` is the base width (front face at y = W)."""

    length: float = 0.10
    width: float = 0.030
    height: float = 0.010
    tip_width: float = 0.008
    front_wall: float = 0.003
    back_wall: float = 0.003
    rib_thickness: float = 0.0025
    n_ribs: int = 6
    base_thickness: float = 0.004
    tip_cap: float = 0.003
    rib_angle_deg: float = 0.0

    def __post_init__(self) -> None:
        if self.tip_width - self.front_wall - self.back_wall <= 0.0:
            raise ValueError("tip_width must exceed front_wall + back_wall (open gap up to the tip cap)")
        span = self.length - self.base_thickness - self.tip_cap
        if self.n_ribs < 0 or span <= self.n_ribs * self.rib_thickness:
            raise ValueError("ribs do not fit between the base plate and the tip cap")

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "FinRayGeometry":
        g = dict(cfg.get("geometry", cfg))
        g.pop("type", None)
        kw = {k: (int(v) if k == "n_ribs" else float(v)) for k, v in g.items()}
        return cls(**kw)

    def rib_shift_weight(self, x) -> np.ndarray:
        """Weight ``w(x)`` of the rib-tilt shear: 1 from the first to the last rib, smoothstep
        ramps to 0 at the root and the tip so those faces stay planes ``x = 0`` / ``x = L``."""
        x = np.asarray(x, dtype=float)
        c, h = self.rib_centers(), 0.5 * self.rib_thickness
        a, b = (c[0] - h, c[-1] + h) if len(c) else (0.5 * self.length, 0.5 * self.length)

        def smooth(t):
            t = np.clip(t, 0.0, 1.0)
            return t * t * (3.0 - 2.0 * t)

        return np.where(x < a, smooth(x / a), np.where(x > b, smooth((self.length - x) / (self.length - b)), 1.0))

    @property
    def size(self) -> np.ndarray:
        """Bounding box ``(L, W, H)``."""
        return np.array([self.length, self.width, self.height], dtype=float)

    def point_from_relative(self, rel) -> np.ndarray:
        """Map fractions ``(fx, fy, fz)`` of the bounding box to a point in meters."""
        return np.asarray(rel, dtype=float) * self.size

    def back_outer_y(self, x) -> np.ndarray:
        """y of the back wall's outer surface at length coordinate ``x``."""
        return (self.width - self.tip_width) * np.asarray(x, dtype=float) / self.length

    def rib_centers(self) -> np.ndarray:
        """Rib mid-planes, evenly spaced between the base plate and the tip cap."""
        a, b = self.base_thickness, self.length - self.tip_cap
        return a + (b - a) * np.arange(1, self.n_ribs + 1) / (self.n_ribs + 1)

    def solid_segments(self) -> list[tuple[float, float, bool]]:
        """Column segments ``(x0, x1, solid)`` from root to tip (solid = gap filled)."""
        h = 0.5 * self.rib_thickness
        cuts = [(0.0, self.base_thickness)] + [(c - h, c + h) for c in self.rib_centers()] \
            + [(self.length - self.tip_cap, self.length)]
        segs = []
        for k, (a, b) in enumerate(cuts):
            segs.append((a, b, True))
            if k + 1 < len(cuts):
                segs.append((b, cuts[k + 1][0], False))
        return segs


def make_finray_mesh(
    geometry: FinRayGeometry,
    element_size: float = 0.0015,
    n_wall: int = 2,
    n_cavity: int = 6,
    nz: int = 3,
) -> FEMesh:
    """Structured all-H20 mesh of a Fin Ray finger (see module docstring).

    ``element_size`` sets the column width along x (each solid segment gets at least one
    column), ``n_wall`` / ``n_cavity`` the rows across each wall / the gap, ``nz`` the layers.
    """
    if min(n_wall, n_cavity, nz) < 1 or element_size <= 0.0:
        raise ValueError("n_wall, n_cavity, nz must be >= 1 and element_size > 0")
    g = geometry
    xs, col_solid = [0.0], []
    for a, b, solid in g.solid_segments():
        n = max(1, int(np.ceil((b - a) / element_size - 1e-9)))
        xs.extend(np.linspace(a, b, n + 1)[1:])
        col_solid.extend([solid] * n)
    xs, col_solid = np.asarray(xs), np.asarray(col_solid)
    nx = len(col_solid)

    # Row fractions within each column: back wall | gap | front wall.
    yb = g.back_outer_y(xs)  # (nx+1,)
    gap_lo, gap_hi = yb + g.back_wall, np.full_like(xs, g.width - g.front_wall)
    rows = [yb + g.back_wall * j / n_wall for j in range(n_wall)]
    rows += [gap_lo + (gap_hi - gap_lo) * j / n_cavity for j in range(n_cavity)]
    rows += [gap_hi + g.front_wall * j / n_wall for j in range(n_wall + 1)]
    Y = np.stack(rows, axis=1)  # (nx+1, ny+1)
    ny = Y.shape[1] - 1
    zs = np.linspace(0.0, g.height, nz + 1)

    X3 = np.broadcast_to(xs[:, None, None], (nx + 1, ny + 1, nz + 1))
    Y3 = np.broadcast_to(Y[:, :, None], (nx + 1, ny + 1, nz + 1))
    Z3 = np.broadcast_to(zs[None, None, :], (nx + 1, ny + 1, nz + 1))
    grid = np.stack([X3.ravel(), Y3.ravel(), Z3.ravel()], axis=1)
    if g.rib_angle_deg:
        # Tilt the ribs: shear the gap rows (and the front wall above them) along x by
        # −η h(x) tan α w(x), η ∈ [0, 1] the fraction across the gap and h the gap height.
        # α > 0 leans each rib's front end toward the root. Back wall and front face plane stay.
        eta = np.clip((np.arange(ny + 1) - n_wall) / n_cavity, 0.0, 1.0)  # (ny+1,)
        shift = -np.tan(np.radians(g.rib_angle_deg)) * ((gap_hi - gap_lo) * g.rib_shift_weight(xs))[:, None] * eta[None, :]
        grid[:, 0] += np.broadcast_to(shift[:, :, None], (nx + 1, ny + 1, nz + 1)).ravel()

    def nid(i, j, k):
        return (i * (ny + 1) + j) * (nz + 1) + k

    I, J, K = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    I, J, K = I.ravel(), J.ravel(), K.ravel()
    in_wall = (J < n_wall) | (J >= n_wall + n_cavity)
    keep = in_wall | col_solid[I]
    corners = np.stack([nid(I + dx, J + dy, K + dz) for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)], axis=1)
    hex8 = corners[keep][:, _VTK_FROM_GRID]

    # Drop grid points that no kept cell uses (open gap) and renumber.
    used = np.unique(hex8)
    remap = -np.ones(len(grid), dtype=np.int64)
    remap[used] = np.arange(len(used))
    part = np.where(in_wall[keep], np.where(J[keep] < n_wall, 1, 0), 2)  # 0 front, 1 back, 2 gap-fill
    meta = {
        "type": "finray",
        **{k: getattr(g, k) for k in g.__dataclass_fields__},
        "element_size": float(element_size), "n_wall": n_wall, "n_cavity": n_cavity, "nz": nz,
        "nx": nx, "ny": ny,
        "elements": "hex20 only (structured, column-mapped), no ties",
    }
    mesh = build_quadratic_mesh(grid[used], remap[hex8], np.zeros((0, 4), np.int64), meta)
    mesh.meta["hex_part"] = part  # per hex: 0 front wall, 1 back wall, 2 base / rib / tip cap
    return mesh


def make_finray_mesh_from_config(cfg: Mapping[str, Any]) -> tuple[FinRayGeometry, FEMesh]:
    """Geometry + mesh from a config whose ``geometry.type`` is ``finray``.

    ``mesh`` keys: ``element_size`` [m] (column width, default 1.5 mm), ``n_wall`` (2),
    ``n_cavity`` (6), ``nz`` (3).
    """
    geom = FinRayGeometry.from_config(cfg)
    m = cfg.get("mesh", {}) or {}
    mesh = make_finray_mesh(
        geom, float(m.get("element_size", 0.0015)), int(m.get("n_wall", 2)),
        int(m.get("n_cavity", 6)), int(m.get("nz", 3)),
    )
    return geom, mesh


def exterior_nodes(mesh: FEMesh, geometry: FinRayGeometry, tol: float = 1e-9) -> np.ndarray:
    """Nodes on the outer envelope a contact can reach: front face ``y = W``, back outer
    face and tip face ``x = L``. Rib, base-plate and wall-interior nodes are excluded."""
    p = mesh.nodes
    front = np.abs(p[:, 1] - geometry.width) < tol
    back = np.abs(p[:, 1] - geometry.back_outer_y(p[:, 0])) < tol
    tip = np.abs(p[:, 0] - geometry.length) < tol
    return np.nonzero(front | back | tip)[0]
