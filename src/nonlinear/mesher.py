"""Structured 10-node tetrahedral meshes of the grasped objects (box, cylinder, sphere).

Construction
------------
1. A structured grid of hexahedral cells is laid out in *grid space* (per-axis node
   coordinates, optionally graded).
2. Every cell is split into the 6 Kuhn tetrahedra that share the cell diagonal. The
   split is mirrored per octant about the grid centre ("reflected Kuhn"), so the shared
   diagonal always points away from the centre. The triangulation stays conforming
   across the mirror planes (a face on a mirror plane is split along the same diagonal
   from both sides) and, for the round shapes, the cells at the corners of the grid
   square are cut along their good diagonal. With even cell counts the triangulation is
   symmetric under the mirror planes through the centre (used by the reduced model).
3. The tet4 mesh is promoted to T10 in grid space with
   :func:`src.geometry.finger.build_quadratic_mesh` (mid-edge nodes, outward tri6
   boundary faces).
4. All nodes, mid-edge nodes included, are mapped to physical space. For the cylinder
   (axis ``z``) the ``(x, y)`` square ``[-1, 1]²`` is mapped to the disc of radius R and
   for the sphere the cube ``[-1, 1]³`` to the ball, with the blended map

       p' = R p [(1 - w) + w s / |p|],   s = |p|_∞,  w = s^β,

   which is the identity scaled by R near the centre and maps the L∞ shell s = 1 onto
   the circle / sphere. Mapping the mid-edge nodes as well makes the elements next to the
   curved boundary isoparametric (their tri6 faces lie on the exact surface).

Symmetric parts (half, quarter, octant) are obtained by restricting the grid to the
non-negative side of chosen axes; ``ObjectMesh.symmetry_axes`` records which planes
``x_i = 0`` are symmetry planes and ``ObjectMesh.outer_tris`` flags the boundary tri6
faces that are *not* on such a plane (the contact candidates).

All lengths in metres. Node ordering and T10 conventions are those of
:mod:`src.fem.elements`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations
from typing import Any

import numpy as np

from ..fem.elements import TET10
from ..geometry.finger import FEMesh, build_quadratic_mesh


# --------------------------------------------------------------------------- #
# grid helpers
# --------------------------------------------------------------------------- #
def _kuhn_offsets() -> np.ndarray:
    """(6, 4, 3) corner offsets of the 6 Kuhn tetrahedra of the unit cube."""
    out = []
    for perm in permutations(range(3)):
        c = np.zeros(3, dtype=np.int64)
        path = [c.copy()]
        for ax in perm:
            c = c.copy()
            c[ax] = 1
            path.append(c)
        out.append(path)
    return np.asarray(out, dtype=np.int64)


_KUHN = _kuhn_offsets()


def graded_coordinates(n: int, lo: float, hi: float, power: float = 1.0, fine_at: str = "lo") -> np.ndarray:
    """``n + 1`` node coordinates on ``[lo, hi]``; ``power > 1`` concentrates them at ``fine_at``
    ('lo', 'hi' or 'both')."""
    t = np.linspace(0.0, 1.0, int(n) + 1)
    if power != 1.0:
        if fine_at == "lo":
            t = t**power
        elif fine_at == "hi":
            t = 1.0 - (1.0 - t) ** power
        elif fine_at == "both":
            s = 2.0 * t - 1.0
            t = 0.5 * (1.0 + np.sign(s) * np.abs(s) ** power)
        else:
            raise ValueError("fine_at must be 'lo', 'hi' or 'both'")
    return lo + (hi - lo) * t


def structured_tet4(gx: np.ndarray, gy: np.ndarray, gz: np.ndarray, center=(0.0, 0.0, 0.0)) -> tuple[np.ndarray, np.ndarray]:
    """Grid nodes ``(N, 3)`` and reflected-Kuhn tet4 connectivity ``(6 n_cells, 4)``.

    Cells whose centre lies below ``center[i]`` along axis ``i`` use the Kuhn split
    mirrored in that axis.
    """
    gx, gy, gz = (np.asarray(g, float) for g in (gx, gy, gz))
    nx, ny, nz = len(gx) - 1, len(gy) - 1, len(gz) - 1
    X, Y, Z = np.meshgrid(gx, gy, gz, indexing="ij")
    nodes = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    I, J, K = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    base = np.stack([I.ravel(), J.ravel(), K.ravel()], axis=1)  # (C, 3)
    cc = np.stack([0.5 * (gx[base[:, 0]] + gx[base[:, 0] + 1]),
                   0.5 * (gy[base[:, 1]] + gy[base[:, 1] + 1]),
                   0.5 * (gz[base[:, 2]] + gz[base[:, 2] + 1])], axis=1)
    flip = cc < np.asarray(center, float)[None, :]  # (C, 3)
    off = np.where(flip[:, None, None, :], 1 - _KUHN[None], _KUHN[None])  # (C, 6, 4, 3)
    ijk = base[:, None, None, :] + off
    nid = (ijk[..., 0] * (ny + 1) + ijk[..., 1]) * (nz + 1) + ijk[..., 2]
    return nodes, nid.reshape(-1, 4).astype(np.int64)


def blended_round_map(p: np.ndarray, radius: float, beta: float = 1.0) -> np.ndarray:
    """Map points of the L∞ ball (square / cube ``|p|_∞ ≤ 1``) onto the Euclidean ball of ``radius``.

    Works in any dimension (last axis). ``beta`` controls how fast the map turns from a
    scaling (centre) into the radial projection (boundary).
    """
    p = np.asarray(p, float)
    s = np.abs(p).max(axis=-1)
    rho = np.linalg.norm(p, axis=-1)
    ratio = np.divide(s, rho, out=np.ones_like(s), where=rho > 1e-300)
    w = s**beta
    f = (1.0 - w) + w * ratio
    return radius * p * f[..., None]


# --------------------------------------------------------------------------- #
# object mesh container
# --------------------------------------------------------------------------- #
@dataclass
class ObjectMesh:
    """T10 mesh of a grasped object plus the data contact and boundary conditions need.

    Attributes
    ----------
    mesh : FEMesh with ``tets`` (M, 10) and ``surface_tris`` (F, 6) [c0 c1 c2 m01 m12 m02]
    grid : (N, 3) grid-space coordinates of every node (mid-edge nodes included)
    shape : 'box' | 'cylinder' | 'sphere' | 'stl' (:mod:`src.nonlinear.stl_mesher`; grid = nodes)
    params : shape parameters [m] (``size`` for the box, ``radius`` / ``length``)
    symmetry_axes : axes i with a symmetry plane x_i = 0 (empty for the full object)
    outer_tris : (F,) bool, boundary faces not on a symmetry plane
    """

    mesh: FEMesh
    grid: np.ndarray
    shape: str
    params: dict[str, Any]
    symmetry_axes: tuple[int, ...] = ()
    outer_tris: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def nodes(self) -> np.ndarray:
        return self.mesh.nodes

    @property
    def tets(self) -> np.ndarray:
        return self.mesh.tets

    @property
    def n_nodes(self) -> int:
        return self.mesh.n_nodes

    @property
    def n_elements(self) -> int:
        return self.mesh.n_elements  # T10 (+ H20 of a hex-dominant STL mesh)

    @property
    def n_dofs(self) -> int:
        return 3 * self.mesh.n_nodes

    @property
    def contact_tris(self) -> np.ndarray:
        """Outer boundary tri6 faces (contact candidates)."""
        t = self.mesh.surface_tris
        return t if self.outer_tris is None else t[self.outer_tris]

    def nodes_on_symmetry_plane(self, axis: int, tol: float = 1e-12) -> np.ndarray:
        return np.flatnonzero(np.abs(self.nodes[:, axis]) <= tol)

    def symmetry_multiplicity(self) -> int:
        """Number of copies of this part that make the full object (2 ** n_symmetry_planes)."""
        return 2 ** len(self.symmetry_axes)

    def extent(self, direction) -> tuple[float, float]:
        """(min, max) of ``n · X`` over the nodes (support function in both directions)."""
        n = np.asarray(direction, float)
        n = n / np.linalg.norm(n)
        d = self.nodes @ n
        return float(d.min()), float(d.max())

    def summary(self) -> str:
        sym = f", symmetry planes {self.symmetry_axes}" if self.symmetry_axes else ""
        return (f"{self.shape} {self.params}: {self.n_nodes} nodes, {self.n_elements} T10, "
                f"{len(self.contact_tris)} outer tri6 faces{sym}")


def _finish(nodes_grid: np.ndarray, tet4: np.ndarray, mapping, shape: str, params: dict, sym: tuple[int, ...]) -> ObjectMesh:
    used = np.unique(tet4)
    remap = -np.ones(len(nodes_grid), dtype=np.int64)
    remap[used] = np.arange(len(used))
    nodes_grid = nodes_grid[used]
    tet4 = remap[tet4]
    fe = build_quadratic_mesh(nodes_grid, np.zeros((0, 8), np.int64), tet4, meta={"shape": shape, **params})
    grid = fe.nodes.copy()
    fe.nodes = np.ascontiguousarray(mapping(grid))
    # outer faces: not lying on a symmetry plane (all six nodes with grid coordinate 0)
    tris = fe.surface_tris
    outer = np.ones(len(tris), dtype=bool)
    for ax in sym:
        outer &= ~np.all(np.abs(grid[tris, ax]) < 1e-12, axis=1)
    om = ObjectMesh(fe, grid, shape, dict(params), tuple(sym), outer)
    q = element_quality(om)
    if q["min_detJ_ratio"] <= 0.0:
        raise ValueError(f"{shape} mesh has inverted elements after mapping")
    om.meta.update(q)
    return om


def _axis_grid(n: int, half: float, symmetric_half: bool, power: float = 1.0, fine_at: str = "lo") -> np.ndarray:
    """Grid along one axis: ``[-half, half]`` with ``n`` cells, or ``[0, half]`` with ``n // 2`` cells."""
    if symmetric_half:
        return graded_coordinates(max(1, n // 2), 0.0, half, power, fine_at)
    if power != 1.0:
        return graded_coordinates(n, -half, half, power, "both" if fine_at == "lo" else fine_at)
    return np.linspace(-half, half, n + 1)


def box_mesh(size=(0.030, 0.024, 0.020), n=(8, 6, 5), symmetry_axes: tuple[int, ...] = ()) -> ObjectMesh:
    """Box of edge lengths ``size`` centred at the origin with ``n`` cells per axis."""
    size = np.asarray(size, float)
    n = np.broadcast_to(np.asarray(n, int), (3,))
    g = [_axis_grid(int(n[i]), 0.5 * size[i], i in symmetry_axes) for i in range(3)]
    nodes, tet4 = structured_tet4(*g)
    return _finish(nodes, tet4, lambda p: p, "box", {"size": size.tolist()}, tuple(symmetry_axes))


def cylinder_mesh(radius: float = 0.012, length: float = 0.030, n_diam: int = 8, n_len: int = 8,
                  symmetry_axes: tuple[int, ...] = (), beta: float = 1.0) -> ObjectMesh:
    """Cylinder of ``radius`` and ``length``, axis along ``z``, centred at the origin.

    ``n_diam`` cells across the diameter (even), ``n_len`` along the axis.
    """
    gxy = [_axis_grid(int(n_diam), 1.0, i in symmetry_axes) for i in range(2)]
    gz = _axis_grid(int(n_len), 0.5 * length, 2 in symmetry_axes)
    nodes, tet4 = structured_tet4(gxy[0], gxy[1], gz)

    def mapping(p):
        q = p.copy()
        q[:, :2] = blended_round_map(p[:, :2], radius, beta)
        return q

    return _finish(nodes, tet4, mapping, "cylinder", {"radius": float(radius), "length": float(length)}, tuple(symmetry_axes))


def sphere_mesh(radius: float = 0.012, n_diam: int = 8, symmetry_axes: tuple[int, ...] = (), beta: float = 1.0,
                pole_grading: float = 1.0) -> ObjectMesh:
    """Ball of ``radius`` centred at the origin, ``n_diam`` cells across the diameter.

    ``pole_grading > 1`` (octant models with ``symmetry_axes=(0, 1, 2)`` only) refines the
    grid towards the pole ``(0, 0, R)``: finer in x, y near 0 and in z near 1.
    """
    if pole_grading != 1.0:
        if tuple(sorted(symmetry_axes)) != (0, 1, 2):
            raise ValueError("pole grading is implemented for the octant model only")
        m = max(1, n_diam // 2)
        g = [graded_coordinates(m, 0.0, 1.0, pole_grading, "lo"), graded_coordinates(m, 0.0, 1.0, pole_grading, "lo"),
             graded_coordinates(m, 0.0, 1.0, pole_grading, "hi")]
    else:
        g = [_axis_grid(int(n_diam), 1.0, i in symmetry_axes) for i in range(3)]
    nodes, tet4 = structured_tet4(*g)
    return _finish(nodes, tet4, lambda p: blended_round_map(p, radius, beta), "sphere", {"radius": float(radius)},
                   tuple(symmetry_axes))


def make_object_mesh(shape: str, **kw) -> ObjectMesh:
    """Dispatch on ``shape`` ('box', 'cylinder', 'sphere', 'stl').

    'stl' meshes a surface file (``path``, target edge ``h`` [m], ``units``, ``scale``, ``rotation``,
    ``hex_dominant``, ...; see :mod:`src.nonlinear.stl_mesher`): no symmetry, full model."""
    if shape == "stl":
        from .stl_mesher import make_stl_object_mesh

        return make_stl_object_mesh(**kw)
    if shape == "box":
        return box_mesh(**kw)
    if shape == "cylinder":
        return cylinder_mesh(**kw)
    if shape == "sphere":
        return sphere_mesh(**kw)
    raise ValueError(f"unknown shape {shape!r}")


# --------------------------------------------------------------------------- #
# quality
# --------------------------------------------------------------------------- #
def element_quality(om: ObjectMesh) -> dict[str, float]:
    """Jacobian statistics of the T10 elements at their quadrature points and the corner-tet
    radius ratio (3 r_in / r_circ, 1 for the regular tet)."""
    x = om.nodes[om.tets]
    _, dN = TET10.evaluate()
    dets = np.stack([np.linalg.det(np.einsum("mni,nj->mij", x, dN[g])) for g in range(dN.shape[0])], axis=1)
    ratio = dets.min(axis=1) / dets.max(axis=1)
    c = x[:, :4]
    vol = np.einsum("mi,mi->m", c[:, 1] - c[:, 0], np.cross(c[:, 2] - c[:, 0], c[:, 3] - c[:, 0])) / 6.0
    faces = [(1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)]
    area = sum(0.5 * np.linalg.norm(np.cross(c[:, b] - c[:, a], c[:, d] - c[:, a]), axis=1) for a, b, d in faces)
    r_in = 3.0 * vol / area
    # circumradius
    a = c[:, 1] - c[:, 0]
    b = c[:, 2] - c[:, 0]
    d = c[:, 3] - c[:, 0]
    num = (np.sum(a * a, 1)[:, None] * np.cross(b, d) + np.sum(b * b, 1)[:, None] * np.cross(d, a)
           + np.sum(d * d, 1)[:, None] * np.cross(a, b))
    r_c = np.linalg.norm(num, axis=1) / (12.0 * np.abs(vol))
    rr = 3.0 * r_in / r_c
    return {"min_detJ": float(dets.min()), "min_detJ_ratio": float(ratio.min()),
            "min_radius_ratio": float(rr.min()), "mean_radius_ratio": float(rr.mean()),
            "volume": float((dets * TET10.quad_weights[None, :]).sum())}
