"""Triangle meshes of a rectangular piece of fabric and their fixed (rest-state) operators.

The sheet is a regular grid of ``nx`` x ``ny`` nodes with alternating diagonals (each quad is split along the
diagonal whose direction alternates like a checkerboard), so the mesh has no preferred diagonal direction. The
material axes are the grid axes: warp along the first axis (``u``), weft along the second (``v``).

Fixed operators built here (the rest state is flat):

* lumped nodal mass ``m_i = rho_A * (sum of the areas of the triangles of i) / 3``;
* ``Dm_inv`` (T, 2, 2): inverse of the rest edge matrix of each triangle in material coordinates (constant strain
  triangles);
* the bending operator of the quadratic (isometric) bending model: for deformations that keep lengths (cloth stretches by
  less than 1e-3 here), the plate energy ``B/2 (kappa_1^2 + kappa_2^2)`` per unit area equals ``B/2 (kappa_1 + kappa_2)^2``
  (the Gaussian curvature vanishes) and ``kappa_1 + kappa_2`` is the length of the Laplace-Beltrami operator applied to the
  position, so the energy is ``B/2 integral |Delta x|^2 dA`` (Bergou, Wardetzky, Harmon, Zorin, Grinspun 2006, "A quadratic
  bending model for inextensible surfaces", SGP; Wardetzky, Bergou, Harmon, Zorin, Grinspun 2007, "Discrete quadratic
  curvature energies", CAGD 24). Discretised with the cotangent Laplacian ``L`` of the flat rest state and the mixed Voronoi
  areas ``A_i`` of Meyer, Desbrun, Schroeder, Barr 2003 at the interior nodes: ``E = 1/2 x^T Q x``,
  ``Q = B L_I^T diag(1/A_I) L_I`` (rows of the interior nodes ``I``; free edges carry no moment, the natural boundary
  condition). ``Q`` is constant (the Hessian of the bending energy does not change), every rigid motion has zero energy
  (each interior row of ``L`` annihilates affine fields). On a cylinder the discrete energy converges to ``B kappa^2 / 2``
  with the error of the half-cell strip along the free edges (the interior-node areas miss it): 0.901, 0.950, 0.975 of the
  exact value for 20, 40, 80 cells across, the same for bending about the warp, the weft and the diagonal (no mesh
  direction is preferred; ``tests/test_cloth_reference.py``). The hinge-based form of Bergou et al. 2006 was tried first and
  rejected: 1.46 against 2.23 for bending along the grid and along the diagonal on this mesh (research.md).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

@dataclass
class ClothMesh:
    X: np.ndarray          # (n, 3) rest positions [m]
    uv: np.ndarray         # (n, 2) material coordinates (warp, weft) [m]
    tris: np.ndarray       # (T, 3)
    edges: np.ndarray      # (E, 2) unique edges
    nx: int = 0
    ny: int = 0

    @property
    def n(self) -> int:
        return len(self.X)

    def tri_areas(self) -> np.ndarray:
        a, b, c = (self.uv[self.tris[:, k]] for k in range(3))
        return 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))

    def masses(self, rho_A: float) -> np.ndarray:
        m = np.zeros(self.n)
        np.add.at(m, self.tris.ravel(), np.repeat(rho_A * self.tri_areas() / 3.0, 3))
        return m

    def Dm_inv(self) -> np.ndarray:
        a, b, c = (self.uv[self.tris[:, k]] for k in range(3))
        Dm = np.stack([b - a, c - a], axis=2)          # (T, 2, 2), columns = edges
        return np.linalg.inv(Dm)

    def boundary_nodes(self) -> np.ndarray:
        e = np.sort(np.r_[self.tris[:, [0, 1]], self.tris[:, [1, 2]], self.tris[:, [2, 0]]], axis=1)
        u, c = np.unique(e, axis=0, return_counts=True)
        b = np.zeros(self.n, bool)
        b[u[c == 1].ravel()] = True
        return b

    def cotan_laplacian(self) -> sp.csr_matrix:
        """Cotangent Laplacian (n x n, negative semi-definite) of the flat rest state."""
        P = np.c_[self.uv, np.zeros(self.n)]
        rows, cols, vals = [], [], []
        for k in range(3):
            i, j, o = self.tris[:, k], self.tris[:, (k + 1) % 3], self.tris[:, (k + 2) % 3]
            a, b = P[i] - P[o], P[j] - P[o]
            c = 0.5 * np.einsum("ij,ij->i", a, b) / np.linalg.norm(np.cross(a, b), axis=1)
            rows += [i, j, i, j]
            cols += [j, i, i, j]
            vals += [c, c, -c, -c]
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(self.n, self.n))

    def mixed_areas(self) -> np.ndarray:
        """Mixed Voronoi areas of the nodes (Meyer et al. 2003): Voronoi areas in non-obtuse triangles, else half / quarter
        of the triangle."""
        P = self.uv
        A = np.zeros(self.n)
        for t in self.tris:
            p = P[t]
            area = 0.5 * abs((p[1, 0] - p[0, 0]) * (p[2, 1] - p[0, 1]) - (p[1, 1] - p[0, 1]) * (p[2, 0] - p[0, 0]))
            ang = []
            for k in range(3):
                a, b = p[(k + 1) % 3] - p[k], p[(k + 2) % 3] - p[k]
                ang.append(np.arctan2(abs(a[0] * b[1] - a[1] * b[0]), a @ b))
            if max(ang) > 0.5 * np.pi + 1e-12:
                for k in range(3):
                    A[t[k]] += 0.5 * area if ang[k] > 0.5 * np.pi + 1e-12 else 0.25 * area
            else:
                for k in range(3):
                    i, j, l = t[k], t[(k + 1) % 3], t[(k + 2) % 3]
                    A[i] += (np.sum((P[j] - P[i]) ** 2) / np.tan(ang[(k + 2) % 3]) + np.sum((P[l] - P[i]) ** 2) / np.tan(ang[(k + 1) % 3])) / 8.0
        return A

    def bending_matrix(self, B: float) -> sp.csr_matrix:
        """Scalar (n x n) matrix ``Qs`` with the bending energy ``1/2 sum_d x_d^T Qs x_d`` (d = x, y, z)."""
        L = self.cotan_laplacian()
        I = np.nonzero(~self.boundary_nodes())[0]
        Li = L[I]
        return (B * (Li.T @ sp.diags(1.0 / self.mixed_areas()[I]) @ Li)).tocsr()


def _edges(tris: np.ndarray) -> np.ndarray:
    e = np.sort(np.r_[tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], axis=1)
    return np.unique(e, axis=0).astype(np.int64)


def grid_sheet(Lu: float, Lv: float, nu: int, nv: int, origin=(0.0, 0.0, 0.0), axes=None) -> ClothMesh:
    """Rectangular sheet ``Lu x Lv`` with ``nu x nv`` nodes (alternating diagonals). ``axes``: (3, 2) world directions of the
    warp and weft axes (default x and y); the rest state lies flat in the plane they span through ``origin``."""
    u = np.linspace(0.0, Lu, nu)
    v = np.linspace(0.0, Lv, nv)
    U, V = np.meshgrid(u, v, indexing="ij")
    uv = np.c_[U.ravel(), V.ravel()]
    idx = np.arange(nu * nv).reshape(nu, nv)
    tris = []
    for i in range(nu - 1):
        for j in range(nv - 1):
            a, b, c, d = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
            if (i + j) % 2 == 0:
                tris += [(a, b, c), (a, c, d)]
            else:
                tris += [(a, b, d), (b, c, d)]
    tris = np.array(tris, dtype=np.int64)
    A = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]) if axes is None else np.asarray(axes, float)
    X = np.asarray(origin, float)[None, :] + uv @ A.T
    edges = _edges(tris)
    return ClothMesh(X=X, uv=uv, tris=tris, edges=edges, nx=nu, ny=nv)


def disc_sheet(R: float, h: float) -> ClothMesh:
    """Circular sheet of radius ``R`` (drape test): nodes of a grid of spacing ``h`` inside the circle plus a ring of nodes on
    it, triangulated by Delaunay; material axes x (warp) and y (weft)."""
    from scipy.spatial import Delaunay

    n_ring = int(np.ceil(2 * np.pi * R / h))
    g = np.arange(-R, R + 1e-12, h)
    G = np.array([(x, y) for x in g for y in g if x * x + y * y < (R - 0.6 * h) ** 2])
    t = np.linspace(0, 2 * np.pi, n_ring, endpoint=False)
    ring = R * np.c_[np.cos(t), np.sin(t)]
    uv = np.vstack([G, ring])
    tris = Delaunay(uv).simplices.astype(np.int64)
    a, b, c = uv[tris[:, 0]], uv[tris[:, 1]], uv[tris[:, 2]]
    cr = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    tris[cr < 0] = tris[cr < 0][:, [0, 2, 1]]
    keep = np.abs(cr) > 1e-12 * h * h
    tris = tris[keep]
    edges = _edges(tris)
    X = np.c_[uv, np.zeros(len(uv))]
    return ClothMesh(X=X, uv=uv, tris=tris, edges=edges)
