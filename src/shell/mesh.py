"""Structured quad shell meshes for tests and examples (nodes (N,3), quads (E,4) counter clockwise about the normal)."""

from __future__ import annotations

import numpy as np


def grid_quads(nu: int, nv: int, periodic_u: bool = False) -> np.ndarray:
    """Quads of an (nu x nv) cell grid; nodes are numbered ``i * (nv + 1) + j`` (i along u, j along v), with
    ``periodic_u`` the last u row is the first."""
    nuk = nu if periodic_u else nu + 1
    q = []
    for i in range(nu):
        i2 = (i + 1) % nuk
        for j in range(nv):
            q.append([i * (nv + 1) + j, i2 * (nv + 1) + j, i2 * (nv + 1) + j + 1, i * (nv + 1) + j + 1])
    return np.array(q, np.int32)


def rect_plate(lx: float, ly: float, nx: int, ny: int, x0: float = 0.0, y0: float = 0.0):
    xs = x0 + np.linspace(0, lx, nx + 1)
    ys = y0 + np.linspace(0, ly, ny + 1)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    x = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1)
    return x, grid_quads(nx, ny)


def cylinder(radius: float, length: float, n_circ: int, n_axial: int, z0: float = 0.0):
    """Axis along z, normal pointing outward; node numbering ring by ring (i = axial row)."""
    th = np.arange(n_circ) * 2 * np.pi / n_circ
    z = z0 + np.linspace(0, length, n_axial + 1)
    x = []
    for zz in z:
        for t in th:
            x.append([radius * np.cos(t), radius * np.sin(t), zz])
    x = np.array(x)
    q = []
    for k in range(n_axial):
        for i in range(n_circ):
            i2 = (i + 1) % n_circ
            a, b = k * n_circ + i, k * n_circ + i2
            q.append([a, b, b + n_circ, a + n_circ])  # normal = (tangent x axial) outward
    return x, np.array(q, np.int32)


def revolved(profile_rz: np.ndarray, n_circ: int):
    """Surface of revolution about z from a polyline (r, z) (rows from bottom to top). Rows with r = 0 are
    not allowed (leave a small hole). Returns nodes ring by ring and outward quads for increasing z."""
    th = np.arange(n_circ) * 2 * np.pi / n_circ
    x = np.array([[r * np.cos(t), r * np.sin(t), z] for r, z in profile_rz for t in th])
    q = []
    for k in range(len(profile_rz) - 1):
        for i in range(n_circ):
            i2 = (i + 1) % n_circ
            a, b = k * n_circ + i, k * n_circ + i2
            q.append([a, b, b + n_circ, a + n_circ])
    return x, np.array(q, np.int32)
