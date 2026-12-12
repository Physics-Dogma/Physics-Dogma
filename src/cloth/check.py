"""Independent checks of cloth states (not used by the solver): mesh intersections and layering.

* :func:`edge_triangle_intersections`: pairs (edge, triangle) of the cloth that do not share a node and where the edge crosses
  the triangle (Moller-Trumbore segment test). A state without penetration has none. The solver keeps every contact distance
  above its offset by construction (CCD); this test does not use the solver's code.
* :func:`layered_fraction`: share of the cloth nodes that lie within ``gap`` of a part of the cloth that was at least ``rest``
  away in the flat rest state (the cloth lies on itself there: a fold).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def edge_triangle_intersections(x: np.ndarray, tris: np.ndarray, edges: np.ndarray, eps: float = 1e-12) -> int:
    x = np.asarray(x, float)
    cen = x[tris].mean(axis=1)
    rad = np.linalg.norm(x[tris] - cen[:, None, :], axis=2).max(axis=1)
    mid = 0.5 * (x[edges[:, 0]] + x[edges[:, 1]])
    half = 0.5 * np.linalg.norm(x[edges[:, 1]] - x[edges[:, 0]], axis=1)
    tree = cKDTree(cen)
    r = float(rad.max() + half.max())
    count = 0
    for e, nb in enumerate(tree.query_ball_point(mid, r)):
        a, b = edges[e]
        p0, d = x[a], x[b] - x[a]
        for t in nb:
            tri = tris[t]
            if a in tri or b in tri:
                continue
            v0, v1, v2 = x[tri[0]], x[tri[1]], x[tri[2]]
            e1, e2 = v1 - v0, v2 - v0
            h = np.cross(d, e2)
            det = e1 @ h
            if abs(det) < eps:
                continue
            f = 1.0 / det
            s = p0 - v0
            u = f * (s @ h)
            if u < 0.0 or u > 1.0:
                continue
            q = np.cross(s, e1)
            v = f * (d @ q)
            if v < 0.0 or u + v > 1.0:
                continue
            tt = f * (e2 @ q)
            if 0.0 <= tt <= 1.0:
                count += 1
    return count


def layered_fraction(x: np.ndarray, X_rest: np.ndarray, gap: float = 4e-3, rest: float = 0.03) -> float:
    tree = cKDTree(np.asarray(x, float))
    hit = np.zeros(len(x), bool)
    for i, j in tree.query_pairs(gap, output_type="ndarray"):
        if np.linalg.norm(X_rest[i] - X_rest[j]) > rest:
            hit[i] = hit[j] = True
    return float(hit.mean())
