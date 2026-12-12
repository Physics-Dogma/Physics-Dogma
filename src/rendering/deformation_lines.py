"""Deformation close-up drawing (see CLAUDE.md): faces coloured by deformation, mesh lines in one plain colour.

Faces: white for zero deformation, vivid red (#FF0000) at the 99th percentile of the run (larger values stay red).
The deformation of an edge is its engineering strain |l / l0 - 1|, which ignores rigid motion; a face takes the mean of its edges.
"""

from __future__ import annotations

import numpy as np

EDGE_COLOR = (0.13, 0.13, 0.13)  # mesh lines: dark grey, not coloured by deformation
RED_PERCENTILE = 99.0


def edges_of(cells: np.ndarray) -> np.ndarray:
    """Unique undirected edges (E, 2) of surface polygons (triangles, quads in cyclic order); tetrahedra: tet_edges."""
    cells = np.asarray(cells, dtype=np.int64)
    k = cells.shape[1]
    pairs = [(i, (i + 1) % k) for i in range(k)]
    e = np.concatenate([cells[:, [a, b]] for a, b in pairs])
    e.sort(axis=1)
    return np.unique(e, axis=0)


def tet_edges(tets: np.ndarray) -> np.ndarray:
    """Unique edges (E, 2) of linear tetrahedra (first 4 nodes of each cell)."""
    t = np.asarray(tets, dtype=np.int64)[:, :4]
    e = np.concatenate([t[:, [a, b]] for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))])
    e.sort(axis=1)
    return np.unique(e, axis=0)


def edge_strain(rest: np.ndarray, pos: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """|l / l0 - 1| per edge."""
    l0 = np.linalg.norm(rest[edges[:, 1]] - rest[edges[:, 0]], axis=1)
    l = np.linalg.norm(pos[edges[:, 1]] - pos[edges[:, 0]], axis=1)
    return np.abs(l / np.maximum(l0, 1e-30) - 1.0)


def face_strain(rest: np.ndarray, pos: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Mean |l / l0 - 1| over the edges of each face (triangles or quads)."""
    faces = np.asarray(faces, dtype=np.int64)
    k = faces.shape[1]
    return np.mean([edge_strain(rest, pos, faces[:, [i, (i + 1) % k]]) for i in range(k)], axis=0)


def red_end(values) -> float:
    """Value drawn vivid red: the 99th percentile of all values of the run (all faces, all frames)."""
    return float(np.percentile(np.concatenate([np.ravel(v) for v in values]), RED_PERCENTILE))


def strain_colors(strain: np.ndarray, strain_red: float) -> np.ndarray:
    """RGB in [0, 1]: white at 0, #FF0000 at strain_red and above (label the colour bar end with ">=")."""
    s = np.clip(np.asarray(strain, dtype=np.float64) / max(float(strain_red), 1e-30), 0.0, 1.0)
    return np.stack([np.ones_like(s), 1.0 - s, 1.0 - s], axis=-1)


if __name__ == "__main__":
    rest = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    E = tet_edges(np.array([[0, 1, 2, 3]]))
    assert len(E) == 6 and len(edges_of(np.array([[0, 1, 2], [1, 2, 3]]))) == 5
    pos = rest.copy()
    pos[1, 0] = 1.1  # stretch edge 0-1 by 10 %
    s = edge_strain(rest, pos, E)
    c = strain_colors(s, s.max())
    assert np.allclose(c[s == 0], 1.0) and np.allclose(c[np.argmax(s)], [1, 0, 0])
    assert np.allclose(edge_strain(rest, rest @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]]).T + 3, E), 0)
    F = np.array([[0, 1, 2], [0, 2, 3]])
    assert np.allclose(face_strain(rest, pos, F), [(0.1 + abs(np.hypot(1.1, 1) / np.sqrt(2) - 1)) / 3, 0])
    assert abs(red_end([np.arange(101.0)]) - 99.0) < 1e-9
    print("ok")
