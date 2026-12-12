"""Triangle meshes for the scene renderer: file readers (OBJ, binary STL) and primitives.

A :class:`TriMesh` is an indexed triangle list with optional per-vertex normals, texture
coordinates and colours. Readers and primitives here are plain numpy; nothing is drawn.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np


@dataclass
class TriMesh:
    vertices: np.ndarray                 # (V, 3)
    faces: np.ndarray                    # (F, 3) int
    normals: np.ndarray | None = None    # (V, 3) unit, or None (flat shading from the geometry)
    uv: np.ndarray | None = None         # (V, 2), OBJ convention (v = 0 at the bottom of the image)
    colors: np.ndarray | None = None     # (V, 3) in [0, 1]

    def transformed(self, R: np.ndarray, t: np.ndarray, scale=None) -> "TriMesh":
        """Copy with ``p → R @ (scale * p) + t`` (normals rotated; non-uniform scale re-normalised)."""
        s = np.ones(3) if scale is None else np.broadcast_to(np.asarray(scale, float), (3,))
        V = (self.vertices * s) @ np.asarray(R, float).T + np.asarray(t, float)
        N = None
        if self.normals is not None:
            N = (self.normals / s) @ np.asarray(R, float).T
            N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-20)
        return TriMesh(V, self.faces.copy(), N, None if self.uv is None else self.uv.copy(),
                       None if self.colors is None else self.colors.copy())


def merge(meshes: list[TriMesh]) -> TriMesh:
    """One mesh from several (attributes kept only when every part has them; colours default white)."""
    off, F = 0, []
    for m in meshes:
        F.append(m.faces + off)
        off += len(m.vertices)
    V = np.concatenate([m.vertices for m in meshes])
    N = np.concatenate([m.normals for m in meshes]) if all(m.normals is not None for m in meshes) else None
    uv = np.concatenate([m.uv for m in meshes]) if all(m.uv is not None for m in meshes) else None
    C = np.concatenate([m.colors if m.colors is not None else np.ones((len(m.vertices), 3)) for m in meshes])
    return TriMesh(V, np.concatenate(F), N, uv, C)


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Area-weighted smooth vertex normals."""
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V, dtype=float)
    for k in range(3):
        np.add.at(N, F[:, k], n)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-20)


def _parse_face_corner(tok: str) -> tuple[int, int, int]:
    p = tok.split("/")
    v = int(p[0])
    t = int(p[1]) if len(p) > 1 and p[1] else 0
    n = int(p[2]) if len(p) > 2 and p[2] else 0
    return v, t, n


@lru_cache(maxsize=256)
def load_obj(path: str | Path) -> TriMesh:
    """Wavefront OBJ (``v``, ``vt``, ``vn``, polygon ``f`` fan-triangulated). One output vertex per
    distinct (position, texcoord, normal) corner; without ``vn`` the normals are smooth, computed
    over shared positions (so texture seams do not show)."""
    vs, vts, vns, corners = [], [], [], []
    with open(path) as f:
        for ln in f:
            if ln.startswith("v "):
                vs.append(ln[2:].split()[:3])
            elif ln.startswith("vt "):
                vts.append(ln[3:].split()[:2])
            elif ln.startswith("vn "):
                vns.append(ln[3:].split()[:3])
            elif ln.startswith("f "):
                c = [_parse_face_corner(t) for t in ln[2:].split()]
                for k in range(1, len(c) - 1):
                    corners.extend((c[0], c[k], c[k + 1]))
    P = np.asarray(vs, float)
    T = np.asarray(vts, float).reshape(-1, 2)
    Nf = np.asarray(vns, float).reshape(-1, 3)
    C = np.asarray(corners, np.int64).reshape(-1, 3)
    for j, n in enumerate((len(P), len(T), len(Nf))):  # 1-based, negative = relative to the end
        neg = C[:, j] < 0
        C[neg, j] += n + 1
    C -= 1  # missing entries become -1
    uniq, inv = np.unique(C, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    V = P[uniq[:, 0]]
    F = inv.reshape(-1, 3)
    uv = T[uniq[:, 1]] if len(T) and np.all(uniq[:, 1] >= 0) else None
    if len(Nf) and np.all(uniq[:, 2] >= 0):
        N = Nf[uniq[:, 2]]
        N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-20)
    else:
        Np = vertex_normals(P, C[:, 0].reshape(-1, 3))
        N = Np[uniq[:, 0]]
    return TriMesh(V, F, N, uv)


@lru_cache(maxsize=64)
def load_stl(path: str | Path) -> TriMesh:
    """Binary STL (vertices welded by exact position; flat shading)."""
    data = Path(path).read_bytes()
    n = int(np.frombuffer(data, np.uint32, 1, 80)[0])
    if 84 + 50 * n != len(data):
        raise ValueError(f"{path}: not a binary STL")
    rec = np.frombuffer(data, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), n, 84)
    P = rec["v"].reshape(-1, 3).astype(float)
    V, inv = np.unique(P, axis=0, return_inverse=True)
    return TriMesh(V, inv.reshape(-1, 3), None)


# ------------------------------------------------------------------ primitives
def box(center, size, *, subdiv_top: int = 1) -> TriMesh:
    """Axis-aligned box (outward winding, flat shading); the top face split into
    ``subdiv_top`` × ``subdiv_top`` quads (smaller triangles keep big faces cheap to draw)."""
    c, h = np.asarray(center, float), 0.5 * np.asarray(size, float)
    V, F = [], []

    def quad_grid(o, a, b, n):
        base = len(V)
        for i in range(n + 1):
            for j in range(n + 1):
                V.append(o + a * i / n + b * j / n)
        for i in range(n):
            for j in range(n):
                k = base + i * (n + 1) + j
                F.extend([(k, k + n + 1, k + n + 2), (k, k + n + 2, k + 1)])

    x, y, z = np.eye(3)
    hx, hy, hz = h
    quad_grid(c + [-hx, -hy, hz], 2 * hx * x, 2 * hy * y, int(subdiv_top))      # +z
    quad_grid(c + [-hx, -hy, -hz], 2 * hy * y, 2 * hx * x, 1)                   # -z
    quad_grid(c + [hx, -hy, -hz], 2 * hy * y, 2 * hz * z, 1)                    # +x
    quad_grid(c + [-hx, -hy, -hz], 2 * hz * z, 2 * hy * y, 1)                   # -x
    quad_grid(c + [-hx, hy, -hz], 2 * hz * z, 2 * hx * x, 1)                    # +y
    quad_grid(c + [-hx, -hy, -hz], 2 * hx * x, 2 * hz * z, 1)                   # -y
    return TriMesh(np.asarray(V, float), np.asarray(F, np.int64), None)


def plane(center, half_size: float) -> TriMesh:
    """Horizontal square (+z normal)."""
    c = np.asarray(center, float)
    h = float(half_size)
    V = c + np.array([[-h, -h, 0], [h, -h, 0], [h, h, 0], [-h, h, 0]], float)
    return TriMesh(V, np.array([[0, 1, 2], [0, 2, 3]]), np.tile([0.0, 0.0, 1.0], (4, 1)))


def _frame_from_z(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, float) / max(np.linalg.norm(z), 1e-20)
    a = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(a, z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], axis=1)


def cylinder(a, b, radius: float, *, n: int = 24, caps: bool = True) -> TriMesh:
    """Cylinder from ``a`` to ``b`` (smooth side, flat caps)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    R = _frame_from_z(b - a)
    th = 2 * np.pi * np.arange(n) / n
    ring = np.stack([np.cos(th), np.sin(th), np.zeros(n)], axis=1)
    side_n = ring @ R.T
    V = np.concatenate([a + radius * side_n, b + radius * side_n])
    N = np.concatenate([side_n, side_n])
    i = np.arange(n)
    j = (i + 1) % n
    F = [np.stack([i, j, n + j], 1), np.stack([i, n + j, n + i], 1)]
    parts = [TriMesh(V, np.concatenate(F), N)]
    if caps:
        for c, s in ((a, -1.0), (b, 1.0)):
            Vc = np.concatenate([c[None], c + radius * side_n])
            Fc = np.stack([np.zeros(n, int), 1 + (j if s > 0 else i), 1 + (i if s > 0 else j)], 1)
            parts.append(TriMesh(Vc, Fc, np.tile(s * R[:, 2], (n + 1, 1))))
    return merge(parts)


def cone(base, tip, radius: float, *, n: int = 24) -> TriMesh:
    """Cone (smooth side normals, flat base)."""
    base, tip = np.asarray(base, float), np.asarray(tip, float)
    R = _frame_from_z(tip - base)
    L = np.linalg.norm(tip - base)
    th = 2 * np.pi * np.arange(n) / n
    ring = np.stack([np.cos(th), np.sin(th), np.zeros(n)], axis=1) @ R.T
    sn = ring * L + R[:, 2] * radius  # side normal: radial · L + axial · r
    sn /= np.linalg.norm(sn, axis=1, keepdims=True)
    i = np.arange(n)
    j = (i + 1) % n
    # one apex vertex per side triangle so its normal is the triangle's mean direction
    apex_n = sn + np.roll(sn, -1, axis=0)
    apex_n /= np.linalg.norm(apex_n, axis=1, keepdims=True)
    V = np.concatenate([base + radius * ring, np.repeat(tip[None], n, 0)])
    N = np.concatenate([sn, apex_n])
    side = TriMesh(V, np.stack([i, j, n + i], 1), N)
    Vc = np.concatenate([base[None], base + radius * ring])
    cap = TriMesh(Vc, np.stack([np.zeros(n, int), 1 + j, 1 + i], 1), np.tile(-R[:, 2], (n + 1, 1)))
    return merge([side, cap])


def arrow(origin, vec, width: float) -> TriMesh | None:
    """Force arrow from ``origin`` to ``origin + vec``: shaft of radius 1.2 ``width`` and a cone head
    (radius 2.5 ``width``, length 6.5 ``width``, at most 45 % of the arrow)."""
    o, v = np.asarray(origin, float), np.asarray(vec, float)
    L = float(np.linalg.norm(v))
    if L < 1e-9:
        return None
    d = v / L
    head = min(6.5 * width, 0.45 * L)
    s = o + (L - head) * d
    return merge([cylinder(o, s, 1.2 * width, n=24), cone(s, o + v, 2.5 * width, n=24)])


def polyline_tubes(segments, radius: float) -> TriMesh | None:
    parts = [cylinder(a, b, radius, n=8) for a, b in segments if np.linalg.norm(np.asarray(b) - np.asarray(a)) > 1e-9]
    return merge(parts) if parts else None


def sphere(center, radius: float, *, n: int = 16) -> TriMesh:
    th = np.linspace(0, np.pi, n + 1)
    ph = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False)
    T, P = np.meshgrid(th, ph, indexing="ij")
    N = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1).reshape(-1, 3)
    m = 2 * n
    F = []
    for i in range(n):
        for j in range(m):
            a, b = i * m + j, i * m + (j + 1) % m
            F.extend([(a, a + m, b + m), (a, b + m, b)])
    return TriMesh(np.asarray(center, float) + radius * N, np.asarray(F), N)
