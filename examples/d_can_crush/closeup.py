"""Deformation drawing helpers of the can videos: faces coloured by face strain, mesh lines in one dark colour (CLAUDE.md).

The faces are coloured by their strain (``face_mesh``: one flat colour per face, white 0, #FF0000 at the 99th percentile of the run,
``src/rendering/deformation_lines.py``). The lines are drawn in 2D over the OpenGL render (``cv2.line``, anti-aliased), from the projected node
positions, all in ``EDGE_COLOR``. Hidden lines are removed in two ways: a z-buffer test of the edge midpoints against the surface, and only on pixels where
the can is the visible object (``can_mask``: the same view rendered with the can painted magenta and without it, so a finger or platen in front
of the can covers the lines). ``grid_thin`` keeps every n-th mesh line of the structured can mesh (node = row * n_circ + column).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.rendering.deformation_lines import EDGE_COLOR, edge_strain, edges_of, face_strain, red_end, strain_colors  # noqa: E402,F401
from src.rendering.scene_renderer import view_params  # noqa: E402


def grid_keep(edges: np.ndarray, n_circ: int, k_ax: int = 1, k_circ: int = 1) -> np.ndarray:
    """Boolean mask of the edges of every ``k_circ``-th axial line (same column, rows differ) and every ``k_ax``-th circumferential line (same row) of the
    revolved can mesh (node = row * n_circ + column)."""
    r, c = edges // n_circ, edges % n_circ
    axial = c[:, 0] == c[:, 1]
    return np.where(axial, c[:, 0] % k_circ == 0, r[:, 0] % k_ax == 0)


def grid_thin(edges: np.ndarray, n_circ: int, k_ax: int = 1, k_circ: int = 1) -> np.ndarray:
    return edges[grid_keep(edges, n_circ, k_ax, k_circ)]


def vertex_normals(X: np.ndarray, tri: np.ndarray, outward_from: np.ndarray | None = None) -> np.ndarray:
    """Area weighted vertex normals; flipped as a whole so that they point away from the axis ``outward_from`` (x, y of a point)."""
    X = np.asarray(X, np.float64)
    fn = np.cross(X[tri[:, 1]] - X[tri[:, 0]], X[tri[:, 2]] - X[tri[:, 0]])
    n = np.zeros_like(X)
    for k in range(3):
        np.add.at(n, tri[:, k], fn)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    return n


def project_points(cam, size, P: np.ndarray):
    """Pixels (N, 2) and camera depth (N) of world points ``P`` in an image of ``size`` = (W, H)."""
    R, pos, fx, fy, cx, cy = view_params(cam, *size)
    c = (np.asarray(P, np.float64) - pos) @ R.T
    z = np.maximum(c[:, 2], 1e-9)
    return np.stack([fx * c[:, 0] / z + cx, fy * c[:, 1] / z + cy], axis=1), c[:, 2]


def depth_map(cam, size, X: np.ndarray, tri: np.ndarray, scale: float = 0.5) -> np.ndarray:
    """Depth image (H*scale, W*scale, camera z, inf where empty) of the triangles, painter's algorithm with the centroid depth."""
    import cv2

    w, h = size
    px, z = project_points(cam, size, X)
    p = (px * scale).astype(np.float32)
    tz = z[tri].mean(axis=1)
    order = np.argsort(-tz)
    img = np.full((int(h * scale), int(w * scale)), np.inf, np.float32)
    ok = (z[tri] > 1e-6).all(axis=1)
    for t in order[ok[order]]:
        cv2.fillConvexPoly(img, np.round(p[tri[t]] * 8).astype(np.int32), float(tz[t]), cv2.LINE_8, 3)
    return img


def visible_edges(cam, size, X, tri, edges, eps: float, scale: float = 0.5) -> np.ndarray:
    """Boolean mask of the edges whose midpoint is not hidden behind the surface by more than ``eps`` [m] (z-buffer test)."""
    dm = depth_map(cam, size, X, tri, scale)
    mid = 0.5 * (X[edges[:, 0]] + X[edges[:, 1]])
    px, z = project_points(cam, size, mid)
    u = np.round(px[:, 0] * scale).astype(int)
    v = np.round(px[:, 1] * scale).astype(int)
    inside = (u >= 0) & (u < dm.shape[1]) & (v >= 0) & (v < dm.shape[0])
    d = np.where(inside, dm[np.clip(v, 0, dm.shape[0] - 1), np.clip(u, 0, dm.shape[1] - 1)], np.inf)
    return inside & (z <= d + eps)


def face_mesh(X: np.ndarray, tri: np.ndarray, face_rgb: np.ndarray):
    """Vertices, triangles and vertex colours of a mesh with one flat colour per triangle (vertices duplicated)."""
    V = np.asarray(X, np.float64)[tri].reshape(-1, 3)
    F = np.arange(len(V)).reshape(-1, 3)
    return V, F, np.repeat(np.asarray(face_rgb, np.float32), 3, axis=0)


def quad_colors(strain_quads: np.ndarray, red: float) -> np.ndarray:
    """Colour per triangle (two triangles per quad, ordered like ``quads[:, [0, 1, 2]]`` then ``quads[:, [0, 2, 3]]``)."""
    c = strain_colors(strain_quads, red)
    return np.concatenate([c, c])


def draw_lines(img: np.ndarray, cam, X: np.ndarray, edges: np.ndarray, normals: np.ndarray | None,
               mask: np.ndarray | None = None, width: float = 1.7, tri: np.ndarray | None = None, eps: float = 2e-3,
               color=EDGE_COLOR) -> np.ndarray:
    """Draw ``edges`` of the nodes ``X`` in one plain colour (default ``EDGE_COLOR``) on ``img`` (H, W, 3 uint8); returns a copy.
    ``normals``: outward vertex normals for the back-face test (None: no test); ``mask`` (H, W): pixels where the lines may show."""
    import cv2

    h, w = img.shape[:2]
    S = 4   # supersampling of the line layer for anti-aliasing
    px, depth = project_points(cam, (w, h), X)
    campos = view_params(cam, w, h)[1]
    facing = np.einsum("ij,ij->i", normals, campos - X) > 0.0 if normals is not None else np.ones(len(X), bool)
    vis = (facing[edges[:, 0]] | facing[edges[:, 1]]) & (depth[edges[:, 0]] > 0) & (depth[edges[:, 1]] > 0)
    if tri is not None:   # z-buffer test of the edge midpoints against the surface
        vis = vis & visible_edges(cam, (w, h), X, tri, edges, eps)
    e = edges[vis]
    col = np.tile(np.round(np.asarray(color) * 255).astype(np.uint8), (len(e), 1))
    layer = np.zeros((h * S, w * S, 3), np.uint8)
    cov = np.zeros((h * S, w * S), np.uint8)
    p = np.round(px * S).astype(np.int64)
    inb = (np.abs(px[e[:, 0], 0] - w / 2) < 2 * w) & (np.abs(px[e[:, 0], 1] - h / 2) < 2 * h)
    th = max(1, int(round(width * S)))
    for (a, b), c in zip(e[inb], col[inb]):
        pa, pb = (int(p[a, 0]), int(p[a, 1])), (int(p[b, 0]), int(p[b, 1]))
        cv2.line(layer, pa, pb, (int(c[0]), int(c[1]), int(c[2])), th, cv2.LINE_8)
        cv2.line(cov, pa, pb, 255, th, cv2.LINE_8)
    layer = cv2.resize(layer, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    alpha = cv2.resize(cov, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    # INTER_AREA averaged the colour with black where only part of the pixel is covered: undo that
    layer = layer / np.maximum(alpha[:, :, None], 1e-6)
    if mask is not None:
        alpha = alpha * mask
    out = img.astype(np.float32) * (1 - alpha[:, :, None]) + np.clip(layer, 0, 255) * alpha[:, :, None]
    return out.astype(np.uint8)


def can_mask(with_can: np.ndarray, without_can: np.ndarray, tol: int = 6) -> np.ndarray:
    """Pixels where the can is visible: the render with the can differs from the render without it."""
    d = np.abs(with_can.astype(np.int16) - without_can.astype(np.int16)).max(axis=2)
    import cv2

    m = (d > tol).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(np.float32)


def colorbar(img: np.ndarray, red: float, x: int, y: int, h: int, label_font, small_font, w: int = 34, title: str = "Face strain",
             subtitle: str = "mean edge |l / l0 - 1|", notes: tuple = ()) -> np.ndarray:
    """Draw a vertical colour bar (white at the bottom = 0, red at the top = ``red``, the top label reads ">= value") with ticks and
    optional note lines under it, at ``x, y`` (top left) on ``img``."""
    from PIL import Image, ImageDraw

    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im, "RGBA")
    dr.rectangle([x - 14, y - 58, x + w + 215, y + h + 20 + 22 * len(notes)], fill=(255, 255, 255, 235))
    t = np.linspace(1.0, 0.0, h)
    bar = (strain_colors(t, 1.0) * 255).astype(np.uint8)
    im.paste(Image.fromarray(np.repeat(bar[:, None, :], w, axis=1)), (x, y))
    dr.rectangle([x, y, x + w, y + h], outline=(90, 90, 90))
    dr.text((x - 4, y - 50), title, fill=(0, 0, 0), font=label_font)
    dr.text((x - 4, y - 26), subtitle, fill=(60, 60, 60), font=small_font)
    for f in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = y + h - int(f * h)
        dr.line([x + w, yy, x + w + 8, yy], fill=(60, 60, 60))
        dr.text((x + w + 12, yy - 10), (">= " if f == 1.0 else "") + f"{100 * f * red:.3g} %", fill=(0, 0, 0), font=small_font)
    for k, n in enumerate(notes):
        dr.text((x - 4, y + h + 24 + 22 * k), n, fill=(60, 60, 60), font=small_font)
    return np.asarray(im)
