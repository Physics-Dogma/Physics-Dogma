"""Close-up drawing of the shell ball (CLAUDE.md, deformation close-up): faces coloured by the deformation, mesh lines in one dark colour.

A face takes the mean engineering strain of its edges (``deformation_lines.face_strain``); white is zero, vivid red (#FF0000) is the
99th percentile of the run (all faces of all frames, ``deformation_lines.red_end``), larger values stay red. The faces are drawn
flat-coloured over a grey render of the same view (which supplies the lighting: the colour is multiplied by a mild shading factor
taken from the grey render, so the lit side shows the exact colour), the element edges in ``EDGE_COLOR`` on top. Only the faces that
face the camera are drawn (the ball is convex), far to near. Own code, independent of ``src/rendering/closeup.py``.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..rendering.deformation_lines import EDGE_COLOR, strain_colors
from ..rendering.scene_renderer import view_params

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BODY_GREY = (0.42, 0.45, 0.50)


def _project(cam, size, P):
    R, cpos, fx, fy, cx, cy = view_params(cam, *size)
    c = (np.asarray(P, float) - cpos) @ R.T
    return np.stack([fx * c[:, 0] / c[:, 2] + cx, fy * c[:, 1] / c[:, 2] + cy], axis=1), c[:, 2], cpos


def face_colour_image(grey: np.ndarray, cam, P: np.ndarray, quads: np.ndarray, strain: np.ndarray, red: float, edges: np.ndarray, *,
                      ss: int = 3, line_px: float = 1.3) -> np.ndarray:
    """``grey``: the render of the ball in a neutral colour (H, W, 3 uint8). Returns the image with the ball's faces coloured by ``strain`` (white 0 to
    #FF0000 at ``red``) and the edges in ``EDGE_COLOR``."""
    import cv2

    H, W = grey.shape[:2]
    uv, depth, cpos = _project(cam, (W, H), P)
    q = np.asarray(quads, np.int64)
    n = np.cross(P[q[:, 1]] - P[q[:, 0]], P[q[:, 2]] - P[q[:, 0]])
    cen = P[q].mean(axis=1)
    front = np.einsum("ij,ij->i", n, cpos - cen) > 0
    idx = np.nonzero(front)[0]
    idx = idx[np.argsort(-depth[q[idx]].mean(axis=1))]                 # far to near
    col = (255 * strain_colors(strain, red)).astype(np.uint8)
    layer = np.zeros((H * ss, W * ss, 3), np.uint8)
    mask = np.zeros((H * ss, W * ss), np.uint8)
    p = np.round(uv * ss).astype(np.int32)
    for i in idx:
        poly = p[q[i]]
        cv2.fillConvexPoly(layer, poly, tuple(int(v) for v in col[i]))
        cv2.fillConvexPoly(mask, poly, 255)
    # edges of the faces that face the camera, one dark colour
    e = np.concatenate([q[idx][:, [k, (k + 1) % 4]] for k in range(4)])
    e.sort(axis=1)
    e = np.unique(e, axis=0)
    ec = tuple(int(255 * c) for c in EDGE_COLOR)
    th = max(1, int(round(line_px * ss)))
    for a, b in e:
        cv2.line(layer, tuple(int(v) for v in p[a]), tuple(int(v) for v in p[b]), ec, th, cv2.LINE_8)
    layer = cv2.resize(layer, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
    alpha = cv2.resize(mask, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255.0
    lum = grey.astype(np.float32).mean(axis=2, keepdims=True)
    ball = alpha[..., 0] > 0.5
    shade = 0.82 + 0.18 * lum / max(float(lum[ball].max()) if ball.any() else 1.0, 1.0)
    shade = np.where(ball[..., None], shade, 1.0)
    lines = (np.abs(layer - np.array(ec, np.float32)).max(axis=2, keepdims=True) < 1.0)    # edge pixels keep their plain colour
    out = np.where(lines, layer, layer * shade)
    return np.clip(grey * (1 - alpha) + out * alpha, 0, 255).astype(np.uint8)


def colorbar(img: np.ndarray, red: float, *, label: str = "mean strain of") -> np.ndarray:
    """Vertical bar white (0) to #FF0000 (``red``, the 99th percentile of the run); the top label says ">=" because larger values stay red."""
    im = Image.fromarray(img)
    H, W = img.shape[:2]
    d = ImageDraw.Draw(im, "RGBA")
    f = ImageFont.truetype(FONT, max(14, H // 48))
    bw = max(18, W // 60)
    x0, y0, y1 = W - 24 - bw - 8 * f.size, int(0.26 * H), int(0.80 * H)
    d.rectangle([x0 - 10, y0 - int(3.6 * f.size), W - 8, y1 + int(1.6 * f.size)], fill=(255, 255, 255, 225))
    s = np.linspace(1, 0, y1 - y0)
    c = (255 * strain_colors(s, 1.0)).astype(np.uint8)
    for k in range(y1 - y0):
        d.line([(x0, y0 + k), (x0 + bw, y0 + k)], fill=tuple(int(v) for v in c[k]))
    d.rectangle([x0, y0, x0 + bw, y1], outline=(60, 60, 60))
    d.text((x0 + bw + 6, y1 - int(0.6 * f.size)), "0", font=f, fill=(20, 20, 20))
    d.text((x0 + bw + 6, y0 - int(0.4 * f.size)), f">= {100 * red:.2f} %", font=f, fill=(20, 20, 20))
    d.text((x0 - 4, y0 - int(3.3 * f.size)), label, font=f, fill=(20, 20, 20))
    d.text((x0 - 4, y0 - int(2.1 * f.size)), "the face edges", font=f, fill=(20, 20, 20))
    return np.asarray(im)


def caption(img: np.ndarray, text: str) -> np.ndarray:
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im, "RGBA")
    f = ImageFont.truetype(FONT, max(15, im.height // 42))
    lines, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if d.textlength(t, font=f) > im.width - 24 and cur:
            lines.append(cur)
            cur = w
        else:
            cur = t
    lines.append(cur)
    h = int(1.3 * f.size) * len(lines) + int(0.4 * f.size)
    y = im.height - h
    d.rectangle([0, y, im.width, y + h], fill=(255, 255, 255, 215))
    for k, ln in enumerate(lines):
        d.text((12, y + int(0.2 * f.size) + k * int(1.3 * f.size)), ln, font=f, fill=(20, 20, 20))
    return np.asarray(im)


def vertex_normals(P: np.ndarray, quads: np.ndarray) -> np.ndarray:
    """Area weighted outward vertex normals of the closed quad mesh."""
    q = np.asarray(quads, np.int64)
    fn = np.cross(P[q[:, 2]] - P[q[:, 0]], P[q[:, 3]] - P[q[:, 1]])
    n = np.zeros_like(P)
    for k in range(4):
        np.add.at(n, q[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)


def rear_faces(X0: np.ndarray, quads: np.ndarray, normal_to_camera: np.ndarray) -> np.ndarray:
    """Indices of the faces behind the cutting plane through the ball centre: the plane is fixed in the ball's rest frame (reference nodes ``X0``
    centred on the origin) with the normal pointing to the camera."""
    cen = np.asarray(X0, float)[np.asarray(quads, np.int64)].mean(axis=1)
    return np.nonzero(cen @ np.asarray(normal_to_camera, float) < -1e-9)[0]


def section_colour_image(grey: np.ndarray, cam, P: np.ndarray, quads: np.ndarray, X0: np.ndarray, strain: np.ndarray, red: float, *,
                         thickness: float, ss: int = 3, line_px: float = 1.3, tint: float = 1.0, base_rgb=(1.0, 1.0, 1.0),
                         lines: float | None = None) -> np.ndarray:
    """Section view of the shell ball: only the faces behind the cutting plane through the centre (normal towards the camera, fixed in the rest frame) are
    drawn, seen from inside (both sides of the shell are the same surface of the mid-surface mesh), coloured by ``strain`` (white 0 to #FF0000 at ``red``),
    mesh edges in ``EDGE_COLOR``, and the cut wall as a strip of the true thickness (offset of the cut nodes by +-t/2 along the shell normal). ``grey`` is
    a render of the scene behind (table, shadow); returns the composited image. ``tint`` (0 to 1) fades the strain colours in (at 0 the faces have the plain
    colour ``base_rgb``), ``lines`` (default: ``tint``) the mesh lines; the cut wall is always drawn."""
    import cv2

    H, W = grey.shape[:2]
    uv, depth, cpos = _project(cam, (W, H), P)
    fwd = cam.basis()[0]
    ncam = -np.array([fwd[0], fwd[1], 0.0])                          # the cutting plane is vertical, its normal points to the camera (along the view axis)
    ncam /= np.linalg.norm(ncam)
    q = np.asarray(quads, np.int64)
    idx = rear_faces(X0, q, ncam)
    idx = idx[np.argsort(-depth[q[idx]].mean(axis=1))]               # far to near
    nv = vertex_normals(P, q)
    dirc = cpos - np.asarray(P, float)
    dirc /= np.linalg.norm(dirc, axis=1, keepdims=True)
    shade_v = 0.80 + 0.20 * np.abs(np.einsum("ij,ij->i", nv, dirc))
    tint = float(np.clip(tint, 0.0, 1.0))
    line_a = tint if lines is None else float(np.clip(lines, 0.0, 1.0))
    col = (255 * ((1.0 - tint) * np.asarray(base_rgb, float)[None] + tint * strain_colors(strain, red))).astype(np.float32)
    layer = np.zeros((H * ss, W * ss, 3), np.uint8)
    mask = np.zeros((H * ss, W * ss), np.uint8)
    lines = np.zeros((H * ss, W * ss), np.uint8)
    p = np.round(uv * ss).astype(np.int32)
    for i in idx:
        c = np.clip(col[i] * shade_v[q[i]].mean(), 0, 255).astype(np.uint8)
        cv2.fillConvexPoly(layer, p[q[i]], tuple(int(v) for v in c))
        cv2.fillConvexPoly(mask, p[q[i]], 255)
    ec = tuple(int(255 * c) for c in EDGE_COLOR)
    th = max(1, int(round(line_px * ss)))
    if line_a > 0.0:
        e = np.concatenate([q[idx][:, [k, (k + 1) % 4]] for k in range(4)])
        e.sort(axis=1)
        for a, b in np.unique(e, axis=0):
            cv2.line(lines, tuple(int(v) for v in p[a]), tuple(int(v) for v in p[b]), 255, th, cv2.LINE_8)
    # the cut wall: nodes of the plane through the centre (reference y-like coordinate 0), ordered around the circle, offset +-t/2 along the normal
    X0 = np.asarray(X0, float)
    nrm_ref = ncam                                                     # the same plane in the rest frame (the ball only rotates about the view axis)
    on_cut = np.abs(X0 @ nrm_ref) < 1e-7
    ring = np.nonzero(on_cut)[0]
    ax = np.cross(nrm_ref, [0.0, 0.0, 1.0])
    ax /= np.linalg.norm(ax)
    ang = np.arctan2(X0[ring, 2], X0[ring] @ ax)
    ring = ring[np.argsort(ang)]
    out = P[ring] + 0.5 * thickness * nv[ring]
    inn = P[ring] - 0.5 * thickness * nv[ring]
    uo, _, _ = _project(cam, (W, H), out)
    ui, _, _ = _project(cam, (W, H), inn)
    po, pi = np.round(uo * ss).astype(np.int32), np.round(ui * ss).astype(np.int32)
    wall = (tuple(int(255 * 0.05) for _ in range(3)))
    n_r = len(ring)
    wl = np.zeros((H * ss, W * ss), np.uint8)
    for k in range(n_r):
        j = (k + 1) % n_r
        poly = np.array([po[k], po[j], pi[j], pi[k]])
        cv2.fillConvexPoly(wl, poly, 255)
        cv2.fillConvexPoly(mask, poly, 255)
    layer = cv2.resize(layer, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
    alpha = cv2.resize(mask, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255.0
    la = cv2.resize(lines, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255.0 * line_a
    layer = layer * (1 - la) + np.array(ec, np.float32) * la
    wa = cv2.resize(wl, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255.0     # the cut wall on top of faces and lines
    layer = layer * (1 - wa) + np.array(wall, np.float32) * wa
    return np.clip(grey * (1 - alpha) + layer * alpha, 0, 255).astype(np.uint8)
