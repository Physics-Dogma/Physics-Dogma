"""Mesh lines coloured by edge strain for the can close-up (examples/d_can_crush/closeup.py)."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples" / "d_can_crush"))

import closeup as cu  # noqa: E402
from src.rendering.scene_renderer import FreeCamera  # noqa: E402


def _grid(n=4):
    x, y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    X = np.stack([x.ravel(), y.ravel(), np.zeros(n * n)], 1) * 0.01
    q = np.array([[i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1] for i in range(n - 1) for j in range(n - 1)])
    return X, q


def test_faces_white_at_rest_red_at_99th_percentile_and_lines_one_colour():
    X, q = _grid()
    E = cu.edges_of(q)
    assert np.allclose(cu.face_strain(X, X, q), 0.0)
    pos = X.copy()
    pos[5, 0] += 0.003                                  # stretch the edges at node 5
    fs = cu.face_strain(X, pos, q)
    assert fs.max() > 0.05 and (fs == 0).sum() > 0
    vals = np.concatenate([np.zeros(500), np.linspace(0, 1, 500)])
    red = cu.red_end([vals])
    assert abs(red - np.percentile(vals, 99)) < 1e-12
    col = cu.quad_colors(np.array([0.0, red, 2 * red, 0.5 * red]), red)   # two triangles per quad
    c4 = col[:4]
    assert np.allclose(c4[0], 1.0) and np.allclose(c4[1], [1, 0, 0]) and np.allclose(c4[2], [1, 0, 0])   # larger values stay red
    assert np.allclose(c4[3], [1, 0.5, 0.5])
    V, F, C = cu.face_mesh(X, q[:, [0, 1, 2]], np.tile([0.2, 0.3, 0.4], (len(q), 1)))
    assert V.shape == (3 * len(q), 3) and F.max() == len(V) - 1 and np.allclose(C, [0.2, 0.3, 0.4])
    cam = FreeCamera(lookat=X.mean(axis=0), distance=0.1, azimuth=0.0, elevation=-90.0, fovy=40.0)
    n = np.tile([0.0, 0.0, 1.0], (len(pos), 1))
    img = np.full((240, 320, 3), 255, np.uint8)
    out = cu.draw_lines(img, cam, pos, E, n)
    dark = np.round(np.array(cu.EDGE_COLOR) * 255)
    drawn = (out != 255).any(axis=2)
    assert drawn.sum() > 50
    solid = (np.abs(out.astype(int) - dark).max(axis=2) < 3)
    assert solid.sum() > 20 and not ((out[:, :, 0] > out[:, :, 1] + 10) & drawn).any()   # one plain dark colour, nothing reddish
    back = cu.draw_lines(img, cam, pos, E, -n)          # all normals away from the camera: nothing drawn
    assert (back == img).all()
    keep = cu.grid_keep(E, 4, 2, 2)                     # structured thinning keeps a subset
    assert 0 < keep.sum() < len(E)
