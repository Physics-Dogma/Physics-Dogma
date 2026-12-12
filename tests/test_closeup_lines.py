"""Close-up helpers (src/rendering/closeup.py): faces white at rest and red at the red end, mesh lines one dark colour, colour bar."""

import numpy as np

from src.rendering.closeup import (StrainLines, colorbar, draw_edge_lines, draw_strain_lines, face_colored_surface)
from src.rendering.deformation_lines import EDGE_COLOR, red_end
from src.rendering.scene_renderer import FreeCamera


def _tet():
    V = np.array([[0.0, 0, 0], [0.04, 0, 0], [0, 0.04, 0], [0, 0, 0.04]])
    F = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    return V, F


def test_face_colours_white_at_rest_red_at_red_end():
    V, F = _tet()
    sl = StrainLines(V, F)
    rest = sl.face_values(V)
    assert np.allclose(rest, 0.0)
    assert np.allclose(face_colored_surface(V, F, rest, 0.1).rgb, 1.0)              # all faces white at rest
    V2 = V.copy()
    V2[1, 0] *= 1.10                                                                # stretch edge 0-1 by 10 %
    vals = sl.face_values(V2)
    assert (vals > 0).sum() == 3 and vals[3] > 0                                    # faces touching node 1 change, face 0-2-3 does not
    assert np.isclose(vals[0], (0.10 + 0 + 0) / 3 + 0, atol=0.05)
    red = red_end([vals])                                                           # 99th percentile of the values
    assert np.isclose(red, np.percentile(vals, 99))
    col = face_colored_surface(V2, F, vals, red).rgb.reshape(-1, 3, 3)[:, 0]
    big = int(np.argmax(vals))
    assert np.allclose(col[big], [1, 0, 0], atol=0.02)                              # at and above the red end: #FF0000 (larger stays red)
    assert np.allclose(col[int(np.argmin(vals))], 1.0)                              # the unstrained face stays white


def test_quarter_faces_use_corner_nodes():
    # one quadratic face split by fem_object.surface_triangles: c0 c1 c2 m01 m12 m02
    X = np.array([[0.0, 0, 0], [2, 0, 0], [0, 2, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    t6 = np.array([[0, 1, 2, 3, 4, 5]])
    F = np.concatenate([t6[:, [0, 3, 5]], t6[:, [3, 1, 4]], t6[:, [5, 4, 2]], t6[:, [3, 4, 5]]])
    sl = StrainLines(X, F, quarter=True)
    X2 = X.copy()
    X2[[1, 3]] *= [1.1, 1, 1]                                                       # stretch the c0-c1 edge by 10 % (mid node follows)
    v = sl.face_values(X2)
    assert np.allclose(v, v[0]) and v[0] > 0                                        # one value for all four sub-triangles
    assert len(sl.edges) == 6                                                       # element edges only (c-m-c along each side), no mid-to-mid lines


def test_edge_lines_plain_dark_colour():
    V, F = _tet()
    sl = StrainLines(V, F)
    cam = FreeCamera(lookat=V.mean(axis=0), distance=0.15, azimuth=30.0, elevation=-20.0)
    bg = np.full((240, 320, 3), 200, np.uint8)
    img = draw_edge_lines(bg, cam, V, sl.edges, width=1.5, ss=2)
    drawn = np.abs(img.astype(int) - 200).sum(axis=2) > 0
    assert drawn.any() and img.min() >= int(255 * min(EDGE_COLOR)) - 2              # nothing darker than the line colour
    ch = img[drawn].astype(int)
    assert (ch.max(axis=1) - ch.min(axis=1)).max() < 4                              # grey: no colour, whatever the strain


def test_strain_lines_still_available_for_beer_pong():
    V, F = _tet()
    sl = StrainLines(V, F)
    cam = FreeCamera(lookat=V.mean(axis=0), distance=0.15, azimuth=30.0, elevation=-20.0)
    img = draw_strain_lines(np.full((120, 160, 3), 90, np.uint8), cam, V, sl.edges, sl.strain(V), 0.1, ss=2)
    assert img.max() >= 250


def test_colorbar_scale_and_ge_label():
    base = np.full((480, 640, 3), 128, np.uint8)
    img = colorbar(base, 0.2, label="x", ge=True)
    changed = np.nonzero((img != base).any(axis=2).any(axis=0))[0]
    col = img[:, changed.min():changed.max() + 1]
    reds = np.nonzero((col[..., 0] > 240) & (col[..., 1] < 30) & (col[..., 2] < 30))
    assert len(reds[0]) > 100                                                       # the red end of the bar exists
    top = reds[0].min()
    x = int(np.bincount(reds[1]).argmax()) + changed.min()
    assert img[top + 2, x][1] < 40 and img[int(0.80 * 480) - 3, x].min() > 240      # red at the top (red end), white at the bottom (0)


def test_pair_writer_clean_has_no_panel_and_detailed_has_it(tmp_path):
    import shutil
    import subprocess

    import pytest

    if shutil.which("ffmpeg") is None:
        pytest.skip("needs ffmpeg")
    from src.rendering.closeup import PairWriter

    w = PairWriter(tmp_path / "clip", fps=30.0)
    for k in range(4):
        w.write(np.full((64, 96, 3), 100, np.uint8), lambda im: np.where(np.arange(96)[None, :, None] < 30, 255, im).astype(np.uint8))
    w.close()
    for kind, left in (("clean", 100), ("detailed", 255)):
        raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(tmp_path / f"clip_{kind}.mp4"), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                             capture_output=True).stdout
        a = np.frombuffer(raw, np.uint8).reshape(4, 64, 96)
        assert abs(float(a[:, :, :20].mean()) - (0.299 * left + 0.587 * left + 0.114 * left)) < 12 and a[:, :, 60:].std() < 3   # the panel only in the detailed video

