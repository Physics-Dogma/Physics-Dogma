"""OpenGL backend of the scene renderer: backend selection and fallback, smoke render, labels,
anti-aliasing, pinhole projection, GPU frames. The parity with the Taichi backend on the full
grasp scene (labels, projection, window image) is in tests/test_panda.py, run for both backends."""

from __future__ import annotations

import numpy as np
import pytest

from src.robot.panda import PANDA_XML


def _gl_ok() -> bool:
    try:
        from src.rendering.gl_backend import gl_available
    except ImportError:
        return False
    return gl_available()


needs_gl = pytest.mark.skipif(not _gl_ok(), reason="no OpenGL 4.1 context")
needs_panda = pytest.mark.skipif(not PANDA_XML.exists(), reason="third_party Panda model missing")


# ------------------------------------------------------------------ backend selection
def test_backend_selection_and_env_override(monkeypatch):
    from src.rendering import scene_renderer as sr

    monkeypatch.delenv(sr.BACKEND_ENV, raising=False)
    assert sr.resolve_backend("taichi") == "taichi"
    assert sr.resolve_backend("gl") == "gl"
    assert sr.resolve_backend(None) == ("gl" if _gl_ok() else "taichi")
    monkeypatch.setenv(sr.BACKEND_ENV, "taichi")
    assert sr.resolve_backend(None) == "taichi"
    assert sr.resolve_backend("gl") == "gl"  # an explicit argument wins over the environment
    monkeypatch.setenv(sr.BACKEND_ENV, "vulkan")
    with pytest.raises(ValueError):
        sr.resolve_backend(None)


def test_auto_falls_back_to_taichi_without_a_context(monkeypatch):
    """No OpenGL context (here: moderngl made unimportable) → ``auto`` picks Taichi."""
    import sys

    from src.rendering import gl_backend as gb
    from src.rendering import scene_renderer as sr

    monkeypatch.delenv(sr.BACKEND_ENV, raising=False)
    monkeypatch.setattr(gb, "_HEADLESS", {"ctx": None, "error": None})
    monkeypatch.setitem(sys.modules, "moderngl", None)  # import moderngl → ImportError
    assert not gb.gl_available()
    assert "moderngl" in gb._HEADLESS["error"]
    assert sr.resolve_backend("auto") == "taichi"
    with pytest.raises(RuntimeError):
        gb.headless_context()


@needs_panda
def test_renderer_without_context_uses_taichi(monkeypatch):
    from src.rendering import gl_backend as gb
    from src.rendering import scene_renderer as sr

    monkeypatch.delenv(sr.BACKEND_ENV, raising=False)
    monkeypatch.setattr(gb, "_HEADLESS", {"ctx": None, "error": "no display (test)"})
    rend = sr.PandaSceneRenderer(np.array([[0, 1, 2]]), shadow_res=256)
    assert rend.backend == "taichi"


# ------------------------------------------------------------------ rendering
@pytest.fixture(scope="module")
def box_scene():
    """GL scene renderer with a box object on the table and a one-triangle "finger" pair."""
    from src.rendering.scene_renderer import PandaFrame, PandaSceneLayout, PandaSceneRenderer

    if not (_gl_ok() and PANDA_XML.exists()):
        pytest.skip("needs OpenGL and the Panda model")
    rend = PandaSceneRenderer(np.array([[0, 1, 2]]), PandaSceneLayout(pedestal_height=0.0), shadow_res=1024,
                              backend="gl")
    tri = np.array([[0.0, 0.3, 0.6], [0.01, 0.3, 0.6], [0.0, 0.31, 0.6]])
    fr = PandaFrame(q_arm=np.array([0.0, -0.6, 0.0, -2.4, 0.0, 1.9, 0.8]), nodes_left=tri, nodes_right=tri + 0.02,
                    umag_left=np.zeros(3), umag_right=np.zeros(3), object_center=np.array([0.45, 0.0, 0.03]),
                    object_R=np.eye(3), object_size=np.array([0.05, 0.04, 0.06]))
    rend.set_frame(fr)
    return rend, fr


def _camera(W=320, H=240):
    from src.visualization.camera import ObservationCamera

    return ObservationCamera(position=np.array([0.75, -0.25, 0.25]), target=np.array([0.45, 0.0, 0.03]),
                             up=np.array([0.0, 0.0, 1.0]), fov_y_deg=40.0, image_width=W, image_height=H)


def test_gl_smoke_render_and_noise(box_scene):
    from src.rendering.scene_renderer import LABEL_OBJECT, LABEL_ROBOT, LABEL_ROOM

    rend, _ = box_scene
    img, lab = rend.render(320, 240, _camera(), style="camera", labels=True)
    assert img.shape == (240, 320, 3) and img.dtype == np.uint8 and img.std() > 10
    assert lab.shape == (240, 320) and lab.dtype == np.int32
    assert {LABEL_ROOM, LABEL_OBJECT} <= set(np.unique(lab).tolist()) <= {LABEL_ROOM, LABEL_ROBOT, 2, LABEL_OBJECT}
    for ss in (1, 2, None):  # every MSAA level, with and without shadows: only scene labels
        _, lab_s = rend.render(200, 150, _camera(), labels=True, supersample=ss, shadows=ss is None)
        assert set(np.unique(lab_s).tolist()) <= {LABEL_ROOM, LABEL_ROBOT, 2, LABEL_OBJECT}
    assert rend.render(320, 240, _camera(), style="camera").shape == img.shape  # no labels asked for
    noisy = rend.render(320, 240, _camera(), style="camera", noise_std=0.02, rng=np.random.default_rng(0))
    assert 0 < np.abs(noisy.astype(int) - img).mean() < 10
    _, lab_c = rend.render(320, 240, _camera(), robot="collision", labels=True)
    _, lab_b = rend.render(320, 240, _camera(), robot="both", labels=True)
    assert (lab_c == LABEL_ROBOT).sum() > 0 and (lab_b == LABEL_ROBOT).sum() >= (lab_c == LABEL_ROBOT).sum() * 0.9


def test_gl_box_labels_match_pinhole_projection(box_scene):
    """The object label covers the convex hull of the box corners projected by the camera model."""
    from PIL import Image, ImageDraw
    from scipy import ndimage
    from scipy.spatial import ConvexHull

    from src.rendering.scene_renderer import LABEL_OBJECT

    rend, fr = box_scene
    cam = _camera(640, 480)
    _, lab = rend.render(640, 480, cam, style="camera", labels=True)
    h = 0.5 * fr.object_size
    corners = fr.object_center + np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h
    uv, _ = cam.project(corners)
    hull = uv[ConvexHull(uv).vertices]
    sil = Image.new("L", (640, 480), 0)
    ImageDraw.Draw(sil).polygon([tuple(p) for p in hull], fill=1)
    sil = np.asarray(sil, bool)
    mask = lab == LABEL_OBJECT
    assert sil.sum() > 2000
    assert (mask & ~ndimage.binary_dilation(sil)).sum() == 0          # nothing outside (± 1 px)
    assert (sil & ~ndimage.binary_dilation(mask)).sum() < 0.01 * sil.sum()  # and it is filled


def test_gl_msaa_smooths_edges_and_frames_stay_on_the_gpu(box_scene):
    from src.rendering.gl_backend import GLFrame

    rend, _ = box_scene
    assert rend.r.samples_for(None) == min(8, rend.r.max_samples)
    assert rend.r.samples_for(1) == 1 and rend.r.samples_for(2) == 4 and rend.r.samples_for(3) == 8
    hard = rend.render(320, 240, _camera(), style="camera", supersample=1)
    soft = rend.render(320, 240, _camera(), style="camera")
    gy = lambda a: np.abs(np.diff(a.astype(int).sum(axis=2), axis=1))  # noqa: E731
    assert gy(soft).max() <= gy(hard).max() and (gy(soft) > 300).sum() < (gy(hard) > 300).sum()
    frame = rend.render(320, 240, _camera(), style="camera", to_numpy=False)
    assert isinstance(frame, GLFrame) and frame.shape == (240, 320, 3)
    assert np.array_equal(frame.to_numpy(), soft)


@needs_gl
def test_gl_checker_filter_matches_parity_rule():
    """The box-filtered checker of the floor shader picks the colour of floor(x) + floor(y) parity
    (0 even, 1 odd) at a negligible filter width, and averages to 1/2 over a wide footprint."""

    def odd(p, w):  # the shader's formula (numpy port)
        i = 2.0 * (np.abs(np.mod((p - 0.5 * w) * 0.5, 1.0) - 0.5) - np.abs(np.mod((p + 0.5 * w) * 0.5, 1.0) - 0.5)) / w
        return 0.5 - 0.5 * i[..., 0] * i[..., 1]

    rng = np.random.default_rng(0)
    p = rng.uniform(-5, 5, (1000, 2))
    p = p[np.all(np.abs(p - np.round(p)) > 0.01, axis=1)]
    ref = (np.floor(p[:, 0]) + np.floor(p[:, 1])) % 2
    assert np.allclose(odd(p, np.full_like(p, 1e-4)), ref, atol=1e-2)
    assert np.allclose(odd(p, np.full_like(p, 2.0)), 0.5, atol=1e-6)
