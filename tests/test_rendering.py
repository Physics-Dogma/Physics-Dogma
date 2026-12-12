"""Milestone 5 tests: pinhole camera model, synthetic renderer, frame dataset."""

from __future__ import annotations

import numpy as np
import pytest

from src.geometry.finger import FingerGeometry, make_rectangular_finger_mesh
from src.rendering.synthetic_camera import RenderAppearance
from src.visualization.camera import ObservationCamera
from src.visualization.state import ObjectGeometry


@pytest.fixture(scope="module")
def geo_mesh():
    g = FingerGeometry(length=0.1, width=0.012, height=0.01)
    return g, make_rectangular_finger_mesh(g, nx=10, ny=3, nz=2)


@pytest.fixture(scope="module")
def cam(geo_mesh):
    g, _ = geo_mesh
    target = g.point_from_relative([0.55, 0.5, 0.5])
    return ObservationCamera(position=target + g.length * np.array([0.05, -1.1, 0.55]), target=target,
                             up=np.array([0.0, 0.0, 1.0]), fov_y_deg=40.0, image_width=320, image_height=240,
                             near=0.1 * g.length, far=1.5 * g.length)


# ------------------------------------------------------------------ pinhole model
def test_projection_center_and_axes(cam):
    uv, z = cam.project(cam.target[None, :])
    assert np.allclose(uv[0], [cam.image_width / 2, cam.image_height / 2])
    assert z[0] > 0
    R = cam.rotation_world_from_camera
    d = np.linalg.norm(cam.target - cam.position)
    right = cam.target + 0.01 * R[:, 0]
    down = cam.target + 0.01 * R[:, 1]
    uv_r, _ = cam.project(right[None, :])
    uv_d, _ = cam.project(down[None, :])
    assert uv_r[0, 0] > cam.image_width / 2 and abs(uv_r[0, 1] - cam.image_height / 2) < 1e-6
    assert uv_d[0, 1] > cam.image_height / 2 and abs(uv_d[0, 0] - cam.image_width / 2) < 1e-6
    # focal length from the vertical FOV
    K = cam.intrinsics()
    fy = 0.5 * cam.image_height / np.tan(np.deg2rad(cam.fov_y_deg) / 2)
    assert np.isclose(K[1, 1], fy) and np.isclose(uv_d[0, 1] - cam.image_height / 2, fy * 0.01 / d, rtol=1e-6)


def test_extrinsics_roundtrip(cam):
    T = cam.extrinsics()
    R_wc, t = T[:3, :3].T, T[:3, 3]
    assert np.allclose(-R_wc @ t, cam.position)
    assert np.allclose(R_wc.T @ R_wc, np.eye(3))
    assert np.allclose(R_wc[:, 2], cam.forward)


# ------------------------------------------------------------------ renderer (needs a GGUI-capable Taichi backend)
def _renderer_or_skip(w, h):
    try:
        from src.rendering.synthetic_camera import SyntheticCameraRenderer

        return SyntheticCameraRenderer(w, h)
    except Exception as e:  # pragma: no cover - machine dependent
        pytest.skip(f"GGUI renderer not available: {e}")


def test_renderer_matches_pinhole_projection(geo_mesh, cam):
    """Small boxes rendered on the bent finger must appear where ObservationCamera.project puts them."""
    from scipy import ndimage

    g, mesh = geo_mesh
    r = _renderer_or_skip(cam.image_width, cam.image_height)
    try:
        r.set_mesh(mesh.n_nodes, mesh.surface_faces)
        u = np.zeros((mesh.n_nodes, 3))
        u[:, 2] = -0.02 * (mesh.nodes[:, 0] / g.length) ** 2  # bend the finger down
        xs = np.linspace(0.2, 0.8, 4) * g.length
        centres = np.stack([xs, np.full_like(xs, 0.5 * g.width), g.height - 0.02 * (xs / g.length) ** 2 + 4e-4], axis=1)
        s = 0.12 * g.height
        boxes = [ObjectGeometry.box(c, np.array([s, s, 1e-4]), name=f"dot{i}", color=(1.0, 0.1, 0.05)) for i, c in enumerate(centres)]
        ap = RenderAppearance(finger_color=(0.7, 0.7, 0.7), background_color=(0.1, 0.1, 0.1))
        img = r.render(mesh.nodes + u, cam, ap, objects=boxes)
        assert img.shape == (cam.image_height, cam.image_width, 3) and 0.0 <= img.min() and img.max() <= 1.0
        mask = (img[..., 0] > 0.55) & (img[..., 1] < 0.45)
        lab, nb = ndimage.label(mask)
        assert nb == len(boxes)
        cm = np.array(ndimage.center_of_mass(mask, lab, range(1, nb + 1)))
        blobs = np.stack([cm[:, 1] + 0.5, cm[:, 0] + 0.5], axis=1)
        uv, _ = cam.project(centres)
        d = np.linalg.norm(uv[:, None] - blobs[None], axis=2).min(axis=1)
        assert d.max() < 1.0, f"renderer / pinhole mismatch: max {d.max():.2f} px"

        # appearance knobs: background colour is reproduced, noise & grayscale change the output shape/statistics
        corner = img[0, 0]
        assert np.allclose(corner, ap.background_color, atol=0.02)
        img_g = r.render(mesh.nodes + u, cam, RenderAppearance(grayscale=True), rng=np.random.default_rng(0))
        assert img_g.shape == (cam.image_height, cam.image_width, 1)
        img_n = r.render(mesh.nodes + u, cam, RenderAppearance(image_noise_std=0.05), rng=np.random.default_rng(0))
        img_c = r.render(mesh.nodes + u, cam, RenderAppearance(image_noise_std=0.0))
        assert 0.02 < np.std(img_n - img_c) < 0.08
        with pytest.raises(ValueError):
            r.render(mesh.nodes + u, ObservationCamera(image_width=64, image_height=48))
    finally:
        r.destroy()
