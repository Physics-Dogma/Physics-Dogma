"""Tests for the Fin Ray finger mesh and the exterior (Guyan) condensation."""

import copy

import numpy as np
import pytest

from src.fem.condensation import ExteriorCondensation
from src.fem.finger_model import FingerFEMModel
from src.geometry.finray import FinRayGeometry, exterior_nodes, make_finray_mesh
from src.utils.config import load_config

GEOM = FinRayGeometry()


@pytest.fixture(scope="module")
def model():
    cfg = copy.deepcopy(load_config("configs/fem_finray.yaml"))
    cfg["mesh"].update(element_size=0.003, nz=2, n_cavity=3)
    m = FingerFEMModel.from_config(cfg)
    m.restrict_contact_surface("side_pos_y")
    return m


def test_mesh_volume_matches_profile():
    mesh = make_finray_mesh(GEOM, element_size=0.003, n_cavity=3, nz=2)
    assert mesh.n_tets == 0 and mesh.n_ties == 0
    assert mesh.volumes().min() > 0.0
    L, W = GEOM.length, GEOM.width
    outer = W * L - (W - GEOM.tip_width) * L / 2
    h = lambda x: W - GEOM.front_wall - GEOM.back_wall - GEOM.back_outer_y(x)  # noqa: E731
    gap = sum(0.5 * (h(a) + h(b)) * (b - a) for a, b, s in GEOM.solid_segments() if not s)
    assert mesh.total_volume() == pytest.approx((outer - gap) * GEOM.height, rel=1e-12)


def test_tilted_ribs_keep_faces_planar():
    g = FinRayGeometry(rib_angle_deg=20.0)
    mesh = make_finray_mesh(g, element_size=0.003, n_cavity=3, nz=2)
    assert mesh.volumes().min() > 0.0
    p = mesh.nodes
    assert p[:, 0].min() == pytest.approx(0.0, abs=1e-12) and p[:, 0].max() == pytest.approx(g.length)
    assert p[:, 1].max() == pytest.approx(g.width)


def test_exterior_nodes_exclude_ribs(model):
    g, p = model.geometry, model.mesh.nodes
    kept = exterior_nodes(model.mesh, g)
    gap_mid = (p[:, 1] > g.back_outer_y(p[:, 0]) + g.back_wall + 1e-6) & (p[:, 1] < g.width - g.front_wall - 1e-6)
    tip_face = np.isclose(p[:, 0], g.length)
    assert not np.any((gap_mid & ~tip_face)[kept])  # no rib / base-plate node survives (tip face does)
    assert np.any(np.isclose(p[kept, 1], g.width))  # the front (grasp) face does


def test_condensation_is_exact(model):
    g = model.geometry
    cond = ExteriorCondensation.build(model.fem, exterior_nodes(model.mesh, g))
    cond.dense()
    for xr in (0.3, 0.7):
        f, _ = model.contact.normal_load_vector(np.array([xr * g.length, g.width, 0.5 * g.height]), 1.0)
        u = model.fem.solve(f).u
        np.testing.assert_allclose(cond.solve(f), u, atol=1e-9 * np.abs(u).max())
    fg = model.fem.body_force_vector(np.array([0.0, 0.0, -9.81]))
    ug = model.fem.solve(fg).u
    np.testing.assert_allclose(cond.solve(fg), ug, atol=1e-9 * np.abs(ug).max())
