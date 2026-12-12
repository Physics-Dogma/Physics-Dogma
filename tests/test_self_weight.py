"""Finger self-weight (ρ g body force) and its compensation in the inverse force feedback."""

from __future__ import annotations

import numpy as np
import pytest

from src.fem.finger_model import FingerFEMModel
from src.grasp.feedback import InverseFeedback
from src.grasp.mechanics import GraspMechanics

G = 9.80665
L, W, H = 0.1, 0.02, 0.01
RHO = 1200.0


def _model(gravity: bool, nx: int = 16, ny: int = 4, nz: int = 4) -> FingerFEMModel:
    return FingerFEMModel.from_config({
        "geometry": {"length": L, "width": W, "height": H},
        "mesh": {"nx": nx, "ny": ny, "nz": nz},
        "material": {"youngs_modulus": 5.0e7, "poisson_ratio": 0.4, "density": RHO},
        "boundary_conditions": {"fixed_surface": "root"},
        "gravity": {"enabled": gravity, "vector": [0.0, 0.0, -G]},
    })


def test_body_force_vector_sums_to_weight():
    m = _model(True)
    f = m.fem.body_force_vector([0.0, 0.0, -G]).reshape(-1, 3)
    weight = RHO * L * W * H * G
    assert f.sum(axis=0) == pytest.approx([0.0, 0.0, -weight], abs=1e-9 * weight)
    # zero density → no load
    m0 = FingerFEMModel.from_config({
        "geometry": {"length": L, "width": W, "height": H}, "mesh": {"nx": 8, "ny": 2, "nz": 2},
        "material": {"youngs_modulus": 5.0e7, "poisson_ratio": 0.4},
        "boundary_conditions": {"fixed_surface": "root"},
    })
    assert not m0.has_gravity
    assert not np.any(m0.fem.body_force_vector([0.0, 0.0, -G]))


def test_self_weight_sag_matches_beam_theory():
    """Uniformly loaded cantilever: δ_tip = w L⁴ / (8 E I).

    Euler–Bernoulli neglects shear (~1 % here) and the 3D root constraint, so compare
    the FEM/theory ratio of the self-weight sag with that of a 1 N tip load on the same
    mesh; with quadratic elements both are within a few % of theory and agree with each other.
    """
    m = _model(True, nx=24, ny=4, nz=4)
    tipnodes = m.mesh.nodes_on_plane(0, L)
    I = W * H**3 / 12.0
    w = RHO * G * W * H
    delta_g = w * L**4 / (8.0 * m.material.E * I)
    tip_g = -m.gravity_displacement()[tipnodes, 2].mean()
    res_p, _ = m.solve_point_force(m.geometry.point_from_relative([1.0, 0.5, 1.0]), np.array([0.0, 0.0, -1.0]))
    tip_p = -res_p.u[tipnodes, 2].mean()
    delta_p = L**3 / (3.0 * m.material.E * I)
    assert tip_g > 0.0
    assert 0.9 < tip_g / delta_g < 1.0
    assert abs(tip_g / delta_g - tip_p / delta_p) < 0.02
    # reactions balance the weight
    res = m.solve_gravity()
    assert res.equilibrium_residual() < 1e-6
    assert res.reaction_resultant()[2] == pytest.approx(RHO * L * W * H * G, rel=1e-6)


def test_gravity_rotates_with_finger_frame_and_is_cached():
    m = _model(True)
    R = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])  # local x → world −z (hanging down)
    g_loc = m.gravity_local(R)
    assert g_loc == pytest.approx([G, 0.0, 0.0])  # gravity along local +x: pure tension, ~no bending
    u_up = m.gravity_displacement(R)
    u_flat = m.gravity_displacement()
    assert np.linalg.norm(u_up, axis=1).max() < 0.05 * np.linalg.norm(u_flat, axis=1).max()
    # superposed from three unit-acceleration fields: no new solve per orientation, nothing stored per R
    assert np.array_equal(m.gravity_displacement(R), u_up)
    assert m.gravity_displacement(R) is m.gravity_displacement(R)  # the last field is kept


def test_mechanics_superposes_gravity_and_compensates_force():
    m = _model(True)
    mech = GraspMechanics.build(m, [0.85, 1.0, 0.5], [0.028, 0.024, 0.01], mass=0.12, mu=0.45)
    assert mech.has_gravity
    u_g = mech.gravity_displacement()
    assert np.linalg.norm(u_g, axis=1).max() > 1e-5  # 0.1 mm-scale sag
    u2 = mech.displacement(2.0)
    u0 = mech.displacement(0.0)
    assert np.allclose(u0, u_g)
    res, _ = m.solve_normal_contact(mech.contact_local, 2.0)
    assert np.allclose(u2 - u_g, res.u)
    # opening ↔ force stay inverse of each other with the gravity indentation term
    g = mech.opening_from_force(1.3)
    assert mech.force_from_opening(g) == pytest.approx(1.3, rel=1e-9)

    # inverse estimator: compensation removes the sag exactly; without it the force is biased
    est = InverseFeedback(mech)
    err_c = abs(est.measure(u2, 2.0) - 2.0)
    assert err_c < 1e-9
    est.gravity_compensation = False
    err_nc = abs(est.measure(u2, 2.0) - 2.0)
    # The full-field LS projects the −z sag onto the −y contact response; on the hex-dominant
    # mesh the two are almost orthogonal (no Kuhn y–z coupling), so the bias is small but nonzero.
    assert err_nc > 1e-7 and err_nc > 100 * err_c


# ------------------------------------------------------------ exact caches (superposition, scaled contact response)
def _random_rotations(n: int, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        Q, R = np.linalg.qr(rng.normal(size=(3, 3)))
        Q = Q * np.sign(np.diag(R))
        out.append(Q if np.linalg.det(Q) > 0 else -Q)
    return out


def _finray_model() -> FingerFEMModel:
    import copy

    from src.utils.config import load_config

    cfg = copy.deepcopy(load_config("configs/fem_finray.yaml"))
    cfg["mesh"].update(element_size=0.003, nz=2, n_cavity=3)
    cfg["gravity"] = {"enabled": True, "vector": [0.0, 0.0, -G]}
    cfg.setdefault("material", {})["density"] = RHO
    return FingerFEMModel.from_config(cfg)


@pytest.mark.parametrize("make", [lambda: _model(True), _finray_model], ids=["bar", "finray"])
def test_superposed_self_weight_equals_direct_solve(make):
    m = make()
    for R in [None, *_random_rotations(6)]:
        g = m.gravity_local(R)
        direct = m.fem.solve(m.fem.body_force_vector(g)).u
        u = m.gravity_displacement(R)
        assert np.abs(u - direct).max() <= 1e-12 * np.abs(direct).max()
        assert not u.flags.writeable
    # nothing is stored per orientation: one basis (3 fields) and the last result
    assert m.gravity_basis().shape == (3, m.mesh.n_nodes, 3)
    assert not hasattr(m, "_gravity_cache")


@pytest.mark.parametrize("make", [lambda: _model(True), _finray_model], ids=["bar", "finray"])
def test_mechanics_with_cached_contact_response_equals_fresh_solves(make):
    m = make()
    mech = GraspMechanics.build(m, [0.85, 1.0, 0.5], [0.028, 0.024, 0.01], mass=0.12, mu=0.45)
    for lam, R in zip([0.0, 0.7, 2.2, 3.9], [None, *_random_rotations(3, seed=1)]):
        res, c = m.solve_normal_contact(mech.contact_local, lam)
        direct_g = m.fem.solve(m.fem.body_force_vector(m.gravity_local(R))).u
        ref = res.u + direct_g
        u = mech.displacement(lam, R)
        assert np.abs(u - ref).max() <= 1e-12 * np.abs(ref).max()
        # gravity indentation (opening <-> force map) from the same superposed field
        ref_indent = float(-mech.contact.normal @ (mech.contact.barycentric @ direct_g[mech.contact.node_indices]))
        assert mech.gravity_indent(R) == pytest.approx(ref_indent, rel=1e-12, abs=1e-18)
    u1, c1 = m.normal_contact_response(mech.contact_local)
    res, c = m.solve_normal_contact(mech.contact_local, 1.0)
    assert c1.face_index == c.face_index and np.array_equal(c1.barycentric, c.barycentric)
    assert np.array_equal(u1, res.u)  # a 1 N solve is the cached field itself


def test_contact_response_cache_is_bounded_and_follows_the_surface():
    m = _model(True, nx=8, ny=2, nz=2)
    g = m.geometry
    n = m.CONTACT_CACHE_SIZE
    pts = [g.point_from_relative([0.3 + 0.6 * i / (2 * n), 0.5, 1.0]) for i in range(2 * n)]
    for p in pts:
        u1, _ = m.normal_contact_response(p)
        assert len(m._contact_cache[1]) <= n
    assert len(m._contact_cache[1]) == n
    assert m.normal_contact_response(pts[-1])[0] is u1  # hit: no new solve
    m.restrict_contact_surface("side_pos_y")  # new contact candidates: the cache starts over
    m.normal_contact_response(g.point_from_relative([0.8, 1.0, 0.5]))
    assert len(m._contact_cache[1]) == 1
