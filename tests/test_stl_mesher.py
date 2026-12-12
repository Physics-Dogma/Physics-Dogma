"""STL object meshes (src/nonlinear/stl_mesher.py) and the mixed H20 + T10 solid with ties (src/nonlinear/mixed_solid.py)."""

import numpy as np
import pytest
import scipy.sparse.linalg as spla

pytest.importorskip("tetgen")
trimesh = pytest.importorskip("trimesh")

from src.fem.material import LinearElasticMaterial  # noqa: E402
from src.nonlinear.hyperelastic import RUBBER, SILICONE  # noqa: E402
from src.nonlinear.mesher import make_object_mesh  # noqa: E402
from src.nonlinear.mixed_solid import TiedSolid, linear_solid_for_mesh, solid_for_mesh  # noqa: E402
from src.nonlinear.scenarios import SqueezeCase, plate_pair  # noqa: E402
from src.nonlinear.stl_mesher import (SmoothSurface, coarsen_surface, load_surface, primitive_surface,  # noqa: E402
                                      stl_hex_dominant_mesh, stl_tet_mesh, winding_number)

R = 0.012


@pytest.fixture(scope="module")
def sphere_stl(tmp_path_factory):
    p = tmp_path_factory.mktemp("stl") / "sphere.stl"
    primitive_surface("sphere", 0.003, radius=R).export(p)
    return p


@pytest.fixture(scope="module")
def cylinder_stl_mm(tmp_path_factory):
    p = tmp_path_factory.mktemp("stl") / "cyl_mm.stl"
    m = primitive_surface("cylinder", 0.003, radius=R, length=0.03)
    m.vertices *= 1e3
    m.export(p)
    return p


def _affine(X, rng):
    A = 1e-3 * rng.standard_normal((3, 3))
    b = 1e-4 * rng.standard_normal(3)
    return X @ A.T + b


# ------------------------------------------------------------------ surface input
def test_load_units_repair_and_reject(tmp_path, cylinder_stl_mm):
    surf, rep = load_surface(cylinder_stl_mm, units="mm")
    assert rep["watertight"] and rep["is_volume"] and rep["bodies"] == 1
    assert abs(surf.volume / (np.pi * R**2 * 0.03) - 1) < 0.02  # 25 sections: chord deficit 1 %
    assert np.allclose(surf.center_mass, 0.0, atol=1e-12)
    # an open surface with one triangle removed is repaired (hole filled)
    m = trimesh.creation.icosphere(2, radius=R)
    m.update_faces(np.arange(1, len(m.faces)))
    s2, rep2 = load_surface(m)
    assert rep2["hole_faces_added"] >= 1 and rep2["watertight"]
    # two bodies are rejected
    two = trimesh.util.concatenate([trimesh.creation.box((0.01,) * 3), trimesh.creation.box((0.01,) * 3).apply_translation([0.03, 0, 0])])
    with pytest.raises(ValueError):
        load_surface(two)


def test_winding_number_inside_outside():
    m = trimesh.creation.icosphere(2, radius=1.0)
    P = np.array([[0, 0, 0], [0.5, 0.2, -0.1], [1.5, 0, 0], [0, 0, -3.0]])
    w = winding_number(P, np.asarray(m.vertices), np.asarray(m.faces))
    assert np.allclose(w, [1, 1, 0, 0], atol=1e-9)


# ------------------------------------------------------------------ T10 meshes
def test_stl_t10_mesh(sphere_stl):
    om = make_object_mesh("stl", path=sphere_stl, h=0.003)
    assert om.shape == "stl" and om.symmetry_axes == () and om.outer_tris.all()
    assert om.mesh.n_hexes == 0 and om.meta["min_detJ_ratio"] > 0.5
    assert abs(om.meta["volume_error_vs_stl"]) < 1e-12  # the boundary is the STL
    assert om.meta["surface_closure_error"] < 1e-12  # closed, outward tri6 boundary
    assert om.meta["tet_quality"]["min_dihedral_deg"] > 3.0
    # contact faces on the surface: all corner nodes on the STL facets (radius at most R)
    r = np.linalg.norm(om.nodes[np.unique(om.contact_tris)], axis=1)
    assert r.max() <= R * (1 + 1e-6) and r.min() > 0.95 * R  # STL coordinates are float32


def test_curved_boundary_recovers_sphere(sphere_stl):
    flat = stl_tet_mesh(sphere_stl, 0.003)
    cur = stl_tet_mesh(sphere_stl, 0.003, curved=True)
    e_flat = np.abs(np.linalg.norm(flat.nodes[np.unique(flat.contact_tris)], axis=1) - R).max()
    e_cur = np.abs(np.linalg.norm(cur.nodes[np.unique(cur.contact_tris)], axis=1) - R).max()
    assert e_cur < 0.1 * e_flat
    assert abs(cur.meta["volume"] / (4 / 3 * np.pi * R**3) - 1) < 2e-3
    assert cur.meta["min_detJ_ratio"] > 0.3


def test_crease_curve_keeps_cylinder_caps_flat(cylinder_stl_mm):
    om = stl_tet_mesh(cylinder_stl_mm, 0.003, units="mm", curved=True)
    x = om.nodes[np.unique(om.contact_tris)]
    side = np.abs(np.abs(x[:, 2]) - 0.015) > 1e-9
    assert np.abs(np.linalg.norm(x[side, :2], axis=1) - R).max() < 5e-6
    assert np.linalg.norm(x[~side, :2], axis=1).max() <= R + 5e-6  # caps flat, rim on the circle


def test_coarsening_bounds_chord_error():
    m = trimesh.creation.icosphere(4, radius=R)  # edges about 0.8 mm
    v, f, info = coarsen_surface(m.vertices, m.faces, 0.003, max_dev=0.12e-3)
    c = trimesh.Trimesh(v, f, process=False)
    assert c.is_watertight and c.is_volume and info["vertices_after"] < 0.5 * len(m.vertices)
    from src.nonlinear.stl_mesher import _point_triangle_distance

    assert _point_triangle_distance(np.asarray(m.vertices), np.asarray(c.triangles)).min(axis=1).max() <= 0.12e-3 * (1 + 1e-9)


def test_smooth_surface_reproduces_flat_faces():
    m = trimesh.creation.box((0.02, 0.01, 0.01))
    ss = SmoothSurface(m)
    rng = np.random.default_rng(0)
    l = rng.dirichlet([1, 1, 1], 50)
    f = rng.integers(0, len(m.faces), 50)
    P = np.einsum("nj,njk->nk", l, np.asarray(m.vertices)[m.faces[f]])
    Q, _ = ss.project(P)
    assert np.abs(Q - P).max() < 1e-15


# ------------------------------------------------------------------ hex-dominant meshes and ties
@pytest.fixture(scope="module")
def hexdom(sphere_stl):
    return stl_hex_dominant_mesh(sphere_stl, 0.0025, h_hex=0.0025, curved=True)


def test_hex_dominant_mesh_structure(hexdom):
    fe = hexdom.mesh
    assert fe.n_hexes > 0 and fe.n_tets > 0 and fe.n_ties == hexdom.meta["interface_quads"]
    assert len(fe.surface_quads) == 0  # contact surface is tri6 only
    assert not np.isin(fe.tie_slaves, fe.surface_tris).any()
    # slaves sit at the quad8 centre of their masters
    c = np.einsum("sk,skj->sj", fe.tie_weights, fe.nodes[fe.tie_masters])
    assert np.allclose(c, fe.nodes[fe.tie_slaves], atol=1e-15)
    assert hexdom.meta["hex_quality"]["min_scaled_jacobian"] > 1 - 1e-12  # the core stays axis-aligned
    assert hexdom.meta["surface_closure_error"] < 1e-3 and hexdom.meta["min_detJ_ratio"] > 0.2
    assert abs(hexdom.meta["volume"] / (4 / 3 * np.pi * R**3) - 1) < 3e-3


@pytest.fixture(scope="module")
def hexdom_straight(sphere_stl):
    return stl_hex_dominant_mesh(sphere_stl, 0.0025, h_hex=0.0025, curved=False)


@pytest.mark.parametrize("curved", [False, True])
def test_linear_patch_test_across_tie_interface(hexdom, hexdom_straight, curved):
    """Affine displacement on the boundary: interior (hex, tet and tied hanging nodes) reproduce it, to round-off
    on the straight-sided mesh; on the curved mesh to the quadrature error of the curved T10 (the 4-point rule
    does not integrate ``det J ∇N`` of a curved element exactly), about 1e-6."""
    om = hexdom if curved else hexdom_straight
    tol = 1e-5 if curved else 1e-10
    rng = np.random.default_rng(1)
    s = linear_solid_for_mesh(om, LinearElasticMaterial(1e6, 0.3))
    assert isinstance(s, TiedSolid)
    hexdom = om
    X = hexdom.nodes
    u_ex = _affine(X, rng) - 0.0
    K = s.K.tocsr()
    bn = np.unique(hexdom.mesh.surface_tris)
    pres = np.zeros(s.n_dof, bool)
    pres[(3 * bn[:, None] + np.arange(3)).reshape(-1)] = True
    pres[s.slave_dofs] = True
    val = np.zeros(s.n_dof)
    val[pres] = u_ex.reshape(-1)[pres]
    val[s.slave_dofs] = 0.0
    fr = np.flatnonzero(~pres)
    x = val.copy()
    x[fr] = spla.spsolve(K[fr][:, fr].tocsc(), -(K[fr][:, pres] @ val[pres]))
    u = s.expand(x).reshape(-1, 3)
    assert np.abs(u - u_ex).max() <= tol * np.abs(u_ex).max()
    # constant strain: element mean strains of both blocks equal the imposed one
    from src.fem.assembly import assemble_global_stiffness

    from src.fem.elements import element_dof_indices

    _, data = assemble_global_stiffness(X, om.mesh.element_blocks, LinearElasticMaterial(1e6, 0.3), return_element_data=True)
    A = np.linalg.lstsq(np.c_[X, np.ones(len(X))], u_ex, rcond=None)[0][:3].T  # the imposed gradient
    eps = np.array([A[0, 0], A[1, 1], A[2, 2], A[0, 1] + A[1, 0], A[1, 2] + A[2, 1], A[0, 2] + A[2, 0]])
    for conn, Bb in zip(om.mesh.element_blocks, data.B):
        e = np.einsum("mij,mj->mi", Bb, u.reshape(-1)[element_dof_indices(conn)])
        assert np.abs(e - eps).max() <= 1e3 * tol * np.abs(eps).max()


@pytest.mark.parametrize("form", ["displacement", "mean_dilatation"])
def test_nonlinear_homogeneous_state_is_equilibrium(hexdom_straight, form):
    """A finite homogeneous deformation is an equilibrium: zero internal force on every free DOF (straight-sided
    mesh, where the quadrature is exact for it)."""
    hexdom = hexdom_straight
    s = solid_for_mesh(hexdom, SILICONE, form)
    X = hexdom.nodes
    Fm = np.array([[1.05, 0.02, 0.0], [0.0, 0.97, 0.03], [0.01, 0.0, 1.02]])
    u = (X @ Fm.T - X).reshape(-1)
    ut = u.copy()
    ut[s.slave_dofs] = 0.0  # reduced coordinates: dummy slaves
    assert np.abs(s.expand(ut) - u).max() < 1e-15
    _, f, K = s.assemble(ut)
    bn = np.unique(hexdom.mesh.surface_tris)
    free = np.ones(s.n_dof, bool)
    free[(3 * bn[:, None] + np.arange(3)).reshape(-1)] = False
    free[s.slave_dofs] = False
    fb = np.abs(f[~free]).max()
    assert np.abs(f[free]).max() <= 1e-9 * fb
    # tangent consistency of the tied mixed solid (central differences)
    rng = np.random.default_rng(2)
    dv = rng.standard_normal(s.n_dof)
    dv[s.slave_dofs] = 0.0
    e = 1e-7
    fd = (s.internal_force(ut + e * dv) - s.internal_force(ut - e * dv)) / (2 * e)
    assert np.linalg.norm(K @ dv - fd) <= 1e-5 * np.linalg.norm(fd)


def test_rigid_constraints_and_volumes_of_tied_solid(hexdom):
    s = solid_for_mesh(hexdom, RUBBER, "mean_dilatation")
    assert abs(s.nodal_volumes().sum() - hexdom.meta["volume"]) < 1e-12 * hexdom.meta["volume"] * 1e3
    Rm = s.rigid_body_modes()
    C = s.rigid_body_constraints()
    assert np.linalg.matrix_rank(C @ Rm) == 6
    _, f, _ = s.assemble(Rm[:, 0] * 1e-3, tangent=False)  # rigid translation: no force
    assert np.abs(f).max() < 1e-9


def test_squeeze_runs_on_both_meshes(sphere_stl, hexdom):
    """Short plate squeeze (2 % of the diameter) on the T10 and the hex-dominant STL sphere: both converge and
    give forces within 15 % of each other."""
    forces = []
    for om in (stl_tet_mesh(sphere_stl, 0.0025, curved=True), hexdom):
        solid = solid_for_mesh(om, SILICONE, "mean_dilatation")
        d = 0.02 * 2 * R
        case = SqueezeCase(om, SILICONE, plate_pair(om, [0, 0, 1], d), d, "mean_dilatation", penalty_alpha=1000.0, solid=solid)
        res = case.run(2)
        assert res["ok"]
        forces.append(res["steps"][-1]["force"])
    assert abs(forces[1] / forces[0] - 1) < 0.15
