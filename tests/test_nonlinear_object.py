"""Nonlinear object model: meshes, neo-Hookean T10 kernel, Newton solver, plate contact, friction, ROM."""

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.spatial.transform import Rotation

from src.nonlinear import analytic
from src.nonlinear.contact import PenaltyContact, RigidPlane
from src.nonlinear.hyperelastic import FOAM, RUBBER, SILICONE
from src.nonlinear.mesher import box_mesh, cylinder_mesh, sphere_mesh
from src.nonlinear.scenarios import SqueezeCase, plate_pair, symmetric_squeeze_case
from src.nonlinear.solid import HyperelasticSolid
from src.nonlinear.static import StaticProblem, solve_bordered

RNG = np.random.default_rng(3)
CUBE = box_mesh(size=(0.01, 0.01, 0.01), n=(2, 2, 2))


# ------------------------------------------------------------------ meshes
def test_mesh_volumes_and_orientation():
    b = box_mesh((0.03, 0.024, 0.02), n=(3, 2, 2))
    assert abs(b.meta["volume"] - 0.03 * 0.024 * 0.02) < 1e-15
    s = sphere_mesh(0.012, n_diam=6)
    assert abs(s.meta["volume"] / (4 / 3 * np.pi * 0.012**3) - 1) < 2e-3
    c = cylinder_mesh(0.012, 0.03, n_diam=6, n_len=4)
    assert abs(c.meta["volume"] / (np.pi * 0.012**2 * 0.03) - 1) < 2e-3
    for om in (b, s, c):
        assert om.meta["min_detJ_ratio"] > 0.3
    # curved boundary nodes (mid-edge included) lie on the sphere
    sn = np.unique(s.contact_tris)
    assert np.allclose(np.linalg.norm(s.nodes[sn], axis=1), 0.012)


def test_symmetric_part_is_a_piece_of_the_full_mesh():
    full = sphere_mesh(0.012, n_diam=6)
    octant = sphere_mesh(0.012, n_diam=6, symmetry_axes=(0, 1, 2))
    assert octant.n_elements * 8 == full.n_elements
    assert abs(octant.meta["volume"] * 8 - full.meta["volume"]) < 1e-12
    # no outer face on the symmetry planes
    assert not np.any(np.all(np.abs(octant.nodes[octant.contact_tris]) < 1e-12, axis=1).any(axis=1))


# ------------------------------------------------------------------ kernel consistency
@pytest.mark.parametrize("mat", [SILICONE, FOAM, SILICONE.with_form("decoupled")], ids=["silicone", "foam", "decoupled"])
@pytest.mark.parametrize("form", ["displacement", "mean_dilatation"])
def test_tangent_matches_finite_difference(mat, form):
    s = HyperelasticSolid(CUBE.nodes, CUBE.tets, mat, form)
    u = 3e-4 * RNG.standard_normal(s.n_dof)
    E, f, K = s.assemble(u)
    v = RNG.standard_normal(s.n_dof)
    h = 1e-7
    fd = (s.internal_force(u + h * v) - s.internal_force(u - h * v)) / (2 * h)
    assert np.linalg.norm(K @ v - fd) / np.linalg.norm(fd) < 1e-5
    Ed = (s.energy(u + h * v) - s.energy(u - h * v)) / (2 * h)
    assert abs(Ed - f @ v) / abs(f @ v) < 1e-5
    assert abs(K - K.T).max() <= 1e-12 * abs(K).max()


@pytest.mark.parametrize("form", ["displacement", "mean_dilatation"])
def test_rest_state_and_rigid_rotation_are_stress_free(form):
    s = HyperelasticSolid(CUBE.nodes, CUBE.tets, RUBBER, form)
    assert np.abs(s.internal_force(np.zeros(s.n_dof))).max() == 0.0
    R = Rotation.from_rotvec([0.4, -0.7, 1.3]).as_matrix()
    X = s.nodes
    f = s.internal_force(((X @ R.T) - X).reshape(-1))
    u = 3e-4 * RNG.standard_normal(s.n_dof)
    E1, f1, _ = s.assemble(u, tangent=False)
    E2, f2, _ = s.assemble(((X + u.reshape(-1, 3)) @ R.T - X).reshape(-1), tangent=False)
    assert np.abs(f).max() < 1e-12 * np.abs(f1).max()
    assert abs(E2 - E1) < 1e-12 * abs(E1)
    assert np.allclose(f2.reshape(-1, 3) @ R, f1.reshape(-1, 3), atol=1e-12 * np.abs(f1).max())


def test_small_strain_matches_linear_fem():
    import scipy.sparse.linalg as spla

    from src.fem.assembly import assemble_global_stiffness
    from src.fem.material import LinearElasticMaterial

    om = box_mesh(size=(0.03, 0.01, 0.01), n=(4, 2, 2))
    X = om.nodes
    cd = (3 * np.flatnonzero(np.isclose(X[:, 0], X[:, 0].min()))[:, None] + np.arange(3)).ravel()
    tip = np.flatnonzero(np.isclose(X[:, 0], X[:, 0].max()))
    f = np.zeros(3 * len(X))
    f[3 * tip + 2] = -1e-6 / len(tip)
    K = assemble_global_stiffness(X, om.tets, LinearElasticMaterial(SILICONE.youngs_modulus, SILICONE.poisson_ratio))
    free = np.setdiff1d(np.arange(3 * len(X)), cd)
    ul = np.zeros_like(f)
    ul[free] = spla.spsolve(K[free][:, free].tocsc(), f[free])
    pb = StaticProblem(HyperelasticSolid(X, om.tets, SILICONE), dirichlet_dofs=cd, f_ext=f)
    u, _, ok = pb.solve_path([1.0])
    assert ok
    assert np.linalg.norm(u - ul) / np.linalg.norm(ul) < 1e-4


# ------------------------------------------------------------------ homogeneous compression
@pytest.mark.parametrize("mat,form", [(SILICONE, "mean_dilatation"), (SILICONE, "displacement"), (FOAM, "displacement")],
                         ids=["silicone-md", "silicone-disp", "foam-disp"])
def test_uniaxial_compression_matches_analytic(mat, form):
    a = 0.01
    X = CUBE.nodes
    lo, hi = X.min(0), X.max(0)
    top = np.flatnonzero(np.isclose(X[:, 2], hi[2]))
    dofs = np.concatenate([3 * np.flatnonzero(np.isclose(X[:, 0], lo[0])), 3 * np.flatnonzero(np.isclose(X[:, 1], lo[1])) + 1,
                           3 * np.flatnonzero(np.isclose(X[:, 2], lo[2])) + 2, 3 * top + 2])
    vals = np.zeros(len(dofs))
    vals[-len(top):] = -0.4 * a
    pb = StaticProblem(HyperelasticSolid(X, CUBE.tets, mat, form), dirichlet_dofs=dofs, dirichlet_values=vals)
    u, _, ok = pb.solve_path([0.5, 1.0])
    R, _, _ = pb.residual(u, 1.0, tangent=False)
    P, _ = analytic.uniaxial_nominal_stress(mat, 0.6)
    assert ok and abs(R[3 * top + 2].sum() / a**2 - P) < 1e-7 * abs(P)


def test_penalty_plates_reproduce_homogeneous_compression():
    a = 0.01
    case = SqueezeCase(CUBE, FOAM, plate_pair(CUBE, [0, 0, 1], 0.3 * a), 0.3 * a)
    res = case.run(3, keep_states=True)
    X = CUBE.nodes
    x = X + res["steps"][-1]["u"].reshape(-1, 3)
    top, bot = np.isclose(X[:, 2], a / 2), np.isclose(X[:, 2], -a / 2)
    lam = (x[top, 2].mean() - x[bot, 2].mean()) / a
    P, _ = analytic.uniaxial_nominal_stress(FOAM, lam)
    assert res["ok"]
    assert abs(res["steps"][-1]["force"] / a**2 + P) < 1e-6 * abs(P)
    assert res["steps"][-1]["max_penetration"] < 0.01 * 0.3 * a
    assert np.linalg.norm(case.problem.lam) < 1e-9  # balanced load: no floating-frame reaction


def test_bordered_solver_matches_dense():
    n = 30
    A = RNG.standard_normal((n, n))
    K = A @ A.T
    R = np.linalg.qr(RNG.standard_normal((n, 3)))[0]
    K = K - R @ (R.T @ K @ R) @ R.T  # make K singular on span(R)
    K = (np.eye(n) - R @ R.T) @ K @ (np.eye(n) - R @ R.T)
    C = R.T
    a, b = RNG.standard_normal(n), RNG.standard_normal(3)
    ref = np.linalg.solve(np.block([[K, C.T], [C, np.zeros((3, 3))]]), np.r_[a, b])
    sol = solve_bordered(sp.csr_matrix(K), C, a, b, pins=np.array([0, 1, 2]), symmetric=False)
    assert np.allclose(sol, ref, rtol=1e-7, atol=1e-9 * np.abs(ref).max())


# ------------------------------------------------------------------ friction
def test_friction_saturates_at_mu_times_normal_force():
    a = 0.01
    om = box_mesh(size=(a, a, a), n=(2, 2, 1))
    X = om.nodes
    bot = np.flatnonzero(np.isclose(X[:, 2], -a / 2))
    mu = 0.4
    pl = RigidPlane([0, 0, a / 2], [0, 0, -1], mu=mu,
                    path=lambda t: np.array([0.4 * a * max(t - 1, 0.0), 0.0, -0.1 * a * min(t, 1.0)]))
    tris = om.contact_tris[np.all(np.isclose(X[om.contact_tris, 2], a / 2), axis=1)]
    c = PenaltyContact(X, tris, [pl], 200 * SILICONE.youngs_modulus / (a / 2))
    pb = StaticProblem(HyperelasticSolid(X, om.tets, SILICONE), [c], dirichlet_dofs=(3 * bot[:, None] + np.arange(3)).ravel())
    u, _, ok = pb.solve_path(np.r_[0.5, 1.0, 1 + np.linspace(0.05, 1, 20)])
    c.evaluate(u, 2.0, tangent=False)
    f = c.last_info["force"][0]
    assert ok
    assert abs(-f[0] / f[2] - mu) < 2e-3


def test_contact_tangent_matches_finite_difference():
    om = sphere_mesh(0.01, n_diam=4)
    pl = [RigidPlane([0, 0, 0.0098], [0, 0, -1], mu=0.5, path=lambda t: np.array([1e-4 * t, 0, 0]))]
    c = PenaltyContact(om.nodes, om.contact_tris, pl, 1e9)
    u = 2e-5 * RNG.standard_normal(om.n_dofs)
    u[2::3] += 1e-4  # push the cap into the plate
    c.commit(np.zeros(om.n_dofs), 0.0)
    f, K, _ = c.evaluate(u, 0.5)
    v = RNG.standard_normal(om.n_dofs)
    h = 1e-10
    fd = (c.evaluate(u + h * v, 0.5, False)[0] - c.evaluate(u - h * v, 0.5, False)[0]) / (2 * h)
    assert c.last_info["n_active"][0] > 0
    assert np.linalg.norm(K @ v - fd) / np.linalg.norm(fd) < 1e-5


@pytest.mark.slow
def test_sphere_hertz_small_squeeze():
    om = sphere_mesh(0.012, n_diam=16, symmetry_axes=(0, 1, 2))
    case = symmetric_squeeze_case(om, SILICONE, 2, 0.02 * 0.024, "mean_dilatation", penalty_alpha=1000.0)
    res = case.run(2)
    F = res["steps"][-1]["force"]
    Fh = analytic.hertz_sphere_force(SILICONE.youngs_modulus, SILICONE.poisson_ratio, 0.012, 0.02 * 0.024)
    assert abs(F / Fh - 1) < 0.08
