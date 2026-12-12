"""Substructured POD basis (src/grasp/substructure_rom.py) on a coarse cylinder: partition, basis properties
and the static response to a pad squeeze."""

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

pytest.importorskip("pymetis")

from src.fem.linear_solid import LinearElasticSolid  # noqa: E402
from src.fem.material import LinearElasticMaterial  # noqa: E402
from src.grasp import substructure_rom as sr  # noqa: E402
from src.nonlinear.mesher import cylinder_mesh  # noqa: E402

RUBBER = LinearElasticMaterial(1.0e6, 0.45, 1100.0, "rubber")
PAD_HALF = (0.0088, 0.0088)


@pytest.fixture(scope="module")
def cylinder():
    om = cylinder_mesh(0.012, 0.030, n_diam=4, n_len=4)
    solid = LinearElasticSolid(om.nodes, om.tets, RUBBER)
    X = solid.nodes
    m = sr._lumped_mass(X, om.tets, RUBBER.density)
    surf = np.unique(om.contact_tris)
    d = X[surf] - X.mean(axis=0)
    cand = surf[(np.abs(d[:, 1]) >= 0.6 * np.abs(d[:, 1]).max()) | (d[:, 2] <= -0.6 * np.abs(d[:, 2]).max())]
    return om, solid, m, sr._rigid_modes(X), cand


def test_partition_and_interface(cylinder):
    om, *_ = cylinder
    part = sr.partition(om.tets, 3)
    subs, iface, owner = sr.subdomains(om.tets, part)
    assert len(subs) == 3 and iface.size > 0
    assert sorted(np.concatenate([s.elems for s in subs]).tolist()) == list(range(len(om.tets)))
    for s in subs:  # every subdomain touches the interface, its interior is held by it
        assert s.iface.size > 0
        assert set(s.nodes[s.iface]) <= set(iface)
    assert np.all(owner[iface] < 3)


def test_basis_is_rigid_free_mass_orthonormal_and_accurate(cylinder):
    om, solid, m, R6, cand = cylinder
    K = solid.K
    Phi, info, ecsw = sr.build_basis("linear", solid.nodes, om.tets, RUBBER, "linear", K, m, R6, cand, np.eye(3),
                                     PAD_HALF, 0.024, n_parts=3, processes=2, settings={"modes": 60})
    assert ecsw is None and info["failed_solves"] == 0
    assert Phi.shape[1] <= 60 and info["modes"] == Phi.shape[1]
    assert np.allclose(Phi.T @ (m[:, None] * Phi), np.eye(Phi.shape[1]), atol=1e-8)
    assert np.abs(R6.T @ (m[:, None] * Phi)).max() < 1e-8 * np.abs(R6.T @ (m[:, None] * R6)).max()
    # static squeeze: uniform pressure on the pad footprints of both jaw-facing sides, inertia relief
    X = solid.nodes
    d = X - X.mean(axis=0)
    f = np.zeros_like(X)
    foot = cand[(np.abs(d[cand, 0]) <= PAD_HALF[0]) & (np.abs(d[cand, 2]) <= PAD_HALF[1])
                & (np.abs(d[cand, 1]) >= 0.9 * np.abs(d[:, 1]).max())]
    f[foot, 1] = -np.sign(d[foot, 1])
    f = f.reshape(-1)
    f -= (m[:, None] * R6) @ np.linalg.solve(R6.T @ (m[:, None] * R6), R6.T @ f)
    u = spla.spsolve((K + sp.diags(1e-6 * K.diagonal().mean() * m / m.mean())).tocsc(), f)
    u -= R6 @ np.linalg.solve(R6.T @ (m[:, None] * R6), R6.T @ (m * u))
    ur = Phi @ np.linalg.solve(Phi.T @ (K @ Phi), Phi.T @ f)
    assert float(ur @ (K @ ur)) / float(u @ (K @ u)) > 0.9


def test_nnls_active_matches_reference():
    from src.nonlinear.rom import nnls_tolerance

    rng = np.random.default_rng(1)
    G = rng.standard_normal((200, 500)) + 0.3
    b = G.sum(axis=1)
    for tol in (1e-1, 3e-2):
        x0, i0 = nnls_tolerance(G, b, tol)
        x1, i1 = sr.nnls_active(G, b, tol)
        assert np.array_equal(x0 > 0, x1 > 0) and i1["rel_residual"] <= tol
        np.testing.assert_allclose(x1, x0, rtol=0, atol=1e-10 * x0.max())


def test_nonlinear_basis_global_ecsw(cylinder):
    from src.nonlinear.hyperelastic import RUBBER as NH_RUBBER
    from src.nonlinear.rom import ReducedObjectModel

    om, _, _, R6, cand = cylinder
    solid = sr.make_solid("nonlinear", om.nodes, om.tets, NH_RUBBER, "mean_dilatation")
    K = solid.assemble(np.zeros(solid.n_dof), tangent=True)[2].tocsr()
    m = sr._lumped_mass(solid.nodes, om.tets, NH_RUBBER.density)
    Phi, info, (E, w) = sr.build_basis("nonlinear", solid.nodes, om.tets, NH_RUBBER, "mean_dilatation", K, m, R6, cand,
                                       np.eye(3), PAD_HALF, 0.024, n_parts=3, processes=2, settings={"modes": 20})
    assert Phi.shape[1] == 20 and info["ecsw_elements"] == len(E) < solid.n_elements
    assert np.all(np.diff(E) > 0) and np.all(w > 0) and info["ecsw"]["rel_residual"] <= 3e-2
    # the hyper-reduced stiffness at rest is close to the Galerkin one (no mode left without stiffness)
    q = np.zeros(Phi.shape[1])
    Kg = ReducedObjectModel(solid, Phi).internal(q)[2]
    Ke = ReducedObjectModel(solid, Phi, E, w).internal(q)[2]
    Li = np.linalg.inv(np.linalg.cholesky(Kg))
    lam = np.linalg.eigvalsh(Li @ Ke @ Li.T)
    assert 0.5 < lam.min() and lam.max() < 2.0
