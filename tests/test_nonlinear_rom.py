"""Reduced model of the nonlinear object: NNLS with tolerance, POD-Galerkin and ECSW on a training squeeze."""

import numpy as np

from src.nonlinear.contact import PenaltyContact
from src.nonlinear.hyperelastic import SILICONE
from src.nonlinear.mesher import sphere_mesh
from src.nonlinear.rom import ReducedContact, ReducedObjectModel, ReducedStaticProblem, ecsw_reduce, nnls_tolerance
from src.nonlinear.scenarios import symmetric_squeeze_case

RNG = np.random.default_rng(5)


def test_nnls_tolerance_recovers_sparse_weights():
    G = np.abs(RNG.standard_normal((60, 40)))
    x_true = np.zeros(40)
    x_true[[3, 17, 29]] = [1.0, 2.0, 0.5]
    x, info = nnls_tolerance(G, G @ x_true, 1e-10)
    assert np.all(x >= 0) and info["rel_residual"] < 1e-10
    assert np.allclose(x, x_true, atol=1e-8)


def test_rom_reproduces_training_squeeze_and_ecsw_matches():
    om = sphere_mesh(0.012, n_diam=4, symmetry_axes=(0, 1, 2))
    case = symmetric_squeeze_case(om, SILICONE, 2, 0.2 * 0.024)
    res = case.run(4, keep_states=True)
    U = np.stack([s["u"] for s in res["steps"]], axis=1)
    F = np.array([s["force"] for s in res["steps"]])
    Phi = np.linalg.svd(U, full_matrices=False)[0]
    solid = case.solid
    fixed = case.problem.dirichlet_dofs
    assert np.abs(Phi[fixed]).max() < 1e-12  # symmetry conditions inherited by the basis
    for model in (ReducedObjectModel(solid, Phi), None):
        if model is None:
            E, w, info = ecsw_reduce(solid, Phi, Phi.T @ U, tol=1e-6)
            assert len(E) < solid.n_elements
            model = ReducedObjectModel(solid, Phi, E, w)
        contact = PenaltyContact(om.nodes, om.contact_tris, case.planes, case.eps_n)
        rp = ReducedStaticProblem(model, [ReducedContact(contact, Phi)])

        def cb(t, q, p):
            contact.evaluate_local(p.contacts[0].Phi_c @ q, t, tangent=False)
            return contact.last_info["force"][0] @ case.planes[0].normal * 4

        q, out, ok = rp.solve_path(np.linspace(0.25, 1, 4), callback=cb)
        assert ok
        assert np.max(np.abs(np.asarray(out) - F) / F) < 2e-3




def test_box_mirror_symmetry_maps_solutions_exactly():
    from src.nonlinear.mesher import box_mesh
    from src.nonlinear.scenarios import SqueezeCase, canonical_rotation, plate_pair, symmetry_node_map, transform_planes

    om = box_mesh((0.012, 0.010, 0.008), n=(4, 4, 2))  # even cell counts: mirror-symmetric triangulation
    n = np.array([-0.2, 0.1, -0.97])
    planes = plate_pair(om, n, 0.002, tilt=(0.05, -0.03), tilt_axis_angle=0.7)
    Q = canonical_rotation("box", n)
    pi = symmetry_node_map(om, Q)
    assert pi is not None and np.all(Q @ n >= 0)
    u1 = SqueezeCase(om, SILICONE, planes, 0.002).run(2)["u"].reshape(-1, 3)
    u2 = SqueezeCase(om, SILICONE, transform_planes(planes, Q, om), 0.002).run(2)["u"].reshape(-1, 3)
    assert np.allclose(u2[pi] @ Q, u1, atol=1e-9 * np.abs(u1).max())


def test_canonical_rotation_of_round_shapes():
    from src.nonlinear.scenarios import canonical_rotation, tilt_axis_vector

    n = np.array([0.3, -0.6, -0.5])
    n /= np.linalg.norm(n)
    a = tilt_axis_vector(n, 1.1)
    Qs = canonical_rotation("sphere", n, a)
    assert np.allclose(Qs @ n, [0, 0, 1]) and np.allclose(Qs @ a, [1, 0, 0]) and np.isclose(np.linalg.det(Qs), 1)
    Qc = canonical_rotation("cylinder", n)
    m = Qc @ n
    assert abs(m[1]) < 1e-12 and m[0] >= 0 and m[2] >= 0 and np.isclose(np.linalg.det(Qc), 1)
    assert np.allclose(Qc @ [0, 0, 1], [0, 0, np.sign((Qc @ [0, 0, 1])[2])])  # keeps the cylinder axis
