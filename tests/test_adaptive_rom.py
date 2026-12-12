"""Online adaptive ROM (src/nonlinear/adaptive_rom.py): indicator, basis update, ECSW update, driver."""

import numpy as np
import pytest

from src.nonlinear.adaptive_rom import (AdaptiveROM, ECSWReducedStatic, IncrementalPOD, StaticFullOrder, ecsw_update)
from src.nonlinear.contact import PenaltyContact
from src.nonlinear.hyperelastic import SILICONE
from src.nonlinear.mesher import sphere_mesh
from src.nonlinear.rom import ReducedObjectModel, ecsw_reduce
from src.nonlinear.scenarios import SqueezeCase, plate_pair, symmetric_squeeze_case

RNG = np.random.default_rng(11)


@pytest.fixture(scope="module")
def octant():
    """Octant sphere (symmetry planes, Dirichlet DOFs), 4 full load steps to 20 % squeeze."""
    om = sphere_mesh(0.012, n_diam=4, symmetry_axes=(0, 1, 2))
    case = symmetric_squeeze_case(om, SILICONE, 2, 0.2 * 0.024)
    res = case.run(4, keep_states=True)
    assert res["ok"]
    return om, case, np.stack([s["u"] for s in res["steps"]], axis=1)


@pytest.fixture(scope="module")
def tilted_full():
    """Full sphere in the floating frame with one tilted plate (non-zero inertia-relief multipliers)."""
    om = sphere_mesh(0.012, n_diam=4)
    planes = plate_pair(om, [0, 0, 1], 0.15 * 0.024, tilt=(np.radians(8.0), 0.0))
    case = SqueezeCase(om, SILICONE, planes, 0.15 * 0.024)
    res = case.run(3, keep_states=True)
    assert res["ok"]
    return om, case, np.stack([s["u"] for s in res["steps"]], axis=1)


# --------------------------------------------------------------------------- indicator
def test_indicator_vanishes_in_span_of_converged_full_solution(octant, tilted_full):
    for om, case, U in (octant, tilted_full):
        Phi = np.linalg.svd(U, full_matrices=False)[0]
        fom = StaticFullOrder(case.problem)
        u = Phi @ (Phi.T @ U[:, -1])  # the converged full state, reconstructed from the basis
        ind = fom.indicator(u, 1.0, Phi)
        # the full Newton stops at |R| <= 1e-8 max(|f_int|, |f_c|); the indicator divides by |f_c|
        assert ind["eta"] < 1e-7, ind
        assert ind["eta_hr"] <= ind["eta"] + 1e-15 and ind["eta_basis"] <= ind["eta"] + 1e-15
    # the multipliers are not zero for the tilted plate, so the projector matters there
    lam = tilted_full[1].problem.lam
    assert np.linalg.norm(lam) > 1e-6 * np.linalg.norm(tilted_full[2][:, -1])


def test_indicator_detects_state_outside_span(octant):
    om, case, U = octant
    Phi = np.linalg.svd(U[:, :2], full_matrices=False)[0]  # basis of the first two steps only
    fom = StaticFullOrder(case.problem)
    u_proj = Phi @ (Phi.T @ U[:, -1])
    ind = fom.indicator(u_proj, 1.0, Phi)
    assert ind["eta"] > 1e-3  # the last step is not representable by the first two
    assert np.isclose(ind["eta"] ** 2, ind["eta_hr"] ** 2 + ind["eta_basis"] ** 2, rtol=1e-10)


# --------------------------------------------------------------------------- basis update
def test_incremental_pod_matches_batch_svd_and_stays_orthonormal():
    n = 300
    A = RNG.standard_normal((n, 8)) @ np.diag(np.logspace(0, -3, 8)) @ RNG.standard_normal((8, 20))
    pod = IncrementalPOD.from_snapshots(A[:, :5], energy_tol=0.0)
    for j in range(5, 20):
        info = pod.add(A[:, j])
        assert info["orthonormality_error"] < 1e-12
        assert info["snapshot_projection_error"] < 1e-10  # the new snapshot is in the span
    s_batch = np.linalg.svd(A, compute_uv=False)
    assert pod.r == 8  # numerical rank of A: in-span snapshots do not grow the basis
    assert np.allclose(pod.sigma, s_batch[:8], rtol=1e-9)
    P = pod.Phi @ pod.Phi.T
    assert np.abs(P @ A - A).max() < 1e-10 * np.abs(A).max()


def test_incremental_pod_weighted_inner_product_and_cap():
    n = 120
    d = RNG.uniform(0.5, 2.0, n)
    W = np.diag(d)  # SPD weight (a lumped mass, say)
    A = RNG.standard_normal((n, 12))
    pod = IncrementalPOD.from_snapshots(A[:, :4], energy_tol=0.0, W=W, r_max=7)
    assert np.abs(pod.Phi.T @ W @ pod.Phi - np.eye(4)).max() < 1e-12
    for j in range(4, 12):
        info = pod.add(A[:, j])
        assert pod.r <= 7
        assert np.abs(pod.Phi.T @ W @ pod.Phi - np.eye(pod.r)).max() < 1e-12
    assert info["cap_active"] and info["dropped_energy"] > 0
    # W-weighted singular values of the whole set: the cap keeps the 7 largest
    L = np.sqrt(d)[:, None]
    s = np.linalg.svd(L * A, compute_uv=False)
    assert pod.sigma[0] == pytest.approx(s[0], rel=1e-2)


# --------------------------------------------------------------------------- ECSW update
def test_ecsw_update_reproduces_projected_force_on_training_snapshots(octant):
    om, case, U = octant
    solid = case.solid
    tol = 1e-3
    U0 = U[:, :2]
    Phi0 = np.linalg.svd(U0, full_matrices=False)[0]
    E0, w0, _ = ecsw_reduce(solid, Phi0, Phi0.T @ U0, tol)
    pod = IncrementalPOD.from_snapshots(U0, energy_tol=0.0)
    for j in (2, 3):
        pod.add(U[:, j])
    E, w, info = ecsw_update(solid, pod.Phi, U, E0, w0, tol, n_keep_last=2)
    assert info["rel_residual"] <= tol * (1 + 1e-9)
    # independent check with the reduced model itself: stacked, per-snapshot normalised error <= tol
    full = ReducedObjectModel(solid, pod.Phi)
    hr = ReducedObjectModel(solid, pod.Phi, E, w)
    num = den = 0.0
    for s in range(U.shape[1]):
        q = pod.project(U[:, s])
        f = full.internal(q, tangent=False)[1]
        fh = hr.internal(q, tangent=False)[1]
        num += np.sum((fh - f) ** 2) / np.sum(f ** 2)
        den += 1.0
    assert np.sqrt(num / den) <= tol * (1 + 1e-6)
    # a set that already meets the tolerance on the augmented training set is kept
    E2, w2, info2 = ecsw_update(solid, pod.Phi, U, E, w, tol)
    assert not info2["resolved"] and np.array_equal(E2, E)


# --------------------------------------------------------------------------- driver
def test_adaptive_driver_falls_back_and_continues_from_full_state(octant):
    om, case, U = octant
    solid = case.solid
    U0 = U[:, :1]  # trained on the first quarter of the squeeze only
    pod = IncrementalPOD.from_snapshots(U0, energy_tol=0.0, r_max=10)
    E, w, _ = ecsw_reduce(solid, pod.Phi, pod.project(U0), 1e-3)
    rc = PenaltyContact(om.nodes, om.contact_tris, case.planes, case.eps_n)
    rom = ECSWReducedStatic(solid, pod.Phi, E, w, [rc], 1e-3)
    fom = StaticFullOrder(case.problem)
    drv = AdaptiveROM(rom, fom, pod, U0, eta_tol=1e-3)
    for k, t in enumerate((0.25, 0.5, 0.75, 1.0)):
        rec = drv.step(t)
        if k > 0:  # out of the training range: the indicator must fire and the full state is used
            assert rec["fom_called"]
            assert np.linalg.norm(drv.u - U[:, k]) <= 1e-6 * np.linalg.norm(U[:, k])
            assert np.linalg.norm(pod.Phi @ drv.q - drv.u) <= 1e-10 * np.linalg.norm(drv.u)  # re-projection exact
            assert rec["orthonormality_error"] < 1e-12
    assert drv.pod.r == 4


# =========================================================================== #
# friction history transfer, goal-oriented estimate, warm-started NNLS, compression
# =========================================================================== #
from src.nonlinear.adaptive_rom import face_map, history_to_full, history_to_sub, set_contact_history  # noqa: E402
from src.nonlinear.dwr import GoalOrientedEstimator, plate_outputs  # noqa: E402
from src.nonlinear.rom import candidate_faces, ecsw_training_matrix, nnls_tolerance  # noqa: E402
from src.nonlinear.static import BorderedFactor  # noqa: E402


@pytest.fixture(scope="module")
def wedge_friction():
    """Full sphere (n_diam = 4) between two plates tilted into a wedge (+-6 deg), Coulomb mu = 0.5,
    full reference path of 4 steps (slip at the patch edges)."""
    om = sphere_mesh(0.012, n_diam=4)
    depth = 0.2 * 0.024
    planes = plate_pair(om, [0, 0, 1], depth, tilt=(np.radians(6.0), np.radians(-6.0)), mu=0.5)
    case = SqueezeCase(om, SILICONE, planes, depth)
    res = case.run(4, keep_states=True)
    assert res["ok"]
    U = np.stack([s["u"] for s in res["steps"]], axis=1)
    # straight training squeeze with the same friction
    tr = SqueezeCase(om, SILICONE, plate_pair(om, [0, 0, 1], depth, mu=0.5), depth)
    rt = tr.run(4, keep_states=True)
    Utr = np.stack([s["u"] for s in rt["steps"]], axis=1)
    return om, depth, U, Utr


def _new_wedge_case(om, depth):
    planes = plate_pair(om, [0, 0, 1], depth, tilt=(np.radians(6.0), np.radians(-6.0)), mu=0.5)
    return SqueezeCase(om, SILICONE, planes, depth)


def test_friction_history_round_trip_and_missing_faces(wedge_friction):
    om, depth, U, _ = wedge_friction
    case = _new_wedge_case(om, depth)
    full = case.contact
    cand = candidate_faces(om.nodes, om.contact_tris, case.planes, 1.0, 0.25 * 0.5 * depth + case.h)
    sub = PenaltyContact(om.nodes, om.contact_tris[cand], case.planes, case.eps_n)
    m = face_map(full, sub)
    assert np.array_equal(full.tris[m], sub.tris)
    hist = {"anchor": [a + RNG.standard_normal(a.shape) * 1e-4 for a in sub.anchor],
            "state": [RNG.integers(0, 3, s.shape).astype(np.int8) for s in sub.state]}
    u = U[:, 1]
    history_to_full(full, sub, hist, u, 0.5)
    other = np.setdiff1d(np.arange(full.n_faces), m)
    for k, p in enumerate(case.planes):
        assert np.array_equal(full.anchor[k][m], hist["anchor"][k]) and np.array_equal(full.state[k][m], hist["state"][k])
        # faces the reduced contact does not see: no history (anchor at the current point, state off)
        xq = np.einsum("qa,fai->fqi", full.N, full.X[full.tris_local] + u.reshape(-1, 3)[full.node_ids][full.tris_local])
        assert np.allclose(full.anchor[k][other], (xq - p.displacement(0.5))[other], atol=1e-15)
        assert not full.state[k][other].any()
    sub2 = PenaltyContact(om.nodes, om.contact_tris[cand], case.planes, case.eps_n)
    missing = history_to_sub(full, sub2)
    assert missing.size == 0
    for k in range(len(case.planes)):
        assert np.array_equal(sub2.anchor[k], hist["anchor"][k]) and np.array_equal(sub2.state[k], hist["state"][k])
    full.state[0][other[0], 0] = 1  # a point in contact outside the candidate set is reported
    assert np.array_equal(history_to_sub(full, sub2), other[:1])


def _wedge_adaptive(om, depth, Utr, eta_tol, estimator: bool):
    case = _new_wedge_case(om, depth)
    pod = IncrementalPOD.from_snapshots(Utr, 1e-8, r_max=30)
    E, w, _ = ecsw_reduce(case.solid, pod.Phi, pod.project(Utr), 1e-3)
    cand = candidate_faces(om.nodes, om.contact_tris, case.planes, 1.0, 0.25 * 0.5 * depth + case.h)
    rc = PenaltyContact(om.nodes, om.contact_tris[cand], case.planes, case.eps_n)
    rom = ECSWReducedStatic(case.solid, pod.Phi, E, w, [rc], 1e-3)
    fom = StaticFullOrder(case.problem)
    est = GoalOrientedEstimator(case.problem, case.contact) if estimator else None
    return case, AdaptiveROM(rom, fom, pod, Utr, eta_tol, estimator=est)


def test_friction_transfer_full_model_every_step_reproduces_full_path(wedge_friction):
    """With the full model called at every step the history goes ROM -> FOM -> ROM at every step;
    the result must be the full reference path (same anchors, same slip) to the Newton tolerance."""
    om, depth, U, Utr = wedge_friction
    case, drv = _wedge_adaptive(om, depth, Utr, eta_tol=0.0, estimator=False)
    ref = _new_wedge_case(om, depth)  # replay of the reference commits to compare the histories
    for k, t in enumerate((0.25, 0.5, 0.75, 1.0)):
        rec = drv.step(t)
        assert rec["fom_called"]
        assert np.linalg.norm(drv.u - U[:, k]) <= 1e-6 * np.linalg.norm(U[:, k])
        ref.contact.commit(U[:, k], t)
        m = face_map(ref.contact, drv.rom.contacts_full[0])
        for a_ref, a_rom, s_ref, s_rom in zip(ref.contact.anchor, drv.rom.contacts_full[0].anchor, ref.contact.state,
                                              drv.rom.contacts_full[0].state):
            assert np.allclose(a_rom, a_ref[m], atol=1e-9 * 0.012)
            assert np.array_equal(s_rom, s_ref[m])
    assert sum(int((s == 2).sum()) for s in ref.contact.state) > 0  # slip happened


def test_friction_transfer_both_directions_at_a_fallback(wedge_friction):
    """Mixed run (reduced steps, then fallbacks): a straight squeeze with friction 1.5 times deeper than
    the training squeeze. Every full step starts from the anchors the reduced model had committed, and
    the reduced model continues with the anchors the full model committed."""
    om, depth, U, Utr = wedge_friction
    d2 = 1.5 * depth
    case = SqueezeCase(om, SILICONE, plate_pair(om, [0, 0, 1], d2, mu=0.5), d2)
    pod = IncrementalPOD.from_snapshots(Utr, 1e-8, r_max=30)
    E, w, _ = ecsw_reduce(case.solid, pod.Phi, pod.project(Utr), 1e-3)
    cand = candidate_faces(om.nodes, om.contact_tris, case.planes, 1.0, 0.25 * 0.5 * d2 + case.h)
    rom = ECSWReducedStatic(case.solid, pod.Phi, E, w, [PenaltyContact(om.nodes, om.contact_tris[cand], case.planes, case.eps_n)], 1e-3)
    drv = AdaptiveROM(rom, StaticFullOrder(case.problem), pod, Utr, np.inf, estimator=GoalOrientedEstimator(case.problem, case.contact))
    seen = []
    solve0 = drv.fom.solve

    def spy(u0, t, u_prev, t_prev):  # history of the full contact at the start of the full step
        seen.append(([a.copy() for a in drv.fom.problem.contacts[0].anchor], [s.copy() for s in drv.fom.problem.contacts[0].state]))
        return solve0(u0, t, u_prev, t_prev)

    drv.fom.solve = spy
    n_calls = n_rom = 0
    for t in np.linspace(1 / 6, 1.0, 6):
        sub_before = drv.rom.contacts_full[0]
        rec = drv.step(t)
        if rec["fom_called"]:
            n_calls += 1
            full = drv.fom.problem.contacts[0]
            # ROM -> FOM: the start history on the candidate faces is the one the ROM had committed
            m0 = face_map(full, sub_before)
            for a_start, s_start, a_rom, s_rom in zip(*seen[-1], drv.hist_prev[0]["anchor"], drv.hist_prev[0]["state"]):
                assert np.array_equal(a_start[m0], a_rom) and np.array_equal(s_start[m0], s_rom)
            if n_rom:  # after reduced steps the history carried into the full step has slip / stick points
                assert any((s > 0).any() for s in drv.hist_prev[0]["state"])
            # FOM -> ROM: the reduced contact (possibly with more candidate faces) continues with the
            # full model's committed history
            sub = drv.rom.contacts_full[0]
            m = face_map(full, sub)
            for a_full, a_rom, s_full, s_rom in zip(full.anchor, sub.anchor, full.state, sub.state):
                assert np.array_equal(a_rom, a_full[m]) and np.array_equal(s_rom, s_full[m])
        else:
            n_rom += 1
            assert n_calls == 0  # reduced steps first (inside the training range), then fallbacks
    assert n_rom >= 1 and n_calls >= 1


def test_dwr_estimate_is_second_order_in_the_perturbation(tilted_full):
    """For u_r = u* + eps v the estimate of J(u*) - J(u_r) (grip force, centre of pressure) has an
    error of order eps^2 with the consistent dual ('current', 'exact')."""
    om, case, U = tilted_full
    pb = case.problem
    u = U[:, -1]
    v = RNG.standard_normal(om.n_dofs)
    C = pb.C
    v -= C.T @ np.linalg.solve(C @ C.T, C @ v)
    v *= 2e-4 * np.abs(u).max() / np.abs(v).max()
    J0 = plate_outputs(case.contact, u, 1.0, gradients=False)
    for mode in ("exact", "current"):
        est = GoalOrientedEstimator(pb, case.contact, mode=mode)
        est.factorise_at(u, 1.0)
        errs = []
        for eps in (1.0, 0.1):
            r = est.estimate(u + eps * v, 1.0)
            Jr = plate_outputs(case.contact, u + eps * v, 1.0, gradients=False)
            dP_true = J0["P"] - Jr["P"]
            dc_true = J0["cop"] - Jr["cop"]
            errs.append((np.abs(r["dP"] - dP_true).max(), np.abs(r["dcop"] - dc_true).max(), np.abs(dP_true).max()))
        (eP1, ec1, d1), (eP2, ec2, d2) = errs
        assert eP1 < 1e-2 * d1  # the estimate is close to the true error
        assert eP2 < 0.02 * eP1  # error of the estimate falls like eps^2 (factor 100 for eps / 10), with margin
        assert ec2 < 0.02 * ec1


def test_dwr_output_gradients_match_finite_differences(tilted_full):
    om, case, U = tilted_full
    u = U[:, -1]
    o = plate_outputs(case.contact, u, 1.0, gradients=True)
    v = RNG.standard_normal(om.n_dofs) * 1e-7
    op = plate_outputs(case.contact, u + v, 1.0, gradients=False)
    om_ = plate_outputs(case.contact, u - v, 1.0, gradients=False)
    assert np.allclose((op["P"] - om_["P"]) / 2, o["dP"] @ v, rtol=1e-5, atol=1e-12)
    assert np.allclose((op["cop"] - om_["cop"]) / 2, np.einsum("kjn,n->kj", o["dcop"], v), rtol=1e-4, atol=1e-14)


def test_bordered_factor_transpose_solve():
    import scipy.sparse as sp

    n, c = 40, 3
    K = sp.random(n, n, density=0.2, random_state=3) + sp.eye(n) * 5.0
    C = RNG.standard_normal((c, n))
    fac = BorderedFactor(K.tocsr(), C, np.arange(6), symmetric=False)
    a, b = RNG.standard_normal(n), RNG.standard_normal(c)
    A = np.block([[K.toarray(), C.T], [C, np.zeros((c, c))]])
    assert np.allclose(fac.solve(a, b), np.linalg.solve(A, np.concatenate([a, b])), atol=1e-10)
    At = np.block([[K.toarray().T, C.T], [C, np.zeros((c, c))]])
    assert np.allclose(fac.solve_transpose(a, b), np.linalg.solve(At, np.concatenate([a, b])), atol=1e-10)


def test_warm_started_nnls_meets_tolerance_in_fewer_iterations(octant):
    om, case, U = octant
    solid = case.solid
    tol = 1e-3
    pod = IncrementalPOD.from_snapshots(U[:, :2], energy_tol=0.0)
    G, b = ecsw_training_matrix(solid, pod.Phi, pod.project(U[:, :2]))
    x0, _ = nnls_tolerance(G, b, tol)
    E0 = np.flatnonzero(x0 > 0)
    for j in (2, 3):
        pod.add(U[:, j])
    G, b = ecsw_training_matrix(solid, pod.Phi, pod.project(U))
    xc, ic = nnls_tolerance(G, b, tol)
    xw, iw = nnls_tolerance(G, b, tol, init=E0)
    assert ic["rel_residual"] <= tol and iw["rel_residual"] <= tol
    assert np.linalg.norm(G @ xw - b) <= tol * np.linalg.norm(b) and np.all(xw >= 0)
    assert iw["iterations"] < ic["iterations"]
    # the cached training matrix gives the same set and weights; the second update evaluates one snapshot
    cache = {}
    E1, w1, i1 = ecsw_update(solid, pod.Phi, U[:, :3], E0, x0[E0], tol, warm_start=True, cache=cache)
    E2, w2, i2 = ecsw_update(solid, pod.Phi, U[:, :3], E0, x0[E0], tol, warm_start=True)
    assert np.array_equal(E1, E2) and np.allclose(w1, w2, rtol=1e-12)
    free = np.abs(pod.Phi).sum(axis=1) > 0  # DOFs not fixed by the symmetry conditions
    pod.add(np.where(free, RNG.standard_normal(U.shape[0]), 0.0) * np.abs(U).max())  # a new direction
    _, _, i3 = ecsw_update(solid, pod.Phi, U, E1, w1, tol, warm_start=True, cache=cache)
    # the first three columns are in the old span: their projections and element forces are reused;
    # only the column that was not cached yet is evaluated
    assert i3["n_force_evaluations"] == 1


def test_compression_bounds_the_basis_and_keeps_the_states():
    n = 200
    A = RNG.standard_normal((n, 6)) @ np.diag(np.logspace(0, -2, 6)) @ RNG.standard_normal((6, 30))
    pod = IncrementalPOD.from_snapshots(A[:, :10], energy_tol=0.0, r_max=6)
    info = pod.compress(A[:, :10], energy_tol=1e-12, r_new=5)
    assert pod.r == 5 and info["orthonormality_error"] < 1e-12
    Y = A[:, :10]
    P = pod.Phi @ (pod.Phi.T @ Y)
    s = np.linalg.svd(Y, compute_uv=False)
    # discarded energy equals the tail of the singular values of the state set
    assert np.isclose(np.linalg.norm(Y - P) ** 2 / np.linalg.norm(Y) ** 2, np.sum(s[5:] ** 2) / np.sum(s ** 2), rtol=1e-6)
