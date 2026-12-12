"""Error-controlled reduced models of the Fin Ray fingers (2026-11-12).

* visual force sensing: ``vfs.certified_rom`` (Galerkin, adaptive Galerkin with a rigorous force bound, exact adjoint)
* drone gripper: ``src.aero.gripper`` squeeze FOM / rigid face / adaptive Galerkin with rigorous bounds
* ``src.fem.condensation.coercivity_lower_bound`` (certified by the inertia of the shifted matrix)
"""

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

VFS = Path(__file__).resolve().parents[1] / "examples" / "visual_force_sensing"
if str(VFS) not in sys.path:
    sys.path.insert(0, str(VFS))

from src.fem.condensation import coercivity_lower_bound  # noqa: E402
from src.fem.finger_model import FingerFEMModel  # noqa: E402
from src.rom.pod import compute_pod  # noqa: E402
from src.utils.config import load_config  # noqa: E402


@pytest.fixture(scope="module")
def finger():
    estimator = pytest.importorskip("vfs.estimator", reason="Requires the separate visual-force-sensing project")

    cfg = copy.deepcopy(load_config("configs/fem_finray.yaml"))
    cfg["mesh"].update(element_size=0.003, nz=2, n_cavity=3)
    m = FingerFEMModel.from_config(cfg)
    m.restrict_contact_surface("side_pos_y")
    cond = m.exterior_condensation()
    U = estimator._inner_face_pod_snapshots(m, n_x=4, n_z=2)
    U = np.where(np.isin(np.arange(U.shape[0]), cond.m)[:, None], U, 0.0)
    basis = compute_pod(U).truncate(4)
    return m, cond, basis


def test_coercivity_lower_bound_is_certified(finger):
    m, cond, _ = finger
    fem = m.fem
    free = fem.partition.free_dofs
    loc = -np.ones(fem.n_dof, np.int64)
    loc[free] = np.arange(free.size)
    idx = loc[cond.m]
    lam_min = float(np.linalg.eigvalsh(cond.dense())[0])  # dense Schur complement, exact eigenvalues
    sigma, info = coercivity_lower_bound(fem.K_ff, fem._lu.solve, idx=idx)
    assert info["certified"] and info["symmetric_pivots"]
    assert 0.5 * lam_min < sigma < lam_min
    D = np.asarray(fem.K_ff.diagonal())[idx]
    sD, _ = coercivity_lower_bound(fem.K_ff, fem._lu.solve, idx=idx, weight=D)
    Kh = cond.dense()
    lam_D = float(np.linalg.eigvalsh(Kh / np.sqrt(np.outer(D, D)))[0])
    assert 0.5 * lam_D < sD < lam_D


def test_adjoint_influence_equals_fom(finger):
    from vfs.certified_rom import CertifiedInfluence

    m, _, basis = finger
    adj = CertifiedInfluence.build(m, basis, "adjoint")
    fom = CertifiedInfluence.build(m, basis, "fom")
    g = m.geometry
    for xr, zr in ((0.3, 0.5), (0.7, 0.2), (0.95, 0.8)):
        c = m.contact.locate(g.point_from_relative([xr, 1.0, zr]))
        a, f = adj.influence(c, m.contact), fom.influence(c, m.contact)
        np.testing.assert_allclose(a, adj.Psi.T @ adj.load(c, m.contact), rtol=1e-12)
        np.testing.assert_allclose(a, f, rtol=1e-9, atol=1e-12 * np.abs(f).max())


def test_galerkin_bounds_hold_and_adaptive_fallback_makes_it_exact(finger):
    from vfs.certified_rom import CertifiedInfluence, force_error_bound

    m, _, basis = finger
    cert = CertifiedInfluence.build(m, basis, "adaptive", exact_error=True, force_tol=0.005)
    g = m.geometry
    for xr in (0.25, 0.5, 0.75, 0.95):
        c = m.contact.locate(g.point_from_relative([xr, 1.0, 0.5]))
        b = cert.load(c, m.contact)
        gr, a = cert.galerkin(b)
        np.testing.assert_allclose(cert.influence(c, m.contact), gr, rtol=1e-12, atol=1e-14 * np.abs(gr).max())
        bd = cert.bound(b, a)
        u1 = cert.solve_kept(b)
        e = u1 - cert.pod.Phi @ a
        eK = float(np.sqrt(e @ cert.apply_K(e)))
        assert bd["energy_error"] == pytest.approx(eK, rel=1e-6)
        assert eK <= bd["delta_I"] * (1 + 1e-12) and eK <= bd["delta_D"] * (1 + 1e-12)
        gF = cert.Phi.T @ u1
        assert np.linalg.norm(gF - gr) <= cert.gamma * eK * (1 + 1e-9)
        lam_r = float(gr @ gF) / float(gr @ gr)  # q = the FOM influence of a 1 N load
        assert abs(lam_r - 1.0) <= force_error_bound(gr, gF, cert.gamma * eK) * (1 + 1e-9)
    # a query over the tolerance: FOM answer, snapshot added, the Galerkin ROM is then exact at that contact
    c = m.contact.locate(g.point_from_relative([0.25, 1.0, 0.5]))
    b = cert.load(c, m.contact)
    q = cert.Phi.T @ cert.solve_kept(b) * 2.0
    r0 = cert.r_trial
    lam, info = cert.force(q, c, m.contact)
    assert info["fallback"] and cert.n_fom == 1 and cert.r_trial == r0 + 1 and lam == pytest.approx(2.0, rel=1e-10)
    np.testing.assert_allclose(cert.KV, cert.apply_K(cert.pod.Phi), rtol=0, atol=1e-8 * np.abs(cert.KV).max())
    lam2, info2 = cert.force(q, c, m.contact)
    assert not info2["fallback"] and lam2 == pytest.approx(2.0, rel=1e-8)
    cs = [m.contact.locate(g.point_from_relative([x, 1.0, 0.3])) for x in (0.3, 0.6, 0.9)]
    np.testing.assert_allclose(cert.influence_table(cs, m.contact), np.stack([cert.influence(c, m.contact) for c in cs]),
                               rtol=1e-10)


def test_localizer_with_adjoint_influence_recovers_contact(finger):
    from src.rom.reduced_mechanics import ReducedModel
    from vfs.certified_rom import CertifiedInfluence
    from vfs.evaluation.unknown_contact import UnknownContactLocalizer

    m, cond, basis = finger
    rom = ReducedModel.from_condensation(cond, basis, m.contact)
    cert = CertifiedInfluence.build(m, basis, "adjoint")
    L = UnknownContactLocalizer.from_rom(rom, m.surface_face_ids("side_pos_y"), face_stride=1, r_loc=None, weight="none",
                                         influence=lambda c: cert.influence(c, m.contact))
    c = m.contact.locate(m.geometry.point_from_relative([0.8, 1.0, 0.5]))
    q = 1.7 * cert.influence(c, m.contact)
    loc = L.localize(q)
    # the search lattice (7 points per triangle edge) need not contain c itself: within one lattice spacing
    assert loc.magnitude == pytest.approx(1.7, rel=2e-3)
    assert np.linalg.norm(loc.contact.position - c.position) < 1e-3


# --------------------------------------------------------------------------- drone gripper finger
@pytest.fixture(scope="module")
def drone():
    from src.aero.gripper import build_finger

    return build_finger(0.005, element_size=0.003, nz=2, cache=False, full=True)


def test_face_displacements_exact_by_reciprocity(drone):
    from src.aero.gripper import face_displacements_exact

    fm, model, w = drone
    P = model.mesh.nodes
    rng = np.random.default_rng(0)
    f = np.zeros((len(P), 3))
    f[w > 0, 1] = -rng.random(int((w > 0).sum()))
    U = np.stack([model.fem.solve(_load(k, model, w, fm)).u for k in range(3)])
    q = face_displacements_exact(U, f)
    u = model.fem.solve(f.reshape(-1)).u
    B = np.stack([_load(k, model, w, fm).reshape(-1, 3) for k in range(3)])
    np.testing.assert_allclose(q, np.einsum("kni,ni->k", B, u), rtol=1e-8)


def _load(k, model, w, fm):
    P = model.mesh.nodes
    A, I2, xc = fm.info["face_area"], fm.info["face_I2"], fm.strip[2]
    f = np.zeros((len(P), 3))
    if k == 0:
        f[:, 1] = -w / A
    elif k == 1:
        f[:, 1] = -w * (P[:, 0] - xc) / I2
    else:
        f[:, 0] = w / A
    return f.reshape(-1)


def test_squeeze_bounds_are_rigorous_and_adaptive_meets_tolerance():
    from src.aero.gripper import SqueezeFoundation, squeeze_validation

    res = squeeze_validation({"tilt": SqueezeFoundation(2.85e4, alpha=np.deg2rad(1.0)),
                              "half": SqueezeFoundation(2.85e4, patch=(0.04, 0.07))},
                             element_size=0.003, nz=2, n_steps=4, log=lambda *_: None)
    for c in res["cases"].values():
        for r in c["rows"]:
            assert abs(r["N_rigid"] - r["N_fom"]) <= r["N_rigid_bound"] * (1 + 1e-9)
            assert abs(r["N_galerkin"] - r["N_fom"]) <= r["N_galerkin_bound"] * (1 + 1e-9)
            assert r["rigid_true_energy_error"] <= r["rigid_energy_bound"] * (1 + 1e-9)
            assert r["galerkin_true_energy_error"] <= r["galerkin_energy_bound"] * (1 + 1e-9)
            assert abs(r["N_adaptive"] - r["N_fom"]) <= 0.05 * r["N_fom"]
        assert c["n_fom_adaptive"] >= 1
