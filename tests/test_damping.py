"""Damping of the dynamic FEM objects on coarse meshes (seconds): contact damping tangent against finite
differences, free fall at exactly g, spin not damped by the stiffness-proportional damping, restitution
of the contact law and the known limit of soft balls, terminal velocity with air drag, a held object
kicked, and the native step against the Python one. Larger sweeps: ``scripts/mechanics/verify_damping.py``."""

import numpy as np
import pytest

import src.nonlinear.face_contact as fcm
from src.grasp import damping_scenes as ds
from src.grasp.fem_object import G
from src.grasp.panda_pads import plane_face
from src.nonlinear.mesher import make_object_mesh

HAS_E = ds.supports("restitution")
HAS_TAU = ds.supports("tangential_damping_time")
HAS_DRAG = ds.supports("drag_coefficient")
needs_contact_damping = pytest.mark.skipif(not HAS_E, reason="code without contact damping (RigidFace.restitution)")


# ------------------------------------------------------------------ contact kernel
def _contact(e_pad=0.3, e_table=0.5, tau=2e-3):
    om = make_object_mesh("box", **ds.COARSE_BOX)
    X = om.nodes
    pad = plane_face([0.0, 0.0, X[:, 2].max()], [0.0, 0.0, -1.0], mu=0.4, name="pad", half=(0.006, 0.004), band=1e-3)
    table = plane_face([0.0, 0.0, X[:, 2].min()], [0.0, 0.0, 1.0], mu=0.6, name="table")
    pad, table = ds.with_restitution(pad, e_pad), ds.with_restitution(table, e_table)
    c = fcm.FaceContact(X, om.contact_tris, [pad, table], eps_n=1e9, eps_t=1e8)
    c.tangential_damping_time = tau
    z = (X[c.node_ids, 2] - X[:, 2].mean()) / np.ptp(X[:, 2])
    u0 = np.zeros((c.n_local, 3))
    u0[:, 2] = 2e-5 * z  # top up into the pad, bottom down into the table
    u1 = u0.copy()
    u1[:, 2] += 2e-5 * z
    u1[:, 0] += 1e-5 * np.sin(300.0 * X[c.node_ids, 0]) + 3e-6 * z
    return c, u0, u1


@needs_contact_damping
@pytest.mark.skipif(not HAS_TAU, reason="code without the tangential dashpot")
@pytest.mark.parametrize("numba", [True, False])
def test_damped_contact_tangent_matches_finite_differences(numba, monkeypatch):
    if not numba:
        monkeypatch.setattr(fcm, "HAVE_NUMBA", False)
    elif not fcm.HAVE_NUMBA:
        pytest.skip("Numba not available")
    h = 1e-3
    c, u0, u1 = _contact()
    c.commit(u0, 1.0, h=h)
    f, K, _ = c.evaluate_local(u1, 1.0, tangent=True, h=h)
    f_el, _, _ = c.evaluate_local(u1, 1.0, tangent=False, h=None)
    assert np.abs(f - f_el).max() > 1e-3 * np.abs(f_el).max()  # the damping acts
    rng = np.random.default_rng(0)
    d = rng.standard_normal(u1.shape)
    eps = 1e-11
    fp, _, _ = c.evaluate_local(u1 + eps * d, 1.0, tangent=False, h=h)
    fm, _, _ = c.evaluate_local(u1 - eps * d, 1.0, tangent=False, h=h)
    fd = (fp - fm) / (2.0 * eps)
    Kd = K @ d.reshape(-1)
    assert np.linalg.norm(Kd - fd) <= 1e-5 * np.linalg.norm(fd)


@needs_contact_damping
@pytest.mark.parametrize("numba", [True, False])
@pytest.mark.parametrize("h", [1e-3, 1e-4], ids=["below_floor", "onset_above_floor"])
def test_contact_onset_tangent_matches_finite_differences(numba, h, monkeypatch):
    """Points out of contact at the commit (``vimp = 0``) that touch in the step: ``v_ref = max(g_dot, V_FLOOR)``. Above
    the floor (h = 0.1 ms: g_dot 0.6 m/s) ``p_d = c_hc p`` and the rate drops out of its derivative (the tangent was 26 %
    off there before 2026-11-15h)."""
    if not numba:
        monkeypatch.setattr(fcm, "HAVE_NUMBA", False)
    elif not fcm.HAVE_NUMBA:
        pytest.skip("Numba not available")
    om = make_object_mesh("box", **ds.COARSE_BOX)
    X = om.nodes
    top = X[:, 2].max()
    pad = ds.with_restitution(plane_face([0.0, 0.0, top], [0.0, 0.0, -1.0], mu=0.4, name="pad", half=(0.006, 0.004),
                                         band=1e-3), 0.5)
    c = fcm.FaceContact(X, om.contact_tris, [pad], eps_n=1e9, eps_t=1e8)
    c.tangential_damping_time = 2e-3
    up = (X[c.node_ids, 2] > top - 1e-9).astype(float)
    u0 = np.zeros((c.n_local, 3))
    u0[:, 2] = -3e-5 * up  # 30 um below the pad at the commit: no contact
    c.commit(u0, 1.0, h=h)
    u1 = u0.copy()
    u1[:, 2] += 6e-5 * up
    u1[:, 0] += 1e-6 * np.sin(300.0 * X[c.node_ids, 0])
    f, K, _ = c.evaluate_local(u1, 1.0, tangent=True, h=h)
    assert sum(c.last_info["n_active"]) > 0
    d = np.random.default_rng(0).standard_normal(u1.shape)
    eps = 1e-11
    fd = (c.evaluate_local(u1 + eps * d, 1.0, tangent=False, h=h)[0]
          - c.evaluate_local(u1 - eps * d, 1.0, tangent=False, h=h)[0]) / (2.0 * eps)
    assert np.linalg.norm(K @ d.reshape(-1) - fd) <= 1e-5 * np.linalg.norm(fd)


@needs_contact_damping
def test_no_damping_without_substep_or_with_e_one():
    """``h=None`` (quasi-static) and ``e >= 1, tau_T = 0`` give the elastic contact."""
    c, u0, u1 = _contact(e_pad=1.0, e_table=1.0, tau=0.0)
    c.commit(u0, 1.0, h=1e-3)
    f_h, _, _ = c.evaluate_local(u1, 1.0, tangent=False, h=1e-3)
    f_0, _, _ = c.evaluate_local(u1, 1.0, tangent=False, h=None)
    np.testing.assert_allclose(f_h, f_0, rtol=0, atol=1e-12 * np.abs(f_0).max())


# ------------------------------------------------------------------ whole objects
def test_free_fall_is_g():
    r = ds.run_freefall("rubber-linear", n=5)
    assert abs(r["accel"] / G - 1.0) < 1e-6, r


def test_spin_not_damped_by_stiffness_damping():
    """Nonlinear rubber box spinning at 20 rad/s, alpha 0: the default beta = dt/2 keeps the spin as
    well as beta = 0 (backward Euler alone damps it somewhat at dt = 10 ms)."""
    on = ds.run_flight("rubber", alpha=0.0, t_end=0.1)
    off = ds.run_flight("rubber", alpha=0.0, t_end=0.1, obj_kw={"beta": 0.0})
    assert on["spin_kept"] > 0.9, on["spin_kept"]
    assert on["spin_kept"] >= off["spin_kept"] - 0.02, (on["spin_kept"], off["spin_kept"])


def test_flight_without_alpha_loses_only_integrator_energy():
    r = ds.run_flight("rubber-linear", alpha=0.0, t_end=0.2)
    assert abs(r["trans_E_loss_frac"] - r["be_gravity_loss_expected"]) < 0.1 * r["be_gravity_loss_expected"] + 1e-3


@needs_contact_damping
@pytest.mark.parametrize("material, kwargs", [
    ("stiff-linear", {"support_factor": 1e-4}), ("rubber-linear", {})])
def test_fem_drop_ignores_legacy_face_restitution(material, kwargs):
    def drop(e):
        return ds.run_drop(material, e, 0.5, 0.01, gravity=False, obj_kw=kwargs)
    lo, hi = drop(.3), drop(.8)
    assert lo["bounced"] and hi["bounced"]
    assert lo["e_eff"] == pytest.approx(hi["e_eff"], abs=1e-12)


@pytest.mark.skipif(not HAS_DRAG, reason="code without air drag")
def test_terminal_velocity():
    r = ds.run_drag("rubber-linear", 10.0, dt=0.01)
    assert abs(r["rel_err"]) < 0.01, (r["v_end"], r["v_t"])


@needs_contact_damping
def test_held_object_kicked_stays_held():
    r = ds.run_sway("rubber-linear", alpha=0.0, e=0.5, tau_T=3e-3 if HAS_TAU else None, kick="rotational",
                    t_after=0.2, t_kick=0.1)
    assert r["held"] and r["failed"] is None, r
    assert abs(r["record"]["F_sup"][-1]) == 0.0
    assert r["t_decay_10"] < 0.2
    assert r["newton_per_substep_max"] <= 25  # the kick may start impact substeps


# ------------------------------------------------------------------ native step
@needs_contact_damping
def test_native_drop_matches_python(monkeypatch):
    from src.native_fem import AVAILABLE

    if not AVAILABLE:
        pytest.skip("native FEM module not built")
    out = {}
    for mode in ("0", "1"):
        monkeypatch.setenv("FEM_NATIVE", mode)
        out[mode] = ds.run_drop("stiff-linear", 0.5, 0.5, 0.01, gravity=False, obj_kw={"support_factor": 1e-4})
    assert out["0"]["bounced"] and out["1"]["bounced"]
    assert abs(out["0"]["e_eff"] - out["1"]["e_eff"]) < 1e-6, (out["0"]["e_eff"], out["1"]["e_eff"])
    np.testing.assert_allclose(out["1"]["record"]["z"], out["0"]["record"]["z"], rtol=0, atol=1e-9)
