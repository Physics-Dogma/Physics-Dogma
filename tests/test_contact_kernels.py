"""The compiled contact kernel (Numba) gives the NumPy reference results of FaceContact, stick and slip."""

import copy

import numpy as np
import pytest

import src.nonlinear.face_contact as fcm
from src.grasp.fem_object import MESHES
from src.grasp.panda_pads import plane_face
from src.nonlinear.contact_kernels import HAVE_NUMBA
from src.nonlinear.mesher import make_object_mesh

pytestmark = pytest.mark.skipif(not HAVE_NUMBA, reason="Numba not installed")


def _contact():
    om = make_object_mesh("box", **MESHES["box"])
    X = om.nodes
    top = X[:, 2].max()
    # a finite pad with a rounded edge pressing on the top face (it turns a little during the step)
    # and the support plane under the bottom face, both with friction
    pad = plane_face([0.0, 0.0, top], [0.0, 0.0, -1.0], mu=0.4, name="pad", half=(0.006, 0.004), band=1e-3)
    table = plane_face([0.0, 0.0, X[:, 2].min()], [0.0, 0.0, 1.0], mu=0.6, name="table")
    c = fcm.FaceContact(X, om.contact_tris, [pad, table], eps_n=1e9, eps_t=1e8)
    th = 0.05
    Rz = np.array([[np.cos(th), -np.sin(th), 0.0], [np.sin(th), np.cos(th), 0.0], [0.0, 0.0, 1.0]])
    c.set_targets([pad.moved(pad.center + [3e-4, 0.0, -2e-4], Rz @ pad.R), table])
    # displacement: squeezed and sheared so that some points stick and some slip
    z = (X[c.node_ids, 2] - X[:, 2].mean()) / np.ptp(X[:, 2])
    u = np.zeros((c.n_local, 3))
    u[:, 2] = -4e-5 * z
    u[:, 0] = 2e-5 * np.sin(300.0 * X[c.node_ids, 0]) + 3e-5 * z
    return c, u


@pytest.mark.parametrize("selection", [False, True])
def test_kernel_matches_numpy(monkeypatch, selection):
    c, u = _contact()
    if selection:
        c.prepare(u, 2e-3)
    out = {}
    for flag in (False, True):
        monkeypatch.setattr(fcm, "HAVE_NUMBA", flag)
        cc = copy.deepcopy(c)
        fl, K, e = cc.evaluate_local(u, 0.5, True)
        info = cc.last_info
        cc.commit(u, 0.5)
        out[flag] = (fl, K.toarray(), e, info, cc.anchor, cc.state)
    a, b = out[False], out[True]
    assert sum(a[3]["n_slip"]) > 0 and sum(a[3]["n_active"]) > sum(a[3]["n_slip"])  # both regimes present
    np.testing.assert_allclose(b[0], a[0], rtol=0, atol=1e-10 * np.abs(a[0]).max())
    np.testing.assert_allclose(b[1], a[1], rtol=0, atol=1e-10 * np.abs(a[1]).max())
    assert b[2] == pytest.approx(a[2], rel=1e-10)
    assert b[3]["n_active"] == a[3]["n_active"] and b[3]["n_slip"] == a[3]["n_slip"]
    for x, y in zip(a[4], b[4]):
        np.testing.assert_allclose(y, x, rtol=0, atol=1e-12)
    for x, y in zip(a[5], b[5]):
        np.testing.assert_array_equal(y, x)


def _damped_contact(seed: int = 0):
    """The contact of :func:`_contact` with a damping history: a substep ``h``, committed gaps that give
    approaching, separating (some fast enough to clamp the normal pressure at zero) and resting points,
    onset speeds set on part of the points, spring vectors of the last commit, and the friction dashpot."""
    c, u = _contact()
    rng = np.random.default_rng(seed)
    h = 2e-4
    c.tangential_damping_time = 5e-4
    c.targets = [f.moved(f.center, f.R) for f in c.targets]
    for k, f in enumerate(c.targets):
        f.restitution = (0.3, 0.6)[k]
    xq = c._xq(u)
    F, Q = c.dA.shape
    for k in range(len(c.faces)):
        cc, R = c.pose(k, 0.5)
        g = (xq - cc) @ R[:, 2]
        rate = rng.choice([-0.5, -0.02, 0.0, 0.01, 0.3], size=(F, Q)) * rng.uniform(0.5, 1.5, (F, Q))
        c.gap0[k] = g + rate * h  # δ̇ = (gap0 - g) / h = rate
        c.vimp[k] = np.where(rng.random((F, Q)) < 0.5, rng.uniform(0.05, 0.5, (F, Q)), 0.0)
        s = rng.normal(scale=2e-6, size=(F, Q, 3))
        s[..., 2] = 0.0
        c.sprev[k] = s
    return c, u, h


def test_damped_kernel_matches_numpy(monkeypatch):
    """NumPy reference and compiled kernel with the Hunt-Crossley normal damping (incl. the clamped case)
    and the friction dashpot: forces, tangents, per-face info and the committed history."""
    c, u, h = _damped_contact()
    out = {}
    for flag in (False, True):
        monkeypatch.setattr(fcm, "HAVE_NUMBA", flag)
        cc = copy.deepcopy(c)
        fl, K, e = cc.evaluate_local(u, 0.5, True, h=h)
        info = cc.last_info
        cc.commit(u, 0.5, h=h)
        out[flag] = (fl, K.toarray(), e, info, cc)
    a, b = out[False], out[True]
    assert sum(a[3]["n_slip"]) > 0 and sum(a[3]["n_active"]) > sum(a[3]["n_slip"])  # both regimes present
    assert sum(a[3]["n_impact"]) > 0 and np.isfinite(min(a[3]["t_hit"]))
    np.testing.assert_allclose(b[0], a[0], rtol=0, atol=1e-10 * np.abs(a[0]).max())
    np.testing.assert_allclose(b[1], a[1], rtol=0, atol=1e-10 * np.abs(a[1]).max())
    assert b[2] == pytest.approx(a[2], rel=1e-10)
    for key in ("n_active", "n_slip", "n_impact"):
        assert b[3][key] == a[3][key]
    for key in ("k_n", "t_hit"):
        np.testing.assert_allclose(b[3][key], a[3][key], rtol=1e-12)
    ca, cb = a[4], b[4]
    for name in ("anchor", "gap0", "vimp", "sprev"):
        for x, y in zip(getattr(ca, name), getattr(cb, name)):
            np.testing.assert_allclose(y, x, rtol=0, atol=1e-12 * max(np.abs(x).max(), 1e-300))
    for x, y in zip(ca.state, cb.state):
        np.testing.assert_array_equal(y, x)


def test_fem_normal_traction_is_elastic_through_separation(monkeypatch):
    """Normal stress follows the elastic penalty on loading and unloading."""
    monkeypatch.setattr(fcm, "HAVE_NUMBA", False)
    c, u, h = _damped_contact()
    xq = c._xq(u)
    tau, _, g, state, _, w, _ = c._traction(xq, 0, 0.5, False, None, h)
    n = c.pose(0, 0.5)[1][:, 2]
    tn = tau @ n
    sep = (state > 0) & ((c.gap0[0] - g) / h < -0.2)
    assert sep.any()
    np.testing.assert_allclose(tn[sep], -c.eps_n[0] * g[sep] * w[sep], rtol=1e-12)
    assert (tn[state > 0] >= -1e-9 * np.abs(tn).max()).all()  # never pulling
    f0, K0, _ = copy.deepcopy(c).evaluate_local(u, 0.5, True)
    cu = copy.deepcopy(c)
    cu.tangential_damping_time = 0.0
    for f in cu.targets:
        f.restitution = 1.0
    f1, K1, _ = cu.evaluate_local(u, 0.5, True, h=h)
    np.testing.assert_allclose(f1, f0, rtol=0, atol=1e-12 * np.abs(f0).max())
    np.testing.assert_allclose(K1.toarray(), K0.toarray(), rtol=0, atol=1e-12 * np.abs(K0.toarray()).max())


def test_damped_tangent_finite_difference(monkeypatch):
    """The damped tangent (elastic pressure, tangential dashpot and slip) is the derivative
    of the force: central differences on a few local DOFs."""
    monkeypatch.setattr(fcm, "HAVE_NUMBA", False)
    c, u, h = _damped_contact(seed=1)
    for k in range(len(c.vimp)):  # onset speeds set (an unset one is a constant of the tangent, not of the force)
        c.vimp[k] = np.where(c.vimp[k] > 0.0, c.vimp[k], 0.2)
    _, K, _ = c.evaluate_local(u, 0.5, True, h=h)
    K = K.toarray()
    rng = np.random.default_rng(3)
    cols = rng.choice(np.flatnonzero(np.abs(K).sum(axis=0) > 0), 12, replace=False)
    du = 1e-12
    ref = 1e-3 * np.linalg.norm(K, axis=0).max()  # columns far smaller than this: round-off of the differences
    for j in cols:
        up, um = u.reshape(-1).copy(), u.reshape(-1).copy()
        up[j] += du
        um[j] -= du
        fp = c.evaluate_local(up, 0.5, False, h=h)[0]
        fm = c.evaluate_local(um, 0.5, False, h=h)[0]
        fd = (fp - fm) / (2 * du)
        assert np.linalg.norm(fd - K[:, j]) <= 1e-4 * max(np.linalg.norm(K[:, j]), ref)
