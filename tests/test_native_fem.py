"""The native (C++) FEM step gives the Python reference results: contact kernel, element kernels and
assembly, the factorised operator with its low-rank contact correction, and whole grasp runs of the
reduced and full dynamic models (skipped without the compiled module, scripts/build/build_fem_native.py)."""

import copy

import numpy as np
import pytest
import scipy.sparse as sp

from src.native_fem import AVAILABLE

pytestmark = pytest.mark.skipif(not AVAILABLE, reason="native FEM module not built (scripts/build/build_fem_native.py)")

if AVAILABLE:
    import src.nonlinear.face_contact as fcm
    from src.fem.material import LinearElasticMaterial
    from src.grasp.fem_dynamic import DynamicFEMObject, FactorizedLowRank
    from src.grasp.fem_object import MESHES
    from src.grasp.object_grasp import GraspSettings, ObjectGraspSim
    from src.grasp.panda_pads import plane_face
    from src.grasp import damping_scenes as ds
    from src.native_fem import native
    from src.native_fem.accelerate import accelerator
    from src.native_fem.contact import NativeFaceContact
    from src.native_fem.solid import NativeSolid
    from src.nonlinear.contact_kernels import HAVE_NUMBA
    from src.nonlinear.hyperelastic import FOAM, RUBBER
    from src.nonlinear.mesher import make_object_mesh
    from src.nonlinear.solid import HyperelasticSolid, InvertedElementError

COARSE_BOX = {"size": [0.030, 0.024, 0.020], "n": [4, 3, 3]}


# ------------------------------------------------------------------ contact
def _contact(rotate: bool = True):
    om = make_object_mesh("box", **MESHES["box"])
    X = om.nodes
    top = X[:, 2].max()
    pad = plane_face([0.0, 0.0, top], [0.0, 0.0, -1.0], mu=0.4, name="pad", half=(0.006, 0.004), band=1e-3)
    table = plane_face([0.0, 0.0, X[:, 2].min()], [0.0, 0.0, 1.0], mu=0.6, name="table")
    c = fcm.FaceContact(X, om.contact_tris, [pad, table], eps_n=1e9, eps_t=1e8)
    th = 0.05 if rotate else 0.0
    Rz = np.array([[np.cos(th), -np.sin(th), 0.0], [np.sin(th), np.cos(th), 0.0], [0.0, 0.0, 1.0]])
    c.set_targets([pad.moved(pad.center + [3e-4, 0.0, -2e-4], Rz @ pad.R), table])
    z = (X[c.node_ids, 2] - X[:, 2].mean()) / np.ptp(X[:, 2])
    u = np.zeros((c.n_local, 3))
    u[:, 2] = -4e-5 * z
    u[:, 0] = 2e-5 * np.sin(300.0 * X[c.node_ids, 0]) + 3e-5 * z
    return c, u


@pytest.mark.skipif(not AVAILABLE or not HAVE_NUMBA, reason="needs Numba for the compiled reference path")
@pytest.mark.parametrize("selection", [False, True])
def test_contact_matches_reference(selection):
    c, u = _contact()
    if selection:
        c.prepare(u, 2e-3)
    ref = copy.deepcopy(c)
    nat = NativeFaceContact.from_contact(copy.deepcopy(c))
    if selection:
        nat.prepare(u, 2e-3)
        np.testing.assert_array_equal(nat.sel, ref.sel)
    for t in (0.0, 0.5, 1.0):
        a, b = ref.evaluate_local(u, t, True), nat.evaluate_local(u, t, True)
        np.testing.assert_allclose(b[0], a[0], rtol=0, atol=1e-12 * np.abs(a[0]).max())
        assert abs(b[1] - a[1]).max() <= 1e-12 * abs(a[1]).max()
        assert b[2] == pytest.approx(a[2], rel=1e-12)
        for key in ("n_active", "n_slip"):
            assert nat.last_info[key] == ref.last_info[key]
        for x, y in zip(ref.last_info["force"], nat.last_info["force"]):
            np.testing.assert_allclose(y, x, rtol=0, atol=1e-12 * max(np.abs(x).max(), 1e-300))
    assert sum(ref.last_info["n_slip"]) > 0
    ab, bb = ref.evaluate_local(u, 0.5, True, blocks=True)[1], nat.evaluate_local(u, 0.5, True, blocks=True)[1]
    np.testing.assert_array_equal(bb[0], ab[0])
    np.testing.assert_allclose(bb[1], ab[1], rtol=0, atol=1e-12 * np.abs(ab[1]).max())
    ref.commit(u, 0.5)
    nat.commit(u, 0.5)
    for x, y in zip(ref.anchor, nat.anchor):
        np.testing.assert_allclose(y, x, rtol=0, atol=1e-14)
    for x, y in zip(ref.state, nat.state):
        np.testing.assert_array_equal(y, x)
    for f0, f1 in zip(ref.faces, nat.faces):  # interpolated pose of the turning pad (scipy conventions)
        np.testing.assert_allclose(f1.center, f0.center, rtol=0, atol=1e-15)
        np.testing.assert_allclose(f1.R, f0.R, rtol=0, atol=1e-15)
    if selection:
        np.testing.assert_array_equal(nat.sel, ref.sel)
        assert nat.missed == ref.missed


def test_native_contact_copy_and_switch(monkeypatch):
    import pickle

    c, u = _contact()
    nat = NativeFaceContact.from_contact(_damp(c, u, 0.3, 2e-3, None))
    for twin in (copy.deepcopy(nat), pickle.loads(pickle.dumps(nat))):  # the native surface is rebuilt
        for name in ("gap0", "vimp", "sprev"):  # with the damping history
            for x, y in zip(getattr(nat, name), getattr(twin, name)):
                np.testing.assert_array_equal(y, x)
        np.testing.assert_array_equal(twin.evaluate_local(u, 0.5, False, h=1e-3)[0],
                                      nat.evaluate_local(u, 0.5, False, h=1e-3)[0])
    snap = nat.snapshot()
    nat.commit(u, 0.5, h=1e-3)
    nat.restore(snap)
    for name in ("gap0", "vimp", "sprev"):
        for x, y in zip(snap[name], getattr(nat, name)):
            np.testing.assert_array_equal(y, x)
    np.testing.assert_array_equal(nat.evaluate_local(u, 0.5, False, h=1e-3)[0],
                                  twin.evaluate_local(u, 0.5, False, h=1e-3)[0])
    from src.native_fem import enabled

    monkeypatch.setenv("FEM_NATIVE", "0")
    assert not enabled()
    monkeypatch.setenv("FEM_NATIVE", "1")
    assert enabled()


def _damp(c, u, e: float, tau: float, vimp_set, h: float = 1e-3, seed: int = 0):
    """Damping parameters and history on the contact ``c`` of :func:`_contact`: restitution ``e`` of every
    face, ``tau_T``, committed gaps such that the points approach or recede at -0.01 to 0.05 m/s, onset
    speeds on all points (``vimp_set`` True), none (False) or on half of them (None), a tangential spring."""
    for f in c.targets:
        f.restitution = e
    c.tangential_damping_time = tau
    rng = np.random.default_rng(seed)
    F, Q = c.dA.shape
    xq = c._xq(np.asarray(u, float).reshape(-1, 3))
    for k in range(len(c.faces)):
        cc, R = c.pose(k, 0.0)
        g = (xq - cc) @ R[:, 2]
        c.gap0[k] = g + h * rng.uniform(-0.01, 0.05, g.shape)
        v = rng.uniform(0.01, 0.1, (F, Q))
        if vimp_set is None:
            v[rng.random((F, Q)) < 0.5] = 0.0
        c.vimp[k] = v if vimp_set or vimp_set is None else np.zeros((F, Q))
        sp = 1e-6 * rng.standard_normal((F, Q, 3))
        sp[..., 2] = 0.0
        c.sprev[k] = sp
    return c


def _damped_native(e: float, tau: float, vimp_set, h: float = 1e-3, seed: int = 0):
    c, u = _contact()
    return NativeFaceContact.from_contact(_damp(c, u, e, tau, vimp_set, h, seed)), u


@pytest.mark.skipif(not AVAILABLE or not HAVE_NUMBA, reason="needs Numba for the compiled reference path")
@pytest.mark.parametrize("selection", [False, True])
@pytest.mark.parametrize("e,tau", [(0.3, 2e-3), (0.05, 5e-3)])
def test_damped_contact_matches_reference(selection, e, tau):
    """Contact with damping (substep h): force, tangent, impact data and the commit of the history
    (anchors, states, gap0, vimp, sprev) equal the Python reference, for stick, slip, onset points and
    clamped normal damping (e = 0.05)."""
    h = 1e-3
    c, u = _contact()
    _damp(c, u, e, tau, None, h)
    if selection:
        c.prepare(u, 2e-3)
    ref = copy.deepcopy(c)
    nat = NativeFaceContact.from_contact(copy.deepcopy(c))
    if selection:
        nat.prepare(u, 2e-3)
    for t in (0.0, 0.5, 1.0):
        a, b = ref.evaluate_local(u, t, True, h=h), nat.evaluate_local(u, t, True, h=h)
        np.testing.assert_allclose(b[0], a[0], rtol=0, atol=1e-12 * np.abs(a[0]).max())
        assert abs(b[1] - a[1]).max() <= 1e-12 * abs(a[1]).max()
        assert b[2] == pytest.approx(a[2], rel=1e-12)
        for key in ("n_active", "n_slip", "n_impact"):
            assert nat.last_info[key] == ref.last_info[key]
        np.testing.assert_allclose(nat.last_info["k_n"], ref.last_info["k_n"], rtol=1e-13)
        np.testing.assert_allclose(nat.last_info["t_hit"], ref.last_info["t_hit"], rtol=1e-12)
        for x, y in zip(ref.last_info["force"], nat.last_info["force"]):
            np.testing.assert_allclose(y, x, rtol=0, atol=1e-12 * max(np.abs(x).max(), 1e-300))
    assert sum(ref.last_info["n_slip"]) > 0 and sum(ref.last_info["n_impact"]) > 0
    assert np.isfinite(ref.last_info["t_hit"]).any()
    ref.commit(u, 0.5, h=h)
    nat.commit(u, 0.5, h=h)
    for name in ("anchor", "gap0", "vimp", "sprev"):
        for x, y in zip(getattr(ref, name), getattr(nat, name)):
            # The committed spring is the difference of coordinates at mesh scale.
            coord_roundoff = np.finfo(float).eps * np.max(np.abs(c.X)) if name == "sprev" else 0.
            np.testing.assert_allclose(y, x, rtol=0, atol=coord_roundoff + 1e-14 * np.abs(x).max())
    for x, y in zip(ref.state, nat.state):
        np.testing.assert_array_equal(y, x)
    assert ((ref.vimp[0] > 0) & (c.vimp[0] == 0)).any()  # onset points got their speed
    if selection:
        np.testing.assert_array_equal(nat.sel, ref.sel)
        assert nat.missed == ref.missed
    # quasi-static commit (h None): newly active points get V_FLOOR, as the reference
    c2, u2 = _contact()
    _damp(c2, u2, e, tau, False, h)
    r2, n2 = copy.deepcopy(c2), NativeFaceContact.from_contact(copy.deepcopy(c2))
    r2.commit(u2, 1.0)
    n2.commit(u2, 1.0)
    for name in ("gap0", "vimp", "sprev"):
        for x, y in zip(getattr(r2, name), getattr(n2, name)):
            np.testing.assert_allclose(y, x, rtol=0, atol=1e-14 * max(np.abs(x).max(), 1e-300))


@pytest.mark.parametrize("use_native", [False, True])
@pytest.mark.parametrize("tau", [0.0, 2e-3, 1e-2])
def test_damped_slip_commit_is_the_backward_euler_return(use_native, tau):
    """Commit of a slipping point with the friction dashpot (spring || dashpot, in series with the Coulomb slider):
    the committed spring s' satisfies eps_T ((1 + b) s' - b s_prev) = -t_T (b = tau_T / h, the element force equals
    the cone traction of the commit evaluation), the slider moves along that force (dissipation >= 0), sticking
    anchors stay; without damping s' = -t_T / eps_T. Python reference and native commit."""
    h = 1e-3
    c, u = _contact()
    _damp(c, u, 0.3, tau, None, h)
    ref = copy.deepcopy(c)
    xq = ref._xq(np.asarray(u, float).reshape(-1, 3))
    pre = []
    for k in range(len(ref.faces)):
        _, _, _, state, tT, _, _ = ref._traction(xq, k, 1.0, False, None, h)
        pre.append((ref.pose(k, 1.0)[1], state, tT, c.anchor[k].copy(), c.sprev[k].copy()))
    if use_native:
        c = NativeFaceContact.from_contact(c)
    c.commit(u, 1.0, h=h)
    b = tau / h
    n_slip, n_pos = 0, 0
    for k, (R, state, tT, a0, sp0) in enumerate(pre):
        act, sl, st = state > 0, state == 2, state == 1
        if not act.any():
            continue
        n_slip += int(sl.sum())
        F = -(tT @ R)[..., :2]                                   # element (slider) force, face coordinates
        Fbe = c.eps_t[k] * ((1.0 + b) * c.sprev[k] - b * sp0)[..., :2]
        np.testing.assert_allclose(Fbe[act], F[act], rtol=0, atol=1e-10 * np.abs(F[act]).max())
        da = (c.anchor[k] - a0)[..., :2]
        D = np.einsum("...i,...i->...", F, da)[sl]
        scale = (np.linalg.norm(F, axis=-1) * np.linalg.norm(da, axis=-1))[sl]
        assert (D >= -1e-10 * scale).all()
        n_pos += int((D > 0).sum())
        np.testing.assert_array_equal(c.anchor[k][st], a0[st])
    assert n_slip > 0 and n_pos > 0


@pytest.mark.parametrize("e,tau", [(0.5, 0.0), (0.3, 2e-3), (1.0, 5e-3), (0.05, 2e-3)])
def test_native_damped_contact_tangent(e, tau):
    """The tangent of the damped contact (Hunt-Crossley normal pressure with its clamp, dashpot on the
    stick spring, slip on the damped cone) is the derivative of the force (central differences)."""
    h = 1e-3
    nat, u = _damped_native(e, tau, True, h)
    t = 0.5
    _, K, _ = nat.evaluate_local(u, t, True, h=h)
    assert sum(nat.last_info["n_slip"]) > 0
    K = K.toarray()
    cols = np.flatnonzero(np.abs(K).sum(axis=0) > 0)
    d = 1e-10
    for j in cols:
        up, um = u.reshape(-1).copy(), u.reshape(-1).copy()
        up[j] += d
        um[j] -= d
        fd = (nat.evaluate_local(up.reshape(-1, 3), t, False, h=h)[0]
              - nat.evaluate_local(um.reshape(-1, 3), t, False, h=h)[0]) / (2 * d)
        assert np.abs(fd - K[:, j]).max() <= 1e-6 * np.abs(K).max()
    # no damping without h, and none with e >= 1, tau_T = 0: the undamped force
    f0 = nat.evaluate_local(u, t, False)[0]
    for f in nat.targets:
        f.restitution = 1.0
    nat.tangential_damping_time = 0.0
    np.testing.assert_array_equal(nat.evaluate_local(u, t, False, h=h)[0], f0)


def test_native_damped_commit_history():
    """Commit with h: gap0 of every point, onset speed of the newly active points (kept while active),
    face-local spring after the anchor update (stick: unchanged anchor, slip: on the damped cone)."""
    h = 1e-3
    nat, u = _damped_native(0.3, 2e-3, False, h)
    t = 0.5
    nat.vimp[0][:3] = 0.02  # three faces already in contact before
    v_old = [v.copy() for v in nat.vimp]
    nat.evaluate_local(u, t, False, h=h)
    xq = nat._xq(u)
    c_t, R_t = nat.pose(0, t)
    g = (xq - c_t) @ R_t[:, 2]
    rate = (nat.gap0[0] - g) / h
    _, Kb, _ = nat.evaluate_local(u, t, True, h=h)
    nat.commit(u, t, h=h)
    st = nat.state[0]
    act = st > 0
    assert act.any() and (st == 2).any()
    np.testing.assert_allclose(nat.gap0[0], g, rtol=0, atol=1e-15)
    new = act & (v_old[0] == 0.0)
    np.testing.assert_array_equal(nat.vimp[0][new], np.maximum(rate[new], fcm.V_FLOOR))
    np.testing.assert_array_equal(nat.vimp[0][act & ~new], v_old[0][act & ~new])
    assert np.all(nat.vimp[0][~act] == 0.0) and np.all(nat.sprev[0][~act] == 0.0)
    a = c_t + nat.anchor[0] @ R_t.T
    n = R_t[:, 2]
    s = (xq - a) - ((xq - a) @ n)[..., None] * n
    np.testing.assert_allclose(nat.sprev[0][act], (s @ R_t)[act], rtol=0, atol=1e-12 * np.abs(s).max())
    slip = st == 2
    # slipping points: the spring sits on the cone, |eps_T s| = mu (p + p_d) w <= its trial value
    assert np.all(np.linalg.norm(nat.eps_t[0] * s[slip], axis=1) > 0.0)


# ------------------------------------------------------------------ elements
@pytest.mark.parametrize("material,formulation", [(RUBBER if AVAILABLE else None, "mean_dilatation"),
                                                  (FOAM if AVAILABLE else None, "displacement"),
                                                  ("decoupled", "mean_dilatation"), ("decoupled", "displacement")])
def test_element_kernels_and_assembly(material, formulation):
    if material == "decoupled":
        material = RUBBER.with_form("decoupled")
    om = make_object_mesh("box", **COARSE_BOX)
    s = HyperelasticSolid(om.nodes, om.tets, material, formulation)
    ns = NativeSolid(s)
    rng = np.random.default_rng(0)
    u = 2e-5 * rng.standard_normal(s.n_dof) + 0.05 * (om.nodes * [1.0, -0.5, 0.3]).reshape(-1)
    Ep, fp, Kp = s.assemble(u)
    En, fn, Kn = ns.assemble(u)
    assert En == pytest.approx(Ep, rel=1e-12)
    np.testing.assert_allclose(fn, fp, rtol=0, atol=1e-12 * np.abs(fp).max())
    assert np.array_equal(Kn.indptr, Kp.indptr) and np.array_equal(Kn.indices, Kp.indices)
    np.testing.assert_allclose(Kn.data, Kp.data, rtol=0, atol=1e-12 * np.abs(Kp.data).max())
    E = np.array([0, 3, 7, s.n_elements - 1])
    for a, b in zip(s.element_contributions(u, elements=E), ns.element_contributions(u, elements=E)):
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-12 * np.abs(a).max())
    bad = u.copy()
    bad[s.dofs[0, :3]] += 1.0  # turn one element inside out
    with pytest.raises(InvertedElementError):
        ns.assemble(bad)


def test_low_rank_operator_matches_reference():
    om = make_object_mesh("box", **COARSE_BOX)
    s = HyperelasticSolid(om.nodes, om.tets, RUBBER, "mean_dilatation")
    _, _, K = s.assemble(np.zeros(s.n_dof))
    n = s.n_dof
    m = np.full(n, 1e-4)
    A = (sp.diags(1e4 * m) + 1.5 * K).tocsr()
    A.sort_indices()
    rng = np.random.default_rng(1)
    cand = np.arange(0, n, 2)
    ref = FactorizedLowRank(A, cand)
    nat = native.LowRankOperator(A.data, A.indices.astype(np.int32), A.indptr.astype(np.int32), n, cand.astype(np.int64))
    b = rng.standard_normal(n)
    x0 = ref.lu.solve(b)
    np.testing.assert_allclose(nat.solve(b), x0, rtol=0, atol=1e-10 * np.abs(x0).max())
    S = np.sort(rng.choice(cand, 40, replace=False))
    Ms = 0.3 * float(K.diagonal().mean()) * rng.standard_normal((S.size, S.size))  # unsymmetric (friction)
    Kc = sp.csr_matrix((Ms.reshape(-1), (np.repeat(S, S.size), np.tile(S, S.size))), shape=(n, n))
    x = ref.solve(b, Kc)
    np.testing.assert_allclose(nat.solve(b, S.astype(np.int64), Ms), x, rtol=0, atol=1e-9 * np.abs(x).max())
    B = rng.standard_normal((n, 5))
    np.testing.assert_allclose(nat.solve_block(B), ref.lu.solve(B), rtol=0, atol=1e-10 * np.abs(B).max())
    # indefinite operator (a stiff tangent under compression): supernodal LDL^T without pivoting
    Ai = (A - 0.3 * np.median(A.diagonal()) * sp.eye(n)).tocsr()
    Ai.sort_indices()
    nat_i = native.LowRankOperator(Ai.data, Ai.indices.astype(np.int32), Ai.indptr.astype(np.int32), n,
                                   cand.astype(np.int64))
    assert nat_i.indefinite
    xi = nat_i.solve(b)
    assert np.linalg.norm(Ai @ xi - b) <= 1e-9 * np.linalg.norm(b)


# ------------------------------------------------------------------ whole grasp runs
def _settings():
    return GraspSettings(force_target=1.5, idle_s=0.02, approach_s=0.3, hold_s=0.1, lift_height=0.002,
                         lift_speed=0.02, settle_s=0.05)


def _lockstep(make, n_after_contact: int = 15, max_steps: int = 400):
    """Python and native runs side by side: largest state difference (relative to the largest state of the
    run so far) and largest grip force difference [N]."""
    sims = []
    for use_native in (False, True):
        sim = ObjectGraspSim(make(), _settings())
        if use_native:
            acc = accelerator(sim.physics)
            assert acc is not None
            sim.physics.step = acc.step
        sims.append(sim)
    p0, p1 = sims[0].physics, sims[1].physics
    dz = dgrip = zmax = 0.0
    after = steps = 0
    while not sims[0].done and after < n_after_contact and steps < max_steps:
        for s in sims:
            s.step()
        steps += 1
        if sims[0].grip_force() > 0.0:
            after += 1
        zmax = max(zmax, float(np.abs(p0.z).max()))  # scale: the largest state reached so far
        dz = max(dz, float(np.abs(p0.z - p1.z).max()) / zmax)
        dgrip = max(dgrip, abs(sims[0].grip_force() - sims[1].grip_force()))
        assert sims[0].phase == sims[1].phase
    assert after > 0, "the pads never touched the object"
    return dz, dgrip, sims


def test_reduced_linear_step_matches_python(tmp_path, monkeypatch):
    import src.grasp.fem_dynamic as fd

    monkeypatch.setattr(fd, "ROM_BASIS_DIR", tmp_path)  # the CMS-POD basis of the coarse box is built there
    mat = LinearElasticMaterial(1.0e6, 0.45, 1100.0, "rubber")
    dz, dgrip, sims = _lockstep(lambda: DynamicFEMObject("box", mat, rom=8, n_fixed=4, mesh=COARSE_BOX))
    assert sims[1].physics.reduced
    # This coarse model is sensitive to round-off: contact points that change between stick and slip, or
    # enter contact, exactly at the threshold. Python against itself with Kr perturbed by one ulp
    # differs by dz 1.2e-6 and 1e-5 N in the grip, so the bound is the solver tolerance, not round-off.
    assert dz < 5e-5 and dgrip < 5e-4 * max(sims[0].grip_force(), 1.0)
    assert sims[1].physics.dyn_stats["steps"] == sims[0].physics.dyn_stats["steps"]


@pytest.mark.parametrize("model", ["linear", "nonlinear"])
def test_full_step_matches_python(model):
    mat = LinearElasticMaterial(1.0e6, 0.45, 1100.0, "rubber") if model == "linear" else RUBBER
    dz, dgrip, sims = _lockstep(lambda: DynamicFEMObject("box", mat, model=model, mesh=COARSE_BOX))
    assert not sims[1].physics.reduced
    assert dz < 1e-6 and dgrip < 1e-6 * max(sims[0].grip_force(), 1.0)
    assert sims[1].physics.dyn_stats["steps"] == sims[0].physics.dyn_stats["steps"]


def test_reduced_nonlinear_step_matches_python():
    from src.grasp.fem_object import rom_paths

    pb, pj = rom_paths("nonlinear", "sphere", "silicone")
    if not (pb.exists() and pj.exists()):
        pytest.skip("stored nonlinear sphere ROM not available")
    from src.nonlinear.hyperelastic import SILICONE

    dz, dgrip, sims = _lockstep(lambda: DynamicFEMObject("sphere", SILICONE, model="nonlinear", rom="auto"),
                                n_after_contact=30)
    assert dz < 1e-8 and dgrip < 1e-8
    p0, p1 = sims[0].physics, sims[1].physics
    assert p1.dyn_stats["newton"] == p0.dyn_stats["newton"]


# ------------------------------------------------------------------ damping, impacts (generalized-alpha substeps)
def _drop_lockstep(material, *, rom=None, e=0.5, tau=2e-3, v=0.5, omega=(0.0, 4.0, 0.0), steps=8, obj_kw=None,
                   gap=2e-4):
    """A coarse box dropped tilted-spinning on the table (impact substeps with generalized-alpha, contact
    damping, stick and slip), Python and native side by side: largest relative differences of the state,
    velocity and acceleration, and the per-step counters of both."""
    objs, sups = [], []
    for use_native in (False, True):
        sup = ds.support_face(0.0, 0.5, e)
        sups.append(sup)
        obj = ds.make_object("box", material, mesh=COARSE_BOX, support=sup, rom=rom, tau_T=tau, **(obj_kw or {}))
        if use_native:
            assert obj._native is not None
        else:
            obj._native = None
        n = sup.normal
        g0 = float(((obj.contact.Xq - sup.center) @ n).min())
        ds.set_rigid_state(obj, (gap - g0) * n, -v * n, omega)
        objs.append(obj)
    p0, p1 = objs
    dz = dv = da = 0.0
    zmax = vmax = amax = 0.0
    for _ in range(steps):
        for o, sup in zip(objs, sups):
            o.step([], sup)
        v0_, v1_ = (p0.vr, p1.vr) if p0.reduced else (p0.v, p1.v)
        a0_, a1_ = (p0.ar, p1.ar) if p0.reduced else (p0.a, p1.a)
        zmax, vmax = max(zmax, np.abs(p0.z).max()), max(vmax, np.abs(v0_).max())
        amax = max(amax, np.abs(a0_).max())
        dz = max(dz, np.abs(p0.z - p1.z).max() / zmax)
        dv = max(dv, np.abs(v0_ - v1_).max() / vmax)
        da = max(da, np.abs(a0_ - a1_).max() / max(amax, 1e-300))
        assert p0._in_impact == p1._in_impact and p0._h_cap == p1._h_cap and p0._h_ref == p1._h_ref
        for key in ("substeps", "impact_cuts", "impact_substeps"):
            assert p0.dyn_stats[key] == p1.dyn_stats[key], key
    for x, y in zip(p0.contact.vimp, p1.contact.vimp):
        np.testing.assert_allclose(y, x, rtol=1e-6, atol=1e-12)
    return dz, dv, da, p0


@pytest.mark.parametrize("material,e", [("rubber-linear", 0.5), ("rubber-linear", 0.05), ("rubber", 0.5)])
def test_full_drop_matches_python(material, e):
    # rubber 0.5 (nonlinear) ran into a cycle of the impact control before 2026-11-15i (a 9.98 ms substep rejected
    # for an impact, the 19.5 us repeat without contact, the remainder again, 30 times, then the under-resolved
    # substep accepted), entered or not depending on round-off (a Newton solve ending at its iteration limit); fixed
    # in the impact control (docs/DETAILS.md).
    from src.grasp.fem_object import SolverOptions
    dz, dv, da, p = _drop_lockstep(material, e=e, obj_kw={"options": SolverOptions(rtol=1e-9)})
    assert p.dyn_stats["impact_substeps"] > 0 and p.dyn_stats["impact_cuts"] > 0
    assert dz < 1e-8 and dv < 1e-7 and da < 1e-6, (dz, dv, da)


def test_reduced_drop_matches_python(tmp_path, monkeypatch):
    import src.grasp.fem_dynamic as fd

    monkeypatch.setattr(fd, "ROM_BASIS_DIR", tmp_path)
    dz, dv, da, p = _drop_lockstep("rubber-linear", rom=8, obj_kw={"drag_coefficient": 1.0})
    assert p.reduced and p.dyn_stats["impact_substeps"] > 0
    assert dz < 1e-8 and dv < 1e-7 and da < 1e-6, (dz, dv, da)


def test_full_nonlinear_spin_matches_python():
    """Free flight of a spinning nonlinear box (20 rad/s): the rigid predictor of the increment and the frozen
    projection P^T K0 P of the stiffness-proportional damping, C++ against Python; the spin is kept."""
    dz, dv, da, p = _drop_lockstep("rubber", v=-2.0, omega=(3.0, 0.0, 20.0), steps=10, gap=5e-3)
    assert p.dyn_stats["impact_substeps"] == 0 and p._D_prev is not None
    assert dz < 1e-8 and dv < 1e-7 and da < 1e-6, (dz, dv, da)
    k = ds.kinematics(p)
    assert np.linalg.norm(k["omega"]) > 0.85 * np.hypot(3.0, 20.0)


def _plan_drop(use_native: bool):
    """The coarse rubber box of the drop test, run to its first impact step (the free step takes impact substeps)."""
    sup = ds.support_face(0.0, 0.5, 0.5)
    obj = ds.make_object("box", "rubber-linear", mesh=COARSE_BOX, support=sup, tau_T=2e-3)
    if not use_native:
        obj._native = None
    n = sup.normal
    g0 = float(((obj.contact.Xq - sup.center) @ n).min())
    ds.set_rigid_state(obj, (2e-4 - g0) * n, -0.5 * n, (0.0, 4.0, 0.0))
    return obj, sup


@pytest.mark.parametrize("use_native", [False, True])
def test_frozen_substep_plan(use_native):
    """Substep plan of a step (DynamicFEMObject.substep_plan, SubstepPlan in cpp/fem): (1) the free step records the
    plan it took, and following that plan reproduces the step bit for bit with no refinement; (2) a plan coarser than
    the impact needs (one backward-Euler substep over an impact) is refined in the step (the under-resolved substep
    is rejected and split, the impact integrator switched on), never accepted as given; (3) Python and native refine
    alike."""
    from src.grasp import fem_coupling as FC

    if use_native and not AVAILABLE:
        pytest.skip("native module not built")
    obj, sup = _plan_drop(use_native)
    for _ in range(40):   # to the first step that needs impact substeps
        pre = FC.snapshot(obj)
        obj.substep_plan = None
        obj.step([], sup)
        if len(obj.last_plan[0]) > 1:
            break
    else:
        pytest.fail("no impact step")
    z_free = obj.z.copy()
    plan = obj.last_plan
    assert abs(plan[0].sum() - 1.0) < 1e-12 and plan[1].any()   # impact substeps with generalized-alpha
    # (1) the same plan, frozen: the same step, no refinement
    FC.restore(obj, pre)
    s0 = obj.dyn_stats.get("plan_splits", 0)
    obj.substep_plan = plan
    obj.step([], sup)
    assert np.array_equal(obj.z, z_free)
    assert obj.dyn_stats["plan_splits"] == s0
    np.testing.assert_array_equal(obj.last_plan[0], plan[0])
    # (2) one backward-Euler substep frozen over the impact: refined, as fine as the impact control asks
    FC.restore(obj, pre)
    obj.substep_plan = (np.array([1.0]), np.array([0.0]))
    obj.step([], sup)
    obj.substep_plan = None
    refined = obj.last_plan
    assert obj.dyn_stats["plan_splits"] > s0
    assert len(refined[0]) > 1 and refined[1].any() and abs(refined[0].sum() - 1.0) < 1e-12
    assert refined[0].max() <= plan[0].max() * (1 + 1e-12)


@pytest.mark.skipif(not AVAILABLE, reason="native module not built")
def test_frozen_substep_plan_native_matches_python():
    """The refinement of a frozen plan, native against Python: the same refined plan and the same state."""
    from src.grasp import fem_coupling as FC

    out = []
    for use_native in (False, True):
        obj, sup = _plan_drop(use_native)
        for _ in range(40):
            pre = FC.snapshot(obj)
            obj.step([], sup)
            if len(obj.last_plan[0]) > 1:
                break
        FC.restore(obj, pre)
        obj.substep_plan = (np.array([1.0]), np.array([0.0]))
        obj.step([], sup)
        out.append((obj.z.copy(), obj.last_plan))
    (z0, p0), (z1, p1) = out
    np.testing.assert_array_equal(p0[1], p1[1])
    np.testing.assert_allclose(p1[0], p0[0], rtol=1e-12)
    assert np.abs(z0 - z1).max() < 1e-8 * np.abs(z0).max()


# ------------------------------------------------------------------ substep monitor (landing impact, 2026-11-15k)
@pytest.mark.parametrize("material,rom", [("rubber-linear", None), ("rubber", None), ("rubber-linear", 8)])
def test_substep_monitor_matches_python(material, rom, tmp_path, monkeypatch):
    """The substep monitor (DynamicFEMObject.set_substep_monitor, SubstepMonitor in cpp/fem) on the drop of the coarse
    box (impact substeps, generalized-alpha): native rows against the Python rows (substep ends, sizes, integrator,
    active points equal; the largest deformation and the face forces to round-off), the last row of every step equals
    the step's logged deformation_max, and the monitor does not change the step (state bit for bit as without it)."""
    import src.grasp.fem_dynamic as fd

    monkeypatch.setattr(fd, "ROM_BASIS_DIR", tmp_path)
    runs = {}
    for use_native, mon in ((False, True), (True, True), (True, False)):
        sup = ds.support_face(0.0, 0.5, 0.5)
        obj = ds.make_object("box", material, mesh=COARSE_BOX, support=sup, rom=rom, tau_T=0.0)
        if not use_native:
            obj._native = None
        n = sup.normal
        g0 = float(((obj.contact.Xq - sup.center) @ n).min())
        ds.set_rigid_state(obj, (2e-4 - g0) * n, -0.5 * n, (0.0, 4.0, 0.0))
        obj.set_substep_monitor(mon)
        logs, zs = [], []
        for _ in range(6):
            st = obj.step([], sup)
            zs.append(obj.z.copy())
            if mon:
                L = obj.last_substep_log
                assert L is not None and L.shape[1] == 4 + 2 * len(obj.contact.names)
                assert abs(L[-1, 0] - 1.0) < 1e-12
                # (native: P6 z against solve(C R6, C z) of the Python measure, another order of the sums: round-off)
                assert abs(L[-1, 3] - st.deformation_max) <= 1e-10 * max(st.deformation_max, 1e-300)
                logs.append(L)
        runs[(use_native, mon)] = (logs, zs, obj)
    py, nat = runs[(False, True)][0], runs[(True, True)][0]
    for a, b in zip(py, nat):
        assert a.shape == b.shape
        np.testing.assert_allclose(b[:, :3], a[:, :3], rtol=1e-12, atol=1e-15)
        np.testing.assert_array_equal(b[:, 5::2], a[:, 5::2])
        np.testing.assert_allclose(b[:, 3], a[:, 3], rtol=1e-6, atol=1e-6 * a[:, 3].max())
        fmax = max(np.abs(a[:, 4::2]).max(), 1e-12)
        np.testing.assert_allclose(b[:, 4::2], a[:, 4::2], rtol=1e-6, atol=1e-6 * fmax)
    assert sum(len(x) for x in nat) > 6 and max(x[:, 2].max() for x in nat) == 1.0  # impact substeps were logged
    for z_on, z_off in zip(runs[(True, True)][1], runs[(True, False)][1]):
        np.testing.assert_array_equal(z_on, z_off)
