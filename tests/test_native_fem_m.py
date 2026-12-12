"""Native kernels of round m (2026-11-16) against their Python references: the object's reported state after a step in
one native call (``ReducedStepper.finish``: the contact at the committed state and the largest deformation, the
evaluation of ``FEMObject._finish_step``), the full finish of ``DynamicFEMObject`` with it, and the native interface of
four grip faces (the drone hand-over: ``step_pending(n_pads=4)``, its wrench and condensed tangent against
``delivery_dynamic.grip_interface``)."""

import numpy as np
import pytest

from src.native_fem import AVAILABLE

pytestmark = pytest.mark.skipif(not AVAILABLE, reason="native FEM module not built (scripts/build/build_fem_native.py)")

if AVAILABLE:
    from src.fem.material import LinearElasticMaterial
    from src.grasp import damping_scenes as ds
    from src.grasp import fem_coupling as FC

COARSE_BOX = {"size": [0.030, 0.024, 0.020], "n": [4, 3, 3]}


def _dropped_box(tmp_path, monkeypatch, steps=6, rom=8):
    """A coarse reduced box dropped tilted-spinning onto the table (contact, stick and slip after the impact)."""
    import src.grasp.fem_dynamic as fd

    monkeypatch.setattr(fd, "ROM_BASIS_DIR", tmp_path)
    sup = ds.support_face(0.0, 0.5, 0.5)
    obj = ds.make_object("box", "rubber-linear", mesh=COARSE_BOX, support=sup, rom=rom, tau_T=2e-3)
    assert obj._native is not None and obj.reduced
    n = sup.normal
    g0 = float(((obj.contact.Xq - sup.center) @ n).min())
    ds.set_rigid_state(obj, (2e-4 - g0) * n, -0.5 * n, (0.0, 4.0, 0.0))
    for _ in range(steps):
        obj.step([], sup)
    return obj, sup


def test_native_finish_matches_python_evaluation(tmp_path, monkeypatch):
    """ReducedStepper.finish against NativeFaceContact.evaluate_local(B_c z, 0, tangent=False) and |Phi z[6:]|: per-face
    force, normal, active and slipping points, penetration to round-off (B_c z and Phi q formed by Eigen instead of numpy)."""
    obj, _ = _dropped_box(tmp_path, monkeypatch)
    c = obj.contact
    dmax = obj._native.finish(dmax=True)
    nat = {k: list(v) for k, v in c.last_info.items()}
    c.evaluate_local(obj._local_u(obj.z), 0.0, tangent=False)
    ref = c.last_info
    assert sum(ref["n_active"]) > 0, "the box must be in contact"
    assert nat["n_active"] == ref["n_active"] and nat["n_slip"] == ref["n_slip"] and nat["names"] == ref["names"]
    F = max(np.abs(np.asarray(ref["force"])).max(), 1e-12)
    np.testing.assert_allclose(np.asarray(nat["force"]), np.asarray(ref["force"]), rtol=0, atol=1e-10 * F)
    np.testing.assert_allclose(np.asarray(nat["normal"]), np.asarray(ref["normal"]), rtol=0, atol=1e-15)
    np.testing.assert_allclose(nat["max_penetration"], ref["max_penetration"], rtol=1e-9, atol=1e-18)
    dref = float(np.linalg.norm(obj.deformation(), axis=1).max())
    assert dmax == pytest.approx(dref, rel=1e-12)
    assert np.isnan(obj._native.finish(dmax=False))


def test_dynamic_finish_native_equals_python(tmp_path, monkeypatch):
    """DynamicFEMObject._finish_step with the native finish against FEM_NATIVE_FINISH=0 (FEMObject._finish_step): the
    reported forces (world), centre, rotation and largest deformation to round-off."""
    obj, _ = _dropped_box(tmp_path, monkeypatch)
    obj.light_finish = False
    info = {"solved": True}
    st_n = obj._finish_step(dict(info))
    monkeypatch.setenv("FEM_NATIVE_FINISH", "0")
    assert obj.native_finish() is None
    st_p = obj._finish_step(dict(info))
    assert st_n.forces.keys() == st_p.forces.keys()
    for k in st_p.forces:
        a, b = st_n.forces[k], st_p.forces[k]
        assert a.n_active == b.n_active and a.n_slip == b.n_slip
        np.testing.assert_allclose(a.force, b.force, rtol=0, atol=1e-10 * max(np.abs(b.force).max(), 1e-12))
        assert a.normal == pytest.approx(b.normal, rel=1e-10, abs=1e-14)
    np.testing.assert_allclose(st_n.center, st_p.center, rtol=0, atol=1e-15)
    np.testing.assert_allclose(st_n.R, st_p.R, rtol=0, atol=1e-15)
    assert st_n.deformation_max == pytest.approx(st_p.deformation_max, rel=1e-12)


def test_rotvec_equals_scipy():
    """delivery_dynamic._rotvec (scipy's algorithm written out) against scipy's Rotation, small and large angles."""
    from scipy.spatial.transform import Rotation

    from src.aero.delivery_dynamic import _rotvec

    rng = np.random.default_rng(3)
    for k in range(2000):
        a = rng.standard_normal(3) * 10 ** rng.uniform(-10, 0.5)
        R = Rotation.from_rotvec(a).as_matrix()
        np.testing.assert_allclose(_rotvec(R), Rotation.from_matrix(R).as_rotvec(), rtol=0, atol=2e-15)
    for a in ([np.pi - 1e-9, 0, 0], [0, 0, 0], [0, 1e-14, 0]):
        R = Rotation.from_rotvec(a).as_matrix()
        np.testing.assert_allclose(_rotvec(R), Rotation.from_matrix(R).as_rotvec(), rtol=0, atol=1e-14)


@pytest.fixture(scope="module")
def drone_coupled():
    """The drone hand-over with the dynamic arm (pure parcel ROM, native coupling) run into the hold: the parcel held by the
    drone's two fingers and the Panda's two pads."""
    from src.aero.delivery_dynamic import DynamicDeliverySim
    from src.aero.delivery_scene import DeliverySettings

    s = DeliverySettings()
    s.parcel_adaptive = False
    sim = DynamicDeliverySim(s, native_coupling=True)
    while not (sim.phase == "squeeze" and sim.press_t is not None and sim.t > sim.press_t + 0.5):
        sim.step()
        assert sim.failed is None and sim.t < 30.0
    return sim


def test_native_grip_interface_four_faces(drone_coupled):
    """step_pending with the four grip faces (drone fingers, then the Panda pads): its wrench of every face and its condensed
    tangent (12 x 12; the pads' block is the arm's tangent) against delivery_dynamic.grip_interface evaluated from the same
    start state (Python, after the commit: the post-rebase evaluation, DETAILS round e), and the pads' block against
    central differences of the native wrench."""
    from src.aero.delivery_dynamic import ARM_FACES, N_GRIP, grip_interface

    sim = drone_coupled
    obj, acc, H = sim.parcel, sim.parcel._native, sim.arm_dt
    obj.dt = H
    faces0 = sim._committed_world()
    faces1 = list(faces0[:N_GRIP]) + [faces0[-1]]   # the faces held where they are committed
    pre = FC.snapshot(obj)
    out = acc.step_pending(faces1[:-1], None, n_pads=N_GRIP, tangent=True)
    assert out["status"] == 0 and out["single"]
    W_n, M_n, S_n = np.asarray(out["W"]), np.asarray(out["M"]), np.asarray(out["S"])
    acc.discard()
    obj.step(faces1[:-1], None)                      # the same step, committed (Python reference of the interface)
    ref = grip_interface(obj, faces0, faces1, pre, H, tangent=True, tangent_faces=(0, 1, 2, 3))
    FC.restore(obj, pre)
    scale = np.abs(ref["W"]).max()
    assert scale > 1.0
    assert np.abs(W_n - ref["W"]).max() <= 1e-4 * scale        # (pre- / post-rebase evaluation, measured 2026-11-16)
    assert np.abs(M_n - ref["M"]).max() <= 1e-4 * max(np.abs(ref["M"]).max(), 1e-6)
    assert S_n.shape == (12, 12)
    assert np.abs(S_n - ref["S"]).max() <= 2e-2 * np.abs(ref["S"]).max()
    # the pads' block (the arm's tangent): central differences of the native wrench, pad k moved along axis a
    d = 2e-7
    for k in ARM_FACES:
        for a in range(3):
            Wp = []
            for sgn in (1.0, -1.0):
                fs = list(faces1)
                e = np.zeros(3)
                e[a] = sgn * d
                fs[k] = fs[k].moved(np.asarray(fs[k].center, float) + e, fs[k].R)
                o = acc.step_pending(fs[:-1], None, n_pads=N_GRIP, tangent=False)
                Wp.append(np.asarray(o["W"])[list(ARM_FACES)].reshape(-1))
                acc.discard()
            col = (Wp[0] - Wp[1]) / (2 * d)
            j = 3 * (k - 2) + a
            ref_col = S_n[6:, 6:][:, j]
            assert np.abs(col - ref_col).max() <= 0.05 * np.abs(ref_col).max() + 1e-3, (k, a)


def test_drone_native_coupling_matches_python():
    """The drone hand-over with the dynamic arm, --coupling native against the Python reference (grip_interface) through the
    touch and 0.4 s of the squeeze: the same coupled steps, pad forces and the drone fingers' force (the force the drone
    receives) to the round-off-level difference of the pre- / post-rebase evaluation (measured 2026-11-16 over the whole
    run: 5e-4 N of 8 N, the interface tolerance couple_tol x 8 N = 8e-3 N), arm and parcel states."""
    from src.aero.delivery_dynamic import DynamicDeliverySim
    from src.aero.delivery_scene import DeliverySettings

    sims = []
    for native in (False, True):
        s = DeliverySettings()
        s.parcel_adaptive = False
        sims.append(DynamicDeliverySim(s, native_coupling=native))
    sp, sn = sims
    assert sn._native_ok() and not sp._native_ok()
    while not (sp.press_t is not None and sp.t > sp.press_t + 0.4):
        for s_ in sims:
            s_.step()
            assert s_.failed is None
        assert sp.phase == sn.phase and sp.t < 30.0
    Dp, Dn = sp.dyn_arrays(), sn.dyn_arrays()
    assert Dp["P_arm"].size == Dn["P_arm"].size > 300
    assert np.abs(Dp["W"] - Dn["W"]).max() <= 2e-3
    assert np.nanmax(np.abs(Dp["F_drone_step"] - Dn["F_drone_step"])) <= 2e-3
    assert np.abs(Dp["z"] - Dn["z"]).max() <= 1e-5
    assert np.abs(sp.parcel.frame_p - sn.parcel.frame_p).max() <= 1e-6


def test_screened_finish_is_bit_identical(tmp_path, monkeypatch):
    """ReducedStepper.finish after a commit evaluates only the rows the commit's screening margins keep (beyond 1 nm): with
    FEM_FINISH_VERIFY=1 every screened finish is repeated over the whole selection and compared bit for bit (forces,
    normals, counts, penetration, energy)."""
    monkeypatch.setenv("FEM_FINISH_VERIFY", "1")
    obj, sup = _dropped_box(tmp_path, monkeypatch, steps=12)
    screened, full, fail = obj._native.stepper.finish_counts()
    assert screened > 0 and fail == 0, (screened, full, fail)
