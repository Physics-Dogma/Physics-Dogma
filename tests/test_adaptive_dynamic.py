"""Self-verifying dynamic grasp ROM (src/grasp/adaptive_dynamic.py): dual norm, records, fallback, friction transfer."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))

from src.grasp.adaptive_dynamic import AdaptiveSettings, _base_step  # noqa: E402
from src.grasp.fem_dynamic import DynamicFEMObject  # noqa: E402
from src.grasp.object_grasp import GraspSettings, ObjectGraspSim  # noqa: E402


def _sim(force_tol_rel=0.02, adapt=False, mu=0.5, restitution=0.5, reference_local=False):
    from linear_fem.linear_fem import MATERIALS

    st = AdaptiveSettings(force_ref=16.0, force_tol_rel=force_tol_rel, adapt=adapt, reference_local=reference_local)
    obj = DynamicFEMObject("cylinder", MATERIALS["rubber"], rom=40, adaptive=st)
    extra = {"mu_support": 0.0} if mu == 0.0 else {}  # frictionless case: pads, pedestal and table all frictionless
    sim = ObjectGraspSim(obj, GraspSettings(force_target=16.0, mu=mu, release_s=0.0, **extra))
    for o in (obj, obj._adaptive.fom):
        o.contact.faces = [replace(f, restitution=restitution) for f in o.contact.faces]
        o.contact.targets = [replace(f, restitution=restitution) for f in o.contact.targets]
    sim.pads.restitution = restitution
    sim.support = replace(sim.support, restitution=restitution)
    return sim


def _run_to(sim, phase, extra=0):
    while sim.phase != phase:
        sim.step()
    for _ in range(extra):
        sim.step()


def _capture(ad):
    """Wrap the adaptive step to keep its arguments (the pads of the step)."""
    calls = {}
    orig = ad.step

    def cap(p, s=None):
        calls["p"], calls["s"] = p, s
        return orig(p, s)

    ad.step = cap
    return calls


@pytest.fixture(scope="module")
def squeezing():
    sim = _sim()
    _run_to(sim, "squeeze", 25)
    return sim


def test_online_dual_norm_equals_direct_solve(squeezing):
    """||r||_{A^-1} from the offline / online decomposition equals the direct solve with the full residual."""
    sim = squeezing
    ad = sim.physics._adaptive
    recs = []
    orig = ad.check_substep
    ad.check_substep = lambda rec: (recs.append(rec), orig(rec))[1]
    for _ in range(5):
        sim.step()
    ad.check_substep = orig
    assert recs
    for rec in recs:
        r = ad.residual_full(rec)
        eta_direct = np.sqrt(r @ ad._factor(rec["sch"]).solve(r))
        eta = orig(rec)["eta_E"]
        assert eta == pytest.approx(eta_direct, rel=1e-8)


def test_native_single_substep_record_equals_python(squeezing):
    """The record rebuilt from a native one-substep step equals the record of the Python reference step."""
    sim = squeezing
    obj = sim.physics
    ad = obj._adaptive
    if obj._native is None:
        pytest.skip("native module not available")
    # replay a step whose pads move relative to the body: the state before the step, the pads of the step
    for _ in range(40):
        before = ad._state()
        calls = _capture(ad)
        sim.step()
        ad.step = type(ad).step.__get__(ad)
        c = obj.contact
        ad._restore(before, stats=True)
        tg = obj.body_faces(calls["p"], calls["s"])
        if any(np.abs(np.asarray(f0.center) - np.asarray(f1.center)).max() > 1e-9 for f0, f1 in zip(c.faces, tg)):
            break
    ad.inside = True
    try:
        s0 = ad._start_state(calls["p"], calls["s"])
        st = _base_step(obj, calls["p"], calls["s"])
        if int(st.info.get("substeps", 1)) != 1:
            pytest.skip("this step took several substeps")
        rn = ad._single_substep_record(s0)
        z_nat = obj.z.copy()
        ad._restore(s0)
        nat, obj._native, obj._substep_record = obj._native, None, []
        _base_step(obj, calls["p"], calls["s"])
        rp, obj._substep_record, obj._native = obj._substep_record, None, nat
    finally:
        ad.inside = False
    assert len(rp) == 1
    scale = np.abs(rp[0]["D"]).max()
    assert np.abs(rn["D"] - rp[0]["D"]).max() <= 1e-6 * scale  # round-off of tiny increments
    assert np.abs(obj.z - z_nat).max() <= 1e-10 * max(np.abs(z_nat).max(), 1e-30)
    # the contact the check evaluates: the target face poses of this step and the face selection the step used
    # (bug of the first version: the record carried the previous step's targets and selection)
    moved = False
    for key in ("faces", "targets"):
        for fa, fb in zip(rn["contact"][key], rp[0]["contact"][key]):
            assert np.allclose(fa.center, fb.center, rtol=0.0, atol=1e-12)
            assert np.allclose(fa.R, fb.R, rtol=0.0, atol=1e-12)
    for f0, f1 in zip(rn["contact"]["faces"], rn["contact"]["targets"]):
        moved |= bool(np.abs(np.asarray(f0.center) - np.asarray(f1.center)).max() > 1e-9)
    assert moved  # the pads move relative to the body in this step (the case the bug got wrong)
    assert (rn["sel"] is None) == (rp[0]["sel"] is None)
    if rn["sel"] is not None:
        assert np.array_equal(np.sort(rn["sel"]), np.sort(rp[0]["sel"]))
    # and the check gives the same numbers from both records
    cn, cp = ad.check_substep(rn), ad.check_substep(rp[0])
    assert cn["eta_E"] == pytest.approx(cp["eta_E"], rel=1e-6, abs=1e-12)
    assert np.allclose(cn["bound_F"], cp["bound_F"], rtol=1e-5, atol=1e-9)


def test_fallback_reprojects_full_state_and_transfers_friction():
    """Tolerance 0 (every step whose output bound is not exactly 0 falls back; a bound of exactly 0 is a step
    in which every point near a pad is certified inactive): the reduced state equals the FOM state (u, v, a) after the basis update,
    the basis stays mass-orthonormal, and the contact history (anchors, stick / slip) is the FOM's."""
    sim = _sim(force_tol_rel=0.0, adapt=True)
    _run_to(sim, "squeeze")
    obj = sim.physics
    ad = obj._adaptive
    fom = ad.fom
    for _ in range(200):  # until the pads are candidates of contact (the bound is 0 before: accepted)
        sim.step()
        if ad.records[-1]["fom_called"]:
            break
    rec = ad.records[-1]
    assert rec["fom_called"]
    m = obj.m3
    for w_rom, w_fom in ((obj.B @ obj.z, fom.z), (obj.B @ obj.vr, fom.v), (obj.B @ obj.ar, fom.a)):
        nf = np.sqrt(np.sum(m * w_fom ** 2))
        if nf > 0:
            assert np.sqrt(np.sum(m * (w_rom - w_fom) ** 2)) <= 1e-8 * nf
    P = obj.Phi
    G = P.T @ (m[:, None] * P)
    assert np.abs(G[ad.Phi0.shape[1]:, ad.Phi0.shape[1]:] - np.eye(G.shape[0] - ad.Phi0.shape[1])).max() < 1e-10
    assert np.abs(G[: ad.Phi0.shape[1], ad.Phi0.shape[1]:]).max() < 1e-8  # offline basis orthonormal to ~1e-10
    for a_r, a_f, s_r, s_f in zip(obj.contact.anchor, fom.contact.anchor, obj.contact.state, fom.contact.state):
        assert np.array_equal(a_r, a_f) and np.array_equal(s_r, s_f)
    # the FOM started from the ROM's committed history: run one more forced fallback and compare the start
    snap = obj.contact.snapshot()
    calls = _capture(ad)
    for _ in range(100):  # tolerance 0: every step whose output bound is not exactly 0 falls back
        sim.step()
        if ad.records[-1]["fom_called"]:
            break
    assert ad.records[-1]["fom_called"]
    assert calls  # the step ran through the adaptive driver
    assert len(snap["anchor"]) == len(fom.contact.anchor)


def test_bound_holds_frictionless_undamped():
    """Frictionless pads, restitution 1 (no Hunt-Crossley damping): the contact law is monotone, so the grip-force
    bounds (energy, and goal-oriented where its conditions hold) must hold at every step against the FOM step from
    the same start state, face by face."""
    sim = _sim(mu=0.0, restitution=1.0, reference_local=True)
    _run_to(sim, "squeeze", 120)
    ad = sim.physics._adaptive
    names = [f.name for f in ad.ind_contact.targets]
    n = n_rig = 0
    for rec in ad.records:
        if "force_fom_local" not in rec or rec["substeps"] != 1 or rec.get("fom_local_substeps", 1) != 1:
            continue
        for k, name in enumerate(names):
            if name not in ("left", "right"):
                continue
            err = abs(rec["force_fom_local"][name] - rec["force_rom"][name])
            assert rec["bound_F_energy_f"][k] >= err * (1 - 1e-9)
            if rec["rigorous"]:
                assert rec["bound_F_goal_f"][k] >= err * (1 - 1e-6) - 1e-12
        if rec["rigorous"]:
            n_rig += 1
        n += 1
    assert n > 20


def test_bordered_operators_equal_rebuild():
    """After fallbacks that append directions, the bordered reduced operators and dual-norm data equal the ones
    rebuilt from scratch for the same basis (A2), and the online directions are M-orthonormal."""
    sim = _sim(force_tol_rel=0.0, adapt=True)
    _run_to(sim, "squeeze")
    obj = sim.physics
    ad = obj._adaptive
    n_calls = 0
    for _ in range(300):
        sim.step()
        n_calls += int(ad.records[-1]["fom_called"])
        if n_calls >= 8:
            break
    assert n_calls >= 8 and ad.stats.get("compressions", 0) == 0
    m, B, K = obj.m3, obj.B, ad.K
    assert np.allclose(obj.Kr, B.T @ (K @ B), rtol=0, atol=1e-9 * np.abs(obj.Kr).max())
    assert np.allclose(obj.Mr, B.T @ (m[:, None] * B), rtol=0, atol=1e-12 * np.abs(obj.Mr).max())
    G3 = np.stack([B.T @ (m * np.tile(e, m.size // 3)) for e in np.eye(3)], axis=1)
    assert np.allclose(obj._G3, G3, rtol=0, atol=1e-12 * np.abs(G3).max())
    on = ad.online
    assert np.abs(on.T @ (m[:, None] * on) - np.eye(on.shape[1])).max() < 1e-10
    # M-orthogonal to the offline basis and the rigid modes (lost in the first version of revision 2 by repeated
    # Gram-Schmidt with tiny residual norms: a near-rigid soft mode)
    assert np.abs(ad.Phi0.T @ (m[:, None] * on)).max() < 1e-9
    assert np.abs(ad.R6.T @ (m[:, None] * on)).max() < 1e-9 * np.abs(ad.R6).max()
    sch = obj._scheme(obj.dt, False)
    dd = ad._dual_data(sch)
    P = np.concatenate([m[:, None] * B, K @ B], axis=1)
    Y = dd["fac"].solve_block(P)
    G = P.T @ Y
    assert np.abs(dd["G"] - G).max() <= 1e-8 * np.abs(G).max()
    assert np.abs(dd["H"] - Y[ad.cand_dofs]).max() <= 1e-8 * np.abs(Y).max()


def test_dual_cache_is_bounded():
    """At most DUAL_CACHE_MAX substep sizes keep operators and dual-norm data (A3)."""
    from src.grasp.adaptive_dynamic import DUAL_CACHE_MAX

    sim = _sim()
    _run_to(sim, "squeeze", 2)
    ad = sim.physics._adaptive
    for k in range(DUAL_CACHE_MAX + 3):
        ad._dual_data(sim.physics._scheme(sim.physics.dt * 2.0 ** (-k), False))
    assert len(ad._dual) <= DUAL_CACHE_MAX


def test_nonlinear_native_fallback_matches_python():
    """The nonlinear fallback with the native full stepper (body-frame gravity through set_gravity_load) equals the
    Python reference step to solver tolerance (A5)."""
    from nonlinear_fem.nonlinear_fem import BASE_FORCE, MATERIALS
    from _common import SHAPE_FACTOR

    target = BASE_FORCE["silicone"] * SHAPE_FACTOR["sphere"]
    st = AdaptiveSettings(force_ref=target, adapt=False)
    obj = DynamicFEMObject("sphere", MATERIALS["silicone"], model="nonlinear", rom="auto", adaptive=st)
    sim = ObjectGraspSim(obj, GraspSettings(force_target=target, mu=0.5, release_s=0.0))
    ad = obj._adaptive
    if ad.fom._native is None or not hasattr(ad.fom._native.stepper, "set_gravity_load"):
        pytest.skip("native full stepper with set_gravity_load not available")
    _run_to(sim, "squeeze", 15)
    calls = _capture(ad)
    sim.step()
    ad.step = type(ad).step.__get__(ad)
    s0 = ad._start_state(calls["p"], calls["s"])
    out_n = ad._fom_from(s0, calls["p"], calls["s"])  # native full stepper
    fn = {k: float(b.normal) for k, b in ad.fom.state.forces.items()}
    nat = ad.fom._native
    ad.fom._native = None
    try:
        out_p = ad._fom_from(s0, calls["p"], calls["s"])  # Python reference
    finally:
        ad.fom._native = nat
    fp = {k: float(b.normal) for k, b in ad.fom.state.forces.items()}
    m = obj.m3
    for wn, wp in zip(out_n[:3], out_p[:3]):
        nrm = np.sqrt(np.sum(m * wp * wp))
        if nrm > 0:
            assert np.sqrt(np.sum(m * (wn - wp) ** 2)) <= 1e-5 * nrm
    for k in fn:
        assert fn[k] == pytest.approx(fp[k], rel=1e-5, abs=1e-6 * target)


def test_linearised_error_certificate_frictionless_sphere():
    """Frictionless, undamped grasp of the sphere (contact patch on the flat part of the pads): where the active-set
    iteration converges and the certificate holds (``solves_fom``), the linearised output error equals the true local
    error of the step (FOM step from the ROM's start state) to the FOM's solver tolerance."""
    from linear_fem.linear_fem import MATERIALS

    st = AdaptiveSettings(force_ref=8.0, adapt=False, reference_local=True)
    obj = DynamicFEMObject("sphere", MATERIALS["rubber"], rom=40, adaptive=st)
    sim = ObjectGraspSim(obj, GraspSettings(force_target=8.0, mu=0.0, mu_support=0.0, release_s=0.0))
    for o in (obj, obj._adaptive.fom):
        o.contact.faces = [replace(f, restitution=1.0) for f in o.contact.faces]
        o.contact.targets = [replace(f, restitution=1.0) for f in o.contact.targets]
    sim.pads.restitution = 1.0
    sim.support = replace(sim.support, restitution=1.0)
    _run_to(sim, "squeeze")
    ad = obj._adaptive
    for _ in range(400):
        sim.step()
        if obj.state.forces["left"].normal > 0.5:
            break
    for _ in range(40):
        sim.step()
    names = [f.name for f in ad.ind_contact.targets]
    n = 0
    for rec in ad.records:
        if not rec.get("solves_fom") or "force_fom_local" not in rec or rec["substeps"] != 1:
            continue
        for k, name in enumerate(names):
            if name in ("left", "right"):
                true = rec["force_rom"][name] - rec["force_fom_local"][name]
                assert rec["dF_lin_signed_f"][k] == pytest.approx(true, abs=1e-4 * 8.0 + 1e-3 * abs(true))
        n += 1
    assert n >= 5
