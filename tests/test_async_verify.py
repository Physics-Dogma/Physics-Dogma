"""Asynchronous verification of the self-verifying dynamic ROM (src/grasp/async_verify.py): the accepted trajectory
equals the inline self-verifying run with the same settings; the POD-bounded online basis (compress="pod")."""

import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # as the examples (small dense solves: threads only cost)
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))

from src.grasp.adaptive_dynamic import AdaptiveSettings  # noqa: E402
from src.grasp.async_verify import AsyncVerifier, core_plan, run_async, scene_checkpoint, scene_restore  # noqa: E402
from src.grasp.fem_dynamic import DynamicFEMObject  # noqa: E402
from src.grasp.object_grasp import GraspSettings, ObjectGraspSim  # noqa: E402

T_END = 4.7  # [s] into the squeeze: contact onset and the first fallbacks (rollbacks in the async run)
KEYS = ("t", "gap", "F_left", "F_right", "F_support", "center", "deformation", "pad_z")


def _sim(**settings):
    from linear_fem.linear_fem import MATERIALS

    st = AdaptiveSettings(force_ref=16.0, **settings)
    obj = DynamicFEMObject("cylinder", MATERIALS["rubber"], rom=40, adaptive=st)
    return ObjectGraspSim(obj, GraspSettings(force_target=16.0, mu=0.5, release_s=0.0))


def _pair(**settings):
    a = _sim(**settings)
    a.run(t_max=T_END)
    b = _sim(**settings)
    ver = AsyncVerifier(b.physics._adaptive, n_workers=2, threads=1, window=16)
    run_async(b, ver, t_max=T_END)
    return a, b, ver


def _assert_same(a, b, ver):
    La, Lb = a.arrays(), b.arrays()
    assert len(La["t"]) == len(Lb["t"])
    assert list(La["phase"]) == list(Lb["phase"])
    for k in KEYS:
        x, y = np.asarray(La[k], float), np.asarray(Lb[k], float)
        assert np.allclose(x, y, rtol=1e-9, atol=1e-12 * max(1.0, float(np.abs(x).max()))), k
    ra, rb = a.physics._adaptive.records, b.physics._adaptive.records
    assert [r["fom_called"] for r in ra] == [r["fom_called"] for r in rb]
    assert [r.get("trigger_fallback") for r in ra] == [r.get("trigger_fallback") for r in rb]
    assert np.allclose(a.physics._adaptive.online, b.physics._adaptive.online, atol=1e-12)
    assert ver.stats["replay_mismatch"] == 0
    assert len(ver.emitted) == len(La["t"]) - 1  # every verified step emitted once, in order
    assert [e[0] for e in ver.emitted] == list(range(len(ver.emitted)))
    assert np.allclose([e[2]["t"] for e in ver.emitted], np.asarray(La["t"][1:], float))


@pytest.fixture(scope="module")
def default_pair():
    return _pair()


def test_async_equals_inline(default_pair):
    """Same steps, same decisions, same fallbacks and basis; at least one rollback happened."""
    a, b, ver = default_pair
    assert sum(r["fom_called"] for r in a.physics._adaptive.records) >= 2
    assert ver.stats["rollbacks"] >= 1
    _assert_same(a, b, ver)


def test_async_equals_inline_pod_cap():
    """With the POD-bounded basis (small cap: a compression at almost every fallback)."""
    a, b, ver = _pair(compress="pod", r_max=50 + 6)
    ad = a.physics._adaptive
    assert ad.r_online_max == 6
    assert ad.stats.get("compressions", 0) >= 1
    _assert_same(a, b, ver)


def test_pod_basis_bounded_and_exact_for_newest_state():
    """compress="pod": the online basis never exceeds the cap, stays M-orthonormal and M-orthogonal to the offline
    basis, and the newest FOM state is represented exactly (no re-projection error at the restart)."""
    sim = _sim(compress="pod", r_max=50 + 6)
    ad = sim.physics._adaptive
    cap = ad.r_online_max
    seen = 0
    while sim.t < T_END:
        sim.step()
        assert ad.online.shape[1] <= cap
        rec = ad.records[-1]
        if rec.get("fom_called"):
            seen += 1
            assert max(rec["reprojection_error"]) < 1e-8
    assert seen >= 2 and ad.stats.get("compressions", 0) >= 1
    m = ad.m3
    G = ad.online.T @ (m[:, None] * ad.online)
    assert np.allclose(G, np.eye(G.shape[0]), atol=1e-10)
    B0 = np.concatenate([ad.R6, ad.Phi0], axis=1)
    assert np.abs(B0.T @ (m[:, None] * ad.online)).max() < 1e-10


def test_scene_checkpoint_roundtrip():
    """Restoring a scene checkpoint and replaying gives the same controller outputs (deterministic replay)."""
    sim = _sim(adapt=False)
    for _ in range(120):
        sim.step()
    ck = scene_checkpoint(sim)
    s0 = sim.physics._adaptive._state()
    outs = []
    for _ in range(5):
        sim.step()
        outs.append((sim.t, sim.gap, np.array(sim.q)))
    scene_restore(sim, ck)
    sim.physics._adaptive._restore(s0, stats=True)
    for t, g, q in outs:
        sim.step()
        assert sim.t == t and sim.gap == g and np.array_equal(sim.q, q)


def test_core_plan_respects_physical_cores():
    for n in (1, 2, 3):
        plan = core_plan(n)
        assert 1 + n * plan["threads"] <= plan["physical_cores"]
        cpus = [c for w in plan["workers"] for c in w]
        assert len(cpus) == len(set(cpus)) and not set(plan["main"]) & set(cpus)
