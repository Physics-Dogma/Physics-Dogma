"""Native Moreau-Jean step (src/robot/robot_native.py, cpp/robot, round m 2026-11-16) against the Python reference
(src/robot/nonsmooth.py, collision.py, gjk.py, nonsmooth_kernels.py): every kernel and the whole step, C++ against Python
on the same inputs. The tolerances are round-off: where the reference calls LAPACK / BLAS (inv, cholesky + solve, svd,
det, matrix products) the native code computes the same formula with its own loops; the Newton polish calls the same
LAPACK dgelsd as numba's lstsq."""

from __future__ import annotations

import numpy as np
import pytest

from src.grasp.dynamic_carry import box_inertia
from src.robot import robot_native as rn
from src.robot.collision import Geom, collide
from src.robot.nonsmooth import FreeBody, Materials, RigidWorld, expm_so3
from src.robot.panda import PANDA_XML

pytestmark = pytest.mark.skipif(not rn.available(), reason="src/robot/_robot_native not built")
needs_panda = pytest.mark.skipif(not PANDA_XML.exists(), reason="third_party Panda model missing")


def _ng(g):
    return rn.native_geom(g)


def _same_contacts(a, b, tol=1e-12, search=0.0):
    """Same contacts to ``tol``; ``search``: the capsule-box points come from a golden-section search stopped at 1e-9 of the
    segment (a flat minimum: round-off moves the point within it). The separating-axis fallback of overlapping hull
    cores (feature 201, penetration deeper than the 2 mm rounding, never reached by the time stepper) picks the least
    overlap among near-equal axes: with a tie broken differently by round-off, the same overlap depth but another axis."""
    assert len(a) == len(b)
    for x, (p, n, g, f) in zip(a, b):
        assert x.feature == f
        if f == 201:      # (also the deepest points: ties among vertices of equal projection)
            assert abs(x.g - g) <= tol
            continue
        if search > 0.0:    # capsule-box: the gap to round-off, the point and its normal within the flat minimum
            assert abs(x.g - g) <= tol and np.abs(x.p - p).max() <= search and np.abs(x.n - n).max() <= search
            continue
        assert np.abs(x.p - p).max() <= tol and np.abs(x.n - n).max() <= tol and abs(x.g - g) <= tol


def _panda_hulls():
    from src.robot.coupling import DynamicPanda
    from src.robot.panda_collision import HOME, panda_geoms

    return [g for _, g in panda_geoms(DynamicPanda(HOME, 0.03).dyn) if g.kind == "hull"]


def _geoms(rng):
    out = [Geom("sphere", rng.uniform(0.005, 0.03)), Geom("capsule", (rng.uniform(0.01, 0.05), rng.uniform(0.005, 0.02))),
           Geom("box", rng.uniform(0.005, 0.04, 3))]
    return out


@pytest.mark.parametrize("seed", range(4))
def test_collide_primitives_match_python(seed):
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(300):
        A, B = _geoms(rng)[rng.integers(3)], _geoms(rng)[rng.integers(3)]
        RA, RB = expm_so3(rng.normal(size=3)), expm_so3(rng.normal(size=3))
        pA = rng.normal(size=3) * 0.01
        pB = pA + rng.normal(size=3) * 0.03
        a = collide(A, RA, pA, B, RB, pB, 0.004)
        b = rn._ext.collide(_ng(A), RA, pA, _ng(B), RB, pB, 0.004)
        cb = {A.kind, B.kind} == {"capsule", "box"}
        _same_contacts(a, b, search=1e-6 if cb else 0.0)
        hits += len(a) > 0
    assert hits > 30


@pytest.mark.parametrize("kind", ["sphere", "capsule", "box"])
def test_collide_plane_matches_python(kind):
    rng = np.random.default_rng(5)
    P = Geom("plane", R=expm_so3([0.0, -0.2, 0.0]), p=[0.0, 0.0, 0.01])
    for _ in range(200):
        g = {"sphere": Geom("sphere", 0.02), "capsule": Geom("capsule", (0.03, 0.01)), "box": Geom("box", (0.02, 0.03, 0.01))}[kind]
        R = expm_so3(rng.normal(size=3))
        p = rng.normal(size=3) * 0.02 + [0.0, 0.0, 0.02]
        for A, RA, pA, B, RB, pB in ((P, P.R, P.p, g, R, p), (g, R, p, P, P.R, P.p)):
            _same_contacts(collide(A, RA, pA, B, RB, pB, 0.003), rn._ext.collide(_ng(A), RA, pA, _ng(B), RB, pB, 0.003))


@needs_panda
def test_collide_hulls_match_python():
    """The Panda's sphere-swept hull cores: plane-hull (four-point reduction), hull-box, hull-hull (GJK, and the
    separating-axis fallback of overlapping cores)."""
    rng = np.random.default_rng(7)
    H = _panda_hulls()
    P = Geom("plane", p=[0.0, 0.0, 0.0])
    n = {"plane": 0, "box": 0, "hull": 0, "sat": 0}
    for _ in range(400):
        h = H[rng.integers(len(H))]
        R = expm_so3(rng.normal(size=3))
        p = np.array([0.0, 0.0, 0.0]) + rng.normal(size=3) * 0.05
        a = collide(P, P.R, P.p, h, R, p, 0.01)
        _same_contacts(a, rn._ext.collide(_ng(P), P.R, P.p, _ng(h), R, p, 0.01), 1e-11)
        n["plane"] += len(a)
        other = H[rng.integers(len(H))] if rng.random() < 0.5 else Geom("box", rng.uniform(0.01, 0.05, 3))
        R2 = expm_so3(rng.normal(size=3))
        p2 = p + rng.normal(size=3) * 0.06
        a = collide(h, R, p, other, R2, p2, 0.01)
        b = rn._ext.collide(_ng(h), R, p, _ng(other), R2, p2, 0.01)
        _same_contacts(a, b, 1e-10)
        for c in a:
            n["sat" if c.feature == 201 else other.kind] += 1
    assert n["plane"] > 50 and n["box"] > 10 and n["hull"] > 5 and n["sat"] > 0


def test_gjk_matches_python():
    from src.robot.gjk import gjk

    rng = np.random.default_rng(2)
    for _ in range(300):
        VA = rng.normal(size=(rng.integers(1, 12), 3)) * 0.02
        VB = rng.normal(size=(rng.integers(1, 12), 3)) * 0.02 + rng.normal(size=3) * 0.05
        d1, a1, b1, s1 = gjk(VA, VB)
        d2, a2, b2, s2 = rn._ext.gjk(VA, VB)
        assert s1 == s2 and abs(d1 - d2) < 1e-12
        if s1 != 1:
            assert np.abs(a1 - a2).max() < 1e-10 and np.abs(b1 - b2).max() < 1e-10


def test_small_kernels_match_python():
    from src.robot.collision import tangent_basis
    from src.robot.gjk import boxes_gap_lower_bound

    rng = np.random.default_rng(4)
    for _ in range(200):
        n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        t1, t2 = tangent_basis(n)
        u1, u2 = rn._ext.tangent_basis(n)
        assert np.abs(t1 - u1).max() <= 1e-15 and np.abs(t2 - u2).max() <= 1e-15   # (a @ n: BLAS dot in numpy)
        w = rng.normal(size=3)
        assert np.abs(expm_so3(w) - rn._ext.expm_so3(w)).max() < 1e-15
        R1, R2 = expm_so3(rng.normal(size=3)), expm_so3(rng.normal(size=3))
        h1, h2 = rng.uniform(0.01, 0.05, 3), rng.uniform(0.01, 0.05, 3)
        c1, c2 = rng.normal(size=3) * 0.05, rng.normal(size=3) * 0.05
        assert abs(boxes_gap_lower_bound(c1, R1, h1, c2, R2, h2) - rn._ext.boxes_gap_lower_bound(c1, R1, h1, c2, R2, h2)) < 1e-15


def _problem(seed, m_blocks=4, limits=1):
    rng = np.random.default_rng(seed)
    nb = 3 * m_blocks + limits
    J = rng.normal(size=(nb, 7))
    G_ = J @ np.linalg.inv(np.diag(rng.uniform(1, 3, 7))) @ J.T + 1e-9 * np.eye(nb)   # rank 7 < nb: redundant
    c = rng.normal(size=nb)
    bs = np.array([3 * k for k in range(m_blocks)] + [3 * m_blocks + k for k in range(limits)], np.int64)
    bz = np.array([3] * m_blocks + [1] * limits, np.int64)
    mu = np.concatenate([rng.uniform(0.2, 0.8, m_blocks), np.zeros(limits)])
    return G_, c, bs, bz, mu


@pytest.mark.parametrize("seed", range(5))
def test_pgs_residual_newton_match_numba(seed):
    from src.robot.nonsmooth_kernels import newton_ac, pgs, velocity_residual

    G_, c, bs, bz, mu = _problem(seed)
    P1 = np.zeros(len(c))
    h1, v1 = np.zeros(30), np.zeros(30)
    it1 = pgs(G_, c, bs, bz, mu, P1, 30, 1e-12, 3, h1, 1e-8, v1)
    P2, it2, h2, v2 = rn._ext.pgs(G_, c, list(bs), list(bz), mu, np.zeros(len(c)), 30, 1e-12, 3, 1e-8)
    assert it1 == it2 and np.abs(P1 - P2).max() <= 1e-13 * max(np.abs(P1).max(), 1.0)
    assert np.abs(h1 - h2).max() <= 1e-12 and np.abs(v1 - v2).max() <= 1e-12
    r1 = velocity_residual(G_, c, bs, bz, mu, P1)
    assert abs(r1 - rn._ext.velocity_residual(G_, c, list(bs), list(bz), mu, P1)) <= 1e-14
    a = newton_ac(G_, c, bs, bz, mu, P1, 1e-10, 30)
    b = rn._ext.newton_ac(G_, c, list(bs), list(bz), mu, P1, 1e-10, 30)
    assert a[1] == b[1] and abs(a[2] - b[2]) <= 1e-12 and np.abs(a[0] - b[0]).max() <= 1e-10 * max(np.abs(a[0]).max(), 1.0)


# ----------------------------------------------------------------------------- the whole step in lockstep
def _lockstep(make, steps, drive=None, tol_x=1e-12, tol_v=1e-11, max_diff_steps=0.02, tol_P=1e-9):
    """The world (Python reference) and a native companion of it (:func:`src.robot.robot_native.build`) take the same
    inputs at every step (the arm state, torque and terms, the bodies' states and loads); the simulation goes on with the
    Python result, the companion commits its own warm-start data. Steps whose solver path is the same (index set,
    sweeps, Newton iterations): impulses to round-off (1e-9 of the largest) and the new states within ``tol_x``,
    ``tol_v``. Steps where round-off changes the path (an iteration more or less at a stopping test, an index-set test
    ``g + h u_n = 0`` on the edge): both accepted solutions meet the solver's velocity tolerance, the motion agrees to
    10 vtol; at most ``max_diff_steps`` of the steps."""
    W = make(False)
    assert not W.native
    nat = rn.build(W)
    worst = {"x": 0.0, "v": 0.0, "P": 0.0, "x_diffpath": 0.0, "v_diffpath": 0.0, "diff_steps": 0}
    for k in range(steps):
        kw = drive(k, W) if drive is not None else {}
        W._nat, W._nat_arm, W._nat_params = nat, W.arm, rn.params(W)
        rnat = W.step(h=1e-3, **kw)
        W._nat = None
        rp = W.step(h=1e-3, **kw)
        assert [c["pair"] for c in rp.contacts] == [c["pair"] for c in rnat.contacts]
        assert rp.n_active == rnat.n_active
        same = (rp.iterations == rnat.iterations and rp.newton == rnat.newton
                and [c["index_set"] for c in rp.contacts] == [c["index_set"] for c in rnat.contacts])
        worst["diff_steps"] += int(not same)
        dx, dv = 0.0, 0.0
        for (xp, Rp, vp, wp), (xn, Rn, vn, wn) in zip(rp.bodies, rnat.bodies):
            dx = max(dx, np.abs(xp - xn).max(), np.abs(Rp - Rn).max())
            dv = max(dv, np.abs(vp - vn).max(), np.abs(wp - wn).max())
        if rp.z1 is not None:
            dx = max(dx, np.abs(rp.z1 - rnat.z1).max())
            dv = max(dv, np.abs(rp.zd1 - rnat.zd1).max())
        if same:
            worst["x"], worst["v"] = max(worst["x"], dx), max(worst["v"], dv)
            if rp.contacts:
                Pp, Pn = np.array([c["P"] for c in rp.contacts]), np.array([c["P"] for c in rnat.contacts])
                worst["P"] = max(worst["P"], np.abs(Pp - Pn).max() / max(np.abs(Pp).max(), 1e-300))
        else:
            worst["x_diffpath"], worst["v_diffpath"] = max(worst["x_diffpath"], dx), max(worst["v_diffpath"], dv)
        W.commit(rp)
        nat.commit_warm()
        if hasattr(W, "_after"):
            W._after(rp)
    print(worst)
    assert worst["x"] <= tol_x and worst["v"] <= tol_v and worst["P"] <= tol_P, worst
    assert worst["v_diffpath"] <= 10 * W.vtol and worst["x_diffpath"] <= 10 * W.vtol * 1e-3, worst
    assert worst["diff_steps"] <= max_diff_steps * steps, worst
    return W, worst


def _with_native(flag, build):
    import os

    old = os.environ.get(rn.ENV)
    os.environ[rn.ENV] = "1" if flag else "0"
    try:
        return build()
    finally:
        if old is None:
            os.environ.pop(rn.ENV)
        else:
            os.environ[rn.ENV] = old


@pytest.mark.parametrize("deg", [20.0, 35.0])
def test_step_block_on_incline_lockstep(deg):
    def make(native):
        def build():
            Rp = expm_so3([0.0, -np.radians(deg), 0.0])
            hx = np.array([0.05, 0.04, 0.02])
            b = FreeBody("block", 0.3, box_inertia(0.3, hx), Rp, Rp @ np.array([0.0, 0.0, hx[2]]),
                         geoms=[Geom("box", hx, material="b")])
            return RigidWorld(static=[Geom("plane", R=Rp, material="p")], bodies=[b],
                              materials=Materials({("p", "b"): (0.5, 0.0)}))
        return _with_native(native, build)

    _lockstep(make, 400)


def test_step_stack_and_bounce_lockstep():
    def make(native):
        def build():
            hx = np.array([0.03, 0.03, 0.02])
            bodies = [FreeBody(f"b{i}", 0.2, box_inertia(0.2, hx), expm_so3([0.0, 0.0, 0.1 * i]),
                               [0.002 * i, 0.0, hx[2] * (2 * i + 1) + 0.004 * i], geoms=[Geom("box", hx, material="w")])
                      for i in range(3)]
            bodies.append(FreeBody("ball", 0.05, np.eye(3) * 0.4 * 0.05 * 0.02 ** 2, np.eye(3), [0.2, 0.0, 0.1],
                                   geoms=[Geom("sphere", 0.02, material="s")], w=[0.0, 3.0, 0.0]))
            return RigidWorld(static=[Geom("plane", material="t")], bodies=bodies,
                              materials=Materials({("t", "w"): (0.5, 0.0), ("w", "w"): (0.5, 0.0), ("t", "s"): (0.3, 0.6)}))
        return _with_native(native, build)

    # a stack of boxes is statically indeterminate (four corners per face): the impulse split over the corners is not
    # unique and round-off moves it (relative 1e-4) while the motion (J^T P) agrees to round-off
    _lockstep(make, 600, tol_P=1e-3)


@needs_panda
def test_step_panda_on_table_with_limits_and_cup_lockstep():
    """The dynamic Panda (hull cores, self-collision, joint limits) falling onto the table next to a free glass box
    held by nothing (it falls and lands too), driven by the same torques: the arm's coupled step, the bodies, the limits
    and the projection in one world."""
    from src.robot.coupling import DynamicPanda
    from src.robot.panda_collision import HOME

    def make(native):
        def build():
            R = DynamicPanda(HOME, 0.03)
            hx = np.array([0.02, 0.02, 0.03])
            cup = FreeBody("cup", 0.1, box_inertia(0.1, hx), expm_so3([0.1, 0.0, 0.0]), [0.45, 0.0, 0.08],
                           geoms=[Geom("box", hx, material="glass")])
            R.enable_contact(static=[Geom("plane", p=[0.0, 0.0, 0.05], material="table")], bodies=[cup],
                             materials=Materials({("table", "arm"): (0.4, 0.2), ("table", "pad"): (0.4, 0.0, 1.3e6),
                                                  ("table", "glass"): (0.4, 0.0), ("arm", "glass"): (0.3, 0.0),
                                                  ("pad", "glass"): (0.5, 0.0, 1.3e6)}))
            R.world._robot = R
            return R.world
        return _with_native(native, build)

    def drive(k, W):
        R = W._robot
        M, hb = R.dyn.terms(R.z, R.zd)
        tau = hb * 0.3 + np.sin(0.02 * k) * np.array([2, 4, 2, 4, 1, 1, 1, 5.0])
        return dict(z=R.z, zd=R.zd, tau=tau, terms=(M, hb))

    def make_and_hook(native):
        W = make(native)
        W._after = lambda r: W._robot.commit(r.z1, r.zd1, np.zeros(8))   # the arm goes on with the reference result
        return W

    _lockstep(make_and_hook, 450, drive, tol_x=1e-12, tol_v=1e-10)
