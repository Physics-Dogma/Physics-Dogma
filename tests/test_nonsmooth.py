"""Rigid-rigid contact and joint limits of Phase 3 (src/robot/nonsmooth.py, nonsmooth_kernels.py, collision.py,
gjk.py, panda_collision.py): the Moreau-Jean step against analytic solutions and the laws it must satisfy. The longer
checks with all numbers are ``scripts/robot/validate_rigid_contact.py`` (results/panda_dynamics/phase3)."""

from __future__ import annotations

import numpy as np
import pytest

from src.grasp.dynamic_carry import box_inertia
from src.robot.collision import Geom, collide
from src.robot.nonsmooth import FreeBody, Materials, RigidWorld, expm_so3
from src.robot.panda import PANDA_XML

G = 9.80665
needs_panda = pytest.mark.skipif(not PANDA_XML.exists(), reason="third_party Panda model missing")


def _block_on_incline(deg, mu=0.5, T=0.6, h=1e-3):
    th = np.radians(deg)
    Rp = expm_so3([0.0, -th, 0.0])
    hx = np.array([0.05, 0.04, 0.02])
    x0 = Rp @ np.array([0.0, 0.0, hx[2]])
    b = FreeBody("block", 0.3, box_inertia(0.3, hx), Rp, x0, geoms=[Geom("box", hx, material="b")])
    W = RigidWorld(static=[Geom("plane", R=Rp, material="p")], bodies=[b], materials=Materials({("p", "b"): (mu, 0.0)}))
    s = []
    for _ in range(int(round(T / h))):
        W.commit(W.step(h=h))
        s.append(-(Rp.T @ (b.x - x0))[0])
    t = h * np.arange(1, len(s) + 1)
    return t, np.asarray(s)


@pytest.mark.parametrize("deg", [20.0, 26.0])
def test_block_sticks_below_the_friction_angle(deg):
    _, s = _block_on_incline(deg)
    assert abs(s[-1]) < 1e-7        # atan(0.5) = 26.57 deg; the creep is bounded by the solver's velocity tolerance


@pytest.mark.parametrize("deg", [27.0, 35.0])
def test_block_slides_with_coulomb_acceleration(deg):
    t, s = _block_on_incline(deg)
    th = np.radians(deg)
    a = G * (np.sin(th) - 0.5 * np.cos(th))
    m = t > 0.1
    assert 2.0 * np.polyfit(t[m], s[m], 2)[0] == pytest.approx(a, rel=1e-6)


@pytest.mark.parametrize("deg", [20.0, 70.0])
def test_sphere_rolls_or_slides_on_incline(deg):
    """Rotational coupling of a free body through the contact: rolling without slipping a = 5/7 g sin, alpha = a / r
    (tan <= 7/2 mu); above, sliding a = g (sin - mu cos), alpha = 5/2 mu g cos / r."""
    th, mu, r, m, h = np.radians(deg), 0.5, 0.02, 0.1, 1e-3
    Rp = expm_so3([0.0, -th, 0.0])
    x0 = Rp @ np.array([0.0, 0.0, r])
    b = FreeBody("ball", m, np.eye(3) * 0.4 * m * r * r, Rp, x0, geoms=[Geom("sphere", r, material="b")])
    W = RigidWorld(static=[Geom("plane", R=Rp, material="p")], bodies=[b], materials=Materials({("p", "b"): (mu, 0.0)}))
    for _ in range(300):
        W.commit(W.step(h=h))
    v = -(Rp.T @ b.v)[0]
    w = abs(float(b.w @ (Rp @ np.array([0.0, 1.0, 0.0]))))
    roll = np.tan(th) <= 3.5 * mu
    a = 5.0 / 7.0 * G * np.sin(th) if roll else G * (np.sin(th) - mu * np.cos(th))
    al = a / r if roll else 2.5 * mu * G * np.cos(th) / r
    assert v == pytest.approx(a * 0.3, rel=1e-9) and w == pytest.approx(al * 0.3, rel=1e-9)


def test_free_body_contact_rows_are_point_velocities():
    """The contact rows of a free body give the velocity of the contact point, v + w x (p - x)."""
    rng = np.random.default_rng(5)
    b = FreeBody("b", 1.0, np.eye(3), expm_so3(rng.normal(size=3)), rng.normal(size=3), geoms=[Geom("sphere", 0.1)])
    W = RigidWorld(bodies=[b])
    v, w, p = rng.normal(size=3), rng.normal(size=3), rng.normal(size=3)
    D = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    rows = W._point_rows("b", 0, p, None, None, [b.state()], D)
    assert np.abs(rows @ np.concatenate([v, w]) - D @ (v + np.cross(w, p - b.x))).max() < 1e-14


def test_bounce_newton_law_and_first_order_apex():
    e, h0, r = 0.5, 0.5, 0.02
    apex = {}
    for h in (1e-3, 2.5e-4):
        b = FreeBody("ball", 0.05, np.eye(3) * 0.4 * 0.05 * r * r, np.eye(3), [0, 0, r + h0], geoms=[Geom("sphere", r, material="s")])
        W = RigidWorld(static=[Geom("plane", material="t")], bodies=[b], materials=Materials({("t", "s"): (0.3, e)}))
        z, vz = [], []
        for _ in range(int(round(0.9 / h))):
            res = W.step(h=h)
            for c in res.contacts:
                if c["index_set"] and c["u0n"] < -0.5:
                    assert -c["u1"][0] / c["u0n"] == pytest.approx(e, abs=1e-12)   # Newton's impact law
            W.commit(res)
            z.append(b.x[2] - r)
            vz.append(b.v[2])
        apex[h] = next(z[i] for i in range(1, len(z)) if vz[i - 1] > 0 and vz[i] <= 0)
    err = {h: abs(a - h0 * e * e) / (h0 * e * e) for h, a in apex.items()}
    assert err[1e-3] < 0.03 and err[2.5e-4] < 0.6 * err[1e-3]          # first order in the step


def test_stack_rests_without_drift():
    hx = np.array([0.03, 0.03, 0.02])
    bodies = [FreeBody(f"b{i}", 0.2, box_inertia(0.2, hx), np.eye(3), [0.002 * i, 0.0, hx[2] * (2 * i + 1)],
                       geoms=[Geom("box", hx, material="w")]) for i in range(3)]
    W = RigidWorld(static=[Geom("plane", material="t")], bodies=bodies, materials=Materials({("t", "w"): (0.5, 0.0), ("w", "w"): (0.5, 0.0)}))
    x0 = np.array([b.x.copy() for b in bodies])
    for k in range(2000):
        W.commit(W.step(h=1e-3))
    assert np.abs(np.array([b.x for b in bodies]) - x0).max() < 1e-9
    assert max(np.linalg.norm(b.v) for b in bodies) < 1e-9


def test_box_box_compiled_matches_python():
    from src.robot import collision as C

    rng = np.random.default_rng(1)
    for k in range(400):
        h1, h2 = rng.uniform(0.005, 0.05, 3), rng.uniform(0.005, 0.05, 3)
        R1, R2 = expm_so3(rng.normal(size=3)), expm_so3(rng.normal(size=3) * 0.05)
        c1 = rng.normal(size=3) * 0.01
        c2 = c1 + R1 @ np.array([0, 0, h1[2] + h2[2]]) + rng.normal(size=3) * 0.01
        C.USE_COMPILED = False
        a = collide(Geom("box", h1), R1, c1, Geom("box", h2), R2, c2, 0.003)
        C.USE_COMPILED = True
        b = collide(Geom("box", h1), R1, c1, Geom("box", h2), R2, c2, 0.003)
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert np.abs(x.p - y.p).max() < 1e-14 and np.abs(x.n - y.n).max() < 1e-14 and abs(x.g - y.g) < 1e-14


def test_pgs_and_newton_python_reference_match_numba():
    from src.robot.nonsmooth_kernels import newton_ac, pgs

    rng = np.random.default_rng(3)
    J = rng.normal(size=(9, 7))
    G_ = J @ np.linalg.inv(np.diag(rng.uniform(1, 3, 7))) @ J.T + 1e-9 * np.eye(9)
    c = rng.normal(size=9)
    bs, bz, mu = np.array([0, 3, 6]), np.array([3, 3, 3]), np.array([0.5, 0.3, 0.8])
    P1, P2 = np.zeros(9), np.zeros(9)
    n1 = pgs(G_, c, bs, bz, mu, P1, 50, 0.0, 3, np.zeros(50))
    n2 = pgs.py_func(G_, c, bs, bz, mu, P2, 50, 0.0, 3, np.zeros(50))
    assert n1 == n2 and np.abs(P1 - P2).max() < 1e-12
    a, b = newton_ac(G_, c, bs, bz, mu, P1, 1e-12, 30), newton_ac.py_func(G_, c, bs, bz, mu, P1, 1e-12, 30)
    assert np.abs(a[0] - b[0]).max() < 1e-10


# ----------------------------------------------------------------------------- the arm
def _robot(**kw):
    from src.robot.coupling import DynamicPanda
    from src.robot.panda_collision import HOME

    R = DynamicPanda(HOME, 0.03)
    R.enable_contact(**kw)
    return R


@needs_panda
def test_no_contact_step_is_the_phase2_step_bit_for_bit():
    from src.robot.coupling import DynamicPanda
    from src.robot.panda_collision import HOME

    A, B = DynamicPanda(HOME, 0.03), _robot(static=[Geom("plane", p=[0, 0, -1.0], material="table")])
    for k in range(200):
        for R in (A, B):
            M, hb = R.dyn.terms(R.z, R.zd)
            tau = hb + np.sin(0.01 * k) * np.array([1, 1, 1, 1, 0.2, 0.2, 0.2, 0.0])
            R.commit(*R.advance(tau, M, hb), tau)
        assert np.array_equal(A.z, B.z) and np.array_equal(A.zd, B.zd)


@needs_panda
@pytest.mark.parametrize("j,side", [(6, -1), (7, 1)])
def test_joint_limit_constraint_torque_equals_the_push(j, side):
    R = _robot(static=[], self_collision=False)
    lo, hi = R.joint_limits()
    lim = hi[j] if side > 0 else lo[j]
    R.z[j] = lim - side * 0.02
    push = 2.0 if j < 7 else 5.0
    for _ in range(1500):
        M, hb = R.dyn.terms(R.z, R.zd)
        tau = hb.copy()
        tau[j] += side * push
        R.commit(*R.advance(tau, M, hb), tau)
        assert side * (R.z[j] - lim) <= 1e-9            # never beyond the limit
    P = sum(l["P"] for l in R.last.limits if l["coord"] == j)
    assert -side * P / 1e-3 == pytest.approx(-side * push, rel=1e-6)


@needs_panda
def test_arm_falls_on_table_newton_law_energy_identity_and_no_energy_gain():
    from src.robot.panda_collision import panda_geoms  # noqa: F401  (geometry built by enable_contact)

    e = 0.5
    R = _robot(static=[], self_collision=True)
    Rw, pw = R.poses()
    zmin = min((g.verts @ (Rw[b] @ g.R).T + (Rw[b] @ g.p + pw[b]))[:, 2].min() - g.size[0]
               for b, g in R.geoms if b >= 0 and g.kind == "hull")
    R.enable_contact(static=[Geom("plane", p=[0, 0, zmin - 0.03], material="table")],
                     materials=Materials({("table", "arm"): (0.4, e), ("table", "pad"): (0.4, e)}))
    E, hit = [], False
    for k in range(450):
        M, hb = R.dyn.terms(R.z, R.zd)
        E.append(sum(R.dyn.energy(R.z, R.zd)))
        z1, zd1 = R.advance(np.zeros(8), M, hb)
        res = R.pending
        if any(c["P"][0] > 0 for c in res.contacts):
            hit = True
            Wm = M + 1e-3 * R.dyn.D
            zf = R.dyn.step(R.z, R.zd, np.zeros(8), 1e-3, terms=(M, hb))[1]
            dT = 0.5 * zd1 @ Wm @ zd1 - 0.5 * zf @ Wm @ zf
            assert dT == pytest.approx(0.5 * (zd1 + zf) @ res.impulse_gen, rel=1e-8, abs=1e-10)
            assert dT <= 1e-12
            for c in res.contacts:
                if c["index_set"] and c["P"][0] > 0 and c["u0n"] < -0.1:
                    assert c["u1"][0] == pytest.approx(-e * c["u0n"], abs=1e-6)
        R.commit(z1, zd1, np.zeros(8))
    assert hit
    assert np.diff(E).max() <= 0.0


@needs_panda
def test_panda_hulls_contain_no_more_than_the_meshes():
    from src.robot.panda_collision import fit_report

    r = fit_report()
    for body, hs in r["hulls"].items():
        for h in hs:
            assert h["rounded_max_inside_mm"] < 1e-6     # the rounded hull never extends beyond the mesh
            assert h["rounded_max_outside_mm"] < 1.5     # corners cut by at most the rounding (2 mm radius)


@needs_panda
def test_batched_arm_jacobians_equal_point_jacobian():
    from src.robot.collision import Contact

    R = _robot(static=[Geom("plane", p=[0, 0, -1.0], material="table")])
    W = R.world
    rng = np.random.default_rng(11)
    z = R.z + np.concatenate([rng.normal(scale=0.3, size=7), [0.0]])
    poses = R.dyn.poses(z)
    cands = [(ip, Contact(rng.normal(scale=0.3, size=3) + [0.3, 0, 0.5], np.array([0, 0, 1.0]), 0.0))
             for ip in range(len(W.pairs)) if W.pairs[ip][3] == "a"][:12]
    jac = W._arm_point_jacobians(cands, z, poses)
    assert jac
    for (q, side), Jv in jac.items():
        pr = W.pairs[cands[q][0]]
        owner = pr[1] if side == 0 else pr[4]
        ref, _ = R.dyn.point_jacobian(z, R.dyn.tree.names[W.arm_geoms[owner][0]], cands[q][1].p, poses)
        assert np.abs(Jv - ref).max() < 1e-14
