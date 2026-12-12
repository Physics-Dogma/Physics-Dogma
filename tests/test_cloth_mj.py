"""MuJoCo-algorithm cloth step: the C++ engine (cpp/cloth_mj) against its Python reference (src/cloth/mj_reference.py), and the
model's MuJoCo form against the textbook energies. Same algorithm: same contacts, same Newton iterations, positions to round-off
(a different summation order can move the stop of a Newton iteration by the tolerance, then the paths stay within it)."""

import numpy as np
import pytest

from src.cloth.mesh import grid_sheet
from src.cloth.mj_model import MJ_EDGES, MJClothModel, membrane_metric, model_from_mesh
from src.cloth.mj_native import ClothMJ, available
from src.cloth.mj_reference import (BOX, CAPSULE, CYLINDER, MESH, PLANE, SPHERE, ArmBody, ArmTerms, ClothMJPython, ContactSpec, Geom,
                                    MJOptions, make_frame)
from src.cloth.scene import gripper_hulls
from src.cloth.params import ClothParams

native = pytest.mark.skipif(not available(), reason="cloth_mj module not built (scripts/build/build_cloth_mj_native.py)")


def rot(ax, ang):
    ax = np.asarray(ax, float) / np.linalg.norm(ax)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def test_membrane_metric_is_the_stvk_energy():
    """W = 1/4 s^T K s equals the orthotropic StVK energy of the Green strain for a random deformation of a random triangle."""
    rng = np.random.default_rng(1)
    uv = rng.random((3, 2)) * 0.01
    X = np.c_[uv, np.zeros(3)]
    tris = np.array([[0, 1, 2]])
    C = (6.3e3, 8.3e3, 1.2e3, 51.1)
    K = membrane_metric(uv, tris, C)[0]
    x = X + rng.standard_normal((3, 3)) * 1e-4
    s = np.array([np.sum((x[i] - x[j]) ** 2) - np.sum((X[i] - X[j]) ** 2) for i, j in MJ_EDGES])
    Dm = np.c_[uv[1] - uv[0], uv[2] - uv[0]]
    F = np.c_[x[1] - x[0], x[2] - x[0]] @ np.linalg.inv(Dm)
    E = 0.5 * (F.T @ F - np.eye(2))
    A0 = 0.5 * abs(np.linalg.det(Dm))
    W = A0 * (0.5 * C[0] * E[0, 0] ** 2 + 0.5 * C[1] * E[1, 1] ** 2 + C[2] * E[0, 0] * E[1, 1] + 2 * C[3] * E[0, 1] ** 2)
    assert abs(0.25 * s @ K @ s - W) < 1e-12 * W


def test_membrane_forces_and_metric_by_finite_differences():
    mesh = grid_sheet(0.05, 0.05, 4, 4)
    mdl = model_from_mesh(mesh, ClothParams())
    rng = np.random.default_rng(2)
    x = mesh.X * 1.002 + rng.standard_normal(mesh.X.shape) * 1e-4
    W, f, ev, ten = mdl.membrane(x)
    eps = 1e-8
    for i, k in ((3, 0), (5, 2), (10, 1)):
        xp, xm = x.copy(), x.copy()
        xp[i, k] += eps
        xm[i, k] -= eps
        fd = -(mdl.membrane(xp)[0] - mdl.membrane(xm)[0]) / (2 * eps)
        assert abs(fd - f[i, k]) < 1e-6 * np.abs(f).max()
    # in tension (all edges stretched) the metric is the exact Hessian
    Hb = mdl.membrane_hessian_blocks(ev, ten)
    t = 4
    a, b = 0, 2
    i, j = mdl.tris[t, a], mdl.tris[t, b]
    if np.all(ten[t] > 0):
        x2 = x.copy()
        x2[j, 1] += eps
        e2 = np.stack([x2[mdl.tris[:, p]] - x2[mdl.tris[:, q]] for p, q in MJ_EDGES], axis=1)[t]
        s2 = np.einsum("ek,ek->e", e2, e2) - mdl.L2[t]
        ten2 = mdl.K[t] @ s2
        gi = np.zeros(3)
        sg = {MJ_EDGES[e][0]: [], MJ_EDGES[e][1]: []}
        for e, (p, q) in enumerate(MJ_EDGES):
            if p == a:
                gi += ten2[e] * e2[e]
            if q == a:
                gi -= ten2[e] * e2[e]
        gi0 = np.zeros(3)
        for e, (p, q) in enumerate(MJ_EDGES):
            if p == a:
                gi0 += ten[t, e] * ev[t, e]
            if q == a:
                gi0 -= ten[t, e] * ev[t, e]
        assert np.allclose((gi - gi0) / eps, Hb[t, a, b][:, 1], rtol=1e-5, atol=1e-6 * np.abs(Hb[t]).max())


def _pair(mesh_fn, geoms_fn, opt=None, flex=None, self_collide=True, drag=None, pinned=None, arm_diag=None, radius=1e-3,
          bending="voronoi"):
    out = []
    for cls in (ClothMJPython, ClothMJ):
        mesh = mesh_fn()
        mdl = model_from_mesh(mesh, ClothParams(), bending=bending, radius=radius)
        out.append(cls(mdl, geoms_fn(), opt or MJOptions(timestep=1e-3), flex, self_collide, drag, pinned, arm_diag))
    return out


def _run(a, b, steps, check_newton=True, tol=1e-9, arm_fn=None):
    worst = 0.0
    nc = 0
    for k in range(steps):
        arm = arm_fn(a) if arm_fn else None
        ia = a.step(arm=arm)
        armb = arm_fn(b) if arm_fn else None
        ib = b.step(arm=armb)
        assert ia.n_contacts == ib.n_contacts
        if check_newton:
            assert ia.newton == ib.newton
        nc = max(nc, ia.n_contacts)
        worst = max(worst, float(np.abs(a.x - b.x).max()))
        assert worst < tol, (k, worst)
        for ga, gb in zip(ia.geom_force, ib.geom_force):
            assert np.allclose(ga, gb, atol=1e-6 + 1e-6 * np.abs(ga).max())
    return worst, nc


@native
@pytest.mark.parametrize("cone", ["pyramidal", "elliptic"])
@pytest.mark.parametrize("kind", [SPHERE, BOX, CAPSULE, PLANE, CYLINDER, MESH])
def test_cpp_matches_python_on_primitives(kind, cone):
    """A 9 x 9 sheet (orthotropic poplin, Voronoi bending, air drag) dropped on each primitive: same contacts and Newton
    iterations, positions to round-off."""
    geo = {SPHERE: lambda: [Geom(SPHERE, (0.02,), np.array([0.01, 0.012, -0.022]))],
           BOX: lambda: [Geom(BOX, (0.02, 0.015, 0.01), np.array([0.012, 0.01, -0.011]), rot([1, 2, 3], 0.3),
                              ContactSpec(friction=0.5))],
           CAPSULE: lambda: [Geom(CAPSULE, (0.008, 0.03), np.array([0.01, 0.01, -0.009]), rot([1, 0, 0], 1.5),
                                  ContactSpec(friction=0.161, priority=1))],
           PLANE: lambda: [Geom(PLANE, (1, 1, 1), np.array([0, 0, -0.004]), rot([1, 1, 0], 0.1))],
           CYLINDER: lambda: [Geom(CYLINDER, (0.012, 0.005), np.array([0.02, 0.02, -0.0052]), rot([0, 1, 0], 0.05))],
           # the Franka pad (hull of the Menagerie's finger_1.obj) with its gripping face up, tilted (MuJoCo's mesh path, GJK / EPA)
           MESH: lambda: [Geom(MESH, (0, 0, 0), np.array([0.02, 0.02 - 0.045, -0.003]), rot([1, 0, 0], -np.pi / 2) @ rot([0, 0, 1], 0.2),
                               ContactSpec(friction=0.5, priority=1), verts=gripper_hulls()["pad"])]}[kind]
    a, b = _pair(lambda: grid_sheet(0.04, 0.04, 9, 9), geo, drag=(1.204, 1.17),
                 opt=MJOptions(timestep=1e-3, cone=cone, impratio=10.0 if cone == "elliptic" else 1.0))
    worst, nc = _run(a, b, 120, tol=1e-9 if cone == "pyramidal" else 1e-8)
    assert nc > 0


@native
def test_cpp_matches_python_with_self_collision_and_pins():
    """A sheet folded onto itself (upper layer 1 mm above the lower, crease along v) settling on a plane, one corner pinned:
    many self-contacts."""
    def geo():
        return [Geom(PLANE, (1, 1, 1), np.array([0, 0, -0.0007]))]
    a, b = _pair(lambda: grid_sheet(0.04, 0.02, 9, 5), geo, pinned=[0], radius=0.6e-3)
    for e in (a, b):
        x = e.mdl.X.copy()
        up = x[:, 0] > 0.02 + 1e-9
        x[up, 0] = 0.04 - x[up, 0]
        x[up, 2] = 1.0e-3
        x[(np.abs(x[:, 0] - 0.02) < 1e-9), 2] = 0.5e-3
        e.x = x
    n_self = 0
    for k in range(150):
        ia, ib = a.step(), b.step()
        assert ia.n_contacts == ib.n_contacts
        n_self = max(n_self, sum(1 for c in a.contacts if c.geom < 0))
        assert np.abs(a.x - b.x).max() < 1e-8
    assert n_self > 0


@native
@pytest.mark.parametrize("pads", [BOX, MESH])
@pytest.mark.parametrize("cone", ["pyramidal", "elliptic"])
def test_cpp_matches_python_with_coupled_bodies(cone, pads):
    """Two force-driven pads on slide joints (generalised coordinates in the same solve) squeeze a hanging strip: boxes, or the
    Franka pads (hull of finger_1.obj, gripping faces towards each other, face centres at the slide positions)."""
    def geo():
        sp = ContactSpec(friction=0.5, solref=(1e-6, 1))
        if pads == MESH:
            V = gripper_hulls()["pad"] - np.array([0.0, 0.0, 0.045])
            return [Geom(MESH, (0, 0, 0), np.array([0.0, -0.0031, 0.0]), np.diag([-1.0, -1.0, 1.0]), sp, body="L", verts=V),
                    Geom(MESH, (0, 0, 0), np.array([0.0, 0.0031, 0.0]), np.eye(3), sp, body="R", verts=V)]
        return [Geom(BOX, (0.006, 0.002, 0.006), np.array([0.0, -0.0031, 0.0]), np.eye(3), sp, body="L"),
                Geom(BOX, (0.006, 0.002, 0.006), np.array([0.0, 0.0031, 0.0]), np.eye(3), sp, body="R")]
    opt = MJOptions(timestep=1e-3, refsafe=False, cone=cone, impratio=10.0 if cone == "elliptic" else 1.0)
    mesh_fn = lambda: grid_sheet(0.02, 0.03, 5, 7, origin=(-0.004, 0.0, 0.004), axes=[[1, 0], [0, 0], [0, -1]])  # noqa: E731
    a, b = _pair(mesh_fn, geo, opt=opt, flex=ContactSpec(friction=0.5, solref=(1e-6, 1)), arm_diag=np.array([0.05, 0.05]),
                 radius=1e-3)
    state = {id(a): [np.zeros(2), np.zeros(2), np.array([-0.0031, 0.0031])], id(b): [np.zeros(2), np.zeros(2), np.array([-0.0031, 0.0031])]}

    def arm_fn(e):
        q, qd, y0 = state[id(e)]
        for i in range(2):
            e.geoms[i].pos = np.array([0.0, y0[i] + q[i], 0.0])
        F = min(1.0, e.t / 0.02) * 2.0
        J = [np.zeros((3, 2)), np.zeros((3, 2))]
        J[0][1, 0] = 1.0
        J[1][1, 1] = 1.0
        bodies = {nm: ArmBody(np.array([0.0, y0[i] + q[i], 0.0]), J[i], np.zeros((3, 2)), 20.0) for i, nm in enumerate("LR")}
        return ArmTerms(np.diag([0.05, 0.05]), np.array([F, -F]), qd.copy(), bodies)

    ncon = 0
    # mesh pads: the 60 steps of the squeeze (afterwards the ejected strip flies freely and round-off grows, 1e-8 m at step 150)
    for k in range(150 if pads == BOX else 60):
        for e in (a, b):
            info = e.step(arm=arm_fn(e))
            q, qd, y0 = state[id(e)]
            qd += 1e-3 * info.a_arm
            q += 1e-3 * qd
        assert a.last.n_contacts == b.last.n_contacts
        assert np.abs(a.x - b.x).max() < 1e-8
        assert np.abs(state[id(a)][0] - state[id(b)][0]).max() < 1e-10
        ncon = max(ncon, a.last.n_contacts)
    # boxes hold the strip; the mesh pads (one contact per pad and triangle, MuJoCo's mesh path) squeeze it out, as in MuJoCo
    assert (a.last.n_contacts > 0) if pads == BOX else (ncon > 0)


def test_make_frame_is_orthonormal():
    for nrm in ([0, 0, 1], [0, 1, 0], [1, 2, 3], [0, -0.7, 0.1]):
        F = make_frame(np.asarray(nrm, float))
        assert np.allclose(F @ F.T, np.eye(3))
        assert np.allclose(F[0], np.asarray(nrm) / np.linalg.norm(nrm))


@native
@pytest.mark.parametrize("fold_ratio", [0.0, 10.0 / 3.0, 1e9])
@pytest.mark.parametrize("kind", [BOX, SPHERE])
def test_incremental_hessian_matches_python(kind, fold_ratio):
    """MuJoCo's incremental Newton Hessian in the C++ engine (rank-1 updates of the factor when rows change state,
    HessianIncremental; cone Hessians by rank-1 updates of a copy (fold_ratio 0), MuJoCo's fold rule (10/3), or always folded
    (1e9)): the same contacts, Newton iterations and positions as the Python reference, which refactorises at every iteration."""
    geo = {SPHERE: lambda: [Geom(SPHERE, (0.02,), np.array([0.01, 0.012, -0.022]))],
           BOX: lambda: [Geom(BOX, (0.02, 0.015, 0.01), np.array([0.012, 0.01, -0.011]), rot([1, 2, 3], 0.3),
                              ContactSpec(friction=0.5))]}[kind]
    a, b = _pair(lambda: grid_sheet(0.04, 0.04, 9, 9), geo, drag=(1.204, 1.17),
                 opt=MJOptions(timestep=1e-3, cone="elliptic", impratio=10.0, incremental=True, fold_ratio=fold_ratio))
    worst, nc = _run(a, b, 120, tol=1e-8)
    assert nc > 0


def test_scene_gripper_defaults():
    """User decision 2026-11-23: the real pad's bounding box (padbox) with gripper rows at timeconst 2e-4 s, refsafe off; the
    contact study modes other than "step" keep the rigid limit on the gripper."""
    from src.cloth.scene import ClothScene, SceneSettings
    s = SceneSettings()
    assert s.mj_gripper == "padbox" and s.mj_pad_timeconst == 2.0e-4 and s.mj_contact == "step"
    sc = ClothScene.__new__(ClothScene)
    sc.s = s
    assert not sc.mj_refsafe()
    tab, pad = ContactSpec(), ContactSpec()
    sc._mj_specs(tab, pad)
    assert pad.solref == (2.0e-4, 1.0) and tab.solref == (s.h, 1.0)
    s.mj_contact = "pads-rigid"
    tab, pad = ContactSpec(), ContactSpec()
    sc._mj_specs(tab, pad)
    assert pad.solref == (1.0e-6, 1.0)
    sc.s = SceneSettings()
    kinds = [(g[1], g[2]) for g in sc.gripper_geoms()]
    assert kinds == [("left_finger_pad", BOX), ("left_finger_body", MESH), ("right_finger_pad", BOX), ("right_finger_body", MESH),
                     ("hand", MESH)]


@native
def test_explicit_self_repulsion_separates_layers_and_conserves_momentum():
    tri = np.array([[0., 0., 0.], [0.02, 0., 0.], [0., 0.02, 0.]])
    x = np.vstack((tri, tri + [0.001, 0.001, 0.0006]))
    mass = 1e-5 * np.arange(1, 7)
    model = MJClothModel(x, x[:, :2], np.arange(6).reshape(2, 3), mass, bending="none", radius=0.0005)
    engine = ClothMJ(model, opt=MJOptions(gravity=(0., 0., 0.)))
    engine.e.self_repulsion_gain = 0.25
    result = engine.step(0.001)
    assert result.n_self == 1 and result.n_rows == 0
    assert engine.v[3:, 2].max() > 0 and engine.v[:3, 2].min() < 0
    np.testing.assert_allclose(mass @ engine.v, 0, atol=1e-15)
    engine.x = np.vstack((tri, tri + [0.001, 0.001, 0.003]))
    engine.v = np.zeros_like(x)
    separated = engine.step(0.001)
    assert separated.n_self == 0
    np.testing.assert_allclose(engine.v, 0, atol=1e-12)


@native
def test_additional_newton_guess_is_cost_guarded_and_used_only_once():
    mesh = grid_sheet(0.04, 0.04, 5, 5)
    mdl = model_from_mesh(mesh, ClothParams(), radius=0.001)
    floor = Geom(PLANE, (1, 1, 1), np.array([0., 0., -0.0008]))
    a, b = [ClothMJ(mdl, [floor], MJOptions(timestep=1e-3)) for _ in range(2)]
    a.step()
    b.step()
    b.e.set_warm_candidate(np.full_like(b.qacc_warm, 1.e6))
    a.step()
    trial = b.step()
    assert trial.prof["warm_used"] != 2
    np.testing.assert_array_equal(a.x, b.x)

    ref = a.step()
    b.e.set_warm_candidate(a.qacc_warm)
    trial = b.step()
    assert trial.prof["warm_used"] == 2 and trial.newton <= ref.newton
    np.testing.assert_allclose(a.x, b.x, atol=1e-9, rtol=0.)
    assert b.step().prof["warm_used"] != 2
