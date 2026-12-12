"""Our implementation of MuJoCo's cloth algorithm (src/cloth/mj_reference.py) against MuJoCo 3.16 itself, on identical models
(MuJoCo's compiled flexcomp grid: its vertices, triangles, masses; our exact ports of its 3.16 membrane and bending compile, which
reproduce MuJoCo's compiled arrays to round-off). MuJoCo is used here only as the reference; the simulator never calls it.

MuJoCo's solve of the smooth acceleration without contacts is an iterative PCG capped at ``iterations``; the models raise
``iterations`` so that it converges (with the default 100 it stops early for this stiffness; ours is a direct solve)."""

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from src.cloth.mj_model import MJClothModel, flap_stencils, mujoco_bending, mujoco_isotropic_metric, pack_metric  # noqa: E402
from src.cloth import mj_ccd  # noqa: E402
from src.cloth.mj_reference import (BOX, CAPSULE, MESH, PLANE, SPHERE, ArmBody, ArmTerms, ClothMJPython, ContactSpec, Geom,  # noqa: E402
                                    MJOptions)
from src.robot.panda import PANDA_XML  # noqa: E402

ASSETS = PANDA_XML.parent / "assets"     # the Menagerie's Franka meshes

E, NU, T = 2.08e8, 0.0, 3.5e-5         # isotropic stand-in (membrane E t = 7.3e3 N/m)


def _flex(n, pos, radius, extra="", contact='<contact selfcollide="none"/>', euler="0 0 0", L=0.25, mass=0.0065):
    sp = L / (n - 1)
    return (f'<flexcomp name="c" type="grid" count="{n} {n} 1" spacing="{sp} {sp} {sp}" pos="{pos}" euler="{euler}" '
            f'radius="{radius}" dim="2" mass="{mass}">{extra}<elasticity young="{E}" poisson="{NU}" thickness="{T}" '
            f'elastic2d="both"/>{contact}</flexcomp>')


def _ours(m, d, radius, geoms, opt=None, flex=None, self_collide=False, arm_diag=None):
    X = d.flexvert_xpos.copy()
    tris = m.flex_elem.reshape(-1, 3)
    bid = m.flex_vertbodyid
    mass = m.body_mass[bid].copy()
    pinned = [i for i in range(len(X)) if m.body_dofnum[bid[i]] == 0]
    mass[pinned] = 1.0
    mdl = MJClothModel(X, X[:, :2], tris, mass, iso=(E, NU, T), bending="mujoco", radius=radius)
    eng = ClothMJPython(mdl, geoms, opt or MJOptions(timestep=m.opt.timestep, gravity=tuple(m.opt.gravity)), flex, self_collide,
                        None, pinned or None, arm_diag)
    return eng, pinned


def _xml(body, opt='timestep="0.002" iterations="5000"'):
    return f'<mujoco><option {opt} integrator="discrete" gravity="0 0 -9.81"/><worldbody>{body}</worldbody></mujoco>'


def _positions(m, d):
    mujoco.mj_kinematics(m, d)
    mujoco.mj_flex(m, d)
    return d.flexvert_xpos.copy()


def test_compile_ports_match_mujoco():
    m = mujoco.MjModel.from_xml_string(_xml(_flex(7, "0 0 0.3", 0.001)))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    X, tris = d.flexvert_xpos.copy(), m.flex_elem.reshape(-1, 3)
    assert np.abs(pack_metric(mujoco_isotropic_metric(X, tris, E, NU, T)) - m.flex_stiffness.reshape(-1, 21)[:, :6]).max() < 1e-12 * \
        np.abs(m.flex_stiffness).max()
    edges, flaps = flap_stencils(tris)
    assert np.array_equal(edges, m.flex_edge.reshape(-1, 2)) and np.array_equal(flaps[:, 2:], m.flex_edgeflap.reshape(-1, 2))
    b = m.flex_bending.reshape(-1, 17)
    assert np.abs(mujoco_bending(X, flaps, None, E, NU, T) - b).max() < 1e-12 * np.abs(b).max()


def test_hanging_cloth_matches_mujoco():
    """9 x 9 cloth pinned at two corners swinging under gravity (no contact): 200 steps, positions within 1e-8 m."""
    m = mujoco.MjModel.from_xml_string(_xml(_flex(9, "0 0 0.3", 0.001, extra='<pin id="0 72"/>')))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    eng, pinned = _ours(m, d, 0.001, [])
    assert pinned == [0, 72]
    assert abs(eng.meaninertia - m.stat.meaninertia) < 1e-12 * m.stat.meaninertia
    for k in range(200):
        mujoco.mj_step(m, d)
        eng.step()
        assert np.abs(_positions(m, d) - eng.x).max() < 1e-8


def test_cantilever_matches_mujoco():
    """A strip clamped along one edge sagging under gravity (membrane and bending)."""
    n = 9
    m = mujoco.MjModel.from_xml_string(_xml(_flex(n, "0 0 0.3", 0.001, extra=f'<pin gridrange="0 0 0 {n - 1}"/>', L=0.05)))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    eng, _ = _ours(m, d, 0.001, [])
    for k in range(300):
        mujoco.mj_step(m, d)
        eng.step()
    assert np.abs(_positions(m, d) - eng.x).max() < 1e-8
    assert np.abs(eng.x - eng.mdl.X).max() > 1e-3          # it did sag


@pytest.mark.parametrize("kind", ["sphere", "box", "capsule"])
def test_cloth_dropped_on_primitive_matches_mujoco(kind):
    """Cloth falling on a sphere / rotated box / tilted capsule, MuJoCo's default contact parameters: the same contacts and
    Newton iterations every step, positions within 1e-8 m over 250 steps."""
    g = {"sphere": '<geom type="sphere" size="0.06" pos="0.01 0.005 0.1"/>',
         "box": '<geom type="box" size="0.05 0.04 0.03" pos="0.01 0.005 0.13" euler="10 5 20"/>',
         "capsule": '<geom type="capsule" size="0.02 0.08" pos="0.01 0.005 0.14" euler="80 10 0"/>'}[kind]
    m = mujoco.MjModel.from_xml_string(_xml(g + _flex(9, "0 0 0.2", 0.003)))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    gt = {2: SPHERE, 6: BOX, 3: CAPSULE}[int(m.geom_type[0])]
    size = {SPHERE: (m.geom_size[0][0],), BOX: tuple(m.geom_size[0]), CAPSULE: tuple(m.geom_size[0][:2])}[gt]
    eng, _ = _ours(m, d, 0.003, [Geom(gt, size, d.geom_xpos[0].copy(), d.geom_xmat[0].reshape(3, 3).copy())])
    ncon = 0
    for k in range(250):
        mujoco.mj_step(m, d)
        info = eng.step()
        assert d.ncon == info.n_contacts
        assert d.solver_niter[0] == info.newton
        assert np.abs(_positions(m, d) - eng.x).max() < 1e-8
        ncon = max(ncon, d.ncon)
    assert ncon > 10


def test_pinch_between_slide_boxes_matches_mujoco():
    """A hanging 21 x 21 cloth with the measured mass (6.5 g) pinched at a corner by two boxes on slide joints pushed together
    with 30 N (the boxes' coordinates are in the same solve, as the arm in the scene). One step from MuJoCo's state agrees to
    round-off (MuJoCo's line search is inexact: where the two stop the Newton iterations at different points within the
    tolerance the step differs by about 1e-9 m); over many steps the swinging, pinched cloth amplifies such differences."""
    r, solref, solimp = 0.001, "0.0001 1", ".95 .99 .0001 0.5 2"
    pads = "".join(f'<body name="pad{s}" pos="0 {sg * (0.002 + r + 1e-5)} 0"><joint type="slide" axis="0 1 0"/>'
                   f'<geom type="box" size="0.009 0.002 0.009" mass="0.1" solref="{solref}" solimp="{solimp}" friction="0.5"/></body>'
                   for s, sg in (("L", -1), ("R", 1)))
    fl = _flex(21, "0.12 0 -0.12", r, euler="90 0 0", mass=0.1036 * 0.0625,
               contact=f'<contact selfcollide="none" solref="{solref}" solimp="{solimp}" friction="0.5"/>')
    xml = _xml(pads + fl, 'timestep="0.002" iterations="5000"').replace("</worldbody>", "</worldbody><contact><exclude body1=\"padL\" body2=\"padR\"/></contact>")
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    spec = ContactSpec(friction=0.5, solref=(1e-4, 1), solimp=(0.95, 0.99, 0.0001, 0.5, 2))
    geoms = [Geom(BOX, (0.009, 0.002, 0.009), d.geom_xpos[i].copy(), np.eye(3), spec, body=nm) for i, nm in ((0, "L"), (1, "R"))]
    Md = np.array([m.body_mass[1], m.body_mass[2]])
    eng, _ = _ours(m, d, r, geoms, flex=spec, arm_diag=Md)
    assert abs(eng.meaninertia - m.stat.meaninertia) < 1e-9 * m.stat.meaninertia
    worst, held = 0.0, 0
    for k in range(300):
        F = 30.0 * min(1.0, d.time / 0.05)
        d.qfrc_applied[0], d.qfrc_applied[1] = F, -F
        mujoco.mj_forward(m, d)
        eng.x, eng.v = d.flexvert_xpos.copy(), d.qvel[2:].reshape(-1, 3).copy()
        eng.qacc_warm = d.qacc_warmstart.copy()
        J = [np.zeros((3, 2)), np.zeros((3, 2))]
        J[0][1, 0] = J[1][1, 1] = 1.0
        for i in range(2):
            geoms[i].pos = d.geom_xpos[i].copy()
        bodies = {nm: ArmBody(d.geom_xpos[i].copy(), J[i], np.zeros((3, 2)), float(m.body_invweight0[1 + i, 0]))
                  for i, nm in enumerate("LR")}
        info = eng.step(arm=ArmTerms(np.diag(Md), np.array([F, -F]), d.qvel[:2].copy(), bodies))
        mujoco.mj_step(m, d)
        assert info.n_contacts == d.ncon
        worst = max(worst, float(np.abs(eng.x - _positions(m, d)).max()))
        held += d.ncon > 0
    assert worst < 1e-7
    assert held >= 295          # in contact from the third step on


def test_self_collision_matches_mujoco():
    """13 x 13 cloth with self-collision dropped on a small sphere and the floor: one step from MuJoCo's state agrees to MuJoCo's
    GJK tolerance (the closest points of two triangles: ours exact, MuJoCo's converged to ccd_tolerance), an occasional extra
    contact at a pair whose overlap is below that tolerance."""
    r = 0.004
    m = mujoco.MjModel.from_xml_string(_xml('<geom type="sphere" size="0.04" pos="0.01 0.005 0.1"/><geom type="plane" size="1 1 .1"/>'
                                            + _flex(13, "0 0 0.2", r, contact='<contact selfcollide="auto"/>')))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    eng, _ = _ours(m, d, r, [Geom(SPHERE, (0.04,), d.geom_xpos[0].copy()), Geom(PLANE, (1, 1, 0.1), d.geom_xpos[1].copy())],
                   self_collide=True)
    worst, nself, mismatch = 0.0, 0, 0
    for k in range(400):
        mujoco.mj_forward(m, d)
        eng.x, eng.v = d.flexvert_xpos.copy(), d.qvel.reshape(-1, 3).copy()
        eng.qacc_warm = d.qacc_warmstart.copy()
        info = eng.step()
        mujoco.mj_step(m, d)
        worst = max(worst, float(np.abs(eng.x - _positions(m, d)).max()))
        nself = max(nself, sum(1 for c in d.contact[:d.ncon] if c.geom[0] < 0 and c.geom[1] < 0))
        mismatch += info.n_contacts != d.ncon
    assert nself > 10
    assert worst < 5e-6
    assert mismatch <= 8


@pytest.mark.parametrize("mesh", ["finger_1.obj", "finger_0.obj", "hand.stl"])
def test_mesh_triangle_contacts_match_mujoco(mesh):
    """MuJoCo's mesh / flex-element collision (mjc_ConvexElem: GJK, gjkIntersect, EPA on the hull and the inflated triangle),
    ported in src/cloth/mj_ccd.py and cpp/cloth_mj/src/ccd.hpp, on the real Franka meshes: 2 x 2 flex grids (two triangles,
    radius 0.5 mm) at random positions on the hull surface. The same contacts as MuJoCo 3.16; distance, point and normal to
    round-off (bit-identical in practice); the C++ port equal to the Python port."""
    rt = 5e-4
    xml = (f'<mujoco><option integrator="discrete"/><asset><mesh name="m" file="{ASSETS / mesh}"/></asset><worldbody>'
           '<geom type="mesh" mesh="m" pos="0.01 0.02 -0.03" euler="20 -35 50"/>'
           f'<flexcomp name="c" type="grid" count="2 2 1" spacing="0.004 0.004 0.004" radius="{rt}" dim="2" mass="0.001">'
           '<contact selfcollide="none"/><edge equality="false"/></flexcomp></worldbody></mujoco>')
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    V = m.mesh_vert.astype(float)
    gp, gm = d.geom_xpos[0].copy(), d.geom_xmat[0].reshape(3, 3).copy()
    W = V @ gm.T + gp
    try:
        from src.cloth import _cloth_mj_native as cm
    except ImportError:
        cm = None
    rng = np.random.default_rng(0)
    tris, bid = m.flex_elem.reshape(-1, 3), m.flex_vertbodyid
    ncon = 0
    for trial in range(80):
        c = W[rng.integers(len(W))] + rng.normal(0, 0.002, 3)
        X = c + rng.normal(0, 0.003, (4, 3))
        for i in range(4):
            ja = m.body_jntadr[bid[i]]
            d.qpos[m.jnt_qposadr[ja]:m.jnt_qposadr[ja] + 3] = X[i] - m.body_pos[bid[i]]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_flex(m, d)
        mujoco.mj_collision(m, d)
        Xv = d.flexvert_xpos.copy()
        theirs = {int(max(d.contact[k].elem)): d.contact[k] for k in range(d.ncon)}
        for e, t in enumerate(tris):
            ours = mj_ccd.mesh_triangle(V, gp, gm, Xv[t[0]], Xv[t[1]], Xv[t[2]], rt)
            assert (e in theirs) == bool(ours)
            if cm is not None:
                n, dist, pos, nrm = cm.mesh_triangle(V, gp, gm, Xv[t[0]], Xv[t[1]], Xv[t[2]], rt, 0.0)
                assert n == len(ours)
                if n:
                    assert dist == ours[0][0] and np.array_equal(pos, ours[0][1]) and np.abs(np.array(nrm) - ours[0][2]).max() < 1e-15
            if ours:
                con = theirs[e]
                ncon += 1
                assert abs(con.dist - ours[0][0]) < 1e-15
                assert np.abs(con.pos - ours[0][1]).max() < 1e-15
                assert np.abs(con.frame[:3] - ours[0][2]).max() < 1e-14
    assert ncon > 50


@pytest.mark.parametrize("mesh", ["hand.stl", "finger_0.obj"])
def test_cloth_dropped_on_mesh_matches_mujoco(mesh):
    """A cloth falling on a real Franka mesh geom (MuJoCo collides it by its convex hull), MuJoCo's default contact parameters:
    the same contacts and Newton iterations every step, positions within 1e-7 m over 250 steps of the free run (worst 1.1e-8 m on
    finger_0, 2026-11-23: round-off of two runs growing over the steps; each pair's contact is bit-identical, see above)."""
    L, pos = (0.25, "0.0 0.0 0.13") if mesh == "hand.stl" else (0.06, "0.03 0.03 0.11")
    g = f'<geom type="mesh" mesh="m" pos="{pos}" euler="10 5 20"/>'
    xml = _xml(g + _flex(9, "0 0 0.2", 0.003, L=L)).replace("<worldbody>", f'<asset><mesh name="m" file="{ASSETS / mesh}"/></asset><worldbody>')
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    geom = Geom(MESH, (0, 0, 0), d.geom_xpos[0].copy(), d.geom_xmat[0].reshape(3, 3).copy(), verts=m.mesh_vert.astype(float))
    eng, _ = _ours(m, d, 0.003, [geom])
    ncon, worst = 0, 0.0
    for k in range(250):
        mujoco.mj_step(m, d)
        info = eng.step()
        assert d.ncon == info.n_contacts
        assert d.solver_niter[0] == info.newton
        worst = max(worst, float(np.abs(_positions(m, d) - eng.x).max()))
        ncon = max(ncon, d.ncon)
    print(f"{mesh}: largest position difference {worst:.2e} m, up to {ncon} contacts")
    assert worst < 1e-7
    assert ncon >= 4


def test_pinch_between_slide_meshes_matches_mujoco():
    """The pinch of test_pinch_between_slide_boxes_matches_mujoco with the real Franka pads (the Menagerie's finger_1.obj, collided
    by MuJoCo by its convex hull, one contact per pad and triangle) on the slide bodies, the scene's pad rows (rigid limit, refsafe
    off, elliptic cone, impratio 10, radius 0.5 mm): one step from MuJoCo's state agrees to round-off in every step. (MuJoCo itself
    loses this pinch: research.md 18.)"""
    r, solref, solimp = 5e-4, "0.000001 1", ".9 .95 .001 0.5 2"
    pads = "".join(f'<body name="pad{s}" pos="0 {sg * (r + 1e-5)} 0"><joint type="slide" axis="0 1 0"/>'
                   f'<geom type="mesh" mesh="pad" pos="0 0 -0.045" euler="0 0 {180 if sg < 0 else 0}" mass="0.1" solref="{solref}" '
                   f'solimp="{solimp}" friction="0.5"/></body>' for s, sg in (("L", -1), ("R", 1)))
    fl = _flex(21, "0.12 0 -0.12", r, euler="90 0 0", mass=0.1036 * 0.0625,
               contact=f'<contact selfcollide="none" solref="{solref}" solimp="{solimp}" friction="0.5"/>')
    xml = _xml(pads + fl, 'timestep="0.001" iterations="5000" cone="elliptic" impratio="10"><flag refsafe="disable"/></option><option ')
    xml = xml.replace("</worldbody>", '</worldbody><contact><exclude body1="padL" body2="padR"/></contact>')
    xml = xml.replace("<worldbody>", f'<asset><mesh name="pad" file="{ASSETS / "finger_1.obj"}"/></asset><worldbody>')
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    spec = ContactSpec(friction=0.5, solref=(1e-6, 1), solimp=(0.9, 0.95, 0.001, 0.5, 2))
    V = m.mesh_vert.astype(float)
    geoms = [Geom(MESH, (0, 0, 0), d.geom_xpos[i].copy(), d.geom_xmat[i].reshape(3, 3).copy(), spec, body=nm, verts=V)
             for i, nm in ((0, "L"), (1, "R"))]
    Md = np.array([m.body_mass[1], m.body_mass[2]])
    eng, _ = _ours(m, d, r, geoms, opt=MJOptions(timestep=1e-3, refsafe=False, cone="elliptic", impratio=10.0), flex=spec, arm_diag=Md)
    worst, ncon = 0.0, 0
    for k in range(60):
        F = 30.0 * min(1.0, d.time / 0.05)
        d.qfrc_applied[0], d.qfrc_applied[1] = F, -F
        mujoco.mj_forward(m, d)
        eng.x, eng.v = d.flexvert_xpos.copy(), d.qvel[2:].reshape(-1, 3).copy()
        eng.qacc_warm = d.qacc_warmstart.copy()
        J = [np.zeros((3, 2)), np.zeros((3, 2))]
        J[0][1, 0] = J[1][1, 1] = 1.0
        for i in range(2):
            geoms[i].pos, geoms[i].R = d.geom_xpos[i].copy(), d.geom_xmat[i].reshape(3, 3).copy()
        bodies = {nm: ArmBody(d.geom_xpos[i].copy(), J[i], np.zeros((3, 2)), float(m.body_invweight0[1 + i, 0]))
                  for i, nm in enumerate("LR")}
        info = eng.step(arm=ArmTerms(np.diag(Md), np.array([F, -F]), d.qvel[:2].copy(), bodies))
        mujoco.mj_step(m, d)
        assert info.n_contacts == d.ncon
        worst = max(worst, float(np.abs(eng.x - _positions(m, d)).max()))
        ncon += d.ncon
    assert worst < 1e-7
    assert ncon > 50
