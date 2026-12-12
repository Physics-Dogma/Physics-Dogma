"""Fast checks of the LBM wind tunnel (src/aero/wind_tunnel.py) and the real-time airframe models
(src/aero/airframe.py). GPU checks are skipped without Warp / CUDA; table checks without the trained tables."""

import math

import numpy as np
import pytest

from src.aero import wind_tunnel as wt
from src.aero.airframe import DATA, MIRROR_Y, LiftingSurface, RcCessnaAirframe, X500Airframe, vlm_derivatives

needs_gpu = pytest.mark.skipif(not wt.warp_available(), reason="Warp / CUDA not available")


def _sphere(r, subdiv=3):
    import trimesh

    m = trimesh.creation.icosphere(subdivisions=subdiv, radius=r)
    return np.asarray(m.vertices), np.asarray(m.faces)


def test_lattice_moments():
    rho, u = 1.03, np.array([0.05, -0.02, 0.01])
    g = wt.equilibrium_shifted(rho, u)
    f = g + wt.W
    assert f.sum() == pytest.approx(rho, abs=1e-14)
    assert wt.C.T @ f == pytest.approx(rho * u, abs=1e-14)
    P = np.einsum("qa,qb,q->ab", wt.C, wt.C, f)
    assert P == pytest.approx(rho * np.outer(u, u) + rho / 3 * np.eye(3), abs=1e-14)
    G = np.einsum("kq,lq,q->kl", wt.H3, wt.H3, wt.W)
    assert G == pytest.approx(np.diag(1.0 / wt.H3_COEF), abs=1e-14)  # orthogonal third-order basis


def test_wall_interference_square_section():
    # small wing in a closed square section: Glauert's delta = 0.137
    assert wt.wall_interference_delta(1e-4, 1.0, 1.0) == pytest.approx(0.137, abs=0.002)


def test_voxelizer_defective_sphere_volume():
    """Open, partly inverted and duplicated triangles still give the sphere volume."""
    rng = np.random.default_rng(0)
    v, f = _sphere(0.1)
    f = f.copy()
    flip = rng.random(len(f)) < 0.3
    f[flip] = f[flip][:, ::-1]
    f = np.concatenate([f[rng.random(len(f)) > 0.03], f[rng.choice(len(f), 50)][:, ::-1]])
    vox = wt.voxelize([wt.MeshPart("s", v, f)], np.eye(3), (0.2, 0.2, 0.2), 0.01, (40, 40, 40))
    V = 4 / 3 * math.pi * 0.1**3
    assert vox.fine_volume[1] == pytest.approx(V, rel=0.02)
    assert vox.lattice_volume[1] == pytest.approx(V, rel=0.03)


def test_thin_plate_stays_closed():
    """A plate thinner than a cell must not leak (thin-sheet guard): two fluid regions remain."""
    import trimesh
    from scipy import ndimage

    b = trimesh.creation.box(extents=(0.0015, 0.5, 0.5))
    R = wt.axis_angle_matrix((0.3, 1.0, 0.5), 0.3)
    vox = wt.voxelize([wt.MeshPart("plate", np.asarray(b.vertices), np.asarray(b.faces))], R, (0.3, 0.3, 0.3),
                      0.01, (60, 60, 60))
    crop = vox.part[20:40, 20:40, 20:40] > 0
    _, n = ndimage.label(~crop, structure=ndimage.generate_binary_structure(3, 2))  # D3Q19 links
    assert n == 2


def test_tunnel_rotation_conventions():
    for a, b in ((0.0, 0.0), (0.3, 0.0), (0.2, -0.4), (1.4, 0.7)):
        d = wt.aircraft_direction(a, b)
        R = wt.tunnel_rotation(d)
        assert R @ R.T == pytest.approx(np.eye(3), abs=1e-12)
        assert np.linalg.det(R) == pytest.approx(1.0)
        assert R @ d == pytest.approx([-1.0, 0.0, 0.0], abs=1e-12)
        assert math.degrees(math.atan2(-d[2], d[0])) == pytest.approx(math.degrees(a))


def _small_case(backend):
    v, f = _sphere(3.3)
    parts = [wt.MeshPart("s", v, f)]
    shape = (28, 16, 16)
    vox = wt.voxelize(parts, np.eye(3), (9.2, 8.1, 7.9), 1.0, shape, use_gpu=backend == "warp")
    links = wt.link_geometry(parts, np.eye(3), (9.2, 8.1, 7.9), 1.0, vox.part, use_gpu=backend == "warp")
    t = wt.WindTunnel(shape, nu_lat=0.01, u_lat=0.06, smagorinsky=0.15, sponge_in=3, sponge_out=4, backend=backend,
                      ramp_steps=20, tau_bulk=0.8)
    t.set_body(vox.part, (8.7, 7.6, 7.4), links=links)
    t.step(40)
    return t.accumulated(), t.macroscopic(), links


@needs_gpu
def test_warp_matches_numpy_reference():
    fw, (rw, uw), lw = _small_case("warp")
    fn, (rn, un), ln = _small_case("numpy")
    assert np.abs(lw[1] - ln[1]).max() < 1e-4  # ray-cast wall distances
    assert np.abs(fw - fn).max() < 1e-5 * np.abs(fn).max()
    assert np.abs(uw - un).max() < 1e-6
    assert np.abs(rw - rn).max() < 1e-6


@needs_gpu
def test_coarse_sphere_drag():
    """Sphere, D = 8 cells, Re = 50 (steady): stored value of this solver, and within 20 % of Schiller-Naumann
    (coarse grid)."""
    D, re = 8, 50.0
    v, f = _sphere(0.5, 4)
    r, _ = wt.measure([wt.MeshPart("s", v, f)], np.eye(3), (4.0, 3.0, 3.0), 1.0 / D, (12 * D, 6 * D, 6 * D),
                      nu_lat=0.06 * D / re, area=math.pi / 4, length=1.0, t_min=2000, t_max=6000, window=400,
                      tol=2e-4)
    cd = r["CF_t"][0]
    sn = 24 / re * (1 + 0.15 * re**0.687)
    assert cd == pytest.approx(STORED_CD_D8_RE50, rel=0.01)
    assert cd == pytest.approx(sn, rel=0.2)
    assert abs(r["CF_t"][1]) < 1e-3 and abs(r["CF_t"][2]) < 1e-3


STORED_CD_D8_RE50 = 1.786


@needs_gpu
def test_symmetric_body_has_no_side_force():
    """A box pitched by 10 deg (mirror-symmetric in y): side force, roll and yaw moments vanish."""
    import trimesh

    b = trimesh.creation.box(extents=(1.0, 2.0, 0.15))
    R = wt.tunnel_rotation(wt.aircraft_direction(math.radians(10.0), 0.0))
    r, _ = wt.measure([wt.MeshPart("b", np.asarray(b.vertices), np.asarray(b.faces))], R, (2.5, 2.0, 1.5), 1 / 12,
                      (72, 48, 36), nu_lat=0.06 * 12 / 500, area=2.0, length=1.0, t_min=1500, t_max=1501,
                      window=500, tol=1e-9)
    cd = abs(r["CF_t"][0])
    assert abs(r["CF_b"][1]) < 1e-4 * cd
    assert abs(r["CM_b"][0]) < 1e-4 * cd and abs(r["CM_b"][2]) < 1e-4 * cd
    assert r["CF_t"][2] > 0.05  # lift at positive incidence


def test_vortex_lattice_flat_plate_slope():
    AR = 4.0
    le = np.array([[0.25, -AR / 2, 0.0], [0.25, AR / 2, 0.0]])
    surf = [LiftingSurface("w", le, np.array([1.0, 1.0]), "wing")]
    d = vlm_derivatives(surf, S=AR, b=AR, c=1.0, alphas_deg=[0.0], n_chord=6, span_step=0.2)
    helmbold = 2 * math.pi * AR / (2 + math.sqrt(AR * AR + 4))
    assert d["CLa"] == pytest.approx(helmbold, rel=0.07)
    D = d["D"][0].sum(axis=0)
    assert D[3, 0] < 0  # roll damping C_lp < 0
    assert D[1, 0] == pytest.approx(0.0, abs=1e-6)  # no side force from roll on a flat plate (symmetry)


x500_table = pytest.mark.skipif(not (DATA / "x500_airframe.npz").exists(), reason="x500 table not built")
cessna_table = pytest.mark.skipif(not (DATA / "rc_cessna_airframe.npz").exists(), reason="RC Cessna table not built")


@x500_table
def test_x500_model_sanity():
    m = X500Airframe()
    F, M = m.wrench(np.zeros(3))
    assert np.all(F == 0) and np.all(M == 0)
    v = np.array([8.0, 3.0, -2.0])
    F1, M1 = m.wrench(v)
    F2, M2 = m.wrench(2 * v)
    assert F2 == pytest.approx(4 * F1) and M2 == pytest.approx(4 * M1)
    assert np.dot(F1, v) < 0  # drag opposes the motion relative to the air
    Fm, Mm = m.wrench(v * np.array([1, -1, 1]))  # mirror image
    assert Fm == pytest.approx(F1 * np.array([1, -1, 1]), rel=1e-9, abs=1e-12)
    assert m.coefficients(179.999, 10.0) == pytest.approx(m.coefficients(-179.999, 10.0), abs=1e-3)
    assert m.coefficients(0.0, 90.0) == pytest.approx(m.coefficients(123.0, 90.0), abs=1e-9)  # pole


@cessna_table
def test_rc_cessna_model_sanity():
    m = RcCessnaAirframe()
    v = 15.0 * wt.aircraft_direction(math.radians(3.0), 0.0)
    c, a, b = m.coefficients(v)
    assert a == pytest.approx(3.0) and b == pytest.approx(0.0, abs=1e-12)
    assert abs(c[1]) < 1e-9 and abs(c[3]) < 1e-9 and abs(c[5]) < 1e-9  # symmetric flight
    F, _ = m.wrench(v)
    assert F[2] > 0  # lift
    # mirror symmetry in sideslip and antisymmetric aileron
    vp = 15.0 * wt.aircraft_direction(math.radians(5.0), math.radians(8.0))
    vm = vp * np.array([1, -1, 1])
    assert m.coefficients(vm)[0] == pytest.approx(m.coefficients(vp)[0] * MIRROR_Y, abs=1e-9)
    ca = m.coefficients(v, aileron=0.1)[0]
    cb = m.coefficients(v, aileron=-0.1)[0]
    assert ca[3] > 0 > cb[3]  # positive aileron rolls the right wing down
    assert m.coefficients(v, elevator=0.1)[0][4] > c[4]  # trailing edge down: nose-down moment (FLU +y)
    # damping: roll rate p > 0 gives a restoring roll moment, continuity across alpha = +-180
    assert m.coefficients(v, omega=(1.0, 0.0, 0.0))[0][3] < c[3]
    c1 = m.static_lbm(179.99, 10.0)
    c2 = m.static_lbm(-179.99, 10.0)
    assert c1 == pytest.approx(c2, abs=2e-3)


def _lift_drag(m, a, b=0.0, **kw):
    d = wt.aircraft_direction(math.radians(a), math.radians(b))
    c = m.coefficients(d, **kw)[0]
    ar = math.radians(a)
    return c[2] * math.cos(ar) + c[0] * math.sin(ar), -float(np.dot(c[:3], d)), c


@cessna_table
def test_rc_cessna_smooth_through_stall():
    """No jumps: all six coefficients change by less than 0.06 between angles of attack 0.5 deg apart over
    the whole circle (sideslip 0, 15, 35 deg) and by 10x less at 0.05 deg (continuity) near the blend edges;
    lift monotonic up to the stall peaks with C_L,max of a thin cambered RC wing, then a smooth decay to the
    LBM post-stall level."""
    m = RcCessnaAirframe()
    aa = np.arange(-180.0, 180.01, 0.5)
    for b in (0.0, 15.0, 35.0):
        C = np.array([m.coefficients(wt.aircraft_direction(math.radians(a), math.radians(b)))[0] for a in aa])
        assert np.abs(np.diff(C, axis=0)).max() < 0.06
    n_pk, n_on, p_on, p_pk = m.stall_alpha
    for edge in (n_pk, n_on, p_on, p_pk, p_pk + m.stall_band[1], n_pk - m.stall_band[0]):
        c0 = m.coefficients(wt.aircraft_direction(math.radians(edge - 0.025), 0.0))[0]
        c1 = m.coefficients(wt.aircraft_direction(math.radians(edge + 0.025), 0.0))[0]
        assert np.abs(c1 - c0).max() < 0.006
    a_up = np.arange(n_pk, p_pk + 1e-9, 0.25)
    L = np.array([_lift_drag(m, a)[0] for a in a_up])
    assert np.all(np.diff(L) > 0.0)  # monotonic between the negative and positive stall
    assert 1.1 < L[-1] < 1.3 and -0.8 < L[0] < -0.5
    assert 8.0 < p_pk < 12.0 and -16.0 < n_pk < -12.0
    after = np.array([_lift_drag(m, a)[0] for a in np.arange(p_pk, p_pk + m.stall_band[1] + 1e-9, 0.25)])
    assert np.diff(after).max() < 2e-3  # decays after the peak (flat where it meets the LBM level)
    assert after[-1] < after[0] - 0.3
    # post-stall level: the LBM table (less its friction excess) at the end of the band
    a_end = p_pk + m.stall_band[1]
    c_lbm = m.static_lbm(a_end, 0.0)
    assert _lift_drag(m, a_end)[2] == pytest.approx(c_lbm, abs=1e-9)


@cessna_table
def test_rc_cessna_drag_correction():
    """The LBM friction-drag excess is removed at every angle (a wall-resolution error): separated flow is the
    LBM table less ``C_D0,excess u_x |u_x|``, broadside flow the LBM value, attached drag the build-up."""
    m = RcCessnaAirframe()
    for a, b in ((180.0, 0.0), (-179.0, 15.0), (90.0, 0.0), (45.0, 0.0), (-60.0, 0.0), (30.0, 35.0), (150.0, 15.0)):
        d = wt.aircraft_direction(math.radians(a), math.radians(b))
        ux = math.cos(math.radians(a)) * math.cos(math.radians(b))
        expect = m.static_lbm(a, b, raw=True)[0] + m.cx_excess * ux * abs(ux)
        assert m.coefficients(d)[0][0] == pytest.approx(expect, abs=1e-12)
    D0 = _lift_drag(m, 0.0)[1]
    D0_lbm = -np.dot(m.static_lbm(0.0, 0.0, raw=True)[:3], wt.aircraft_direction(0.0, 0.0))
    assert D0 < 0.08 and D0_lbm > 0.3
    assert _lift_drag(m, 180.0)[1] < 0.15  # tail first: no coarse-grid friction excess
    assert _lift_drag(m, 90.0)[1] == pytest.approx(-np.dot(m.static_lbm(90.0, 0.0, raw=True)[:3],
                                                           wt.aircraft_direction(math.radians(90.0), 0.0)))


@cessna_table
def test_rc_cessna_trim_and_sideslip():
    """Trim at zero elevator near 4 to 5 deg with a stable pitch slope; lift in sideslip follows the normal
    flow (no collapse to the under-resolved LBM lift at 30 deg); side force monotonic in sideslip."""
    m = RcCessnaAirframe()
    aa = np.arange(0.0, 8.0, 0.05)
    cm = np.array([m.coefficients(wt.aircraft_direction(math.radians(a), 0.0))[0][4] for a in aa])
    k = int(np.flatnonzero((cm[:-1] < 0) & (cm[1:] >= 0))[0])  # FLU C_m > 0 is nose down
    assert 3.0 < aa[k] < 6.0
    assert cm[k + 1] > cm[k]  # nose-down moment grows with alpha: statically stable
    L0 = _lift_drag(m, 4.0, 0.0)[0]
    L30 = _lift_drag(m, 4.0, 30.0)[0]
    assert L30 == pytest.approx(L0 * math.cos(math.radians(30.0)) ** 2, rel=0.15)
    bb = np.arange(-90.0, 90.1, 1.0)
    cy = np.array([m.coefficients(wt.aircraft_direction(0.0, math.radians(b)))[0][1] for b in bb])
    assert np.all(np.diff(cy) > 0.0)
