"""Granular and liquid materials in the scene renderer: marching cubes (case table, closed and
outward-oriented meshes, volume, NumPy and Numba agree), fluid surfaces, particle sets and their
colours, frame packing and labels, status rows, and renders with both backends (sphere silhouettes,
occlusion between particles, fluid and meshes, shadows). Renders skip without an OpenGL context
(OpenGL backend) or without the Panda model."""

from __future__ import annotations

import numpy as np
import pytest

from src.rendering import iso_surface as iso
from src.rendering.iso_surface import FluidSurface, marching_cubes, mesh_volume
from src.rendering.particles import MATERIALS, ParticleSet, index_hash, jitter_factor, particle_colors
from src.robot.panda import PANDA_XML, Q_READY


def _gl_ok() -> bool:
    try:
        from src.rendering.gl_backend import gl_available
    except ImportError:
        return False
    return gl_available()


needs_panda = pytest.mark.skipif(not PANDA_XML.exists(), reason="third_party Panda model missing")


def _ball(n=40, r=0.6):
    x = np.linspace(-1.0, 1.0, n)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    return 1.0 - 0.5 * np.sqrt(X ** 2 + Y ** 2 + Z ** 2) / r, x  # 0.5 on the sphere of radius r


def _edges_matched(F: np.ndarray) -> tuple[int, int]:
    """(directed edges used twice, directed edges without their reverse): both 0 for a closed,
    consistently oriented 2-manifold."""
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    s = set(map(tuple, E))
    return len(E) - len(s), sum((b, a) not in s for a, b in s)


# ------------------------------------------------------------------ marching cubes
def test_case_table_covers_the_crossed_edges():
    T, n = iso.case_table()
    assert n[0] == 0 and n[255] == 0
    assert n.max() <= 5
    for c in range(256):
        crossed = {e for e, (a, b) in enumerate(iso._EDGES) if ((c >> a) & 1) != ((c >> b) & 1)}
        used = set(T[c, :n[c]].ravel().tolist())
        assert used == crossed  # every crossed edge gets a vertex, no other edge does
        assert np.all(T[c, n[c]:] == -1)


@pytest.mark.parametrize("method", ["numpy", "numba"])
def test_marching_cubes_sphere_is_closed_outward_and_accurate(method):
    if method == "numba" and not iso.HAVE_NUMBA:
        pytest.skip("numba not installed")
    f, x = _ball()
    h = x[1] - x[0]
    V, F, N, _ = marching_cubes(f, 0.5, spacing=h, origin=(x[0],) * 3, method=method)
    assert V.dtype == np.float32 and N.dtype == np.float32 and F.shape[1] == 3
    assert _edges_matched(F) == (0, 0)
    r = np.linalg.norm(V, axis=1)
    assert np.abs(r - 0.6).max() < 2e-3
    assert np.abs(np.linalg.norm(N, axis=1) - 1.0).max() < 1e-5
    assert np.min(np.sum(N * V / r[:, None], axis=1)) > 0.99  # gradient normals point outward
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    assert np.all(np.sum(fn * V[F[:, 0]], axis=1) > 0)  # triangle winding outward too
    assert mesh_volume(V, F) == pytest.approx(4.0 / 3.0 * np.pi * 0.6 ** 3, rel=5e-3)


def test_marching_cubes_numpy_and_numba_agree_on_a_random_field():
    if not iso.HAVE_NUMBA:
        pytest.skip("numba not installed")
    g = np.random.default_rng(3).random((14, 15, 16)).astype(np.float32)
    sp = np.random.default_rng(4).random(g.shape).astype(np.float32)
    a = marching_cubes(g, 0.5, values=sp, closed=True, method="numpy")
    b = marching_cubes(g, 0.5, values=sp, closed=True, method="numba")
    assert len(a[0]) == len(b[0]) and len(a[1]) == len(b[1])

    def canon(V, F, *attrs):  # vertex order differs between the two: compare per-vertex rows, sorted
        rows = np.concatenate([V] + [np.asarray(x, np.float32).reshape(len(V), -1) for x in attrs], axis=1)
        tri = np.sort(np.round(V[F] * 1e5).astype(np.int64).reshape(len(F), 3, 3).view("V24")[..., 0], axis=1)
        return rows[np.lexsort(np.round(V * 1e5).T[::-1])], np.sort(tri.view(np.int64).reshape(len(F), -1), axis=0)

    ra, ta = canon(a[0], a[1], a[2], a[3])
    rb, tb = canon(b[0], b[1], b[2], b[3])
    np.testing.assert_allclose(ra, rb, atol=1e-5)
    np.testing.assert_array_equal(ta, tb)
    assert _edges_matched(a[1]) == (0, 0)  # ambiguous faces resolved consistently: still closed
    assert mesh_volume(a[0], a[1]) > 0


def test_closed_surface_of_water_touching_the_walls():
    """A layer of water filling the bottom of the grid: ``closed`` adds the walls and the floor, the
    enclosed volume equals the liquid volume of the field; open: only the free surface."""
    nx, ny, nz, h = 12, 10, 16, 0.01
    z = (np.arange(nz) + 0.5) * h
    depth = 0.0937
    fill = np.clip((depth - z) / (3 * h) + 0.5, 0.0, 1.0)[None, None, :].repeat(nx, 0).repeat(ny, 1)  # smooth ramp
    fl = FluidSurface(fill, origin=(0.5 * h,) * 3, spacing=h, closed=True)
    V, F, N, sp = fl.surface()
    assert sp is None and fl.surface() is fl.surface()  # cached
    assert _edges_matched(F) == (0, 0)
    assert fl.volume == pytest.approx(fill.sum() * h ** 3, rel=1e-9)
    assert fl.volume == pytest.approx(nx * ny * h * h * depth, rel=0.01)
    assert fl.mesh_volume() == pytest.approx(nx * ny * h * h * depth, rel=0.04)  # minus the chamfered box edges
    assert V[:, 2].max() == pytest.approx(depth, abs=1e-6)  # the free surface where fill = 0.5
    assert V[:, 0].min() == pytest.approx(0.0, abs=1e-6) and V[:, 0].max() == pytest.approx(nx * h, abs=1e-6)
    Vo, Fo, No, _ = marching_cubes(fill, 0.5, spacing=h, origin=(0.5 * h,) * 3, closed=False)
    np.testing.assert_allclose(Vo[:, 2], depth, atol=1e-6)
    assert np.all(No[:, 2] > 0.999)  # up, out of the water


def test_display_refinement_kernels_match_numpy():
    rng = np.random.default_rng(5)
    f = rng.random((13, 9, 11)).astype(np.float32)
    solid = rng.random(f.shape) < 0.3
    np.testing.assert_allclose(iso.extend_into_solid(f, solid), iso._extend_numpy(f, solid), atol=1e-6)
    np.testing.assert_allclose(iso.refine2(f), iso._refine_numpy(f), atol=1e-6)
    r = iso.refine2(np.full((3, 4, 5), 0.7, np.float32))
    assert r.shape == (6, 8, 10) and np.allclose(r, 0.7)  # a partition of unity
    # 1-D: samples at i -+ 1/4 of a linear ramp are exact away from the ends
    ramp = iso.refine2(np.arange(6, dtype=np.float32)[:, None, None].repeat(2, 1).repeat(2, 2))[:, 0, 0]
    np.testing.assert_allclose(ramp[1:-1], np.arange(6).repeat(2)[1:-1] + np.tile([-0.25, 0.25], 6)[1:-1])
    a = np.ones((5, 5, 5), np.float32)
    assert iso.smooth121(a).shape == a.shape and np.allclose(iso.smooth121(a), 1.0)


def test_extend_into_solid_meets_the_wall_without_leaking():
    """Water against a wall two cells thick: the inner wall layer takes the water's fill, the outer
    one stays empty; the refined surface lies inside the wall, never beyond it."""
    f = np.zeros((12, 6, 8), np.float32)
    solid = np.zeros(f.shape, bool)
    solid[6:8] = True          # wall at x = 6, 7
    f[:6, :, :5] = 1.0         # water left of it, 5 cells deep
    e = iso.extend_into_solid(f, solid)
    assert np.all(e[6, :, :5] == 1.0) and np.all(e[7] == 0.0) and np.all(e[8:] == 0.0)
    h = 0.002
    fl = FluidSurface(f, origin=(0.5 * h,) * 3, spacing=h, solid=solid, smooth=1, upsample=2)
    V, F, N, _ = fl.surface()
    assert len(F) and _edges_matched(F) == (0, 0)
    assert V[:, 0].max() < 8 * h                       # inside the wall (x < 16 mm), not through it
    assert V[:, 0].max() > 6.5 * h                     # and up to it (the wall starts at 12 mm)
    plain = FluidSurface(f, origin=(0.5 * h,) * 3, spacing=h, smooth=1, upsample=2).surface()[0]
    assert plain[:, 0].max() < V[:, 0].max() - 0.5 * h  # without the wall cells the water shrinks from it
    assert fl.volume == pytest.approx(f.sum() * h ** 3)  # the field itself is unchanged


def test_fluid_surface_pose_and_absorption_field():
    f, x = _ball(20)
    h = x[1] - x[0]
    from src.grasp.material_scene import rot_axis

    R = rot_axis([0.2, 1.0, 0.3], 0.8)
    t = np.array([0.4, -0.1, 0.2])
    a = FluidSurface(f, origin=(x[0],) * 3, spacing=h)
    b = FluidSurface(f, origin=(x[0],) * 3, spacing=h, pose=(R, t), look="water")
    Va, _, Na, _ = a.surface()
    Vb, _, Nb, _ = b.surface()
    np.testing.assert_allclose(Vb, Va @ R.T + t, atol=1e-5)
    np.testing.assert_allclose(Nb, Na @ R.T, atol=1e-5)
    u8, M, bb = b.absorption_field()
    assert u8.dtype == np.uint8 and u8.shape == f.shape
    # the world position of cell (i, j, k) maps to the texel centre (i + 1/2) / n
    ijk = np.array([3, 7, 11])
    p = R @ (np.array([x[0]] * 3) + ijk * h) + t
    np.testing.assert_allclose(M @ p + bb, (ijk + 0.5) / np.array(f.shape), atol=1e-6)
    assert FluidSurface(mesh=(Va, a.surface()[1])).absorption_field() is None
    with pytest.raises(ValueError):
        FluidSurface(f, look="jelly")
    with pytest.raises(ValueError):
        FluidSurface(f, upsample=3)


def test_fluid_surface_speed_mesh_input_and_errors():
    f, x = _ball(24)
    vel = np.zeros(f.shape + (3,), np.float32)
    vel[..., 0] = 2.0
    fl = FluidSurface(f, origin=(x[0],) * 3, spacing=x[1] - x[0], speed=vel)
    V, F, N, sp = fl.surface()
    np.testing.assert_allclose(sp, 2.0, atol=1e-6)  # |v| of the (N, 3) velocity, interpolated
    m = FluidSurface(mesh=(V, F), mesh_speed=np.ones(len(V)))
    Vm, Fm, Nm, spm = m.surface()
    assert np.isnan(m.volume) and m.mesh_volume() == pytest.approx(mesh_volume(V, F))
    assert np.min(np.sum(Nm * N, axis=1)) > 0.9  # area-weighted normals of the given mesh
    with pytest.raises(ValueError):
        FluidSurface()
    with pytest.raises(ValueError):
        marching_cubes(np.zeros((4, 4)), 0.5)
    V0, F0, N0, _ = marching_cubes(np.zeros((4, 4, 4)), 0.5)  # no surface
    assert len(V0) == 0 and len(F0) == 0


# ------------------------------------------------------------------ particles
def test_particle_presets_colours_and_hash():
    P = np.random.default_rng(0).random((500, 3))
    s = ParticleSet.sand(P)
    g = ParticleSet.gravel(P, radius=np.full(500, 2e-3))
    assert s.name == "Sand" and s.rgb == MATERIALS["sand"]["rgb"] and s.radius_is_uniform
    assert not g.radius_is_uniform and g.radii().shape == (500,)
    assert s.volume == pytest.approx(500 * 4 / 3 * np.pi * MATERIALS["sand"]["radius"] ** 3)
    with pytest.raises(KeyError):
        ParticleSet.material("mud", P)
    # uniform colour with jitter: a fixed per-index brightness factor within ± jitter
    c = particle_colors(s, plain=True)
    k = jitter_factor(500, s.color_jitter)
    np.testing.assert_allclose(c, np.clip(np.outer(k, s.rgb), 0, 1), atol=1e-6)
    assert k.min() >= 1 - s.color_jitter and k.max() <= 1 + s.color_jitter and k.std() > 0.03
    np.testing.assert_array_equal(jitter_factor(500, s.color_jitter), k)
    # the hash is the integer mix of the GLSL shader (reference in plain Python integers)

    def ref(x):
        M = 0xFFFFFFFF
        x ^= x >> 16
        x = (x * 0x7FEB352D) & M
        x ^= x >> 15
        x = (x * 0x846CA68B) & M
        x ^= x >> 16
        return (x >> 8) / float(1 << 24)

    idx = np.array([0, 1, 2, 77, 123456, 2 ** 31 + 5], np.uint32)
    np.testing.assert_allclose(index_hash(idx), [ref(int(i)) for i in idx], atol=1e-7)
    # scalar colouring in figure styles only, per-particle colours otherwise
    q = ParticleSet(P, scalar=np.linspace(0, 2, 500), scalar_max=1.0, colormap="white_red",
                    colors=np.tile([0.1, 0.2, 0.3], (500, 1)))
    assert q.color_mode(False) == "scalar" and q.color_mode(True) == "rgb"
    cf = particle_colors(q, plain=False)
    np.testing.assert_allclose(cf[0], [1, 1, 1], atol=1e-6)  # white at scalar_min
    np.testing.assert_allclose(cf[-1], cf[300], atol=1e-6)  # saturated above scalar_max
    np.testing.assert_allclose(particle_colors(q, plain=True), 0.1 * np.array([[1, 2, 3]] * 500), atol=1e-6)


# ------------------------------------------------------------------ frames, labels, rows
def _frame(particles=(), fluids=(), surfaces=()):
    from src.rendering.scene_renderer import PandaFrame

    z = np.zeros((0, 3))
    return PandaFrame(q_arm=Q_READY.copy(), nodes_left=z, nodes_right=z, umag_left=np.zeros(0),
                      umag_right=np.zeros(0), object_center=np.zeros(3), object_R=np.eye(3),
                      object_size=np.full(3, 0.01), finger_opening=0.03, draw_object=False,
                      surfaces=list(surfaces), particles=list(particles), fluids=list(fluids))


def test_frame_fields_default_empty_and_labels_follow_surfaces():
    from src.rendering.scene_renderer import LABEL_SURFACE0, PandaFrame, PandaSceneRenderer, SurfaceMesh

    fr = PandaFrame(q_arm=np.zeros(7), nodes_left=np.zeros((0, 3)), nodes_right=np.zeros((0, 3)),
                    umag_left=np.zeros(0), umag_right=np.zeros(0), object_center=np.zeros(3),
                    object_R=np.eye(3), object_size=np.ones(3))
    assert fr.particles == [] and fr.fluids == []  # older callers are unaffected
    s = SurfaceMesh(np.zeros((3, 3)), np.array([[0, 1, 2]]))
    p = ParticleSet(np.zeros((2, 3)))
    f = FluidSurface(np.zeros((3, 3, 3)))
    lab = PandaSceneRenderer.labels_of(_frame([p, p], [f], [s]))
    assert lab == {"surfaces": [LABEL_SURFACE0], "particles": [LABEL_SURFACE0 + 1, LABEL_SURFACE0 + 2],
                   "fluids": [LABEL_SURFACE0 + 3]}


def test_material_rows():
    from src.rendering.material_rows import fluid_rows, particle_rows
    from src.rendering.status_panel import StatusPanel

    ps = ParticleSet.sand(np.zeros((123456, 3)), scalar=np.zeros(123456), scalar_max=0.5)
    rows = particle_rows(ps, mass=0.25, scalar_label="Speed", scalar_unit="m/s")
    assert rows[0].label == "Sand" and rows[0].cells[0].text == "123 456 particles"
    assert rows[1].cells[0].text == "250 g" and rows[2].colorbar == ps.colormap
    fill = np.zeros((10, 10, 10))
    fill[:, :, :4] = 1.0
    fl = FluidSurface(fill, spacing=0.01, speed=np.zeros((10, 10, 10)), speed_max=0.3)
    rows = fluid_rows(fl, reference_volume=0.4e-3 * 1.01, density=1000.0, speed_label="Speed")
    assert rows[0].cells[0].text == "400 mL" and rows[0].cells[1].text == "400 g"
    assert rows[1].label == "Mass error" and rows[1].cells[0].text == "-0.990 %"
    assert rows[2].colorbar == fl.colormap
    assert fluid_rows(fl, mass_error=0.001)[1].cells[0].text == "+0.100 %"
    img = StatusPanel("t").draw(np.zeros((540, 960, 3), np.uint8), rows + particle_rows(ps))
    assert img.shape == (540, 960, 3) and img.any()


# ------------------------------------------------------------------ renders
BACKENDS = [pytest.param("gl", marks=pytest.mark.skipif(not _gl_ok(), reason="no OpenGL 4.1 context")), "taichi"]
C = np.array([0.45, -0.22, 0.06])  # a free spot over the table, away from the arm and its shadow


@pytest.fixture(scope="module", params=BACKENDS)
def rend(request):
    if not PANDA_XML.exists():
        pytest.skip("third_party Panda model missing")
    from src.rendering.scene_renderer import PandaSceneLayout, PandaSceneRenderer

    return PandaSceneRenderer(None, PandaSceneLayout(pedestal_height=0.0), panda_fingers=True, shadow_res=1024,
                              backend=request.param)


def _cam():
    from src.rendering.scene_renderer import FreeCamera

    return FreeCamera(lookat=C, distance=0.5, azimuth=200.0, elevation=-20.0)


def _disc_px(cam, W, H, r):
    from src.rendering.scene_renderer import view_params

    f = view_params(cam, W, H)[2]
    D = cam.distance
    return f * r / np.sqrt(D * D - r * r)  # silhouette radius of a sphere on the optical axis [px]


@needs_panda
def test_particle_sphere_silhouette_label_and_shading(rend):
    W, H = 320, 240
    cam = _cam()
    r = 0.02
    fr = _frame([ParticleSet(C[None], radius=r, rgb=(0.9, 0.2, 0.1), min_pixels=0.0)])
    rend.set_frame(fr)
    img, lab = rend.render(W, H, cam, labels=True, supersample=2)
    L = rend.labels_of(fr)["particles"][0]
    mask = lab == L
    assert lab[H // 2, W // 2] == L
    R = _disc_px(cam, W, H, r)
    assert mask.sum() == pytest.approx(np.pi * R * R, rel=0.04)
    ys, xs = np.nonzero(mask)
    assert abs(xs.mean() + 0.5 - W / 2) < 0.5 and abs(ys.mean() + 0.5 - H / 2) < 0.5
    rgb = img[mask].astype(float)
    assert rgb[:, 0].mean() > 2 * rgb[:, 2].mean()  # the material colour, lit
    assert rgb.std(axis=0).max() > 10  # shaded as a sphere (not a flat disc)
    # in camera style the colour map is off, per-particle colours stay
    fr2 = _frame([ParticleSet(C[None], radius=r, scalar=np.array([1.0]), colormap="white_red", min_pixels=0.0,
                              colors=np.array([[0.1, 0.8, 0.1]]))])
    rend.set_frame(fr2)
    a = rend.render(W, H, cam, style="camera", supersample=2)[H // 2, W // 2].astype(int)
    b = rend.render(W, H, cam, style="figure", supersample=2)[H // 2, W // 2].astype(int)
    assert a[1] > a[0] + 40  # green
    assert b[0] > b[1] + 40  # dark red end of white_red


@needs_panda
def test_particles_occlude_and_cast_shadows(rend):
    W, H = 320, 240
    cam = _cam()
    fwd = cam.basis()[0]
    big = ParticleSet(C[None], radius=0.02, rgb=(0.2, 0.2, 0.9), min_pixels=0.0)
    small = ParticleSet((C - 0.05 * fwd)[None], radius=0.004, rgb=(0.9, 0.9, 0.1), min_pixels=0.0)
    fr = _frame([big, small])
    rend.set_frame(fr)
    _, lab = rend.render(W, H, cam, labels=True, supersample=2)
    lb, ls = rend.labels_of(fr)["particles"]
    assert lab[H // 2, W // 2] == ls  # the small sphere in front wins the depth test
    assert (lab == lb).sum() > 0.8 * np.pi * _disc_px(cam, W, H, 0.02) ** 2 - np.pi * 40 ** 2
    # shadow on the table: pixels of the room darker with a floating particle than without
    from src.rendering.scene_renderer import FreeCamera

    side = FreeCamera(lookat=np.array([C[0], C[1], 0.0]), distance=0.45, azimuth=-90.0, elevation=-55.0)
    rend.set_frame(_frame([]))
    a, la = rend.render(W, H, side, labels=True, supersample=2)
    rend.set_frame(_frame([ParticleSet(np.array([[C[0], C[1], 0.05]]), radius=0.02, min_pixels=0.0)]))
    b, lb2 = rend.render(W, H, side, labels=True, supersample=2)
    room = (la == 0) & (lb2 == 0)
    darker = (a.astype(int).sum(-1) - b.astype(int).sum(-1)) > 60
    assert (room & darker).sum() > 200  # a shadow on the table


@needs_panda
@pytest.mark.parametrize("opacity", [1.0, 0.5])
def test_fluid_surface_renders_with_label_and_translucency(rend, opacity):
    W, H = 320, 240
    cam = _cam()
    n, rad = 32, 0.03
    x = np.linspace(-0.04, 0.04, n)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    fill = np.clip(0.5 + (rad - np.sqrt(X ** 2 + Y ** 2 + Z ** 2)) / (x[1] - x[0]), 0.0, 1.0)
    fl = FluidSurface(fill, origin=C + x[0], spacing=x[1] - x[0], opacity=opacity)
    fr = _frame(fluids=[fl])
    rend.set_frame(fr)
    img, lab = rend.render(W, H, cam, labels=True, supersample=2)
    L = rend.labels_of(fr)["fluids"][0]
    mask = lab == L
    assert lab[H // 2, W // 2] == L
    R = _disc_px(cam, W, H, rad)
    if opacity == 1.0 or rend.backend == "gl":  # Taichi screen door: labels of the covered half
        assert mask.sum() == pytest.approx(np.pi * R * R, rel=0.06)
    else:
        assert 0.3 * np.pi * R * R < mask.sum() < 1.05 * np.pi * R * R
    c = img[H // 2, W // 2].astype(int)
    assert c[2] > c[0] + 30  # water blue
    # a particle inside the water is hidden by opaque water and seen through translucent water
    inner = ParticleSet(C[None], radius=0.012, rgb=(1.0, 0.0, 0.0), min_pixels=0.0)
    rend.set_frame(_frame([inner], [fl]))
    img2 = rend.render(W, H, cam, supersample=2)
    c2 = img2[H // 2, W // 2].astype(int)
    if opacity == 1.0:
        assert abs(c2 - c).max() <= 2
    else:
        assert c2[1] < c[1] - 25 and c2[0] > c2[1] + 25  # the red sphere shows through (the table behind is grey)


@needs_panda
def test_clear_water_refracts_and_tints_what_is_behind(rend):
    """The water look: a red sphere inside the water shows through it; the water over the grey table
    is tinted blue-green (red absorbed most); OpenGL: no blending of the water layer, Fresnel and
    absorption from the path through the field; Taichi: screen door on the other half of the pixels."""
    W, H = 320, 240
    cam = _cam()
    n, rad = 32, 0.03
    x = np.linspace(-0.04, 0.04, n)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    fill = np.clip(0.5 + (rad - np.sqrt(X ** 2 + Y ** 2 + Z ** 2)) / (x[1] - x[0]), 0.0, 1.0)
    fl = FluidSurface(fill, origin=C + x[0], spacing=x[1] - x[0], look="water", smooth=1, upsample=2)
    rend.set_frame(_frame())
    bg = rend.render(W, H, cam, supersample=2)[H // 2, W // 2].astype(int)
    fr = _frame(fluids=[fl])
    rend.set_frame(fr)
    img, lab = rend.render(W, H, cam, labels=True, supersample=2)
    L = rend.labels_of(fr)["fluids"][0]
    win = (slice(H // 2 - 4, H // 2 + 5), slice(W // 2 - 4, W // 2 + 5))
    assert (lab[win] == L).mean() > (0.9 if rend.backend == "gl" else 0.3)  # Taichi: the screen door's half
    c = img[win].reshape(-1, 3).mean(axis=0)
    assert c[2] > c[0] + 15 and c[1] > c[0] + 10  # blue-green
    if rend.backend == "gl":
        assert c[0] < bg[0] - 20 and abs(c[2] - bg[2]) < 40  # red absorbed, blue mostly passes: clear, tinted
    inner = ParticleSet(C[None], radius=0.012, rgb=(1.0, 0.0, 0.0), min_pixels=0.0)
    rend.set_frame(_frame([inner], [fl]))
    c2 = rend.render(W, H, cam, supersample=2)[win].reshape(-1, 3).mean(axis=0)
    assert c2[1] < c[1] - 25 and c2[0] > c2[1] + 15  # the red sphere shows through the water


@needs_panda
def test_frames_without_materials_are_unchanged(rend):
    """Adding and removing materials leaves a plain frame's image exactly as before."""
    W, H = 160, 120
    cam = _cam()
    rend.set_frame(_frame())
    a = rend.render(W, H, cam, supersample=2)
    rend.set_frame(_frame([ParticleSet(C[None], radius=0.02)], [FluidSurface(np.ones((4, 4, 4)), origin=C)]))
    rend.render(W, H, cam, supersample=2)
    rend.set_frame(_frame())
    b = rend.render(W, H, cam, supersample=2)
    np.testing.assert_array_equal(a, b)


@needs_panda
def test_many_particles_and_changing_counts(rend):
    W, H = 200, 150
    rng = np.random.default_rng(0)
    for n in (20_000, 5_000, 0, 20_000):
        P = C + rng.uniform(-0.03, 0.03, (n, 3))
        fr = _frame([ParticleSet.sand(P, radius=rng.uniform(0.5e-3, 1e-3, n))])
        rend.set_frame(fr)
        img, lab = rend.render(W, H, _cam(), labels=True, supersample=2)
        L = rend.labels_of(fr)["particles"][0]
        assert ((lab == L).sum() > 500) == (n > 0)



def test_grain_upsampler_display_only():
    from src.rendering.particles import GrainUpsampler

    rng = np.random.default_rng(1)
    P = rng.uniform(0, 0.02, (300, 3)).astype(np.float32)
    g = GrainUpsampler(len(P), 1e-3, "sand", seed=4)
    assert g.per_particle >= 4 and len(g) == g.per_particle * len(P)
    ps = g.particle_set(P)
    assert len(ps) == len(g) and ps.colors.shape == (len(g), 3) and ps.radii().shape == (len(g),)
    # each grain stays inside its particle's cube and follows the particle
    off = ps.positions - P[g.index]
    assert np.abs(off).max() <= 0.5e-3 + 1e-9
    moved = g.particle_set(P + 0.01)
    assert np.allclose(moved.positions - ps.positions, 0.01, atol=1e-6)
    assert ps.radius is moved.radius and ps.colors is moved.colors  # drawn once, reused every frame
    assert 0.2e-3 < float(np.mean(ps.radii())) < 0.5e-3 and np.ptp(ps.colors[:, 0]) > 0.2  # size, colour spread
    gg = GrainUpsampler(len(P), 1e-3, "gravel", seed=4)  # grains larger than a particle: a subset, one each
    assert gg.per_particle == 1 and 0 < len(gg) < len(P)
    F = np.tile(2.0 * np.eye(3, dtype=np.float32), (len(P), 1, 1))
    assert np.allclose(g.positions(P, F) - P[g.index], 2.0 * g.offsets, atol=1e-7)
