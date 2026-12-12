"""Panda arm: own forward kinematics (checked against stored reference poses), IK, scene cameras."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.grasp.arm import DampedLSArm, pose_error
from src.robot.panda import PANDA_XML, PandaArm
from src.utils.config import load_config

pytestmark = pytest.mark.skipif(not PANDA_XML.exists(), reason="third_party Panda model missing")
FK_REF = Path(__file__).parent / "data" / "panda_fk_reference.npz"


def _max_err(T, ref):
    return float(np.abs(T[:3, 3] - ref[:, 3]).max()), float(np.abs(T[:3, :3] - ref[:, :3]).max())


def test_panda_fk_matches_reference_poses():
    """Hand and EE poses of 1000 random joint vectors, and every body frame (incl. the Panda finger
    links at random openings) of 200 more on two bases, match the reference poses (computed with the
    previous physics-engine kinematics on the same robot description) to 1e-9 m / 1e-9."""
    ref = np.load(FK_REF)
    arm = PandaArm()
    assert np.array_equal(arm.q_min, ref["q_min"]) and np.array_equal(arm.q_max, ref["q_max"])
    worst = np.zeros(2)
    for q, ee, hand in zip(ref["q"], ref["ee"], ref["hand"]):
        worst = np.maximum(worst, _max_err(arm.fk(q), ee))
        worst = np.maximum(worst, _max_err(arm.body_frames(q)["hand"], hand))
    names = [str(n) for n in ref["body_names"]]
    for a, prefix in ((arm, "all_"), (PandaArm(base=ref["base1"]), "base1_")):
        for q, w, F in zip(ref[prefix + "q"], ref[prefix + "opening"], ref[prefix + "frames"]):
            B = a.body_frames(q, w)
            B["ee"] = a.fk(q)
            for n, Fr in zip(names, F):
                worst = np.maximum(worst, _max_err(B[n], Fr))
    assert worst[0] < 1e-9 and worst[1] < 1e-9, worst


def test_panda_batched_fk_and_jacobian_match_single():
    arm = PandaArm()
    Q = np.random.default_rng(1).uniform(arm.q_min, arm.q_max, (20, 7))
    T = arm.fk_batch(Q)
    for q, Tq in zip(Q, T):
        assert np.allclose(Tq, arm.fk(q), atol=1e-14)
        assert np.allclose(arm.jacobian(q), DampedLSArm.jacobian(arm, q), atol=1e-8)


def test_panda_ee_frame_matches_hand():
    """EE x = hand z, EE y = hand y, origin ee_offset along hand z."""
    arm = PandaArm()
    q = arm.q_ready
    T = arm.fk(q)
    Ts = arm.frames(q)
    T_hand = Ts[-2]
    assert np.allclose(T[:3, 0], T_hand[:3, 2], atol=1e-9)
    assert np.allclose(T[:3, 1], T_hand[:3, 1], atol=1e-9)
    assert np.allclose(T[:3, 3], T_hand[:3, 3] + arm.ee_offset * T_hand[:3, 2], atol=1e-9)
    assert np.allclose(Ts[-1], T)


def test_panda_ik_reaches_config_grasp_with_joint_margin():
    from src.grasp.factory import build_arm_grasp_sim

    sim = build_arm_grasp_sim(load_config("grasp_panda"), feedback="gt")
    arm, q = sim.arm, sim.q_home.copy()
    assert np.linalg.norm(pose_error(arm.fk(q), sim.T_pre)[:3]) < 1e-3
    for T in (sim.T_grasp, sim.T_lift):
        for _ in range(400):
            q, err = arm.ik_step(q, T, damping=sim.ik_damping, max_dq=sim.ik_max_dq, q_pref=sim.q_home)
            if err < sim.ik_tol:
                break
        assert err < sim.ik_tol
        assert np.min(np.minimum(q - arm.q_min, arm.q_max - q)) > 0.3


def test_panda_grasp_yaw_keeps_finger_gravity():
    """The yawed grasp keeps the finger z axis up, so the self-weight load in the finger frame is unchanged."""
    from src.grasp.factory import build_arm_grasp_sim

    sim = build_arm_grasp_sim(load_config("grasp_panda"), feedback="gt")
    R = sim.T_grasp[:3, :3]
    assert np.allclose(R[:, 2], [0.0, 0.0, 1.0], atol=1e-12)
    g_local = sim.mech.model.gravity_local(R)
    g_ref = sim.mech.model.gravity_local(np.eye(3))
    assert np.allclose(g_local, g_ref, atol=1e-12)
    assert np.allclose(sim.object_R, R)


def _gl_ok() -> bool:
    try:
        from src.rendering.gl_backend import gl_available
    except ImportError:
        return False
    return gl_available()


@pytest.fixture(scope="module")
def panda_state():
    """Panda grasp sim just before the squeeze and its scene frame."""
    from src.grasp.factory import build_arm_grasp_sim
    from src.grasp.panda_view import panda_frame, scene_layout

    cfg = load_config("grasp_panda")
    sim = build_arm_grasp_sim(cfg, feedback="gt")
    while sim.t_nominal < 2.5:  # same state as before the idle stage / slowed approach
        sim.step()
    return sim, scene_layout(cfg), panda_frame(sim, forces=False)


def _scene(state, backend):
    from src.rendering.scene_renderer import PandaSceneRenderer

    if backend == "gl" and not _gl_ok():
        pytest.skip("no OpenGL 4.1 context")
    sim, layout, fr = state
    rend = PandaSceneRenderer(sim.mech.model.mesh.surface_faces, layout, shadow_res=2048, backend=backend)
    assert rend.backend == backend
    rend.set_frame(fr)
    return sim, rend, fr


@pytest.fixture(scope="module", params=["gl", "taichi"])
def panda_scene(request, panda_state):
    """The Panda scene with a scene renderer of each backend (OpenGL, Taichi)."""
    return _scene(panda_state, request.param)


@pytest.fixture(scope="module")
def panda_scene_taichi(panda_state):
    return _scene(panda_state, "taichi")


@pytest.fixture(scope="module")
def panda_scene_gl(panda_state):
    return _scene(panda_state, "gl")


def test_panda_scene_render_smoke(panda_scene):
    """Camera and figure styles give a non-trivial image with robot, fingers and object in the labels."""
    from src.rendering.scene_renderer import LABEL_FINGERS, LABEL_OBJECT, LABEL_ROBOT
    from src.grasp.panda_demo import overview_camera

    sim, rend, fr = panda_scene
    rend.set_frame(fr)
    img, lab = rend.render(240, 180, sim.cameras.fixed, style="camera", labels=True)
    assert img.shape == (180, 240, 3) and img.dtype == np.uint8 and img.std() > 10
    assert {LABEL_FINGERS, LABEL_OBJECT} <= set(np.unique(lab).tolist())
    fig, lab2 = rend.render(320, 180, overview_camera(), labels=True, supersample=2)
    assert fig.shape == (180, 320, 3) and (lab2 == LABEL_ROBOT).sum() > 1000
    noisy = rend.render(240, 180, sim.cameras.fixed, style="camera", noise_std=0.02, rng=np.random.default_rng(0))
    assert 0 < np.abs(noisy.astype(int) - img).mean() < 10


def test_panda_scene_renders_fingers_and_camera_matches_pinhole(panda_scene):
    """The rendered fingers appear inside the pinhole projection of the finger surface
    (camera-frame labels assume the renderer and ``ObservationCamera.project`` agree)."""
    from PIL import Image, ImageDraw
    from scipy import ndimage

    from src.grasp.cameras import resize_camera
    from src.rendering.scene_renderer import LABEL_FINGERS

    sim, rend, fr = panda_scene
    faces = sim.mech.model.mesh.surface_faces
    cam = resize_camera(sim.cameras.fixed, 640, 480)
    rend.set_frame(fr)
    _, lab = rend.render(640, 480, cam, style="camera", labels=True)
    mask = lab == LABEL_FINGERS  # rendered fingers (minus occlusion)
    sil = Image.new("L", (640, 480), 0)
    draw = ImageDraw.Draw(sil)
    for nodes in (fr.nodes_left, fr.nodes_right):
        uv, _ = cam.project(nodes)
        for tri in uv[faces]:
            draw.polygon([tuple(p) for p in tri], fill=1)
    sil = np.asarray(sil, bool)
    assert sil.sum() > 5000 and mask.sum() > 0.3 * sil.sum()

    def outside(s):
        return int((mask & ~ndimage.binary_dilation(s, iterations=1)).sum())

    n0 = outside(sil)
    assert n0 < 0.0005 * mask.sum()  # every rendered finger pixel lies on the projected surface (± 1 px)
    assert outside(np.roll(sil, 2, axis=1)) > max(30, 5 * n0)  # and a 2 px offset would be detected


@pytest.mark.parametrize("kind", ["observation", "free"])
def test_projected_point_lands_on_rasterised_pixel(panda_scene, kind):
    """A 1 mm sphere at a world point (in the air between camera and scene) is drawn where the camera model projects that point
    (pixel (i, j) covers [i, i+1) × [j, j+1), centre at +0.5)."""
    import dataclasses

    from src.rendering import meshes as M
    from src.rendering.scene_renderer import LABEL_SURFACE0, FreeCamera, SurfaceMesh

    sim, rend, fr = panda_scene
    W, H = 400, 300
    if kind == "observation":
        cam = sim.cameras.fixed
        proj = lambda p: cam.project(p[None])[0][0] * np.array([W / cam.image_width, H / cam.image_height])  # noqa: E731
    else:
        cam = FreeCamera(lookat=(0.42, 0.01, 0.07), distance=0.35, azimuth=135.0, elevation=-35.0)
        proj = lambda p: cam.project(p, (W, H))  # noqa: E731
    rng = np.random.default_rng(3)
    target = cam.target if kind == "observation" else cam.lookat
    for _ in range(3):
        d = target - cam.position
        p = cam.position + rng.uniform(0.4, 0.6) * d + 0.1 * np.linalg.norm(d) * rng.uniform(-0.5, 0.5, 3)
        s = M.sphere(p, 0.001, n=12)
        rend.set_frame(dataclasses.replace(fr, surfaces=[SurfaceMesh(s.vertices, s.faces)]))
        _, lab = rend.render(W, H, cam, labels=True, shadows=False, supersample=4)
        ys, xs = np.nonzero(lab == LABEL_SURFACE0)
        assert len(xs) >= 1
        uv = proj(p)
        assert abs(xs.mean() + 0.5 - uv[0]) < 0.35 and abs(ys.mean() + 0.5 - uv[1]) < 0.35, (xs.mean(), ys.mean(), uv)
    rend.set_frame(fr)


def test_panda_idle_and_slow_approach_shift_the_run_exactly():
    """``arm.idle_s`` and ``arm.approach_s`` only add time before the squeeze: same final arm pose,
    same nominal clock, nothing measured before the squeeze."""
    from src.grasp.factory import build_arm_grasp_sim

    out = {}
    for idle, slow in ((0.0, 0.0), (1.0, 2.5)):
        cfg = load_config("grasp_panda")
        cfg["arm"]["idle_s"], cfg["arm"]["approach_s"] = idle, slow
        sim = build_arm_grasp_sim(cfg, feedback="gt")
        phases = [sim.phase]
        while sim.phase != "squeeze":
            sim.step()
            phases.append(sim.phase)
            assert sim.grasp.last_measure_s is None  # feedback not called yet
        out[(idle, slow)] = (sim.q.copy(), sim.t_nominal, sim.t, phases)
    (q0, tn0, t0, ph0), (q1, tn1, t1, ph1) = out[(0.0, 0.0)], out[(1.0, 2.5)]
    assert np.array_equal(q0, q1) and tn0 == tn1 == t0
    assert ph1[0] == "idle" and ph1.count("idle") == 100 and "idle" not in ph0
    assert abs(t1 - (1.0 + 2.5 + 0.01)) < 1e-9  # idle, the slowed move, the "home" step


def test_status_panel_draws_top_left_only():
    from src.rendering.status_panel import PHASE_RGB, Cell, Row, StatusPanel, rows_text

    img = np.full((540, 960, 3), 200, np.uint8)
    rows = [Row("Time", [Cell("1.00 s")]), Row("Action", [Cell("Squeeze", badge=PHASE_RGB["Squeeze"])]),
            Row("Grip force", [Cell("2.18 N"), Cell("2.20 N")], rule=True), Row("Sensing rate", [Cell("—")], note="x")]
    out = StatusPanel().draw(img, rows, scale=0.7)
    changed = np.abs(out.astype(int) - img).sum(axis=2) > 0
    ys, xs = np.nonzero(changed)
    assert out.shape == img.shape and changed.any()
    assert xs.max() < 480 and ys.max() < 400  # card (and its shadow) stays in the top-left
    labels, values = rows_text(rows)
    assert labels.count("\n") == values.count("\n") and "2.18 N   2.20 N" in values


def test_panda_gripper_camera_rides_with_the_flange():
    """The gripper camera of grasp_panda_finray.yaml keeps its pose in the EE frame."""
    from src.grasp.factory import build_arm_grasp_sim

    sim = build_arm_grasp_sim(load_config("grasp_panda_finray"), feedback="gt")
    cams = sim.cameras
    assert cams.fixed is not None and cams.gripper is not None
    for q in (sim.q_home, sim.arm.q_ready):
        T = sim.arm.fk(q)
        c = cams.gripper_at(T)
        p_ee = np.asarray(cams.gripper.pose["position"], float)
        assert np.allclose(c.position, T[:3, :3] @ p_ee + T[:3, 3], atol=1e-12)


def test_gpu_link_transform_matches_cpu_transform(panda_scene_taichi):
    """Robot link meshes posed on the GPU (local vertices uploaded once, per-frame 4 × 4 link transforms)
    give the same world vertices and normals as transforming the local mesh on the CPU."""
    import dataclasses

    sim, rend, fr = panda_scene_taichi
    rng = np.random.default_rng(1)
    arm = sim.arm
    for _ in range(3):
        q = rng.uniform(arm.q_min, arm.q_max)
        rend.set_frame(dataclasses.replace(fr, q_arm=q))
        T = np.stack([rend.kin.body_frames(q, float(fr.finger_opening))[n] for n in rend._bodies])
        for mesh in (rend.panda_visual, rend.panda_collision):
            mesh.update_world()
            body = mesh.body.to_numpy()
            p, n = mesh.lpos.to_numpy().astype(float), mesh.lnrm.to_numpy().astype(float)
            ref_p = np.einsum("vij,vj->vi", T[body, :3, :3], p) + T[body, :3, 3]
            ref_n = np.einsum("vij,vj->vi", T[body, :3, :3], n)
            assert np.abs(mesh.wpos.to_numpy() - ref_p).max() < 2e-6  # float32 on the GPU
            assert np.abs(mesh.wnrm.to_numpy() - ref_n).max() < 2e-6
    rend.set_frame(fr)


def _panel_row_sets():
    from src.grasp.panda_demo import status_rows

    info = {"object": "action figure", "mass_g": 80.0, "finger": "Fin Ray", "E_mpa": 110.0,
            "sensing_note": "camera + estimate", "label": "vision"}
    out = []
    for k, (t, phase) in enumerate([(0.5, "idle"), (2.31, "approach_ee"), (3.9, "squeeze"), (3.9, "squeeze"),
                                    (5.42, "lift"), (11.07, "hold")]):
        out.append(status_rows(info, t=t, phase=phase, force=(np.nan if k < 2 else 2.1 + 0.37 * k, 2.2),
                               contact=(np.nan if k < 3 else 12.0 + k, 14.0), tip=(0.1 * k, 0.11 * k),
                               sense_hz=np.nan if k < 2 else 100.0 * k, sense_p99_ms=3.0, sense_n=10 * k,
                               shape_scale=None if k % 2 else 2.5))
    return out


def test_status_panel_cache_matches_fresh_draw():
    """The cached panel (card and static text drawn once, values redrawn, composited on the panel box
    only) equals an uncached draw of every element on full-frame layers composited by PIL."""
    from src.grasp.panda_demo import panel_columns
    from src.rendering.status_panel import StatusPanel

    rng = np.random.default_rng(0)
    img = (rng.random((540, 960, 3)) * 255).astype(np.uint8)
    cached = StatusPanel("Compliant-finger simulator")
    keys = set()
    for rows in _panel_row_sets():
        for scale in (0.7, 1.1):
            out = cached.draw(img, rows, scale=scale, column_titles=panel_columns("vision"))
            ref = StatusPanel("Compliant-finger simulator").draw_reference(img, rows, scale=scale,
                                                                           column_titles=panel_columns("vision"))
            assert np.array_equal(out, ref)
            keys.add(cached._static[0])
    assert len(keys) < 2 * len(_panel_row_sets())  # the static layer is reused across value changes


def test_window_image_matches_cpu_frame_and_panel(panda_scene_taichi):
    """The live window's GPU path (frame left on the GPU, flipped into the canvas field, panel composited
    in a kernel) shows exactly the CPU image: render to numpy + ``StatusPanel.draw``."""
    from src.grasp.panda_demo import overview_camera, panel_columns
    from src.rendering.status_panel import StatusPanel
    from src.rendering.window_image import WindowImage

    sim, rend, fr = panda_scene_taichi
    rend.set_frame(fr)
    W, H = 480, 270
    panel = StatusPanel("Compliant-finger simulator")
    win = WindowImage(W, H)
    for rows in _panel_row_sets()[2:4] + [None]:
        cpu = rend.render(W, H, overview_camera(), fem="cmap", supersample=2)
        if rows is not None:
            cpu = panel.draw(cpu, rows, scale=0.4, column_titles=panel_columns("vision"))
            win.set_panel(panel.layers((H, W), rows, scale=0.4, column_titles=panel_columns("vision")))
        else:
            win.set_panel(None)
        win.update(rend.render(W, H, overview_camera(), fem="cmap", supersample=2, to_numpy=False))
        assert np.array_equal(win.to_numpy(), cpu)


def test_gl_window_image_matches_cpu_frame_and_panel(panda_scene_gl):
    """The OpenGL live window path (frame left on the GPU, drawn as a quad, panel layers blended on
    top) shows the CPU image (render to numpy + ``StatusPanel.draw``) up to blending rounding."""
    from src.grasp.panda_demo import overview_camera, panel_columns
    from src.rendering.status_panel import StatusPanel

    sim, rend, fr = panda_scene_gl
    rend.set_frame(fr)
    W, H = 480, 270
    from src.rendering.gl_backend import current

    ctx = rend.r.ctx
    with current(ctx):  # another library (e.g. a Taichi window) may own the current context
        target = ctx.framebuffer([ctx.texture((W, H), 4)])
    panel = StatusPanel("Compliant-finger simulator")
    win = rend.window_image(W, H, target=target)
    for rows in _panel_row_sets()[2:4] + [None]:
        cpu = rend.render(W, H, overview_camera(), fem="cmap")
        if rows is not None:
            cpu = panel.draw(cpu, rows, scale=0.4, column_titles=panel_columns("vision"))
            win.set_panel(panel.layers((H, W), rows, scale=0.4, column_titles=panel_columns("vision")))
        else:
            win.set_panel(None)
        win.update(rend.render(W, H, overview_camera(), fem="cmap", to_numpy=False))
        d = np.abs(win.to_numpy().astype(int) - cpu)
        assert d.max() <= 2 and (d > 0).mean() < 0.05


def test_superposed_displacement_matches_full_solve():
    """The live window's displacement (self-weight and contact fields superposed) equals the full solve."""
    from src.grasp.factory import build_arm_grasp_sim
    from src.grasp.panda_view import SuperposedDisplacement

    sim = build_arm_grasp_sim(load_config("grasp_panda_finray"), feedback="gt")
    mech = sim.mech
    disp = SuperposedDisplacement(mech)
    assert disp.linear
    rng = np.random.default_rng(2)
    for lam in (0.0, 0.7, 2.2):
        q = rng.uniform(sim.arm.q_min, sim.arm.q_max)
        R = sim.arm.fk(q)[:3, :3]
        u, u_ref = disp(lam, R), mech.displacement(lam, R)
        assert np.abs(u - u_ref).max() <= 1e-9 * np.abs(u_ref).max()
        w = mech.object_width - 1e-3 * lam
        assert abs(disp.force_from_opening(w, R) - mech.force_from_opening(w, R)) < 1e-9


def test_live_loop_follows_the_wall_clock(panda_scene):
    """The live loop runs as many sim steps as the wall clock asks for, within its time budget per window
    frame, and drops a backlog instead of falling ever further behind."""
    from src.grasp import panda_demo as pd
    from src.grasp.factory import build_arm_grasp_sim

    _, rend, _ = panda_scene
    sim = build_arm_grasp_sim(load_config("grasp_panda"), feedback="gt")
    sim.phase, sim._idle_left = "idle", 10 ** 6  # cheap steps: the arm idles
    now = [100.0]
    live = pd.LiveLoop(sim, rend, {}, size=(64, 36), clock=lambda: now[0])
    now[0] += 0.05
    assert live.advance() == 5 and abs(sim.t - 0.05) < 1e-9  # real time: 5 steps of 10 ms
    live.set_paused(True)
    now[0] += 1.0
    assert live.advance() == 0
    live.set_paused(False)
    now[0] += 0.02
    assert live.advance() == 2

    def slow_clock():  # every reading 30 ms later: steps are slower than real time
        now[0] += 0.03
        return now[0]

    live.clock = slow_clock
    now[0] += 10.0  # e.g. the window was dragged: 10 s behind
    t0 = sim.t
    k = live.advance()
    assert 1 <= k <= int(pd.LIVE_STEP_BUDGET / 0.03) + 2  # capped by the budget
    lag = (live._anchor[1] + (now[0] - live._anchor[0])) - sim.t
    assert lag <= pd.LIVE_MAX_LAG and sim.t > t0
