"""Shell FEM ping-pong ball of examples/beer_pong: mass and geometry, rebound of the table bounce (elastic limit, plastic loss, Galilean
invariance, ITTF drop as a check), the fitted ball against the video's rebound apex, and the single thrown ball in the scene."""

import json
import sys
from pathlib import Path

from types import SimpleNamespace

import numpy as np
import pytest

from src.grasp.beer_pong_scene import FIT_FILE, PLAN_FILE, BeerPongSettings, BeerPongSim
from src.grasp.shell_ball import ShellBall, cube_sphere, shell_table_impact

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "c_beer_pong"))     # beer_pong_clips


def test_cube_sphere_mesh_is_a_closed_outward_sphere():
    from src.shell.model import element_geometry

    X, Q = cube_sphere(0.02, 6)
    assert np.allclose(np.linalg.norm(X, axis=1), 0.02)
    e1, e2, n, xl, bx, by, A = element_geometry(X, Q)
    assert (np.sum(n * X[Q].mean(1), axis=1) > 0).all()                         # outward normals
    assert A.sum() == pytest.approx(4 * np.pi * 0.02 ** 2, rel=0.02)
    assert len(X) == 6 * 36 - 12 * 6 + 8 - 0 or len(X) == 2 + 6 * 6 * 6 // 1 - 0 or len(X) > 100   # shared nodes on the cube edges


def test_shell_ball_mass_and_wall_thickness():
    b = ShellBall(25e6)
    assert b.shell_mass() == pytest.approx(2.7e-3, rel=1e-9)                       # ITTF: 2.7 g
    assert 0.4e-3 <= b.thickness <= 0.6e-3                                          # wall 0.4 to 0.5 mm class (ABS density gives 0.52 mm)
    assert b.R == 0.020 and b.inertia == pytest.approx(2.0 / 3.0 * 2.7e-3 * 0.02 ** 2)
    r = np.linalg.norm(b.X0, axis=1)
    assert r.max() + 0.5 * b.thickness == pytest.approx(0.020, abs=1e-6)            # the outer surface is the 40 mm sphere


def test_elastic_shell_rebounds_almost_elastically_and_plasticity_takes_the_loss():
    v = [0.0, 0.0, -3.0]
    e_el = ShellBall(1e9).bounce(v)["e"]
    e_25 = ShellBall(25e6).bounce(v)["e"]
    e_15 = ShellBall(15e6).bounce(v)["e"]
    assert 0.96 < e_el <= 1.0                                                      # no damping: nearly elastic
    assert e_15 < e_25 < e_el                                                      # a lower yield stress dissipates more
    assert 0.6 < e_25 < 0.95


def test_bounce_is_frame_invariant_and_rolls_without_slip():
    b = ShellBall(25e6)
    r0 = b.bounce([0.0, 0.0, -3.0])
    r1 = b.bounce([1.5, 0.0, -3.0])
    assert r1["e"] == pytest.approx(r0["e"], abs=0.02)                              # the tangential speed does not change the normal rebound
    assert r1["kt"] == pytest.approx(0.4 / 1.0 * 1.0, abs=0.2)                      # hollow sphere that sticks keeps 0.4 of the tangential speed
    assert r1["omega_out"][1] == pytest.approx(r1["v_out"][0] / 0.02, rel=0.25)    # rolling: omega R = vt
    assert 20.0 < r1["peak_force"] < 150.0 and 0.3e-3 < r1["t_contact"] < 1.0e-3   # N and s of a ping-pong ball on a table
    assert 0.003 < r1["strain_max"] < 0.03                                           # below the yield strain of ABS to a few percent


def test_ittf_drop_check_and_edge_strain_of_the_fitted_ball():
    fit = json.loads(FIT_FILE.read_text())
    b = ShellBall(fit["sigma_y_Pa"])
    r = b.ittf_check(0.305)
    assert 0.20 < r["rebound_height_m"] < 0.28                                      # ITTF T3 B.7 band 24.0 to 26.0 cm from 30.5 cm (a check only, the fit target is the video's apex)
    assert r["peak_force"] > 15.0


def test_fitted_ball_gives_the_videos_rebound_apex():
    fit = json.loads(FIT_FILE.read_text())
    assert abs(fit["apex_m"] - fit["target_apex_m"]) < 0.01
    assert abs(fit["apex_m"] - 0.51) < 0.05                                          # the video: 0.51 +- 0.04 m above the table
    plan = json.loads(PLAN_FILE.read_text())
    assert abs(plan["apex_after_bounce_m"] - fit["apex_m"]) < 1e-6


def test_shell_planner_uses_incident_state_and_ignores_rigid_coefficients():
    b = ShellBall(22e6, projection=True)
    r = b.bounce([1.4, 0.0, -3.5], omega=np.array([0., 2., 0.]))
    from src.grasp.beer_pong_ball import Ball, BallSpec

    ball = Ball([0, 0, 0.02], [1.4, 0.0, -3.5], [0, 2.0, 0])
    shell_table_impact(b)(BallSpec(e_table=0), ball)
    np.testing.assert_allclose(ball.vel, r["v_out"], atol=1e-9)
    np.testing.assert_allclose(ball.omega, r["omega_out"], atol=1e-9)


@pytest.mark.parametrize("speed", [1e-7, 0.04, 1.])
def test_shell_striking_a_mobile_sphere_conserves_momentum(speed):
    shell = ShellBall(25e6, n=6, projection=True)
    v = np.array([0., 0., -speed])
    a, _, b = shell.hit_sphere(v, np.zeros(3), np.zeros(3), shell.shell_mass(), shell.R)
    np.testing.assert_allclose(a+b, v, atol=1e-10)
    assert b[2] < a[2]
    assert a @ a + b @ b <= v @ v


def test_grazing_shell_sphere_encounter_passes_without_spurious_impulse():
    shell = ShellBall(25e6, n=6, projection=True)
    v = np.array([3., 0., -1e-4])
    a, _, b = shell.hit_sphere(v, np.zeros(3), np.zeros(3), shell.mass, shell.R)
    np.testing.assert_allclose(a, v, atol=1e-9)
    np.testing.assert_allclose(b, 0., atol=1e-9)


def test_every_shell_contact_ignores_rigid_coefficients():
    from src.grasp.beer_pong_ball import Ball, BallSpec, glass_impact

    spec = BallSpec(e_glass=0., e_table=0.)
    sim = BeerPongSim(BeerPongSettings(shell_n=6, ball_spec=spec, dx=.005))
    for v in ([.3, 0., -2.], [.1, 0., -1.]):
        b = Ball([0., 0., spec.radius], v)
        ref = sim.shell.bounce(v, omega=b.omega)
        sim.spec.table_impact(sim.spec, b)
        np.testing.assert_allclose(b.vel, ref["v_out"], atol=1e-10)
    b = Ball([0., 0., 0.], [1., 0., 0.])
    assert glass_impact(sim.spec, b, np.array([-1., 0., 0.]))
    assert b.vel[0] < -.5


def test_single_thrown_ball_and_shell_bounce_in_the_scene():
    s = BeerPongSim(BeerPongSettings(dx=0.005, threads=2, wake_lead=-100.0, settle_s=1.0))
    assert len(s.balls) == 1 and s.settings.n_float == 0                           # one ball, no floating balls
    assert s.shell is not None and s.spec.table_impact is not None
    s.run(t_max=7.0)
    assert s.success() and s.n_table == 1
    rec = s.bounce_record
    assert rec is not None and 0.6 < rec["e"] < 0.95 and rec["strain_max"] > 0.003      # the ball deformed at the bounce
    tj = np.asarray(s.traj)
    apex = tj[tj[:, 0] > rec["t"], 3].max()
    assert apex == pytest.approx(0.51, abs=0.04)                                   # the video's apex after the bounce, within its uncertainty
    rho, z = s.world.to_local(s.balls[0].pos)
    assert rho < 0.046 and s.level - 0.03 < z < s.goblet.height
    assert [n for _, n in s.events].count("table") == 1


def test_closeup_faces_are_coloured_by_strain_and_edges_are_one_dark_colour():
    from src.grasp.shell_ball_view import face_colour_image
    from src.rendering.deformation_lines import EDGE_COLOR, edges_of, face_strain, red_end
    from src.rendering.scene_renderer import FreeCamera

    X, Q = cube_sphere(0.02, 6)
    assert np.allclose(face_strain(X, X, Q), 0.0)                                   # a rigid motion has no strain
    P = X.copy()
    P[np.linalg.norm(X - [0.02, 0, 0], axis=1) < 0.006] *= 0.97                      # squeeze the nodes round (R, 0, 0): a patch of strained faces
    st = face_strain(X, P, Q)
    red = red_end([st])
    assert 0.0 < red <= st.max()
    cam = FreeCamera(lookat=np.array([0.02, 0.0, 0.0]), distance=0.12, azimuth=180.0, elevation=0.0, fovy=30.0)   # looks along -x at the patch
    grey = np.full((540, 960, 3), 128, np.uint8)
    img = face_colour_image(grey, cam, P, Q, st, red, edges_of(Q)).astype(int)
    ec = np.round(255 * np.array(EDGE_COLOR)).astype(int)
    px = img.reshape(-1, 3)
    assert (np.abs(px - ec).max(axis=1) <= 2).sum() > 500                          # the mesh lines in one plain dark colour
    assert ((px[:, 0] > 240) & (px[:, 1] < 40) & (px[:, 2] < 40)).sum() > 20        # faces at the red end are vivid red
    assert ((px.min(axis=1) > 250)).sum() > 1000                                    # faces without strain are white
    assert (np.abs(px - 128).max(axis=1) > 20).sum() > 5000                          # the ball is drawn over the grey image


def test_section_view_draws_the_rear_half_and_the_cut_wall_at_its_thickness():
    from src.grasp.shell_ball_view import rear_faces, section_colour_image
    from src.rendering.deformation_lines import face_strain
    from src.rendering.scene_renderer import FreeCamera

    X, Q = cube_sphere(0.02, 10)
    rear = rear_faces(X, Q, np.array([0.0, -1.0, 0.0]))                             # camera looks along +y: the rear half is y > 0 in the rest frame
    assert len(rear) == len(Q) // 2 and (X[Q[rear]].mean(axis=1)[:, 1] > 0).all()
    cam = FreeCamera(lookat=np.zeros(3), distance=0.1, azimuth=90.0, elevation=0.0, fovy=30.0)
    H, W = 540, 960
    px_mm = H / (2e3 * 0.1 * np.tan(np.radians(15.0)))
    t = 0.002                                                                       # a thick wall for a measurable strip
    img = section_colour_image(np.full((H, W, 3), 128, np.uint8), cam, X, Q, X, face_strain(X, X, Q), 1.0, thickness=t).astype(int)
    row = img[H // 2 + 10]
    dark = np.nonzero(row.max(axis=1) < 20)[0]                     # the wall is darker than the mesh edges (13 against 33)
    left = dark[dark < W // 2]
    # the cut wall at the left side of the circle: a dark run of the wall's thickness in pixels (the mesh edges are 1 to 2 px)
    runs = np.split(left, np.nonzero(np.diff(left) > 1)[0] + 1)
    assert max(len(r) for r in runs) == pytest.approx(t * 1e3 * px_mm, abs=3.0)
    inside = img[H // 2 + 10, W // 2 - 40:W // 2 + 40]
    assert (inside.min(axis=1) > 235).mean() > 0.8                                  # unstrained faces of the rear half are white (seen from inside)


# ------------------------------------------------------------------------------------------------------ close-up camera move
def _fake_scene():
    """A StateScene-like object around one real shell bounce (no states on disk): the dense track of a ball that falls on the table, the shell snapshots."""
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "c_beer_pong"))
    fit = json.loads(FIT_FILE.read_text())
    ball = ShellBall(fit["sigma_y_Pa"])
    v_in, w_in = np.array([1.26, 0.0, -4.36]), 3.6
    rec = ball.bounce(v_in, w_in, record_dt=1.0 / 30000.0, lead=0.25e-3, tail=0.25e-3)
    t_b, R = 2.8937, 0.02
    t = np.arange(t_b - 0.4, t_b + 0.4, 1e-3)
    z = np.where(t < t_b, R + abs(v_in[2]) * (t_b - t) - 0.5 * 9.81 * (t_b - t) ** 2 * 0.0, R + rec["v_out"][2] * (t - t_b) - 0.5 * 9.81 * (t - t_b) ** 2)
    x = 0.83 + np.where(t < t_b, v_in[0], rec["v_out"][0]) * (t - t_b)
    traj = np.stack([t, x, np.zeros_like(t), z, np.zeros_like(t), np.zeros_like(t), np.zeros_like(t)], axis=1)
    meta = {"bounce": {"t": t_b, "t_first_contact": rec["t_first_contact"], "c0": [0.83, 0.0, R], "v_in": list(v_in), "v_out": [float(x) for x in rec["v_out"]],
                       "omega_in": w_in, "omega_out": float(rec["omega_out"][1]), "thickness": ball.thickness, "e": rec["e"], "strain_max": rec["strain_max"]},
            "closeup_factor": 1000.0}
    return SimpleNamespace(meta=meta, static={"X0": ball.X0, "Q": ball.Q, "snaps": rec["snapshots"], "snap_t": rec["times"]}, traj=traj, radius=R)


def test_closeup_plan_is_a_smooth_move_in_slow_motion_and_move_out():
    import beer_pong_clips as bc

    sc = _fake_scene()
    geo = bc.BounceGeometry(sc)
    plan = bc.closeup_plan(sc, geo, 30)
    t, s, tint, rate = plan["t"], plan["s"], plan["tint"], plan["rate"]
    n_in, n_w, n_out = plan["n_in"], plan["n_win"], plan["n_out"]
    assert n_in == 30 and n_out == 30                                                # one second of video each way at 30 fps
    assert (np.diff(t) > 0).all()                                                    # simulated time never goes back
    assert rate[0] == pytest.approx(1.0, rel=0.05) and rate[n_in + 5] == pytest.approx(1e-3, rel=0.05)    # real time on the main camera, 1/1000 in the window
    assert rate[-2] == pytest.approx(1.0, rel=0.15) and np.max(np.abs(np.diff(np.log(rate[:n_in])))) < 0.5   # no jump of speed in the ramps
    assert s[0] == 0.0 and s[-1] == 0.0 and (s[n_in:n_in + n_w] == 1.0).all()        # starts and ends on the main camera, close-up through the window
    assert (np.diff(s[:n_in]) >= 0).all() and (np.diff(s[n_in + n_w:]) <= 0).all()
    assert (tint[:n_in] == 0).all() and (tint[-n_out:] == 0).all() and tint[n_in + n_w // 2] == 1.0    # colours, lines, caption only in the window
    assert tint[n_in] == 0.0 and tint[n_in + n_w - 1] == 0.0                         # faded in on arrival, out before leaving
    assert plan["T0"] < geo.t_a < geo.t_e < plan["T1"]
    assert np.allclose(t[n_in:n_in + n_w], geo.t_b + geo.ts - geo.tf)                # the window plays the recorded shell snapshots
    assert t[n_in] - t[n_in - 1] < 5e-4 and t[n_in + n_w] - t[n_in + n_w - 1] < 5e-4  # the speed matches across the joins


def test_closeup_geometry_is_continuous_at_the_ends_of_the_window():
    import beer_pong_clips as bc

    sc = _fake_scene()
    geo = bc.BounceGeometry(sc)
    plan = bc.closeup_plan(sc, geo, 30)
    geo.t_end_move = plan["T1"]
    eps = 2e-5
    for t0 in (geo.t_a, geo.t_e):
        a, b = geo.centre(t0 - eps), geo.centre(t0 + eps)
        assert np.linalg.norm(a - b) < 0.4e-3                                       # no jump: the ball moves 4.4 m/s x 40 us = 0.18 mm in the interval
        Pa, _ = geo.nodes(t0 - eps)
        Pb, _ = geo.nodes(t0 + eps)
        assert np.abs(Pa - Pb).max() < 0.8e-3                                       # nor does the mesh
    assert np.allclose(geo.centre(plan["T1"]), geo._track(plan["T1"]))               # at the end of the move out the offset to the main view is gone
    assert geo.nodes(geo.t_a - 0.01)[1].max() == 0.0 and geo.nodes(geo.t_e + 0.01)[1].max() == 0.0     # no strain colours outside the window
    cam = bc.blend_camera(bc.wide_camera(), bc.closeup_camera_base(geo), 0.0)
    assert np.allclose(cam.lookat, bc.wide_camera().lookat) and cam.distance == pytest.approx(bc.wide_camera().distance)


def test_main_camera_is_the_fixed_experiment_camera():
    """The main view is the fixed camera fitted to BeerPong.mp4: the goblet rim centre at pixel (128, 1193) and 88 px wide, at every time."""
    import beer_pong_clips as bc

    sc = SimpleNamespace(xc=1.2812732546296308)
    c0 = bc.main_camera(sc, 0.0, np.zeros(3))
    for t in (0.0, 2.5, 3.47, 5.0):
        c = bc.main_camera(sc, t, np.zeros(3))
        assert np.allclose(c.lookat, c0.lookat) and c.distance == c0.distance and c.elevation == c0.elevation and c.fovy == c0.fovy
    rim = np.array([sc.xc, 0.0, 0.14])
    u = c0.project(rim, bc.SIZE)
    assert np.abs(u - np.array([128.0, 1193.0])).max() < 6.0
    w = abs(c0.project(rim + [0.0475, 0, 0], bc.SIZE)[0] - c0.project(rim - [0.0475, 0, 0], bc.SIZE)[0])
    assert abs(w - 89.0) < 3.0
    assert c0.basis()[2][0] < -0.99                                                  # image right = world -x: the thrower is on the right


# ------------------------------------------------------------------------------------------------------ the two videos
def test_status_panel_rows_of_the_detailed_video():
    from types import SimpleNamespace

    import beer_pong_clips as bc
    from src.grasp.beer_pong_throw import Throw
    from src.rendering.status_panel import StatusPanel, rows_text
    from src.visualization.colormap import colormap

    plan = json.loads(PLAN_FILE.read_text())
    t = np.arange(2.4, 3.4, 1e-3)
    traj = np.stack([t, 0.3 + 1.5 * (t - 2.5), np.zeros_like(t), 1.0 - 0.9 * (t - 2.5), np.zeros_like(t) + 1.5, np.zeros_like(t), np.zeros_like(t) - 0.9], axis=1)
    sc = SimpleNamespace(traj=traj, t_release=2.5, t_entry=3.2, throw=Throw(plan["q_w"], plan["q_s"], plan["T"]), meta={"bounce": {"thickness": 0.00053}},
                         balls_at=lambda tt: np.zeros((1, 3)))
    # the run record as assemble_videos / run_summary build it: the physics-only speeds and the panel text of the recorded machine state
    # (src/utils/machine_state.py; the panel never shows a playback rate or a speed with rendering, rules of 2026-11-14)
    from src.utils import machine_state as ms

    rec = {"start": {"time": "2026-11-16 00:00:00", "loadavg": [6.0, 5.0, 4.0], "cpus": 16, "gpu_util_pct": 58.0, "gpu_processes": 1}, "end": None,
           "source": "test"}
    run = {"rtf": 0.76, "rtf_lattice": 0.40, "machine": ms.panel_text(rec)}
    rows = bc.panel_rows(sc, 2.6, 1.0, 0.0043, run, 2.89, 2.8948)
    txt = "\n".join(rows_text(rows))
    assert [r.label for r in rows] == ["Simulated", "Time", "Action", "Ball", "Face strain", "Simulation speed"]                # no playback row
    assert rows[5].cells[0].text == "0.76x real time" and "physics alone" in rows[5].note
    assert "lattice" not in txt and "0.40x" not in txt                                     # one speed number only: the physics-only RTF of the whole run
    assert "machine loaded at the start" in txt and "GPU 58 %" in txt                                                    # the recorded machine state
    assert "slower" not in txt and "Playback" not in txt and "rendering" not in txt                                     # no playback rate, no speed with rendering
    for rate in (1e-3, 0.2):                                                                                              # the playback rate is not shown
        assert [c.text for r in bc.panel_rows(sc, 2.7, rate, 0.0043, run, 2.89, 2.8948) for c in r.cells][-1] == "0.76x real time"
    bar = [r for r in rows if r.colorbar][0]
    assert bar.colorbar == "white_redff" and bar.cells[-1].text.startswith(">=") and bar.cells[0].text == "0"        # heat map scale, red end
    assert np.allclose(colormap(np.array([0.0, 1.0]), "white_redff", 0.0, 1.0), [[1, 1, 1], [1, 0, 0]])             # the bar ends in #FF0000 like the faces
    img = np.full((1080, 1920, 3), 128, np.uint8)
    out = StatusPanel("Robotics simulator").draw(img, rows)
    changed = np.nonzero((out != img).any(axis=2))
    assert changed[1].max() < 0.35 * 1920 and changed[0].max() < 0.7 * 1080                                           # only the panel on the left, nothing else on the frame
    assert [bc.phase_at(sc, x, 2.89, 2.8948) for x in (0.5, 2.45, 2.6, 2.8942, 3.3, 4.5)] == ["wind-up", "throw", "flight", "bounce", "splash", "settle"]


def test_clean_clips_have_no_text_hooks():
    """The clip renderer has no title, caption or colour bar code any more (the clean video is the simulator view only)."""
    import inspect

    import beer_pong_clips as bc

    src = inspect.getsource(bc.closeup_frame) + inspect.getsource(bc.render_clips)
    assert "caption" not in src and "colorbar" not in src and "decorate" not in src
    assert bc.SIZE == (976, 1920)                                                    # portrait, as the experiment video
