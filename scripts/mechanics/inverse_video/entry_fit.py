"""Figure 3c inverse experiment: 600-element shell impact, measured approach and held-out descent."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import sys

import shutil
import numpy as np
from scipy import ndimage
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, least_squares

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.grasp.beer_pong_ball import BallSpec, World, acceleration
from src.grasp.goblet import GobletSpec
from src.grasp.shell_ball import ABS, ShellBall


def incoming_centers(movie):
    """Segment the motion-blurred yellow ball within loose hand-located windows."""
    ffmpeg = shutil.which("ffmpeg") or str(Path(sys.executable).with_name("ffmpeg"))
    ff = [ffmpeg, "-loglevel", "error", "-i", str(movie),
          "-vf", "select='eq(n,117)+between(n,123,127)'", "-fps_mode", "passthrough",
          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    rgb = np.frombuffer(subprocess.check_output(ff), np.uint8).reshape(6, 1920, 1080, 3)
    centers = {9: [], 16: [], 24: []}
    for i, (u, v) in enumerate([(860, 860), (805, 927), (750, 1007), (700, 1090), (650, 1170)], 1):
        patch = rgb[[0, i], v-72:v+72, u-65:u+65].astype(float)
        yellow = patch[..., :2].mean(axis=-1) - patch[..., 2]
        for threshold, points in centers.items():
            labels, _ = ndimage.label(yellow[1] - yellow[0] > threshold)
            sizes = np.bincount(labels.ravel())
            sizes[0] = 0
            index = sizes.argmax()
            if sizes[index] < 60:
                raise ValueError(f"Missing ball in frame {122+i}")
            y, x = ndimage.center_of_mass(labels == index)
            points.append([x + u - 65, y + v - 72])
    return centers


def project(uv, geom):
    """Published one-plane camera reconstruction, in metres, x pointing toward cup."""
    u, v = np.asarray(uv).T
    cx, cy = geom["principal_point_px"]
    f = geom["focal_length_px"]
    angle = np.deg2rad(geom["pitch_deg"])
    y = (cy - v) / f
    depth = geom["flight_plane_distance_mm"] / (np.cos(angle) + np.sin(angle)*y)
    return np.column_stack((-(u-cx)/f*depth, (np.cos(angle)*y - np.sin(angle))*depth)) / 1000


def arc(velocity, spin, duration):
    """Native flight acceleration and analytic forward sensitivities to vx, vz and spin."""
    ball = BallSpec()
    k = .5 * ball.rho_air * ball.area / ball.mass
    rotate = np.array([[0., 1.], [-1., 0.]])
    def rhs(t, state):
        v = state[2:4]
        speed = np.linalg.norm(v)
        acc = acceleration(ball, [v[0], 0, v[1]], [0., spin, 0.])[[0, 2]]
        dv = -k * ball.cd * (speed*np.eye(2) + np.outer(v, v)/speed)
        denom = 2.022 * ball.radius * abs(spin) + .981 * speed
        dv += k * ball.radius * spin * (speed/denom * rotate +
                2.022 * abs(spin) * ball.radius / denom**2 * np.outer(rotate@v, v/speed))
        dw = k * .981 * ball.radius * (speed/denom)**2 * (rotate@v)
        tangents = state[4:].reshape(4, 3)
        dacc = dv @ tangents[2:]
        dacc[:, 2] += dw
        return np.r_[v, acc, tangents[2:].ravel(), dacc.ravel()]
    initial = np.r_[0., 0., velocity, np.zeros(6), np.eye(2, 3).ravel()]
    return solve_ivp(rhs, (0, duration), initial, dense_output=True,
                     method="DOP853", rtol=2.e-9, atol=1.e-11).sol


@lru_cache(maxsize=5000)
def shell(vx, down, spin):
    """Direct shell solve; downstream flight receives the computed velocity and spin."""
    ball = ShellBall(None, projection=True, n=10, shell_threads=1)
    out = ball.bounce([vx, 0., -down], spin, model="shell")
    if out["model"] != "shell" or len(ball.Q) != 600 or out["t_contact"] <= 0 or out["v_out"][2] <= 0:
        raise RuntimeError("Incomplete shell impact")
    energy = out["energies_impact"]
    if any(energy[name] != 0. for name in ("plastic", "viscous", "damping")):
        raise RuntimeError("Elastic shell generated material dissipation")
    return np.array([out["v_out"][0], out["v_out"][2], out["omega_out"][1]]), {
        "contact_time_ms": 1000*out["t_contact"], "peak_force_N": out["peak_force"],
        "max_edge_strain": out["strain_max"], "plastic_work_J": energy["plastic"],
        "viscous_work_J": energy["viscous"], "damping_work_J": energy["damping"],
        "contact_dissipation_J": energy["contact_dissipation"]}


# Units per column: m/s, m/s, rad/s. The contact branch is piecewise smooth.
SHELL_STEPS = np.array([.0003, .0003, .003])
IN_NAMES = ["contact_x_rel_cup_m", "contact_rise_rel_frame128_m", "contact_time_rel_frame128_s",
            "incident_vx_m_s", "incident_downspeed_m_s", "incident_spin_rad_s"]


def prediction(p, times, derivative=False):
    x0, z0, t0, vx, down, spin = p
    post, _ = shell(*p[3:])
    pos = np.empty((len(times), 2))
    jac = np.zeros((len(times), 2, len(p)))
    for before in (True, False):
        use = times < t0 if before else times >= t0
        if not np.any(use):
            continue
        t = times[use] - t0
        velocity, omega = ([vx, -down], spin) if before else (post[:2], post[2])
        state = arc(velocity, omega, min(t) if before else max(t))(t).T
        pos[use] = state[:, :2] + [x0, z0]
        if not derivative:
            continue
        jac[use, :, :2] = np.eye(2)
        jac[use, :, 2] = -state[:, 2:4]
        if before:
            change = np.diag([1., -1., 1.])
        else:
            changes = []
            for offset in np.diag(SHELL_STEPS):
                plus = shell(*(p[3:] + offset))[0]
                minus = shell(*(p[3:] - offset))[0]
                changes.append((plus-minus)/(2*max(offset)))
            change = np.stack(changes, axis=1)
        jac[use, :, 3:] = state[:, 4:].reshape(-1, 4, 3)[:, :2] @ change
    return pos, jac


PARAMETER_SCALES = [.5, .1, .01, 1., 3., 20.]


def fit(times, points, initial):
    def residual(q):
        return (prediction(q, times)[0]-points).ravel()
    def jac(q):
        return prediction(q, times, True)[1].reshape(-1, len(q))
    lower = [-1, -.15, -.025, .3, 1.5, -60.]
    upper = [0, .15, .025, 3, 6., 60.]
    sol = least_squares(residual, initial, jac=jac, bounds=(lower, upper),
                        x_scale=PARAMETER_SCALES, max_nfev=60, ftol=2.e-8, xtol=2.e-8)
    if not sol.success or np.any(sol.active_mask):
        raise ValueError(f"Fit failed or reached bound: {sol.message}, {sol.active_mask}")
    return sol


def rms(error):
    return (1000*np.sqrt(np.mean(error**2, axis=0))).tolist()


def run(paper=None):
    fig = ROOT / "experiments/validation_metric" if paper is None else paper / "paper/figure_sources"
    track = np.load(fig / "validation_metric_data.npz")
    cal = json.loads((fig / "validation_metric_manifest.json").read_text())["entry"]
    geom = cal["geometry"]
    run_dir = ROOT / "examples/c_beer_pong/results/throw_dx3mm_dyn1116"
    native = json.loads((run_dir / "summary.json").read_text())
    video = track["entry_video_detections"]
    times_out = track["entry_video_t"]
    def coords(uv, camera=geom):
        return project(uv, camera) - [project([camera["rim_center_px"]], camera)[0, 0],
                                      project(video[:1, 2:4], camera)[0, 1]]
    published_points = np.column_stack((-track["entry_video_distance_mm"], track["entry_video_rise_mm"])) / 1000
    np.testing.assert_allclose(coords(video[:, 2:4]), published_points, atol=1e-10)
    earlier = np.arange(123, 128)
    pixels = incoming_centers((ROOT if paper is None else paper) / "experiments/BeerPong.mp4")
    times = np.r_[(earlier-128)*times_out[-1]/(video[-1, 0]-128), times_out]
    frames = np.r_[earlier, video[:, 0].astype(int)]
    train = (frames < 128) | ((frames >= 131) & (frames <= 137))
    test = frames >= 138
    points = coords(np.vstack((pixels[16], video[:, 2:4])))
    initial = [-.52, 0., 0., 1.4, 4., native["release"]["spin_rad_s"][1]]
    sol = fit(times[train], points[train], initial)
    p = sol.x
    model, J = prediction(p, times[train], True)
    predicted = prediction(p, times[test])[0]
    outgoing, details = shell(*p[3:])
    print(f"fit {p}, holdout {rms(predicted-points[test])}", file=sys.stderr, flush=True)
    native_xy = np.column_stack([np.interp(times[test], track["entry_sim_t"], track[k])
                                 for k in ("entry_sim_distance_mm", "entry_sim_rise_mm")])
    native_xy[:, 0] *= -1

    def check(h):
        numeric = []
        for offset in np.diag(h):
            plus = prediction(p+offset, times[train])[0]
            minus = prediction(p-offset, times[train])[0]
            numeric.append((plus-minus)/(2*max(offset)))
        num = np.stack(numeric, axis=-1).reshape(-1, len(p))
        return (np.linalg.norm(num-J.reshape(-1, len(p)), axis=0)/np.linalg.norm(num, axis=0)).tolist()
    check_steps = np.r_[[2.e-5, 2.e-5, 2.e-5], SHELL_STEPS*0.5]
    grad_checks = check(check_steps)
    if max(grad_checks) >= .01:
        raise ValueError(f"Full-trajectory tangent check exceeded 1%: {grad_checks}")
    scaled = J.reshape(-1,len(p)) * PARAMETER_SCALES
    svals = np.linalg.svd(scaled, compute_uv=False)
    # Geometry conversion is shared with the publication. Repeat with scale learned only
    # from sharp outlines before the holdout, keeping principal point, rim and pitch.
    sharp = [r for r in cal["measurements"] if r["calibration_frame"] and r["frame"] <= 137]
    pitch = np.deg2rad(geom["pitch_deg"])
    corrected = []
    for r in sharp:
        axis = next(f["minor_px"] for f in r["fits"] if f["saturation"] == 60)
        ray = (geom["principal_point_px"][1] - r["center_px"][1])/geom["focal_length_px"]
        corrected.append(axis / (np.cos(pitch) + np.sin(pitch)*ray))
    plane = geom["focal_length_px"] * cal["nominal_diameter_mm"] / np.median(corrected)
    train_xy = coords(np.vstack((pixels[16], video[:, 2:4])), dict(geom, flight_plane_distance_mm=plane))
    early = fit(times[train], train_xy[train], p)
    early_prediction = prediction(early.x, times[test])[0]

    world = World(goblet=GobletSpec(), xy=(0., 0.))
    ball = BallSpec()
    flight = arc(outgoing[:2], outgoing[2], .8)
    hit = brentq(lambda tau: flight(tau)[1]-world.goblet.level_z, .30, .8)
    elapsed = np.linspace(0., hit, 401)
    xy = flight(elapsed)[:2]
    path_x = p[0]+xy[0]
    clearance = [world.goblet.contact(abs(x), z+ball.radius)[0] - ball.radius for x,z in zip(path_x,xy[1])]
    gap = min(clearance)
    crossing = float(p[2]+hit)
    cross_state = flight(hit)
    np.testing.assert_allclose(cross_state[1], world.goblet.level_z, atol=1.e-9)
    assert cross_state[3] < 0
    # Flight stays above its starting height. Drag dissipates translational energy;
    # Magnus does no work. Speed is therefore bounded by the outgoing speed. Glass
    # signed distance is 1-Lipschitz, so every point is within this sampling bound.
    gap_bound = gap - .5*np.max(np.diff(elapsed))*np.linalg.norm(outgoing[:2])
    valid = gap_bound > 0 and abs(path_x[-1]) < world.goblet.rho_inner(world.goblet.level_z)
    return {
        "model": "Planar approach and departure under native drag/Magnus/gravity; direct 600-quad C++ BLT shell, projection=True, no gas, friction 0.25, isotropic linear elastic shell with fixed stiffness and zero material damping. Shell-computed outgoing velocity and spin. Shell impulse applied at impact in flight time.",
        "fit_frames": frames[train].tolist(), "held_out_frames": frames[test].tolist(),
        "parameters": dict(zip(IN_NAMES,p)), "solver_evaluations":sol.nfev,
        "solver_status":sol.message, "fixed_material": {"law":"linear elastic", "E_Pa": ABS["E"], "nu":ABS["nu"], "density_kg_m3":ABS["rho"]},
        "shell_result": {**details,"outgoing_vx_m_s":outgoing[0], "outgoing_vz_m_s":outgoing[1],
                         "outgoing_spin_rad_s":outgoing[2], "derived_velocity_ratio":outgoing[1]/p[4]},
        "train_rmse_x_z_mm":rms(model-points[train]), "held_out_rmse_x_z_mm":rms(predicted-points[test]),
        "published_sim_held_out_rmse_x_z_mm":rms(native_xy/1000-points[test]),
        "sensitivities": {"method":"Continuous analytic flight tangents in velocity and spin, chained with central differences of the full C++ shell output at each candidate; full-trajectory central differences at half the shell step for validation.",
                          "shell_steps_vx_down_spin":SHELL_STEPS.tolist(),
                          "full_trajectory_steps":check_steps.tolist(), "relative_column_errors":grad_checks,
                          "scaled_jacobian_parameter_scales":PARAMETER_SCALES,
                          "scaled_singular_values_m":svals.tolist(), "rank":int(np.linalg.matrix_rank(scaled))},
        "training_only_camera_scale_check":{"fit_scale_frames":[r["frame"] for r in sharp],"flight_plane_distance_mm":plane,
                                             "parameters":dict(zip(IN_NAMES,early.x)),
                                             "held_out_rmse_x_z_mm":rms(early_prediction-train_xy[test])},
        "entry":{"physical_plane_crossing_s_from_frame128":crossing, "physical_flight_from_contact_s":hit,
                 "recorded_s":float(track["entry_video_entry_s"]), "video_reading_bound_s":.020,
                 "cup_axis_offset_m":float(path_x[-1]), "center_z_above_table_m":float(cross_state[1]+ball.radius),
                 "crossing_velocity_x_z_m_s":cross_state[2:4].tolist(), "spin_rad_s":outgoing[2], "min_glass_gap_to_crossing_m":float(gap),
                 "continuous_glass_clearance_lower_bound_m":float(gap_bound),
                 "valid_direct_entry":bool(valid), "published_sim_coupling_trigger_s":float(track["entry_sim_entry_s"]),
                 "definition":"Descending ball bottom reaches nominal liquid level, with prior glass clearance checked. Table-touch center height is one ball radius. No liquid or arm replay."},
        "dense_postbounce":{"time_s":(elapsed+p[2]).tolist(), "distance_to_axis_mm":(-1000*path_x).tolist(),
                            "rise_mm":(1000*(p[1]+xy[1])).tolist()},
        "observations":{"frame":frames.tolist(), "time_s":times.tolist(), "distance_to_axis_mm":(-1000*points[:,0]).tolist(),
                        "rise_mm":(1000*points[:,1]).tolist(), "fit_mask":train.tolist(), "holdout_mask":test.tolist()},
        "incoming_segmentation":{"reference_frame":117,"frames":earlier.tolist(),"centroids_px":pixels[16]},
        "limitations":"One planar video with a camera reconstruction and unresolved impact-time force/deformation. Spin is inferred through the tangential impulse under fixed table friction. The fixed elastic modulus and shell geometry are model inputs. Only incident state and video registration are fitted. No independent material measurement, unseen throw or immersed trajectory.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", type=Path, help="Optional legacy paper checkout with paper/figure_sources and experiments")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("entry_fit_results.json"))
    args = parser.parse_args()
    result = run(args.paper)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(f"{args.out}: elastic shell, held-out x/z RMSE {result['held_out_rmse_x_z_mm']} mm")
