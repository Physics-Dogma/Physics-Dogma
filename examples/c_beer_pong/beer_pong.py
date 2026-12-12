#!/usr/bin/env python
"""Beer pong: the Franka Panda throws a ping-pong ball, it bounces once on the table and lands in a goblet of beer.

Modelled on BeerPong.mp4 (a person throws from the right, the ball bounces on a white table and drops into a footed goblet with balls already
floating in the beer). The Panda holds the ball in its fingers and throws it with a joint-space design that respects the Franka limits
(``src/grasp/beer_pong_throw.py``); the fingers open at the release. The ball flies in air (gravity, quadratic drag, Magnus lift from its spin,
table bounce by the ITTF rule, glass contacts: ``src/grasp/beer_pong_ball.py``) and enters the beer of the goblet, a free-surface D3Q19 lattice
Boltzmann simulation (``src/lbm``, Warp / C++ / Taichi) that the balls displace as moving obstacles; the force of the beer on a ball is the
reduced hydrodynamic model of ``src/grasp/beer_pong_scene.py`` (buoyancy, drag, added mass, wave damping). The two-way momentum-exchange
coupling (``--coupling lbm``) is kept but is unstable (see README). CAD of the goblet: ``examples/c_beer_pong/cad``.

    python examples/c_beer_pong/beer_pong.py                  # headless -> examples/c_beer_pong/results/<case>/ (summary.json, throw.png, log.npz)
    python examples/c_beer_pong/beer_pong.py --video          # + titled video.mp4 (1920x1080) and stills
    python examples/c_beer_pong/beer_pong.py --interactive    # live window (T: real time / fast, Space: pause, Esc: close)
    python examples/c_beer_pong/beer_pong.py --backend cpu    # C++ engine instead of Warp
    python examples/c_beer_pong/beer_pong.py --arm dynamic    # the torque-controlled dynamic Panda (src/grasp/beer_pong_dynamic.py): the ball
                                                            # a payload of the hand until the pads let it go, release from the actual arm
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys as _sys
import time
from pathlib import Path as _Path

import numpy as np

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # shared helpers in examples/
import _material_common as _mc
from _material_common import base_parser, beside_panel, default_threads, run_live, write_outputs

from src.grasp.beer_pong_scene import BeerPongSettings, BeerPongSim
from src.grasp.beer_pong_throw import QD_MAX, QDD_MAX, check_throw
from src.rendering.scene_renderer import FreeCamera, PandaFrame, SurfaceMesh
from src.utils import machine_state as ms

HERE = _Path(__file__).resolve().parent
TITLE = "This work (Robotics_simulator): Panda throws a ping-pong ball into a goblet of beer"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
BLUE = "#0000FF"
BADGES = {"wind-up": (47, 125, 225), "ready": (96, 106, 120), "throw": (232, 128, 32), "release": (232, 128, 32), "flight": (130, 96, 230),
          "splash": (34, 166, 110), "settle": (96, 106, 120), "done": (96, 106, 120)}
MM_PX, ELEV_COS, CUP_X_PX, RIM_Y_PX = 95.0 / 89.0, np.cos(np.radians(21.0)), 128.0, 1192.0   # video scale, see video_analysis/measure_goblet.py


def make_sim(args) -> BeerPongSim:
    s = BeerPongSettings(dx=args.dx, fps=args.fps, n_float=args.n_float, coupling=args.coupling, idle_skip=not args.no_idle_skip,
                         backend=args.backend, threads=args.threads or default_threads(), mach=args.mach, t_max=args.t_max,
                         shell=not args.rigid_ball, shell_backend=args.shell_backend, record_closeup=bool(args.video and not args.interactive),
                         ball_model=args.ball_model, heave_damping_ratio=getattr(args, "heave_damping_ratio", BeerPongSettings.heave_damping_ratio))
    if args.arm == "dynamic":   # 2026-11-15 l: the torque-controlled Panda, the ball a payload of the hand until the pads let it go
        from src.grasp.beer_pong_dynamic import DynamicBeerPongSim

        sim = DynamicBeerPongSim(s, arm_dt=args.arm_dt)
    else:
        sim = BeerPongSim(s)
    if sim.shell is not None:
        sim.shell.prepare(args.ball_model)     # the reduced ball loads its compiled code before the run, not in the bounce step
    return sim


# ---------------------------------------------------------------------------------------------- cameras
def _blend(a: FreeCamera, b: FreeCamera, s: float) -> FreeCamera:
    s = float(np.clip(s, 0.0, 1.0))
    s = s * s * (3 - 2 * s)
    return FreeCamera(lookat=(1 - s) * a.lookat + s * b.lookat, distance=float(np.exp((1 - s) * np.log(a.distance) + s * np.log(b.distance))),
                      azimuth=(1 - s) * a.azimuth + s * b.azimuth, elevation=(1 - s) * a.elevation + s * b.elevation,
                      fovy=(1 - s) * a.fovy + s * b.fovy)


def wide_camera() -> FreeCamera:
    """Side view along +y (the Panda on the left, the goblet on the right)."""
    return FreeCamera(lookat=np.array([0.72, 0.0, 0.55]), distance=2.05, azimuth=90.0, elevation=-5.0, fovy=34.0)


def close_camera(sim) -> FreeCamera:
    return FreeCamera(lookat=np.array([sim.xc, 0.0, 0.14]), distance=0.50, azimuth=90.0, elevation=-9.0, fovy=30.0)


def camera_at(sim, t: float) -> FreeCamera:
    """Wide shot for the wind-up and the throw, a slow dolly to the goblet during the flight, close on the entry and the beer."""
    tr, tf = sim.throw.t_release, sim.plan.get("t_flight") or 1.1
    close = close_camera(sim)
    if sim.released and sim.mode[0] == "air":              # keep the ball in view while it rises to the apex above the goblet
        h = max(0.0, float(sim.balls[0].pos[2]) - sim.goblet.height)
        close.lookat = np.array([sim.xc, 0.0, 0.14 + 0.5 * h])
        close.distance = min(0.5 + 1.5 * h, 1.6)
    tb = sim.plan.get("t_bounce") or 0.35
    return _blend(wide_camera(), close, (t - (tr + tb + 0.05)) / max(tf - tb - 0.35, 0.3))


def make_renderer(backend=None):
    from src.rendering.scene_renderer import PandaSceneLayout, PandaSceneRenderer

    layout = PandaSceneLayout(pedestal_height=0.0, colormap="white_red", table_center=(0.75, 0.0, -0.02), table_size=(2.5, 1.0, 0.04),
                              table_color=(0.94, 0.94, 0.96))
    return PandaSceneRenderer(None, layout, panda_fingers=True, backend=backend)


def rows(sim: BeerPongSim, frame) -> list:
    from src.rendering.status_panel import DIM_RGB, Cell, Row

    d = sim.describe()
    b = sim.balls[0]
    return [Row("Time", [Cell(f"{sim.t:.2f} s")]),
            Row("Action", [Cell(sim.phase.capitalize(), badge=BADGES.get(sim.phase, BADGES["done"]))]),
            Row("Ball", [Cell(f"{np.linalg.norm(b.vel):.2f} m/s"), Cell(f"z {1e3 * b.pos[2]:.0f} mm", DIM_RGB, font="small")],
                note=f"40 mm, 2.7 g, bounces on the table: {sim.n_table}", rule=True),
            Row("Goblet", [Cell("95 mm rim, 140 mm")], note=f"beer to {1e3 * (sim.goblet.height - sim.level):.0f} mm below the rim"),
            Row("Beer", [Cell("LBM D3Q19, free surface")],
                note=f"dx {1e3 * sim.dx:g} mm, {d['cells_total']} cells, {'running' if sim.lbm_on else 'at rest'}", rule=True),
            Row("Backend", [Cell(d["backend_label"])])]


# ---------------------------------------------------------------------------------------------- results
def video_track():
    """Ball positions of the video relative to the goblet: x [m] from its axis (towards the thrower) and the height above the table [m] with the
    two vertical scales of ``video_analysis/apex_after_bounce.py`` (ball size, and gravity), image-plane assumption. None without the track."""
    f = HERE / "video_analysis" / "track.npz"
    if not f.exists():
        return None
    d = np.load(f)["track"]
    d = d[d[:, 2] < 700]
    d = d[(d[:, 2] > CUP_X_PX + 20) & (d[:, 3] < RIM_Y_PX)]      # the arcs towards the goblet (the ball inside it is hidden)
    j = HERE / "video_analysis" / "bounce_apex.json"
    sg = json.loads(j.read_text())["mm_per_px_vertical_gravity"] if j.exists() else 0.995
    x = (d[:, 2] - CUP_X_PX) * MM_PX / 1e3
    return x, (1315.0 - d[:, 3]) * MM_PX / ELEV_COS / 1e3, (1315.0 - d[:, 3]) * sg / 1e3


def summary(sim: BeerPongSim, limits: dict) -> dict:
    L = sim.arrays()
    ev = {n: (t, p) for (t, n), p in zip(sim.events, sim.event_pos)}
    wall = np.asarray(L["wall_s"])
    lbm_wall = np.asarray(L["wall_lbm_s"])
    t = np.asarray(L["t"])
    on = t >= (sim.t_lbm_on if sim.t_lbm_on is not None else 1e9)
    b = sim.balls[0]
    rho, z = sim.world.to_local(b.pos)
    tb = [(tt, p) for (tt, n), p in zip(sim.events, sim.event_pos) if n == "table"]
    tr = sim.throw.t_release
    fl = np.array([x.pos for x in sim.balls[1:]]) if len(sim.balls) > 1 else np.zeros((0, 3))
    d = sim.describe()
    n = max(len(wall) - 1, 1)
    r = sim.spec.radius
    BP = np.asarray(L["ball"])                       # (steps, balls, 3) at the control steps
    gap = min(sim.world.glass_gap(p, r)[0] for step in BP[::2] for p in step)
    tj = np.asarray(L["traj"])
    gap_thrown = min(sim.world.glass_gap(p, r)[0] for p in tj[:, 1:4])
    pair = (min(np.linalg.norm(BP[:, i] - BP[:, j], axis=1).min() for i in range(BP.shape[1]) for j in range(i + 1, BP.shape[1])) - 2 * r
            if BP.shape[1] > 1 else float('nan'))
    tb0 = tb[0][0] if tb else None
    apex = float(tj[tj[:, 0] > tb0, 3].max()) if tb0 is not None else None
    va = json.loads((HERE / 'video_analysis' / 'bounce_apex.json').read_text()) if (HERE / 'video_analysis' / 'bounce_apex.json').exists() else None
    rec = sim.bounce_record
    dyn = getattr(sim, "arm_model", "kinematic") == "dynamic"
    if dyn and sim.release_state is not None:    # the release of the actual arm (the planned one stays in panda_limits and dynamic_arm)
        rs = sim.release_state
        v = np.asarray(rs["velocity_m_s"])
        release = {"t_s": rs["t_s"], "position_m": rs["position_m"], "velocity_m_s": rs["velocity_m_s"], "speed_m_s": float(np.linalg.norm(v)),
                   "angle_below_horizontal_deg": float(np.degrees(np.arctan2(-v[2], np.hypot(v[0], v[1])))), "spin_rad_s": rs["spin_rad_s"],
                   "source": "actual dynamic arm at the instant the pads let the ball go"}
    else:
        release = {"t_s": tr, "position_m": ev["release"][1].tolist(), "velocity_m_s": limits["release_velocity_m_s"],
                   "speed_m_s": limits["release_speed_m_s"], "angle_below_horizontal_deg": float(np.degrees(np.arctan2(-sim.plan["v_release"][2], sim.plan["v_release"][0]))),
                   "spin_rad_s": sim.plan["omega_release"]}
    out = {
        "system": "Franka Panda throws a 40 mm 2.7 g ping-pong ball; 1 bounce on the table; footed goblet (rim 95 mm, 140 mm tall) with 317 ml of beer "
                  f"(as water, no foam) and {sim.settings.n_float} floating balls; thrown ball: {'shell FEM' if sim.shell is not None else 'rigid'}; beer: free-surface LBM D3Q19 TRT + Smagorinsky, dx {1e3 * sim.dx:g} mm",
        "lands_in_cup": bool(sim.success()), "ball_final_radius_from_axis_mm": 1e3 * rho, "ball_final_height_above_beer_mm": 1e3 * (z - sim.level),
        "ball_final_mode": sim.mode[0], "table_bounces_before_entry": int(sim.n_table),
        "arm": "dynamic" if dyn else "kinematic",
        "release": release,
        "bounce": {"t_s": tb[0][0], "x_m": float(tb[0][1][0]), "distance_to_goblet_axis_m": float(sim.xc - tb[0][1][0])} if tb else None,
        "goblet_x_m": sim.xc, "release_to_goblet_axis_m": float(sim.xc - ev["release"][1][0]),
        "entry": {"t_s": sim.t_entry, "x_over_axis_mm": 1e3 * float(ev["coupled to the beer"][1][0] - sim.xc),
                  "speed_m_s": float(np.linalg.norm(L["traj"][np.argmin(np.abs(L["traj"][:, 0] - sim.t_entry)), 4:7]))} if sim.t_entry else None,
        "flight_time_release_to_entry_s": (sim.t_entry - tr) if sim.t_entry else None,
        "panda_limits": limits,
        "ball_model": ("shell FEM (src/shell), thin elastic-plastic shell, rigid away from the table contact" if sim.shell is not None else "rigid, ITTF restitution"),
        "bounce_apex_above_table_m": apex,
        "bounce_apex_video_m": None if va is None else dict(target=va["target_m"], uncertainty=va["uncertainty_m"], by_ball_size=va["apex_above_table_size_m"],
                                                           by_gravity=va["apex_above_table_gravity_m"]),
        "shell_ball": None if sim.shell is None else dict(
            sigma_y_MPa=sim.shell.sigma_y / 1e6, E_GPa=sim.shell.E / 1e9, nu=sim.shell.nu, density=sim.shell.rho, hardening_MPa=sim.shell.H / 1e6,
            thickness_mm=1e3 * sim.shell.thickness, mass_g=1e3 * sim.shell.shell_mass(), n_elements=len(sim.shell.Q), backend=sim.shell.backend,
            bounce=None if rec is None else dict(
                v_in=[float(x) for x in rec["v_in"]], v_out=[float(x) for x in rec["v_out"]], e_normal=rec["e"], kt=rec["kt"],
                omega_out_rad_s=float(rec["omega_out"][1]), contact_time_ms=1e3 * rec["t_contact"], peak_force_N=rec["peak_force"],
                max_edge_strain=rec["strain_max"], wall_s=rec["wall"], steps=rec["steps"]),
            ittf_drop_30p5cm=None if sim.fit is None else sim.fit.get("ittf")),
        "min_gap_ball_to_glass_mm": 1e3 * gap, "min_gap_thrown_ball_to_glass_mm": 1e3 * gap_thrown, "min_gap_ball_to_ball_mm": 1e3 * pair,
        "floating_balls_height_above_beer_mm": (1e3 * (fl[:, 2] - sim.level)).tolist(),
        "floating_depth_expected_mm": 1e3 * sim._draft(), "ball_fraction_submerged_expected": float(sim.spec.mass / 1000.0 / sim.spec.volume),
        "droplet_mass_final_rel": float(sim.lbm.mass_report()["droplets"] / sim.lbm.mass_report()["current"]) if sim.lbm_on else 0.0,
        "beer_level_final_minus_nominal_mm": (1e3 * (sim._levels([0])[0] - sim.level)) if sim.lbm_on else 0.0,
        "mass_total_change_rel_max_abs": float(np.abs(L["mass_rel"]).max()),
        "events": [(float(a), c) for a, c in sim.events],
        "lattice": d, "backend": d["backend"], "coupling": sim.settings.coupling, "idle_skip": sim.settings.idle_skip,
        "lattice_started_s": sim.t_lbm_on,
        # physics alone: the wall time of all steps (arm, ball in air, beer lattice, ball-beer model)
        "physics_rtf_all": float(sim.t / wall[1:].sum()), "wall_physics_s": float(wall[1:].sum()),
        "physics_rtf_lattice_running": float(on.sum() * sim.dt / wall[on].sum()) if on.any() else None,
        "physics_rtf_lattice_off": float((~on[1:]).sum() * sim.dt / wall[1:][~on[1:]].sum()) if (~on[1:]).any() else None,
        "wall_lattice_s": float(lbm_wall[1:].sum()), "control_steps": int(n),
    }
    if dyn:
        from src.grasp.beer_pong_dynamic import dynamic_summary

        out["dynamic_arm"] = dynamic_summary(sim)
    return out


def plot_throw(path, sim: BeerPongSim, limits: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    L = sim.arrays()
    tr = L["traj"]
    g = sim.goblet
    rec = sim.bounce_record
    fig, ax = plt.subplots(1, 4 if rec is not None else 3, figsize=(23 if rec is not None else 18, 5.2),
                           gridspec_kw={"width_ratios": [1.5, 1, 1] + ([0.9] if rec is not None else [])})
    for a in ax:
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    a = ax[0]
    vt = video_track()
    rim = g.height
    if vt is not None:
        a.plot(sim.xc - vt[0], vt[1], "o", color="k", ms=4, label="video, ball-size scale (image plane)")
        a.plot(sim.xc - vt[0], vt[2], "o", mfc="none", mec="0.35", ms=4, label="video, gravity scale (image plane)")
    a.plot(tr[:, 1], tr[:, 3], color=BLUE, lw=2, label="this work (ball centre)")
    a.axhline(0.0, color="0.6", lw=1)
    zz = np.linspace(0, g.height, 100)
    for s in (-1, 1):
        a.plot(sim.xc + s * g.rho_outer(zz), zz, color="0.45", lw=1.2)
    a.plot([sim.xc - g.rho_outer(0.0) * 0, sim.xc], [sim.level, sim.level], color="0.45", lw=0)
    a.fill_between([sim.xc - 0.05, sim.xc + 0.05], 0, sim.level, color="#d99a1c", alpha=0.35, lw=0)
    for (te, name), p in zip(sim.events, sim.event_pos):
        if name in ("release", "table", "coupled to the beer"):
            a.plot(p[0], p[2], "s" if name != "table" else "D", color=BLUE, ms=6, mfc="none")
            a.annotate({"release": "release", "table": "bounce", "coupled to the beer": "entry"}[name], (p[0], p[2]), (4, 6), textcoords="offset points",
                       fontsize=9, color=BLUE)
    a.set_xlabel("position along the throw [m]")
    a.set_ylabel("height above the table [m]")
    a.set_aspect("equal")
    a.legend(frameon=False, loc="upper right", fontsize=9)
    a.set_title("Side view")
    a = ax[1]
    t = np.asarray(L["t"])
    qd = np.gradient(np.asarray(L["q"]), t, axis=0)
    for j, c, ls in zip((1, 3, 5, 6), ("#0000FF", "#00A0A0", "#C000C0", "#00A000"), ("-", "--", "-", "-")):
        a.plot(t, np.abs(qd[:, j]) / QD_MAX[j], color=c, lw=1.5, ls=ls, label=f"joint {j + 1}")
    a.axhline(1.0, color="k", lw=1, ls="--")
    a.text(0.1, 1.02, "Franka limit", fontsize=9)
    a.set_xlim(0.0, sim.throw.t_end + 0.4)
    a.set_ylim(0, 1.15)
    a.set_xlabel("time [s]")
    a.set_ylabel("joint speed / speed limit")
    a.legend(frameon=False, fontsize=9, loc="center right")
    a.set_title("Panda joint speeds")
    a = ax[2]
    zb = np.asarray(L["ball"])[:, :, 2] - sim.level
    a.plot(t, 1e3 * zb[:, 0], color=BLUE, lw=1.8, label="thrown ball")
    for k in range(1, zb.shape[1]):
        a.plot(t, 1e3 * zb[:, k], color="0.4", lw=1.0, label="floating balls" if k == 1 else None)
    a.axhline(1e3 * (sim.spec.radius - sim._draft()), color="0.6", ls=":", lw=1)
    a.set_xlim(sim.t_entry - 0.3 if sim.t_entry else 0, t[-1])
    a.set_ylim(-5, 110)
    a.set_xlabel("time [s]")
    a.set_ylabel("ball centre above the beer surface [mm]")
    a.legend(frameon=False, fontsize=9)
    a.set_title("Entry and floating")
    if rec is not None:
        a = ax[3]
        a.plot(1e3 * (rec["force_t"] - rec["t_first_contact"]), rec["force"], color=BLUE, lw=1.8)
        a.set_xlim(-0.05, 1e3 * rec["t_contact"] + 0.15)
        a.set_xlabel("time from the first contact [ms]")
        a.set_ylabel("force of the ball on the table [N]")
        a.set_title(f"Shell ball bounce: e = {rec['e']:.3f}, peak strain {100 * rec['strain_max']:.2f} %")
    d = sim.describe()
    fig.suptitle(f"Panda throw into the goblet: {'shell' if sim.shell is not None else 'rigid'} ball 40 mm 2.7 g, beer LBM dx {1e3 * sim.dx:g} mm ({d['backend_label']})", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run_headless(args, sim: BeerPongSim, run_dir: _Path, case: str) -> dict:
    """Headless run. With ``--video`` the three steps of CLAUDE.md "Video pipeline": the states of every control step are saved while the physics runs,
    ``beer_pong_clips.py`` renders ``clips/main.mp4`` and ``clips/closeup.mp4`` from them and cuts ``video.mp4`` (the close-up is a smooth camera move, no cut)."""
    from PIL import Image

    import beer_pong_clips as bc

    rec = bc.StateRecorder(sim) if args.video else None
    machine0 = ms.snapshot()          # machine state before and after the physics (machine_state.json, the panel's machine line)
    nstep = 0
    last_phase = None
    t0 = time.perf_counter()
    t_cap = 0.0
    while not sim.done and sim.t < args.t_max:
        sim.step()
        nstep += 1
        if rec is not None:
            tc = time.perf_counter()
            rec.capture(sim)
            t_cap += time.perf_counter() - tc
        if sim.phase != last_phase:
            print(f"  t = {sim.t:6.2f} s  {sim.phase}  (wall {time.perf_counter() - t0:.1f} s)", flush=True)
            last_phase = sim.phase
    t_run = time.perf_counter() - t0 - t_cap
    ms.save(run_dir, machine0, ms.snapshot())
    limits = check_throw(sim.plan, sim.hold, t_move=sim.throw.t_move, t_pause=sim.throw.t_pause)
    fields = summary(sim, limits)
    fields["wall_state_saving_s"] = t_cap
    fields["run_rtf_with_rendering"] = float(sim.t / t_run)
    try:
        import subprocess as sp

        fields["gpu_load_at_end"] = sp.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"], capture_output=True,
                                           text=True, timeout=10).stdout.strip()
    except Exception:
        fields["gpu_load_at_end"] = "unknown"
    out = write_outputs(run_dir, "beer_pong", case, sim, t_run, fields)
    if getattr(sim, "arm_model", "kinematic") == "dynamic":   # the arm at every torque period and the friction hold of the ball
        np.savez_compressed(run_dir / "arm_log.npz", **sim.alog_arrays(), **{f"hold_{k}": np.asarray(v) for k, v in sim.hold_log.items()})
    plot_throw(run_dir / "throw.png", sim, limits)
    if args.video:
        idx = rec.save(sim, run_dir)
        print(f"  states -> {run_dir / 'states'} ({idx['n_frames']} frames, {idx['mb']} MB)", flush=True)
        t1 = time.perf_counter()
        rend = make_renderer()
        info = bc.render_clips(run_dir, rend)
        run = {"rtf": fields["physics_rtf_all"], "rtf_lattice": fields["physics_rtf_lattice_running"] or 0.0,
               "machine": ms.panel_text(ms.load(run_dir))}
        asm = bc.assemble_videos(run_dir, run)
        t_render = time.perf_counter() - t1
        fields["wall_render_s"] = t_render
        fields["physics_plus_render_rtf"] = float(sim.t / (fields["wall_physics_s"] + t_render))
        fields["video"] = {"frames": asm["frames"], "seconds": asm["seconds"], "files": ["video_clean.mp4", "video_detailed.mp4"],
                           "closeup": {k: v for k, v in info.get("closeup_slowmo", {}).items() if k in ("T0", "T1", "n_in", "n_win", "n_out", "slow", "frames")}}
        out = write_outputs(run_dir, "beer_pong", case, sim, t_run, fields)
        print(f"  videos -> {run_dir / 'video_clean.mp4'} and video_detailed.mp4 ({asm['frames']} frames, {asm['seconds']:.1f} s; close-up clip {info['closeup_slowmo']['frames']} frames: "
              f"move in {info['closeup_slowmo']['n_in']}, slow motion {info['closeup_slowmo']['n_win']}, move out {info['closeup_slowmo']['n_out']}; render {t_render:.0f} s)")
        bc.render_stills(run_dir, rend)
    print(f"[beer_pong] {'LANDED IN THE CUP' if sim.success() else 'MISSED: ' + (sim.message or 'see summary')}; sim {sim.t:.2f} s in {t_run:.1f} s wall, "
          f"physics {fields['physics_rtf_all']:.3f}x real time (lattice running {fields['physics_rtf_lattice_running']}) -> {run_dir}")
    return out


def main(argv=None):
    p = base_parser("beer_pong", __doc__)
    p.add_argument("--dx", type=float, default=3e-3, help="lattice spacing of the beer [m] (default 3 mm)")
    p.add_argument("--mach", type=float, default=0.25, help="lattice Mach number of the 2.5 m/s characteristic speed (sets the lattice time step)")
    p.add_argument("--fps", type=float, default=120.0, help="control steps per second")
    p.add_argument("--n-float", type=int, default=0, help="balls already floating in the goblet (default 0: the thrown ball alone)")
    p.add_argument("--rigid-ball", action="store_true", help="rigid ball with the ITTF restitution rule instead of the shell FEM ball")
    p.add_argument("--shell-backend", choices=["cpp", "warp", "python"], default="cpp", help="engine of the shell ball (default C++)")
    p.add_argument("--ball-model", choices=["shell", "rom"], default="shell",
                   help="table bounce on the full shell FEM (default again since 2026-11-13, user decision; results folder without _rom) or on the "
                        "floating-frame reduced model of the shell (src/shell/ball_rom.py, validated against the full shell: README '2026-11-12, speed'; "
                        "results folder throw_dx3mm_rom)")
    p.add_argument("--heave-damping-ratio", type=float, default=BeerPongSettings.heave_damping_ratio, help="wave-radiation damping ratio in the reduced hydrodynamic force model")
    p.add_argument("--coupling", choices=["hydro", "lbm"], default="hydro", help="force of the beer on a ball: reduced model (default) or LBM momentum exchange (unstable)")
    p.add_argument("--no-idle-skip", action="store_true", help="step the lattice from t = 0 (default: only when the thrown ball approaches the beer)")
    args = p.parse_args(argv)
    args.t_max = 9.0 if args.t_max == 60.0 else args.t_max
    sim = make_sim(args)
    sim.settings.closeup_fps = 30.0       # the slow motion factor is relative to the 30 fps of the clips
    d = sim.describe()
    case = f"throw_dx{1e3 * args.dx:g}mm" + ("" if args.coupling == "hydro" else "_lbmcoupling") + ("_nofreeze" if args.no_idle_skip else "") + ("_rigid" if args.rigid_ball else "") + (f"_float{args.n_float}" if args.n_float else "") + ("_rom" if args.ball_model == "rom" and not args.rigid_ball else "") + ("_dyn" if args.arm == "dynamic" else "") + (
        "_" + d["backend"] if d["backend"] != "warp" else "")
    if args.heave_damping_ratio != BeerPongSettings.heave_damping_ratio:
        case += f"_heave{args.heave_damping_ratio:g}"
    print(f"[beer_pong] goblet at x = {sim.xc:.3f} m, lattice {d['cells']} cells dt {1e6 * d['dt_lattice']:.0f} us ({d['lattice_steps_per_control']} per "
          f"{1e3 * d['control_dt']:.2f} ms control step), backend {d['backend_label']}; release {np.linalg.norm(sim.plan['v_release']):.2f} m/s at "
          f"t = {sim.throw.t_release:.2f} s")
    if args.interactive:
        _mc.make_renderer = make_renderer
        cam = beside_panel(wide_camera(), 0.12)
        return run_live(sim, args, camera=cam, rows=rows, camera_fn=lambda s, fr: beside_panel(camera_at(s, s.t), 0.12))
    run_dir = _Path(args.out) if args.out else HERE / "results" / case
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_headless(args, sim, run_dir, case)


if __name__ == "__main__":
    main()
