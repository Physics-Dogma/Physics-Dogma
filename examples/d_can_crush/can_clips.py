"""Video pipeline of the Panda can scenarios (CLAUDE.md "Video pipeline"): states -> clips -> assembled video.

Step 1 (``save_states_of_run``, called by ``can_crush.py`` after the simulation): the frames that the clips use are written to
``results/<scenario>/states/`` (``src/utils/video_pipeline.py``): node positions of the shell (float32, one array per distinct
deformed state, the kinematic frames share one), arm joints, finger opening, robot and shell time, force and limit, phase, flags of the
clips a frame belongs to. Step 2 (``render_clips``) draws the clips from the states only (no physics):

* ``clips/main_{clean,detailed}.mp4``: the main camera, full frame (real robot time, the default since 2026-11-14; with ``--no-real-time`` kinematic
  frames in real time and contact frames thinned to 10 s per phase, slow motion);
* ``clips/contact_{clean,detailed}.mp4``: the close-up clip: starts on a main clip frame, the camera dollies in to the fingertip contact point
  (0.12 m, side scenario 0.17 m from above) arriving at the first contact, the loading until the force first reaches 90 % of the largest force of the first
  phase, the camera dollies out and the clip ends on a main clip frame;
* ``clips/plot_force.mp4``: the force against the limit of the robot as an animated plot (a component file, not in the videos).

``clean`` = the simulator view only (no text anywhere; the can carries the face heatmap in every view, white 0 to red at the 99th percentile; dark mesh
lines only in the close-up, faded in and out); ``detailed`` = the same frames plus the status panel on the left (all text: what is simulated, phase,
times, force, heatmap scale, physics-only simulation speed; no playback rate: the videos play in real robot time).
Step 3 (``assemble_scenario``): ``video_clean.mp4`` and ``video_detailed.mp4`` = the main clip alone (no zoom). No picture-in-picture, no plot on a view. The videos play in real robot time (``real_time=True``, the default of
``can_crush.py``); the slow-motion close-up clip ``clips/contact_slowmo_*.mp4`` (``slowmo=True``) is cut alone into
``video_slowmo_clean.mp4`` and ``video_slowmo_detailed.mp4``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import can_crush as cc  # noqa: E402
import closeup as cu  # noqa: E402
from src.rendering.camera_move import blend_camera  # noqa: E402
from src.utils import machine_state as ms  # noqa: E402
from src.utils import video_pipeline as vp  # noqa: E402
from src.utils.closeup_timeline import build_timeline  # noqa: E402

FPS = cc.FPS
W, H = cc.W, cc.H
# experiment camera (Aluminum can indent.mp4: portrait 720 x 1280, fixed phone camera, level, 14 cm above the table, 51 cm from the can, vertical FOV 69 degrees;
# the can stands right of the image centre, 0.71 of the width). Fitted from the can: 223 px for 122 mm (1.82 px/mm), base at 0.70 and top at 0.53 of the frame height.
MATCHED_VIEW = {"dent": dict(size=(1080, 1920), panel_scale=0.62, fovy=69.0, dist=0.513, height=0.141, shift=0.083, contact_dist=0.42)}


def matched_camera(ctx, FreeCamera):
    """Fixed camera of the experiment for the dent scenario: level, on the side of the can away from the robot (the pads close on the left and right of the
    image, so the can waist shows as a silhouette), looking along the hand direction towards the robot."""
    v = MATCHED_VIEW[ctx.scenario]
    a = np.asarray(ctx.avoid_dir, float)[:2]
    d = np.array([-a[1], a[0]])
    d = d / np.linalg.norm(d)
    if d @ np.array([ctx.geom["cx"], ctx.geom["cy"]]) < 0:
        d = -d                                              # d points from the robot to the can
    fwd = -d
    right = np.array([fwd[1], -fwd[0]])                     # camera right (x right, forward, z up: right = fwd x up)
    c = np.array([ctx.geom["cx"], ctx.geom["cy"]]) - right * v["shift"]
    az = np.degrees(np.arctan2(fwd[1], fwd[0]))
    return FreeCamera(lookat=np.array([c[0], c[1], v["height"]]), distance=v["dist"], azimuth=float(az), elevation=0.0, fovy=v["fovy"])
MAX_WINDOW_FRAMES = 300


# ---------------------------------------------------------------------------------------------------------------- step 1
def select_frames(sim, frames, stride_cap_s: float = 10.0) -> dict:
    """Frames the clips use (indices into ``frames``): ``main`` (kinematic frames all, contact frames thinned to ``stride_cap_s`` seconds of video
    per phase), ``window`` (first contact until 90 % of the first phase's largest force, thinned to MAX_WINDOW_FRAMES), ``want`` (stills)."""
    lp = sim.log["phase"]

    def pkey(f):
        return f["phase"] + str(lp[min(f["log_n"], len(lp)) - 1])

    by_phase = {}
    for i, f in enumerate(frames):
        if f["shell_t"] is not None:
            by_phase.setdefault(pkey(f), []).append(i)
    stride = {k: max(1, int(np.ceil(len(v) / (stride_cap_s * FPS)))) for k, v in by_phase.items()}
    main, count = [], {}
    for i, f in enumerate(frames):
        if f["shell_t"] is None:
            main.append(i)
        else:
            k = pkey(f)
            c = count.get(k, 0)
            if c % stride[k] == 0 or i == by_phase[k][-1]:
                main.append(i)
            count[k] = c + 1
    contact = [i for i, f in enumerate(frames) if f["shell_t"] is not None]
    want = {"start": 0, "end": len(frames) - 1}
    window, stride_w = [], 1
    if contact:
        want["touch"] = contact[0]
        pids = sorted({int(lp[min(frames[i]["log_n"], len(lp)) - 1]) for i in contact})
        for pid in pids:
            ids = [i for i in contact if int(lp[min(frames[i]["log_n"], len(lp)) - 1]) == pid]
            want[f"max_force_{sim.phases[pid]['name']}"] = max(ids, key=lambda i: frames[i]["F"])
            want[f"after_{sim.phases[pid]['name']}"] = ids[-1]
        first = [i for i in contact if frames[i]["phase"] == frames[contact[0]]["phase"]]
        fm = max(frames[i]["F"] for i in first)
        end = next(i for i in first if frames[i]["F"] >= 0.9 * fm)
        full = [i for i in contact if contact[0] <= i <= end]
        stride_w = max(1, int(np.ceil(len(full) / MAX_WINDOW_FRAMES)))
        window = full[::stride_w]
        if window[-1] != full[-1]:
            window.append(full[-1])
    return dict(main=main, window=window, want=want, stride=stride, stride_w=stride_w, pkey=pkey, contact=contact)


def save_states_of_run(out_dir: Path, sim, frames, sel: dict, S: dict | None = None) -> dict:
    """Step 1: write the states of the frames the clips use. Returns the index (``mb``: size on disk)."""
    o = sim.o
    keep = sorted(set(sel["main"]) | set(sel["window"]) | set(sel["want"].values()))
    pos = {i: k for k, i in enumerate(keep)}
    uniq, ix_of, ids = [], [], {}
    for i in keep:
        x = frames[i]["x"]
        if id(x) not in ids:
            ids[id(x)] = len(uniq)
            uniq.append(np.asarray(x, np.float32))
        ix_of.append(ids[id(x)])
    nan = float("nan")
    names = sorted({frames[i]["phase"] for i in keep})
    fl = [frames[i] for i in keep]
    slow = []
    for i in keep:
        f = frames[i]
        if f["shell_t"] is None:
            slow.append(1.0)
        else:
            dr = (o["snap_us"] * 1e-6) * sel["stride"][sel["pkey"](f)] * o["v_sim"] / o["v_real"]
            slow.append((1.0 / FPS) / dr)
    arrays = dict(q=np.array([f["q"] for f in fl]), opening=np.array([f["opening"] for f in fl]),
                  robot_t=np.array([f["robot_t"] for f in fl]), shell_t=np.array([nan if f["shell_t"] is None else f["shell_t"] for f in fl]),
                  F=np.array([nan if f["F_lim"] is None else f["F"] for f in fl]), F_lim=np.array([nan if f["F_lim"] is None else f["F_lim"] for f in fl]),
                  s=np.array([f["s"] for f in fl]), contact=np.array([f["shell_t"] is not None for f in fl]),
                  x_ix=np.array(ix_of, np.int32), in_main=np.isin(keep, sel["main"]), in_window=np.isin(keep, sel["window"]))
    w = sim.world
    static = dict(x_states=np.stack(uniq), tri=w.tri, quads=w.m.quads, phi=w.phi, is_wall=w.is_wall, n_circ=np.array(w.n_circ))
    meta = dict(scenario=sim.scenario, geom={k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in sim.geom.items()},
                avoid_dir=None if sim.avoid_dir is None else np.asarray(sim.avoid_dir).tolist(), opts={k: v for k, v in o.items() if isinstance(v, (int, float, str))},
                system_text=cc.system_text(sim), scenario_text=cc.SCN_TEXT[sim.scenario], fps=FPS,
                stride_w=sel["stride_w"], want={k: pos[v] for k, v in sel["want"].items()},
                slow_window=(1.0 / FPS) / ((o["snap_us"] * 1e-6) * sel["stride_w"] * o["v_sim"] / o["v_real"]),
                n_main=int(arrays["in_main"].sum()), n_window=int(arrays["in_window"].sum()))
    idx = vp.save_states(out_dir / "states", arrays, times=arrays["robot_t"], slow=slow, phases=names,
                         phase_ids=[names.index(f["phase"]) for f in fl], static=static, meta=meta,
                         units={"x_states": "m (world frame)", "q": "rad", "opening": "m", "robot_t": "s", "shell_t": "s", "F": "N", "F_lim": "N", "s": "m"})
    return idx


# ---------------------------------------------------------------------------------------------------------------- step 2
def smooth_held_pose(frames) -> int:
    """The arm joints and the finger opening are updated by the controller only every few shell frames during a contact phase (sample and hold),
    which makes the hand and a camera that follows the fingertip move in steps. Between the frames where they change, interpolate them linearly in
    robot time (a smooth reconstruction of the hand motion). Returns the number of frames changed."""
    n_changed, i, n = 0, 0, len(frames)
    while i < n:
        if not frames[i]["contact"]:
            i += 1
            continue
        j = i
        while j + 1 < n and frames[j + 1]["contact"] and frames[j + 1]["phase"] == frames[i]["phase"]:
            j += 1
        idx = list(range(i, j + 1))
        key = [idx[0]] + [k for k in idx[1:] if not (np.array_equal(frames[k]["q"], frames[k - 1]["q"]) and frames[k]["opening"] == frames[k - 1]["opening"])]
        if key[-1] != idx[-1]:
            key.append(idx[-1])
        if len(key) > 2:
            tk = np.array([frames[k]["robot_t"] for k in key])
            qk = np.array([frames[k]["q"] for k in key])
            ok = np.array([frames[k]["opening"] for k in key])
            for k in idx:
                t = frames[k]["robot_t"]
                frames[k]["q"] = np.array([np.interp(t, tk, qk[:, m]) for m in range(qk.shape[1])])
                frames[k]["opening"] = float(np.interp(t, tk, ok))
                n_changed += 1
        i = j + 1
    return n_changed


def load_context(out_dir: Path):
    """Rebuild what the renderers need from the states: a sim-like context, the frame dicts (with ``x``), the style and the reader."""
    from src.robot.panda import PandaArm

    r = vp.StateReader(Path(out_dir) / "states")
    m = r.index["meta"]
    st = r.static
    X = st["x_states"]
    world = SimpleNamespace(tri=st["tri"], phi=st["phi"], is_wall=st["is_wall"], n_circ=int(st["n_circ"]), m=SimpleNamespace(quads=st["quads"]))
    ctx = SimpleNamespace(scenario=m["scenario"], geom={k: (np.asarray(v) if isinstance(v, list) else v) for k, v in m["geom"].items()},
                          avoid_dir=None if m["avoid_dir"] is None else np.asarray(m["avoid_dir"]), arm=SimpleNamespace(arm=PandaArm()), world=world, o=m["opts"])
    A = {k: r.array(k) for k in r.index["keys"]}
    names = r.index["phases"]
    frames = []
    for k in range(r.n):
        sh = A["shell_t"][k]
        frames.append(dict(q=A["q"][k].astype(np.float64), opening=float(A["opening"][k]), robot_t=float(A["robot_t"][k]),
                           shell_t=None if np.isnan(sh) else float(sh), F=0.0 if np.isnan(A["F"][k]) else float(A["F"][k]),
                           F_lim=None if np.isnan(A["F_lim"][k]) else float(A["F_lim"][k]), s=float(A["s"][k]),
                           phase=names[r.index["phase_ids"][k]], x=X[A["x_ix"][k]], slow=r.index["slow"][k], contact=bool(A["contact"][k])))
    smooth_held_pose(frames)
    return ctx, frames, A, r


def frame_at(frames, times, t: float) -> dict:
    """State at robot time ``t`` between the stored frames: joints, finger opening and node positions interpolated linearly, the discrete
    fields (phase, force, shell time) from the nearer stored frame. A stored time returns that frame itself."""
    j = int(np.clip(np.searchsorted(times, t, side="right"), 1, len(times) - 1))
    i = j - 1
    fi, fj = frames[i], frames[j]
    if t <= times[i] or times[j] <= times[i]:
        return fi
    w = float((t - times[i]) / (times[j] - times[i]))
    near = fi if w < 0.5 else fj
    f = dict(near)
    f["q"] = (1 - w) * fi["q"] + w * fj["q"]
    f["opening"] = (1 - w) * fi["opening"] + w * fj["opening"]
    f["robot_t"] = float(t)
    f["x"] = fi["x"] if fi["x"] is fj["x"] else ((1 - w) * fi["x"] + w * fj["x"]).astype(np.float32)
    if fi["shell_t"] is not None and fj["shell_t"] is not None:
        f["shell_t"] = (1 - w) * fi["shell_t"] + w * fj["shell_t"]
        f["F"] = (1 - w) * fi["F"] + w * fj["F"]
    return f


def panel_rows(meta: dict, S: dict, red: float, n_elem: int, f: dict, rate: float, o: dict, machine: str = "machine load not recorded"):
    """Rows of the status panel (video_detailed.mp4): what is simulated, phase, times, force, the heatmap scale and the physics-only simulation speed.
    ``rate`` (robot s per video s) is not shown (no playback rate in the panel, rule of 2026-11-14). ``machine``: panel text of the recorded machine
    state of the run (``src/utils/machine_state.py``)."""
    from src.rendering.status_panel import PHASE_RGB, Cell, Row

    pill = PHASE_RGB.get(f["phase"], PHASE_RGB.get({"Push": "Squeeze", "Poke": "Squeeze", "Close": "Squeeze", "Move over": "Lift", "Retreat": "Lift"}.get(f["phase"], "Idle")))
    lim = f["F_lim"]
    speed = S.get("rtf_robot_time")
    prec = "float64 node positions" if S.get("position_f64") else "float32"
    return [Row("Simulated", [Cell("355 ml Al can", font="small")], note=f"shell FEM, plasticity, {n_elem:,} elements ({o['h_circ']:g} x {o['h_ax']:g} mm)"),
            Row("Scenario", [Cell(meta["scenario_text"], font="small")], rule=True),
            Row("Action", [Cell(f["phase"], badge=pill)]),
            Row("Robot time", [Cell(f"{f['robot_t']:.2f} s")]),
            Row("Shell time", [Cell("-" if f["shell_t"] is None else f"{f['shell_t'] * 1e3:.1f} ms")]),
            Row("Force", [Cell("-" if lim is None else f"{f['F']:.0f} N")], note="" if lim is None else f"robot limit {lim:.0f} N"),
            Row("Face strain", [Cell("0"), Cell(f">= {100 * red:.3g} %")], colorbar="white_red", note="mean edge strain of each face", rule=True),
            Row("Simulation speed", [Cell("n/a" if speed is None else (f"{speed:.3f}" if speed >= 0.01 else f"{speed:.2g}") + "x real time")], rule=True,
                note="physics alone, robot time / wall time\n" + (S["speed_source"] + "\n" if S.get("speed_source") else "")
                     + f"Warp GPU, {prec}\n" + machine)]


def render_clips(out_dir: Path, only: tuple = ("main", "contact", "force"), real_time: bool = True, slowmo: bool = False, machine_state=None) -> dict:
    """Step 2: draw the clips from the saved states (no physics). Every clip exists twice: ``*_clean.mp4`` (the simulator view only: no text, no panel,
    face heatmap in every view, mesh lines only in the close-up) and ``*_detailed.mp4`` (the same frames plus the status panel on the left).
    ``real_time``: the whole video plays in real robot time (the main clip samples the states every 1/30 s of robot time, the close-up has no ramp).
    ``slowmo``: also draw the slow-motion close-up (``contact_slowmo_*.mp4``: the same camera moves, the playback rate ramps from real time to the
    slow motion of the loading and back), which is the whole of ``video_slowmo_*.mp4``.
    ``machine_state``: record file of the run's machine state for the panel (default ``machine_state.json`` of the run; "not recorded" without one)."""
    out_dir = Path(out_dir)
    from PIL import Image
    from src.rendering.status_panel import StatusPanel

    ctx, frames, A, r = load_context(out_dir)
    meta = r.index["meta"]
    o = ctx.o
    S = json.loads((out_dir / "summary.json").read_text()) if (out_dir / "summary.json").exists() else {}
    machine = ms.panel_text(ms.load(out_dir, machine_state))
    sp = ms.load_speed(out_dir)             # the speed of a separate physics-only timing run of the same scene (panel_speed.json)
    if sp is not None:
        S = dict(S, rtf_robot_time=float(sp["rtf"]), speed_source=sp["source"])
        machine = ms.panel_text(sp["machine_state"])
    clips = out_dir / "clips"
    clips.mkdir(exist_ok=True)
    ft = dict(title=cc.font(22), sub=cc.font(16), big=cc.font(34), small=cc.font(22))
    title = (f"Panda pushes the can: {meta['scenario_text']}", meta["system_text"])      # only for plot_force.mp4
    main_idx = [k for k in range(r.n) if A["in_main"][k]]
    win_idx = [k for k in range(r.n) if A["in_window"][k]]
    contact_idx = [k for k in range(r.n) if frames[k]["contact"]]
    scene = cc.Scene(ctx, [frames[k] for k in main_idx])
    style = cc.CanStyle(ctx, frames, scene, contact_idx)
    n_elem = len(ctx.world.m.quads)
    panel = StatusPanel("Panda and a can")
    size, pscale = (W, H), None
    if ctx.scenario in MATCHED_VIEW:      # camera of the experiment video (portrait phone video), see README "Camera of the dent video"
        size, pscale = MATCHED_VIEW[ctx.scenario]["size"], MATCHED_VIEW[ctx.scenario]["panel_scale"]
        scene.cam = matched_camera(ctx, scene.FreeCamera)
        scene.az_inset = scene.cam.azimuth
    want = {k: v for v, k in meta["want"].items()}      # frame -> still name
    info = {}
    t0 = time.perf_counter()
    times = np.array([f["robot_t"] for f in frames])
    main_t_slow = np.array([frames[k]["robot_t"] for k in main_idx])
    if real_time:
        main_t = np.append(np.arange(times[0], times[-1], 1.0 / FPS), times[-1])      # one frame per 1/30 s of robot time everywhere
    else:
        main_t = main_t_slow

    def main_rate(f):
        return 1.0 if (real_time or f["shell_t"] is None) else 1.0 / f["slow"]

    class Pair:
        """Writes the same frame to the clean and the detailed clip."""

        def __init__(self, name):
            self.c = vp.ClipWriter(clips / f"{name}_clean.mp4", fps=FPS, preset="medium")
            self.d = vp.ClipWriter(clips / f"{name}_detailed.mp4", fps=FPS, preset="medium")

        def write(self, clean, f, rate):
            self.c.write(clean)
            det = panel.draw(clean, panel_rows(meta, S, style.red, n_elem, f, rate, o, machine), scale=pscale)
            self.d.write(det)
            return det

        def close(self):
            self.c.close()
            self.d.close()

    if "main" in only:        # face heatmap in every view, no mesh lines in the main view
        pw = Pair("main")
        for n_, t in enumerate(main_t if real_time else [None] * len(main_idx)):
            f = frame_at(frames, times, t) if real_time else frames[main_idx[n_]]
            pw.write(style.render(f, scene.cam, size=size, lines=False), f, main_rate(f))
            if n_ % 100 == 0:
                print(f"  main clips {n_}/{len(main_t)}  {time.perf_counter() - t0:.0f} s", flush=True)
        pw.close()
        for k, name in want.items():          # stills of the events (stored frames), with the panel
            f = frames[k]
            Image.fromarray(panel.draw(style.render(f, scene.cam, size=size, lines=False), panel_rows(meta, S, style.red, n_elem, f, main_rate(f), o, machine), scale=pscale)).save(out_dir / f"still_{name}.png")
        info["main_frames"] = len(main_t)
    variants = [(real_time, "contact")] + ([(False, "contact_slowmo")] if slowmo else [])
    for rt, name in variants if "contact" in only and win_idx else []:
        side = ctx.scenario == "side"
        t_arrive = frames[win_idx[0]]["robot_t"]
        if rt:
            win_t = np.arange(t_arrive, frames[win_idx[-1]]["robot_t"], 1.0 / FPS)
            rate_out = 1.0
        else:
            win_t = [frames[k]["robot_t"] for k in win_idx]
            after = next((k for k in main_idx if k > win_idx[-1]), main_idx[-1])
            rate_out = 1.0 / frames[after]["slow"] if frames[after]["shell_t"] is not None else 1.0
        tl = build_timeline(FPS, t_arrive, win_t, main_t if rt else main_t_slow, 1.0, rate_out, hold=1)

        def close_cam(f):
            if ctx.scenario in MATCHED_VIEW:      # same viewing direction as the matched camera, closer, portrait frame
                return scene.FreeCamera(lookat=cc.fr_pt(ctx, f), distance=MATCHED_VIEW[ctx.scenario]["contact_dist"], azimuth=scene.az_inset, elevation=-6.0, fovy=34.0)
            return scene.FreeCamera(lookat=cc.fr_pt(ctx, f), distance=0.17 if side else 0.12, azimuth=scene.az_inset,
                                    elevation=-32.0 if side else -12.0, fovy=34.0)

        stills = {int(round(q * (len(tl["t"]) - 1))): f"still_move_{n}.png" if rt else f"still_slowmo_move_{n}.png" for n, q in enumerate((0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 1.0))}
        pw = Pair(name)
        for n_, t in enumerate(tl["t"]):
            f = dict(frame_at(frames, times, t))
            rate = float(tl["rate"][n_])
            cam = blend_camera(scene.cam, close_cam(f), tl["cam"][n_])
            a = float(tl["style"][n_])                      # opacity of the mesh lines (close-up only)
            det = pw.write(style.render(f, cam, size=size, thin=style.keep_all, lines=a > 0, alpha=a), f, 1.0 if rt else rate)
            if n_ in stills:
                Image.fromarray(det).save(out_dir / stills[n_])
            if n_ % 50 == 0:
                print(f"  {name} clips {n_}/{len(tl['t'])}  {time.perf_counter() - t0:.0f} s", flush=True)
        pw.close()
        k_ = "" if rt else "_slowmo"
        info[f"contact{k_}_frames"] = len(tl["t"])
        i0 = int(np.argmin(np.abs((main_t if rt else main_t_slow) - tl["t_start"])))
        i1 = int(np.argmin(np.abs((main_t if rt else main_t_slow) - tl["t_end"])))
        info[f"timeline{k_}"] = dict(n_in=tl["n_in"], n_win=tl["n_win"], n_out=tl["n_out"], main_start_index=i0, main_end_index=i1, t_start=tl["t_start"], t_end=tl["t_end"],
                                rate_in=1.0, rate_win=tl["rate_win"], rate_out=rate_out, move_s=tl["n_in"] / FPS, real_time=rt)
    if "force" in only and win_idx:
        info["force_frames"] = _force_clip(clips / "plot_force.mp4", frames, win_idx, ft, title, o)
    info["render_s"] = time.perf_counter() - t0
    info["face_strain"] = dict(red_end_99th_percentile=style.red, largest=style.max, sampled_every_nth_contact_frame=style.sampled_every,
                               lines="all mesh lines, only in the close-up, faded in and out")
    old = json.loads((clips / "render.json").read_text()) if (clips / "render.json").exists() else {}
    (clips / "render.json").write_text(json.dumps({**old, **info}, indent=1, default=float))      # keeps the keys of the clips not drawn now
    return info


def _force_clip(path: Path, frames, win_idx, ft, title, o) -> int:
    """Animated plot of the contact force against the limit of the robot over the loading window, full frame (axes between the bars)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    t = np.array([frames[k]["robot_t"] for k in win_idx])
    t = t - t[0]
    F = np.array([frames[k]["F"] for k in win_idx])
    L = np.array([frames[k]["F_lim"] for k in win_idx])
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0.08, 0.18, 0.88, 0.62])
    ax.set_xlim(0, t.max() * 1.02)
    ax.set_ylim(0, 1.25 * max(np.nanmax(F), np.nanmax(L)))
    ax.set_xlabel("Robot time since the first contact (s)", fontsize=20)
    ax.set_ylabel("Push force (N)", fontsize=20)
    ax.tick_params(labelsize=17)
    ax.set_title("Contact force against the force limit of the robot", fontsize=24, loc="left")
    (lim,) = ax.plot([], [], color="black", lw=2.5, ls="--", label="Robot force limit (joint torques)")
    (fl,) = ax.plot([], [], color="#0000FF", lw=3.2, label="Measured contact force (this work)")
    (dot,) = ax.plot([], [], "o", color="#0000FF", ms=11)
    ax.legend(loc="upper left", fontsize=19)
    with vp.ClipWriter(path, fps=FPS) as cw:
        for n_, k in enumerate(win_idx):
            sl = slice(0, n_ + 1)
            lim.set_data(t[sl], L[sl])
            fl.set_data(t[sl], F[sl])
            dot.set_data([t[n_]], [F[n_]])
            fig.canvas.draw()
            img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
            f = dict(frames[k])
            cw.write(cc.compose(img, f, f"Force of the loading shown in the contact view, robot time {t[n_]:.2f} s after the first contact; limit from the arm joint torques and the pose.", title, ft))
    plt.close(fig)
    return len(win_idx)


# ---------------------------------------------------------------------------------------------------------------- step 3
def assemble_scenario(out_dir: Path) -> dict:
    """Step 3: ``video_clean.mp4`` and ``video_detailed.mp4`` = the main clip alone (fixed main camera, real time, no zoom, no close-up, no mesh lines),
    no text added by the assembler; ``clips/plot_force.mp4`` is not used. Close-up videos from the close-up clip alone (smooth zoom in, zoom out):
    ``video_slowmo_{clean,detailed}.mp4`` from ``contact_slowmo_*`` (slow-motion rate ramp), else, when the close-up clip plays in real time (dent),
    ``video_closeup_{clean,detailed}.mp4`` from ``contact_*``."""
    out_dir = Path(out_dir)
    try:
        SC = vp.StateReader(out_dir / "states").index["meta"]["scenario"]
    except FileNotFoundError:
        SC = None
    clips = out_dir / "clips"
    tl = json.loads((clips / "render.json").read_text()).get("timeline")
    size = MATCHED_VIEW[SC]["size"] if SC in MATCHED_VIEW else (W, H)
    res = {}
    for kind in ("clean", "detailed"):
        cuts = [vp.Cut(str(clips / f"main_{kind}.mp4"))]
        r = vp.assemble(cuts, out_dir / f"video_{kind}.mp4", size=size, fps=FPS)
        r["edit"] = [dict(clip=Path(x.clip).name, start=x.start, end=x.end) for x in cuts]
        res[kind] = r
        slow, contact = clips / f"contact_slowmo_{kind}.mp4", clips / f"contact_{kind}.mp4"
        if slow.exists():
            res[f"slowmo_{kind}"] = vp.assemble([vp.Cut(str(slow))], out_dir / f"video_slowmo_{kind}.mp4", size=size, fps=FPS)
        elif tl and tl.get("real_time") and contact.exists():
            res[f"closeup_{kind}"] = vp.assemble([vp.Cut(str(contact))], out_dir / f"video_closeup_{kind}.mp4", size=size, fps=FPS)
    res["frames"] = res["clean"]["frames"]
    res["seconds"] = res["clean"]["seconds"]
    return res
