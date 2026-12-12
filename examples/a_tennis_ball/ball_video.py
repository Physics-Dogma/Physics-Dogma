"""Videos of the tennis-ball drop: story video (overview at normal speed, then slow-motion section close-ups of the impacts) and
the titled version in the style of the benchmark videos (header with title and subtitle, footer with the case and a time counter).

Frames come from the simulator's own renderer (``src/rendering``): the Panda, the stand and the floor, the ball in tennis-ball
yellow-green from the deformed FEM surface (full ball, or the half ball cut by the symmetry plane y = 0 in the close-ups, which
shows the wall and the cavity). Every frame is a state of the simulation run (no interpolation of shapes except picking the nearest
recorded step).
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.rendering.camera_move import FADE_S, blend_camera, smooth  # noqa: E402
from src.rendering.closeup import StrainLines, caption, colorbar, draw_edge_lines, face_colored_surface, front_edge_mask  # noqa: E402
from src.rendering.deformation_lines import red_end  # noqa: E402
from src.utils.video_io import RGBVideoWriter  # noqa: E402

from ball_model import G, R_OUT  # noqa: E402
from ball_scene import BALL_X, FLOOR_Z, DropScene, ensure_ffmpeg  # noqa: E402
from ball_drop import DropSimulation, T_OPEN1, T_OPEN0, GRIP_JOINT, OPEN_JOINT  # noqa: E402

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
SIZE = (960, 720)
CAP = 64


class Timeline:
    """Random access to the state of a finished, recorded :class:`DropSimulation`."""

    def __init__(self, sim: DropSimulation) -> None:
        self.sim, self.ball = sim, sim.ball
        self.segments = []   # impact k: (t_start, floor_z_run, frames, res)
        for k, res in enumerate(sim.impacts):
            t0 = sim.touch_times[k] - res.t_touch
            self.segments.append((t0, res))
        self.zc_touch0 = FLOOR_Z + R_OUT + sim.gap0

    def impact_frame(self, k: int, t_local: float):
        res = self.segments[k][1]
        times = np.array([f[0] for f in res.frames])
        i = int(np.argmin(np.abs(times - t_local)))
        return res.frames[i][1], times[i]

    def state(self, t: float):
        """(x_world quarter nodes, finger opening, phase label)."""
        sim, b = self.sim, self.ball
        zc0 = FLOOR_Z + 1.80 + R_OUT
        # finger opening
        f = float(np.clip((t - T_OPEN0) / (T_OPEN1 - T_OPEN0), 0.0, 1.0))
        opening = GRIP_JOINT + (OPEN_JOINT - GRIP_JOINT) * f * f * (3.0 - 2.0 * f)
        t_rel = sim.t_release
        ax = np.array([BALL_X, 0.0, 0.0])
        if t < t_rel:
            return b.X0 + b.u_inf.reshape(-1, 3) + ax + [0, 0, zc0], opening, "hold"
        for k, (t0, res) in enumerate(self.segments):
            dur = res.t_leave
            if t0 <= t <= t0 + res.t_leave:
                u, _ = self.impact_frame(k, t - t0)
                z0_run = res.frames[0][1][2::3].min() * 0.0 + (b.X0[:, 2] + res.frames[0][1][2::3]).min()
                x = b.X0 + u.reshape(-1, 3)
                x = x + ax + [0, 0, FLOOR_Z - (z0_run - sim.gap0)]
                return x, OPEN_JOINT, f"impact {k + 1}"
        # ballistic: find the last impact that ended before t
        prev = [k for k, (t0, res) in enumerate(self.segments) if t0 + res.t_leave <= t]
        if not prev:
            tau = t - t_rel
            zc = zc0 - 0.5 * G * tau * tau
            return b.X0 + b.u_inf.reshape(-1, 3) + ax + [0, 0, zc], OPEN_JOINT, "fall"
        k = prev[-1]
        t0, res = self.segments[k]
        tau = t - (t0 + res.t_leave)
        zc = FLOOR_Z + R_OUT + res.v_out * tau - 0.5 * G * tau * tau
        u = res.u                       # shell state at lift-off, relative to its centre of mass
        return b.X0 + u.reshape(-1, 3) + ax + [0, 0, zc], OPEN_JOINT, f"flight {k + 1}"


def _fonts():
    return ImageFont.truetype(FONTB, 26), ImageFont.truetype(FONT, 18), ImageFont.truetype(FONT, 24)


def titled(img: np.ndarray, title: str, subtitle: str, case: str, counter: str) -> Image.Image:
    fb, fs, fc = _fonts()
    g = Image.new("RGB", (img.shape[1], img.shape[0] + CAP), (255, 255, 255))
    g.paste(Image.fromarray(img), (0, 0))
    d = ImageDraw.Draw(g, "RGBA")
    d.rectangle([0, 0, img.shape[1], 62], fill=(255, 255, 255, 215))
    d.text((12, 6), title, font=fb, fill=(20, 20, 20))
    d.text((12, 38), subtitle, font=fs, fill=(70, 70, 70))
    y = img.shape[0] + 16
    d.text((12, y), case, font=fc, fill=(20, 20, 20))
    d.text((g.width - 12 - d.textlength(counter, font=fc), y), counter, font=fc, fill=(20, 20, 20))
    return g


def label(img: np.ndarray, text: str) -> np.ndarray:
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im, "RGBA")
    f = ImageFont.truetype(FONT, 22)
    d.rectangle([0, im.height - 38, im.width, im.height], fill=(255, 255, 255, 190))
    d.text((12, im.height - 33), text, font=f, fill=(20, 20, 20))
    return np.asarray(im)


def save_states(sim: DropSimulation, out_dir: Path) -> None:
    """Step 1: the recorded states of every impact (time, shell displacement u float32, compressed) to ``out_dir/states/``."""
    import json

    d = out_dir / "states"
    d.mkdir(parents=True, exist_ok=True)
    arr = {}
    for k, res in enumerate(sim.impacts):
        arr[f"impact{k + 1}_t"] = np.array([f[0] for f in res.frames])
        arr[f"impact{k + 1}_u"] = np.stack([f[1] for f in res.frames]).astype(np.float32)
    np.savez_compressed(d / "states.npz", **arr)
    (d / "meta.json").write_text(json.dumps({"touch_times": list(sim.touch_times), "t_release": sim.t_release, "gap0": sim.gap0,
                                             "t_touch": [r.t_touch for r in sim.impacts], "t_leave": [r.t_leave for r in sim.impacts]}, indent=1))


def render_videos(sim: DropSimulation, out_dir: Path, *, title: str, subtitle: str, case: str, log=print) -> dict:
    """Video pipeline: states (``save_states``), clips (``clips/main*.mp4`` overview, ``clips/closeup_impact1*.mp4`` section close-up of
    the first impact in slow motion), then ``video.mp4`` / ``video_titled.mp4`` by cutting: overview up to the last frame before the
    first contact, the close-up, overview again from the first frame after the ball left the floor. (Clips are rendered from the
    simulation object here; the nonlinear run takes minutes per impact, so only the states are saved for it.)"""
    import subprocess

    ensure_ffmpeg()
    save_states(sim, out_dir)
    clips = out_dir / "clips"
    clips.mkdir(exist_ok=True)
    tl = Timeline(sim)
    scene = DropScene(sim.ball.mesh)
    overview = scene.camera_overview()
    t_end = sim.touch_times[-1] + sim.impacts[-1].t_leave - sim.impacts[-1].t_touch + 0.15

    def writers(name):
        return RGBVideoWriter(clips / f"{name}.mp4", fps=30.0), RGBVideoWriter(clips / f"{name}_titled.mp4", fps=30.0)

    def emit(w, img: np.ndarray, counter: str) -> None:
        w[0].write(img)
        w[1].write(np.asarray(titled(img, title, subtitle, case, counter)))

    w = writers("main")                         # overview, normal speed (30 frames per simulated second)
    n_a = int(t_end * 30) + 1
    for k in range(n_a):
        t = k / 30.0
        x, opening, ph = tl.state(t)
        emit(w, label(scene.render(x, opening, overview, SIZE), f"normal speed, {ph}"), f"t = {t:5.2f} s")
    for v in w:
        v.close()
    # close-up of the FIRST impact with a smooth move (no hard cut): the plan of linear_scene.plan_closeup (camera dollies in over about 1 s while
    # the playback rate ramps from real time to the slow motion, close-up, ramp and dolly out; both ends are frames of the main clip), the front
    # half dissolves into the section during the move, the face strain colours (mean edge strain of the face, corner nodes of the T10 faces;
    # white 0, red at the 99th percentile of the close-up frames), the dark element edges, the colour bar and the caption fade in on arrival
    from linear_scene import closeup_sequence, plan_closeup

    sec = scene.section
    ax = np.array([BALL_X, 0.0, 0.0])
    rest = sec.vertices(sim.ball.X0 + sim.ball.u_inf.reshape(-1, 3) + ax)        # the ball before the first impact
    sl = StrainLines(rest, sec.F, quarter=len(sec.copies), flip=[c for c, (sx, sy) in enumerate(sec.copies) if sx * sy < 0])
    res = sim.impacts[0]
    t_c = sim.touch_times[0]
    dt_f = float(np.median(np.diff([f[0] for f in res.frames])))                 # time between recorded frames of impact 1
    plan = plan_closeup(t_c, t_c + res.contact_time, dt=dt_f, t_hold=0.0)
    seq = closeup_sequence(plan)
    fps = plan["fps"]
    rate = np.gradient(np.array([q[0] for q in seq])) * fps
    dense = [q[0] for q in seq if q[2] is not None]
    red = max(1e-12, red_end([sl.face_values(sec.vertices(tl.state(t)[0])) for t in dense]))
    ccam0 = scene.camera_impact(z=FLOOR_Z + 0.034, dist=0.20)
    zoom = overview.distance / ccam0.distance
    n, m, n_fade = plan["n"], len(dense), int(round(FADE_S * fps))
    best = (-1.0, None)
    w = writers("closeup_impact1")
    for q, (ts, tm, j) in enumerate(seq):
        x, opening, ph = tl.state(ts)
        cz = float(0.5 * (x[:, 2].min() + x[:, 2].max()))
        ccam = scene.camera_impact(z=max(cz, FLOOR_Z + 0.034), dist=0.20)           # looks at the ball centre (not below the contact height)
        cam_i = blend_camera(overview, ccam, tm)
        w_look = 1.0 - (1.0 - tm) ** 2
        cam_i.lookat = (1.0 - w_look) * overview.lookat + w_look * ccam.lookat
        slow = 1.0 / rate[q]
        txt = f"normal speed, {ph}" if slow < 1.25 else f"slow motion x{slow:.0f}, {ph}"
        alpha = 0.0 if j is None else min(smooth(j / n_fade), 1.0 - smooth((j - (m - 1 - n_fade)) / n_fade))
        a_img = scene.render(x, opening, cam_i, SIZE)
        if tm > 0.0:
            a_img = np.round((1.0 - tm) * a_img + tm * scene.render(x, opening, cam_i, SIZE, section=True)).astype(np.uint8)
        img = label(a_img, txt)
        if alpha > 0.0:
            V = sec.vertices(x)
            vals = sl.face_values(V)
            scene.surface_hook = lambda Vv, Ff, vals=vals: face_colored_surface(Vv, Ff, vals, red)
            scene.rend.set_frame(scene.frame(x, OPEN_JOINT, section=True))
            styled = scene.rend.render(SIZE[0], SIZE[1], cam_i, style="camera", shadows=True)
            scene.surface_hook = None
            styled = draw_edge_lines(styled, cam_i, V, sl.edges, mask=front_edge_mask(V, sec.F, sl.edges, cam_i.position), width=0.7)
            styled = colorbar(styled, red, label="ball", ge=True, unit="face strain")
            styled = caption(styled, f"slow motion x{slow:.0f}, zoom x{zoom:.0f}, true scale, impact 1, section at y = 0, "
                                     f"contact {1e3 * res.contact_time:.1f} ms; faces coloured by face strain (white 0, red >= {red:.3g}, "
                                     f"99th percentile of the run), mesh lines dark")
            img = np.round((1.0 - alpha) * img + alpha * styled).astype(np.uint8)
            if alpha >= 1.0 and vals.max() >= best[0]:
                best = (float(vals.max()), img)
        emit(w, img, f"t = {ts:7.4f} s")
    for v in w:
        v.close()
    Image.fromarray(best[1]).save(out_dir / "still_closeup.png")      # impact 1, frame of the largest face strain
    n_c, k0, k1 = len(seq), plan["k0"], plan["k1"]
    for suffix in ("", "_titled"):
        h = SIZE[1] + (CAP if suffix else 0)   # every input is fitted into the main clip's size keeping its aspect ratio (letterbox)
        fit = f"scale={SIZE[0]}:{h}:force_original_aspect_ratio=decrease,pad={SIZE[0]}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1"
        fc = (f"[0:v]{fit},split[m1][m2];[m1]trim=start_frame=0:end_frame={k0},setpts=PTS-STARTPTS[a];[1:v]{fit},setpts=PTS-STARTPTS[c];"
              f"[m2]trim=start_frame={k1 + 1},setpts=PTS-STARTPTS[b];[a][c][b]concat=n=3:v=1:a=0[v]")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(clips / f"main{suffix}.mp4"), "-i",
                        str(clips / f"closeup_impact1{suffix}.mp4"), "-filter_complex", fc, "-map", "[v]", "-r", "30", "-c:v", "libx264",
                        "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        str(out_dir / f"video{suffix}.mp4")], check=True)
    cuts = dict(closeup_starts_at_s=k0 / 30.0, closeup_s=n_c / 30.0, closeup_ends_at_s=(k0 + n_c) / 30.0, move_s=n / fps, t_touch_s=t_c)
    log(f"[assemble] normal view 0 to {cuts['closeup_starts_at_s']:.3f} s, smooth close-up to {cuts['closeup_ends_at_s']:.3f} s ({n_c} frames, "
        f"{n / fps:.2f} s move each way), normal view again")
    return {"frames_overview": n_a, "frames_closeup": n_c, "closeup_red_end_face_strain_p99": red, "closeup_zoom": zoom, **cuts}
