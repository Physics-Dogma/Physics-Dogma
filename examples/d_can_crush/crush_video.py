"""Video of the aluminium can crush (finest validated mesh 1.0 x 0.5 mm, 66,976 shell elements, Warp).

    python examples/d_can_crush/crush_video.py                      # run (dense snapshots) + render
    python examples/d_can_crush/crush_video.py --stage render       # re-render from the cached run
    python examples/d_can_crush/crush_video.py --render-only --case results/crush_video_2026-11-13 --stills results/crush_video_2026-11-13/crush_stills.png
                                                                  # re-render a moved result folder (its own crush_video.json and machine_state.json)

Stage ``run`` crushes the can at 1 m/s with one snapshot per 0.1 mm of platen travel, checks the self contact
(``max_interpenetration``, kinetic / internal energy, finite positions) every 2 mm and stops early if it breaks. Stage
``render`` draws the snapshots with the repo's OpenGL renderer (``src/rendering``) and writes
``results/crush_video/video_slowmo_clean.mp4`` and ``video_slowmo_detailed.mp4`` (the 3D view full frame; the detailed one has the status panel, no plot and no inset) and ``results/crush_stills.png``.
The playback is slowed down: the simulated crush lasts tens of milliseconds, the video about 20 s, so these are slow-motion videos by design (a real-time
video would be about 2 frames long). This is the one exception to the real-time rule of the videos (user decision 2026-11-14); the status panel says
plainly that it is slow motion and how long the whole crush really takes. See README.md.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import closeup as cu  # noqa: E402
import crush_run as cr  # noqa: E402
from src.shell.diagnostics import max_interpenetration  # noqa: E402
from src.utils import machine_state as ms  # noqa: E402

MM = 1e-3
RES = HERE / "results"
BLUE = "#0000FF"
EXP_PEAK_N = 1281.0       # mean of Hanafusa 1996 Table 6-2 (130.35, 132.50, 129.00 kgf = 1278, 1299, 1265 N), displacement not reported
W, H = 1920, 1080
K_RING, K_AXIAL = 8, 4   # lines drawn on the can: every 8th ring line and every 4th axial line (about a 4 mm grid at the 0.30 m camera distance)
PLATEN_HALF, PLATEN_THICK = 0.055, 0.014   # square steel platens, 110 x 110 x 14 mm


class StopCrush(Exception):
    pass


# ---------------------------------------------------------------------------------------------- run stage
def run_stage(a):
    m, info = cr.build_can_model(1.0 * MM, 0.5 * MM, 1.0, None, 0.1, "random", 1, 0.2, 0.2, (0.02, 0.05, 0.05), foot_height=10.0 * MM)
    z0 = [float(p.point[2]) for p in m.planes]   # plane heights at the start (bottom, top)
    snaps, checks, state = [], [], {}

    def on_snapshot(sim, rec):
        state["sim"], state["rec"] = sim, rec
        d = rec["disp"][-1]
        x = sim.engine.positions()
        if not np.all(np.isfinite(x)) or rec["kin_over_int"][-1] > 1.0:
            state["reason"] = "non-finite positions or kinetic energy above the internal energy"
            raise StopCrush
        if len(snaps) % a.check_every == 1 or len(snaps) == 1:
            ip = max_interpenetration(x, m)
            checks.append((d, ip, rec["kin_over_int"][-1]))
            print(f"  check {d * 1e3:6.2f} mm: interpenetration {ip:.4f}, KE/int {rec['kin_over_int'][-1]:.3f}", flush=True)
            if ip > a.max_pen:
                state["reason"] = f"self contact failed (interpenetration {ip:.2f} of the contact distance)"
                raise StopCrush

    t0 = time.time()
    reason = "reached the requested travel"
    try:
        r = cr.run(m, "warp", 1.0, a.travel * MM, ramp=1e-3, snapshots=(), verbose=True, snap_every=a.snap * MM, snaps_out=snaps, on_snapshot=on_snapshot)
        sim, rec = r["sim"], {k: r[k] for k in ("disp", "force", "time", "kin_over_int", "dt")}
        steps = int(r["steps"])
    except StopCrush:
        sim, rec = state["sim"], {k: np.array(v) for k, v in state["rec"].items()}
        reason = state["reason"]
        steps = int(sim.engine.steps)
    ip_end = max_interpenetration(sim.engine.positions(), m)
    wall = float(sim.wall)
    out = dict(travel_requested_mm=a.travel, travel_reached_mm=float(rec["disp"][-1] * 1e3), stop_reason=reason, steps=steps,
               physics_wall_s=wall, total_wall_s=time.time() - t0, sim_time_s=float(rec["time"][-1]), rtf=float(rec["time"][-1] / wall),
               elements=int(m.n_elem), nodes=int(m.n_nodes), n_snapshots=len(snaps), snap_mm=a.snap, final_interpenetration=ip_end,
               max_interpenetration_checked=max([c[1] for c in checks] + [ip_end]), checks=checks,
               kin_over_int_max=float(rec["kin_over_int"][len(rec["disp"]) // 20:].max()), dt_final=float(rec["dt"][-1]),
               backend=sim.backend)
    Path(a.cache).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.cache, snap_disp=np.array([d for d, _ in snaps]), snap_x=np.array([x for _, x in snaps]), quads=m.quads, z0=np.array(z0),
             node_thick=m.node_thick, **rec, info=json.dumps(out))
    print(json.dumps({k: v for k, v in out.items() if k != "checks"}, indent=1))
    return out


# ---------------------------------------------------------------------------------------------- render stage
def smooth_force(d_mm, F):
    """Force on a 0.02 mm grid, averaged over 0.2 mm (the raw chunk means oscillate at the element wave frequency)."""
    g = np.arange(0.0, d_mm.max(), 0.02)
    f = np.interp(g, d_mm, F)
    n = 11
    k = np.ones(n) / n
    return g, np.convolve(np.pad(f, (n // 2, n // 2), mode="edge"), k, mode="valid")


class CanScene:
    def __init__(self, quads, info, z_shift, node_phi):
        from src.rendering import meshes as M
        from src.rendering.scene_renderer import FreeCamera, PandaFrame, PandaSceneLayout, PandaSceneRenderer, SurfaceMesh

        class Renderer(PandaSceneRenderer):
            def scene_meshes(self, **kw):   # same scene without the Panda, the finger meshes and the box object
                out = super().scene_meshes(**kw)
                return [g for g in out if g not in (self.panda_visual, self.panda_collision, self.object)]

        lay = PandaSceneLayout(table_center=(0.0, 0.0, -0.0205), table_size=(0.7, 0.7, 0.04), pedestal_height=0.0, floor_z=-0.45,
                               table_color=(0.30, 0.31, 0.34), pedestal_color=(0.12, 0.12, 0.14))
        self.rend = Renderer(None, lay, backend="gl")
        self.M, self.PandaFrame, self.SurfaceMesh, self.FreeCamera = M, PandaFrame, SurfaceMesh, FreeCamera
        self.tri = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]]).astype(np.int64)
        self.z_shift = z_shift
        # brushed aluminium: vertical streaks (colour varies with the angle only) on a cool grey
        rng = np.random.default_rng(3)
        streak = sum(rng.normal() * np.sin(k * node_phi + rng.uniform(0, 6.28)) / np.sqrt(k) for k in range(20, 400, 7))
        streak = streak / np.abs(streak).max()
        self.colors = np.clip(np.array([0.68, 0.70, 0.74])[None, :] * (1.0 + 0.05 * streak[:, None]), 0, 1)
        self.platen_color = (0.45, 0.47, 0.51)
        self.rend.light.update(key_dir=(0.55, 0.6, -0.55), key=0.7, key_spec=0.5, ambient=0.30, fill=0.22)
        self.cam = FreeCamera(lookat=(0.06, 0.0, 0.062), distance=0.30, azimuth=90.0, elevation=-14.0, fovy=45.0)

    def frame(self, x, z_bot, z_top, face_rgb=None, with_can=True, paint=None, cam=None):
        """Render of the scene. ``face_rgb`` (one RGB per triangle): the can is drawn with one flat colour per face (strain colours);
        ``paint``: the whole can in one colour (mask render)."""
        M = self.M
        V = x.astype(np.float64).copy()
        V[:, 2] += self.z_shift
        zb, zt = z_bot + self.z_shift, z_top + self.z_shift
        h = PLATEN_HALF
        bot = M.box((0, 0, zb - 0.5 * PLATEN_THICK), (2 * h, 2 * h, PLATEN_THICK))
        top = M.box((0, 0, zt + 0.5 * PLATEN_THICK), (2 * h, 2 * h, PLATEN_THICK))
        surfaces = [self.SurfaceMesh(bot.vertices, bot.faces, rgb=self.platen_color, smooth=False),
                    self.SurfaceMesh(top.vertices, top.faces, rgb=self.platen_color, smooth=False)]
        col = None
        if with_can:
            if face_rgb is None and paint is None:
                surfaces.insert(0, self.SurfaceMesh(V, self.tri, rgb=(0.68, 0.70, 0.74), smooth=True))
                col = self.colors
            else:
                rgb = face_rgb if paint is None else np.tile(np.asarray(paint, np.float32), (len(self.tri), 1))
                Vd, Fd, col = cu.face_mesh(V, self.tri, rgb)
                surfaces.insert(0, self.SurfaceMesh(Vd, Fd, rgb=(0.68, 0.70, 0.74), smooth=True))
        fr = self.PandaFrame(q_arm=np.zeros(7), nodes_left=np.zeros((0, 3)), nodes_right=np.zeros((0, 3)), umag_left=np.zeros(0),
                             umag_right=np.zeros(0), object_center=np.zeros(3), object_R=np.eye(3), object_size=np.ones(3),
                             surfaces=surfaces, draw_object=False)
        self.rend.set_frame(fr)
        cache = self.rend._surface_cache
        k0 = 1 if with_can else 0
        if with_can:
            cache[0].set_colors(col)
            cache[0].material.specular, cache[0].material.shininess = (0.55, 40.0) if face_rgb is None else (0.25, 30.0)
        for k in (k0, k0 + 1):
            cache[k].material.specular, cache[k].material.shininess = 0.25, 24.0
        return self.rend.render(W, H, cam or self.cam, shadows=paint is None)


class CanStyle:
    """Drawing of the can after the first contact: faces coloured by face strain (white 0, red at the 99th percentile of the run),
    mesh lines in one dark colour (thinned), colour bar."""

    def __init__(self, sx, quads, scene, first=1, sample=1):
        self.rest = sx[0].astype(np.float64)
        self.quads = quads
        self.first = first
        self.edges = cu.edges_of(quads)
        rest = self.rest
        zw = rest[:, 2] - rest[:, 2].min()
        self.n_circ = int(np.sum(np.isclose(rest[:, 2], rest[0, 2]) & np.isclose(np.hypot(rest[:, 0], rest[:, 1]), np.hypot(*rest[0, :2]), atol=1e-4)))
        self.keep = cu.grid_keep(self.edges, self.n_circ, K_RING, K_AXIAL)
        vals = [cu.face_strain(rest, sx[i].astype(np.float64), quads).astype(np.float32) for i in range(first, len(sx), sample)]
        self.red = cu.red_end(vals)
        self.max = float(max(v.max() for v in vals))
        self.scene = scene
        sg = cu.vertex_normals(rest, scene.tri)
        rad = rest - rest.mean(axis=0)
        self.sign = 1.0 if float(np.mean(np.einsum("ij,ij->i", sg[:, :2], rad[:, :2]) * ((zw > 0.02) & (zw < 0.09)))) > 0 else -1.0

    def frame(self, i, x, z_bot, z_top, cam=None, keep=None, lines=True, alpha=1.0):
        """Heatmap faces always; the dark mesh lines (opacity ``alpha``) only if ``lines``."""
        sc = self.scene
        fs = cu.face_strain(self.rest, x.astype(np.float64), self.quads)
        img = sc.frame(x, z_bot, z_top, face_rgb=cu.quad_colors(fs, self.red), cam=cam)
        if not lines or alpha <= 0:
            return img
        mask = cu.can_mask(sc.frame(x, z_bot, z_top, paint=(1.0, 0.0, 1.0), cam=cam), sc.frame(x, z_bot, z_top, with_can=False, cam=cam))
        V = x.astype(np.float64).copy()
        V[:, 2] += sc.z_shift
        nrm = self.sign * cu.vertex_normals(V, sc.tri)
        out = cu.draw_lines(img, cam or sc.cam, V, self.edges[self.keep if keep is None else keep], nrm, mask, width=1.0, tri=sc.tri, eps=1.5e-3)
        return out if alpha >= 1.0 else np.round((1 - alpha) * img.astype(np.float32) + alpha * out.astype(np.float32)).astype(np.uint8)

    def legend(self, img, ft):
        return cu.colorbar(img, self.red, 40, 165, 220, ft["small_b"], ft["small_s"],
                           notes=(f"lines: every {K_RING}th ring,", f"every {K_AXIAL}th axial line", f"largest face strain {100 * self.max:.3g} %"))


def font(size):
    from PIL import ImageFont
    import matplotlib
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"), size)


def compose(scene3d, d_mm, t_ms, total_ms, play_s, title, ft, force_n=None, note=None):
    from PIL import Image, ImageDraw

    img = Image.fromarray(scene3d)
    dr = ImageDraw.Draw(img, "RGBA")
    dr.rectangle([0, 0, W, 64], fill=(255, 255, 255, 235))
    dr.text((24, 16), title, fill=(0, 0, 0), font=ft["title"])
    dr.rectangle([0, H - 118, W, H], fill=(255, 255, 255, 235))
    dr.text((24, H - 108), f"Simulated time {t_ms:6.2f} ms     Platen displacement {d_mm:5.1f} mm" + ("" if force_n is None else f"     Force {force_n:6.0f} N"), fill=(0, 0, 0), font=ft["big"])
    dr.text((24, H - 54), note or (f"Playback is slowed down: the simulated crush lasts {total_ms:.0f} ms at 1 m/s, shown here in {play_s:.0f} s "
            f"(about {play_s / (total_ms * 1e-3):.0f} times slower than real time)."), fill=(40, 40, 40), font=ft["small"])
    return np.asarray(img)


CASE = RES / "crush_video"      # states/ and clips/ of the crush video; the assembled video is results/crush_video.mp4
CLOSE_MM = 8.0                  # the close-up clip covers the first 8 mm of platen travel (foot ring yields, first wall folds)
CLOSE_HOLD = 2                  # frames per snapshot in the close-up clip (slow motion)


def cache_to_states(cache: Path, case: Path = CASE) -> dict:
    """Step 1 output of the run: the snapshots and the force log as states (``src/utils/video_pipeline.py``)."""
    from src.utils import video_pipeline as vp

    z = np.load(cache, allow_pickle=False)
    info = json.loads(str(z["info"]))
    sd, sx = z["snap_disp"], z["snap_x"]
    t_of = np.interp(sd, z["disp"], z["time"])
    g, f = smooth_force(z["disp"] * 1e3, z["force"])
    z0 = z["z0"]
    arrays = dict(x=sx, disp=sd, z_top=z0[1] - sd, force=np.interp(sd * 1e3, g, f))
    static = dict(quads=z["quads"], z0=z0, phi=np.arctan2(sx[0][:, 1], sx[0][:, 0]), log_disp=z["disp"], log_force=z["force"], log_time=z["time"])
    snap_dt = float(np.median(np.diff(t_of)))
    return vp.save_states(case / "states", arrays, times=t_of, slow=np.full(len(sd), 1.0 / FPS_DEFAULT / snap_dt), phases=["crush"], phase_ids=np.zeros(len(sd), int),
                          units={"x": "m", "disp": "m (platen travel)", "z_top": "m (upper platen plane)", "force": "N (platen force, smoothed over 0.2 mm)"},
                          static=static, meta=dict(info=info, fps=FPS_DEFAULT))


FPS_DEFAULT = 30.0


def _beside_panel(cam, frac: float = 0.17):
    """Camera moved sideways so that its look-at point appears ``frac`` of the view distance right of the image centre (the status panel covers the left)."""
    cam = cam.copy()
    cam.lookat = cam.lookat - frac * cam.distance * cam.basis()[2]
    return cam


def render_clips(case: Path = CASE, stills: Path | None = None, machine_state=None) -> dict:
    """Step 2: main clip (platen view, whole crush), close-up clip (lower wall, first 8 mm, slow motion) and force clip (force against platen
    displacement), all full frame, from the saved states only. The run's numbers come from ``<case>/crush_video.json`` if there is one, else
    ``results/crush_video.json``; the machine line of the panel from ``machine_state`` (record file, default ``<case>/machine_state.json``)."""
    from PIL import Image
    from src.rendering.camera_move import blend_camera
    from src.utils import video_pipeline as vp
    from src.utils.closeup_timeline import build_timeline, move_cover

    r = vp.StateReader(case / "states")
    info = r.index["meta"]["info"]
    st = r.static
    sx = r.array("x")
    sd = r.array("disp")
    F_of = r.array("force")
    t_of = np.array(r.index["times"])
    quads, z0 = st["quads"], st["z0"]
    scene = CanScene(quads, info, -z0[0], st["phi"])
    scene.cam = _beside_panel(scene.cam)             # the can appears right of the status panel of video_detailed (the same camera path in both videos)
    total_ms = float(st["log_time"][-1]) * 1e3
    n = len(sd)
    fps = FPS_DEFAULT
    ft = dict(title=font(22), big=font(40), small=font(26), small_b=font(22), small_s=font(18))
    title = (f"Empty 355 ml can (wall 0.103 mm, 3004-H19 body, 5182-H19 lid)  |  shell FEM, {info['elements']:,} elements "
             f"(1.0 x 0.5 mm)  |  platen 1 m/s  |  Warp GPU")
    style = CanStyle(sx, quads, scene, first=1, sample=1)
    print(f"faces: red end (99th percentile of all faces and frames) {style.red:.4f}, largest face strain {style.max:.4f}", flush=True)
    clips = case / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    play_s = n / fps
    still_at = [int(np.argmin(np.abs(sd * 1e3 - v))) for v in (0.0, 3.0, 10.0, 20.0, 40.0, sd.max() * 1e3)]
    stills_img = {}
    t0 = time.time()
    snap_dt = float(np.median(np.diff(t_of)))
    rate_main = snap_dt * fps                                  # simulated s per video s of the main clip (one snapshot per frame)

    def note_for(rate):
        return f"Playback {1.0 / rate:.0f} times slower than real time (platen 1 m/s, the simulated crush lasts {total_ms:.0f} ms)."

    from src.rendering.status_panel import Cell, Row, StatusPanel

    panel = StatusPanel("Platen crush of a can")
    cjf = next((f for f in (case / "crush_video.json", RES / "crush_video.json") if f.exists()), None)
    cj = json.loads(cjf.read_text()) if cjf else {}
    machine = ms.panel_text(ms.load(case, machine_state))
    n_elem = len(quads)

    def rows(dsp, t, Fn, rate):
        rtf = cj.get("rtf")
        return [Row("Simulated", [Cell("355 ml Al can", font="small")], note=f"shell FEM, plasticity, {n_elem:,} elements (1.0 x 0.5 mm)"),
                Row("Scenario", [Cell("axial crush between two platens", font="small")], rule=True),
                Row("Platen speed", [Cell("1 m/s")]),
                Row("Simulated time", [Cell(f"{t * 1e3:.2f} ms")]),
                Row("Platen travel", [Cell(f"{dsp * 1e3:.1f} mm")]),
                Row("Force", [Cell(f"{Fn:.0f} N")], note="on the platen"),
                Row("Face strain", [Cell("0"), Cell(f">= {100 * style.red:.3g} %")], colorbar="white_red", note="mean edge strain of each face", rule=True),
                Row("Slow motion", [Cell(f"the whole crush takes {total_ms * 1e-3:.3f} s", font="small")]),
                Row("Simulation speed", [Cell("n/a" if rtf is None else f"{rtf:.1e}x real time")], rule=True,
                    note="physics alone, simulated time / wall time\nWarp float32 GPU\n" + machine)]

    class Pair:
        def __init__(self, name):
            self.c = vp.ClipWriter(clips / f"{name}_clean.mp4", fps=fps, preset="slow", crf=17)
            self.d = vp.ClipWriter(clips / f"{name}_detailed.mp4", fps=fps, preset="slow", crf=17)

        def write(self, clean, dsp, t, Fn, rate):
            self.c.write(clean)
            det = panel.draw(clean, rows(dsp, t, Fn, rate))
            self.d.write(det)
            return det

        def close(self):
            self.c.close()
            self.d.close()

    # face heatmap in every view, no mesh lines in the main view
    pw = Pair("main")
    for i in range(n):
        det = pw.write(style.frame(i, sx[i], z0[0], z0[1] - sd[i], lines=False), sd[i], t_of[i], float(F_of[i]), rate_main)
        if i in still_at:
            stills_img[i] = det
        if i % 50 == 0:
            print(f"  main clips {i}/{n}  {time.time() - t0:.0f} s", flush=True)
    pw.close()
    # close-up on the lower wall (the foot ring yields first): the camera dollies in from the main view, the strain colours fade in on arrival,
    # fade out before the camera dollies back; the playback rate ramps with the camera (no hard cut, CLAUDE.md)
    w_end = int(np.searchsorted(sd * 1e3, CLOSE_MM))
    rest = sx[0]
    zw = rest[:, 2] - rest[:, 2].min()
    r_wall = float(np.median(np.hypot(rest[:, 0], rest[:, 1])[(zw > 0.04) & (zw < 0.06)]))
    ctr = np.array([0.0, -r_wall, rest[:, 2].min() + 0.016 - z0[0]])
    close_cam = _beside_panel(scene.FreeCamera(lookat=ctr, distance=0.07, azimuth=scene.cam.azimuth, elevation=-8.0, fovy=45.0))
    keep = cu.grid_keep(style.edges, style.n_circ, 2, 1)
    cover = move_cover(fps, rate_main, rate_main / CLOSE_HOLD)
    s_a = int(np.ceil((cover + 0.5 * snap_dt) / snap_dt)) + 1     # the camera arrives after the first move-in has run (the data start at contact: no earlier frames)
    rate_win = rate_main / CLOSE_HOLD                           # the window plays CLOSE_HOLD times slower: states are interpolated between the snapshots (no repeated frames)
    win_grid = np.arange(t_of[s_a], t_of[w_end], rate_win / fps)
    tl = build_timeline(fps, float(t_of[s_a]), win_grid, t_of, rate_main, rate_main, hold=1)

    def state_at(t):
        j = int(np.clip(np.searchsorted(t_of, t, side="right"), 1, n - 1))
        i = j - 1
        w = 0.0 if t <= t_of[i] else float((t - t_of[i]) / (t_of[j] - t_of[i]))
        x = sx[i] if w == 0.0 else ((1 - w) * sx[i] + w * sx[j]).astype(np.float32)
        dsp = (1 - w) * sd[i] + w * sd[j]
        return x, float(dsp), float((1 - w) * F_of[i] + w * F_of[j])

    stills_at = {int(round(q * (len(tl["t"]) - 1))): f"still_move_{k}.png" for k, q in enumerate((0.0, 0.15, 0.3, 0.45, 0.6, 0.8, 0.9, 1.0))}
    pw = Pair("closeup")
    for k, t in enumerate(tl["t"]):
        x, dsp, Fn = state_at(t)
        cam = blend_camera(scene.cam, close_cam, tl["cam"][k])
        a = float(tl["style"][k])                       # opacity of the mesh lines (close-up only)
        det = pw.write(style.frame(0, x, z0[0], z0[1] - dsp, cam=cam, keep=keep, lines=a > 0, alpha=a), dsp, t, Fn, float(tl["rate"][k]))
        if k in stills_at:
            Image.fromarray(det).save(case / stills_at[k])
        if k % 50 == 0:
            print(f"  close-up clips {k}/{len(tl['t'])}  {time.time() - t0:.0f} s", flush=True)
    pw.close()
    i0 = int(np.argmin(np.abs(t_of - tl["t_start"])))
    i1 = int(np.argmin(np.abs(t_of - tl["t_end"])))
    _force_clip(clips / "plot_force.mp4", sd, F_of, t_of, total_ms, play_s, title, ft, fps)
    if stills is not None:
        tiles = [Image.fromarray(stills_img[i]).resize((960, 540), Image.LANCZOS) for i in still_at]
        sheet = Image.new("RGB", (1920, 1620), "white")
        for k, t in enumerate(tiles):
            sheet.paste(t, ((k % 2) * 960, (k // 2) * 540))
        sheet.save(stills)
    out = dict(face_strain_red_end=style.red, face_strain_largest=style.max, frames=n, closeup_frames=len(tl["t"]), closeup_slow_vs_real=1.0 / tl["rate_win"],
               main_slow_vs_real=1.0 / rate_main, render_s=time.time() - t0,
               timeline=dict(n_in=tl["n_in"], n_win=tl["n_win"], n_out=tl["n_out"], main_start_index=i0, main_end_index=i1, t_start=tl["t_start"], t_end=tl["t_end"],
                             move_s=tl["n_in"] / fps, camera_arrives_at_mm=float(sd[s_a] * 1e3), window_to_mm=CLOSE_MM))
    (case / "render.json").write_text(json.dumps(out, indent=1))
    return out


def _force_clip(path, sd, F_of, t_of, total_ms, play_s, title, ft, fps) -> None:
    """Force against platen displacement growing with the platen, full frame (between the title and caption bars)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.utils import video_pipeline as vp

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0.08, 0.18, 0.88, 0.62])
    ax.set_xlim(0, sd.max() * 1e3 * 1.02)
    ax.set_ylim(0, 1500)
    ax.set_xlabel("Platen displacement (mm)", fontsize=20)
    ax.set_ylabel("Axial force on the platen (N)", fontsize=20)
    ax.tick_params(labelsize=17)
    ax.set_title("Force against platen displacement", fontsize=24, loc="left")
    ax.plot([0], [EXP_PEAK_N], "D", color="black", ms=11, clip_on=False, label="Measured peak load (Hanafusa 1996)")
    (line,) = ax.plot([], [], color=BLUE, lw=3.2, label="This work (shell FEM, Warp)")
    (dot,) = ax.plot([], [], "o", color=BLUE, ms=11)
    ax.legend(loc="upper right", fontsize=19)
    with vp.ClipWriter(path, fps=fps) as cw:
        for i in range(len(sd)):
            line.set_data(sd[: i + 1] * 1e3, F_of[: i + 1])
            dot.set_data([sd[i] * 1e3], [F_of[i]])
            fig.canvas.draw()
            img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
            cw.write(compose(img, sd[i] * 1e3, t_of[i] * 1e3, total_ms, play_s, title, ft, force_n=float(F_of[i]),
                             note="Force on the platen against its displacement, the same crush as in the main view."))
    plt.close(fig)


def assemble_video(case: Path = CASE, out: Path | None = None) -> dict:
    """Step 3: ``results/crush_video/video_slowmo_clean.mp4`` and ``video_slowmo_detailed.mp4`` (the whole video is slow motion): the main view to the start of the camera move, the close-up clip (dolly in,
    close-up with the mesh lines, dolly out; it starts and ends on main clip frames, so the cuts are invisible), the main view after it. ``plot_force.mp4`` is not used."""
    from src.utils import video_pipeline as vp

    fps = FPS_DEFAULT
    clips = case / "clips"
    tl = json.loads((case / "render.json").read_text())["timeline"]
    res = {}
    for kind in ("clean", "detailed"):
        m, c = str(clips / f"main_{kind}.mp4"), str(clips / f"closeup_{kind}.mp4")
        cuts = []
        if tl["main_start_index"] > 0:
            cuts.append(vp.Cut(m, 0.0, tl["main_start_index"] / fps))
        cuts += [vp.Cut(c), vp.Cut(m, (tl["main_end_index"] + 1) / fps, None)]
        res[kind] = vp.assemble(cuts, case / f"video_slowmo_{kind}.mp4", size=(W, H), fps=fps)
    res["frames"], res["seconds"] = res["clean"]["frames"], res["clean"]["seconds"]
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all", choices=["all", "run", "render"])
    ap.add_argument("--render-only", action="store_true", help="steps 2 and 3 from the saved states (clips, then video)")
    ap.add_argument("--assemble-only", action="store_true", help="step 3 only: cut the clips into results/crush_video.mp4")
    ap.add_argument("--from-cache", action="store_true", help="convert the run cache (--cache) to states first")
    ap.add_argument("--travel", type=float, default=60.0, help="requested platen travel [mm]")
    ap.add_argument("--snap", type=float, default=0.1, help="snapshot interval [mm of platen travel]")
    ap.add_argument("--check-every", type=int, default=20, help="self contact check every this many snapshots")
    ap.add_argument("--max-pen", type=float, default=0.5, help="stop when the interpenetration exceeds this fraction of the contact distance")
    ap.add_argument("--cache", default=str(RES / "crush_video_run.npz"), help="run cache written by the run stage, converted to states and then deleted")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--stills", default=str(RES / "crush_stills.png"))
    ap.add_argument("--case", default=str(CASE), help="folder of states/, clips/ and the videos (default results/crush_video)")
    ap.add_argument("--machine-state", default=None, help="machine state record of the run for the status panel (default: <case>/machine_state.json, "
                                                          "written by the run stage; src/utils/machine_state.py)")
    a = ap.parse_args(argv)
    case = Path(a.case)
    if a.stage == "render":
        a.render_only = True
    if a.from_cache:
        idx = cache_to_states(Path(a.cache), case)
        print(f"states: {idx['mb']} MB")
    do_run = not (a.render_only or a.assemble_only) and a.stage in ("all", "run") and not a.from_cache
    if do_run:
        machine0 = ms.snapshot()      # machine state before and after the physics (machine_state.json, the panel's machine line)
        info = run_stage(a)
        machine1 = ms.snapshot()
        (RES / "crush_video.json").write_text(json.dumps(info, indent=1))
        idx = cache_to_states(Path(a.cache), case)
        Path(a.cache).unlink()
        ms.save(case, machine0, machine1)
        info["states_mb"] = idx["mb"]
        (RES / "crush_video.json").write_text(json.dumps(info, indent=1))
        print(f"states: {idx['mb']} MB in {case / 'states'}")
    if a.stage != "run" and not a.assemble_only:
        render_clips(case, Path(a.stills), a.machine_state)
    if a.stage != "run" or a.render_only or a.assemble_only:
        res = assemble_video(case)
        (case / "assembled.json").write_text(json.dumps(res, indent=1))
        print(f"videos {case / 'video_slowmo_clean.mp4'} and video_slowmo_detailed.mp4 {res['seconds']:.1f} s ({res['frames']} frames)")


if __name__ == "__main__":
    main()
