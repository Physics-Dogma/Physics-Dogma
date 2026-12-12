#!/usr/bin/env python
"""Video pipeline of the cloth example, steps 2 and 3 (CLAUDE.md "Video pipeline"): clips from the saved states, then the videos.

    python examples/m_cloth/cloth_clips.py examples/m_cloth/results/handkerchief                 # clips and videos
    python examples/m_cloth/cloth_clips.py examples/m_cloth/results/handkerchief --only main     # only the main clips (then the videos)
    python examples/m_cloth/cloth_clips.py examples/m_cloth/results/handkerchief --assemble-only # step 3 only

Step 1 (``cloth.py --states`` / ``--video``) wrote ``<run>/states/``: every cloth step (5 ms) with the cloth nodes ``x``, the arm joints
``q``, the finger slide ``s`` and the pad forces ``F``. Step 2 draws, at 30 frames per second and 1x simulated time (one video frame
per 1/30 s of simulated time; nodes, joints and finger slide interpolated linearly between the saved states):

* ``clips/main_{clean,detailed}.mp4``: the fixed main camera over the whole run, no zoom, face heatmap, no mesh lines;
* ``clips/closeup_{clean,detailed}.mp4``: starts on the main camera, dollies in (smooth easing) to the pinch at the pads, stays there
  from shortly before the jaws close through the hold and the start of the lift (the camera follows the pad midpoint, which only
  moves smoothly with the arm), with all element edges drawn in one dark colour (faded in and out), then dollies back out and ends on
  the main camera;
* ``clips/render.json`` (heatmap scale, largest strains, frame counts, cameras, close-up timeline) and ``still_*.png``.

``clean``: the simulator view only (no text at all). ``detailed``: the same frames plus the status panel on the left (what is
simulated, phase, time, pinch force, vertical load on the pads against the cloth weight, largest edge strain, heatmap scale, the
physics-only simulation speed of ``<run>/timing.json`` when there is one). Faces: white for zero face strain, #FF0000 at the 99th
percentile of all faces of all saved states of the run (larger stays red), true scale, no amplification.

Step 3: ``video_clean.mp4`` and ``video_detailed.mp4`` = the main clip alone; ``video_closeup_clean.mp4`` and
``video_closeup_detailed.mp4`` = the close-up clip alone. The clips are kept.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import cloth_view as cv  # noqa: E402
from src.rendering.camera_move import blend_camera, window_schedule  # noqa: E402
from src.rendering.scene_renderer import FreeCamera  # noqa: E402
from src.rendering.status_panel import PHASE_RGB  # noqa: E402
from src.utils import machine_state as ms  # noqa: E402
from src.utils import video_pipeline as vp  # noqa: E402

FPS = cv.FPS
W, H = 1920, 1080
G = 9.80665
PANEL_TITLE = "Panda and a handkerchief"

# main camera: from the -x, +y side, behind and beside the robot base, looking over the table towards the rail. The rail and its post
# are behind the lay-out and fold region (x 0.30, y -0.05 to 0.25 on the table), so nothing is in front of the laid cloth; the hanging
# cloth, the approach and the pinch at the rail (lower near corner, around (0.51, -0.115, 0.09)) are seen on its near (robot) face. The
# upper left of the frame (where the status panel of the detailed video sits) shows only the floor and the sky.
MAIN_CAM = dict(lookat=(0.36, 0.02, 0.24), distance=1.45, azimuth=-45.0, elevation=-28.0, fovy=40.0)
# close-up: from the robot side as well (-x, slightly +y, 25 degrees from the main azimuth, so the dolly is mostly a zoom), facing the near
# half of the cloth, 0.22 m from the pad midpoint. The look-at point is CLOSE_SHIFT left of the pad midpoint (along the camera's right),
# so the pinch sits right of the image centre and the cloth next to it (to its left in the image) clears the status panel.
CLOSE_CAM = dict(distance=0.22, azimuth=-20.0, elevation=-15.0, fovy=40.0)
CLOSE_SHIFT = -0.08      # [m] along the camera's right
CLOSE_T = (3.2, 5.6)     # [s] close-up camera held (shortly before the jaws close until the start of the lift)
FOLLOW_FROM = 3.4        # [s] the close-up looks at the pad midpoint of max(t, FOLLOW_FROM) (the hand has arrived at the grasp)
MOVE_S = 1.5             # [s of video] each dolly (in and out)
FADE_S = 0.3             # [s of video] fade of the mesh lines
LEAD_S = 0.3             # [s of video] main camera before the dolly in and after the dolly out

PHASE_PILL = {"Idle": PHASE_RGB["Idle"], "Approach": PHASE_RGB["Approach"], "Insert": PHASE_RGB["Approach"], "Close": PHASE_RGB["Squeeze"],
              "Hold": PHASE_RGB["Hold"], "Lift": PHASE_RGB["Lift"], "Carry": PHASE_RGB["Lift"], "Lay out": PHASE_RGB["Drop"],
              "Fold": PHASE_RGB["Preparing"], "Release": PHASE_RGB["Release"], "Retreat": PHASE_RGB["Idle"]}


# ------------------------------------------------------------------------------------------------------------ states
class Run:
    """The saved states of a run and the quantities of a video frame at simulated time t."""

    def __init__(self, run_dir: Path) -> None:
        self.dir = Path(run_dir)
        r = vp.StateReader(self.dir / "states")
        self.r = r
        self.st = r.static
        self.meta = r.index["meta"]
        self.times = np.asarray(r.index["times"], float)
        self.phase_names = r.index["phases"]
        self.phase_ids = np.asarray(r.index["phase_ids"], int)
        self.X = r.array("x")
        self.Q = r.array("q").astype(np.float64)
        self.S = r.array("s").astype(np.float64)
        self.F = r.array("F").astype(np.float64)
        self.T = float(self.times[-1])
        S = json.loads((self.dir / "summary.json").read_text()) if (self.dir / "summary.json").exists() else {}
        self.mass = 1e-3 * float(S["cloth_mass_g"]) if "cloth_mass_g" in S else self._mass_from_params()

    def _mass_from_params(self) -> float:
        from src.cloth.params import ClothParams

        L = float(self.meta.get("L", self.meta.get("settings", {}).get("L", 0.25)))
        return float(ClothParams().fabric.rho_A) * L * L

    def at(self, t: float) -> dict:
        """Nodes, joints and finger slide interpolated linearly in time; phase and pad forces of the nearest saved state."""
        tm = self.times
        j = int(np.clip(np.searchsorted(tm, t, side="right"), 1, len(tm) - 1))
        i = j - 1
        w = float(np.clip((t - tm[i]) / max(tm[j] - tm[i], 1e-12), 0.0, 1.0))
        n = i if w < 0.5 else j
        return dict(t=float(t), x=(1.0 - w) * self.X[i].astype(np.float64) + w * self.X[j].astype(np.float64),
                    q=(1.0 - w) * self.Q[i] + w * self.Q[j], s=(1.0 - w) * self.S[i] + w * self.S[j], F=self.F[n],
                    phase=self.phase_names[self.phase_ids[n]])


def video_times(T: float) -> np.ndarray:
    """Simulated time of every video frame: one frame per 1/30 s, the frame k shows the state at (k + 1) / 30 s, so the video lasts
    exactly T and ends on the last state."""
    n = int(round(T * FPS))
    return (np.arange(n) + 1.0) / FPS


# ------------------------------------------------------------------------------------------------------------ panel
def speed_cells(run_dir: Path):
    """Simulation speed row: ``<run>/timing.json`` (a physics-only timing run) or "not measured yet"."""
    p = Path(run_dir) / "timing.json"
    if not p.exists():
        return "not measured yet", "physics-only timing run of this scene still to do"
    d = json.loads(p.read_text())
    fps = d["steps"] / d["physics_wall_s"]
    return f"{fps:.1f} physics FPS · {d['rtf']:.4f}× RTF", "physics alone, timing run\n" + ms.panel_text(d.get("machine_state"))


def panel_rows(run: Run, f: dict, drawing: cv.ClothDrawing, red: float, speed) -> list:
    from src.rendering.status_panel import Cell, Row

    n, nt = len(run.st["X_rest"]), len(run.st["tris"])
    L = float(run.meta.get("L", 0.25))
    Fp = np.abs(f["F"][:, 0])
    load = -float(f["F"][:, 2].sum())
    solver = run.meta.get("settings", {}).get("solver", "ipc-newton")
    contact = ("MuJoCo soft contact,\ndiscrete integrator, Newton" if solver == "mujoco" else "IPC contact")
    e = drawing.edge_strain_max(f["x"])
    if solver == "isaac":
        it = run.meta.get("settings", {}).get("isaac_iters", 16)
        model = (f"{100 * L:.0f} x {100 * L:.0f} cm, {1e3 * run.mass:.1f} g, Isaac Sim / PhysX 5\nsurface deformable (XPBD corotated\n"
                 f"membrane + discrete shells), TGS\n{it} iterations, step 1/60 s, {n} nodes;\ndynamic Panda, two-way coupled")
    else:
        model = (f"{100 * L:.0f} x {100 * L:.0f} cm, {1e3 * run.mass:.1f} g, shell model:\nStVK membrane + quadratic bending,\n"
                 f"{contact}, {n} nodes, {nt} triangles;\ndynamic Panda, two-way coupled")
    return [Row("Simulated", [Cell("cotton handkerchief", font="small")], note=model),
            Row("Action", [Cell(f["phase"], badge=PHASE_PILL.get(f["phase"], PHASE_PILL["Idle"]))], rule=True),
            Row("Time", [Cell(f"{f['t']:.2f} s")]),
            Row("Pinch force", [Cell(f"{Fp[0]:.1f} / {Fp[1]:.1f} N")], note="left / right pad, along the jaw axis", rule=True),
            Row("Load on pads", [Cell(f"{load:.3f} N")], note=f"vertical; cloth weight {run.mass * G:.4f} N"),
            Row("Edge strain", [Cell(f"{100 * e:.2f} %")], note="largest |l/l0 - 1| of the frame"),
            Row("Face strain", [Cell("0"), Cell(f">= {100 * red:.2g} %")], colorbar="white_red",
                note="mean |l/l0 - 1| of the edges of a face", rule=True),
            Row("Simulation speed", [Cell(speed[0])], note=speed[1], rule=True)]


# ------------------------------------------------------------------------------------------------------------ step 2
def main_camera() -> FreeCamera:
    c = MAIN_CAM
    return FreeCamera(lookat=np.array(c["lookat"], float), distance=c["distance"], azimuth=c["azimuth"], elevation=c["elevation"],
                      fovy=c["fovy"])


def render_clips(run_dir: Path, only=("main", "closeup")) -> dict:
    from PIL import Image
    from src.rendering.status_panel import StatusPanel

    run_dir = Path(run_dir)
    run = Run(run_dir)
    st = run.st
    d = cv.ClothDrawing(st["tris"], st["X_rest"], st["rail"], float(st["rail_r"]), st["table_lo"], st["table_hi"])
    t0 = time.perf_counter()
    fs = np.stack([d.face_strain(x) for x in run.X])          # every face of every saved state (5 ms)
    red = float(np.percentile(fs, 99.0))
    es = np.array([d.edge_strain_max(x) for x in run.X])
    print(f"[clips] face strain: red end (99th percentile) {red:.3e}, largest face {fs.max():.3e}, largest edge {es.max():.3e} "
          f"({time.perf_counter() - t0:.1f} s)", flush=True)
    speed = speed_cells(run_dir)
    panel = StatusPanel(PANEL_TITLE)
    clips = run_dir / "clips"
    clips.mkdir(exist_ok=True)
    tv = video_times(run.T)
    cam_main = main_camera()
    info = dict(fps=FPS, size=[W, H], sim_s=run.T, face_strain=dict(
        red_end_99th_percentile=red, largest_face=float(fs.max()), largest_edge=float(es.max()),
        largest_edge_time_s=float(run.times[int(np.argmax(es))]), values="all faces of all saved states (every 5 ms cloth step)",
        amplification=1.0, lines="all element edges, close-up only, one dark colour, faded in and out"),
        main_camera=MAIN_CAM, speed=speed[0])

    class Pair:
        def __init__(self, name):
            self.c = vp.ClipWriter(clips / f"{name}_clean.mp4", fps=FPS)
            self.d = vp.ClipWriter(clips / f"{name}_detailed.mp4", fps=FPS)

        def write(self, img, f):
            self.c.write(img)
            det = panel.draw(img, panel_rows(run, f, d, red, speed))
            self.d.write(det)
            return det

        def close(self):
            self.c.close()
            self.d.close()

    if "main" in only:
        stills = {int(round(ts * FPS)) - 1: name for name, ts in (("approach", 2.0), ("pinch", 4.8), ("lift", 6.6), ("carry", 8.3),
                                                                   ("lay_out", 10.3), ("fold", 12.4), ("end", run.T))}
        pw = Pair("main")
        for k, t in enumerate(tv):
            f = run.at(t)
            img = d.render(f["q"], f["s"], f["x"], red, cam_main, size=(W, H))
            det = pw.write(img, f)
            if k in stills:
                Image.fromarray(det).save(run_dir / f"still_main_{stills[k]}.png")
                Image.fromarray(img).save(run_dir / f"still_main_{stills[k]}_clean.png")
            if k % 60 == 0:
                print(f"  main {k}/{len(tv)}  {time.perf_counter() - t0:.0f} s", flush=True)
        pw.close()
        info["main_frames"] = len(tv)
    if "closeup" in only:
        n_move, n_fade, n_lead = int(round(MOVE_S * FPS)), int(round(FADE_S * FPS)), int(round(LEAD_S * FPS))
        a = int(np.argmin(np.abs(tv - CLOSE_T[0])))
        b = int(np.argmin(np.abs(tv - CLOSE_T[1])))
        i0, i1 = max(a - n_move - n_lead, 0), min(b + n_move + n_lead, len(tv))
        fol = run.at(FOLLOW_FROM)

        def close_cam(t):
            g = run.at(max(t, FOLLOW_FROM)) if t > FOLLOW_FROM else fol
            pm = cv.pad_midpoint(d.rend.kin, g["q"], g["s"])
            az = np.radians(CLOSE_CAM["azimuth"])
            right = np.array([np.sin(az), -np.cos(az), 0.0])
            return FreeCamera(lookat=pm + CLOSE_SHIFT * right, **CLOSE_CAM)

        picks = {i0 + int(round(q * (i1 - 1 - i0))): f"still_closeup_{j}.png" for j, q in enumerate((0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.0))}
        pw = Pair("closeup")
        for k in range(i0, i1):
            t = tv[k]
            f = run.at(t)
            tb, alpha = window_schedule(k, a, b, n_move, n_fade)
            cam = blend_camera(cam_main, close_cam(t), tb)
            img = d.render(f["q"], f["s"], f["x"], red, cam, size=(W, H), lines=alpha)
            det = pw.write(img, f)
            if k in picks:
                Image.fromarray(det).save(run_dir / picks[k])
                Image.fromarray(img).save(run_dir / picks[k].replace(".png", "_clean.png"))
            if (k - i0) % 60 == 0:
                print(f"  closeup {k - i0}/{i1 - i0}  {time.perf_counter() - t0:.0f} s", flush=True)
        pw.close()
        info["closeup_frames"] = i1 - i0
        info["closeup"] = dict(t_start=float(tv[i0]), t_end=float(tv[i1 - 1]), t_arrive=float(tv[a]), t_leave=float(tv[b]),
                               move_s=MOVE_S, fade_s=FADE_S, lines_s=(b - a) / FPS, camera=dict(CLOSE_CAM, shift_right_m=CLOSE_SHIFT),
                               lookat="pad midpoint at max(t, %.1f s)" % FOLLOW_FROM)
    info["render_s"] = time.perf_counter() - t0
    p = clips / "render.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    p.write_text(json.dumps({**old, **info}, indent=1, default=float))
    return info


# ------------------------------------------------------------------------------------------------------------ step 3
def assemble(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    clips = run_dir / "clips"
    res = {}
    for kind in ("clean", "detailed"):
        for clip, out in ((f"main_{kind}.mp4", f"video_{kind}.mp4"), (f"closeup_{kind}.mp4", f"video_closeup_{kind}.mp4")):
            if (clips / clip).exists():
                r = vp.assemble([vp.Cut(str(clips / clip))], run_dir / out, size=(W, H), fps=FPS)
                res[out] = dict(frames=r["frames"], seconds=r["seconds"])
                print(f"[clips] {out}: {r['frames']} frames, {r['seconds']:.3f} s", flush=True)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", nargs="?", default=str(HERE / "results" / "handkerchief"))
    ap.add_argument("--only", default="main,closeup", help="clips to draw: main, closeup (comma separated)")
    ap.add_argument("--assemble-only", action="store_true")
    a = ap.parse_args(argv)
    if not a.assemble_only:
        info = render_clips(Path(a.run_dir), tuple(s.strip() for s in a.only.split(",") if s.strip()))
        print(f"[clips] done in {info['render_s']:.0f} s", flush=True)
    assemble(Path(a.run_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
