#!/usr/bin/env python
"""Steps 2 and 3 of the hair videos (CLAUDE.md "Video pipeline"), from the saved states; no physics.

    python examples/p_hair/hair_clips.py [examples/p_hair/results/straight] [--assemble-only]

Clips (``clips/``): ``main.mp4`` (fixed camera, 1x, no text) and ``closeup.mp4`` (fixed camera on the tress during the
swing, about 3 s, with the fibres' nodes drawn as dark rings: their mesh lines). Videos: ``video_clean.mp4``,
``video_detailed.mp4`` (plus the status panel), ``video_closeup_clean.mp4``, ``video_closeup_detailed.mp4``. The fibres
are drawn as tubes 0.3 mm thick in the main view and 0.15 mm in the close-up (true 70 um, under one pixel); their
centrelines are the simulated ones. Colour: bending strain relative to the natural shape, r |kappa - kappa_bar|, white
at zero, #FF0000 at the 99th percentile of the run.

Long variant (``results/long``): its own cameras (closer on the 0.3 m tress), close-up window (the stop of the swing and
the free sway after it), strands drawn 0.5 mm thick in the main view and 0.25 mm in the close-up (true 55 to 85 um),
and a dark backdrop (sky) so that the white (unstrained) end of the heatmap stays visible; see ``VIEWS``.

Dense long tress on the GPU (``results/long_gpu``, ``hair.py --hair long --engine gpu``): the same main camera; the
close-up looks down (20 deg) from the side opposite the arm's links (azimuth 210 deg), so the arm stands beside the tress,
the clamp and the whole tress are in the frame against the table and the side-to-side swing goes across the image (the
old long close-up had the arm in front and the clamp above the frame); strands drawn thinner (many more of them). The panel names the solver (GPU, substeps and
sweeps) and the measured speed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from src.rendering.deformation_lines import RED_PERCENTILE  # noqa: E402
from src.rendering.scene_renderer import FreeCamera, PandaFrame, SurfaceMesh  # noqa: E402
from src.rod.video import node_bands, speed_row_text, tube_mesh  # noqa: E402
from src.utils import video_pipeline as vp  # noqa: E402

FPS = 30.0
SIZE = (1920, 1080)
R_MAIN, R_CLOSE = 0.15e-3, 0.075e-3
CLAMP_RGB = (0.16, 0.26, 0.55)
CLOSE_T = (3.0, 6.0)
STILLS = (("hold", 0.5), ("swing", 4.2), ("settled", 9.0))
# per-variant drawing (straight and curly: the values above, as their videos were made)
VIEWS = {
    "long": dict(r_main=0.25e-3, r_close=0.125e-3, close_t=(4.5, 8.0),
                 main=dict(lookat=(0.45, 0.0, 0.40), distance=0.70, azimuth=150.0, elevation=-6.0, fovy=40.0),
                 close=dict(lookat=(0.45, 0.0, 0.34), distance=0.36, azimuth=150.0, elevation=-6.0, fovy=40.0),
                 stills=(("hold", 0.5), ("swing", 4.4), ("stop", 6.2), ("sway", 6.6), ("settled", 9.0)),
                 close_stills=(("swing", 5.0), ("stop", 6.2), ("sway", 6.6)),
                 # dark backdrop: the white (unstrained) end of the heatmap against it, as against the table
                 sky_top=(0.16, 0.17, 0.20), sky_bottom=(0.07, 0.075, 0.09)),
    "long_gpu": dict(r_main=0.15e-3, r_close=0.08e-3, close_t=(4.0, 8.0),
                     main=dict(lookat=(0.45, 0.0, 0.40), distance=0.70, azimuth=150.0, elevation=-6.0, fovy=40.0),
                     close=dict(lookat=(0.45, 0.0, 0.445), distance=0.40, azimuth=210.0, elevation=-20.0, fovy=40.0),
                     stills=(("hold", 0.5), ("swing", 4.4), ("stop", 6.2), ("sway", 6.6), ("settled", 9.0)),
                     close_stills=(("swing", 5.0), ("stop", 6.2), ("sway", 6.6)),
                     sky_top=(0.16, 0.17, 0.20), sky_bottom=(0.07, 0.075, 0.09)),
}


def view_of(meta: dict) -> dict:
    v = dict(r_main=R_MAIN, r_close=R_CLOSE, close_t=CLOSE_T, main=None, close=None, stills=STILLS,
             close_stills=(("swing", 4.2),), sky_top=None, sky_bottom=None)
    v.update(VIEWS.get(meta.get("case", meta.get("variant")), VIEWS.get(meta.get("variant"), {})))
    return v


class States:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        self.r = vp.StateReader(self.run_dir / "states")
        self.meta = self.r.index["meta"]
        self.times = np.asarray(self.r.index["times"], float)
        self.phases = self.r.index["phases"]
        self.pid = np.asarray(self.r.index["phase_ids"], int)
        self.z = self.r.array("z").astype(float)
        self.nodes = self.r.array("nodes").astype(float)
        self.strain = self.r.array("strain").astype(float)
        self.clamp_F = self.r.array("clamp_F").astype(float)
        self.n_rr = self.r.array("n_rr").astype(float)[:, 0]
        self.red = float(np.percentile(self.strain, RED_PERCENTILE))
        rj = self.run_dir / "clips" / "render.json"
        self.render = json.loads(rj.read_text()) if rj.exists() else {}
        from src.robot.coupling import DynamicPanda

        self.arm = DynamicPanda(self.z[0][:7], float(self.z[0][7]))

    def index(self, t: float) -> int:
        return int(np.clip(np.searchsorted(self.times, t + 1e-9) - 1, 0, len(self.times) - 1))


def main_camera(v: dict | None = None) -> FreeCamera:
    if v and v["main"]:
        return FreeCamera(**{k: (np.array(x) if k == "lookat" else x) for k, x in v["main"].items()})
    return FreeCamera(lookat=np.array([0.45, 0.0, 0.44]), distance=0.55, azimuth=150.0, elevation=-8.0, fovy=40.0)


def closeup_camera(v: dict | None = None) -> FreeCamera:
    if v and v["close"]:
        return FreeCamera(**{k: (np.array(x) if k == "lookat" else x) for k, x in v["close"].items()})
    return FreeCamera(lookat=np.array([0.45, 0.0, 0.47]), distance=0.24, azimuth=150.0, elevation=-8.0, fovy=40.0)


def make_renderer(v: dict | None = None):
    from src.rendering.scene_renderer import PandaSceneLayout, PandaSceneRenderer

    layout = PandaSceneLayout(pedestal_height=0.0, colormap="white_redff", table_center=(0.30, 0.0, -0.025), table_size=(1.2, 1.0, 0.05),
                              table_color=(0.30, 0.31, 0.34))
    rend = PandaSceneRenderer(None, layout, panda_fingers=True)
    if v and v["sky_top"] is not None:
        rend.light["sky_top"], rend.light["sky_bottom"] = v["sky_top"], v["sky_bottom"]
    return rend


def _box(c, R, half):
    s = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    P = c + (s * half) @ R.T
    T = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4],
                  [1, 5, 7], [1, 7, 3]])
    return P, T


def frame(st: States, i: int, radius: float, bands: bool = False) -> PandaFrame:
    surf = []
    for k in range(st.nodes.shape[1]):
        V, F, S = tube_mesh(st.nodes[i, k], radius, st.strain[i, k] / max(st.red, 1e-30), sides=6)
        surf.append(SurfaceMesh(V, F, scalar=S, scalar_max=1.0, rgb=(1.0, 1.0, 1.0), smooth=True))
        if bands:
            Vb, Fb = node_bands(st.nodes[i, k], radius, 0.6 * radius, sides=6)
            surf.append(SurfaceMesh(Vb, Fb, rgb=(0.13, 0.13, 0.13), smooth=False))
    z = st.z[i]
    Rh, ph = st.arm.body_pose("hand", z)
    c = ph + (st.meta["hand_offset"] + st.meta.get("clamp_below", 0.0)) * Rh[:, 2]
    P, T = _box(c, Rh, 0.5 * np.asarray(st.meta["clamp_size"]))
    surf.append(SurfaceMesh(P, T, rgb=CLAMP_RGB, smooth=False))
    return PandaFrame(q_arm=z[:7], nodes_left=np.zeros((0, 3)), nodes_right=np.zeros((0, 3)), umag_left=np.zeros(0),
                      umag_right=np.zeros(0), object_center=np.zeros(3), object_R=np.eye(3), object_size=np.full(3, 0.01),
                      finger_opening=float(z[7]), draw_object=False, surfaces=surf)


def render_clips(run_dir, rend=None) -> dict:
    run_dir = Path(run_dir)
    st = States(run_dir)
    v = view_of(st.meta)
    rend = rend or make_renderer(v)
    stills(st, rend, v)
    clips = run_dir / "clips"
    clips.mkdir(exist_ok=True)
    nm = int(np.floor(st.times[-1] * FPS)) + 1
    cam = main_camera(v)
    with vp.ClipWriter(clips / "main.mp4", fps=FPS) as w:
        for k in range(nm):
            rend.set_frame(frame(st, st.index(k / FPS), v["r_main"]))
            w.write(rend.render(*SIZE, cam))
    t0c, t1c = v["close_t"]
    ks = range(int(t0c * FPS), int(t1c * FPS))
    cc = closeup_camera(v)
    with vp.ClipWriter(clips / "closeup.mp4", fps=FPS) as w:
        for k in ks:
            rend.set_frame(frame(st, st.index(k / FPS), v["r_close"], bands=True))
            w.write(rend.render(*SIZE, cc))
    info = {"fps": FPS, "main_frames": nm, "closeup_frames": len(ks), "closeup_t0": t0c, "red": st.red,
            "r_main": v["r_main"], "r_close": v["r_close"]}
    (clips / "render.json").write_text(json.dumps(info))
    return info


def stills(st: States, rend, v: dict) -> None:
    from PIL import Image

    cam, cc = main_camera(v), closeup_camera(v)
    for name, tt in v["stills"]:
        if tt <= st.times[-1]:
            rend.set_frame(frame(st, st.index(tt), v["r_main"]))
            Image.fromarray(rend.render(*SIZE, cam)).save(st.run_dir / f"still_{name}.png")
    for name, tt in v["close_stills"]:
        if tt <= st.times[-1]:
            rend.set_frame(frame(st, st.index(tt), v["r_close"], bands=True))
            Image.fromarray(rend.render(*SIZE, cc)).save(st.run_dir / f"still_closeup_{name}.png")


def panel_rows(st: States, summ: dict, t: float):
    from src.rendering.status_panel import DIM_RGB, Cell, Row

    i = st.index(t)
    ph = st.phases[st.pid[i]]
    sp, sp_note = speed_row_text(st.run_dir)
    if st.meta.get("engine") == "gpu" and (st.run_dir / "timing.json").exists():
        tj = json.loads((st.run_dir / "timing.json").read_text())
        apps = (tj.get("machine_before") or {}).get("nvidia_smi_apps", "")
        util = ((tj.get("machine_before") or {}).get("nvidia_smi", "") or "").split(",")
        gpu_state = "GPU idle before" if not str(apps).strip() else "GPU had other processes"
        if len(util) >= 2:
            gpu_state += f" ({util[1].strip()} use)"
        sp_note += f"\n{gpu_state}; RTX 5070 Ti"
    m = st.meta
    F = st.clamp_F[i]
    if "diameters" in m and m["variant"] == "long":
        d, L = 1e6 * np.asarray(m["diameters"]), 1e3 * np.asarray(m["lengths"])
        fib = f"{m['fibres']} hair fibres, {d.min():.0f} to {d.max():.0f} um, {L.min():.0f} to {L.max():.0f} mm"
    else:
        fib = f"{m['fibres']} hair fibres, 70 um, {1e3 * m['length']:.0f} mm"
    rows_draw = []
    if "r_main" in st.render:
        rows_draw = [Row("Strands drawn", [Cell(f"{2e3 * st.render['r_main']:.2f} mm thick")],
                         note=f"close-up {2e3 * st.render['r_close']:.2f} mm; true diameter as above\n(thinner than a pixel)")]
    real = "a 2 g tress this long: about 1400 fibres" if m["variant"] == "long" else "a real tress: about 2000"
    rows_solver = []
    if m.get("engine") == "gpu":
        rows_solver = [Row("Solver", [Cell("GPU (Warp)")],
                           note=f"implicit Euler, {m['gpu_substeps']} substeps per ms,\n{m['gpu_sweeps']} block-Jacobi Newton "
                                f"sweeps each\n(per-fibre exact block solve)")]
    return [Row("Simulated", [Cell(f"Panda swings a {m['variant']} hair tress", font="label")],
                note=f"{fib}\n({real})\n"
                     f"discrete elastic rods, {m['edges']} edges each, fibre contact\nwith friction, air drag, dynamic Panda"),
            *rows_solver,
            Row("Time", [Cell(f"{st.times[i]:6.2f} s"), Cell(ph, DIM_RGB, font="small")], rule=True),
            Row("Hair on clamp", [Cell(f"{1e3 * np.linalg.norm(F):.3f} mN")], note=f"weight of the hair {1e3 * summ['hair_weight_N']:.3f} mN"),
            Row("Fibre contacts", [Cell(f"{int(st.n_rr[i])}")], note="edge pairs touching"),
            Row("Bending strain", [Cell("0"), Cell(f">= {100 * st.red:.3f} %")], colorbar="white_redff",
                note="r |curvature - natural curvature|", rule=True), *rows_draw,
            Row("Simulation speed", [Cell(sp)], note=sp_note, rule=True)]


def assemble(run_dir) -> dict:
    from src.rendering.status_panel import StatusPanel

    run_dir = Path(run_dir)
    clips = run_dir / "clips"
    info = json.loads((clips / "render.json").read_text())
    summ = json.loads((run_dir / "summary.json").read_text())
    st = States(run_dir)
    panel = StatusPanel("Robotics simulator", subtitle="Hair tress held by the Panda")
    out = {}
    for name, clip, n, t0 in (("", "main.mp4", info["main_frames"], 0.0),
                              ("_closeup", "closeup.mp4", info["closeup_frames"], info["closeup_t0"])):
        clean = run_dir / f"video{name}_clean.mp4"
        vp.assemble([vp.Cut(str(clips / clip))], clean, size=SIZE, fps=FPS)
        with vp.ClipWriter(run_dir / f"video{name}_detailed.mp4", fps=FPS) as w:
            for k, fr in enumerate(vp._decode(clean, 0.0, n / FPS + 1.0, 1.0, SIZE, FPS)):
                w.write(panel.draw(np.ascontiguousarray(fr), panel_rows(st, summ, t0 + k / FPS), scale=0.85))
        out[name or "main"] = n / FPS
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="steps 2 and 3 from the saved states (no physics)")
    ap.add_argument("run_dir", nargs="?", default=str(HERE / "results" / "straight"))
    ap.add_argument("--assemble-only", action="store_true")
    a = ap.parse_args()
    if not a.assemble_only:
        print(render_clips(a.run_dir), flush=True)
    print(assemble(a.run_dir), flush=True)
