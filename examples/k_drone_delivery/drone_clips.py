"""Video pipeline of drone_delivery (CLAUDE.md "Video pipeline"): states -> clips -> two assembled videos.

Step 1 (``save_states_of_run``, called by ``drone_delivery.py --video`` after the simulation): every third control step (33.33 frames per
second of simulated time, so the video plays in real time) is written to ``results/<case>/states/``: arm joints, drone part transforms,
parcel and finger surface nodes (true scale), gripper boxes and the numbers of the status panel, plus the run's speed and machine load.
Step 2 (``render_clips``) draws the clips from the states only, no physics, each in a clean and a panel version from the same images:

* ``clips/main.mp4`` / ``clips/main_panel.mp4``: the main camera over the whole run;
* ``clips/closeup.mp4`` / ``clips/closeup_panel.mp4``: the same frames from a moving camera. It starts on the main camera, zooms to the
  parcel and fingers (1 s, eased) once the grip force has settled, holds there 2 s while the drone lets go (mesh lines fade in on
  arrival and out before leaving), zooms back (1 s) and ends on the main camera when the drone climbs.

The parcel and the Fin Ray fingers carry the face heatmap in every view (white 0, #FF0000 at the 99th percentile of the run).
Step 3 (``assemble``): ``video_clean.mp4`` (no text) and ``video_detailed.mp4`` (status panel at the left, simulation speed in it) = the main
clip alone (naive simulator video: fixed camera, no zoom, no close-up, no mesh lines); ``video_closeup_clean.mp4`` and
``video_closeup_detailed.mp4`` = the close-up clip alone. Everything plays in real time (a grasp, no fast impact).

    python examples/k_drone_delivery/drone_clips.py                  # steps 2 and 3 from the saved states of x500_parcel
    python examples/k_drone_delivery/drone_clips.py --assemble-only  # step 3 from the clips
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(HERE.parent), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.rendering.camera_move import FADE_S, MOVE_S, blend_camera, window_schedule  # noqa: E402
from src.rendering.scene_renderer import FreeCamera  # noqa: E402
from src.utils import video_pipeline as vp  # noqa: E402

STRIDE = 3                    # control steps per stored frame (control step 10 ms: 33.33 frames per second, real time)
W, H = 1920, 1080
CASE = "x500_parcel"
PANEL_TITLE = "Robotics simulator"
HOLD_CLOSE_S = 2.0            # the camera stays on the close-up this long (the robot holds the parcel still)
VALS = ("omega", "load", "est_g", "fN_l", "fN_r", "defl_l", "defl_r", "gap", "pad_l", "pad_r", "vert", "def_mm", "height_cm", "w_hover",
        "mass")
BADGES = {"fly in": ("Fly in", (47, 125, 225)), "hover": ("Hover", (96, 106, 120)),
          "reach": ("Reach", (47, 125, 225)), "squeeze": ("Squeeze", (232, 128, 32)),
          "release": ("Release", (200, 150, 40)), "climb": ("Climb", (34, 166, 110)),
          "stow": ("Stow", (130, 96, 230)), "done": ("Done", (96, 106, 120))}


# ---------------------------------------------------------------------------------------------------------------- cameras
def main_camera() -> FreeCamera:
    """Fixed main view, shifted so that the scene sits right of the status panel (both videos use the same view)."""
    cam = FreeCamera(lookat=np.array([0.74, 0.04, 0.47]), distance=1.75, azimuth=115.0, elevation=-10.0)
    cam.lookat = cam.lookat - 0.24 * cam.distance * cam.basis()[2]
    return cam


def close_camera(center) -> FreeCamera:
    cam = FreeCamera(lookat=np.asarray(center, float).copy(), distance=0.22, azimuth=60.0, elevation=-15.0)
    cam.lookat = cam.lookat - 0.12 * cam.distance * cam.basis()[2]
    return cam


# ---------------------------------------------------------------------------------------------------------------- panel
def panel_values(sim) -> list:
    """The numbers of the status panel of the current state of ``sim`` (order ``VALS``)."""
    from src.aero.dynamics import G

    fv, g = sim.fv, sim.gripper
    f = sim.state.forces
    carried = sim._load_cell() > 0.5 * sim.weight
    m = fv.mass + (sim.parcel.mass if carried else 0.0)
    return [float(fv.motors.omega.mean()), float(sim._load_cell()), 1e3 * float(sim.payload_est), float(g.g[+1][0]), float(g.g[-1][0]),
            1e3 * float(g.deflection(+1)[0]), 1e3 * float(g.deflection(-1)[0]), 1e3 * float(g.gap), float(f["left"].normal),
            float(f["right"].normal), float(f["left"].force[2] + f["right"].force[2]), 1e3 * float(sim.state.deformation_max),
            100.0 * float(fv.state.p[2] + 0.75 - fv.rest_height), float(np.sqrt(m * G / 4.0 / fv.k_thrust)), float(m)]


def panel_rows(t: float, phase: str, v: dict, meta: dict, red: dict | None = None, rate_text: str = "real time") -> list:
    """Rows of the status panel from stored values ``v`` (dict of ``VALS``) and the run's ``meta``. The videos play in real time, so the panel
    shows no playback rate (``rate_text`` is not shown, rule of 2026-11-14); the simulation speed is the physics-only real-time factor of the run."""
    from src.rendering.status_panel import DIM_RGB, Cell, Row

    action, rgb = BADGES.get(phase, (phase.capitalize(), (96, 106, 120)))
    rows = [Row("Time", [Cell(f"{t:.2f} s")]),
            Row("Action", [Cell(action, badge=rgb)]),
            Row("Simulated", [Cell("drone hand-off", font="value")],
                note=f"x500 + Fin Ray fingers (linear FEM) carry a soft parcel\n{meta['parcel_text']}\nPanda with rigid pads takes it"),
            Row("Drone", [Cell(f"rotors {v['omega']:.0f} rad/s")], rule=True,
                note=f"x500 {meta['drone_mass']:.2f} kg with gripper, hover {v['w_hover']:.0f} rad/s"),
            Row("Payload", [Cell(f"{v['load']:.2f} N"), Cell(f"est. {v['est_g']:.0f} g", DIM_RGB, font="small")],
                note=f"parcel {1e3 * meta['parcel_mass']:.0f} g, weight {meta['weight']:.2f} N"),
            Row("Drone fingers", [Cell(f"{v['fN_l']:.2f} | {v['fN_r']:.2f} N")],
                note=f"Fin Ray deflection {v['defl_l']:.2f} | {v['defl_r']:.2f} mm, gap {v['gap']:.1f} mm"),
            Row("Robot pads", [Cell(f"{v['pad_l']:.2f} | {v['pad_r']:.2f} N")],
                note=f"target {meta['grip_force']:g} N, vertical load {v['vert']:.2f} N"),
            Row("Parcel", [Cell(f"max deformation {v['def_mm']:.2f} mm")], note="true scale, not amplified")]
    if red is not None:
        rows += [Row("Parcel strain", [Cell("0"), Cell(f"≥ {red['parcel']:.4f}")], colorbar="white_red"),
                 Row("Finger strain", [Cell("0"), Cell(f"≥ {red['fingers']:.4f}")], colorbar="white_red",
                     note="face colour: mean edge strain |l/l0 - 1|, red at the 99th percentile of the run")]
    rows += [Row("Height", [Cell(f"{v['height_cm']:.0f} cm")], rule=True, note="drone above the floor"),
             Row("Simulation speed", [Cell(f"{meta['rtf_physics']:.2f}× real time")],
                 note=f"physics alone, this run ({meta['rtf_note']})\n{meta['load_note']}")]
    return rows


# ---------------------------------------------------------------------------------------------------------------- step 1
def capture(sim) -> dict:
    """Everything one frame of the video needs from ``sim`` now."""
    T = sim.fv.state.T()
    V, _, _ = sim.parcel.surface(1.0)
    fing = sim.gripper.finger_surfaces(T, 1.0)
    bx = sim.gripper.boxes(T)
    return dict(t=sim.t, phase=sim.phase, q=sim.robot.q.copy(), opening=float(sim.robot.finger_joint),
                tr=sim.visual.transforms(T, sim.angles), parcel=V, fingers=np.stack([f[0] for f in fing]),
                box_c=np.stack([b[0] for b in bx]), box_R=np.stack([b[1] for b in bx]), box_h=np.stack([b[2] for b in bx]),
                center=sim.state.center.copy(), vals=panel_values(sim))


def save_states_of_run(out_dir: Path, sim, caps: list, run: dict) -> dict:
    """Step 1: write the captured frames. ``run``: measured speed and machine load of the run (see ``drone_delivery.py``)."""
    phases = list(dict.fromkeys(c["phase"] for c in caps))
    arrays = {k: np.stack([np.asarray(c[k]) for c in caps]) for k in ("q", "tr", "parcel", "fingers", "box_c", "box_R", "box_h", "center", "vals")}
    arrays["opening"] = np.array([c["opening"] for c in caps])
    static = dict(parcel_tris=np.asarray(sim.parcel.surf_tris), finger_tris=np.asarray(sim.gripper.finger.tris))
    desc = sim.parcel.describe()
    meta = dict(vals=list(VALS), stride=STRIDE, dt=sim.dt, drone_mass=float(sim.fv.mass), parcel_mass=float(sim.parcel.mass),
                weight=float(sim.weight), grip_force=float(sim.settings.grip_force), hold_s=float(sim.settings.hold_s),
                parcel_text=f"parcel {1e3 * sim.size[0]:.0f}x{1e3 * sim.size[1]:.0f}x{1e3 * sim.size[2]:.0f} mm, soft rubber E {1e-6 * desc['E']:.1f} MPa",
                t_contact=float(min(c["t"] for c in caps if max(c["vals"][VALS.index('pad_l')], c["vals"][VALS.index('pad_r')]) > 0.05)),
                t_climb=float(sim._t_phase["climb"]), t_settled=float(sim.hold_t0), run=run)
    return vp.save_states(out_dir / "states", arrays, times=[c["t"] for c in caps], phases=phases,
                          phase_ids=[phases.index(c["phase"]) for c in caps], static=static, meta=meta,
                          units={"q": "rad", "tr": "part transforms (world)", "parcel": "m", "fingers": "m", "vals": "see meta.vals"})


# ---------------------------------------------------------------------------------------------------------------- step 2
class Drawer:
    """Draws frames of the states: faces of the parcel and fingers coloured by face strain, optional dark mesh lines."""

    def __init__(self, reader, rend=None) -> None:
        from dataclasses import replace  # noqa: F401
        from src.rendering.closeup import StrainLines
        from src.rendering.deformation_lines import red_end

        self.r = reader
        self.meta = dict(reader.index["meta"])
        run = self.meta["run"]
        load = run["loadavg_start"][0]
        self.meta.update(rtf_physics=run["rtf_physics"], rtf_note=run["backend_label"], rtf_render=run["rtf_physics"],
                         load_note=(f"machine loaded (load {load:.0f} on {run['cpus']} CPUs, GPU shared)" if load > 0.25 * run["cpus"]
                                    else "machine idle"))
        self.A = {k: reader.array(k) for k in reader.index["keys"]}
        self.t = np.asarray(reader.index["times"])
        self.names = reader.index["phases"]
        self.pid = reader.index["phase_ids"]
        st = reader.static
        # rest geometry: edge lengths are rigid invariant, the first frame's shapes (an undeformed state) serve as rest
        self.parcel = StrainLines(self.A["parcel"][0], st["parcel_tris"], quarter=True)
        self.finger = StrainLines(self.A["fingers"][0, 0], st["finger_tris"])
        fv = [self.finger.face_values(self.A["fingers"][i, j]) for i in range(0, reader.n, 2) for j in (0, 1)]
        pv = [self.parcel.face_values(self.A["parcel"][i]) for i in range(0, reader.n, 2)]
        self.red = dict(parcel=red_end(pv), fingers=red_end(fv))
        self.max_strain = dict(parcel=float(max(v.max() for v in pv)), fingers=float(max(v.max() for v in fv)))
        self.rend = rend

    def frame(self, i: int):
        from src.grasp.material_scene import box_surface
        from src.rendering.closeup import face_colored_surface
        from src.rendering.scene_renderer import PandaFrame, VehicleState

        A = self.A
        z = np.zeros((0, 3))
        surfs = [face_colored_surface(A["parcel"][i], self.parcel.faces, self.parcel.face_values(A["parcel"][i]), self.red["parcel"])]
        for j in (0, 1):
            surfs.append(face_colored_surface(A["fingers"][i, j], self.finger.faces, self.finger.face_values(A["fingers"][i, j]), self.red["fingers"]))
        for c, R, h in zip(A["box_c"][i], A["box_R"][i], A["box_h"][i]):
            surfs.append(box_surface(c, R, h, rgb=(0.32, 0.33, 0.36)))
        return PandaFrame(q_arm=A["q"][i].astype(float), nodes_left=z, nodes_right=z, umag_left=np.zeros(0), umag_right=np.zeros(0),
                          object_center=np.zeros(3), object_R=np.eye(3), object_size=np.ones(3), finger_opening=float(A["opening"][i]),
                          surfaces=surfs, draw_object=False, vehicles=[VehicleState("x500", A["tr"][i].astype(float))])

    def image(self, i: int, cam, alpha: float = 0.0) -> np.ndarray:
        """Clean image of frame ``i`` from ``cam``; ``alpha`` > 0 blends in the dark mesh lines of the parcel and the fingers."""
        from src.rendering.closeup import draw_edge_lines, visible_edge_mask
        from src.rendering.scene_renderer import LABEL_SURFACE0

        fr = self.frame(i)
        self.rend.set_frame(fr)
        if alpha <= 0.0:
            return self.rend.render(W, H, cam)
        img, lab = self.rend.render(W, H, cam, labels=True)
        out = img
        bodies = [(0, self.parcel, self.A["parcel"][i]), (1, self.finger, self.A["fingers"][i, 0]), (2, self.finger, self.A["fingers"][i, 1])]
        for k, sl, V in bodies:
            V = np.asarray(V, float)
            vis = visible_edge_mask(lab, cam, V, sl.edges, (LABEL_SURFACE0 + k,), V, sl.faces, cam.position)
            out = draw_edge_lines(out, cam, V, sl.edges, mask=vis, width=0.6)
        return np.round((1 - alpha) * img.astype(np.float32) + alpha * out.astype(np.float32)).astype(np.uint8)

    def rows(self, i: int, rate_text="real time") -> list:
        v = dict(zip(self.meta["vals"], self.A["vals"][i].astype(float)))
        return panel_rows(float(self.t[i]), self.names[self.pid[i]], v, self.meta, self.red, rate_text)


def schedule(reader, fps: float) -> dict:
    """Frame indices of the camera move: the in-move starts at ``i0``, the camera is at the close-up from ``a`` to ``b - 1``, back on the
    main view at ``i1`` (the frame of the drone's climb)."""
    meta = reader.index["meta"]
    n_move = int(round(MOVE_S * fps))
    n_fade = int(round(FADE_S * fps))
    i1 = int(round(meta["t_climb"] / (STRIDE * meta["dt"])))
    b = i1 - n_move + 1
    a = b - int(round(HOLD_CLOSE_S * fps))
    assert (a - n_move) * STRIDE * meta["dt"] >= meta["t_settled"] - 0.05, "the zoom must start after the grip force has settled"
    return dict(a=a, b=b, i0=a - n_move, i1=b + n_move - 1, n_move=n_move, n_fade=n_fade)


def render_clips(out_dir: Path) -> dict:
    """Step 2: main and closeup clips (clean and with panel) from the saved states, plus stills. No physics."""
    from PIL import Image

    import _material_common as mc
    from src.rendering.status_panel import StatusPanel

    out_dir = Path(out_dir)
    r = vp.StateReader(out_dir / "states")
    fps = 1.0 / (STRIDE * r.index["meta"]["dt"])
    d = Drawer(r, mc.make_renderer())
    sc = schedule(r, fps)
    clips = out_dir / "clips"
    clips.mkdir(exist_ok=True)
    panel = StatusPanel(PANEL_TITLE)
    main_cam = main_camera()
    center = np.mean(d.A["center"][sc["a"]:sc["b"]], axis=0)
    close_cam = close_camera(center)
    t0 = time.perf_counter()
    first_of_phase = {}
    for i in range(r.n):
        first_of_phase.setdefault(d.names[d.pid[i]], i)
    stage_idx = {i: p for p, i in first_of_phase.items()}
    info = dict(schedule=sc, fps=fps, red_end=d.red, largest_strain=d.max_strain, n_frames=r.n)
    with vp.ClipWriter(clips / "main.mp4", fps=fps) as cw:       # pass 1: clean frames, timed (the cost of drawing and encoding)
        for i in range(r.n):
            cw.write(d.image(i, main_cam))
            if i % 100 == 0:
                print(f"  main clip {i}/{r.n}  {time.perf_counter() - t0:.0f} s", flush=True)
    info["main_render_s"] = time.perf_counter() - t0
    run = d.meta["run"]
    d.meta["rtf_render"] = float(r.index["times"][-1] / (run["wall_physics_s"] + info["main_render_s"]))
    info["rtf_with_rendering"] = d.meta["rtf_render"]
    with vp.ClipWriter(clips / "main_panel.mp4", fps=fps) as pw:   # pass 2: the same frames with the status panel
        for i in range(r.n):
            pimg = panel.draw(d.image(i, main_cam), d.rows(i))
            pw.write(pimg)
            if i in stage_idx:
                Image.fromarray(pimg).save(out_dir / f"stage_{stage_idx[i].replace(' ', '_')}.png")
            if i == r.n - 1:
                Image.fromarray(pimg).save(out_dir / "stage_end.png")
    moves = []
    still_at = {int(round(f * (sc["i1"] - sc["i0"]))): n for n, f in enumerate((0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0))}
    t1 = time.perf_counter()
    with vp.ClipWriter(clips / "closeup.mp4", fps=fps) as cw, vp.ClipWriter(clips / "closeup_panel.mp4", fps=fps) as pw:
        for k, i in enumerate(range(sc["i0"], sc["i1"] + 1)):
            u, alpha = window_schedule(i, sc["a"], sc["b"], sc["n_move"], sc["n_fade"])
            cam = blend_camera(main_cam, close_cam, u)
            img = d.image(i, cam, alpha)
            pimg = panel.draw(img, d.rows(i))
            cw.write(img)
            pw.write(pimg)
            moves.append((i, float(d.t[i]), round(u, 4), round(alpha, 4)))
            if k in still_at:
                Image.fromarray(pimg).save(out_dir / f"still_closeup_{still_at[k]}.png")
            if k % 20 == 0:
                print(f"  closeup clip {k}/{sc['i1'] - sc['i0'] + 1}  {time.perf_counter() - t1:.0f} s", flush=True)
    info["closeup_render_s"] = time.perf_counter() - t1
    info["camera_blend"] = moves
    info["close_camera"] = dict(lookat=close_cam.lookat.tolist(), distance=close_cam.distance, azimuth=close_cam.azimuth, elevation=close_cam.elevation)
    (clips / "render.json").write_text(json.dumps(info, indent=1, default=float))
    return info


# ---------------------------------------------------------------------------------------------------------------- step 3
def assemble(out_dir: Path) -> dict:
    """Step 3: ``video_clean.mp4`` and ``video_detailed.mp4`` = the main clip alone (naive simulator video: fixed camera, real time, no zoom, no close-up,
    no mesh lines); ``video_closeup_clean.mp4`` and ``video_closeup_detailed.mp4`` = the close-up clip alone (zoom in, mesh lines, zoom out, real time)."""
    out_dir = Path(out_dir)
    clips = out_dir / "clips"
    fps = json.loads((clips / "render.json").read_text())["fps"]
    res = {}
    for kind, suffix in (("clean", ""), ("detailed", "_panel")):
        for video, clip in ((f"video_{kind}.mp4", f"main{suffix}.mp4"), (f"video_closeup_{kind}.mp4", f"closeup{suffix}.mp4")):
            res[video] = vp.assemble([vp.Cut(str(clips / clip))], out_dir / video, size=(W, H), fps=fps)
    return res


def finish(out_dir: Path) -> dict:
    """Steps 2 and 3 for the states in ``out_dir``."""
    print(render_clips(out_dir)["schedule"])
    return assemble(out_dir)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", default=CASE)
    ap.add_argument("--assemble-only", action="store_true")
    a = ap.parse_args(argv)
    out_dir = HERE / "results" / a.case
    if not a.assemble_only:
        print(render_clips(out_dir)["schedule"])
    res = assemble(out_dir)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
