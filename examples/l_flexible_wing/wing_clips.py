"""Video pipeline of the flexible-wing glider (CLAUDE.md "Video pipeline"): states -> clips -> assembled video.

Step 1 (``save_states_of_run``): every control step (60 Hz) of the flight is written to ``results/<case>/states/``
(``src/utils/video_pipeline.py``): time, pose (position, rotation), modal coordinates of the wing, control deflections, propeller angle, camera heading,
the quantities of the status panel and the physics wall time (float32, compressed; a few hundred kB for the whole flight).
Step 2 (``render_clips``) draws from the states only, no physics:

* ``clips/main.mp4``: the follow camera, full frame, the status panel of the example, real time (every 3rd control step, 20 fps);
* ``clips/closeup_*.mp4``: the close-up of the first gust: right half wing, panels coloured by the strain of the beam element under them
  (white 0, red at the 99th percentile of the run), dark lines, smooth zoom in and out, real time;
* ``clips/closeup_slowmo_*.mp4``: the same close-up 6 times slower than real time (smooth rate ramp), only for the slow-motion videos (not drawn by
  default: every video plays in real time, rule of 2026-11-14; ``flexible_wing.py --slowmo``).

Step 3 (``assemble``): ``video_*.mp4`` = the main clip alone (naive simulator video: fixed follow camera, real time, no zoom, no close-up, no mesh lines);
``video_closeup_*.mp4`` and (with ``slowmo``) ``video_slowmo_*.mp4`` = the real-time and the slow-motion close-up alone (zoom in, close-up, zoom out). The
panel shows no playback rate.
No picture-in-picture and no plot on a view.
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
sys.path.insert(0, str(HERE.parent))

import wing_closeup as wc  # noqa: E402
from src.rendering.camera_move import blend_camera  # noqa: E402
from src.utils import machine_state as ms  # noqa: E402
from src.utils import video_pipeline as vp  # noqa: E402
from src.utils.closeup_timeline import build_timeline  # noqa: E402

EVERY = 3     # main clip: every 3rd control step (real time at 20 fps)
FPS = 20.0
SIZE = (1920, 1080)
SLOWMO = 6.0  # slow-motion factor of the separate close-up video


# ---------------------------------------------------------------------------------------------------------------- step 1
class StepRecorder:
    """Wraps ``sim.step`` to record what the log does not keep (rotation, control deflections, propeller angle, camera heading, wall time)."""

    def __init__(self, sim):
        self.sim, self.R, self.defl, self.prop, self.motor, self.cam, self.thr, self.wall = sim, [], [], [], [], [], [], []
        self._step = sim.step
        sim.step = self._wrapped

    def _wrapped(self):
        self._step()
        s = self.sim
        self.R.append(s.ac.state.R.copy())
        self.defl.append(np.asarray(s.ctrl.deflections(), float).copy())
        self.prop.append(s.prop_angle)
        self.motor.append(s.motor_on)
        self.cam.append(s.cam_heading)
        self.thr.append(s.ctrl.throttle)
        self.wall.append(s.physics_wall)


def save_states_of_run(out_dir: Path, sim, rec: StepRecorder, args_meta: dict) -> dict:
    L = sim.arrays()
    names = [n for n, _ in sim.phases] + ["done"]
    arrays = dict(p=np.array(L["p"]), R=np.array(rec.R), eta=np.array(L["eta"]), V=L["V"], n=L["n"], tip_l=L["tip_l"], tip_r=L["tip_r"],
                  twist_l=L["twist_l"], twist_r=L["twist_r"], gust_w=L["gust_w"], defl=np.array(rec.defl), prop_angle=np.array(rec.prop),
                  motor_on=np.array(rec.motor), cam_heading=np.array(rec.cam), throttle=np.array(rec.thr), physics_wall=np.array(rec.wall))
    meta = dict(args_meta, V_ref=sim.V_ref, h_ref=sim.h_ref, deform_scale=sim.deform_scale, color_max=sim.color_max, dt=sim.dt,
                still_times=getattr(sim, "still_times", {}))
    return vp.save_states(out_dir / "states", arrays, times=L["t"], phases=names, phase_ids=[names.index(p) for p in L["phase"]], meta=meta,
                          units={"p": "m", "R": "body to world", "eta": "modal coordinates (full FE free DOFs when meta n_modes is None)", "tip_l": "m", "twist_l": "deg", "gust_w": "m/s", "defl": "rad (aileron, elevator, rudder)",
                                 "prop_angle": "rad", "cam_heading": "rad", "physics_wall": "s (accumulated)"})


# ---------------------------------------------------------------------------------------------------------------- step 2
class Views:
    """Sim-like objects per frame (what ``rows``, ``FlexWingSim.build_frame`` and the close-up read), built from the states."""

    def __init__(self, out_dir: Path):
        from src.aero.flexwing.glider import build_glider
        from src.aero.flexwing.visual import GliderVisual

        self.r = vp.StateReader(Path(out_dir) / "states")
        self.meta = self.r.index["meta"]
        self.A = {k: self.r.array(k) for k in self.r.index["keys"]}
        self.t = np.array(self.r.index["times"])
        self.names = self.r.index["phases"]
        self.pid = self.r.index["phase_ids"]
        m = self.meta
        self.cfg = build_glider(n_modes=m["n_modes"])
        self.visual = GliderVisual(self.cfg)
        self.n = self.r.n

    def at(self, t: float) -> dict:
        """Arrays interpolated at simulated time ``t`` (linear; the rotation is re-orthonormalised), the discrete fields from the nearer step."""
        n = self.n
        j = int(np.clip(np.searchsorted(self.t, t, side="right"), 1, n - 1))
        i = j - 1
        w = 0.0 if t <= self.t[i] else float((t - self.t[i]) / (self.t[j] - self.t[i]))
        out = {key: (1 - w) * self.A[key][i].astype(float) + w * self.A[key][j].astype(float) for key in self.A if key not in ("motor_on",)}
        u, _, vt = np.linalg.svd(out["R"])
        out["R"] = u @ vt
        near = i if w < 0.5 else j
        out["motor_on"] = self.A["motor_on"][near]
        out["_phase"] = self.pid[near]
        out["_t"] = float(t)
        return out

    def view_at(self, t: float):
        return self.view(0, self.at(t))

    def view(self, k: int, d: dict | None = None):
        A, m = self.A, self.meta
        if d is None:
            d = {key: A[key][k] for key in A}
            d["_phase"], d["_t"] = self.pid[k], float(self.t[k])
        st = SimpleNamespace(R=np.asarray(d["R"], float), p=np.asarray(d["p"], float), eta=np.asarray(d["eta"], float))
        one = {key: [d[key]] for key in ("V", "n", "tip_l", "tip_r", "twist_l", "twist_r", "gust_w")}
        one["t"] = [d["_t"]]
        one["p"] = [d["p"]]
        defl = np.asarray(d["defl"], float)
        return SimpleNamespace(cfg=self.cfg, visual=self.visual, ac=SimpleNamespace(state=st), ctrl=SimpleNamespace(deflections=lambda dd=defl: dd, throttle=float(d["throttle"])),
                               prop_angle=float(d["prop_angle"]), motor_on=bool(d["motor_on"]), cam_heading=float(d["cam_heading"]), deform_scale=m["deform_scale"],
                               color_max=m["color_max"], V_ref=m["V_ref"], h_ref=m["h_ref"], t=d["_t"], phase=self.names[d["_phase"]], log=one,
                               physics_wall=float(d["physics_wall"]), struct_label=m.get("struct_label"))


def wing_rows(rows, S: dict, red: float, sim, fr, rate: float, machine: str = "machine load not recorded"):
    """Rows of the status panel: the example's rows without the displacement colour bar and the speed row, plus the strain scale and the measured
    physics-only simulation speed (``rate`` is not shown: no playback rate in the panel, rule of 2026-11-14). ``machine``: panel text of the recorded
    machine state of the run (``src/utils/machine_state.py``)."""
    from src.rendering.status_panel import Cell, Row

    base = [r for r in rows(sim, fr) if r.label not in ("Wing colour", "Physics")]
    rtf = S.get("physics_rtf_this_run")
    base += [Row("Panel strain", [Cell("0"), Cell(f">= {100 * red:.3g} %")], colorbar="white_red", note="bending strain of the beam element under each panel", rule=True),
             Row("Simulation speed", [Cell("n/a" if rtf is None else f"{rtf:.1f}x real time")], rule=True,
                 note="physics alone (Python, one core), measured in this run\n" + machine)]
    return base


class Pair:
    """Writes the same frame to the clean clip (the simulator view only) and the detailed clip (plus the status panel)."""

    def __init__(self, clips: Path, name: str):
        self.c = vp.ClipWriter(clips / f"{name}_clean.mp4", fps=FPS, preset="medium")
        self.d = vp.ClipWriter(clips / f"{name}_detailed.mp4", fps=FPS, preset="medium")

    def close(self):
        self.c.close()
        self.d.close()


def render_clips(out_dir: Path, rows, only=("main", "closeup"), machine_state=None) -> dict:
    """Step 2: the clips from the states only, each as ``*_clean.mp4`` (no text, wing panels coloured by strain in every view, dark lines only in the
    close-up) and ``*_detailed.mp4`` (the same frames plus the status panel). ``machine_state``: record file of the run's machine state for the
    panel (default ``machine_state.json`` of the run; "not recorded" without one)."""
    import _material_common as mc
    from PIL import Image
    from src.aero.flexwing.scene import FlexWingSim
    from src.rendering.status_panel import StatusPanel

    out_dir = Path(out_dir)
    V = Views(out_dir)
    clips = out_dir / "clips"
    clips.mkdir(exist_ok=True)
    S = json.loads((out_dir / "summary.json").read_text()) if (out_dir / "summary.json").exists() else {}
    machine = ms.panel_text(ms.load(out_dir, machine_state))
    rend = mc.make_renderer()
    panel = StatusPanel(mc.PANEL_TITLE)
    sim0 = V.view(0)
    strain = wc.WingStrain(sim0)
    lines = wc.WingLines(sim0, strain)
    eta = V.A["eta"].astype(float)
    red = lines.red_end(eta)
    log = {"t": V.t, "gust_w": V.A["gust_w"]}
    t0w, t1w = wc.first_gust_window(log)
    rj = out_dir / "render.json"
    info = json.loads(rj.read_text()) if rj.exists() else {}
    info.update(red_end_99th_percentile=red, largest_element_strain=strain.run_max(eta), gust_window=[t0w, t1w])
    t_start = time.perf_counter()

    def frame(sim, cam_fn, alpha=0.0):
        fr = FlexWingSim.build_frame(sim)
        cam = cam_fn(sim, fr)
        img, now = wc.heat_image(sim, rend, lines, fr, cam, red, alpha)
        return img, fr

    def main_cam(sim, fr):
        return mc.beside_panel(FlexWingSim.camera(sim, fr))

    def write(pw, img, sim, fr, rate):
        pw.c.write(img)
        det = panel.draw(img, wing_rows(rows, S, red, sim, fr, rate, machine))
        pw.d.write(det)
        return det

    if "main" in only:
        pw = Pair(clips, "main")
        last_phase = None
        for k in range(V.n):
            sim = V.view(k)
            if k % EVERY == 0 or k == V.n - 1:
                img, fr = frame(sim, main_cam)
                det = write(pw, img, sim, fr, 1.0)
            if V.pid[k] != last_phase:                       # a still (with the panel) at the start of every phase
                img, fr = frame(sim, main_cam)
                Image.fromarray(panel.draw(img, wing_rows(rows, S, red, sim, fr, 1.0, machine))).save(out_dir / f"stage_{sim.phase.replace(' ', '_')}.png")
                last_phase = V.pid[k]
            if k % 300 == 0:
                print(f"  main clips step {k}/{V.n}  {time.perf_counter() - t_start:.0f} s", flush=True)
        pw.close()
        for name, ts in (V.meta.get("still_times") or {}).items():
            k = int(min(np.searchsorted(V.t, ts), V.n - 1))
            sim = V.view(k)
            img, fr = frame(sim, main_cam)
            Image.fromarray(panel.draw(img, wing_rows(rows, S, red, sim, fr, 1.0, machine))).save(out_dir / f"still_{name}.png")
        info["main_frames"] = len(range(0, V.n, EVERY))
    for slow, name in ((1.0, "closeup"), (SLOWMO, "closeup_slowmo")):
        if name not in only:
            continue
        # camera dollies in from the follow view to the wing before the gust, the dark lines fade in on arrival and out before the camera leaves,
        # playback ramps from real time to 1/SLOWMO and back (SLOWMO = 1: real time); the clip starts and ends on main clip frames (no hard cut, CLAUDE.md)
        win = [k for k in range(V.n) if t0w <= V.t[k] <= t1w]
        main_t = np.array([V.t[k] for k in range(V.n) if k % EVERY == 0 or k == V.n - 1])
        win_grid = np.arange(V.t[win[0]], V.t[win[-1]], (1.0 / slow) / FPS)       # real time or SLOWMO times slower: states interpolated between the control steps, no repeated frames
        tl = build_timeline(FPS, float(V.t[win[0]]), win_grid, main_t, 1.0, 1.0, hold=1)
        stills = {int(round(q * (len(tl["t"]) - 1))): f"still_move_{n}.png" for n, q in enumerate((0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.0))}
        stills.update({n: f"still_closeup_{i}.png" for i, n in enumerate([tl["n_in"] + int(round(f * (tl["n_win"] - 1))) for f in (0.0, 0.25, 0.5, 0.75, 1.0)])})
        pw = Pair(clips, name)
        for n_, t in enumerate(tl["t"]):
            sim = V.view_at(float(t))
            s_ = float(tl["cam"][n_])

            def cam_fn(sim_, fr_):
                mcam = main_cam(sim_, fr_)
                close = FlexWingSim.camera(sim_, fr_, distance=wc.CLOSE_DIST, elevation=wc.CLOSE_ELEV, side=0.0)
                close.lookat = sim_.ac.state.p + sim_.ac.state.R @ np.array(wc.LOOK_BODY)
                return blend_camera(mcam, close, s_)

            img, fr = frame(sim, cam_fn, alpha=float(tl["style"][n_]))
            det = write(pw, img, sim, fr, float(tl["rate"][n_]))
            if slow > 1.0 and n_ in stills:   # stills (panel with the slow-motion rate) from the slow-motion clip
                Image.fromarray(det).save(out_dir / stills[n_])
            if n_ % 50 == 0:
                print(f"  close-up clips {n_}/{len(tl['t'])}  {time.perf_counter() - t_start:.0f} s", flush=True)
        pw.close()
        i0 = int(np.argmin(np.abs(main_t - tl["t_start"])))
        i1 = int(np.argmin(np.abs(main_t - tl["t_end"])))
        key = "" if slow == 1.0 else "_slowmo"
        info.update({"closeup_frames" + key: len(tl["t"]), "closeup_slow_vs_real" + key: 1.0 / tl["rate_win"],
                     "timeline" + key: dict(n_in=tl["n_in"], n_win=tl["n_win"], n_out=tl["n_out"], main_start_index=i0, main_end_index=i1,
                                            t_start=tl["t_start"], t_end=tl["t_end"], move_s=tl["n_in"] / FPS, gust_window=[t0w, t1w])})
    info["render_s"] = time.perf_counter() - t_start
    rj.write_text(json.dumps(info, indent=1))
    return info


# ---------------------------------------------------------------------------------------------------------------- step 3
def assemble(out_dir: Path, slowmo: bool = False) -> dict:
    """Step 3: ``video_clean.mp4`` and ``video_detailed.mp4`` = the main clip alone (naive simulator video: fixed follow camera, real time, no zoom, no
    close-up, no mesh lines). ``video_closeup_*.mp4`` = the real-time close-up clip alone; only with ``slowmo``: ``video_slowmo_*.mp4`` = the slow-motion
    close-up clip alone."""
    out_dir = Path(out_dir)
    clips = out_dir / "clips"
    res = {}
    for kind in ("clean", "detailed"):
        m = str(clips / f"main_{kind}.mp4")
        cuts = [vp.Cut(m)]
        r = vp.assemble(cuts, out_dir / f"video_{kind}.mp4", size=SIZE, fps=FPS)
        r["edit"] = [dict(clip=Path(x.clip).name, start=x.start, end=x.end) for x in cuts]
        res[kind] = r
        for tag in ("closeup", "slowmo") if slowmo else ("closeup",):
            src = clips / f"closeup{'' if tag == 'closeup' else '_slowmo'}_{kind}.mp4"
            if src.exists():
                res[f"{tag}_{kind}"] = vp.assemble([vp.Cut(str(src))], out_dir / f"video_{tag}_{kind}.mp4", size=SIZE, fps=FPS)
    res["frames"], res["seconds"] = res["clean"]["frames"], res["clean"]["seconds"]
    return res
