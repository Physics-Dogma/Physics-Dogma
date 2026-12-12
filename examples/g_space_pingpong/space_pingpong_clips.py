"""Video pipeline of space ping-pong (CLAUDE.md "Video pipeline"): states -> clips -> videos.

Step 1 (``space_pingpong.py``): ``results/<env>/states/`` holds, per saved frame (60 per s), the time, the Panda joints, the ball centre, its
velocity, the drag and Magnus force and the Reynolds number; static: the shell snapshots of the first paddle impact (paddle frame), the impact
frame and velocities, the wall height (orbit).
Step 2 (``render_clips``): ``clips/main.mp4`` (fixed side camera, real time, no text) and ``clips/closeup_slowmo.mp4`` (the first paddle impact:
the camera moves in from the main camera over 1 s of video while the playback rate ramps down to 1/1000, the shell's faces coloured by the
deformation with the mesh lines fading in, then back out to the main camera at the same simulated time).
Step 3 (``assemble``): ``video_clean.mp4`` and ``video_detailed.mp4`` (the same frames plus the status panel; real time, the panel shows no playback
rate), and only with ``slowmo`` (``--slowmo``) ``video_slowmo_clean.mp4`` and ``video_slowmo_detailed.mp4``; ``assemble_grid`` makes the 2 x 2
comparison of the four environments (``results/comparison/``).
A change of the drawing only needs steps 2 and 3: ``python examples/g_space_pingpong/space_pingpong_clips.py results/earth``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

from src.grasp import shell_ball_view as V  # noqa: E402
from src.rendering.camera_move import FADE_S, MOVE_S, blend_camera, ramp_times, smooth  # noqa: E402
from src.rendering.deformation_lines import face_strain, red_end  # noqa: E402
from src.rendering.scene_renderer import FreeCamera, PandaFrame, SurfaceMesh  # noqa: E402
from src.utils import machine_state as ms  # noqa: E402
from src.utils import video_pipeline as vp  # noqa: E402

FPS = 30.0
SIZE = (1920, 1080)
TILE = (960, 540)
BALL_RGB = (1.0, 1.0, 1.0)            # zero strain on the white to #FF0000 heat map
BLADE_RGB = (0.74, 0.56, 0.36)       # bare wooden blade (hard, no rubber)
GROUND = {"earth": (0.86, 0.86, 0.88), "mars": (0.66, 0.40, 0.25), "moon": (0.55, 0.55, 0.56), "orbit": (0.80, 0.82, 0.86)}
LABEL = {"earth": "Earth", "mars": "Mars", "moon": "Moon surface", "orbit": "Orbit"}
BLADE_T = 0.006


def main_camera() -> FreeCamera:
    """Fixed view from the front left, 14 degrees down (the blade face and the ball's column visible, the status panel's side free)."""
    return FreeCamera(lookat=np.array([0.36, -0.10, 0.50]), distance=1.65, azimuth=-120.0, elevation=-14.0, fovy=40.0)


# ---------------------------------------------------------------------------------------------------------- geometry
def _box(lo, hi):
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    P = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], float)
    T = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    return P, T


def _disk(r, t, n=72):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    top = np.column_stack([r * np.cos(a), r * np.sin(a), np.zeros(n)])
    bot = top - np.array([0, 0, t])
    P = np.vstack([top, bot, [[0, 0, 0], [0, 0, -t]]])
    ct, cb = 2 * n, 2 * n + 1
    T = []
    for i in range(n):
        j = (i + 1) % n
        T += [[ct, i, j], [cb, n + j, n + i], [i, n + i, n + j], [i, n + j, j]]
    return P, np.array(T)


class Geometry:
    def __init__(self, meta: dict) -> None:
        from src.robot.panda import PandaArm

        self.arm = PandaArm(ee_offset=meta["paddle_offset"])
        self.r_blade = meta["paddle_radius"]
        dP, dT = _disk(self.r_blade, BLADE_T)
        dP[:, 2] += 0.5 * BLADE_T                                       # blade mid-plane at the end point, the hitting face +t/2
        off = meta["paddle_offset"]
        hP, hT = _box((-0.013, -(off - 0.075), -0.008), (0.013, -self.r_blade + 0.005, 0.008))   # handle in the fingers, along the approach
        self.blade = (dP, dT)
        self.handle = (hP, hT)
        self.z_wall = meta.get("z_wall")
        self.home = np.asarray(meta["home"], float)

    def paddle_surfaces(self, q) -> list:
        T = self.arm.fk(q)
        F = np.column_stack([T[:3, 2], T[:3, 0], T[:3, 1]])          # (tangent, approach, normal = jaw axis): Paddle.frame
        out = []
        for (P, Tr), rgb in ((self.blade, BLADE_RGB), (self.handle, (0.30, 0.22, 0.15))):
            out.append(SurfaceMesh((F @ P.T).T + T[:3, 3], Tr, rgb=rgb, smooth=False))
        return out

    def wall_surface(self) -> list:
        if self.z_wall is None:
            return []
        h = self.home
        P, T = _box((h[0] - 0.30, h[1] - 0.30, self.z_wall), (h[0] + 0.30, h[1] + 0.30, self.z_wall + 0.012))
        return [SurfaceMesh(P, T, rgb=(0.62, 0.64, 0.68), smooth=False)]


# ---------------------------------------------------------------------------------------------------------- states
class StateScene:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        self.r = vp.StateReader(self.run_dir / "states")
        self.meta = self.r.index["meta"]
        self.static = self.r.static
        self.times = np.asarray(self.r.index["times"], float)
        self.q = self.r.array("q").astype(float)
        self.ball = self.r.array("ball").astype(float)
        self.vel = self.r.array("vel").astype(float)
        self.aero = self.r.array("aero").astype(float)          # |F_D|, |F_L|, Re
        self.geo = Geometry(self.meta)
        self.env = self.meta["env"]

    def at(self, t: float):
        i = int(np.clip(np.searchsorted(self.times, t) - 1, 0, len(self.times) - 2))
        w = float(np.clip((t - self.times[i]) / (self.times[i + 1] - self.times[i]), 0.0, 1.0))
        lerp = lambda a: (1 - w) * a[i] + w * a[i + 1]  # noqa: E731
        return lerp(self.q), lerp(self.ball), lerp(self.vel), lerp(self.aero)


def scene_frame(sc: StateScene, t: float, ball_centre=None, with_ball: bool = True, extra=None) -> PandaFrame:
    from src.rendering.particles import ParticleSet

    q, x, _, _ = sc.at(t)
    if ball_centre is not None:
        x = ball_centre
    parts = [ParticleSet(np.asarray([x], np.float32), radius=sc.meta["radius"], rgb=BALL_RGB, specular=0.4, shininess=40.0, min_pixels=0.0,
                         name="Ball")] if with_ball else []
    return PandaFrame(q_arm=q, nodes_left=np.zeros((0, 3)), nodes_right=np.zeros((0, 3)), umag_left=np.zeros(0), umag_right=np.zeros(0),
                      object_center=np.zeros(3), object_R=np.eye(3), object_size=np.full(3, 0.01), finger_opening=0.008, draw_object=False,
                      particles=parts, surfaces=sc.geo.paddle_surfaces(q) + sc.geo.wall_surface() + list(extra or []))


def make_renderer(env: str):
    from src.rendering.scene_renderer import PandaSceneLayout, PandaSceneRenderer

    layout = PandaSceneLayout(pedestal_height=0.0, colormap="white_red", table_center=(0.25, 0.0, -0.02), table_size=(1.6, 1.2, 0.04),
                              table_color=GROUND[env])
    return PandaSceneRenderer(None, layout, panda_fingers=True)


# ---------------------------------------------------------------------------------------------------------- close-up of the first paddle impact
class ImpactGeometry:
    """World positions of the shell's nodes around the first paddle impact. Shell time tau (0 at the start of the shell run, first contact at
    tau_f); world time t = t_hit + tau - tau_f. Local node y (paddle frame, the shell at rest at the start, the blade moving with -v_rel):
    X = O + R (y + v_rel tau) + u tau, O = x_hit - (R v_rel + u) tau_f."""

    def __init__(self, sc: StateScene) -> None:
        b = sc.meta["closeup"]
        self.b = b
        self.snaps = sc.static["snaps"].astype(float)
        self.tau = sc.static["snap_t"]
        self.X0, self.Q = sc.static["X0"], sc.static["Q"]
        self.Rf = np.asarray(b["R"], float)
        self.vrel, self.u = np.asarray(b["v_rel"], float), np.asarray(b["u"], float)
        self.tf, self.t_hit, self.x_hit = b["tau_first"], b["t"], np.asarray(b["x_hit"], float)
        self.O = self.x_hit - (self.Rf @ self.vrel + self.u) * self.tf
        self.t_a = self.t_hit + self.tau[0] - self.tf
        self.t_e = self.t_hit + self.tau[-1] - self.tf
        self.strains = [face_strain(self.X0, X, self.Q) for X in self.snaps]
        self.red = red_end(self.strains)
        self.smax = float(max(s.max() for s in self.strains))
        self.edges = None

    def nodes(self, j: int) -> np.ndarray:
        y = self.snaps[j] + self.vrel * self.tau[j]
        return self.O + (self.Rf @ y.T).T + self.u * self.tau[j]

    def contact_point(self) -> np.ndarray:
        return self.x_hit - self.b["radius"] * self.Rf[:, 2]


def closeup_plan(geo: ImpactGeometry, slow: float, n_move: int):
    r_in = ramp_times(0.0, n_move + 1, FPS, 1.0, 1.0 / slow)
    t_in = geo.t_a - r_in[-1] + r_in[:n_move]
    s_in = np.array([smooth(k / n_move) for k in range(n_move)])
    t_win = geo.t_hit + geo.tau - geo.tf
    S = len(t_win)
    nf = max(2, int(round(FADE_S * FPS)))
    lines = np.array([min(smooth(j / nf), smooth((S - 1 - j) / nf)) for j in range(S)])
    r_out = ramp_times(0.0, n_move + 1, FPS, 1.0 / slow, 1.0)
    t_out = geo.t_e + r_out[1:]
    s_out = np.array([1.0 - smooth(k / n_move) for k in range(1, n_move + 1)])
    t = np.concatenate([t_in, t_win, t_out])
    rate = np.concatenate([np.diff(t_in, append=t_win[0]) * FPS, np.full(S, 1.0 / slow), np.diff(np.concatenate([[t_win[-1]], t_out])) * FPS])
    return dict(t=t, s=np.concatenate([s_in, np.ones(S), s_out]), lines=np.concatenate([np.zeros(n_move), lines, np.zeros(n_move)]),
                j=np.concatenate([np.full(n_move, -1), np.arange(S), np.full(n_move, -1)]), rate=rate, n_in=n_move, n_win=S, slow=slow)


def closeup_camera(geo: ImpactGeometry) -> FreeCamera:
    return FreeCamera(lookat=geo.contact_point() + np.array([0.0, 0.0, 0.012]), distance=0.16, azimuth=-120.0, elevation=-6.0, fovy=40.0)


def closeup_frame(sc, geo, rend, plan, k, size=SIZE) -> np.ndarray:
    t, s, j, a = float(plan["t"][k]), float(plan["s"][k]), int(plan["j"][k]), float(plan["lines"][k])
    cam = blend_camera(main_camera(), closeup_camera(geo), s)
    if j < 0:
        rend.set_frame(scene_frame(sc, t))
        return rend.render(*size, cam)
    P = geo.nodes(j)
    tris = np.concatenate([geo.Q[:, [0, 1, 2]], geo.Q[:, [0, 2, 3]]])
    rend.set_frame(scene_frame(sc, t, with_ball=False, extra=[SurfaceMesh(P, tris, rgb=(0.85, 0.85, 0.85), smooth=True)]))
    grey = rend.render(*size, cam)
    from src.rendering.deformation_lines import edges_of

    if geo.edges is None:
        geo.edges = edges_of(geo.Q)
    col = V.face_colour_image(grey, cam, P, geo.Q, geo.strains[j], geo.red, geo.edges)
    nolines = V.face_colour_image(grey, cam, P, geo.Q, geo.strains[j], geo.red, np.zeros((0, 2), np.int64))
    return np.clip((1 - a) * nolines.astype(np.float32) + a * col.astype(np.float32), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------------------------------------- steps 2 and 3
def render_clips(run_dir: Path, rend=None, slow: float = 1000.0) -> dict:
    run_dir = Path(run_dir)
    sc = StateScene(run_dir)
    rend = rend or make_renderer(sc.env)
    clips = run_dir / "clips"
    clips.mkdir(exist_ok=True)
    info = {"fps": FPS}
    t0 = time.perf_counter()
    nm = int(np.floor(sc.times[-1] * FPS)) + 1
    with vp.ClipWriter(clips / "main.mp4", fps=FPS) as w:
        for k in range(nm):
            rend.set_frame(scene_frame(sc, k / FPS))
            w.write(rend.render(*SIZE, main_camera()))
    info["main"] = {"frames": nm, "render_s": time.perf_counter() - t0}
    if "closeup" in sc.meta:
        t1 = time.perf_counter()
        geo = ImpactGeometry(sc)
        plan = closeup_plan(geo, slow, int(round(MOVE_S * FPS)))
        with vp.ClipWriter(clips / "closeup_slowmo.mp4", fps=FPS) as w:
            for k in range(len(plan["t"])):
                w.write(closeup_frame(sc, geo, rend, plan, k))
        jpk = int(np.argmax([float(s.mean()) for s in geo.strains]))
        from PIL import Image

        Image.fromarray(closeup_frame(sc, geo, rend, plan, plan["n_in"] + jpk)).save(run_dir / "still_closeup_peak.png")
        info["closeup_slowmo"] = {"frames": len(plan["t"]), "render_s": time.perf_counter() - t1, "times": [float(x) for x in plan["t"]],
                                  "rate": [float(x) for x in plan["rate"]], "red": geo.red, "strain_max": geo.smax, "slow": slow,
                                  "t_a": geo.t_a, "t_e": geo.t_e}
    (clips / "render.json").write_text(json.dumps(info))
    from PIL import Image

    for name, tt in (("start", 0.0), ("mid", 0.5 * sc.times[-1])):
        rend.set_frame(scene_frame(sc, tt))
        Image.fromarray(rend.render(*SIZE, main_camera())).save(run_dir / f"still_{name}.png")
    return info


def panel_rows(sc: StateScene, summ: dict, t: float, rate: float, red: float | None, compact: bool = False):
    """Status panel rows at simulated time ``t``; ``rate`` (simulated s per video s) is not shown (no playback rate in the panel, rule of 2026-11-14)."""
    from src.rendering.status_panel import DIM_RGB, Cell, Row

    m = summ
    env = m["environment"]
    ball = m["ball"]
    _, x, v, aero = sc.at(min(t, sc.times[-1]))
    n_imp = sum(1 for tt in m["paddle_impact_times"] if tt <= t)
    air = env["rho_kg_m3"]
    air_txt = "vacuum" if air == 0 else (f"{air:.3f} kg/m^3" if air > 0.1 else f"{air:.4f} kg/m^3")
    if env["g"] > 0:
        apex = [a for a in m["apex_events"] if a[0] <= t]
        apex_txt = f"{1e3 * apex[-1][2]:.0f} mm" if apex else "-"
        air_t = [b - a for a, b in zip(m["paddle_impact_times"], m["paddle_impact_times"][1:]) if b <= t]
        air_note = f"target rise {1e3 * m['settings']['apex']:.0f} mm; airtime " + (f"{air_t[-1]:.3f} s" if air_t else "-")
    else:
        apex_txt = "wall"
        rt = [b - a for a, b in zip(m["paddle_impact_times"], m["paddle_impact_times"][1:]) if b <= t]
        air_note = f"wall {1e3 * m['settings']['apex']:.0f} mm above the hit; round trip " + (f"{rt[-1]:.3f} s" if rt else "-")
    drag_txt = "0 (vacuum)" if air == 0 else f"{1e3 * aero[0]:.2f} mN"
    rows = [Row("Simulated", [Cell(f"{LABEL[sc.env]}: Panda bounces a ball", font="label")],
                note=f"40 mm 2.7 g ABS shell FEM (600 elements)\nsealed air {ball['p_gas_kPa']:.1f} kPa, "
                     f"overpressure {ball['overpressure_kPa']:.1f} kPa"),
            Row("Time", [Cell(f"{t:7.3f} s")], rule=True),
            Row("Gravity", [Cell(f"{env['g']:.2f} m/s^2")]),
            Row("Air", [Cell(air_txt)], note=None if air == 0 else f"Re {aero[2]:.0f}"),
            Row("Ball", [Cell(f"{env['T_ball_K'] - 273.15:.0f} C"), Cell(f"E {ball['E_GPa']:.2f} GPa", DIM_RGB, font="small")],
                note=f"hoop stress {ball['hoop_stress_MPa']:.2f} MPa"),
            Row("Speed", [Cell(f"{np.linalg.norm(v):.2f} m/s"), Cell(f"drag {drag_txt}", DIM_RGB, font="small")]),
            Row("Apex", [Cell(apex_txt), Cell(f"hits {n_imp}", DIM_RGB, font="small")], note=air_note, rule=True)]
    if red is not None and not compact:
        rows.append(Row("Face strain", [Cell("0"), Cell(f">= {100 * red:.2f} %")], colorbar="white_redff", note="mean edge strain of each face"))
    rows.append(Row("Simulation speed", [Cell(f"{m['physics_rtf']:.2f}x real time")], rule=True,
                    note="physics alone, whole run\n" + ms.panel_text(ms.load(sc.run_dir))))
    return rows


def assemble(run_dir: Path, slowmo: bool = False) -> dict:
    from src.rendering.status_panel import StatusPanel

    run_dir = Path(run_dir)
    clips = run_dir / "clips"
    info = json.loads((clips / "render.json").read_text())
    summ = json.loads((run_dir / "summary.json").read_text())
    sc = StateScene(run_dir)
    nm = info["main"]["frames"]
    out = vp.assemble([vp.Cut(str(clips / "main.mp4"))], run_dir / "video_clean.mp4", size=SIZE, fps=FPS)
    panel = StatusPanel("Robotics simulator", subtitle="Ping-pong ball bounced by the Panda")
    cs = info.get("closeup_slowmo")
    red = cs["red"] if cs else None
    with vp.ClipWriter(run_dir / "video_detailed.mp4", fps=FPS) as w:
        for k, fr in enumerate(vp._decode(run_dir / "video_clean.mp4", 0.0, nm / FPS + 1.0, 1.0, SIZE, FPS)):
            w.write(panel.draw(np.ascontiguousarray(fr), panel_rows(sc, summ, k / FPS, 1.0, red), scale=0.85))
    if cs and slowmo:
        vp.assemble([vp.Cut(str(clips / "closeup_slowmo.mp4"))], run_dir / "video_slowmo_clean.mp4", size=SIZE, fps=FPS)
        with vp.ClipWriter(run_dir / "video_slowmo_detailed.mp4", fps=FPS) as w:
            for fr, t, r in zip(vp._decode(run_dir / "video_slowmo_clean.mp4", 0.0, len(cs["times"]) / FPS + 1.0, 1.0, SIZE, FPS), cs["times"], cs["rate"]):
                w.write(panel.draw(np.ascontiguousarray(fr), panel_rows(sc, summ, t, r, red), scale=0.85))
    return {"frames": out["frames"], "seconds": out["seconds"]}


def assemble_grid(run_dirs: dict, out_dir: Path) -> dict:
    """2 x 2 comparison: Earth, Mars / Moon, Orbit; each tile is the environment's main clip at half size (clean) and with its own status panel
    (detailed). Same simulated time in every tile."""
    import cv2

    from src.rendering.status_panel import StatusPanel

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    order = ["earth", "mars", "moon", "orbit"]
    scs = {e: StateScene(run_dirs[e]) for e in order}
    summ = {e: json.loads((Path(run_dirs[e]) / "summary.json").read_text()) for e in order}
    n = min(json.loads((Path(run_dirs[e]) / "clips" / "render.json").read_text())["main"]["frames"] for e in order)
    decs = {e: vp._decode(Path(run_dirs[e]) / "clips" / "main.mp4", 0.0, n / FPS + 1.0, 1.0, SIZE, FPS) for e in order}
    panel = StatusPanel("Robotics simulator", subtitle="Ping-pong ball bounced by the Panda")
    W, H = TILE
    with vp.ClipWriter(out_dir / "video_clean.mp4", fps=FPS) as wc, vp.ClipWriter(out_dir / "video_detailed.mp4", fps=FPS) as wd:
        for k in range(n):
            clean = np.zeros((2 * H, 2 * W, 3), np.uint8)
            det = np.zeros_like(clean)
            for i, e in enumerate(order):
                fr = cv2.resize(np.ascontiguousarray(next(decs[e])), (W, H), interpolation=cv2.INTER_AREA)
                r, c = divmod(i, 2)
                clean[r * H:(r + 1) * H, c * W:(c + 1) * W] = fr
                det[r * H:(r + 1) * H, c * W:(c + 1) * W] = panel.draw(fr, panel_rows(scs[e], summ[e], k / FPS, 1.0, None, compact=True), scale=0.42)
            clean[H - 1:H + 1, :] = 255
            clean[:, W - 1:W + 1] = 255
            det[H - 1:H + 1, :] = 255
            det[:, W - 1:W + 1] = 255
            wc.write(clean)
            wd.write(det)
    return {"frames": n, "seconds": n / FPS}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="steps 2 and 3 from the saved states (no physics)")
    ap.add_argument("run_dirs", nargs="*", help="result folders (default: results/earth, mars, moon, orbit, then the comparison)")
    ap.add_argument("--assemble-only", action="store_true")
    ap.add_argument("--slowmo", action="store_true", help="also video_slowmo_{clean,detailed}.mp4 (not by default: every video plays in real time)")
    a = ap.parse_args()
    dirs = [Path(d) for d in a.run_dirs] or [HERE / "results" / e for e in ("earth", "mars", "moon", "orbit")]
    for d in dirs:
        if not a.assemble_only:
            print(d, render_clips(d)["main"], flush=True)
        print(d, assemble(d, slowmo=a.slowmo), flush=True)
    if not a.run_dirs:
        print(assemble_grid({e: HERE / "results" / e for e in ("earth", "mars", "moon", "orbit")}, HERE / "results" / "comparison"))
