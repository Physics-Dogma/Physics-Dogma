"""Videos of the real-time Torricelli check (CLAUDE.md "Video pipeline"): states -> clips -> video_clean.mp4, video_detailed.mp4.

The run is the draining run of ``validate_lbm_torricelli.py`` on the 5 mm lattice, same physics and parameters (tank 160 x 160 mm,
40 mm square orifice in a one-cell floor plate, catch box 360 mm deep, no ports, D3Q19 TRT + Smagorinsky 0.1, jet lattice velocity 0.085
at the initial head of 25 cm). Only two things differ from the reported run, neither changes the physics: the measurements are taken
every video frame (174 lattice steps, 1 / 29.95 s, instead of every 10 ms; the lattice steps are the same) and the run goes on after
h = 4 cm until the tank is nearly empty (h = 1 cm or 3.5 s), so the video shows the whole draining. The panel's Torricelli level and Cd
come from the analysis of this run (``validate_lbm_torricelli.analyse``: Cd from Q = -dV/dt over h = 6 to 22 cm after 0.3 s).

    python scripts/mpm_lbm/torricelli_video.py              # all three steps
    python scripts/mpm_lbm/torricelli_video.py --clips      # steps 2 and 3 from the saved states
    python scripts/mpm_lbm/torricelli_video.py --assemble   # step 3 only

Step 1 writes results/studies/torricelli/video/states/ (fill field, droplets, panel numbers of every frame) and post.json (the analysis);
step 2 draws clips/main_clean.mp4 (no text at all) and clips/main_detailed.mp4 (one status panel on the left), fixed camera, 1x;
step 3 cuts video_clean.mp4 and video_detailed.mp4 from them.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(HERE), str(ROOT), str(ROOT / "examples")):
    if p not in sys.path:
        sys.path.insert(0, p)

import _material_clips as mc  # noqa: E402
import validate_lbm_torricelli as V  # noqa: E402
from src.rendering.status_panel import DIM_RGB, Cell, Row  # noqa: E402
from src.utils import video_pipeline as vp  # noqa: E402

OUT = ROOT / "results" / "studies" / "torricelli" / "video"
DX = 5e-3
H0, H1 = 0.25, 0.01
T_MAX = 3.5
N_DROP = 4000
#: lattice origin in the world: the rig stands on the table top (z = 0) at the table centre
ORIGIN = np.array([0.30 - 0.5 * V.W, -0.5 * V.W, 0.0])


def run_args(fps_target=30.0):
    return argparse.Namespace(smagorinsky=0.1, backend=None, u_lat=V.U_LAT_JET, t_max=T_MAX, sample=1.0 / fps_target)


# ------------------------------------------------------------------------------------------------ step 1
def simulate(out: Path) -> None:
    args = run_args()
    rec = {"writer": None, "times": []}
    m_start = mc.machine_state()

    def on_sample(sim, row):
        if rec["writer"] is None:
            rec["writer"] = vp.StateWriter(out / "states", chunk_frames=60)
        d = sim.droplets
        n = min(len(d["mass"]), N_DROP)
        pos = np.zeros((N_DROP, 3), np.float32)
        ms = np.zeros(N_DROP, np.float32)
        pos[:n], ms[:n] = d["position"][:n], d["mass"][:n]
        rec["writer"].add({"fill": np.asarray(sim.fill_fraction, np.float32), "drop_pos": pos, "drop_mass": ms,
                           "n_drop": np.int32(n), "s_t": row["t"], "s_H": row["H"]})
        rec["times"].append(row["t"])

    run = V.run_drain(DX, H0, H1, args, print, on_sample=on_sample)
    m_end = mc.machine_state()
    an = V.analyse(run, 0.3, 0.06, 0.22)
    t = np.asarray(run["t"])
    fps = 1.0 / float(np.mean(np.diff(t)))
    # Torricelli with this run's Cd, the same formula over the whole run (started from the first sample of the analysis range)
    i0 = int(np.argmin(np.abs(t - an["t_pred"][0])))
    slope = an["sqrt_h_slope_pred_from_Cd"]
    h = np.asarray(run["h"])
    h_tor = np.clip(math.sqrt(h[i0]) + slope * (t - t[i0]), 0.0, None) ** 2
    v_jet = np.asarray(run["v_jet_t"], float)
    v_th = np.asarray(an["v_th_lag"], float)
    k = 3  # 0.1 s running mean of the jet numbers (the instantaneous centroid speed fluctuates by about 3 %)
    vj_m = np.array([np.nanmean(v_jet[max(0, i - k + 1):i + 1]) if np.isfinite(v_jet[max(0, i - k + 1):i + 1]).any() else np.nan
                     for i in range(len(t))])
    vt_m = np.array([np.nanmean(v_th[max(0, i - k + 1):i + 1]) if np.isfinite(v_th[max(0, i - k + 1):i + 1]).any() else np.nan
                     for i in range(len(t))])
    post = {"t": t.tolist(), "h": h.tolist(), "h_torricelli": h_tor.tolist(), "v_jet_mean": vj_m.tolist(), "v_ideal_mean": vt_m.tolist(),
            "Cd": an["Cd_mean"], "Cv_run": an["Cv_mean"], "Cv_run_std": an["Cv_std"], "fit_h_range": an["fit_h_range"],
            "t_skip": an["t_skip"], "sqrt_h_slope_sim": an["sqrt_h_slope_sim"], "sqrt_h_slope_pred": slope,
            "rtf_physics": run["rtf_physics"], "wall_physics_s": run["wall_physics_s"], "mlups": run["mlups_physics"],
            "shape": run["shape"], "steps": run["steps"], "dt": run["dt"], "mass_rel_change": run["mass_rel_change"],
            "backend": run["backend"], "clamped": run["velocity_clamped_cells"]}
    (out / "post.json").write_text(json.dumps(post, indent=1))
    meta = {"fps": fps, "sim_time_s": float(t[-1]), "physics_rtf": run["rtf_physics"], "wall_physics_s": run["wall_physics_s"],
            "machine_start": m_start, "machine_end": m_end, "speed_source": "this run", "dx": DX, "h0": H0}
    idx = rec["writer"].close(times=rec["times"], slow=np.ones(len(rec["times"])), phases=["drain"], phase_ids=[0] * len(rec["times"]),
                              meta=meta)
    print(f"states: {idx['n_frames']} frames, {idx['mb']} MB, {t[-1]:.2f} s simulated at {fps:.3f} frames/s; physics RTF "
          f"{run['rtf_physics']:.2f}; machine start {m_start}, end {m_end}; Cd {an['Cd_mean']:.4f}, Cv {an['Cv_mean']:.4f}")


# ------------------------------------------------------------------------------------------------ step 2
def _box_soup(lo, hi):
    """Triangle soup of an axis-aligned box with flat normals (V, F, N)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    c = np.array([[x, y, z] for z in (lo[2], hi[2]) for y in (lo[1], hi[1]) for x in (lo[0], hi[0])])
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    F = np.array([t for q in quads for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))])
    Vs = c[F].reshape(-1, 3)
    Fs = np.arange(len(Vs)).reshape(-1, 3)
    t = Vs[Fs]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return Vs, Fs, np.repeat(n, 3, axis=0)


def _merge(parts):
    Vs, Fs, Ns, off = [], [], [], 0
    for v, f, n in parts:
        Vs.append(v), Fs.append(f + off), Ns.append(n)
        off += len(v)
    return np.concatenate(Vs), np.concatenate(Fs), np.concatenate(Ns)


class Scene:
    """Static data of the rig and ``build_frame(state)`` for the renderer (no physics)."""

    def __init__(self, shape):
        from src.rendering.iso_surface import FluidSurface

        self.shape = tuple(shape)
        nx, ny, nz = self.shape
        dx = DX
        self.kp = round(V.Z_P / dx)
        nd = round(V.D / dx)
        self.i0 = (nx - nd) // 2
        self.solid = np.zeros(self.shape, bool)
        self.solid[:, :, self.kp] = True
        self.solid[self.i0:self.i0 + nd, self.i0:self.i0 + nd, self.kp] = False
        Lz, W, t = nz * dx, V.W, 0.003
        o = ORIGIN
        glass = _merge([_box_soup(o + (-t, -t, 0), o + (0, W + t, Lz)), _box_soup(o + (W, -t, 0), o + (W + t, W + t, Lz)),
                        _box_soup(o + (0, -t, 0), o + (W, 0, Lz)), _box_soup(o + (0, W, 0), o + (W, W + t, Lz))])
        z0, z1 = V.Z_P, V.Z_P + dx
        a, b = self.i0 * dx, (self.i0 + nd) * dx
        plate = _merge([_box_soup(o + (0, 0, z0), o + (a, W, z1)), _box_soup(o + (b, 0, z0), o + (W, W, z1)),
                        _box_soup(o + (a, 0, z0), o + (b, a, z1)), _box_soup(o + (a, b, z0), o + (b, W, z1))])
        self.static = [FluidSurface(mesh=plate, rgb=(0.55, 0.57, 0.60), opacity=1.0, specular=0.3, shininess=32.0, name="plate"),
                       FluidSurface(mesh=glass, rgb=(0.75, 0.88, 0.95), opacity=0.16, specular=0.5, shininess=48.0, name="glass")]

    def build_frame(self, state):
        from src.rendering.iso_surface import WATER_CLEAR_RGB, FluidSurface
        from src.rendering.particles import ParticleSet
        from src.rendering.scene_renderer import PandaFrame

        fill = np.asarray(state["fill"], np.float32)
        w = FluidSurface(fill, origin=ORIGIN + 0.5 * DX, spacing=DX, solid=self.solid, smooth=1, upsample=2, look="water",
                         rgb=WATER_CLEAR_RGB, specular=1.0, shininess=90.0, name="Water")
        fluids = [w, self.static[0], self.static[1]]
        parts = []
        n = int(state["n_drop"])
        if n:
            m = np.asarray(state["drop_mass"])[:n]
            r = np.cbrt(3.0 * m / (4.0 * np.pi * 1000.0)).astype(np.float32)
            parts.append(ParticleSet(np.asarray(state["drop_pos"])[:n].astype(np.float32) + ORIGIN.astype(np.float32), radius=r,
                                     rgb=WATER_CLEAR_RGB, specular=1.0, shininess=90.0, name="Droplets"))
        return PandaFrame(q_arm=np.zeros(7), nodes_left=np.zeros((0, 3)), nodes_right=np.zeros((0, 3)), umag_left=np.zeros(0),
                          umag_right=np.zeros(0), object_center=np.zeros(3), object_R=np.eye(3), object_size=np.ones(3),
                          draw_object=False, fluids=fluids, particles=parts)


def make_renderer(backend=None):
    """The scene renderer (room, table, lights) without the Panda: this study has no robot."""
    from src.rendering.scene_renderer import PandaSceneLayout, PandaSceneRenderer

    class RigRenderer(PandaSceneRenderer):
        def scene_meshes(self, **kw):
            return [m for m in super().scene_meshes(**kw) if m is not self.panda_visual and m is not self.panda_collision]

    return RigRenderer(None, PandaSceneLayout(pedestal_height=0.0), backend=backend)


def camera():
    from src.rendering.scene_renderer import FreeCamera

    cam = FreeCamera(lookat=np.array([0.30, 0.0, 0.33]), distance=0.92, azimuth=-62.0, elevation=-10.0)
    return _beside(cam)


def _beside(cam, frac=0.17):
    cam = cam.copy()
    cam.lookat = cam.lookat - frac * cam.distance * cam.basis()[2]
    return cam


def rows_fn(post):
    def rows(i, ctx):
        meta = ctx["meta"]
        t = post["t"][i]
        h, ht = post["h"][i], post["h_torricelli"][i]
        vj, vt = post["v_jet_mean"][i], post["v_ideal_mean"][i]
        nx, ny, nz = post["shape"]
        jet_ok = vj is not None and vt is not None and np.isfinite(vj) and np.isfinite(vt) and h > 0.02
        lo, hi = post["fit_h_range"]
        out = [Row("Time", [Cell(f"{t:.2f} s")]),
               Row("Simulated", [Cell("Tank draining through a floor orifice")],
                   note="tank 160 × 160 mm · square orifice 40 × 40 mm\nin a 5 mm plate · catch box below, no inflow", rule=True),
               Row("Model", [Cell("LBM D3Q19, free surface")],
                   note=f"TRT + Smagorinsky 0.1 · dx 5 mm, 8 cells across\nthe orifice · {nx}×{ny}×{nz} cells"),
               Row("Backend", [Cell(post["backend"])]),
               Row("Head h", [Cell(f"{100 * h:.1f} cm"), Cell("above the orifice", DIM_RGB, font="small")], rule=True),
               Row("Torricelli h", [Cell(f"{100 * ht:.1f} cm"), Cell(f"Cd {post['Cd']:.3f} from this run", DIM_RGB, font="small")],
                   note=f"A dh/dt = −Cd a √(2 g h); Cd from the flow rate, h {100 * lo:.0f} to {100 * hi:.0f} cm"),
               ]
        if jet_ok:
            out += [Row("Jet speed", [Cell(f"{vj:.2f} m/s"), Cell(f"ideal {vt:.2f} m/s", DIM_RGB, font="small")],
                        note="on the jet axis 60 to 100 mm below the plate (past the\nvena contracta); ideal √(2 g × depth below the surface),\n0.1 s means"),
                    Row("Cv", [Cell(f"{vj / vt:.3f}"), Cell(f"run mean {post['Cv_run']:.3f}", DIM_RGB, font="small")],
                        note="sharp-edged orifice 0.97 to 0.99; Bernoulli 1")]
        else:
            out += [Row("Jet speed", [Cell("jet forming" if t < 0.3 else "tank nearly empty")]),
                    Row("Cv", [Cell("n/a"), Cell(f"run mean {post['Cv_run']:.3f}", DIM_RGB, font="small")],
                        note="sharp-edged orifice 0.97 to 0.99; Bernoulli 1")]
        out.append(Row("Mass change", [Cell(f"{100 * post['mass_rel_change']:.4f} %")], note="end of run, all liquid"))
        return out + mc.speed_rows(meta)
    return rows


def render(out: Path) -> None:
    reader = vp.StateReader(out / "states")
    post = json.loads((out / "post.json").read_text())
    scene = Scene(post["shape"])
    cam = camera()
    mc.render_clips(out, scene, rows_fn(post), lambda i, t: cam, make_renderer, log_every=30)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", action="store_true", help="steps 2 and 3 only")
    ap.add_argument("--assemble", action="store_true", help="step 3 only")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if not (a.clips or a.assemble):
        simulate(a.out)
    if not a.assemble:
        render(a.out)
    mc.assemble_videos(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
