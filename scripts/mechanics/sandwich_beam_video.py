#!/usr/bin/env python
"""Videos of the sandwich-beam verification (span 250 mm), in the three steps of the video pipeline (CLAUDE.md).

The problem is static linear elasticity, so the time axis is a quasi-static loading: the tip load ramps from 0 to 100 N and
holds. Linear elasticity scales with the load, so one static solve at 100 N gives every state (displacement and stress times
the load fraction). The beam, mesh and materials are those of ``run_sandwich_beam_verification.py`` (``graded_mesh``, the
stress-figure mesh 100 x 6 x (4 + 12 + 4) H20 elements); faces are coloured by the element von Mises stress on the log
YlOrRd scale of ``sandwich_stress.png`` (user request), fixed at the 100 N range.

    python scripts/mechanics/sandwich_beam_video.py                   # all three steps
    python scripts/mechanics/sandwich_beam_video.py --stage clips     # step 2 (and 3 with --stage render)
    python scripts/mechanics/sandwich_beam_video.py --stage assemble  # step 3

Outputs: results/studies/sandwich_beam/video/ (states/, clips/, video_clean.mp4, video_detailed.mp4, render.json).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.mechanics import run_sandwich_beam_verification as sb  # noqa: E402

CASE = ROOT / "results/studies/sandwich_beam/video"
L_SPAN = 0.25
MESH = (100, 6, 4, 12)          # nx, ny, nf, nc: the stress-figure mesh
FPS = 30.0
T_TOTAL = 13.0                  # [s] video length (1x of the quasi-static time axis)
T_RAMP = (0.5, 4.0)             # load ramps linearly from 0 to 100 N between these times
T_MOVE = (5.0, 7.5)             # camera move from the 3/4 view to the close-up
T_FADE = 0.3                    # mesh lines fade in on arrival
AMP = 20.0                      # deformation drawn this many times larger (tip 1.25 mm at true scale)
Z0 = 0.07                       # [m] beam bottom above the table top
W, H = 1920, 1080
PHASES = ["Unloaded", "Loading", "Hold"]
PHASE_RGB = {"Unloaded": (96, 106, 120), "Loading": (232, 128, 32), "Hold": (130, 96, 230)}


# ---------------------------------------------------------------------------------------------- step 1: physics and states
def surface_quads(nx, ny, nz):
    """Boundary quads of the structured corner grid (node id (i (ny+1) + j) (nz+1) + k), outward winding, and the hex of each
    quad (hex id (i ny + j) nz + k, the order of ``make_rectangular_finger_mesh`` with tet_fraction 0)."""
    nid = lambda i, j, k: (i * (ny + 1) + j) * (nz + 1) + k  # noqa: E731
    eid = lambda i, j, k: (i * ny + j) * nz + k  # noqa: E731
    Q, E, N = [], [], []
    a, b = np.meshgrid(np.arange(nx), np.arange(nz), indexing="ij")
    a, b = a.ravel(), b.ravel()
    for j, je, n in ((0, 0, (0, -1, 0)), (ny, ny - 1, (0, 1, 0))):          # side faces y = 0, y = B
        Q.append(np.stack([nid(a, j, b), nid(a + 1, j, b), nid(a + 1, j, b + 1), nid(a, j, b + 1)], 1))
        E.append(eid(a, je, b)); N.append(np.tile(n, (len(a), 1)))
    a, b = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    a, b = a.ravel(), b.ravel()
    for k, ke, n in ((0, 0, (0, 0, -1)), (nz, nz - 1, (0, 0, 1))):          # bottom, top
        Q.append(np.stack([nid(a, b, k), nid(a + 1, b, k), nid(a + 1, b + 1, k), nid(a, b + 1, k)], 1))
        E.append(eid(a, b, ke)); N.append(np.tile(n, (len(a), 1)))
    a, b = np.meshgrid(np.arange(ny), np.arange(nz), indexing="ij")
    a, b = a.ravel(), b.ravel()
    for i, ie, n in ((0, 0, (-1, 0, 0)), (nx, nx - 1, (1, 0, 0))):          # clamped end, loaded end
        Q.append(np.stack([nid(i, a, b), nid(i, a + 1, b), nid(i, a + 1, b + 1), nid(i, a, b + 1)], 1))
        E.append(eid(ie, a, b)); N.append(np.tile(n, (len(a), 1)))
    return np.concatenate(Q), np.concatenate(E), np.concatenate(N).astype(float)


def simulate(case: Path) -> dict:
    import scipy.sparse.linalg as spla

    from src.fem.assembly import assemble_global_stiffness
    from src.fem.boundary import clamp_nodes
    from src.fem.loads import total_force_on_plane
    from src.fem.stress import element_strains, von_mises
    from src.utils import machine_state as ms

    L = L_SPAN
    nx, ny, nf, nc = MESH
    nz = 2 * nf + nc
    Hb = sb.C + 2 * sb.T
    m0 = ms.snapshot()
    t0 = time.perf_counter()
    mesh = sb.graded_mesh(L, nx, ny, nf, nc)
    hexes = mesh.hexes
    zc = mesh.nodes[hexes, 2].mean(axis=1)
    core = (zc > sb.T) & (zc < sb.T + sb.C)
    Kf, Ef_data = assemble_global_stiffness(mesh.nodes, [hexes[~core]], sb.FACE, return_element_data=True)
    Kc, Ec_data = assemble_global_stiffness(mesh.nodes, [hexes[core]], sb.CORE, return_element_data=True)
    part = clamp_nodes(mesh.n_nodes, mesh.nodes_on_plane(0, 0.0))
    f = total_force_on_plane(mesh, 0, L, [0.0, 0.0, -sb.P_LOAD])
    free = np.setdiff1d(np.arange(3 * mesh.n_nodes), part.fixed_dofs)
    u = np.zeros(3 * mesh.n_nodes)
    u[free] = spla.spsolve((Kf + Kc)[free][:, free].tocsc(), f[free])
    vm = np.zeros(len(hexes))
    for sel, data, mat in [(~core, Ef_data, sb.FACE), (core, Ec_data, sb.CORE)]:
        eps = element_strains(data.B[0], hexes[sel], u)
        vm[sel] = von_mises(eps @ mat.stiffness_matrix().T)
    t_phys = time.perf_counter() - t0
    m1 = ms.snapshot()
    U = u.reshape(-1, 3)
    tip_fem = -float(U[mesh.nodes_on_plane(0, L), 2].mean())
    th = sb.theory(L)

    # colour limits of the stress figure: mid-width slice of elements, lower end 1/10 of the median core level, upper end p99
    cen = mesh.nodes[hexes].mean(axis=1)
    ys = np.unique(np.round(cen[:, 1], 9))
    side = np.isclose(cen[:, 1], ys[np.argmin(np.abs(ys - sb.B / 2))])
    core_level = float(np.median(1e-6 * vm[side & core]))
    lo, hi = 0.1 * core_level, float(np.percentile(1e-6 * vm[side], 99))

    # mid-span von Mises: element centres nearest x = L / 2, mean over the width; theory at the same heights
    I = np.arange(len(hexes)) // (ny * nz)
    K = np.arange(len(hexes)) % nz
    i_mid = int(np.argmin(np.abs((np.arange(nx) + 0.5) * L / nx - L / 2)))
    xs = (i_mid + 0.5) * L / nx

    def row(ks):
        fem = np.mean([vm[(I == i_mid) & (K == k)].mean() for k in ks])
        zeta = np.array([cen[(I == i_mid) & (K == k), 2].mean() - Hb / 2 for k in ks])
        t = sb.theory_profiles(L, xs, zeta)
        thv = float(np.mean(np.sqrt(t["sigma"] ** 2 + 3 * t["tau"] ** 2)))
        return float(fem), thv

    face_fem, face_th = row(range(nf + nc, nz))                      # top face sheet, all its element layers
    core_fem, core_th = row([nf + nc // 2 - 1, nf + nc // 2])        # the two core layers at mid-height

    # surface of the corner grid (first (nx+1)(ny+1)(nz+1) nodes of the mesh are the corner grid)
    Nc = (nx + 1) * (ny + 1) * (nz + 1)
    assert np.allclose(mesh.nodes[hexes[:, :8]].mean(axis=1), cen) and len(hexes) == nx * ny * nz
    Q, qe, qn = surface_quads(nx, ny, nz)
    assert Q.max() < Nc
    used = np.unique(Q)
    remap = -np.ones(Nc, np.int64)
    remap[used] = np.arange(len(used))
    quads = remap[Q]
    rest = mesh.nodes[used].astype(np.float64)
    c0 = rest[quads]
    nrm = np.cross(c0[:, 1] - c0[:, 0], c0[:, 2] - c0[:, 0])
    flip = np.einsum("ij,ij->i", nrm, qn) < 0
    quads[flip] = quads[flip][:, ::-1]
    assert np.all(np.isclose(cen[qe, 0], c0.mean(axis=1)[:, 0], atol=L / nx))
    us = U[used]

    n = int(round(T_TOTAL * FPS))
    t = np.arange(n) / FPS
    frac = np.clip((t - T_RAMP[0]) / (T_RAMP[1] - T_RAMP[0]), 0.0, 1.0)
    phase_ids = np.where(t < T_RAMP[0], 0, np.where(t < T_RAMP[1], 1, 2))
    x = rest[None] + frac[:, None, None] * us[None]
    meta = dict(span=L, mesh=list(MESH), n_elements=int(len(hexes)), n_dofs=int(3 * mesh.n_nodes), n_face_elements=int((~core).sum()),
                P=sb.P_LOAD, b=sb.B, c=sb.C, t=sb.T, face=dict(E=sb.FACE.E, nu=sb.FACE.poisson_ratio), core=dict(E=sb.CORE.E, nu=sb.CORE.poisson_ratio),
                tip_fem=tip_fem, tip_theory_thick=th["thick"], tip_theory_thin=th["thin"], tip_err_thick=tip_fem / th["thick"] - 1,
                vm_colour_mpa=dict(lo=lo, hi=hi, core_level=core_level, rule="lo = core median / 10, hi = p99 of the mid-width slice (as the figure)"),
                midspan=dict(x=xs, face_fem=face_fem, face_th=face_th, core_fem=core_fem, core_th=core_th,
                             face_err=face_fem / face_th - 1, core_err=core_fem / core_th - 1),
                physics_s=t_phys, physics_what="mesh, assembly, sparse direct solve (scipy spsolve), element stresses; CPU",
                fps=FPS, ramp=list(T_RAMP), states_note="x = rest + (load / 100 N) u_100N (linear elasticity), true scale, surface corner nodes")
    vp = _vp()
    idx = vp.save_states(case / "states", dict(x=x, load=frac * sb.P_LOAD, frac=frac), times=t, slow=np.ones(n), phases=PHASES,
                         phase_ids=phase_ids, units=dict(x="m (surface corner nodes, true scale)", load="N (tip load, down)", frac="load / 100 N"),
                         static=dict(rest=rest, quads=quads, quad_vm100=vm[qe], u100=us), meta=meta)
    ms.save(case, m0, m1)
    print(json.dumps({k: v for k, v in meta.items() if k not in ("face", "core")}, indent=1))
    print(f"states: {idx['mb']} MB, {n} frames")
    return meta


def _vp():
    from src.utils import video_pipeline as vp
    return vp


# ---------------------------------------------------------------------------------------------- step 2: clips
class BeamScene:
    """The beam (faces coloured by von Mises, log YlOrRd), a steel clamp block at x < 0 and the load arrow, on a table."""

    def __init__(self, rest, quads, meta):
        from src.rendering import meshes as M
        from src.rendering.scene_renderer import PandaSceneLayout, PandaSceneRenderer

        class Renderer(PandaSceneRenderer):
            def scene_meshes(self, **kw):   # the scene without the Panda and the box object
                out = super().scene_meshes(**kw)
                return [g for g in out if g not in (self.panda_visual, self.panda_collision, self.object)]

        lay = PandaSceneLayout(table_center=(0.08, 0.025, -0.02), table_size=(0.62, 0.42, 0.04), pedestal_height=0.0, floor_z=-0.6,
                               table_color=(0.62, 0.63, 0.66), pedestal_color=(0.25, 0.25, 0.28))
        self.rend = Renderer(None, lay, backend="gl")
        self.rend.light.update(key_dir=(-0.35, 0.55, -0.75), key=0.62, key_spec=0.25, ambient=0.40, fill=0.20)
        self.M = M
        self.off = np.array([0.0, 0.0, Z0])
        self.rest = rest + self.off
        self.quads = quads
        self.tri = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
        from src.rendering.deformation_lines import edges_of
        self.edges = edges_of(quads)
        Hb = meta["c"] + 2 * meta["t"]
        self.Hb, self.B, self.L = Hb, meta["b"], meta["span"]
        r = rest
        self.tip_top = np.nonzero(np.isclose(r[:, 0], self.L) & np.isclose(r[:, 2], Hb))[0]
        blk = M.box((-0.0175, 0.5 * self.B, 0.5 * (Z0 + Hb + 0.018)), (0.035, self.B + 0.04, Z0 + Hb + 0.018))
        self.block = (blk.vertices, blk.faces)
        self.lo, self.hi = meta["vm_colour_mpa"]["lo"], meta["vm_colour_mpa"]["hi"]

    def colors(self, vm_mpa):
        from src.visualization.colormap import colormap
        s = np.log(np.maximum(vm_mpa, 1e-30) / self.lo) / np.log(self.hi / self.lo)
        return colormap(np.clip(s, 0.0, 1.0), "ylorrd", 0.0, 1.0)

    def frame(self, x_true, frac, vm100_mpa, cam, lines_alpha=0.0):
        from src.rendering.closeup import draw_edge_lines, visible_edge_mask
        from src.rendering.scene_renderer import LABEL_SURFACE0, PandaFrame, SurfaceMesh

        V = self.rest + AMP * (x_true + self.off - self.rest)            # drawn shape: displacement x AMP
        col = self.colors(frac * vm100_mpa)
        Vq = V[self.quads].reshape(-1, 3)                                   # 4 vertices per quad, flat colour per quad
        k = 4 * np.arange(len(self.quads))[:, None]
        Fq = np.concatenate([k + [0, 1, 2], k + [0, 2, 3]])
        beam = SurfaceMesh(Vq, Fq, rgb=np.repeat(col, 4, axis=0), smooth=False)
        block = SurfaceMesh(self.block[0], self.block[1], rgb=(0.40, 0.42, 0.46), smooth=False)
        arrows = []
        if frac > 1e-6:
            tip = V[self.tip_top].mean(axis=0) + np.array([-0.004, 0.0, 0.0015])
            ln = 0.06 * frac
            arrows.append((tip + np.array([0.0, 0.0, ln]), np.array([0.0, 0.0, -ln]), (0.08, 0.10, 0.45, 1.0), 0.0016))
        fr = PandaFrame(q_arm=np.zeros(7), nodes_left=np.zeros((0, 3)), nodes_right=np.zeros((0, 3)), umag_left=np.zeros(0),
                        umag_right=np.zeros(0), object_center=np.zeros(3), object_R=np.eye(3), object_size=np.ones(3),
                        surfaces=[beam, block], draw_object=False, arrows=arrows)
        self.rend.set_frame(fr)
        for g, (sp, sh) in zip(self.rend._surface_cache.values(), ((0.15, 16.0), (0.35, 30.0))):
            g.material.specular, g.material.shininess = sp, sh
        if lines_alpha <= 0.0:
            return self.rend.render(W, H, cam)
        img, lab = self.rend.render(W, H, cam, labels=True)
        vis = visible_edge_mask(lab, cam, V, self.edges, (LABEL_SURFACE0,), V, self.tri, cam.position)
        lined = draw_edge_lines(img, cam, V, self.edges, mask=vis, width=1.0)
        return lined if lines_alpha >= 1.0 else np.round((1 - lines_alpha) * img + lines_alpha * lined).astype(np.uint8)


def panel_rows(meta, machine, t, ph, load, fr):
    """Rows of the status panel at video time ``t`` (phase ``ph``, tip load ``load``, load fraction ``fr``)."""
    from src.rendering.status_panel import Cell, Row

    mid = meta["midspan"]
    lo, hi = meta["vm_colour_mpa"]["lo"], meta["vm_colour_mpa"]["hi"]
    nx, ny, nf, nc = meta["mesh"]
    return [
        Row("Simulated", [Cell("Al faces on a foam core", font="small")],
            note="faces 2 x 1 mm Al (E 70 GPa), core 20 mm foam\n(E 100 MPa); width 50 mm, span 250 mm, clamped"),
        Row("Mesh", [Cell(f"H20, {meta['n_elements']:,} elements", font="small")],
            note=f"20-node hexahedra {nx} x {ny} x ({nf} + {nc} + {nf}), {meta['n_dofs']:,} dofs"),
        Row("Loading", [Cell("quasi-static, linear", font="small")],
            note="time is a load ramp, no dynamics: each state is\nthe 100 N static solution x (load / 100 N)"),
        Row("Phase", [Cell(ph, badge=PHASE_RGB[ph])], rule=True),
        Row("Time", [Cell(f"{t:5.2f} s")]),
        Row("Tip load", [Cell(f"{load:5.1f} N down")]),
        Row("Tip deflection", [Cell(f"{1e3 * fr * meta['tip_fem']:.3f} mm"), Cell(f"{1e3 * fr * meta['tip_theory_thick']:.3f} mm")],
            note=f"theory: Allen, thick faces; FEM error {100 * meta['tip_err_thick']:+.2f} %", rule=True),
        Row("Mid-span face VM", [Cell(f"{1e-6 * fr * mid['face_fem']:6.2f} MPa"), Cell(f"{1e-6 * fr * mid['face_th']:6.2f} MPa")],
            note=f"top face, error {100 * mid['face_err']:+.3f} %"),
        Row("Mid-span core VM", [Cell(f"{1e-6 * fr * mid['core_fem']:6.3f} MPa"), Cell(f"{1e-6 * fr * mid['core_th']:6.3f} MPa")],
            note=f"core mid-height, error {100 * mid['core_err']:+.3f} %; x = {1e3 * mid['x']:.2f} mm"),
        Row("Von Mises", [Cell(f"<= {lo:.3g}"), Cell(f">= {hi:.3g} MPa")], colorbar="ylorrd", rule=True),
        Row("Colours", [Cell("log scale, MPa, fixed at 100 N", font="small")],
            note="faces dark red, core orange (YlOrRd as the stress\nfigure); not the default white-to-red deformation\n"
                 "colours: von Mises on a log scale, as the user asked"),
        Row("Drawing", [Cell(f"deformation x {AMP:g}")], note=f"true tip deflection {1e3 * meta['tip_fem']:.2f} mm at 100 N"),
        Row("Solve", [Cell(f"{meta['physics_s']:.1f} s", font="value")], rule=True,
            note="one static solve, CPU, physics only; static\nproblem, so no real-time factor\n" + machine),
    ]



def _beside_panel(cam, frac):
    """Look-at point moved so that the subject appears ``frac`` of the view distance right of the image centre (the panel covers the left)."""
    cam = cam.copy()
    cam.lookat = cam.lookat - frac * cam.distance * cam.basis()[2]
    return cam


def cameras():
    from src.rendering.scene_renderer import FreeCamera
    Hb = sb.C + 2 * sb.T
    main = _beside_panel(FreeCamera(lookat=(0.125, 0.025, Z0 + 0.5 * Hb - 0.008), distance=0.40, azimuth=116.0, elevation=-22.0, fovy=45.0), 0.20)
    close = _beside_panel(FreeCamera(lookat=(0.016, 0.0, Z0 + 0.5 * Hb - 0.002), distance=0.050, azimuth=98.0, elevation=-7.0, fovy=45.0), 0.22)
    return main, close


def schedule(t):
    """Camera blend (0 main, 1 close-up) and mesh-line opacity at video time ``t`` of the assembled video."""
    from src.rendering.camera_move import smooth
    c = smooth((t - T_MOVE[0]) / (T_MOVE[1] - T_MOVE[0]))
    a = smooth((t - T_MOVE[1]) / T_FADE) if t >= T_MOVE[1] else 0.0
    return c, a


def render_clips(case: Path) -> dict:
    from PIL import Image

    from src.rendering.camera_move import blend_camera
    from src.rendering.status_panel import DIM_RGB, StatusPanel
    from src.utils import machine_state as ms

    vp = _vp()
    r = vp.StateReader(case / "states")
    meta, st = r.index["meta"], r.static
    times = np.array(r.index["times"])
    pid = np.array(r.index["phase_ids"])
    xs, loads, fracs = r.array("x"), r.array("load"), r.array("frac")
    vm100 = 1e-6 * st["quad_vm100"]
    scene = BeamScene(st["rest"], st["quads"], meta)
    main_cam, close_cam = cameras()
    panel = StatusPanel("Sandwich cantilever: FEM vs sandwich theory")
    machine = ms.panel_text(ms.load(case))
    rows = lambda i: panel_rows(meta, machine, float(times[i]), PHASES[int(pid[i])], float(loads[i]), float(fracs[i]))  # noqa: E731

    col_titles = [("FEM", DIM_RGB), ("theory", DIM_RGB)]
    clips = case / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    n = len(times)
    i_move = int(round(T_MOVE[0] * FPS))
    t0 = time.time()
    stills = {0: "still_start.png", int(round(T_RAMP[1] * FPS)): "still_loaded_main.png", int(round(6.25 * FPS)): "still_move.png", n - 1: "still_closeup.png"}

    def pair(name):
        return (vp.ClipWriter(clips / f"{name}_clean.mp4", fps=FPS, preset="slow", crf=17),
                vp.ClipWriter(clips / f"{name}_detailed.mp4", fps=FPS, preset="slow", crf=17))

    for name, frames in (("main", range(n)), ("closeup", range(i_move, n))):
        wc, wd = pair(name)
        for i in frames:
            c, a = (0.0, 0.0) if name == "main" else schedule(times[i])
            cam = blend_camera(main_cam, close_cam, c)
            img = scene.frame(xs[i].astype(np.float64), float(fracs[i]), vm100, cam, a)
            det = panel.draw(img, rows(i), column_titles=col_titles)
            wc.write(img)
            wd.write(det)
            if name == "closeup" and i in stills or (name == "main" and i in stills and i < i_move):
                Image.fromarray(det).save(case / stills[i])
            if i % 60 == 0:
                print(f"  {name} {i}/{n}  {time.time() - t0:.0f} s", flush=True)
        wc.close()
        wd.close()
    out = dict(frames=n, fps=FPS, i_move=i_move, amp=AMP, render_s=time.time() - t0)
    (case / "render.json").write_text(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------------------------------------- step 3: assembly
def assemble(case: Path) -> dict:
    vp = _vp()
    clips = case / "clips"
    res = {}
    for kind in ("clean", "detailed"):
        cuts = [vp.Cut(str(clips / f"main_{kind}.mp4"), 0.0, T_MOVE[0]), vp.Cut(str(clips / f"closeup_{kind}.mp4"))]
        res[kind] = vp.assemble(cuts, case / f"video_{kind}.mp4", size=(W, H), fps=FPS)
        print(kind, res[kind]["frames"], res[kind]["seconds"])
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all", choices=["all", "states", "clips", "render", "assemble"],
                    help="states: step 1; clips: step 2; render: steps 2 and 3; assemble: step 3")
    ap.add_argument("--case", default=str(CASE))
    a = ap.parse_args(argv)
    case = Path(a.case)
    case.mkdir(parents=True, exist_ok=True)
    if a.stage in ("all", "states"):
        simulate(case)
    if a.stage in ("all", "clips", "render"):
        print(render_clips(case))
    if a.stage in ("all", "render", "assemble"):
        assemble(case)


if __name__ == "__main__":
    main()
