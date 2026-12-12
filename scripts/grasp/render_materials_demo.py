"""Renderer check of the granular and liquid materials with synthetic data (no physics engine).

Scene: the Panda over the table, a sand pile and a gravel pile (particle spheres,
:class:`~src.rendering.particles.ParticleSet`) and a sloshing water block (the 0.5 iso-surface of an
analytic fill-fraction field, :class:`~src.rendering.iso_surface.FluidSurface`; a standing wave in a
tank, coloured by the speed of the linear wave theory in figure style).

    python scripts/grasp/render_materials_demo.py                       # PNGs, both backends
    python scripts/grasp/render_materials_demo.py --bench               # frame times, 100k / 1M particles, 128^3 field
    python scripts/grasp/render_materials_demo.py --interactive 8       # live window (OpenGL), closes after 8 s

PNGs go to ``results/studies/render_materials/`` (``--out``).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.rendering.iso_surface import FluidSurface  # noqa: E402
from src.rendering.material_rows import fluid_rows, particle_rows  # noqa: E402
from src.rendering.particles import ParticleSet  # noqa: E402
from src.rendering.scene_renderer import (FreeCamera, PandaFrame, PandaSceneLayout, PandaSceneRenderer,  # noqa: E402
                                          SurfaceMesh)
from src.rendering.status_panel import Cell, Row, StatusPanel  # noqa: E402
from src.robot.panda import Q_READY  # noqa: E402

OUT = ROOT / "results" / "studies" / "render_materials"
SAND_C = np.array([0.42, -0.16, 0.0])   # pile centres on the table top (z = 0)
GRAVEL_C = np.array([0.30, -0.05, 0.0])
TANK_C = np.array([0.46, 0.15, 0.0])    # water tank (centre of its floor)
TANK = np.array([0.14, 0.10, 0.07])     # inner size [m]
BASE_T = 0.004                          # tank floor plate thickness [m]


def pile(center, R: float, h: float, n: int, rng, *, settle: float = 0.0):
    """About ``n`` particle centres filling a cone (base radius R, height h) on z = 0, jittered
    lattice; returns (positions, radius). ``settle`` in [0, 1] flattens the cone (a slump)."""
    hh = h * (1.0 - 0.6 * settle)
    RR = R * np.sqrt(h / hh)  # same volume
    V = np.pi * RR ** 2 * hh / 3.0
    d = (V / n) ** (1.0 / 3.0)
    g = np.arange(-RR, RR + d, d)
    X, Y, Z = np.meshgrid(g, g, np.arange(0.5 * d, hh, d), indexing="ij")
    P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    P = P[np.hypot(P[:, 0], P[:, 1]) <= RR * (1.0 - P[:, 2] / hh)]
    P = P + rng.normal(0.0, 0.12 * d, P.shape)
    P[:, 2] = np.maximum(P[:, 2], 0.5 * d)
    return P + np.asarray(center, float), 0.5 * d


def slosh_field(t: float, n: int = 64, *, amp: float = 0.012):
    """Fill fraction (cell-centred, n x n·Ly/Lx x n·Lz/Lx) of a standing wave of the first sloshing
    mode in the tank at time ``t`` and the speed of linear wave theory; returns (fill, speed, origin,
    spacing, still-water volume)."""
    Lx, Ly, Lz = TANK
    dx = Lx / n
    ny, nz = int(round(Ly / dx)), int(round(Lz / dx))
    x = (np.arange(n) + 0.5) * dx
    y = (np.arange(ny) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dx
    h0, g = 0.6 * Lz, 9.81
    k = np.pi / Lx
    w = np.sqrt(g * k * np.tanh(k * h0))
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    eta = amp * np.cos(k * X) * np.cos(w * t) * (1.0 + 0.15 * np.cos(np.pi * Y / Ly))
    fill = np.clip((h0 + eta - Z) / dx + 0.5, 0.0, 1.0).astype(np.float32)
    # potential flow phi = (amp w / k) cos(kx) cosh(kz)/sinh(k h0) sin(wt)
    c = amp * w / np.sinh(k * h0) * np.sin(w * t)
    u = -c * np.sin(k * X) * np.cosh(k * Z)
    v = c * np.cos(k * X) * np.sinh(k * Z)
    speed = np.hypot(u, v).astype(np.float32)
    origin = TANK_C + np.array([-0.5 * Lx + 0.5 * dx, -0.5 * Ly + 0.5 * dx, BASE_T + 0.5 * dx])
    return fill, speed, origin, dx, Lx * (ny * dx) * h0


def tank_base() -> SurfaceMesh:
    """The tank's floor plate (the water stands on it, z = 0 … BASE_T)."""
    from src.rendering import meshes as M

    m = M.box(TANK_C + np.array([0.0, 0.0, 0.5 * BASE_T]), (TANK[0] + 0.01, TANK[1] + 0.01, BASE_T))
    return SurfaceMesh(m.vertices, m.faces, rgb=(0.25, 0.27, 0.30), smooth=False)


class SyntheticMaterials:
    """A stand-in "sim" for the live window: the piles slump, the water sloshes (``step``, ``t``,
    ``dt``, ``done``, ``phase``, ``success`` as :class:`~src.grasp.panda_demo.LiveLoop` needs)."""

    def __init__(self, n_sand: int = 60_000, n_gravel: int = 2_000, grid: int = 64, duration: float = 1e9) -> None:
        self.rng = np.random.default_rng(1)
        self.n_sand, self.n_gravel, self.grid = n_sand, n_gravel, grid
        self.t, self.dt, self.duration = 0.0, 1.0 / 60.0, duration
        self.phase = "slosh"
        rng = np.random.default_rng(1)
        self.sand0, self.sand_r = pile(SAND_C, 0.055, 0.045, self.n_sand, rng)
        self.grav0, r = pile(GRAVEL_C, 0.05, 0.035, self.n_gravel, rng)
        self.grav_r = r * rng.uniform(0.8, 1.1, len(self.grav0))  # per-particle radii
        self._piles(0.0)

    def _piles(self, settle: float) -> None:
        """Slumped piles: heights scaled down by up to 60 %, footprints widened at constant volume."""
        a = 1.0 - 0.6 * settle
        for name, P0, c in (("sand_p", self.sand0, SAND_C), ("grav_p", self.grav0, GRAVEL_C)):
            P = P0 - c
            P[:, :2] /= np.sqrt(a)
            P[:, 2] *= a
            setattr(self, name, P + c)

    @property
    def done(self) -> bool:
        return self.t >= self.duration

    def success(self) -> bool:
        return True

    def step(self) -> None:
        self.t += self.dt
        self._piles(0.5 - 0.5 * np.cos(0.5 * self.t))

    def frame(self, *, scalar: bool = False) -> PandaFrame:
        fill, speed, origin, dx, self.v0 = slosh_field(self.t, self.grid)
        sand = ParticleSet.sand(self.sand_p, radius=self.sand_r)
        if scalar:  # e.g. an MPM speed: here the height above the table
            sand.scalar, sand.scalar_max, sand.colormap = self.sand_p[:, 2], 0.045, "viridis"
        gravel = ParticleSet.gravel(self.grav_p, radius=self.grav_r)
        water = FluidSurface(fill, origin=origin, spacing=dx, speed=speed, speed_max=0.2)
        return PandaFrame(q_arm=Q_READY.copy(), nodes_left=np.zeros((0, 3)), nodes_right=np.zeros((0, 3)),
                          umag_left=np.zeros(0), umag_right=np.zeros(0), object_center=np.zeros(3),
                          object_R=np.eye(3), object_size=np.full(3, 0.01), finger_opening=0.03,
                          surfaces=[tank_base()], draw_object=False, particles=[sand, gravel], fluids=[water])

    def rows(self, fr: PandaFrame) -> list[Row]:
        sand, gravel = fr.particles
        return ([Row("Time", [Cell(f"{self.t:.2f} s")])] + particle_rows(sand) + particle_rows(gravel, rule=False)
                + fluid_rows(fr.fluids[0], reference_volume=self.v0, density=1000.0, speed_label="Speed |v|"))


def camera() -> FreeCamera:
    return FreeCamera(lookat=np.array([0.38, 0.0, 0.10]), distance=0.85, azimuth=-150.0, elevation=-26.0)


def make_renderer(backend: str) -> PandaSceneRenderer:
    return PandaSceneRenderer(None, PandaSceneLayout(pedestal_height=0.0, colormap="white_red"), panda_fingers=True,
                              backend=backend)


def stills(out: Path, backends: list[str], size=(1600, 900)) -> None:
    from PIL import Image

    out.mkdir(parents=True, exist_ok=True)
    sim = SyntheticMaterials()
    sim.t = 0.35
    panel = StatusPanel("Materials renderer check")
    for be in backends:
        rend = make_renderer(be)
        for style, scalar in (("figure", True), ("camera", False)):
            fr = sim.frame(scalar=scalar)
            t0 = time.perf_counter()
            rend.set_frame(fr)
            img = rend.render(*size, camera(), style=style)
            dt = time.perf_counter() - t0
            if style == "figure":
                img = panel.draw(img, sim.rows(fr))
            p = out / f"materials_{be}_{style}.png"
            Image.fromarray(img).save(p)
            print(f"[{be}] {style}: {p}  ({1e3 * dt:.0f} ms incl. first-use compile)")
        # close-up of the water and the sand
        fr = sim.frame()
        rend.set_frame(fr)
        img = rend.render(*size, FreeCamera(lookat=np.array([0.44, 0.0, 0.03]), distance=0.30, azimuth=-120.0,
                                            elevation=-22.0))
        p = out / f"materials_{be}_closeup.png"
        Image.fromarray(img).save(p)
        print(f"[{be}] close-up: {p}")


def bench(backends: list[str], size=(1920, 1080), reps: int = 10) -> None:
    rng = np.random.default_rng(0)
    for n in (100_000, 1_000_000):
        P, r = pile(SAND_C, 0.07, 0.05, n, rng)
        P2 = P + 1e-5
        print(f"particles: {len(P)} (r = {1e3 * r:.2f} mm)")
        for be in backends:
            rend = make_renderer(be)
            fr = SyntheticMaterials(n_sand=10, n_gravel=10).frame()
            fr.fluids, fr.surfaces = [], []
            fr.particles = [ParticleSet.sand(P, radius=r)]
            for k in range(reps + 2):
                if k == 2:
                    t0 = time.perf_counter()
                fr.particles[0].positions = P2 if k % 2 else P  # new data every frame (upload)
                rend.set_frame(fr)
                rend.render(*size, camera(), to_numpy=True)
            dt = (time.perf_counter() - t0) / reps
            print(f"  [{be}] {size[0]}x{size[1]} frame incl. upload + shadow + read-back: {1e3 * dt:.1f} ms")
    # fluid: 128^3 field
    n = 128
    i = (np.arange(n) + 0.5) / n
    X, Y, Z = np.meshgrid(i, i, i, indexing="ij")
    for be in backends:
        rend = make_renderer(be)
        fr = SyntheticMaterials(n_sand=10, n_gravel=10).frame()
        fr.particles, fr.surfaces = [], []
        t_mc = t_all = 0.0
        for k in range(reps + 2):
            eta = 0.1 * np.cos(np.pi * X) * np.cos(0.3 * k) + 0.03 * np.sin(6 * Y + k)
            fill = np.clip((0.5 + eta - Z) * n + 0.5, 0, 1).astype(np.float32)
            t0 = time.perf_counter()
            fl = FluidSurface(fill, origin=TANK_C - np.array([0.06, 0.06, 0.0]), spacing=0.12 / n,
                              speed=np.abs(eta).astype(np.float32), speed_max=0.1)
            fr.fluids = [fl]
            t1 = time.perf_counter()
            fl.surface()
            t2 = time.perf_counter()
            rend.set_frame(fr)
            rend.render(*size, camera(), to_numpy=True)
            t3 = time.perf_counter()
            if k >= 2:
                t_mc += t2 - t1
                t_all += t3 - t0
        V, F, _, _ = fl.surface()
        print(f"  [{be}] 128^3 fill field: marching cubes {1e3 * t_mc / reps:.1f} ms ({len(F)} triangles), "
              f"frame total {1e3 * t_all / reps:.1f} ms")


def interactive(seconds: float, size=(1280, 720), *, vsync: bool = True) -> None:
    from src.grasp.panda_demo import run_interactive_gl
    from src.rendering.status_panel import StatusPanel

    sim = SyntheticMaterials()
    rend = make_renderer("gl")
    holder = {}

    def frame_fn(s):
        holder["fr"] = s.frame()
        return holder["fr"]

    args = argparse.Namespace(robot="visual", duration=None, realtime=True)
    live = run_interactive_gl(sim, rend, args, {}, size=size, max_seconds=seconds, view=camera(), vsync=vsync,
                              title="Materials renderer check",
                              live_kw=dict(frame_fn=frame_fn, rows_fn=lambda s: s.rows(holder["fr"]),
                                           panel=StatusPanel("Materials renderer check")))
    print(f"[interactive] {live.frames} frames in {seconds:.0f} s; last frame: build "
          f"{1e3 * live.timing.get('frame', float('nan')):.1f} ms, set_frame + render "
          f"{1e3 * live.timing.get('render', float('nan')):.1f} ms, "
          f"present {1e3 * live.timing.get('present', float('nan')):.1f} ms")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", default="both", choices=["gl", "taichi", "both"])
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--bench", action="store_true", help="frame times instead of the PNGs")
    p.add_argument("--interactive", type=float, default=None, metavar="SECONDS",
                   help="open the live window (OpenGL) for SECONDS, then close it")
    p.add_argument("--no-vsync", action="store_true", help="live window without vsync (frame-rate checks)")
    a = p.parse_args(argv)
    backends = ["gl", "taichi"] if a.backend == "both" else [a.backend]
    if a.interactive is not None:
        interactive(a.interactive, vsync=not a.no_vsync)
    elif a.bench:
        bench(backends)
    else:
        stills(a.out, backends)


if __name__ == "__main__":
    main()
