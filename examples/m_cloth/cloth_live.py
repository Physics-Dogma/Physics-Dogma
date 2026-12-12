"""Live window of the cloth example (``cloth.py --interactive``): the shared live loop of the examples (``_material_common.run_live``;
fast mode by default, T: real time / fast, Space: pause, Esc: close) on a thin adapter of :class:`src.cloth.scene.ClothScene`.

The drawing is that of the videos (``cloth_view.py``): the cloth with one flat colour per face from its face strain, the rail and its
post. While the run goes on there is no run percentile yet, so the heatmap uses a fixed red end (``cloth_view.LIVE_RED`` = 0.2 %,
about the 99th percentile of the saved 21 x 21 run), which the panel says.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(ROOT), str(HERE), str(HERE.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import cloth_view as cv  # noqa: E402

G = 9.80665


class LiveSim:
    """``step()`` advances one coupled step of the scene (the cloth step ``h``); ``build_frame()`` returns the PandaFrame of the current state
    (built on the physics worker thread: numpy only, no OpenGL)."""

    def __init__(self, scene, backend: str = "gl") -> None:
        self.scene = scene
        s = scene.s
        rc, ax = np.asarray(s.rail_c, float), np.array([0.0, 0.5 * s.rail_len, 0.0])
        self.drawing = cv.ClothDrawing(scene.mesh.tris, scene.mesh.X, np.array([rc - ax, rc + ax]), float(s.rail_r), s.table_lo,
                                       s.table_hi, backend=backend)
        self.dt = float(s.h)
        self.mass = float(np.sum(scene.cloth.m))
        self.message = ""
        self.failed = None
        self._patch_renderer()

    def _patch_renderer(self) -> None:
        """The window thread calls ``rend.set_frame(frame)``; route it through ``ClothDrawing.set_frame`` (smooth sheet normals, materials)."""
        d = self.drawing
        orig = d.rend.set_frame

        def set_frame(fr):
            x = getattr(fr, "cloth_x", None)
            if x is None:
                orig(fr)
            else:
                d.rend.set_frame = orig            # ClothDrawing.set_frame calls rend.set_frame itself
                try:
                    d.set_frame(fr, x)
                finally:
                    d.rend.set_frame = set_frame

        d.rend.set_frame = set_frame

    @property
    def t(self) -> float:
        return float(self.scene.t)

    @property
    def done(self) -> bool:
        return self.scene.t >= self.scene.s.t_end - 1e-9

    @property
    def phase(self) -> str:
        ph = self.scene.log.get("phase") or []
        return ph[-1] if ph else "Idle"

    def success(self) -> bool:
        return True

    def step(self) -> None:
        self.scene.step()

    def build_frame(self):
        sc = self.scene
        z = np.asarray(sc.robot.z, float)
        x = np.array(sc.cloth.x, float)
        fr = self.drawing.frame(z[:7], z[7], x, cv.LIVE_RED)
        fr.cloth_x = x
        fr.cloth_F = np.array(sc.F, float)
        fr.cloth_t = float(sc.t)
        fr.cloth_phase = self.phase
        return fr


def rows(live: LiveSim, frame) -> list:
    from cloth_clips import PHASE_PILL
    from src.rendering.status_panel import Cell, Row

    F = getattr(frame, "cloth_F", np.zeros((2, 3)))
    x = getattr(frame, "cloth_x", None)
    e = live.drawing.edge_strain_max(x) if x is not None else 0.0
    ph = getattr(frame, "cloth_phase", live.phase)
    Fp = np.abs(F[:, 0])
    return [Row("Simulated", [Cell("cotton handkerchief", font="small")], note="shell model, IPC contact, dynamic Panda"),
            Row("Action", [Cell(ph, badge=PHASE_PILL.get(ph, PHASE_PILL["Idle"]))], rule=True),
            Row("Time", [Cell(f"{getattr(frame, 'cloth_t', live.t):.2f} s")]),
            Row("Pinch force", [Cell(f"{Fp[0]:.1f} / {Fp[1]:.1f} N")], note="left / right pad", rule=True),
            Row("Load on pads", [Cell(f"{-float(F[:, 2].sum()):.3f} N")], note=f"vertical; cloth weight {live.mass * G:.4f} N"),
            Row("Edge strain", [Cell(f"{100 * e:.2f} %")], note="largest |l/l0 - 1|"),
            Row("Face strain", [Cell("0"), Cell(f">= {100 * cv.LIVE_RED:.2g} %")], colorbar="white_red",
                note="fixed red end (live window)", rule=True)]


def run_live(scene):
    import _material_common as mc
    from cloth_clips import main_camera

    live = LiveSim(scene)
    mc.make_renderer = lambda *a, **k: live.drawing.rend

    class Args:
        realtime = False          # fast mode by default; T switches to real time
        duration = None
        robot = "visual"

    return mc.run_live(live, Args(), camera=main_camera(), rows=rows)


if __name__ == "__main__":       # headless check: build the scene, take a few steps, build and render a frame (no window)
    sys.path.insert(0, str(HERE))
    import cloth as C

    s = C.SceneSettings()
    if len(sys.argv) > 1:             # e.g. ``python examples/m_cloth/cloth_live.py isaac``
        s.solver = sys.argv[1]
        s.h = 1.0 / 60.0 if s.solver == "isaac" else 1.0e-3 if s.solver in ("vbd", "mujoco") else 5.0e-3
    sc = C.make_scene(s)
    live = LiveSim(sc)
    for _ in range(3):
        live.step()
    fr = live.build_frame()
    live.drawing.rend.set_frame(fr)
    img = live.drawing.rend.render(640, 360, __import__("cloth_clips").main_camera())
    r = rows(live, fr)
    print(f"ok: t {live.t:.3f} s, phase {live.phase}, frame surfaces {len(fr.surfaces)}, image {img.shape}, rows {len(r)}")
