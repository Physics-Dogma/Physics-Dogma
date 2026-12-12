"""Live window of the hair example (``hair.py --interactive``): the shared live loop of the examples
(``_material_common.run_live``: T real time / fast, Space pause, Esc close) on an adapter of
:class:`~src.rod.hair_scene.HairScene`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))


class LiveSim:
    dt = 0.02          # one window frame: 20 steps of 1 ms

    def __init__(self, settings) -> None:
        from src.rod.hair_scene import HairScene

        self.sc = HairScene(settings)
        self.sc.plan()
        self.sc.settle()
        self.settings = settings
        self.message = ""
        self.failed = None
        self.red = 1e-6

    @property
    def t(self) -> float:
        return self.sc.t

    @property
    def done(self) -> bool:
        return self.sc.t >= self.settings.t_end - 1e-9 or self.failed is not None

    @property
    def phase(self) -> str:
        return self.sc.phase(self.sc.t)

    def success(self) -> bool:
        return self.failed is None

    def step(self) -> None:
        try:
            for _ in range(int(round(self.dt / self.settings.dt))):
                info = self.sc.step()
            self.sc.record_log(info)
        except Exception as e:  # noqa: BLE001
            self.failed = str(e)

    def build_frame(self):
        from src.rendering.scene_renderer import PandaFrame, SurfaceMesh
        from src.rod.video import tube_mesh

        import hair_clips as hc

        sc = self.sc
        surf = []
        strains = [sc.deformation(k) for k in range(len(sc.rods.rods))]
        self.red = max(self.red, float(np.percentile(np.concatenate(strains), 99)))
        for k, st in enumerate(strains):
            V, F, S = tube_mesh(sc.rods.x_of(k), hc.R_MAIN, st / self.red, sides=6)
            surf.append(SurfaceMesh(V, F, scalar=S, scalar_max=1.0, rgb=(1.0, 1.0, 1.0), smooth=True))
        R, p = sc.clamp_pose()
        P, T = hc._box(p, R, 0.5 * np.asarray(sc.s.clamp_size))
        surf.append(SurfaceMesh(P, T, rgb=hc.CLAMP_RGB, smooth=False))
        z = sc.robot.z
        return PandaFrame(q_arm=z[:7], nodes_left=np.zeros((0, 3)), nodes_right=np.zeros((0, 3)), umag_left=np.zeros(0),
                          umag_right=np.zeros(0), object_center=np.zeros(3), object_R=np.eye(3), object_size=np.full(3, 0.01),
                          finger_opening=float(z[7]), draw_object=False, surfaces=surf)


def rows(live: LiveSim, frame) -> list:
    from src.rendering.status_panel import DIM_RGB, Cell, Row

    L = live.sc.log
    n_rr = L["n_rr"][-1] if L["n_rr"] else 0
    return [Row("Simulated", [Cell(f"Panda swings a {live.settings.variant} hair tress", font="label")],
                note=f"{live.settings.n_fibres} fibres"),
            Row("Time", [Cell(f"{live.t:.2f} s"), Cell(live.phase, DIM_RGB, font="small")], rule=True),
            Row("Fibre contacts", [Cell(str(n_rr))]),
            Row("Bending strain", [Cell("0"), Cell(f">= {100 * live.red:.3f} %")], colorbar="white_redff")]


def run_live(settings):
    import _material_common as mc
    import hair_clips as hc

    live = LiveSim(settings)
    mc.make_renderer = hc.make_renderer
    cam = hc.main_camera()

    class Args:
        realtime = False
        duration = None
        robot = "visual"

    return mc.run_live(live, Args(), camera=cam, rows=rows)
