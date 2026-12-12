"""Live window of space ping-pong (``space_pingpong.py --interactive``): the shared live loop of the examples (``_material_common.run_live``,
T: real time / fast, Space: pause, Esc: close) on a thin adapter of :class:`~src.grasp.space_pingpong_scene.SpacePingPong`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))


class LiveSim:
    """``step()`` advances one frame (1/60 s); ``build_frame()`` returns the PandaFrame of the current state."""

    dt = 1.0 / 60.0

    def __init__(self, settings) -> None:
        from src.grasp.space_pingpong_scene import SpacePingPong

        import space_pingpong_clips as sc

        self.sim = SpacePingPong(settings)
        self.sc = sc
        self.geo = sc.Geometry({"paddle_offset": settings.paddle_offset, "paddle_radius": settings.paddle_radius, "home": list(settings.home),
                                "z_wall": self.sim.z_wall})
        self.settings = settings
        self.message = ""

    @property
    def t(self) -> float:
        return self.sim.t

    @property
    def done(self) -> bool:
        return self.sim.t >= self.settings.t_end - 1e-9 or self.sim.failed is not None

    @property
    def phase(self) -> str:
        return "lost" if self.sim.failed else "bouncing"

    @property
    def failed(self):
        return self.sim.failed

    def success(self) -> bool:
        return self.sim.failed is None

    def step(self) -> None:
        self.sim.step(self.dt)

    def build_frame(self):
        from src.rendering.particles import ParticleSet
        from src.rendering.scene_renderer import PandaFrame

        q = self.sim.traj.eval(self.sim.t)[0]
        ball = ParticleSet(np.asarray([self.sim.x], np.float32), radius=self.sim.R, rgb=self.sc.BALL_RGB, specular=0.4, shininess=40.0, name="Ball")
        return PandaFrame(q_arm=q, nodes_left=np.zeros((0, 3)), nodes_right=np.zeros((0, 3)), umag_left=np.zeros(0), umag_right=np.zeros(0),
                          object_center=np.zeros(3), object_R=np.eye(3), object_size=np.full(3, 0.01), finger_opening=0.008, draw_object=False,
                          particles=[ball], surfaces=self.geo.paddle_surfaces(q) + self.geo.wall_surface())


def rows(live: LiveSim, frame) -> list:
    from src.rendering.status_panel import DIM_RGB, Cell, Row

    s, env = live.sim, live.sim.env
    D, L, Re = s.aero_now()
    rise = s.apexes[-1][2] if s.apexes else None
    return [Row("Environment", [Cell(env.label)], note=f"g {env.g:.2f} m/s^2, air " + ("vacuum" if env.vacuum else f"{env.rho:.4f} kg/m^3")),
            Row("Time", [Cell(f"{s.t:.2f} s")], rule=True),
            Row("Ball", [Cell(f"{np.linalg.norm(s.v):.2f} m/s"), Cell(f"drag {1e3 * D:.2f} mN", DIM_RGB, font="small")],
                note=f"{env.T_ball - 273.15:.0f} C, gas {s.ball.p_gas / 1e3:.1f} kPa"),
            Row("Hits", [Cell(str(sum(1 for i in s.impacts if i.surface == 'paddle')))],
                note="apex " + (f"{1e3 * rise:.0f} mm" if rise else "-") + (f", e {s.e_est:.3f}" if s.impacts else ""))]


def run_live(settings):
    import _material_common as mc
    import space_pingpong_clips as sc

    live = LiveSim(settings)
    mc.make_renderer = lambda: sc.make_renderer(settings.env)
    cam = sc.main_camera()

    class Args:
        realtime = True
        duration = None
        robot = "visual"

    return mc.run_live(live, Args(), camera=cam, rows=rows)
