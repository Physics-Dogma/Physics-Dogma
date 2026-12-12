"""Video pipeline of the Bluevua purifier example (CLAUDE.md "Video pipeline"): states -> clips -> video_clean.mp4 and video_detailed.mp4.

Step 1 is the run itself (``bluevua.py --video`` or ``--states``: both lattices, the arm, the line and the droplets of every control step,
24 frames per second of simulated time, so the video plays in real time). Steps 2 and 3, from the saved states and without physics
(``PurifierSim.build_frame(state=...)``):

    python examples/b_bluevua/bluevua_clips.py                      # all cases with states: clips, then both videos
    python examples/b_bluevua/bluevua_clips.py --case fill_3mm      # one case
    python examples/b_bluevua/bluevua_clips.py --assemble-only      # only cut the videos from the clips

``video_clean.mp4``: the simulator view only (no text). ``video_detailed.mp4``: the same frames with the status panel on the left (what is
simulated, phase, time, flow, carafe and tank volumes, simulation speed). The camera is fixed (no deformable solid, no
close-up).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (str(HERE.parent), str(HERE.parents[1]), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import _material_clips as mc  # noqa: E402
import _material_common as common  # noqa: E402
import bluevua  # noqa: E402
from src.rendering.status_panel import DIM_RGB, Cell, Row  # noqa: E402


def scalars(sim) -> dict:
    """Step 1: the numbers of the panel for the current state (floats; ``phase`` is the phase name)."""
    L = sim.log
    return {"t": sim.t, "phase": sim.phase, "Q_src": 60e3 * float(L["Q_src"][-1]), "Q_sink": 60e3 * float(L["Q_sink"][-1]),
            "V_carafe": 1e6 * float(L["V_carafe"][-1]), "level_carafe": 1e3 * float(L["level_carafe"][-1]),
            "V_tank": 1e6 * float(L["V_tank"][-1]), "level_tank": 1e3 * float(L["level_tank"][-1]),
            "mass_rel_pct": 100.0 * float(L["mass_total_rel"][-1])}


def load_sim(meta):
    """The sim of the saved run, for its static data (CAD, line, lattice geometry); it is never stepped."""
    return bluevua.make_sim(bluevua.build_parser().parse_args(meta["argv"]))


def cam_fn_of(sim):
    cam = common.beside_panel(bluevua.camera(sim))
    return lambda i, t: cam


def _dynamic(meta) -> bool:
    """The run used the dynamic arm (``--arm dynamic`` in its saved command line)."""
    argv = list(meta.get("argv", []))
    return "--arm" in argv and argv[argv.index("--arm") + 1] == "dynamic" if "--arm" in argv[:-1] else False


def rows(i, ctx) -> list:
    meta, sim = ctx["meta"], ctx["sim"]
    v = mc.scalars_of(ctx)
    ph = mc.phase_of(ctx, i)
    d = sim.describe()
    out = [Row("Time", [Cell(f"{v['t']:.1f} s")]),
           Row("Action", [Cell(ph.capitalize(), badge=bluevua.BADGES.get(ph, bluevua.BADGES["idle"]))]),
           Row("Simulated", [Cell("Panda presses start, purifier fills a carafe")],
               note="RO purifier (Bluevua ROPOT) as CAD, " + ("Franka Panda, torque-controlled\n(Featherstone, Franka limits, rigid contact)"
                                                                if _dynamic(meta) else "rigid Franka Panda") + ", water 20 °C", rule=True),
           Row("Flow", [Cell(f"{v['Q_src']:.2f} L/min"), Cell(f"tank {v['Q_sink']:.2f}", DIM_RGB, font="small")], note="carafe inlet, pump outlet"),
           Row("Carafe", [Cell(f"{v['V_carafe']:.0f} ml"), Cell(f"level {v['level_carafe']:.0f} mm", DIM_RGB, font="small")],
               note=f"MAX {sim.settings.max_ml:.0f} ml at {1e3 * sim.level_max:.0f} mm"),
           Row("Tank", [Cell(f"{v['V_tank']:.0f} ml"), Cell(f"level {v['level_tank']:.0f} mm", DIM_RGB, font="small")]),
           Row("Model", [Cell("LBM D3Q19, free surface")],
               note=f"dx {1e3 * sim.settings.dx:g} mm (tank {1e3 * sim.settings.dx_tank:g}) · {d['cells_total']} cells\ncarafe {'×'.join(map(str, d['cells_carafe']))}, "
                    f"tank {'×'.join(map(str, d['cells_tank']))}", rule=True),
           Row("Backend", [Cell(d["backend_label"])]),
           Row("Mass change", [Cell(f"{v['mass_rel_pct']:+.3f} %")], note="tank + carafe + line")]
    return out + mc.speed_rows(meta)


def main() -> None:
    mc.cli(__doc__.splitlines()[0], HERE, load_sim, rows, cam_fn_of, bluevua.make_renderer)


if __name__ == "__main__":
    main()
