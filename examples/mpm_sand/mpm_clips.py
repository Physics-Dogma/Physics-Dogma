"""Video pipeline of the MPM example (CLAUDE.md "Video pipeline"): states -> clips -> video_clean.mp4 and video_detailed.mp4.

Step 1 is the run itself (``mpm.py --video`` or ``--states``: the particles, the arm and the forces of every third control step, real time
at 33.33 frames per second). Steps 2 and 3, from the saved states and without physics (grains and cup drawn by
``GranularSim.build_frame(state=...)``):

    python examples/mpm_sand/mpm_clips.py                         # all cases with states: clips, then both videos
    python examples/mpm_sand/mpm_clips.py --case pour_sand        # one case
    python examples/mpm_sand/mpm_clips.py --assemble-only         # only cut the videos from the clips

``video_clean.mp4``: the simulator view only (no text). ``video_detailed.mp4``: the same frames with the status panel on the left (what is
simulated, phase, time, key quantities, simulation speed). The camera is fixed (no deformable solid, no close-up).
Everything is shown in real time (1 s of video = 1 s simulated).
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (str(HERE.parent), str(HERE.parents[1])):
    if p not in sys.path:
        sys.path.insert(0, p)

import _material_clips as mc  # noqa: E402
import _material_common as common  # noqa: E402
import mpm  # noqa: E402
from src.rendering.status_panel import DIM_RGB, Cell, Row  # noqa: E402

G = 9.81
SCENE_TEXT = {"pour": "Panda tips a glass of sand, a heap forms", "grab": "Panda fingers push into a sand pile"}


def scalars(sim) -> dict:
    """Step 1: the numbers of the panel for the current state (floats; ``phase`` is the phase name)."""
    L = sim.log
    return {"t": sim.t, "phase": sim.phase, "held_g": 1e3 * float(L["held_mass"][-1]), "load": float(L["load"][-1]),
            "grip": 0.5 * float(L["grip_left"][-1] + L["grip_right"][-1]), "gap_mm": 1e3 * float(sim.gap)}


def load_sim(meta):
    """The sim of the saved run, for its static data (grains, cup); it is never stepped."""
    return mpm.make_sim(mpm.build_parser().parse_args(meta["argv"]))


def cam_fn_of(sim):
    cam = common.beside_panel(mpm.camera(sim))
    return lambda i, t: cam


def rows(i, ctx) -> list:
    meta, sim = ctx["meta"], ctx["sim"]
    v = mc.scalars_of(ctx)
    action, rgb = common.action_badge(mc.phase_of(ctx, i))
    d = sim.describe()
    pour = sim.settings.scene == "pour"
    out = [Row("Time", [Cell(f"{v['t']:.2f} s")]),
           Row("Action", [Cell(action, badge=rgb)]),
           Row("Simulated", [Cell(SCENE_TEXT[sim.settings.scene])], note="rigid Franka Panda, glass cup (kinematic boxes)", rule=True),
           Row("Material", [Cell(f"{d['material']} · φ {d['friction_angle_deg']:g}° · ρ {d['density']:g} kg/m³")]),
           Row("Model", [Cell("MLS-MPM, Drucker-Prager")], note=f"E {d['E'] / 1e6:.3g} MPa (preset {d['E_preset'] / 1e6:.3g}) · dx {1e3 * d['dx']:g} mm"),
           Row("Backend", [Cell(d["backend_label"])]),
           Row(d["material"].capitalize(), [Cell(f"{sim.n_particles:,} MPM particles".replace(",", " ")),
                                            Cell(f"{d['grains_drawn']:,} grains drawn".replace(",", " "), DIM_RGB, font="small")], rule=True),
           Row("Mass", [Cell(f"{1e3 * sim.mass:.3g} g")])]
    if pour:
        out += [Row("Sand in cup", [Cell(f"{v['held_g']:.1f} g"), Cell(f"weight {G * 1e-3 * v['held_g']:.3f} N", DIM_RGB, font="small")], rule=True),
                Row("Load on gripper", [Cell(f"{v['load']:.3f} N"), Cell("vertical, from the MPM grid", DIM_RGB, font="small")])]
    else:
        out += [Row("Grip force", [Cell(f"{v['grip']:.2f} N"), Cell(f"target {sim.settings.grip_force:.2f} N", DIM_RGB, font="small")], rule=True),
                Row("Jaw gap", [Cell(f"{v['gap_mm']:.1f} mm")]),
                Row("Between fingers", [Cell(f"{v['held_g']:.1f} g")]),
                Row("Load on fingers", [Cell(f"{v['load']:.3f} N"), Cell("vertical", DIM_RGB, font="small")])]
    return out + mc.speed_rows(meta)


def main() -> None:
    mc.cli(__doc__.splitlines()[0], HERE, load_sim, rows, cam_fn_of, common.make_renderer)


if __name__ == "__main__":
    main()
