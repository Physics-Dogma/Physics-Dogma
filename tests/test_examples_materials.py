"""Fast checks of the MPM and LBM examples: a few control steps headless (skipped without the native module)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from src import native

pytestmark = pytest.mark.skipif(not native.AVAILABLE, reason="native module not built (python scripts/build/build_native.py)")

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture(autouse=True)
def _examples_on_path(monkeypatch):
    for d in [EXAMPLES] + [p for p in EXAMPLES.iterdir() if (p / f"{p.name}.py").exists()]:
        monkeypatch.syspath_prepend(str(d))


def test_container_pose_round_trip():
    from src.grasp.material_scene import Container, rot_axis

    for grasp in ("side", "top"):
        C = Container(grasp=grasp)
        R = rot_axis([0.3, -0.5, 0.8], 0.7)
        c = np.array([0.4, 0.1, 0.05])
        p, Rg = C.pad_pose(c, R)
        c2, R2 = C.pose_from_pads(p, Rg)
        assert np.allclose(c2, c) and np.allclose(R2, R)
    assert Container(inner=(0.05, 0.04, 0.05), wall=0.004).outer_width == pytest.approx(0.048)


def test_mpm_pour_carries_its_weight():
    from src.grasp.granular_scene import GranularSettings, GranularSim

    sim = GranularSim(GranularSettings(threads=4, idle_s=0.05))
    for _ in range(12):
        sim.step()
    assert sim.phase == "lift"
    held = sim.log["held_mass"][-1]
    assert held == pytest.approx(sim.mass, rel=1e-6)      # all the sand is in the cup
    assert sim.load() == pytest.approx(9.81 * held, rel=0.15)  # load on the gripper ≈ its weight (lift accelerates)
    fr = sim.build_frame()
    # sand drawn as several grains per MPM particle (display only) and the glass cup
    assert sim.grains is not None and len(fr.particles[0]) == len(sim.grains) > sim.n_particles
    assert len(fr.fluids) == 1


def test_granular_defaults_by_backend():
    from src.grasp.granular_scene import DEFAULT_DX, E_SCALE, GranularSettings, GranularSim
    from src.mpm import SAND

    assert DEFAULT_DX["warp"]["sand"] <= 2e-3 and DEFAULT_DX["cpu"]["sand"] > DEFAULT_DX["warp"]["sand"]
    sim = GranularSim(GranularSettings(backend="cpu", threads=4, grains=False))
    assert sim.dx == DEFAULT_DX["cpu"]["sand"] and sim.E == pytest.approx(SAND.E * E_SCALE)
    assert sim.grains is None and len(sim.build_frame().particles[0]) == sim.n_particles
    # the pour: a quick tilt, then a slow tilt at a constant rate (linear segment of the track)
    names = [n for _, n in sim._phase_end]
    assert names.index("tilt") < names.index("pour") < names.index("empty")
    assert sim.track.keys[names.index("pour")].ease == "linear"
    # no lattice: the particles in the cup are not on a regular grid
    z = np.sort(sim.mpm.positions[:, 2])
    assert len(np.unique(np.round(z, 6))) > 0.5 * len(z)


def test_mpm_grab_scene_steps():
    from src.grasp.granular_scene import GranularSettings, GranularSim

    sim = GranularSim(GranularSettings(scene="grab", threads=4, idle_s=0.02))
    for _ in range(5):
        sim.step()
    assert sim.phase == "approach" and np.isfinite(sim.grip_force())


@pytest.mark.parametrize("frame", ["world", "cup"])
def test_liquid_carry_force_at_rest(frame):
    from src.grasp.liquid_scene import LiquidCarrySim, LiquidSettings

    sim = LiquidCarrySim(LiquidSettings(frame=frame, threads=4))
    for _ in range(5):
        sim.step()
    assert sim.phase == "idle"
    # still water: the force on the cup is its weight
    assert sim.force[2] == pytest.approx(-sim.weight, rel=0.02)
    assert abs(sim.force[0]) < 1e-3 * sim.weight and abs(sim.log["mass_rel"][-1]) < 1e-5
    assert sim.in_cup == pytest.approx(sim.mass, rel=0.02)
    fr = sim.build_frame()
    names = ["Water", "Cup", "Basin"] if frame == "world" else ["Water", "Cup"]
    assert [f.name for f in fr.fluids] == names and len(fr.fluids[0].surface()[1]) > 0
    # drawing: clear water on a 2x refined field, inside the cup's walls (no water drawn through them)
    water = fr.fluids[0]
    assert water.look == "water" and water.upsample == 2 and water.speed is None
    c, R = sim.container.pose_from_pads(*sim.robot.mid_frame())
    local = (water.surface()[0] - c) @ R  # cup frame: walls at +-(inner / 2 + wall) in x, y
    half_out = 0.5 * np.asarray(sim.container.inner[:2]) + sim.container.wall
    assert np.all(np.abs(local[:, :2]) <= half_out + 1e-6) and local[:, 2].min() > -sim.container.wall - 1e-6
    # the force arrow starts outside the cup
    o = (np.asarray(fr.arrows[0][0]) - c) @ R
    assert np.any(np.abs(o[:2]) > half_out + 0.02)
    import fluid

    labels = [r.label for r in fluid.rows(sim, fr)]
    assert "Speed |v|" not in labels  # no colour bar without the speed colouring
    sim.color = "speed"
    fr = sim.build_frame()
    assert fr.fluids[0].look == "tint" and fr.fluids[0].surface()[3] is not None
    assert "Speed |v|" in [r.label for r in fluid.rows(sim, fr)]
    assert sim.build_frame(arrows=False).arrows == []


@pytest.mark.parametrize("backend", ["cpu", "warp"])
@pytest.mark.parametrize("name", ["mpm", "fluid"])
def test_example_headless_runs(name, backend, tmp_path):
    from src.native import backends

    if not backends.backend_available(backend):
        pytest.skip(f"{backend} backend not available")
    mod = __import__(name)
    out = mod.main(["--t-max", "0.05", "--threads", "4", "--backend", backend, "--out", str(tmp_path)])
    assert out["control_steps"] == 5 and out["physics_rtf"] > 0
    s = json.loads((tmp_path / "summary.json").read_text())
    assert s["example"] == name and s["backend"] == backend
    assert (tmp_path / "log.npz").exists() and (tmp_path / "forces.png").exists()
    sys.modules.pop(name, None)
