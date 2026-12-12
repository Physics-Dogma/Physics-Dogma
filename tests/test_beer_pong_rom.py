"""Reduced model of the shell ping-pong ball (src/shell/ball_rom.py, 2026-11-12): consistency checks and its accuracy against the
full shell FEM on the throw's impact state (held out of the training)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
FIT = json.loads((ROOT / "examples" / "c_beer_pong" / "ball_fit.json").read_text())
MODEL = ROOT / "examples" / "c_beer_pong" / "ball_rom_model.npz"

pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="ball_rom_model.npz not built (examples/c_beer_pong/ball_rom_build.py)")


def test_rom_consistency_checks():
    """Element kernel, inertia integrals, compiled path against the NumPy reference, mirror half set, close-up snapshots."""
    r = subprocess.run([sys.executable, str(ROOT / "examples" / "c_beer_pong" / "ball_rom_check.py")], capture_output=True, text=True,
                       timeout=900)
    assert r.returncode == 0, r.stdout + r.stderr
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("[")]
    assert lines and all(ln.startswith("[ok]") for ln in lines), r.stdout


def test_rom_matches_full_shell_on_the_throw():
    from src.grasp.shell_ball import ShellBall

    imp = FIT["impact"]
    ball = ShellBall(FIT["sigma_y_Pa"], backend="cpp")
    full = ball.bounce(imp["v"], imp["omega_y"], model="shell")
    rom = ball.bounce(imp["v"], imp["omega_y"], model="rom")
    assert abs(rom["e"] / full["e"] - 1.0) < 0.01             # normal restitution within 1 %
    assert abs(rom["kt"] / full["kt"] - 1.0) < 0.015          # tangential speed ratio within 1.5 %
    assert abs(rom["omega_out"][1] / full["omega_out"][1] - 1.0) < 0.05   # spin (the full model's own spin error is about 2.5 %)
    assert abs(rom["t_contact"] / full["t_contact"] - 1.0) < 0.05
    assert np.isfinite(rom["peak_force"]) and abs(rom["peak_force"] / full["peak_force"] - 1.0) < 0.1
