"""Read the archived coefficient-based calibration of Figure 4a.

Current FEM trajectories use material damping. Run tennis_energy_audit.py for
the current drop and its energy budget.
"""
from pathlib import Path


if __name__ == "__main__":
    print(Path(__file__).with_suffix(".json").read_text(), end="")
