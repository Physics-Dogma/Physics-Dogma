"""Run the Robotics_simulator Panda/Warp hourglass from any working directory."""
from pathlib import Path
import runpy

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("robot_flip.py")), run_name="__main__")
