"""D3Q19 lattice Boltzmann engine with a free surface (water).

Backends (chosen automatically, see :mod:`src.native.backends`): Warp on NVIDIA GPUs
(``warp_engine.py``, ``pip install -e .[gpu]``), Taichi on other GPUs (``taichi_engine.py``), the C++ /
OpenMP engine on the CPU (``cpp/``, build with ``python scripts/build/build_native.py``).
"""

from ..native import AVAILABLE
from ..native.boxes import OrientedBox
from .simulation import FLUID, GAS, INTERFACE, MOVING, SOLID, LBMSimulation, Obstacle, box_fill_fraction
from .units import LBMUnits, lattice_units

__all__ = [
    "AVAILABLE",
    "FLUID",
    "GAS",
    "INTERFACE",
    "LBMSimulation",
    "LBMUnits",
    "MOVING",
    "Obstacle",
    "OrientedBox",
    "SOLID",
    "box_fill_fraction",
    "lattice_units",
]
