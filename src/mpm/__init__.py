"""MLS-MPM engine for granular material (sand, gravel).

Backends (chosen automatically, see :mod:`src.native.backends`): Warp on NVIDIA GPUs
(``warp_engine.py``, ``pip install -e .[gpu]``), Taichi on other GPUs (``taichi_engine.py``), the C++ /
OpenMP engine on the CPU (``cpp/``, build with ``python scripts/build/build_native.py``).
"""

from ..native import AVAILABLE
from ..native.boxes import OrientedBox
from .materials import GRAVEL, PRESETS, SAND, GranularMaterial, get_material
from .simulation import FACES, BoxCollider, MPMSimulation

__all__ = [
    "AVAILABLE",
    "BoxCollider",
    "FACES",
    "GRAVEL",
    "GranularMaterial",
    "MPMSimulation",
    "OrientedBox",
    "PRESETS",
    "SAND",
    "get_material",
]
