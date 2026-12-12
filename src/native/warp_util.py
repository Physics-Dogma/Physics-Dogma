"""Shared helpers of the Warp (NVIDIA GPU) engines: initialisation, device choice, kinematic boxes.

``warp-lang`` is an optional dependency (``pip install -e .[gpu]``). Nothing here imports it at module
import time except through :func:`warp`, so this file is safe to import on any machine.

Device: ``$SIM_WARP_DEVICE`` (default ``cuda:0``). Kernels are compiled at first use and cached by
Warp in ``~/.cache/warp`` (a few seconds once per kernel version).
"""

from __future__ import annotations

import os
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def warp():
    """Import and initialise Warp quietly; returns the module (raises ImportError if not installed)."""
    import warp as wp  # noqa: PLC0415

    try:
        wp.config.log_level = 30  # no init banner (warnings only)
    except Exception:  # older Warp
        pass
    wp.config.quiet = True
    wp.init()
    return wp


def device_name() -> str:
    return os.environ.get("SIM_WARP_DEVICE", "cuda:0")


@lru_cache(maxsize=1)
def available() -> bool:
    """warp-lang importable and the CUDA device of :func:`device_name` present."""
    try:
        wp = warp()
        dev = wp.get_device(device_name())
        return bool(dev.is_cuda)
    except Exception:
        return False


def device():
    wp = warp()
    dev = wp.get_device(device_name())
    if not dev.is_cuda:
        raise RuntimeError(f"Warp device {device_name()!r} is not a CUDA device")
    return dev


def device_label() -> str:
    """e.g. ``"cuda:0 NVIDIA GeForce RTX 5070 Ti"``."""
    try:
        d = device()
        return f"{d.alias} {d.name}"
    except Exception as exc:  # pragma: no cover
        return f"unavailable ({exc})"


def memory_used_mb() -> float | None:
    """Device memory in use by this process's Warp allocations (mempool) [MB], if Warp can tell."""
    try:
        wp = warp()
        d = device()
        if hasattr(wp, "get_mempool_used_mem_current"):
            return wp.get_mempool_used_mem_current(d) / 2**20
    except Exception:
        pass
    return None


def box_arrays_f64(centers, rotations, half_extents, velocity, omega) -> dict[str, np.ndarray]:
    """Validate and copy the box arrays of ``set_colliders`` / ``set_obstacles`` (float64)."""
    c = np.ascontiguousarray(centers, dtype=np.float64)
    if c.ndim != 2 or c.shape[1] != 3:
        raise ValueError("boxes: centers must be (K, 3)")
    K = c.shape[0]
    out = {"c": c}
    for name, a, shape in (("R", rotations, (K, 3, 3)), ("h", half_extents, (K, 3)), ("v", velocity, (K, 3)),
                           ("w", omega, (K, 3))):
        a = np.ascontiguousarray(a, dtype=np.float64)
        if a.shape != shape:
            raise ValueError(f"boxes: '{name}' must have shape {shape}, got {a.shape}")
        out[name] = a
    return out


def rotvec_to_matrix(r: np.ndarray) -> np.ndarray:
    """Rodrigues (host, float64), as ``rsim::rotvec_to_matrix``."""
    th = float(np.linalg.norm(r))
    if th < 1e-14:
        return np.eye(3)
    k = r / th
    c, s, C = np.cos(th), np.sin(th), 1.0 - np.cos(th)
    x, y, z = k
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


__all__ = ["available", "box_arrays_f64", "device", "device_label", "device_name", "memory_used_mb", "rotvec_to_matrix",
           "warp"]
