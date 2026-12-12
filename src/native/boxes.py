"""Kinematic oriented boxes shared by the native MPM (colliders) and LBM (obstacles) engines."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

#: boundary condition of an MPM collider or wall on the grid velocity
BOUNDARY_TYPES = {"sticky": 0, "slip": 1, "separate": 2}


@dataclass
class OrientedBox:
    """Rigid box moving kinematically (its pose is advanced by the engine with ``velocity`` / ``omega``).

    Attributes:
        center: box centre in the world frame [m], shape (3,).
        rotation: 3x3 rotation matrix whose columns are the box axes in the world frame.
        half_extents: half side lengths along the box axes [m], shape (3,).
        velocity: linear velocity of the centre [m/s].
        omega: angular velocity about the centre, world frame [rad/s].
        friction: Coulomb friction coefficient (MPM only).
        mode: ``"sticky"`` (no relative motion), ``"slip"`` (no normal motion, tangential friction)
            or ``"separate"`` (contact only when approaching, Coulomb friction). MPM only.
        padding: contact distance added around the box [m] (MPM only); a node within
            ``padding`` of the surface is treated as touching.
    """

    center: Sequence[float]
    half_extents: Sequence[float]
    rotation: Sequence[Sequence[float]] = field(default_factory=lambda: np.eye(3))
    velocity: Sequence[float] = (0.0, 0.0, 0.0)
    omega: Sequence[float] = (0.0, 0.0, 0.0)
    friction: float = 0.5
    mode: str = "separate"
    padding: float = 0.0

    def __post_init__(self):
        self.center = np.asarray(self.center, dtype=np.float64).reshape(3)
        self.half_extents = np.asarray(self.half_extents, dtype=np.float64).reshape(3)
        self.rotation = np.asarray(self.rotation, dtype=np.float64).reshape(3, 3)
        self.velocity = np.asarray(self.velocity, dtype=np.float64).reshape(3)
        self.omega = np.asarray(self.omega, dtype=np.float64).reshape(3)
        if self.mode not in BOUNDARY_TYPES:
            raise ValueError(f"mode must be one of {sorted(BOUNDARY_TYPES)}, got {self.mode!r}")
        if np.any(self.half_extents <= 0):
            raise ValueError("half_extents must be positive")


def pack_boxes(boxes: Sequence[OrientedBox]) -> dict[str, np.ndarray]:
    """Stack boxes into the contiguous arrays the native bindings expect."""
    K = len(boxes)
    out = {
        "centers": np.zeros((K, 3)),
        "rotations": np.zeros((K, 3, 3)),
        "half_extents": np.zeros((K, 3)),
        "velocity": np.zeros((K, 3)),
        "omega": np.zeros((K, 3)),
        "friction": np.zeros(K),
        "type": np.zeros(K, dtype=np.int32),
        "padding": np.zeros(K),
    }
    for k, b in enumerate(boxes):
        out["centers"][k] = b.center
        out["rotations"][k] = b.rotation
        out["half_extents"][k] = b.half_extents
        out["velocity"][k] = b.velocity
        out["omega"][k] = b.omega
        out["friction"][k] = b.friction
        out["type"][k] = BOUNDARY_TYPES[b.mode]
        out["padding"][k] = b.padding
    return out
