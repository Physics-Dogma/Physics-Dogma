"""Rigid Panda finger pads as contact bodies for the object-physics examples.

Each standard Panda finger (Menagerie ``finger_0`` body mesh plus the black ``finger_1`` pad mesh)
is rigid. Its contact surface is the flat inner face of the black pad, fitted to the visual mesh
``finger_1.obj``: in the finger body frame the face is the plane ``y = y_face`` (the smallest
``y`` of the pad mesh, ≈ 0) and the rectangle spanned by the face vertices (``x`` ±8.9 mm across
the finger, ``z`` 36.1–53.9 mm along it). The pad box of the robot description's collision geoms
(``fingertip_pad_collision_1``, 17 × 17 mm, inner face 1.5 mm proud of the visual face) is not
used, so the drawn finger and the contact face coincide.

A :class:`RigidFace` is a rectangle with a pose: centre ``c``, rotation ``R`` with columns
``(e1, e2, n)``, ``n`` the unit normal pointing from the face towards the object, half extents
``(a1, a2)`` along ``(e1, e2)`` and an edge band ``b`` over which the contact stiffness fades out
smoothly (a rounded edge; it keeps Newton's method smooth when the object bulges over the pad
edge). An infinite plane (the table) has ``a = inf``. Poses are in the world frame.

:class:`PandaPads` gives the two pads' world poses for an arm configuration ``q`` and finger slide
joint value ``d`` (each finger, as in the robot description: the pad gap is ``2 (d + y_face)``),
using the forward kinematics of :mod:`src.robot.panda` that also poses the rendered fingers.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np

from ..robot.panda import PANDA_XML, PandaKinematics

PAD_MESH = PANDA_XML.parent / "assets" / "finger_1.obj"
FINGER_BODIES = ("left_finger", "right_finger")


@dataclass
class RigidFace:
    """Rigid rectangular face ``{c + s1 e1 + s2 e2 : |s_i| ≤ a_i}`` with inward normal ``n = R[:, 2]``."""

    center: np.ndarray
    R: np.ndarray
    half: tuple[float, float] = (np.inf, np.inf)
    band: float = 0.0
    mu: float = 0.0
    name: str = "face"
    depth: float = 0.01  # points further than this behind the face are not in contact [m]
    restitution: float = 0.5  # legacy input, ignored by FEM contact
    support: bool = False  # a support (table): the object models give it their softer support penalty

    def __post_init__(self) -> None:
        self.center = np.asarray(self.center, float).reshape(3).copy()
        self.R = np.asarray(self.R, float).reshape(3, 3).copy()
        self.half = (float(self.half[0]), float(self.half[1]))

    @property
    def normal(self) -> np.ndarray:
        return self.R[:, 2]

    @property
    def finite(self) -> bool:
        return bool(np.isfinite(self.half[0]) or np.isfinite(self.half[1]))

    def moved(self, center, R) -> "RigidFace":
        # the values of replace(self, center=..., R=...) (its __post_init__: float copies, reshaped), without the
        # dataclass machinery (called tens of times per coupled step)
        out = copy.copy(self)
        out.center = np.asarray(center, float).reshape(3).copy()
        out.R = np.asarray(R, float).reshape(3, 3).copy()
        return out

    def corners(self) -> np.ndarray:
        """(4, 3) world corners of a finite face."""
        e1, e2 = self.R[:, 0], self.R[:, 1]
        a1, a2 = self.half
        return np.array([self.center + s1 * a1 * e1 + s2 * a2 * e2 for s1, s2 in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def plane_face(point, normal, *, mu: float = 0.0, name: str = "table", half=(np.inf, np.inf), band: float = 0.0,
               e1=None, restitution: float = 0.5) -> RigidFace:
    """Face through ``point`` with inward ``normal`` (optionally finite with the in-plane axis ``e1``)."""
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    if e1 is None:
        a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e1 = a - (a @ n) * n
    e1 = np.asarray(e1, float) - (np.asarray(e1, float) @ n) * n
    e1 /= np.linalg.norm(e1)
    return RigidFace(np.asarray(point, float), np.stack([e1, np.cross(n, e1), n], axis=1), half, band, mu, name,
                     restitution=restitution)


@lru_cache(maxsize=1)
def pad_rectangle(path: str = str(PAD_MESH), tol: float = 2e-4) -> dict:
    """Inner face of the black pad mesh in the finger body frame: ``y_face``, centre ``(x, z)`` and
    half extents ``(hx, hz)`` of the face vertices (those within ``tol`` of the smallest ``y``)."""
    from ..rendering.meshes import load_obj

    v = load_obj(path).vertices
    y0 = float(v[:, 1].min())
    f = v[v[:, 1] <= y0 + tol]
    lo, hi = f.min(axis=0), f.max(axis=0)
    return {"y_face": y0, "center_xz": (0.5 * (lo[0] + hi[0]), 0.5 * (lo[2] + hi[2])),
            "half_xz": (0.5 * (hi[0] - lo[0]), 0.5 * (hi[2] - lo[2]))}


@dataclass
class PandaPads:
    """World poses of the two rigid Panda pads (left: ``finger_joint1``, right: ``finger_joint2``)."""

    kin: PandaKinematics = field(default_factory=PandaKinematics)
    band: float = 1.0e-3   # rounded edge: contact stiffness fades out over the outer 1 mm of the pad
    mu: float = 0.5
    restitution: float = 0.5  # legacy pad input, ignored by FEM contact

    def __post_init__(self) -> None:
        p = pad_rectangle()
        self.y_face = float(p["y_face"])
        self.center_local = np.array([p["center_xz"][0], self.y_face, p["center_xz"][1]])
        self.half = (float(p["half_xz"][0]), float(p["half_xz"][1]))

    def gap(self, d: float) -> float:
        """Pad-to-pad distance for the finger joint value ``d`` [m]."""
        return 2.0 * (float(d) + self.y_face)

    def joint_for_gap(self, gap: float) -> float:
        return 0.5 * float(gap) - self.y_face

    def faces(self, q: np.ndarray, gap: float, *, frames: dict | None = None) -> list[RigidFace]:
        """The two pad faces for arm joints ``q`` and pad gap ``gap``: normal ``-y`` of each finger
        body (towards the other finger), ``e1`` = finger ``x`` (across), ``e2`` = finger ``z`` (along)."""
        F = self.kin.body_frames(q, self.joint_for_gap(gap)) if frames is None else frames
        out = []
        for name in FINGER_BODIES:
            T = F[name]
            Rb, pb = T[:3, :3], T[:3, 3]
            e1, e2, n = Rb[:, 0], Rb[:, 2], -Rb[:, 1]
            # (e1, e2, n) right-handed: e1 × e2 = x × z = -y = n
            out.append(RigidFace(pb + Rb @ self.center_local, np.stack([e1, e2, n], axis=1), self.half,
                                 self.band, self.mu, name.replace("_finger", ""), restitution=self.restitution))
        return out

    def center_in_ee(self, T_hand_ee: np.ndarray) -> np.ndarray:
        """Midpoint between the pads in the EE frame (independent of the gap)."""
        F = self.kin.body_frames(np.zeros(7), 0.0)
        T_hand = F["hand"]
        mid = 0.5 * sum(F[n][:3, :3] @ self.center_local + F[n][:3, 3] for n in FINGER_BODIES)
        p_hand = T_hand[:3, :3].T @ (mid - T_hand[:3, 3])
        return T_hand_ee[:3, :3].T @ (p_hand - T_hand_ee[:3, 3])
