"""Textured household object (Google Scanned Objects, ``third_party/scanned_objects``) for the Panda scene.

The mesh is only drawn: it stands on the table and is placed so that its cross-section at the
grasp height is centred on the simulated object (the jaw closes across its thinnest direction).
The grasp mechanics keep the configured rigid object; only the grasped width is taken from
the mesh (:attr:`ScannedObject.grip_width`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OBJECT_DIR = ROOT / "third_party" / "scanned_objects"
# short name → Google Scanned Objects model (cross-section 19–28 mm across the jaw at 60–70 mm)
OBJECTS = {
    "bell": "Cole_Hardware_School_Bell_Solid_Brass_38",
    "dog_toy": "Kong_Puppy_Teething_Rubber_Small_Pink",
    "action_figure": "Playmates_nickelodeon_teenage_mutant_ninja_turtles_shredder",
    "doll": "3D_Dollhouse_Happy_Brother",
    # material-finger systems (2026-10-23): replaces the bell, which no matched-stiffness finger can hold
    "lion": "Schleich_Lion_Action_Figure",
}
# Mass [kg] per object. None of these products publishes an official weight; the sources:
#   bell          brass cup + wooden handle, 160 mm: all-brass hand bells of 6.5" / 8.25" are listed
#                 at 23.5 oz (0.67 kg) / 27 oz (0.77 kg); a wooden handle and the smaller size → ≈ 0.40 kg (estimate)
#   dog_toy       KONG Puppy Small (KP3): 50 g in two retail listings (another lists 59 g)
#   action_figure 2012 Playmates figure: mesh volume 80 cm³ × ABS/PVC 1.2 g/cm³, partly hollow → ≈ 0.08 kg (estimate)
#   doll          plastic figure: mesh volume 45 cm³ × 1.1 g/cm³ → ≈ 0.05 kg (estimate)
#   lion          Schleich lion, solid PVC figure (grasped at the mane): mesh volume 64.4 cm³ × 1.3 g/cm³
#                 (plasticised PVC 1.2–1.4) → ≈ 0.085 kg (estimate)
MASS_KG = {"bell": 0.40, "dog_toy": 0.050, "action_figure": 0.080, "doll": 0.050, "lion": 0.085}


def _obj_vertices(path: Path) -> np.ndarray:
    with open(path) as f:
        return np.array([ln.split()[1:4] for ln in f if ln.startswith("v ")], float)


@dataclass
class ScannedObject:
    name: str
    obj: Path
    texture: Path
    pos: np.ndarray      # mesh → object frame: p_obj = R @ p_mesh + pos
    R: np.ndarray
    grip_width: float    # [m] extent across the jaw at the grasp height
    grip_length: float   # [m] extent along the finger at the grasp height
    height: float        # [m]

    @classmethod
    def load(cls, name: str, *, grip_height: float, band: float = 0.010) -> "ScannedObject":
        """``grip_height``: object-frame origin above the table [m] (the finger centre line).

        The mesh's horizontal cross-section in ``grip_height ± band/2`` gives the jaw direction
        (thinnest principal axis → object y) and the grasped width.
        """
        d = OBJECT_DIR / OBJECTS.get(name, name)
        V = _obj_vertices(d / "model.obj")
        z = V[:, 2] - V[:, 2].min()
        sl = V[np.abs(z - grip_height) <= 0.5 * band, :2]
        if len(sl) < 10:
            raise ValueError(f"{name}: no mesh at {1e3 * grip_height:.0f} mm (height {1e3 * z.max():.0f} mm)")
        c = sl.mean(axis=0)
        _, U = np.linalg.eigh((sl - c).T @ (sl - c))
        ax_y, ax_x = U[:, 0], U[:, 1]  # thinnest → jaw (object y), longest → finger (object x)
        if np.cross(ax_x, ax_y) < 0:
            ax_y = -ax_y
        P = (sl - c) @ np.stack([ax_x, ax_y], axis=1)
        lo, hi = P.min(axis=0), P.max(axis=0)
        mid = c + 0.5 * (lo + hi) @ np.stack([ax_x, ax_y])  # centre of the slice's bounding box
        R = np.eye(3)
        R[:2, :2] = np.stack([ax_x, ax_y])  # rows: mesh xy → object x, y
        origin = np.array([mid[0], mid[1], V[:, 2].min() + grip_height])
        return cls(name=name, obj=d / "model.obj", texture=d / "texture.png", pos=-R @ origin, R=R,
                   grip_width=float(hi[1] - lo[1]), grip_length=float(hi[0] - lo[0]), height=float(z.max()))
