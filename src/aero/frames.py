"""Frames of the PX4 vehicles: every force and moment of :mod:`src.aero` meets in the body frame.

Body frame: the ``base_link`` of the PX4 ``model.sdf``, FLU (x forward, y left, z up), moments about its
origin; the airframe tables (:mod:`src.aero.airframe`) are given there. A rotor (:mod:`src.aero.propeller`,
:mod:`src.aero.motor`) works in its own frame: z along the spin axis of its revolute joint (the thrust of a
positive rotation speed points along +z), x and y in the rotor plane. :func:`rotor_mounts` reads where each
rotor sits (link pose, joint axis, turning direction of its motor plugin) and :class:`RotorMount` maps the air
velocity into the rotor frame and the rotor force and moment back to the body frame:

    v_rotor = Rᵀ (w - v_body - ω × p),    F_body = R F_rotor,    M_body = R M_rotor + p × F_body,

with ``R`` the rotor-to-body rotation, ``p`` the hub position, ``v_body``, ``ω`` the body velocity and rate and
``w`` the wind, all in the body frame. PX4 and Gazebo use the same FLU body frame; a FRD (aircraft) frame is
``diag(1, -1, -1)`` of it.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np

from .motor import px4_motor_params
from .wind_tunnel import PX4_MODELS, rpy_matrix

#: ``model.sdf`` files of a vehicle: the one with the rotor links and joints, the one with the motor plugins
VEHICLE_SDF = {"x500": ("x500_base/model.sdf", "x500/model.sdf"),
               "rc_cessna": ("rc_cessna/model.sdf", "rc_cessna/model.sdf")}

FLU_TO_FRD = np.diag([1.0, -1.0, -1.0])


@dataclass
class RotorMount:
    """A rotor in the body frame: hub position ``p`` [m], rotor-to-body rotation ``R`` (column 2 the spin
    axis), turning direction ``"ccw"`` / ``"cw"`` about the axis, joint and link names."""

    name: str
    p: np.ndarray
    R: np.ndarray
    direction: str
    joint: str

    @property
    def axis(self) -> np.ndarray:
        return self.R[:, 2]

    def air_velocity(self, v_body, omega_body, wind_body=(0.0, 0.0, 0.0)) -> np.ndarray:
        """Air velocity relative to the hub in the rotor frame."""
        v = np.asarray(wind_body, float) - np.asarray(v_body, float) - np.cross(omega_body, self.p)
        return self.R.T @ v

    def to_body(self, force_rotor, moment_rotor) -> tuple[np.ndarray, np.ndarray]:
        """Rotor-frame force and moment (about the hub) as body-frame force and moment about the origin."""
        F = self.R @ np.asarray(force_rotor, float)
        return F, self.R @ np.asarray(moment_rotor, float) + np.cross(self.p, F)


def _pose(el):
    if el is None or not (el.text or "").strip():
        return np.zeros(3), np.eye(3)
    v = [float(t) for t in el.text.split()]
    return np.array(v[:3]), rpy_matrix(*v[3:6])


def _frame_with_axis(R_link: np.ndarray, axis_link) -> np.ndarray:
    """Rotor frame: z the joint axis (link frame -> body), x the link x made orthogonal (or y if parallel)."""
    z = R_link @ np.asarray(axis_link, float)
    z /= np.linalg.norm(z)
    x = R_link[:, 0] if abs(R_link[:, 0] @ z) < 0.9 else R_link[:, 1]
    x = x - (x @ z) * z
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def rotor_mounts(vehicle: str) -> list[RotorMount]:
    """Rotors of a PX4 vehicle (``"x500"``, ``"rc_cessna"``) in the order of its motor plugins."""
    links_sdf, plugins_sdf = (PX4_MODELS / f for f in VEHICLE_SDF[vehicle])
    model = ET.parse(links_sdf).getroot().find("model")
    links = {lk.get("name"): lk for lk in model.findall("link")}
    joints = {j.get("name"): j for j in model.findall("joint")}
    out = []
    for mp in px4_motor_params(plugins_sdf):
        p, R_link = _pose(links[mp.link].find("pose"))
        j = joints[mp.joint]
        ax = j.find("axis")
        axis = [float(t) for t in ax.find("xyz").text.split()] if ax is not None else [0.0, 0.0, 1.0]
        if ax is not None and ax.find("xyz").get("expressed_in") in ("__model__", "base_link"):
            R_link_axis = np.eye(3)  # axis given in the model frame
        else:
            R_link_axis = R_link    # SDF >= 1.5: the axis is in the child link frame
        out.append(RotorMount(mp.link, p, _frame_with_axis(R_link_axis, axis), mp.direction, mp.joint))
    return out
