"""Common object-physics interface of the examples: a rigid gripper grasps an object whose response
comes from a pluggable physics model.

The grasp loop (:mod:`src.grasp.object_grasp`) moves the rigid Panda pads and the support and asks
the model for the response; the model owns everything inside the object. Minimal contract:

=====================================================  ======================================================
``place(support, pads, position_xy, R_grasp)``          put the object on ``support`` (a :class:`RigidFace`,
                                                        the table) with its grasp frame ``R_grasp``, solve
                                                        the rest state under gravity; returns a
                                                        :class:`PhysicsState`
``step(pads, support=None)``                           move the pads (and optionally the support) to the
                                                        given poses and return the new :class:`PhysicsState`
                                                        (quasi-static: the motion since the last step is the
                                                        load increment; the model sub-steps it as needed and
                                                        raises :class:`PhysicsStepError` after a bounded time)
``surface(deform_scale=1.0)``                          deformed surface: vertices (V, 3), triangles (T, 3),
                                                        per-vertex deformation magnitude ``|u|`` [m] (rigid
                                                        motion removed)
``mass``, ``width``, ``height``, ``describe()``        object data for the controller and the status panel
=====================================================  ======================================================

Forces are reported per contact body (each pad and the support): the total force the body exerts
on the object, its normal component (compressive positive) and its tangential part. Models whose
coupling is different in nature (MPM, fluids) may use their own loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class PhysicsStepError(RuntimeError):
    """A physics step did not converge within its iteration / time budget (the message says why)."""


@dataclass
class BodyForce:
    """Force of one contact body (pad or support) on the object [N]."""

    name: str
    force: np.ndarray            # (3,) total force on the object
    normal: float                # along the body's inward normal (compressive positive)
    tangential: np.ndarray       # (3,) friction (and edge) part
    n_active: int = 0            # contact quadrature points
    n_slip: int = 0              # of which slipping

    @property
    def tangential_norm(self) -> float:
        return float(np.linalg.norm(self.tangential))


@dataclass
class PhysicsState:
    """Result of :meth:`ObjectPhysics.place` / :meth:`ObjectPhysics.step`."""

    forces: dict[str, BodyForce]
    center: np.ndarray           # (3,) object centroid [m]
    R: np.ndarray                # (3, 3) object rotation relative to its placed pose
    deformation_max: float       # max |u| with the rigid motion removed [m]
    info: dict = field(default_factory=dict)  # solver statistics: solved, iterations, cuts, wall_s, ...


class ObjectPhysics:
    """Base class of the object-physics models (see the module docstring)."""

    name = "object physics"
    dynamic = False  # True: the model has inertia (the object can be released and fall)

    def place(self, support, pads, position_xy, R_grasp) -> PhysicsState:
        raise NotImplementedError

    def step(self, pads, support=None) -> PhysicsState:
        raise NotImplementedError

    def surface(self, deform_scale: float = 1.0):
        raise NotImplementedError

    @property
    def mass(self) -> float:
        raise NotImplementedError

    def describe(self) -> dict:
        return {"model": self.name}
