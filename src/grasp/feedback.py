"""Force feedback of the grasp controller: what the jaw force loop measures every control step.

:class:`~src.grasp.sim.GraspSim` calls ``feedback.measure(u, lam_true, T_ee=..., opening=...)`` once per
control step and runs its force controller on the returned value. ``u`` is the nodal displacement of
one finger in its local frame (contact load plus self-weight sag), ``lam_true`` the true normal contact
force. Any object with the attributes and methods of :class:`ForceFeedback` can be plugged in.
The simulator ships two:

* :class:`GroundTruthFeedback` (``"gt"``): the true contact force at the true contact;
* :class:`InverseFeedback` (``"inverse"``): least squares on the full FEM displacement field at the
  known contact (``src.contact.inverse_force``), with the known self-weight sag removed.

The build functions (:mod:`src.grasp.factory`) take the feedback as

* a name: ``"gt"``, ``"inverse"``, or ``"package.module:factory"`` (imported on use);
* a factory callable ``factory(mech, cfg) -> feedback`` (``mech``: :class:`~src.grasp.mechanics.GraspMechanics`,
  ``cfg``: the whole grasp config), or a feedback class taking ``mech``;
* or a ready object.

Contract (all optional except :meth:`ForceFeedback.measure`; the base class gives the defaults):

=========================  ==========================================================================
``measure(...) -> float``   measured normal force of one finger [N]
``reset()``                 forget all temporal state (new episode)
``unknown_contact``         True if the feedback locates the contact itself; the controller then only
                            creeps (no force control) until ``contact_locked()``
``prelock_known_force``     with ``unknown_contact``: the force reported before the lock is good enough
                            to detect the preload
``lock_votes_open``         set by the controller: False until the preload dwell has been reached
``filtered``                the measurement is already filtered in time (the loop adds no smoothing)
``last_contact_local``      contact used for the last measurement, finger frame [m] (None: none)
``last_contact_err_m``      its distance to the true contact [m] (None: unknown)
``last_camera_sim_s``       wall time spent *simulating* sensors inside the last ``measure()`` [s], so
                            the loop can time the sensing compute alone; None = no new measurement
``last_full_pipeline``      the last call ran the full measurement (counted in the sensing rate)
``last_image``              last sensor image (for video insets), or None
``camera``                  :class:`~src.visualization.camera.ObservationCamera` the feedback looks
                            through (viewer frustum), or None
``label``                   name of the measured force in plots and panels
=========================  ==========================================================================
"""

from __future__ import annotations

import importlib
from typing import Any, Callable, Mapping

import numpy as np


class ForceFeedback:
    """Base class and reference of the feedback interface (see the module docstring)."""

    # ``mode`` (short name, e.g. "gt") is set by subclasses as a class attribute; "custom" otherwise.
    # (No class-level default here: dataclass subclasses would inherit it as a field default.)
    label: str = "measured"
    modes: tuple[str, ...] = ()  # modes ``set_mode`` may switch to at run time (none by default)
    unknown_contact: bool = False
    prelock_known_force: bool = False
    filtered: bool = False

    def __init__(self, mech) -> None:
        self.mech = mech
        if not hasattr(self, "mode"):
            self.mode = "custom"
        self.lock_votes_open = True
        self.last_contact_local: np.ndarray | None = None
        self.last_contact_err_m: float | None = None
        self.last_camera_sim_s: float | None = 0.0
        self.last_full_pipeline = False
        self.last_image: np.ndarray | None = None

    # ------------------------------------------------------------ required
    def measure(self, u: np.ndarray, lam_true: float, *, T_ee: np.ndarray | None = None,
                opening: float | None = None) -> float:
        raise NotImplementedError

    # ------------------------------------------------------------ optional
    def reset(self) -> None:
        self.last_contact_local = None
        self.last_contact_err_m = None
        self.last_image = None

    @property
    def camera(self):
        return None

    def contact_locked(self) -> bool:
        """True once the feedback trusts its own contact location (always, for a known contact)."""
        return not self.unknown_contact

    def located_contact(self) -> np.ndarray | None:
        """Contact position (finger frame) the feedback found itself; None for a known contact or before."""
        return None

    def displacement_estimate(self) -> np.ndarray | None:
        """(N, 3) finger displacement the feedback currently believes (contact part), or None."""
        return None

    def observable_nodes(self) -> np.ndarray | None:
        """Boolean mask of the nodes ``displacement_estimate`` can represent (None: all)."""
        return None

    def set_scene(self, object_center, object_R=None) -> None:
        """Object pose of the current step (set by the arm simulation before ``measure``)."""

    def attach(self, sim, renderer=None) -> None:
        """Called once the simulation (and, for the Panda, its scene renderer) exists."""

    def describe(self) -> str | None:
        """One line on how the force is obtained (status panels), or None."""
        return None

    def close(self) -> None:
        """Release renderers, processes, devices."""


class GroundTruthFeedback(ForceFeedback):
    """The true contact force at the true (configured) contact; its contact and deformation "estimates"
    are the true ones (contact part of ``u``, self-weight sag removed)."""

    mode = "gt"
    label = "measured"

    def __init__(self, mech) -> None:
        super().__init__(mech)
        self._u_contact: np.ndarray | None = None

    def reset(self) -> None:
        super().reset()
        self._u_contact = None

    def measure(self, u, lam_true, *, T_ee=None, opening=None) -> float:
        R = None if T_ee is None else np.asarray(T_ee, float)[:3, :3]
        self.last_camera_sim_s = 0.0
        self.last_full_pipeline = False
        self.last_contact_local = np.asarray(self.mech.contact_local, float).copy()
        self.last_contact_err_m = 0.0
        self._u_contact = np.asarray(u, float).reshape(-1, 3) - self.mech.gravity_displacement(R)
        return float(lam_true)

    def located_contact(self) -> np.ndarray | None:
        return self.last_contact_local

    def displacement_estimate(self) -> np.ndarray | None:
        return self._u_contact


class InverseFeedback(ForceFeedback):
    """Normal force from the full FEM displacement field at the known contact (displacement-space LS).

    With ``gravity_compensation`` the known self-weight sag ``u_g(R)`` is removed from ``u`` first.
    """

    mode = "inverse"
    label = "inverse"

    def __init__(self, mech, *, gravity_compensation: bool = True) -> None:
        from ..contact.inverse_force import InverseForceSolver

        super().__init__(mech)
        self.gravity_compensation = bool(gravity_compensation)
        self.inverse = InverseForceSolver(mech.model.fem, mech.model.contact)

    def gravity_u(self, R_world_from_local=None) -> np.ndarray:
        if not self.gravity_compensation or not self.mech.has_gravity:
            return np.zeros((self.mech.model.mesh.n_nodes, 3))
        return self.mech.gravity_displacement(R_world_from_local)

    def measure(self, u, lam_true, *, T_ee=None, opening=None) -> float:
        R = None if T_ee is None else np.asarray(T_ee, float)[:3, :3]
        self.last_camera_sim_s = 0.0
        self.last_full_pipeline = False
        est = self.inverse.estimate(u - self.gravity_u(R), self.mech.contact, method="displacement", mode="normal")
        self.last_contact_local = np.asarray(self.mech.contact_local, float).copy()
        self.last_contact_err_m = 0.0
        return float(est.magnitude)


BUILTIN: dict[str, Callable[..., ForceFeedback]] = {
    "gt": lambda mech, cfg: GroundTruthFeedback(mech),
    "inverse": lambda mech, cfg: InverseFeedback(mech),
}

FeedbackSpec = Any  # str | Callable[[mech, cfg], ForceFeedback] | ForceFeedback | Mapping (``{"mode": ...}``)


def resolve_feedback(spec: FeedbackSpec) -> Callable[..., ForceFeedback] | ForceFeedback:
    """Name / mapping / callable / object → factory ``f(mech, cfg)`` or the object itself."""
    if isinstance(spec, Mapping):
        spec = spec.get("mode", "gt")
    if isinstance(spec, str):
        name = spec.strip()
        if name.lower() in BUILTIN:
            return BUILTIN[name.lower()]
        if ":" in name:
            mod, _, attr = name.partition(":")
            return getattr(importlib.import_module(mod), attr)
        raise ValueError(f"unknown force feedback {spec!r}: use one of {sorted(BUILTIN)} or 'package.module:factory'")
    return spec


def make_feedback(spec: FeedbackSpec, mech, cfg: Mapping[str, Any] | None = None) -> ForceFeedback:
    """Feedback object for ``mech`` from any accepted spec (see the module docstring)."""
    f = resolve_feedback(spec)
    if isinstance(f, type):  # a feedback class: constructed from the mechanics alone
        f = f(mech)
    elif callable(f) and not hasattr(f, "measure"):
        f = f(mech, dict(cfg or {}))
    if not hasattr(f, "measure"):
        raise TypeError(f"force feedback {spec!r} has no measure()")
    return f
