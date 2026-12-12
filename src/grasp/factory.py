"""Build a ``GraspSim`` / ``ArmGraspSim`` from a grasp config (``configs/grasp*.yaml``).

The force feedback the controller runs on is pluggable (:mod:`src.grasp.feedback`): ``feedback`` is
``"gt"`` (default), ``"inverse"``, ``"package.module:factory"``, a factory ``f(mech, cfg)`` or a ready
object. Without it the config's ``feedback:`` entry is used, else ``"gt"``.
"""

from __future__ import annotations

from typing import Any, Mapping

from ..fem.finger_model import FingerFEMModel
from .arm_sim import ArmGraspSim, build_arm_grasp_sim as _attach_arm
from .cameras import SceneCameras
from .feedback import FeedbackSpec, make_feedback
from .mechanics import GraspMechanics
from .sim import GraspSim


def build_mechanics(cfg: Mapping[str, Any]) -> GraspMechanics:
    """Finger FEM + object + contact of a grasp config."""
    model = FingerFEMModel.from_config(cfg["fem"])
    obj = cfg["object"]
    contact = cfg.get("contact", {})
    return GraspMechanics.build(
        model,
        contact.get("position_rel", [0.85, 1.0, 0.5]),
        obj["size"],
        float(obj["mass"]),
        float(obj["friction"]),
        object_stiffness=obj.get("stiffness"),
    )


def build_grasp_sim(cfg: Mapping[str, Any], feedback: FeedbackSpec | None = None) -> GraspSim:
    """Parallel-jaw grasp (fixed jaws, scalar lift) with the given force feedback."""
    mech = build_mechanics(cfg)
    fb = make_feedback(cfg.get("feedback", "gt") if feedback is None else feedback, mech, cfg)
    grip, ctrl = cfg["gripper"], cfg["control"]
    return GraspSim(
        mech=mech,
        feedback=fb,
        opening_start=float(grip["opening_start"]),
        opening_min=float(grip["opening_min"]),
        close_speed=float(grip["close_speed"]),
        lift_height=float(grip["lift_height"]),
        lift_speed=float(grip["lift_speed"]),
        force_target=float(ctrl["force_target"]),
        force_tol=float(ctrl["force_tol"]),
        kp=float(ctrl["kp"]),
        ki=float(ctrl["ki"]),
        settle_s=float(ctrl["settle_s"]),
        dt=float(ctrl["dt"]),
        post_contact_hold_s=float(ctrl.get("post_contact_hold_s", 0.0)),
        unlock_squeeze_speed=float(grip.get("unlock_squeeze_speed", grip["close_speed"])),
        preload_force=float(ctrl.get("preload_force", 1.2)),
        close_duration_s=None if grip.get("close_duration_s") is None else float(grip["close_duration_s"]),
    )


def build_arm_grasp_sim(cfg: Mapping[str, Any], feedback: FeedbackSpec | None = None) -> ArmGraspSim:
    """The parallel-jaw grasp mounted on a 7-DoF arm (``arm.model``: ``simple`` stick arm or ``panda``),
    with the scene cameras of ``cameras:``."""
    sim = _attach_arm(build_grasp_sim(cfg, feedback=feedback), cfg.get("arm", {}))
    sim.cameras = SceneCameras.from_config(cfg)
    return sim
