"""ArmGraspSim (Panda) → :class:`~src.rendering.scene_renderer.PandaFrame`.

Same geometry as :func:`src.grasp.scene.build_grasp_state` (both fingers carry
the same load, the right one mirrored; self-weight sag included), expressed as
the inputs of the scene renderer.
"""

from __future__ import annotations

import numpy as np

from ..rendering.scene_renderer import PandaFrame, PandaSceneLayout
from .world import transform_vectors

# force arrows: ground truth black, the feedback's measured force red
GT_RGBA = (0.05, 0.05, 0.05, 1.0)
EST_RGBA = (0.835, 0.0, 0.0, 1.0)
OUT_EST_RGBA = EST_RGBA
OUT_GT_RGBA = GT_RGBA


def _outer_node(mesh, x: float, z: float) -> int:
    """Node on the finger's outer (back) face nearest to length x and height z (local frame)."""
    p = mesh.nodes
    near = (np.abs(p[:, 0] - x) <= 2e-3) & (np.abs(p[:, 2] - z) <= 2.5e-3)
    idx = np.nonzero(near)[0] if np.any(near) else np.arange(len(p))
    d = np.abs(p[idx, 0] - x) + np.abs(p[idx, 2] - z) + 10.0 * p[idx, 1]  # smallest y = outer face
    return int(idx[np.argmin(d)])


class SuperposedDisplacement:
    """``mech.displacement(lam, R)`` by linear superposition, for live display.

    The finger FEM is linear, so the field is ``Σ_i g_i U_i + lam U_c``: ``U_i`` the self-weight
    solution for a unit acceleration along local axis i (``g_i`` = gravity in the finger frame for
    the orientation ``R``) and ``U_c`` the unit-load contact solution; each is solved once (``U_c``
    again only if the contact point moves); both come from the finger model's caches
    (``gravity_basis``, ``normal_contact_response``), which ``GraspMechanics`` itself uses, so the
    linear mechanics give the same field. Mechanics that override ``displacement`` (anything not
    linear) are called directly."""

    def __init__(self, mech) -> None:
        from .mechanics import GraspMechanics

        self.mech = mech
        self.linear = type(mech).displacement is GraspMechanics.displacement
        self._key: bytes | None = None
        self._u1: np.ndarray | None = None
        self._ug: np.ndarray | None = None  # (3, N, 3) unit-acceleration self-weight fields

    def gravity(self, R_world_from_local=None) -> np.ndarray:
        """Self-weight sag (N, 3) of one finger, as ``mech.gravity_displacement(R)``."""
        model = self.mech.model
        if not self.linear:
            return self.mech.gravity_displacement(R_world_from_local)
        if not model.has_gravity:
            return np.zeros((model.mesh.n_nodes, 3))
        if self._ug is None:
            self._ug = model.gravity_basis()
        g = model.gravity_local(R_world_from_local)
        return g[0] * self._ug[0] + g[1] * self._ug[1] + g[2] * self._ug[2]

    def force_from_opening(self, opening: float, R_world_from_local=None) -> float:
        """``mech.force_from_opening(opening, R)`` with the superposed self-weight sag."""
        from .mechanics import GraspMechanics

        mech = self.mech
        cls = type(mech)
        if not (self.linear and cls.force_from_opening is GraspMechanics.force_from_opening
                and cls.gravity_indent is GraspMechanics.gravity_indent):
            return mech.force_from_opening(opening, R_world_from_local)
        indent = 0.0  # GraspMechanics.gravity_indent
        if mech.has_gravity and mech.contact is not None:
            ug = self.gravity(R_world_from_local)
            u_c = mech.contact.barycentric @ ug[mech.contact.node_indices]
            indent = float(-np.asarray(mech.contact.normal, float) @ u_c)
        closure = mech.object_width - float(opening) + 2.0 * indent
        return max(0.0, closure) / mech.closure_compliance

    def __call__(self, lam: float, R_world_from_local=None) -> np.ndarray:
        mech = self.mech
        if not self.linear:
            return mech.displacement(lam, R_world_from_local)
        u = self.gravity(R_world_from_local)
        if lam > 0.0:
            c = np.asarray(mech.contact_local, float)
            if self._key != c.tobytes():
                self._u1, _ = mech.model.normal_contact_response(c)
                self._key = c.tobytes()
            u = u + float(lam) * self._u1
        return u


def scene_layout(cfg: dict) -> PandaSceneLayout:
    """Scene layout from ``cfg["scene"]``; the pedestal sits under the configured object position."""
    lay = PandaSceneLayout.from_dict(cfg.get("scene"))
    arm = cfg.get("arm", {})
    lay.pedestal_center = tuple(float(x) for x in arm.get("object_xy", lay.pedestal_center))
    lay.pedestal_height = float(arm.get("table_z", lay.pedestal_height))
    return lay


def panda_frame(
    sim,
    *,
    forces: bool = True,
    newton_to_m: float = 0.012,
    T_ee: np.ndarray | None = None,
    q_arm: np.ndarray | None = None,
    opening: float | None = None,
    object_center: np.ndarray | None = None,
    object_R: np.ndarray | None = None,
    deform_scale: float = 1.0,
    force_style: str = "contact",
    displacement=None,
) -> PandaFrame:
    """Frame of the current sim state (keyword overrides render a different state of the same scene).

    ``deform_scale`` > 1 exaggerates the drawn finger deformation (display only; the colour map
    keeps the true |u|). Each finger then slides along the jaw axis by the extra contact-point
    displacement, so the contact point stays on the object instead of lifting off it.

    ``force_style="outside"`` draws the normal forces as arrows pressing on each finger's outer face
    toward the object (measured above, ground truth below), so the object does not hide
    them; ``"contact"`` keeps the viewer convention (tip at the contact, above the object). Measured
    (feedback) red, ground truth black; the measured arrow is left out for ``"gt"`` feedback.

    ``displacement``: a :class:`SuperposedDisplacement` replacing ``sim.mech.displacement`` and
    ``force_from_opening`` (live window: no sparse solve per frame).
    """
    mech, st, est = sim.mech, sim.grasp.state, sim.feedback
    mesh, world = mech.model.mesh, mech.world
    q = sim.q if q_arm is None else np.asarray(q_arm, float)
    T = sim.arm.fk(q) if T_ee is None else np.asarray(T_ee, float)
    w = st.opening if opening is None else float(opening)
    R = T[:3, :3]
    lam = (mech.force_from_opening if displacement is None else displacement.force_from_opening)(w, R)
    u_loc = (mech.displacement if displacement is None else displacement)(lam, R)
    k = float(deform_scale)
    u_show = k * u_loc
    nodes_L = world.left_nodes(mesh.nodes, w, T_ee=T) + world.left_disp(u_show, T)
    nodes_R = world.right_nodes(mesh.nodes, w, T_ee=T) + world.right_disp(u_show, T)
    if k != 1.0:
        i_c = int(np.argmin(np.linalg.norm(mesh.nodes - mech.contact_local, axis=1)))
        jaw = T[:3, 1]
        shift_L = (1.0 - k) * float(world.left_disp(u_loc[i_c:i_c + 1], T)[0] @ jaw) * jaw
        shift_R = (1.0 - k) * float(world.right_disp(u_loc[i_c:i_c + 1], T)[0] @ jaw) * jaw
        nodes_L = nodes_L + shift_L
        nodes_R = nodes_R + shift_R
    umag = np.linalg.norm(u_loc, axis=1)
    fr = PandaFrame(
        q_arm=q, nodes_left=nodes_L, nodes_right=nodes_R, umag_left=umag, umag_right=umag,
        object_center=sim.object_center() if object_center is None else np.asarray(object_center, float),
        object_R=sim.object_R if object_R is None else np.asarray(object_R, float),
        object_size=mech.object_size_at(lam),
    )
    if forces and lam > 1e-6 and force_style == "outside":
        gap, dz = 1.5e-3, 4.0e-3
        c_est = est.last_contact_local if est.last_contact_local is not None else mech.contact_local
        nL, nR = transform_vectors(T, np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]))
        draw = [(lam, mech.contact_local, -dz, OUT_GT_RGBA, 0.0028)]
        if est.mode != "gt" and st.lam_meas > 1e-6:
            draw.append((float(st.lam_meas), c_est, +dz, OUT_EST_RGBA, 0.0034))
        for f, c, oz, rgba, width in draw:
            k = _outer_node(mesh, float(c[0]), float(c[2]) + oz)
            for nodes, nrm in ((nodes_L, nL), (nodes_R, nR)):
                tip = nodes[k] - gap * nrm
                v = f * nrm * newton_to_m  # the finger pushes the object along +n
                fr.arrows.append((tip - v, v, rgba, width))
    elif forces and lam > 1e-6:
        # forces on the fingers, drawn with the tip at the contact (viewer convention)
        cL = world.left_contact_world(mech.contact_local, w, T_ee=T)
        cR = world.right_contact_world(mech.contact_local, w, T_ee=T)
        nL, nR = transform_vectors(T, np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]))
        # drawn above the object (which hides the contact itself): GT 9 mm, estimate 14 mm over it
        up = T[:3, 2]
        for c, nrm in ((cL, nL), (cR, nR)):
            v = -lam * nrm * newton_to_m
            fr.arrows.append((c - v + 0.009 * up, v, GT_RGBA))
        if est.mode != "gt" and st.lam_meas > 1e-6:
            c_est = est.last_contact_local if est.last_contact_local is not None else mech.contact_local
            ce = world.left_contact_world(c_est, w, T_ee=T)
            v = -st.lam_meas * nL * newton_to_m
            fr.arrows.append((ce - v + 0.014 * up, v, EST_RGBA))
    return fr
