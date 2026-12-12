"""Shared pieces of the granular (MPM) and liquid (LBM) examples: scripted Panda, finger boxes, box meshes.

The FEM examples run the grasp loop of :mod:`src.grasp.object_grasp` (an object that is squeezed and
lifted); the MPM and LBM engines couple to the robot differently (kinematic oriented boxes that push
material, :class:`~src.native.boxes.OrientedBox`), so these examples script the arm and the jaws
themselves and use the helpers here:

* :func:`smoothstep`, :class:`PoseTrack`: end-effector poses between keyframes (smoothstep or linear
  in time, linear in position, rotation about a fixed axis).
* :class:`ScriptedPanda`: the Panda (:class:`~src.robot.panda.PandaArm`) and its rigid finger pads
  (:class:`~src.grasp.panda_pads.PandaPads`), joint configuration found by damped least-squares IK and
  then tracked incrementally; the pad-midpoint frame and the finger link frames for a jaw gap.
* :func:`finger_boxes`: the two Panda finger links as two oriented boxes each (fingertip with the
  black pad, finger body), fitted to the visual meshes ``finger_0.obj`` / ``finger_1.obj``.
* :func:`rigid_twist`: linear and angular velocity that take one box pose to the next in ``dt`` (the
  engines advance kinematic boxes with their velocities inside a control step).
* :class:`Container`: an open box held between the pads (plates, pose from the pad pose, inside test).
* :func:`box_mesh`, :func:`box_surface`, :func:`glass_boxes`: triangles of oriented boxes, drawn as an
  opaque :class:`~src.rendering.scene_renderer.SurfaceMesh` or as translucent glass (a mesh-only
  :class:`~src.rendering.iso_surface.FluidSurface`); no renderer change needed.
* :class:`FrameStepper`: a :class:`~src.grasp.object_view.BackgroundStepper` whose sim also builds the
  frame to draw on the worker thread (particle copies, marching cubes), so the window thread only
  uploads and draws.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..robot.panda import Q_READY, PandaArm
from .arm import make_T, pose_error
from .object_view import BackgroundStepper
from .panda_pads import FINGER_BODIES, PandaPads

G = 9.81

# Finger link boxes in the finger body frame (x across the finger, y from the pad face outwards,
# z along the finger from the hand towards the tip), from the visual meshes: the fingertip with the
# black pad spans x ±9 mm, y 0 … 14.5 mm, z 35 … 54 mm; the finger body x ±10.5 mm, y 10 … 26 mm,
# z 0 … 35 mm (the finger is thicker near the hand). Centre and half extents [m].
FINGER_BOX_PARTS = (
    ("tip", (0.0, 0.00725, 0.0445), (0.009, 0.00725, 0.0095)),
    ("body", (0.0, 0.018, 0.0175), (0.0105, 0.008, 0.0175)),
)


def smoothstep(x: float) -> float:
    x = min(max(float(x), 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def smoothstep5(x: float) -> float:
    """Quintic smootherstep: rest to rest with zero acceleration at both ends (C2), for the dynamic arm."""
    x = min(max(float(x), 0.0), 1.0)
    return x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)


def linear_blend(x: float, b: float = 0.15) -> float:
    """Constant speed with quintic (C2) speed ramps over the first and last fraction ``b`` of the segment, starting
    and ending at rest; middle speed ``1 / (1 - b)`` of the plain linear profile (same duration, same end points)."""
    x = min(max(float(x), 0.0), 1.0)
    vm = 1.0 / (1.0 - b)
    ramp = lambda u: vm * b * u ** 4 * (2.5 - 3.0 * u + u * u)   # integral of the smootherstep speed ramp
    if x <= b:
        return ramp(x / b)
    if x >= 1.0 - b:
        return 1.0 - ramp((1.0 - x) / b)
    return vm * (0.5 * b + (x - b))


EASES = {"smooth": smoothstep, "smooth5": smoothstep5, "linear_blend": linear_blend}


def rot_axis(axis, angle: float) -> np.ndarray:
    """Rotation matrix about ``axis`` (unit vector) by ``angle`` [rad] (Rodrigues)."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * K @ K


def rotvec(R: np.ndarray) -> np.ndarray:
    """Axis-angle vector of a rotation matrix (exact, also for large angles below pi)."""
    c = float(np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0))
    th = float(np.arccos(c))
    w = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-9:
        return w
    return w * (th / np.sin(th))


def rigid_twist(c0, R0, c1, R1, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Linear velocity of the centre and angular velocity (world frame) of a rigid motion from pose
    ``(c0, R0)`` to ``(c1, R1)`` in ``dt`` (constant twist)."""
    v = (np.asarray(c1, float) - np.asarray(c0, float)) / dt
    w = rotvec(np.asarray(R1, float) @ np.asarray(R0, float).T) / dt
    return v, w


@dataclass
class Key:
    """End-effector keyframe: time [s], pad-midpoint position [m] and grasp-frame rotation; ``ease``:
    time profile of the segment that ends at this key, ``"smooth"`` (smoothstep: starts and stops at
    rest) or ``"linear"`` (constant speed)."""

    t: float
    p: np.ndarray
    R: np.ndarray
    ease: str = "smooth"


class PoseTrack:
    """Piecewise motion between keyframes: in each segment the position moves on the straight line and
    the rotation about the fixed axis of ``R_a^T R_b`` with the same time profile (smoothstep, or
    linear for a key with ``ease="linear"``)."""

    def __init__(self, keys: list[Key]) -> None:
        self.keys = sorted(keys, key=lambda k: k.t)

    @property
    def t_end(self) -> float:
        return float(self.keys[-1].t)

    def __call__(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        ks = self.keys
        if t <= ks[0].t:
            return ks[0].p.copy(), ks[0].R.copy()
        for a, b in zip(ks[:-1], ks[1:]):
            if t <= b.t:
                x = (t - a.t) / max(b.t - a.t, 1e-12)
                s = min(max(x, 0.0), 1.0) if b.ease == "linear" else EASES[b.ease](x)
                w = rotvec(a.R.T @ b.R)
                th = float(np.linalg.norm(w))
                R = a.R if th < 1e-12 else a.R @ rot_axis(w / th, s * th)
                return a.p + s * (b.p - a.p), R
        return ks[-1].p.copy(), ks[-1].R.copy()


def top_down_rotation(yaw: float = 0.0) -> np.ndarray:
    """Grasp frame (columns: along the fingers, jaw axis, third axis) for fingers pointing down,
    jaw axis along world ``y`` rotated by ``yaw`` about ``z``."""
    jaw = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    along = np.array([0.0, 0.0, -1.0])
    return np.stack([along, jaw, np.cross(along, jaw)], axis=1)


class ScriptedPanda:
    """Panda arm with rigid fingers driven along a pad-midpoint trajectory.

    The grasp frame ``R`` has the columns (along the fingers, jaw axis, third axis), as the EE frame
    of :class:`~src.robot.panda.PandaArm`; the EE pose for a pad midpoint ``p`` is
    ``(R, p - R mid)`` with ``mid`` the pad midpoint in the EE frame."""

    def __init__(self, p0, R0, *, gap: float = 0.06) -> None:
        self.arm = PandaArm()
        self.pads = PandaPads(kin=self.arm.kin)
        self.mid = self.pads.center_in_ee(self.arm.T_hand_ee)
        self.gap = float(gap)
        # posture near the ready pose first (the null-space pull keeps the iteration from converging
        # tightly), then the exact pose without it
        q = self._converge(Q_READY.copy(), self.ee_pose(p0, R0), n=600, tol=1e-3, rot_tol=1e-3, null_space=True)
        self.q = self._converge(q, self.ee_pose(p0, R0), n=200)
        e = pose_error(self.arm.fk(self.q), self.ee_pose(p0, R0))
        if np.linalg.norm(e[:3]) > 1e-4:
            raise RuntimeError(f"start pose not reachable (IK error {1e3 * np.linalg.norm(e[:3]):.2f} mm)")

    def ee_pose(self, p, R) -> np.ndarray:
        R = np.asarray(R, float)
        return make_T(R, np.asarray(p, float) - R @ self.mid)

    def _converge(self, q, T_des, *, n: int = 50, tol: float = 1e-7, rot_tol: float = 1e-7,
                  null_space: bool = False) -> np.ndarray:
        for _ in range(n):
            e = pose_error(self.arm.fk(q), T_des)
            if np.linalg.norm(e[:3]) < tol and np.linalg.norm(e[3:]) < rot_tol:
                break
            q, _ = self.arm.ik_step(q, T_des, damping=1e-4 if not null_space else 2e-3, max_dq=0.05,
                                    q_pref=Q_READY if null_space else None)
        return q

    def track(self, p, R) -> None:
        """Move the arm to the pad midpoint ``p`` and grasp rotation ``R`` (small step from the last pose)."""
        self.q = self._converge(self.q, self.ee_pose(p, R))

    @property
    def finger_joint(self) -> float:
        return self.pads.joint_for_gap(self.gap)

    def finger_frames(self, q=None, gap=None) -> dict:
        q = self.q if q is None else q
        gap = self.gap if gap is None else gap
        return self.arm.kin.body_frames(q, self.pads.joint_for_gap(gap))

    def mid_frame(self, q=None) -> tuple[np.ndarray, np.ndarray]:
        """World pad midpoint and grasp rotation of the current (or given) arm configuration."""
        T = self.arm.fk(self.q if q is None else q)
        return T[:3, 3] + T[:3, :3] @ self.mid, T[:3, :3].copy()

    def pad_normals(self, q=None, gap=None) -> dict[str, np.ndarray]:
        """Unit normal of each pad face, pointing from the pad towards the other finger."""
        F = self.finger_frames(q, gap)
        return {n.replace("_finger", ""): -F[n][:3, 1] for n in FINGER_BODIES}


def finger_boxes(frames: dict, parts=FINGER_BOX_PARTS) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """``(name, centre, R, half extents)`` of the finger link boxes (left tip, left body, right tip,
    right body) for the body frames ``frames`` (:meth:`ScriptedPanda.finger_frames`)."""
    out = []
    for body in FINGER_BODIES:
        T = frames[body]
        side = body.replace("_finger", "")
        for part, c, h in parts:
            out.append((f"{side}_{part}", T[:3, 3] + T[:3, :3] @ np.asarray(c), T[:3, :3].copy(), np.asarray(h, float)))
    return out


#: container frame → grasp frame of a held container (``v_grasp = M v_container``). ``"side"``: the
#: fingers point along the container's x (they reach in from behind its back wall), its y is the jaw
#: axis, its z (up) the grasp frame's third axis; a turn of the last joint (about the finger axis)
#: tips the container sideways. ``"top"``: the fingers point down (against the container's z), its x
#: is the grasp frame's third axis.
M_GRASP = {"side": np.eye(3), "top": np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])}


@dataclass
class Container:
    """Rigid open box held between the Panda's pads on its two side walls (``±y``).

    Container frame: origin at the centre of the inner floor (top face of the floor plate), ``x``
    forward, ``y`` across (the jaw axis of the gripper), ``z`` up. ``inner`` = inner size (x, y, z)
    [m], ``wall`` = plate thickness; ``front=False`` leaves out the ``+x`` wall (a scoop). The pads
    clamp the side walls with their centres at ``grip`` = (x, z) in the container frame; ``grasp``:
    how the hand holds it (:data:`M_GRASP`)."""

    inner: tuple = (0.06, 0.044, 0.06)
    wall: float = 0.004
    front: bool = True
    grip: tuple = (0.0, 0.04)
    grasp: str = "side"
    pitch_deg: float = 0.0   # side grasp turned about the jaw axis (the pad normal): the fingers point forward and
                             # down by this angle, the hand rises behind the cup (90: the top grasp); 0: unchanged

    @property
    def M(self) -> np.ndarray:
        if self.pitch_deg == 0.0:
            return M_GRASP[self.grasp]
        if self.grasp != "side":
            raise ValueError("pitch_deg applies to the side grasp")
        b = np.radians(self.pitch_deg)
        c, s = np.cos(b), np.sin(b)
        return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])

    @property
    def outer_width(self) -> float:
        """Outer size across (``y``): the pad gap that holds the container."""
        return float(self.inner[1] + 2.0 * self.wall)

    def parts(self) -> list[tuple[str, np.ndarray, np.ndarray]]:
        """``(name, centre, half extents)`` of the plates in the container frame."""
        lx, ly, lz = self.inner
        t = self.wall
        out = [("floor", (0.0, 0.0, -0.5 * t), (0.5 * lx + t, 0.5 * ly + t, 0.5 * t)),
               ("back", (-0.5 * (lx + t), 0.0, 0.5 * lz), (0.5 * t, 0.5 * ly + t, 0.5 * lz)),
               ("left", (0.0, 0.5 * (ly + t), 0.5 * lz), (0.5 * lx, 0.5 * t, 0.5 * lz)),
               ("right", (0.0, -0.5 * (ly + t), 0.5 * lz), (0.5 * lx, 0.5 * t, 0.5 * lz))]
        if self.front:
            out.insert(1, ("front", (0.5 * (lx + t), 0.0, 0.5 * lz), (0.5 * t, 0.5 * ly + t, 0.5 * lz)))
        return [(n, np.asarray(c, float), np.asarray(h, float)) for n, c, h in out]

    def world_parts(self, c, R) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
        """``(name, centre, R, half extents)`` of the plates for the container pose ``(c, R)``."""
        c, R = np.asarray(c, float), np.asarray(R, float)
        return [(n, c + R @ cl, R.copy(), h) for n, cl, h in self.parts()]

    def grip_point(self) -> np.ndarray:
        return np.array([self.grip[0], 0.0, self.grip[1]])

    def pad_pose(self, c, R) -> tuple[np.ndarray, np.ndarray]:
        """Pad midpoint and grasp rotation that hold the container at pose ``(c, R)``."""
        R = np.asarray(R, float)
        return np.asarray(c, float) + R @ self.grip_point(), R @ self.M.T

    def pose_from_pads(self, p, R_grasp) -> tuple[np.ndarray, np.ndarray]:
        """Container pose held by pads at midpoint ``p`` with grasp rotation ``R_grasp``."""
        R = np.asarray(R_grasp, float) @ self.M
        return np.asarray(p, float) - R @ self.grip_point(), R

    def inside(self, P_local: np.ndarray, *, open_top: float = 0.0) -> np.ndarray:
        """Points (container frame) inside the inner volume (``open_top``: also this far above the rim)."""
        lx, ly, lz = self.inner
        x, y, z = P_local[:, 0], P_local[:, 1], P_local[:, 2]
        xmax = 0.5 * lx if self.front else 0.5 * lx + self.wall
        return (x > -0.5 * lx) & (x < xmax) & (np.abs(y) < 0.5 * ly) & (z > 0.0) & (z < lz + open_top)


def box_mesh(center, R, half) -> tuple[np.ndarray, np.ndarray]:
    """Vertices and triangles of the oriented box (outward winding)."""
    from ..rendering import meshes as M

    m = M.box(np.zeros(3), 2.0 * np.asarray(half, float))
    V = m.vertices @ np.asarray(R, float).T + np.asarray(center, float)
    return V, m.faces


def box_surface(center, R, half, rgb=(0.3, 0.3, 0.33)):
    """An oriented box as a flat-shaded :class:`~src.rendering.scene_renderer.SurfaceMesh`."""
    from ..rendering.scene_renderer import SurfaceMesh

    V, F = box_mesh(center, R, half)
    return SurfaceMesh(V, F, rgb=tuple(rgb), smooth=False)


def merged_boxes(boxes) -> tuple[np.ndarray, np.ndarray]:
    """One mesh of several ``(centre, R, half)`` boxes."""
    Vs, Fs, n = [], [], 0
    for c, R, h in boxes:
        V, F = box_mesh(c, R, h)
        Vs.append(V)
        Fs.append(F + n)
        n += len(V)
    return np.concatenate(Vs), np.concatenate(Fs)


GLASS_RGB = (0.80, 0.86, 0.90)


def glass_boxes(boxes, *, rgb=GLASS_RGB, opacity: float = 0.28, name: str = "Container"):
    """Several ``(centre, R, half)`` boxes drawn as one translucent glass-like surface: a mesh-only
    :class:`~src.rendering.iso_surface.FluidSurface`, which the renderer blends after the opaque scene
    with a Fresnel term (OpenGL; Taichi: screen-door stipple), so the material inside stays visible."""
    from ..rendering.iso_surface import FluidSurface

    V, F = merged_boxes(boxes)
    return FluidSurface(mesh=(V, F), rgb=tuple(rgb), opacity=float(opacity), specular=0.6, shininess=64.0,
                        name=name)


class FrameStepper(BackgroundStepper):
    """:class:`~src.grasp.object_view.BackgroundStepper` for a sim with ``build_frame()``: after each step
    the worker thread builds the next frame (copies of the particle positions, the liquid surface by
    marching cubes) and :attr:`frame` hands the latest one to the window thread."""

    def __init__(self, sim) -> None:
        super().__init__(sim)
        self.frame = sim.build_frame()

    def _run(self) -> None:
        import time

        t = time.perf_counter()
        try:
            self.sim.step()
        except BaseException as e:  # keep the window alive, report at the end
            self.error = e
        finally:
            self.step_wall += time.perf_counter() - t
        try:
            self.frame = self.sim.build_frame()  # drawing data, off the window thread (not physics time)
        except BaseException as e:  # noqa: BLE001
            self.error = e
