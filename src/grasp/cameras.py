"""Cameras of the grasp scene: one fixed in the world, optionally one fixed to the gripper.

* :func:`camera_from_config` – pinhole :class:`~src.visualization.camera.ObservationCamera` from a dict
  (defaults: a desk camera looking at the stick-arm workspace).
* :class:`GripperCamera` – a camera rigidly attached to the gripper; its pose is given in the
  end-effector (flange) frame and :meth:`GripperCamera.at` places it for a flange pose ``T_ee``.
* :class:`SceneCameras` – both, from the ``cameras:`` block of a grasp config::

      cameras:
        fixed:   {position: [...], target: [...], up: [0, 0, 1], fov_y_deg: 42, image_width: 480, image_height: 360}
        gripper: {position: [...], target: [...], fov_y_deg: 55, ...}   # in the EE frame, optional

The renderers below draw what such a camera sees:

* :class:`PandaCameraRenderer` – the Panda scene (``src.rendering.scene_renderer``), ``style="camera"``;
  :func:`panda_camera_frame` builds its input from a grasp state (true deformation, no arrows);
* :class:`GraspSceneRenderer` / :class:`RemoteGraspRenderer` – the stick-arm scene (two fingers, box,
  table) with the Taichi synthetic camera, in this process or in a child process (the interactive Taichi
  viewer owns the only GGUI window a process may have); :func:`compose_grasp_scene` builds the input.
"""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from ..geometry.primitives import box_mesh
from ..visualization.camera import ObservationCamera
from ..visualization.state import ObjectGeometry

ObjectTuple = tuple[np.ndarray, np.ndarray, tuple[float, float, float]]  # (vertices, faces, rgb)


# ---------------------------------------------------------------- camera poses
def camera_from_config(cfg: Mapping[str, Any] | None = None) -> ObservationCamera:
    """Pinhole camera from a dict; missing keys: desk camera looking at the grasp workspace from −y / +z."""
    c = dict(cfg or {})
    return ObservationCamera(
        position=np.asarray(c.get("position", [0.26, -0.20, 0.15]), float),
        target=np.asarray(c.get("target", [0.28, -0.01, 0.02]), float),
        up=np.asarray(c.get("up", [0.0, 0.0, 1.0]), float),
        fov_y_deg=float(c.get("fov_y_deg", 42.0)),
        image_width=int(c.get("image_width", 320)),
        image_height=int(c.get("image_height", 240)),
        near=float(c.get("near", 0.06)),
        far=float(c.get("far", 0.60)),
        name=str(c.get("name", "world_cam")),
    )


def resize_camera(camera: ObservationCamera, width: int, height: int, suffix: str = "_nn") -> ObservationCamera:
    """Copy of ``camera`` at another image resolution (same pose and field of view)."""
    return ObservationCamera(
        position=camera.position.copy(), target=camera.target.copy(), up=camera.up.copy(),
        fov_y_deg=float(camera.fov_y_deg), image_width=int(width), image_height=int(height),
        near=float(camera.near), far=float(camera.far), name=f"{camera.name}{suffix}",
    )


@dataclass
class GripperCamera:
    """Camera fixed to the gripper. ``pose``: ``position``, ``target`` [m] in the EE frame, ``up`` (world
    frame unless ``up_in_ee: true``) and the intrinsics of :func:`camera_from_config`."""

    pose: dict

    def at(self, T_ee: np.ndarray) -> ObservationCamera:
        """The camera for flange pose ``T_ee``."""
        c = dict(self.pose)
        R, t = np.asarray(T_ee, float)[:3, :3], np.asarray(T_ee, float)[:3, 3]
        c["position"] = R @ np.asarray(c["position"], float) + t
        c["target"] = R @ np.asarray(c["target"], float) + t
        c["up"] = R @ np.asarray(c.get("up", [0.0, 0.0, 1.0]), float) if c.get("up_in_ee", False) else \
            np.asarray(c.get("up", [0.0, 0.0, 1.0]), float)
        c.setdefault("name", "wrist_cam")
        return camera_from_config(c)


@dataclass
class SceneCameras:
    """The fixed scene camera and the optional gripper camera of a grasp config (``cameras:``)."""

    fixed: ObservationCamera | None = None
    gripper: GripperCamera | None = None

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any] | None) -> "SceneCameras":
        c = dict((cfg or {}).get("cameras") or {})
        return cls(fixed=camera_from_config(c["fixed"]) if c.get("fixed") else None,
                   gripper=GripperCamera(dict(c["gripper"])) if c.get("gripper") else None)

    def gripper_at(self, T_ee: np.ndarray) -> ObservationCamera | None:
        return None if self.gripper is None else self.gripper.at(T_ee)


# ---------------------------------------------------------------- scene composition
@dataclass
class GraspSceneAppearance:
    """Fixed colours of the stick-arm camera scene.

    ``photoreal``: optional settings of an image post-process applied by the caller (kept here so a
    stored appearance round-trips; the simulator itself does not apply it).
    """

    finger_color: tuple[float, float, float] = (0.75, 0.75, 0.78)
    object_color: tuple[float, float, float] = (0.85, 0.45, 0.18)
    table_color: tuple[float, float, float] = (0.35, 0.35, 0.38)
    background_color: tuple[float, float, float] = (0.10, 0.11, 0.13)
    ambient: tuple[float, float, float] = (0.35, 0.35, 0.35)
    light_color: tuple[float, float, float] = (0.8, 0.8, 0.8)
    light_offset: tuple[float, float, float] = (0.0, 0.0, 0.15)  # relative to the camera position [m]
    image_noise_std: float = 0.01
    photoreal: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "GraspSceneAppearance":
        d = dict(d or {})
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            # silently dropping a key here once removed a post-process at deployment only
            raise ValueError(f"unknown scene appearance keys: {sorted(unknown)}")
        kw: dict[str, Any] = {}
        for k in cls.__dataclass_fields__:
            if k in d:
                v = d[k]
                if k == "photoreal":
                    kw[k] = None if v is None else dict(v)
                else:
                    kw[k] = tuple(float(x) for x in v) if isinstance(v, (list, tuple)) else float(v)
        return cls(**kw)


def two_finger_faces(mesh) -> np.ndarray:
    """Surface triangles of left + right finger (right finger nodes offset by N)."""
    return np.concatenate([mesh.surface_faces, mesh.surface_faces + mesh.n_nodes], axis=0)


def compose_grasp_scene(
    mech,
    u_local: np.ndarray,
    opening: float,
    T_ee: np.ndarray,
    object_center: np.ndarray,
    object_R: np.ndarray | None,
    *,
    table_center: np.ndarray,
    table_size: np.ndarray,
    appearance: GraspSceneAppearance,
) -> tuple[np.ndarray, list[ObjectTuple]]:
    """World-frame deformed nodes of both fingers plus object / table triangles.

    Mirrors :func:`src.grasp.scene.build_grasp_state` (both fingers carry the
    same load, the right one mirrored).
    """
    mesh, world = mech.model.mesh, mech.world
    u_local = np.asarray(u_local, float).reshape(-1, 3)
    nodes_L = world.left_nodes(mesh.nodes, opening, T_ee=T_ee) + world.left_disp(u_local, T_ee)
    nodes_R = world.right_nodes(mesh.nodes, opening, T_ee=T_ee) + world.right_disp(u_local, T_ee)
    nodes = np.concatenate([nodes_L, nodes_R], axis=0)
    R = np.eye(3) if object_R is None else np.asarray(object_R, float)
    lam = mech.force_from_opening(opening, np.asarray(T_ee, float)[:3, :3])
    ov, of = box_mesh(np.zeros(3), mech.object_size_at(lam))
    ov = ov @ R.T + np.asarray(object_center, float)
    tv, tf = box_mesh(np.asarray(table_center, float), np.asarray(table_size, float))
    return nodes, [(ov, of, appearance.object_color), (tv, tf, appearance.table_color)]


def panda_camera_frame(mech, q_arm: np.ndarray, u_local: np.ndarray, opening: float, T_ee: np.ndarray,
                       object_center, object_R):
    """:class:`~src.rendering.scene_renderer.PandaFrame` of a state with the *true* deformation (no
    display scale, no arrows)."""
    from ..rendering.scene_renderer import PandaFrame

    mesh, world = mech.model.mesh, mech.world
    u = np.asarray(u_local, float).reshape(-1, 3)
    T = np.asarray(T_ee, float)
    lam = mech.force_from_opening(opening, T[:3, :3])
    umag = np.linalg.norm(u, axis=1)
    return PandaFrame(
        q_arm=np.asarray(q_arm, float), umag_left=umag, umag_right=umag,
        nodes_left=world.left_nodes(mesh.nodes, opening, T_ee=T) + world.left_disp(u, T),
        nodes_right=world.right_nodes(mesh.nodes, opening, T_ee=T) + world.right_disp(u, T),
        object_center=np.asarray(object_center, float),
        object_R=np.eye(3) if object_R is None else np.asarray(object_R, float),
        object_size=mech.object_size_at(lam),
    )


# ---------------------------------------------------------------- renderers
@dataclass
class PandaCameraRenderer:
    """Camera frames of the Panda scene: :class:`PandaSceneRenderer` (owned by the caller)
    through ``camera`` with ``style="camera"`` and Gaussian image noise.

    ``q_arm_fn`` returns the Panda joint angles of the state being rendered (in a running simulation:
    the arm's current ``q``)."""

    renderer: Any  # src.rendering.scene_renderer.PandaSceneRenderer
    camera: ObservationCamera
    noise_std: float = 0.01
    q_arm_fn: Any = None

    def render(self, frame, *, seed: int) -> np.ndarray:
        self.renderer.set_frame(frame)
        return self.renderer.render(self.camera.image_width, self.camera.image_height, self.camera, style="camera",
                                    noise_std=self.noise_std, rng=np.random.default_rng(seed))

    def render_view(self, camera: ObservationCamera, *, seed: int) -> np.ndarray:
        """Another camera (e.g. the gripper camera) on the frame set by the last :meth:`render`."""
        return self.renderer.render(camera.image_width, camera.image_height, camera, style="camera",
                                    noise_std=self.noise_std, rng=np.random.default_rng(seed))

    def close(self) -> None:  # the scene renderer belongs to the caller
        pass


class GraspSceneRenderer:
    """In-process off-screen renderer for the composed stick-arm scene (needs a GGUI window)."""

    def __init__(self, width: int, height: int, n_nodes_total: int, faces: np.ndarray, appearance: GraspSceneAppearance) -> None:
        from ..rendering.synthetic_camera import RenderAppearance, SyntheticCameraRenderer

        self._RenderAppearance = RenderAppearance
        self.r = SyntheticCameraRenderer(int(width), int(height))
        self.r.set_mesh(int(n_nodes_total), np.asarray(faces))
        self.ap = appearance

    def render(
        self,
        nodes: np.ndarray,
        camera: ObservationCamera,
        objects: list[ObjectTuple],
        *,
        light_position: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        ap = self._RenderAppearance(
            finger_color=self.ap.finger_color, background_color=self.ap.background_color, ambient=self.ap.ambient,
            light_position=(camera.position + np.asarray(self.ap.light_offset, float)) if light_position is None else np.asarray(light_position, float),
            light_color=self.ap.light_color, image_noise_std=float(self.ap.image_noise_std),
        )
        objs = [ObjectGeometry(v, f, color=tuple(c)) for v, f, c in objects]
        img = self.r.render(np.asarray(nodes, float), camera, ap, objects=objs, rng=rng)
        return np.round(255.0 * img).astype(np.uint8)

    def close(self) -> None:
        self.r.destroy()


def _remote_worker(conn, width, height, n_nodes_total, faces, ap_dict) -> None:  # pragma: no cover - subprocess
    import os

    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    try:
        rend = GraspSceneRenderer(width, height, n_nodes_total, faces, GraspSceneAppearance.from_dict(ap_dict))
        conn.send(("ready", None))
    except Exception as e:  # noqa: BLE001
        conn.send(("error", repr(e)))
        return
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            break
        if msg is None:
            break
        try:
            nodes, cam_dict, objects, seed = msg
            cam = ObservationCamera.from_config(cam_dict)
            img = rend.render(nodes, cam, objects, rng=np.random.default_rng(seed))
            conn.send(("ok", img))
        except Exception as e:  # noqa: BLE001
            conn.send(("error", repr(e)))
    rend.close()


class RemoteGraspRenderer:
    """Same rendering as :class:`GraspSceneRenderer`, executed in a child process."""

    def __init__(self, width: int, height: int, n_nodes_total: int, faces: np.ndarray, appearance: GraspSceneAppearance) -> None:
        ctx = mp.get_context("spawn")
        self._conn, child = ctx.Pipe()
        self._proc = ctx.Process(
            target=_remote_worker,
            args=(child, int(width), int(height), int(n_nodes_total), np.asarray(faces), appearance.to_dict()),
            daemon=True,
        )
        self._proc.start()
        status, payload = self._conn.recv()
        if status != "ready":
            raise RuntimeError(f"remote grasp renderer failed to start: {payload}")

    def render(self, nodes: np.ndarray, camera: ObservationCamera, objects: list[ObjectTuple], *, seed: int = 0) -> np.ndarray:
        cam_dict = camera.to_dict()
        objs = [(np.asarray(v, np.float32), np.asarray(f, np.int32), tuple(float(x) for x in c)) for v, f, c in objects]
        self._conn.send((np.asarray(nodes, np.float32), cam_dict, objs, int(seed)))
        status, payload = self._conn.recv()
        if status != "ok":
            raise RuntimeError(f"remote grasp renderer error: {payload}")
        return payload

    def close(self) -> None:
        try:
            self._conn.send(None)
        except (BrokenPipeError, OSError):
            pass
        self._proc.join(timeout=3.0)
        if self._proc.is_alive():
            self._proc.terminate()
