"""Renderer of the Panda grasp scene: robot meshes, table, object, deformed FEM fingers, force arrows.

Our own GPU rasteriser (:mod:`src.rendering.raster`, Taichi kernels) draws a state computed
elsewhere; nothing here touches the mechanics. The scene:

* the Franka Panda from the Menagerie meshes (visual meshes, or the collision meshes in blue),
  posed by our forward kinematics (:mod:`src.robot.panda`);
* floor (checker), table with legs, an optional pedestal, and the object (a box of the simulated
  size, or a textured scanned household object);
* the two compliant fingers as their deformed FEM surface meshes, either plain (camera frames) or
  coloured by ``|u|`` (white → red by default), or the Panda's own rigid fingers
  (``panda_fingers=True``, posed by the finger slide joints ``PandaFrame.finger_opening``);
* force arrows and, optionally, a camera frustum (figures only);
* extra deformable surface meshes given per frame (:class:`SurfaceMesh`, e.g. a soft object),
  coloured plain or by a per-vertex scalar;
* granular material as particle spheres (:class:`~src.rendering.particles.ParticleSet`, e.g. MPM
  sand or gravel; material colour, per-particle colours or a scalar through a colour map) and
  free-surface liquids (:class:`~src.rendering.iso_surface.FluidSurface`: the 0.5 iso-surface of an
  LBM fill fraction by marching cubes, clear, tinted translucent or opaque water, optionally coloured
  by speed),
  given per frame in ``PandaFrame.particles`` / ``PandaFrame.fluids``.

Cameras: an :class:`~src.visualization.camera.ObservationCamera` (pinhole, vertical field of view,
principal point at the image centre, pixel ``(i, j)`` centred at ``(i + 0.5, j + 0.5)``, the same
``K`` as ``ObservationCamera.intrinsics()``) or a :class:`FreeCamera` (look-at point, distance,
azimuth, elevation) for overview and close-up shots.

Labels (``render(..., labels=True)``): per pixel 0 room / background, 1 robot, 2 fingers,
3 object, 4 arrows and frustum, 5 + k the k-th extra surface, then (continuing the count) the
particle sets, then the fluid surfaces of the frame, in list order (:meth:`PandaSceneRenderer.labels_of`).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Mapping

import numpy as np

from ..robot.panda import EE_OFFSET, FINGER_BODIES, PandaKinematics
from ..visualization.camera import ObservationCamera
from ..visualization.colormap import colormap
from . import meshes as M
from .iso_surface import FluidSurface
from .particles import ParticleSet
from .scanned_object import ScannedObject
from .scene_params import (FLAG_CHECKER, FLAG_CMAP, FLAG_STIPPLE, P_AMB, P_CAM, P_CHK, P_CHK1, P_CHK2, P_CX, P_CY,
                           P_FILLC, P_FILLD, P_FX, P_FY, P_HEADC, P_HEADS, P_KEYC, P_KEYD, P_KEYS, P_L, P_LO, P_NEAR,
                           P_R, P_SBIAS, P_SIZE, P_SKYB, P_SKYT, P_SOFF, P_SON, P_SPCF, P_T, Material)

LABEL_ROOM, LABEL_ROBOT, LABEL_FINGERS, LABEL_OBJECT, LABEL_OVERLAY, LABEL_SURFACE0 = 0, 1, 2, 3, 4, 5
COLLISION_RGB = (0.25, 0.55, 0.95)
DEFAULT_FOVY = 45.0
NEAR = 0.01  # [m] near plane of every view
BACKEND_ENV = "SIM_RENDERER"  # environment override of the renderer backend: gl, taichi or auto
BACKENDS = ("auto", "gl", "taichi")


def resolve_backend(backend: str | None = None) -> str:
    """The backend to use: ``backend`` if given, else ``$SIM_RENDERER``, else ``"auto"``;
    ``"auto"`` means OpenGL when a context can be created (:func:`.gl_backend.gl_available`),
    otherwise Taichi."""
    import os

    name = (backend or os.environ.get(BACKEND_ENV) or "auto").strip().lower()
    if name not in BACKENDS:
        raise ValueError(f"renderer backend must be one of {BACKENDS}, got {name!r}")
    if name == "auto":
        try:
            from .gl_backend import gl_available
        except ImportError:  # moderngl not installed
            return "taichi"
        return "gl" if gl_available() else "taichi"
    return name


def make_rasterizer(backend: str | None = None, *, shadow_res: int = 4096):
    """Rasteriser of the resolved backend: :class:`.gl_backend.GLRasterizer` (OpenGL) or
    :class:`.raster.Rasterizer` (Taichi kernels)."""
    name = resolve_backend(backend)
    if name == "gl":
        from .gl_backend import GLRasterizer

        return GLRasterizer(shadow_res=shadow_res)
    from .raster import Rasterizer

    return Rasterizer(shadow_res=shadow_res)


@dataclass
class FreeCamera:
    """Orbit-style view camera: looks at ``lookat`` from ``distance`` away; ``azimuth`` [deg] about
    world z (0 = looking along +x), ``elevation`` [deg] (negative = looking down); vertical field
    of view ``fovy`` [deg]."""

    lookat: np.ndarray = field(default_factory=lambda: np.array([0.30, 0.0, 0.20]))
    distance: float = 1.5
    azimuth: float = 150.0
    elevation: float = -25.0
    fovy: float = DEFAULT_FOVY

    def __post_init__(self) -> None:
        self.lookat = np.asarray(self.lookat, float).reshape(3).copy()

    def basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(forward, up, right) unit vectors in the world frame."""
        az, el = np.radians(self.azimuth), np.radians(self.elevation)
        fwd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        up = np.array([-np.sin(el) * np.cos(az), -np.sin(el) * np.sin(az), np.cos(el)])
        return fwd, up, np.cross(fwd, up)

    @property
    def position(self) -> np.ndarray:
        return self.lookat - self.distance * self.basis()[0]

    def copy(self) -> "FreeCamera":
        return replace(self, lookat=self.lookat.copy())

    def project(self, p: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        """Pixel (u right, v down) of world point ``p`` in an image of ``size`` = (W, H)."""
        R, pos, fx, fy, cx, cy = view_params(self, *size)
        c = R @ (np.asarray(p, float) - pos)
        return np.array([fx * c[0] / c[2] + cx, fy * c[1] / c[2] + cy])


def view_params(camera, width: int, height: int):
    """(R_cw, position, fx, fy, cx, cy): world → camera rotation (OpenCV axes: x right, y down,
    z forward), centre, and pinhole intrinsics for a ``width`` × ``height`` image."""
    if isinstance(camera, ObservationCamera):
        R_wc, pos, fovy = camera.rotation_world_from_camera, camera.position, camera.fov_y_deg
    elif isinstance(camera, FreeCamera):
        fwd, up, right = camera.basis()
        R_wc, pos, fovy = np.stack([right, -up, fwd], axis=1), camera.position, camera.fovy
    else:
        raise TypeError(f"camera must be an ObservationCamera or a FreeCamera, got {type(camera).__name__}")
    f = 0.5 * height / np.tan(0.5 * np.radians(fovy))
    return R_wc.T, np.asarray(pos, float), f, f, 0.5 * width, 0.5 * height


@dataclass
class PandaSceneLayout:
    """Static scene around the Panda (SI units, world frame, table top at z = 0)."""

    table_center: tuple[float, float, float] = (0.30, 0.0, -0.02)
    table_size: tuple[float, float, float] = (1.0, 0.8, 0.04)
    pedestal_center: tuple[float, float] = (0.45, 0.0)
    pedestal_size: tuple[float, float] = (0.016, 0.016)  # footprint (x, y); height = pedestal_height
    pedestal_height: float = 0.06
    floor_z: float = -0.75
    finger_color: tuple[float, float, float] = (0.80, 0.80, 0.82)
    object_color: tuple[float, float, float] = (0.85, 0.45, 0.18)
    table_color: tuple[float, float, float] = (0.66, 0.67, 0.70)
    pedestal_color: tuple[float, float, float] = (0.30, 0.30, 0.33)
    colormap: str = "viridis"
    colormap_max_mm: float = 1.6

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> "PandaSceneLayout":
        d = dict(d or {})
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown scene keys: {sorted(unknown)}")
        kw = {k: (tuple(float(x) for x in v) if isinstance(v, (list, tuple)) else v) for k, v in d.items()}
        return cls(**kw)

    def to_dict(self) -> dict[str, Any]:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.__dict__.items()}


@dataclass
class SurfaceMesh:
    """An extra deformable surface drawn in one frame (world coordinates).

    ``scalar`` (V,): per-vertex value shown with the scene colour map (white → red by default)
    from 0 to ``scalar_max`` in figure styles; camera frames, or ``scalar=None``, use ``rgb``.
    ``smooth``: interpolated vertex normals (else flat facets)."""

    vertices: np.ndarray
    triangles: np.ndarray
    scalar: np.ndarray | None = None
    scalar_max: float = 1.0
    rgb: tuple[float, float, float] = (0.85, 0.45, 0.18)
    smooth: bool = True


@dataclass
class VehicleState:
    """A PX4 vehicle drawn in one frame (:mod:`src.aero.visual`): ``kind`` ``"x500"`` or ``"rc_cessna"``,
    ``transforms`` the (P, 4, 4) world transforms of its parts (:meth:`VehicleVisual.transforms`)."""

    kind: str
    transforms: np.ndarray


@dataclass
class PandaFrame:
    """Everything one rendered frame needs (world frame)."""

    q_arm: np.ndarray
    nodes_left: np.ndarray            # (N, 3) deformed FEM nodes
    nodes_right: np.ndarray
    umag_left: np.ndarray             # (N,) |u| [m] for the colour map
    umag_right: np.ndarray
    object_center: np.ndarray
    object_R: np.ndarray
    object_size: np.ndarray           # full extents (x, y, z) in the object frame
    finger_opening: float = 0.04      # Panda slide joints [m] each (drawn with ``panda_fingers=True``)
    arrows: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float, float]]] = field(default_factory=list)
    surfaces: list[SurfaceMesh] = field(default_factory=list)  # extra deformable meshes (see SurfaceMesh)
    draw_object: bool = True          # False: leave out the rigid object (e.g. a surface replaces it)
    particles: list[ParticleSet] = field(default_factory=list)  # granular material (see ParticleSet)
    fluids: list[FluidSurface] = field(default_factory=list)    # free-surface liquids (see FluidSurface)
    vehicles: list[VehicleState] = field(default_factory=list)  # PX4 aircraft (see VehicleState)


def _texture(path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"), np.float32) / 255.0


class PandaSceneRenderer:
    """Off-screen renderer for :class:`PandaFrame` states: OpenGL shaders (:mod:`.gl_backend`) by
    default, the Taichi rasteriser (:mod:`.raster`) when no OpenGL context is available or when
    asked for (``backend="taichi"`` or ``SIM_RENDERER=taichi``)."""

    fovy = DEFAULT_FOVY  # vertical field of view of the default free camera [deg]

    def __init__(self, surface_faces: np.ndarray | None, layout: PandaSceneLayout | None = None, *,
                 ee_offset: float | None = None, max_size: tuple[int, int] = (3840, 2160),
                 scanned: ScannedObject | None = None, shadow_res: int = 6144, backend: str | None = None,
                 panda_fingers: bool = False) -> None:
        """``surface_faces``: FEM finger surface triangles (node indices), or None for no FEM fingers.
        ``panda_fingers``: also draw the Panda's own rigid finger links (rigid gripper). ``scanned``: draw this
        textured mesh instead of the box object (no pedestal is drawn when ``layout.pedestal_height``
        is 0). ``backend``: ``"gl"``, ``"taichi"`` or ``"auto"`` (default: ``$SIM_RENDERER``, else
        auto, see :func:`resolve_backend`). ``ee_offset`` and ``max_size`` are accepted for
        compatibility (no effect)."""
        del ee_offset, max_size
        self.layout = L = layout or PandaSceneLayout()
        self.scanned = scanned
        self.r = make_rasterizer(backend, shadow_res=shadow_res)
        self.backend = self.r.name
        self.r.set_colormap(colormap(np.linspace(0.0, 1.0, 256), L.colormap, 0.0, 1.0))
        self.kin = PandaKinematics()
        self.panda_fingers = bool(panda_fingers)
        self._bodies = [b.name for b in self.kin.model.bodies]
        self.panda_visual = self._panda_mesh(group=2)
        self.panda_collision = self._panda_mesh(group=3)
        # room
        self.floor = self.r.mesh(M.plane((L.table_center[0], L.table_center[1], L.floor_z), 3.0),
                                 material=Material(flags=FLAG_CHECKER, specular=0.05, shininess=8.0, label=LABEL_ROOM))
        tc, ts = np.asarray(L.table_center, float), np.asarray(L.table_size, float)
        parts = [self._colored(M.box(tc, ts, subdiv_top=8), L.table_color)]
        leg_h = tc[2] - 0.5 * ts[2] - L.floor_z
        for sx in (-1, 1):
            for sy in (-1, 1):
                c = (tc[0] + sx * (0.5 * ts[0] - 0.05), tc[1] + sy * (0.5 * ts[1] - 0.05), L.floor_z + 0.5 * leg_h)
                parts.append(self._colored(M.box(c, (0.05, 0.05, leg_h)), L.pedestal_color))
        if L.pedestal_height > 0.0:
            h = float(L.pedestal_height)
            parts.append(self._colored(M.box((L.pedestal_center[0], L.pedestal_center[1], 0.5 * h),
                                             (L.pedestal_size[0], L.pedestal_size[1], h)), L.pedestal_color))
        self.room = self.r.mesh(M.merge(parts), material=Material(specular=0.1, shininess=8.0, label=LABEL_ROOM))
        # object
        if scanned is None:
            self.object = self.r.mesh(self._colored(M.box(np.zeros(3), np.ones(3)), L.object_color),
                                      material=Material(specular=0.25, shininess=24.0, label=LABEL_OBJECT))
        else:
            mesh = M.load_obj(str(scanned.obj)).transformed(scanned.R, scanned.pos)
            self.object = self.r.mesh(mesh, material=Material(specular=0.3, shininess=24.0, label=LABEL_OBJECT),
                                      texture=_texture(scanned.texture))
        # fingers: both FEM surfaces in one batch (right finger's nodes offset by N)
        if surface_faces is None:
            self._n_nodes = 0
            self.fingers = None
        else:
            F = np.asarray(surface_faces, np.int64).reshape(-1, 3)
            self._n_nodes = int(F.max()) + 1
            n = self._n_nodes
            fingers = M.TriMesh(np.zeros((2 * n, 3)), np.concatenate([F, F[:, [0, 2, 1]] + n]), None)
            self.fingers = self.r.mesh(fingers, material=Material(specular=0.15, shininess=16.0, label=LABEL_FINGERS))
        self._overlay = None
        self._overlay_frame = None
        self._surfaces: list = []
        self._particles: list = []
        self._fluids: list = []
        self._frame: PandaFrame | None = None
        self._version = 0
        self._shadow_key = None
        self.light = dict(key_dir=(-0.15, 0.28, -0.95), key=0.72, key_spec=0.35, fill_dir=(0.35, -0.6, -0.7),
                          fill=0.20, head=0.16, head_spec=0.06, ambient=0.22,
                          sky_top=(0.93, 0.94, 0.96), sky_bottom=(0.62, 0.66, 0.72),
                          checker=0.375, checker_rgb=((0.36, 0.37, 0.39), (0.31, 0.32, 0.34)))

    # ------------------------------------------------------------ meshes
    @staticmethod
    def _colored(m: M.TriMesh, rgb) -> M.TriMesh:
        m.colors = np.tile(np.asarray(rgb, float), (len(m.vertices), 1))
        return m

    def _panda_mesh(self, group: int):
        """Every mesh geom of ``group`` (2 visual, 3 collision) on the Panda bodies, one batch with
        a body index per vertex; the Panda finger links are left out (FEM fingers replace them) unless
        ``panda_fingers``."""
        mdl = self.kin.model
        parts, body = [], []
        for bi, b in enumerate(mdl.bodies):
            if b.name in FINGER_BODIES and not self.panda_fingers:
                continue
            for g in b.geoms:
                if g.group != group or g.mesh is None:
                    continue
                path = mdl.meshes[g.mesh]
                m = M.load_stl(str(path)) if path.suffix.lower() == ".stl" else M.load_obj(str(path))
                m = m.transformed(g.R, g.pos)
                rgb = COLLISION_RGB if group == 3 else mdl.materials[g.material].rgba[:3]
                parts.append(self._colored(m, rgb))
                body.append(np.full(len(m.vertices), bi))
        mesh = M.merge(parts)
        if group == 3:
            mesh.normals = None  # flat facets
        spec = 0.5 if group == 2 else 0.2
        return self.r.mesh(mesh, body=np.concatenate(body), n_bodies=len(mdl.bodies),
                           material=Material(specular=spec, shininess=32.0, label=LABEL_ROBOT))

    def _collision_see_through(self, on: bool) -> None:
        """Collision meshes drawn see-through (every other sample, ≈ 50 % after supersampling)
        when shown together with the visual meshes."""
        m = self.panda_collision.material
        m.flags = (m.flags | FLAG_STIPPLE) if on else (m.flags & ~FLAG_STIPPLE)

    # ------------------------------------------------------------ state
    def set_frame(self, fr: PandaFrame) -> None:
        Fb = self.kin.body_frames(np.asarray(fr.q_arm, float).reshape(7), float(fr.finger_opening))
        T = np.stack([Fb[n] for n in self._bodies])
        self.panda_visual.set_transforms(T)
        self.panda_collision.set_transforms(T)
        To = np.eye(4)
        To[:3, :3] = np.asarray(fr.object_R, float)
        To[:3, 3] = np.asarray(fr.object_center, float)
        if self.scanned is None:
            To[:3, :3] = To[:3, :3] * np.asarray(fr.object_size, float)[None, :]
        self.object.set_transforms(To[None])
        if self.fingers is not None:
            nodes = np.concatenate([np.asarray(fr.nodes_left, float), np.asarray(fr.nodes_right, float)])
            if len(nodes) != 2 * self._n_nodes:
                raise ValueError("finger nodes do not match the surface faces")
            self.fingers.set_vertices(nodes)
            vmax = 1e-3 * float(self.layout.colormap_max_mm)
            um = np.concatenate([np.asarray(fr.umag_left, float), np.asarray(fr.umag_right, float)])
            self.fingers.set_scalars(np.clip(um / vmax, 0.0, 1.0))
        self._frame = fr
        self._overlay_frame = None
        self._surfaces = [self._surface_mesh(k, s) for k, s in enumerate(fr.surfaces)]
        lab = self.labels_of(fr)
        self._particles = [self._particle_set(k, ps, lab["particles"][k]) for k, ps in enumerate(fr.particles)]
        self._fluids = [self._fluid_surface(k, f, lab["fluids"][k]) for k, f in enumerate(fr.fluids)]
        self._vehicles = [self._vehicle_mesh(k, v) for k, v in enumerate(fr.vehicles)]
        self._version += 1

    @staticmethod
    def labels_of(fr: PandaFrame) -> dict[str, list[int]]:
        """Label values of the frame's extra surfaces, particle sets and fluid surfaces."""
        a = LABEL_SURFACE0 + len(fr.surfaces)
        b = a + len(fr.particles)
        return {"surfaces": list(range(LABEL_SURFACE0, a)), "particles": list(range(a, b)),
                "fluids": list(range(b, b + len(fr.fluids)))}

    def _particle_set(self, k: int, ps: ParticleSet, label: int):
        cache = self.__dict__.setdefault("_particle_cache", {})
        d = cache.get(k)
        if d is None:
            d = cache[k] = self.r.particles(label)
        d.material.label = int(label)
        d.set(ps)
        return d

    def _fluid_surface(self, k: int, f: FluidSurface, label: int):
        cache = self.__dict__.setdefault("_fluid_cache", {})
        d = cache.get(k)
        if d is None:
            d = cache[k] = self.r.fluid(label)
        d.material.label = int(label)
        V, F, N, _ = f.surface()
        d.set_mesh(V, F, N, f.rgb, alpha=f.opacity, specular=f.specular, shininess=f.shininess)
        if hasattr(d, "set_look"):
            d.set_look(f.look, absorption=f.absorption, field=f.absorption_field() if f.look == "water" else None)
        d._fluid_plain = None  # colours follow the style (scene_meshes)
        return d

    @staticmethod
    def _fluid_colors(f: FluidSurface, plain: bool):
        sp = f.surface()[3]
        if plain or sp is None:
            return f.rgb
        return colormap(sp, f.colormap, 0.0, max(float(f.speed_max), 1e-30))

    @staticmethod
    def _fluid_look(f: FluidSurface, plain: bool) -> str:
        """The speed colours are drawn as a tinted layer; otherwise the surface's own look."""
        return f.look if (plain or f.surface()[3] is None) else "tint"

    def _vehicle_mesh(self, k: int, v: VehicleState):
        """The k-th vehicle of the frame: one batch of its parts (built once per kind and slot)."""
        cache = self.__dict__.setdefault("_vehicle_cache", {})
        g = cache.get((k, v.kind))
        if g is None:
            from ..aero.visual import load_vehicle_visual

            V, F, C, B = load_vehicle_visual(v.kind).merged()
            g = self.r.mesh(M.TriMesh(V, F, None, None, C), body=B, n_bodies=int(B.max()) + 1,
                            material=Material(specular=0.35, shininess=28.0, label=LABEL_OBJECT))
            cache[(k, v.kind)] = g
        g.set_transforms(np.asarray(v.transforms, float))
        return g

    def _surface_mesh(self, k: int, s: SurfaceMesh):
        V = np.asarray(s.vertices, float)
        F = np.asarray(s.triangles, np.int64).reshape(-1, 3)
        old = getattr(self, "_surface_cache", {}).get(k)
        if old is None or old.nv != len(V) or old.nf != len(F):
            old = self.r.mesh(M.TriMesh(V, F, np.zeros_like(V) if s.smooth else None),
                              material=Material(specular=0.2, shininess=20.0, label=LABEL_SURFACE0 + k))
            self.__dict__.setdefault("_surface_cache", {})[k] = old
        old.set_faces(F)
        old.set_vertices(V, M.vertex_normals(V, F) if s.smooth else None)
        old.set_scalars(np.zeros(len(V)) if s.scalar is None else
                        np.clip(np.asarray(s.scalar, float) / max(float(s.scalar_max), 1e-30), 0.0, 1.0))
        old.set_colors(s.rgb)
        return old

    def _overlay_mesh(self, arrows: bool, frustum: ObservationCamera | None):
        key = (self._version, arrows, None if frustum is None else id(frustum))
        if self._overlay_frame == key:
            return self._overlay
        parts = []
        if arrows:
            for a in self._frame.arrows:
                width = float(a[3]) if len(a) > 3 else 0.0025
                m = M.arrow(a[0], a[1], width)
                if m is not None:
                    parts.append(self._colored(m, a[2][:3]))
        if frustum is not None:
            corners = frustum.frustum_corners(0.05)
            c = np.asarray(frustum.position, float)
            segs = [(c, k) for k in corners] + [(corners[i], corners[(i + 1) % 4]) for i in range(4)]
            rgb = (0.95, 0.55, 0.1)
            t = M.polyline_tubes(segs, 0.0008)
            if t is not None:
                parts.append(self._colored(t, rgb))
            parts.append(self._colored(M.sphere(c, 0.006), rgb))
        self._overlay_frame = key
        if not parts:
            self._overlay = None
            return None
        mesh = M.merge(parts)
        ov = self._overlay
        if ov is None or ov.nv != len(mesh.vertices) or ov.nf != len(mesh.faces):
            ov = self.r.mesh(mesh, material=Material(specular=0.3, shininess=24.0, label=LABEL_OVERLAY))
        else:
            ov.set_faces(mesh.faces)
            ov.set_colors(mesh.colors)
            ov.set_vertices(mesh.vertices, mesh.normals)
        self._overlay = ov
        return ov

    # ------------------------------------------------------------ render
    def _params(self, camera, W: int, H: int, ss: int, shadows: bool) -> np.ndarray:
        R, pos, fx, fy, cx, cy = view_params(camera, W, H)
        P = np.zeros(P_SIZE)
        P[P_R:P_R + 9] = R.reshape(-1)
        P[P_T:P_T + 3] = -R @ pos
        P[[P_FX, P_FY, P_CX, P_CY]] = ss * fx, ss * fy, ss * cx, ss * cy
        P[P_NEAR] = NEAR
        P[P_CAM:P_CAM + 3] = pos
        li = self.light
        kd = -np.asarray(li["key_dir"], float)
        P[P_KEYD:P_KEYD + 3] = kd / np.linalg.norm(kd)
        P[P_KEYC:P_KEYC + 3] = li["key"]
        fd = -np.asarray(li["fill_dir"], float)
        P[P_FILLD:P_FILLD + 3] = fd / np.linalg.norm(fd)
        P[P_FILLC:P_FILLC + 3] = li["fill"]
        P[P_HEADC:P_HEADC + 3] = li["head"]
        P[P_AMB:P_AMB + 3] = li["ambient"]
        P[P_KEYS] = li["key_spec"]
        P[P_HEADS] = li["head_spec"]
        P[P_SKYT:P_SKYT + 3] = li["sky_top"]
        P[P_SKYB:P_SKYB + 3] = li["sky_bottom"]
        P[P_CHK] = li["checker"]
        P[P_CHK1:P_CHK1 + 3], P[P_CHK2:P_CHK2 + 3] = li["checker_rgb"]
        P[P_L:P_L + 9], P[P_LO:P_LO + 3], texel = self._light_frame()
        P[P_SON] = 1.0 if shadows else 0.0
        P[P_SBIAS] = 1.5 * texel + 2e-4
        P[P_SOFF] = 1.5 * texel
        P[P_SPCF] = 1.5
        return P

    def _light_frame(self):
        """Orthographic shadow-map frame covering table, floor below it and the robot's reach."""
        kd_key = tuple(float(x) for x in self.light["key_dir"])
        if getattr(self, "_lf", None) is not None and self._lf_key == kd_key:
            return self._lf
        self._lf_key = kd_key
        L = self.layout
        kd = -np.asarray(self.light["key_dir"], float)
        lz = -kd / np.linalg.norm(kd)  # direction the light travels
        lx = np.cross(lz, [0.0, 0.0, 1.0]) if abs(lz[2]) < 0.99 else np.array([1.0, 0.0, 0.0])
        lx /= np.linalg.norm(lx)
        ly = np.cross(lz, lx)
        tc, ts = np.asarray(L.table_center, float), np.asarray(L.table_size, float)
        lo = np.array([min(tc[0] - 0.5 * ts[0], -0.35) - 0.1, tc[1] - 0.5 * ts[1] - 0.1, L.floor_z])
        hi = np.array([tc[0] + 0.5 * ts[0] + 0.1, tc[1] + 0.5 * ts[1] + 0.1, 1.25])
        C = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        Q = C @ np.stack([lx, ly, lz], axis=1)
        ext = float(max(np.ptp(Q[:, 0]), np.ptp(Q[:, 1])))
        S = self.r.shadow_res
        scale = (S - 2) / ext
        Lm = np.stack([scale * lx, scale * ly, lz])
        Lo = np.array([scale * Q[:, 0].min() - 1.0, scale * Q[:, 1].min() - 1.0, Q[:, 2].min() - 0.1])
        self._lf = (Lm.reshape(-1), Lo, 1.0 / scale)
        return self._lf

    def scene_meshes(self, *, style: str = "figure", robot: str = "visual", fem: str | None = None,
                     arrows: bool = True, frustum: ObservationCamera | None = None) -> list:
        if self._frame is None:
            raise RuntimeError("set_frame() first")
        if robot not in ("visual", "collision", "both"):
            raise ValueError(f"robot must be visual / collision / both, got {robot!r}")
        if fem not in (None, "plain", "cmap"):
            raise ValueError(f"fem must be plain / cmap, got {fem!r}")
        plain = fem == "plain" if fem is not None else style == "camera"
        if self.fingers is not None:
            fm = self.fingers.material
            fm.flags = (fm.flags & ~FLAG_CMAP) | (0 if plain else FLAG_CMAP)
            if plain:
                self.fingers.set_colors(self.layout.finger_color)
        out = [self.floor, self.room]
        if robot in ("visual", "both"):
            out.append(self.panda_visual)
        if robot in ("collision", "both"):
            self._collision_see_through(robot == "both")
            out.append(self.panda_collision)
        if self._frame.draw_object:
            out.append(self.object)
        out.extend(getattr(self, "_vehicles", []))
        if self.fingers is not None:
            out.append(self.fingers)
        for s, g in zip(self._frame.surfaces, self._surfaces):
            cm = s.scalar is not None and not plain
            g.material.flags = (g.material.flags & ~FLAG_CMAP) | (FLAG_CMAP if cm else 0)
            out.append(g)
        for g in self._particles:
            g.set_style(plain)
            out.append(g)
        for f, g in zip(self._frame.fluids, self._fluids):
            if g._fluid_plain != plain:
                g.set_colors(self._fluid_colors(f, plain))
                if hasattr(g, "set_look"):
                    g.set_look(self._fluid_look(f, plain), absorption=f.absorption,
                               field=f.absorption_field() if f.look == "water" else None)
                g._fluid_plain = plain
            out.append(g)
        if style != "camera":
            ov = self._overlay_mesh(arrows, frustum)
            if ov is not None:
                out.append(ov)
        return out

    def render(
        self,
        width: int,
        height: int,
        camera: ObservationCamera | FreeCamera | None = None,
        *,
        style: str = "figure",
        robot: str = "visual",
        frustum: ObservationCamera | None = None,
        noise_std: float = 0.0,
        rng: np.random.Generator | None = None,
        fem: str | None = None,
        arrows: bool = True,
        supersample: int | None = None,
        shadows: bool = True,
        labels: bool = False,
        to_numpy: bool = True,
    ):
        """RGB uint8 image (H, W, 3). ``style="camera"``: plain fingers, no overlays (what a camera
        sees); ``"figure"``: |u| colour map, force arrows. ``robot``: which Panda meshes to draw,
        ``"visual"``, ``"collision"`` (collision meshes, blue) or ``"both"``. ``fem``: ``"plain"`` /
        ``"cmap"`` overrides the finger look of ``style``; ``arrows=False`` hides the force arrows.
        ``supersample``: anti-aliasing. Taichi backend: samples per pixel along each axis (default 4
        up to 640 px wide, 3 up to 1280, else 2); OpenGL backend: ``supersample``² MSAA samples
        (default 8, capped by the hardware). ``labels=True`` also returns the (H, W) label image
        (module docstring). ``to_numpy=False`` returns the image (and labels) left on the GPU (Taichi
        ndarrays or a :class:`~src.rendering.gl_backend.GLFrame`, overwritten by the next render of
        the same size), for :meth:`window_image`; no image noise then."""
        W, H = int(width), int(height)
        cam = FreeCamera() if camera is None else camera
        meshes = self.scene_meshes(style=style, robot=robot, fem=fem, arrows=arrows, frustum=frustum)
        if self.r.param_supersampled:  # Taichi: supersampled frame buffers
            ss = int(supersample) if supersample else (4 if W <= 640 else 3 if W <= 1280 else 2)
            P = self._params(cam, W, H, ss, shadows)
        else:  # OpenGL: MSAA samples
            ss = self.r.samples_for(supersample)
            P = self._params(cam, W, H, 1, shadows)
        if shadows:
            skey = (self._version, tuple(id(m) for m in meshes), id(self._overlay))
            if skey != self._shadow_key or not getattr(self.r, "shadow_valid", True):
                static = [m for m in meshes if m is self.floor or m is self.room]
                moving = [m for m in meshes if not (m is self.floor or m is self.room)]
                self.r.draw_shadow(moving, P, static=static, static_key=(tuple(id(m) for m in static), self._lf_key))
                self._shadow_key = skey
        img, lab = self.r.draw(meshes, P, W, H, ss, shadows=shadows, to_numpy=to_numpy, labels=labels)
        if not to_numpy:
            if noise_std > 0.0:
                raise ValueError("image noise needs to_numpy=True")
        elif noise_std > 0.0:
            rng = np.random.default_rng() if rng is None else rng
            f = np.clip(img / 255.0 + rng.normal(0.0, noise_std, img.shape), 0.0, 1.0)
            img = np.round(255.0 * f).astype(np.uint8)
        return (img, lab) if labels else img

    def window_image(self, width: int, height: int, **kw):
        """Compositor that shows ``render(..., to_numpy=False)`` frames with the status panel in a
        window: :class:`~src.rendering.gl_backend.GLWindowImage` (draws into the current OpenGL
        window) or :class:`~src.rendering.window_image.WindowImage` (Taichi GGUI canvas field)."""
        return self.r.window_image(width, height, **kw)

    def close(self) -> None:
        """Nothing to release explicitly (GPU buffers are freed with the object)."""
