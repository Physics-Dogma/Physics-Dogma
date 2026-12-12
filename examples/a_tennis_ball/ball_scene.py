"""Scene of the tennis-ball drop: rigid Franka Panda holding the ball on a tall stand, rigid floor, renderer glue, titled frames.

The Panda is mounted on a table 1.40 m above the floor (its base is the world origin of the simulator's renderer), points the
hand down, holds the ball at its equator between the two rigid pads and opens the fingers; the ball falls 1.80 m from the lowest
point to the floor and is not touched again. The Panda is kinematic (joint values by inverse kinematics), as in all examples.
"""

from __future__ import annotations

import os
import shutil
import sys as _sys
import tempfile
from pathlib import Path as _Path

import numpy as np

_ROOT = _Path(__file__).resolve().parents[2]
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))

from src.grasp.arm import make_T  # noqa: E402
from src.grasp.panda_pads import PandaPads  # noqa: E402
from src.rendering.scene_renderer import FreeCamera, PandaFrame, PandaSceneLayout, PandaSceneRenderer, SurfaceMesh  # noqa: E402
from src.robot.panda import R_HAND_EE, PandaArm  # noqa: E402

FLOOR_Z = -1.40            # floor height in the renderer frame (Panda base at z = 0)
BALL_X = 0.45              # horizontal distance of the ball from the Panda base [m]
DROP_HEIGHT = 1.80         # lowest point of the ball above the floor at release [m]
BALL_YELLOW = (0.80, 0.92, 0.16)
OPEN_JOINT = 0.040         # finger slide joint when open [m] (pad gap 80 mm)


def ensure_ffmpeg() -> None:
    """The video writer calls ``ffmpeg`` on the PATH; fall back to the imageio-ffmpeg binary if there is none."""
    if shutil.which("ffmpeg"):
        return
    cands = list(_Path.home().glob(".local/lib/python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-*"))
    try:
        import imageio_ffmpeg
        cands.insert(0, _Path(imageio_ffmpeg.get_ffmpeg_exe()))
    except Exception:
        pass
    if not cands:
        raise RuntimeError("ffmpeg not found")
    d = _Path(tempfile.mkdtemp(prefix="ffbin_"))
    (d / "ffmpeg").symlink_to(cands[0])
    os.environ["PATH"] = f"{d}{os.pathsep}{os.environ['PATH']}"


class Welded:
    """Triangles of the mirrored quarter surfaces with the nodes on the symmetry planes shared (no seams)."""

    def __init__(self, mesh, section: bool = False) -> None:
        N = mesh.grid.shape[0]
        copies = [(1, 1), (-1, 1)] if section else [(1, 1), (-1, 1), (-1, -1), (1, -1)]
        self.copies, self.N = copies, N
        faces = [mesh.outer] + ([mesh.inner, mesh.cut_y] if section else [])
        tris6 = np.concatenate(faces)
        sub = np.concatenate([tris6[:, [0, 3, 5]], tris6[:, [3, 1, 4]], tris6[:, [5, 4, 2]], tris6[:, [3, 4, 5]]])
        # weld the copies by position in grid space (nodes on a symmetry plane coincide with their mirror image)
        pos = np.concatenate([mesh.grid * np.array([sx, sy, 1.0]) for sx, sy in copies])
        _, first, inv = np.unique(np.round(pos, 9) + 0.0, axis=0, return_index=True, return_inverse=True)
        inv = inv.reshape(-1)
        F = []
        for c, (sx, sy) in enumerate(copies):
            t = inv[c * N:(c + 1) * N][sub]
            F.append(t[:, [0, 2, 1]] if sx * sy < 0 else t)
        F = np.concatenate(F)
        used = np.unique(F)
        remap = -np.ones(len(first), np.int64)
        remap[used] = np.arange(len(used))
        self.F = remap[F]
        self.src = first[used]                 # global (copy * N + node) index of every vertex

    def vertices(self, x: np.ndarray) -> np.ndarray:
        c, i = np.divmod(self.src, self.N)
        sg = np.array([[sx, sy, 1.0] for sx, sy in self.copies])[c]
        ax = np.array([BALL_X, 0.0, 0.0])           # the mirror planes of the quarter model pass through the ball axis
        return (x[i] - ax) * sg + ax


class DropScene:
    """Renderer, Panda pose and cameras."""

    def __init__(self, mesh, backend=None) -> None:
        self.mesh = mesh
        self.full, self.section = Welded(mesh), Welded(mesh, section=True)
        lay = PandaSceneLayout(table_center=(0.0, 0.0, -0.02), table_size=(0.5, 0.5, 0.04), pedestal_height=0.0, floor_z=FLOOR_Z)
        self.rend = PandaSceneRenderer(None, lay, panda_fingers=True, backend=backend)
        self.arm = PandaArm()
        self.pads = PandaPads(kin=self.arm.kin)
        F = self.arm.kin.body_frames(np.zeros(7), 0.0)
        Th = F["hand"]
        mid = 0.5 * sum(F[n][:3, :3] @ self.pads.center_local + F[n][:3, 3] for n in ("left_finger", "right_finger"))
        self.mid_in_hand = Th[:3, :3].T @ (mid - Th[:3, 3])
        self.ball_center0 = np.array([BALL_X, 0.0, FLOOR_Z + DROP_HEIGHT + 0.0335])
        Rh = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])   # hand z down, finger axis along y
        ph = self.ball_center0 - Rh @ self.mid_in_hand
        T = make_T(Rh @ R_HAND_EE, ph + self.arm.ee_offset * Rh[:, 2])
        q0 = np.array([0.0, -0.5, 0.0, -2.2, 0.0, 1.7, 0.785])
        self.q, err = self.arm.solve(T, q0)
        self.ik_error = float(err)

    def frame(self, x_world: np.ndarray, opening: float, section: bool = False) -> PandaFrame:
        w = self.section if section else self.full
        V = w.vertices(x_world)
        hook = getattr(self, "surface_hook", None)
        surf = hook(V, w.F) if hook else SurfaceMesh(V, w.F, rgb=getattr(self, "body_rgb", BALL_YELLOW))
        z = np.zeros(3)
        return PandaFrame(q_arm=self.q.copy(), nodes_left=z, nodes_right=z, umag_left=z[:0], umag_right=z[:0],
                          object_center=z, object_R=np.eye(3), object_size=z, finger_opening=opening, surfaces=[surf],
                          draw_object=False)

    def render(self, x_world, opening, camera, size=(960, 720), section=False) -> np.ndarray:
        self.rend.set_frame(self.frame(x_world, opening, section))
        return self.rend.render(size[0], size[1], camera, style="camera", shadows=True)

    @staticmethod
    def camera_overview() -> FreeCamera:
        return FreeCamera(lookat=np.array([0.30, 0.0, -0.38]), distance=5.2, azimuth=90.0, elevation=-2.0, fovy=30.0)

    @staticmethod
    def camera_hand(zc: float) -> FreeCamera:
        return FreeCamera(lookat=np.array([0.30, 0.0, zc]), distance=1.3, azimuth=90.0, elevation=-3.0, fovy=30.0)

    @staticmethod
    def camera_impact(x=BALL_X, z=FLOOR_Z + 0.04, dist=0.30) -> FreeCamera:
        return FreeCamera(lookat=np.array([x, 0.0, z]), distance=dist, azimuth=90.0, elevation=0.0, fovy=30.0)
