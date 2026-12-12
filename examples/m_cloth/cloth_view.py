"""Drawing of the cloth example, shared by the clips (``cloth_clips.py``) and the live window (``cloth_live.py``).

Nothing here touches the mechanics: it draws a state (cloth node positions, arm joints, finger slide) computed by ``cloth.py``.

* Renderer: :class:`~src.rendering.scene_renderer.PandaSceneRenderer` (OpenGL backend) with the Panda's own fingers, the table box of the
  simulation (``table_lo`` to ``table_hi``, top at z = 0), no pedestal.
* Rail: the round steel bar of the simulation (axis end points and radius from the states). Post: one slim vertical steel cylinder at
  the +y end of the rail down to the table top, on a small base plate. The post is only drawn (the simulation holds the rail rigidly).
* Cloth: one sheet of triangles. The GL shader flips every normal towards the viewer (``gl_backend``: ``if (dot(n, vdir) < 0) n = -n``,
  no face culling), so both sides of the sheet are lit without a second, reversed copy (which would only z-fight). Each triangle has
  one flat colour from its face strain (mean |l / l0 - 1| of its three edges against the flat rest sheet ``X_rest``): white for 0,
  #FF0000 at the red end (the run's 99th percentile in the videos), larger stays red (``src/rendering/deformation_lines.py``). The
  shading uses the smooth vertex normals of the sheet (the colours stay per face).
* Mesh lines (close-up only): every element edge in ``EDGE_COLOR``, hidden lines removed by a depth test against the cloth itself (a
  small z-buffer of the sheet's triangles, so the layer behind a fold does not show through) and by the label image of the render (the
  fingers and the arm in front hide the lines).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rendering import meshes as M  # noqa: E402
from src.rendering.closeup import draw_edge_lines  # noqa: E402
from src.rendering.deformation_lines import EDGE_COLOR, edge_strain, face_strain, strain_colors  # noqa: E402
from src.rendering.scene_renderer import LABEL_SURFACE0, FreeCamera, PandaFrame, SurfaceMesh, view_params  # noqa: E402

TABLE_RGB = (0.40, 0.42, 0.46)       # steel table top, darker than the white cloth
TABLE_LEG_RGB = (0.20, 0.21, 0.23)
STEEL_RGB = (0.63, 0.65, 0.68)       # rail, post and base plate
POST_R = 0.007                       # [m] drawn post radius (slim, about the rail's)
PLATE = (0.06, 0.06, 0.006)          # [m] base plate of the post (x, y, thickness)
LIVE_RED = 2.0e-3                    # fixed red end of the live window's heatmap (no run percentile while running)
CLOTH_LABEL = LABEL_SURFACE0         # the cloth is surface 0 of every frame
FPS = 30


def make_renderer(table_lo, table_hi, backend: str = "gl"):
    """Scene renderer: the table box of the simulation (top at z = 0), white-red colour map, the Panda's own fingers."""
    from src.rendering.scene_renderer import PandaSceneLayout, PandaSceneRenderer

    lo, hi = np.asarray(table_lo, float), np.asarray(table_hi, float)
    lay = PandaSceneLayout(table_center=tuple(0.5 * (lo + hi)), table_size=tuple(hi - lo), pedestal_height=0.0, colormap="white_red",
                           table_color=TABLE_RGB, pedestal_color=TABLE_LEG_RGB, floor_z=-0.75)
    rend = PandaSceneRenderer(None, lay, panda_fingers=True, backend=backend)
    return rend


def rail_mesh(rail, rail_r: float, table_top: float = 0.0) -> M.TriMesh:
    """Rail (cylinder between the axis end points ``rail`` (2, 3), radius ``rail_r``), the post under its +y end down to the table top and
    the post's base plate, as one mesh."""
    a, b = np.asarray(rail, float)
    if a[1] > b[1]:
        a, b = b, a                                    # b: the +y end, where the post is
    parts = [M.cylinder(a, b, float(rail_r), n=40)]
    foot = np.array([b[0], b[1], table_top + PLATE[2]])
    parts.append(M.cylinder(foot, b, POST_R, n=32))
    parts.append(M.sphere(b, float(rail_r), n=20))       # rounded joint of rail and post
    parts.append(M.box((b[0], b[1], table_top + 0.5 * PLATE[2]), PLATE))
    m = M.merge(parts)
    return m


class ClothDrawing:
    """Builds the frames of the cloth scene and renders them, with the face heatmap and (close-up) the mesh lines."""

    def __init__(self, tris, X_rest, rail, rail_r, table_lo, table_hi, backend: str = "gl") -> None:
        self.tris = np.asarray(tris, np.int64)
        self.X_rest = np.asarray(X_rest, np.float64)
        from src.rendering.deformation_lines import edges_of

        self.edges = edges_of(self.tris)
        self.rend = make_renderer(table_lo, table_hi, backend)
        self.rend.light.update(key_dir=(0.40, -0.25, -0.88), key=0.70, key_spec=0.30, ambient=0.27, fill=0.22)
        rm = rail_mesh(rail, rail_r, float(np.asarray(table_hi)[2]))
        self.rail = SurfaceMesh(rm.vertices, rm.faces, rgb=STEEL_RGB, smooth=True)
        self._flat_ix = self.tris.reshape(-1)          # unshared vertices: one colour per triangle
        self._flat_F = np.arange(3 * len(self.tris)).reshape(-1, 3)

    # ------------------------------------------------------------------ values
    def face_strain(self, x) -> np.ndarray:
        return face_strain(self.X_rest, np.asarray(x, np.float64), self.tris)

    def edge_strain_max(self, x) -> float:
        return float(edge_strain(self.X_rest, np.asarray(x, np.float64), self.edges).max())

    # ------------------------------------------------------------------ frames
    def frame(self, q, s, x, red: float) -> PandaFrame:
        """PandaFrame of arm joints ``q`` (7,), finger slide ``s`` [m] (each finger), cloth nodes ``x`` (n, 3) with the face heatmap
        (red end ``red``)."""
        x = np.asarray(x, np.float64)
        col = np.repeat(strain_colors(self.face_strain(x), red), 3, axis=0)
        cloth = SurfaceMesh(x[self._flat_ix], self._flat_F, rgb=col, smooth=True)
        return PandaFrame(q_arm=np.asarray(q, float).reshape(7), nodes_left=np.zeros((0, 3)), nodes_right=np.zeros((0, 3)),
                          umag_left=np.zeros(0), umag_right=np.zeros(0), object_center=np.zeros(3), object_R=np.eye(3),
                          object_size=np.ones(3), finger_opening=float(s), draw_object=False, surfaces=[cloth, self.rail])

    def set_frame(self, fr: PandaFrame, x) -> None:
        """``rend.set_frame`` plus the cloth's smooth normals (from the shared sheet, copied to the unshared vertices) and materials."""
        self.rend.set_frame(fr)
        c = self.rend._surface_cache
        x = np.asarray(x, np.float64)
        n = M.vertex_normals(x, self.tris)
        c[0].set_vertices(x[self._flat_ix], n[self._flat_ix])
        c[0].material.specular, c[0].material.shininess = 0.06, 6.0     # matte cotton
        c[1].material.specular, c[1].material.shininess = 0.75, 48.0    # polished steel

    def render(self, q, s, x, red: float, cam: FreeCamera, size=(1920, 1080), lines: float = 0.0) -> np.ndarray:
        """RGB image of the state from ``cam``: face heatmap always; mesh lines with opacity ``lines`` (0: none)."""
        fr = self.frame(q, s, x, red)
        self.set_frame(fr, x)
        W, H = size
        if lines <= 0.0:
            return self.rend.render(W, H, cam, shadows=True)
        img, lab = self.rend.render(W, H, cam, shadows=True, labels=True)
        lined = self.draw_lines(img, lab, cam, np.asarray(x, np.float64))
        if lines >= 1.0:
            return lined
        return np.round((1.0 - lines) * img.astype(np.float32) + lines * lined.astype(np.float32)).astype(np.uint8)

    # ------------------------------------------------------------------ mesh lines
    def draw_lines(self, img, lab, cam, x, n_sub: int = 8, width: float = 1.0) -> np.ndarray:
        """Every element edge in ``EDGE_COLOR``, split into ``n_sub`` pieces; a piece is drawn when both its ends are visible: the pixel
        shows the cloth (label image) and the point is not behind the cloth itself (z-buffer of the sheet)."""
        H, W = img.shape[:2]
        R, cpos, fx, fy, cx, cy = view_params(cam, W, H)
        zbuf = self.cloth_depth(x, R, cpos, fx, fy, cx, cy, W, H)
        t = np.linspace(0.0, 1.0, n_sub + 1)
        a, b = x[self.edges[:, 0]], x[self.edges[:, 1]]
        P = (a[:, None, :] * (1.0 - t)[None, :, None] + b[:, None, :] * t[None, :, None]).reshape(-1, 3)
        c = (P - cpos) @ R.T
        z = c[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = fx * c[:, 0] / z + cx
            v = fy * c[:, 1] / z + cy
        ok = (z > 1e-3) & (u >= 1) & (u < W - 1) & (v >= 1) & (v < H - 1)
        ui = np.clip(np.floor(u).astype(int), 1, W - 2)
        vi = np.clip(np.floor(v).astype(int), 1, H - 2)
        shown = np.zeros(len(P), bool)
        front = np.zeros(len(P), bool)
        tol = 6e-4 + 2e-3 * np.abs(z)                 # [m] the point lies on the drawn sheet: in front of any other layer
        for du in (-1, 0, 1):
            for dv in (-1, 0, 1):
                shown |= lab[vi + dv, ui + du] == CLOTH_LABEL
                front |= z <= zbuf[vi + dv, ui + du] + tol
        vis = (ok & shown & front).reshape(len(self.edges), n_sub + 1)
        seg_ok = (vis[:, :-1] & vis[:, 1:]).reshape(-1)
        base = (np.arange(len(self.edges)) * (n_sub + 1))[:, None] + np.arange(n_sub)[None, :]
        segs = np.stack([base.reshape(-1), base.reshape(-1) + 1], axis=1)
        return draw_edge_lines(img, cam, P, segs, mask=seg_ok, color=EDGE_COLOR, width=width)

    def cloth_depth(self, x, R, cpos, fx, fy, cx, cy, W, H) -> np.ndarray:
        """Camera depth (H, W) of the nearest cloth triangle at each pixel centre (inf where there is none); perspective-correct
        (1 / z interpolated linearly on the screen)."""
        c = (np.asarray(x, float) - cpos) @ R.T
        z = c[:, 2]
        zs = np.where(z > 1e-4, z, 1e-4)
        u = fx * c[:, 0] / zs + cx
        v = fy * c[:, 1] / zs + cy
        zb = np.full((H, W), np.inf)
        for tri in self.tris:
            if np.any(z[tri] <= 1e-4):
                continue
            uu, vv, iz = u[tri], v[tri], 1.0 / z[tri]
            x0, x1 = int(max(np.floor(uu.min() - 0.5), 0)), int(min(np.ceil(uu.max() + 0.5), W - 1))
            y0, y1 = int(max(np.floor(vv.min() - 0.5), 0)), int(min(np.ceil(vv.max() + 0.5), H - 1))
            if x1 < x0 or y1 < y0:
                continue
            det = (uu[1] - uu[0]) * (vv[2] - vv[0]) - (uu[2] - uu[0]) * (vv[1] - vv[0])
            if abs(det) < 1e-9:
                continue
            px, py = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            l1 = ((px - uu[0]) * (vv[2] - vv[0]) - (uu[2] - uu[0]) * (py - vv[0])) / det
            l2 = ((uu[1] - uu[0]) * (py - vv[0]) - (px - uu[0]) * (vv[1] - vv[0])) / det
            l0 = 1.0 - l1 - l2
            e = -1e-3                                  # include the pixels on the edges
            inside = (l0 >= e) & (l1 >= e) & (l2 >= e)
            if not inside.any():
                continue
            d = 1.0 / (l0 * iz[0] + l1 * iz[1] + l2 * iz[2])
            sub = zb[y0:y1 + 1, x0:x1 + 1]
            np.minimum(sub, np.where(inside, d, np.inf), out=sub)
        return zb


def pad_midpoint(kin, q, s) -> np.ndarray:
    """Midpoint of the two pad face centres (world) for arm joints ``q`` and finger slide ``s``."""
    from src.grasp.panda_pads import PandaPads
    from src.robot.panda import FINGER_BODIES

    global _PADS
    try:
        pads = _PADS
    except NameError:
        pads = _PADS = PandaPads()
    F = kin.body_frames(np.asarray(q, float).reshape(7), float(s))
    pts = [F[n][:3, :3] @ pads.center_local + F[n][:3, 3] for n in FINGER_BODIES]
    return 0.5 * (pts[0] + pts[1])
