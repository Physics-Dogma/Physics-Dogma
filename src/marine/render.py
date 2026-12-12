"""Drawing of the boat scenes (display only; the physics is not touched): the water surface as a height-field mesh from
the saved column heights, the hull as its exact surface posed by the saved rigid-body pose, the basin floor and walls.
OpenGL rasteriser of the project (src/rendering, the same shaders and lights as the other examples)."""

from __future__ import annotations

import numpy as np

from ..rendering import meshes as M
from ..rendering.scene_params import (FLAG_CHECKER, P_AMB, P_CAM, P_CHK, P_CHK1, P_CHK2, P_CX, P_CY, P_FILLC, P_FILLD, P_FX,
                                      P_FY, P_HEADC, P_HEADS, P_KEYC, P_KEYD, P_KEYS, P_L, P_LO, P_NEAR, P_R, P_SBIAS, P_SIZE,
                                      P_SKYB, P_SKYT, P_SOFF, P_SON, P_SPCF, P_T, Material)
from ..rendering.scene_renderer import FreeCamera, make_rasterizer, view_params

WATER_RGB = np.array([0.12, 0.36, 0.55])
CREST_RGB = np.array([0.55, 0.72, 0.82])
HULL_RGB = (0.92, 0.92, 0.90)
DECK_RGB = (0.60, 0.42, 0.26)
RED_RGB = (0.75, 0.12, 0.10)


def grid_faces(ny: int, nx: int) -> np.ndarray:
    i = np.arange(ny - 1)[:, None] * nx + np.arange(nx - 1)[None, :]
    a, b, c, d = i, i + 1, i + nx + 1, i + nx
    return np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])


def heightfield_normals(H: np.ndarray, dx: float) -> np.ndarray:
    gy, gx = np.gradient(H, dx)
    N = np.stack([-gx, -gy, np.ones_like(H)], -1)
    return (N / np.linalg.norm(N, axis=-1, keepdims=True)).reshape(-1, 3)


class BoatRenderer:
    def __init__(self, extent, depth: float, hf_shape, hf_dx: float, hull_mesh: M.TriMesh, *, backend: str | None = "gl",
                 shadow_res: int = 4096, rudder_mesh: M.TriMesh | None = None, cell_dx: float | None = None, open_sea: bool = False):
        """``extent``: (Lx, Ly) of the water [m]; ``hf_shape`` (ny, nx) of the height field with spacing ``hf_dx`` (cell
        centres); ``hull_mesh`` in the body frame (origin at the centre of gravity)."""
        self.r = make_rasterizer(backend, shadow_res=shadow_res)
        self.open_sea = open_sea   # True: no basin walls; the water patch moves with the boat (set_state origin)
        self.Lx, self.Ly = extent
        self.depth = depth
        ny, nx = hf_shape
        c0 = 0.5 * (cell_dx if cell_dx is not None else hf_dx)  # the sampled columns are every hf_dx / cell_dx-th cell, from the first
        xs = np.arange(nx) * hf_dx + c0
        ys = np.arange(ny) * hf_dx + c0
        X, Y = np.meshgrid(xs, ys)
        self._X, self._Y, self._dx = X, Y, hf_dx
        V = np.stack([X, Y, np.full_like(X, depth)], -1).reshape(-1, 3)
        self.sea = self.r.mesh(M.TriMesh(V, grid_faces(ny, nx), np.tile([0, 0, 1.0], (len(V), 1)), None,
                                         np.tile(WATER_RGB, (len(V), 1))),
                               material=Material(specular=0.65, shininess=90.0, label=1))
        self.hull = self.r.mesh(hull_mesh, material=Material(specular=0.35, shininess=30.0, label=2))
        self.rudder = None
        if rudder_mesh is not None:
            self.rudder = self.r.mesh(rudder_mesh, material=Material(specular=0.2, shininess=16.0, label=2))
        # basin: floor and walls (low, below the waterline mostly hidden)
        walls = [M.box((0.5 * self.Lx, -0.05, 0.5 * (depth + 0.15)), (self.Lx + 0.2, 0.1, depth + 0.15)),
                 M.box((0.5 * self.Lx, self.Ly + 0.05, 0.5 * (depth + 0.15)), (self.Lx + 0.2, 0.1, depth + 0.15)),
                 M.box((self.Lx + 0.05, 0.5 * self.Ly, 0.5 * (depth + 0.15)), (0.1, self.Ly, depth + 0.15)),
                 M.box((-0.05, 0.5 * self.Ly, 0.5 * (depth + 0.15)), (0.1, self.Ly, depth + 0.15))]
        for w in walls:
            w.colors = np.tile([0.70, 0.71, 0.73], (len(w.vertices), 1))
        self.basin = self.r.mesh(M.merge(walls), material=Material(specular=0.1, shininess=8.0, label=0))
        self.floor = self.r.mesh(M.plane((0.5 * self.Lx, 0.5 * self.Ly, -0.01), 0.5 * max(self.Lx, self.Ly) + 6.0),
                                 material=Material(flags=FLAG_CHECKER, specular=0.05, shininess=8.0, label=0))
        self.light = dict(key_dir=(-0.25, 0.30, -0.92), key=0.80, key_spec=0.45, fill_dir=(0.35, -0.6, -0.7), fill=0.22,
                          head=0.12, head_spec=0.05, ambient=0.24, sky_top=(0.80, 0.87, 0.96), sky_bottom=(0.55, 0.64, 0.74),
                          checker=0.5, checker_rgb=((0.40, 0.42, 0.40), (0.36, 0.38, 0.36)))
        self._lf = None

    def set_state(self, H: np.ndarray, x: np.ndarray, R: np.ndarray, rudder_T=None, origin=(0.0, 0.0)) -> None:
        V = np.stack([self._X + origin[0], self._Y + origin[1], H], -1).reshape(-1, 3)
        self._origin = np.asarray(origin, float)
        N = heightfield_normals(H, self._dx)
        self.sea.set_vertices(V, N)
        # colour: lighter on the steep fronts and crests (display only)
        slope = np.clip(1.0 - N[:, 2], 0.0, 0.08) / 0.08
        el = np.clip((H.reshape(-1) - self.depth) / 0.02, -1.0, 1.0)
        t = np.clip(0.5 * slope + 0.25 * np.maximum(el, 0.0), 0.0, 1.0)[:, None]
        self.sea.set_colors(WATER_RGB * (1 - t) + CREST_RGB * t)
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = x
        self.hull.set_transforms(T[None])
        if self.rudder is not None and rudder_T is not None:
            self.rudder.set_transforms(np.asarray(rudder_T)[None])

    def _light_frame(self):
        if self._lf is not None:
            return self._lf
        kd = -np.asarray(self.light["key_dir"], float)
        lz = -kd / np.linalg.norm(kd)
        lx = np.cross(lz, [0.0, 0.0, 1.0])
        lx /= np.linalg.norm(lx)
        ly = np.cross(lz, lx)
        o = getattr(self, "_origin", np.zeros(2))
        lo = np.array([o[0] - 0.3, o[1] - 0.3, -0.05])
        hi = np.array([o[0] + self.Lx + 0.3, o[1] + self.Ly + 0.3, self.depth + 0.3])
        C = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        Q = C @ np.stack([lx, ly, lz], axis=1)
        ext = float(max(np.ptp(Q[:, 0]), np.ptp(Q[:, 1])))
        S = self.r.shadow_res
        scale = (S - 2) / ext
        Lm = np.stack([scale * lx, scale * ly, lz])
        Lo = np.array([scale * Q[:, 0].min() - 1.0, scale * Q[:, 1].min() - 1.0, Q[:, 2].min() - 0.1])
        self._lf = (Lm.reshape(-1), Lo, 1.0 / scale)
        return self._lf

    def _params(self, cam, W, H, ss, shadows):
        R, pos, fx, fy, cx, cy = view_params(cam, W, H)
        P = np.zeros(P_SIZE)
        P[P_R:P_R + 9] = R.reshape(-1)
        P[P_T:P_T + 3] = -R @ pos
        P[[P_FX, P_FY, P_CX, P_CY]] = ss * fx, ss * fy, ss * cx, ss * cy
        P[P_NEAR] = 0.02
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

    def render(self, W: int, H: int, cam: FreeCamera, shadows: bool = True) -> np.ndarray:
        static = [] if self.open_sea else [self.floor, self.basin]
        meshes = static + [self.sea, self.hull] + ([self.rudder] if self.rudder is not None else [])
        ss = self.r.samples_for(None) if not self.r.param_supersampled else 2
        P = self._params(cam, W, H, 1 if not self.r.param_supersampled else ss, shadows)
        if shadows:
            if self.open_sea:
                self._lf = None  # the light frame follows the water patch
                self.r.draw_shadow([self.hull], P, static=[self.sea])
            else:
                self.r.draw_shadow([self.hull], P, static=[self.floor, self.basin], static_key=("boat", id(self)))
        img, _ = self.r.draw(meshes, P, W, H, ss, shadows=shadows, to_numpy=True, labels=False)
        return img


def wigley_mesh(hull, nx: int = 120, nz: int = 16) -> M.TriMesh:
    """Closed triangle mesh of the Wigley hull with its wall-sided topsides and deck (body frame, origin at the CoG),
    white topsides, red bottom below the water line, a wooden deck."""
    z_wl = hull.d - hull.KG
    xs = np.linspace(-hull.L / 2, hull.L / 2, nx + 1)
    zs = np.concatenate([np.linspace(-hull.d, 0.0, nz + 1)[:-1], np.linspace(0.0, hull.freeboard, 5)])
    parts = []
    for side in (1.0, -1.0):
        X, Z = np.meshgrid(xs, zs, indexing="ij")
        Y = side * hull.half_breadth(X, Z)
        V = np.stack([X, Y, Z + z_wl], -1).reshape(-1, 3)
        nzv = len(zs)
        i = np.arange(nx)[:, None] * nzv + np.arange(nzv - 1)[None, :]
        a, b, c, d = i, i + nzv, i + nzv + 1, i + 1
        F = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
        if side < 0:
            F = F[:, ::-1]
        col = np.where((Z.reshape(-1) < -0.003)[:, None], np.array(RED_RGB), np.array(HULL_RGB))
        parts.append(M.TriMesh(V, F, None, None, col))
    # deck
    hb = hull.half_breadth(xs, 0.0)
    Vd = np.concatenate([np.stack([xs, hb, np.full_like(xs, z_wl + hull.freeboard)], 1),
                         np.stack([xs, -hb, np.full_like(xs, z_wl + hull.freeboard)], 1)])
    n = len(xs)
    Fd = []
    for i in range(n - 1):
        Fd += [[i, n + i, n + i + 1], [i, n + i + 1, i + 1]]
    parts.append(M.TriMesh(Vd, np.array(Fd)[:, ::-1], None, None, np.tile(DECK_RGB, (len(Vd), 1))))
    return M.merge(parts)
