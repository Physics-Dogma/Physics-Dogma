#!/usr/bin/env python
"""Video of the rail-joint verification (CLAUDE.md "Video pipeline"): states -> clips -> two assembled videos.

Step 1 is ``run_rail_joint_vibration.py --video-states``: one constant-speed run of the passenger car (Demir 2016) over dipped
rail joints every 25 m at the body bounce resonance (22.7 m/s), 250 states per second saved to
``results/studies/rail_joint/video/states/``. This script draws steps 2 and 3 from those states, without physics:

* the car is drawn with the R160 subway car of Open Robotics (CC BY 4.0, ``data/vehicles/r160_subway_car``), lengthened by
  repeating its door-window-door bay twice on each side and scaled along its length so that the bogie centres sit at the simulated +-14.57 m; its bogies are
  stretched to the simulated 2.16 m wheelbase and its wheels scaled to the 0.42 m wheel radius. The car body, the two
  bogies and the four wheelsets follow their simulated poses; the wheels turn at v / r0 (drawing only);
* the track: rails (UIC60 section) with fishplates at the joints, concrete sleepers every 0.685 m (a joint lies midway in
  a 1.03 m gap between two sleepers), ballast and ground;
* the true motion is far below a pixel (body bounce 0.07 mm), so every vertical displacement is drawn ``--amp`` times its
  true size about the static state: car body, bogies and wheelsets (height and pitch), the dip of the rail at every joint
  and the rail deflection under the wheels (the track masses). One factor for all, so the wheels stay on the rails;
  lengths along and across the track are true. The detailed panel states the factor;
* 50 frames per second at 1x; every frame averages three consecutive states (0.008 s exposure) so the fast-moving track
  is blurred like a camera's shutter would, instead of strobing;
* one camera path, smooth moves only: a side view of the whole car, a slow dolly to the front bogie, held while it
  passes several joints.

Flexible car body (states with the modal coordinates ``xi``, 2026-11-19): the car body is drawn as its shell FEM (the
quads of ``carbody/rom.npz``) instead of the R160 shell, its elastic displacement drawn ``AMP_EL`` times true size on top of
the rigid motion (still ``--amp``), every quad coloured by its face strain (white 0, #FF0000 at the 99th percentile of the
shown states); the camera moves from the side view of the whole car to a close-up of mid car, where the element edges fade
in (one dark colour). 10 s at 1x.

Outputs (``results/studies/rail_joint/video/``): ``clips/main.mp4``, ``clips/main_panel.mp4``, ``video_clean.mp4`` (no
text), ``video_detailed.mp4`` (status panel at the left), stills, and ``../vehicle_render.png`` (side view for the paper).

    python scripts/mechanics/rail_joint_video.py                 # steps 2 and 3
    python scripts/mechanics/rail_joint_video.py --assemble-only # step 3
    python scripts/mechanics/rail_joint_video.py --still-only    # only the vehicle still
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(HERE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_rail_joint_vibration as RJ  # noqa: E402
from src.rendering import meshes as M  # noqa: E402
from src.rendering.camera_move import blend_camera, smooth  # noqa: E402
from src.rendering.deformation_lines import edges_of, face_strain, red_end, strain_colors  # noqa: E402
from src.rendering.scene_params import Material  # noqa: E402
from src.rendering.scene_renderer import FreeCamera, PandaSceneRenderer, make_rasterizer, view_params  # noqa: E402
from src.utils import video_pipeline as vp  # noqa: E402

VID = RJ.OUT / "video"
DATA = ROOT / "data/vehicles/r160_subway_car"
W, H = 1920, 1080
FPS = 50.0
SUB = 3                  # states averaged per video frame (states every 0.004 s)
AMP = 300.0              # drawn / true vertical displacement (body bounce 0.072 mm -> 2.1 cm)
T_START = 12.4           # [s] first frame (steady state: the settling time is 11.44 s)
DURATION = 14.0          # [s] of video, 1x
BAY = (2.0556, 6.3616)   # [m] the R160's bay from door centre to door centre (door pair, window, door pair)
N_EXTRA = 2              # bays added on each side
UNDER_COPY_TO = 5.1      # [m] underframe pieces centred beyond this go with the car ends (bogie side), not with the bays
# track drawing (rail top at z = 0 at rest)
RAIL_H, PAD, SLP_H, SLP_W, SLP_L = 0.172, 0.010, 0.22, 0.26, 2.60
BALLAST_TOP, FORMATION = -0.24, -0.70
SLEEPERS_PER_PANEL = 36  # 36 x 0.685 m in a 25 m rail: 1.03 m gap over every joint
WINDOW = 110.0           # [m] track drawn ahead and behind the car (the far plane is at 100 m)
PANEL_TITLE = "Robotics simulator"


# ================================================================================================= vehicle visual
def _load_parts():
    d = np.load(DATA / "r160_parts.npz")
    meta = json.loads(bytes(d["meta_json"]))
    parts = {}
    for k in d.files:
        if k.endswith("_V"):
            n = k[:-2]
            parts[n] = [d[n + "_V"].astype(float), d[n + "_F"].astype(np.int64), d[n + "_UV"].astype(float),
                        d[n + "_N"].astype(float)]
    return parts, meta


def _slice(V, F, UV, N, normal, origin):
    """Keep the side of the plane the normal points to; uv and normals interpolated on the cut (three slices of the same
    triangles, so the new vertices agree)."""
    from trimesh.intersections import slice_faces_plane

    n, o = np.asarray(normal, float), np.asarray(origin, float)
    V1, F1, UV1 = slice_faces_plane(V, F, n, o, uv=UV)
    _, F2, N12 = slice_faces_plane(V, F, n, o, uv=N[:, :2])
    _, _, N3 = slice_faces_plane(V, F, n, o, uv=np.c_[N[:, 2], np.zeros(len(N))])
    assert np.array_equal(F1, F2)
    N1 = np.c_[N12, N3[:, 0]]
    N1 /= np.maximum(np.linalg.norm(N1, axis=1, keepdims=True), 1e-20)
    return V1, F1, UV1, N1


def _cat(pieces):
    off, out = 0, [[], [], [], []]
    for V, F, UV, N in pieces:
        if len(F) == 0:
            continue
        out[0].append(V); out[1].append(F + off); out[2].append(UV); out[3].append(N)
        off += len(V)
    return [np.concatenate(a) for a in out]


def lengthen(part, c1=BAY[0], c2=BAY[1], k=N_EXTRA):
    """Insert ``k`` copies of the window-and-door bay c1 < |x| < c2 on each side. The cut planes run through the middle of
    door openings, so the copies join seamlessly."""
    V, F, UV, N = part
    ex = np.array([1.0, 0, 0])

    def band(a, b):
        return _slice(*_slice(V, F, UV, N, ex, [a, 0, 0]), -ex, [b, 0, 0])

    def shift(piece, dx):
        return (piece[0] + [dx, 0, 0],) + tuple(piece[1:])

    p = c2 - c1
    pieces = [band(-c1, c1), band(c1, c2), band(-c2, -c1), shift(_slice(V, F, UV, N, ex, [c2, 0, 0]), k * p),
              shift(_slice(V, F, UV, N, -ex, [-c2, 0, 0]), -k * p)]
    for j in range(1, k + 1):
        pieces += [shift(pieces[1], j * p), shift(pieces[2], -j * p)]
    return _cat(pieces)


def lengthen_pieces(part, c1=BAY[0], c2=BAY[1], k=N_EXTRA, keep=UNDER_COPY_TO):
    """``lengthen`` for the underframe, by whole connected pieces (no cuts, so no open ends): pieces centred beyond
    ``keep`` (next to the bogies and at the car ends) move out with the car ends; pieces centred between ``c1`` and
    ``keep`` are repeated with the bays."""
    from prepare_r160_visual import components

    V, F, UV, N = part
    comp = components(V, F)
    lo = np.full(comp.max() + 1, np.inf)
    hi = np.full(comp.max() + 1, -np.inf)
    xf = V[F][:, :, 0]
    np.minimum.at(lo, comp, xf.min(axis=1))
    np.maximum.at(hi, comp, xf.max(axis=1))
    cx = 0.5 * (lo + hi)[comp]                       # centre of each face's piece
    p = c2 - c1

    def pick(sel, dx):
        f = np.flatnonzero(sel)
        used, inv = np.unique(F[f], return_inverse=True)
        return V[used] + [dx, 0, 0], inv.reshape(-1, 3), UV[used], N[used]

    pieces = [pick(np.abs(cx) <= keep, 0.0), pick(cx > keep, k * p), pick(cx < -keep, -k * p)]
    for j in range(1, k + 1):
        pieces += [pick((cx > c1) & (cx <= keep), j * p), pick((cx < -c1) & (cx >= -keep), -j * p)]
    return _cat(pieces)


def _texture(name):
    from PIL import Image

    return np.asarray(Image.open(DATA / name).convert("RGB"), np.float32) / 255.0


class FemBody:
    """The car body drawn as its shell FEM (``carbody/rom.npz`` of ``rail_carbody_fem.py``): quads in car-at-rest
    coordinates (static centre of mass at height ``z_rest``), deformed by the elastic displacement of the modal
    coordinates times ``amp_el``, every quad flat coloured by its face strain (mean |l / l0 - 1| of its edges,
    ``src/rendering/deformation_lines.py``) of the drawn deformation; white 0, #FF0000 at ``red`` and above."""

    def __init__(self, z_rest: float, amp_el: float):
        d = np.load(RJ.CARBODY_ROM)
        self.X = d["x_body"] + np.array([0.0, 0.0, z_rest])
        self.Q = d["quads"].astype(np.int64)
        self.shapes = d["shapes"]                                   # (nm, N, 3)
        self.amp = float(amp_el)
        self.edges = edges_of(self.Q)
        nf = len(self.Q)
        self.vid = self.Q.ravel()                                    # every quad its own 4 vertices (flat colour)
        k = 4 * np.arange(nf)
        self.F = np.concatenate([np.c_[k, k + 1, k + 2], np.c_[k, k + 2, k + 3]])
        self.tri = np.concatenate([self.Q[:, [0, 1, 2]], self.Q[:, [0, 2, 3]]])     # on the nodes (line visibility)
        # quads on each side of every edge (for the back-face test of the mesh lines)
        e_all = np.sort(np.concatenate([self.Q[:, [a, (a + 1) % 4]] for a in range(4)]), axis=1)
        f_all = np.tile(np.arange(nf), 4)
        key = e_all[:, 0] * (len(self.X) + 1) + e_all[:, 1]
        ekey = self.edges[:, 0] * (len(self.X) + 1) + self.edges[:, 1]
        pos = np.searchsorted(ekey, key)
        self._edge_of = pos
        self._face_of = f_all
        L = float(np.ptp(self.X[:, 0]))
        self.L = L
        c = self.X[self.Q].mean(1)
        self.axis_pt = np.c_[np.clip(c[:, 0], -L / 2 + 1.5, L / 2 - 1.5), np.zeros(nf), np.full(nf, self.X[:, 2].mean())]

    def disp(self, xi):
        return np.einsum("k,knc->nc", np.asarray(xi, float), self.shapes)

    def nodes(self, xi):
        """Drawn node positions (car-at-rest coordinates): rest + amp_el x elastic displacement."""
        return self.X + self.amp * self.disp(xi)

    def face_strain(self, xi):
        """Face strain of the drawn mesh divided by amp_el: the true strain to first order."""
        return face_strain(self.X, self.nodes(xi), self.Q) / self.amp

    def surface(self, xi, red):
        P = self.nodes(xi)
        V = P[self.vid]
        q = P[self.Q]
        n = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        out = np.sum(n * (q.mean(1) - self.axis_pt), axis=1) < 0
        n[out] *= -1                                                 # outward normals
        N = np.repeat(n, 4, axis=0)
        C = np.repeat(strain_colors(self.face_strain(xi), red), 4, axis=0)
        return V, N, C

    def facing_edges(self, P, campos):
        """Edges with at least one quad facing the camera (world node positions ``P``)."""
        q = P[self.Q]
        n = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
        c = q.mean(1)
        out_dir = np.sign(np.sum(n * (self.X[self.Q].mean(1) - self.axis_pt), axis=1))   # outward at rest
        face_ok = np.sum(out_dir[:, None] * n * (campos - c), axis=1) > 0
        ok = np.zeros(len(self.edges), bool)
        np.logical_or.at(ok, self._edge_of, face_ok[self._face_of])
        return self.edges[ok]

    def vertex_normals(self, xi):
        """Outward normals at the nodes (mean of the faces around a node), for the back-face test of the lines."""
        V, N, _ = self.surface(xi, 1.0)
        out = np.zeros_like(self.X)
        np.add.at(out, self.vid, N)
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


class CarVisual:
    """The R160 parts fitted to the simulated geometry, in 'car at rest' coordinates (x from the car centre, z from the
    rail top), with the body each part follows: 0 car body, 1-2 bogies (front, rear), 3-6 wheelsets (turning),
    7-10 axle boxes (wheelset motion without turning)."""

    def __init__(self, meta_sim: dict, fem: FemBody | None = None):
        parts, m = _load_parts()
        self.fem = fem
        self.r160 = m
        r0 = meta_sim["vehicle"]["r0"]
        z_axle = r0 - meta_sim["delta0"]
        dz = z_axle - m["axle_z"]                                  # whole model lowered so its axles sit at the simulated height
        bx0 = m["bogie_x"][0]
        self.scale_x = RJ.XB[0] / (bx0 + N_EXTRA * (BAY[1] - BAY[0]))   # body length scale after the inserted bays
        self.wb_scale = (2 * RJ.XW[0]) / m["wheelbase"]
        self.wheel_scale = r0 / m["tread_radius"]
        lift = np.array([0.0, 0.0, dz])

        def body_part(name, pieces=False):
            V, F, UV, N = lengthen_pieces(parts[name]) if pieces else lengthen(parts[name])
            V = V * [self.scale_x, 1, 1] + lift
            N = N / [self.scale_x, 1, 1]
            return V, F, UV, N / np.linalg.norm(N, axis=1, keepdims=True)

        self.shell = body_part("shell")
        self.interior = body_part("interior")
        # with the FEM car body the R160 body shell and its under-floor equipment are not drawn (not part of the FEM)
        under = [] if fem is not None else [list(body_part("under", pieces=True)) + [0]]
        for b in range(2):
            V, F, UV, N = parts[f"bogie{b}"]
            xb_m = m["bogie_x"][b]
            V = np.c_[(V[:, 0] - xb_m) * self.wb_scale + RJ.XB[b], V[:, 1:]] + lift
            under.append([V, F, UV, N, 1 + b])
        for k in range(4):
            xa_m = m["axles_x"][k]
            xa = RJ.XB[k // 2] + RJ.XW[k % 2]
            V, F, UV, N = parts[f"wheel{k}"]
            c = np.array([xa_m, 0.0, m["axle_z"]])
            V = (V - c) * [self.wheel_scale, 1, self.wheel_scale] + [xa, 0, z_axle]
            under.append([V, F, UV, N, 3 + k])
            V, F, UV, N = parts[f"axlebox{k}"]
            V = V - c + [xa, 0, z_axle]
            under.append([V, F, UV, N, 7 + k])
        Vs = _cat([u[:4] for u in under])
        self.under = Vs
        self.under_body = np.concatenate([np.full(len(u[0]), u[4]) for u in under])
        self.length = float(np.ptp(self.shell[0][:, 0])) if fem is None else fem.L

    def meshes(self, r):
        mat = lambda s, sh: Material(specular=s, shininess=sh, label=3)  # noqa: E731
        out = []
        if self.fem is not None:
            V, N, C = self.fem.surface(np.zeros(self.fem.shapes.shape[0]), 1.0)
            out.append(r.mesh(M.TriMesh(V, self.fem.F, N, None, C), material=mat(0.25, 16.0)))
        else:
            for (V, F, UV, N), tex, (s, sh) in ((self.shell, "body.jpg", (0.45, 40.0)), (self.interior, "interior.jpg", (0.1, 8.0))):
                out.append(r.mesh(M.TriMesh(V, F, N, UV), material=mat(s, sh), texture=_texture(tex)))
        V, F, UV, N = self.under
        out.append(r.mesh(M.TriMesh(V, F, N, UV), body=self.under_body, n_bodies=11, material=mat(0.25, 16.0),
                          texture=_texture("undercarriage.jpg")))
        return out


# ================================================================================================= motion
def _rotvec(R):
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(np.asarray(R, float)).as_rotvec()


def _rot(rv):
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(rv).as_matrix()


class Motion:
    """Drawn poses from the states: x relative to the car's nominal position x0 + v t, vertical displacements and rotations
    about the static state (first state) multiplied by ``amp``."""

    def __init__(self, reader, amp: float):
        self.meta = reader.index["meta"]
        self.t = np.asarray(reader.index["times"])
        self.A = {k: reader.array(k).astype(float) for k in ("R", "p", "Rw", "pw", "u", "F")}
        if "xi" in reader.index["keys"]:                              # flexible car body: its modal coordinates
            self.A["xi"] = reader.array("xi").astype(float)
        self.amp = float(amp)
        ids = self.meta["body_names"]
        self.bogie_ids = [ids.index("bogie0"), ids.index("bogie1")]
        self.ws_ids = list(self.meta["wheelset_ids"])
        self.v = self.meta["v"]
        p0 = self.A["p"][0]
        self.x0 = p0[0]
        self.r0 = self.meta["vehicle"]["r0"]

    def x_ref(self, i):
        return self.x0 + self.v * self.t[i]

    def _pose(self, R, p, R0, p0, xref, x_static):
        T = np.eye(4)
        T[:3, :3] = R0 @ _rot(self.amp * _rotvec(R0.T @ R))
        T[:3, 3] = [p[0] - xref, p[1], p0[2] + self.amp * (p[2] - p0[2])]
        Ts = np.eye(4)                       # static pose in car-at-rest coordinates
        Ts[:3, :3] = R0
        Ts[:3, 3] = [p0[0] - x_static, p0[1], p0[2]]
        return T @ np.linalg.inv(Ts)         # maps car-at-rest coordinates of the part to the drawn world

    def transforms(self, i):
        """(11, 4, 4) for CarVisual's bodies at state ``i``."""
        A = self.A
        xs = self.x0
        xr = self.x_ref(i)
        T = [self._pose(A["R"][i], A["p"][i], A["R"][0], A["p"][0], xr, xs)]
        for b in self.bogie_ids:
            T.append(self._pose(A["Rw"][i, b], A["pw"][i, b], A["Rw"][0, b], A["pw"][0, b], xr, xs))
        ws = [self._pose(A["Rw"][i, b], A["pw"][i, b], A["Rw"][0, b], A["pw"][0, b], xr, xs) for b in self.ws_ids]
        for k, b in enumerate(self.ws_ids):
            th = (A["pw"][i, b, 0] - A["pw"][0, b, 0]) / self.r0       # rolling without slip (drawing only)
            c = np.array([A["pw"][0, b, 0] - xs, 0.0, A["pw"][0, b, 2]])
            Sp = np.eye(4)
            Sp[:3, :3] = [[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]]
            Sp[:3, 3] = c - Sp[:3, :3] @ c
            T.append(ws[k] @ Sp)
        T += ws
        return np.array(T)

    def contacts(self, i):
        """World x of the four wheelsets and their track-mass displacement per side (left, right)."""
        return self.A["pw"][i, self.ws_ids, 0], self.A["u"][i]


# ================================================================================================= track
def _noise_texture(n, rgb_a, rgb_b, seed, octaves=((4, 1.0), (16, 0.6), (64, 0.45), (180, 0.35)), contrast=1.0):
    """Tileable value noise (sum of band-limited octaves) mixed between two colours."""
    rng = np.random.default_rng(seed)
    f = np.fft.fftfreq(n)[:, None] ** 2 + np.fft.fftfreq(n)[None, :] ** 2
    img = np.zeros((n, n))
    for k, a in octaves:
        spec = np.fft.fft2(rng.standard_normal((n, n))) * np.exp(-f * (n / k) ** 2 * 2.0)
        o = np.real(np.fft.ifft2(spec))
        img += a * o / o.std()
    img = 1 / (1 + np.exp(-contrast * img / img.std()))
    a, b = np.asarray(rgb_a, float), np.asarray(rgb_b, float)
    return np.clip(a + (b - a) * img[..., None], 0, 1)


def _stone_texture(n=1024, seed=3):
    """Ballast: grey crushed stones (cells of random grey with dark joints)."""
    rng = np.random.default_rng(seed)
    pts = rng.random((900, 2)) * n
    from scipy.spatial import cKDTree

    yy, xx = np.mgrid[0:n, 0:n]
    P = np.c_[xx.ravel(), yy.ravel()].astype(float)
    tiles = np.concatenate([pts + [dx, dy] for dx in (-n, 0, n) for dy in (-n, 0, n)])
    d, idx = cKDTree(tiles).query(P, k=2)
    cell = idx[:, 0] % len(pts)
    shade = 0.36 + 0.20 * rng.random(len(pts))
    tint = rng.normal(0, 0.006, (len(pts), 3)) + [0.02, 0.01, -0.01]
    edge = np.clip((d[:, 1] - d[:, 0]) / 3.0, 0, 1)
    rgb = (shade[cell, None] + tint[cell]) * (0.70 + 0.30 * edge[:, None])
    return np.clip(rgb.reshape(n, n, 3), 0, 1)


RAIL_PROFILE = np.array([  # half-section of a UIC60-like rail (y outward from the rail centre, z down from the top) [m]
    [0.0, 0.0], [0.030, -0.002], [0.036, -0.012], [0.036, -0.045], [0.012, -0.060], [0.009, -0.140],
    [0.030, -0.155], [0.075, -0.163], [0.075, -0.172]])
FISH_PROFILE = np.array([[0.012, -0.058], [0.030, -0.066], [0.030, -0.134], [0.012, -0.142]])


def _full_section(half):
    left = half[::-1] * [-1, 1]
    return np.concatenate([left[:-1], half])


def extrude(section, s, z_off, y0, colors):
    """Flat-shaded strip along x: ``section`` (P, 2) (y, z) open polyline at stations ``s`` (N,) raised by ``z_off`` (N,);
    one colour per section edge (vertices duplicated per edge)."""
    P = len(section)
    N = len(s)
    E = P - 1
    a, b = section[:-1], section[1:]
    V = np.empty((E, N, 2, 3))
    V[:, :, 0, 0] = s[None, :]
    V[:, :, 1, 0] = s[None, :]
    V[:, :, 0, 1] = y0 + a[:, None, 0]
    V[:, :, 1, 1] = y0 + b[:, None, 0]
    V[:, :, 0, 2] = a[:, None, 1] + z_off[None, :]
    V[:, :, 1, 2] = b[:, None, 1] + z_off[None, :]
    base = (np.arange(E)[:, None] * N + np.arange(N - 1)[None, :]) * 2
    q0, q1, q2, q3 = base, base + 1, base + 2, base + 3
    F = np.concatenate([np.stack([q0, q2, q3], -1).reshape(-1, 3), np.stack([q0, q3, q1], -1).reshape(-1, 3)])
    C = np.repeat(np.asarray(colors, float), N * 2, axis=0)
    return V.reshape(-1, 3), F, C


def _stations_template(L=25.0):
    """Stations of one 25 m rail from a joint (s = 0) to the next: 2 cm within 0.6 m of a joint, else 15 cm."""
    fine = np.arange(0.0, 0.6, 0.02)
    coarse = np.arange(0.6, L - 0.6, 0.15)
    return np.unique(np.round(np.concatenate([fine, coarse, L - fine[::-1][:-1], [L - 0.6]]), 6))


class Track:
    """Rails, fishplates and sleepers drawn around the car each frame (world-fixed stations, a fixed count), ballast and
    ground as fixed world meshes moved with the train frame."""

    def __init__(self, motion: Motion, r):
        self.mo = motion
        self.L = RJ.JOINT["L"]
        self.a = RJ.V["a"]
        self.beta = RJ.TRK["beta"]
        self.chi = RJ.TRK["chi"]
        self.np_ = int(np.ceil(2 * WINDOW / self.L)) + 1
        self.tmpl = _stations_template(self.L)
        self.Ls = RJ.TR["Ls"]
        # rails (both) + fishplates: one dynamic mesh
        sec = _full_section(RAIL_PROFILE)
        rust, steel, dark = (0.42, 0.27, 0.18), (0.80, 0.80, 0.82), (0.25, 0.22, 0.20)
        e = len(sec) - 1
        top = {e // 2 - 1, e // 2}                         # the two edges at the top of the head: polished running band
        self.rail_sec = sec
        self.rail_col = [steel if j in top else rust for j in range(e)]
        self.fish_col = [dark] * (len(FISH_PROFILE) - 1)
        V, F, C = self._rails(0)
        self.rails = r.mesh(M.TriMesh(V, F, None, None, C), material=Material(specular=0.5, shininess=48.0, label=0))
        V, F, C = self._sleepers(0)
        self.sleepers = r.mesh(M.TriMesh(V, F, None, None, C), material=Material(specular=0.08, shininess=8.0, label=0))
        # ballast and ground: world meshes over the run, shifted by -x_ref each frame
        t = motion.t
        x_lo, x_hi = motion.x0 - 2 * WINDOW - 50, motion.x0 + motion.v * t[-1] + 2 * WINDOW + 50
        self.ballast = r.mesh(self._ballast(x_lo, x_hi), material=Material(specular=0.05, shininess=6.0, label=0),
                              texture=_stone_texture())
        self.ground = r.mesh(self._ground(x_lo - 400, x_hi + 400), material=Material(specular=0.02, shininess=4.0, label=0),
                             texture=_noise_texture(1024, (0.36, 0.40, 0.22), (0.52, 0.50, 0.33), seed=7))

    # ---- geometry
    def _stations(self, xref):
        k0 = int(np.floor((xref - WINDOW) / self.L))
        return (k0 + np.arange(self.np_))[:, None] * self.L + self.tmpl[None, :]

    def deflection(self, s, i):
        """Rail deflection (true, m) per rail at world positions s: the static deflection shape of a rail on an elastic
        foundation under every wheelset, weighted so that it equals the simulated track-mass displacement under each."""
        xw, u = self.mo.contacts(i)
        b = self.beta

        def phi(d):
            d = np.abs(d)
            return np.exp(-b * d) * (np.cos(b * d) + np.sin(b * d))
        Phi = phi(xw[:, None] - xw[None, :])
        c = np.linalg.solve(Phi, u)                        # (4, 2)
        return phi(np.asarray(s)[..., None] - xw) @ c      # (..., 2)

    def rail_z(self, s, i):
        """Drawn rail-top height per rail: amp x (dip + deflection)."""
        return self.mo.amp * (RJ.rail(s)[..., None] + self.deflection(s, i))

    def _rails(self, i):
        xr = self.mo.x_ref(i)
        s = self._stations(xr).ravel()
        z = self.rail_z(s, i)
        Vs, Fs, Cs, off = [], [], [], 0
        u = np.abs(np.mod(s + self.L / 2, self.L) - self.L / 2)
        fish = u <= 0.45
        for side, y0 in ((0, self.a), (1, -self.a)):
            for sec, col, sel in ((self.rail_sec, self.rail_col, slice(None)), (FISH_PROFILE, self.fish_col, fish),
                                  (FISH_PROFILE * [-1, 1], self.fish_col, fish)):
                ss = s[sel]
                if sel is fish:   # fishplate pieces: one strip per joint (break between joints)
                    for g in np.split(np.flatnonzero(fish), np.flatnonzero(np.diff(np.flatnonzero(fish)) > 1) + 1):
                        V, F, C = extrude(sec, s[g] - xr, z[g, side], y0, col)
                        Vs.append(V); Fs.append(F + off); Cs.append(C); off += len(V)
                    continue
                V, F, C = extrude(sec, ss - xr, z[:, side], y0, col)
                Vs.append(V); Fs.append(F + off); Cs.append(C); off += len(V)
        return np.concatenate(Vs), np.concatenate(Fs), np.concatenate(Cs)

    def _sleeper_x(self, xref):
        k0 = int(np.floor((xref - WINDOW) / self.L))
        j = np.arange(SLEEPERS_PER_PANEL) - (SLEEPERS_PER_PANEL - 1) / 2
        return ((k0 + np.arange(self.np_))[:, None] * self.L + self.L / 2 + j[None, :] * self.Ls).ravel()

    def _sleepers(self, i):
        xr = self.mo.x_ref(i)
        xs = self._sleeper_x(xr)
        dz = self.mo.amp * self.chi * self.deflection(xs, i).mean(axis=1)
        top = -RAIL_H - PAD
        box = M.box((0, 0, top - SLP_H / 2), (SLP_W, SLP_L, SLP_H))
        clip = M.box((0, 0, top + 0.02), (0.14, 0.06, 0.04))                  # rail clips and pads, dark
        parts = [(box, (0.56, 0.55, 0.53))] + [(clip.transformed(np.eye(3), [0, y, 0]), (0.18, 0.18, 0.19))
                                                 for y in (self.a - 0.06, self.a + 0.06, -self.a - 0.06, -self.a + 0.06)]
        tV = np.concatenate([p.vertices for p, _ in parts])
        tF, off = [], 0
        for p, _ in parts:
            tF.append(p.faces + off); off += len(p.vertices)
        tF = np.concatenate(tF)
        tC = np.concatenate([np.tile(c, (len(p.vertices), 1)) for p, c in parts])
        n = len(xs)
        V = tV[None] + np.stack([xs - xr, np.zeros(n), dz], -1)[:, None, :]
        F = tF[None] + (np.arange(n) * len(tV))[:, None, None]
        return V.reshape(-1, 3), F.reshape(-1, 3), np.tile(tC, (n, 1))

    @staticmethod
    def _ballast(x0, x1):
        sec = np.array([[-2.55, FORMATION], [-1.75, BALLAST_TOP], [1.75, BALLAST_TOP], [2.55, FORMATION]])
        s = np.arange(x0, x1 + 5.0, 5.0)
        # strips with their own uv (v across the strip 0 -> 1: textures repeat along u only)
        Vs, Fs, UVs, off = [], [], [], 0
        for a, b in zip(sec[:-1], sec[1:]):
            wlen = float(np.hypot(*(b - a)))
            nv = max(1, int(round(wlen / 1.2)))
            for q in range(nv):
                p0 = a + (b - a) * q / nv
                p1 = a + (b - a) * (q + 1) / nv
                V = np.zeros((len(s), 2, 3))
                V[:, 0] = np.c_[s, np.full(len(s), p0[0]), np.full(len(s), p0[1])]
                V[:, 1] = np.c_[s, np.full(len(s), p1[0]), np.full(len(s), p1[1])]
                UV = np.zeros((len(s), 2, 2))
                UV[:, :, 0] = (s / 1.2)[:, None]
                UV[:, 0, 1], UV[:, 1, 1] = 0.0, 1.0
                k = np.arange(len(s) - 1) * 2
                F = np.concatenate([np.c_[k, k + 2, k + 3], np.c_[k, k + 3, k + 1]])
                Vs.append(V.reshape(-1, 3)); UVs.append(UV.reshape(-1, 2)); Fs.append(F + off); off += 2 * len(s)
        return M.TriMesh(np.concatenate(Vs), np.concatenate(Fs), None, np.concatenate(UVs))

    @staticmethod
    def _ground(x0, x1, half=900.0, strip=15.0):
        s = np.linspace(x0, x1, 40)
        ys = np.arange(-half, half + strip, strip)
        Vs, Fs, UVs, off = [], [], [], 0
        for y0, y1 in zip(ys[:-1], ys[1:]):
            V = np.zeros((len(s), 2, 3))
            V[:, 0] = np.c_[s, np.full(len(s), y0), np.full(len(s), FORMATION - 0.002)]
            V[:, 1] = np.c_[s, np.full(len(s), y1), np.full(len(s), FORMATION - 0.002)]
            UV = np.zeros((len(s), 2, 2))
            UV[:, :, 0] = (s / strip)[:, None]
            UV[:, 0, 1], UV[:, 1, 1] = 0.0, 1.0
            k = np.arange(len(s) - 1) * 2
            F = np.concatenate([np.c_[k, k + 2, k + 3], np.c_[k, k + 3, k + 1]])
            Vs.append(V.reshape(-1, 3)); UVs.append(UV.reshape(-1, 2)); Fs.append(F + off); off += 2 * len(s)
        return M.TriMesh(np.concatenate(Vs), np.concatenate(Fs), None, np.concatenate(UVs))

    def update(self, i):
        xr = self.mo.x_ref(i)
        V, _, _ = self._rails(i)
        self.rails.set_vertices(V)
        V, _, _ = self._sleepers(i)
        self.sleepers.set_vertices(V)
        T = np.eye(4)
        T[0, 3] = -xr
        self.ballast.set_transforms(T[None])
        self.ground.set_transforms(T[None])

    def meshes(self):
        return [self.ground, self.ballast, self.sleepers, self.rails]


# ================================================================================================= renderer
class RailRenderer(PandaSceneRenderer):
    """The scene renderer's drawing (shaders, lights, shadows) with an outdoor rail scene instead of the Panda table:
    the car follows the states, the track is drawn around it; everything is in the train frame (x relative to
    x0 + v t), so the shadow map stays on the car."""

    def __init__(self, motion: Motion, car: CarVisual, backend=None, red: float = 1.0):  # noqa: D107 (no Panda: the base __init__ is not called)
        self.r = make_rasterizer(backend, shadow_res=6144)
        self.backend = self.r.name
        self.mo = motion
        self.car = car
        self.red = red
        self.car_meshes = car.meshes(self.r)
        self.track = Track(motion, self.r)
        self.floor = self.room = None
        self._overlay = None
        self._version = 0
        self._shadow_key = None
        self._lf = None
        self.light = dict(key_dir=(0.0, 0.42, -0.91), key=0.80, key_spec=0.40, fill_dir=(0.3, -0.5, -0.8), fill=0.22,
                          head=0.10, head_spec=0.05, ambient=0.30, sky_top=(0.47, 0.64, 0.88), sky_bottom=(0.83, 0.88, 0.94),
                          checker=1.0, checker_rgb=((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))
        self._frame = True

    def set_state(self, i: int, still: bool = False) -> None:
        T = self.mo.transforms(i)
        if self.car.fem is not None:
            V, N, C = self.car.fem.surface(self.mo.A["xi"][i], self.red)
            self.car_meshes[0].set_vertices(V, N)
            self.car_meshes[0].set_colors(C)
            self.car_meshes[0].set_transforms(T[:1])
            self.car_meshes[1].set_transforms(T)
        else:
            self.car_meshes[0].set_transforms(T[:1])
            self.car_meshes[1].set_transforms(T[:1])
            self.car_meshes[2].set_transforms(T)
        self.track.update(i)
        self._version += 1

    def scene_meshes(self, **kw) -> list:
        return self.track.meshes() + self.car_meshes

    def _light_frame(self):
        kd_key = tuple(float(x) for x in self.light["key_dir"])
        if self._lf is not None and self._lf_key == kd_key:
            return self._lf
        self._lf_key = kd_key
        kd = -np.asarray(self.light["key_dir"], float)
        lz = -kd / np.linalg.norm(kd)
        lx = np.cross(lz, [0.0, 0.0, 1.0]) if abs(lz[2]) < 0.99 else np.array([1.0, 0.0, 0.0])
        lx /= np.linalg.norm(lx)
        ly = np.cross(lz, lx)
        lo, hi = np.array([-21.0, -3.2, FORMATION - 0.1]), np.array([21.0, 4.8, 4.0])
        C = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        Q = C @ np.stack([lx, ly, lz], axis=1)
        ext = float(max(np.ptp(Q[:, 0]), np.ptp(Q[:, 1])))
        S = self.r.shadow_res
        scale = (S - 2) / ext
        Lm = np.stack([scale * lx, scale * ly, lz])
        Lo = np.array([scale * Q[:, 0].min() - 1.0, scale * Q[:, 1].min() - 1.0, 0.5 * (Q[:, 2].min() + Q[:, 2].max())])
        self._lf = (Lm.reshape(-1), Lo, 1.0 / scale)
        return self._lf

    def image(self, idx, cam, w=W, h=H, ss=None) -> np.ndarray:
        """Average of the images of the states ``idx`` (motion blur over the exposure)."""
        acc = None
        for i in idx:
            self.set_state(int(i))
            img = self.render(w, h, cam, supersample=ss).astype(np.float32)
            acc = img if acc is None else acc + img
        return np.clip(np.round(acc / len(idx)), 0, 255).astype(np.uint8)


# ================================================================================================= camera and panel
def _beside_panel(cam, frac=0.16):
    cam = cam.copy()
    cam.lookat = cam.lookat - frac * cam.distance * cam.basis()[2]
    return cam


def camera_wide():
    return _beside_panel(FreeCamera(lookat=np.array([0.0, 0.0, 1.6]), distance=44.0, azimuth=80.0, elevation=-6.0, fovy=40.0),
                         0.21)


def camera_bogie():
    return _beside_panel(FreeCamera(lookat=np.array([RJ.XB[0] - 0.2, 0.0, 0.75]), distance=6.5, azimuth=70.0, elevation=-6.0,
                                    fovy=40.0), 0.15)


MOVE = (3.0, 8.0)   # [s of video] the dolly from the wide view to the bogie


def camera_at(tv: float) -> FreeCamera:
    u = smooth((tv - MOVE[0]) / (MOVE[1] - MOVE[0]))
    return blend_camera(camera_wide(), camera_bogie(), u)


def load_note(meta):
    la = meta["loadavg_start"][0]
    return (f"machine shared: load {la:.1f} on {meta['cpus']} CPUs\n(this run, its check run and other jobs)" if la > 1.0
            else f"machine nearly idle: load {la:.1f} on {meta['cpus']} CPUs")


def panel_rows(mo: Motion, i: int) -> list:
    from src.rendering.status_panel import DIM_RGB, Cell, Row

    m = mo.meta
    A = mo.A
    zc = 1e3 * (A["p"][i, 2] - A["p"][0, 2])
    th = 1e6 * (_rotvec(A["R"][0].T @ A["R"][i]))[1]
    F = 1e-3 * A["F"][i, 0, 0]
    v = m["v"]
    return [
        Row("Time", [Cell(f"{mo.t[i]:.2f} s")], note=f"steady state (settled after {m['settle_s']:.1f} s)"),
        Row("Simulated", [Cell("rail car, joints", font="value")],
            note="car of Demir 2016: body 48.2 t, 2 bogies,\n4 wheelsets; Hertz wheel-rail contact,\n"
                 "track masses; dipped joints every 25 m,\n0.8 mm deep (Mandal et al. 2016)"),
        Row("Speed", [Cell(f"{v:.1f} m/s"), Cell(f"{3.6 * v:.1f} km/h", DIM_RGB, font="small")], rule=True,
            note=f"joints pass at {v / RJ.JOINT['L']:.3f} Hz; body bounce\nmode 0.927 Hz (resonance)"),
        Row("Body bounce", [Cell(f"{zc:+.3f} mm")],
            note=f"true; steady amplitude {1e3 * m['amp_sim']['z_c']:.4f} mm\n(linear theory {1e3 * m['amp_theory']['z_c']:.4f} mm)"),
        Row("Body pitch", [Cell(f"{th:+.2f} \u00b5rad")],
            note=f"true; amplitude {1e6 * m['amp_sim']['pitch']:.2f} \u00b5rad\n(theory {1e6 * m['amp_theory']['pitch']:.2f} \u00b5rad)"),
        Row("Wheel-rail force", [Cell(f"{F:.1f} kN")],
            note=f"front wheel, left rail; static {1e-3 * m['P0']:.1f} kN;\nin the run {1e-3 * m['F_min_N']:.1f} to {1e-3 * m['F_max_N']:.1f} kN"),
        Row("Drawing", [Cell(f"vertical \u00d7{mo.amp:.0f}")], rule=True,
            note=f"body, bogies, wheelsets, rail dips and\nrail deflection at {mo.amp:.0f}\u00d7 true size;\n"
                 "lengths true; wheels turn at v / r0;\ncar model: R160, Open Robotics,\nCC BY 4.0, lengthened"),
        Row("Sim. speed", [Cell(f"{m['rtf_physics']:.2f}\u00d7 real time")],
            note=f"physics alone, this run (native C++ loop,\none core, dt {1e6 * m['dt']:.0f} \u00b5s);\n{load_note(m)}"),
    ]


# ================================================================================================= flexible car body
AMP_EL = 10000.0          # drawn / true elastic displacement of the car body (the rigid motion keeps AMP)
FEM_DURATION = 10.0       # [s] of video, 1x
FEM_MOVE = (2.5, 6.5)     # [s of video] the move from the wide view to the close-up of the car body
FEM_LINES = (5.5, 6.5)    # [s of video] the mesh lines fade in (smoothstep) as the camera arrives; held to the end
CLOSE_LOOK = (0.0, -1.5, 2.6)    # [m] close-up target: mid car, side wall and roof facing the camera


def _closeup_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("can_closeup", ROOT / "examples" / "d_can_crush" / "closeup.py")
    cu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cu)       # line drawing helpers (projection, z-buffer visibility, anti-aliased lines)
    return cu


def camera_fem_close():
    return _beside_panel(FreeCamera(lookat=np.array(CLOSE_LOOK), distance=12.0, azimuth=72.0, elevation=-16.0, fovy=40.0),
                         0.15)


def camera_fem_at(tv: float) -> FreeCamera:
    u = smooth((tv - FEM_MOVE[0]) / (FEM_MOVE[1] - FEM_MOVE[0]))
    return blend_camera(camera_wide(), camera_fem_close(), u)


def lines_alpha(tv: float) -> float:
    return smooth((tv - FEM_LINES[0]) / (FEM_LINES[1] - FEM_LINES[0]))


def fem_world(mo: Motion, fem: FemBody, i: int):
    """World positions of the drawn FEM nodes and their outward normals at state ``i``."""
    T = mo.transforms(i)[0]
    xi = mo.A["xi"][i]
    P = fem.nodes(xi) @ T[:3, :3].T + T[:3, 3]
    return P, fem.vertex_normals(xi) @ T[:3, :3].T


def fem_red_end(mo: Motion, fem: FemBody, n: int) -> tuple[float, float]:
    """99th percentile of the face strain over all faces and all states shown (true strain), and the largest."""
    idx = sorted({j for k in range(n) for j in frame_indices(mo, k)[0]})
    vals = [fem.face_strain(mo.A["xi"][i]) for i in idx]
    return red_end(vals), float(max(v.max() for v in vals))


def fem_panel_rows(mo: Motion, i: int, red: float, fem_info: dict) -> list:
    from src.rendering.status_panel import DIM_RGB, Cell, Row

    m = mo.meta
    A = mo.A
    fl = m["flex"]
    zc = 1e3 * (A["p"][i, 2] - A["p"][0, 2])
    th = 1e6 * (_rotvec(A["R"][0].T @ A["R"][i]))[1]
    w = 1e6 * float(np.asarray(fl["phi_mid"]) @ A["xi"][i])
    v = m["v"]
    f = fl["f_hz"]
    acc = fem_info["accuracy"]
    return [
        Row("Time", [Cell(f"{mo.t[i]:.2f} s")], note=f"steady state (settled after {m['settle_s']:.1f} s)"),
        Row("Simulated", [Cell("rail car, flexible body", font="value")],
            note="car of Demir 2016: body 48.2 t, 2 bogies,\n4 wheelsets; Hertz contact, track masses;\n"
                 "dipped joints every 25 m, 0.8 mm deep"),
        Row("Car body", [Cell("shell FEM, reduced", font="value")],
            note=f"{fem_info['mesh']['elements']} shell quads, {fem_info['mesh']['dofs']} DOF;\n"
                 f"kept: bending {f[0]:.1f}, {f[1]:.1f}, {f[2]:.1f} Hz\n+ 2 static corrections; "
                 f"ROM vs full FEM:\nstatic exact, harmonic < {100 * acc:.1f} % to 15 Hz"),
        Row("Speed", [Cell(f"{v:.1f} m/s"), Cell(f"{3.6 * v:.1f} km/h", DIM_RGB, font="small")], rule=True,
            note=f"joints pass at {v / RJ.JOINT['L']:.3f} Hz; harmonic\n{round(9.9 / (v / RJ.JOINT['L']))} near bending 9.9 Hz"),
        Row("Body bounce", [Cell(f"{zc:+.3f} mm")],
            note=f"true; amplitude {1e3 * m['amp_sim']['z_c']:.4f} mm\n(linear theory {1e3 * m['amp_theory']['z_c']:.4f} mm)"),
        Row("Body pitch", [Cell(f"{th:+.2f} \u00b5rad")],
            note=f"true; amplitude {1e6 * m['amp_sim']['pitch']:.2f} \u00b5rad\n(theory {1e6 * m['amp_theory']['pitch']:.2f} \u00b5rad)"),
        Row("Mid-car bending", [Cell(f"{w:+.2f} \u00b5m")],
            note=f"true elastic deflection, floor centre;\namplitude {1e6 * m['amp_sim']['bend']:.2f} \u00b5m "
                 f"(theory {1e6 * m['amp_theory']['bend']:.2f} \u00b5m)"),
        Row("Face strain", [Cell("0"), Cell(f">= {red:.2g}")], colorbar="white_redff", rule=True,
            note="true strain of the vibration about the\nstatic state (99th percentile of the run)"),
        Row("Drawing", [Cell(f"bending \u00d7{AMP_EL:.0f}")],
            note=f"elastic deflection \u00d7{AMP_EL:.0f}; rigid motion of\nbody, bogies, wheelsets, rail \u00d7{mo.amp:.0f};\n"
                 "static sag not drawn; lengths true;\nbogies: R160 (Open Robotics, CC BY 4.0)"),
        Row("Sim. speed", [Cell(f"{m['rtf_physics']:.2f}\u00d7 real time")],
            note=f"physics alone, this run (native C++ loop,\none core, dt {1e6 * m['dt']:.0f} \u00b5s);\n{load_note(m)}"),
    ]


def render_clips_fem(amp=AMP, n_frames=None) -> dict:
    from PIL import Image

    from src.rendering.status_panel import StatusPanel

    cu = _closeup_module()
    r = vp.StateReader(VID / "states")
    mo = Motion(r, amp)
    fem = FemBody(float(mo.A["p"][0, 2]), AMP_EL)
    car = CarVisual(r.index["meta"], fem)
    n = int(round(FEM_DURATION * FPS)) if n_frames is None else int(n_frames)
    red, smax = fem_red_end(mo, fem, int(round(FEM_DURATION * FPS)))
    rend = RailRenderer(mo, car, red=red)
    fem_info = json.loads((RJ.CARBODY_ROM.parent / "carbody.json").read_text())
    harm = [h for h in fem_info["accuracy"]["harmonic"]]
    fem_info["accuracy"] = max(max(h["rel_err_att"], h["rel_err_mid"]) for h in harm)
    panel = StatusPanel(PANEL_TITLE)
    clips = VID / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    still_at = {0: "still_wide", int(0.5 * (FEM_MOVE[0] + FEM_MOVE[1]) * FPS): "still_move", n - 1: "still_close"}
    t0 = time.perf_counter()
    with vp.ClipWriter(clips / "main.mp4", fps=FPS) as cw, vp.ClipWriter(clips / "main_panel.mp4", fps=FPS) as pw:
        for k in range(n):
            tv = k / FPS
            idx, ic = frame_indices(mo, k)
            cam = camera_fem_at(tv)
            img = rend.image(idx, cam)
            al = lines_alpha(tv)
            if al > 0:
                P, _ = fem_world(mo, fem, ic)
                E = fem.facing_edges(P, view_params(cam, W, H)[1])
                lined = cu.draw_lines(img, cam, P, E, None, None, width=1.0, tri=fem.tri, eps=0.2)
                img = np.round((1 - al) * img.astype(np.float32) + al * lined.astype(np.float32)).astype(np.uint8)
            pimg = panel.draw(img, fem_panel_rows(mo, ic, red, fem_info))
            cw.write(img)
            pw.write(pimg)
            if k in still_at:
                Image.fromarray(img).save(VID / f"{still_at[k]}.png")
                Image.fromarray(pimg).save(VID / f"{still_at[k]}_panel.png")
            if k % 50 == 0:
                print(f"  frame {k}/{n}  {time.perf_counter() - t0:.0f} s", flush=True)
    info = dict(fps=FPS, n_frames=n, t_start=float(mo.t[frame_indices(mo, 0)[1]]), amp=amp, amp_el=AMP_EL,
                sub_states=SUB, render_s=time.perf_counter() - t0, backend=rend.backend, car_length_m=car.length,
                strain_red_end=red, strain_max=smax, camera_move_s=FEM_MOVE, lines_fade_s=FEM_LINES, close_look=CLOSE_LOOK,
                car_body="shell FEM (carbody/rom.npz)", bogie_wheelbase_scale=car.wb_scale, wheel_scale=car.wheel_scale)
    (clips / "render.json").write_text(json.dumps(info, indent=1))
    return info


# ================================================================================================= steps 2 and 3
def frame_indices(mo: Motion, k: int):
    step = int(round(1.0 / (FPS * (mo.t[1] - mo.t[0]))))
    i0 = int(round(T_START / (mo.t[1] - mo.t[0]))) + k * step
    return [i0 + j - SUB // 2 for j in range(SUB)], i0


def render_clips(amp=AMP, n_frames=None) -> dict:
    from PIL import Image

    from src.rendering.status_panel import StatusPanel

    r = vp.StateReader(VID / "states")
    mo = Motion(r, amp)
    car = CarVisual(r.index["meta"])
    rend = RailRenderer(mo, car)
    panel = StatusPanel(PANEL_TITLE)
    clips = VID / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    n = int(round(DURATION * FPS)) if n_frames is None else int(n_frames)
    still_at = {0: "still_wide", int(0.5 * (MOVE[0] + MOVE[1]) * FPS): "still_move", n - 1: "still_bogie"}
    t0 = time.perf_counter()
    with vp.ClipWriter(clips / "main.mp4", fps=FPS) as cw, vp.ClipWriter(clips / "main_panel.mp4", fps=FPS) as pw:
        for k in range(n):
            idx, ic = frame_indices(mo, k)
            img = rend.image(idx, camera_at(k / FPS))
            pimg = panel.draw(img, panel_rows(mo, ic))
            cw.write(img)
            pw.write(pimg)
            if k in still_at:
                Image.fromarray(img).save(VID / f"{still_at[k]}.png")
                Image.fromarray(pimg).save(VID / f"{still_at[k]}_panel.png")
            if k % 50 == 0:
                print(f"  frame {k}/{n}  {time.perf_counter() - t0:.0f} s", flush=True)
    info = dict(fps=FPS, n_frames=n, t_start=float(mo.t[frame_indices(mo, 0)[1]]), amp=amp, sub_states=SUB,
                render_s=time.perf_counter() - t0, backend=rend.backend, car_length_m=car.length,
                car_scale_x=car.scale_x, bogie_wheelbase_scale=car.wb_scale, wheel_scale=car.wheel_scale,
                camera_move_s=MOVE)
    (clips / "render.json").write_text(json.dumps(info, indent=1))
    return info


def assemble() -> dict:
    clips = VID / "clips"
    fps = json.loads((clips / "render.json").read_text())["fps"]
    return {name: vp.assemble([vp.Cut(str(clips / clip))], VID / name, size=(W, H), fps=fps)
            for name, clip in (("video_clean.mp4", "main.mp4"), ("video_detailed.mp4", "main_panel.mp4"))}


def render_still(path=RJ.OUT / "vehicle_render.png", w=3200, h=820):
    """Side view of the car at rest on the track (first state), for the paper."""
    from PIL import Image

    r = vp.StateReader(VID / "states")
    mo = Motion(r, 1.0)
    car = CarVisual(r.index["meta"])
    rend = RailRenderer(mo, car)
    cam = FreeCamera(lookat=np.array([0.0, 0.0, 1.45]), distance=31.0, azimuth=80.0, elevation=-4.0, fovy=18.0)
    img = rend.image([0], cam, w, h)
    Image.fromarray(img).save(path)
    cam2 = FreeCamera(lookat=np.array([RJ.XB[0] - 0.3, 0.0, 0.9]), distance=7.0, azimuth=66.0, elevation=-6.0, fovy=40.0)
    Image.fromarray(rend.image([0], cam2, 1800, 1100)).save(path.with_name("vehicle_render_bogie.png"))
    return path


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--amp", type=float, default=AMP)
    ap.add_argument("--assemble-only", action="store_true")
    ap.add_argument("--still-only", action="store_true")
    ap.add_argument("--frames", type=int, default=None, help="render only this many frames (tests)")
    a = ap.parse_args(argv)
    os.environ.setdefault("SIM_RENDERER", "gl")
    flexible = "xi" in vp.StateReader(VID / "states").index["keys"]
    if a.still_only:
        print(render_still())
        return
    if not a.assemble_only:
        print(json.dumps((render_clips_fem if flexible else render_clips)(a.amp, a.frames), indent=1))
    print(json.dumps(assemble(), indent=1, default=str))


if __name__ == "__main__":
    main()
