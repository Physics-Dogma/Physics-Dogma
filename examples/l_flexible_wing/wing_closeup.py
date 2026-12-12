"""Deformation close-up of the flexible-wing video: wing panels coloured by element strain, all lines in one dark colour (CLAUDE.md).

Strain measure (the same for the beam elements and the wing surface): the outer-fibre bending strain of the beam element,
``eps = |w''| t / 2`` with ``w''`` the flapwise curvature of the element (largest of its two end values, from the Hermite shape
functions of the clamped beam) and ``t / 2`` the half thickness of the airfoil at the spar position at the element centre.
The wing surface panels (triangles of the lofted skin) are coloured by the strain of the beam element under them (a strip between two
stations takes the larger element index of its two stations; the surface is lofted from sections that turn rigidly with the beam, so the
panel edge lengths themselves do not change): white 0, #FF0000 at the 99th percentile over all panels and all frames of the run
(``red_end``, from a first pass over the logged modal coordinates; larger values stay red). The panel edges (rib loops and every 3rd chordwise
line) and the beam elements (axis nodes joined by straight segments, drawn thick through the skin) are plain dark lines.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from src.aero.flexwing.beam import hermite  # noqa: E402
from src.rendering.deformation_lines import EDGE_COLOR, red_end as _red_end, strain_colors  # noqa: E402

_spec = importlib.util.spec_from_file_location("can_closeup", ROOT / "examples" / "d_can_crush" / "closeup.py")
cu = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cu)   # generic line drawing helpers (project, hidden line test, anti-aliased lines, colour bar)

N_AF = 22          # points per half of the airfoil loop in the visual mesh (n_pt = 2 N_AF)
SPAN_LINE_STEP = 3  # every 3rd chordwise (spanwise running) panel line is drawn
HOLD = 2           # video frames per control step in the close-up
CLOSE_DIST, CLOSE_ELEV = 1.5, -28.0
LOOK_BODY = (-0.05, -0.50, 0.0)   # look-at point in the body frame: the middle of the right half wing
GUST_PRE, GUST_POST = 0.1, 1.0   # window [gust onset - pre, onset + post] [s]


class WingStrain:
    """Linear maps from the modal coordinates to the element strain of both beam halves."""

    def __init__(self, sim):
        cfg = sim.cfg
        wing, p = cfg.wing, cfg.params
        from src.aero.flexwing.section import Naca4

        af = Naca4.from_code(p.airfoil)
        yt_frac = float(af.thickness(np.array([p.spar_x]))[0])
        self.wing = wing
        self.C, self.yt, self.station_el, self.sections = [], [], [], []
        xi = np.array([0.0, 1.0])
        for h in range(2):
            bm, fr = wing.beams[h], wing.frames[h]
            Phi = np.zeros((bm.ndof, wing.n))
            Phi[:, wing.offsets[h]:wing.offsets[h + 1]] = wing.halves[h]["Phi"]
            X = bm.nodal(Phi)   # (nodes, 5, n)
            C = np.zeros((bm.n_el, 2, wing.n))
            for e in range(bm.n_el):
                L = bm.s[e + 1] - bm.s[e]
                _, _, d2 = hermite(xi, L)
                C[e] = d2[:, 0:1] * X[e, 0] + d2[:, 1:2] * X[e, 1] + d2[:, 2:3] * X[e + 1, 0] + d2[:, 3:4] * X[e + 1, 1]
            s_mid = 0.5 * (bm.s[:-1] + bm.s[1:])
            y_mid = np.abs((fr.r0[None] + s_mid[:, None] * fr.e_s[None])[:, 1])
            self.C.append(C)
            self.yt.append(yt_frac * p.chord(y_mid))

    def element_strain(self, eta: np.ndarray) -> list[np.ndarray]:
        return [np.abs(C @ eta).max(axis=1) * yt for C, yt in zip(self.C, self.yt)]

    def run_max(self, etas: np.ndarray) -> float:
        return float(max(max(s.max() for s in self.element_strain(e)) for e in etas))


class WingLines:
    """Edges of the wing surface meshes (one per half) and of the beam, with the element index of every edge."""

    def __init__(self, sim, strain: WingStrain):
        from src.aero.flexwing.visual import GliderVisual

        self.sim, self.strain = sim, strain
        sim.visual = getattr(sim, "visual", None) or GliderVisual(sim.cfg)
        self.edges, self.el, self.node_s = [], [], []
        for h, half in enumerate(sim.visual.halves):
            bm, fr = sim.cfg.wing.beams[h], sim.cfg.wing.frames[h]
            n_st, n_pt = len(half["y"]), 2 * N_AF
            s = np.clip((half["le"] - fr.r0) @ fr.e_s, -1.0, bm.L)
            k = np.where(s > 0.0, np.clip(np.searchsorted(bm.s, s) - 1, 0, bm.n_el - 1), -1)   # -1: inside the clamped root, no strain
            E, K = [], []
            for i in range(n_st):                                   # rib loops
                a = i * n_pt + np.arange(n_pt)
                E.append(np.stack([a, np.roll(a, -1)], 1))
                K.append(np.full(n_pt, k[i]))
            for i in range(n_st - 1):                               # lines running along the span
                a = i * n_pt + np.arange(0, n_pt, SPAN_LINE_STEP)
                E.append(np.stack([a, a + n_pt], 1))
                K.append(np.full(len(a), max(k[i], k[i + 1])))
            self.edges.append(np.concatenate(E))
            self.el.append(np.concatenate(K))
        self.n_vert = [len(half["y"]) * 2 * N_AF for half in sim.visual.halves]
        # beam element under every triangle of the lofted skin: strips (2 n_pt triangles per strip), then the two cap fans
        self.face_el = []
        for h, half in enumerate(sim.visual.halves):
            bm, fr = sim.cfg.wing.beams[h], sim.cfg.wing.frames[h]
            n_pt = 2 * N_AF
            s = np.clip((half["le"] - fr.r0) @ fr.e_s, -1.0, bm.L)
            k = np.where(s > 0.0, np.clip(np.searchsorted(bm.s, s) - 1, 0, bm.n_el - 1), -1)
            strip = np.maximum(k[:-1], k[1:])
            self.face_el.append(np.concatenate([np.repeat(strip, 2 * n_pt), np.full(n_pt, k[0]), np.full(n_pt, k[-1])]))

    def face_values(self, st: list[np.ndarray]) -> list[np.ndarray]:
        """Strain of every triangle (per half) from the element strains ``st``."""
        return [np.where(self.face_el[h] >= 0, st[h][np.maximum(self.face_el[h], 0)], 0.0) for h in range(2)]

    def red_end(self, etas) -> float:
        """99th percentile of the panel strain over all panels and all frames (the red end of the colour scale)."""
        return _red_end([np.concatenate(self.face_values(self.strain.element_strain(e))).astype(np.float32) for e in etas])

    def element_colors(self, st: list[np.ndarray], smax: float, h: int) -> np.ndarray:
        s = np.where(self.el[h] >= 0, st[h][np.maximum(self.el[h], 0)], 0.0)
        return s

    def beam_world(self, h: int, eta: np.ndarray, R: np.ndarray, p: np.ndarray) -> np.ndarray:
        wing = self.sim.cfg.wing
        P = wing.node_positions(h) + wing.U[h] @ eta
        return P @ R.T + p


def normals_outward(V: np.ndarray, F: np.ndarray, n_vert: int, n_pt: int) -> np.ndarray:
    """Vertex normals of the lofted wing, pointing away from the centroid of each section loop."""
    n = cu.vertex_normals(V, F)
    sec = V[:n_vert].reshape(-1, n_pt, 3)
    out = (sec - sec.mean(axis=1, keepdims=True)).reshape(-1, 3)
    sign = 1.0 if float(np.mean(np.einsum("ij,ij->i", n[:n_vert], out))) > 0 else -1.0
    return sign * n


def draw_beam(img: np.ndarray, cam, P: np.ndarray) -> np.ndarray:
    """Beam elements: thick segments between the axis nodes in the plain dark line colour, node dots."""
    import cv2

    h, w = img.shape[:2]
    px, _ = cu.project_points(cam, (w, h), P)
    c = tuple(int(round(v * 255)) for v in EDGE_COLOR)
    out = img.copy()
    for e in range(len(px) - 1):
        cv2.line(out, tuple(int(v) for v in px[e]), tuple(int(v) for v in px[e + 1]), c, 5, cv2.LINE_AA)
    for q in px:
        cv2.circle(out, (int(q[0]), int(q[1])), 5, c, -1, cv2.LINE_AA)
    return out


def heat_image(sim, rend, lines: WingLines, fr, cam, red: float, alpha: float = 0.0, size=(1920, 1080)):
    """Render of frame ``fr`` from ``cam``: the wing panels coloured by the strain of the beam element under them in every view (white 0, red at ``red``),
    and, with opacity ``alpha`` > 0 (the close-up), the dark panel edges and beam elements. No text. Returns (image, largest panel strain)."""
    from src.rendering.scene_renderer import SurfaceMesh

    st_el = lines.strain.element_strain(sim.ac.state.eta)
    fv = lines.face_values(st_el)
    wings = fr.surfaces[2:4]                                   # the two wing halves follow the two ground tiles
    colored = []
    for h, m in enumerate(wings):
        Vd, Fd, Cd = cu.face_mesh(m.vertices, m.triangles, strain_colors(fv[h], red))
        colored.append((SurfaceMesh(Vd, Fd, rgb=(0.9, 0.9, 0.9), smooth=True), Cd))
    rest = [m for k, m in enumerate(fr.surfaces) if k not in (2, 3)]

    def draw(surfaces, shadows, cols=None):
        import copy

        f = copy.copy(fr)
        f.surfaces = surfaces
        rend.set_frame(f)
        if cols is not None:
            for k, c in enumerate(cols):
                rend._surface_cache[2 + k].set_colors(c)
        return rend.render(size[0], size[1], cam, shadows=shadows)

    surfaces = fr.surfaces[:2] + [c[0] for c in colored] + fr.surfaces[4:]
    cols = [c[1] for c in colored]
    img = draw(surfaces, True, cols)
    now = float(max(v.max() for v in fv))
    if alpha <= 0:
        return img, now
    mask = cu.can_mask(draw(surfaces, False, cols), draw(rest, False))
    R, p = sim.ac.state.R, sim.ac.state.p
    out = img
    for h in range(2):
        V = wings[h].vertices
        nrm = normals_outward(V, wings[h].triangles, lines.n_vert[h], 2 * N_AF)
        out = cu.draw_lines(out, cam, V, lines.edges[h], nrm, mask, width=1.2, tri=wings[h].triangles, eps=6e-3)
    for h in range(2):
        out = draw_beam(out, cam, lines.beam_world(h, sim.ac.state.eta, R, p))
    if alpha < 1.0:
        out = np.round((1 - alpha) * img.astype(np.float32) + alpha * out.astype(np.float32)).astype(np.uint8)
    return out, now


def first_gust_window(log: dict) -> tuple[float, float]:
    """Time window [s] of the first gust: from just before the first vertical gust velocity above 0.02 m/s."""
    t, g = np.asarray(log["t"]), np.asarray(log["gust_w"])
    on = float(t[np.argmax(np.abs(g) > 0.02)])
    return on - GUST_PRE, on + GUST_POST
