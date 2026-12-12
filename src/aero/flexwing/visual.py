"""Generated visual meshes of the flexible-wing glider for the scene renderer (:class:`SurfaceMesh` in world
coordinates, rebuilt per frame).

* Wing: NACA 4-digit sections at spanwise stations (denser towards the tips), closed tip caps. The deformation
  of each station comes from the beam's nodal values (cubic Hermite interpolation of the bending
  displacements and slopes, linear twist), applied as a displacement of the elastic axis and a rotation of the
  section about it; ``deform_scale`` multiplies both (display only; the rotation by the exact exponential so a
  large factor stays a rigid section turn). The ailerons turn about their hinge line. Colour: white to red by
  the drawn displacement.
* Pod (body of revolution), tapered boom, fin and rudder, stabiliser and elevator (NACA 0009), spinner and a
  two-blade propeller (spinning while the motor runs, folded back along the pod when it stops).
* Ground: a two-tone checker of square tiles around the aircraft, fixed in the world.
"""

from __future__ import annotations

import math

import numpy as np

from ...rendering.scene_renderer import SurfaceMesh
from .beam import NDOF, hermite
from .section import Naca4

WING_RGB = (0.96, 0.96, 0.97)
POD_RGB = (0.93, 0.93, 0.95)
CANOPY_RGB = (0.12, 0.14, 0.18)
BOOM_RGB = (0.16, 0.16, 0.18)
TAIL_RGB = (0.94, 0.94, 0.96)
SURFACE_RGB = (0.85, 0.20, 0.16)   # control surfaces of the tail
PROP_RGB = (0.10, 0.10, 0.11)
SPINNER_RGB = (0.75, 0.76, 0.78)
GRASS_RGB = ((0.42, 0.55, 0.33), (0.37, 0.50, 0.29))


def _rotation(theta: np.ndarray) -> np.ndarray:
    """Rotation matrices (n, 3, 3) of rotation vectors ``theta`` (n, 3) (Rodrigues)."""
    th = np.linalg.norm(theta, axis=1)
    k = theta / np.maximum(th, 1e-12)[:, None]
    K = np.zeros((len(theta), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    K[:, 1, 0], K[:, 2, 0], K[:, 2, 1] = k[:, 2], -k[:, 1], k[:, 0]
    s, c = np.sin(th)[:, None, None], np.cos(th)[:, None, None]
    return np.eye(3)[None] + s * K + (1 - c) * K @ K


def _loft(sections: np.ndarray, cap: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Triangles of a lofted surface through closed loops ``sections`` (n_st, n_pt, 3); end caps as fans."""
    n_st, n_pt, _ = sections.shape
    V = sections.reshape(-1, 3)
    F = []
    for i in range(n_st - 1):
        a = i * n_pt + np.arange(n_pt)
        b = a + n_pt
        a1, b1 = np.roll(a, -1), np.roll(b, -1)
        F.append(np.stack([a, b, b1], 1))
        F.append(np.stack([a, b1, a1], 1))
    F = np.concatenate(F)
    if cap:
        extra = []
        for i, flip in ((0, True), (n_st - 1, False)):
            c = sections[i].mean(axis=0)
            ci = len(V) + len(extra)
            extra.append(c)
            a = i * n_pt + np.arange(n_pt)
            a1 = np.roll(a, -1)
            tri = np.stack([np.full(n_pt, ci), a1, a], 1) if flip else np.stack([np.full(n_pt, ci), a, a1], 1)
            F = np.concatenate([F, tri])
        V = np.concatenate([V, np.array(extra)])
    return V, F


def _surface_loops(stations_le: np.ndarray, chords: np.ndarray, incid: np.ndarray, normals: np.ndarray,
                   airfoil: Naca4, n_af: int, hinge: float | None = None, defl=None) -> np.ndarray:
    """Section loops (n_st, n_pt, 3) of a surface with leading edges ``stations_le``, chords, incidence (nose
    up about the local e_p = x x n axis) and section normals; points aft of ``hinge`` (chord fraction) turned
    by ``defl`` (n_st,) trailing edge down about the hinge line."""
    af = airfoil.surface(n_af)  # (2 n_af, 2): x aft, z up (unit chord)
    out = np.zeros((len(stations_le), len(af), 3))
    ex = np.array([1.0, 0.0, 0.0])
    for i, (le, c, inc, n) in enumerate(zip(stations_le, chords, incid, normals)):
        x, z = af[:, 0].copy(), af[:, 1].copy()
        if hinge is not None and defl is not None and defl[i] != 0.0:
            d = defl[i]
            aft = x > hinge
            xr, zr = x[aft] - hinge, z[aft]
            x[aft] = hinge + xr * math.cos(d) + zr * math.sin(d)
            z[aft] = -xr * math.sin(d) + zr * math.cos(d)
        # incidence: chord direction aft turned nose up
        aftd = -ex * math.cos(inc) - n * math.sin(inc)
        nd = n * math.cos(inc) - ex * math.sin(inc)
        out[i] = le[None] + c * (x[:, None] * aftd[None] + z[:, None] * nd[None])
    return out


class GliderVisual:
    """Meshes of a :class:`~src.aero.flexwing.glider.Configuration` (body frame templates, posed per frame)."""

    def __init__(self, cfg, n_station: int = 36, n_af: int = 22) -> None:
        self.cfg = cfg
        p = cfg.params
        self.p = p
        sh = cfg.datum_to_body
        self.af = Naca4.from_code(p.airfoil)
        self.af_tail = Naca4(0.0, 0.4, 0.09)
        yt = 0.5 * p.span
        # wing stations per half from the centreline to the tip (dense towards the tip)
        t = np.sin(0.5 * math.pi * np.linspace(0.0, 1.0, n_station))
        ys = yt * t
        ys = np.unique(np.concatenate([ys, [p.root_half_width, p.aileron_span[0] * yt, p.aileron_span[1] * yt]]))
        self.halves = []
        wing = cfg.wing
        dih = math.radians(p.dihedral_deg)
        for h, sgn in ((0, 1.0), (1, -1.0)):
            y = sgn * ys
            le = np.stack([p.x_le(y), y, p.z_le(y)], 1) + sh
            n = np.tile(np.array([0.0, -sgn * math.sin(dih), math.cos(dih)]), (len(y), 1))
            ail = (np.abs(y) >= p.aileron_span[0] * yt - 1e-9) & (np.abs(y) <= p.aileron_span[1] * yt + 1e-9)
            base = _surface_loops(le, p.chord(y), p.incidence(y), n, self.af, n_af)
            # deformation maps per station: elastic-axis displacement and rotation shapes (Hermite)
            fr, bm = wing.frames[h], wing.beams[h]
            s = np.clip((le + 0.0 - fr.r0) @ fr.e_s, -1.0, bm.L)
            Ush = np.zeros((len(y), 3, wing.n))
            THsh = np.zeros((len(y), 3, wing.n))
            sl = slice(wing.offsets[h], wing.offsets[h + 1])
            Phi = np.zeros((bm.ndof, wing.n))
            Phi[:, sl] = wing.halves[h]["Phi"]
            X = bm.nodal(Phi)  # (nodes, 5, n)
            axis = np.zeros((len(y), 3))
            for i, si in enumerate(s):
                axis[i] = fr.r0 + max(si, 0.0) * fr.e_s
                if si <= 0.0:
                    continue
                k = min(int(np.searchsorted(bm.s, si)) - 1, bm.n_el - 1)
                k = max(k, 0)
                L = bm.s[k + 1] - bm.s[k]
                xi = (si - bm.s[k]) / L
                N, dN, _ = hermite(np.array([xi]), L)
                N, dN = N[0], dN[0]
                a, b = X[k], X[k + 1]
                w = N[0] * a[0] + N[1] * a[1] + N[2] * b[0] + N[3] * b[1]
                wp = dN[0] * a[0] + dN[1] * a[1] + dN[2] * b[0] + dN[3] * b[1]
                v = N[0] * a[2] + N[1] * a[3] + N[2] * b[2] + N[3] * b[3]
                vp = dN[0] * a[2] + dN[1] * a[3] + dN[2] * b[2] + dN[3] * b[3]
                ph = (1 - xi) * a[4] + xi * b[4]
                Ush[i] = np.outer(fr.e_n, w) + np.outer(fr.e_f, v)
                THsh[i] = np.outer(np.cross(fr.e_s, fr.e_n), wp) + np.outer(np.cross(fr.e_s, fr.e_f), vp) + \
                    np.outer(fr.e_p, ph)
            self.halves.append({"base": base, "U": Ush, "TH": THsh, "axis": axis, "ail": ail, "le": le, "y": y,
                                "n": n})
        self._n_af = n_af
        # static parts (body frame)
        self.static = self._static_parts(sh)
        self.hinge_ail = 1.0 - p.aileron_chord

    # ------------------------------------------------------------ static parts
    def _static_parts(self, sh: np.ndarray) -> dict:
        p = self.p
        parts = {}
        # pod: body of revolution about the x axis
        xs = np.linspace(p.nose_x, p.pod_tail_x, 40)
        u = (p.nose_x - xs) / (p.nose_x - p.pod_tail_x)
        r = p.pod_radius * np.where(u < 0.35, np.sqrt(np.clip(1 - ((0.35 - u) / 0.35) ** 2, 0, 1)),
                                    1.0 - (1.0 - p.boom_radius[0] / p.pod_radius) * np.clip((u - 0.35) / 0.65, 0, 1) ** 1.5)
        r = np.maximum(r, 1e-4)
        r[0] = 1e-4
        V, F = _revolve(xs, r, 20)
        parts["pod"] = ((V + sh, F), POD_RGB)
        # canopy: a dark lens on top of the pod
        xc = np.linspace(p.nose_x - 0.08, p.nose_x - 0.25, 14)
        uc = (xc - xc[0]) / (xc[-1] - xc[0])
        rc = 0.6 * p.pod_radius * np.sqrt(np.clip(1 - (2 * uc - 1) ** 2, 0, 1)) + 1e-4
        V, F = _revolve(xc, rc, 16)
        V = V * np.array([1.0, 0.9, 0.55]) + np.array([0.0, 0.0, 0.62 * p.pod_radius])
        parts["canopy"] = ((V + sh, F), CANOPY_RGB)
        # boom
        xb = np.linspace(p.pod_tail_x + 0.02, p.boom_end_x, 12)
        rb = np.linspace(p.boom_radius[0], p.boom_radius[1], 12)
        V, F = _revolve(xb, rb, 14, closed=True)
        parts["boom"] = ((V + sh, F), BOOM_RGB)
        # fin (fixed part) and rudder: stations up the fin
        zs = np.linspace(0.0, p.fin_height + 0.012, 6)
        e = zs / zs[-1]
        cf = p.fin_root_chord + (p.fin_tip_chord - p.fin_root_chord) * e
        x_te = p.fin_x_le - p.fin_root_chord
        le = np.stack([x_te + cf, np.zeros_like(zs), zs], 1) + sh
        self.fin = {"le": le, "c": cf}
        hs = np.linspace(-0.5 * p.htail_span, 0.5 * p.htail_span, 9)
        z_ht = p.fin_height + 0.008
        self.htail = {"le": np.stack([np.full_like(hs, p.htail_x_le), hs, np.full_like(hs, z_ht)], 1) + sh,
                      "c": np.full_like(hs, p.htail_chord)}
        self.spinner = (p.nose_x + 0.035, sh)
        return parts

    # ------------------------------------------------------------ per frame
    def surfaces(self, T: np.ndarray, eta: np.ndarray, defl: np.ndarray, prop_angle: float, motor_on: bool,
                 deform_scale: float = 1.0, color_max: float = 0.12) -> tuple[list[SurfaceMesh], dict]:
        """World meshes for the body pose ``T`` (4x4), elastic coordinates ``eta``, deflections (aileron,
        elevator, rudder), propeller angle. Returns the meshes and the drawn tip deflections."""
        R, t = T[:3, :3], T[:3, 3]
        out = []
        tips = {}
        for h, half in enumerate(self.halves):
            u = half["U"] @ eta * deform_scale            # (n_st, 3)
            th = half["TH"] @ eta * deform_scale
            ail = np.where(half["ail"], defl[0] * (1.0 if h == 0 else -1.0), 0.0)
            base = half["base"] if not np.any(ail) else _surface_loops(
                half["le"], self.p.chord(half["y"]), self.p.incidence(half["y"]), half["n"], self.af, self._n_af,
                hinge=self.hinge_ail, defl=ail)
            Rs = _rotation(th)
            rel = base - half["axis"][:, None, :]
            pts = half["axis"][:, None, :] + u[:, None, :] + np.einsum("sij,spj->spi", Rs, rel)
            V, F = _loft(pts)
            disp = np.linalg.norm(V - _loft(base)[0], axis=1)
            Vw = V @ R.T + t
            out.append(SurfaceMesh(Vw, F, scalar=disp, scalar_max=color_max, rgb=WING_RGB))
            tips["left" if h == 0 else "right"] = float(u[-1] @ self.cfg.wing.frames[h].e_n)
        for name, ((V, F), rgb) in self.static.items():
            out.append(SurfaceMesh(V @ R.T + t, F, rgb=rgb))
        # tail surfaces with their hinged parts
        p = self.p
        fin_n = np.tile(np.array([0.0, 1.0, 0.0]), (len(self.fin["c"]), 1))
        rud = np.full(len(self.fin["c"]), -defl[2])  # trailing edge left (+y) for rudder > 0
        loops = _surface_loops(self.fin["le"], self.fin["c"], np.zeros(len(self.fin["c"])), fin_n, self.af_tail,
                               12, hinge=1.0 - p.rudder_chord, defl=-rud)
        V, F = _loft(loops)
        out.append(SurfaceMesh(V @ R.T + t, F, rgb=TAIL_RGB))
        ht_n = np.tile(np.array([0.0, 0.0, 1.0]), (len(self.htail["c"]), 1))
        loops = _surface_loops(self.htail["le"], self.htail["c"], np.full(len(self.htail["c"]),
                               math.radians(p.htail_incidence_deg)), ht_n, self.af_tail, 12,
                               hinge=1.0 - p.elevator_chord, defl=np.full(len(self.htail["c"]), defl[1]))
        V, F = _loft(loops)
        out.append(SurfaceMesh(V @ R.T + t, F, rgb=TAIL_RGB))
        # spinner and propeller
        x0, sh = self.spinner
        Vs, Fs = _revolve(np.linspace(x0, x0 - 0.04, 8), 0.016 * np.sqrt(np.clip(np.linspace(0, 1, 8), 0, 1)) + 1e-4, 14)
        out.append(SurfaceMesh((Vs + sh) @ R.T + t, Fs, rgb=SPINNER_RGB))
        Vp, Fp = _propeller(x0 - 0.03, prop_angle, folded=not motor_on)
        out.append(SurfaceMesh((Vp + sh) @ R.T + t, Fp, rgb=PROP_RGB, smooth=False))
        return out, tips


def _revolve(xs: np.ndarray, r: np.ndarray, n: int, closed: bool = True):
    th = 2 * math.pi * np.arange(n) / n
    loops = np.stack([np.stack([np.full(n, x), ri * np.cos(th), ri * np.sin(th)], 1) for x, ri in zip(xs, r)])
    return _loft(loops, cap=closed)


def _propeller(x: float, angle: float, folded: bool, R: float = 0.14, chord: float = 0.022):
    """Two thin blades; folded: swept back along the pod."""
    V, F = [], []
    for k in range(2):
        a = angle + k * math.pi
        if folded:
            d = np.array([-0.97, 0.24 * math.cos(a), 0.24 * math.sin(a)])
        else:
            d = np.array([0.0, math.cos(a), math.sin(a)])
        d /= np.linalg.norm(d)
        side = np.cross(d, np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(side) < 1e-6:
            side = np.array([0.0, 0.0, 1.0])
        side /= np.linalg.norm(side)
        tw = 0.35
        w = side * math.cos(tw) + np.array([1.0, 0, 0]) * math.sin(tw) * (0.0 if folded else 1.0)
        base = np.array([x, 0.0, 0.0]) + 0.012 * d
        tip = np.array([x, 0.0, 0.0]) + R * d
        quad = [base - 0.5 * chord * w, base + 0.5 * chord * w, tip + 0.3 * chord * w, tip - 0.3 * chord * w]
        i0 = len(V)
        V.extend(quad)
        F.extend([(i0, i0 + 1, i0 + 2), (i0, i0 + 2, i0 + 3)])
    return np.array(V), np.array(F)


def ground_tiles(center: np.ndarray, z: float, tile: float = 10.0, half_extent: float = 140.0):
    """Two meshes (light and dark tiles) of a world-fixed checker around ``center``."""
    c = np.floor(np.asarray(center[:2], float) / (2 * tile)) * 2 * tile
    n = int(half_extent / tile)
    out = []
    for parity in (0, 1):
        V, F = [], []
        for i in range(-n, n):
            for j in range(-n, n):
                if (i + j) % 2 != parity:
                    continue
                x0, y0 = c[0] + i * tile, c[1] + j * tile
                k = len(V)
                V.extend([(x0, y0, z), (x0 + tile, y0, z), (x0 + tile, y0 + tile, z), (x0, y0 + tile, z)])
                F.extend([(k, k + 1, k + 2), (k, k + 2, k + 3)])
        out.append(SurfaceMesh(np.array(V, float), np.array(F), rgb=GRASS_RGB[parity], smooth=False))
    return out


__all__ = ["GliderVisual", "ground_tiles", "NDOF"]
