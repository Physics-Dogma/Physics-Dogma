"""The WAM-V 16 USV (Marine Advanced Robotics; the vessel of the Maritime RobotX Challenge and of the Virtual RobotX
simulator, VRX): geometry, hydrostatics, panel mesh, mass properties and thrusters, from public sources only.

Sources (files in examples/n_boat/assets/wamv/, SOURCE.md there):
* Geometry: the VRX hull mesh WAM-V-Base.dae (osrf/vrx, Apache 2.0). The two inflatable demihulls are tubes of 16-gon
  rings; they are sliced at vertical planes and a circle is fitted to every section (centre y_c, z_c and radius r against x),
  so the hull below the water line is the mesh's own pontoon, smoothed to round sections (the real hull is an inflated
  tube, 42.6 cm diameter: RobotX WAM-V manual). Frame of the mesh (VRX base_link): x forward, y port, z up, origin on the
  keel line amidships (the keel of the cylindrical part is at z = 6 mm).
* Mass 180 kg, inertia diag(120, 393, 446) kg m^2: VRX wamv_base.urdf.xacro ("from WAM-V spec sheet"), the mass also in
  Sarda et al. (2016), Table 1, for the USV16 with its propulsion. Height of the centre of gravity: from the component
  weights of the RobotX WAM-V manual (payload tray, arches, suspension, skis, hulls) and the VRX engines (2 x 15.5 kg), the
  rest of the 180 kg (batteries, electronics) on the payload tray; see ``mass_breakdown``. The longitudinal centre of
  gravity is put over the centre of buoyancy (the vessel trimmed level in calm water, as it is trimmed in service by the
  position of the payload; Sarda's LCG refers to their own propulsion frame).
* Thrusters: two fixed stern thrusters, VRX positions (engine.xacro, wamv_aft_thrusters.xacro); thrust against command
  from the bollard pull test of Sarda et al. (2016), Table 2 (total thrust of both motors), through the generalised logistic
  function that Bingham et al. (2019) fitted to it (VRX 1.0 usv_gazebo_thrust_plugin.cc). Table 2 is the thrust of both
  motors together ("the total thrust the propulsion system was outputting"; two 120 N motors), so each thruster gives half
  of the fitted curve; VRX applies the whole curve to each thruster (twice the measured thrust).
* Surge resistance: the quadratic fit D = 51.3 u + 72.4 u^2 [N] of the acceleration tests of Sarda et al. (2016), Fig. 5
  (VRX 1.0 xU, xUU), measured on this vessel (thrust taken as the bollard thrust at speed, as in their fit).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "examples" / "n_boat" / "assets" / "wamv"
RHO_SEA, G = 1025.0, 9.81

# thruster positions in base_link (VRX wamv_aft_thrusters.xacro; propeller joint of engine.xacro: -0.278, 0, -0.509 from the engine)
ENGINE_POS = np.array([-2.373776, 1.027135, 0.318237])
PROP_OFFSET = np.array([-0.278156, 0.0, -0.509371])


# ------------------------------------------------------------------------------------------------ mesh and sections
def load_base_mesh():
    """The VRX hull mesh in metres, base_link frame (trimesh.Trimesh, texture coordinates kept)."""
    import trimesh

    sc = trimesh.load(str(ASSETS / "WAM-V-Base" / "mesh" / "WAM-V-Base.dae"), force="scene")
    m = sc.to_geometry()
    if m.bounds[1][0] > 50:          # the file is in centimetres (unit 0.01 with a scale-100 node)
        m.apply_scale(0.01)
    return m


def pontoon_sections(dx: float = 0.02):
    """Circle fits to vertical sections of the starboard pontoon of the VRX mesh: arrays x, y_c (> 0, mirrored), z_c, r."""
    import trimesh

    m = load_base_mesh()
    mm = m.copy()
    mm.merge_vertices()
    comps = sorted(mm.split(only_watertight=False), key=lambda c: -c.area)
    pont = [c for c in comps[:2] if c.bounds[0][1] < 0][0]          # starboard pontoon (y < 0)
    x0, x1 = pont.bounds[0][0], pont.bounds[1][0]
    xs = np.arange(math.ceil((x0 + 0.01) / dx) * dx, x1 - 0.01, dx)
    out = []
    for x in xs:
        seg = trimesh.intersections.mesh_plane(pont, plane_normal=[1, 0, 0], plane_origin=[x, 0, 0])
        if len(seg) < 6:
            continue
        P = seg.reshape(-1, 3)[:, 1:]
        # Kasa algebraic circle fit
        A = np.c_[2 * P, np.ones(len(P))]
        b = (P ** 2).sum(1)
        c, *_ = np.linalg.lstsq(A, b, rcond=None)
        yc, zc = c[0], c[1]
        r = math.sqrt(c[2] + yc * yc + zc * zc)
        ang = np.arctan2(P[:, 1] - zc, P[:, 0] - yc)
        cover = np.ptp(np.unwrap(np.sort(ang)))
        if cover < 1.2 * math.pi:     # the open stern end: not a full section
            continue
        out.append((x, -yc, zc, r))
    a = np.array(out)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]


# ------------------------------------------------------------------------------------------------ the hull
@dataclass
class WamV:
    mass: float = 180.0
    inertia: tuple = (120.0, 393.0, 446.0)     # about the CoG (VRX)
    rho: float = RHO_SEA
    dx_sections: float = 0.02
    x: np.ndarray = field(default=None, repr=False)
    yc: np.ndarray = field(default=None, repr=False)
    zc: np.ndarray = field(default=None, repr=False)
    r: np.ndarray = field(default=None, repr=False)

    def __post_init__(self):
        if self.x is None:
            self.x, self.yc, self.zc, self.r = pontoon_sections(self.dx_sections)
        self.z_wl = self.waterline()
        hs = self.hydrostatics()
        self.LCG = hs["LCB"]
        self.KG = self.mass_breakdown()["KG"]

    # ------------------------------------------------------------------ geometry
    def section(self, x):
        """Centre (y_c > 0), z_c and radius at x (linear interpolation; zero radius outside the hull)."""
        x = np.asarray(x, float)
        inside = (x >= self.x[0]) & (x <= self.x[-1])
        return (np.interp(x, self.x, self.yc), np.interp(x, self.x, self.zc), np.where(inside, np.interp(x, self.x, self.r), 0.0))

    @staticmethod
    def segment(r, h):
        """Area and centroid height (from the circle bottom) of a circular segment of depth h (0 <= h <= 2r)."""
        r = np.asarray(r, float)
        h = np.clip(np.asarray(h, float), 0.0, 2 * r)
        with np.errstate(invalid="ignore", divide="ignore"):
            c = np.clip((r - h) / np.maximum(r, 1e-12), -1, 1)
            th = 2 * np.arccos(c)                                   # subtended angle
            A = 0.5 * r ** 2 * (th - np.sin(th))
            # centroid distance from the centre: 4 r sin^3(th/2) / (3 (th - sin th)), below the centre
            dc = np.where(A > 1e-14, 4 * r * np.sin(th / 2) ** 3 / (3 * np.maximum(th - np.sin(th), 1e-14)), 0.0)
        return A, r - dc

    def hydrostatics(self, z_wl: float | None = None, n: int = 2000):
        """Both demihulls, level water line at height z_wl (base_link frame)."""
        z_wl = self.z_wl if z_wl is None else z_wl
        xs = np.linspace(self.x[0], self.x[-1], n + 1)
        xm = 0.5 * (xs[1:] + xs[:-1])
        dx = xs[1] - xs[0]
        yc, zc, r = self.section(xm)
        h = z_wl - (zc - r)
        A, zcen = self.segment(r, h)
        V = 2 * float(A.sum() * dx)
        LCB = float((A * xm).sum() / max(A.sum(), 1e-12))
        KB = float(((zc - r + zcen) * A).sum() / max(A.sum(), 1e-12))
        hw = np.sqrt(np.clip(r ** 2 - (z_wl - zc) ** 2, 0, None)) * (h > 0) * (h < 2 * r)   # half breadth of a demihull's water line
        bw = 2 * hw
        Awp = 2 * float(bw.sum() * dx)
        xf = float((bw * xm).sum() / max(bw.sum(), 1e-12))
        IT = 2 * float(((bw ** 3) / 12 + bw * yc ** 2).sum() * dx)
        IL = 2 * float((bw * (xm - xf) ** 2).sum() * dx)
        wet = h > 0
        th = 2 * np.arccos(np.clip((r - np.clip(h, 0, 2 * r)) / np.maximum(r, 1e-12), -1, 1))
        S = 2 * float((r * th * wet).sum() * dx)                   # wetted surface (girth r * theta)
        xw = xm[wet]
        return {"V": V, "mass": self.rho * V, "LCB": LCB, "KB": KB, "Awp": Awp, "LCF": xf, "IT": IT, "IL": IL, "BM_T": IT / V,
                "BM_L": IL / V, "S": S, "LWL": float(xw.max() - xw.min()) if len(xw) else 0.0,
                "draft": float(z_wl - (zc - r).min()), "z_wl": z_wl,
                "BWL_demihull": float(bw.max()), "y_demihull": float(np.median(yc))}

    def waterline(self, mass: float | None = None):
        m = self.mass if mass is None else mass
        lo, hi = 0.0, 0.43
        for _ in range(60):
            z = 0.5 * (lo + hi)
            if self.hydrostatics(z, n=800)["mass"] > m:
                hi = z
            else:
                lo = z
        return 0.5 * (lo + hi)

    def mass_breakdown(self):
        """Height of the centre of gravity from the component weights (RobotX WAM-V manual, rev. 1; VRX engine.xacro).
        Heights [m above the keel] from the VRX mesh: payload tray 1.22 to 1.30 (deck plate), arches between the skis and the
        tray, suspension and skis on top of the pontoons (0.39 to 0.56), hulls (tube, centre 0.22), engines (VRX engine link
        and propeller, mostly the lower unit: 0.10)."""
        parts = [("payload tray", 24.7, 1.24), ("rear arch", 15.2, 0.85), ("front arch", 5.0, 0.85), ("suspension (2)", 15.0, 0.55),
                 ("skis (2)", 38.6, 0.47), ("hulls (2)", 18.0, 0.22), ("engines + propellers (2, VRX)", 31.0, 0.10)]
        rest = self.mass - sum(p[1] for p in parts)
        parts.append(("batteries, electronics, fittings (the rest of the mass, on the tray)", rest, 1.30))
        m = sum(p[1] for p in parts)
        KG = sum(p[1] * p[2] for p in parts) / m
        return {"parts": parts, "KG": KG}

    def summary(self):
        hs = self.hydrostatics()
        GM_T = hs["KB"] + hs["BM_T"] - self.KG
        GM_L = hs["KB"] + hs["BM_L"] - self.KG
        return {**hs, "KG": self.KG, "LCG": self.LCG, "GM_T": GM_T, "GM_L": GM_L, "mass_given": self.mass}

    # ------------------------------------------------------------------ panel mesh (Capytaine)
    def wetted_mesh(self, nx: int = 120, nth: int = 16, z_wl: float | None = None):
        """Quads of the wetted surface of both demihulls in the frame of the CoG (x from the LCG, z from the water line),
        cosine spacing in x over the wetted length; each section is the arc below the water line. Returns vertices, faces,
        and the lid (interior water-plane quads) for the irregular-frequency removal."""
        z_wl = self.z_wl if z_wl is None else z_wl
        yc, zc, r = self.section(self.x)
        wet = (zc - r) < z_wl - 1e-4
        xa, xb = self.x[wet][0], self.x[wet][-1]
        xs = 0.5 * (xa + xb) - 0.5 * (xb - xa) * np.cos(np.linspace(0, np.pi, nx + 1))
        V, F, LV, LF = [], [], [], []
        for side in (1.0, -1.0):
            rings = []
            for x in xs:
                y0, z0, rr = [float(v) for v in self.section(x)]
                c = np.clip((z_wl - z0) / max(rr, 1e-9), -1, 1)
                a = math.acos(c)                                     # half angle of the wetted arc, from the bottom
                t = np.linspace(-a, a, nth + 1)
                pts = np.stack([np.full_like(t, x), side * y0 + rr * np.sin(t), z0 - rr * np.cos(t)], 1)
                pts[:, 2] = np.minimum(pts[:, 2], z_wl)
                rings.append(pts)
            base = len(V)
            for ring in rings:
                V.extend(ring.tolist())
            for i in range(nx):
                for j in range(nth):
                    a0 = base + i * (nth + 1) + j
                    q = [a0, a0 + 1, a0 + nth + 2, a0 + nth + 1]
                    F.append(q if side > 0 else q)
            # lid: the water-plane chord of every station, split in 4 strips
            lb = len(LV)
            nl = 4
            for x in xs:
                y0, z0, rr = [float(v) for v in self.section(x)]
                hw = math.sqrt(max(rr * rr - (z_wl - z0) ** 2, 0.0))
                for k in range(nl + 1):
                    LV.append([x, side * y0 - hw + 2 * hw * k / nl, z_wl - 0.002 * 0])
            for i in range(nx):
                for k in range(nl):
                    a0 = lb + i * (nl + 1) + k
                    LF.append([a0, a0 + nl + 1, a0 + nl + 2, a0 + 1])
        V = np.array(V)
        LV = np.array(LV)
        off = np.array([self.LCG, 0.0, z_wl])
        return V - off, np.array(F), LV - off, np.array(LF)

    # ------------------------------------------------------------------ frames
    def to_body(self, p_base):
        """base_link point(s) -> body frame (origin at the CoG, x forward, z up)."""
        return np.asarray(p_base, float) - np.array([self.LCG, 0.0, self.KG])

    def thruster_positions_body(self):
        """Propeller hub positions (port, starboard) in the body frame."""
        p = ENGINE_POS + PROP_OFFSET
        return self.to_body(np.array([p, p * np.array([1, -1, 1])]))


# ------------------------------------------------------------------------------------------------ thrusters
def glf(x, A, K, B, v, C, M):
    return A + (K - A) / (C + np.exp(-B * (x - M))) ** (1.0 / v)


def thrust_total_glf(cmd):
    """Total bollard thrust of both motors [N] against the common command in [-1, 1]: the generalised logistic function of
    Bingham et al. (2019) fitted to Sarda et al. (2016) Table 2 (VRX 1.0 usv_gazebo_thrust_plugin.cc, GlfThrustCmd, with its
    limits +250 / -100 N)."""
    cmd = np.asarray(cmd, float)
    fwd = np.minimum(glf(cmd, 0.01, 59.82, 5.0, 0.38, 0.56, 0.28), 250.0)
    rev = np.maximum(glf(cmd, -199.13, -0.09, 8.84, 5.34, 0.99, -0.57), -100.0)
    return np.where(cmd > 0.01, fwd, np.where(cmd < 0.01, rev, 0.0))


def engine_leg_parts():
    """The underwater unit of the port VRX engine (engine.dae at ENGINE_POS, base_link frame, metres): the strut (a fat
    streamlined section, chord 0.165 m, thickness 0.113 m, from z = -0.402 m up through the water line) and the gearcase pod
    (z = -0.242 to -0.140 m, to the propeller plane at x = -2.65 m), as trimesh meshes. The engine head (above z = 0.35 m)
    and the propeller are left out. The starboard engine is the mirror image (y -> -y)."""
    import trimesh

    sc = trimesh.load(str(ASSETS / "engine" / "mesh" / "engine.dae"), force="scene")
    m = sc.to_geometry()
    m.apply_translation(ENGINE_POS)
    mm = m.copy()
    mm.merge_vertices()
    comps = mm.split(only_watertight=False)
    strut = max((c for c in comps if c.bounds[0][2] < -0.3), key=lambda c: len(c.faces))
    pod = [c for c in comps if c.bounds[0][2] > -0.3 and c.bounds[1][2] < 0.0]
    return strut, trimesh.util.concatenate(pod)


def leg_sections(part, z):
    """Horizontal section of a leg part at height z (base_link): segments (n, 2, 2) in (x, y)."""
    import trimesh

    seg = trimesh.intersections.mesh_plane(part, plane_normal=[0, 0, 1], plane_origin=[0, 0, z])
    return np.asarray(seg)[:, :, :2] if len(seg) else np.zeros((0, 2, 2))


def half_width(seg, x, y0):
    """Largest |y - y0| of the section's boundary at abscissa x (0 where the section does not reach x)."""
    if len(seg) == 0:
        return 0.0
    a, b = seg[:, 0], seg[:, 1]
    lo, hi = np.minimum(a[:, 0], b[:, 0]), np.maximum(a[:, 0], b[:, 0])
    k = (x >= lo) & (x <= hi) & (hi - lo > 1e-9)
    if not k.any():
        return 0.0
    f = (x - a[k, 0]) / (b[k, 0] - a[k, 0])
    y = a[k, 1] + f * (b[k, 1] - a[k, 1])
    return float(np.abs(y - y0).max())


def thrust_per_thruster(cmd):
    """One thruster's thrust [N]: half the measured total (each motor gives half of the bollard pull of both)."""
    return 0.5 * thrust_total_glf(cmd)


SARDA_TABLE2 = {  # motor command [%] -> total bollard thrust of both motors [N] (Sarda et al. 2016, Table 2)
    -100: -102, -90: -84, -80: -66, -70: -44, -60: -31, -50: -13, -40: -9, -30: -4,
    20: 29, 30: 34, 40: 78, 50: 110, 60: 144, 70: 175, 80: 203, 90: 228, 100: 254}


def sarda_drag(u):
    """Surge drag of the WAM-V USV16 from the acceleration tests [N] (Sarda et al. 2016, Fig. 5): 51.3 u + 72.4 u |u|."""
    u = np.asarray(u, float)
    return 51.3 * u + 72.4 * u * np.abs(u)
