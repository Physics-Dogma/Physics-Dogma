"""BlueROV2 Heavy geometry: the tessellated Blue Robotics assembly ``BROV2-HEAVY-ASM-BROV2-HEAVY-R1`` as shipped in the
HD visualisation world (``HD_world_BlueROV.x3d``) of the open-source ROV Simulator of von Benzon et al. (2022), see
``examples/o_rov/assets/bluerov2_heavy/SOURCE.md``.

:func:`load_x3d` bakes every ``IndexedFaceSet`` below the vehicle's root ``Transform`` into one triangle list, with the
X3D transform chain (``T C R SR S -SR -C``) applied, keeps the colour of each shape and the name of the top-level
assembly child it belongs to (``Thruster_FL``, frame panels, enclosures, ...).

:func:`body_frame` moves the result into the vehicle body frame of the hydrodynamic model (SNAME / Fossen: x forward,
y starboard, z down, origin at the centre of the hull's bounding box, which the ROV Simulator also uses as the centre of
gravity: ``r_g = 0``); the axis mapping is checked against the thruster layout of the published thrust configuration
matrix (examples/o_rov/research.md, geometry).
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ASSET = ROOT / "examples" / "o_rov" / "assets" / "bluerov2_heavy"
RAW_X3D = ASSET / "raw" / "HD_world_BlueROV.x3d"
MESH_NPZ = ASSET / "bluerov2_heavy_body.npz"


def _floats(s: str | None, n: int | None = None, default=None):
    if s is None:
        return None if default is None else np.asarray(default, float)
    a = np.array(s.replace(",", " ").split(), float)
    return a if n is None else a[:n]


def _axis_angle(a) -> np.ndarray:
    ax = np.asarray(a[:3], float)
    th = float(a[3])
    n = np.linalg.norm(ax)
    if n < 1e-15 or abs(th) < 1e-15:
        return np.eye(3)
    k = ax / n
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def _transform(el) -> np.ndarray:
    """4x4 matrix of an X3D Transform node: T * C * R * SR * S * SR^-1 * C^-1."""
    t = _floats(el.get("translation"), 3, (0, 0, 0))
    c = _floats(el.get("center"), 3, (0, 0, 0))
    R = _axis_angle(_floats(el.get("rotation"), 4, (0, 0, 1, 0)))
    s = _floats(el.get("scale"), 3, (1, 1, 1))
    SR = _axis_angle(_floats(el.get("scaleOrientation"), 4, (0, 0, 1, 0)))
    L = R @ SR @ np.diag(s) @ SR.T
    M = np.eye(4)
    M[:3, :3] = L
    M[:3, 3] = t + c - L @ c
    return M


@dataclass
class VehicleMesh:
    V: np.ndarray        # (n, 3) vertices [m]
    F: np.ndarray        # (m, 3) triangles
    color: np.ndarray    # (m, 3) per-triangle RGB of the CAD shape
    part: np.ndarray     # (m,) index into ``names`` (top-level assembly child)
    names: list

    def save(self, path: Path) -> None:
        np.savez_compressed(path, V=self.V.astype(np.float32), F=self.F.astype(np.int32), color=self.color.astype(np.float32),
                            part=self.part.astype(np.int16), names=np.array(self.names))

    @staticmethod
    def load(path: Path = MESH_NPZ) -> "VehicleMesh":
        d = np.load(path)
        return VehicleMesh(d["V"].astype(np.float64), d["F"].astype(np.int64), d["color"].astype(np.float64), d["part"].astype(np.int64),
                           [str(s) for s in d["names"]])


def load_x3d(path: Path = RAW_X3D, root_def: str = "BlueROV2Heavy") -> VehicleMesh:
    tree = ET.parse(path)
    scene = tree.getroot().find("Scene")
    root = None
    for el in scene.iter("Transform"):
        if el.get("DEF") == root_def:
            root = el
            break
    if root is None:
        raise KeyError(root_def)
    Vs, Fs, Cs, Ps = [], [], [], []
    names: list[str] = []
    nv = 0
    defs = {}

    def walk(el, M, part):
        nonlocal nv
        tag = el.tag
        if tag == "Transform":
            M = M @ _transform(el)
        if tag == "Shape":
            col = np.array([0.7, 0.7, 0.7])
            mat = el.find("Appearance/Material")
            if mat is not None and mat.get("diffuseColor"):
                col = _floats(mat.get("diffuseColor"), 3)
            ifs = el.find("IndexedFaceSet")
            if ifs is None:
                return
            if ifs.get("USE"):
                ifs = defs[ifs.get("USE")]
            elif ifs.get("DEF"):
                defs[ifs.get("DEF")] = ifs
            co = ifs.find("Coordinate")
            P = _floats(co.get("point")).reshape(-1, 3)
            idx = np.array(ifs.get("coordIndex").replace(",", " ").split(), int)
            # polygons separated by -1, fan-triangulated
            tris = []
            cur = []
            for i in idx:
                if i < 0:
                    for k in range(1, len(cur) - 1):
                        tris.append((cur[0], cur[k], cur[k + 1]))
                    cur = []
                else:
                    cur.append(i)
            for k in range(1, len(cur) - 1):
                tris.append((cur[0], cur[k], cur[k + 1]))
            if not tris:
                return
            W = P @ M[:3, :3].T + M[:3, 3]
            Vs.append(W)
            Fs.append(np.array(tris, int) + nv)
            Cs.append(np.tile(col, (len(tris), 1)))
            Ps.append(np.full(len(tris), part))
            nv += len(W)
            return
        for ch in el:
            walk(ch, M, part)

    # the assembly node: children are the parts (thrusters, panels, enclosures ...)
    asm = None
    for el in root.iter("Transform"):
        if el.get("DEF", "").startswith("BROV2-HEAVY-ASM"):
            asm = el
            break
    # transform chain from the root down to the assembly
    chain = []

    def find(el, path):
        if el is asm:
            chain.extend(path + [el])
            return True
        for ch in el:
            if find(ch, path + [el]):
                return True
        return False

    find(root, [])
    M0 = np.eye(4)
    for el in chain:
        if el.tag == "Transform":
            M0 = M0 @ _transform(el)
    for ch in asm:
        if ch.tag != "Transform":
            continue
        names.append(ch.get("DEF", f"part{len(names)}"))
        walk(ch, M0, len(names) - 1)
    return VehicleMesh(np.concatenate(Vs), np.concatenate(Fs), np.concatenate(Cs), np.concatenate(Ps), names)


# X3D model axes of the assembly: x forward (the lights and the camera dome are at +x), y up (the buoyancy foam is on top),
# z to starboard (the thrusters named *_FR, *_BR are at +z). Body frame (SNAME): x forward, y starboard, z down.
X3D_TO_BODY = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


def body_frame(m: VehicleMesh) -> tuple[VehicleMesh, np.ndarray]:
    """The mesh in the body frame, origin at the centre of its bounding box (returned, in X3D coordinates)."""
    c = 0.5 * (m.V.min(0) + m.V.max(0))
    V = (m.V - c) @ X3D_TO_BODY.T
    return VehicleMesh(V, m.F.copy(), m.color.copy(), m.part.copy(), list(m.names)), c


def build(out: Path = MESH_NPZ) -> VehicleMesh:
    m, c = body_frame(load_x3d())
    m.save(out)
    return m


def part_centroid(m: VehicleMesh, name: str) -> np.ndarray:
    """Centre of the bounding box of one assembly part (body frame)."""
    i = m.names.index(name)
    P = m.V[np.unique(m.F[m.part == i])]
    return 0.5 * (P.min(0) + P.max(0))


def body_to_render() -> np.ndarray:
    """Rotation from the body frame (x fwd, y stbd, z down) to the z-up render frame (x fwd, y port, z up)."""
    return np.diag([1.0, -1.0, -1.0])


def _hull(P: np.ndarray):
    from scipy.spatial import ConvexHull

    h = ConvexHull(P)
    F = h.simplices.copy()
    c = P[h.vertices].mean(0)
    # outward orientation
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    flip = np.einsum("ij,ij->i", n, P[F[:, 0]] - c) < 0
    F[flip] = F[flip][:, ::-1]
    u, inv = np.unique(F, return_inverse=True)
    return P[u], inv.reshape(-1, 3)


def _components(V: np.ndarray, F: np.ndarray):
    """Connected components of a triangle list (shared vertex positions, welded at 1e-7 m)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    key = np.round(V / 1e-7).astype(np.int64)
    _, wid = np.unique(key, axis=0, return_inverse=True)
    wid = wid.reshape(-1)
    Fw = wid[F]
    n = int(wid.max()) + 1
    r = np.concatenate([Fw[:, 0], Fw[:, 1]])
    c = np.concatenate([Fw[:, 1], Fw[:, 2]])
    g = coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    nc, lab = connected_components(g, directed=False)
    return nc, lab[Fw[:, 0]]


def hydro_parts(m: VehicleMesh | None = None, min_hull_volume: float = 1e-4):
    """The wetted body for the hydrodynamic computations (BEM and LBM): list of (group, part name, V, F) in the body frame.

    The CAD assembly is a visual model: the 4" electronics and 3" battery enclosures are exported as thin walls with end caps
    that do not close (crevices of 2 to 4 mm at the flanges), and the buoyancy is drawn as the six blue fairing shells only,
    without the R-3318 foam blocks that fill them. The sealed enclosures and the foam under each fairing are therefore taken
    as the convex hull of each enclosure and of each fairing shell (bodies with a hull below ``min_hull_volume`` m^3 are
    dropped: three small clips). Frame, thrusters with propellers and lights are used as they are (closed solids)."""
    m = VehicleMesh.load() if m is None else m
    out = []

    def tri(name):
        i = m.names.index(name)
        F = m.F[m.part == i]
        u, inv = np.unique(F, return_inverse=True)
        return m.V[u], inv.reshape(-1, 3)

    V, F = tri("ROV_Frame")
    out.append(("frame", "ROV_Frame", V, F))
    for g, n in (("electronics_tube", "Electronic_Tube"), ("battery_tube", "Battery_Tube")):
        V, F = tri(n)
        Vh, Fh = _hull(V)
        out.append((g, n + ":hull", Vh, Fh))
    V, F = tri("Buoyancy_Tank")
    nc, lab = _components(V, F)
    for k in range(nc):
        Fk = F[lab == k]
        P = V[np.unique(Fk)]
        if len(P) < 4:
            continue
        try:
            Vh, Fh = _hull(P)
        except Exception:
            continue
        vol = float(np.sum(np.einsum("ij,ij->i", Vh[Fh[:, 0]], np.cross(Vh[Fh[:, 1]], Vh[Fh[:, 2]]))) / 6.0)
        if vol < min_hull_volume:
            continue
        out.append(("buoyancy_foam", f"Buoyancy_Tank:fairing{k}:hull", Vh, Fh))
    for n in ("Light_BR", "Light_BL", "Light_TR", "Light_TL"):
        V, F = tri(n)
        out.append(("lights", n, V, F))
    for t in ("FL", "FR", "BL", "BR", "TFL", "TFR", "TBL", "TBR"):
        for n in (f"Thruster_{t}", f"Prop_{t}"):
            V, F = tri(n)
            out.append((f"thruster_{t}", n, V, F))
    return out
