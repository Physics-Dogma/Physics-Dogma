"""Visual model of the PX4 vehicles for the scene renderer: rigid parts that move against the airframe.

Every visual mesh of ``model.sdf`` (third_party/px4_models) is loaded in the base_link (FLU) frame with its
Collada colours (the SDF ``<material>`` where the mesh has none), and assigned to a part: the airframe, each
rotor (propeller and motor bell, turning about the hub on the joint axis, :mod:`src.aero.frames`) and, for the
RC Cessna, each control surface (turning about its hinge line, sign conventions of
:func:`src.aero.wind_tunnel.deflect_cessna`). :meth:`VehicleVisual.transforms` gives the world transform of
every part from the vehicle pose, the rotor angles and the deflections; the renderer draws the parts as one
batch with a part index per vertex (as the Panda links).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .frames import VEHICLE_SDF, rotor_mounts
from .wind_tunnel import (CESSNA_SURFACES, PX4_MODELS, _collada_unit, _hinge_line, _pose, _primitive,
                          axis_angle_matrix, fetch_px4_file)

#: Control surfaces: part name -> (deflection key, sign of the trailing-edge-down rotation)
CONTROL_PARTS = {"left_aileron": ("aileron", 1.0), "right_aileron": ("aileron", -1.0), "left_flap": ("flap", 1.0),
                 "right_flap": ("flap", 1.0), "elevators": ("elevator", 1.0), "rudder": ("rudder", 1.0)}
DEFAULT_RGB = (0.6, 0.6, 0.62)


@dataclass
class VehiclePart:
    name: str
    vertices: np.ndarray            # (V, 3) base_link frame
    faces: np.ndarray               # (F, 3)
    colors: np.ndarray              # (V, 3) in [0, 1]
    kind: str = "airframe"          # "airframe", "rotor", "control"
    pivot: np.ndarray | None = None  # rotor hub / point on the hinge line
    axis: np.ndarray | None = None   # rotor spin axis / hinge axis (unit)


@dataclass
class VehicleVisual:
    vehicle: str
    parts: list[VehiclePart] = field(default_factory=list)

    @property
    def rotors(self) -> list[VehiclePart]:
        return [p for p in self.parts if p.kind == "rotor"]

    def merged(self):
        """(vertices, faces, colors, part index per vertex) of all parts."""
        V, F, C, B, n = [], [], [], [], 0
        for k, p in enumerate(self.parts):
            V.append(p.vertices)
            F.append(p.faces + n)
            C.append(p.colors)
            B.append(np.full(len(p.vertices), k))
            n += len(p.vertices)
        return np.concatenate(V), np.concatenate(F), np.concatenate(C), np.concatenate(B)

    def transforms(self, T_world, rotor_angles=None, deflections: dict | None = None) -> np.ndarray:
        """(P, 4, 4) world transforms of the parts: the vehicle pose ``T_world`` (base_link -> world), each
        rotor turned by its angle [rad] about its axis (the sign is the turning sense: ccw positive about the
        axis), the control surfaces deflected (``{"aileron", "elevator", "rudder", "flap"}`` [rad])."""
        T_world = np.asarray(T_world, float)
        rotor_angles = np.zeros(len(self.rotors)) if rotor_angles is None else np.asarray(rotor_angles, float)
        deflections = deflections or {}
        out = np.empty((len(self.parts), 4, 4))
        ir = 0
        for k, p in enumerate(self.parts):
            L = np.eye(4)
            ang = 0.0
            if p.kind == "rotor":
                ang = float(rotor_angles[ir])
                ir += 1
            elif p.kind == "control":
                key, sgn = CONTROL_PARTS[p.name]
                ang = -sgn * float(deflections.get(key, 0.0))  # rotation by -d about the hinge: trailing edge down
            if ang != 0.0:
                R = axis_angle_matrix(p.axis, ang)
                L[:3, :3] = R
                L[:3, 3] = p.pivot - R @ p.pivot
            out[k] = T_world @ L
        return out


def _scene_parts(path: Path, sdf_rgb):
    """(vertices, faces, colors) of every geometry of a mesh file, with its Collada colour."""
    import trimesh  # noqa: PLC0415

    s = trimesh.load(str(path), force="scene")
    unit = _collada_unit(path) if path.suffix.lower() == ".dae" else 1.0
    out = []
    for node in s.graph.nodes_geometry:
        T, gname = s.graph[node]
        g = s.geometry[gname]
        v = trimesh.transform_points(np.asarray(g.vertices, float), T) * unit
        rgb = None
        vis = getattr(g, "visual", None)
        try:
            if vis is not None and vis.kind == "face":
                rgb = vis.face_colors[0][:3] / 255.0
            elif vis is not None and vis.kind == "vertex":
                rgb = vis.vertex_colors[0][:3] / 255.0
            elif vis is not None and getattr(vis, "material", None) is not None:
                mc = getattr(vis.material, "main_color", None)
                rgb = None if mc is None else np.asarray(mc[:3]) / 255.0
        except (AttributeError, IndexError):
            rgb = None
        if rgb is None or np.allclose(rgb, 1.0) and sdf_rgb is not None:
            rgb = sdf_rgb if sdf_rgb is not None else DEFAULT_RGB
        out.append((v, np.asarray(g.faces, np.int64), np.tile(np.asarray(rgb, float), (len(v), 1))))
    return out


def _sdf_rgb(vis):
    m = vis.find("material")
    if m is None or m.find("diffuse") is None:
        return None
    return np.array([float(t) for t in m.find("diffuse").text.split()[:3]])


def load_vehicle_visual(vehicle: str) -> VehicleVisual:
    """Visual parts of a PX4 vehicle (``"x500"``, ``"rc_cessna"``), see the module docstring."""
    sdf_rel = VEHICLE_SDF[vehicle][0]
    sdf_dir = (PX4_MODELS / sdf_rel).parent
    model = ET.parse(PX4_MODELS / sdf_rel).getroot().find("model")
    mounts = {m.name: m for m in rotor_mounts(vehicle)}
    groups: dict[str, list] = {}
    for link in model.findall("link"):
        lname = link.get("name")
        if lname == "airspeed":
            continue
        lp, lR = _pose(link.find("pose"))
        for vis in link.findall("visual"):
            geom = vis.find("geometry")
            vp, vR = _pose(vis.find("pose"))
            sdf_rgb = _sdf_rgb(vis)
            mesh = geom.find("mesh")
            if mesh is not None:
                rel = mesh.find("uri").text.strip().split("://", 1)[1].split("/", 1)[1]
                path = sdf_dir / rel
                if not path.exists():
                    fetch_px4_file(path)
                sc = mesh.find("scale")
                scale = np.array([float(t) for t in sc.text.split()]) if sc is not None else np.ones(3)
                pieces = _scene_parts(path, sdf_rgb)
                name = Path(rel).stem
            else:
                pr = _primitive(geom)
                if pr is None:
                    continue
                v, f = pr
                pieces = [(v, f, np.tile(sdf_rgb if sdf_rgb is not None else DEFAULT_RGB, (len(v), 1)))]
                scale = np.ones(3)
                name = vis.get("name")
            key = lname if lname in mounts else (name if name in CONTROL_PARTS else "airframe")
            for v, f, c in pieces:
                v = (lR @ (vR @ (v * scale).T + vp[:, None]) + lp[:, None]).T
                groups.setdefault(key, []).append((v, f, c))
    vv = VehicleVisual(vehicle)
    for key, pieces in groups.items():
        V, F, C, n = [], [], [], 0
        for v, f, c in pieces:
            V.append(v)
            F.append(f + n)
            C.append(c)
            n += len(v)
        part = VehiclePart(key, np.concatenate(V), np.concatenate(F), np.concatenate(C))
        if key in mounts:
            part.kind, part.pivot, part.axis = "rotor", mounts[key].p.copy(), mounts[key].axis.copy()
            if mounts[key].direction == "cw":
                part.axis = -part.axis  # positive angles turn the rotor in its own sense
        elif key in CONTROL_PARTS:
            part.kind = "control"
            part.pivot, part.axis = _hinge_line(part.vertices, CESSNA_SURFACES[key])
        vv.parts.append(part)
    # airframe first, then the rotors in motor-plugin order, then the control surfaces
    order = {"airframe": 0, "rotor": 1, "control": 2}
    names = list(mounts)
    vv.parts.sort(key=lambda p: (order[p.kind], names.index(p.name) if p.kind == "rotor" else 0, p.name))
    return vv
