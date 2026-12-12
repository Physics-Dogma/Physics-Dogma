"""Minimal reader for the MJCF robot description of the Franka Panda (``third_party/mujoco_menagerie``).

Read: the body tree (``pos``, ``quat``), the joints (type, axis, anchor, range and the passive
data ``damping``, ``armature``, ``frictionloss``, ``stiffness``, ``springref``), the body inertials
(``mass``, ``pos``, ``fullinertia`` or ``diaginertia`` + ``quat``), the actuators (``general``:
target joint or tendon, ``gainprm``, ``biasprm``, ``ctrlrange``, ``forcerange``), the names of the
fixed tendons and joint equalities, the geoms (mesh, material, group, local pose), the materials
(``rgba``, ``specular``, ``shininess``) and the mesh files. Default classes (nested ``<default>``
blocks, ``class`` and ``childclass`` attributes) are resolved as MJCF does. The file is used as
data; no physics engine is involved.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def _vec(s: str | None, default) -> np.ndarray:
    return np.asarray(default if s is None else [float(x) for x in s.split()], float)


def quat_to_R(q) -> np.ndarray:
    """Rotation matrix of a quaternion ``(w, x, y, z)`` (normalised first, as MJCF does)."""
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def axis_angle_R(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation about the unit ``axis``."""
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    C = 1.0 - c
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ])


@dataclass
class Joint:
    name: str
    type: str            # "hinge" or "slide"
    axis: np.ndarray     # unit vector in the body frame
    pos: np.ndarray      # anchor in the body frame
    range: tuple[float, float] | None
    damping: float = 0.0       # [N m s/rad] or [N s/m], MJCF default 0
    armature: float = 0.0      # [kg m^2] or [kg], added to the diagonal of the joint-space inertia
    frictionloss: float = 0.0  # [N m] or [N], dry friction, MJCF default 0
    stiffness: float = 0.0     # joint spring, MJCF default 0
    springref: float = 0.0


@dataclass
class Inertial:
    mass: float
    com: np.ndarray      # centre of mass in the body frame
    I: np.ndarray        # 3 x 3 inertia about the COM, in body-frame axes
    source: str          # "fullinertia" or "diaginertia"


@dataclass
class Actuator:
    name: str
    target: str          # joint or tendon name
    target_kind: str     # "joint" or "tendon"
    gainprm: np.ndarray
    biasprm: np.ndarray
    ctrlrange: tuple[float, float] | None
    forcerange: tuple[float, float] | None


@dataclass
class Geom:
    mesh: str | None
    material: str | None
    group: int
    pos: np.ndarray
    R: np.ndarray        # geom → body rotation
    type: str


@dataclass
class Body:
    name: str
    parent: int          # index into MJCFModel.bodies, -1 for the world
    pos: np.ndarray
    R: np.ndarray        # body → parent rotation (at zero joint angles)
    joints: list[Joint] = field(default_factory=list)
    geoms: list[Geom] = field(default_factory=list)
    inertial: Inertial | None = None


@dataclass
class Material:
    rgba: np.ndarray
    specular: float = 0.5
    shininess: float = 0.5


@dataclass
class MJCFModel:
    bodies: list[Body]
    materials: dict[str, Material]
    meshes: dict[str, Path]  # mesh name → file
    actuators: list[Actuator] = field(default_factory=list)
    tendons: dict[str, list[tuple[str, float]]] = field(default_factory=dict)  # fixed tendon → (joint, coef)
    equalities: list[tuple[str, str]] = field(default_factory=list)            # joint equality (joint1, joint2)

    def body_index(self, name: str) -> int:
        for i, b in enumerate(self.bodies):
            if b.name == name:
                return i
        raise KeyError(name)

    def joint(self, name: str) -> Joint:
        for b in self.bodies:
            for j in b.joints:
                if j.name == name:
                    return j
        raise KeyError(name)


def _range(a: dict[str, str], key: str) -> tuple[float, float] | None:
    return tuple(float(x) for x in a[key].split()) if key in a else None


def _inertial(a: dict[str, str]) -> Inertial:
    """MJCF ``<inertial>``: ``fullinertia`` = (ixx, iyy, izz, ixy, ixz, iyz) in the body frame, or
    ``diaginertia`` in the frame ``quat`` (default identity)."""
    if "fullinertia" in a:
        xx, yy, zz, xy, xz, yz = _vec(a["fullinertia"], None)
        I = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        src = "fullinertia"
    else:
        Rq = quat_to_R(_vec(a.get("quat"), [1, 0, 0, 0]))
        I = Rq @ np.diag(_vec(a["diaginertia"], None)) @ Rq.T
        src = "diaginertia"
    return Inertial(mass=float(a["mass"]), com=_vec(a.get("pos"), [0, 0, 0]), I=I, source=src)


def _read_defaults(node: ET.Element, parent: dict[str, dict[str, str]], out: dict) -> None:
    """Defaults of one ``<default>`` block (inherits ``parent``) and, recursively, its children."""
    name = node.get("class", "main")
    mine = {tag: dict(attrs) for tag, attrs in parent.items()}
    for ch in node:
        if ch.tag != "default":
            mine.setdefault(ch.tag, {}).update(ch.attrib)
    out[name] = mine
    for ch in node:
        if ch.tag == "default":
            _read_defaults(ch, mine, out)


def load_mjcf(path: str | Path) -> MJCFModel:
    path = Path(path)
    root = ET.parse(path).getroot()
    comp = root.find("compiler")
    if comp is not None and comp.get("angle", "degree") != "radian":
        raise ValueError("only angle='radian' MJCF files are supported")
    meshdir = path.parent / (comp.get("meshdir", "") if comp is not None else "")
    defaults: dict[str, dict[str, dict[str, str]]] = {"main": {}}
    for d in root.findall("default"):
        _read_defaults(d, {}, defaults)

    def attrs(el: ET.Element, cls: str) -> dict[str, str]:
        c = el.get("class", cls)
        a = dict(defaults.get(c, defaults["main"]).get(el.tag, {}))
        a.update(el.attrib)
        return a

    materials: dict[str, Material] = {}
    meshes: dict[str, Path] = {}
    for asset in root.findall("asset"):
        for el in asset:
            if el.tag == "material":
                a = attrs(el, "main")
                materials[a["name"]] = Material(rgba=_vec(a.get("rgba"), [1, 1, 1, 1]),
                                                specular=float(a.get("specular", 0.5)),
                                                shininess=float(a.get("shininess", 0.5)))
            elif el.tag == "mesh":
                f = el.get("file")
                meshes[el.get("name", Path(f).stem)] = meshdir / f

    bodies: list[Body] = []

    def walk(el: ET.Element, parent: int, cls: str) -> None:
        cls = el.get("childclass", cls)
        a = attrs(el, cls)
        b = Body(name=a.get("name", f"body{len(bodies)}"), parent=parent, pos=_vec(a.get("pos"), [0, 0, 0]),
                 R=quat_to_R(_vec(a.get("quat"), [1, 0, 0, 0])))
        idx = len(bodies)
        bodies.append(b)
        for ch in el:
            if ch.tag == "joint":
                j = attrs(ch, cls)
                ax = _vec(j.get("axis"), [0, 0, 1])
                b.joints.append(Joint(name=j.get("name", ""), type=j.get("type", "hinge"), axis=ax / np.linalg.norm(ax),
                                      pos=_vec(j.get("pos"), [0, 0, 0]), range=_range(j, "range"),
                                      damping=float(j.get("damping", 0.0)), armature=float(j.get("armature", 0.0)),
                                      frictionloss=float(j.get("frictionloss", 0.0)),
                                      stiffness=float(j.get("stiffness", 0.0)), springref=float(j.get("springref", 0.0))))
            elif ch.tag == "inertial":
                b.inertial = _inertial(dict(ch.attrib))  # <inertial> has no default class in MJCF
            elif ch.tag == "geom":
                g = attrs(ch, cls)
                b.geoms.append(Geom(mesh=g.get("mesh"), material=g.get("material"), group=int(g.get("group", 0)),
                                    pos=_vec(g.get("pos"), [0, 0, 0]), R=quat_to_R(_vec(g.get("quat"), [1, 0, 0, 0])),
                                    type=g.get("type", "mesh" if "mesh" in g else "sphere")))
        for ch in el:
            if ch.tag == "body":
                walk(ch, idx, cls)

    for wb in root.findall("worldbody"):
        for el in wb:
            if el.tag == "body":
                walk(el, -1, "main")
    actuators: list[Actuator] = []
    for act in root.findall("actuator"):
        for el in act:
            if el.tag != "general":
                raise ValueError(f"actuator type {el.tag!r} not supported")
            a = attrs(el, "main")
            kind = "joint" if "joint" in a else "tendon"
            actuators.append(Actuator(name=a.get("name", ""), target=a[kind], target_kind=kind,
                                      gainprm=_vec(a.get("gainprm"), [1.0]), biasprm=_vec(a.get("biasprm"), [0.0]),
                                      ctrlrange=_range(a, "ctrlrange"), forcerange=_range(a, "forcerange")))
    tendons = {el.get("name", ""): [(j.get("joint"), float(j.get("coef", 1.0))) for j in el.findall("joint")]
               for t in root.findall("tendon") for el in t.findall("fixed")}
    equalities = [(el.get("joint1"), el.get("joint2")) for e in root.findall("equality") for el in e.findall("joint")]
    return MJCFModel(bodies=bodies, materials=materials, meshes=meshes, actuators=actuators, tendons=tendons,
                     equalities=equalities)
