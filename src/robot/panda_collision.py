"""Collision geometry of the Franka Panda for the rigid-contact time stepping (Phase 3), from the collision meshes of
the robot description (MuJoCo Menagerie ``franka_emika_panda``, the group-3 geoms: ``link0.stl`` ... ``link7.stl``,
the three pieces ``link5_collision_*.obj`` and ``hand.stl``; every one of them is convex, mesh volume = hull volume).

What is approximated (measured in :func:`fit_report`):

* links 0 to 7 and the hand: each collision mesh is used as a convex hull, represented as its core (the face planes
  moved inward by ``DELTA`` = 2 mm) swept by a sphere of radius ``DELTA`` (:func:`~src.robot.collision.hull_core`):
  the mesh itself with its edges and corners rounded by 2 mm (volume and largest deviation reported). The meshes
  are the description's own simplified hulls of the visual geometry (102 to 152 vertices); the visual meshes are not
  used for contact. Earlier attempt, discarded: minimum-volume bounding capsules (one or two per link) were 1.4 to
  2.4 times the mesh volume, oriented boxes 1.4 to 2.0 times;
* fingers: the finger body as the box of the ``finger_0`` mesh vertices (its inner face 2.6 mm behind the pad face,
  the mesh is not closed), and the pad as the box of the black pad mesh ``finger_1``, whose inner face is the pad face
  of the FEM grasps (:class:`~src.grasp.panda_pads.PandaPads`, ``y_face``), so rigid and deformable grasps use the
  same face (the description's ``fingertip_pad_collision`` boxes, 1.5 mm proud of the visual face, are not used, as
  in Phase 2).

Self-collision pairs: all pairs of geoms on different tree bodies except parent-child pairs and the pairs in contact
at the description's ``home`` keyframe or never in contact over 5000 random configurations within the joint ranges
(the "adjacent", "default" and "never" rules of the MoveIt Setup Assistant collision matrix). The two fingers are
not paired (their joint limit keeps them apart).

The cores and the pair list are cached in ``data/robot/panda_collision.json`` (keyed by a hash of the mesh files and
of the settings).
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .collision import Geom, collide, hull_core
from .panda import PANDA_XML

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "robot" / "panda_collision.json"
ASSETS = PANDA_XML.parent / "assets"
DELTA = 0.002          # [m] sweep radius of the hull cores (edge rounding)
SAMPLES = 5000         # random configurations of the "never in collision" rule
VERSION = f"hull-core delta={DELTA} never={SAMPLES} v1"
MESHES = {"link0": ["link0.stl"], "link1": ["link1.stl"], "link2": ["link2.stl"], "link3": ["link3.stl"],
          "link4": ["link4.stl"], "link5": ["link5_collision_0.obj", "link5_collision_1.obj", "link5_collision_2.obj"],
          "link6": ["link6.stl"], "link7": ["link7.stl"], "hand": ["hand.stl"]}
HOME = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])   # panda.xml keyframe "home"


def _mesh(f):
    import trimesh

    return trimesh.load(ASSETS / f, force="mesh")


def _aabb(file) -> dict:
    V = np.asarray(_mesh(file).vertices)
    a, b = V.min(axis=0), V.max(axis=0)
    return {"p": (0.5 * (a + b)).tolist(), "half": (0.5 * (b - a)).tolist()}


def _rounded_check(V0, Vc, delta, n=20000, seed=0):
    """Volume of the core swept by ``delta`` (Steiner: V + S delta + M delta^2 + 4/3 pi delta^3 by sampling) is not
    needed; report the largest distance of the original hull's surface points outside / inside the rounded hull."""
    import trimesh
    from .gjk import gjk

    t = trimesh.Trimesh(V0).convex_hull
    S = trimesh.sample.sample_surface(t, n, seed=seed)[0]
    # distance of each sample to the core (GJK on a point) minus delta: > 0 outside the rounded hull
    d = np.array([gjk(Vc, s[None, :])[0] for s in S[:: max(1, n // 4000)]]) - delta
    return float(max(d.max(), 0.0)), float(max(-d.min(), 0.0))


def _hash() -> str:
    h = hashlib.sha256(VERSION.encode())
    for files in list(MESHES.values()) + [["finger_0.obj", "finger_1.obj"]]:
        for f in files:
            h.update((ASSETS / f).read_bytes())
    return h.hexdigest()[:16]


@lru_cache(maxsize=1)
def fitted() -> dict:
    """Cores of the hulls and boxes of the fingers in the frames of the description bodies (cached on disk)."""
    key = _hash()
    if CACHE.exists():
        d = json.loads(CACHE.read_text())
        if d.get("key") == key:
            return d
    hulls = {}
    for body, files in MESHES.items():
        out = []
        for f in files:
            m = _mesh(f)
            V0 = np.asarray(m.convex_hull.vertices)
            Vc, nrm = hull_core(V0, DELTA)
            c = Vc.mean(axis=0)
            dout, din = _rounded_check(V0, Vc, DELTA)
            out.append({"file": f, "center": c.tolist(), "verts": (Vc - c).tolist(), "normals": nrm.tolist(),
                        "mesh_volume": float(m.volume), "n_verts": int(len(Vc)),
                        "max_outside_m": dout, "max_inside_m": din})
        hulls[body] = out
    d = {"key": key, "version": VERSION, "hulls": hulls, "finger": _aabb("finger_0.obj"), "pad": _aabb("finger_1.obj"),
         "self_pairs": None}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(d))
    return d


def panda_geoms(dyn, *, pad_material: str = "pad", arm_material: str = "arm") -> list[tuple[int, Geom]]:
    """``(tree body index, Geom)`` of the Panda for the tree of ``dyn`` (an
    :class:`~src.robot.dynamics.ArticulatedBody`; index -1: the fixed base); poses in the tree body frames."""
    d = fitted()
    tree = dyn.tree
    out = []

    def add(body, g):
        host, R, p = tree.attach[body]
        out.append((host, Geom(g.kind, g.size, R @ g.R, R @ g.p + p, g.material, f"{body}:{g.name}",
                               verts=g.verts, normals=g.normals)))

    for body, hs in d["hulls"].items():
        for h in hs:
            add(body, Geom("hull", (DELTA,), np.eye(3), h["center"], arm_material, h["file"],
                           verts=np.asarray(h["verts"]), normals=np.asarray(h["normals"])))
    for f in ("left_finger", "right_finger"):
        add(f, Geom("box", d["finger"]["half"], np.eye(3), d["finger"]["p"], arm_material, "finger"))
        add(f, Geom("box", d["pad"]["half"], np.eye(3), d["pad"]["p"], pad_material, "pad"))
    return out


def self_collision_pairs(dyn, geoms) -> list[tuple[int, int]]:
    """Pairs of geom indices checked for self-collision (see the module docstring); cached with the fit."""
    d = fitted()
    names = [g.name for _, g in geoms]
    if d.get("self_pairs") is not None and d.get("self_pair_names") == names:
        return [tuple(p) for p in d["self_pairs"]]
    tree = dyn.tree
    host = [b for b, _ in geoms]
    fingers = {tree.names.index("left_finger"), tree.names.index("right_finger")}

    def adjacent(a, b):
        if a == b:
            return True
        pa = tree.parent[a] if a >= 0 else -2
        pb = tree.parent[b] if b >= 0 else -2
        return pa == b or pb == a or (a in fingers and b in fingers)

    cand = [(i, j) for i in range(len(geoms)) for j in range(i + 1, len(geoms)) if not adjacent(host[i], host[j])]

    def touching(z):
        Rw, pw = dyn.poses(z)
        out = set()
        for i, j in cand:
            pose = []
            for k in (i, j):
                b, g = geoms[k]
                Rb, pb = (tree.base_R, tree.base_p) if b < 0 else (Rw[b], pw[b])
                pose.append((Rb @ g.R, Rb @ g.p + pb))
            if np.linalg.norm(pose[0][1] - pose[1][1]) > geoms[i][1].bound + geoms[j][1].bound:
                continue
            if collide(geoms[i][1], *pose[0], geoms[j][1], *pose[1], 0.0):
                out.add((i, j))
        return out

    z_home = np.zeros(dyn.n)
    z_home[:7] = HOME
    z_home[7:] = 0.04
    default = touching(z_home)
    rng = np.random.default_rng(0)
    ever = set()
    for _ in range(SAMPLES):
        q = rng.uniform(tree.q_min, tree.q_max)
        ever |= touching(np.linalg.lstsq(dyn.G, q, rcond=None)[0])
    pairs = sorted(p for p in ever if p not in default)
    d["self_pairs"] = [list(p) for p in pairs]
    d["self_pair_names"] = names
    d["self_pairs_info"] = {"candidates": len(cand), "default": sorted(list(map(list, default))),
                            "never": len(cand) - len(ever), "samples": SAMPLES}
    CACHE.write_text(json.dumps(d))
    return pairs


def fit_report() -> dict:
    d = fitted()
    out = {}
    for body, hs in d["hulls"].items():
        out[body] = [{"file": h["file"], "core_vertices": h["n_verts"], "mesh_volume_cm3": 1e6 * h["mesh_volume"],
                      "rounded_max_outside_mm": 1e3 * h["max_outside_m"], "rounded_max_inside_mm": 1e3 * h["max_inside_m"]}
                     for h in hs]
    return {"delta_mm": 1e3 * DELTA, "hulls": out, "finger_box": d["finger"], "pad_box": d["pad"],
            "self_pairs": None if d.get("self_pairs") is None else len(d["self_pairs"]),
            "self_pairs_info": d.get("self_pairs_info")}
