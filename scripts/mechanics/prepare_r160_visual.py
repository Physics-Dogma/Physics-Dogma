#!/usr/bin/env python
"""Visual model of a passenger rail car for the rail-joint video: the R160 subway car of Open Robotics (Gazebo Fuel,
CC BY 4.0, see data/vehicles/r160_subway_car/NOTICE.md), split into the parts that follow the simulated bodies.

Reads the Fuel model folder (``meshes/r160.dae`` and the albedo textures), converts it to metres in the simulation frame
(x forward along the car, y to the left, z up, rail top at z = 0) and writes ``data/vehicles/r160_subway_car/r160_parts.npz``:

* ``shell``: car body and door leaves (texture ``body.jpg``); ``interior`` (``interior.jpg``); ``under``: underframe
  equipment that belongs to the car body (``undercarriage.jpg``);
* ``bogie0`` / ``bogie1``: bogie frames, springs, bolsters (front x > 0 / rear), ``wheel*``: the turning wheelsets (wheels and
  axle), ``axlebox*``: axle boxes (move with the wheelset, do not turn), all with the undercarriage texture;
* per part vertices ``_V``, triangles ``_F``, texture coordinates ``_UV`` and the file's vertex normals ``_N``;
* scalars: axle positions and wheel radius of the R160 (the video script scales the parts to the simulated geometry).

The undercarriage is one mesh in the file; it is split into connected pieces (vertices welded by position) and every piece
is given to a part by where it sits (around an axle: wheelset or axle box; within a bogie length of a bogie centre and
below the underframe: bogie; else car body). Textures are written at 2048 px (JPEG).

    python scripts/mechanics/prepare_r160_visual.py --src <unzipped Fuel model folder>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/vehicles/r160_subway_car"
TEX = {"Body": "body.jpg", "Interior": "interior.jpg", "Undercarriage": "undercarriage.jpg"}


def load_parts(dae: Path) -> dict:
    """Every geometry of the file with its node transform applied: name -> (V [m, sim frame], F, UV, N)."""
    import trimesh
    from trimesh.resolvers import FilePathResolver

    scene = trimesh.load(str(dae), force="scene", resolver=FilePathResolver(str(dae), allow_anywhere=True))
    M = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]) * 0.01   # file (cm, x lateral, y long) -> sim
    out = {}
    for node in scene.graph.nodes_geometry:
        T, gname = scene.graph[node]
        g = scene.geometry[gname]
        V = (np.asarray(g.vertices) @ T[:3, :3].T + T[:3, 3]) @ M.T
        N = np.asarray(g.vertex_normals) @ T[:3, :3].T @ (M.T / 0.01)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-20)
        out[gname.replace("-lib", "")] = (V, np.asarray(g.faces, np.int64), np.asarray(g.visual.uv, float), N)
    return out


def components(V, F) -> np.ndarray:
    """Connected piece of every face (vertices welded by position to 0.1 mm)."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    key = np.round(V / 1e-4).astype(np.int64)
    _, vid = np.unique(key, axis=0, return_inverse=True)
    vid = vid.ravel()
    Fw = vid[F]
    n = int(vid.max()) + 1
    rows = np.concatenate([Fw[:, 0], Fw[:, 1], Fw[:, 2]])
    cols = np.concatenate([Fw[:, 1], Fw[:, 2], Fw[:, 0]])
    G = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    _, lab = connected_components(G, directed=False)
    return lab[Fw[:, 0]]


def sub(V, F, UV, N, faces):
    """The mesh of the selected faces (unused vertices dropped)."""
    Fs = F[faces]
    used, inv = np.unique(Fs, return_inverse=True)
    return V[used], inv.reshape(-1, 3), UV[used], N[used]


def axles_and_radius(V) -> tuple[np.ndarray, float, float]:
    """Axle x positions (from the lowest wheel points at the rail top), wheel tread radius and axle height."""
    low = V[(V[:, 2] < 0.01) & (np.abs(np.abs(V[:, 1]) - 0.74) < 0.1)]
    xs = np.sort(low[:, 0])
    groups = np.split(xs, np.flatnonzero(np.diff(xs) > 0.5) + 1)
    ax = np.array([0.5 * (g.min() + g.max()) for g in groups])
    # axle height: centre of the axle cylinder (|y| < 0.5) around each axle
    zc = []
    for a in ax:
        P = V[(np.abs(V[:, 0] - a) < 0.12) & (np.abs(V[:, 1]) < 0.5) & (V[:, 2] < 0.7)]
        zc.append(0.5 * (P[:, 2].min() + P[:, 2].max()))
    z_axle = float(np.median(zc))
    return ax, z_axle - float(V[:, 2].min()), z_axle


def tread_radius(V, ax, z_axle) -> float:
    """Radius of the running surface: the largest distance from the axle in the tread band (0.70 < |y| < 0.82, outside the
    flange at |y| = 0.67 to 0.69) of the first wheelset ``V``."""
    m = (np.abs(V[:, 0] - ax[0]) < 0.5) & (np.abs(V[:, 1]) > 0.70) & (np.abs(V[:, 1]) < 0.82)
    return float(np.hypot(V[m, 0] - ax[0], V[m, 2] - z_axle).max())


def classify(V, F, ax, r, z_axle, y_split=0.86):
    comp = components(V, F)
    ncomp = comp.max() + 1
    lo = np.full((ncomp, 3), np.inf)
    hi = np.full((ncomp, 3), -np.inf)
    P = V[F].reshape(-1, 3)
    c3 = np.repeat(comp, 3)
    for k in range(3):
        np.minimum.at(lo[:, k], c3, P[:, k])
        np.maximum.at(hi[:, k], c3, P[:, k])
    cen = 0.5 * (lo + hi)
    bog = np.array([0.5 * (ax[0] + ax[1]), 0.5 * (ax[2] + ax[3])])
    half_wb = 0.5 * abs(ax[1] - ax[0])
    label = np.full(ncomp, "body", dtype=object)
    for c in range(ncomp):
        k = int(np.argmin(np.abs(ax - cen[c, 0])))
        near_axle = (lo[c, 0] > ax[k] - r - 0.03) and (hi[c, 0] < ax[k] + r + 0.03) and (hi[c, 2] < z_axle + r + 0.03)
        if near_axle and hi[c, 1] <= y_split and lo[c, 1] >= -y_split and abs(cen[c, 2] - z_axle) < 0.25 * r:
            label[c] = f"wheel{k}"
            continue
        if (abs(cen[c, 0] - ax[k]) < 0.25 and abs(cen[c, 2] - z_axle) < 0.2 and min(abs(lo[c, 1]), abs(hi[c, 1])) >= y_split - 0.02
                and hi[c, 0] - lo[c, 0] < 0.5):
            label[c] = f"axlebox{k}"
            continue
        b = int(np.argmin(np.abs(bog - cen[c, 0])))
        if abs(cen[c, 0] - bog[b]) < half_wb + r + 0.25 and hi[c, 2] < 1.0 and hi[c, 0] - lo[c, 0] < 2 * (half_wb + r + 0.3):
            label[c] = f"bogie{b}"
    flab = label[comp]
    return {name: np.flatnonzero(flab == name) for name in np.unique(flab)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="unzipped Fuel model folder (meshes/, materials/)")
    ap.add_argument("--tex-px", type=int, default=2048)
    a = ap.parse_args()
    src = Path(a.src)
    parts = load_parts(src / "meshes/r160.dae")
    Vu, Fu, Uu, Nu = parts["Undercarriage"]
    ax, r, z_axle = axles_and_radius(Vu)
    order = np.argsort(-ax)                    # front (largest x) first, as XB / XW of the simulation
    ax = ax[order]
    groups = classify(Vu, Fu, ax, r, z_axle)
    arrays = {}

    def put(name, V, F, UV, N):
        arrays[f"{name}_N"] = N.astype(np.float32)
        arrays[f"{name}_V"] = V.astype(np.float32)
        arrays[f"{name}_F"] = F.astype(np.int32)
        arrays[f"{name}_UV"] = UV.astype(np.float32)

    shell = [parts["Body"]] + [parts[k] for k in sorted(parts) if k.startswith("Door")]
    off, Vs, Fs, Us, Ns = 0, [], [], [], []
    for V, F, UV, N in shell:
        Vs.append(V); Fs.append(F + off); Us.append(UV); Ns.append(N); off += len(V)
    put("shell", np.concatenate(Vs), np.concatenate(Fs), np.concatenate(Us), np.concatenate(Ns))
    put("interior", *parts["Interior"])
    # bogie 0 = front (x > 0), wheels 0, 1 front bogie (front axle first), 2, 3 rear bogie
    bog_x = np.array([0.5 * (ax[0] + ax[1]), 0.5 * (ax[2] + ax[3])])
    names = {}
    for name, faces in groups.items():
        if name.startswith("bogie"):
            b = int(name[-1])
            # classify() numbered bogies by the sorted axles: bogie 0 is the one at ax[0], ax[1] (front)
            names[f"bogie{b}"] = faces
        elif name == "body":
            names["under"] = faces
        else:
            names[name] = faces
    for name, faces in names.items():
        put(name, *sub(Vu, Fu, Uu, Nu, faces))
    stats = {n: int(len(f)) for n, f in names.items()}
    r_tread = tread_radius(sub(Vu, Fu, Uu, Nu, names["wheel0"])[0], ax, z_axle)
    meta = dict(axles_x=ax.tolist(), bogie_x=bog_x.tolist(), wheel_radius=r, tread_radius=r_tread, axle_z=z_axle,
                wheelbase=float(ax[0] - ax[1]), length=float(np.ptp(parts["Body"][0][:, 0])), faces=stats,
                source="https://app.gazebosim.org/OpenRobotics/fuel/models/R160%20Subway%20Car (version 4)")
    arrays["meta_json"] = np.frombuffer(json.dumps(meta).encode(), np.uint8)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "r160_parts.npz", **arrays)
    from PIL import Image

    for k, fn in TEX.items():
        im = Image.open(src / f"materials/textures/{k}_Albedo.png").convert("RGB")
        im.resize((a.tex_px, a.tex_px), Image.LANCZOS).save(OUT / fn, quality=90)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
