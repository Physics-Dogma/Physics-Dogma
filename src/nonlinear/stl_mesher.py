"""Object meshes from an STL surface: T10 (TetGen) and hex-dominant H20 + T10 with hanging-node ties.

Input
-----
An STL (or any surface trimesh reads) in ``units`` ('m', 'cm', 'mm', 'in'), times ``scale``, optionally
rotated (``rotation``, 3×3, applied after scaling) and re-centred (``center``: 'centroid' puts the volume
centroid at the origin, 'bbox' the bounding-box centre, None keeps the file's origin). The surface is
checked and repaired with trimesh: merged duplicate vertices, removed degenerate and duplicate faces,
consistent outward winding, filled holes; :func:`load_surface` returns the surface and a report (counts of
what was changed, watertight / volume flags, number of bodies, edge-length statistics). A surface that is
still not a closed oriented volume after the repair, or that has more than one body, is rejected.

The STL *is* the geometry: no CAD is behind it, so curved parts are the STL facets (the T10 mid-edge
nodes of boundary edges lie on the facets). The faceting error of a sphere of radius ``R`` tessellated with
edges ``l`` is the sagitta ``l² / (8 R)``; the report gives the edge lengths so it can be checked against
the indentations of interest.

T10 mesh (:func:`stl_tet_mesh`)
-------------------------------
TetGen (Si 2015, ACM TOMS 41:11; Python wrapper ``tetgen``) meshes the piecewise linear complex of the
surface with quality bounds: radius-edge ratio ``≤ minratio`` and dihedral angles ``≥ mindihedral``
(switches ``-pq<minratio>/<mindihedral>``) and the volume bound of the regular tet of edge ``h``
(``-a h³/(6√2)``). TetGen keeps every input vertex and may add Steiner points on the surface (it splits
facets for quality), so the boundary of the tet mesh lies exactly on the STL. The tet4 mesh is promoted
to T10 with :func:`src.geometry.finger.build_quadratic_mesh` (straight mid-edge nodes, outward tri6
boundary faces, the contact candidates).

Hex-dominant mesh (:func:`stl_hex_dominant_mesh`)
-------------------------------------------------
An axis-aligned grid of spacing ``h_hex`` is laid over the body. Cells whose corners all lie at least
``clearance · h`` inside the surface form the H20 core; the core is cleaned so that its boundary is a
2-manifold (every 2×2×2 block of cells around a grid vertex has a face-connected set of core cells and a
face-connected complement) and only its largest face-connected component is kept. The layer between the
core and the surface is meshed by TetGen with the core boundary quads (each split along one diagonal) and
a quality surface triangulation of the STL (the boundary of the T10 mesh above) as constraining facets,
with ``-Y`` (no Steiner points on the facets, so the tets meet the quads exactly on their two halves) and
the core as a hole. :func:`~src.geometry.finger.build_quadratic_mesh` promotes both to H20 / T10 and ties
the mid node of every quad diagonal to the quad's 8 nodes (``u_s = Σ N_i(0, 0) u_i``: corner weight -1/4,
mid-edge weight 1/2), exactly as at the hex/tet interface of the finger mesh. The core never reaches the
surface, so the contact surface is tri6 only (the contact code handles tri6 faces only).

All lengths in metres. ``ObjectMesh.shape`` is 'stl'; ``symmetry_axes`` is empty (no symmetry is assumed
for an arbitrary STL: the full model is used).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from ..fem.elements import TET10, element_volumes
from ..geometry.finger import FEMesh, build_quadratic_mesh
from .mesher import ObjectMesh, element_quality

UNITS = {"m": 1.0, "cm": 1e-2, "mm": 1e-3, "in": 0.0254}
COARSEN_DEV = 0.04  # chord error bound of the STL coarsening, relative to h


# --------------------------------------------------------------------------- #
# surface input and repair
# --------------------------------------------------------------------------- #
def _edge_lengths(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0)
    return np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)


def repair_surface(mesh) -> tuple[Any, dict]:
    """Repair a trimesh in place as far as it is safe (see the module docstring); returns ``(mesh, report)``."""
    import trimesh

    rep: dict[str, Any] = {"input_vertices": int(len(mesh.vertices)), "input_faces": int(len(mesh.faces))}
    rep["input_watertight"] = bool(mesh.is_watertight)
    rep["input_winding_consistent"] = bool(mesh.is_winding_consistent)
    nv = len(mesh.vertices)
    mesh.merge_vertices()
    rep["merged_vertices"] = int(nv - len(mesh.vertices))
    nf = len(mesh.faces)
    mesh.update_faces(mesh.nondegenerate_faces())
    rep["removed_degenerate_faces"] = int(nf - len(mesh.faces))
    nf = len(mesh.faces)
    mesh.update_faces(mesh.unique_faces())
    rep["removed_duplicate_faces"] = int(nf - len(mesh.faces))
    mesh.remove_unreferenced_vertices()
    filled = 0
    if not mesh.is_watertight:
        nf = len(mesh.faces)
        trimesh.repair.fill_holes(mesh)
        filled = int(len(mesh.faces) - nf)
    rep["hole_faces_added"] = filled
    trimesh.repair.fix_winding(mesh)
    trimesh.repair.fix_inversion(mesh)
    rep["watertight"] = bool(mesh.is_watertight)
    rep["winding_consistent"] = bool(mesh.is_winding_consistent)
    rep["is_volume"] = bool(mesh.is_volume)
    rep["bodies"] = int(len(mesh.split(only_watertight=False))) if len(mesh.faces) else 0
    rep["euler_number"] = int(mesh.euler_number)
    rep["genus"] = int(round(1 - 0.5 * mesh.euler_number)) if rep["bodies"] == 1 else None
    rep["volume"] = float(mesh.volume) if rep["is_volume"] else None
    le = _edge_lengths(np.asarray(mesh.vertices), np.asarray(mesh.faces))
    rep["edge_length"] = {"min": float(le.min()), "median": float(np.median(le)), "max": float(le.max())}
    rep["vertices"], rep["faces"] = int(len(mesh.vertices)), int(len(mesh.faces))
    return mesh, rep


def load_surface(path_or_mesh, units: str = "m", scale: float = 1.0, rotation=None, center: str | None = "centroid",
                 repair: bool = True):
    """Surface (trimesh) in metres, repaired and checked, and the report (see the module docstring).

    Raises ``ValueError`` if the surface is not one closed, consistently oriented volume after repair.
    """
    import trimesh

    if isinstance(path_or_mesh, trimesh.Trimesh):
        mesh = path_or_mesh.copy()
        src = "<trimesh>"
    else:
        src = str(path_or_mesh)
        mesh = trimesh.load(src, force="mesh", process=False)
    if units not in UNITS:
        raise ValueError(f"units must be one of {sorted(UNITS)}")
    fac = UNITS[units] * float(scale)
    mesh.vertices = np.asarray(mesh.vertices, float) * fac
    if rotation is not None:
        R = np.asarray(rotation, float)
        if not np.allclose(R @ R.T, np.eye(3), atol=1e-9) or np.linalg.det(R) < 0:
            raise ValueError("rotation must be a proper rotation matrix")
        mesh.vertices = mesh.vertices @ R.T
    rep = {"source": src, "units": units, "scale": float(scale), "factor_to_m": fac}
    if repair:
        mesh, r = repair_surface(mesh)
        rep.update(r)
    else:
        rep.update({"watertight": bool(mesh.is_watertight), "is_volume": bool(mesh.is_volume)})
    if not rep.get("watertight") or not rep.get("is_volume"):
        raise ValueError(f"surface is not a closed oriented volume after repair: {rep}")
    if rep.get("bodies", 1) != 1:
        raise ValueError(f"surface has {rep['bodies']} bodies; mesh them separately")
    if center == "centroid":
        mesh.vertices = mesh.vertices - mesh.center_mass
    elif center == "bbox":
        mesh.vertices = mesh.vertices - 0.5 * (mesh.bounds[0] + mesh.bounds[1])
    elif center is not None:
        raise ValueError("center must be 'centroid', 'bbox' or None")
    rep["bounds"] = np.asarray(mesh.bounds).tolist()
    return mesh, rep


# --------------------------------------------------------------------------- #
# coarsening of an STL finer than the target size (TetGen keeps every input vertex)
# --------------------------------------------------------------------------- #
def _point_triangle_distance(P: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Exact distances (n_p, n_t) of points ``P`` (n_p, 3) to triangles ``T`` (n_t, 3, 3) (Ericson,
    Real-Time Collision Detection, 5.1.5: closest point by Voronoi regions)."""
    a, b, c = T[None, :, 0], T[None, :, 1], T[None, :, 2]
    p = P[:, None, :]
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = p - b
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cp = p - c
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    den = np.where(np.abs(va + vb + vc) > 0, va + vb + vc, 1.0)
    v_ = vb / den
    w_ = vc / den
    q = a + ab * v_[..., None] + ac * w_[..., None]  # interior
    with np.errstate(divide="ignore", invalid="ignore"):
        t_ab = np.clip(d1 / (d1 - d3), 0, 1)
        t_ac = np.clip(d2 / (d2 - d6), 0, 1)
        t_bc = np.clip((d4 - d3) / ((d4 - d3) + (d5 - d6)), 0, 1)
    cases = [
        ((d1 <= 0) & (d2 <= 0), a),
        ((d3 >= 0) & (d4 <= d3), b),
        ((d6 >= 0) & (d5 <= d6), c),
        ((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + ab * np.nan_to_num(t_ab)[..., None]),
        ((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + ac * np.nan_to_num(t_ac)[..., None]),
        ((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), b + (c - b) * np.nan_to_num(t_bc)[..., None]),
    ]
    done = np.zeros(q.shape[:2], bool)
    out = q.copy()
    for m, val in cases:
        sel = m & ~done
        out = np.where(sel[..., None], np.broadcast_to(val, out.shape), out)
        done |= sel
    return np.linalg.norm(out - p, axis=-1)


def coarsen_surface(v: np.ndarray, f: np.ndarray, h: float, feature_deg: float = 30.0, max_dev: float | None = None,
                    min_angle_deg: float = 12.0) -> tuple[np.ndarray, np.ndarray, dict]:
    """Half-edge-collapse coarsening of a closed triangulated surface towards edges of about ``h``.

    Only original vertices survive (a collapse ``a → b`` removes ``a`` and keeps ``b`` where it is), so the
    coarse surface interpolates the STL; it deviates from it by the chord error, which is bounded by
    ``max_dev`` (default ``h / 50``): the removed vertex must lie within ``max_dev`` of the new triangles
    around ``b``. Edges shorter than ``0.8 h`` are collapsed, shortest first, if (i) the result keeps the
    surface manifold (link condition), (ii) no new edge is longer than ``4/3 h``, (iii) no triangle turns by
    more than ``feature_deg / 2`` or gets an angle below ``min_angle_deg`` (unless it already had one),
    (iv) features stay: vertices on crease edges (dihedral above ``feature_deg``) only slide along their
    crease, corners (other than two crease edges) never move.
    """
    import heapq

    v = np.asarray(v, float)
    F = [list(map(int, t)) for t in np.asarray(f, np.int64)]
    max_dev = float(h) / 50.0 if max_dev is None else float(max_dev)
    alive = [True] * len(F)
    vf: list[set] = [set() for _ in range(len(v))]
    for i, t in enumerate(F):
        for x in t:
            vf[x].add(i)

    def fnormal(t):
        n = np.cross(v[t[1]] - v[t[0]], v[t[2]] - v[t[0]])
        return n / max(np.linalg.norm(n), 1e-300)

    # creases of the input
    cosf = np.cos(np.radians(feature_deg))
    ef: dict[tuple, list] = {}
    for i, t in enumerate(F):
        for k in range(3):
            a, b = t[k], t[(k + 1) % 3]
            ef.setdefault((min(a, b), max(a, b)), []).append(i)
    crease = {e for e, fs in ef.items() if len(fs) == 2 and fnormal(F[fs[0]]) @ fnormal(F[fs[1]]) < cosf}
    if any(len(fs) != 2 for fs in ef.values()):
        raise ValueError("surface is not a closed 2-manifold")
    ncrease = np.zeros(len(v), np.int64)
    for a, b in crease:
        ncrease[a] += 1
        ncrease[b] += 1

    def min_angle(t):
        p = v[t]
        angs = []
        for k in range(3):
            d1, d2 = p[(k + 1) % 3] - p[k], p[(k + 2) % 3] - p[k]
            c = d1 @ d2 / max(np.linalg.norm(d1) * np.linalg.norm(d2), 1e-300)
            angs.append(np.degrees(np.arccos(np.clip(c, -1, 1))))
        return min(angs)

    def nbrs(x):
        return {y for i in vf[x] for y in F[i] if y != x}

    covered: dict[int, list] = {}  # face -> removed original vertices it stands for (chord error control)

    heap = [(float(np.linalg.norm(v[a] - v[b])), a, b) for (a, b) in ef]
    heapq.heapify(heap)
    lo, hi = 0.8 * h, 4.0 / 3.0 * h
    cos_turn = np.cos(np.radians(0.5 * feature_deg))
    removed = np.zeros(len(v), bool)
    n_coll = 0
    while heap:
        L, a, b = heapq.heappop(heap)
        if L >= lo:
            break
        if removed[a] or removed[b]:
            continue
        if abs(np.linalg.norm(v[a] - v[b]) - L) > 1e-15 * max(L, 1e-300) or not (vf[a] & vf[b]):
            continue
        done = False
        for x, y in ((a, b), (b, a)):  # try removing x (keep y)
            e = (min(x, y), max(x, y))
            if ncrease[x] > 2 or (ncrease[x] == 2 and e not in crease) or (ncrease[x] == 1):
                continue
            common = nbrs(x) & nbrs(y)
            if len(common) != 2:
                continue
            shared = vf[x] & vf[y]
            rest = vf[x] - shared
            ok = True
            new_t = []
            for i in rest:
                t = [y if q == x else q for q in F[i]]
                n_old, n_new = fnormal(F[i]), fnormal(t)
                if n_old @ n_new < cos_turn or min_angle(t) < min(min_angle_deg, min_angle(F[i]) - 1e-9):
                    ok = False
                    break
                if max(np.linalg.norm(v[t[k]] - v[t[(k + 1) % 3]]) for k in range(3)) > hi:
                    ok = False
                    break
                new_t.append((i, t))
            if not ok:
                continue
            # chord error: x and every original vertex removed earlier into the faces around x must stay
            # within max_dev of the new fan around y
            pts = [x] + [q for i in vf[x] for q in covered.get(i, [])]
            tris = np.array([[v[t[0]], v[t[1]], v[t[2]]] for _, t in new_t])
            D = _point_triangle_distance(v[pts], tris)  # (P, T)
            if D.min(axis=1).max() > max_dev:
                continue
            owner = np.argmin(D, axis=1)
            for i in vf[x]:
                covered.pop(i, None)
            for i in shared:
                alive[i] = False
                for q in F[i]:
                    vf[q].discard(i)
            for i, t in new_t:
                F[i] = t
                vf[y].add(i)
            for q, o in zip(pts, owner):
                covered.setdefault(new_t[int(o)][0], []).append(q)
            vf[x] = set()
            removed[x] = True
            # crease bookkeeping: x slid along its crease into y
            if ncrease[x] == 2:
                cx = [c for c in crease if x in c]
                for c in cx:
                    crease.discard(c)
                    o = c[0] if c[1] == x else c[1]
                    if o != y:
                        crease.add((min(o, y), max(o, y)))
                ncrease[x] = 0
            for z in nbrs(y):
                heapq.heappush(heap, (float(np.linalg.norm(v[z] - v[y])), min(z, y), max(z, y)))
            n_coll += 1
            break
    faces = np.array([t for t, al in zip(F, alive) if al], np.int64)
    used = np.unique(faces)
    remap = -np.ones(len(v), np.int64)
    remap[used] = np.arange(len(used))
    info = {"collapses": n_coll, "vertices_before": int(len(v)), "vertices_after": int(len(used)),
            "faces_after": int(len(faces)), "max_dev_bound": max_dev, "crease_edges_kept": int(len(crease))}
    return v[used], remap[faces], info


# --------------------------------------------------------------------------- #
# quality of linear tets
# --------------------------------------------------------------------------- #
def tet4_quality(nodes: np.ndarray, tet4: np.ndarray) -> dict[str, float]:
    """Dihedral angles [deg], radius ratio ``3 r_in / r_circ`` (1 regular) and aspect ratio
    ``l_max / (2 √6 r_in)`` (1 regular) of linear tets (the corner tets of T10)."""
    c = np.asarray(nodes, float)[np.asarray(tet4, np.int64)[:, :4]]
    faces = [(1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)]
    # outward face normals; dihedral at the edge shared by faces i, j: pi - angle(n_i, n_j)
    nrm = []
    area = []
    for a, b, d in faces:
        n = np.cross(c[:, b] - c[:, a], c[:, d] - c[:, a])
        ar = 0.5 * np.linalg.norm(n, axis=1)
        nrm.append(n / (2.0 * ar[:, None]))
        area.append(ar)
    dih = []
    for i in range(4):
        for j in range(i + 1, 4):
            cosang = np.clip(np.einsum("mi,mi->m", nrm[i], nrm[j]), -1.0, 1.0)
            dih.append(np.degrees(np.pi - np.arccos(cosang)))
    dih = np.stack(dih, axis=1)
    vol = np.einsum("mi,mi->m", c[:, 1] - c[:, 0], np.cross(c[:, 2] - c[:, 0], c[:, 3] - c[:, 0])) / 6.0
    r_in = 3.0 * np.abs(vol) / sum(area)
    a, b, d = c[:, 1] - c[:, 0], c[:, 2] - c[:, 0], c[:, 3] - c[:, 0]
    num = (np.sum(a * a, 1)[:, None] * np.cross(b, d) + np.sum(b * b, 1)[:, None] * np.cross(d, a)
           + np.sum(d * d, 1)[:, None] * np.cross(a, b))
    r_c = np.linalg.norm(num, axis=1) / (12.0 * np.abs(vol))
    edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    L = np.stack([np.linalg.norm(c[:, p] - c[:, q], axis=1) for p, q in edges], axis=1)
    rr = 3.0 * r_in / r_c
    asp = L.max(axis=1) / (2.0 * np.sqrt(6.0) * r_in)
    return {"n_tets": int(len(c)), "min_dihedral_deg": float(dih.min()), "max_dihedral_deg": float(dih.max()),
            "p01_min_dihedral_deg": float(np.percentile(dih.min(axis=1), 1)),
            "min_radius_ratio": float(rr.min()), "mean_radius_ratio": float(rr.mean()),
            "max_aspect": float(asp.max()), "mean_aspect": float(asp.mean()),
            "edge_median": float(np.median(L)), "edge_min": float(L.min()), "edge_max": float(L.max())}


def hex8_quality(nodes: np.ndarray, hex8: np.ndarray) -> dict[str, float]:
    """Edge lengths and scaled Jacobian (min over corners, 1 for a cube) of linear hexes (VTK order)."""
    if len(hex8) == 0:
        return {"n_hexes": 0}
    x = np.asarray(nodes, float)[np.asarray(hex8, np.int64)[:, :8]]
    nb = {0: (1, 3, 4), 1: (2, 0, 5), 2: (3, 1, 6), 3: (0, 2, 7), 4: (7, 5, 0), 5: (4, 6, 1), 6: (5, 7, 2), 7: (6, 4, 3)}
    sj = []
    for k, (a, b, d) in nb.items():
        e1, e2, e3 = x[:, a] - x[:, k], x[:, b] - x[:, k], x[:, d] - x[:, k]
        det = np.einsum("mi,mi->m", e1, np.cross(e2, e3))
        sj.append(det / (np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1) * np.linalg.norm(e3, axis=1)))
    sj = np.stack(sj, axis=1)
    return {"n_hexes": int(len(x)), "min_scaled_jacobian": float(sj.min())}


# --------------------------------------------------------------------------- #
# TetGen
# --------------------------------------------------------------------------- #
def _min_dihedral(c: np.ndarray) -> np.ndarray:
    """Smallest dihedral angle [deg] of tets with corners ``c`` (M, 4, 3); -1 for non-positive volume."""
    faces = [(1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)]
    nrm = []
    for a, b, d in faces:
        n = np.cross(c[:, b] - c[:, a], c[:, d] - c[:, a])
        nrm.append(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300))
    m = np.full(len(c), 180.0)
    for i in range(4):
        for j in range(i + 1, 4):
            cosang = np.clip(np.einsum("mi,mi->m", nrm[i], nrm[j]), -1.0, 1.0)
            m = np.minimum(m, np.degrees(np.pi - np.arccos(cosang)))
    vol = np.einsum("mi,mi->m", c[:, 1] - c[:, 0], np.cross(c[:, 2] - c[:, 0], c[:, 3] - c[:, 0]))
    return np.where(vol > 0.0, m, -1.0)


def smooth_interior_nodes(nodes: np.ndarray, tet4: np.ndarray, fixed: np.ndarray, threshold: float = 15.0,
                          passes: int = 8, steps=(1.0, 0.5, 0.25)) -> tuple[np.ndarray, dict]:
    """Quality-guarded ("smart") Laplacian smoothing of the free nodes of tets with a dihedral angle below
    ``threshold`` [deg]: a node moves towards the centroid of its neighbours (step fractions ``steps``) only
    if the smallest dihedral angle of the tets around it increases and none inverts. ``fixed`` (bool, N)
    marks the nodes that must not move (surface, interface). Topology is unchanged."""
    x = np.array(nodes, float)
    tet4 = np.asarray(tet4, np.int64)
    N = len(x)
    star_ptr = np.bincount(tet4.reshape(-1), minlength=N)
    order = np.argsort(tet4.reshape(-1), kind="stable")
    star_ptr = np.concatenate([[0], np.cumsum(star_ptr)])
    star_tet = order // 4
    before = float(_min_dihedral(x[tet4]).min())
    moved = 0
    for _ in range(int(passes)):
        q = _min_dihedral(x[tet4])
        bad_nodes = np.unique(tet4[q < threshold])
        bad_nodes = bad_nodes[~fixed[bad_nodes]]
        if bad_nodes.size == 0:
            break
        any_move = False
        for v in bad_nodes:
            st = star_tet[star_ptr[v]:star_ptr[v + 1]]
            T = tet4[st]
            q0 = _min_dihedral(x[T]).min()
            nb = np.unique(T)
            nb = nb[nb != v]
            target = x[nb].mean(axis=0)
            best, best_q = None, q0
            for a in steps:
                p = x[v] + a * (target - x[v])
                old = x[v].copy()
                x[v] = p
                qq = _min_dihedral(x[T]).min()
                x[v] = old
                if qq > best_q + 1e-9:
                    best, best_q = p, qq
            if best is not None:
                x[v] = best
                moved += 1
                any_move = True
        if not any_move:
            break
    return x, {"smoothed_moves": moved, "min_dihedral_before_deg": before,
               "min_dihedral_after_deg": float(_min_dihedral(x[tet4]).min())}


def regular_tet_volume(h: float) -> float:
    return float(h) ** 3 / (6.0 * np.sqrt(2.0))


def tetgen_mesh(vertices: np.ndarray, faces: np.ndarray, h: float, minratio: float = 1.5, mindihedral: float = 15.0,
                nobisect: bool = False, holes=(), steinerleft: int = 1_000_000) -> tuple[np.ndarray, np.ndarray, dict]:
    """TetGen quality mesh of the PLC ``(vertices, faces)``: nodes (N, 3) (input vertices first, same order),
    positively oriented tet4 (M, 4) and info (switch values, time)."""
    import tetgen

    v = np.ascontiguousarray(vertices, dtype=np.float64)
    f = np.ascontiguousarray(faces, dtype=np.int32)
    tg = tetgen.TetGen(v, f)
    for p in holes:
        tg.add_hole(np.asarray(p, float).tolist())
    t0 = time.perf_counter()
    nodes, elems, _, _ = tg.tetrahedralize(plc=True, quality=True, minratio=float(minratio), mindihedral=float(mindihedral),
                                           maxvolume=regular_tet_volume(h), nobisect=bool(nobisect),
                                           steinerleft=int(steinerleft), quiet=True, opt_scheme=7,
                                           opt_iterations=30, opt_max_flip_level=10, optmaxdihedral=150.0,
                                           smooth_maxiter=30)
    wall = time.perf_counter() - t0
    nodes = np.asarray(nodes, float)
    tets = np.asarray(elems, np.int64)
    if not np.allclose(nodes[: len(v)], v, rtol=0.0, atol=1e-12 * max(1.0, float(np.abs(v).max()))):
        raise RuntimeError("TetGen did not keep the input vertices in their order")
    p = nodes[tets]
    vol6 = np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0])
    neg = vol6 < 0
    tets[neg, 1], tets[neg, 2] = tets[neg, 2].copy(), tets[neg, 1].copy()
    if np.any(np.abs(vol6) <= 0.0):
        raise RuntimeError("TetGen produced a zero-volume tet")
    # quality-guarded smoothing of the Steiner points inside the volume (input vertices stay: they carry
    # the surface and, for the hex-dominant mesh, the interface)
    fixed = np.zeros(len(nodes), bool)
    fixed[: len(v)] = True
    fb = np.sort(tets[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3), axis=1)
    uf, cnt = np.unique(fb, axis=0, return_counts=True)
    fixed[uf[cnt == 1].reshape(-1)] = True  # boundary Steiner points (on the facets)
    nodes, sm = smooth_interior_nodes(nodes, tets, fixed)
    used = np.unique(tets)
    info = {**sm, "minratio": float(minratio), "mindihedral": float(mindihedral), "maxvolume": regular_tet_volume(h),
            "nobisect": bool(nobisect), "input_vertices": int(len(v)), "steiner_points": int(len(nodes) - len(v)),
            "unused_nodes": int(len(nodes) - len(used)), "wall_s_measured_under_load": round(wall, 3)}
    return nodes, tets, info


def _maybe_coarsen(v, f, h, coarsen, crease_deg, rep):
    """Coarsen the STL if requested (``coarsen=True``) or, with 'auto', if its median edge is below ``0.7 h``."""
    med = float(np.median(_edge_lengths(v, f)))
    if coarsen is True or (coarsen == "auto" and med < 0.7 * float(h)):
        # chord error up to COARSEN_DEV h: the boundary nodes of the tet mesh are put back onto the input STL afterwards
        v, f, info = coarsen_surface(v, f, h, crease_deg, max_dev=COARSEN_DEV * float(h))
        rep["coarsening"] = info
        return v, f, True
    if coarsen not in (False, True, "auto"):
        raise ValueError("coarsen must be True, False or 'auto'")
    return v, f, False


def _compact(nodes: np.ndarray, *conns: np.ndarray):
    """Drop unreferenced nodes; returns new nodes, the remapped connectivities and the old-index map."""
    used = np.unique(np.concatenate([c.reshape(-1) for c in conns if len(c)]))
    remap = -np.ones(len(nodes), np.int64)
    remap[used] = np.arange(len(used))
    return (nodes[used], *[remap[c] if len(c) else c for c in conns], used)


def _object_mesh(fe: FEMesh, params: dict, meta: dict) -> ObjectMesh:
    om = ObjectMesh(fe, fe.nodes.copy(), "stl", dict(params), (), np.ones(len(fe.surface_tris), dtype=bool))
    om.meta.update(meta)
    return om


def surface_closure_error(fe: FEMesh) -> float:
    """Relative error of the divergence theorem ``V = (1/3) ∮ x · n dA`` over the tri6 boundary (quadratic
    geometry, 7-point rule: exact for the degree-4 integrand) against the element volume. Close to 0 for a
    closed, outward oriented boundary (round-off for straight elements; the volume quadrature error of
    curved elements otherwise)."""
    from .contact import TRI7_BARY, TRI7_W, tri6_shape

    N, dN = tri6_shape(TRI7_BARY)
    x = fe.nodes[fe.surface_tris]  # (F, 6, 3)
    xq = np.einsum("qa,fai->fqi", N, x)
    t1 = np.einsum("qa,fai->fqi", dN[:, :, 0], x)
    t2 = np.einsum("qa,fai->fqi", dN[:, :, 1], x)
    flux = float((np.einsum("fqi,fqi->fq", xq, np.cross(t1, t2)) * TRI7_W[None, :]).sum() / 3.0)
    V = fe.total_volume()
    return float(abs(flux - V) / V)


# --------------------------------------------------------------------------- #
# curved boundary: recovery of the smooth surface behind the STL facets
# --------------------------------------------------------------------------- #
class SmoothSurface:
    """Piecewise cubic surface through the STL vertices (geometry recovery for curved boundaries).

    * Smooth regions: curved PN triangles (Vlachos, Peters, Boyd, Mitchell, "Curved PN triangles", ACM I3D
      2001) on every STL facet, from corner normals averaged (angle-weighted) over the facets around the
      vertex whose normal is within ``crease_deg`` of the facet's own normal (normals are split at creases).
      The cubic edge curve of a PN triangle depends only on the edge's end points and normals, so two facets
      across a smooth edge share it.
    * Crease edges (adjacent facet normals more than ``crease_deg`` apart, e.g. the rim of a cylinder): the
      cubic Hermite curve with the unit tangents of the crease polyline at its vertices (difference of the two
      crease neighbours; a crease vertex with other than two crease edges is a corner and its edges stay
      straight).
    * STL vertices stay where they are; flat regions stay flat (equal normals give the flat triangle).

    For a sphere tessellated with edges ``l`` the distance to the sphere drops from the sagitta ``l²/(8R)``
    to ``O(l⁴/R³)``. The surface is a reconstruction: for an STL of a genuinely faceted object, use
    ``curved=False``.
    """

    def __init__(self, surf, crease_deg: float = 30.0) -> None:
        self.surf = surf
        self.V = np.asarray(surf.vertices, float)
        self.F = np.asarray(surf.faces, np.int64)
        fn = np.asarray(surf.face_normals, float)
        ang = np.asarray(surf.face_angles, float)  # (F, 3) corner angles
        cosc = np.cos(np.radians(crease_deg))
        nV = len(self.V)
        # corner normals with crease splitting
        vf = [[] for _ in range(nV)]
        for f, tri in enumerate(self.F):
            for k, v in enumerate(tri):
                vf[v].append((f, k))
        CN = np.zeros((len(self.F), 3, 3))
        for v in range(nV):
            lst = vf[v]
            fs = np.array([f for f, _ in lst])
            ks = np.array([k for _, k in lst])
            w = ang[fs, ks][:, None] * fn[fs]
            for f, k in lst:
                sel = fn[fs] @ fn[f] >= cosc
                n = w[sel].sum(axis=0)
                CN[f, k] = n / np.linalg.norm(n)
        self.CN = CN
        # crease edges and the tangents of the crease polylines
        e = np.sort(self.F[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
        ef = np.repeat(np.arange(len(self.F)), 3)
        order = np.lexsort((e[:, 1], e[:, 0]))
        e, ef = e[order], ef[order]
        crease = set()
        for i in range(0, len(e) - 1):
            if e[i, 0] == e[i + 1, 0] and e[i, 1] == e[i + 1, 1]:
                if fn[ef[i]] @ fn[ef[i + 1]] < cosc:
                    crease.add((int(e[i, 0]), int(e[i, 1])))
        self.crease = crease
        nbr = [[] for _ in range(nV)]
        for a, b in crease:
            nbr[a].append(b)
            nbr[b].append(a)
        self.tangent = {}
        for v in range(nV):
            if len(nbr[v]) == 2:
                t = self.V[nbr[v][1]] - self.V[nbr[v][0]]
                self.tangent[v] = (t / np.linalg.norm(t), nbr[v][0], nbr[v][1])

    def _crease_point(self, a: int, b: int, t: float) -> np.ndarray:
        p0, p1 = self.V[a], self.V[b]
        if a not in self.tangent or b not in self.tangent:
            return (1 - t) * p0 + t * p1
        d = p1 - p0
        L = np.linalg.norm(d)
        t0, t1 = self.tangent[a][0], self.tangent[b][0]
        t0 = t0 if t0 @ d >= 0 else -t0
        t1 = t1 if t1 @ d >= 0 else -t1
        h00, h10, h01, h11 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, -2 * t**3 + 3 * t**2, t**3 - t**2
        return h00 * p0 + h10 * L * t0 + h01 * p1 + h11 * L * t1

    def _pn_point(self, f: int, l: np.ndarray) -> np.ndarray:
        P = self.V[self.F[f]]
        N = self.CN[f]

        def bij(i, j):
            w = (P[j] - P[i]) @ N[i]
            return (2 * P[i] + P[j] - w * N[i]) / 3.0

        b210, b120, b021, b012, b102, b201 = bij(0, 1), bij(1, 0), bij(1, 2), bij(2, 1), bij(2, 0), bij(0, 2)
        E = (b210 + b120 + b021 + b012 + b102 + b201) / 6.0
        b111 = E + 0.5 * (E - P.mean(axis=0))
        l1, l2, l3 = l
        return (P[0] * l1**3 + P[1] * l2**3 + P[2] * l3**3 + 3 * b210 * l1**2 * l2 + 3 * b120 * l1 * l2**2
                + 3 * b201 * l1**2 * l3 + 3 * b021 * l2**2 * l3 + 3 * b102 * l1 * l3**2 + 3 * b012 * l2 * l3**2
                + 6 * b111 * l1 * l2 * l3)

    def locate(self, pts: np.ndarray, k: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Facet index, barycentric coordinates (clipped) and distance of each point from its nearest facet
        (candidates: the ``k`` facets with the nearest centroids, then all facets for any point left far)."""
        from scipy.spatial import cKDTree

        P = self.V[self.F]  # (F, 3, 3)
        tree = cKDTree(P.mean(axis=1))
        k = min(k, len(self.F))
        _, cand = tree.query(pts, k=k)
        cand = cand.reshape(len(pts), -1)

        def dist_to(fidx, x):
            T = P[fidx]  # (n, c, 3, 3)
            e1, e2 = T[..., 1, :] - T[..., 0, :], T[..., 2, :] - T[..., 0, :]
            d = x[:, None, :] - T[..., 0, :]
            a11, a12, a22 = (e1 * e1).sum(-1), (e1 * e2).sum(-1), (e2 * e2).sum(-1)
            b1, b2 = (d * e1).sum(-1), (d * e2).sum(-1)
            det = a11 * a22 - a12 * a12
            u = (a22 * b1 - a12 * b2) / det
            v = (a11 * b2 - a12 * b1) / det
            l = np.stack([1 - u - v, u, v], axis=-1)
            lc = np.clip(l, 0.0, None)
            lc /= lc.sum(-1, keepdims=True)
            q = np.einsum("ncj,ncjk->nck", lc, T)
            return np.linalg.norm(q - x[:, None, :], axis=-1), lc

        dist, lc = dist_to(cand, pts)
        j = np.argmin(dist, axis=1)
        r = np.arange(len(pts))
        fi, li, di = cand[r, j], lc[r, j], dist[r, j]
        far = np.flatnonzero(di > 1e-10 * float(np.abs(self.V).max()))
        allf = np.arange(len(self.F))
        for k0 in range(0, len(far), 64):  # long thin facets: their centroids can be far, check all facets
            sel = far[k0:k0 + 64]
            d2, l2 = dist_to(np.broadcast_to(allf, (len(sel), len(allf))), pts[sel])
            jj = np.argmin(d2, axis=1)
            rr = np.arange(len(sel))
            fi[sel], li[sel], di[sel] = jj, l2[rr, jj], d2[rr, jj]
        return fi, li, di

    def project(self, pts: np.ndarray, tol: float = 1e-9, smooth: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Points mapped onto the smooth surface at their nearest facet location (``smooth=False``: onto the
        facets themselves); also the distance of each input point from the facets relative to the size of
        the body (round-off for points on the facets)."""
        pts = np.asarray(pts, float)
        tri, bary, dist = self.locate(pts)
        if not smooth:
            return np.einsum("nj,njk->nk", bary, self.V[self.F[tri]]), dist / max(float(np.abs(self.V).max()), 1e-300)
        out = np.einsum("nj,njk->nk", bary, self.V[self.F[tri]])
        scale = float(np.abs(self.V).max())
        for i, (f, l) in enumerate(zip(tri, bary)):
            on = l <= tol
            if on.sum() >= 2:  # an STL vertex
                continue
            if on.sum() == 1:  # on an STL edge
                kk = int(np.flatnonzero(on)[0])
                ia, ib = [jj for jj in range(3) if jj != kk]
                a, b = int(self.F[f][ia]), int(self.F[f][ib])
                if (min(a, b), max(a, b)) in self.crease:
                    out[i] = self._crease_point(a, b, l[ib] / (l[ia] + l[ib]))
                    continue
            out[i] = self._pn_point(int(f), l)
        return out, dist / max(scale, 1e-300)


def curve_boundary(fe: FEMesh, surf, crease_deg: float = 30.0, smooth: bool = True, fixed_nodes=None) -> dict:
    """Move the boundary nodes of ``fe`` (corner Steiner points and mid-edge nodes on the STL facets) onto
    the :class:`SmoothSurface` of ``surf``; the elements next to the boundary become isoparametric
    (curved tri6 faces). Returns statistics (largest node move, largest distance from the facets)."""
    bn = np.unique(fe.surface_tris)
    ss = SmoothSurface(surf, crease_deg)
    new, dist = ss.project(fe.nodes[bn], smooth=smooth)
    d_b = new - fe.nodes[bn]
    move = np.linalg.norm(d_b, axis=1)
    # interior nodes follow the boundary motion by the linear elastic analogy (Persson & Peraire, AIAA
    # 2009-949): the boundary displacement as Dirichlet data of a linear elastic problem on the straight
    # mesh (E = 1, ν = 0.3), so the curving is spread over the elements near the boundary instead of being
    # taken by the boundary layer alone (thin elements next to the surface would invert)
    d = _elastic_extension(fe, bn, d_b, fixed_nodes)
    fe.nodes += d
    return {"curved_nodes": int(len(bn)), "max_move": float(move.max()), "max_offset_from_facets_rel": float(dist.max()),
            "max_interior_move": float(np.linalg.norm(np.delete(d, bn, axis=0), axis=1).max()) if len(d) > len(bn) else 0.0,
            "crease_edges": int(len(ss.crease)), "crease_deg": float(crease_deg)}


def _elastic_extension(fe: FEMesh, bn: np.ndarray, d_b: np.ndarray, fixed_nodes: np.ndarray | None = None) -> np.ndarray:
    """Nodal displacements (N, 3) of the linear elastic problem with ``d_b`` prescribed on the nodes ``bn``
    (and zero on ``fixed_nodes``), on the current (straight) mesh; ties of a hex-dominant mesh imposed."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    from ..fem.assembly import assemble_global_stiffness
    from ..fem.material import LinearElasticMaterial
    from ..fem.solver import tie_transformation

    K = assemble_global_stiffness(fe.nodes, fe.element_blocks, LinearElasticMaterial(1.0, 0.3)).tocsr()
    n = K.shape[0]
    T = tie_transformation(fe)
    pres = np.zeros(n, bool)
    val = np.zeros(n)
    dofs_b = (3 * bn[:, None] + np.arange(3)).reshape(-1)
    pres[dofs_b] = True
    val[dofs_b] = d_b.reshape(-1)
    if fixed_nodes is not None and len(fixed_nodes):
        dofs_f = (3 * np.asarray(fixed_nodes)[:, None] + np.arange(3)).reshape(-1)
        pres[dofs_f] = True
    if T is not None:
        sl = (3 * fe.tie_slaves[:, None] + np.arange(3)).reshape(-1)
        K = (T.T @ K @ T).tocsr()
        pres[sl] = True  # dummy unknowns, expanded through T below
        val[sl] = 0.0
    free = np.flatnonzero(~pres)
    x = val.copy()
    if free.size:
        x[free] = spla.spsolve(K[free][:, free].tocsc(), -(K[free][:, pres] @ val[pres]))
    if T is not None:
        x = T @ x
    return x.reshape(-1, 3)


# --------------------------------------------------------------------------- #
# T10 object mesh
# --------------------------------------------------------------------------- #
def stl_tet_mesh(path=None, h: float = 0.003, *, mesh=None, units: str = "m", scale: float = 1.0, rotation=None,
                 center: str | None = "centroid", minratio: float = 1.5, mindihedral: float = 15.0,
                 surface_refine: bool = False, repair: bool = True, curved: bool = False,
                 crease_deg: float = 30.0, coarsen: str | bool = "auto") -> ObjectMesh:
    """T10 :class:`~src.nonlinear.mesher.ObjectMesh` of the STL at ``path`` (or the trimesh ``mesh``).

    ``h`` [m] is the target edge length (TetGen volume bound of the regular tet of edge ``h``).
    ``coarsen`` ('auto': when the STL's median edge is below ``0.7 h``) first coarsens the STL by
    :func:`coarsen_surface` (TetGen keeps every input vertex, so a fine STL would set the surface element
    size); the boundary nodes are then put back onto the input STL (onto its smooth surface if ``curved``).
    ``surface_refine`` first splits STL triangles with edges longer than ``h`` (midpoint subdivision,
    the facets stay where they are). ``curved`` maps the boundary nodes onto the smooth surface recovered
    from the STL (:class:`SmoothSurface`, creases at ``crease_deg``); default off (the STL facets are the
    geometry). ``ObjectMesh.meta`` holds the surface report (``surface``), the
    TetGen info (``tetgen``), the tet quality (``tet_quality``) and the T10 Jacobian statistics.
    """
    import trimesh

    surf, rep = load_surface(mesh if mesh is not None else path, units, scale, rotation, center, repair)
    v, f = np.asarray(surf.vertices, float), np.asarray(surf.faces, np.int64)
    v, f, coarsened = _maybe_coarsen(v, f, h, coarsen, crease_deg, rep)
    if surface_refine:
        v, f = trimesh.remesh.subdivide_to_size(v, f, max_edge=float(h))
        rep["refined_faces"] = int(len(f))
    nodes, tet4, info = tetgen_mesh(v, f, h, minratio, mindihedral)
    nodes, tet4, _ = _compact(nodes, tet4)
    fe = build_quadratic_mesh(nodes, np.zeros((0, 8), np.int64), tet4, meta={"shape": "stl", "h": float(h)})
    params = {"path": None if mesh is not None else str(path), "h": float(h), "units": units, "scale": float(scale),
              "minratio": float(minratio), "mindihedral": float(mindihedral), "curved": bool(curved)}
    meta = {"surface": rep, "tetgen": info, "tet_quality": tet4_quality(nodes, tet4)}
    if curved or coarsened:  # onto the input STL (smooth surface behind it if curved)
        meta["curving"] = curve_boundary(fe, surf, crease_deg, smooth=curved)
    om = _object_mesh(fe, params, meta)
    q = element_quality(om)
    if q["min_detJ_ratio"] <= 0.0:
        raise ValueError("STL mesh has inverted elements")
    om.meta.update(q)
    om.meta["surface_closure_error"] = surface_closure_error(fe)
    if rep.get("volume"):
        om.meta["volume_error_vs_stl"] = float(q["volume"] / rep["volume"] - 1.0)
    return om


# --------------------------------------------------------------------------- #
# STL surfaces of the primitives (validation, hex-dominant primitives)
# --------------------------------------------------------------------------- #
def primitive_surface(shape: str, h: float, **params):
    """Trimesh surface of a primitive with edges of about ``h``: 'sphere' (``radius``; icosphere with the
    subdivision level whose edge is closest to ``h``), 'cylinder' (``radius``, ``length``; axis z,
    ``round(2 π R / h)`` sections), 'box' (``size``)."""
    import trimesh

    if shape == "sphere":
        R = float(params.get("radius", 0.012))
        edge0 = R * 4.0 / np.sqrt(10.0 + 2.0 * np.sqrt(5.0))  # icosahedron edge for circumradius R
        k = int(max(0, round(np.log2(edge0 / float(h)))))
        return trimesh.creation.icosphere(subdivisions=k, radius=R)
    if shape == "cylinder":
        R = float(params.get("radius", 0.012))
        L = float(params.get("length", 0.030))
        sec = max(8, int(round(2.0 * np.pi * R / float(h))))
        return trimesh.creation.cylinder(radius=R, height=L, sections=sec)
    if shape == "box":
        return trimesh.creation.box(extents=np.asarray(params.get("size", (0.030, 0.024, 0.020)), float))
    raise ValueError(f"unknown primitive {shape!r}")


def make_stl_object_mesh(path=None, h: float = 0.003, hex_dominant: bool = False, **kw) -> ObjectMesh:
    """Entry point of ``make_object_mesh('stl', ...)``: T10 (default) or hex-dominant H20 + T10."""
    if hex_dominant:
        return stl_hex_dominant_mesh(path, h, **kw)
    return stl_tet_mesh(path, h, **kw)


# --------------------------------------------------------------------------- #
# hex-dominant object mesh
# --------------------------------------------------------------------------- #
def winding_number(P: np.ndarray, V: np.ndarray, F: np.ndarray, chunk: int = 256) -> np.ndarray:
    """Generalised winding number of a closed, outward oriented triangulation at the points ``P``
    (1 inside, 0 outside; solid angles by Van Oosterom & Strackee, IEEE TBME 30, 1983)."""
    T = V[F]
    out = np.zeros(len(P))
    for k0 in range(0, len(P), chunk):
        p = P[k0:k0 + chunk][:, None, None, :]
        a, b, c = (T[None, :, i, :] - p[:, :, 0, :] for i in range(3))
        la, lb, lc = (np.linalg.norm(x, axis=-1) for x in (a, b, c))
        num = np.einsum("ptk,ptk->pt", a, np.cross(b, c))
        den = (la * lb * lc + np.einsum("ptk,ptk->pt", a, b) * lc + np.einsum("ptk,ptk->pt", b, c) * la
               + np.einsum("ptk,ptk->pt", c, a) * lb)
        out[k0:k0 + chunk] = (2.0 * np.arctan2(num, den)).sum(axis=1) / (4.0 * np.pi)
    return out


def _manifold_table() -> np.ndarray:
    """``ok[pattern]`` for the 256 occupancy patterns of a 2×2×2 block of cells (bit ``4 dx + 2 dy + dz``):
    both the occupied and the empty cells form face-connected sets (the boundary is a 2-manifold at the
    common vertex)."""
    ok = np.zeros(256, bool)
    nb = {c: [c ^ 1, c ^ 2, c ^ 4] for c in range(8)}

    def connected(cells):
        cells = set(cells)
        if len(cells) <= 1:
            return True
        start = next(iter(cells))
        seen, stack = {start}, [start]
        while stack:
            x = stack.pop()
            for y in nb[x]:
                if y in cells and y not in seen:
                    seen.add(y)
                    stack.append(y)
        return seen == cells

    for m in range(256):
        occ = [c for c in range(8) if m >> c & 1]
        emp = [c for c in range(8) if not m >> c & 1]
        ok[m] = connected(occ) and connected(emp)
    return ok


_MANIFOLD_OK = _manifold_table()


def hex_core(surf_v: np.ndarray, surf_f: np.ndarray, h_hex: float, clearance: float, origin=None):
    """Cells of the axis-aligned grid (spacing ``h_hex``) whose corners are inside the surface by at least
    ``clearance``; cleaned to a 2-manifold boundary and its largest face-connected component.

    Returns ``(gx, gy, gz, occ, info)``: the grid lines and the (nx, ny, nz) occupancy."""
    from scipy import ndimage

    lo, hi = surf_v.min(axis=0), surf_v.max(axis=0)
    c = 0.5 * (lo + hi) if origin is None else np.asarray(origin, float)
    g = []
    for i in range(3):
        n_lo = int(np.ceil((c[i] - lo[i]) / h_hex)) + 1
        n_hi = int(np.ceil((hi[i] - c[i]) / h_hex)) + 1
        g.append(c[i] + h_hex * np.arange(-n_lo, n_hi + 1))
    gx, gy, gz = g
    X, Y, Z = np.meshgrid(gx, gy, gz, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    wn = winding_number(P, surf_v, surf_f)
    inside = wn > 0.5
    d = np.full(len(P), -1.0)
    T = surf_v[surf_f]
    idx = np.flatnonzero(inside)
    for k0 in range(0, len(idx), 128):
        sel = idx[k0:k0 + 128]
        d[sel] = _point_triangle_distance(P[sel], T).min(axis=1)
    sd = d.reshape(X.shape)  # distance inside, -1 outside
    nx, ny, nz = len(gx) - 1, len(gy) - 1, len(gz) - 1
    corner_min = np.min(np.stack([sd[dx:dx + nx, dy:dy + ny, dz:dz + nz] for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)]),
                        axis=0)
    occ = corner_min >= clearance
    n0 = int(occ.sum())
    removed_nm = 0
    while True:  # 2-manifold boundary: check the 2x2x2 block around every grid vertex
        pad = np.pad(occ, 1)
        code = np.zeros((nx + 1, ny + 1, nz + 1), np.int64)
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    code |= pad[dx:dx + nx + 1, dy:dy + ny + 1, dz:dz + nz + 1].astype(np.int64) << (4 * dx + 2 * dy + dz)
        bad = np.argwhere(~_MANIFOLD_OK[code])
        if len(bad) == 0:
            break
        for i, j, k in bad:
            cand = [(i - 1 + dx, j - 1 + dy, k - 1 + dz) for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)]
            cand = [q for q in cand if 0 <= q[0] < nx and 0 <= q[1] < ny and 0 <= q[2] < nz and occ[q]]
            if cand:
                q = min(cand, key=lambda q: corner_min[q])
                occ[q] = False
                removed_nm += 1
        # (the loop re-checks: removals can create new non-manifold blocks)
    lab, nlab = ndimage.label(occ)  # face connectivity (default structure)
    if nlab > 1:
        sizes = np.bincount(lab.ravel())[1:]
        occ = lab == (1 + int(np.argmax(sizes)))
    info = {"h_hex": float(h_hex), "clearance": float(clearance), "candidate_cells": n0, "removed_nonmanifold": removed_nm,
            "components": int(nlab), "core_cells": int(occ.sum())}
    return gx, gy, gz, occ, info


def stl_hex_dominant_mesh(path=None, h: float = 0.003, *, mesh=None, units: str = "m", scale: float = 1.0, rotation=None,
                          center: str | None = "centroid", h_hex: float | None = None, clearance: float = 0.6,
                          minratio: float = 1.5, mindihedral: float = 15.0, curved: bool = False, crease_deg: float = 30.0,
                          coarsen: str | bool = "auto", repair: bool = True) -> ObjectMesh:
    """Hex-dominant :class:`~src.nonlinear.mesher.ObjectMesh`: H20 core on an axis-aligned grid of spacing
    ``h_hex`` (default ``1.5 h``: an H20 cell of edge ``1.5 h`` has about the node density of the TetGen
    T10 mesh with target ``h``), T10 layer down to the STL, hanging-node ties at the interface (module
    docstring). ``clearance`` (default 0.6) is the smallest distance of a core cell corner from the surface
    in units of ``h``. The contact faces are the tri6 faces of the T10 layer."""
    import trimesh

    h_hex = float(1.5 * h if h_hex is None else h_hex)
    surf, rep = load_surface(mesh if mesh is not None else path, units, scale, rotation, center, repair)
    v, f = np.asarray(surf.vertices, float), np.asarray(surf.faces, np.int64)
    v, f, coarsened = _maybe_coarsen(v, f, h, coarsen, crease_deg, rep)
    # quality triangulation of the surface: the boundary of the T10 mesh of the same STL
    n0, t0, _ = tetgen_mesh(v, f, h, minratio, mindihedral)
    fb = t0[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3)
    key = np.sort(fb, axis=1)
    _, first, inv, cnt = np.unique(key, axis=0, return_index=True, return_inverse=True, return_counts=True)
    sf = fb[first[cnt == 1]]  # outward (positive tets, outward local faces)
    used = np.unique(sf)
    remap = -np.ones(len(n0), np.int64)
    remap[used] = np.arange(len(used))
    sv, sf = n0[used], remap[sf]
    # H20 core
    gx, gy, gz, occ, core_info = hex_core(sv, sf, h_hex, clearance * h)
    if not occ.any():
        raise ValueError("no hex cell fits inside the surface with this clearance; use a smaller h_hex or the T10 mesh")
    nx, ny, nz = occ.shape
    gid = lambda i, j, k: (i * (ny + 1) + j) * (nz + 1) + k  # noqa: E731
    I, J, K = np.nonzero(occ)
    from ..geometry.finger import _VTK_FROM_GRID

    corners = np.stack([gid(I + dx, J + dy, K + dz) for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)], axis=1)
    hex8_g = corners[:, _VTK_FROM_GRID]  # grid-vertex ids, VTK order
    from ..fem.elements import H20_FACES

    quads = hex8_g[:, H20_FACES].reshape(-1, 4)
    qk = np.sort(quads, axis=1)
    _, qf, qi, qc = np.unique(qk, axis=0, return_index=True, return_inverse=True, return_counts=True)
    bq = quads[qf[qc == 1]]  # core boundary quads
    gv = np.unique(hex8_g)
    bverts = np.unique(bq)
    GX, GY, GZ = np.meshgrid(gx, gy, gz, indexing="ij")
    GP = np.stack([GX.ravel(), GY.ravel(), GZ.ravel()], axis=1)
    # PLC: surface triangles + the core boundary quads split along the diagonal (0, 2)
    plc_v = np.concatenate([sv, GP[bverts]])
    loc = -np.ones(len(GP), np.int64)
    loc[bverts] = len(sv) + np.arange(len(bverts))
    qtri = np.concatenate([loc[bq[:, [0, 1, 2]]], loc[bq[:, [0, 2, 3]]]])
    plc_f = np.concatenate([sf, qtri])
    holes = GP[corners[:, 0]] + 0.5 * h_hex  # cell centres
    tn, tt, tinfo = tetgen_mesh(plc_v, plc_f, h, minratio, mindihedral, nobisect=True, holes=holes)
    # nodes: TetGen nodes (PLC vertices first), then the interior core grid vertices
    interior = np.setdiff1d(gv, bverts)
    loc[interior] = len(tn) + np.arange(len(interior))
    nodes = np.concatenate([tn, GP[interior]])
    hex8 = loc[hex8_g]
    # every tet must lie outside the core
    cen = nodes[tt].mean(axis=1)
    ci = np.floor((cen - np.array([gx[0], gy[0], gz[0]])) / h_hex).astype(np.int64)
    inb = np.all((ci >= 0) & (ci < np.array(occ.shape)), axis=1)
    in_core = np.zeros(len(tt), bool)
    in_core[inb] = occ[ci[inb, 0], ci[inb, 1], ci[inb, 2]]
    if in_core.any():
        raise RuntimeError(f"{int(in_core.sum())} tets inside the hex core (hole not carved)")
    nodes, tt, hex8, _ = _compact(nodes, tt, hex8)
    fe = build_quadratic_mesh(nodes, hex8, tt, meta={"shape": "stl", "h": float(h), "hex_dominant": True})
    if len(fe.surface_quads):
        raise RuntimeError("an H20 face is on the boundary (the contact code handles tri6 faces only)")
    if fe.n_ties != len(bq):
        raise RuntimeError(f"{fe.n_ties} ties for {len(bq)} interface quads: the interface is not conforming")
    params = {"path": None if mesh is not None else str(path), "h": float(h), "h_hex": h_hex, "units": units,
              "scale": float(scale), "clearance": float(clearance), "curved": bool(curved), "hex_dominant": True}
    meta = {"surface": rep, "core": core_info, "tetgen": tinfo, "tet_quality": tet4_quality(nodes, tt),
            "hex_quality": hex8_quality(nodes, hex8), "interface_quads": int(len(bq))}
    if curved or coarsened:
        hex_nodes = np.unique(fe.hexes)
        meta["curving"] = curve_boundary(fe, surf, crease_deg, smooth=curved, fixed_nodes=hex_nodes)
    om = _object_mesh(fe, params, meta)
    q = hex_dominant_quality(fe)
    if q["min_detJ_ratio"] <= 0.0:
        raise ValueError("hex-dominant mesh has inverted elements")
    om.meta.update(q)
    om.meta["surface_closure_error"] = surface_closure_error(fe)
    if rep.get("volume"):
        om.meta["volume_error_vs_stl"] = float(q["volume"] / rep["volume"] - 1.0)
    om.meta["hex_volume_fraction"] = fe.hex_volume_fraction()
    return om


def hex_dominant_quality(fe: FEMesh) -> dict:
    """Jacobian ratio (min / max over the quadrature points, worst element) of both blocks and the volume."""
    from ..fem.elements import element_type_for

    worst = 1.0
    vol = 0.0
    for c in fe.element_blocks:
        et = element_type_for(c)
        x = fe.nodes[c]
        _, dN = et.evaluate()
        dets = np.stack([np.linalg.det(np.einsum("mni,nj->mij", x, dN[g])) for g in range(dN.shape[0])], axis=1)
        worst = min(worst, float((dets.min(axis=1) / dets.max(axis=1)).min()))
        vol += float((dets * et.quad_weights[None, :]).sum())
    return {"min_detJ_ratio": worst, "volume": vol}
