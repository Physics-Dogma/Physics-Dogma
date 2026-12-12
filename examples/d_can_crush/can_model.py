"""US 355 ml (12 fl oz, 202/211) aluminium beverage can as a quad shell mesh (mid-surface, SI units).

Geometry and thicknesses follow examples/d_can_crush/references.md (Hanafusa 1996 for the dimensions, our own
estimates where that file says E): body outer diameter 66.0 mm, height 122.3 mm, thin wall 0.103 mm, neck
0.18 mm, dome 0.29 mm, lid 0.224 mm. The can is one surface of revolution meshed ring by ring:

    dome (inner arch, from the hole to the standing ring) -> foot (quarter ellipse to the sidewall) -> thin wall
    -> neck taper -> short straight neck -> flat lid (from the neck edge to the hole)

Simplifications, all stated in the README: the central 20 mm of the dome and of the lid are left out (free
edge; the circumferential size there would be far below the element size), no flange / seam / countersink /
tab, the neck taper is a cosine curve between 66 mm and 53 mm, the dome is a smooth arch with the sourced depth
and standing ring diameter. Thickness is piecewise linear along the profile as in the references file.
"""

from __future__ import annotations

import numpy as np

MM = 1e-3

R_BODY = 32.95 * MM          # mid-surface radius of the sidewall (OD 66.0 mm, wall 0.103 mm)
H_CAN = 122.3 * MM
R_RING = 23.85 * MM          # standing ring contact radius (diameter 47.7 mm)
DOME_DEPTH = 10.3 * MM
Z_FOOT_TOP = 10.0 * MM
R_NECK = 26.5 * MM           # neck outer radius at the lid (about 53 mm diameter)
Z_TAPER0 = 104.0 * MM
Z_TAPER1 = 120.0 * MM
R_HOLE = 10.0 * MM           # central hole of dome and lid

T_THIN, T_NECK, T_DOME, T_LID = 0.103 * MM, 0.18 * MM, 0.29 * MM, 0.224 * MM
Z_NECK0 = H_CAN - 21.0 * MM       # thick neck zone starts
Z_TRANS0 = Z_NECK0 - 6.0 * MM     # linear transition thin -> neck


def _arc_resample(pts: np.ndarray, h: float):
    """Resample a polyline at a uniform arc length spacing about h; returns points (n, 2)."""
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    n = max(1, int(round(s[-1] / h)))
    si = np.linspace(0, s[-1], n + 1)
    return np.stack([np.interp(si, s, pts[:, 0]), np.interp(si, s, pts[:, 1])], 1)


def profile(h_ax: float, foot_height: float = Z_FOOT_TOP):
    """Mid-surface profile rows (r, z), element thickness and material id per profile segment (bottom to lid)."""
    fine = 400
    pieces = []  # (points, kind)
    # 1 dome arch r from hole to ring: z = depth (1 - (r/r_ring)^2)^2
    r = np.linspace(R_HOLE, R_RING, fine)
    pieces.append((np.stack([r, DOME_DEPTH * (1 - (r / R_RING) ** 2) ** 2], 1), "dome"))
    # 2 foot: quarter ellipse centred (r_ring, z_foot_top), semi axes (r_body - r_ring, z_foot_top)
    th = np.linspace(0, np.pi / 2, fine)
    a, b = R_BODY - R_RING, foot_height
    pieces.append((np.stack([R_RING + a * np.sin(th), foot_height - b * np.cos(th)], 1), "foot"))
    # 3 sidewall + neck taper + straight neck
    z = np.linspace(foot_height, Z_TAPER0, fine)
    wall = np.stack([np.full(fine, R_BODY), z], 1)
    zt = np.linspace(Z_TAPER0, Z_TAPER1, fine)
    taper = np.stack([R_NECK + (R_BODY - R_NECK) * 0.5 * (1 + np.cos(np.pi * (zt - Z_TAPER0) / (Z_TAPER1 - Z_TAPER0))), zt], 1)
    zs = np.linspace(Z_TAPER1, H_CAN, 40)
    neck = np.stack([np.full(40, R_NECK), zs], 1)
    pieces.append((np.concatenate([wall, taper[1:], neck[1:]]), "wall"))
    # 4 lid: from the neck edge inward to the hole
    r = np.linspace(R_NECK, R_HOLE, fine)
    pieces.append((np.stack([r, np.full(fine, H_CAN)], 1), "lid"))
    rows, thick, mat = [], [], []
    for pts, kind in pieces:
        rs = _arc_resample(pts, h_ax)
        if rows:
            rs = rs[1:]
        mid = 0.5 * (np.vstack([rows[-1:], rs])[:-1] + np.vstack([rows[-1:], rs])[1:]) if rows else 0.5 * (rs[:-1] + rs[1:])
        start = len(rows)
        rows.extend(rs.tolist())
        if start == 0:
            seg_mid = 0.5 * (rs[:-1] + rs[1:])
        else:
            allp = np.vstack([np.array(rows[start - 1:start]), rs])
            seg_mid = 0.5 * (allp[:-1] + allp[1:])
        for k, (rm, zm) in enumerate(seg_mid):
            if kind == "dome":
                t = T_DOME
            elif kind == "foot":
                ang = np.arcsin(np.clip((rm - R_RING) / a, 0, 1))
                t = T_DOME + (T_THIN - T_DOME) * ang / (np.pi / 2)
            elif kind == "wall":
                if zm >= Z_NECK0:
                    t = T_NECK
                elif zm >= Z_TRANS0:
                    t = T_THIN + (T_NECK - T_THIN) * (zm - Z_TRANS0) / (Z_NECK0 - Z_TRANS0)
                else:
                    t = T_THIN
            else:
                t = T_LID
            thick.append(t)
            mat.append(1 if kind == "lid" else 0)
    return np.array(rows), np.array(thick), np.array(mat, np.int32)


def build_can_mesh(h_circ: float = 2.0 * MM, h_ax: float | None = None, foot_height: float = Z_FOOT_TOP):
    """Nodes (N, 3), quads (E, 4), thickness (E), material id (E) (0 body 3004-H19, 1 lid 5182-H19) and the axial
    row index of every element (for diagnostics). ``h_circ``: circumferential size at the body radius."""
    from src.shell.mesh import revolved

    h_ax = h_circ if h_ax is None else h_ax
    n_circ = max(16, int(round(2 * np.pi * R_BODY / h_circ / 4)) * 4)
    rows, t_seg, m_seg = profile(h_ax, foot_height)
    x, q = revolved(rows, n_circ)
    return x, q, np.repeat(t_seg, n_circ), np.repeat(m_seg, n_circ), n_circ, len(rows)


# ----------------------------------------------------------------------------------------------- graded mesh (2026-11-21)
# Optional non-uniform mesh for speed (README "2026-11-21, graded mesh"): 1 x 1 mm where the can yields or folds, coarser
# elements (at most 2 mm) only in a band of rows that stays elastic and nearly linear. Every node of a graded mesh is a node of
# the 1 x 1 mm reference mesh (``build_can_mesh(1 mm, 1 mm)``): the bands are made of every row / every second row and every
# column / every second column of the reference lattice, and the conforming all-quad 2:1 transition (below) only uses lattice
# points too. So the geometry, the imperfection (copied from the reference nodes) and the profile are those of the reference.
# Thickness of an element: the reference row thicknesses (taken at the row mid-surface, as in ``profile``) interpolated
# linearly at the element centroid row coordinate (exact on the constant and linear pieces of the references.md profile);
# material: that of the covered reference rows (a band must not span the body / lid boundary). The default mesh is unchanged.

GRADING_PRESETS = {
    # node rows 33 (z = 12 mm) to 123 (z = 101.8 mm) of the reference lattice: the straight wall between the foot and the neck
    # taper, elastic in the upright push (nonlinear zone: lid, neck and dome only, README 2026-11-12)
    "upright_1x2": [(33, 123, 2, 1)],          # 1 mm around, 2 mm along the axis
    "upright_2x2": [(33, 123, 2, 2)],          # 2 x 2 mm, 2:1 transition strips (rows 33-35 and 121-123)
    # also the lower neck taper up to node row 139 (z = 114.6 mm; the neck yields at row 144, the lid from row 145 is the nonlinear
    # zone): 17,368 elements, below the 17,920 (140 blocks of 128 threads) where the element kernel needed a second wave (README)
    "upright_2x2_taper": [(33, 139, 2, 2)],
    # and the upper foot from node row 25 (r = 31.3 mm, z = 4.3 mm), elastic and linear in the upright push: 16,120 elements
    "upright_2x2_foot_taper": [(25, 139, 2, 2)],
}


def parse_grading(spec):
    """Grading spec: a preset name of ``GRADING_PRESETS`` or bands ``j0:j1:ax:cf[,j0:j1:ax:cf...]`` (node rows j0 < j1 of the
    1 x 1 mm reference lattice, axial step ``ax`` in reference rows (1 or 2), circumferential factor ``cf`` (1 or 2)). Rows not in
    a band are 1 x 1 mm. A band with cf = 2 starts and ends with a 2-row transition strip inside the band."""
    if spec is None or (isinstance(spec, str) and spec.lower() in ("", "none")):
        return None
    if isinstance(spec, str):
        if spec in GRADING_PRESETS:
            return [tuple(b) for b in GRADING_PRESETS[spec]]
        bands = []
        for part in spec.split(","):
            j0, j1, ax, cf = (int(v) for v in part.split(":"))
            bands.append((j0, j1, ax, cf))
        return bands
    return [tuple(int(v) for v in b) for b in spec]


def _transition(n, j, cf, up=True):
    """Conforming all-quad 2:1 transition strip of 2 reference rows (lattice points (i, j)), periodic around the can.
    ``up``: circumferential spacing ``cf`` at row j, ``2 cf`` at row j + 2 (else the mirror image). Per 4 cf columns: 6 quads
    with 3 interior nodes at row j + 1 (corner angles 45 to 135 degrees, all nodes on the reference lattice)."""
    if n % (4 * cf):
        raise ValueError(f"{n} columns cannot take a 2:1 transition from spacing {cf}")
    quads = []
    for i0 in range(0, n, 4 * cf):
        I = lambda k: (i0 + k * cf) % n
        a = [(I(k), j) for k in range(5)]
        p, r, q = (I(1), j + 1), (I(2), j + 1), (I(3), j + 1)
        c0, c1, c2 = (I(0), j + 2), (I(2), j + 2), (I(4), j + 2)
        tpl = [(a[0], a[1], p, c0), (a[1], a[2], r, p), (a[2], a[3], q, r), (a[3], a[4], c2, q), (c0, p, r, c1), (r, q, c2, c1)]
        if not up:   # mirror in j (row j <-> row j + 2) and reverse the corner order to keep the outward normal
            mir = lambda P: (P[0], 2 * j + 2 - P[1])
            tpl = [tuple(mir(P) for P in reversed(t)) for t in tpl]
        quads.extend(tpl)
    return quads


def build_graded_can_mesh(spec, foot_height: float = Z_FOOT_TOP):
    """Graded mesh (see the section comment). Returns nodes (N, 3), quads (E, 4), thickness (E), material (E), and a dict with
    ``ref_node`` (index of every node in the 1 x 1 mm reference mesh), ``n_circ`` (208, of the reference), ``n_rows`` (node rows
    of the reference profile), ``bands`` and ``elem_kind`` (0 fine 1 x 1, 1 coarse band element, 2 transition element)."""
    bands = sorted(parse_grading(spec))
    rows, t_seg, m_seg = profile(1.0 * MM, foot_height)
    n = max(16, int(round(2 * np.pi * R_BODY / (1.0 * MM) / 4)) * 4)
    R = len(rows) - 1                                  # element rows of the reference
    # piecewise description of the rows: (j0, j1, ax, cf)
    pieces, j = [], 0
    for j0, j1, ax, cf in bands:
        if not (0 <= j0 < j1 <= R) or j0 < j or ax not in (1, 2) or cf not in (1, 2):
            raise ValueError(f"bad grading band {(j0, j1, ax, cf)}")
        if j0 > j:
            pieces.append((j, j0, 1, 1))
        pieces.append((j0, j1, ax, cf))
        j = j1
    if j < R:
        pieces.append((j, R, 1, 1))
    cells, kind = [], []
    for k, (j0, j1, ax, cf) in enumerate(pieces):
        cf_lo = pieces[k - 1][3] if k > 0 else cf
        cf_hi = pieces[k + 1][3] if k + 1 < len(pieces) else cf
        a, b = j0, j1
        for nb in (cf_lo, cf_hi):          # the coarser of two neighbouring pieces carries the transition strip
            if nb != cf and not (cf == 2 * nb or nb == 2 * cf):
                raise ValueError("circumferential transitions must be 2:1")
        if cf > cf_lo:
            cells += _transition(n, a, cf_lo, up=True)
            kind += [2] * (len(cells) - len(kind))
            a += 2
        if cf > cf_hi:
            b -= 2
        if (b - a) % ax:
            raise ValueError(f"band {(j0, j1, ax, cf)}: {b - a} rows between the transitions are not a multiple of {ax}")
        for jj in range(a, b, ax):
            for i in range(0, n, cf):
                cells.append(((i, jj), ((i + cf) % n, jj), ((i + cf) % n, jj + ax), (i, jj + ax)))
        kind += [0 if (ax == 1 and cf == 1) else 1] * (len(cells) - len(kind))
        if cf > cf_hi:
            cells += _transition(n, b, cf_hi, up=False)
            kind += [2] * (len(cells) - len(kind))
    from src.shell.mesh import revolved

    x_ref, _ = revolved(rows, n)
    lat = np.array([[jj * n + ii for ii, jj in c] for c in cells], np.int64)
    used = np.unique(lat)
    ren = -np.ones(len(x_ref), np.int64)
    ren[used] = np.arange(len(used))
    q = ren[lat].astype(np.int32)
    jc = np.array([np.mean([P[1] for P in c]) for c in cells])        # centroid row coordinate (node rows)
    t = np.interp(jc, np.arange(R) + 0.5, t_seg)
    jmin = np.array([min(P[1] for P in c) for c in cells])
    jmax = np.array([max(P[1] for P in c) for c in cells])
    mat = m_seg[jmin]
    if np.any(m_seg[np.maximum(jmax - 1, jmin)] != mat):
        raise ValueError("a graded element spans the body / lid boundary")
    info = dict(ref_node=used, n_circ=n, n_rows=len(rows), bands=bands, pieces=pieces, elem_kind=np.array(kind, np.int8))
    return x_ref[used], q, t, mat.astype(np.int32), info


def mesh_quality(x, q):
    """Per element: edge ratio (longest / shortest edge), smallest and largest corner angle [deg], warpage [deg] (angle between
    the normals of the two triangles of the better split) and the largest size jump to an edge neighbour (ratio of sqrt(area))."""
    xe = x[q]
    ed = np.stack([np.linalg.norm(xe[:, (k + 1) % 4] - xe[:, k], axis=1) for k in range(4)], 1)
    ang = []
    for k in range(4):
        u = xe[:, (k + 1) % 4] - xe[:, k]
        v = xe[:, (k + 3) % 4] - xe[:, k]
        ang.append(np.degrees(np.arccos(np.clip(np.sum(u * v, 1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)), -1, 1))))
    ang = np.stack(ang, 1)

    def tri_n(a, b, c):
        nn = np.cross(b - a, c - a)
        return nn / np.linalg.norm(nn, axis=1, keepdims=True)

    w1 = np.arccos(np.clip(np.sum(tri_n(xe[:, 0], xe[:, 1], xe[:, 2]) * tri_n(xe[:, 0], xe[:, 2], xe[:, 3]), 1), -1, 1))
    w2 = np.arccos(np.clip(np.sum(tri_n(xe[:, 1], xe[:, 2], xe[:, 3]) * tri_n(xe[:, 1], xe[:, 3], xe[:, 0]), 1), -1, 1))
    warp = np.degrees(np.minimum(w1, w2))
    area = 0.5 * np.linalg.norm(np.cross(xe[:, 2] - xe[:, 0], xe[:, 3] - xe[:, 1]), axis=1)
    sz = np.sqrt(area)
    edges = {}
    for e, qq in enumerate(q):
        for k in range(4):
            key = tuple(sorted((int(qq[k]), int(qq[(k + 1) % 4]))))
            edges.setdefault(key, []).append(e)
    jump = np.ones(len(q))
    for es in edges.values():
        if len(es) == 2:
            r = max(sz[es[0]], sz[es[1]]) / min(sz[es[0]], sz[es[1]])
            jump[es[0]] = max(jump[es[0]], r)
            jump[es[1]] = max(jump[es[1]], r)
    bad = [k for k, es in edges.items() if len(es) > 2]
    free = sum(1 for es in edges.values() if len(es) == 1)
    return dict(edge_ratio=ed.max(1) / ed.min(1), angle_min=ang.min(1), angle_max=ang.max(1), warp_deg=warp, size_jump=jump,
                edge_len_max=ed.max(1), area=area, nonmanifold_edges=len(bad), free_edges=free)
