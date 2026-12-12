"""Iso-surface of a scalar field on a uniform grid (marching cubes) and the free-surface water of the
renderer (:class:`FluidSurface`).

:func:`marching_cubes` extracts the ``level`` iso-surface of a 3-D array (e.g. the LBM fill fraction
at 0.5) as a shared-vertex triangle mesh with smooth normals (the normalised field gradient at each
vertex, pointing from the inside, values above ``level``, to the outside). It uses
``skimage.measure.marching_cubes`` when scikit-image is installed and otherwise our own
implementation: a small Numba kernel (three passes over the grid, parallel over x-slabs) or, without Numba, the same
algorithm vectorised in NumPy (same mesh, slower: about 35 ms for a free surface in a 128³ field).

The case table of our implementation is generated here rather than typed in: per cube configuration,
every cube face contributes one segment per maximal run of inside corners (walking the face
counter-clockwise seen from outside, from the edge entering the run to the edge leaving it), the
segments are chained into closed loops and each loop is fanned into triangles. A face's segments
depend only on its four corner values (on the ambiguous face with two diagonal inside corners, the
inside corners are kept apart), so neighbouring cells agree on their shared face and the surface is
closed and consistently oriented: the triangles' right-hand normals point outward.

Display-only refinement before marching cubes (:class:`FluidSurface` ``solid`` / ``smooth`` /
``upsample``): :func:`extend_into_solid` (wall cells take the fill of the liquid touching them),
:func:`smooth121` and :func:`refine2` (quadratic B-spline subdivision, a smooth field on a grid twice
as fine), so the surface of a coarse lattice is drawn smooth and meets the container walls.

Grid convention: ``field[i, j, k]`` is the value at ``origin + (i, j, k) * spacing`` (e.g. the cell
centres of an LBM lattice); ``closed=True`` pads the field with an outside layer, so a body of water
touching the domain walls is closed there too (its side walls lie half a cell beyond the outer
samples, on the domain boundary of a cell-centred field).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

try:
    from numba import njit, prange

    HAVE_NUMBA = True
except ImportError:  # pragma: no cover - the NumPy path is used
    HAVE_NUMBA = False
    prange = range

    def njit(*args, **kwargs):
        return (lambda f: f) if not args or not callable(args[0]) else args[0]

# corner c of a cell at offset (c & 1, c >> 1 & 1, c >> 2 & 1); edge e joins corners _EDGES[e]
_CORNERS = np.array([[(c >> a) & 1 for a in range(3)] for c in range(8)], np.int64)
_EDGES = [(a, a | (1 << ax)) for ax in range(3) for a in range(8) if not (a >> ax) & 1]
_EDGE_AXIS = np.array([next(ax for ax in range(3) if (a ^ b) == 1 << ax) for a, b in _EDGES], np.int64)
_EDGE_ORIGIN = np.array([_CORNERS[a] for a, _ in _EDGES], np.int64)  # cell offset of the edge's first corner


def _faces() -> list[list[int]]:
    """The 6 cube faces as corner lists, counter-clockwise seen from outside."""
    out = []
    for ax in range(3):
        for side in (0, 1):
            a1, a2 = ((ax + 1) % 3, (ax + 2) % 3) if side else ((ax + 2) % 3, (ax + 1) % 3)
            quad = []
            for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
                bits = {ax: side, a1: u, a2: v}
                quad.append(sum(bits[d] << d for d in range(3)))
            out.append(quad)
    return out


def _fan(loop: list[int], edge_faces: list[set]) -> list[tuple[int, int, int]]:
    """Fan triangulation of a loop of cube edges, from the first apex whose fan has no triangle lying
    in a cube face (such a triangle would coincide with the neighbour cell's, a zero-volume fin)."""
    n = len(loop)
    for s in range(n):
        lp = loop[s:] + loop[:s]
        tris = [(lp[0], lp[i], lp[i + 1]) for i in range(1, n - 1)]
        if not any(edge_faces[a] & edge_faces[b] & edge_faces[c] for a, b, c in tris):
            return tris
    return [(loop[0], loop[i], loop[i + 1]) for i in range(1, n - 1)]


@lru_cache(maxsize=1)
def case_table() -> tuple[np.ndarray, np.ndarray]:
    """(T, n): ``T[case, t]`` the 3 cube edges of triangle ``t`` of configuration ``case`` (bit ``c``
    set = corner ``c`` inside), ``-1`` padded; ``n[case]`` its triangle count."""
    edge_of = {frozenset(e): k for k, e in enumerate(_EDGES)}
    faces = _faces()
    edge_faces = [{f for f, q in enumerate(faces) if a in q and b in q} for a, b in _EDGES]
    tris_all = []
    for case in range(256):
        inside = [(case >> c) & 1 for c in range(8)]
        nxt: dict[int, int] = {}
        for quad in faces:
            fl = [inside[c] for c in quad]
            if all(fl) or not any(fl):
                continue
            for s in range(4):  # a run of inside corners starts at s
                if fl[s] and not fl[s - 1]:
                    e = s
                    while fl[(e + 1) % 4]:
                        e = (e + 1) % 4
                    enter = edge_of[frozenset((quad[s - 1], quad[s]))]
                    leave = edge_of[frozenset((quad[e], quad[(e + 1) % 4]))]
                    nxt[enter] = leave
        tris, seen = [], set()
        for start in sorted(nxt):
            if start in seen:
                continue
            loop, e = [], start
            while e not in seen:
                seen.add(e)
                loop.append(e)
                e = nxt[e]
            tris += _fan(loop, edge_faces)
        tris_all.append(tris)
    m = max(len(t) for t in tris_all)
    T = np.full((256, m, 3), -1, np.int64)
    n = np.zeros(256, np.int64)
    for c, tris in enumerate(tris_all):
        n[c] = len(tris)
        if tris:
            T[c, :len(tris)] = tris
    return T, n


@lru_cache(maxsize=1)
def _skimage():
    try:
        from skimage.measure import marching_cubes as mc
    except ImportError:
        return None
    return mc


def _spacing3(spacing) -> np.ndarray:
    s = np.broadcast_to(np.asarray(spacing, float), (3,)).astype(float)
    if np.any(s <= 0.0):
        raise ValueError(f"spacing must be positive, got {spacing}")
    return s


def _gradient_at(f: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Central-difference gradient (grid units) of ``f`` at the integer grid points ``P`` (M, 3),
    one-sided at the array border."""
    g = np.empty(P.shape, np.float32)
    shape = f.shape
    for a in range(3):
        lo, hi = P.copy(), P.copy()
        lo[:, a] = np.maximum(P[:, a] - 1, 0)
        hi[:, a] = np.minimum(P[:, a] + 1, shape[a] - 1)
        d = (hi[:, a] - lo[:, a]).astype(np.float32)
        g[:, a] = (f[hi[:, 0], hi[:, 1], hi[:, 2]] - f[lo[:, 0], lo[:, 1], lo[:, 2]]) / np.maximum(d, 1.0)
    return g


def _topology_numpy(f: np.ndarray, level: float):
    """Crossed grid edges and triangles of the ``level`` iso-surface of ``f``: ``(A, AX, F)`` with
    ``A`` (M, 3) the first grid point and ``AX`` (M,) the axis of the edge holding vertex ``m``, and
    ``F`` (K, 3) vertex indices (vectorised NumPy)."""
    nx, ny, nz = f.shape
    b = f > level
    vmaps, starts, axes = [], [], []
    count = 0
    for ax in range(3):
        sl_a = tuple(slice(0, n - 1) if d == ax else slice(None) for d, n in enumerate(f.shape))
        sl_b = tuple(slice(1, n) if d == ax else slice(None) for d, n in enumerate(f.shape))
        X = b[sl_a] != b[sl_b]
        ids = np.flatnonzero(X)
        vm = np.full(X.shape, -1, np.int32)
        vm.reshape(-1)[ids] = np.arange(count, count + len(ids), dtype=np.int32)
        count += len(ids)
        vmaps.append(vm)
        starts.append(np.stack(np.unravel_index(ids, X.shape), axis=1))
        axes.append(np.full(len(ids), ax, np.int8))
    A = np.concatenate(starts).astype(np.int64)
    AX = np.concatenate(axes)
    if count == 0:
        return A, AX, np.zeros((0, 3), np.int64)
    cs = (nx - 1, ny - 1, nz - 1)
    idx = np.zeros(cs, np.uint8)
    for c in range(8):
        ox, oy, oz = _CORNERS[c]
        idx |= (b[ox:ox + cs[0], oy:oy + cs[1], oz:oz + cs[2]].astype(np.uint8) << np.uint8(c))
    cells = np.flatnonzero((idx != 0) & (idx != 255))
    case = idx.reshape(-1)[cells].astype(np.int64)
    C = np.stack(np.unravel_index(cells, cs), axis=1)
    E12 = np.full((len(cells), 12), -1, np.int64)
    for e in range(12):
        P = C + _EDGE_ORIGIN[e]
        vm = vmaps[_EDGE_AXIS[e]]
        ok = (P[:, 0] < vm.shape[0]) & (P[:, 1] < vm.shape[1]) & (P[:, 2] < vm.shape[2])
        E12[ok, e] = vm[P[ok, 0], P[ok, 1], P[ok, 2]]
    T, ntri = case_table()
    k = ntri[case]
    rep = np.repeat(np.arange(len(cells)), k)
    slot = np.arange(len(rep)) - np.repeat(np.cumsum(k) - k, k)
    tri_edges = T[case[rep], slot]  # (K, 3) cube edges
    return A, AX, np.take_along_axis(E12[rep], tri_edges, axis=1)


@njit(cache=True, parallel=True)
def _topology_kernel(f, level, T, ntri, eax, eorg):  # pragma: no cover - compiled
    """Three passes, each parallel over x-slabs: count crossed edges and triangles per slab (and keep
    the cell cases), number the vertices slab by slab, emit the triangles. Output order is the one
    of a serial sweep (slabs in order), so it does not depend on the thread count."""
    nx, ny, nz = f.shape
    cases = np.empty((max(nx - 1, 0), ny - 1, nz - 1), np.uint8)
    ne = np.zeros(nx, np.int64)
    nt = np.zeros(nx, np.int64)
    for i in prange(nx):
        m = 0
        for j in range(ny):
            for k in range(nz):
                a = f[i, j, k] > level
                if i + 1 < nx and (f[i + 1, j, k] > level) != a:
                    m += 1
                if j + 1 < ny and (f[i, j + 1, k] > level) != a:
                    m += 1
                if k + 1 < nz and (f[i, j, k + 1] > level) != a:
                    m += 1
        ne[i] = m
        if i + 1 < nx:
            q = 0
            for j in range(ny - 1):
                for k in range(nz - 1):
                    c = 0
                    for b in range(8):
                        if f[i + (b & 1), j + ((b >> 1) & 1), k + ((b >> 2) & 1)] > level:
                            c |= 1 << b
                    cases[i, j, k] = c
                    q += ntri[c]
            nt[i] = q
    oe = np.zeros(nx + 1, np.int64)
    ot = np.zeros(nx + 1, np.int64)
    for i in range(nx):
        oe[i + 1] = oe[i] + ne[i]
        ot[i + 1] = ot[i] + nt[i]
    vid = np.empty((nx, ny, nz, 3), np.int32)  # written for crossed edges only, read only for those
    A = np.empty((oe[nx], 3), np.int32)
    AX = np.empty(oe[nx], np.int8)
    for i in prange(nx):
        m = oe[i]
        for j in range(ny):
            for k in range(nz):
                a = f[i, j, k] > level
                if i + 1 < nx and (f[i + 1, j, k] > level) != a:
                    vid[i, j, k, 0] = m
                    A[m, 0], A[m, 1], A[m, 2], AX[m] = i, j, k, 0
                    m += 1
                if j + 1 < ny and (f[i, j + 1, k] > level) != a:
                    vid[i, j, k, 1] = m
                    A[m, 0], A[m, 1], A[m, 2], AX[m] = i, j, k, 1
                    m += 1
                if k + 1 < nz and (f[i, j, k + 1] > level) != a:
                    vid[i, j, k, 2] = m
                    A[m, 0], A[m, 1], A[m, 2], AX[m] = i, j, k, 2
                    m += 1
    F = np.empty((ot[nx], 3), np.int64)
    for i in prange(nx - 1):
        t = ot[i]
        for j in range(ny - 1):
            for k in range(nz - 1):
                c = cases[i, j, k]
                for s in range(ntri[c]):
                    for v in range(3):
                        e = T[c, s, v]
                        F[t, v] = vid[i + eorg[e, 0], j + eorg[e, 1], k + eorg[e, 2], eax[e]]
                    t += 1
    return A, AX, F


@njit(cache=True)
def _grad(f, i, j, k, a):  # pragma: no cover - compiled
    n = f.shape[a]
    p = (i, j, k)[a]
    lo, hi = max(p - 1, 0), min(p + 1, n - 1)
    if a == 0:
        d = f[hi, j, k] - f[lo, j, k]
    elif a == 1:
        d = f[i, hi, k] - f[i, lo, k]
    else:
        d = f[i, j, hi] - f[i, j, lo]
    return d / max(hi - lo, 1)


@njit(cache=True)
def _vertex_kernel(f, level, A, AX, values, has_values):  # pragma: no cover - compiled
    m = A.shape[0]
    V = np.empty((m, 3), np.float32)
    N = np.empty((m, 3), np.float32)
    val = np.empty(m if has_values else 0, np.float32)
    for v in range(m):
        i, j, k, ax = A[v, 0], A[v, 1], A[v, 2], AX[v]
        i2, j2, k2 = i + (ax == 0), j + (ax == 1), k + (ax == 2)
        fa, fb = f[i, j, k], f[i2, j2, k2]
        t = (level - fa) / (fb - fa)
        V[v, 0], V[v, 1], V[v, 2] = i + t * (ax == 0), j + t * (ax == 1), k + t * (ax == 2)
        for a in range(3):
            N[v, a] = -((1.0 - t) * _grad(f, i, j, k, a) + t * _grad(f, i2, j2, k2, a))
        if has_values:
            val[v] = (1.0 - t) * values[i, j, k] + t * values[i2, j2, k2]
    return V, N, val


def _topology_numba(f: np.ndarray, level: float):
    T, ntri = case_table()
    A, AX, F = _topology_kernel(np.ascontiguousarray(f, np.float32), np.float32(level), T, ntri, _EDGE_AXIS,
                                _EDGE_ORIGIN)
    return A.astype(np.int64), AX, F


def _mc_grid(f: np.ndarray, level: float, values: np.ndarray | None, method: str):
    """Vertices (grid units), triangles, outward normals (grid units, not normalised) and interpolated
    ``values`` of the ``level`` iso-surface of ``f`` (see the module docstring)."""
    if method == "numba":
        f = np.ascontiguousarray(f, np.float32)
        A, AX, F = _topology_numba(f, level)
        has = values is not None
        vals = np.ascontiguousarray(values, np.float32) if has else np.zeros((1, 1, 1), np.float32)
        V, N, val = _vertex_kernel(f, np.float32(level), A, AX, vals, has)
        return V, F, N, (val if has else None)
    A, AX, F = _topology_numpy(f, level)
    shift = np.eye(3, dtype=np.int64)
    B = A + shift[AX.astype(np.int64)]
    fa = f[A[:, 0], A[:, 1], A[:, 2]]
    fb = f[B[:, 0], B[:, 1], B[:, 2]]
    t = ((level - fa) / (fb - fa)).astype(np.float32)[:, None]
    V = A.astype(np.float32) + t * shift[AX.astype(np.int64)].astype(np.float32)
    N = -((1.0 - t) * _gradient_at(f, A) + t * _gradient_at(f, B))
    val = None
    if values is not None:
        val = ((1.0 - t[:, 0]) * values[A[:, 0], A[:, 1], A[:, 2]]
               + t[:, 0] * values[B[:, 0], B[:, 1], B[:, 2]]).astype(np.float32)
    return V, F, N, val


def marching_cubes(field: np.ndarray, level: float = 0.5, *, spacing=1.0, origin=(0.0, 0.0, 0.0),
                   values: np.ndarray | None = None, closed: bool = False, method: str = "auto"):
    """Iso-surface ``field == level`` of a 3-D array as a triangle mesh.

    Returns ``(V, F, N, val)``: vertices (M, 3) float32 in world units (``origin + index *
    spacing``), triangles (K, 3) int64, unit vertex normals (M, 3) float32 pointing from the inside
    (``field > level``) to the outside, and ``values`` (same shape as ``field``) interpolated to the
    vertices (``None`` without ``values``). ``closed``: treat everything beyond the array as outside
    (padded with ``min(field.min(), 2 level - 1)``, i.e. 0 for a fill fraction at 0.5, so the wall of a
    full boundary cell lies half a cell beyond its sample), so the surface is closed at the array
    border. ``method``: ``"auto"`` (scikit-image if installed,
    else our Numba kernel, else NumPy), ``"skimage"``, ``"numba"`` or ``"numpy"`` (the last two give
    the same mesh)."""
    f = np.asarray(field, np.float32)
    if f.ndim != 3:
        raise ValueError(f"field must be 3-D, got shape {f.shape}")
    sp = _spacing3(spacing)
    org = np.asarray(origin, float).reshape(3)
    val = None if values is None else np.asarray(values, np.float32)
    if val is not None and val.shape != f.shape:
        raise ValueError(f"values shape {val.shape} != field shape {f.shape}")
    if closed:
        # outside value: 0 for a fill fraction at 0.5 (a full boundary cell closes half a cell out)
        out = min(2.0 * float(level) - 1.0, float(np.min(f)) if f.size else 0.0)
        if out >= level:
            out = float(level) - 1.0
        f = np.pad(f, 1, constant_values=out)
        if val is not None:
            val = np.pad(val, 1, mode="edge")
        org = org - sp
    if min(f.shape) < 2:
        return (np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int64), np.zeros((0, 3), np.float32),
                None if val is None else np.zeros(0, np.float32))
    if method not in ("auto", "skimage", "numba", "numpy"):
        raise ValueError(f"method must be auto / skimage / numba / numpy, got {method!r}")
    if method == "numba" and not HAVE_NUMBA:
        raise ImportError("numba is not installed")
    mc = _skimage() if method in ("auto", "skimage") else None
    if method == "skimage" and mc is None:
        raise ImportError("scikit-image is not installed")
    if mc is not None and np.any(f > level) and np.any(f <= level):
        Vg, F, _, _ = mc(f, level=float(level), allow_degenerate=False)
        Vg = Vg.astype(np.float32)
        F = F[:, [0, 2, 1]].astype(np.int64)  # skimage winds toward the low values: flip to outward
        P0 = np.clip(np.floor(Vg).astype(np.int64), 0, np.array(f.shape) - 1)
        P1 = np.minimum(P0 + 1, np.array(f.shape) - 1)
        w = Vg - P0
        G = np.zeros_like(Vg)
        for c in range(8):  # trilinear blend of the corner gradients
            o = _CORNERS[c]
            P = np.where(o[None, :] == 1, P1, P0)
            wc = np.prod(np.where(o[None, :] == 1, w, 1.0 - w), axis=1)[:, None]
            G += wc * _gradient_at(f, P)
        N = -G
        vv = None
        if val is not None:
            vv = np.zeros(len(Vg), np.float32)
            for c in range(8):
                o = _CORNERS[c]
                P = np.where(o[None, :] == 1, P1, P0)
                wc = np.prod(np.where(o[None, :] == 1, w, 1.0 - w), axis=1)
                vv += wc * val[P[:, 0], P[:, 1], P[:, 2]]
    else:
        own = method if method in ("numba", "numpy") else ("numba" if HAVE_NUMBA else "numpy")
        Vg, F, N, vv = _mc_grid(f, float(level), val, own)
    # world units: positions scale with the spacing, gradients with its inverse
    V = (org[None, :] + Vg * sp[None, :]).astype(np.float32)
    N = N / sp[None, :].astype(np.float32)
    ln = np.linalg.norm(N, axis=1, keepdims=True)
    bad = ln[:, 0] < 1e-20
    N = N / np.maximum(ln, 1e-20)
    if np.any(bad):  # flat gradient (rare): area-weighted face normals instead
        from .meshes import vertex_normals

        N[bad] = vertex_normals(V, F)[bad]
    return V, F, N.astype(np.float32), vv


def mesh_volume(V: np.ndarray, F: np.ndarray) -> float:
    """Signed volume enclosed by a closed, outward-oriented triangle mesh (divergence theorem)."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64).reshape(-1, 3)
    if len(F) == 0:
        return 0.0
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


# ------------------------------------------------------------------ display-only field refinement
def smooth121(a: np.ndarray) -> np.ndarray:
    """``[1, 2, 1] / 4`` filter along each axis of ``a`` (edge values repeated)."""
    out = np.asarray(a, np.float32)
    for ax in range(out.ndim):
        n = out.shape[ax]
        if n < 2:
            continue
        lo = np.take(out, np.r_[0, np.arange(n - 1)], axis=ax)
        hi = np.take(out, np.r_[np.arange(1, n), n - 1], axis=ax)
        out = 0.25 * (lo + hi) + 0.5 * out
    return out


def extend_into_solid(f: np.ndarray, solid: np.ndarray) -> np.ndarray:
    """``f`` with each ``solid`` cell set to the mean of its non-solid face neighbours (0 without
    any): a wall takes the fill of the liquid touching it, one cell deep, so smoothing and
    upsampling do not pull the drawn surface away from the wall, while the far side of a wall two or
    more cells thick stays empty (no water drawn through it). Wall cells without an open neighbour
    (box corners) then take the mean of the wall cells set so, so the water keeps its corners. Numba
    kernel when available, else NumPy (:func:`_extend_numpy`, the reference; same result)."""
    f = np.ascontiguousarray(f, np.float32)
    solid = np.ascontiguousarray(solid, bool)
    if f.ndim != 3 or not solid.any():
        return f
    if HAVE_NUMBA:
        return _extend_kernel(f, solid)
    return _extend_numpy(f, solid)


def _extend_numpy(f: np.ndarray, solid: np.ndarray) -> np.ndarray:
    f = np.asarray(f, np.float32)
    solid = np.asarray(solid, bool)

    def gather(val, w):
        acc = np.zeros_like(f)
        cnt = np.zeros_like(f)
        for ax in range(3):
            for sh in (1, -1):
                sl_dst = [slice(None)] * 3
                sl_src = [slice(None)] * 3
                sl_dst[ax] = slice(1, None) if sh == 1 else slice(None, -1)
                sl_src[ax] = slice(None, -1) if sh == 1 else slice(1, None)
                acc[tuple(sl_dst)] += val[tuple(sl_src)]
                cnt[tuple(sl_dst)] += w[tuple(sl_src)]
        return acc, cnt

    w = (~solid).astype(np.float32)
    acc, cnt = gather(np.where(solid, 0.0, f).astype(np.float32), w)
    out = f.copy()
    out[solid] = acc[solid] / np.maximum(cnt[solid], 1.0)
    # wall cells with no open neighbour (box corners): the mean of the wall cells set above, so the
    # water keeps its corner where two walls meet
    inner = solid & (cnt == 0)
    if inner.any():
        w2 = (solid & (cnt > 0)).astype(np.float32)
        acc2, cnt2 = gather(out * w2, w2)
        out[inner] = acc2[inner] / np.maximum(cnt2[inner], 1.0)
    return out


def refine2(f: np.ndarray) -> np.ndarray:
    """One step of quadratic B-spline subdivision along each axis (Chaikin): ``n`` samples at
    ``i`` become ``2 n`` samples at ``i -+ 1/4`` (weights 3/4 and 1/4 of the two nearest, edge
    values repeated). The limit is a smooth (C1) field, so the iso-surface of the refined field has
    no cell-scale facets. Grid of the result: origin ``- spacing / 4``, spacing ``/ 2``. Numba
    kernel for 3-D fields when available, else NumPy (:func:`_refine_numpy`; same values to
    float32 round-off)."""
    f = np.ascontiguousarray(f, np.float32)
    if HAVE_NUMBA and f.ndim == 3 and min(f.shape) > 0:
        return _refine_kernel(f)
    return _refine_numpy(f)


@njit(cache=True, parallel=True)
def _extend_kernel(f, solid):  # pragma: no cover - compiled
    nx, ny, nz = f.shape
    out = f.copy()
    cnt = np.zeros(f.shape, np.int8)
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                if not solid[i, j, k]:
                    continue
                a = 0.0
                c = 0
                for d in range(6):
                    ax = d >> 1
                    sh = 1 if d & 1 else -1
                    p, q, r = i + sh * (ax == 0), j + sh * (ax == 1), k + sh * (ax == 2)
                    if 0 <= p < nx and 0 <= q < ny and 0 <= r < nz and not solid[p, q, r]:
                        a += f[p, q, r]
                        c += 1
                cnt[i, j, k] = c
                out[i, j, k] = a / c if c > 0 else 0.0
    res = out.copy()
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                if not solid[i, j, k] or cnt[i, j, k] > 0:
                    continue
                a = 0.0
                c = 0
                for d in range(6):
                    ax = d >> 1
                    sh = 1 if d & 1 else -1
                    p, q, r = i + sh * (ax == 0), j + sh * (ax == 1), k + sh * (ax == 2)
                    if 0 <= p < nx and 0 <= q < ny and 0 <= r < nz and solid[p, q, r] and cnt[p, q, r] > 0:
                        a += out[p, q, r]
                        c += 1
                res[i, j, k] = a / c if c > 0 else 0.0
    return res


@njit(cache=True, parallel=True)
def _refine_kernel(f):  # pragma: no cover - compiled
    nx, ny, nz = f.shape
    out = np.empty((2 * nx, 2 * ny, 2 * nz), np.float32)
    for I in prange(2 * nx):
        i0 = I >> 1
        i1 = max(i0 - 1, 0) if (I & 1) == 0 else min(i0 + 1, nx - 1)
        for J in range(2 * ny):
            j0 = J >> 1
            j1 = max(j0 - 1, 0) if (J & 1) == 0 else min(j0 + 1, ny - 1)
            for K in range(2 * nz):
                k0 = K >> 1
                k1 = max(k0 - 1, 0) if (K & 1) == 0 else min(k0 + 1, nz - 1)
                a0 = 0.75 * f[i0, j0, k0] + 0.25 * f[i0, j0, k1]
                a1 = 0.75 * f[i0, j1, k0] + 0.25 * f[i0, j1, k1]
                b0 = 0.75 * f[i1, j0, k0] + 0.25 * f[i1, j0, k1]
                b1 = 0.75 * f[i1, j1, k0] + 0.25 * f[i1, j1, k1]
                out[I, J, K] = 0.75 * (0.75 * a0 + 0.25 * a1) + 0.25 * (0.75 * b0 + 0.25 * b1)
    return out


def _refine_numpy(f: np.ndarray) -> np.ndarray:
    out = np.asarray(f, np.float32)
    for ax in range(out.ndim):
        n = out.shape[ax]
        prev = np.take(out, np.r_[0, np.arange(n - 1)], axis=ax)
        nxt = np.take(out, np.r_[np.arange(1, n), n - 1], axis=ax)
        a = 0.25 * prev + 0.75 * out  # at i - 1/4
        b = 0.75 * out + 0.25 * nxt   # at i + 1/4
        shape = list(out.shape)
        shape[ax] = 2 * n
        r = np.empty(shape, np.float32)
        sl = [slice(None)] * out.ndim
        sl[ax] = slice(0, None, 2)
        r[tuple(sl)] = a
        sl[ax] = slice(1, None, 2)
        r[tuple(sl)] = b
        out = r
    return out


def liquid_box(f: np.ndarray, threshold: float, margin: int) -> tuple[slice, slice, slice] | None:
    """Index box of the samples of ``f`` above ``threshold``, grown by ``margin`` (clipped to the
    array); ``None`` when there are none."""
    m = f > threshold
    if not m.any():
        return None
    out = []
    for ax in range(3):
        a = np.flatnonzero(m.any(axis=tuple(k for k in range(3) if k != ax)))
        out.append(slice(max(int(a[0]) - margin, 0), min(int(a[-1]) + margin + 1, f.shape[ax])))
    return tuple(out)


WATER_RGB = (0.20, 0.50, 0.85)        # the tinted (default) look
WATER_CLEAR_RGB = (0.64, 0.82, 0.90)  # the clear-water look: Taichi's stand-in colour, droplets
WATER_ABSORPTION = (14.0, 5.0, 3.5)   # [1/m] Beer-Lambert absorption of the drawn water (red most: a pale blue-green tint)


@dataclass
class FluidSurface:
    """A free-surface liquid in one frame: the ``level`` iso-surface of a fill-fraction field on a
    uniform grid (e.g. LBM, 0 gas … 1 liquid), drawn as a shaded, by default translucent, water
    surface (marching cubes at :meth:`PandaSceneRenderer.set_frame
    <src.rendering.scene_renderer.PandaSceneRenderer.set_frame>`).

    ``fill`` (nx, ny, nz): ``fill[i, j, k]`` at ``origin + (i, j, k) * spacing`` [m] in the grid frame,
    which ``pose = (R, t)`` places in the world (``x_world = R x + t``; default: the world frame).
    ``speed``: optional (nx, ny, nz) speed or (nx, ny, nz, 3) velocity [m/s]; in figure styles the
    surface is coloured by it with ``colormap`` from 0 to ``speed_max`` (camera frames: ``rgb``).
    ``opacity``: 1 opaque (casts shadows, colour ``rgb``), below 1 see-through. ``look`` of the
    see-through surface: ``"tint"`` (default; one blended layer of ``rgb`` or the speed colours with a
    Fresnel term, no shadow; Taichi: 50 % screen door; also the glass containers) or ``"water"``
    (OpenGL: clear water that refracts the scene behind it, tinted by Beer-Lambert ``absorption``
    [1/m] over the path through the liquid, ray-marched in the fill field, with a Fresnel reflection
    of the sky and specular highlights; Taichi: ``rgb`` with the screen door). ``closed``: close the surface at the grid border (water touching
    the tank walls).

    Display-only refinement of the field before marching cubes (the liquid volume and the field
    itself are unchanged): ``solid`` (nx, ny, nz) wall cells take the fill of the liquid touching
    them (:func:`extend_into_solid`, the surface meets the wall and does not leak through it),
    ``smooth`` passes of the ``[1 2 1] / 4`` filter, then ``upsample`` (1, 2 or 4) by quadratic
    B-spline subdivision (:func:`refine2`): a smooth surface on a finer grid. Only the box around
    the liquid is processed.

    ``mesh``: an already extracted ``(V, F, N)`` (or ``(V, F)``) used instead of ``fill`` (e.g. from
    the fluid engine), ``mesh_speed`` its per-vertex speed. ``name``: shown by
    :func:`~src.rendering.material_rows.fluid_rows`."""

    fill: np.ndarray | None = None
    origin: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0)
    spacing: float | tuple[float, float, float] = 1e-3
    level: float = 0.5
    speed: np.ndarray | None = None
    speed_max: float = 1.0
    colormap: str = "coolwarm"
    rgb: tuple[float, float, float] = WATER_RGB
    opacity: float = 0.55
    closed: bool = True
    specular: float = 0.9
    shininess: float = 96.0
    mesh: tuple | None = None
    mesh_speed: np.ndarray | None = None
    name: str = "Water"
    look: str = "tint"
    absorption: tuple[float, float, float] = WATER_ABSORPTION
    solid: np.ndarray | None = None
    smooth: int = 0
    upsample: int = 1
    pose: tuple | None = None

    def __post_init__(self) -> None:
        if self.fill is None and self.mesh is None:
            raise ValueError("FluidSurface needs a fill field or a mesh")
        if self.look not in ("water", "tint"):
            raise ValueError(f"look must be 'water' or 'tint', got {self.look!r}")
        if self.upsample not in (1, 2, 4):
            raise ValueError(f"upsample must be 1, 2 or 4, got {self.upsample}")
        self._mesh_cache = None
        self._absorb_cache = None

    @property
    def cell_volume(self) -> float:
        return float(np.prod(_spacing3(self.spacing)))

    @property
    def volume(self) -> float:
        """Liquid volume [m³] from the field: sum of the fill fractions times the cell volume
        (``nan`` for a mesh-only surface; then see :meth:`mesh_volume`)."""
        if self.fill is None:
            return float("nan")
        return float(np.sum(self.fill, dtype=np.float64)) * self.cell_volume

    def _refined(self, s):
        """Field, values, origin and spacing to extract the surface from (see the class docstring)."""
        f = np.asarray(self.fill, np.float32)
        org = np.asarray(self.origin, float).reshape(3)
        sp = _spacing3(self.spacing)
        if not (self.solid is not None or self.smooth or self.upsample > 1):
            return f, s, org, sp
        box = liquid_box(f, 1e-3, 2 + int(self.smooth))
        if box is None:
            return f[:1, :1, :1] * 0.0, None if s is None else s[:1, :1, :1], org, sp
        f = f[box]
        s = None if s is None else s[box]
        org = org + sp * np.array([b.start for b in box], float)
        if self.solid is not None:
            f = extend_into_solid(f, np.asarray(self.solid, bool)[box])
        for _ in range(int(self.smooth)):
            f = smooth121(f)
        k = int(self.upsample)
        while k > 1:
            f = refine2(f)
            if s is not None:
                s = refine2(s)
            org = org - 0.25 * sp
            sp = 0.5 * sp
            k //= 2
        return f, s, org, sp

    def surface(self):
        """``(V, F, N, speed)`` of the iso-surface in the world frame (cached; speed ``None``
        without ``speed``)."""
        if self._mesh_cache is not None:
            return self._mesh_cache
        if self.mesh is not None:
            V = np.asarray(self.mesh[0], np.float32).reshape(-1, 3)
            F = np.asarray(self.mesh[1], np.int64).reshape(-1, 3)
            if len(self.mesh) > 2 and self.mesh[2] is not None:
                N = np.asarray(self.mesh[2], np.float32).reshape(-1, 3)
            else:
                from .meshes import vertex_normals

                N = vertex_normals(V, F).astype(np.float32)
            sp = None if self.mesh_speed is None else np.asarray(self.mesh_speed, np.float32).reshape(-1)
        else:
            s = None
            if self.speed is not None:
                s = np.asarray(self.speed, np.float32)
                if s.ndim == 4:
                    s = np.linalg.norm(s, axis=-1)
            f, s, org, h = self._refined(s)
            V, F, N, sp = marching_cubes(f, self.level, spacing=h, origin=org, values=s, closed=self.closed)
        if self.pose is not None:
            R = np.asarray(self.pose[0], float).reshape(3, 3)
            t = np.asarray(self.pose[1], float).reshape(3)
            V = (np.asarray(V, float) @ R.T + t).astype(np.float32)
            N = (np.asarray(N, float) @ R.T).astype(np.float32)
        self._mesh_cache = (V, F, N, sp)
        return self._mesh_cache

    def absorption_field(self):
        """``(field, M, b)`` for the renderer's absorption ray march, or ``None`` (mesh-only surface):
        ``field`` (nx, ny, nz) uint8, the fill fraction (smoothed as drawn, without the wall
        extension) in 1/255; ``M`` (3, 3) and ``b`` (3,) map a world point to the texture coordinate
        of the field (cell centres at ``(i + 0.5) / n``)."""
        if self.fill is None:
            return None
        if self._absorb_cache is None:
            f = np.asarray(self.fill, np.float32)
            for _ in range(int(self.smooth)):
                f = smooth121(f)
            n = np.array(f.shape, float)
            h = _spacing3(self.spacing)
            org = np.asarray(self.origin, float).reshape(3)
            R, t = (np.eye(3), np.zeros(3)) if self.pose is None else (
                np.asarray(self.pose[0], float).reshape(3, 3), np.asarray(self.pose[1], float).reshape(3))
            # tc = ((R^T (x - t) - org) / h + 1/2) / n
            M = (R.T / h[:, None]) / n[:, None]
            b = ((-R.T @ t - org) / h + 0.5) / n
            u8 = np.clip(np.rint(f * 255.0), 0, 255).astype(np.uint8)
            self._absorb_cache = (u8, M.astype(np.float32), b.astype(np.float32))
        return self._absorb_cache

    def mesh_volume(self) -> float:
        """Volume enclosed by the extracted surface [m³] (meaningful for a closed surface)."""
        V, F, _, _ = self.surface()
        return mesh_volume(V, F)
