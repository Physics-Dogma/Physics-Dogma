"""Isaac Sim / PhysX 5 surface deformable ("FEM cloth", ``PxDeformableSurface``): Python / NumPy reference of the GPU solver.

A line-by-line port of the PhysX 5 GPU cloth (github.com/NVIDIA-Omniverse/PhysX, commit 7d6f6ac, 2026-11-13; the version of
Isaac Sim 6.2 / omni.physx 110.4) for one cloth, with the rigid shapes of a scene as boxes and capsules. Source files and the
functions ported (all paths under physx/source/):

* gpusimulationcontroller/src/PxgFEMCloth.cpp: ``computeTriangleTopology`` (triangle pairs over every interior edge, with
  PhysX's own quicksort ``PxSort``, include/foundation/PxSort*.h), ``computeEdgeOwnership``, ``categorizeClothConstraints``
  (shared triangle pairs: a greedy matching of triangles, each shared pair carries the membrane of its two triangles and the
  bending of their hinge; the remaining triangles alone; the remaining pairs bending only), ``queryRestConfigurationPerTriangle``,
  ``updateRestConfiguration`` and ``updateFlexuralStiffnessPerTrianglePair`` (hinge stiffness
  ``k = bendingStiffness t^3 l / l_dual``, ``l_dual = 2 (A0 + A1) / (3 l)``; the formula from E, nu, t is ``#if 0``).
* gpusimulationcontroller/src/PxgFEMClothCore.cpp: the partitioning (``classifyTriangles`` / ``writeTriangles``,
  ``classifyTrianglePairs`` / ``writeTrianglePairs`` with 32-bit partition masks), ``combineTrianglePairPartitions`` (the
  colours are folded into 8 partitions; a vertex used by several pairs of one partition gets a private copy per pair, the
  copies are chained into later partitions through ``remapOutput`` and averaged at the end), ``solve`` / ``step`` (the TGS
  sub-step loop), ``finalizeVelocities``.
* gpusimulationcontroller/src/CUDA/FEMClothUtil.cuh: ``membraneEnergySolvePerTriangle`` (XPBD fixed corotated: ARAP
  constraint ``C = |F - R|_F`` with compliance ``1 / (2 mu V)`` and the area constraint with ``1 / (lambda V)``, V = area x
  thickness, only when nu > 0), ``bendingEnergySolvePerTrianglePair`` (XPBD discrete shells, ``C = theta - theta0`` clamped to
  +-pi/2), ``extractRotation2D``.
* gpusimulationcontroller/src/CUDA/FEMCloth.cu: ``cloth_preIntegrateLaunch``, ``cloth_stepLaunch``,
  ``cloth_averageTrianglePairVertsLaunch``, ``updateNonSharedTriangle``, ``updateTrianglePairs``, ``cloth_finalizeVelocitiesLaunch``
  (with ``finalizeVertexVelocity`` of deformableUtils.cuh), ``cloth_sleeping``.
* gpusimulationcontroller/src/CUDA/FEMClothExternalSolve.cu, deformableAndParticleUtils.cuh, deformableUtils.cuh,
  FEMClothConstraintPrep.cu: rigid-cloth contacts (``prepareRigidDbContact``, ``queryRigidClothContactReferenceCount``,
  ``solveRigidDbContact``, ``cloth_applyExternalDeltasLaunch``), self-collision (``computeClothClothVTContact`` / ``EE``,
  ``cloth_queryClothClothContactVTCountLaunch`` / ``EE``, ``cloth_solveClothClothDeltaVTLaunch`` / ``EE``,
  ``solveDbDbContact``, ``cloth_clothContactPrepareLaunch``).
* gpunarrowphase/src/CUDA/femClothPrimitives.cu, femClothClothMidPhase.cu, sphereCollision.cuh, capsuleTriangle.cuh,
  convexTriangle.cuh, deformableCollision.cuh: the contact generation (box: ``cloth_boxVertexContactGenLaunch`` and
  ``cloth_boxTriangleContactGenLaunch`` with the convex-triangle SAT and ``polyClip4``; capsule: ``fcCapsuleCollision``; the
  self-collision midphase ``ClothTreeVertexTraverser`` / ``ClothTreeEdgeTraverser``).
* gpusolver/src/PxgTGSCudaSolverCore.cpp: the order of the TGS position iterations (sub-steps of dt / n) and velocity
  iterations with the articulation.

Float32 throughout, as PhysX. The defaults (``IsaacSettings``) are those of Isaac Sim 6.2 / omni.physx 110.4 for a surface
deformable created with Isaac's own API (``deformableUtils.set_physics_surface_deformable_body``, the path of
``isaacsim.core.experimental.prims.DeformablePrim``), each checked in Isaac Sim itself where it can be observed
(examples/m_cloth/README.md "Isaac Sim defaults").

The GPU engine is :mod:`src.cloth.isaac_warp`; ``tests/test_cloth_isaac.py`` checks that the two agree to float32 round-off.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

f32 = np.float32
THRESH = f32(1.0e-14)           # FEMCLOTH_THRESHOLD
PI = f32(3.14159265358979323846)
HALF_PI = f32(1.57079632679489661923)
TWO_PI = f32(6.28318530717958647692)
NORMAL_FALLBACK_DISTSQ = f32(1.0e-10)
BARY_T = f32(1.0e-6)            # DEFORMABLE_BARYCENTRIC_THRESHOLD
NONE = 0xFFFFFFFF
MAX_COMBINED_PARTITIONS = 8     # PxgSimulationController.cpp: nbSharedTriPairPartitions = nbNonSharedTriPairPartitions = 8
TEMP_PARTITION_SIZE = 32        # FEMCLOTH_TEMP_PARTITION_SIZE


# ================================================================================================ settings
@dataclass
class IsaacSettings:
    """Solver, body and material parameters. Defaults: Isaac Sim 6.2 (README "Isaac Sim defaults" gives the source line
    and the check in Isaac Sim of every value)."""

    dt: float = 1.0 / 60.0              # physxScene:timeStepsPerSecond 60 (Isaac Sim's physics step)
    pos_iters: int = 16                 # physxDeformableBody:solverPositionIterationCount 16 (TGS: 16 sub-steps of dt/16)
    vel_iters: int = 1                  # PxDeformableBody::setSolverIterationCounts(minPos, minVel = 1)
    solver: str = "TGS"                 # physxScene:solverType TGS
    external_forces_every_iteration: bool = False   # measured in Isaac Sim: gravity is applied once per step
    linear_damping: float = 0.005       # [1/s] parser default (omni.physics.parse), measured in Isaac Sim
    settling_threshold: float = 0.1     # [m/s] 0.1 / metersPerUnit
    settling_damping: float = 10.0      # [1/s]
    sleep_threshold: float = 0.005      # [m/s] 5e-5 (10 / metersPerUnit)^2
    sleep_reset_counter: float = 0.4    # [s] PxgFEMClothCore::finalizeVelocities resetCounter
    sleeping: bool = True
    max_depenetration_velocity: float = 3.0     # [m/s] 3 / metersPerUnit -> mPenBiasClamp = -3
    max_linear_velocity: float = float("inf")   # 1.844674e19 (> 1e15: PX_MAX_REAL, no clamp)
    rest_offset: float | None = None    # None: 0.5 x thickness (the PhysX rule of UsdInterfaceDeformable.cpp; Isaac's
                                        # unauthored default is 0.02 m, measured, README)
    contact_offset: float | None = None # None: 1.2 x rest offset (same code)
    self_collision: bool = True         # Isaac default False (physxDeformableBody:selfCollision); the scene needs it
    self_collision_filter_distance: float | None = None   # None: 2 rest offset + 1e-5 (deriveSelfCollisionFilterDistance)
    collision_pair_update_frequency: int | None = None   # None: Isaac's value, 1 with PhysxSurfaceDeformableBodyAPI applied (the
                                                # API is needed to switch self-collision on; measured: folded cloth), 0
                                                # (adaptive, the parser default) without it (measured: cloth dropped on shapes)
    collision_substeps: int = 1         # max(0 -> 1) (PhysX runs the scene maximum, which starts at 1)
    flattening: bool = True             # omniphysics:restBendAnglesDefault flatDefault: rest bending angles 0
    # material (PxDeformableSurfaceMaterial)
    youngs: float = 5.0e5               # [Pa]
    poissons: float = 0.45
    thickness: float = 0.001            # [m]
    density: float = 100.0              # [kg/m^3]: Isaac's default density of a surface deformable
    dynamic_friction: float = 0.25
    bending_stiffness: float = 0.0      # omniphysics:surfaceBendStiffness, default 0
    elasticity_damping: float = 0.0
    bending_damping: float = 0.0
    gravity: tuple = (0.0, 0.0, -9.80665)

    def pair_updates(self) -> int:
        if self.collision_pair_update_frequency is not None:
            return self.collision_pair_update_frequency
        return 1 if self.self_collision else 0

    def resolved_rest_offset(self) -> float:
        return 0.5 * self.thickness if self.rest_offset is None else self.rest_offset

    def resolved_contact_offset(self) -> float:
        return 1.2 * self.resolved_rest_offset() if self.contact_offset is None else self.contact_offset

    def resolved_filter_distance(self) -> float:
        d = 2.0 * self.resolved_rest_offset() + 1.0e-5
        return d if self.self_collision_filter_distance is None else max(self.self_collision_filter_distance, d)


# ================================================================================================ PxSort
def px_sort(a: list, less) -> None:
    """In-place port of physx::PxSort (include/foundation/PxSort.h, PxSortInternals.h): median-of-3 quicksort with an explicit
    stack, selection sort below 5 elements. Not stable: the order of equal keys is PhysX's."""
    def small_sort(first, last):
        for i in range(first, last):
            m = i
            for j in range(i + 1, last + 1):
                if less(a[j], a[m]):
                    m = j
            if m != i:
                a[m], a[i] = a[i], a[m]

    def median3(first, last):
        mid = (first + last) // 2
        if less(a[mid], a[first]):
            a[first], a[mid] = a[mid], a[first]
        if less(a[last], a[first]):
            a[first], a[last] = a[last], a[first]
        if less(a[last], a[mid]):
            a[mid], a[last] = a[last], a[mid]
        a[mid], a[last - 1] = a[last - 1], a[mid]

    def partition(first, last):
        median3(first, last)
        i, j = first, last - 1
        while True:
            i += 1
            while less(a[i], a[last - 1]):
                i += 1
            j -= 1
            while less(a[last - 1], a[j]):
                j -= 1
            if i >= j:
                break
            a[i], a[j] = a[j], a[i]
        a[i], a[last - 1] = a[last - 1], a[i]
        return i

    n = len(a)
    first, last = 0, n - 1
    stack = []
    if last > first:
        while True:
            while last > first:
                if last - first < 5:
                    small_sort(first, last)
                    break
                p = partition(first, last)
                if (p - first) < (last - p):
                    stack.append((first, p - 1))
                    first = p + 1
                else:
                    stack.append((p + 1, last))
                    last = p - 1
            if not stack:
                break
            first, last = stack.pop()


# ================================================================================================ topology (PxgFEMCloth.cpp)
def triangle_topology(tris: np.ndarray, nverts: int):
    """``computeTriangleTopology``: triangle pairs ``(vi0, vi1, vi2, vi3)`` (vi2, vi3 the shared edge, vi0 in the first
    triangle, vi1 in the second), their triangles, and the edge-ownership bits of every triangle."""
    T = len(tris)
    vt = [None] * (3 * T)
    for ti in range(T):
        v0, v1, v2 = (int(x) for x in tris[ti])
        vt[3 * ti] = (v0, v1, v2, ti) if v0 < v1 else (v1, v0, v2, ti)
        vt[3 * ti + 1] = (v1, v2, v0, ti) if v1 < v2 else (v2, v1, v0, ti)
        vt[3 * ti + 2] = (v2, v0, v1, ti) if v2 < v0 else (v0, v2, v1, ti)
    N = nverts
    px_sort(vt, lambda l, r: (l[0] + N * l[1]) > (r[0] + N * r[1]))
    pair_v, pair_t = [], []
    border, inner = [], []
    nbend = 0
    for e in range(1, len(vt)):
        last = e == len(vt) - 1
        pe = e - 1
        if vt[pe][0] == vt[e][0] and vt[pe][1] == vt[e][1]:
            new = False
            nbend += 1
        else:
            new = True
        if nbend > 0 and (new or last):
            first_i = e - nbend if (last and not new) else e - nbend - 1
            last_i = e if (last and not new) else e - 1
            vi2, vi3, lastT = vt[last_i][0], vt[last_i][1], vt[last_i][3]
            inner.append(lastT)
            for i in range(first_i, last_i):
                for j in range(i + 1, last_i + 1):
                    vi0, vi1 = vt[i][2], vt[j][2]
                    if vi0 == vi1:
                        continue
                    pair_v.append((vi0, vi1, vi2, vi3))
                    pair_t.append((vt[i][3], vt[j][3]))
                inner.append(vt[i][3])
            nbend = 0
            if last and new:
                border.append(vt[e][3])
        elif new:
            for de in range(2 if last else 1):
                border.append(vt[pe + de][3])
            nbend = 0
    own = edge_ownership(tris, nverts, inner, border)
    return np.array(pair_v, dtype=np.int64).reshape(-1, 4), np.array(pair_t, dtype=np.int64).reshape(-1, 2), own


def edge_ownership(tris, nverts, inner, border):
    """``computeEdgeOwnership``: bit k of a triangle set when it owns edge k (k = 0: v0 v1, 1: v1 v2, 2: v2 v0)."""
    T = len(tris)
    used = np.zeros(T, bool)
    own = np.zeros(T, np.int64)
    edges = [set() for _ in range(nverts)]

    def edge_free(a, b):
        lo, hi = (a, b) if a < b else (b, a)
        return hi not in edges[lo]

    def take(ti, flags):
        t = tris[ti]
        for k, f in enumerate(flags):
            if f:
                a, b = int(t[k]), int(t[(k + 1) % 3])
                lo, hi = (a, b) if a < b else (b, a)
                edges[lo].add(hi)
        own[ti] = (1 if flags[0] else 0) | (2 if flags[1] else 0) | (4 if flags[2] else 0)
        used[ti] = True

    for ti in border:
        if used[ti]:
            continue
        t = tris[ti]
        flags = [edge_free(int(t[k]), int(t[(k + 1) % 3])) for k in range(3)]
        if any(flags):
            take(ti, flags)
    for gain_level in (3, 2, 1):
        for ti in inner:
            if used[ti]:
                continue
            t = tris[ti]
            flags = [edge_free(int(t[k]), int(t[(k + 1) % 3])) for k in range(3)]
            if sum(flags) >= gain_level:
                take(ti, flags)
    return own


def categorize(pair_t: np.ndarray, T: int):
    """``categorizeClothConstraints``: shared pairs (both triangles unvisited), non-shared pairs, non-shared triangles."""
    visited = np.zeros(T, bool)
    shared, nonshared = [], []
    for i, (t0, t1) in enumerate(pair_t):
        if not visited[t0] and not visited[t1]:
            visited[t0] = visited[t1] = True
            shared.append(i)
        else:
            nonshared.append(i)
    return np.array(shared, np.int64), np.array([t for t in range(T) if not visited[t]], np.int64), np.array(nonshared, np.int64)


def _lowest_bit(m: int) -> int:
    return (m & -m).bit_length() - 1


def _partition_items(items_vertices: list, nverts: int):
    """``classify*`` / ``write*``: greedy colouring with 32-bit masks per vertex, restarted every 32 colours. Returns the
    ordered item indices and the end offset of every partition."""
    n = len(items_vertices)
    counts: list = [0] * TEMP_PARTITION_SIZE

    def run(write, ordered=None, acc=None):
        prog = np.zeros(nverts, np.int64)
        temp = []
        for it in range(n):
            p = _assign(items_vertices[it], 0, prog)
            if p is None:
                temp.append(it)
                continue
            if write:
                ordered[acc[p]] = it
                acc[p] += 1
            else:
                counts[p] += 1
        start = 0
        while temp:
            prog[:] = 0
            start += TEMP_PARTITION_SIZE
            if not write:
                counts.extend([0] * TEMP_PARTITION_SIZE)
            new = []
            for it in temp:
                p = _assign(items_vertices[it], start, prog)
                if p is None:
                    new.append(it)
                    continue
                if write:
                    ordered[acc[p]] = it
                    acc[p] += 1
                else:
                    counts[p] += 1
            temp = new

    run(False)
    npart = 0
    for c in counts:
        if c == 0:
            break
        npart += 1
    acc = []
    a = 0
    for k in range(npart):
        acc.append(a)
        a += counts[k]
    ordered = [0] * n
    run(True, ordered, acc)
    return np.array(ordered, np.int64), np.array(acc, np.int64)       # acc: end offsets after the write pass


def _assign(verts, start, prog):
    m = ~0
    for v in verts:
        m &= ~int(prog[v])
    m &= 0xFFFFFFFF
    if m == 0:
        return None
    b = _lowest_bit(m)
    bit = 1 << b
    for v in verts:
        prog[v] |= bit
    return b + start


def combine_pair_partitions(ordered: np.ndarray, part_end: np.ndarray, act_vertices: np.ndarray, nverts: int,
                            maxp: int = MAX_COMBINED_PARTITIONS):
    """``combineTrianglePairPartitions``: fold the colours into ``maxp`` partitions (colour c goes to c mod maxp), chain the
    per-pair vertex copies (``remapOutput``) and count the final copies of every vertex (``accumulatedCopies``)."""
    npairs = len(ordered)
    nparts = len(part_end)
    maxacc = (nparts + maxp - 1) // maxp
    arr = maxacc * maxp
    ptable = np.full((nverts, arr), NONE, np.int64)
    rtable = np.full((nverts, arr), NONE, np.int64)
    new_order = np.zeros(npairs, np.int64)
    comb_end = np.zeros(maxp, np.int64)
    count = 0
    for i in range(maxp):
        for j in range(maxacc):
            pid = i + maxp * j
            if pid < nparts:
                s = 0 if pid == 0 else part_end[pid - 1]
                e = part_end[pid]
                for k in range(s, e):
                    pi = ordered[k]
                    new_order[count] = pi
                    idx = i * maxacc + j
                    vv = act_vertices[pi]
                    for q in range(4):
                        ptable[vv[q], idx] = count + npairs * q
                    count += 1
        comb_end[i] = count
    ncopies = np.zeros(nverts, np.int64)
    for v in range(nverts):
        occ = np.zeros(arr, bool)
        pt, rt = ptable[v], rtable[v]
        for j in range(maxp):
            st = j * maxacc
            nxt = (j + 1) * maxacc
            for k in range(maxacc):
                index = st + k
                if pt[index] != NONE:
                    found = False
                    for h in range(nxt, arr):
                        if pt[h] != NONE and not occ[h]:
                            rt[index] = pt[h]
                            found = True
                            occ[h] = True
                            nxt += 1
                            break
                    if not found:
                        ncopies[v] += 1
    acc_copies = np.cumsum(ncopies)
    total = 4 * npairs
    remap = np.zeros(total + int(acc_copies[-1] if nverts else 0), np.int64)
    for v in range(nverts):
        pt, rt = ptable[v], rtable[v]
        c = 0
        for j in range(arr):
            s = pt[j]
            if s != NONE:
                r = rt[j]
                if r == NONE:
                    start = 0 if v == 0 else acc_copies[v - 1]
                    r = total + start + c
                    c += 1
                remap[s] = r
    return new_order, comb_end[: min(maxp, nparts)], remap, acc_copies


# ================================================================================================ geometry helpers (float32)
def _f(x):
    return np.asarray(x, dtype=f32)


def dot(a, b):
    return (a * b).sum(axis=-1, dtype=f32)


def cross(a, b):
    return np.cross(a, b).astype(f32)


def norm(a):
    return np.sqrt(dot(a, a))


def normalized(a):
    n = norm(a)
    out = np.zeros_like(a)
    ok = n > 0
    out[ok] = a[ok] / n[ok][:, None]
    return out


def rest_pose_inv(x0, x1, x2):
    """``queryRestConfigurationPerTriangle`` (vectorised)."""
    x01, x02 = x1 - x0, x2 - x0
    ax0 = normalized(x01)
    n = cross(x01, x02)
    ax1 = normalized(cross(n, ax0))
    u01 = np.stack([dot(ax0, x01), dot(ax1, x01)], -1)
    u02 = np.stack([dot(ax0, x02), dot(ax1, x02)], -1)
    det = u01[:, 0] * u02[:, 1] - u02[:, 0] * u01[:, 1]
    inv = np.where(det == 0, f32(1), f32(1) / np.where(det == 0, f32(1), det)).astype(f32)
    return np.stack([u02[:, 1] * inv, -u01[:, 1] * inv, -u02[:, 0] * inv, u01[:, 0] * inv], -1).astype(f32)


def flexural_stiffness_inv(x0, x1, x2, x3, bend, thickness):
    """``updateRestConfiguration`` bending part: 1 / k with k = bend t^3 l / l_dual (Heron areas), -1 for bend = 0."""
    x02, x03, x13, x12, x23 = x2 - x0, x3 - x0, x3 - x1, x2 - x1, x3 - x2
    l = norm(x23)
    if bend <= 0:
        return np.full(len(l), f32(-1))
    l02, l03, l12, l13 = norm(x02), norm(x03), norm(x12), norm(x13)
    s0 = f32(0.5) * (l + l02 + l03)
    a0 = np.sqrt(s0 * (s0 - l) * (s0 - l02) * (s0 - l03))
    s1 = f32(0.5) * (l + l12 + l13)
    a1 = np.sqrt(s1 * (s1 - l) * (s1 - l12) * (s1 - l13))
    dual = f32(2) * (a0 + a1) / (f32(3) * l)
    k = (f32(bend) * f32(thickness) * f32(thickness) * f32(thickness)) * (l / dual)
    return (f32(1) / k).astype(f32)


def rest_bending_angle(x0, x1, x2, x3):
    x02, x03, x13, x12, x23 = x2 - x0, x3 - x0, x3 - x1, x2 - x1, x3 - x2
    ax = x23 / norm(x23)[:, None]
    n0 = normalized(cross(x02, x03))
    n1 = normalized(cross(x13, x12))
    c = dot(n0, n1)
    s = dot(cross(n0, n1), ax)
    return np.arctan2(s.astype(np.float64), c.astype(np.float64)).astype(f32)


# ================================================================================================ the cloth model
@dataclass
class ClothTopology:
    """Everything PhysX builds on the host when a surface deformable is added (PxgSimulationController / PxgFEMCloth)."""

    tris: np.ndarray                 # (T, 3)
    own: np.ndarray                  # (T,) edge ownership bits
    tris_owned: np.ndarray           # triangles that own at least one edge
    # non-shared triangles, in partition order
    nst_tris: np.ndarray             # (n, 3) vertex indices
    nst_qinv: np.ndarray             # (n, 4)
    nst_part_end: np.ndarray
    # shared pairs (membrane of both triangles + bending), combined partition order
    sp_v: np.ndarray                 # (n, 4) vi0 vi1 vi2 vi3
    sp_rest_edges: np.ndarray        # (n, 4) restEdge0 (2), restEdge1 (2)
    sp_rest_len: np.ndarray          # (n,)
    sp_bend: np.ndarray              # (n, 2) rest angle, 1/k
    sp_part_end: np.ndarray
    sp_remap: np.ndarray
    sp_acc_copies: np.ndarray        # (N,)
    sp_has_pred: np.ndarray          # (4 n,) the slot is written by an earlier pair of the chain
    # non-shared pairs (bending only)
    np_v: np.ndarray
    np_bend: np.ndarray
    np_part_end: np.ndarray
    np_remap: np.ndarray
    np_acc_copies: np.ndarray
    np_has_pred: np.ndarray
    np_active_bending: bool


def build_topology(X_rest: np.ndarray, tris: np.ndarray, s: IsaacSettings) -> ClothTopology:
    X = _f(X_rest)
    N, T = len(X), len(tris)
    pair_v, pair_t, own = triangle_topology(tris, N)
    shared, nst, nonshared = categorize(pair_t, T)
    # non-shared triangles
    if len(nst):
        ordered, part_end = _partition_items([tuple(int(v) for v in tris[t]) for t in nst], N)
        nst_idx = nst[ordered]
    else:
        nst_idx, part_end = np.zeros(0, np.int64), np.zeros(0, np.int64)
    nst_tris = tris[nst_idx].astype(np.int64)
    nst_qinv = rest_pose_inv(X[nst_tris[:, 0]], X[nst_tris[:, 1]], X[nst_tris[:, 2]]) if len(nst_idx) else np.zeros((0, 4), f32)

    def pairs(active):
        if len(active) == 0:
            z = np.zeros(0, np.int64)
            return np.zeros((0, 4), np.int64), z, z, z, np.zeros(N, np.int64), np.zeros(0, bool)
        av = pair_v[active]
        ordered, pend = _partition_items([tuple(int(x) for x in v) for v in av], N)
        new_order, comb_end, remap, accc = combine_pair_partitions(ordered, pend, av, N)
        has_pred = np.zeros(4 * len(active), bool)
        dst = remap[: 4 * len(active)]
        has_pred[dst[dst < 4 * len(active)]] = True
        # remap entries are indexed by the slot "count + npairs q" of the combined order
        return av[new_order], new_order, comb_end, remap, accc, has_pred

    sp_v, sp_ord, sp_end, sp_remap, sp_acc, sp_hp = pairs(shared)
    np_v, np_ord, np_end, np_remap, np_acc, np_hp = pairs(nonshared)
    th, kb = s.thickness, s.bending_stiffness

    def bend_data(v):
        if len(v) == 0:
            return np.zeros((0, 2), f32)
        x0, x1, x2, x3 = (X[v[:, k]] for k in range(4))
        ang = np.zeros(len(v), f32) if s.flattening else rest_bending_angle(x0, x1, x2, x3)
        return np.stack([ang, flexural_stiffness_inv(x0, x1, x2, x3, kb, th)], -1).astype(f32)

    if len(sp_v):
        x0, x1, x2, x3 = (X[sp_v[:, k]] for k in range(4))
        x23 = x3 - x2
        L = norm(x23)
        ax = x23 / L[:, None]
        tn0 = cross(ax, -(x2 - x0))
        a0 = normalized(cross(tn0, ax))
        tn1 = cross(ax, -(x2 - x1))
        a1 = normalized(cross(tn1, ax))
        rest_edges = np.stack([dot(ax, -(x2 - x0)), dot(a0, -(x2 - x0)), dot(ax, -(x2 - x1)), dot(a1, -(x2 - x1))], -1).astype(f32)
    else:
        rest_edges, L = np.zeros((0, 4), f32), np.zeros(0, f32)
    tris_owned = np.nonzero(own)[0]
    npb = bend_data(np_v)
    return ClothTopology(tris=tris.astype(np.int64), own=own, tris_owned=tris_owned, nst_tris=nst_tris, nst_qinv=nst_qinv,
                         nst_part_end=part_end, sp_v=sp_v, sp_rest_edges=rest_edges, sp_rest_len=L.astype(f32),
                         sp_bend=bend_data(sp_v), sp_part_end=sp_end, sp_remap=sp_remap, sp_acc_copies=sp_acc,
                         sp_has_pred=sp_hp, np_v=np_v, np_bend=npb, np_part_end=np_end, np_remap=np_remap,
                         np_acc_copies=np_acc, np_has_pred=np_hp, np_active_bending=bool(len(npb) and (npb[:, 1] > 0).any()))


# ================================================================================================ constraint kernels
def extract_rotation_2d(f0, f1):
    """``extractRotation2D`` (vectorised over the rows of f0, f1 (n, 2))."""
    S2 = np.stack([dot(f0, f0), dot(f1, f1), dot(f0, f1)], -1)
    det = S2[:, 0] * S2[:, 1] - S2[:, 2] * S2[:, 2]
    r0 = np.tile(_f([1.0, 0.0]), (len(f0), 1))
    r1 = np.tile(_f([0.0, 1.0]), (len(f0), 1))
    ok = det >= THRESH
    s0 = np.sqrt(np.where(ok, det, f32(0)))
    t = np.sqrt(np.where(ok, S2[:, 0] + S2[:, 1] + f32(2) * s0, f32(1)))
    ok &= t >= THRESH
    tinv = f32(1) / np.where(ok, t, f32(1))
    S = S2.copy()
    S[:, 0] += s0
    S[:, 1] += s0
    S = S * tinv[:, None]
    sdet = S[:, 0] * S[:, 1] - S[:, 2] * S[:, 2]
    ok &= sdet >= THRESH
    sinv = f32(1) / np.where(ok, sdet, f32(1))
    Si = np.stack([S[:, 1], S[:, 0], -S[:, 2]], -1) * sinv[:, None]
    rr0 = Si[:, 0:1] * f0 + Si[:, 2:3] * f1
    rr1 = Si[:, 2:3] * f0 + Si[:, 1:2] * f1
    r0[ok] = rr0[ok]
    r1[ok] = rr1[ok]
    return r0.astype(f32), r1.astype(f32)


def lame(E, nu):
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    return f32(lam), f32(mu)


def membrane_solve(xx0, xx1, xx2, w0, w1, w2, qinv, dt, s: IsaacSettings):
    """``membraneEnergySolvePerTriangle`` for TGS (multipliers start at 0 in every call), vectorised over triangles.
    xx: (n, 3) positions, w: (n,) inverse masses already scaled by the copy counts; returns the new positions."""
    if s.youngs < THRESH:
        return xx0, xx1, xx2
    x01, x02 = xx1 - xx0, xx2 - xx0
    ax0 = normalized(x01)
    nrm = cross(x01, x02)
    ax1 = normalized(cross(nrm, ax0))
    dt2 = f32(dt) * f32(dt)
    det = qinv[:, 0] * qinv[:, 3] - qinv[:, 1] * qinv[:, 2]
    area = f32(1) / (f32(2) * det)
    vol = area * f32(s.thickness)
    lam_, mu = lame(f32(s.youngs), f32(s.poissons))
    xp01 = np.stack([dot(ax0, x01), dot(ax1, x01)], -1)
    xp02 = np.stack([dot(ax0, x02), dot(ax1, x02)], -1)
    alpha0 = f32(1) / (f32(2) * mu * vol * dt2)
    dx0 = np.zeros((len(xx0), 2), f32)
    dx1 = np.zeros_like(dx0)
    dx2 = np.zeros_like(dx0)
    # ARAP
    Q = qinv
    f0 = Q[:, 0:1] * xp01 + Q[:, 1:2] * xp02
    f1 = Q[:, 2:3] * xp01 + Q[:, 3:4] * xp02
    r0, r1 = extract_rotation_2d(f0, f1)
    A0, A1 = f0 - r0, f1 - r1
    C = np.sqrt(dot(A0, A0) + dot(A1, A1))
    act = C > THRESH
    Cinv = f32(1) / np.where(act, C, f32(1))
    p0 = Cinv[:, None] * A0
    p1 = Cinv[:, None] * A1
    g1 = Q[:, 0:1] * p0 + Q[:, 2:3] * p1
    g2 = Q[:, 1:2] * p0 + Q[:, 3:4] * p1
    g0 = -g1 - g2
    den = (w0 * dot(g0, g0) + w1 * dot(g1, g1) + w2 * dot(g2, g2)) + alpha0
    dl = np.where(den < THRESH, f32(0), (-C - alpha0 * f32(0)) / np.where(den < THRESH, f32(1), den))
    dl = np.where(act, dl, f32(0)).astype(f32)
    dx0 += (w0 * dl)[:, None] * g0
    dx1 += (w1 * dl)[:, None] * g1
    dx2 += (w2 * dl)[:, None] * g2
    # area constraint
    if s.poissons > THRESH:
        alpha1 = f32(0)
        if s.poissons < 0.5 - THRESH:
            alpha1 = f32(1) / (lam_ * vol * dt2)
        xp01 = xp01 + dx1 - dx0
        xp02 = xp02 + dx2 - dx0
        cr = xp01[:, 0] * xp02[:, 1] - xp01[:, 1] * xp02[:, 0]
        ai = f32(1) / area
        Ca = f32(0.5) * cr * ai - f32(1)
        g1 = np.stack([f32(0.5) * ai * xp02[:, 1], -f32(0.5) * ai * xp02[:, 0]], -1)
        g2 = np.stack([-f32(0.5) * ai * xp01[:, 1], f32(0.5) * ai * xp01[:, 0]], -1)
        g0 = -g1 - g2
        den = (w0 * dot(g0, g0) + w1 * dot(g1, g1) + w2 * dot(g2, g2)) + alpha1
        dl = np.where(den < THRESH, f32(0), (-Ca - alpha1 * f32(0)) / np.where(den < THRESH, f32(1), den)).astype(f32)
        dx0 += (w0 * dl)[:, None] * g0
        dx1 += (w1 * dl)[:, None] * g1
        dx2 += (w2 * dl)[:, None] * g2
    n0 = xx0 + dx0[:, 0:1] * ax0 + dx0[:, 1:2] * ax1
    n1 = xx1 + dx1[:, 0:1] * ax0 + dx1[:, 1:2] * ax1
    n2 = xx2 + dx2[:, 0:1] * ax0 + dx2[:, 1:2] * ax1
    return n0.astype(f32), n1.astype(f32), n2.astype(f32)


def bending_solve(x0, x1, x2, x3, w0, w1, w2, w3, bend, dt):
    """``bendingEnergySolvePerTrianglePair`` for TGS, vectorised. bend: (n, 2) rest angle, 1/k."""
    x02, x03, x13, x12, x23 = x2 - x0, x3 - x0, x3 - x1, x2 - x1, x3 - x2
    L = norm(x23)
    act = (L >= THRESH) & (bend[:, 1] > 0)
    Linv = f32(1) / np.where(L >= THRESH, L, f32(1))
    xn = x23 * Linv[:, None]
    sn0, sn1 = cross(x02, x03), cross(x13, x12)
    i0 = f32(1) / norm(sn0)
    i1 = f32(1) / norm(sn1)
    n0 = sn0 * i0[:, None]
    n1 = sn1 * i1[:, None]
    ca = dot(n0, n1)
    sa = dot(cross(n0, n1), xn)
    ang = np.arctan2(sa, ca).astype(f32)
    dtinv = f32(1) / f32(dt)
    alpha = bend[:, 1] * dtinv * dtinv
    C = ang - bend[:, 0]
    C = np.where(np.abs(C + TWO_PI) < np.abs(C), C + TWO_PI, np.where(np.abs(C - TWO_PI) < np.abs(C), C - TWO_PI, C))
    C = np.clip(C, -HALF_PI, HALF_PI).astype(f32)
    t0 = n0 * i0[:, None]
    t1 = n1 * i1[:, None]
    g0 = -L[:, None] * t0
    g1 = -L[:, None] * t1
    g2 = dot(x03, xn)[:, None] * t0 + dot(x13, xn)[:, None] * t1
    g3 = -(dot(x02, xn)[:, None] * t0 + dot(x12, xn)[:, None] * t1)
    den = (w0 * dot(g0, g0) + w1 * dot(g1, g1) + w2 * dot(g2, g2) + w3 * dot(g3, g3)) + alpha
    dl = np.where(den < THRESH, f32(0), (-C - alpha * f32(0)) / np.where(den < THRESH, f32(1), den))
    dl = np.where(act, dl, f32(0)).astype(f32)
    out = []
    for x, w, g in ((x0, w0, g0), (x1, w1, g1), (x2, w2, g2), (x3, w3, g3)):
        out.append(np.where(act[:, None], x + (w * dl)[:, None] * g, x).astype(f32))
    return out


# ================================================================================================ the step
@dataclass
class StepStats:
    rigid_contacts: int = 0
    rigid_active: int = 0
    vt_pairs: int = 0
    ee_pairs: int = 0
    pair_updates: int = 0
    asleep: bool = False
    link_impulse: dict = field(default_factory=dict)     # rigid id -> (6,) total linear, angular impulse of the step [N s]


class IsaacClothRef:
    """One PhysX surface deformable stepped as PhysX's GPU TGS solver does (module docstring).

    ``X_rest``: rest positions (the cooked triangle mesh, rest shape points), ``tris``: triangles, ``x0``: start positions
    (default the rest shape). Masses as omni.physx (``setSurfaceDeformableMass``): every vertex the same inverse mass
    ``n / (A_total rho t)`` unless ``inv_mass`` is given (0 pins a vertex: PhysX's infinite mass)."""

    def __init__(self, X_rest, tris, s: IsaacSettings | None = None, x0=None, inv_mass=None, topo: ClothTopology | None = None):
        self.s = s = s or IsaacSettings()
        self.X = _f(X_rest)
        self.tris = np.asarray(tris, np.int64)
        self.n = len(self.X)
        self.topo = topo or build_topology(self.X, self.tris, s)
        a, b, c = (self.X[self.tris[:, k]] for k in range(3))
        self.area_total = float(0.5 * np.linalg.norm(np.cross((b - a).astype(np.float64), (c - a).astype(np.float64)), axis=1).sum())
        if inv_mass is None:
            w = self.n / (self.area_total * s.density * max(s.thickness, np.finfo(np.float32).eps))
            self.w = np.full(self.n, f32(w), f32)
        else:
            self.w = _f(inv_mass).copy()
        self.x = _f(self.X if x0 is None else x0).copy()
        self.v = np.zeros((self.n, 3), f32)
        self.acc = np.zeros((self.n, 3), f32)            # mAccumulatedDeltaPos
        self.delta = np.zeros((self.n, 4), f32)          # mDeltaPos (xyz delta, w reference count)
        self.prev_cp = np.zeros((self.n, 4), f32)        # mPrevPositionInContactOffset (w: set flag)
        self.wake_counter = s.sleep_reset_counter
        self.asleep = False
        self.rest_offset = f32(s.resolved_rest_offset())
        self.contact_offset = f32(s.resolved_contact_offset())
        self.filter_dist = f32(s.resolved_filter_distance())
        self.pen_bias_clamp = f32(-s.max_depenetration_velocity)
        self.vt = np.zeros((0, 2), np.int64)             # self-collision vertex-triangle pairs
        self.ee = np.zeros((0, 4), np.int64)             # edge-edge pairs: tri0, local edge0, tri1, local edge1
        self.t = 0.0
        self.contacts = None
        self.stats = StepStats()
        self.bp_bound = None             # broadphase bound seen by this step's broadphase
        self.bp_lag = 2                  # steps between the bound refit and the broadphase that uses it (2: measured in
                                         # Isaac Sim, the first contact of a falling cloth comes one step later than with 1)
        self._bounds = None             # the bound of the actor at insertion: set at the first step

    def _root_bound(self, expansion):
        return (self.x.min(axis=0) - expansion, self.x.max(axis=0) + expansion)

    @property
    def mass(self) -> np.ndarray:
        with np.errstate(divide="ignore"):
            return np.where(self.w > 0, 1.0 / self.w.astype(np.float64), np.inf)

    # -------------------------------------------------------------------------------------------- shell energy
    def _apply_vertex_deltas(self, vid, newx, dt):
        """``updateNonSharedTriangle`` write-back: position, velocity (delta / dt) and accumulated delta."""
        d = newx - self.x[vid]
        self.x[vid] = newx
        self.v[vid] += d * (f32(1) / f32(dt))
        self.acc[vid] += d

    def _solve_nonshared_triangles(self, dt):
        tp = self.topo
        s0 = 0
        for e in tp.nst_part_end:
            if e > s0:
                t = tp.nst_tris[s0:e]
                q = tp.nst_qinv[s0:e]
                x0, x1, x2 = self.x[t[:, 0]], self.x[t[:, 1]], self.x[t[:, 2]]
                n0, n1, n2 = membrane_solve(x0, x1, x2, self.w[t[:, 0]], self.w[t[:, 1]], self.w[t[:, 2]], q, dt, self.s)
                for k, nx in enumerate((n0, n1, n2)):
                    self._apply_vertex_deltas(t[:, k], nx, dt)
            s0 = e

    def _solve_pairs(self, shared: bool, dt):
        tp = self.topo
        V = tp.sp_v if shared else tp.np_v
        npair = len(V)
        if npair == 0 or (not shared and not tp.np_active_bending):
            return
        ends = tp.sp_part_end if shared else tp.np_part_end
        remap = tp.sp_remap if shared else tp.np_remap
        hp = tp.sp_has_pred if shared else tp.np_has_pred
        accc = tp.sp_acc_copies if shared else tp.np_acc_copies
        bend = tp.sp_bend if shared else tp.np_bend
        slots = np.zeros((len(remap), 3), f32)
        counts = np.diff(np.r_[0, accc]).astype(f32)          # copies per vertex (vertexRefCounts)
        s0 = 0
        for e in ends:
            if e > s0:
                ids = np.arange(s0, e)
                vv = V[ids]
                xs, ws = [], []
                for k in range(4):
                    sl = ids + k * npair
                    xk = np.where(hp[sl][:, None], slots[sl], self.x[vv[:, k]])
                    xs.append(xk.astype(f32))
                    ws.append(counts[vv[:, k]] * self.w[vv[:, k]])
                x0, x1, x2, x3 = xs
                if shared:
                    re = tp.sp_rest_edges[ids]
                    L = tp.sp_rest_len[ids]
                    # clothSharedEnergySolvePerTrianglePair: triangle 0 (x2, x3, x0), then triangle 1 (x2, x3, x1)
                    x2, x3, x0 = self._pair_membrane(x2, x3, x0, ws[2], ws[3], ws[0], L, re[:, 0], re[:, 1], dt)
                    x2, x3, x1 = self._pair_membrane(x2, x3, x1, ws[2], ws[3], ws[1], L, re[:, 2], re[:, 3], dt)
                x0, x1, x2, x3 = bending_solve(x0, x1, x2, x3, *ws, bend[ids], dt)
                for k, xk in enumerate((x0, x1, x2, x3)):
                    slots[remap[ids + k * npair]] = xk
            s0 = e
        # cloth_averageTrianglePairVertsLaunch
        base = 4 * npair
        start = np.r_[0, accc[:-1]]
        invdt = f32(1) / f32(dt)
        for v in range(self.n):
            c = int(accc[v] - start[v])
            if self.w[v] == 0 or c == 0:
                continue
            p = self.x[v]
            diff = slots[base + start[v]] - p
            for j in range(1, c):
                diff = diff + (slots[base + start[v] + j] - p)
            d = (diff * (f32(1) / f32(c))).astype(f32)
            self.x[v] = p + d
            self.v[v] = self.v[v] + d * invdt
            self.acc[v] = self.acc[v] + d

    def _pair_membrane(self, a, b, c, wa, wb, wc, L, e0, e1, dt):
        det = L * e1
        ok = np.abs(det) > THRESH
        detv = np.where(ok, det, f32(1))
        q = (np.stack([e1, np.zeros_like(e1), -e0, L], -1) / detv[:, None]).astype(f32)
        na, nb, nc = membrane_solve(a, b, c, wa, wb, wc, q, dt, self.s)
        return (np.where(ok[:, None], na, a), np.where(ok[:, None], nb, b), np.where(ok[:, None], nc, c))

    def solve_shell(self, dt):
        """``solveShellEnergy``: non-shared triangles, shared pairs (+ average), non-shared pairs (+ average)."""
        self._solve_nonshared_triangles(dt)
        self._solve_pairs(True, dt)
        self._solve_pairs(False, dt)

    # -------------------------------------------------------------------------------------------- integration
    def pre_integrate(self):
        """``cloth_preIntegrateLaunch`` (TGS): gravity and linear damping once per step unless they are applied in every
        sub-step; the accumulated delta is reset."""
        s = self.s
        dt = f32(s.dt)
        dyn = self.w != 0
        if not s.external_forces_every_iteration:
            v = self.v[dyn] + _f(s.gravity) * dt
            v = v * (f32(1) - min(f32(1), f32(s.linear_damping) * dt))
            self.v[dyn] = v
        self.acc[:] = 0
        # cloth_refitBoundLaunch: root bound expanded by max(updates, 1) (contact offset + speculative offset); the
        # speculative offset (max speed x dt) is computed only with adaptive pair updates
        vv = self.v + (_f(s.gravity) * dt if s.external_forces_every_iteration else 0)
        spec = float(np.sqrt(dot(vv, vv).max())) * float(dt) if s.pair_updates() == 0 else 0.0
        self._bounds.append(self._root_bound(f32(max(s.pair_updates(), 1) * (float(self.contact_offset) + spec))))
        self._bounds = self._bounds[-8:]

    def substep_integrate(self, dts):
        """``cloth_stepLaunch``: x += v dts (gravity and damping here when they are applied in every sub-step)."""
        s = self.s
        dts = f32(dts)
        dyn = self.w != 0
        if s.external_forces_every_iteration:
            v = self.v[dyn] + _f(s.gravity) * dts
            self.v[dyn] = v * (f32(1) - min(f32(1), f32(s.linear_damping) * dts))
        d = self.v * dts
        d[~dyn] = 0
        self.x += d
        self.acc += d

    def finalize(self):
        """``cloth_finalizeVelocitiesLaunch`` and ``cloth_sleeping``."""
        s = self.s
        dt = f32(s.dt)
        invdt = f32(1) / dt
        always_avg = s.solver == "TGS" and not s.external_forces_every_iteration
        settle_tol = f32(s.settling_threshold) * dt
        tol = f32(s.sleep_threshold) * dt
        sleep_damp = f32(1) - min(f32(1), f32(s.settling_damping) * dt)
        dyn = self.w != 0
        mag2 = dot(self.acc, self.acc)
        settle = mag2 < settle_tol * settle_tol
        awake = np.where(settle, mag2 >= tol * tol, True) & dyn
        scale = np.where(settle, sleep_damp, f32(1)).astype(f32)
        v = self.v.copy()
        if always_avg:
            dv = self.acc * invdt
            dv2 = dot(dv, dv)
            v2 = dot(v, v)
            sh = (dv2 < v2) & dyn
            v[sh] = v[sh] * np.sqrt(dv2[sh] / v2[sh])[:, None]
        run = dyn & (always_avg | (scale != 1))
        self.v[run] = (scale[run][:, None] * v[run]).astype(f32)
        if s.sleeping:
            if awake.any():
                self.wake_counter = s.sleep_reset_counter
            else:
                self.wake_counter = max(0.0, self.wake_counter - float(dt))
            self.asleep = self.wake_counter <= 0.0

    # -------------------------------------------------------------------------------------------- one step
    def step(self, scene=None, arm=None):
        """One PhysX step of ``s.dt`` (TGS): narrowphase and contact prep, ``pos_iters`` sub-steps (arm velocity, cloth
        integration, self-collision, shell energy, rigid contacts, arm integration), ``vel_iters`` velocity iterations,
        finalize. ``scene``: rigid shapes (:class:`RigidScene`) or None; ``arm``: the coupled articulation (duck-typed,
        :class:`ArmCoupling`) or None."""
        s = self.s
        st = self.stats = StepStats()
        dts = s.dt / s.pos_iters
        self._scene, self._arm = scene, arm
        if self._bounds is None:
            self._bounds = [self._root_bound(self.contact_offset)]
        self.bp_bound = self._bounds[max(0, len(self._bounds) - self.bp_lag)]
        if arm is not None:
            arm.begin_step(s.dt, s.pos_iters)
        if scene is not None:
            self.contacts = self.narrowphase(scene)
            if self.asleep and self.contacts is not None and self.contacts.wakes:
                self.asleep = False
                self.wake_counter = s.sleep_reset_counter
        if self.asleep:
            if arm is not None:
                for _ in range(s.pos_iters):
                    arm.substep_velocity(dts)
                    arm.substep_integrate(dts)
                arm.end_step()
            st.asleep = True
            self.t += s.dt
            return st
        self.pre_integrate()
        if self.contacts is not None:
            self.prep_rigid_contacts(self.contacts, arm)
        for it in range(s.pos_iters):
            if arm is not None:
                arm.substep_velocity(dts)
            self.substep_integrate(dts)
            if s.self_collision:
                self.self_collision_position(it, dts)
            self.solve_shell(dts)
            if self.contacts is not None:
                self.solve_rigid_contacts(self.contacts, arm, dts, False)
            if arm is not None:
                arm.substep_integrate(dts)
        for it in range(s.vel_iters):
            if s.self_collision:
                self.self_collision_velocity(dts)
            if self.contacts is not None:
                self.solve_rigid_contacts(self.contacts, arm, dts, True)
        if arm is not None:
            arm.end_step()
        self.finalize()
        self.t += s.dt
        st.asleep = self.asleep
        return st

    # hooks filled in below (contacts, self-collision)
    def narrowphase(self, scene):
        return None

    def prep_rigid_contacts(self, c, arm):
        pass

    def solve_rigid_contacts(self, c, arm, dts, vel):
        pass

    def self_collision_position(self, it, dts):
        pass

    def self_collision_velocity(self, dts):
        pass


# ================================================================================================ rigid shapes
BOX, CAPSULE, SPHERE = 0, 1, 2
COMBINE = {"average": 0, "min": 1, "multiply": 2, "max": 3}


@dataclass
class Shape:
    """A PhysX rigid shape. ``body`` -1: static; else the index of a body of the coupled articulation. Pose in the body
    frame (``R_local``, ``p_local``) for bodies, in the world for static shapes. Capsules lie along the local x axis
    (PhysX). Offsets: Isaac's defaults for colliders (contact 0.02 m, rest 0)."""

    kind: int
    half: tuple = (0.5, 0.5, 0.5)       # box half extents
    radius: float = 0.0                 # capsule, sphere
    half_height: float = 0.0            # capsule
    R: np.ndarray = field(default_factory=lambda: np.eye(3))
    p: np.ndarray = field(default_factory=lambda: np.zeros(3))
    body: int = -1
    friction: float = 0.5
    combine: int = 0                    # PxCombineMode of the rigid material (eAVERAGE default)
    contact_offset: float | None = None    # None: omni.physx's rule for an unauthored offset (deriveCollisionOffsets):
                                            # max(2 dt^2 max(g, 1), 0.02 x the smallest extent) (+ rest offset)
    rest_offset: float = 0.0
    name: str = ""

    def resolved_contact_offset(self, dt: float = 1.0 / 60.0, g: float = 9.80665) -> float:
        if self.contact_offset is not None:
            return self.contact_offset
        if self.kind == BOX:
            ext = 2.0 * min(self.half)
        elif self.kind == CAPSULE:
            ext = 2.0 * self.radius
        else:
            ext = 2.0 * self.radius
        return max(2.0 * dt * dt * max(g, 1.0), 0.02 * ext) + (self.rest_offset if self.rest_offset > 0 else 0.0)


def quat_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class RigidScene:
    """The rigid shapes of a scene (static and on the bodies of an articulation)."""

    def __init__(self, shapes: list[Shape]):
        self.shapes = shapes

    @staticmethod
    def from_json(lst):
        out = []
        for sh in lst:
            R = quat_to_R(sh.get("quat", [1, 0, 0, 0]))
            kw = dict(friction=sh.get("friction", 0.5), combine=COMBINE[sh.get("combine", "average")], p=np.asarray(sh["pos"], float))
            if sh["type"] == "box":
                out.append(Shape(BOX, half=tuple(sh["half"]), R=R, **kw))
            elif sh["type"] == "capsule":
                ax = sh.get("axis", "X")
                Rc = {"X": np.eye(3), "Y": np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]]),
                      "Z": np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0.0]])}[ax]
                out.append(Shape(CAPSULE, radius=sh["radius"], half_height=sh["half_height"], R=R @ Rc, **kw))
            elif sh["type"] == "sphere":
                out.append(Shape(SPHERE, radius=sh["radius"], R=R, **kw))
        return RigidScene(out)

    def world_pose(self, k, arm=None):
        sh = self.shapes[k]
        if sh.body < 0 or arm is None:
            return np.asarray(sh.R, float), np.asarray(sh.p, float)
        Rb, pb = arm.body_pose0(sh.body)
        return Rb @ sh.R, Rb @ sh.p + pb


def combine_scalars(a, b, mode):
    return np.where(mode == 1, np.minimum(a, b), np.where(mode == 2, a * b, np.where(mode == 3, np.maximum(a, b), f32(0.5) * (a + b)))).astype(f32)


def compute_basis(n):
    """PxComputeBasisVectors (vectorised): first tangent of every normal."""
    t = np.zeros_like(n)
    a = np.abs(n[:, 1]) <= f32(0.9999)
    r = np.stack([n[:, 2], np.zeros(len(n), f32), -n[:, 0]], -1)
    r = r / np.where(a, norm(r), f32(1))[:, None]
    t[a] = r[a]
    t[~a] = _f([1.0, 0.0, 0.0])
    return t.astype(f32)


# ------------------------------------------------------------------------------------------------ narrowphase (per pair)
def closest_pt_point_triangle(p, a, b, c):
    """deformableCollision.cuh ``closestPtPointTriangle`` (scalar, float32): returns point, s, t."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = f32(ab @ ap), f32(ac @ ap)
    if d1 <= 0 and d2 <= 0:
        return a, f32(0), f32(0)
    bp = p - b
    d3, d4 = f32(ab @ bp), f32(ac @ bp)
    if d3 >= 0 and d4 <= d3:
        return b, f32(1), f32(0)
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        v = d1 / (d1 - d3)
        return a + v * ab, f32(v), f32(0)
    cp = p - c
    d5, d6 = f32(ab @ cp), f32(ac @ cp)
    if d6 >= 0 and d5 <= d6:
        return c, f32(0), f32(1)
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        w = d2 / (d2 - d6)
        return a + w * ac, f32(0), f32(w)
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return b + w * (c - b), f32(1 - w), f32(w)
    den = f32(1) / (va + vb + vc)
    v, w = vb * den, vc * den
    return a + ab * v + ac * w, f32(v), f32(w)


def _seg_seg(p0, d0, p1, d1):
    """distanceSegmentSegment.cuh ``distanceSegmentSegmentSquared`` parameters (s on segment 0, t on segment 1)."""
    r = p0 - p1
    a, e, b = f32(d0 @ d0), f32(d1 @ d1), f32(d0 @ d1)
    c, f = f32(d0 @ r), f32(d1 @ r)
    den = a * e - b * b
    s = np.clip((b * f - c * e) / den, 0, 1) if den > 1e-12 else f32(0)
    t = (b * s + f) / e if e > 1e-12 else f32(0)
    if t < 0:
        t = f32(0)
        s = np.clip(-c / a, 0, 1) if a > 1e-12 else f32(0)
    elif t > 1:
        t = f32(1)
        s = np.clip((b - c) / a, 0, 1) if a > 1e-12 else f32(0)
    return f32(s), f32(t)


def _valid_bary(v, w):
    eps = 1e-6
    return (-eps <= v <= 1 + eps) and (-eps <= w <= 1 + eps) and (v + w <= 1 + eps)


def distance_segment_triangle_sq(p, q, a, b, c):
    """capsuleTriangle.cuh ``distanceSegmentTriangleSquared``: returns sqDist, t (segment), u, v (triangle b, c weights)."""
    pq, ab, ac, bc = q - p, b - a, c - a, c - b
    ap, aq = p - a, q - a
    d00, d01, d11 = f32(ab @ ab), f32(ab @ ac), f32(ac @ ac)
    td = d00 * d11 - d01 * d01
    bden = f32(1) / td if td > 0 else f32(3.4e38)
    n = np.cross(ab, ac).astype(f32)
    n = n / np.linalg.norm(n)
    dist3, dist4 = f32(ap @ n), f32(aq @ n)
    if dist3 * dist4 <= 0:
        t0 = -f32(n @ ap) / f32(n @ pq)
        ip = p + pq * t0
        v2 = ip - a
        d20, d21 = f32(v2 @ ab), f32(v2 @ ac)
        v00 = (d11 * d20 - d01 * d21) * bden
        w00 = (d00 * d21 - d01 * d20) * bden
        if _valid_bary(v00, w00):
            return f32(0), f32(t0), f32(v00), f32(w00)
    cp3 = p - n * dist3
    pv = cp3 - a
    v0 = (d11 * f32(pv @ ab) - d01 * f32(pv @ ac)) * bden
    w0 = (d00 * f32(pv @ ac) - d01 * f32(pv @ ab)) * bden
    con0 = _valid_bary(v0, w0)
    cp4 = q - n * dist4
    qv = cp4 - a
    v1 = (d11 * f32(qv @ ab) - d01 * f32(qv @ ac)) * bden
    w1 = (d00 * f32(qv @ ac) - d01 * f32(qv @ ab)) * bden
    con1 = _valid_bary(v1, w1)
    if con0 and con1:
        return (dist3 * dist3, f32(0), v0, w0) if dist4 * dist4 > dist3 * dist3 else (dist4 * dist4, f32(1), v1, w1)
    t00, t10 = _seg_seg(p, pq, a, ab)
    t01, t11 = _seg_seg(p, pq, b, bc)
    t02, t12 = _seg_seg(p, pq, a, ac)
    sq0 = float(np.sum((p + pq * t00 - (a + ab * t10)) ** 2))
    sq1 = float(np.sum((p + pq * t01 - (b + bc * t11)) ** 2))
    sq2 = float(np.sum((p + pq * t02 - (a + ac * t12)) ** 2))
    if sq1 > sq0 and sq2 > sq0:
        pe, ue, ve, ts = sq0, t10, f32(0), t00
    elif sq2 > sq1:
        pe, ue, ve, ts = sq1, f32(1) - t11, t11, t01
    else:
        pe, ue, ve, ts = sq2, f32(0), t12, t02
    if con0:
        return (dist3 * dist3, f32(0), v0, w0) if pe > dist3 * dist3 else (f32(pe), ts, ue, ve)
    if con1:
        return (dist4 * dist4, f32(1), v1, w1) if pe > dist4 * dist4 else (f32(pe), ts, ue, ve)
    return f32(pe), ts, ue, ve


# box hull in the PhysX convention: 6 faces (n, d with n.x + d = 0), 12 edges with their two faces
_BOX_FACES = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
_BOX_EDGES_FACES = [(0, 2), (0, 3), (0, 4), (0, 5), (1, 2), (1, 3), (1, 4), (1, 5), (2, 4), (2, 5), (3, 4), (3, 5)]


def _box_face_polygon(f, h):
    """Corners of face f of a box with half extents h, in a consistent winding (counter-clockwise seen from outside)."""
    n = _BOX_FACES[f]
    ax = int(np.argmax(np.abs(n)))
    u, v = [k for k in range(3) if k != ax]
    sgn = n[ax]
    pts = []
    for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        p = np.zeros(3)
        p[ax] = sgn * h[ax]
        p[u], p[v] = su * h[u], sv * h[v]
        pts.append(p)
    pts = np.array(pts)
    if np.dot(np.cross(pts[1] - pts[0], pts[2] - pts[0]), n) < 0:
        pts = pts[::-1]
    return pts.astype(f32)


def _rot_from_z(to):
    e = float(to[2])
    if abs(e) <= 0.9999:
        vx, vy = -float(to[1]), float(to[0])
        h = 1.0 / (1.0 + e)
        hvx = h * vx
        hvxy = hvx * vy
        cols = [np.array([e + hvx * vx, hvxy, vy]), np.array([hvxy, e + h * vy * vy, -vx]), np.array([-vy, vx, e])]
    else:
        frm = np.array([0.0, 0.0, 1.0])
        absf = np.array([0.0, 1.0, 0.0])
        u, v = absf - frm, absf - to
        c1, c2 = -2.0 / (u @ u), -2.0 / (v @ v)
        c3 = c1 * c2 * (u @ v)
        cols = []
        for k in range(3):
            col = u * (c3 * v[k]) + v * (c2 * v[k]) + u * (c1 * u[k])
            col[k] += 1.0
            cols.append(col)
    return np.column_stack(cols).astype(f32)      # PxMat33(col0, col1, col2); transform(x) = M x


def _contains2d(poly, p):
    """``containsParallel`` (crossing number, PX_EPS_REAL in the edge test)."""
    eps = f32(1.192092896e-07)
    n = len(poly)
    cnt = 0
    for i in range(n):
        s, e = poly[i], poly[(i + 1) % n]
        miny, maxy = min(e[1], s[1]), max(e[1], s[1])
        if miny != maxy and miny <= p[1] <= maxy:
            jix, jiy = s[0] - e[0], s[1] - e[1]
            jty = p[1] - e[1]
            tmp = jty * jix + (e[0] + eps) * jiy
            part3 = p[0] * jiy
            c1, c2 = (tmp, part3) if jiy > 0 else (part3, tmp)
            if c1 >= c2:
                cnt += 1
    return cnt % 2 == 1


def _signed_area(a, b, c):
    ca, cb = a - c, b - c
    return ca[0] * cb[1] - ca[1] * cb[0]


def _seg_intersect(ipA, ipB, rpA, rpB):
    rmin, rmax = np.minimum(rpA, rpB), np.maximum(rpA, rpB)
    imin, imax = np.minimum(ipA, ipB), np.maximum(ipA, ipB)
    if imin[0] > rmax[0] or rmin[0] > imax[0] or imin[1] > rmax[1] or rmin[1] > imax[1]:
        return None
    a1, a2 = _signed_area(rpA, rpB, ipA), _signed_area(rpA, rpB, ipB)
    if a1 * a2 < 0:
        a3, a4 = _signed_area(ipA, ipB, rpA), _signed_area(ipA, ipB, rpB)
        if a3 * a4 < 0:
            t0 = a1 / (a2 - a1)
            t1 = a3 / (a4 - a3)
            return ipA - t0 * (ipB - ipA), rpA - t1 * (rpB - rpA)
    return None


def _bary_tri(a, b, c, p):
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1
    den = d00 * d11 - d01 * d01
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    u = 1 - v - w
    ok = all(-1e-4 <= x <= 1 + 1e-4 for x in (u, v, w))
    return ok, np.array([u, v, w], f32)


def _max_index(vals, cand):
    """``maxIndex`` of PhysX (nputils.cuh): the lowest candidate index holding the largest value."""
    m = max(vals[i] for i in cand)
    return min(i for i in cand if vals[i] == m)


def _min_index(vals, cand):
    m = min(vals[i] for i in cand)
    return min(i for i in cand if vals[i] == m)


def contact_reduce5(good, normal):
    """PhysX's ``contactReduce<TClustering = false, TKeepAnotherDeepestForPCM = true, TMaxPoints = 5, TDoDupeTest = true>``
    (gpucommon/src/CUDA/contactReduction.cuh, ``contactReduceShared`` with distanceAdjustment 0 and the separation as the first
    criterion), float32, warp lanes = the candidate order: drop duplicates (closer than 1e-4 m to a deeper candidate), then keep
    the candidate of largest separation p0, the one farthest from it in the plane normal to ``normal`` p1, the two extreme ones
    on either side of the line p0 p1, and the deepest of the rest. ``good``: list of (point, normal, separation, barycentric)."""
    n = len(good)
    P = [g[0].astype(f32) for g in good]
    S = [f32(g[2]) for g in good]
    alive = list(range(n))
    dupe = set()
    for me in alive:
        for i in alive:
            d = f32(np.sum((P[i] - P[me]) ** 2, dtype=f32))
            if d < f32(1e-8) and (S[i] < S[me] or (S[i] == S[me] and i > me)):
                dupe.add(me)
    alive = [i for i in alive if i not in dupe]
    if len(alive) <= 5:
        return [good[i] for i in alive]
    nrm = normal.astype(f32)
    pt = {i: (P[i] - nrm * f32(P[i] @ nrm)).astype(f32) for i in alive}
    i0 = _max_index(S, alive)
    mask = [i0]
    dist = {i: f32(np.linalg.norm(pt[i0] - pt[i])) for i in alive}
    i1 = _max_index(dist, [i for i in alive if i not in mask])
    mask.append(i1)
    dr = np.cross(nrm, pt[i1] - pt[i0]).astype(f32)
    d = {i: f32(dr @ (pt[i] - pt[i0])) for i in alive}
    mask.append(_max_index(d, [i for i in alive if i not in mask]))
    mask.append(_min_index(d, [i for i in alive if i not in mask]))
    if len(mask) == 4:
        mask.append(_min_index(S, [i for i in alive if i not in mask]))
    while len(mask) < 5:
        mask.append(_min_index(S, [i for i in alive if i not in mask]))
    return [good[i] for i in sorted(mask)]


def box_triangle_contacts(tri_l, h, cdist):
    """``clothBoxTriangleCollision`` / ``convexTriangleContactGen`` in the box frame (no edge-edge SAT axes, as PhysX's
    ``convexMeshSAT<false>``): returns a list of (point on triangle, normal, separation, barycentric)."""
    h = np.asarray(h, f32)
    tri_l = tri_l.astype(f32)
    tn = np.cross(tri_l[1] - tri_l[0], tri_l[2] - tri_l[0]).astype(f32)
    tn = tn / np.linalg.norm(tn)
    sep, feat, mn = -np.inf, -1, None
    for f in range(6):
        n = _BOX_FACES[f].astype(f32)
        max0 = float(np.abs(n) @ h)
        min0 = -max0
        d = tri_l @ n
        if d.min() > max0 + cdist or min0 > d.max() + cdist:
            return []
        if d.min() - max0 > sep:
            sep, feat, mn = d.min() - max0, f, n
    corners = np.array([[sx * h[0], sy * h[1], sz * h[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], f32)
    tp = float(tn @ tri_l[0])
    pr = corners @ tn
    if pr.min() > tp + cdist or tp > pr.max() + cdist:
        return []
    if pr.min() - tp > sep:
        sep, feat, mn = pr.min() - tp, 6, -tn
    # reference faces
    if feat < 6:
        faces = [feat]
    else:
        proj = _BOX_FACES @ mn
        f1 = int(np.argmax(proj))
        minproj = proj[f1]
        maxdp = minproj * minproj
        best_edge, maxdp2, f2 = None, -10.0, None
        for (a, b) in _BOX_EDGES_FACES:
            en = _BOX_FACES[a] + _BOX_FACES[b]
            dp = float(en @ mn)
            if (a == f1 or b == f1) and dp * dp > maxdp2:
                maxdp2 = dp * dp
                f2 = b if a == f1 else a
            if dp > 0 and dp * dp > maxdp * (en @ en):
                maxdp = dp * dp / (en @ en)
                best_edge = (a, b)
        if best_edge is not None:
            a, b = best_edge
            faces = [a, b] if _BOX_FACES[a] @ mn > _BOX_FACES[b] @ mn else [b, a]
        else:
            faces = [f1] + ([f2] if f2 is not None else [])
    out = []
    rot = _rot_from_z(mn.astype(np.float64))
    tri2 = tri_l @ rot.T
    for f in faces:
        n0 = _BOX_FACES[f].astype(f32)
        poly = _box_face_polygon(f, h)
        poly2 = poly @ rot.T
        cand = []
        for j in range(len(poly)):
            if _contains2d(tri2, poly2[j]):
                v0 = poly[j]
                proj = v0 - tn * f32((v0 - tri_l[0]) @ tn)
                dr = v0 - proj
                cos = dr @ n0
                sq = dr @ dr
                if cos < 0:
                    if sq > cdist * cdist:
                        continue
                    cand.append((proj, -dr / np.sqrt(sq), np.sqrt(sq)))
                else:
                    cand.append((proj, dr / np.sqrt(sq) if sq > 0 else n0, -np.sqrt(sq)))
        for r in range(3):
            rA, rB = tri2[r], tri2[(r + 2) % 3]
            for j in range(len(poly)):
                hit = _seg_intersect(poly2[j], poly2[(j + 1) % len(poly)], rA, rB)
                if hit is None:
                    continue
                pA = rot.T @ hit[0]
                cp = rot.T @ hit[1]
                dr = pA - cp
                cos = dr @ n0
                sq = dr @ dr
                if cos < 0:
                    if sq > cdist * cdist:
                        continue
                    cand.append((cp, -dr / np.sqrt(sq), np.sqrt(sq)))
                else:
                    cand.append((cp, dr / np.sqrt(sq) if sq > 0 else n0, -np.sqrt(sq)))
        good = []
        for p, nrm, sp in cand:
            ok, bc = _bary_tri(tri_l[0], tri_l[1], tri_l[2], p)
            if ok:
                good.append((p.astype(f32), nrm.astype(f32), f32(sp), bc))
        if len(good) > 5:               # PhysX's contactReduce<false, true, 5> (femClothPrimitives.cu)
            good = contact_reduce5(good, mn.astype(f32))
        out += good
    return out


@dataclass
class RigidContacts:
    """Rigid-cloth contacts of one step (the narrowphase output and the prep of ``prepareRigidDbContact``)."""

    shape: np.ndarray
    body: np.ndarray
    is_vertex: np.ndarray
    elem: np.ndarray
    bary: np.ndarray
    point: np.ndarray
    normal: np.ndarray          # narrowphase normal (out of the rigid)
    pen: np.ndarray             # narrowphase separation
    rest: np.ndarray
    wakes: bool = False
    # prep
    n: np.ndarray = None        # solver normal (= -narrowphase)
    init_pen: np.ndarray = None
    t0: np.ndarray = None
    raXn: np.ndarray = None
    raXnF0: np.ndarray = None
    raXnF1: np.ndarray = None
    resp: np.ndarray = None
    respF0: np.ndarray = None
    respF1: np.ndarray = None
    inv_mass0: np.ndarray = None
    clamp: np.ndarray = None
    fric_r: np.ndarray = None
    comb: np.ndarray = None
    applied: np.ndarray = None  # (k, 2) accumulated normal / tangential multipliers
    active: np.ndarray = None

    @property
    def count(self):
        return len(self.shape)


def narrowphase_rigid(cloth, scene: RigidScene, arm=None) -> RigidContacts:
    """Contact generation between the cloth and every shape at the start of the step (PxgGpuNarrowphaseCore testSDKFemCloth*)."""
    x = cloth.x
    T = cloth.tris
    rec = dict(shape=[], body=[], is_vertex=[], elem=[], bary=[], point=[], normal=[], pen=[], rest=[])
    co_c, ro_c = float(cloth.contact_offset), float(cloth.rest_offset)

    def add(k, sh, isv, e, bc, p, n, pen):
        rec["shape"].append(k)
        rec["body"].append(sh.body)
        rec["is_vertex"].append(isv)
        rec["elem"].append(e)
        rec["bary"].append(bc)
        rec["point"].append(p)
        rec["normal"].append(n)
        rec["pen"].append(pen)
        rec["rest"].append(ro_c + sh.rest_offset)

    tlo = np.minimum(np.minimum(x[T[:, 0]], x[T[:, 1]]), x[T[:, 2]])
    thi = np.maximum(np.maximum(x[T[:, 0]], x[T[:, 1]]), x[T[:, 2]])
    for k, sh in enumerate(scene.shapes):
        R, p = scene.world_pose(k, arm)
        R = R.astype(f32)
        p = p.astype(f32)
        cd = f32(co_c + sh.resolved_contact_offset(cloth.s.dt))
        if sh.kind == BOX:
            ext = np.abs(R) @ np.asarray(sh.half, f32)
        else:
            ext = np.abs(R[:, 0]) * sh.half_height + sh.radius
        lo, hi = p - ext - cd, p + ext + cd
        # broadphase: the pair exists only if the cloth's broadphase bound overlaps the shape's bound inflated by its
        # contact offset; the cloth bound is refit in preIntegrate, after the broadphase of that step, so the broadphase of
        # step n sees the bound refit in step n - 1 (from the positions at the start of step n - 1)
        if cloth.bp_bound is not None:
            blo, bhi = cloth.bp_bound
            so = f32(sh.resolved_contact_offset(cloth.s.dt))
            if np.any(bhi < p - ext - so) or np.any(blo > p + ext + so):
                continue
        cand = np.nonzero(np.all((thi >= lo) & (tlo <= hi), axis=1))[0]
        if sh.kind == BOX:
            h = np.asarray(sh.half, f32)
            xl = ((x - p) @ R).astype(f32)                 # cloth_boxVertexContactGenLaunch (spherebox, radius 0)
            cl = np.clip(xl, -h, h)
            d = xl - cl
            l2 = dot(d, d)
            for i in np.nonzero(l2 < cd * cd)[0]:
                inside = np.all(np.abs(xl[i]) <= h)
                if inside:
                    ds = h - np.abs(cl[i])
                    ax = 2
                    if ds[0] <= ds[1] and ds[0] <= ds[2]:
                        ax = 0
                    elif ds[1] <= ds[2]:
                        ax = 1
                    nl = np.zeros(3, f32)
                    nl[ax] = 1.0 if cl[i][ax] >= 0 else -1.0
                    pen = -ds[ax]
                else:
                    ln = np.sqrt(l2[i])
                    nl = d[i] / ln
                    pen = ln
                nw = (R @ nl).astype(f32)
                add(k, sh, True, i, _f([1, 0, 0]), (x[i] - pen * nw).astype(f32), nw, f32(pen))
            for t in cand:
                tl = ((x[T[t]] - p) @ R).astype(f32)
                for pa, nl, sp, bc in box_triangle_contacts(tl, h, cd):
                    add(k, sh, False, t, bc, (R @ pa + p).astype(f32), (R @ nl).astype(f32), sp)
        elif sh.kind == CAPSULE:
            ax = R[:, 0]
            P0, Q0 = p + ax * f32(sh.half_height), p - ax * f32(sh.half_height)
            infl = f32(sh.radius) + cd
            for t in cand:
                a, b, c = x[T[t, 0]], x[T[t, 1]], x[T[t, 2]]
                sq, ts, u, v = distance_segment_triangle_sq(P0, Q0, a, b, c)
                if infl * infl > sq:
                    ps = P0 + (Q0 - P0) * ts
                    w = f32(1) - u - v
                    pt = a * w + b * u + c * v
                    d = pt - ps
                    ln = np.linalg.norm(d)
                    nrm = (d / ln).astype(f32) if ln > 0 else np.zeros(3, f32)
                    add(k, sh, False, t, _f([w, u, v]), (ps + f32(sh.radius) * nrm).astype(f32), nrm, f32(np.sqrt(sq)) - f32(sh.radius))
        elif sh.kind == SPHERE:
            infl = f32(sh.radius) + cd
            for t in cand:
                a, b, c = x[T[t, 0]], x[T[t, 1]], x[T[t, 2]]
                cp, ss, tt = closest_pt_point_triangle(p, a, b, c)
                d = cp - p
                sq = d @ d
                if infl * infl > sq:
                    dist = np.sqrt(sq)
                    nrm = d / dist if dist > 1e-8 else np.cross(b - a, c - a) / np.linalg.norm(np.cross(b - a, c - a))
                    add(k, sh, False, t, _f([1 - ss - tt, ss, tt]), (p + nrm * f32(sh.radius)).astype(f32), nrm.astype(f32), f32(dist - sh.radius))
    k = len(rec["shape"])
    c = RigidContacts(shape=np.array(rec["shape"], np.int64), body=np.array(rec["body"], np.int64),
                      is_vertex=np.array(rec["is_vertex"], bool), elem=np.array(rec["elem"], np.int64),
                      bary=np.array(rec["bary"], f32).reshape(k, 3), point=np.array(rec["point"], f32).reshape(k, 3),
                      normal=np.array(rec["normal"], f32).reshape(k, 3), pen=np.array(rec["pen"], f32),
                      rest=np.array(rec["rest"], f32))
    c.wakes = bool(k and (c.body >= 0).any())
    return c


def _ref_narrowphase(self, scene):
    return narrowphase_rigid(self, scene, self._arm)


def _prep_rigid(self, c: RigidContacts, arm):
    """``cloth_rigidContactPrepareLaunch`` / ``prepareRigidDbContact``."""
    k = c.count
    c.n = -c.normal
    pen = c.pen - c.rest
    T = self.tris
    ev, tv = _feat_index(c, T)
    dP = np.where(c.is_vertex[:, None], self.acc[ev], (self.acc[tv] * c.bary[:, :, None]).sum(axis=1)) if k else np.zeros((0, 3), f32)
    c.init_pen = (pen + dot(dP, c.n)).astype(f32)
    c.t0 = compute_basis(c.n)
    t1 = cross(c.n, c.t0)
    c.raXn = np.zeros((k, 3), f32)
    c.raXnF0 = np.zeros((k, 3), f32)
    c.raXnF1 = np.zeros((k, 3), f32)
    c.resp = np.zeros(k, f32)
    c.respF0 = np.zeros(k, f32)
    c.respF1 = np.zeros(k, f32)
    c.inv_mass0 = np.zeros(k, f32)
    c.clamp = np.full(k, self.pen_bias_clamp, f32)
    for b in np.unique(c.body[c.body >= 0]) if (k and arm is not None) else []:
        m = c.body == b
        Rb, pb = arm.body_pose0(b)
        W = arm.response(b)                     # 6 x 6: [lin; ang] velocity of the body origin per [force; torque]
        ra = (c.point[m] - pb).astype(f32)
        for out_r, out_s, d in ((c.raXn, c.resp, c.n), (c.raXnF0, c.respF0, c.t0), (c.raXnF1, c.respF1, t1)):
            rx = cross(ra, d[m])
            J = np.concatenate([d[m], rx], axis=1).astype(np.float64)
            out_r[m] = rx
            out_s[m] = np.einsum("ki,ij,kj->k", J, W, J).astype(f32)
        c.inv_mass0[m] = 1.0
        c.clamp[m] = max(self.pen_bias_clamp, f32(arm.pen_bias_clamp(b)))
    sh = [self._scene.shapes[i] for i in c.shape]
    c.fric_r = np.array([s.friction for s in sh], f32)
    c.comb = np.array([s.combine for s in sh], np.int64)
    c.applied = np.zeros((k, 2), f32)
    c.active = np.zeros(k, bool)


def _feat_index(c, T):
    ev = np.where(c.is_vertex, c.elem, 0)
    tv = T[np.where(c.is_vertex, 0, c.elem)]
    return ev, tv


def _read_db(self, c: RigidContacts, vel: bool, dt):
    """``PxgDeformablePart::readCloth``: (posDelta, linDelta) of every contact (bc-weighted)."""
    src = self.v if vel else self.acc
    ev, tv = _feat_index(c, self.tris)
    lin = np.where(c.is_vertex[:, None], src[ev], (src[tv] * c.bary[:, :, None]).sum(axis=1)).astype(f32)
    pos = np.where(c.is_vertex[:, None], self.acc[ev], (self.acc[tv] * c.bary[:, :, None]).sum(axis=1)).astype(f32)
    if vel:
        lin = lin * f32(dt)
    return pos, lin


def _rigid_state(c: RigidContacts, arm):
    k = c.count
    v = np.zeros((k, 3), f32)
    w = np.zeros((k, 3), f32)
    dl = np.zeros((k, 3), f32)
    da = np.zeros((k, 3), f32)
    if arm is not None:
        for b in np.unique(c.body[c.body >= 0]):
            m = c.body == b
            vb, wb, dlb, dab = arm.body_state(b)
            v[m], w[m], dl[m], da[m] = vb, wb, dlb, dab
    return v, w, dl, da


def _cn(self, c, vel, dt, rs, db):
    v, w, dl, da = rs
    pos, lin = db
    sep = c.init_pen + dot(dl, c.n) + dot(da, c.raXn) - dot(pos, c.n)
    rl = (np.zeros_like(dl) if vel else dl) - lin
    nv = dot(v, c.n) + dot(w, c.raXn)
    invdt = f32(1) / f32(dt)
    if vel:
        CN = nv + (np.maximum(f32(0), sep) + dot(rl, c.n)) * invdt
    else:
        CN = nv + np.maximum(c.clamp, sep * invdt)
    return CN.astype(f32), rl


def _solve_rigid(self, c: RigidContacts, arm, dt, vel: bool):
    """One pass of the rigid-cloth contacts: ``queryRigidClothContactReferenceCount``, ``solveRigidClothContact``,
    ``cloth_applyExternalDeltasLaunch``; the impulses go to the articulation (``accumulateRigidDeltas``, ``pushImpulse``)."""
    k = c.count
    if k == 0:
        return
    st = self.stats
    rs = _rigid_state(c, arm)
    db = _read_db(self, c, vel, dt)
    CN, _ = _cn(self, c, vel, dt, rs, db)
    c.active |= CN < 0
    act = c.active
    cnt = self.delta[:, 3]
    ev, tv = _feat_index(c, self.tris)
    for i in np.nonzero(act)[0]:
        if c.is_vertex[i]:
            cnt[c.elem[i]] += 1
        else:
            for q in range(3):
                if abs(c.bary[i, q]) > 1e-3:
                    cnt[tv[i, q]] += 1
    rcount = np.zeros(k, f32)
    for b in np.unique(c.body[(c.body >= 0) & act]):
        m = c.body == b
        rcount[m] = (m & act).sum()
    rcount[c.body < 0] = 1
    rcount[rcount == 0] = 1
    # solve
    v, w, dl, da = rs
    pos, lin = db
    invdt = f32(1) / f32(dt)
    wsplit = np.where(c.is_vertex[:, None], np.stack([self.w[ev] * cnt[ev], np.zeros(k, f32), np.zeros(k, f32)], -1),
                      self.w[tv] * cnt[tv]).astype(f32)
    bc = np.where(c.is_vertex[:, None], _f([1, 0, 0]), c.bary).astype(f32)
    fric_db = f32(self.s.dynamic_friction)
    CN, rl = _cn(self, c, vel, dt, rs, db)
    dinv = dot(bc * bc, wsplit)
    rld = (np.zeros_like(dl) if vel else dl)
    rad = (np.zeros_like(da) if vel else da)
    imp = {}
    for i in np.nonzero(act)[0]:
        ur = rcount[i] * c.resp[i] + dinv[i]
        inv = f32(1) / ur if ur > 0 else f32(0)
        acc = c.applied[i, 0]
        dln = max(-CN[i] * inv, -acc)
        acc = acc + dln
        f0 = c.t0[i]
        f1 = np.cross(c.n[i], f0).astype(f32)
        tv0 = f32(v[i] @ f0) + f32(w[i] @ c.raXnF0[i])
        tv1 = f32(v[i] @ f1) + f32(w[i] @ c.raXnF1[i])
        CT0 = (f32(f0 @ rl[i]) + f32(rad[i] @ c.raXnF0[i])) * invdt + tv0
        CT1 = (f32(f1 @ rl[i]) + f32(rad[i] @ c.raXnF1[i])) * invdt + tv1
        rt = CT0 * f0 + CT1 * f1
        t2 = f32(rt @ rt)
        dlt = f32(0)
        tang = np.zeros(3, f32)
        raXt = np.zeros(3, f32)
        if t2 > THRESH:
            tang = (rt / np.sqrt(t2)).astype(f32)
            fr0, fr1 = f32(tang @ f0), f32(tang @ f1)
            raXt = fr0 * c.raXnF0[i] + fr1 * c.raXnF1[i]
            u0 = rcount[i] * c.respF0[i] + dinv[i]
            u1 = rcount[i] * c.respF1[i] + dinv[i]
            i0 = f32(1) / u0 if u0 > 0 else f32(0)
            i1 = f32(1) / u1 if u1 > 0 else f32(0)
            l0, l1 = CT0 * i0, CT1 * i1
            mu = combine_scalars(c.fric_r[i], fric_db, c.comb[i])
            req = -np.sqrt(l0 * l0 + l1 * l1)
            lim = mu * acc
            tgt = max(c.applied[i, 1] + req, -lim)
            dlt = f32(tgt - c.applied[i, 1])
        if dln == 0 and dlt == 0:
            continue
        d = (-(dln * c.n[i] + dlt * tang) * f32(dt)).astype(f32)
        c.applied[i] = (acc, c.applied[i, 1] + dlt)
        if c.is_vertex[i]:
            if wsplit[i, 0] > 0:
                self.delta[c.elem[i], :3] += d * wsplit[i, 0]
        else:
            for q in range(3):
                wq = wsplit[i, q] * bc[i, q]
                if wq > 0:
                    self.delta[tv[i, q], :3] += d * wq
        b = c.body[i]
        if b >= 0 and c.inv_mass0[i] != 0:
            P = imp.setdefault(int(b), np.zeros(6))
            P[:3] += (c.n[i] * dln + tang * dlt) * c.inv_mass0[i]
            P[3:] += c.raXn[i] * dln + raXt * dlt
    st.rigid_contacts = k
    st.rigid_active = int(act.sum())
    self.apply_external_delta(dt, vel)
    if arm is not None and imp:
        arm.apply_impulses(imp)
        for b, P in imp.items():
            st.link_impulse[b] = st.link_impulse.get(b, np.zeros(6)) + P


def _apply_external_delta(self, dt, vel: bool):
    """``cloth_applyExternalDeltasLaunch``: divide by the reference count, add to the velocity (and the position and the
    accumulated delta in position iterations), clear."""
    m = self.delta[:, 3] != 0
    d = (self.delta[m, :3] * (f32(1) / self.delta[m, 3])[:, None]).astype(f32)
    self.v[m] += d * (f32(1) / f32(dt))
    if not vel:
        self.x[m] += d
        self.acc[m] += d
    self.delta[:] = 0


IsaacClothRef.narrowphase = _ref_narrowphase
IsaacClothRef.prep_rigid_contacts = lambda self, c, arm: _prep_rigid(self, c, arm)
IsaacClothRef.solve_rigid_contacts = lambda self, c, arm, dt, vel: _solve_rigid(self, c, arm, dt, vel)
IsaacClothRef.apply_external_delta = _apply_external_delta


# ================================================================================================ self-collision
def closest_pt_line_line(x0, x1, x2, x3):
    """deformableCollision.cuh ``closestPtLineLine`` (vectorised): valid, s, t, distSq."""
    r0, r1, d = x1 - x0, x3 - x2, x2 - x0
    l0, l1 = dot(r0, r0), dot(r1, r1)
    n = len(x0)
    s = np.zeros(n, f32)
    t = np.zeros(n, f32)
    dsq = dot(d, d)
    valid = np.zeros(n, bool)
    deg = (l0 < 1e-18) | (l1 < 1e-18)
    L0, L1 = np.sqrt(np.where(deg, 1, l0)).astype(f32), np.sqrt(np.where(deg, 1, l1)).astype(f32)
    u0, u1 = r0 / L0[:, None], r1 / L1[:, None]
    cos = np.abs(dot(u0, u1))
    par = ~deg & (cos > f32(0.9999))
    tp = dot(x0 - x2, r1) / np.where(deg, 1, l1)
    p1 = x2 + r1 * tp[:, None]
    dpar = dot(p1 - x0, p1 - x0)
    a01 = -dot(u0, u1)
    b0 = dot(u0, d) / L0
    b1 = -dot(u1, d) / L1
    det = f32(1) - a01 * a01
    gen = ~deg & ~par & (det >= 1e-9)
    inv = f32(1) / np.where(gen, det, 1)
    sg = (b0 - b1 * a01) * inv
    tg = (b1 - a01 * b0) * inv
    pg0 = x0 + sg[:, None] * r0
    pg1 = x2 + tg[:, None] * r1
    s = np.where(gen, sg, 0).astype(f32)
    t = np.where(gen, tg, np.where(par, tp, 0)).astype(f32)
    dsq = np.where(gen, dot(pg1 - pg0, pg1 - pg0), np.where(par, dpar, dsq)).astype(f32)
    valid = gen
    return valid, s, t, dsq


def closest_pt_edge_edge_dist2(x0, x1, x2, x3):
    """``closestPtEdgeEdge`` squared distance (for the exact rest-distance filter)."""
    valid, s, t, d2 = closest_pt_line_line(x0, x1, x2, x3)
    out = d2.astype(np.float64)
    for i in np.nonzero(valid & ((s < 0) | (s > 1) | (t < 0) | (t > 1)))[0]:
        def pe(v, a, b):
            r = b - a
            dd = r @ r
            return np.clip(r @ (v - a) / dd, 0, 1) if dd > 0 else 0.5
        w = [pe(x0[i], x2[i], x3[i]), pe(x1[i], x2[i], x3[i]), pe(x2[i], x0[i], x1[i]), pe(x3[i], x0[i], x1[i])]
        cands = [(0, w[0]), (1, w[1]), (w[2], 0), (w[3], 1)]
        out[i] = min(np.sum(((x0[i] * (1 - sc) + x1[i] * sc) - (x2[i] * (1 - tc) + x3[i] * tc)) ** 2) for sc, tc in cands)
    return out


def _pt_tri_batch(p, a, b, c):
    s = np.zeros(len(p), f32)
    t = np.zeros(len(p), f32)
    q = np.zeros_like(p)
    for i in range(len(p)):
        q[i], s[i], t[i] = closest_pt_point_triangle(p[i], a[i], b[i], c[i])
    return q, s, t


def _self_midphase(self):
    """``cloth_selfCollisionMidphaseCoreVT`` / ``EE`` and the exact filter of ``cloth_clothContactPrepareLaunch``."""
    from scipy.spatial import cKDTree
    x, T, X = self.x, self.tris, self.X
    cd = f32(2) * self.contact_offset
    fd2 = self.filter_dist * self.filter_dist
    cen = x[T].mean(axis=1)
    rad = np.sqrt(((x[T] - cen[:, None]) ** 2).sum(-1)).max()
    tree = cKDTree(cen)
    lo = np.minimum(np.minimum(x[T[:, 0]], x[T[:, 1]]), x[T[:, 2]]) - cd
    hi = np.maximum(np.maximum(x[T[:, 0]], x[T[:, 1]]), x[T[:, 2]]) + cd
    vt = []
    for v, lst in enumerate(tree.query_ball_point(x, rad + cd)):
        for t in lst:
            tv = T[t]
            if v in tv:
                continue
            if not (np.all(x[v] >= lo[t]) and np.all(x[v] <= hi[t])):
                continue
            q, _, _ = closest_pt_point_triangle(x[v], x[tv[0]], x[tv[1]], x[tv[2]])
            d2 = float(np.sum((x[v] - q) ** 2))
            if not (d2 < cd * cd and d2 > 1e-14):
                continue
            rd = min(float(np.sum((X[tv[k]] - X[v]) ** 2)) for k in range(3))
            if rd > fd2:
                vt.append((v, t))
    vt = np.array(vt, np.int64).reshape(-1, 2)
    if len(vt):                       # exact rest filter
        rv = X[vt[:, 0]]
        tv = T[vt[:, 1]]
        q, _, _ = _pt_tri_batch(rv, X[tv[:, 0]], X[tv[:, 1]], X[tv[:, 2]])
        vt = vt[dot(rv - q, rv - q) > fd2]
    ee = []
    own = self.topo.own
    tlo = np.minimum(np.minimum(x[T[:, 0]], x[T[:, 1]]), x[T[:, 2]])
    thi = np.maximum(np.maximum(x[T[:, 0]], x[T[:, 1]]), x[T[:, 2]])
    owned = self.topo.tris_owned
    pairs = tree.query_pairs(2 * rad + cd)
    nb = {}
    for a, b in pairs:
        nb.setdefault(a, []).append(b)
        nb.setdefault(b, []).append(a)
    for t0 in owned:
        if not own[t0]:
            continue
        b0lo, b0hi = tlo[t0] - cd, thi[t0] + cd
        for t1 in nb.get(t0, []):
            if not (t0 > t1) or not own[t1]:
                continue
            if np.any(thi[t1] < b0lo) or np.any(tlo[t1] > b0hi):
                continue
            for e1 in range(3):
                if not (own[t1] >> e1) & 1:
                    continue
                a1, b1 = T[t1, e1], T[t1, (e1 + 1) % 3]
                for e0 in range(3):
                    if not (own[t0] >> e0) & 1:
                        continue
                    a0, b0 = T[t0, e0], T[t0, (e0 + 1) % 3]
                    if a0 in (a1, b1) or b0 in (a1, b1):
                        continue
                    valid, s, t, d2 = closest_pt_line_line(x[[a0]], x[[b0]], x[[a1]], x[[b1]])
                    s, t, d2 = s[0], t[0], d2[0]
                    if s < BARY_T or s > 1 - BARY_T or t < BARY_T or t > 1 - BARY_T:
                        continue
                    if d2 < cd * cd and d2 > 1e-14:
                        rd = min(float(np.sum((X[i] - X[j]) ** 2)) for i in (a0, b0) for j in (a1, b1))
                        if rd > fd2:
                            ee.append((t0, e0, t1, e1))
    ee = np.array(ee, np.int64).reshape(-1, 4)
    if len(ee):
        i0 = T[ee[:, 0], ee[:, 1]]
        i1 = T[ee[:, 0], (ee[:, 1] + 1) % 3]
        i2 = T[ee[:, 2], ee[:, 3]]
        i3 = T[ee[:, 2], (ee[:, 3] + 1) % 3]
        ee = ee[closest_pt_edge_edge_dist2(X[i0], X[i1], X[i2], X[i3]) > fd2]
    self.vt, self.ee = vt, ee


def _vt_geom(self):
    """``computeClothClothVTContact`` for every VT pair: valid, weights (4), normalFromDisp, disp, vertex indices."""
    x, T = self.x, self.tris
    if len(self.vt) == 0:
        return None
    iv = np.c_[self.vt[:, 0], T[self.vt[:, 1]]]
    x0, x1, x2, x3 = (x[iv[:, k]] for k in range(4))
    _, s, t = _pt_tri_batch(x0, x1, x2, x3)
    r = f32(1) - s - t
    W = np.stack([np.ones_like(r), -r, -s, -t], -1).astype(f32)
    disp = W[:, 0:1] * x0 + W[:, 1:2] * x1 + W[:, 2:3] * x2 + W[:, 3:4] * x3
    d2 = dot(disp, disp)
    rd = f32(2) * self.rest_offset
    ok = d2 <= rd * rd
    nrm = np.zeros_like(disp)
    small = d2 < NORMAL_FALLBACK_DISTSQ
    tn = cross(x2 - x1, x3 - x1)
    tl = dot(tn, tn)
    ok &= ~(small & (tl < THRESH))
    tn = tn / np.sqrt(np.where(tl > 0, tl, 1))[:, None]
    tn = np.where((dot(tn, x0 - x1) < 0)[:, None], -tn, tn)
    nrm = np.where(small[:, None], tn, disp / np.sqrt(np.where(d2 > 0, d2, 1))[:, None])
    return ok, W, nrm.astype(f32), disp, iv


def _ee_geom(self):
    x, T = self.x, self.tris
    if len(self.ee) == 0:
        return None
    e = self.ee
    iv = np.c_[T[e[:, 0], e[:, 1]], T[e[:, 0], (e[:, 1] + 1) % 3], T[e[:, 2], e[:, 3]], T[e[:, 2], (e[:, 3] + 1) % 3]]
    x0, x1, x2, x3 = (x[iv[:, k]] for k in range(4))
    valid, s, t, d2 = closest_pt_line_line(x0, x1, x2, x3)
    outside = (s < BARY_T) | (s > 1 - BARY_T) | (t < BARY_T) | (t > 1 - BARY_T)
    W = np.stack([1 - s, s, -(1 - t), -t], -1).astype(f32)
    disp = W[:, 0:1] * x0 + W[:, 1:2] * x1 + W[:, 2:3] * x2 + W[:, 3:4] * x3
    dd = dot(disp, disp)
    rd = f32(2) * self.rest_offset
    ok = ~outside & (dd <= rd * rd)
    small = d2 < NORMAL_FALLBACK_DISTSQ
    ok &= ~(small & ~valid)
    en = cross(x1 - x0, x3 - x2)
    el = dot(en, en)
    ok &= ~(small & (el < THRESH))
    nrm = np.where(small[:, None], en / np.sqrt(np.where(el > 0, el, 1))[:, None], disp / np.sqrt(np.where(d2 > 0, d2, 1))[:, None])
    W = np.where(valid[:, None], W, _f([0.5, 0.5, -0.5, -0.5])).astype(f32)
    return ok, W, nrm.astype(f32), disp, iv


def _cc_pass(self, geom, ee: bool, dt, vel: bool):
    """Count pass (activation, magnitude-weighted reference counts), solve pass (``solveDbDbContact``) and apply."""
    if geom is None:
        return 0
    ok, W, nfd, disp, iv = geom
    cnt = self.delta[:, 3]
    idx = np.nonzero(ok)[0]
    for i in idx:
        for q in range(4):
            if abs(W[i, q]) > 1e-3:
                cnt[iv[i, q]] += abs(W[i, q])
    rd = f32(2) * self.rest_offset
    mu = f32(self.s.dynamic_friction)
    invdt = f32(1) / f32(dt)
    for i in idx:
        v4 = iv[i]
        nrm = -nfd[i]
        if ee:
            bc0, bc1 = np.array([W[i, 0], W[i, 1]], f32), np.array([-W[i, 2], -W[i, 3]], f32)
            s0, s1 = [0, 1], [2, 3]
        else:
            bc0, bc1 = np.array([1.0], f32), np.array([-W[i, 1], -W[i, 2], -W[i, 3]], f32)
            s0, s1 = [0], [1, 2, 3]
        im0 = np.array([cnt[v4[q]] * self.w[v4[q]] for q in s0], f32)
        im1 = np.array([cnt[v4[q]] * self.w[v4[q]] for q in s1], f32)
        if not vel:
            pv = self.prev_cp[v4, :3]
            dx = self.x[v4] - pv
            l0 = (bc0[:, None] * dx[s0]).sum(0)
            l1 = (bc1[:, None] * dx[s1]).sum(0)
            rel = (W[i][:, None] * dx).sum(0)
            init = f32((disp[i] - rel) @ nfd[i]) - rd
            p0, p1 = l0, l1
        else:
            init = f32(disp[i] @ nfd[i]) - rd
            vv = self.v[v4]
            l0 = (bc0[:, None] * vv[s0]).sum(0) * f32(dt)
            l1 = (bc1[:, None] * vv[s1]).sum(0) * f32(dt)
            p0 = p1 = np.zeros(3, f32)
        rl = l1 - l0
        sep = init + f32((p1 - p0) @ nrm)
        if vel:
            CN = (max(f32(0), sep) + f32(rl @ nrm)) * invdt
        else:
            CN = max(self.pen_bias_clamp, sep * invdt)
        if not CN < 0:
            continue
        ur = f32((bc0 * bc0) @ im0) + f32((bc1 * bc1) @ im1)
        inv = f32(1) / ur if ur > 1e-16 else f32(0)
        dln = -CN * inv
        tdir = rl - nrm * f32(rl @ nrm)
        tl = np.linalg.norm(tdir)
        tdir = tdir / tl if tl > 0 else tdir
        req = -f32(tl) * invdt * inv
        dlt = max(req, -dln * mu)
        if dln == 0 and dlt == 0:
            continue
        d = (-(dln * nrm + dlt * tdir) * f32(dt)).astype(f32)
        for q, bq, mq in zip(s0, bc0, im0):
            if mq * bq > 0:
                self.delta[v4[q], :3] += d * (mq * bq)
        for q, bq, mq in zip(s1, bc1, im1):
            if mq * bq > 0:
                self.delta[v4[q], :3] -= d * (mq * bq)
    self.apply_external_delta(dt, vel)
    return len(idx)


def _self_collision_position(self, it, dts):
    """Pair refresh (adaptive: when a vertex moved more than the contact offset since the last refresh; fixed: every
    ceil(n / updates) sub-steps) then VT and EE passes (``solveClothClothCollision``, ``collision_substeps`` times)."""
    s = self.s
    st = self.stats
    if s.pair_updates() == 0:
        moved = dot(self.x - self.prev_cp[:, :3], self.x - self.prev_cp[:, :3])
        update = bool(np.any(self.prev_cp[:, 3] == 0) or np.any(moved > self.contact_offset * self.contact_offset))
    else:
        div = max(1, int(math.ceil(s.pos_iters / s.pair_updates())))
        update = it % div == 0
    if update:
        self.prev_cp[:, :3] = self.x
        self.prev_cp[:, 3] = 1
        _self_midphase(self)
        st.pair_updates += 1
    st.vt_pairs, st.ee_pairs = len(self.vt), len(self.ee)
    for _ in range(max(1, s.collision_substeps)):
        _cc_pass(self, _vt_geom(self), False, dts, False)
        _cc_pass(self, _ee_geom(self), True, dts, False)


def _self_collision_velocity(self, dts):
    _cc_pass(self, _vt_geom(self), False, dts, True)
    _cc_pass(self, _ee_geom(self), True, dts, True)


IsaacClothRef.self_collision_position = _self_collision_position
IsaacClothRef.self_collision_velocity = _self_collision_velocity
