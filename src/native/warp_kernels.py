"""Warp functions shared by the MPM and LBM Warp engines (imports Warp: load only when the backend is used).

Kinematic oriented boxes on the device: centre ``c`` (vec3d), rotation ``R`` (mat33d, columns = box
axes), half extents ``h``, velocity ``v``, angular velocity ``w`` (float64), as ``rsim::OrientedBox``.
"""

from __future__ import annotations

from .warp_util import warp

wp = warp()

f64 = wp.float64


@wp.func
def rotvec_to_matrix_d(r: wp.vec3d) -> wp.mat33d:
    th = wp.length(r)
    if th < f64(1.0e-14):
        return wp.identity(n=3, dtype=f64)
    k = r / th
    c = wp.cos(th)
    s = wp.sin(th)
    C = f64(1.0) - c
    return wp.mat33d(c + k[0] * k[0] * C, k[0] * k[1] * C - k[2] * s, k[0] * k[2] * C + k[1] * s,
                     k[1] * k[0] * C + k[2] * s, c + k[1] * k[1] * C, k[1] * k[2] * C - k[0] * s,
                     k[2] * k[0] * C - k[1] * s, k[2] * k[1] * C + k[0] * s, c + k[2] * k[2] * C)


@wp.func
def orthonormalize_d(R: wp.mat33d) -> wp.mat33d:
    c0 = wp.vec3d(R[0, 0], R[1, 0], R[2, 0])
    c1 = wp.vec3d(R[0, 1], R[1, 1], R[2, 1])
    c0 = c0 / wp.length(c0)
    c1 = c1 - wp.dot(c0, c1) * c0
    c1 = c1 / wp.length(c1)
    c2 = wp.cross(c0, c1)
    return wp.mat33d(c0[0], c1[0], c2[0], c0[1], c1[1], c2[1], c0[2], c1[2], c2[2])


@wp.func
def integrate_box(c: wp.array(dtype=wp.vec3d), R: wp.array(dtype=wp.mat33d), v: wp.array(dtype=wp.vec3d),
                  w: wp.array(dtype=wp.vec3d), k: int, dt: f64):
    """Advance box ``k`` by ``dt`` (``OrientedBox::integrate``)."""
    c[k] = c[k] + dt * v[k]
    wk = w[k]
    if wk[0] != f64(0.0) or wk[1] != f64(0.0) or wk[2] != f64(0.0):
        R[k] = orthonormalize_d(rotvec_to_matrix_d(dt * wk) * R[k])


@wp.func
def rotvec_to_matrix_series_d(r: wp.vec3d) -> wp.mat33d:
    """:func:`rotvec_to_matrix_d` with the series of sin(t)/t and (1 - cos(t))/t^2 for small angles t <= 1e-3
    (the rotation of a box in one MPM sub-step), exact to round-off, without the double precision
    trigonometric functions (slow on GPUs with few float64 units)."""
    th2 = wp.dot(r, r)
    if th2 > f64(1.0e-6):
        return rotvec_to_matrix_d(r)
    a = f64(1.0) - th2 / f64(6.0) * (f64(1.0) - th2 / f64(20.0))
    b = f64(0.5) * (f64(1.0) - th2 / f64(12.0) * (f64(1.0) - th2 / f64(30.0)))
    K = wp.mat33d(f64(0.0), -r[2], r[1], r[2], f64(0.0), -r[0], -r[1], r[0], f64(0.0))
    return wp.identity(n=3, dtype=f64) + a * K + b * (K * K)


@wp.func
def integrate_box_series(c: wp.array(dtype=wp.vec3d), R: wp.array(dtype=wp.mat33d), v: wp.array(dtype=wp.vec3d),
                         w: wp.array(dtype=wp.vec3d), k: int, dt: f64):
    """:func:`integrate_box` with :func:`rotvec_to_matrix_series_d`."""
    c[k] = c[k] + dt * v[k]
    wk = w[k]
    if wk[0] != f64(0.0) or wk[1] != f64(0.0) or wk[2] != f64(0.0):
        R[k] = orthonormalize_d(rotvec_to_matrix_series_d(dt * wk) * R[k])


@wp.func
def box_local(R: wp.mat33d, d: wp.vec3d) -> wp.vec3:
    """``R^T d`` as float32 (``d``: point minus box centre, float64)."""
    return wp.vec3(wp.float32(R[0, 0] * d[0] + R[1, 0] * d[1] + R[2, 0] * d[2]),
                   wp.float32(R[0, 1] * d[0] + R[1, 1] * d[1] + R[2, 1] * d[2]),
                   wp.float32(R[0, 2] * d[0] + R[1, 2] * d[1] + R[2, 2] * d[2]))


@wp.func
def mat_f32(R: wp.mat33d) -> wp.mat33:
    return wp.mat33(wp.float32(R[0, 0]), wp.float32(R[0, 1]), wp.float32(R[0, 2]),
                    wp.float32(R[1, 0]), wp.float32(R[1, 1]), wp.float32(R[1, 2]),
                    wp.float32(R[2, 0]), wp.float32(R[2, 1]), wp.float32(R[2, 2]))


@wp.func
def vec_f32(a: wp.vec3d) -> wp.vec3:
    return wp.vec3(wp.float32(a[0]), wp.float32(a[1]), wp.float32(a[2]))


@wp.func
def box_inside(q: wp.vec3, h: wp.vec3) -> bool:
    """``q``: point in the box frame."""
    return wp.abs(q[0]) <= h[0] and wp.abs(q[1]) <= h[1] and wp.abs(q[2]) <= h[2]


# --------------------------------------------------------------------------------------------- warp-level reduction
# Scatter-add with a reduction across the lanes of a CUDA warp first: lanes whose keys are equal and
# adjacent in the warp (e.g. particles sorted by grid cell, which write the same 27 nodes) are summed
# with shuffles and one lane per run issues the atomic (or one per 2^max_steps lanes), a 16-byte vector
# atomic on sm_90 and newer (one transaction instead of four scalar ones). Correct for any order of the keys
# (a run is a maximal group of equal adjacent keys); the gain comes from sorting. Not covered by
# Warp's deterministic mode (use wp.atomic_add there). See Gao et al., "GPU optimization of material
# point methods", ACM TOG 37(6), 2018, for the idea of warp-level reductions in MPM P2G.

_SEG_INFO = r"""
#if defined(__CUDA_ARCH__)
    unsigned mask = __activemask();
    int lane = threadIdx.x & 31;
    int prev = __shfl_up_sync(mask, key, 1);
    bool head = lane == 0 || !((mask >> (lane - 1)) & 1u) || prev != key;
    unsigned H = __ballot_sync(mask, head);
    unsigned above = (lane == 31) ? 0u : (H & (0xffffffffu << (lane + 1)));
    int hi = 31 - __clz(mask);
    int last = above ? (__ffs(above) - 2) : hi;
    unsigned below = H & (lane == 31 ? 0xffffffffu : ((2u << lane) - 1u));
    int first = 31 - __clz(below);
    int maxlen = __reduce_max_sync(mask, last - first + 1);
    // at most max_steps shuffle steps: a run longer than 2^max_steps lanes issues one atomic per
    // 2^max_steps lanes (5: the whole run)
    int steps = 0;
    while ((1 << steps) < maxlen && steps < max_steps) steps++;
    bool issue = ((lane - first) & ((1 << steps) - 1)) == 0;
    return (last << 8) | ((issue ? 1 : 0) << 7) | steps;
#else
    return 128;
#endif
"""

_SEG_ADD4 = r"""
#if defined(__CUDA_ARCH__)
    unsigned mask = __activemask();
    int lane = threadIdx.x & 31;
    int last = info >> 8;
    int steps = info & 127;
    float a0 = val[0], a1 = val[1], a2 = val[2], a3 = val[3];
    for (int s = 0; s < steps; ++s) {
        int d = 1 << s;
        float b0 = __shfl_down_sync(mask, a0, d);
        float b1 = __shfl_down_sync(mask, a1, d);
        float b2 = __shfl_down_sync(mask, a2, d);
        float b3 = __shfl_down_sync(mask, a3, d);
        if (lane + d <= last) { a0 += b0; a1 += b1; a2 += b2; a3 += b3; }
    }
    if (info & 128) {
        float* p = (float*)wp::address(g, k, j, i);
#if __CUDA_ARCH__ >= 900
        atomicAdd((float4*)p, make_float4(a0, a1, a2, a3));
#else
        atomicAdd(p, a0); atomicAdd(p + 1, a1); atomicAdd(p + 2, a2); atomicAdd(p + 3, a3);
#endif
    }
#else
    wp::vec_t<4, float>* p = wp::address(g, k, j, i);
    *p = *p + val;
#endif
"""


@wp.func_native(_SEG_INFO)
def seg_info(key: int, max_steps: int) -> int:
    """Run of equal adjacent ``key`` in the warp: ``(last lane of the run << 8) | (this lane issues the atomic << 7)
    | shuffle steps`` (call with all lanes of the warp converged)."""
    ...


@wp.func_native(_SEG_ADD4)
def seg_add4(g: wp.array3d(dtype=wp.vec4), k: int, j: int, i: int, val: wp.vec4, info: int):
    """``g[k, j, i] += val`` summed over the run of :func:`seg_info` (warp-converged call)."""
    ...


_WARP_MAX = r"""
#if defined(__CUDA_ARCH__)
    unsigned mask = __activemask();
    unsigned u = __reduce_max_sync(mask, __float_as_uint(val));
    if ((int)(threadIdx.x & 31) == __ffs(mask) - 1)
        atomicMax((unsigned int*)wp::address(a, i), u);
#else
    float* p = wp::address(a, i);
    if (val > *p) *p = val;
#endif
"""


@wp.func_native(_WARP_MAX)
def warp_max_nonneg(a: wp.array(dtype=float), i: int, val: float):
    """``a[i] = max(a[i], val)`` for ``val >= 0`` and ``a >= 0``: maximum over the CUDA warp first, then one
    atomic per warp (on the float bits as unsigned integers, monotonic for non-negative floats)."""
    ...
