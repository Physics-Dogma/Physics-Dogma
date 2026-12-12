"""Warp (NVIDIA GPU) implementation of the free-surface D3Q19 LBM engine: :class:`WarpLBMSolver`.

Same physics and interface as the C++ engine (``cpp/src/lbm.cpp``; interface in
:mod:`src.native.engine_api`): TRT / BGK collision with a Smagorinsky eddy viscosity and Guo forcing,
mass-tracking free surface (Koerner et al. 2005 / Thuerey 2007) with the surface hydrostatic gas
pressure, degenerate interface reset, cell conversion with excess-mass redistribution, droplets
(single cells and small fragments) as ballistic particles, half-way bounce-back with moving oriented
boxes (moving-wall term, Galilean-invariant momentum exchange forces), and the displacement-pool
bookkeeping that conserves the liquid mass with moving obstacles.

GPU specifics:

* float32 per-cell arithmetic (the C++ engine computes locally in double); obstacle poses, the pool and
  the other mass counters, droplets and the force accumulators are float64.
* Every phase of a step runs on the device, so ``step(n)`` needs no host round trip; steps are
  replayed from captured CUDA graphs. Parameters (``tau0``, ``g_lat``, ...) live in a small device
  array uploaded when they change.
* The scatter operations of the C++ engine (neighbour flag updates, excess mass) are written as
  gathers, which keeps the lattice update deterministic; the force, mass-counter and pool sums use
  float64 atomics (round-off-level run-to-run differences only); droplets are advanced by a single
  device thread in creation order (the creation order of droplets born in the same step can differ
  between runs).
* Field accessors return read-only host snapshots (see :mod:`src.native.engine_api`).
"""

from __future__ import annotations

import threading
import time as _time

import numpy as np

from ..native.warp_util import available, box_arrays_f64, device, device_label, warp  # noqa: F401

wp = warp()
wp.set_module_options({"max_unroll": 20})

from . import warp_refine as rf  # noqa: E402  (two-level grid refinement kernels)

f64 = wp.float64


# kinematic oriented boxes (local copies of the functions in src/native/warp_kernels.py, so that this engine
# does not depend on the MPM engine's module)
@wp.func
def _rotvec_to_matrix_d(r: wp.vec3d) -> wp.mat33d:
    th = wp.length(r)
    if th < f64(1.0e-14):
        return wp.identity(n=3, dtype=f64)
    if th < f64(1.0e-2):
        # small angle (one lattice step): R = I + a [r]x + b [r]x^2, a = sin(th) / th, b = (1 - cos th) / th^2
        # by their series (error th^6 / 5040 < 2e-16): no float64 sin / cos / division, slow on GeForce GPUs
        t2 = th * th
        a = f64(1.0) - t2 * f64(1.0 / 6.0) * (f64(1.0) - t2 * f64(0.05))
        b = f64(0.5) - t2 * f64(1.0 / 24.0) * (f64(1.0) - t2 * f64(1.0 / 30.0))
        x = r[0]
        y = r[1]
        z = r[2]
        return wp.mat33d(f64(1.0) - b * (y * y + z * z), b * x * y - a * z, b * x * z + a * y,
                         b * x * y + a * z, f64(1.0) - b * (x * x + z * z), b * y * z - a * x,
                         b * x * z - a * y, b * y * z + a * x, f64(1.0) - b * (x * x + y * y))
    k = r / th
    c = wp.cos(th)
    s = wp.sin(th)
    C = f64(1.0) - c
    return wp.mat33d(c + k[0] * k[0] * C, k[0] * k[1] * C - k[2] * s, k[0] * k[2] * C + k[1] * s,
                     k[1] * k[0] * C + k[2] * s, c + k[1] * k[1] * C, k[1] * k[2] * C - k[0] * s,
                     k[2] * k[0] * C - k[1] * s, k[2] * k[1] * C + k[0] * s, c + k[2] * k[2] * C)


@wp.func
def _orthonormalize_d(R: wp.mat33d) -> wp.mat33d:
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
        R[k] = _orthonormalize_d(_rotvec_to_matrix_d(dt * wk) * R[k])


@wp.func
def vec_f32(a: wp.vec3d) -> wp.vec3:
    return wp.vec3(wp.float32(a[0]), wp.float32(a[1]), wp.float32(a[2]))

Q = 19
LANES = 16  # lanes of the device sums (atomics spread over lanes; _lane_sum is written for 16)
DCAP = 1 << 16  # droplet capacity

_CX = (0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0)
_CY = (0, 0, 0, 1, -1, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 1, -1)
_CZ = (0, 0, 0, 0, 0, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0, -1, 1, -1, 1)
_W = (1 / 3,) + (1 / 18,) * 6 + (1 / 36,) * 12
_OPP = (0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17)

vec19 = wp.types.vector(length=Q, dtype=wp.float32)
ivec19 = wp.types.vector(length=Q, dtype=wp.int32)
CX = wp.constant(ivec19(*_CX))
CY = wp.constant(ivec19(*_CY))
CZ = wp.constant(ivec19(*_CZ))
WQ = wp.constant(vec19(*_W))
OPP = wp.constant(ivec19(*_OPP))
W0 = wp.constant(1.0 / 3.0)

FL, IF, GS, SO, MV, NOF, NOG, PT = 1, 2, 4, 8, 16, 32, 64, 128
NPORT = 4  # ports (velocity wall cells, mass sources and sinks), as LBM_MAX_PORTS in lbm.hpp
T_TO_FLUID, T_TO_GAS, T_NEW_IF, T_FLUID_TO_IF, T_DROP, T_CLIP = 1, 2, 4, 8, 16, 32
KAPPA = wp.constant(1e-3)
KAPPA_L = wp.constant(0.1)
FRAG_NB = wp.constant(3)  # droplet fragments: at most this many interface neighbours (a sheet has more)

# device parameters (float32): see WarpLBMSolver._params
_P_TAU, _P_CS, _P_TRT, _P_LAM, _P_GX, _P_GY, _P_GZ, _P_UC, _P_POOLR, _P_WGRAV, _P_SHYD, _P_FS, _P_TFLOOR, _P_WM = range(14)
NPRM = 14
# device scalars (float64)
(_S_POOL, _S_LOST, _S_OBST, _S_SPREAD, _S_INJ, _S_DROPPED, _S_CLAMPED, _S_PMODE, _S_PSHARE, _S_PAMT, _S_NIF,
 _S_MFL, _S_TOTAL) = range(13)
_S_PORT0 = 16  # cumulative mass through each port (NPORT entries)
NSC = 20

# active tiles: the interior lattice is cut into tiles of TX x TY x TZ cells (x fastest inside a tile, so a
# warp reads rows of 8 consecutive floats); every step only the tiles that hold liquid (list A), those
# within one cell of an interface cell (list D) and those a moving obstacle covers or has covered (list V)
# are processed (see WarpLBMSolver._launch_step)
TX, TY, TZ = 8, 4, 4
TS = TX * TY * TZ
assert (TX, TY, TZ) == (rf.TX, rf.TY, rf.TZ)
TXc = wp.constant(TX)
TYc = wp.constant(TY)
TZc = wp.constant(TZ)
TSc = wp.constant(TS)
L_V, L_A, L_D = 0, 1, 2


def device_name() -> str:
    return device_label()


# --------------------------------------------------------------------------------------------- helpers


@wp.func
def _tile_xyz(t: int, lane: int, ntx: int, nty: int) -> wp.vec3i:
    """Interior cell (x0, y0, z0) of thread ``lane`` of tile ``t``."""
    tx = t % ntx
    r = t / ntx
    ty = r % nty
    tz = r / nty
    return wp.vec3i(tx * TXc + lane % TXc, ty * TYc + (lane / TXc) % TYc, tz * TZc + lane / (TXc * TYc))


@wp.func
def _tile_of(x0: int, y0: int, z0: int, ntx: int, nty: int) -> int:
    return x0 / TXc + ntx * (y0 / TYc + nty * (z0 / TZc))


@wp.func
def _wrap_axis(a: int, n: int, p: int) -> int:
    # interior index a of an axis of n cells (periodic p): -1 outside a closed axis
    r = a
    if a < 0 or a >= n:
        r = -1
        if p != 0:
            r = (a + n) % n
    return r


@wp.func
def _off(i: int, NX: int, NY: int) -> int:
    return CX[i] + NX * (CY[i] + NY * CZ[i])


@wp.func
def _nbw(x: int, y: int, z: int, i: int, NX: int, NY: int, dims: wp.vec3i, per: wp.vec3i) -> int:
    """Neighbour ``i`` of interior cell (x, y, z) with the periodic wrap of ``LBMSolver::nb``."""
    xx = x + CX[i]
    yy = y + CY[i]
    zz = z + CZ[i]
    if per[0] != 0:
        if xx == 0:
            xx = dims[0]
        elif xx == dims[0] + 1:
            xx = 1
    if per[1] != 0:
        if yy == 0:
            yy = dims[1]
        elif yy == dims[1] + 1:
            yy = 1
    if per[2] != 0:
        if zz == 0:
            zz = dims[2]
        elif zz == dims[2] + 1:
            zz = 1
    return xx + NX * (yy + NY * zz)


@wp.func
def _feq_d(drho: float, ux: float, uy: float, uz: float) -> vec19:
    """Shifted equilibrium of density ``1 + drho`` (``drho`` passed separately: no float32 loss near 1)."""
    rho = 1.0 + drho
    usq = 1.5 * (ux * ux + uy * uy + uz * uz)
    f = vec19()
    f[0] = W0 * drho - W0 * rho * usq
    for i in range(1, Q, 2):
        cu = float(CX[i]) * ux + float(CY[i]) * uy + float(CZ[i]) * uz
        sym = WQ[i] * drho + WQ[i] * rho * (4.5 * cu * cu - usq)
        anti = WQ[i] * rho * 3.0 * cu
        f[i] = sym + anti
        f[i + 1] = sym - anti
    return f


@wp.func
def _feq(rho: float, ux: float, uy: float, uz: float) -> vec19:
    usq = 1.5 * (ux * ux + uy * uy + uz * uz)
    f = vec19()
    f[0] = W0 * (rho - 1.0) - W0 * rho * usq
    for i in range(1, Q, 2):
        cu = float(CX[i]) * ux + float(CY[i]) * uy + float(CZ[i]) * uz
        sym = WQ[i] * (rho - 1.0) + WQ[i] * rho * (4.5 * cu * cu - usq)
        anti = WQ[i] * rho * 3.0 * cu
        f[i] = sym + anti
        f[i + 1] = sym - anti
    return f


@wp.func
def _down_dir(gx: float, gy: float, gz: float) -> int:
    # lattice direction along gravity (its largest component; 0: no gravity): 1 / 2 +x / -x, 3 / 4 y, 5 / 6 z
    ax = wp.abs(gx)
    ay = wp.abs(gy)
    az = wp.abs(gz)
    d = int(0)
    if ax >= ay and ax >= az:
        if gx != 0.0:
            d = wp.where(gx < 0.0, 2, 1)
    elif ay >= az:
        d = wp.where(gy < 0.0, 4, 3)
    else:
        d = wp.where(gz < 0.0, 6, 5)
    return d


@wp.func
def _cell(z0: int, y0: int, x0: int, NX: int, NY: int) -> int:
    return (x0 + 1) + NX * ((y0 + 1) + NY * (z0 + 1))


@wp.func
def _add_to_fluid_cell(f: wp.array(dtype=float), rho: wp.array(dtype=float), mass: wp.array(dtype=float), m: int,
                       dm: float, N: int):
    # scale the distributions of a liquid cell by s = 1 + dm / rho (density change at the same velocity),
    # written as f + (f + w) x with x = dm / rho so that float32 does not round 1 + x
    r = rho[m]
    x = dm / r
    for i in range(Q):
        fv = f[i * N + m]
        f[i * N + m] = fv + (fv + WQ[i]) * x
    rho[m] = r + dm
    mass[m] = rho[m]


@wp.func
def _lane_sum(a: wp.array2d(dtype=f64), col: int, zero: int) -> f64:
    """Sum of column ``col`` over the 16 lanes (four independent partial sums: float64 adds are slow on
    GeForce GPUs, a single dependent chain dominated the one-thread kernels); zeroes the column if ``zero``."""
    p0 = f64(0.0)
    p1 = f64(0.0)
    p2 = f64(0.0)
    p3 = f64(0.0)
    for k in range(4):
        p0 += a[k, col]
        p1 += a[4 + k, col]
        p2 += a[8 + k, col]
        p3 += a[12 + k, col]
        if zero != 0:
            a[k, col] = f64(0.0)
            a[4 + k, col] = f64(0.0)
            a[8 + k, col] = f64(0.0)
            a[12 + k, col] = f64(0.0)
    return (p0 + p1) + (p2 + p3)


@wp.func
def _phi_of(mass: float, rho: float) -> float:
    return wp.min(wp.max(mass / wp.max(rho, 1.0e-6), 0.0), 1.0)


@wp.func
def _qf(a: float) -> f64:
    """Force and torque contribution rounded to a multiple of 2^-34 lattice units (6e-11; a link contribution is a float32 number of order 0.1, resolved to 1e-8).
    Sums of such numbers are exact in float64 while they stay below 2^19, so the atomic sums of the accumulators do not depend on the order of the threads:
    the runs are bitwise reproducible (2026-11-11b; float64 atomics of unrounded numbers made every run differ)."""
    return wp.floor(f64(a) * f64(17179869184.0) + f64(0.5)) / f64(17179869184.0)


@wp.func
def _qm(a: float) -> f64:
    """Mass contribution to the pool bookkeeping rounded to a multiple of 2^-44 lattice mass units (6e-14 of the mass of a full cell): the sums of a step stay far
    below 2^9 cells, so they are exact in float64 and independent of the order of the atomic adds (bitwise reproducible runs, 2026-11-11b). The rounding is
    conservative: the pool receives what the cell gave up to 3e-14 of a cell's mass."""
    return wp.floor(f64(a) * f64(17592186044416.0) + f64(0.5)) / f64(17592186044416.0)


# --------------------------------------------------------------------------------------------- per-step bookkeeping


@wp.func
def _box_lattice(bc: wp.array(dtype=wp.vec3d), bR: wp.array(dtype=wp.mat33d), bh: wp.array(dtype=wp.vec3d),
                 bv: wp.array(dtype=wp.vec3d), bw: wp.array(dtype=wp.vec3d), k: int, lo: wp.vec3d, dx: f64, dt: f64,
                 okin: wp.array(dtype=wp.vec3), obox: wp.array(dtype=wp.vec3)):
    # lattice kinematics of box k (centre in cells from lo, v and w per step) and the cell index range of
    # its bounding box (voxelize_obstacles)
    c = bc[k]
    okin[3 * k + 0] = vec_f32((c - lo) / dx)
    okin[3 * k + 1] = vec_f32(bv[k] * (dt / dx))
    okin[3 * k + 2] = vec_f32(bw[k] * dt)
    R = bR[k]
    h = bh[k]
    for a in range(3):
        e = wp.abs(R[a, 0]) * h[0] + wp.abs(R[a, 1]) * h[1] + wp.abs(R[a, 2]) * h[2]
        lo_a = (c[a] - e - lo[a]) / dx - f64(0.5)
        hi_a = (c[a] + e - lo[a]) / dx - f64(0.5)
        # index range [floor(lo_a) + 1, ceil(hi_a) + 1] as in the C++ engine
        obox[2 * k][a] = float(wp.floor(lo_a)) + 1.0
        obox[2 * k + 1][a] = float(wp.ceil(hi_a)) + 1.0


@wp.kernel
def _k_begin_step(bc: wp.array(dtype=wp.vec3d), bR: wp.array(dtype=wp.mat33d), bh: wp.array(dtype=wp.vec3d),
                  bv: wp.array(dtype=wp.vec3d), bw: wp.array(dtype=wp.vec3d), K: int, lo: wp.vec3d, dx: f64, dt: f64,
                  okin: wp.array(dtype=wp.vec3), obox: wp.array(dtype=wp.vec3)):
    k = wp.tid()
    _box_lattice(bc, bR, bh, bv, bw, k, lo, dx, dt, okin, obox)


@wp.kernel
def _k_tiles(mA: wp.array(dtype=int), mD: wp.array(dtype=int), mV: wp.array(dtype=int), obox: wp.array(dtype=wp.vec3),
             K: int, ntx: int, nty: int, tlV: wp.array(dtype=int), tlA: wp.array(dtype=int), tlD: wp.array(dtype=int),
             tc: wp.array(dtype=int), mode: int, clear: int, mB: wp.array(dtype=int), use_mb: int):
    # tile lists from the marks (cleared here for the kernels that set the next ones). mode 0, before the
    # voxelisation: V, the tiles the bounding boxes of the moving boxes overlap and the tiles that hold
    # covered cells. mode 1, after it: A, tiles with liquid or interface cells; D, A and the tiles within one
    # cell of an interface cell
    t = wp.tid()
    if mode == 0:
        v = mV[t]
        if clear != 0:
            mV[t] = 0
        tx = t % ntx
        r = t / ntx
        ty = r % nty
        tz = r / nty
        # padded index range of the tile's cells
        xl = float(tx * TXc + 1)
        yl = float(ty * TYc + 1)
        zl = float(tz * TZc + 1)
        xh = xl + float(TXc - 1)
        yh = yl + float(TYc - 1)
        zh = zl + float(TZc - 1)
        if use_mb != 0:  # BOX_GRID: the overlap marks of _k_box_tiles instead of the loop over the boxes
            if mB[t] != 0:
                v = 1
                mB[t] = 0
        for k in range(wp.where(use_mb != 0, 0, K)):
            if v == 0:
                lo_k = obox[2 * k]
                hi_k = obox[2 * k + 1]
                if xh >= lo_k[0] and xl <= hi_k[0] and yh >= lo_k[1] and yl <= hi_k[1] and zh >= lo_k[2] and zl <= hi_k[2]:
                    v = 1
        if v != 0:
            tlV[wp.atomic_add(tc, L_V, 1)] = t
    else:
        a = mA[t]
        d = mD[t]
        if clear != 0:
            mA[t] = 0
            mD[t] = 0
        if a != 0:
            tlA[wp.atomic_add(tc, L_A, 1)] = t
        if a != 0 or d != 0:
            tlD[wp.atomic_add(tc, L_D, 1)] = t


@wp.func
def _mark_cell(x0: int, y0: int, z0: int, is_if: int, dims: wp.vec3i, per: wp.vec3i, mA: wp.array(dtype=int),
               mD: wp.array(dtype=int), ntx: int, nty: int):
    # marks of a liquid or interface cell for the tile lists: its tile in A; for an interface cell also the
    # tiles of its neighbour cells in D (the surface update of the next step can change those)
    mA[_tile_of(x0, y0, z0, ntx, nty)] = 1
    if is_if == 0:
        return
    lx = x0 % TXc
    ly = y0 % TYc
    lz = z0 % TZc
    xa = wp.where(lx == 0, -1, 0)
    ya = wp.where(ly == 0, -1, 0)
    za = wp.where(lz == 0, -1, 0)
    xb = wp.where(lx == TXc - 1 or x0 == dims[0] - 1, 1, 0)
    yb = wp.where(ly == TYc - 1 or y0 == dims[1] - 1, 1, 0)
    zb = wp.where(lz == TZc - 1 or z0 == dims[2] - 1, 1, 0)
    for dz in range(za, zb + 1):
        zz = _wrap_axis(z0 + dz, dims[2], per[2])
        for dy in range(ya, yb + 1):
            yy = _wrap_axis(y0 + dy, dims[1], per[1])
            for dx in range(xa, xb + 1):
                xx = _wrap_axis(x0 + dx, dims[0], per[0])
                if xx >= 0 and yy >= 0 and zz >= 0 and (dx != 0 or dy != 0 or dz != 0):
                    mD[_tile_of(xx, yy, zz, ntx, nty)] = 1


@wp.func
def _b_vox_stamp(x0: int, y0: int, z0: int, flags: wp.array(dtype=wp.uint8), stamp: wp.array(dtype=int),
                 rho: wp.array(dtype=float), mass: wp.array(dtype=float), phi: wp.array(dtype=float), NX: int, NY: int,
                 bc: wp.array(dtype=wp.vec3d), bR: wp.array(dtype=wp.mat33d), bh: wp.array(dtype=wp.vec3d),
                 obox: wp.array(dtype=wp.vec3), K: int, lo: wp.vec3d, dx: f64, sc: wp.array(dtype=f64)):
    # cells whose centre is inside a box (first box wins); newly covered cells hand their liquid to the pool
    n = _cell(z0, y0, x0, NX, NY)
    fl = int(flags[n])
    stamp[n] = -1
    if (fl & SO) != 0 and (fl & MV) == 0:
        return
    xf = float(x0 + 1)
    yf = float(y0 + 1)
    zf = float(z0 + 1)
    p = wp.vec3d(lo[0] + (f64(x0) + f64(0.5)) * dx, lo[1] + (f64(y0) + f64(0.5)) * dx, lo[2] + (f64(z0) + f64(0.5)) * dx)
    for k in range(K):
        a = obox[2 * k]
        b = obox[2 * k + 1]
        if xf < a[0] or xf > b[0] or yf < a[1] or yf > b[1] or zf < a[2] or zf > b[2]:
            continue
        R = bR[k]
        d = p - bc[k]
        h = bh[k]
        q0 = R[0, 0] * d[0] + R[1, 0] * d[1] + R[2, 0] * d[2]
        q1 = R[0, 1] * d[0] + R[1, 1] * d[1] + R[2, 1] * d[2]
        q2 = R[0, 2] * d[0] + R[1, 2] * d[1] + R[2, 2] * d[2]
        if wp.abs(q0) <= h[0] and wp.abs(q1) <= h[1] and wp.abs(q2) <= h[2]:
            stamp[n] = k
            if (fl & MV) == 0:
                mcell = float(0.0)
                if (fl & FL) != 0:
                    mcell = rho[n]
                elif (fl & IF) != 0:
                    mcell = mass[n]
                if mcell != 0.0:
                    wp.atomic_add(sc, _S_POOL, _qm(mcell))
                    wp.atomic_add(sc, _S_OBST, _qm(wp.abs(mcell)))
                flags[n] = wp.uint8(SO | MV)
                mass[n] = 0.0
                phi[n] = 0.0
            return


@wp.kernel
def _k_vox_stamp(flags: wp.array(dtype=wp.uint8), stamp: wp.array(dtype=int), rho: wp.array(dtype=float),
                 mass: wp.array(dtype=float), phi: wp.array(dtype=float), NX: int, NY: int,
                 bc: wp.array(dtype=wp.vec3d), bR: wp.array(dtype=wp.mat33d), bh: wp.array(dtype=wp.vec3d),
                 obox: wp.array(dtype=wp.vec3), K: int, lo: wp.vec3d, dx: f64, sc: wp.array(dtype=f64),
                 dims: wp.vec3i, tl: wp.array(dtype=int), tc: wp.array(dtype=int), ci: int, cap: int, ntx: int,
                 nty: int):
    tid = wp.tid()
    lane = tid % TSc
    j = tid / TSc
    cnt = tc[ci]
    while j < cnt:
        c = _tile_xyz(tl[j], lane, ntx, nty)
        if c[0] < dims[0] and c[1] < dims[1] and c[2] < dims[2]:
            _b_vox_stamp(c[0], c[1], c[2], flags, stamp, rho, mass, phi, NX, NY, bc, bR, bh, obox, K, lo, dx, sc)
        j += cap


BOXG_BIG = wp.constant(1 << 30)  # empty entry of the cell -> first box grid (_k_box_cells)
BOXG_T = 64  # threads per box of _k_box_cells
BOXT_T = 16  # threads per box of _k_box_tiles


@wp.kernel
def _k_box_cells(bc: wp.array(dtype=wp.vec3d), bR: wp.array(dtype=wp.mat33d), bh: wp.array(dtype=wp.vec3d),
                 obox: wp.array(dtype=wp.vec3), K: int, lo: wp.vec3d, dx: f64, NX: int, NY: int, dims: wp.vec3i,
                 bmin: wp.array(dtype=int)):
    # BOX_GRID (2026-11-12): each box visits the cells of its index range (the bounding-box test of _b_vox_stamp) and keeps,
    # per cell, the smallest box index whose box holds the cell centre (the same test): the first box of _b_vox_stamp's loop
    tid = wp.tid()
    k = tid / BOXG_T
    l = tid % BOXG_T
    a = obox[2 * k]
    b = obox[2 * k + 1]
    x0 = wp.max(int(a[0]) - 1, 0)
    y0 = wp.max(int(a[1]) - 1, 0)
    z0 = wp.max(int(a[2]) - 1, 0)
    x1 = wp.min(int(b[0]) - 1, dims[0] - 1)
    y1 = wp.min(int(b[1]) - 1, dims[1] - 1)
    z1 = wp.min(int(b[2]) - 1, dims[2] - 1)
    if x1 < x0 or y1 < y0 or z1 < z0:
        return
    nxr = x1 - x0 + 1
    nyr = y1 - y0 + 1
    total = nxr * nyr * (z1 - z0 + 1)
    R = bR[k]
    h = bh[k]
    ck = bc[k]
    i = l
    while i < total:
        xx = x0 + i % nxr
        yy = y0 + (i / nxr) % nyr
        zz = z0 + i / (nxr * nyr)
        xf = float(xx + 1)
        yf = float(yy + 1)
        zf = float(zz + 1)
        if not (xf < a[0] or xf > b[0] or yf < a[1] or yf > b[1] or zf < a[2] or zf > b[2]):
            p = wp.vec3d(lo[0] + (f64(xx) + f64(0.5)) * dx, lo[1] + (f64(yy) + f64(0.5)) * dx, lo[2] + (f64(zz) + f64(0.5)) * dx)
            d = p - ck
            q0 = R[0, 0] * d[0] + R[1, 0] * d[1] + R[2, 0] * d[2]
            q1 = R[0, 1] * d[0] + R[1, 1] * d[1] + R[2, 1] * d[2]
            q2 = R[0, 2] * d[0] + R[1, 2] * d[1] + R[2, 2] * d[2]
            if wp.abs(q0) <= h[0] and wp.abs(q1) <= h[1] and wp.abs(q2) <= h[2]:
                wp.atomic_min(bmin, _cell(zz, yy, xx, NX, NY), k)
        i += BOXG_T


@wp.kernel
def _k_box_tiles(obox: wp.array(dtype=wp.vec3), ntx: int, nty: int, ntz: int, mB: wp.array(dtype=int)):
    # BOX_GRID: each box marks the tiles its index range overlaps (the test of _k_tiles mode 0); BOXT_T threads per box
    tid = wp.tid()
    k = tid / BOXT_T
    l = tid % BOXT_T
    lo_k = obox[2 * k]
    hi_k = obox[2 * k + 1]
    tx0 = wp.max(int(wp.floor((lo_k[0] - float(TXc)) / float(TXc))) - 1, 0)
    ty0 = wp.max(int(wp.floor((lo_k[1] - float(TYc)) / float(TYc))) - 1, 0)
    tz0 = wp.max(int(wp.floor((lo_k[2] - float(TZc)) / float(TZc))) - 1, 0)
    tx1 = wp.min(int(wp.floor((hi_k[0] - 1.0) / float(TXc))) + 1, ntx - 1)
    ty1 = wp.min(int(wp.floor((hi_k[1] - 1.0) / float(TYc))) + 1, nty - 1)
    tz1 = wp.min(int(wp.floor((hi_k[2] - 1.0) / float(TZc))) + 1, ntz - 1)
    if tx1 < tx0 or ty1 < ty0 or tz1 < tz0:
        return
    nxr = tx1 - tx0 + 1
    nyr = ty1 - ty0 + 1
    total = nxr * nyr * (tz1 - tz0 + 1)
    i = l
    while i < total:
        tx = tx0 + i % nxr
        ty = ty0 + (i / nxr) % nyr
        tz = tz0 + i / (nxr * nyr)
        xl = float(tx * TXc + 1)
        xh = xl + float(TXc - 1)
        yl = float(ty * TYc + 1)
        yh = yl + float(TYc - 1)
        zl = float(tz * TZc + 1)
        zh = zl + float(TZc - 1)
        if xh >= lo_k[0] and xl <= hi_k[0] and yh >= lo_k[1] and yl <= hi_k[1] and zh >= lo_k[2] and zl <= hi_k[2]:
            mB[tx + ntx * (ty + nty * tz)] = 1
        i += BOXT_T


@wp.func
def _b_vox_stamp_grid(x0: int, y0: int, z0: int, flags: wp.array(dtype=wp.uint8), stamp: wp.array(dtype=int),
                      rho: wp.array(dtype=float), mass: wp.array(dtype=float), phi: wp.array(dtype=float), NX: int, NY: int,
                      K: int, sc: wp.array(dtype=f64), bmin: wp.array(dtype=int)):
    # _b_vox_stamp with the first box taken from the grid of _k_box_cells (and the entry reset for the next step)
    n = _cell(z0, y0, x0, NX, NY)
    k = bmin[n]
    if k != BOXG_BIG:
        bmin[n] = BOXG_BIG
    fl = int(flags[n])
    stamp[n] = -1
    if (fl & SO) != 0 and (fl & MV) == 0:
        return
    if k < K:
        stamp[n] = k
        if (fl & MV) == 0:
            mcell = float(0.0)
            if (fl & FL) != 0:
                mcell = rho[n]
            elif (fl & IF) != 0:
                mcell = mass[n]
            if mcell != 0.0:
                wp.atomic_add(sc, _S_POOL, _qm(mcell))
                wp.atomic_add(sc, _S_OBST, _qm(wp.abs(mcell)))
            flags[n] = wp.uint8(SO | MV)
            mass[n] = 0.0
            phi[n] = 0.0


@wp.kernel
def _k_vox_stamp_grid(flags: wp.array(dtype=wp.uint8), stamp: wp.array(dtype=int), rho: wp.array(dtype=float),
                      mass: wp.array(dtype=float), phi: wp.array(dtype=float), NX: int, NY: int, K: int,
                      sc: wp.array(dtype=f64), bmin: wp.array(dtype=int), dims: wp.vec3i, tl: wp.array(dtype=int),
                      tc: wp.array(dtype=int), ci: int, cap: int, ntx: int, nty: int):
    tid = wp.tid()
    lane = tid % TSc
    j = tid / TSc
    cnt = tc[ci]
    while j < cnt:
        c = _tile_xyz(tl[j], lane, ntx, nty)
        if c[0] < dims[0] and c[1] < dims[1] and c[2] < dims[2]:
            _b_vox_stamp_grid(c[0], c[1], c[2], flags, stamp, rho, mass, phi, NX, NY, K, sc, bmin)
        j += cap


@wp.func
def _b_vox_decide(x: int, y: int, z: int, flags: wp.array(dtype=wp.uint8), stamp: wp.array(dtype=int),
                  obst: wp.array(dtype=int), rho: wp.array(dtype=float), NX: int, NY: int, dims: wp.vec3i,
                  per: wp.vec3i, prm: wp.array(dtype=float), bc: wp.array(dtype=wp.vec3d), bv: wp.array(dtype=wp.vec3d),
                  bw: wp.array(dtype=wp.vec3d), K: int, lo: wp.vec3d, dx: f64, dt: f64, dec: wp.array(dtype=int),
                  drho: wp.array(dtype=float), du: wp.array(dtype=wp.vec3)):
    n = x + NX * (y + NY * z)
    if (int(flags[n]) & MV) == 0 or stamp[n] >= 0:
        return
    has_liq = int(0)
    has_gas = int(0)
    rs = float(0.0)
    cnt = int(0)
    for i in range(1, Q):
        m = _nbw(x, y, z, i, NX, NY, dims, per)
        g = int(flags[m])
        if (g & (FL | IF)) != 0:
            has_liq = 1
            rs += rho[m]
            cnt += 1
        if (g & GS) != 0:
            has_gas = 1
    k = obst[n]
    uw = wp.vec3(0.0)
    if k >= 0 and k < K:
        p = wp.vec3d(lo[0] + (f64(x) - f64(0.5)) * dx, lo[1] + (f64(y) - f64(0.5)) * dx, lo[2] + (f64(z) - f64(0.5)) * dx)
        uw = vec_f32((dt / dx) * (bv[k] + wp.cross(bw[k], p - bc[k])))
    du[n] = uw
    drho[n] = wp.where(cnt > 0, rs / float(wp.max(cnt, 1)), 1.0)
    d = FL
    if has_liq == 0:
        d = GS
    elif has_gas != 0:
        d = IF
    if prm[_P_FS] == 0.0:
        d = FL
    dec[n] = d


@wp.kernel
def _k_vox_decide(flags: wp.array(dtype=wp.uint8), stamp: wp.array(dtype=int), obst: wp.array(dtype=int),
                  rho: wp.array(dtype=float), NX: int, NY: int, dims: wp.vec3i, per: wp.vec3i,
                  prm: wp.array(dtype=float), bc: wp.array(dtype=wp.vec3d), bv: wp.array(dtype=wp.vec3d),
                  bw: wp.array(dtype=wp.vec3d), K: int, lo: wp.vec3d, dx: f64, dt: f64,
                  dec: wp.array(dtype=int), drho: wp.array(dtype=float), du: wp.array(dtype=wp.vec3),
                  tl: wp.array(dtype=int), tc: wp.array(dtype=int), ci: int, cap: int, ntx: int, nty: int):
    tid = wp.tid()
    lane = tid % TSc
    j = tid / TSc
    cnt = tc[ci]
    while j < cnt:
        c = _tile_xyz(tl[j], lane, ntx, nty)
        if c[0] < dims[0] and c[1] < dims[1] and c[2] < dims[2]:
            _b_vox_decide(c[0] + 1, c[1] + 1, c[2] + 1, flags, stamp, obst, rho, NX, NY, dims, per, prm, bc, bv, bw, K,
                          lo, dx, dt, dec, drho, du)
        j += cap


@wp.func
def _b_vox_apply(x: int, y: int, z: int, f: wp.array(dtype=float), flags: wp.array(dtype=wp.uint8),
                 stamp: wp.array(dtype=int), obst: wp.array(dtype=int), dec: wp.array(dtype=int),
                 drho: wp.array(dtype=float), du: wp.array(dtype=wp.vec3), rho: wp.array(dtype=float),
                 u: wp.array(dtype=float), mass: wp.array(dtype=float), phi: wp.array(dtype=float), NX: int, NY: int,
                 N: int, sc: wp.array(dtype=f64), dims: wp.vec3i, per: wp.vec3i, prm: wp.array(dtype=float),
                 mV: wp.array(dtype=int), mA: wp.array(dtype=int), mD: wp.array(dtype=int), ntx: int, nty: int):
    n = x + NX * (y + NY * z)
    st = stamp[n]
    if st >= 0:
        obst[n] = st
        stamp[n] = -1
        mV[_tile_of(x - 1, y - 1, z - 1, ntx, nty)] = 1  # covered cells: tile in list V next step
        return
    d = dec[n]
    if d == 0:
        return
    # dec stays set until the stream-collide kernel clears it: the neighbours read it here
    # (an uncovered liquid cell next to an uncovered gas cell becomes a full interface cell)
    fu = int(0)
    if d == FL and prm[_P_FS] != 0.0:
        for i in range(1, Q):
            if fu == 0:
                if dec[_nbw(x, y, z, i, NX, NY, dims, per)] == GS:
                    fu = 1
    r = drho[n]
    uw = du[n]
    if d == GS:
        r = 1.0
        uw = wp.vec3(0.0)
    fe = _feq(r, uw[0], uw[1], uw[2])
    for i in range(Q):
        f[i * N + n] = fe[i]
    if fu != 0:
        d = IF
    flags[n] = wp.uint8(d)
    rho[n] = r
    u[n] = uw[0]
    u[N + n] = uw[1]
    u[2 * N + n] = uw[2]
    if d == FL or fu != 0:
        mass[n] = r
        phi[n] = 1.0
        wp.atomic_add(sc, _S_POOL, _qm(-r))
        wp.atomic_add(sc, _S_OBST, _qm(r))
    else:
        mass[n] = 0.0
        phi[n] = 0.0
    obst[n] = -1
    # lists A, D of this step (built after the voxelisation); an uncovered gas cell is marked too, so that
    # the stream-collide kernel clears its decision
    _mark_cell(x - 1, y - 1, z - 1, wp.where(d == IF, 1, 0), dims, per, mA, mD, ntx, nty)


@wp.kernel
def _k_vox_apply(f: wp.array(dtype=float), flags: wp.array(dtype=wp.uint8), stamp: wp.array(dtype=int),
                 obst: wp.array(dtype=int), dec: wp.array(dtype=int), drho: wp.array(dtype=float),
                 du: wp.array(dtype=wp.vec3), rho: wp.array(dtype=float), u: wp.array(dtype=float),
                 mass: wp.array(dtype=float), phi: wp.array(dtype=float), NX: int, NY: int, N: int,
                 sc: wp.array(dtype=f64), dims: wp.vec3i, per: wp.vec3i, prm: wp.array(dtype=float),
                 mV: wp.array(dtype=int), mA: wp.array(dtype=int), mD: wp.array(dtype=int), tl: wp.array(dtype=int),
                 tc: wp.array(dtype=int), ci: int, cap: int, ntx: int, nty: int):
    tid = wp.tid()
    lane = tid % TSc
    j = tid / TSc
    cnt = tc[ci]
    while j < cnt:
        c = _tile_xyz(tl[j], lane, ntx, nty)
        if c[0] < dims[0] and c[1] < dims[1] and c[2] < dims[2]:
            _b_vox_apply(c[0] + 1, c[1] + 1, c[2] + 1, f, flags, stamp, obst, dec, drho, du, rho, u, mass, phi, NX, NY,
                         N, sc, dims, per, prm, mV, mA, mD, ntx, nty)
        j += cap


@wp.kernel
def _k_ghost(f: wp.array(dtype=float), flags: wp.array(dtype=wp.uint8), mass: wp.array(dtype=float),
             phi: wp.array(dtype=float), rho: wp.array(dtype=float), u: wp.array(dtype=float),
             obst: wp.array(dtype=int), NX: int, NY: int, N: int, axis: int, nlen: int):
    # copy the interior boundary planes of a periodic axis into its ghost planes (sync_ghosts)
    a, b = wp.tid()
    d0 = int(0)
    s0 = int(0)
    d1 = int(0)
    s1 = int(0)
    if axis == 0:  # a = z, b = y
        base = NX * (b + NY * a)
        d0 = base
        s0 = base + nlen
        d1 = base + nlen + 1
        s1 = base + 1
    elif axis == 1:  # a = z, b = x
        d0 = b + NX * (0 + NY * a)
        s0 = b + NX * (nlen + NY * a)
        d1 = b + NX * (nlen + 1 + NY * a)
        s1 = b + NX * (1 + NY * a)
    else:  # a = y, b = x
        d0 = b + NX * (a + NY * 0)
        s0 = b + NX * (a + NY * nlen)
        d1 = b + NX * (a + NY * (nlen + 1))
        s1 = b + NX * (a + NY * 1)
    for c in range(2):
        d = wp.where(c == 0, d0, d1)
        s = wp.where(c == 0, s0, s1)
        for i in range(Q):
            f[i * N + d] = f[i * N + s]
        flags[d] = flags[s]
        mass[d] = mass[s]
        phi[d] = phi[s]
        rho[d] = rho[s]
        u[d] = u[s]
        u[N + d] = u[N + s]
        u[2 * N + d] = u[2 * N + s]
        obst[d] = obst[s]


# --------------------------------------------------------------------------------------------- stream + collide


@wp.func
def _b_wall_force(x0: int, y0: int, z0: int, src: wp.array(dtype=float), flags: wp.array(dtype=wp.uint8),
                  rho: wp.array(dtype=float), obst: wp.array(dtype=int), NX: int, NY: int, N: int,
                  okin: wp.array(dtype=wp.vec3), K: int, lacc: wp.array2d(dtype=f64), gmask: wp.array(dtype=wp.uint8),
                  lgap: wp.array2d(dtype=f64)):
    # momentum exchange (Galilean invariant, Wen et al. 2014) on the walls next to a liquid or interface
    # cell, from the populations before the step (a separate kernel launched before _k_stream_collide,
    # which then needs fewer registers); same arithmetic as the bounce-back there. Cells with gmask != 0 (the
    # unresolved gap under a body resting on a wall, set by the host, 2026-11-11b) put their force on the moving
    # boxes into lgap instead (slot K + 1, torque arm about the lattice origin), so the host can replace it
    x = x0 + 1
    y = y0 + 1
    z = z0 + 1
    n = x + NX * (y + NY * z)
    fl = int(flags[n])
    if (fl & (SO | GS)) != 0:
        return
    opp_ = OPP
    wq_ = WQ
    cx_ = CX
    cy_ = CY
    cz_ = CZ
    rho0 = rho[n]
    lane = n % LANES
    if gmask[n] == wp.uint8(2):  # a cell where the host samples the surrounding density of the gap (mean over the steps)
        wp.atomic_add(lgap, lane, 6, _qf(rho0 - 1.0))
        wp.atomic_add(lgap, lane, 7, f64(1.0))
    cur = int(-1)
    a0 = float(0.0)
    a1 = float(0.0)
    a2 = float(0.0)
    a3 = float(0.0)
    a4 = float(0.0)
    a5 = float(0.0)
    for i in range(1, Q):
        s = n - _off(i, NX, NY)
        fs = int(flags[s])
        if (fs & SO) != 0:
            cxf = float(cx_[i])
            cyf = float(cy_[i])
            czf = float(cz_[i])
            fout = src[opp_[i] * N + n]
            fin = fout
            uw = wp.vec3(0.0)
            slot = K
            r = wp.vec3(float(x) - 0.5 - 0.5 * cxf, float(y) - 0.5 - 0.5 * cyf, float(z) - 0.5 - 0.5 * czf)
            ob = obst[s]
            if (fs & MV) != 0 and ob >= 0 and ob < K:
                slot = ob
                rb = r - okin[3 * ob]
                uw = okin[3 * ob + 1] + wp.cross(okin[3 * ob + 2], rb)
                if gmask[n] == wp.uint8(1) or gmask[n] == wp.uint8(3):
                    slot = K + 1
                else:
                    r = rb
                fin += 6.0 * wq_[i] * rho0 * (cxf * uw[0] + cyf * uw[1] + czf * uw[2])
            Fx = -cxf * (fout + fin) + uw[0] * (fin - fout)
            Fy = -cyf * (fout + fin) + uw[1] * (fin - fout)
            Fz = -czf * (fout + fin) + uw[2] * (fin - fout)
            if slot != cur:
                if cur > K:
                    _acc6(lgap, lane, 0, a0, a1, a2, a3, a4, a5)
                elif cur >= 0:
                    _acc6(lacc, lane, cur, a0, a1, a2, a3, a4, a5)
                cur = slot
                a0 = 0.0
                a1 = 0.0
                a2 = 0.0
                a3 = 0.0
                a4 = 0.0
                a5 = 0.0
            a0 += Fx
            a1 += Fy
            a2 += Fz
            a3 += r[1] * Fz - r[2] * Fy
            a4 += r[2] * Fx - r[0] * Fz
            a5 += r[0] * Fy - r[1] * Fx
    if cur > K:
        _acc6(lgap, lane, 0, a0, a1, a2, a3, a4, a5)
    elif cur >= 0:
        _acc6(lacc, lane, cur, a0, a1, a2, a3, a4, a5)


@wp.func
def _acc6(lacc: wp.array2d(dtype=f64), lane: int, slot: int, a0: float, a1: float, a2: float, a3: float, a4: float,
          a5: float):
    wp.atomic_add(lacc, lane, 6 * slot + 0, _qf(a0))
    wp.atomic_add(lacc, lane, 6 * slot + 1, _qf(a1))
    wp.atomic_add(lacc, lane, 6 * slot + 2, _qf(a2))
    wp.atomic_add(lacc, lane, 6 * slot + 3, _qf(a3))
    wp.atomic_add(lacc, lane, 6 * slot + 4, _qf(a4))
    wp.atomic_add(lacc, lane, 6 * slot + 5, _qf(a5))


@wp.kernel
def _k_wall_force(src: wp.array(dtype=float), flags: wp.array(dtype=wp.uint8), rho: wp.array(dtype=float),
                  obst: wp.array(dtype=int), NX: int, NY: int, N: int, okin: wp.array(dtype=wp.vec3), K: int,
                  lacc: wp.array2d(dtype=f64), gmask: wp.array(dtype=wp.uint8), lgap: wp.array2d(dtype=f64), dims: wp.vec3i,
                  tl: wp.array(dtype=int), tc: wp.array(dtype=int), ci: int, cap: int, ntx: int, nty: int):
    tid = wp.tid()
    lane = tid % TSc
    j = tid / TSc
    cnt = tc[ci]
    while j < cnt:
        c = _tile_xyz(tl[j], lane, ntx, nty)
        if c[0] < dims[0] and c[1] < dims[1] and c[2] < dims[2]:
            _b_wall_force(c[0], c[1], c[2], src, flags, rho, obst, NX, NY, N, okin, K, lacc, gmask, lgap)
        j += cap


@wp.func
def _spalding_utau(ut: float, y: float, nu: float) -> float:
    """Friction velocity from Spalding's (1961) law of the wall, y+ = u+ + e^{-kB} (e^{k u+} - 1 - k u+ - (k u+)^2 / 2 -
    (k u+)^3 / 6), kappa = 0.41, B = 5.2, for the tangential speed ``ut`` at the wall distance ``y`` (Newton on u_tau;
    lattice units). Wall model of the opt-in prm WM (2026-11-22, examples/n_boat)."""
    kap = 0.41
    eb = 0.1185  # exp(-kappa B), B = 5.2
    ut_ = wp.max(ut, 1.0e-12)
    utau = wp.max(wp.sqrt(nu * ut_ / y), ut_ / 30.0)
    for it in range(40):
        up = ut_ / utau
        ku = kap * up
        ek = wp.exp(wp.min(ku, 30.0))
        f = up + eb * (ek - 1.0 - ku - 0.5 * ku * ku - ku * ku * ku / 6.0) - y * utau / nu
        dfdup = 1.0 + eb * kap * (ek - 1.0 - ku - 0.5 * ku * ku)
        df = -dfdup * up / utau - y / nu
        un = utau - f / df
        un = wp.clamp(un, 0.2 * utau, 5.0 * utau)
        if wp.abs(un - utau) < 1.0e-6 * utau:
            utau = un
            break
        utau = un
    return utau


@wp.func
def _spalding_uplus(yp: float) -> float:
    """u+ of Spalding's law for a given y+ (Newton)."""
    kap = 0.41
    eb = 0.1185
    up = wp.min(yp, wp.log(wp.max(yp, 1.0)) / kap + 5.2)
    for it in range(40):
        ku = kap * up
        ek = wp.exp(wp.min(ku, 30.0))
        f = up + eb * (ek - 1.0 - ku - 0.5 * ku * ku - ku * ku * ku / 6.0) - yp
        df = 1.0 + eb * kap * (ek - 1.0 - ku - 0.5 * ku * ku)
        dn = f / df
        up = wp.max(up - dn, 0.0)
        if wp.abs(dn) < 1.0e-6 * wp.max(up, 1.0):
            break
    return up


@wp.func
def _spalding_dudy_plus(up: float) -> float:
    """du+/dy+ of Spalding's law at u+."""
    kap = 0.41
    eb = 0.1185
    ku = kap * up
    ek = wp.exp(wp.min(ku, 30.0))
    return 1.0 / (1.0 + eb * kap * (ek - 1.0 - ku - 0.5 * ku * ku))


@wp.func
def _b_stream_collide(x0: int, y0: int, z0: int, src: wp.array(dtype=float), dst: wp.array(dtype=float),
                      flags: wp.array(dtype=wp.uint8), phi: wp.array(dtype=float), rho: wp.array(dtype=float),
                      u: wp.array(dtype=float), mass: wp.array(dtype=float), obst: wp.array(dtype=int), NX: int,
                      NY: int, N: int, prm: wp.array(dtype=float), okin: wp.array(dtype=wp.vec3), K: int,
                      lacc: wp.array2d(dtype=f64), tflag: wp.array(dtype=int), dims: wp.vec3i, per: wp.vec3i,
                      dec: wp.array(dtype=int), pvel: wp.array(dtype=wp.vec3), cmask: wp.array(dtype=wp.uint8)):
    # also step 1 of the surface update (interface cells that fill or empty -> tflag), which needs only the
    # cell's new mass and density and the (unchanged) neighbour flags
    # direction tables as locals defined before any branch (a module constant first used inside a branch
    # becomes a branch-merged value in Warp's code generation, which the compiler then keeps in local memory)
    opp_ = OPP
    wq_ = WQ
    cx_ = CX
    cy_ = CY
    cz_ = CZ
    x = x0 + 1
    y = y0 + 1
    z = z0 + 1
    n = x + NX * (y + NY * z)
    if dec[n] != 0:  # decision of the voxelisation of this step (read by the neighbours there): done
        dec[n] = 0
    fl = int(flags[n])
    if (fl & (SO | GS)) != 0:
        tflag[n] = 0
        return
    cmv = int(cmask[n])
    if (cmv & 3) != 0:  # covered by a coarse cell (refinement): advanced by the coarse level
        tflag[n] = 0
        return
    tau_0 = prm[_P_TAU]
    cs_term = prm[_P_CS]
    lam = prm[_P_LAM]
    gx = prm[_P_GX]
    gy = prm[_P_GY]
    gz = prm[_P_GZ]
    u_clamp = prm[_P_UC]
    uc2 = u_clamp * u_clamp
    lane = n % LANES
    ux0 = u[n]
    uy0 = u[N + n]
    uz0 = u[2 * N + n]
    rho0 = rho[n]
    wall_dm = float(0.0)
    port_dm = float(0.0)
    sn_d = float(0.0)
    sn_gn = float(0.0)
    snx = float(0.0)
    sny = float(0.0)
    snz = float(0.0)
    is_if = (fl & IF) != 0
    scorr = prm[_P_SHYD] != 0.0 and is_if
    if scorr:
        gpx = float(0.0)
        gpy = float(0.0)
        gpz = float(0.0)
        ph0 = phi[n]
        for i in range(1, Q):
            m = n + _off(i, NX, NY)
            pm = phi[m]
            if (int(flags[m]) & SO) != 0:
                pm = ph0
            gpx += wq_[i] * float(cx_[i]) * pm
            gpy += wq_[i] * float(cy_[i]) * pm
            gpz += wq_[i] * float(cz_[i]) * pm
        gl = wp.sqrt(gpx * gpx + gpy * gpy + gpz * gpz)
        if gl > 1.0e-8:
            snx = -gpx / gl
            sny = -gpy / gl
            snz = -gpz / gl
        else:
            gg = wp.sqrt(gx * gx + gy * gy + gz * gz)
            if gg > 0.0:
                snx = -gx / gg
                sny = -gy / gg
                snz = -gz / gg
            else:
                snz = 1.0
        sn_d = wp.min(wp.max(ph0, 0.0), 1.0) - 0.5
        sn_gn = gx * snx + gy * sny + gz * snz
    phn = phi[n]
    port_net = float(0.0)  # net port injection into the cell (before the wetted-part scaling of drawing links)
    fi = vec19()
    fi[0] = src[n]
    # wall model (opt-in, prm WM; 2026-11-22, examples/n_boat): a wall-stress model (the class of wall-modelled LES reviewed by
    # Larsson, Kawai, Bodart & Bermejo-Moreno 2016, Mech. Eng. Rev. 3, 15-00418): the wall shear stress follows from Spalding's
    # (1961) law of the wall for the cell's tangential speed relative to the wall at the distance y = 1/2 of the half-way wall,
    # and enters as a force on the cell, -rho u_tau^2 A t; the bounce-back of that cell is made tangentially stress-free by
    # adding the cell's tangential slip velocity (of the last step) to the moving-wall term, so the wall exerts only the
    # modelled stress (on a coarse lattice the no-slip bounce-back under-resolves the near-wall gradient). A: wetted area of
    # the cell, 6 |sum_walls w_i c_i| (1 for a cell on a flat face).
    wm = prm[_P_WM] != 0.0
    slx = float(0.0)
    sly = float(0.0)
    slz = float(0.0)
    fwx = float(0.0)
    fwy = float(0.0)
    fwz = float(0.0)
    if wm and (fl & FL) != 0:
        wnx = float(0.0)
        wny = float(0.0)
        wnz = float(0.0)
        wvx = float(0.0)
        wvy = float(0.0)
        wvz = float(0.0)
        wsum = float(0.0)
        for i in range(1, Q):
            sw = n - _off(i, NX, NY)
            fsw = int(flags[sw])
            if (fsw & SO) != 0 and (fsw & PT) == 0:
                cxw = float(cx_[i])
                cyw = float(cy_[i])
                czw = float(cz_[i])
                wnx += wq_[i] * cxw
                wny += wq_[i] * cyw
                wnz += wq_[i] * czw
                wsum += wq_[i]
                obw = obst[sw]
                if (fsw & MV) != 0 and obw >= 0 and obw < K:
                    rw = wp.vec3(float(x) - 0.5 - 0.5 * cxw, float(y) - 0.5 - 0.5 * cyw, float(z) - 0.5 - 0.5 * czw) - okin[3 * obw]
                    vw = okin[3 * obw + 1] + wp.cross(okin[3 * obw + 2], rw)
                    wvx += wq_[i] * vw[0]
                    wvy += wq_[i] * vw[1]
                    wvz += wq_[i] * vw[2]
        nl = wp.sqrt(wnx * wnx + wny * wny + wnz * wnz)
        if wsum > 0.0 and nl > 1.0e-6:
            nx_ = wnx / nl
            ny_ = wny / nl
            nz_ = wnz / nl
            rx = ux0 - wvx / wsum
            ry = uy0 - wvy / wsum
            rz = uz0 - wvz / wsum
            rn = rx * nx_ + ry * ny_ + rz * nz_
            tx = rx - rn * nx_
            ty = ry - rn * ny_
            tz = rz - rn * nz_
            ut = wp.sqrt(tx * tx + ty * ty + tz * tz)
            if ut > 1.0e-9:
                utw = _spalding_utau(ut, 0.5, (tau_0 - 0.5) / 3.0)
                area = 6.0 * nl
                fsc = -rho0 * utw * utw * area / ut
                fwx = fsc * tx
                fwy = fsc * ty
                fwz = fsc * tz
                slx = tx
                sly = ty
                slz = tz
    for i in range(1, Q):
        s = n - _off(i, NX, NY)
        fs = int(flags[s])
        cxf = float(cx_[i])
        cyf = float(cy_[i])
        czf = float(cz_[i])
        if (fs & SO) != 0:
            # half-way bounce-back with the moving-wall term (the force on the walls: _b_wall_force)
            fin = src[opp_[i] * N + n]
            ob = obst[s]
            if (fs & MV) != 0 and ob >= 0 and ob < K:
                r = wp.vec3(float(x) - 0.5 - 0.5 * cxf, float(y) - 0.5 - 0.5 * cyf, float(z) - 0.5 - 0.5 * czf)
                r = r - okin[3 * ob]
                uw = okin[3 * ob + 1] + wp.cross(okin[3 * ob + 2], r)
                inj = 6.0 * wq_[i] * rho0 * (cxf * uw[0] + cyf * uw[1] + czf * uw[2])
                fin += inj
                wall_dm += inj
            if wm and (fs & PT) == 0:  # tangential slip of the wall-stress model (zero when the cell is not liquid)
                sinj = 6.0 * wq_[i] * rho0 * (cxf * slx + cyf * sly + czf * slz)
                fin += sinj
                if (fs & MV) != 0:
                    wall_dm += sinj
            if (fs & PT) != 0:  # velocity bounce-back of a port (reference density 1)
                pid = obst[s]
                pv = pvel[pid]
                injp = 6.0 * wq_[i] * (cxf * pv[0] + cyf * pv[1] + czf * pv[2])
                fin += injp
                port_net += injp
                # a drawing link takes from an interface cell only its wetted part (as the moving wall): a sink
                # cannot draw liquid that is not there
                dmp = wp.where(is_if and injp < 0.0, injp * phn, injp)
                port_dm += dmp
                wp.atomic_add(lacc, lane, 6 * (K + 1) + 2 + pid, _qm(dmp))
            fi[i] = fin
        elif (fs & GS) != 0:
            cu = cxf * ux0 + cyf * uy0 + czf * uz0
            usq = ux0 * ux0 + uy0 * uy0 + uz0 * uz0
            rA = float(1.0)
            if scorr:
                rA = 1.0 + 3.0 * rho0 * sn_gn * (-0.5 * (cxf * snx + cyf * sny + czf * snz) - sn_d)
            fi[i] = 2.0 * wq_[i] * ((rA - 1.0) + rA * (4.5 * cu * cu - 1.5 * usq)) - src[opp_[i] * N + n]
        else:
            fi[i] = src[i * N + s]
    if is_if:
        wall_dm *= phn
    dm = f64(wall_dm) + f64(port_dm)  # accumulated in double as the C++ engine (mass conservation)
    if is_if:
        st_c = int(0)
        if (fl & NOF) != 0 and (fl & NOG) == 0:
            st_c = 1
        elif (fl & NOG) != 0 and (fl & NOF) == 0:
            st_c = 2
        for p in range(1, Q, 2):  # i = 1 .. 18 in order; no continue / break: the loops are unrolled
            for h in range(2):
                i = p + h
                o = p + 1 - h  # opp_[i]
                m = n + _off(i, NX, NY)
                g = int(flags[m])
                # fin = src[opp_[i] * N + m]: the value streamed from m, already in fi[opp_[i]]
                if (g & FL) != 0:
                    dm += f64(fi[o]) - f64(src[i * N + n])
                elif (g & IF) != 0:
                    fin = fi[o]
                    fout = src[i * N + n]
                    st_n = int(0)
                    if (g & NOF) != 0 and (g & NOG) == 0:
                        st_n = 1
                    elif (g & NOG) != 0 and (g & NOF) == 0:
                        st_n = 2
                    se = float(0.0)
                    if st_c == st_n:
                        se = fin - fout
                    elif st_c == 0:
                        se = wp.where(st_n == 1, fin, -fout)
                    elif st_c == 1:
                        se = -fout
                    else:
                        se = fin
                    dm += f64(se) * f64(0.5) * (f64(phn) + f64(phi[m]))
    # moments; the density deviation is summed first (all cells of a hydrostatic layer are identical,
    # so rounding 1 + f_i term by term would bias the mass systematically)
    drh_d = f64(0.0)  # in double (with the equilibrium below: the collision conserves mass to round-off)
    jx = float(0.0)
    jy = float(0.0)
    jz = float(0.0)
    for i in range(Q):
        drh_d += f64(fi[i])
        jx += float(cx_[i]) * fi[i]
        jy += float(cy_[i]) * fi[i]
        jz += float(cz_[i]) * fi[i]
    drh = float(drh_d)
    rh = float(f64(1.0) + drh_d)
    if is_if and (rh < 0.5 or rh > 1.5):
        # degenerate interface cell: equilibrium at the nearest admissible density (keeps the tracked mass)
        r0 = wp.max(rh, 1.0e-3)
        rc = wp.min(wp.max(rh, 0.5), 1.5)
        vx = jx / r0
        vy = jy / r0
        vz = jz / r0
        vv = vx * vx + vy * vy + vz * vz
        if vv > uc2:
            scl = u_clamp / wp.sqrt(vv)
            vx *= scl
            vy *= scl
            vz *= scl
        fi = _feq(rc, vx, vy, vz)
        rh = rc
        drh = rc - 1.0
        drh_d = f64(drh)
        jx = rc * vx
        jy = rc * vy
        jz = rc * vz
    if rh < 1.0e-3:
        rh = 1.0e-3
        drh = rh - 1.0
        drh_d = f64(drh)
    if wall_dm != 0.0:
        wp.atomic_add(lacc, lane, 6 * (K + 1) + 1, _qm(wall_dm))
    wcell = is_if and (prm[_P_WGRAV] != 0.0 or (prm[_P_SHYD] != 0.0 and (fl & NOG) != 0))
    mg = rh
    if wcell:
        mg = rh * phn
    Fx = mg * gx + fwx
    Fy = mg * gy + fwy
    Fz = mg * gz + fwz
    ux = (jx + 0.5 * Fx) / rh
    uy = (jy + 0.5 * Fy) / rh
    uz = (jz + 0.5 * Fz) / rh
    usq = ux * ux + uy * uy + uz * uz
    if usq > uc2:
        scl = u_clamp / wp.sqrt(usq)
        ux *= scl
        uy *= scl
        uz *= scl
        usq = uc2
        wp.atomic_add(lacc, lane, 6 * (K + 1), f64(1.0))
    feq = _feq_d(drh, ux, uy, uz)
    # rest population of the equilibrium from the exact density sum: sum_i feq_i = sum_i f_i to double
    # round-off (float32 rounding of the equilibria otherwise leaks mass slowly and systematically)
    seq = f64(0.0)
    for i in range(1, Q):
        seq += f64(feq[i])
    feq[0] = float(drh_d - seq)
    tau = tau_0
    if cs_term > 0.0:
        pxx = float(0.0)
        pyy = float(0.0)
        pzz = float(0.0)
        pxy = float(0.0)
        pxz = float(0.0)
        pyz = float(0.0)
        for i in range(1, Q):
            d = fi[i] - feq[i]
            cxf = float(cx_[i])
            cyf = float(cy_[i])
            czf = float(cz_[i])
            pxx += cxf * cxf * d
            pyy += cyf * cyf * d
            pzz += czf * czf * d
            pxy += cxf * cyf * d
            pxz += cxf * czf * d
            pyz += cyf * czf * d
        Qn = wp.sqrt(pxx * pxx + pyy * pyy + pzz * pzz + 2.0 * (pxy * pxy + pxz * pxz + pyz * pyz))
        tau = 0.5 * (tau_0 + wp.sqrt(tau_0 * tau_0 + cs_term * Qn / rh))
    if (cmv & 4) != 0:  # fine cell next to the coarse region: relaxation time floor
        tau = wp.max(tau, prm[_P_TFLOOR])
    wpl = 1.0 / tau
    wmi = wpl
    if prm[_P_TRT] != 0.0:
        wmi = 1.0 / (0.5 + lam / (tau - 0.5))
    uF = ux * Fx + uy * Fy + uz * Fz
    # post-collision values as f + (change): one float32 rounding at the size of f
    for i in range(1, Q, 2):
        o = i + 1
        cxf = float(cx_[i])
        cyf = float(cy_[i])
        czf = float(cz_[i])
        cu = cxf * ux + cyf * uy + czf * uz
        cF = cxf * Fx + cyf * Fy + czf * Fz
        fp = 0.5 * (fi[i] + fi[o])
        fm = 0.5 * (fi[i] - fi[o])
        ep = 0.5 * (feq[i] + feq[o])
        em = 0.5 * (feq[i] - feq[o])
        Sp = (1.0 - 0.5 * wpl) * wq_[i] * (-3.0 * uF + 9.0 * cu * cF)
        Sm = (1.0 - 0.5 * wmi) * wq_[i] * 3.0 * cF
        cp = -wpl * (fp - ep) + Sp
        cm = -wmi * (fm - em) + Sm
        dst[i * N + n] = fi[i] + (cp + cm)
        dst[o * N + n] = fi[o] + (cp - cm)
    dst[n] = fi[0] + (-wpl * (fi[0] - feq[0]) + (1.0 - 0.5 * wpl) * W0 * (-3.0 * uF))
    rho[n] = rh
    u[n] = ux
    u[N + n] = uy
    u[2 * N + n] = uz
    t = int(0)
    if (fl & FL) != 0:
        mass[n] = rh
    else:
        ms = float(f64(mass[n]) + dm)
        mass[n] = ms
        if prm[_P_FS] != 0.0:
            hf = int(0)
            hg = int(0)
            ni = int(0)
            ha = int(0)
            hp = int(0)
            for i in range(1, Q):  # (n + offset: the ghost planes of periodic axes hold the current flags)
                g = int(flags[n + _off(i, NX, NY)])
                hf = hf | (g & FL)
                hp = hp | (g & PT)
                hg = hg | (g & GS)
                ni += wp.where((g & IF) != 0, 1, 0)
                ha = ha | wp.where((g & (IF | NOF)) == IF, 1, 0)  # interface neighbour attached to the liquid
            # droplet (C++ engine, surface_update): a single cell without liquid neighbours, or a cell of a
            # fragment of a few interface cells that touch only each other (no liquid cell within two cells,
            # at most FRAG_NB interface neighbours) with gas below it; it cannot move in the cell scheme.
            # Tested before filling.
            frag = int(0)
            if hf == 0 and ni > 0 and ni <= FRAG_NB and ha == 0:
                down = _down_dir(gx, gy, gz)
                if down != 0:
                    frag = wp.where((int(flags[n + _off(down, NX, NY)]) & GS) != 0, 1, 0)
            # a cell next to a port that does not draw from it (a source, or a stopped port that may become one) is
            # kept as an interface cell (a source needs a cell in front of it); next to a sink it converts normally
            keep = hp != 0 and port_net >= 0.0
            if hf == 0 and (ni == 0 or frag != 0) and not keep:
                t = T_TO_GAS | T_DROP
            elif ms > (1.0 + KAPPA) * rh or (ms >= (1.0 - KAPPA_L) * rh and hg == 0):
                t = T_TO_FLUID
            elif (ms < -KAPPA * rh or (ms <= KAPPA_L * rh and hf == 0)) and not keep:
                t = T_TO_GAS
            elif keep and ms < -KAPPA * rh:
                t = T_CLIP  # kept cell emptied: its negative mass goes to the neighbours (excess), flag unchanged
    tflag[n] = t


@wp.kernel
def _k_stream_collide(src: wp.array(dtype=float), dst: wp.array(dtype=float), flags: wp.array(dtype=wp.uint8),
                      phi: wp.array(dtype=float), rho: wp.array(dtype=float), u: wp.array(dtype=float),
                      mass: wp.array(dtype=float), obst: wp.array(dtype=int), NX: int, NY: int, N: int,
                      prm: wp.array(dtype=float), okin: wp.array(dtype=wp.vec3), K: int, lacc: wp.array2d(dtype=f64),
                      tflag: wp.array(dtype=int), dims: wp.vec3i, per: wp.vec3i, dec: wp.array(dtype=int),
                      pvel: wp.array(dtype=wp.vec3), cmask: wp.array(dtype=wp.uint8), tl: wp.array(dtype=int),
                      tc: wp.array(dtype=int), ci: int, cap: int, ntx: int, nty: int):
    tid = wp.tid()
    lane = tid % TSc
    j = tid / TSc
    cnt = tc[ci]
    while j < cnt:
        c = _tile_xyz(tl[j], lane, ntx, nty)
        if c[0] < dims[0] and c[1] < dims[1] and c[2] < dims[2]:
            _b_stream_collide(c[0], c[1], c[2], src, dst, flags, phi, rho, u, mass, obst, NX, NY, N, prm, okin, K, lacc,
                              tflag, dims, per, dec, pvel, cmask)
        j += cap


# --------------------------------------------------------------------------------------------- free surface


@wp.func
def _b_surf_filled(x0: int, y0: int, z0: int, flags: wp.array(dtype=wp.uint8), tflag: wp.array(dtype=int), NX: int,
                   NY: int, dims: wp.vec3i, per: wp.vec3i):
    # filled cells: gas neighbours become interface, emptying neighbours are kept (gather form)
    x = x0 + 1
    y = y0 + 1
    z = z0 + 1
    n = x + NX * (y + NY * z)
    fl = int(flags[n])
    if (fl & (GS | IF)) == 0:
        return
    near = int(0)
    for i in range(1, Q):
        near = near | (tflag[_nbw(x, y, z, i, NX, NY, dims, per)] & T_TO_FLUID)
    if near == 0:
        return
    if (fl & GS) != 0:
        tflag[n] = tflag[n] | T_NEW_IF
    else:
        tflag[n] = tflag[n] & (~T_TO_GAS)


@wp.kernel
def _k_surf_filled(flags: wp.array(dtype=wp.uint8), tflag: wp.array(dtype=int), NX: int, NY: int, dims: wp.vec3i,
                   per: wp.vec3i, tl: wp.array(dtype=int), tc: wp.array(dtype=int), ci: int, cap: int, ntx: int,
                   nty: int):
    tid = wp.tid()
    lane = tid % TSc
    j = tid / TSc
    cnt = tc[ci]
    while j < cnt:
        c = _tile_xyz(tl[j], lane, ntx, nty)
        if c[0] < dims[0] and c[1] < dims[1] and c[2] < dims[2]:
            _b_surf_filled(c[0], c[1], c[2], flags, tflag, NX, NY, dims, per)
        j += cap


@wp.func
def _b_surf_newif(x0: int, y0: int, z0: int, f: wp.array(dtype=float), flags: wp.array(dtype=wp.uint8),
                  tflag: wp.array(dtype=int), rho: wp.array(dtype=float), u: wp.array(dtype=float),
                  mass: wp.array(dtype=float), NX: int, NY: int, N: int, dims: wp.vec3i, per: wp.vec3i):
    x = x0 + 1
    y = y0 + 1
    z = z0 + 1
    n = x + NX * (y + NY * z)
    if (int(flags[n]) & FL) != 0:
        # step 4: liquid cells next to an emptied cell become interface
        for i in range(1, Q):
            if (tflag[_nbw(x, y, z, i, NX, NY, dims, per)] & T_TO_GAS) != 0:
                tflag[n] = tflag[n] | T_FLUID_TO_IF
                return
        return
    if (tflag[n] & T_NEW_IF) == 0:
        return
    # step 3: new interface cells from the average of their liquid neighbours
    rs = float(0.0)
    us = wp.vec3(0.0)
    cnt = int(0)
    for i in range(1, Q):
        m = _nbw(x, y, z, i, NX, NY, dims, per)
        if (int(flags[m]) & (FL | IF)) != 0 and (tflag[m] & T_NEW_IF) == 0:
            rs += rho[m]
            us = us + wp.vec3(u[m], u[N + m], u[2 * N + m])
            cnt += 1
    r = float(1.0)
    uu = wp.vec3(0.0)
    if cnt > 0:
        r = rs / float(cnt)
        uu = us / float(cnt)
    fe = _feq(r, uu[0], uu[1], uu[2])
    for i in range(Q):
        f[i * N + n] = fe[i]
    rho[n] = r
    u[n] = uu[0]
    u[N + n] = uu[1]
    u[2 * N + n] = uu[2]
    mass[n] = 0.0


@wp.kernel
def _k_surf_newif(f: wp.array(dtype=float), flags: wp.array(dtype=wp.uint8), tflag: wp.array(dtype=int),
                  rho: wp.array(dtype=float), u: wp.array(dtype=float), mass: wp.array(dtype=float), NX: int, NY: int,
                  N: int, dims: wp.vec3i, per: wp.vec3i, tl: wp.array(dtype=int), tc: wp.array(dtype=int), ci: int,
                  cap: int, ntx: int, nty: int):
    tid = wp.tid()
    lane = tid % TSc
    j = tid / TSc
    cnt = tc[ci]
    while j < cnt:
        c = _tile_xyz(tl[j], lane, ntx, nty)
        if c[0] < dims[0] and c[1] < dims[1] and c[2] < dims[2]:
            _b_surf_newif(c[0], c[1], c[2], f, flags, tflag, rho, u, mass, NX, NY, N, dims, per)
        j += cap


@wp.func
def _b_surf_convert(x0: int, y0: int, z0: int, flags: wp.array(dtype=wp.uint8), tflag: wp.array(dtype=int),
                    rho: wp.array(dtype=float), mass: wp.array(dtype=float), excess: wp.array(dtype=float), NX: int,
                    NY: int):
    n = _cell(z0, y0, x0, NX, NY)
    t = tflag[n]
    if t == 0:
        return
    if (t & T_TO_FLUID) != 0:
        flags[n] = wp.uint8(FL)
        excess[n] = mass[n] - rho[n]
        mass[n] = rho[n]
    elif (t & T_TO_GAS) != 0:
        flags[n] = wp.uint8(GS)
        excess[n] = mass[n]
        mass[n] = 0.0
    elif (t & T_CLIP) != 0:  # kept interface cell next to a port, emptied: flag unchanged
        excess[n] = mass[n]
        mass[n] = 0.0
    elif (t & T_NEW_IF) != 0:
        flags[n] = wp.uint8(IF)
    elif (t & T_FLUID_TO_IF) != 0:
        flags[n] = wp.uint8(IF)
        mass[n] = rho[n]


@wp.kernel
def _k_surf_convert(flags: wp.array(dtype=wp.uint8), tflag: wp.array(dtype=int), rho: wp.array(dtype=float),
                    mass: wp.array(dtype=float), excess: wp.array(dtype=float), NX: int, NY: int, dims: wp.vec3i,
                    tl: wp.array(dtype=int), tc: wp.array(dtype=int), ci: int, cap: int, ntx: int, nty: int):
    tid = wp.tid()
    lane = tid % TSc
    j = tid / TSc
    cnt = tc[ci]
    while j < cnt:
        c = _tile_xyz(tl[j], lane, ntx, nty)
        if c[0] < dims[0] and c[1] < dims[1] and c[2] < dims[2]:
            _b_surf_convert(c[0], c[1], c[2], flags, tflag, rho, mass, excess, NX, NY)
        j += cap


@wp.func
def _b_surf_excess_plan(x0: int, y0: int, z0: int, flags: wp.array(dtype=wp.uint8), tflag: wp.array(dtype=int),
                        excess: wp.array(dtype=float), u: wp.array(dtype=float), emode: wp.array(dtype=int),
                        eshare: wp.array(dtype=float), NX: int, NY: int, N: int, dims: wp.vec3i, per: wp.vec3i,
                        sc: wp.array(dtype=f64), dpos: wp.array(dtype=wp.vec3d), dvel: wp.array(dtype=wp.vec3d),
                        dmass: wp.array(dtype=f64), dcount: wp.array(dtype=int)):
    # where the excess mass of each converted cell goes: interface neighbours (1), fluid neighbours (2),
    # a droplet particle, or the displacement pool
    x = x0 + 1
    y = y0 + 1
    z = z0 + 1
    n = x + NX * (y + NY * z)
    t = tflag[n]
    if (t & (T_TO_FLUID | T_TO_GAS | T_CLIP)) == 0:
        return
    ex = excess[n]
    excess[n] = 0.0
    if ex == 0.0:
        return
    if (t & T_DROP) != 0 and ex > 0.0:
        q = wp.atomic_add(dcount, 0, 1)
        if q < DCAP:
            dpos[q] = wp.vec3d(f64(x), f64(y), f64(z))
            dvel[q] = wp.vec3d(f64(u[n]), f64(u[N + n]), f64(u[2 * N + n]))
            dmass[q] = f64(ex)
            wp.atomic_add(sc, _S_DROPPED, _qm(ex))
        else:
            wp.atomic_sub(dcount, 0, 1)
            wp.atomic_add(sc, _S_LOST, _qm(ex))
            wp.atomic_add(sc, _S_POOL, _qm(ex))
        return
    cnt = int(0)
    for i in range(1, Q):
        if (int(flags[_nbw(x, y, z, i, NX, NY, dims, per)]) & IF) != 0:
            cnt += 1
    if cnt > 0:
        emode[n] = 1
        eshare[n] = ex / float(cnt)
        return
    for i in range(1, Q):
        if (int(flags[_nbw(x, y, z, i, NX, NY, dims, per)]) & FL) != 0:
            cnt += 1
    if cnt == 0:
        wp.atomic_add(sc, _S_LOST, _qm(ex))
        wp.atomic_add(sc, _S_POOL, _qm(ex))
        return
    emode[n] = 2
    eshare[n] = ex / float(cnt)


@wp.kernel
def _k_surf_excess_plan(flags: wp.array(dtype=wp.uint8), tflag: wp.array(dtype=int), excess: wp.array(dtype=float),
                        u: wp.array(dtype=float), emode: wp.array(dtype=int), eshare: wp.array(dtype=float), NX: int,
                        NY: int, N: int, dims: wp.vec3i, per: wp.vec3i, sc: wp.array(dtype=f64),
                        dpos: wp.array(dtype=wp.vec3d), dvel: wp.array(dtype=wp.vec3d), dmass: wp.array(dtype=f64),
                        dcount: wp.array(dtype=int), tl: wp.array(dtype=int), tc: wp.array(dtype=int), ci: int,
                        cap: int, ntx: int, nty: int):
    tid = wp.tid()
    lane = tid % TSc
    j = tid / TSc
    cnt = tc[ci]
    while j < cnt:
        c = _tile_xyz(tl[j], lane, ntx, nty)
        if c[0] < dims[0] and c[1] < dims[1] and c[2] < dims[2]:
            _b_surf_excess_plan(c[0], c[1], c[2], flags, tflag, excess, u, emode, eshare, NX, NY, N, dims, per, sc,
                                dpos, dvel, dmass, dcount)
        j += cap


@wp.func
def _b_gather_stage(x: int, y: int, z: int, f: wp.array(dtype=float), flags: wp.array(dtype=wp.uint8),
                    emode: wp.array(dtype=int), eshare: wp.array(dtype=float), rho: wp.array(dtype=float),
                    mass: wp.array(dtype=float), phi: wp.array(dtype=float), tflag: wp.array(dtype=int), NX: int,
                    NY: int, N: int, dims: wp.vec3i, per: wp.vec3i):
    # (1) excess mass of converted neighbours (gather form); (2) update_neighbour_status, part 1 (new flags
    # staged in tflag); (2) reads the neighbours' flags, which (1) does not change, and the cell's own mass
    n = x + NX * (y + NY * z)
    fl = int(flags[n])
    want = int(0)
    if (fl & IF) != 0:
        want = 1
    elif (fl & FL) != 0:
        want = 2
    if want != 0:
        dm = float(0.0)
        for i in range(1, Q):
            m = _nbw(x, y, z, i, NX, NY, dims, per)
            if emode[m] == want:
                dm += eshare[m]
        if dm != 0.0:
            if want == 1:
                mass[n] = mass[n] + dm
            else:
                _add_to_fluid_cell(f, rho, mass, n, dm, N)
    fl = fl & (FL | IF | GS | SO | MV)
    ph = float(0.0)
    if (fl & FL) != 0:
        ph = 1.0
    elif (fl & IF) != 0:
        ph = _phi_of(mass[n], rho[n])
        hf = int(0)
        hg = int(0)
        for i in range(1, Q):
            g = int(flags[_nbw(x, y, z, i, NX, NY, dims, per)])
            hf = hf | (g & FL)
            hg = hg | (g & GS)
        if hf == 0:
            fl = fl | NOF
        if hg == 0:
            fl = fl | NOG
    tflag[n] = fl
    phi[n] = ph


@wp.kernel
def _k_gather_stage(f: wp.array(dtype=float), flags: wp.array(dtype=wp.uint8), emode: wp.array(dtype=int),
                    eshare: wp.array(dtype=float), rho: wp.array(dtype=float), mass: wp.array(dtype=float),
                    phi: wp.array(dtype=float), tflag: wp.array(dtype=int), NX: int, NY: int, N: int, dims: wp.vec3i,
                    per: wp.vec3i, tl: wp.array(dtype=int), tc: wp.array(dtype=int), ci: int, cap: int, ntx: int,
                    nty: int):
    tid = wp.tid()
    lane = tid % TSc
    j = tid / TSc
    cnt = tc[ci]
    while j < cnt:
        c = _tile_xyz(tl[j], lane, ntx, nty)
        if c[0] < dims[0] and c[1] < dims[1] and c[2] < dims[2]:
            _b_gather_stage(c[0] + 1, c[1] + 1, c[2] + 1, f, flags, emode, eshare, rho, mass, phi, tflag, NX, NY, N,
                            dims, per)
        j += cap


@wp.func
def _b_status_apply(x0: int, y0: int, z0: int, flags: wp.array(dtype=wp.uint8), tflag: wp.array(dtype=int),
                    emode: wp.array(dtype=int), NX: int, NY: int, lred: wp.array2d(dtype=f64), dims: wp.vec3i,
                    per: wp.vec3i, mA: wp.array(dtype=int), mD: wp.array(dtype=int), ntx: int, nty: int,
                    cmask: wp.array(dtype=wp.uint8)):
    n = _cell(z0, y0, x0, NX, NY)
    t = tflag[n]
    flags[n] = wp.uint8(t)
    tflag[n] = 0
    emode[n] = 0
    if (t & (FL | IF)) == 0:
        return
    if int(cmask[n]) == 2:  # deep inside the coarse region (refinement): no tile of its own in the lists
        return
    if (t & IF) != 0:
        wp.atomic_add(lred, n % LANES, 0, f64(1.0))  # interface cells, for the pool
    _mark_cell(x0, y0, z0, wp.where((t & IF) != 0, 1, 0), dims, per, mA, mD, ntx, nty)  # lists of the next step


@wp.kernel
def _k_status_apply(flags: wp.array(dtype=wp.uint8), tflag: wp.array(dtype=int), emode: wp.array(dtype=int), NX: int,
                    NY: int, lred: wp.array2d(dtype=f64), dims: wp.vec3i, per: wp.vec3i, mA: wp.array(dtype=int),
                    mD: wp.array(dtype=int), cmask: wp.array(dtype=wp.uint8), tl: wp.array(dtype=int),
                    tc: wp.array(dtype=int), ci: int, cap: int, ntx: int, nty: int):
    tid = wp.tid()
    lane = tid % TSc
    j = tid / TSc
    cnt = tc[ci]
    while j < cnt:
        c = _tile_xyz(tl[j], lane, ntx, nty)
        if c[0] < dims[0] and c[1] < dims[1] and c[2] < dims[2]:
            _b_status_apply(c[0], c[1], c[2], flags, tflag, emode, NX, NY, lred, dims, per, mA, mD, ntx, nty, cmask)
        j += cap


# --------------------------------------------------------------------------------------------- droplets


@wp.func
def _drop_cell(p: wp.vec3d, NX: int, NY: int, dims: wp.vec3i, per: wp.vec3i) -> int:
    i = wp.min(wp.max(int(wp.round(p[0])), 0), dims[0] + 1)
    j = wp.min(wp.max(int(wp.round(p[1])), 0), dims[1] + 1)
    k = wp.min(wp.max(int(wp.round(p[2])), 0), dims[2] + 1)
    if per[0] != 0:
        if i == 0:
            i = dims[0]
        elif i == dims[0] + 1:
            i = 1
    if per[1] != 0:
        if j == 0:
            j = dims[1]
        elif j == dims[1] + 1:
            j = 1
    if per[2] != 0:
        if k == 0:
            k = dims[2]
        elif k == dims[2] + 1:
            k = 1
    return i + NX * (j + NY * k)


@wp.func
def _wall_vel(c: int, p: wp.vec3d, flags: wp.array(dtype=wp.uint8), obst: wp.array(dtype=int),
              bc: wp.array(dtype=wp.vec3d), bv: wp.array(dtype=wp.vec3d), bw: wp.array(dtype=wp.vec3d), K: int,
              lo: wp.vec3d, dx: f64, dt: f64) -> wp.vec3d:
    k = obst[c]
    if (int(flags[c]) & MV) != 0 and k >= 0 and k < K:
        x = wp.vec3d(lo[0] + (p[0] - f64(0.5)) * dx, lo[1] + (p[1] - f64(0.5)) * dx, lo[2] + (p[2] - f64(0.5)) * dx)
        return (dt / dx) * (bv[k] + wp.cross(bw[k], x - bc[k]))
    return wp.vec3d(f64(0.0), f64(0.0), f64(0.0))


@wp.func
def _drops(f: wp.array(dtype=float), flags: wp.array(dtype=wp.uint8), obst: wp.array(dtype=int),
             rho: wp.array(dtype=float), mass: wp.array(dtype=float), phi: wp.array(dtype=float), NX: int, NY: int,
             N: int, dims: wp.vec3i, per: wp.vec3i, prm: wp.array(dtype=float), bc: wp.array(dtype=wp.vec3d),
             bv: wp.array(dtype=wp.vec3d), bw: wp.array(dtype=wp.vec3d), K: int, lo: wp.vec3d, dx: f64, dt: f64,
             dpos: wp.array(dtype=wp.vec3d), dvel: wp.array(dtype=wp.vec3d), dmass: wp.array(dtype=f64),
             dcount: wp.array(dtype=int), sc: wp.array(dtype=f64), lacc: wp.array2d(dtype=f64)):
    # LBMSolver::advance_drops (one thread), droplets in creation order
    nd = wp.min(dcount[0], DCAP)
    if nd == 0:
        dcount[1] = 0
        return
    # the droplets created in this step (slots dcount[1] .. nd) got their slots from an atomic counter in an order that differs between runs: sort them by
    # their cell (one droplet per cell and step) so that the droplets move and deposit in the same order in every run (bitwise reproducible, 2026-11-11b)
    n_old = wp.min(dcount[1], nd)
    for q in range(n_old + 1, nd):
        xq = dpos[q]
        vq = dvel[q]
        mq = dmass[q]
        kq = xq[0] + f64(NX) * (xq[1] + f64(NY) * xq[2])
        j = q - 1
        while j >= n_old:
            xj = dpos[j]
            if xj[0] + f64(NX) * (xj[1] + f64(NY) * xj[2]) <= kq:
                break
            dpos[j + 1] = dpos[j]
            dvel[j + 1] = dvel[j]
            dmass[j + 1] = dmass[j]
            j -= 1
        dpos[j + 1] = xq
        dvel[j + 1] = vq
        dmass[j + 1] = mq
    g = wp.vec3d(f64(prm[_P_GX]), f64(prm[_P_GY]), f64(prm[_P_GZ]))
    keep = int(0)
    for q in range(nd):
        x = dpos[q]
        v = dvel[q]
        md = dmass[q]
        alive = int(1)
        c = _drop_cell(x, NX, NY, dims, per)
        if (int(flags[c]) & SO) != 0:
            best = int(-1)
            for i in range(1, Q):
                if best < 0:
                    cx = c % NX
                    cy = (c / NX) % NY
                    cz = c / (NX * NY)
                    m = _nbw(cx, cy, cz, i, NX, NY, dims, per)
                    if (int(flags[m]) & SO) == 0:
                        best = m
            if best < 0:  # buried: its mass goes to the free surface
                sc[_S_POOL] = sc[_S_POOL] + md
                continue
            uw = _wall_vel(c, x, flags, obst, bc, bv, bw, K, lo, dx, dt)
            x = wp.vec3d(f64(best % NX), f64((best / NX) % NY), f64(best / (NX * NY)))
            v = uw
            c = best
        v = v + g
        sp = wp.length(v)
        nsub = wp.max(1, int(wp.ceil(sp / f64(0.5))))
        for s in range(nsub):
            if alive == 0:
                break
            xn = x + v / f64(nsub)
            for a in range(3):
                if per[a] != 0:
                    na = f64(dims[a])
                    if xn[a] < f64(0.5):
                        xn[a] = xn[a] + na
                    if xn[a] >= na + f64(0.5):
                        xn[a] = xn[a] - na
            cn = _drop_cell(xn, NX, NY, dims, per)
            if (int(flags[cn]) & SO) != 0:
                uw = _wall_vel(cn, xn, flags, obst, bc, bv, bw, K, lo, dx, dt)
                dp = md * (v - uw)
                k = obst[cn]
                sl = K
                if (int(flags[cn]) & MV) != 0 and k >= 0 and k < K:
                    sl = k
                r = wp.vec3d(xn[0] - f64(0.5), xn[1] - f64(0.5), xn[2] - f64(0.5))
                if sl < K:
                    r = r - (bc[sl] - lo) / dx
                tq = wp.cross(r, dp)
                for a in range(3):
                    lacc[0, 6 * sl + a] = lacc[0, 6 * sl + a] + dp[a]
                    lacc[0, 6 * sl + 3 + a] = lacc[0, 6 * sl + 3 + a] + tq[a]
                v = uw
                break
            x = xn
            c = cn
            target = int(-1)
            if (int(flags[c]) & (FL | IF)) != 0:
                target = c
            else:
                best_s = f64(-1.0e300)
                cx = c % NX
                cy = (c / NX) % NY
                cz = c / (NX * NY)
                for i in range(1, Q):
                    m = _nbw(cx, cy, cz, i, NX, NY, dims, per)
                    gm = int(flags[m])
                    if (gm & (FL | IF)) == 0:
                        continue
                    score = wp.where((gm & IF) != 0, f64(10.0), f64(0.0)) + f64(CX[i]) * v[0] + f64(CY[i]) * v[1] + f64(CZ[i]) * v[2]
                    if score > best_s:
                        best_s = score
                        target = m
            if target >= 0:
                if (int(flags[target]) & IF) != 0:
                    mass[target] = mass[target] + float(md)
                    phi[target] = _phi_of(mass[target], rho[target])
                else:
                    _add_to_fluid_cell(f, rho, mass, target, float(md), N)
                alive = 0
        if alive != 0:
            dpos[keep] = x
            dvel[keep] = v
            dmass[keep] = md
            keep += 1
    dcount[0] = keep
    dcount[1] = keep


@wp.kernel
def _k_mid(f: wp.array(dtype=float), flags: wp.array(dtype=wp.uint8), obst: wp.array(dtype=int),
           rho: wp.array(dtype=float), mass: wp.array(dtype=float), phi: wp.array(dtype=float), NX: int, NY: int,
           N: int, dims: wp.vec3i, per: wp.vec3i, prm: wp.array(dtype=float), bc: wp.array(dtype=wp.vec3d),
           bv: wp.array(dtype=wp.vec3d), bw: wp.array(dtype=wp.vec3d), K: int, lo: wp.vec3d, dx: f64, dt: f64,
           dpos: wp.array(dtype=wp.vec3d), dvel: wp.array(dtype=wp.vec3d), dmass: wp.array(dtype=f64),
           dcount: wp.array(dtype=int), sc: wp.array(dtype=f64), lacc: wp.array2d(dtype=f64),
           lred: wp.array2d(dtype=f64)):
    # one thread, after the surface update: (1) clamp count and the moving-wall mass injection of the
    # collision (taken back from the pool), (2) droplets, (3) the share of the pool released this step and
    # the interface-cell count (lanes filled by _k_status_apply); with interface cells (the usual case) the
    # pool share per interface cell is set here, otherwise the liquid mass is counted first (_k_pool_count_fluid,
    # _k_pool_mid)
    e = 6 * (K + 1)
    cl = _lane_sum(lacc, e, 1)
    inj = _lane_sum(lacc, e + 1, 1)
    sc[_S_CLAMPED] = sc[_S_CLAMPED] + cl
    sc[_S_POOL] = sc[_S_POOL] - inj
    sc[_S_INJ] = sc[_S_INJ] + inj
    for q in range(NPORT):
        sc[_S_PORT0 + q] = sc[_S_PORT0 + q] + _lane_sum(lacc, e + 2 + q, 1)
    if prm[_P_FS] != 0.0:
        _drops(f, flags, obst, rho, mass, phi, NX, NY, N, dims, per, prm, bc, bv, bw, K, lo, dx, dt, dpos, dvel, dmass,
               dcount, sc, lacc)
    pool = sc[_S_POOL] * wp.min(f64(1.0), f64(1.0) / wp.max(f64(prm[_P_POOLR]), f64(1.0)))
    act = f64(1.0)
    if sc[_S_POOL] == f64(0.0) or wp.abs(pool) < f64(1.0e-12):
        act = f64(0.0)
    sc[_S_PAMT] = pool * act
    sc[_S_PMODE] = f64(-1.0) * act  # -1: counting
    nif = _lane_sum(lred, 0, 1)
    for l in range(LANES):
        lred[l, 1] = f64(0.0)
    sc[_S_NIF] = nif
    if act != f64(0.0) and prm[_P_FS] != 0.0 and nif > f64(0.0):  # as _k_pool_mid
        sc[_S_SPREAD] = sc[_S_SPREAD] + wp.abs(pool)
        sc[_S_PMODE] = f64(1.0)
        sc[_S_PSHARE] = f64(float(pool / nif))
        sc[_S_POOL] = sc[_S_POOL] - pool


# --------------------------------------------------------------------------------------------- droplets, parallel (2026-11-12)
# The same droplet update as _drops, in three kernels (WarpLBMSolver.PARALLEL_DROPS, default on). The motion of a droplet
# (gravity, sub-steps, wall hits, the target cell of a deposit) reads only the flags, the obstacle ids and the box kinematics,
# which no droplet changes; so the motions are independent and run one thread per droplet (_k_drops_move). Every side effect
# (pool, momentum of the wall hits in lacc, deposits into the liquid, the compaction of the kept droplets) is then applied by one
# thread in creation order (_k_mid_post), with the same float operations in the same order as _drops: the result is bitwise
# identical to the serial kernel (checked: scratchpad check_parallel_drops.py, fields and counters after whole runs).
DK_KEEP, DK_WALL, DK_DEPOSIT, DK_BURIED = 0, 1, 2, 3
DMOVE_THREADS = 1024  # threads of _k_drops_move (grid-stride over the droplets; fixed so that the launch can be captured)


@wp.func
def _drops_sort_new(NX: int, NY: int, dpos: wp.array(dtype=wp.vec3d), dvel: wp.array(dtype=wp.vec3d),
                    dmass: wp.array(dtype=f64), dcount: wp.array(dtype=int)):
    # the first part of _drops: the droplets created in this step sorted by their cell (bitwise reproducible order)
    nd = wp.min(dcount[0], DCAP)
    if nd == 0:
        return
    n_old = wp.min(dcount[1], nd)
    for q in range(n_old + 1, nd):
        xq = dpos[q]
        vq = dvel[q]
        mq = dmass[q]
        kq = xq[0] + f64(NX) * (xq[1] + f64(NY) * xq[2])
        j = q - 1
        while j >= n_old:
            xj = dpos[j]
            if xj[0] + f64(NX) * (xj[1] + f64(NY) * xj[2]) <= kq:
                break
            dpos[j + 1] = dpos[j]
            dvel[j + 1] = dvel[j]
            dmass[j + 1] = dmass[j]
            j -= 1
        dpos[j + 1] = xq
        dvel[j + 1] = vq
        dmass[j + 1] = mq


@wp.kernel
def _k_mid_pre(lacc: wp.array2d(dtype=f64), K: int, sc: wp.array(dtype=f64), prm: wp.array(dtype=float), NX: int, NY: int,
               dpos: wp.array(dtype=wp.vec3d), dvel: wp.array(dtype=wp.vec3d), dmass: wp.array(dtype=f64),
               dcount: wp.array(dtype=int)):
    # one thread: part (1) of _k_mid and the sort of the new droplets
    e = 6 * (K + 1)
    cl = _lane_sum(lacc, e, 1)
    inj = _lane_sum(lacc, e + 1, 1)
    sc[_S_CLAMPED] = sc[_S_CLAMPED] + cl
    sc[_S_POOL] = sc[_S_POOL] - inj
    sc[_S_INJ] = sc[_S_INJ] + inj
    for q in range(NPORT):
        sc[_S_PORT0 + q] = sc[_S_PORT0 + q] + _lane_sum(lacc, e + 2 + q, 1)
    if prm[_P_FS] != 0.0:
        _drops_sort_new(NX, NY, dpos, dvel, dmass, dcount)


@wp.kernel
def _k_drops_move(flags: wp.array(dtype=wp.uint8), obst: wp.array(dtype=int), NX: int, NY: int, dims: wp.vec3i,
                  per: wp.vec3i, prm: wp.array(dtype=float), bc: wp.array(dtype=wp.vec3d), bv: wp.array(dtype=wp.vec3d),
                  bw: wp.array(dtype=wp.vec3d), K: int, lo: wp.vec3d, dx: f64, dt: f64, dpos: wp.array(dtype=wp.vec3d),
                  dvel: wp.array(dtype=wp.vec3d), dmass: wp.array(dtype=f64), dcount: wp.array(dtype=int), rkind: wp.array(dtype=int),
                  rx: wp.array(dtype=wp.vec3d), rv: wp.array(dtype=wp.vec3d), rtgt: wp.array(dtype=int),
                  rdp: wp.array(dtype=wp.vec3d), rtq: wp.array(dtype=wp.vec3d), rsl: wp.array(dtype=int),
                  rm: wp.array(dtype=f64), rkeep: wp.array(dtype=int)):
    # the motion loop of _drops for droplet q (same code); results to the r* arrays, no side effect
    if prm[_P_FS] == 0.0:
        return
    nd = wp.min(dcount[0], DCAP)
    g = wp.vec3d(f64(prm[_P_GX]), f64(prm[_P_GY]), f64(prm[_P_GZ]))
    q = wp.tid()
    if q == 0:
        rkeep[DCAP] = nd  # count for _k_drops_compact
    while q < nd:
        x = dpos[q]
        v = dvel[q]
        rm[q] = dmass[q]
        kind = int(DK_KEEP)
        alive = int(1)
        c = _drop_cell(x, NX, NY, dims, per)
        buried = int(0)
        if (int(flags[c]) & SO) != 0:
            best = int(-1)
            for i in range(1, Q):
                if best < 0:
                    cx = c % NX
                    cy = (c / NX) % NY
                    cz = c / (NX * NY)
                    m = _nbw(cx, cy, cz, i, NX, NY, dims, per)
                    if (int(flags[m]) & SO) == 0:
                        best = m
            if best < 0:  # buried: its mass goes to the free surface
                buried = 1
            else:
                uw = _wall_vel(c, x, flags, obst, bc, bv, bw, K, lo, dx, dt)
                x = wp.vec3d(f64(best % NX), f64((best / NX) % NY), f64(best / (NX * NY)))
                v = uw
                c = best
        if buried != 0:
            rkind[q] = int(DK_BURIED)
        else:
            v = v + g
            sp = wp.length(v)
            nsub = wp.max(1, int(wp.ceil(sp / f64(0.5))))
            for s in range(nsub):
                if alive == 0:
                    break
                xn = x + v / f64(nsub)
                for a in range(3):
                    if per[a] != 0:
                        na = f64(dims[a])
                        if xn[a] < f64(0.5):
                            xn[a] = xn[a] + na
                        if xn[a] >= na + f64(0.5):
                            xn[a] = xn[a] - na
                cn = _drop_cell(xn, NX, NY, dims, per)
                if (int(flags[cn]) & SO) != 0:
                    uw = _wall_vel(cn, xn, flags, obst, bc, bv, bw, K, lo, dx, dt)
                    k = obst[cn]
                    sl = K
                    if (int(flags[cn]) & MV) != 0 and k >= 0 and k < K:
                        sl = k
                    r = wp.vec3d(xn[0] - f64(0.5), xn[1] - f64(0.5), xn[2] - f64(0.5))
                    if sl < K:
                        r = r - (bc[sl] - lo) / dx
                    dp = dmass[q] * (v - uw)  # as in _drops; summed in order by _k_mid_post
                    rdp[q] = dp
                    rtq[q] = wp.cross(r, dp)
                    rsl[q] = sl
                    kind = int(DK_WALL)
                    v = uw
                    break
                x = xn
                c = cn
                target = int(-1)
                if (int(flags[c]) & (FL | IF)) != 0:
                    target = c
                else:
                    best_s = f64(-1.0e300)
                    cx = c % NX
                    cy = (c / NX) % NY
                    cz = c / (NX * NY)
                    for i in range(1, Q):
                        m = _nbw(cx, cy, cz, i, NX, NY, dims, per)
                        gm = int(flags[m])
                        if (gm & (FL | IF)) == 0:
                            continue
                        score = wp.where((gm & IF) != 0, f64(10.0), f64(0.0)) + f64(CX[i]) * v[0] + f64(CY[i]) * v[1] + f64(CZ[i]) * v[2]
                        if score > best_s:
                            best_s = score
                            target = m
                if target >= 0:
                    rtgt[q] = target
                    kind = int(DK_DEPOSIT)
                    alive = 0
            rkind[q] = kind
            rx[q] = x
            rv[q] = v
        q += DMOVE_THREADS


@wp.kernel
def _k_mid_post(f: wp.array(dtype=float), flags: wp.array(dtype=wp.uint8), rho: wp.array(dtype=float),
                mass: wp.array(dtype=float), phi: wp.array(dtype=float), N: int, K: int, prm: wp.array(dtype=float),
                dmass: wp.array(dtype=f64), dpos: wp.array(dtype=wp.vec3d), dvel: wp.array(dtype=wp.vec3d),
                dcount: wp.array(dtype=int), sc: wp.array(dtype=f64), lacc: wp.array2d(dtype=f64),
                lred: wp.array2d(dtype=f64), rkind: wp.array(dtype=int), rx: wp.array(dtype=wp.vec3d),
                rv: wp.array(dtype=wp.vec3d), rtgt: wp.array(dtype=int), rdp: wp.array(dtype=wp.vec3d),
                rtq: wp.array(dtype=wp.vec3d), rsl: wp.array(dtype=int), rm: wp.array(dtype=f64), rkeep: wp.array(dtype=int)):
    # one thread: the side effects of the droplets in creation order (as _drops), the slots of the kept droplets (moved by
    # _k_drops_compact), then parts (3) of _k_mid
    if prm[_P_FS] != 0.0:
        nd = wp.min(dcount[0], DCAP)
        if nd == 0:
            dcount[1] = 0
        else:
            keep = int(0)
            # the wall hits on static walls (slot K, most of the droplets resting on a wall) are summed in registers in the same
            # order as in lacc (the other slots in lacc): the same additions, written back once
            a0 = lacc[0, 6 * K + 0]
            a1 = lacc[0, 6 * K + 1]
            a2 = lacc[0, 6 * K + 2]
            a3 = lacc[0, 6 * K + 3]
            a4 = lacc[0, 6 * K + 4]
            a5 = lacc[0, 6 * K + 5]
            for q in range(nd):
                kind = rkind[q]
                md = rm[q]
                rkeep[q] = -1
                if kind == DK_BURIED:
                    sc[_S_POOL] = sc[_S_POOL] + md
                    continue
                if kind == DK_DEPOSIT:
                    target = rtgt[q]
                    if (int(flags[target]) & IF) != 0:
                        mass[target] = mass[target] + float(md)
                        phi[target] = _phi_of(mass[target], rho[target])
                    else:
                        _add_to_fluid_cell(f, rho, mass, target, float(md), N)
                    continue
                if kind == DK_WALL:
                    dp = rdp[q]
                    sl = rsl[q]
                    tq = rtq[q]
                    if sl == K:
                        a0 = a0 + dp[0]
                        a3 = a3 + tq[0]
                        a1 = a1 + dp[1]
                        a4 = a4 + tq[1]
                        a2 = a2 + dp[2]
                        a5 = a5 + tq[2]
                    else:
                        for a in range(3):
                            lacc[0, 6 * sl + a] = lacc[0, 6 * sl + a] + dp[a]
                            lacc[0, 6 * sl + 3 + a] = lacc[0, 6 * sl + 3 + a] + tq[a]
                rkeep[q] = keep
                keep += 1
            lacc[0, 6 * K + 0] = a0
            lacc[0, 6 * K + 1] = a1
            lacc[0, 6 * K + 2] = a2
            lacc[0, 6 * K + 3] = a3
            lacc[0, 6 * K + 4] = a4
            lacc[0, 6 * K + 5] = a5
            dcount[0] = keep
            dcount[1] = keep
    pool = sc[_S_POOL] * wp.min(f64(1.0), f64(1.0) / wp.max(f64(prm[_P_POOLR]), f64(1.0)))
    act = f64(1.0)
    if sc[_S_POOL] == f64(0.0) or wp.abs(pool) < f64(1.0e-12):
        act = f64(0.0)
    sc[_S_PAMT] = pool * act
    sc[_S_PMODE] = f64(-1.0) * act  # -1: counting
    nif = _lane_sum(lred, 0, 1)
    for l in range(LANES):
        lred[l, 1] = f64(0.0)
    sc[_S_NIF] = nif
    if act != f64(0.0) and prm[_P_FS] != 0.0 and nif > f64(0.0):  # as _k_pool_mid
        sc[_S_SPREAD] = sc[_S_SPREAD] + wp.abs(pool)
        sc[_S_PMODE] = f64(1.0)
        sc[_S_PSHARE] = f64(float(pool / nif))
        sc[_S_POOL] = sc[_S_POOL] - pool


@wp.kernel
def _k_drops_compact(prm: wp.array(dtype=float), dcount: wp.array(dtype=int), rkeep: wp.array(dtype=int), rx: wp.array(dtype=wp.vec3d),
                     rv: wp.array(dtype=wp.vec3d), rm: wp.array(dtype=f64), nprev: wp.array(dtype=int), dpos: wp.array(dtype=wp.vec3d),
                     dvel: wp.array(dtype=wp.vec3d), dmass: wp.array(dtype=f64)):
    # the kept droplets to their slots (as the compaction of _drops: position, velocity, mass of the droplet); nprev[0] is the count
    # before _k_mid_post (the loop of _k_mid_post set rkeep for the droplets 0 .. nprev - 1)
    if prm[_P_FS] == 0.0:
        return
    nd = nprev[0]
    q = wp.tid()
    while q < nd:
        k = rkeep[q]
        if k >= 0:
            dpos[k] = rx[q]
            dvel[k] = rv[q]
            dmass[k] = rm[q]
        q += DMOVE_THREADS


# --------------------------------------------------------------------------------------------- pool, end of step


@wp.func
def _b_pool_count_fluid(x0: int, y0: int, z0: int, flags: wp.array(dtype=wp.uint8), rho: wp.array(dtype=float),
                        NX: int, NY: int, sc: wp.array(dtype=f64), prm: wp.array(dtype=float),
                        lred: wp.array2d(dtype=f64)):
    # the liquid mass is only needed without interface cells (or without a free surface): mode -1
    if sc[_S_PMODE] != f64(-1.0):
        return
    n = _cell(z0, y0, x0, NX, NY)
    if (int(flags[n]) & FL) != 0:
        wp.atomic_add(lred, n % LANES, 1, _qf(rho[n]))


@wp.kernel
def _k_pool_count_fluid(flags: wp.array(dtype=wp.uint8), rho: wp.array(dtype=float), NX: int, NY: int,
                        sc: wp.array(dtype=f64), prm: wp.array(dtype=float), lred: wp.array2d(dtype=f64),
                        dims: wp.vec3i, tl: wp.array(dtype=int), tc: wp.array(dtype=int), ci: int, cap: int, ntx: int,
                        nty: int):
    tid = wp.tid()
    lane = tid % TSc
    j = tid / TSc
    cnt = tc[ci]
    while j < cnt:
        c = _tile_xyz(tl[j], lane, ntx, nty)
        if c[0] < dims[0] and c[1] < dims[1] and c[2] < dims[2]:
            _b_pool_count_fluid(c[0], c[1], c[2], flags, rho, NX, NY, sc, prm, lred)
        j += cap


@wp.kernel
def _k_pool_mid(sc: wp.array(dtype=f64), prm: wp.array(dtype=float), lred: wp.array2d(dtype=f64)):
    if sc[_S_PMODE] != f64(-1.0):
        return
    nif = sc[_S_NIF]
    mfl = _lane_sum(lred, 1, 0)
    pool = sc[_S_PAMT]
    sc[_S_SPREAD] = sc[_S_SPREAD] + wp.abs(pool)
    if prm[_P_FS] != 0.0 and nif > f64(0.0):
        sc[_S_PMODE] = f64(1.0)
        sc[_S_PSHARE] = f64(float(pool / nif))
    elif mfl > f64(0.0):
        sc[_S_PMODE] = f64(2.0)
        sc[_S_PSHARE] = pool / mfl
    else:
        sc[_S_PMODE] = f64(0.0)
        sc[_S_LOST] = sc[_S_LOST] + pool
    sc[_S_POOL] = sc[_S_POOL] - pool


@wp.func
def _b_pool_apply(x0: int, y0: int, z0: int, f: wp.array(dtype=float), flags: wp.array(dtype=wp.uint8),
                  rho: wp.array(dtype=float), mass: wp.array(dtype=float), phi: wp.array(dtype=float), NX: int,
                  NY: int, N: int, sc: wp.array(dtype=f64)):
    mode = sc[_S_PMODE]
    if mode <= f64(0.0):
        return
    n = _cell(z0, y0, x0, NX, NY)
    fl = int(flags[n])
    if mode == f64(1.0):
        if (fl & IF) != 0:
            mass[n] = mass[n] + float(sc[_S_PSHARE])
            phi[n] = _phi_of(mass[n], rho[n])
    elif (fl & FL) != 0:
        x = float(sc[_S_PSHARE])  # relative density change (scale 1 + x)
        for i in range(Q):
            fv = f[i * N + n]
            f[i * N + n] = fv + (fv + WQ[i]) * x
        rho[n] = rho[n] + rho[n] * x
        mass[n] = rho[n]


@wp.kernel
def _k_pool_apply(f: wp.array(dtype=float), flags: wp.array(dtype=wp.uint8), rho: wp.array(dtype=float),
                  mass: wp.array(dtype=float), phi: wp.array(dtype=float), NX: int, NY: int, N: int,
                  sc: wp.array(dtype=f64), dims: wp.vec3i, tl: wp.array(dtype=int), tc: wp.array(dtype=int), ci: int,
                  cap: int, ntx: int, nty: int):
    tid = wp.tid()
    lane = tid % TSc
    j = tid / TSc
    cnt = tc[ci]
    while j < cnt:
        c = _tile_xyz(tl[j], lane, ntx, nty)
        if c[0] < dims[0] and c[1] < dims[1] and c[2] < dims[2]:
            _b_pool_apply(c[0], c[1], c[2], f, flags, rho, mass, phi, NX, NY, N, sc)
        j += cap


@wp.kernel
def _k_end_step(lacc: wp.array2d(dtype=f64), K: int, fout: wp.array(dtype=f64), fscale: f64, tscale: f64, dt: f64,
                bc: wp.array(dtype=wp.vec3d), bR: wp.array(dtype=wp.mat33d), bv: wp.array(dtype=wp.vec3d),
                bw: wp.array(dtype=wp.vec3d), bh: wp.array(dtype=wp.vec3d), lo: wp.vec3d, dx: f64,
                okin: wp.array(dtype=wp.vec3), obox: wp.array(dtype=wp.vec3), tc: wp.array(dtype=int)):
    # thread e < 3 (K + 1): force / torque component e of the step (fout: force_last, torque_last, impulse,
    # angular impulse, (K + 1) x 3 each; lattice momentum per step x fscale = N, torque arms in cells x
    # tscale = fscale dx gives N m); the next K threads advance the obstacles. Thread 0 also keeps the
    # largest tile counts (read by the host to size the launches) and resets the counts for the next step.
    e = wp.tid()
    S = 3 * (K + 1)
    if e == 0:
        for i in range(3):
            tc[3 + i] = wp.max(tc[3 + i], tc[i])
            tc[i] = 0
    if e < S:
        k = e / 3
        a = e - 3 * k
        fs = _lane_sum(lacc, 6 * k + a, 1)
        ts = _lane_sum(lacc, 6 * k + 3 + a, 1)
        fout[e] = fs * fscale
        fout[S + e] = ts * tscale
        fout[2 * S + e] = fout[2 * S + e] + fs * fscale * dt
        fout[3 * S + e] = fout[3 * S + e] + ts * tscale * dt
    else:
        integrate_box(bc, bR, bv, bw, e - S, dt)
        _box_lattice(bc, bR, bh, bv, bw, e - S, lo, dx, dt, okin, obox)


@wp.kernel
def _k_gap_end(lgap: wp.array2d(dtype=f64), gimp: wp.array(dtype=f64), fscale: f64, tscale: f64, dt: f64):
    # thread e < 6: impulse of the masked gap cells on the moving boxes (force e < 3, torque about the lattice origin e >= 3), summed over the steps;
    # e = 6, 7: sum of (density - 1) and count of the sampling cells (gmask 2), times dt
    e = wp.tid()
    a = _lane_sum(lgap, e, 1)
    if e >= 8:  # the pocket sums of this step (used by _k_gap_apply): only zeroed
        return
    sc = wp.where(e < 3, fscale, tscale)
    if e >= 6:
        sc = f64(1.0)
    gimp[e] = gimp[e] + a * sc * dt


@wp.kernel
def _k_gap_sum(flags: wp.array(dtype=wp.uint8), rho: wp.array(dtype=float), gmask: wp.array(dtype=wp.uint8), lgap: wp.array2d(dtype=f64), NX: int,
               NY: int, dims: wp.vec3i, tl: wp.array(dtype=int), tc: wp.array(dtype=int), ci: int, cap: int, ntx: int, nty: int):
    # after the step: density sums of the liquid cells of a sealed pocket (gmask 3, columns 8, 9) and of the sampling cells around it (gmask 2, columns 10, 11)
    tid = wp.tid()
    lane = tid % TSc
    j = tid / TSc
    cnt = tc[ci]
    while j < cnt:
        c = _tile_xyz(tl[j], lane, ntx, nty)
        if c[0] < dims[0] and c[1] < dims[1] and c[2] < dims[2]:
            n = _cell(c[2], c[1], c[0], NX, NY)
            g = int(gmask[n])
            if (g == 2 or g == 3) and (int(flags[n]) & FL) != 0:
                col = wp.where(g == 3, 8, 10)
                wp.atomic_add(lgap, n % LANES, col, _qf(rho[n] - 1.0))
                wp.atomic_add(lgap, n % LANES, col + 1, f64(1.0))
        j += cap


@wp.kernel
def _k_gap_apply(f: wp.array(dtype=float), flags: wp.array(dtype=wp.uint8), rho: wp.array(dtype=float), mass: wp.array(dtype=float),
                 gmask: wp.array(dtype=wp.uint8), lgap: wp.array2d(dtype=f64), sc: wp.array(dtype=f64), NX: int, NY: int, N: int, dims: wp.vec3i,
                 tl: wp.array(dtype=int), tc: wp.array(dtype=int), ci: int, cap: int, ntx: int, nty: int):
    # the liquid of a sealed pocket (gmask 3) at the mean density of the sampling cells around it (gmask 2); the mass it gains or loses goes to / comes from the
    # displacement pool of the engine (spread over the free surface at the next step, as the liquid of covered cells): a transfer through the unresolved gap,
    # exact in mass. Every thread forms the factor from the lane sums in the same order.
    sp = f64(0.0)
    np_ = f64(0.0)
    so = f64(0.0)
    no = f64(0.0)
    for l in range(LANES):
        sp += lgap[l, 8]
        np_ += lgap[l, 9]
        so += lgap[l, 10]
        no += lgap[l, 11]
    if np_ == f64(0.0) or no == f64(0.0):
        return
    rp = f64(1.0) + sp / np_
    ro = f64(1.0) + so / no
    xp = float(ro / rp - f64(1.0))
    tid = wp.tid()
    lane = tid % TSc
    j = tid / TSc
    cnt = tc[ci]
    while j < cnt:
        c = _tile_xyz(tl[j], lane, ntx, nty)
        if c[0] < dims[0] and c[1] < dims[1] and c[2] < dims[2]:
            n = _cell(c[2], c[1], c[0], NX, NY)
            g = int(gmask[n])
            if g == 3 and (int(flags[n]) & FL) != 0:
                r0 = rho[n]
                for i in range(Q):
                    fv = f[i * N + n]
                    f[i * N + n] = fv + (fv + WQ[i]) * xp
                rho[n] = r0 + r0 * xp
                mass[n] = rho[n]
                wp.atomic_add(sc, _S_POOL, _qm(r0 - rho[n]))
        j += cap


@wp.kernel
def _k_zero_f64(a: wp.array(dtype=f64)):
    a[wp.tid()] = f64(0.0)


@wp.kernel
def _k_zero_u8(a: wp.array(dtype=wp.uint8)):
    a[wp.tid()] = wp.uint8(0)


@wp.kernel
def _k_reset_max(tc: wp.array(dtype=int)):
    tc[3 + wp.tid()] = 0


@wp.kernel
def _k_clear_tflag(tflag: wp.array(dtype=int), NX: int, NY: int):
    z0, y0, x0 = wp.tid()
    tflag[_cell(z0, y0, x0, NX, NY)] = 0


@wp.kernel
def _k_total_mass(flags: wp.array(dtype=wp.uint8), rho: wp.array(dtype=float), mass: wp.array(dtype=float), NX: int,
                  NY: int, lred: wp.array2d(dtype=f64)):
    z0, y0, x0 = wp.tid()
    n = _cell(z0, y0, x0, NX, NY)
    fl = int(flags[n])
    if (fl & FL) != 0:
        wp.atomic_add(lred, n % LANES, 2, _qf(rho[n]))
    elif (fl & IF) != 0:
        wp.atomic_add(lred, n % LANES, 2, _qf(mass[n]))


@wp.kernel
def _k_zero_col(lred: wp.array2d(dtype=f64), col: int):
    l = wp.tid()
    lred[l, col] = f64(0.0)


@wp.kernel
def _k_reset_imp(fout: wp.array(dtype=f64), S: int):
    e = wp.tid()
    fout[2 * S + e] = f64(0.0)
    fout[3 * S + e] = f64(0.0)


# --------------------------------------------------------------------------------------------- host helpers


def _locked(fn):
    """Method decorator: run under the engine's lock (see WarpLBMSolver._lock)."""

    def wrapper(self, *args, **kwargs):
        with self._lock:
            return fn(self, *args, **kwargs)

    wrapper.__name__ = fn.__name__
    wrapper.__doc__ = fn.__doc__
    return wrapper


class _OwnedStream:
    """Keeps the CUDA handle of a stream created through the driver API and destroys it with the engine."""

    def __init__(self, cu, handle):
        self._cu, self._h = cu, handle

    def __del__(self):
        try:
            self._cu.cuStreamDestroy_v2(self._h)
        except Exception:
            pass


def _engine_stream(dev):
    """A non-blocking CUDA stream on ``dev`` (driver API; Warp's own streams are blocking), or a Warp stream
    if the driver library cannot be loaded."""
    import ctypes
    import sys

    try:
        cu = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
        ctx = ctypes.c_void_p(dev.context)
        if cu.cuCtxPushCurrent_v2(ctx) != 0:
            raise OSError("cuCtxPushCurrent failed")
        try:
            h = ctypes.c_void_p()
            if cu.cuStreamCreate(ctypes.byref(h), 1) != 0:  # CU_STREAM_NON_BLOCKING
                raise OSError("cuStreamCreate failed")
        finally:
            cu.cuCtxPopCurrent_v2(ctypes.byref(ctypes.c_void_p()))
        s = wp.Stream(dev, cuda_stream=h.value)
        s._owned = _OwnedStream(cu, h)
        return s
    except Exception:  # pragma: no cover
        return wp.Stream(dev)


def _feq_np(rho: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Shifted equilibrium (19, ...) of density ``rho`` (...) and velocity ``u`` (3, ...) (float64)."""
    usq = 1.5 * (u[0] ** 2 + u[1] ** 2 + u[2] ** 2)
    out = np.empty((Q,) + rho.shape, np.float64)
    for i in range(Q):
        cu = _CX[i] * u[0] + _CY[i] * u[1] + _CZ[i] * u[2]
        out[i] = _W[i] * (rho - 1.0) + _W[i] * rho * (3.0 * cu + 4.5 * cu * cu - usq)
    return out


class WarpLBMSolver:
    """Free-surface D3Q19 LBM on an NVIDIA GPU (Warp); interface :class:`src.native.engine_api.LBMEngine`."""

    backend = "warp"
    GRAPH_STEPS = 8  # lattice steps per captured CUDA graph (even)
    PARALLEL_DROPS = True  # droplets: motions in parallel, side effects in creation order (bitwise as the serial _k_mid; False: _k_mid)
    BOX_GRID = True  # voxelisation: the boxes stamp their cells and tiles first (bitwise as the loop over the boxes per cell; False: loop)
    BOX_GRID_MIN_K = 16  # ... used from this many boxes on (many small boxes, e.g. the ball columns of beer_pong; a few large boxes,
    # e.g. the cup walls of fluid.py, are faster with the loop: measured 2026-11-12, 61 to 166 us against 7 us per step for 5 cup boxes)

    def __init__(self, nx, ny, nz, lo, dx, dt, rho_phys):
        nx, ny, nz = int(nx), int(ny), int(nz)
        if nx < 1 or ny < 1 or nz < 1:
            raise ValueError("LBM: need at least one cell per axis")
        if dx <= 0 or dt <= 0 or rho_phys <= 0:
            raise ValueError("LBM: dx, dt, rho_phys must be > 0")
        self.device = device_label()
        self._dev = d = device()
        # all work of the engine runs on its own non-blocking stream: graphs are captured and launched on
        # it, so the engine can be stepped from any thread (a new one per step in the live windows) while
        # other threads copy arrays (a capture on a blocking stream breaks their synchronous copies)
        self._stream = _engine_stream(d)
        self._lock = threading.RLock()  # held while graphs are captured / launched (reads wait for it)
        self._nx, self._ny, self._nz = nx, ny, nz
        self.NX, self.NY, self.NZ = nx + 2, ny + 2, nz + 2
        self.N = N = self.NX * self.NY * self.NZ
        if float(N) * Q > 4.0e9:
            raise ValueError("LBM: lattice too large")
        self._lo = np.asarray(lo, np.float64).reshape(3)
        self._dx, self._dt, self._rho_phys = float(dx), float(dt), float(rho_phys)
        # parameters (as the C++ defaults)
        self.tau0 = 0.6
        self.smagorinsky = 0.0
        self.collision = 1
        self.trt_lambda = 3.0 / 16.0
        self.free_surface = True
        self.u_clamp = 0.4
        self.pool_relax = 64.0
        self.interface_force_by_mass = False
        self.surface_hydrostatic = True
        self.refine = 0  # two-level grid refinement (src/lbm/warp_refine.py): 0 off, 1 on; set before the first step
        self.refine_margin = 2
        self.refine_tau_floor = 0.55
        self.refine_linear = 1
        self.wall_model = 0  # wall function in the cells next to walls (Spalding's law; 0: off, as before 2026-11-22)
        self._g_lat = (0.0, 0.0, 0.0)
        self._periodic = (False, False, False)
        self._prm_h = None
        self._prm = wp.zeros(NPRM, dtype=float, device=d)
        # fields
        self._f = [wp.zeros(Q * N, dtype=float, device=d), wp.zeros(Q * N, dtype=float, device=d)]
        self._cur = 0
        self._flags = wp.array(np.full(N, SO, np.uint8), dtype=wp.uint8, device=d)
        self._mass = wp.zeros(N, dtype=float, device=d)
        self._phi = wp.zeros(N, dtype=float, device=d)
        self._rho = wp.array(np.ones(N, np.float32), dtype=float, device=d)
        self._u = wp.zeros(3 * N, dtype=float, device=d)
        self._obst = wp.array(np.full(N, -1, np.int32), dtype=int, device=d)
        self._stamp = wp.array(np.full(N, -1, np.int32), dtype=int, device=d)
        self._tflag = wp.zeros(N, dtype=int, device=d)
        self._dec = wp.zeros(N, dtype=int, device=d)
        self._emode = wp.zeros(N, dtype=int, device=d)
        self._excess = wp.zeros(N, dtype=float, device=d)
        self._eshare = wp.zeros(N, dtype=float, device=d)
        self._drho = wp.zeros(N, dtype=float, device=d)
        self._du = wp.zeros(N, dtype=wp.vec3, device=d)
        self._sc = wp.zeros(NSC, dtype=f64, device=d)
        self._pvel = wp.zeros(NPORT, dtype=wp.vec3, device=d)
        self._cmask = wp.zeros(N, dtype=wp.uint8, device=d)  # refinement: covered / near cells (all zero without it)
        self._gmask = wp.zeros(N, dtype=wp.uint8, device=d)  # unresolved gap cells (set_gap_mask; all zero by default: no change of the forces)
        self._gap_pocket = False  # whether the gap mask has cells 2 or 3 (else _k_gap_sum and _k_gap_apply are no-ops and are not launched)
        self._lgap = wp.zeros((LANES, 12), dtype=f64, device=d)
        self._gimp = wp.zeros(8, dtype=f64, device=d)
        self._rf_ready = False
        self._rf_warm = 0
        self._rf_phase = 0
        self._ccur = 0
        self._pvel_h = np.zeros((NPORT, 3))
        self._lred = wp.zeros((LANES, 4), dtype=f64, device=d)
        self._dpos = wp.zeros(DCAP, dtype=wp.vec3d, device=d)
        self._dvel = wp.zeros(DCAP, dtype=wp.vec3d, device=d)
        self._dmass = wp.zeros(DCAP, dtype=f64, device=d)
        self._dcount = wp.zeros(2, dtype=int, device=d)  # count, count kept from the previous step (the sort of the new droplets)
        # per-droplet results of _k_drops_move (kind, position, velocity, deposit target, wall-hit velocity jump and arm, slot)
        self._dres = (wp.zeros(DCAP, dtype=int, device=d), wp.zeros(DCAP, dtype=wp.vec3d, device=d),
                      wp.zeros(DCAP, dtype=wp.vec3d, device=d), wp.zeros(DCAP, dtype=int, device=d),
                      wp.zeros(DCAP, dtype=wp.vec3d, device=d), wp.zeros(DCAP, dtype=wp.vec3d, device=d),
                      wp.zeros(DCAP, dtype=int, device=d), wp.zeros(DCAP, dtype=f64, device=d),
                      wp.zeros(DCAP + 1, dtype=int, device=d))
        # active tiles (see _launch_step): marks of the last step, the lists V, A, D of this step and their
        # counts tc = (V, A, D, largest V, largest A, largest D since the host last read them)
        self._ntx, self._nty, self._ntz = -(-nx // TX), -(-ny // TY), -(-nz // TZ)
        self._nt = nt = self._ntx * self._nty * self._ntz
        self._mA = wp.zeros(nt, dtype=int, device=d)
        self._mD = wp.zeros(nt, dtype=int, device=d)
        self._mV = wp.zeros(nt, dtype=int, device=d)
        self._mB = wp.zeros(nt, dtype=int, device=d)  # BOX_GRID: tiles the boxes' index ranges overlap (_k_box_tiles)
        self._bmin = wp.array(np.full(N, 1 << 30, np.int32), dtype=int, device=d)  # BOX_GRID: first box per cell (_k_box_cells)
        self._tl = [wp.zeros(nt, dtype=int, device=d) for _ in range(3)]
        self._tc = wp.zeros(6, dtype=int, device=d)
        self._tc_host = wp.zeros(6, dtype=int, device="cpu", pinned=True)
        self._tl_all = wp.array(np.arange(nt, dtype=np.int32), dtype=int, device=d)
        self._tc_all = wp.array(np.full(3, nt, np.int32), dtype=int, device=d)
        self._caps = (nt, nt, nt)
        self.active_tiles = True  # False: every step processes the whole lattice (reference / debugging)
        self._K = -1
        self.set_obstacles(np.zeros((0, 3)), np.zeros((0, 3, 3)), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3)))
        self._dirty = False
        self._steps = 0
        self._acc_time = 0.0
        self._graphs = {}
        self._mirrors: dict = {}
        self.timings = (0.0, 0.0, 0.0)
        self._host_done()

    def _wait(self) -> None:
        """Host waits for the work queued on the engine's stream (not during a capture on another thread)."""
        with self._lock:
            wp.synchronize_stream(self._stream)

    def _host_done(self) -> None:
        """Wait for host-side array operations (assign, zero_ ...: the device's current stream), so that the
        engine's stream sees them."""
        wp.synchronize_stream(self._dev)

    # ------------------------------------------------------------------ parameters
    @property
    def g_lat(self):
        return self._g_lat

    @g_lat.setter
    def g_lat(self, g):
        self._g_lat = tuple(float(a) for a in g)

    @property
    def periodic(self):
        return self._periodic

    @periodic.setter
    def periodic(self, p):
        self._periodic = tuple(bool(a) for a in p)

    def _params(self) -> np.ndarray:
        cs = 18.0 * np.sqrt(2.0) * self.smagorinsky * self.smagorinsky
        g = self._g_lat
        return np.array([self.tau0, cs, 1.0 if int(self.collision) == 1 else 0.0, self.trt_lambda, g[0], g[1], g[2],
                         self.u_clamp, self.pool_relax, float(bool(self.interface_force_by_mass)),
                         float(bool(self.surface_hydrostatic)), float(bool(self.free_surface)),
                         float(self.refine_tau_floor) if self.refine else 0.0, float(bool(self.wall_model))], np.float32)

    def _upload_params(self):
        p = self._params()
        if self._prm_h is None or not np.array_equal(p, self._prm_h):
            self._wait()
            self._prm.assign(p)
            self._host_done()
            self._prm_h = p

    # ------------------------------------------------------------------ common launch arguments
    @property
    def _dims(self):
        return wp.vec3i(self._nx, self._ny, self._nz)

    @property
    def _per(self):
        return wp.vec3i(*(1 if p else 0 for p in self._periodic))

    @property
    def _ishape(self):
        return (self._nz, self._ny, self._nx)

    # ------------------------------------------------------------------ setup
    @_locked
    def initialize(self, phi, solid, rho, u) -> None:
        nx, ny, nz = self._nx, self._ny, self._nz
        n = nx * ny * nz
        phi = np.asarray(phi, np.float32).reshape(-1)
        if phi.size != n:
            raise ValueError("phi must have nz*ny*nx entries")
        phi = phi.reshape(nz, ny, nx)
        if solid is not None:
            solid = np.asarray(solid, np.uint8).reshape(-1)
            if solid.size != n:
                raise ValueError("solid must have nz*ny*nx entries")
            solid = solid.reshape(nz, ny, nx)
        if rho is not None:
            rho = np.asarray(rho, np.float32).reshape(-1)
            if rho.size != n:
                raise ValueError("rho must have nz*ny*nx entries")
            rho = rho.reshape(nz, ny, nx)
        if u is not None:
            u = np.asarray(u, np.float32).reshape(-1)
            if u.size != 3 * n:
                raise ValueError("u must have nz*ny*nx*3 entries")
            u = u.reshape(nz, ny, nx, 3)
        NZ, NY, NX = self.NZ, self.NY, self.NX
        I = (slice(1, -1), slice(1, -1), slice(1, -1))
        flags = np.full((NZ, NY, NX), SO, np.uint8)
        fi = np.where(phi >= 1.0, FL, np.where(phi <= 1e-6, GS, IF)).astype(np.uint8)
        if not self.free_surface:
            fi[:] = FL
        if solid is not None:
            fi[solid != 0] = SO
        flags[I] = fi
        R = np.ones((NZ, NY, NX), np.float32)
        U = np.zeros((3, NZ, NY, NX), np.float32)
        if rho is not None:
            R[I] = rho
        if u is not None:
            live = (fi != GS) & (fi != SO)
            for a in range(3):
                U[a][I] = np.where(live, u[..., a], 0.0)
        self._sync_ghosts_np(flags, R, U)
        # a fluid cell next to gas becomes (full) interface
        gas = flags == GS
        near_gas = np.zeros_like(gas)
        for i in range(1, Q):
            near_gas[I] |= self._shift_np(gas, i)[I]
        tmp = flags.copy()
        tmp[I] = np.where((flags[I] == FL) & near_gas[I], IF, flags[I])
        flags = tmp
        fl = flags[I]
        r = R[I].astype(np.float64)
        mass = np.zeros((NZ, NY, NX), np.float32)
        mass[I] = np.where(fl == FL, r, np.where(fl == IF, r * np.clip(phi.astype(np.float64), 0.0, 1.0), 0.0))
        f = np.zeros((Q, NZ, NY, NX), np.float32)
        f[(slice(None),) + I] = _feq_np(R[I].astype(np.float64), U[(slice(None),) + I].astype(np.float64))
        dead = (fl == GS) | (fl == SO)
        R[I] = np.where(dead, 1.0, R[I])
        for a in range(3):
            U[a][I] = np.where(dead, 0.0, U[a][I])
        d = self._dev
        self._wait()
        self._f[0].assign(f.reshape(-1))
        self._f[1].assign(f.reshape(-1))
        self._cur = 0
        self._flags.assign(flags.reshape(-1))
        self._mass.assign(mass.reshape(-1))
        self._rho.assign(R.reshape(-1))
        self._u.assign(U.reshape(-1))
        self._phi.zero_()
        self._obst.fill_(-1)
        self._stamp.fill_(-1)
        self._tflag.zero_()
        self._dec.zero_()
        self._emode.zero_()
        self._excess.zero_()
        self._sc.zero_()
        self._dcount.zero_()
        self._mA.zero_()
        self._mD.zero_()
        self._mV.zero_()
        self._tc.zero_()
        self._cmask.zero_()
        self._rf_ready = False  # refinement restarts at the next step
        self._rf_warm = 0
        self._rf_phase = 0
        self._host_done()
        self._dirty = self._K > 0
        self._upload_params()
        self._status()
        self._lred.zero_()
        self._ghosts(self._cur)
        self._count_tiles()
        self._wait()
        self._mirrors.clear()

    def _shift_np(self, a: np.ndarray, i: int) -> np.ndarray:
        """``out[n] = a[nb(n, i)]`` on the padded array (interior meaningful; periodic wrap)."""
        out = np.roll(a, shift=(-_CZ[i], -_CY[i], -_CX[i]), axis=(0, 1, 2))
        return out

    def _sync_ghosts_np(self, flags, R, U):
        px, py, pz = self._periodic
        nx, ny, nz = self._nx, self._ny, self._nz
        arrs = [flags, R, U[0], U[1], U[2]]
        if px:
            for a in arrs:
                a[:, :, 0] = a[:, :, nx]
                a[:, :, nx + 1] = a[:, :, 1]
        if py:
            for a in arrs:
                a[:, 0, :] = a[:, ny, :]
                a[:, ny + 1, :] = a[:, 1, :]
        if pz:
            for a in arrs:
                a[0] = a[nz]
                a[nz + 1] = a[1]

    @_locked
    def set_obstacles(self, centers, rotations, half_extents, velocity, omega) -> None:
        b = box_arrays_f64(centers, rotations, half_extents, velocity, omega)
        K = len(b["c"])
        if K > 32000:
            raise ValueError("LBM: too many obstacles")
        d = self._dev
        self._wait()  # the queued steps read the box arrays
        if K != self._K:
            self._K = K
            S = 3 * (K + 1)
            self._fout = wp.zeros(4 * S, dtype=f64, device=d)
            self._lacc = wp.zeros((LANES, 6 * (K + 1) + 2 + NPORT), dtype=f64, device=d)
            Kc = max(K, 1)
            self._bc = wp.zeros(Kc, dtype=wp.vec3d, device=d)
            self._bR = wp.zeros(Kc, dtype=wp.mat33d, device=d)
            self._bh = wp.zeros(Kc, dtype=wp.vec3d, device=d)
            self._bv = wp.zeros(Kc, dtype=wp.vec3d, device=d)
            self._bw = wp.zeros(Kc, dtype=wp.vec3d, device=d)
            self._okin = wp.zeros(3 * Kc, dtype=wp.vec3, device=d)
            self._obox = wp.zeros(2 * Kc, dtype=wp.vec3, device=d)
            self._graphs = {}
        if K > 0:
            self._bc.assign(b["c"])
            self._bR.assign(b["R"])
            self._bh.assign(b["h"])
            self._bv.assign(b["v"])
            self._bw.assign(b["w"])
        self._host_done()
        if K > 0:
            wp.launch(_k_begin_step, K, inputs=[self._bc, self._bR, self._bh, self._bv, self._bw, K,
                                                wp.vec3d(*self._lo), f64(self._dx), f64(self._dt), self._okin,
                                                self._obox], stream=self._stream)
        self._dirty = True

    @_locked
    def set_ports(self, ids, vel) -> None:
        """Ports as in ``LBMSolver.set_ports``: ``ids`` (NZ, NY, NX) padded int array (-1: none, else the port
        number), ``vel`` (P, 3) lattice velocities. Call after :meth:`initialize`."""
        ids = np.asarray(ids, np.int32).reshape(self.NZ, self.NY, self.NX)
        vel = np.asarray(vel, np.float64).reshape(-1, 3)
        if len(vel) > NPORT:
            raise ValueError("LBM: too many ports")
        if ids.max() >= len(vel):
            raise ValueError("LBM: port id out of range")
        self._wait()
        flags = self._flags.numpy().reshape(self.NZ, self.NY, self.NX).copy()
        obst = self._obst.numpy().reshape(self.NZ, self.NY, self.NX).copy()
        old = (flags & PT) != 0
        flags[old] &= np.uint8(~PT & 0xFF)
        obst[old] = -1
        m = ids >= 0
        if np.any(m & ((flags & SO) == 0)):
            raise ValueError("LBM: a port cell must be solid (wall layer or solid cell)")
        flags[m] |= np.uint8(PT)
        obst[m] = ids[m]
        self._flags.assign(flags.reshape(-1))
        self._obst.assign(obst.reshape(-1))
        self._host_done()
        self.set_port_velocity(vel)
        self._mirrors.clear()

    @_locked
    def set_port_velocity(self, vel) -> None:
        vel = np.asarray(vel, np.float64).reshape(-1, 3)
        h = np.zeros((NPORT, 3))
        h[: len(vel)] = vel
        self._pvel_h = h
        self._wait()
        self._pvel.assign(h.astype(np.float32))
        self._host_done()

    @property
    def port_mass(self):
        s = self._scalars()
        return [float(s[_S_PORT0 + q]) for q in range(NPORT)]

    def obstacle_state(self):
        K = self._K
        if K == 0:
            return np.zeros((0, 3)), np.zeros((0, 3, 3))
        self._wait()
        return self._bc.numpy()[:K].reshape(K, 3).copy(), self._bR.numpy()[:K].reshape(K, 3, 3).copy()

    # ------------------------------------------------------------------ kernels of one step
    def _lists(self, full: bool):
        """Launch arguments of the tile lists V, A, D: ``[(list, counts, count index, capacity), ...]``; ``full``:
        every tile."""
        if full:
            return [(self._tl_all, self._tc_all, i, self._nt) for i in range(3)]
        return [(self._tl[i], self._tc, i, self._caps[i]) for i in range(3)]

    def _tlaunch(self, kernel, lst, inputs):
        tl, tc, ci, cap = lst
        wp.launch(kernel, cap * TS, inputs=inputs + [tl, tc, ci, cap, self._ntx, self._nty], stream=self._stream)

    def _status(self, D=None, f=None):
        """Excess-mass gather and neighbour status (flags, phi, marks of the tile lists) over the tiles ``D``
        (default: all; with no excess mass pending this is the status update alone)."""
        if D is None:
            D = self._lists(True)[L_D]
        if f is None:
            f = self._f[self._cur]
        NX, NY, N, dims, per = self.NX, self.NY, self.N, self._dims, self._per
        self._tlaunch(_k_gather_stage, D, [f, self._flags, self._emode, self._eshare, self._rho,
                                           self._mass, self._phi, self._tflag, NX, NY, N, dims, per])
        self._tlaunch(_k_status_apply, D, [self._flags, self._tflag, self._emode, NX, NY, self._lred, dims, per,
                                           self._mA, self._mD, self._cmask])

    def _box_grid(self) -> bool:
        return bool(self.BOX_GRID and self._K >= max(1, int(self.BOX_GRID_MIN_K)))

    def _build_lists(self, mode: int, clear: bool):
        use_mb = int(self._box_grid() and mode == 0)
        if use_mb:
            wp.launch(_k_box_tiles, self._K * BOXT_T, inputs=[self._obox, self._ntx, self._nty, self._ntz, self._mB], stream=self._stream)
        wp.launch(_k_tiles, self._nt, inputs=[self._mA, self._mD, self._mV, self._obox, self._K, self._ntx, self._nty,
                                              self._tl[0], self._tl[1], self._tl[2], self._tc, int(mode), int(clear),
                                              self._mB, use_mb], stream=self._stream)

    def _ghosts(self, cur: int):
        d = self._dev
        f = self._f[cur]
        args = [f, self._flags, self._mass, self._phi, self._rho, self._u, self._obst, self.NX, self.NY, self.N]
        if self._periodic[0]:
            wp.launch(_k_ghost, (self.NZ, self.NY), inputs=args + [0, self._nx], stream=self._stream)
        if self._periodic[1]:
            wp.launch(_k_ghost, (self.NZ, self.NX), inputs=args + [1, self._ny], stream=self._stream)
        if self._periodic[2]:
            wp.launch(_k_ghost, (self.NY, self.NX), inputs=args + [2, self._nz], stream=self._stream)

    def _voxelize(self, cur: int, V):
        NX, NY, N, K = self.NX, self.NY, self.N, self._K
        lo = wp.vec3d(*self._lo)
        dx, dt = f64(self._dx), f64(self._dt)
        f = self._f[cur]
        if self._box_grid():  # first box per cell from the boxes' own cells (bitwise as the loop of _k_vox_stamp)
            wp.launch(_k_box_cells, K * BOXG_T, inputs=[self._bc, self._bR, self._bh, self._obox, K, lo, dx, NX, NY, self._dims,
                                                       self._bmin], stream=self._stream)
            self._tlaunch(_k_vox_stamp_grid, V, [self._flags, self._stamp, self._rho, self._mass, self._phi, NX, NY, K,
                                                 self._sc, self._bmin, self._dims])
        else:
            self._tlaunch(_k_vox_stamp, V, [self._flags, self._stamp, self._rho, self._mass, self._phi, NX, NY, self._bc,
                                            self._bR, self._bh, self._obox, K, lo, dx, self._sc, self._dims])
        self._tlaunch(_k_vox_decide, V, [self._flags, self._stamp, self._obst, self._rho, NX, NY, self._dims, self._per,
                                         self._prm, self._bc, self._bv, self._bw, K, lo, dx, dt, self._dec, self._drho,
                                         self._du])
        self._tlaunch(_k_vox_apply, V, [f, self._flags, self._stamp, self._obst, self._dec, self._drho, self._du,
                                        self._rho, self._u, self._mass, self._phi, NX, NY, N, self._sc, self._dims,
                                        self._per, self._prm, self._mV, self._mA, self._mD])

    def _full_steps(self) -> bool:
        """Whether the steps process every tile (no free surface: the liquid fills the box anyway)."""
        return not (self.active_tiles and self.free_surface)

    def _launch_step(self, cur: int, voxelize: bool, full: bool = False, rfp: int = 0, ccur: int = 0) -> int:
        """All kernels of one lattice step that starts with the distributions in ``f[cur]``.

        Active tiles: a step only visits the tiles of its lists (``_k_tiles``, from marks set by the kernels
        that change the flags): V, built first, tiles a moving box's bounding box overlaps or that hold covered
        cells (voxelisation); then A, tiles with liquid or interface cells (stream-collide), and D, A and the
        tiles within one cell of an interface cell (surface update and pool: every cell whose flag can change
        in the surface update, and every liquid or interface cell after it, lies in D). Cells outside the
        lists are gas or static walls whose state no kernel changes, so the result is the same as visiting
        every cell. The launches have a fixed capacity (tiles) chosen by the host from the largest counts seen
        (:meth:`_update_caps`); a list longer than its capacity is still processed completely (each thread
        loops over tiles), only slower.
        """
        d, NX, NY, N, K = self._dev, self.NX, self.NY, self.N, self._K
        lo = wp.vec3d(*self._lo)
        dx, dt = f64(self._dx), f64(self._dt)
        dims, per = self._dims, self._per
        full = full or self._full_steps()
        V, A, D = self._lists(full)
        if voxelize:
            if not full:
                self._build_lists(0, True)
            self._voxelize(cur, V)
        if not full:
            self._build_lists(1, True)
        if any(self._periodic):
            self._ghosts(cur)
        src, dst = self._f[cur], self._f[1 - cur]
        self._tlaunch(_k_wall_force, A, [src, self._flags, self._rho, self._obst, NX, NY, N, self._okin, K, self._lacc,
                                         self._gmask, self._lgap, dims])
        self._tlaunch(_k_stream_collide, A, [src, dst, self._flags, self._phi, self._rho, self._u, self._mass,
                                             self._obst, NX, NY, N, self._prm, self._okin, K, self._lacc, self._tflag,
                                             dims, per, self._dec, self._pvel, self._cmask])
        if self.refine:  # children of the first coarse layer stream (no collision)
            self._tlaunch(rf._k_rf_ghost, A, [src, dst, self._cmask, NX, NY, N, dims])
        f = dst
        if self.free_surface:
            self._tlaunch(_k_surf_filled, D, [self._flags, self._tflag, NX, NY, dims, per])
            self._tlaunch(_k_surf_newif, D, [f, self._flags, self._tflag, self._rho, self._u, self._mass, NX, NY, N, dims,
                                             per])
            self._tlaunch(_k_surf_convert, D, [self._flags, self._tflag, self._rho, self._mass, self._excess, NX, NY,
                                               dims])
            self._tlaunch(_k_surf_excess_plan, D, [self._flags, self._tflag, self._excess, self._u, self._emode,
                                                   self._eshare, NX, NY, N, dims, per, self._sc, self._dpos,
                                                   self._dvel, self._dmass, self._dcount])
            self._status(D, f)
        else:
            wp.launch(_k_clear_tflag, self._ishape, inputs=[self._tflag, NX, NY], stream=self._stream)
        if self.PARALLEL_DROPS:  # same result as _k_mid, the droplet motions in parallel (2026-11-12)
            wp.launch(_k_mid_pre, 1, inputs=[self._lacc, K, self._sc, self._prm, NX, NY, self._dpos, self._dvel, self._dmass,
                                             self._dcount], stream=self._stream)
            wp.launch(_k_drops_move, DMOVE_THREADS, inputs=[self._flags, self._obst, NX, NY, dims, per, self._prm, self._bc,
                                                           self._bv, self._bw, K, lo, dx, dt, self._dpos, self._dvel, self._dmass, self._dcount,
                                                           *self._dres], stream=self._stream)
            wp.launch(_k_mid_post, 1, inputs=[f, self._flags, self._rho, self._mass, self._phi, N, K, self._prm, self._dmass,
                                              self._dpos, self._dvel, self._dcount, self._sc, self._lacc, self._lred,
                                              *self._dres], stream=self._stream)
            rx, rv, rm, rkeep = self._dres[1], self._dres[2], self._dres[7], self._dres[8]
            wp.launch(_k_drops_compact, DMOVE_THREADS, inputs=[self._prm, self._dcount, rkeep, rx, rv, rm, rkeep[DCAP:],
                                                              self._dpos, self._dvel, self._dmass], stream=self._stream)
        else:
            wp.launch(_k_mid, 1, inputs=[f, self._flags, self._obst, self._rho, self._mass, self._phi, NX, NY, N, dims, per,
                                         self._prm, self._bc, self._bv, self._bw, K, lo, dx, dt, self._dpos, self._dvel,
                                         self._dmass, self._dcount, self._sc, self._lacc, self._lred], stream=self._stream)
        self._tlaunch(_k_pool_count_fluid, D, [self._flags, self._rho, NX, NY, self._sc, self._prm, self._lred, dims])
        wp.launch(_k_pool_mid, 1, inputs=[self._sc, self._prm, self._lred], stream=self._stream)
        self._tlaunch(_k_pool_apply, D, [f, self._flags, self._rho, self._mass, self._phi, NX, NY, N, self._sc, dims])
        if self._gap_pocket:  # without gap cells 2 or 3 both kernels add and change nothing (skipped, 2026-11-12)
            self._tlaunch(_k_gap_sum, A, [self._flags, self._rho, self._gmask, self._lgap, NX, NY, dims])
            self._tlaunch(_k_gap_apply, A, [f, self._flags, self._rho, self._mass, self._gmask, self._lgap, self._sc, NX, NY, N, dims])
        fscale = self._rho_phys * self._dx ** 4 / (self._dt * self._dt)
        if self.refine and rfp == 1:  # second fine step of a pair: coarse step, adaptation, explosion
            ccur = self._rf_cycle(f, ccur)
        wp.launch(_k_end_step, 3 * (K + 1) + K, inputs=[self._lacc, K, self._fout, f64(fscale), f64(fscale * self._dx),
                                                        dt, self._bc, self._bR, self._bv, self._bw, self._bh, lo, dx,
                                                        self._okin, self._obox, self._tc], stream=self._stream)
        wp.launch(_k_gap_end, 12, inputs=[self._lgap, self._gimp, f64(fscale), f64(fscale * self._dx), dt], stream=self._stream)
        return ccur

    def _graph(self, cur: int, nsteps: int, rfp: int = 0):
        full = self._full_steps()
        ccur = self._ccur
        key = (cur, nsteps, self._K, self.free_surface, self._periodic, full, None if full else self._caps,
               bool(self.refine), rfp, ccur, self.refine_margin, self.refine_linear, self._gap_pocket)
        g = self._graphs.get(key)
        if g is None:
            if len(self._graphs) > 64:  # capacities wandered: drop the old graphs
                self._graphs.clear()
            with wp.ScopedCapture(device=self._dev, stream=self._stream, force_module_load=True) as cap:
                c = cur
                for i in range(nsteps):
                    ccur = self._launch_step(c, self._K > 0, rfp=(rfp + i) % 2, ccur=ccur)
                    c = 1 - c
            g = self._graphs[key] = cap.graph
        return g

    @staticmethod
    def _bucket(m: float, nt: int) -> int:
        """Launch capacity for ``m`` tiles: the next of 4, 5, 6, 7 x 2^k above ``1.2 m + 8`` (few graph variants)."""
        x = 1.2 * m + 8.0
        k = max(0, int(np.floor(np.log2(x))) - 2)
        c = int(np.ceil(x / 2**k)) * 2**k
        return int(min(max(c, 8), nt))

    def _update_caps(self, counts=None) -> None:
        """Launch capacities of the tile lists from the largest counts of the last steps (host copy of tc; no
        wait for the device: the copy was queued after the last steps); grown at once, shrunk with hysteresis."""
        if counts is None:
            counts = self._tc_host.numpy()[3:6]
        caps = list(self._caps)
        for i in range(3):
            m = int(counts[i])
            if m > caps[i] or 3 * m + 24 < caps[i]:
                caps[i] = self._bucket(m, self._nt)
        self._caps = tuple(caps)

    def _count_tiles(self) -> None:
        """Size the tile lists now (synchronous; after initialize)."""
        if self._full_steps():
            return
        self._tc.zero_()
        self._host_done()
        self._build_lists(0, False)
        self._build_lists(1, False)
        self._wait()
        c = self._tc.numpy()
        self._tc.zero_()
        self._host_done()
        self._caps = (self._nt,) * 3
        self._update_caps(c[:3])

    # ------------------------------------------------------------------ stepping
    def step(self, n: int = 1) -> None:
        with self._lock:
            self._step(int(n))

    def _step(self, n: int) -> None:
        if n <= 0:
            return
        t0 = _time.perf_counter()
        self._upload_params()
        self._mirrors.clear()
        if not self._full_steps():
            self._update_caps()
            wp.launch(_k_reset_max, 3, inputs=[self._tc], stream=self._stream)
        while self.refine and not self._rf_ready and n > 0:
            # warm-up: two uniform steps (the first voxelises the obstacles), then the coarse region starts
            self._launch_step(self._cur, self._K > 0, full=True)
            self._cur = 1 - self._cur
            self._dirty = False
            self._steps += 1
            self._acc_time += self._dt
            n -= 1
            self._rf_warm += 1
            if self._rf_warm >= 2:
                self._rf_init()
        if self._dirty and self._K == 0:
            # obstacles removed: uncover their cells once
            self._ccur = self._launch_step(self._cur, True, full=True, rfp=self._rf_phase, ccur=self._ccur)
            self._rf_advance(1)
            self._cur = 1 - self._cur
            self._dirty = False
            self._steps += 1
            self._acc_time += self._dt
            n -= 1
        self._dirty = False
        G = self.GRAPH_STEPS
        while n >= G:
            wp.capture_launch(self._graph(self._cur, G, self._rf_phase), stream=self._stream)
            self._rf_advance(G)
            n -= G
            self._steps += G
            self._acc_time += G * self._dt
        while n > 0:
            wp.capture_launch(self._graph(self._cur, 1, self._rf_phase), stream=self._stream)
            self._rf_advance(1)
            self._cur = 1 - self._cur
            n -= 1
            self._steps += 1
            self._acc_time += self._dt
        if not self._full_steps():
            wp.copy(self._tc_host, self._tc, stream=self._stream)  # largest tile counts, read at the next call (no wait here)
        self.timings = (0.0, _time.perf_counter() - t0, 0.0)

    # ------------------------------------------------------------------ grid refinement (warp_refine.py)
    def _rf_advance(self, n: int) -> None:
        """Host bookkeeping after ``n`` launched steps: phase of the pair of steps and parity of the coarse buffer."""
        if not self.refine:
            return
        cycles = (self._rf_phase + n) // 2
        self._ccur ^= cycles & 1
        self._rf_phase = (self._rf_phase + n) % 2

    def _rf_alloc(self) -> None:
        d = self._dev
        self._NCX, self._NCY, self._NCZ = self._nx // 2 + 2, self._ny // 2 + 2, self._nz // 2 + 2
        self._NC = self._NCX * self._NCY * self._NCZ
        self._hx, self._hy, self._hz = self._nx // 2, self._ny // 2, self._nz // 2
        self._fc = [wp.zeros(Q * self._NC, dtype=float, device=d) for _ in range(2)]
        for name in ("rcm", "rca", "rce", "rnear", "rok", "rt0", "rt1", "rnew", "rkeep", "rcand", "rbad"):
            setattr(self, "_" + name, wp.zeros(self._NC, dtype=int, device=d))
        self._rcnt = wp.zeros(1, dtype=int, device=d)
        self._rcond = wp.zeros(1, dtype=int, device=d)

    def _rf_init(self) -> None:
        """Start the coarse level (before the first step after ``initialize``): every block that qualifies enters."""
        if any(self._periodic) or not self.free_surface:
            raise ValueError("LBM refinement needs the free surface model and closed axes")
        if self.refine_margin < 1:
            raise ValueError("LBM refinement: refine_margin must be >= 1")
        if not hasattr(self, "_fc"):
            self._rf_alloc()
        self._wait()
        for a in (self._rcm, self._rca, self._rce):
            a.zero_()
        self._cmask.zero_()
        self._host_done()
        self._ccur = 0
        self._rf_phase = 0
        self._rf_adapt(self._f[self._cur], 0)
        self._rf_ready = True
        self._wait()

    def _rf_cycle(self, f, ccur: int) -> int:
        """End of every second step: the coarse step (needs the fine populations ``f`` after the second step), then the
        adaptation of the region and the explosion of the transition layer. Returns the new coarse buffer index."""
        NX, NY, N, NC, NCX, NCY = self.NX, self.NY, self.N, self._NC, self._NCX, self._NCY
        wp.launch(rf._k_rf_coarse, (self._NCZ, NCY, NCX), inputs=[
            self._rcm, self._fc[ccur], self._fc[1 - ccur], f, self._rho, self._u, self._mass, self._prm, NX, NY, N, NC, NCX,
            NCY, self._hx, self._hy, self._hz, 2.0], stream=self._stream)
        ccur = 1 - ccur
        self._rf_adapt(f, ccur)
        return ccur

    def _rf_adapt(self, f, ccur: int) -> None:
        NX, NY, N, NC, NCX, NCY, NCZ = self.NX, self.NY, self.N, self._NC, self._NCX, self._NCY, self._NCZ
        hx, hy, hz = self._hx, self._hy, self._hz
        st = self._stream
        g3 = (NCZ, NCY, NCX)
        lin = int(self.refine_linear)
        wp.launch(rf._k_rf_ok, g3, inputs=[self._flags, self._rok, NX, NY, NCX, NCY, hx, hy, hz], stream=st)
        for r, out in ((self.refine_margin, self._rnew), (self.refine_margin - 1, self._rkeep)):
            wp.launch(rf._k_rf_erode, g3, inputs=[self._rok, self._rt0, NCX, NCY, NCZ, 0, int(r)], stream=st)
            wp.launch(rf._k_rf_erode, g3, inputs=[self._rt0, self._rt1, NCX, NCY, NCZ, 1, int(r)], stream=st)
            wp.launch(rf._k_rf_erode, g3, inputs=[self._rt1, out, NCX, NCY, NCZ, 2, int(r)], stream=st)
        wp.launch(rf._k_rf_cand, NC, inputs=[self._rnew, self._rkeep, self._rcm, self._rcand], stream=st)
        # closure of the face-diagonal links: passes until none removes a cell (device loop, also inside a graph)
        wp.launch(rf._k_rf_set, 1, inputs=[self._rcond, 1], stream=st)
        wp.launch(rf._k_rf_set, 1, inputs=[self._rcnt, 0], stream=st)

        def body():
            wp.launch(rf._k_rf_bad, g3, inputs=[self._rcand, self._rbad, NCX, NCY, NCZ], stream=st)
            wp.launch(rf._k_rf_apply_bad, NC, inputs=[self._rcand, self._rbad, self._rcnt], stream=st)
            wp.launch(rf._k_rf_cond, 1, inputs=[self._rcnt, self._rcond], stream=st)

        wp.capture_while(self._rcond, body, stream=st)
        fcur = self._fc[ccur]
        fo = self._f[1] if f is self._f[0] else self._f[0]  # the other population buffer
        wp.launch(rf._k_rf_leave, g3, inputs=[self._rcm, self._rcand, fcur, f, fo, NX, NY, N, NC, NCX, NCY,
                                              hx, hy, hz, lin], stream=st)
        wp.launch(rf._k_rf_enter, g3, inputs=[self._rcm, self._rcand, self._fc[0], self._fc[1], f, self._rho, self._u,
                                              self._mass, self._prm, NX, NY, N, NC, NCX, NCY, hx, hy, hz, 2.0], stream=st)
        wp.launch(rf._k_rf_copy, NC, inputs=[self._rcand, self._rcm], stream=st)
        for stage in range(3):
            wp.launch(rf._k_rf_layers, g3, inputs=[self._rcm, self._rca, self._rce, self._rnear, NCX, NCY, NCZ, stage], stream=st)
        ishape = (self._nz, self._ny, self._nx)
        wp.launch(rf._k_rf_cmask, ishape, inputs=[self._rcm, self._rca, self._rnear, self._cmask, self._flags, self._mA, NX,
                                                  NY, NCX, NCY, self._ntx, self._nty, self.refine_tau_floor > 0.0], stream=st)
        wp.launch(rf._k_rf_explode_e, g3, inputs=[self._rce, self._rca, self._rcm, fcur, f, fo, NX, NY, N, NC, NCX, NCY,
                                                  hx, hy, hz, lin], stream=st)

    @_locked
    def coarse_cells(self) -> int:
        """Number of coarse cells (0 without refinement)."""
        if not (self.refine and self._rf_ready):
            return 0
        self._wait()
        return int(self._rcm.numpy().sum())

    def synchronize(self) -> None:
        """Wait for the launched steps (optional engine method, see :mod:`src.native.engine_api`)."""
        self._wait()

    def snapshot(self):
        """Checkpoint of the whole engine state (fields, flags, mass bookkeeping, droplets, box poses, force accumulators, step counters) for a rollback."""
        from . import state_snapshot as ss

        with self._lock:
            return ss.take(self, self._stream, skip=("_graphs", "_lock", "_stream", "_mirrors", "_dev", "_tc_host", "_tl_all", "_tc_all", "_dres", "_bmin", "_mB"))

    def restore(self, snap) -> None:
        """Roll back to a :meth:`snapshot` (same device buffers, so the captured graphs stay valid)."""
        from . import state_snapshot as ss

        with self._lock:
            ss.put(self, snap, self._stream)
            self._mirrors.clear()

    @_locked
    def reset_force_accumulators(self) -> None:
        S = 3 * (self._K + 1)
        wp.launch(_k_reset_imp, S, inputs=[self._fout, S], stream=self._stream)
        wp.launch(_k_zero_f64, self._gimp.shape[0], inputs=[self._gimp], stream=self._stream)  # on the engine's stream (zero_() would race with a restore)
        self._acc_time = 0.0

    @_locked
    def set_gap_mask(self, mask) -> None:
        """Cells of an unresolved gap (uint8 (NZ, NY, NX) with the ghost layer, or None for none): cells with 1 put their momentum exchange with the moving boxes
        apart (:meth:`gap_force`), out of the box forces, so that a model of the gap can replace it; cells with 2 are liquid cells whose density is averaged over the
        steps (the pressure around the gap); cells with 3 are as 1 and form a sealed pocket whose liquid is set to the mean density of the cells 2 after every step by
        a mass transfer between them (2026-11-11b, soju bomb)."""
        if mask is None:
            wp.launch(_k_zero_u8, self.N, inputs=[self._gmask], stream=self._stream)
            self._gap_pocket = False
        else:
            m = np.ascontiguousarray(np.asarray(mask, np.uint8).reshape(-1))
            self._gap_pocket = bool(((m == 2) | (m == 3)).any())
            hm = wp.array(m, dtype=wp.uint8, device="cpu")
            wp.copy(self._gmask, hm, stream=self._stream)
            wp.synchronize_stream(self._stream)
        self._mirrors.clear()

    def gap_force(self):
        """Mean force [N] and torque about the lattice origin ``lo`` [N m] of the masked gap cells (mask 1) on the moving boxes since the last reset, and the mean of
        (density - 1) over the sampling cells (mask 2) and the steps (nan without such cells)."""
        self._wait()
        g = self._gimp.numpy()
        T = max(self._acc_time, 1e-30)
        return g[:3] / T, g[3:6] / T, (g[6] / g[7] if g[7] > 0 else float("nan"))

    @_locked
    def refresh_periodic(self) -> None:
        self._ghosts(self._cur)
        self._mirrors.clear()

    def _scalars(self) -> np.ndarray:
        s = self._mirrors.get("_sc")
        if s is None:
            self._wait()
            s = self._mirrors["_sc"] = self._sc.numpy()
        return s

    @_locked
    def total_mass(self) -> float:
        d = self._dev
        wp.launch(_k_zero_col, LANES, inputs=[self._lred, 2], stream=self._stream)
        wp.launch(_k_total_mass, self._ishape, inputs=[self._flags, self._rho, self._mass, self.NX, self.NY, self._lred],
                  stream=self._stream)
        self._wait()
        s = float(self._lred.numpy()[:, 2].sum())
        nd = min(int(self._dcount.numpy()[0]), DCAP)
        if nd:
            s += float(self._dmass.numpy()[:nd].sum())
        return s + float(self._scalars()[_S_POOL])

    # ------------------------------------------------------------------ scalar state
    @property
    def shape(self):
        return (self._nx, self._ny, self._nz)

    @property
    def dx(self):
        return self._dx

    @property
    def dt(self):
        return self._dt

    @property
    def rho_phys(self):
        return self._rho_phys

    @property
    def lo(self):
        return tuple(float(a) for a in self._lo)

    @property
    def steps(self):
        return self._steps

    @property
    def acc_time(self):
        return self._acc_time

    @property
    def mass_lost(self):
        return float(self._scalars()[_S_LOST])

    @property
    def mass_obstacles(self):
        return float(self._scalars()[_S_OBST])

    @property
    def mass_injected(self):
        return float(self._scalars()[_S_INJ])

    @property
    def mass_pool(self):
        return float(self._scalars()[_S_POOL])

    @property
    def mass_spread(self):
        return float(self._scalars()[_S_SPREAD])

    @property
    def mass_dropped(self):
        return float(self._scalars()[_S_DROPPED])

    @property
    def clamped(self):
        return int(round(self._scalars()[_S_CLAMPED]))

    @property
    def num_drops(self):
        self._wait()
        return min(int(self._dcount.numpy()[0]), DCAP)

    def drops(self) -> np.ndarray:
        nd = self.num_drops
        if nd == 0:
            return np.zeros((0, 7))
        x = self._dpos.numpy()[:nd].reshape(nd, 3)
        v = self._dvel.numpy()[:nd].reshape(nd, 3)
        m = self._dmass.numpy()[:nd]
        out = np.empty((nd, 7))
        out[:, :3] = self._lo + (x - 0.5) * self._dx
        out[:, 3:6] = v * (self._dx / self._dt)
        out[:, 6] = m
        return out

    # ------------------------------------------------------------------ fields (read-only snapshots)
    def _field(self, name: str, arr, shape, dtype=None):
        a = self._mirrors.get(name)
        if a is None:
            self._wait()
            a = arr.numpy().reshape(shape)
            if dtype is not None:
                a = a.astype(dtype)
            self._mirrors[name] = a
        return a

    def flags(self):
        return self._field("flags", self._flags, (self.NZ, self.NY, self.NX))

    def phi(self):
        return self._field("phi", self._phi, (self.NZ, self.NY, self.NX))

    def mass(self):
        return self._field("mass", self._mass, (self.NZ, self.NY, self.NX))

    def rho(self):
        return self._field("rho", self._rho, (self.NZ, self.NY, self.NX))

    def u(self):
        return self._field("u", self._u, (3, self.NZ, self.NY, self.NX))

    def f(self):
        return self._field(f"f{self._cur}", self._f[self._cur], (Q, self.NZ, self.NY, self.NX))

    def obstacle_id(self):
        return self._field("obst", self._obst, (self.NZ, self.NY, self.NX), np.int16)

    def _fo(self, j: int) -> np.ndarray:
        S = 3 * (self._K + 1)
        self._wait()
        return self._fout.numpy()[j * S:(j + 1) * S].reshape(self._K + 1, 3).copy()

    def force_last(self):
        return self._fo(0)

    def torque_last(self):
        return self._fo(1)

    def impulse(self):
        return self._fo(2)

    def angular_impulse(self):
        return self._fo(3)


__all__ = ["WarpLBMSolver", "available", "device_name"]
