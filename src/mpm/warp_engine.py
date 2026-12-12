"""Warp (NVIDIA GPU) implementation of the MLS-MPM engine: :class:`WarpMPMSolver`.

Same physics and interface as the C++ engine (``cpp/src/mpm.cpp``; interface in
:mod:`src.native.engine_api`): MLS-MPM with APIC transfers and quadratic B-splines, Drucker-Prager
sand in Hencky strain (Klar et al. 2016) with the three ``dp_fit`` cone matchings, cohesion, hardening
and volume correction, six domain walls and moving oriented-box colliders with Coulomb friction, and
the collider / wall forces from the grid momentum change.

GPU specifics:

* float32 fields and arithmetic (the C++ engine stores float32 and computes locally in double); the
  SVD is Warp's ``svd3`` (proper rotations, the smallest singular value carries the sign, as in the
  C++ engine), the collider poses, the time and the force accumulators are float64.
* P2G scatters with float atomics, so the summation order of the node momenta varies from run to
  run: results are reproducible to float32 round-off, not bitwise. ``deterministic=True`` (or
  ``$SIM_DETERMINISTIC=1``) compiles the module in Warp's run-to-run deterministic mode (bitwise
  repeatable, slower).
* The whole sub-step, including the CFL time step and the ``advance`` logic (remainder halving), runs
  on the device; ``advance`` replays a CUDA graph of a few sub-steps and reads back once per batch,
  so there is no host round trip per sub-step.
* Field accessors return host mirrors (see :mod:`src.native.engine_api`); particle mirrors are
  written back before the next step.
"""

from __future__ import annotations

import math
import os
import time as _time

import numpy as np

from ..native.warp_util import available, box_arrays_f64, device, device_label, warp  # noqa: F401
from ..native.warp_util import device_name as _device_name

wp = warp()
from ..native.warp_kernels import integrate_box_series, mat_f32, seg_add4, seg_info, vec_f32, warp_max_nonneg  # noqa: E402,E501

f64 = wp.float64
PAD = 3
LANES = 32  # replicas of the force accumulators (fewer atomics on one address)
BSH = 2     # node blocks of the sparse grid: BS^3 nodes, BS = 2^BSH
BS = 1 << BSH
CTL = 10    # device control block, float64: see _C_* below
_C_DT, _C_T, _C_TEND, _C_ACTIVE, _C_TIME, _C_ACC, _C_STEPS, _C_NSUB, _C_VMAX2, _C_FIXED = range(CTL)
PRM = 12    # device parameters, float64
_P_CFL, _P_MAXDT, _P_CMAX, _P_VBOX, _P_GX, _P_GY, _P_GZ, _P_DX = range(8)


def device_name() -> str:
    return device_label()


# --------------------------------------------------------------------------------------------- kernels


@wp.func
def _bspline(fx: float):
    return wp.vec3(0.5 * (1.5 - fx) * (1.5 - fx), 0.75 - (fx - 1.0) * (fx - 1.0), 0.5 * (fx - 0.5) * (fx - 0.5))


@wp.func
def _next_dt(ctl: wp.array(dtype=f64), prm: wp.array(dtype=f64)):
    """Time step of the next sub-step (MPMSolver::advance / suggest_dt), or the fixed dt of ``step``;
    zero when the interval of ``advance`` is done. Returns True when a sub-step follows."""
    if ctl[_C_FIXED] > f64(0.0):
        ctl[_C_DT] = ctl[_C_FIXED]
        ctl[_C_FIXED] = f64(0.0)
        ctl[_C_ACTIVE] = f64(1.0)
        return True
    if ctl[_C_ACTIVE] == f64(0.0):
        ctl[_C_DT] = f64(0.0)
        return False
    t = ctl[_C_T]
    T = ctl[_C_TEND]
    if not (t < T * (f64(1.0) - f64(1.0e-12))):
        ctl[_C_ACTIVE] = f64(0.0)
        ctl[_C_DT] = f64(0.0)
        return False
    vb = wp.max(wp.sqrt(ctl[_C_VMAX2]), prm[_P_VBOX])
    dt = wp.min(prm[_P_CFL] * prm[_P_DX] / (prm[_P_CMAX] + vb + f64(1.0e-12)), prm[_P_MAXDT])
    rem = T - t
    if dt >= rem:
        dt = rem
    elif dt > f64(0.5) * rem:
        dt = f64(0.5) * rem
    ctl[_C_DT] = dt
    return True


@wp.kernel
def _k_compute_dt(ctl: wp.array(dtype=f64), prm: wp.array(dtype=f64), icnt: wp.array(dtype=int)):
    # one thread, first sub-step of a launch: its time step; resets the active block counter
    if _next_dt(ctl, prm):
        icnt[0] = 0


@wp.kernel
def _k_begin_advance(ctl: wp.array(dtype=f64), T: f64, vmax2: f64, set_vmax: int):
    ctl[_C_T] = f64(0.0)
    ctl[_C_TEND] = T
    ctl[_C_ACTIVE] = f64(1.0)
    ctl[_C_NSUB] = f64(0.0)
    ctl[_C_FIXED] = f64(0.0)
    if set_vmax != 0:
        ctl[_C_VMAX2] = vmax2


@wp.func
def _clamp3(a: wp.vec3, lo: wp.vec3, hi: wp.vec3):
    return wp.vec3(wp.min(wp.max(a[0], lo[0]), hi[0]), wp.min(wp.max(a[1], lo[1]), hi[1]),
                   wp.min(wp.max(a[2], lo[2]), hi[2]))


@wp.func
def _mark_blocks(bflag: wp.array(dtype=int), bi: int, bj: int, bk: int, nbx: int, nby: int):
    """Flag the node blocks touched by the 3x3x3 stencil of base node (bi, bj, bk)."""
    i0 = bi >> BSH
    j0 = bj >> BSH
    k0 = bk >> BSH
    i1 = (bi + 2) >> BSH
    j1 = (bj + 2) >> BSH
    k1 = (bk + 2) >> BSH
    for c in range(2):
        kk = wp.where(c == 0, k0, k1)
        if c == 0 or k1 != k0:
            for b in range(2):
                jj = wp.where(b == 0, j0, j1)
                if b == 0 or j1 != j0:
                    for a in range(2):
                        ii = wp.where(a == 0, i0, i1)
                        if a == 0 or i1 != i0:
                            f = (kk * nby + jj) * nbx + ii
                            if bflag[f] == 0:  # read first: thousands of particles flag the same block
                                bflag[f] = 1


@wp.func
def _block_node(b: int, l: int, nbx: int, nby: int):
    """Node (i, j, k) of local index ``l`` (x fastest) in block ``b``."""
    bx = b % nbx
    by = (b // nbx) % nby
    bz = b // (nbx * nby)
    return wp.vec3i(bx * BS + (l & (BS - 1)), by * BS + ((l >> BSH) & (BS - 1)), bz * BS + (l >> (2 * BSH)))


@wp.kernel
def _k_sort_count(ctl: wp.array(dtype=f64), x: wp.array(dtype=wp.vec3), origin: wp.vec3, dx: float, xlo: wp.vec3,
                  xhi: wp.vec3, nxp: int, nyp: int, nbx: int, nby: int, pcell: wp.array(dtype=int),
                  pslot: wp.array(dtype=int), ccnt: wp.array(dtype=int), bflag: wp.array(dtype=int)):
    # counting sort of the particles by base node, step 1: cell and slot in the cell; also flags the
    # node blocks of the stencils (the active set of the first sub-step after positions were set)
    p = wp.tid()
    if ctl[_C_DT] == f64(0.0):
        return
    X = (_clamp3(x[p], xlo, xhi) - origin) / dx
    bi = int(X[0] - 0.5)
    bj = int(X[1] - 0.5)
    bk = int(X[2] - 0.5)
    cell = (bk * nyp + bj) * nxp + bi
    pcell[p] = cell
    pslot[p] = wp.atomic_add(ccnt, cell, 1)
    _mark_blocks(bflag, bi, bj, bk, nbx, nby)


@wp.kernel
def _k_block_sum(ctl: wp.array(dtype=f64), ccnt: wp.array(dtype=int), bcnt: wp.array(dtype=int), nbx: int, nby: int,
                 nxp: int, nyp: int):
    b = wp.tid()
    if ctl[_C_DT] == f64(0.0):
        return
    s = int(0)
    for l in range(BS * BS * BS):
        n = _block_node(b, l, nbx, nby)
        s += ccnt[(n[2] * nyp + n[1]) * nxp + n[0]]
    bcnt[b] = s


@wp.kernel
def _k_cell_offsets(ctl: wp.array(dtype=f64), ccnt: wp.array(dtype=int), coff: wp.array(dtype=int),
                    bcnt: wp.array(dtype=int), boff: wp.array(dtype=int), nbx: int, nby: int, nxp: int, nyp: int):
    # cells ordered block by block, x fastest inside a block; resets the counts
    b = wp.tid()
    if ctl[_C_DT] == f64(0.0) or bcnt[b] == 0:
        return
    run = boff[b]
    for l in range(BS * BS * BS):
        n = _block_node(b, l, nbx, nby)
        c = (n[2] * nyp + n[1]) * nxp + n[0]
        k = ccnt[c]
        coff[c] = run
        run += k
        ccnt[c] = 0


@wp.kernel
def _k_sort_scatter(ctl: wp.array(dtype=f64), pcell: wp.array(dtype=int), pslot: wp.array(dtype=int),
                    coff: wp.array(dtype=int), perm: wp.array(dtype=int)):
    p = wp.tid()
    if ctl[_C_DT] == f64(0.0):
        return
    perm[coff[pcell[p]] + pslot[p]] = p


@wp.kernel
def _k_compact(ctl: wp.array(dtype=f64), bflag: wp.array(dtype=int), blist: wp.array(dtype=int),
               icnt: wp.array(dtype=int), all_blocks: int):
    # list of the active node blocks (flagged by the particle stencils); all blocks if all_blocks
    b = wp.tid()
    if ctl[_C_DT] == f64(0.0):
        return
    if bflag[b] != 0 or all_blocks != 0:
        bflag[b] = 0
        s = wp.atomic_add(icnt, 0, 1)
        blist[s] = b


@wp.kernel
def _k_p2g(ctl: wp.array(dtype=f64), perm: wp.array(dtype=int), x: wp.array(dtype=wp.vec3),
           v: wp.array(dtype=wp.vec3), C: wp.array(dtype=wp.mat33), tau: wp.array2d(dtype=float),
           m: wp.array(dtype=float), vol0: wp.array(dtype=float), ga: wp.array3d(dtype=wp.vec4),
           origin: wp.vec3, dx: float, xlo: wp.vec3, xhi: wp.vec3, nxp: int, nyp: int, seg_steps: int):
    # particles in cell-sorted order; node (momentum, mass) += w (m v + A (x_i - x_p), m), summed over the
    # particles of a cell inside the CUDA warp before the atomic (seg_add4)
    i = wp.tid()
    dtd = ctl[_C_DT]
    if dtd == f64(0.0):
        return
    p = perm[i]
    dt = float(dtd)
    inv_dx = 1.0 / dx
    xp = _clamp3(x[p], xlo, xhi)
    x[p] = xp
    X = (xp - origin) * inv_dx
    bi = int(X[0] - 0.5)
    bj = int(X[1] - 0.5)
    bk = int(X[2] - 0.5)
    info = seg_info((bk * nyp + bj) * nxp + bi, seg_steps)
    fx = wp.vec3(X[0] - float(bi), X[1] - float(bj), X[2] - float(bk))
    wx = _bspline(fx[0])
    wy = _bspline(fx[1])
    wz = _bspline(fx[2])
    mp = m[p]
    s = -dt * 4.0 * inv_dx * inv_dx * vol0[p]
    t = wp.mat33(tau[p, 0], tau[p, 3], tau[p, 4], tau[p, 3], tau[p, 1], tau[p, 5], tau[p, 4], tau[p, 5], tau[p, 2])
    A = s * t + mp * C[p]
    mv = mp * v[p]
    for c in range(3):
        dz = (float(c) - fx[2]) * dx
        for b in range(3):
            dy = (float(b) - fx[1]) * dx
            wyz = wy[b] * wz[c]
            for a in range(3):
                dxp = (float(a) - fx[0]) * dx
                wt = wx[a] * wyz
                q = wt * (mv + A * wp.vec3(dxp, dy, dz))
                seg_add4(ga, bk + c, bj + b, bi + a, wp.vec4(q[0], q[1], q[2], wt * mp), info)


@wp.kernel
def _k_p2g_atomic(ctl: wp.array(dtype=f64), perm: wp.array(dtype=int), x: wp.array(dtype=wp.vec3),
                  v: wp.array(dtype=wp.vec3), C: wp.array(dtype=wp.mat33), tau: wp.array2d(dtype=float),
                  m: wp.array(dtype=float), vol0: wp.array(dtype=float), ga: wp.array3d(dtype=wp.vec4),
                  origin: wp.vec3, dx: float, xlo: wp.vec3, xhi: wp.vec3, nxp: int, nyp: int, seg_steps: int):
    # the same with plain atomics (deterministic mode: Warp makes wp.atomic_add run-to-run reproducible)
    i = wp.tid()
    dtd = ctl[_C_DT]
    if dtd == f64(0.0):
        return
    p = perm[i]
    dt = float(dtd)
    inv_dx = 1.0 / dx
    xp = _clamp3(x[p], xlo, xhi)
    x[p] = xp
    X = (xp - origin) * inv_dx
    bi = int(X[0] - 0.5)
    bj = int(X[1] - 0.5)
    bk = int(X[2] - 0.5)
    fx = wp.vec3(X[0] - float(bi), X[1] - float(bj), X[2] - float(bk))
    wx = _bspline(fx[0])
    wy = _bspline(fx[1])
    wz = _bspline(fx[2])
    mp = m[p]
    s = -dt * 4.0 * inv_dx * inv_dx * vol0[p]
    t = wp.mat33(tau[p, 0], tau[p, 3], tau[p, 4], tau[p, 3], tau[p, 1], tau[p, 5], tau[p, 4], tau[p, 5], tau[p, 2])
    A = s * t + mp * C[p]
    mv = mp * v[p]
    for c in range(3):
        dz = (float(c) - fx[2]) * dx
        for b in range(3):
            dy = (float(b) - fx[1]) * dx
            wyz = wy[b] * wz[c]
            for a in range(3):
                dxp = (float(a) - fx[0]) * dx
                wt = wx[a] * wyz
                q = wt * (mv + A * wp.vec3(dxp, dy, dz))
                wp.atomic_add(ga, bk + c, bj + b, bi + a, wp.vec4(q[0], q[1], q[2], wt * mp))


@wp.func
def _apply_bc(v: wp.vec3, n: wp.vec3, vb: wp.vec3, typ: int, mu: float):
    vr = v - vb
    vn = wp.dot(vr, n)
    if typ == 0:
        return vb
    if typ == 2 and vn >= 0.0:
        return v
    vt = vr - vn * n
    if vn < 0.0 and mu > 0.0:
        nt = wp.length(vt)
        if nt > 1.0e-30:
            vt = wp.max(0.0, 1.0 + mu * vn / nt) * vt
    return vb + vt


@wp.func
def _box_f32(k: int, origin_d: wp.vec3d, dxd: f64, bc: wp.array(dtype=wp.vec3d), bR: wp.array(dtype=wp.mat33d),
             bh: wp.array(dtype=wp.vec3d), bv: wp.array(dtype=wp.vec3d), bw: wp.array(dtype=wp.vec3d),
             bci: wp.array(dtype=wp.vec3i), bcf: wp.array(dtype=wp.vec3), bRf: wp.array(dtype=wp.mat33),
             bhf: wp.array(dtype=wp.vec3), bvf: wp.array(dtype=wp.vec3), bwf: wp.array(dtype=wp.vec3)):
    """Float32 data of box ``k`` for the grid update: its centre in node units relative to the grid origin as
    an integer and a fraction (node minus centre then exact to ~1e-6 cells without float64 arithmetic),
    rotation, half extents, velocities."""
    u = (bc[k] - origin_d) * (f64(1.0) / dxd)
    fl = wp.vec3d(wp.floor(u[0]), wp.floor(u[1]), wp.floor(u[2]))
    bci[k] = wp.vec3i(int(fl[0]), int(fl[1]), int(fl[2]))
    bcf[k] = vec_f32(u - fl)
    bRf[k] = mat_f32(bR[k])
    bhf[k] = vec_f32(bh[k])
    bvf[k] = vec_f32(bv[k])
    bwf[k] = vec_f32(bw[k])


@wp.kernel
def _k_box_f32(origin_d: wp.vec3d, dxd: f64, bc: wp.array(dtype=wp.vec3d), bR: wp.array(dtype=wp.mat33d),
               bh: wp.array(dtype=wp.vec3d), bv: wp.array(dtype=wp.vec3d), bw: wp.array(dtype=wp.vec3d),
               bci: wp.array(dtype=wp.vec3i), bcf: wp.array(dtype=wp.vec3), bRf: wp.array(dtype=wp.mat33),
               bhf: wp.array(dtype=wp.vec3), bvf: wp.array(dtype=wp.vec3), bwf: wp.array(dtype=wp.vec3)):
    _box_f32(wp.tid(), origin_d, dxd, bc, bR, bh, bv, bw, bci, bcf, bRf, bhf, bvf, bwf)


NBOX = 24  # packed box row: c (3), R (9), h (3), v (3), w (3), friction, type, padding


@wp.kernel
def _k_set_boxes(buf: wp.array2d(dtype=f64), vbox: f64, prm: wp.array(dtype=f64), origin_d: wp.vec3d, dxd: f64,
                 bc: wp.array(dtype=wp.vec3d), bR: wp.array(dtype=wp.mat33d), bh: wp.array(dtype=wp.vec3d),
                 bv: wp.array(dtype=wp.vec3d), bw: wp.array(dtype=wp.vec3d), bfric: wp.array(dtype=float),
                 btype: wp.array(dtype=int), bpad: wp.array(dtype=float), bci: wp.array(dtype=wp.vec3i),
                 bcf: wp.array(dtype=wp.vec3), bRf: wp.array(dtype=wp.mat33), bhf: wp.array(dtype=wp.vec3),
                 bvf: wp.array(dtype=wp.vec3), bwf: wp.array(dtype=wp.vec3)):
    k = wp.tid()
    bc[k] = wp.vec3d(buf[k, 0], buf[k, 1], buf[k, 2])
    bR[k] = wp.mat33d(buf[k, 3], buf[k, 4], buf[k, 5], buf[k, 6], buf[k, 7], buf[k, 8], buf[k, 9], buf[k, 10],
                      buf[k, 11])
    bh[k] = wp.vec3d(buf[k, 12], buf[k, 13], buf[k, 14])
    bv[k] = wp.vec3d(buf[k, 15], buf[k, 16], buf[k, 17])
    bw[k] = wp.vec3d(buf[k, 18], buf[k, 19], buf[k, 20])
    bfric[k] = float(buf[k, 21])
    btype[k] = int(buf[k, 22])
    bpad[k] = float(buf[k, 23])
    _box_f32(k, origin_d, dxd, bc, bR, bh, bv, bw, bci, bcf, bRf, bhf, bvf, bwf)
    if k == 0:
        prm[_P_VBOX] = vbox


@wp.func
def _node_bc(vel: wp.vec3, mass: float, i: int, j: int, k: int, dx: float, ilo: wp.vec3i, ihi: wp.vec3i,
             wall_type: wp.array(dtype=int), wall_fric: wp.array(dtype=float), bci: wp.array(dtype=wp.vec3i),
             bcf: wp.array(dtype=wp.vec3), bRf: wp.array(dtype=wp.mat33), bhf: wp.array(dtype=wp.vec3),
             bvf: wp.array(dtype=wp.vec3), bwf: wp.array(dtype=wp.vec3), bfric: wp.array(dtype=float),
             btype: wp.array(dtype=int), bpad: wp.array(dtype=float), K: int, acc: wp.array2d(dtype=f64),
             record: int):
    """Walls, then the colliders in order, on node (i, j, k) of velocity ``vel``; the momentum changes go
    to the force accumulators when ``record``."""
    v0 = vel
    idx = wp.vec3i(i, j, k)
    for a in range(3):
        if idx[a] <= ilo[a]:
            n = wp.vec3(0.0)
            n[a] = 1.0
            vel = _apply_bc(vel, n, wp.vec3(0.0), wall_type[2 * a], wall_fric[2 * a])
        elif idx[a] >= ihi[a]:
            n = wp.vec3(0.0)
            n[a] = -1.0
            vel = _apply_bc(vel, n, wp.vec3(0.0), wall_type[2 * a + 1], wall_fric[2 * a + 1])
    lane = (i + 7 * j + 13 * k) % LANES
    dw = vel - v0
    if record != 0 and (dw[0] != 0.0 or dw[1] != 0.0 or dw[2] != 0.0):
        for a in range(3):
            wp.atomic_add(acc, lane, 6 * K + a, f64(mass * dw[a]))
    for c in range(K):
        ci = bci[c]
        cf = bcf[c]
        r = dx * wp.vec3(float(i - ci[0]) - cf[0], float(j - ci[1]) - cf[1], float(k - ci[2]) - cf[2])  # node - centre
        Rf = bRf[c]
        q = wp.transpose(Rf) * r
        h = bhf[c]
        d = wp.vec3(wp.abs(q[0]) - h[0], wp.abs(q[1]) - h[1], wp.abs(q[2]) - h[2])
        nl = wp.vec3(0.0)
        sd = float(0.0)
        if d[0] > 0.0 or d[1] > 0.0 or d[2] > 0.0:
            o = wp.vec3(wp.max(d[0], 0.0), wp.max(d[1], 0.0), wp.max(d[2], 0.0))
            sd = wp.length(o)
            nl = wp.vec3(wp.where(q[0] >= 0.0, o[0], -o[0]), wp.where(q[1] >= 0.0, o[1], -o[1]),
                         wp.where(q[2] >= 0.0, o[2], -o[2]))
            nl = nl / wp.max(sd, 1.0e-30)
        else:
            ax = 0
            if d[1] > d[ax]:
                ax = 1
            if d[2] > d[ax]:
                ax = 2
            sd = d[ax]
            nl[ax] = wp.where(q[ax] >= 0.0, 1.0, -1.0)
        if sd >= bpad[c]:
            continue
        n = Rf * nl
        vb = bvf[c] + wp.cross(bwf[c], r)
        vn = _apply_bc(vel, n, vb, btype[c], bfric[c])
        dp = mass * (vn - vel)
        tq = wp.cross(r, dp)
        if record != 0 and (dp[0] != 0.0 or dp[1] != 0.0 or dp[2] != 0.0):
            for a in range(3):
                wp.atomic_add(acc, lane, 6 * c + a, f64(dp[a]))
                wp.atomic_add(acc, lane, 6 * c + 3 + a, f64(tq[a]))
        vel = vn
    return vel


@wp.kernel
def _k_grid(ctl: wp.array(dtype=f64), prm: wp.array(dtype=f64), ga: wp.array3d(dtype=wp.vec4),
            gv: wp.array3d(dtype=wp.vec4), blist: wp.array(dtype=int), icnt: wp.array(dtype=int), nbx: int, nby: int,
            nthreads: int, dx: float, ilo: wp.vec3i, ihi: wp.vec3i,
            wall_type: wp.array(dtype=int), wall_fric: wp.array(dtype=float),
            bci: wp.array(dtype=wp.vec3i), bcf: wp.array(dtype=wp.vec3), bRf: wp.array(dtype=wp.mat33),
            bhf: wp.array(dtype=wp.vec3), bvf: wp.array(dtype=wp.vec3), bwf: wp.array(dtype=wp.vec3),
            bfric: wp.array(dtype=float), btype: wp.array(dtype=int), bpad: wp.array(dtype=float), K: int,
            acc: wp.array2d(dtype=f64)):
    # explicit grid update on the nodes of the active blocks (grid-stride loop, fixed launch size for the
    # CUDA graph): velocity = momentum / mass + dt g, walls, colliders; clears the accumulator for the next
    # sub-step (it is zero outside P2G -> grid update)
    tid = wp.tid()
    dtd = ctl[_C_DT]
    if dtd == f64(0.0):
        return
    dt = float(dtd)
    g = wp.vec3(float(prm[_P_GX]), float(prm[_P_GY]), float(prm[_P_GZ]))
    nn = icnt[0] * (BS * BS * BS)
    for w in range(tid, nn, nthreads):
        nd = _block_node(blist[w >> (3 * BSH)], w & (BS * BS * BS - 1), nbx, nby)
        i = nd[0]
        j = nd[1]
        k = nd[2]
        a4 = ga[k, j, i]
        ga[k, j, i] = wp.vec4(0.0)
        mass = a4[3]
        if mass <= 0.0:
            gv[k, j, i] = wp.vec4(0.0)
            continue
        vel = wp.vec3(a4[0], a4[1], a4[2]) / mass + dt * g
        vel = _node_bc(vel, mass, i, j, k, dx, ilo, ihi, wall_type, wall_fric, bci, bcf, bRf, bhf, bvf, bwf, bfric,
                       btype, bpad, K, acc, 1)
        gv[k, j, i] = wp.vec4(vel[0], vel[1], vel[2], mass)


@wp.func
def _alpha_of(phi_deg: float, dp_fit: int):
    sphi = wp.sin(wp.max(phi_deg, 0.0) * 0.017453292519943295)
    A = float(0.0)
    if dp_fit == 1:
        A = sphi
    elif dp_fit == 2:
        A = 3.0 * sphi / wp.sqrt(9.0 + 3.0 * sphi * sphi)
    else:
        A = 6.0 * sphi / (1.7320508075688772 * (3.0 - sphi))
    return 1.4142135623730951 * A / 3.0


@wp.func
def _return_map(Fn: wp.mat33, p: int, mid: int, vc: wp.array(dtype=float), q: wp.array(dtype=float),
                m_model: wp.array(dtype=int), m_mu: wp.array(dtype=float), m_lam: wp.array(dtype=float),
                m_alpha: wp.array(dtype=float), m_epsc: wp.array(dtype=float), m_hard: wp.array(dtype=int),
                m_h: wp.array(dtype=wp.vec4), m_volcor: wp.array(dtype=int), m_fit: wp.array(dtype=int),
                tau: wp.array2d(dtype=float)):
    """Hencky strain of the trial ``Fn``, Drucker-Prager return mapping (sand, updates vc and q), Kirchhoff
    stress into ``tau``; returns the elastic deformation gradient and the secant factors of the projection
    (volumetric, deviatoric: 1 elastic, 0 at the cone apex)."""
    U = wp.mat33()
    sg = wp.vec3()
    V = wp.mat33()
    wp.svd3(Fn, U, sg, V)
    eps = wp.vec3(wp.log(wp.max(wp.abs(sg[0]), 1.0e-6)), wp.log(wp.max(wp.abs(sg[1]), 1.0e-6)),
                  wp.log(wp.max(wp.abs(sg[2]), 1.0e-6)))
    mu = m_mu[mid]
    lam = m_lam[mid]
    sv = float(1.0)  # secant of the projection: volumetric (0 at the apex), deviatoric (< 1 when yielding)
    sd = float(1.0)
    if m_model[mid] == 0:
        alpha = m_alpha[mid]
        if m_hard[mid] != 0:
            hh = m_h[mid]
            qq = q[p]
            phi = hh[0] + (hh[1] * qq - hh[3]) * wp.exp(-hh[2] * qq)
            alpha = _alpha_of(phi, m_fit[mid])
        # Drucker-Prager return mapping in Hencky strain (sand_projection of mpm.cpp)
        ec = m_epsc[mid]
        es = eps - wp.vec3(ec)
        vcp = vc[p]
        tr = es[0] + es[1] + es[2] + vcp
        dq = float(0.0)
        if tr >= 0.0:
            dq = wp.length(es)
            vcp = wp.where(m_volcor[mid] != 0, tr, 0.0)
            eps = wp.vec3(ec)
            sv = 0.0
            sd = 0.0
        else:
            es = es + wp.vec3(vcp / 3.0)
            vcp = 0.0
            mean = tr / 3.0
            eh = es - wp.vec3(mean)
            nh = wp.length(eh)
            dgamma = nh + (3.0 * lam + 2.0 * mu) / (2.0 * mu) * tr * alpha
            if dgamma <= 0.0 or nh < 1.0e-30:
                eps = es + wp.vec3(ec)
            else:
                eps = es - (dgamma / nh) * eh + wp.vec3(ec)
                dq = dgamma
                sd = (nh - dgamma) / nh
        vc[p] = vcp
        q[p] = q[p] + dq
        Fn = U * wp.diag(wp.vec3(wp.exp(eps[0]), wp.exp(eps[1]), wp.exp(eps[2]))) * wp.transpose(V)
    tre = eps[0] + eps[1] + eps[2]
    d = 2.0 * mu * eps + wp.vec3(lam * tre)
    T = U * wp.diag(d) * wp.transpose(U)
    tau[p, 0] = T[0, 0]
    tau[p, 1] = T[1, 1]
    tau[p, 2] = T[2, 2]
    tau[p, 3] = T[0, 1]
    tau[p, 4] = T[0, 2]
    tau[p, 5] = T[1, 2]
    return Fn, sv, sd


@wp.kernel
def _k_g2p(ctl: wp.array(dtype=f64), x: wp.array(dtype=wp.vec3),
           v: wp.array(dtype=wp.vec3), C: wp.array(dtype=wp.mat33), F: wp.array(dtype=wp.mat33),
           tau: wp.array2d(dtype=float), vc: wp.array(dtype=float), q: wp.array(dtype=float),
           mat: wp.array(dtype=int), vml: wp.array(dtype=float), gv: wp.array3d(dtype=wp.vec4), origin: wp.vec3,
           dx: float, xlo: wp.vec3, xhi: wp.vec3,
           m_model: wp.array(dtype=int), m_mu: wp.array(dtype=float), m_lam: wp.array(dtype=float),
           m_alpha: wp.array(dtype=float), m_epsc: wp.array(dtype=float), m_hard: wp.array(dtype=int),
           m_h: wp.array(dtype=wp.vec4), m_volcor: wp.array(dtype=int), m_fit: wp.array(dtype=int),
           bflag: wp.array(dtype=int), nbx: int, nby: int, N: int, K: int, origin_d: wp.vec3d, dxd: f64,
           bc: wp.array(dtype=wp.vec3d), bR: wp.array(dtype=wp.mat33d), bh: wp.array(dtype=wp.vec3d),
           bv: wp.array(dtype=wp.vec3d), bw: wp.array(dtype=wp.vec3d), bci: wp.array(dtype=wp.vec3i),
           bcf: wp.array(dtype=wp.vec3), bRf: wp.array(dtype=wp.mat33), bhf: wp.array(dtype=wp.vec3),
           bvf: wp.array(dtype=wp.vec3), bwf: wp.array(dtype=wp.vec3), pstate: wp.array(dtype=wp.vec2),
           write_state: int):
    # particle order (coalesced access to the particle arrays, faster than the cell order here); threads
    # N..N+K-1 advance the colliders (after the grid update, which used their poses)
    p = wp.tid()
    dtd = ctl[_C_DT]
    if dtd == f64(0.0):
        return
    if p >= N:
        integrate_box_series(bc, bR, bv, bw, p - N, dtd)
        _box_f32(p - N, origin_d, dxd, bc, bR, bh, bv, bw, bci, bcf, bRf, bhf, bvf, bwf)
        return
    dt = float(dtd)
    inv_dx = 1.0 / dx
    xp = x[p]
    X = (xp - origin) * inv_dx
    bi = int(X[0] - 0.5)
    bj = int(X[1] - 0.5)
    bk = int(X[2] - 0.5)
    fx = wp.vec3(X[0] - float(bi), X[1] - float(bj), X[2] - float(bk))
    wx = _bspline(fx[0])
    wy = _bspline(fx[1])
    wz = _bspline(fx[2])
    nv = wp.vec3(0.0)
    B = wp.mat33(0.0)
    for c in range(3):
        dz = (float(c) - fx[2]) * dx
        for b in range(3):
            dy = (float(b) - fx[1]) * dx
            wyz = wy[b] * wz[c]
            for a in range(3):
                dxp = (float(a) - fx[0]) * dx
                g4 = gv[bk + c, bj + b, bi + a]
                gvv = wx[a] * wyz * wp.vec3(g4[0], g4[1], g4[2])
                nv = nv + gvv
                B = B + wp.outer(gvv, wp.vec3(dxp, dy, dz))
    cscale = 4.0 * inv_dx * inv_dx
    v[p] = nv
    C[p] = cscale * B
    warp_max_nonneg(vml, (p >> 5) % LANES, wp.dot(nv, nv))
    xn = _clamp3(xp + dt * nv, xlo, xhi)
    x[p] = xn
    Fn = (wp.identity(n=3, dtype=float) + (dt * cscale) * B) * F[p]
    Fe, sv, sd = _return_map(Fn, p, mat[p], vc, q, m_model, m_mu, m_lam, m_alpha, m_epsc, m_hard, m_h, m_volcor, m_fit,
                             tau)
    F[p] = Fe
    if write_state != 0:  # plastic state of the particle for the stiffness of the next implicit step
        pstate[p] = wp.vec2(sv, sd)
    # active node blocks of the next sub-step
    Xn = (xn - origin) * inv_dx
    _mark_blocks(bflag, int(Xn[0] - 0.5), int(Xn[1] - 0.5), int(Xn[2] - 0.5), nbx, nby)


@wp.kernel
def _k_end_step(ctl: wp.array(dtype=f64), acc: wp.array2d(dtype=f64), K: int, fout: wp.array(dtype=f64),
                origin_d: wp.vec3d, dxd: f64, bc: wp.array(dtype=wp.vec3d), bR: wp.array(dtype=wp.mat33d),
                bh: wp.array(dtype=wp.vec3d), bv: wp.array(dtype=wp.vec3d), bw: wp.array(dtype=wp.vec3d),
                bci: wp.array(dtype=wp.vec3i), bcf: wp.array(dtype=wp.vec3), bRf: wp.array(dtype=wp.mat33),
                bhf: wp.array(dtype=wp.vec3), bvf: wp.array(dtype=wp.vec3), bwf: wp.array(dtype=wp.vec3),
                vml: wp.array(dtype=float), boxes: int, prm: wp.array(dtype=f64), icnt: wp.array(dtype=int)):
    # thread e < S: reduce force lane entry e (fout: [0, S) last step / dt, [S, 2S) impulses);
    # S <= e < S + K: advance collider e - S (if ``boxes``: no particles, else G2P did it); e = S + K: clocks,
    # the largest particle speed and the time step of the next sub-step
    e = wp.tid()
    dt = ctl[_C_DT]
    if dt == f64(0.0):
        return
    S = 6 * K + 3
    if e < S:
        s = f64(0.0)
        for l in range(LANES):
            s += acc[l, e]
            acc[l, e] = f64(0.0)
        fout[e] = s / dt
        fout[S + e] = fout[S + e] + s
    elif e < S + K:
        if boxes != 0:
            integrate_box_series(bc, bR, bv, bw, e - S, dt)
            _box_f32(e - S, origin_d, dxd, bc, bR, bh, bv, bw, bci, bcf, bRf, bhf, bvf, bwf)
    else:
        vm = float(0.0)
        for l in range(LANES):
            vm = wp.max(vm, vml[l])
            vml[l] = 0.0
        ctl[_C_VMAX2] = f64(vm)
        ctl[_C_T] = ctl[_C_T] + dt
        ctl[_C_TIME] = ctl[_C_TIME] + dt
        ctl[_C_ACC] = ctl[_C_ACC] + dt
        ctl[_C_STEPS] = ctl[_C_STEPS] + f64(1.0)
        ctl[_C_NSUB] = ctl[_C_NSUB] + f64(1.0)
        icnt[1] = icnt[0]  # active blocks of this sub-step (grid accessor)
        icnt[0] = 0
        _next_dt(ctl, prm)


@wp.kernel
def _k_set_fixed(ctl: wp.array(dtype=f64), dt: f64):
    ctl[_C_FIXED] = dt


@wp.kernel
def _k_reset_acc(ctl: wp.array(dtype=f64), fout: wp.array(dtype=f64), S: int):
    for e in range(S):
        fout[S + e] = f64(0.0)
    ctl[_C_ACC] = f64(0.0)


# --------------------------------------------------------------------------------------------- implicit
# Backward Euler grid update (integrator="implicit"): the time step is set by the material speed (CFL on
# the velocity), not by the elastic wave speed. The grid velocities v solve
#     m_i (v_i - v_i^pred) = dt (f_i(x + dt v) - f_i(x))
# with v^pred the explicit grid velocity (P2G momentum with the stress of the step start, plus gravity)
# and f the elastic forces of the particle deformation gradients F^ = (I + dt grad v) F^n (MLS
# gradient, as in the explicit update). Matrix-free conjugate gradients with a Jacobi preconditioner on
# M + dt^2 K, K the stiffness of the particles (isotropic small strain tangent kappa, mu in the current
# configuration, symmetric positive semi-definite):
#
# * ``method="linear"`` (default): one Newton step about v = 0, i.e. (M + dt^2 K) v = M v^pred, as in
#   Stomakhin et al., "A material point method for snow simulation", SIGGRAPH 2013. ``tangent``
#   ``"plastic"`` (default): K of the elastoplastic state of the last return mapping (particles at the
#   cone apex, i.e. separating, have no stiffness, particles yielding in shear no deviatoric stiffness,
#   their shear stress stays the explicit, yield-limited one); ``"secant"``: deviatoric stiffness scaled
#   by the secant of the last projection; ``"elastic"``: the elastic stiffness everywhere.
# * ``method="newton"``: Newton iterations on the elastic trial forces (Gast et al., "Optimization
#   integrator for large time steps", TVCG 2015), plasticity only after the solve.
#
# In both, the Drucker-Prager return mapping (Klar et al., "Drucker-Prager elastoplasticity for sand
# animation", SIGGRAPH 2016) is applied in G2P after the solve, as in the explicit update. Walls and
# colliders: the boundary conditions active for v^pred are linear constraints of the solve (normal
# velocity prescribed, or the whole velocity for sticky boundaries and for nodes with a collider and
# another constraint; projected conjugate gradients); Coulomb friction is applied after the solve from
# the constraint impulse, which is also the measured collider / wall force (the residual of the
# unconstrained equations on the constrained components).

_WARP_SUM = r"""
#if defined(__CUDA_ARCH__)
    unsigned mask = __activemask();
    float s = val;
    if (mask == 0xffffffffu) {
        for (int d = 16; d > 0; d >>= 1) s += __shfl_xor_sync(mask, s, d);
        if ((threadIdx.x & 31) == 0) atomicAdd(wp::address(a, i), s);
    } else {
        atomicAdd(wp::address(a, i), val);
    }
#else
    *wp::address(a, i) += val;
#endif
"""


@wp.func_native(_WARP_SUM)
def _warp_sum(a: wp.array(dtype=float), i: int, val: float):
    """``a[i] += val`` summed over the CUDA warp first (call where the warp is converged)."""
    ...


_I_RES, _I_REF, _I_PAP, _I_RZN = 0, 1, 2, 3  # reduction slots (x LANES lanes)
# implicit scalars (float32): rz, rz0, cg iteration, newton iteration; 4.. residual history of the last step
_S_RZ, _S_RZ0, _S_CGIT, _S_NIT = 0, 1, 2, 3
# implicit parameters (float32): tol, cg tol, max newton, max cg, tangent (0 plastic, 1 secant, 2 elastic), newton
_Q_TOL, _Q_CGTOL, _Q_MAXN, _Q_MAXCG, _Q_TANGENT, _Q_NEWTON = 0, 1, 2, 3, 4, 5


@wp.func
def _lane_sum(red: wp.array(dtype=float), slot: int):
    s = float(0.0)
    for l in range(LANES):
        s += red[slot * LANES + l]
    return s


@wp.func
def _stiff_scale(st: wp.vec2, tangent: int):
    """(volumetric, deviatoric) stiffness factors of a particle from its plastic state (secant factors of
    the last projection)."""
    if tangent == 2:
        return wp.vec2(1.0, 1.0)
    if tangent == 1:
        return st
    return wp.vec2(st[0], wp.where(st[1] < 1.0, 0.0, 1.0))


@wp.func
def _cfilter(v: wp.vec3, info: int, n: wp.vec3):
    """Velocity ``v`` with the constrained components removed (an orthogonal projection)."""
    if (info & 8) != 0:
        return wp.vec3(0.0)
    for a in range(3):
        if (info & (1 << a)) != 0:
            v[a] = 0.0
    if (info & 16) != 0:
        v = v - wp.dot(v, n) * n
    return v


@wp.func
def _box_geom(c: int, i: int, j: int, k: int, dx: float, bci: wp.array(dtype=wp.vec3i), bcf: wp.array(dtype=wp.vec3),
              bRf: wp.array(dtype=wp.mat33), bhf: wp.array(dtype=wp.vec3)):
    """Signed distance of node (i, j, k) to box ``c``, outward normal (world) and node minus centre."""
    ci = bci[c]
    cf = bcf[c]
    r = dx * wp.vec3(float(i - ci[0]) - cf[0], float(j - ci[1]) - cf[1], float(k - ci[2]) - cf[2])
    Rf = bRf[c]
    q = wp.transpose(Rf) * r
    h = bhf[c]
    d = wp.vec3(wp.abs(q[0]) - h[0], wp.abs(q[1]) - h[1], wp.abs(q[2]) - h[2])
    nl = wp.vec3(0.0)
    sd = float(0.0)
    if d[0] > 0.0 or d[1] > 0.0 or d[2] > 0.0:
        o = wp.vec3(wp.max(d[0], 0.0), wp.max(d[1], 0.0), wp.max(d[2], 0.0))
        sd = wp.length(o)
        nl = wp.vec3(wp.where(q[0] >= 0.0, o[0], -o[0]), wp.where(q[1] >= 0.0, o[1], -o[1]),
                     wp.where(q[2] >= 0.0, o[2], -o[2]))
        nl = nl / wp.max(sd, 1.0e-30)
    else:
        ax = 0
        if d[1] > d[ax]:
            ax = 1
        if d[2] > d[ax]:
            ax = 2
        sd = d[ax]
        nl[ax] = wp.where(q[ax] >= 0.0, 1.0, -1.0)
    return sd, Rf * nl, r


@wp.func
def _node_constraints(vel: wp.vec3, i: int, j: int, k: int, dx: float, ilo: wp.vec3i, ihi: wp.vec3i,
                      wall_type: wp.array(dtype=int), bci: wp.array(dtype=wp.vec3i), bcf: wp.array(dtype=wp.vec3),
                      bRf: wp.array(dtype=wp.mat33), bhf: wp.array(dtype=wp.vec3), bvf: wp.array(dtype=wp.vec3),
                      bwf: wp.array(dtype=wp.vec3), btype: wp.array(dtype=int), bpad: wp.array(dtype=float), K: int):
    """Boundary conditions active for the predicted velocity ``vel`` (same order and tests as ``_node_bc``):
    info bits 0-2 wall-constrained axes, 3 whole velocity prescribed, 4 collider normal constraint, 5-7
    the wall is the upper face of axis 0-2, 8-15 collider index + 1; returns (info, normal, boundary or
    prescribed velocity, projected velocity)."""
    info = int(0)
    ncon = int(0)
    owner = int(0)
    full = int(0)
    nc = wp.vec3(0.0)
    vbc = wp.vec3(0.0)
    v = vel
    idx = wp.vec3i(i, j, k)
    for a in range(3):
        side = int(-1)
        if idx[a] <= ilo[a]:
            side = 0
        elif idx[a] >= ihi[a]:
            side = 1
        if side >= 0:
            t = wall_type[2 * a + side]
            sgn = wp.where(side == 0, 1.0, -1.0)
            if t == 0:
                full = 1
                v = wp.vec3(0.0)
                ncon += 1
            elif t == 1 or sgn * v[a] < 0.0:
                info = info | (1 << a) | (side << (5 + a))
                v[a] = 0.0
                ncon += 1
    for c in range(K):
        sd, n, r = _box_geom(c, i, j, k, dx, bci, bcf, bRf, bhf)
        if sd >= bpad[c]:
            continue
        vb = bvf[c] + wp.cross(bwf[c], r)
        t = btype[c]
        vn = wp.dot(v - vb, n)
        if t == 0:
            full = 1
            v = vb
            vbc = vb
            owner = c + 1
            ncon += 1
        elif t == 1 or vn < 0.0:
            if (info & 16) != 0:
                full = 1
            info = info | 16
            owner = c + 1
            nc = n
            vbc = vb
            v = v - vn * n
            ncon += 1
    if (info & 16) != 0 and ncon >= 2:
        full = 1  # a collider with another constraint (an inner corner): held to the collider velocity
    if full != 0:
        info = (info & 0xE0) | 8
        if owner == 0:
            vbc = wp.vec3(0.0)  # sticky wall
        v = vbc
    return info | (owner << 8), nc, vbc, v


@wp.func
def _gnode(w: int, blist: wp.array(dtype=int), nbx: int, nby: int):
    return _block_node(blist[w >> (3 * BSH)], w & (BS * BS * BS - 1), nbx, nby)


@wp.kernel
def _ki_init(ctl: wp.array(dtype=f64), prm: wp.array(dtype=f64), ga: wp.array3d(dtype=wp.vec4),
             gv: wp.array3d(dtype=wp.vec4), g0: wp.array3d(dtype=wp.vec3), cinfo: wp.array3d(dtype=int),
             cn: wp.array3d(dtype=wp.vec3), cvb: wp.array3d(dtype=wp.vec3), cd: wp.array3d(dtype=float),
             cp: wp.array3d(dtype=wp.vec3), blist: wp.array(dtype=int), icnt: wp.array(dtype=int), nbx: int, nby: int,
             nthreads: int, dx: float, ilo: wp.vec3i, ihi: wp.vec3i,
             wall_type: wp.array(dtype=int), bci: wp.array(dtype=wp.vec3i), bcf: wp.array(dtype=wp.vec3),
             bRf: wp.array(dtype=wp.mat33), bhf: wp.array(dtype=wp.vec3), bvf: wp.array(dtype=wp.vec3),
             bwf: wp.array(dtype=wp.vec3), btype: wp.array(dtype=int), bpad: wp.array(dtype=float), K: int):
    # predicted (explicit) velocity, active constraints, constraint-satisfying first guess (also into cp for
    # the stiffness product of the linear method), Jacobi diagonal = mass (+ dt^2 k_ii from _ki_diag)
    tid = wp.tid()
    dtd = ctl[_C_DT]
    if dtd == f64(0.0):
        return
    dt = float(dtd)
    g = wp.vec3(float(prm[_P_GX]), float(prm[_P_GY]), float(prm[_P_GZ]))
    nn = icnt[0] * (BS * BS * BS)
    for w in range(tid, nn, nthreads):
        nd = _gnode(w, blist, nbx, nby)
        i = nd[0]
        j = nd[1]
        k = nd[2]
        a4 = ga[k, j, i]
        ga[k, j, i] = wp.vec4(0.0)
        mass = a4[3]
        cd[k, j, i] = mass
        if mass <= 0.0:
            gv[k, j, i] = wp.vec4(0.0)
            g0[k, j, i] = wp.vec3(0.0)
            cp[k, j, i] = wp.vec3(0.0)
            cinfo[k, j, i] = 0
            continue
        vp = wp.vec3(a4[0], a4[1], a4[2]) / mass + dt * g
        info, n, vb, v = _node_constraints(vp, i, j, k, dx, ilo, ihi, wall_type, bci, bcf, bRf, bhf, bvf, bwf, btype,
                                           bpad, K)
        g0[k, j, i] = vp
        cinfo[k, j, i] = info
        cn[k, j, i] = n
        cvb[k, j, i] = vb
        cp[k, j, i] = v
        gv[k, j, i] = wp.vec4(v[0], v[1], v[2], mass)


@wp.kernel
def _ki_diag(ctl: wp.array(dtype=f64), x: wp.array(dtype=wp.vec3), mat: wp.array(dtype=int), vol0: wp.array(dtype=float),
             pstate: wp.array(dtype=wp.vec2), cd: wp.array3d(dtype=float), origin: wp.vec3, dx: float,
             iprm: wp.array(dtype=float), m_mu: wp.array(dtype=float), m_lam: wp.array(dtype=float)):
    # Jacobi diagonal: cd += dt^2 vol0 |grad w|^2 (kappa s_v / 3 + 10 mu s_d / 9) (direction average of the
    # diagonal of the particle stiffness)
    p = wp.tid()
    dtd = ctl[_C_DT]
    if dtd == f64(0.0):
        return
    dt = float(dtd)
    inv_dx = 1.0 / dx
    cs = 4.0 * inv_dx * inv_dx
    X = (x[p] - origin) * inv_dx
    bi = int(X[0] - 0.5)
    bj = int(X[1] - 0.5)
    bk = int(X[2] - 0.5)
    fx = wp.vec3(X[0] - float(bi), X[1] - float(bj), X[2] - float(bk))
    wx = _bspline(fx[0])
    wy = _bspline(fx[1])
    wz = _bspline(fx[2])
    mid = mat[p]
    mu = m_mu[mid]
    kap = m_lam[mid] + 2.0 * mu / 3.0
    s = _stiff_scale(pstate[p], int(iprm[_Q_TANGENT]))
    kd = dt * dt * vol0[p] * cs * cs * (kap * s[0] / 3.0 + 10.0 / 9.0 * mu * s[1])
    for c in range(3):
        dz = (float(c) - fx[2]) * dx
        for b in range(3):
            dy = (float(b) - fx[1]) * dx
            wyz = wy[b] * wz[c]
            for a in range(3):
                dxp = (float(a) - fx[0]) * dx
                wt = wx[a] * wyz
                wp.atomic_add(cd, bk + c, bj + b, bi + a, kd * wt * wt * (dxp * dxp + dy * dy + dz * dz))


@wp.func
def _hencky_stress(Fh: wp.mat33, mu: float, lam: float):
    U = wp.mat33()
    sg = wp.vec3()
    V = wp.mat33()
    wp.svd3(Fh, U, sg, V)
    eps = wp.vec3(wp.log(wp.max(wp.abs(sg[0]), 1.0e-6)), wp.log(wp.max(wp.abs(sg[1]), 1.0e-6)),
                  wp.log(wp.max(wp.abs(sg[2]), 1.0e-6)))
    tre = eps[0] + eps[1] + eps[2]
    d = 2.0 * mu * eps + wp.vec3(lam * tre)
    return U * wp.diag(d) * wp.transpose(U)


@wp.kernel
def _ki_force(ctl: wp.array(dtype=f64), perm: wp.array(dtype=int), x: wp.array(dtype=wp.vec3),
              F: wp.array(dtype=wp.mat33), tau: wp.array2d(dtype=float), mat: wp.array(dtype=int),
              vol0: wp.array(dtype=float), gv: wp.array3d(dtype=wp.vec4), ga: wp.array3d(dtype=wp.vec4),
              origin: wp.vec3, dx: float, nxp: int, nyp: int, seg_steps: int, use_seg: int,
              m_mu: wp.array(dtype=float), m_lam: wp.array(dtype=float)):
    # Newton method: forces of the elastic trial gradients at the current iterate, node += dt vol0 dtau
    # grad w with dtau = tau(F^) (I + dt C^)^-T - tau^n (the explicit stress is in v^pred)
    i = wp.tid()
    dtd = ctl[_C_DT]
    if dtd == f64(0.0):
        return
    p = perm[i]
    dt = float(dtd)
    inv_dx = 1.0 / dx
    cs = 4.0 * inv_dx * inv_dx
    X = (x[p] - origin) * inv_dx
    bi = int(X[0] - 0.5)
    bj = int(X[1] - 0.5)
    bk = int(X[2] - 0.5)
    info = int(128)
    if use_seg != 0:
        info = seg_info((bk * nyp + bj) * nxp + bi, seg_steps)
    fx = wp.vec3(X[0] - float(bi), X[1] - float(bj), X[2] - float(bk))
    wx = _bspline(fx[0])
    wy = _bspline(fx[1])
    wz = _bspline(fx[2])
    B = wp.mat33(0.0)
    for c in range(3):
        dz = (float(c) - fx[2]) * dx
        for b in range(3):
            dy = (float(b) - fx[1]) * dx
            wyz = wy[b] * wz[c]
            for a in range(3):
                dxp = (float(a) - fx[0]) * dx
                g4 = gv[bk + c, bj + b, bi + a]
                B = B + wp.outer(wx[a] * wyz * wp.vec3(g4[0], g4[1], g4[2]), wp.vec3(dxp, dy, dz))
    G = wp.identity(n=3, dtype=float) + (dt * cs) * B
    mid = mat[p]
    th = _hencky_stress(G * F[p], m_mu[mid], m_lam[mid])
    tn = wp.mat33(tau[p, 0], tau[p, 3], tau[p, 4], tau[p, 3], tau[p, 1], tau[p, 5], tau[p, 4], tau[p, 5], tau[p, 2])
    A = (dt * vol0[p] * cs) * (th * wp.inverse(wp.transpose(G)) - tn)
    for c in range(3):
        dz = (float(c) - fx[2]) * dx
        for b in range(3):
            dy = (float(b) - fx[1]) * dx
            wyz = wy[b] * wz[c]
            for a in range(3):
                dxp = (float(a) - fx[0]) * dx
                fv = (wx[a] * wyz) * (A * wp.vec3(dxp, dy, dz))
                val = wp.vec4(fv[0], fv[1], fv[2], 0.0)
                if use_seg != 0:
                    seg_add4(ga, bk + c, bj + b, bi + a, val, info)
                else:
                    wp.atomic_add(ga, bk + c, bj + b, bi + a, val)


@wp.kernel
def _ki_kp(ctl: wp.array(dtype=f64), perm: wp.array(dtype=int), x: wp.array(dtype=wp.vec3), mat: wp.array(dtype=int),
           vol0: wp.array(dtype=float), pstate: wp.array(dtype=wp.vec2), cp: wp.array3d(dtype=wp.vec3),
           ga: wp.array3d(dtype=wp.vec4), origin: wp.vec3, dx: float, nxp: int, nyp: int, seg_steps: int, use_seg: int,
           iprm: wp.array(dtype=float), m_mu: wp.array(dtype=float), m_lam: wp.array(dtype=float)):
    # stiffness times the grid vector cp: dtau = kappa s_v tr(e) I + 2 mu s_d dev(e), e = sym(grad cp);
    # node += vol0 dtau grad w
    i = wp.tid()
    if ctl[_C_DT] == f64(0.0):
        return
    p = perm[i]
    inv_dx = 1.0 / dx
    cs = 4.0 * inv_dx * inv_dx
    X = (x[p] - origin) * inv_dx
    bi = int(X[0] - 0.5)
    bj = int(X[1] - 0.5)
    bk = int(X[2] - 0.5)
    info = int(128)
    if use_seg != 0:
        info = seg_info((bk * nyp + bj) * nxp + bi, seg_steps)
    fx = wp.vec3(X[0] - float(bi), X[1] - float(bj), X[2] - float(bk))
    wx = _bspline(fx[0])
    wy = _bspline(fx[1])
    wz = _bspline(fx[2])
    B = wp.mat33(0.0)
    for c in range(3):
        dz = (float(c) - fx[2]) * dx
        for b in range(3):
            dy = (float(b) - fx[1]) * dx
            wyz = wy[b] * wz[c]
            for a in range(3):
                dxp = (float(a) - fx[0]) * dx
                B = B + wp.outer(wx[a] * wyz * cp[bk + c, bj + b, bi + a], wp.vec3(dxp, dy, dz))
    E = 0.5 * cs * (B + wp.transpose(B))
    tr = E[0, 0] + E[1, 1] + E[2, 2]
    mid = mat[p]
    mu = m_mu[mid]
    kap = m_lam[mid] + 2.0 * mu / 3.0
    s = _stiff_scale(pstate[p], int(iprm[_Q_TANGENT]))
    I3 = wp.identity(n=3, dtype=float)
    A = (vol0[p] * cs) * ((kap * s[0] * tr) * I3 + (2.0 * mu * s[1]) * (E - (tr / 3.0) * I3))
    for c in range(3):
        dz = (float(c) - fx[2]) * dx
        for b in range(3):
            dy = (float(b) - fx[1]) * dx
            wyz = wy[b] * wz[c]
            for a in range(3):
                dxp = (float(a) - fx[0]) * dx
                fv = (wx[a] * wyz) * (A * wp.vec3(dxp, dy, dz))
                val = wp.vec4(fv[0], fv[1], fv[2], 0.0)
                if use_seg != 0:
                    seg_add4(ga, bk + c, bj + b, bi + a, val, info)
                else:
                    wp.atomic_add(ga, bk + c, bj + b, bi + a, val)


@wp.kernel
def _ki_residual(ctl: wp.array(dtype=f64), prm: wp.array(dtype=f64), ga: wp.array3d(dtype=wp.vec4),
                 gv: wp.array3d(dtype=wp.vec4), g0: wp.array3d(dtype=wp.vec3), cinfo: wp.array3d(dtype=int),
                 cn: wp.array3d(dtype=wp.vec3), gres: wp.array3d(dtype=wp.vec3), cr: wp.array3d(dtype=wp.vec3),
                 red: wp.array(dtype=float), blist: wp.array(dtype=int), icnt: wp.array(dtype=int), nbx: int,
                 nby: int, nthreads: int, kscale: float):
    # residual R = m (v - v_pred) + s ga (s = dt^2 when ga holds K v: linear method; 1 when it holds the force
    # increments: Newton method), the filtered right-hand side -S R of the Newton system, and the norms of
    # the convergence test (S R / m, mass weighted, against v_pred and g dt)
    tid = wp.tid()
    dtd = ctl[_C_DT]
    if dtd == f64(0.0):
        return
    dt = float(dtd)
    sc = wp.where(kscale > 0.0, dt * dt, 1.0)
    gdt2 = dt * dt * float(prm[_P_GX] * prm[_P_GX] + prm[_P_GY] * prm[_P_GY] + prm[_P_GZ] * prm[_P_GZ])
    nn = icnt[0] * (BS * BS * BS)
    sres = float(0.0)
    sref = float(0.0)
    for w in range(tid, nn, nthreads):
        nd = _gnode(w, blist, nbx, nby)
        i = nd[0]
        j = nd[1]
        k = nd[2]
        a4 = ga[k, j, i]
        ga[k, j, i] = wp.vec4(0.0)
        g4 = gv[k, j, i]
        m = g4[3]
        if m <= 0.0:
            continue
        vp = g0[k, j, i]
        R = m * (wp.vec3(g4[0], g4[1], g4[2]) - vp) + sc * wp.vec3(a4[0], a4[1], a4[2])
        gres[k, j, i] = R
        r = -_cfilter(R, cinfo[k, j, i], cn[k, j, i])
        cr[k, j, i] = r
        sres += wp.dot(r, r) / m
        sref += m * (wp.dot(vp, vp) + gdt2)
    lane = (tid >> 5) % LANES
    _warp_sum(red, _I_RES * LANES + lane, sres)
    _warp_sum(red, _I_REF * LANES + lane, sref)


@wp.kernel
def _ki_check(ctl: wp.array(dtype=f64), red: wp.array(dtype=float), isc: wp.array(dtype=float),
              iprm: wp.array(dtype=float), newton_cond: wp.array(dtype=int), cg_cond: wp.array(dtype=int),
              istat: wp.array(dtype=int), final: int):
    # one thread: Newton convergence test (or the end of the linear method: ``final``); starts the conjugate
    # gradients of the next Newton iteration
    if ctl[_C_DT] == f64(0.0):
        newton_cond[0] = 0
        cg_cond[0] = 0
        return
    nit = int(isc[_S_NIT])
    go = False
    if final == 0:
        res = _lane_sum(red, _I_RES)
        ref = _lane_sum(red, _I_REF)
        for l in range(LANES):
            red[_I_RES * LANES + l] = 0.0
            red[_I_REF * LANES + l] = 0.0
        tol = iprm[_Q_TOL]
        if nit < 16:  # relative residual of the Newton iterations of the last step (diagnostics)
            isc[4 + nit] = wp.sqrt(res / wp.max(ref, 1.0e-30))
        go = res > tol * tol * ref + 1.0e-30 and float(nit) < iprm[_Q_MAXN]
    if go:
        newton_cond[0] = 1
        cg_cond[0] = 1
        isc[_S_NIT] = float(nit + 1)
        isc[_S_CGIT] = 0.0
    else:
        newton_cond[0] = 0
        cg_cond[0] = 0
        istat[0] = istat[0] + nit  # statistics: Newton iterations, conjugate gradient iterations, steps
        istat[2] = istat[2] + 1
        isc[_S_NIT] = 0.0


@wp.kernel
def _ki_cg_init(ctl: wp.array(dtype=f64), cr: wp.array3d(dtype=wp.vec3), cd: wp.array3d(dtype=float),
                cp: wp.array3d(dtype=wp.vec3), cx: wp.array3d(dtype=wp.vec3), gv: wp.array3d(dtype=wp.vec4),
                red: wp.array(dtype=float), blist: wp.array(dtype=int), icnt: wp.array(dtype=int), nbx: int,
                nby: int, nthreads: int):
    tid = wp.tid()
    if ctl[_C_DT] == f64(0.0):
        return
    nn = icnt[0] * (BS * BS * BS)
    srz = float(0.0)
    for w in range(tid, nn, nthreads):
        nd = _gnode(w, blist, nbx, nby)
        i = nd[0]
        j = nd[1]
        k = nd[2]
        cx[k, j, i] = wp.vec3(0.0)
        if gv[k, j, i][3] <= 0.0:
            cp[k, j, i] = wp.vec3(0.0)
            continue
        r = cr[k, j, i]
        z = r / cd[k, j, i]
        cp[k, j, i] = z
        srz += wp.dot(r, z)
    _warp_sum(red, _I_RZN * LANES + (tid >> 5) % LANES, srz)


@wp.kernel
def _ki_cg_a(ctl: wp.array(dtype=f64), ga: wp.array3d(dtype=wp.vec4), gv: wp.array3d(dtype=wp.vec4),
             cinfo: wp.array3d(dtype=int), cn: wp.array3d(dtype=wp.vec3), cp: wp.array3d(dtype=wp.vec3),
             cAp: wp.array3d(dtype=wp.vec3), cAu: wp.array3d(dtype=wp.vec3), red: wp.array(dtype=float),
             isc: wp.array(dtype=float), blist: wp.array(dtype=int), icnt: wp.array(dtype=int), nbx: int, nby: int,
             nthreads: int):
    # A p = S (m p + dt^2 K p) (and unfiltered, for the residual update) and p.Ap; thread 0 moves r.z of the
    # last update to rz
    tid = wp.tid()
    dtd = ctl[_C_DT]
    if dtd == f64(0.0):
        return
    dt = float(dtd)
    if tid == 0:
        rz = _lane_sum(red, _I_RZN)
        isc[_S_RZ] = rz
        if isc[_S_CGIT] == 0.0:
            isc[_S_RZ0] = rz
        for l in range(LANES):
            red[_I_RZN * LANES + l] = 0.0
    nn = icnt[0] * (BS * BS * BS)
    s = float(0.0)
    for w in range(tid, nn, nthreads):
        nd = _gnode(w, blist, nbx, nby)
        i = nd[0]
        j = nd[1]
        k = nd[2]
        a4 = ga[k, j, i]
        ga[k, j, i] = wp.vec4(0.0)
        m = gv[k, j, i][3]
        if m <= 0.0:
            continue
        p = cp[k, j, i]
        Au = m * p + (dt * dt) * wp.vec3(a4[0], a4[1], a4[2])
        Ap = _cfilter(Au, cinfo[k, j, i], cn[k, j, i])
        cAu[k, j, i] = Au
        cAp[k, j, i] = Ap
        s += wp.dot(p, Ap)
    _warp_sum(red, _I_PAP * LANES + (tid >> 5) % LANES, s)


@wp.kernel
def _ki_cg_b(ctl: wp.array(dtype=f64), gv: wp.array3d(dtype=wp.vec4), cp: wp.array3d(dtype=wp.vec3),
             cAp: wp.array3d(dtype=wp.vec3), cAu: wp.array3d(dtype=wp.vec3), cx: wp.array3d(dtype=wp.vec3),
             cr: wp.array3d(dtype=wp.vec3), gres: wp.array3d(dtype=wp.vec3), cd: wp.array3d(dtype=float),
             red: wp.array(dtype=float), isc: wp.array(dtype=float), blist: wp.array(dtype=int),
             icnt: wp.array(dtype=int), nbx: int, nby: int, nthreads: int):
    # x += alpha p, r -= alpha A p (R += alpha A_unfiltered p: the residual of the linear equations), new r.z
    tid = wp.tid()
    if ctl[_C_DT] == f64(0.0):
        return
    pap = _lane_sum(red, _I_PAP)
    alpha = float(0.0)
    if pap > 0.0:
        alpha = isc[_S_RZ] / pap
    nn = icnt[0] * (BS * BS * BS)
    s = float(0.0)
    for w in range(tid, nn, nthreads):
        nd = _gnode(w, blist, nbx, nby)
        i = nd[0]
        j = nd[1]
        k = nd[2]
        if gv[k, j, i][3] <= 0.0:
            continue
        cx[k, j, i] = cx[k, j, i] + alpha * cp[k, j, i]
        r = cr[k, j, i] - alpha * cAp[k, j, i]
        cr[k, j, i] = r
        gres[k, j, i] = gres[k, j, i] + alpha * cAu[k, j, i]
        s += wp.dot(r, r / cd[k, j, i])
    _warp_sum(red, _I_RZN * LANES + (tid >> 5) % LANES, s)


@wp.kernel
def _ki_cg_c(ctl: wp.array(dtype=f64), gv: wp.array3d(dtype=wp.vec4), cp: wp.array3d(dtype=wp.vec3),
             cr: wp.array3d(dtype=wp.vec3), cd: wp.array3d(dtype=float), red: wp.array(dtype=float),
             isc: wp.array(dtype=float), iprm: wp.array(dtype=float), cg_cond: wp.array(dtype=int),
             istat: wp.array(dtype=int), blist: wp.array(dtype=int), icnt: wp.array(dtype=int), nbx: int, nby: int,
             nthreads: int):
    # p = z + beta p; thread 0: convergence test of the conjugate gradients
    tid = wp.tid()
    if ctl[_C_DT] == f64(0.0):
        return
    rzn = _lane_sum(red, _I_RZN)
    rz = isc[_S_RZ]
    beta = float(0.0)
    if rz > 0.0:
        beta = rzn / rz
    if tid == 0:
        for l in range(LANES):
            red[_I_PAP * LANES + l] = 0.0
        it = isc[_S_CGIT] + 1.0
        isc[_S_CGIT] = it
        istat[1] = istat[1] + 1
        tol = iprm[_Q_CGTOL]
        if rzn > tol * tol * isc[_S_RZ0] and it < iprm[_Q_MAXCG]:
            cg_cond[0] = 1
        else:
            cg_cond[0] = 0
    nn = icnt[0] * (BS * BS * BS)
    for w in range(tid, nn, nthreads):
        nd = _gnode(w, blist, nbx, nby)
        i = nd[0]
        j = nd[1]
        k = nd[2]
        if gv[k, j, i][3] <= 0.0:
            continue
        cp[k, j, i] = cr[k, j, i] / cd[k, j, i] + beta * cp[k, j, i]


@wp.kernel
def _ki_update(ctl: wp.array(dtype=f64), gv: wp.array3d(dtype=wp.vec4), cx: wp.array3d(dtype=wp.vec3),
               red: wp.array(dtype=float), blist: wp.array(dtype=int), icnt: wp.array(dtype=int), nbx: int,
               nby: int, nthreads: int):
    # Newton update v += dv (dv satisfies the homogeneous constraints)
    tid = wp.tid()
    if ctl[_C_DT] == f64(0.0):
        return
    if tid == 0:
        for l in range(LANES):
            red[_I_RZN * LANES + l] = 0.0
    nn = icnt[0] * (BS * BS * BS)
    for w in range(tid, nn, nthreads):
        nd = _gnode(w, blist, nbx, nby)
        i = nd[0]
        j = nd[1]
        k = nd[2]
        g4 = gv[k, j, i]
        if g4[3] <= 0.0:
            continue
        dv = cx[k, j, i]
        gv[k, j, i] = wp.vec4(g4[0] + dv[0], g4[1] + dv[1], g4[2] + dv[2], g4[3])


@wp.kernel
def _ki_finish(ctl: wp.array(dtype=f64), gv: wp.array3d(dtype=wp.vec4), gres: wp.array3d(dtype=wp.vec3),
               cinfo: wp.array3d(dtype=int), cn: wp.array3d(dtype=wp.vec3), cvb: wp.array3d(dtype=wp.vec3),
               blist: wp.array(dtype=int), icnt: wp.array(dtype=int), nbx: int, nby: int, nthreads: int, dx: float,
               ilo: wp.vec3i, ihi: wp.vec3i, wall_type: wp.array(dtype=int), wall_fric: wp.array(dtype=float),
               bci: wp.array(dtype=wp.vec3i), bcf: wp.array(dtype=wp.vec3), bRf: wp.array(dtype=wp.mat33),
               bhf: wp.array(dtype=wp.vec3), bvf: wp.array(dtype=wp.vec3), bwf: wp.array(dtype=wp.vec3),
               bfric: wp.array(dtype=float), btype: wp.array(dtype=int), bpad: wp.array(dtype=float), K: int,
               acc: wp.array2d(dtype=f64)):
    # constraint impulses (the residual on the constrained components) as wall / collider forces, Coulomb
    # friction from them, then the explicit boundary conditions for anything the solve did not constrain
    tid = wp.tid()
    if ctl[_C_DT] == f64(0.0):
        return
    nn = icnt[0] * (BS * BS * BS)
    for w in range(tid, nn, nthreads):
        nd = _gnode(w, blist, nbx, nby)
        i = nd[0]
        j = nd[1]
        k = nd[2]
        g4 = gv[k, j, i]
        m = g4[3]
        if m <= 0.0:
            continue
        v = wp.vec3(g4[0], g4[1], g4[2])
        info = cinfo[k, j, i]
        R = gres[k, j, i]
        owner = (info >> 8) & 255
        lane = (i + 7 * j + 13 * k) % LANES
        iw = wp.vec3(0.0)  # impulse of the walls
        ic = wp.vec3(0.0)  # impulse of the collider owner - 1
        if (info & 8) != 0:
            if owner > 0:
                ic = R
            else:
                iw = R
        else:
            if (info & 16) != 0:
                n = cn[k, j, i]
                vb = cvb[k, j, i]
                ln = wp.dot(R, n)
                ic = ln * n
                if ln > 0.0:
                    vr = v - vb
                    vt = vr - wp.dot(vr, n) * n
                    nt = wp.length(vt)
                    if nt > 1.0e-30:
                        vnew = vb + wp.dot(vr, n) * n + wp.max(0.0, 1.0 - bfric[owner - 1] * ln / (m * nt)) * vt
                        ic = ic + m * (vnew - v)
                        v = vnew
            for a in range(3):
                if (info & (1 << a)) != 0:
                    side = (info >> (5 + a)) & 1
                    sgn = wp.where(side == 0, 1.0, -1.0)
                    ln = sgn * R[a]
                    iw[a] = iw[a] + R[a]
                    mu = wall_fric[2 * a + side]
                    if ln > 0.0 and mu > 0.0:
                        vt = v
                        vt[a] = 0.0
                        nt = wp.length(vt)
                        if nt > 1.0e-30:
                            vnew = wp.max(0.0, 1.0 - mu * ln / (m * nt)) * vt
                            vnew[a] = v[a]
                            iw = iw + m * (vnew - v)
                            v = vnew
        if iw[0] != 0.0 or iw[1] != 0.0 or iw[2] != 0.0:
            for a in range(3):
                wp.atomic_add(acc, lane, 6 * K + a, f64(iw[a]))
        if owner > 0 and (ic[0] != 0.0 or ic[1] != 0.0 or ic[2] != 0.0):
            c = owner - 1
            sd, n2, r = _box_geom(c, i, j, k, dx, bci, bcf, bRf, bhf)
            tq = wp.cross(r, ic)
            for a in range(3):
                wp.atomic_add(acc, lane, 6 * c + a, f64(ic[a]))
                wp.atomic_add(acc, lane, 6 * c + 3 + a, f64(tq[a]))
        v = _node_bc(v, m, i, j, k, dx, ilo, ihi, wall_type, wall_fric, bci, bcf, bRf, bhf, bvf, bwf, bfric, btype,
                     bpad, K, acc, 1)
        gv[k, j, i] = wp.vec4(v[0], v[1], v[2], m)


# --------------------------------------------------------------------------------------------- engine


class _Material:
    __slots__ = ("model", "E", "nu", "density", "friction_deg", "cohesion", "hardening", "h", "volume_correction",
                 "dp_fit", "mu", "lam", "alpha", "eps_c", "wave_speed")


def _alpha_of_host(friction_deg: float, dp_fit: int) -> float:
    s = math.sin(max(friction_deg, 0.0) * math.pi / 180.0)
    if dp_fit == 1:
        A = s
    elif dp_fit == 2:
        A = 3.0 * s / math.sqrt(9.0 + 3.0 * s * s)
    else:
        A = 6.0 * s / (math.sqrt(3.0) * (3.0 - s))
    return math.sqrt(2.0) * A / 3.0


_PARTICLE_FIELDS = ("x", "v", "C", "F", "tau", "vc", "q", "mass", "vol0", "mat")
_TANGENTS = {"plastic": 0, "secant": 1, "elastic": 2}
_STEPPED_FIELDS = ("x", "v", "C", "F", "tau", "vc", "q")


class WarpMPMSolver:
    """MLS-MPM engine on an NVIDIA GPU (Warp); interface :class:`src.native.engine_api.MPMEngine`."""

    backend = "warp"
    GRAPH_SUBSTEPS = 8  # sub-steps per captured CUDA graph
    SORT_EVERY = 8      # sub-steps between two particle sorts

    def __init__(self, lo, hi, dx, gravity, deterministic: bool | None = None, sparse: bool = True,
                 sort_every: int | None = None):
        self.device = device_label()
        self._dev = device()
        dx = float(dx)
        if dx <= 0:
            raise ValueError("MPM: dx must be > 0")
        self._lo = np.asarray(lo, np.float64).reshape(3)
        self._hi = np.asarray(hi, np.float64).reshape(3)
        if not np.all(self._hi > self._lo):
            raise ValueError("MPM: need hi > lo on every axis")
        self._dx = dx
        self._origin = self._lo - PAD * dx
        n = [int(math.ceil((self._hi[a] - self._lo[a]) / dx - 1e-9)) + 1 + 2 * PAD for a in range(3)]
        self._nx, self._ny, self._nz = n
        if float(n[0]) * n[1] * n[2] > 2.0e9:
            raise ValueError("MPM: grid too large")
        eps = 1e-9 * dx
        # wall node index ranges (the C++ test pos <= lo + eps, pos >= hi - eps, evaluated in double)
        ilo, ihi = [], []
        for a in range(3):
            i = np.arange(n[a])
            pos = self._origin[a] + i * dx
            lo_i = i[pos <= self._lo[a] + eps]
            hi_i = i[pos >= self._hi[a] - eps]
            ilo.append(int(lo_i.max()) if len(lo_i) else -1)
            ihi.append(int(hi_i.min()) if len(hi_i) else n[a])
        self._ilo, self._ihi = wp.vec3i(*ilo), wp.vec3i(*ihi)
        if deterministic is None:
            deterministic = os.environ.get("SIM_DETERMINISTIC", "0") not in ("", "0", "false")
        self.deterministic = bool(deterministic)
        mode = wp.DeterministicMode.RUN_TO_RUN if self.deterministic else wp.DeterministicMode.NOT_GUARANTEED
        if wp.get_module_options().get("deterministic") != mode:
            wp.set_module_options({"deterministic": mode})  # the kernels are recompiled (cached on disk)
        d = self._dev
        # grid in blocks of BS^3 nodes; storage covers the whole box (padded to whole blocks), the work only
        # the active blocks (``sparse``): those touched by particle stencils, listed every sub-step
        self._sparse = bool(sparse)
        self._sort_every = self.SORT_EVERY if sort_every is None else max(0, int(sort_every))
        self._nbx, self._nby, self._nbz = (-(-a // BS) for a in n)
        self._nxp, self._nyp, self._nzp = BS * self._nbx, BS * self._nby, BS * self._nbz
        NB = self._nbx * self._nby * self._nbz
        self._NB = NB
        gshape = (self._nzp, self._nyp, self._nxp)
        self._ga = wp.zeros(gshape, dtype=wp.vec4, device=d)  # P2G accumulator (momentum, mass)
        self._gv = wp.zeros(gshape, dtype=wp.vec4, device=d)  # node velocity and mass after the grid update
        self._bflag = wp.zeros(NB, dtype=int, device=d)
        self._blist = wp.zeros(NB, dtype=int, device=d)
        self._icnt = wp.zeros(4, dtype=int, device=d)  # active blocks: [0] current sub-step, [1] last one
        self._ccnt = wp.zeros(self._nxp * self._nyp * self._nzp, dtype=int, device=d)  # counting sort by cell
        self._coff = wp.zeros(self._nxp * self._nyp * self._nzp, dtype=int, device=d)
        self._bcnt = wp.zeros(NB, dtype=int, device=d)
        self._boff = wp.zeros(NB, dtype=int, device=d)
        self._grid_threads = min(NB * BS**3, 1 << 18)
        self._igrid_threads = min(NB * BS**3, 1 << 16)  # grid kernels of the implicit solve
        self._bd = {}
        self._seg_steps = 5  # full warp reduction (measured faster in the engine than 2 or 3 steps)
        self.integrator = "explicit"
        self._imp = None  # implicit solver arrays (allocated on first use)
        self._iprm_h = np.array([1e-3, 0.01, 4.0, 100.0, 0.0, 0.0], np.float32)  # see _Q_* (implicit section)
        self._cmax = 0.0  # largest P-wave speed of the materials
        self._ctl = wp.zeros(CTL, dtype=f64, device=d)
        self._vml = wp.zeros(LANES, dtype=float, device=d)  # largest |v|^2 per lane (G2P)
        self._prm_h = np.zeros(PRM)
        self._prm_h[_P_GX:_P_GZ + 1] = np.asarray(gravity, np.float64)
        self._prm_h[_P_DX] = dx
        self._prm = wp.array(self._prm_h, dtype=f64, device=d)
        self._wall_type_h = np.full(6, 2, np.int32)
        self._wall_fric_h = np.full(6, 0.5, np.float32)
        self._wall_type = wp.array(self._wall_type_h, dtype=int, device=d)
        self._wall_fric = wp.array(self._wall_fric_h, dtype=float, device=d)
        self._materials: list[_Material] = []
        self._mat_dev = None
        self._N = 0
        self._p = {}  # device particle arrays
        self._alloc_particles(0)
        self._K = -1
        self._set_boxes(np.zeros((0, 3)), np.zeros((0, 3, 3)), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3)),
                        np.zeros(0), np.zeros(0, np.int32), np.zeros(0))
        self._time = 0.0
        self._steps = 0
        self._acc_time = 0.0
        self._vmax = 0.0
        self._ctl_dirty = False  # device clocks newer than the host copies
        self._mirrors: dict[str, np.ndarray] = {}
        self._pristine: dict[str, np.ndarray] = {}
        self._handed: set[str] = set()
        self._graph = None
        self._graph_key = None
        self._n_est = None
        self.timings = (0.0, 0.0, 0.0, 0.0)

    # ------------------------------------------------------------------ allocation
    def _alloc_particles(self, N: int, old: dict | None = None):
        d = self._dev
        host = {
            "x": np.zeros((N, 3), np.float32), "v": np.zeros((N, 3), np.float32),
            "C": np.zeros((N, 3, 3), np.float32), "F": np.tile(np.eye(3, dtype=np.float32), (N, 1, 1)),
            "tau": np.zeros((N, 6), np.float32), "vc": np.zeros(N, np.float32), "q": np.zeros(N, np.float32),
            "mass": np.zeros(N, np.float32), "vol0": np.zeros(N, np.float32), "mat": np.zeros(N, np.int32),
        }
        if old is not None:
            n0 = len(old["mass"])
            for k in host:
                host[k][:n0] = old[k]
        self._host_init = host
        dt = {"x": wp.vec3, "v": wp.vec3, "C": wp.mat33, "F": wp.mat33, "tau": float, "vc": float, "q": float,
              "mass": float, "vol0": float, "mat": int}
        self._p = {k: wp.array(host[k], dtype=dt[k], device=d) for k in host}
        self._N = N
        self._perm = wp.array(np.arange(N, dtype=np.int32), dtype=int, device=d)  # particles in cell order
        self._pcell = wp.zeros(N, dtype=int, device=d)
        self._pstate = wp.array(np.ones((max(N, 1), 2), np.float32), dtype=wp.vec2, device=d)  # implicit stiffness
        self._pslot = wp.zeros(N, dtype=int, device=d)

    def _download_all(self) -> dict:
        self._sync_mirrors_to_device()
        return {k: self._p[k].numpy().reshape(self._shape(k)) for k in _PARTICLE_FIELDS}

    def _shape(self, k):
        N = self._N
        return {"x": (N, 3), "v": (N, 3), "C": (N, 3, 3), "F": (N, 3, 3), "tau": (N, 6)}.get(k, (N,))

    # ------------------------------------------------------------------ setup
    def add_material(self, model, E, nu, density, friction_deg, cohesion, hardening, h0, h1, h2, h3, volume_correction,
                     dp_fit=0) -> int:
        if E <= 0 or density <= 0 or nu <= -1.0 or nu >= 0.5:
            raise ValueError("MPM material: need E > 0, density > 0, -1 < nu < 0.5")
        if dp_fit not in (0, 1, 2):
            raise ValueError("MPM material: dp_fit must be 0, 1 or 2")
        m = _Material()
        m.model, m.E, m.nu, m.density = int(model), float(E), float(nu), float(density)
        m.friction_deg, m.cohesion, m.hardening = float(friction_deg), float(cohesion), bool(hardening)
        m.h = (float(h0), float(h1), float(h2), float(h3))
        m.volume_correction, m.dp_fit = bool(volume_correction), int(dp_fit)
        m.mu = m.E / (2.0 * (1.0 + m.nu))
        m.lam = m.E * m.nu / ((1.0 + m.nu) * (1.0 - 2.0 * m.nu))
        m.alpha = _alpha_of_host(m.friction_deg, m.dp_fit)
        m.eps_c = m.cohesion / (3.0 * m.lam + 2.0 * m.mu)
        m.wave_speed = math.sqrt((m.lam + 2.0 * m.mu) / m.density)
        self._materials.append(m)
        d = self._dev
        M = self._materials
        self._mat_dev = (
            wp.array(np.array([a.model for a in M], np.int32), dtype=int, device=d),
            wp.array(np.array([a.mu for a in M], np.float32), dtype=float, device=d),
            wp.array(np.array([a.lam for a in M], np.float32), dtype=float, device=d),
            wp.array(np.array([a.alpha for a in M], np.float32), dtype=float, device=d),
            wp.array(np.array([a.eps_c for a in M], np.float32), dtype=float, device=d),
            wp.array(np.array([int(a.hardening) for a in M], np.int32), dtype=int, device=d),
            wp.array(np.array([a.h for a in M], np.float32), dtype=wp.vec4, device=d),
            wp.array(np.array([int(a.volume_correction) for a in M], np.int32), dtype=int, device=d),
            wp.array(np.array([a.dp_fit for a in M], np.int32), dtype=int, device=d),
        )
        self._cmax = max(a.wave_speed for a in M)
        self._prm_h[_P_CMAX] = self._cmax if self.integrator == "explicit" else 0.0
        self._upload_prm()
        self._graph = None
        return len(M) - 1

    def add_particles(self, x, v, vol, mat) -> None:
        mat = int(mat)
        if mat < 0 or mat >= len(self._materials):
            raise ValueError("MPM: unknown material id")
        x = np.ascontiguousarray(x, np.float32).reshape(-1, 3)
        n = len(x)
        vol = np.ascontiguousarray(vol, np.float32).reshape(-1)
        if len(vol) != n:
            raise ValueError("vol must be (n,) float32")
        old = self._download_all() if self._N else None
        N0 = self._N
        self._alloc_particles(N0 + n, old)
        h = self._host_init
        h["x"][N0:] = x
        if v is not None:
            h["v"][N0:] = np.ascontiguousarray(v, np.float32).reshape(n, 3)
        h["vol0"][N0:] = vol
        h["mass"][N0:] = (self._materials[mat].density * vol.astype(np.float64)).astype(np.float32)
        h["mat"][N0:] = mat
        for k in ("x", "v", "vol0", "mass", "mat"):
            self._p[k].assign(h[k])
        self._host_init = None
        self._mirrors.clear()
        self._pristine.clear()
        self._handed.clear()
        self._graph = None

    def _set_boxes(self, c, R, h, v, w, friction, type_, padding):
        b = box_arrays_f64(c, R, h, v, w)
        K = len(b["c"])
        friction = np.ascontiguousarray(friction, np.float32).reshape(-1)
        type_ = np.ascontiguousarray(type_, np.int32).reshape(-1)
        padding = np.ascontiguousarray(padding, np.float32).reshape(-1)
        for name, a in (("friction", friction), ("type", type_), ("padding", padding)):
            if len(a) != K:
                raise ValueError(f"boxes: '{name}' has a different number of rows")
        d = self._dev
        if K != self._K:
            self._K = K
            S = 6 * K + 3
            self._acc = wp.zeros((LANES, S), dtype=f64, device=d)
            self._fout = wp.zeros(2 * S, dtype=f64, device=d)
            self._bc = wp.zeros(K, dtype=wp.vec3d, device=d)
            self._bR = wp.zeros(K, dtype=wp.mat33d, device=d)
            self._bh = wp.zeros(K, dtype=wp.vec3d, device=d)
            self._bv = wp.zeros(K, dtype=wp.vec3d, device=d)
            self._bw = wp.zeros(K, dtype=wp.vec3d, device=d)
            self._bfric = wp.zeros(K, dtype=float, device=d)
            self._btype = wp.zeros(K, dtype=int, device=d)
            self._bpad = wp.zeros(K, dtype=float, device=d)
            self._bf32 = (wp.zeros(K, dtype=wp.vec3i, device=d), wp.zeros(K, dtype=wp.vec3, device=d),
                          wp.zeros(K, dtype=wp.mat33, device=d), wp.zeros(K, dtype=wp.vec3, device=d),
                          wp.zeros(K, dtype=wp.vec3, device=d), wp.zeros(K, dtype=wp.vec3, device=d))
            self._bbuf = wp.zeros((max(K, 1), NBOX), dtype=f64, device=d)
            self._graph = None
        vb = 0.0
        for k in range(K):
            vb = max(vb, float(np.linalg.norm(b["v"][k]) + np.linalg.norm(b["w"][k]) * np.linalg.norm(b["h"][k])))
        self._prm_h[_P_VBOX] = vb
        if K > 0:  # one upload and one launch (set every control step by the scenes)
            buf = np.concatenate([b["c"], b["R"].reshape(K, 9), b["h"], b["v"], b["w"], friction[:, None],
                                  type_[:, None], padding[:, None]], axis=1).astype(np.float64)
            self._bbuf.assign(buf)
            wp.launch(_k_set_boxes, K, inputs=[self._bbuf, f64(vb), self._prm, wp.vec3d(*self._origin), f64(self._dx),
                                               self._bc, self._bR, self._bh, self._bv, self._bw, self._bfric,
                                               self._btype, self._bpad, *self._bf32], device=d)
        else:
            self._upload_prm()
        # wall and per-box values of the last step / impulse sums keep their meaning only for the same K

    def set_colliders(self, centers, rotations, half_extents, velocity, omega, friction, type, padding) -> None:
        self._set_boxes(centers, rotations, half_extents, velocity, omega, friction, type, padding)

    def collider_state(self):
        K = self._K
        if K == 0:
            return np.zeros((0, 3)), np.zeros((0, 3, 3))
        return self._bc.numpy().reshape(K, 3).copy(), self._bR.numpy().reshape(K, 3, 3).copy()

    def set_wall(self, face, type, friction) -> None:
        face, type = int(face), int(type)
        if face < 0 or face > 5:
            raise ValueError("MPM: wall face must be 0..5")
        if type < 0 or type > 2:
            raise ValueError("MPM: wall type must be 0 (sticky), 1 (slip), 2 (separate)")
        self._wall_type_h[face] = type
        self._wall_fric_h[face] = friction
        self._wall_type.assign(self._wall_type_h)
        self._wall_fric.assign(self._wall_fric_h)

    def set_gravity(self, g) -> None:
        self._prm_h[_P_GX:_P_GZ + 1] = np.asarray(g, np.float64)
        self._upload_prm()

    def _upload_prm(self):
        self._prm.assign(self._prm_h)

    # ------------------------------------------------------------------ mirrors
    def _sync_mirrors_to_device(self):
        """Upload the particle mirrors handed out since the last step that were written (compared with the
        copy taken when they were downloaded)."""
        for k in self._handed:
            a = self._mirrors.get(k)
            if a is not None and a.shape == self._shape(k) and not np.array_equal(a, self._pristine.get(k)):
                self._p[k].assign(np.ascontiguousarray(a))
                self._pristine[k] = a.copy()
        self._handed.clear()

    def _mirror(self, k: str) -> np.ndarray:
        a = self._mirrors.get(k)
        if a is None:
            a = self._p[k].numpy().reshape(self._shape(k))
            self._mirrors[k] = a
            self._pristine[k] = a.copy()
        if k != "mat":
            self._handed.add(k)
        return a

    def _before_step(self):
        self._sync_mirrors_to_device()
        for k in _STEPPED_FIELDS:  # mass, vol0, mat are not changed by stepping: their mirrors stay
            self._mirrors.pop(k, None)
            self._pristine.pop(k, None)
        self._grid_mirror = None

    # ------------------------------------------------------------------ stepping
    def _check(self):
        if self._N and not self._materials:
            raise RuntimeError("MPM: no material")

    def _refresh(self):
        if self._ctl_dirty:
            self._read_ctl()

    def _read_ctl(self):
        self._ctl_h = self._ctl.numpy().copy()
        h = self._ctl_h
        self._ctl_dirty = False
        self._time, self._acc_time, self._steps = float(h[_C_TIME]), float(h[_C_ACC]), int(round(h[_C_STEPS]))
        self._vmax = math.sqrt(max(h[_C_VMAX2], 0.0)) if self._steps > 0 else self._vmax
        return h

    def _launch_sort(self):
        """Counting sort of the particles by base node (cells block by block, x fastest), into ``_perm``;
        also flags the active blocks for the next sub-step. Only for speed: every kernel is correct
        for any particle order, the P2G reduction is effective for particles of a cell side by side."""
        p, d, N = self._p, self._dev, self._N
        org = wp.vec3(*self._origin)
        xlo = wp.vec3(*(self._lo - self._dx))
        xhi = wp.vec3(*(self._hi + self._dx))
        nb = (self._nbx, self._nby)
        npd = (self._nxp, self._nyp)
        wp.launch(_k_sort_count, N, inputs=[self._ctl, p["x"], org, float(self._dx), xlo, xhi, *npd, *nb, self._pcell,
                                            self._pslot, self._ccnt, self._bflag], device=d)
        if self._sort_every > 0:
            wp.launch(_k_block_sum, self._NB, inputs=[self._ctl, self._ccnt, self._bcnt, *nb, *npd], device=d)
            wp.utils.array_scan(self._bcnt, self._boff, inclusive=False)
            wp.launch(_k_cell_offsets, self._NB, inputs=[self._ctl, self._ccnt, self._coff, self._bcnt, self._boff, *nb,
                                                         *npd], device=d)
            wp.launch(_k_sort_scatter, N, inputs=[self._ctl, self._pcell, self._pslot, self._coff, self._perm], device=d)
        else:  # no sorting (benchmarks): reset the cell counts
            self._ccnt.zero_()

    def _launch_substep(self, sort: bool = False, first: bool = True):
        p, d, N, K = self._p, self._dev, self._N, self._K
        org = wp.vec3(*self._origin)
        dx = float(self._dx)
        xlo = wp.vec3(*(self._lo - self._dx))
        xhi = wp.vec3(*(self._hi + self._dx))
        nb = (self._nbx, self._nby)
        if first:
            wp.launch(_k_compute_dt, 1, inputs=[self._ctl, self._prm, self._icnt], device=d)
        if N and sort:
            self._launch_sort()
        wp.launch(_k_compact, self._NB, inputs=[self._ctl, self._bflag, self._blist, self._icnt, int(not self._sparse)],
                  device=d)
        if self.integrator == "implicit":
            self._launch_implicit_grid(sort, first)
        else:
            self._launch_explicit_grid()
        if N:
            md = self._mat_dev
            wp.launch(_k_g2p, N + K, inputs=[self._ctl, p["x"], p["v"], p["C"], p["F"], p["tau"], p["vc"], p["q"],
                                             p["mat"], self._vml, self._gv, org, dx, xlo, xhi, *md, self._bflag, *nb, N,
                                             K, wp.vec3d(*self._origin), f64(self._dx), self._bc, self._bR, self._bh,
                                             self._bv, self._bw, *self._bf32, self._pstate,
                                             int(self.integrator == "implicit")], device=d,
                      block_dim=self._bd.get("g2p", 256))
        wp.launch(_k_end_step, 6 * K + 3 + K + 1, inputs=[self._ctl, self._acc, K, self._fout, wp.vec3d(*self._origin),
                                                          f64(self._dx), self._bc, self._bR, self._bh, self._bv,
                                                          self._bw, *self._bf32, self._vml, int(N == 0), self._prm,
                                                          self._icnt], device=d)

    # ------------------------------------------------------------------ integrator
    IMPLICIT_GRAPH_SUBSTEPS = 2

    def set_integrator(self, name: str = "explicit", method: str | None = None, tangent: str | None = None,
                       tol: float | None = None, cg_tol: float | None = None, max_newton: int | None = None,
                       max_cg: int | None = None) -> None:
        """``"explicit"`` (default: CFL time step on the elastic wave speed plus the material speed) or
        ``"implicit"`` (backward Euler grid update, CFL time step on the material speed only; see the
        implicit section of this module). Implicit options: ``method`` ``"linear"`` (default, one Newton step)
        or ``"newton"``; ``tangent`` ``"plastic"`` (default), ``"secant"`` or ``"elastic"`` stiffness;
        ``tol`` relative Newton residual (Newton method; default 1e-3), ``cg_tol`` relative conjugate
        gradient residual (default 0.01), ``max_newton`` (4), ``max_cg`` (100) iteration caps."""
        if name not in ("explicit", "implicit"):
            raise ValueError("MPM integrator must be 'explicit' or 'implicit'")
        if method is not None:
            if method not in ("linear", "newton"):
                raise ValueError("implicit method must be 'linear' or 'newton'")
            self._iprm_h[5] = 1.0 if method == "newton" else 0.0
        if tangent is not None:
            if tangent not in _TANGENTS:
                raise ValueError(f"implicit tangent must be one of {list(_TANGENTS)}")
            self._iprm_h[4] = float(_TANGENTS[tangent])
        for i, v in ((0, tol), (1, cg_tol), (2, max_newton), (3, max_cg)):
            if v is not None:
                if not v > 0:
                    raise ValueError("implicit solver tolerances and iteration caps must be > 0")
                self._iprm_h[i] = float(v)
        self.integrator = name
        self._prm_h[_P_CMAX] = self._cmax if name == "explicit" else 0.0
        self._upload_prm()
        if name == "implicit":
            self._alloc_implicit()
            self._imp["iprm"].assign(self._iprm_h)
        self._graph = None
        self._n_est = None

    @property
    def implicit_options(self) -> dict:
        q = self._iprm_h
        return {"method": "newton" if q[5] else "linear", "tangent": {v: k for k, v in _TANGENTS.items()}[int(q[4])],
                "tol": float(q[0]), "cg_tol": float(q[1]), "max_newton": int(q[2]), "max_cg": int(q[3])}

    def _alloc_implicit(self):
        d = self._dev
        gshape = (self._nzp, self._nyp, self._nxp)
        if self._imp is None:
            v3 = lambda: wp.zeros(gshape, dtype=wp.vec3, device=d)  # noqa: E731
            self._imp = {"g0": v3(), "cinfo": wp.zeros(gshape, dtype=int, device=d), "cn": v3(), "cvb": v3(),
                         "gres": v3(), "cr": v3(), "cp": v3(), "cx": v3(), "cAp": v3(), "cAu": v3(),
                         "cd": wp.zeros(gshape, dtype=float, device=d),
                         "red": wp.zeros(4 * LANES, dtype=float, device=d), "isc": wp.zeros(20, dtype=float, device=d),
                         "iprm": wp.array(self._iprm_h, dtype=float, device=d),
                         "newton_cond": wp.zeros(1, dtype=int, device=d), "cg_cond": wp.zeros(1, dtype=int, device=d),
                         "istat": wp.zeros(4, dtype=int, device=d)}

    def implicit_stats(self, reset: bool = True) -> dict:
        """Implicit solver statistics since the last reset: steps, Newton and conjugate gradient iterations,
        relative residuals of the Newton iterations of the last step."""
        if self._imp is None:
            return {"steps": 0, "newton_iterations": 0, "cg_iterations": 0}
        st = self._imp["istat"].numpy()
        if reset:
            self._imp["istat"].zero_()
        n = max(int(st[2]), 1)
        return {"steps": int(st[2]), "newton_iterations": int(st[0]), "cg_iterations": int(st[1]),
                "newton_per_step": float(st[0]) / n, "cg_per_step": float(st[1]) / n,
                "last_residuals": self._imp["isc"].numpy()[4:20].tolist()}

    def _launch_implicit_grid(self, sort: bool, first: bool):
        """Implicit sub-step after the compaction: explicit predictor, constraints, Krylov (Newton) solve,
        constraint forces and friction (G2P and the end of the step are shared with the explicit update)."""
        p, d, N, K = self._p, self._dev, self._N, self._K
        I = self._imp
        org = wp.vec3(*self._origin)
        dx = float(self._dx)
        xlo = wp.vec3(*(self._lo - self._dx))
        xhi = wp.vec3(*(self._hi + self._dx))
        T = self._igrid_threads
        grid = (self._blist, self._icnt, self._nbx, self._nby, T)
        md = self._mat_dev
        use_seg = int(not self.deterministic)
        sp = (self._nxp, self._nyp, self._seg_steps, use_seg)
        newton = bool(self._iprm_h[5])
        box = (*self._bf32,)
        if N:
            k = _k_p2g_atomic if self.deterministic else _k_p2g
            wp.launch(k, N, inputs=[self._ctl, self._perm, p["x"], p["v"], p["C"], p["tau"], p["mass"], p["vol0"],
                                    self._ga, org, dx, xlo, xhi, self._nxp, self._nyp, self._seg_steps], device=d)
        wp.launch(_ki_init, T, inputs=[self._ctl, self._prm, self._ga, self._gv, I["g0"], I["cinfo"], I["cn"], I["cvb"],
                                       I["cd"], I["cp"], *grid, dx, self._ilo, self._ihi, self._wall_type, *box,
                                       self._btype, self._bpad, K], device=d)
        if N:
            wp.launch(_ki_diag, N, inputs=[self._ctl, p["x"], p["mat"], p["vol0"], self._pstate, I["cd"], org, dx,
                                           I["iprm"], md[1], md[2]], device=d)

        def kp():  # ga = K cp
            if N:
                wp.launch(_ki_kp, N, inputs=[self._ctl, self._perm, p["x"], p["mat"], p["vol0"], self._pstate, I["cp"],
                                             self._ga, org, dx, *sp, I["iprm"], md[1], md[2]], device=d)

        def residual_check(final=0):
            if final == 0:
                if newton:
                    if N:
                        wp.launch(_ki_force, N, inputs=[self._ctl, self._perm, p["x"], p["F"], p["tau"], p["mat"],
                                                        p["vol0"], self._gv, self._ga, org, dx, *sp, md[1], md[2]],
                                  device=d)
                else:
                    kp()  # K v_init (cp holds v_init)
                wp.launch(_ki_residual, T, inputs=[self._ctl, self._prm, self._ga, self._gv, I["g0"], I["cinfo"], I["cn"],
                                                   I["gres"], I["cr"], I["red"], *grid, 0.0 if newton else 1.0],
                          device=d)
            wp.launch(_ki_check, 1, inputs=[self._ctl, I["red"], I["isc"], I["iprm"], I["newton_cond"], I["cg_cond"],
                                            I["istat"], final], device=d)

        def cg_body():
            kp()
            wp.launch(_ki_cg_a, T, inputs=[self._ctl, self._ga, self._gv, I["cinfo"], I["cn"], I["cp"], I["cAp"], I["cAu"],
                                           I["red"], I["isc"], *grid], device=d)
            wp.launch(_ki_cg_b, T, inputs=[self._ctl, self._gv, I["cp"], I["cAp"], I["cAu"], I["cx"], I["cr"], I["gres"],
                                           I["cd"], I["red"], I["isc"], *grid], device=d)
            wp.launch(_ki_cg_c, T, inputs=[self._ctl, self._gv, I["cp"], I["cr"], I["cd"], I["red"], I["isc"], I["iprm"],
                                           I["cg_cond"], I["istat"], *grid], device=d)

        def newton_body():
            wp.launch(_ki_cg_init, T, inputs=[self._ctl, I["cr"], I["cd"], I["cp"], I["cx"], self._gv, I["red"], *grid],
                      device=d)
            wp.capture_while(I["cg_cond"], cg_body)
            wp.launch(_ki_update, T, inputs=[self._ctl, self._gv, I["cx"], I["red"], *grid], device=d)
            residual_check(final=0 if newton else 1)  # linear method: one solve, the residual was updated in CG

        residual_check()
        wp.capture_while(I["newton_cond"], newton_body)
        wp.launch(_ki_finish, T, inputs=[self._ctl, self._gv, I["gres"], I["cinfo"], I["cn"], I["cvb"], *grid, dx,
                                         self._ilo, self._ihi, self._wall_type, self._wall_fric, *box, self._bfric,
                                         self._btype, self._bpad, K, self._acc], device=d)

    def _launch_explicit_grid(self):
        p, d, N, K = self._p, self._dev, self._N, self._K
        org = wp.vec3(*self._origin)
        dx = float(self._dx)
        xlo = wp.vec3(*(self._lo - self._dx))
        xhi = wp.vec3(*(self._hi + self._dx))
        nb = (self._nbx, self._nby)
        if N:
            k = _k_p2g_atomic if self.deterministic else _k_p2g
            wp.launch(k, N, inputs=[self._ctl, self._perm, p["x"], p["v"], p["C"], p["tau"], p["mass"], p["vol0"],
                                    self._ga, org, dx, xlo, xhi, self._nxp, self._nyp, self._seg_steps], device=d,
                      block_dim=self._bd.get("p2g", 256))
        wp.launch(_k_grid, self._grid_threads,
                  inputs=[self._ctl, self._prm, self._ga, self._gv, self._blist, self._icnt, *nb, self._grid_threads,
                          dx, self._ilo, self._ihi, self._wall_type, self._wall_fric, *self._bf32, self._bfric,
                          self._btype, self._bpad, K, self._acc], device=d, block_dim=self._bd.get("grid", 256))

    def _get_graph(self):
        key = (self._N, self._K, len(self._materials), self.integrator)
        if self._graph is None or self._graph_key != key:
            if not self._materials:
                return None
            implicit = self.integrator == "implicit"
            with wp.ScopedCapture(device=self._dev, force_module_load=True) as cap:
                for i in range(self.IMPLICIT_GRAPH_SUBSTEPS if implicit else self.GRAPH_SUBSTEPS):
                    if implicit:  # particles move up to cfl dx per step: sort every step
                        self._launch_substep(sort=True, first=(i == 0))
                        continue
                    # the first sub-step of every replay computes its dt (the others get it from the end of the
                    # previous one) and sorts (also flags the active blocks from the current positions, which
                    # the host may have changed between calls)
                    self._launch_substep(sort=(i == 0) or (self._sort_every > 0 and i % self._sort_every == 0),
                                         first=(i == 0))
            self._graph, self._graph_key = cap.graph, key
        return self._graph

    def suggest_dt(self, cfl) -> float:
        self._before_step()
        self._read_ctl()
        vb = max(self._vmax, self._prm_h[_P_VBOX])
        if self._steps == 0 and self._N:
            vb = max(vb, float(np.sqrt((self._p["v"].numpy().astype(np.float64) ** 2).sum(1).max())))
        return float(cfl) * self._dx / (self._prm_h[_P_CMAX] + vb + 1e-12)

    def step(self, dt) -> None:
        dt = float(dt)
        if not dt > 0:
            raise ValueError("MPM: dt must be > 0")
        self._check()
        self._before_step()
        t0 = _time.perf_counter()
        wp.launch(_k_set_fixed, 1, inputs=[self._ctl, f64(dt)], device=self._dev)
        if self.integrator == "implicit":
            self._alloc_implicit()
        self._launch_substep(sort=True)
        self._ctl_dirty = True  # clocks are read back lazily (no host round trip per step)
        self.timings = (0.0, 0.0, _time.perf_counter() - t0, 0.0)

    def advance(self, T, cfl, max_dt) -> int:
        T = float(T)
        self._check()
        self._before_step()
        t0 = _time.perf_counter()
        if self._prm_h[_P_CFL] != cfl or self._prm_h[_P_MAXDT] != max_dt:
            self._prm_h[_P_CFL], self._prm_h[_P_MAXDT] = float(cfl), float(max_dt)
            self._upload_prm()
        self._refresh()
        first = self._steps == 0 and self._N
        if first:
            vm = float((self._p["v"].numpy().astype(np.float64) ** 2).sum(1).max())
        else:
            vm = self._vmax ** 2
        wp.launch(_k_begin_advance, 1, inputs=[self._ctl, f64(T), f64(vm), int(bool(first))], device=self._dev)
        if self.integrator == "implicit":
            self._alloc_implicit()
        graph = self._get_graph() if self._N else None
        S = self.IMPLICIT_GRAPH_SUBSTEPS if self.integrator == "implicit" else self.GRAPH_SUBSTEPS
        if self._n_est is None:
            vb = max(math.sqrt(max(vm, 0.0)), self._prm_h[_P_VBOX])
            dt = min(cfl * self._dx / (self._prm_h[_P_CMAX] + vb + 1e-12), max_dt)
            self._n_est = max(1, int(math.ceil(T / dt)))
        n_launch = max(1, int(math.ceil((self._n_est + 1) / S)))
        while True:
            if graph is not None:
                for _ in range(n_launch):
                    wp.capture_launch(graph)
            else:
                for _ in range(n_launch * S):
                    self._launch_substep(sort=True, first=True)
            h = self._read_ctl()
            if h[_C_ACTIVE] == 0.0:
                break
            done = int(round(h[_C_NSUB]))
            rem_frac = max(0.0, 1.0 - h[_C_T] / T)
            n_launch = max(1, int(math.ceil((done * rem_frac / max(1.0 - rem_frac, 1e-3) + 1) / S)))
        n = int(round(h[_C_NSUB]))
        self._n_est = n
        self.timings = (0.0, 0.0, _time.perf_counter() - t0, 0.0)
        return n

    def synchronize(self) -> None:
        """Wait for the launched work (optional engine method, see :mod:`src.native.engine_api`)."""
        wp.synchronize_device(self._dev)

    def reset_force_accumulators(self) -> None:
        self._refresh()
        wp.launch(_k_reset_acc, 1, inputs=[self._ctl, self._fout, 6 * self._K + 3], device=self._dev)
        self._acc_time = 0.0
        if getattr(self, "_ctl_h", None) is not None:
            self._ctl_h[_C_ACC] = 0.0

    # ------------------------------------------------------------------ state
    @property
    def num_particles(self) -> int:
        return self._N

    @property
    def time(self) -> float:
        self._refresh()
        return self._time

    @property
    def steps(self) -> int:
        self._refresh()
        return self._steps

    @property
    def acc_time(self) -> float:
        self._refresh()
        return self._acc_time

    @property
    def dx(self) -> float:
        return self._dx

    @property
    def grid_shape(self):
        return (self._nx, self._ny, self._nz)

    @property
    def origin(self):
        return tuple(float(a) for a in self._origin)

    @property
    def lo(self):
        return tuple(float(a) for a in self._lo)

    @property
    def hi(self):
        return tuple(float(a) for a in self._hi)

    @property
    def vmax(self) -> float:
        self._refresh()
        return self._vmax

    def wave_speed(self, mat) -> float:
        return self._materials[int(mat)].wave_speed

    def alpha(self, mat) -> float:
        return self._materials[int(mat)].alpha

    def x(self):
        return self._mirror("x")

    def v(self):
        return self._mirror("v")

    def C(self):
        return self._mirror("C")

    def F(self):
        return self._mirror("F")

    def tau(self):
        return self._mirror("tau")

    def vc(self):
        return self._mirror("vc")

    def q(self):
        return self._mirror("q")

    def mass(self):
        return self._mirror("mass")

    def vol0(self):
        return self._mirror("vol0")

    def mat(self):
        return self._mirror("mat")

    def grid(self):
        g = getattr(self, "_grid_mirror", None)
        if g is None:
            nx, ny, nz = self._nx, self._ny, self._nz
            gv = self._gv.numpy()
            if self._sparse:  # nodes outside the blocks of the last sub-step hold older values: zero them
                n = int(self._icnt.numpy()[1])
                act = np.zeros(self._NB, bool)
                act[self._blist.numpy()[:n]] = True
                act = act.reshape(self._nbz, self._nby, self._nbx)
                act = np.repeat(np.repeat(np.repeat(act, BS, 0), BS, 1), BS, 2)
                gv = np.where(act[..., None], gv, 0.0).astype(np.float32)
            g = np.ascontiguousarray(gv[:nz, :ny, :nx])
            self._grid_mirror = g
        return g

    def _forces(self):
        K = self._K
        S = 6 * K + 3
        f = self._fout.numpy()
        last, imp = f[:S], f[S:]
        return K, last, imp

    def collider_force_last(self):
        K, last, _ = self._forces()
        return np.array([last[6 * c:6 * c + 3] for c in range(K)]).reshape(K, 3)

    def collider_torque_last(self):
        K, last, _ = self._forces()
        return np.array([last[6 * c + 3:6 * c + 6] for c in range(K)]).reshape(K, 3)

    def collider_impulse(self):
        K, _, imp = self._forces()
        return np.array([imp[6 * c:6 * c + 3] for c in range(K)]).reshape(K, 3)

    def collider_angular_impulse(self):
        K, _, imp = self._forces()
        return np.array([imp[6 * c + 3:6 * c + 6] for c in range(K)]).reshape(K, 3)

    def wall_force_last(self):
        K, last, _ = self._forces()
        return tuple(float(a) for a in last[6 * K:6 * K + 3])

    def wall_impulse(self):
        K, _, imp = self._forces()
        return tuple(float(a) for a in imp[6 * K:6 * K + 3])


__all__ = ["WarpMPMSolver", "available", "device_name"]
