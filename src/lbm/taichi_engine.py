"""Taichi engine of the free-surface D3Q19 LBM (GPU: Metal on Apple Silicon, Vulkan, CUDA; also CPU).

Drop-in engine for :class:`src.lbm.LBMSimulation` (interface: :class:`src.native.engine_api.LBMEngine`),
a float32 port of the C++ engine ``cpp/src/lbm.cpp`` with the same physics and the same order of
operations in every step: voxelisation of the moving obstacles with the displacement pool (covered
liquid to the pool, uncovered cells re-initialised from their liquid neighbours with mass from the
pool), periodic ghost sync, pull streaming with half-way bounce-back, moving-wall term and
Galilean-invariant momentum-exchange forces, gas reconstruction with the hydrostatic surface pressure,
interface mass exchange (Thuerey's neighbour classes), degenerate interface reset, TRT / BGK with
Smagorinsky and Guo forcing, |u| clamp, the mass-tracking cell conversion with excess-mass
redistribution, droplets (single cells and small fragments) as ballistic particles, and the pool spread
over the interface.

Implementation notes:

* One Taichi kernel per lattice step (each phase is a top-level loop, executed in order with a
  device-wide barrier in between), specialised at compile time on (obstacles, periodic axes, free
  surface, pool). ``step(n)`` launches without waiting for the device (a wait costs 0.5 to 1 ms on
  Vulkan, also an upload). Obstacles are uploaded when set and, while they move, every ``CHUNK``
  steps (host float64 poses, advanced by the C++ sequence of float64 additions); in between the device
  advances its float32 copy. Scalar bookkeeping (pool, mass counters, force accumulators) lives on
  the device in float32 and is read on demand.
* Float32 throughout. ``f`` is stored shifted by the weights as in the C++ engine and the density
  enters the equilibrium as ``rho - 1`` summed from the shifted populations (``1 + small`` in float32
  would lose 1e-7 per cell and step). Sums over cells (forces, pool terms, counts) are binned float32
  atomics with a two-level reduction; force impulses are accumulated in two float32 levels (flushed
  every 64 steps) and returned as float64. ``total_mass`` sums ``rho - 1`` per cell group in float32
  and the groups in float64. The pool is a float32 scalar (the C++ engine keeps it in double).
* Ties: a cell centre exactly on an obstacle face is decided by double rounding in the C++ engine.
  For a box axis along a world axis the host evaluates the same double expression and the kernel uses
  that table (one per step of the chunk for a box translating along the axis), so such ties come out
  as in the C++ engine; an axis of a turning box is tested in float32.
* Phases that are serial loops over a list in the C++ engine run in parallel with atomics: excess
  mass of converted cells (interface neighbours: atomic mass adds; fluid neighbours: the density
  increments are summed first and applied once, which equals the C++ sequence of rescalings), new
  droplets (atomic append), droplet advance (parallel, landings applied afterwards in a short serial
  loop in landing order). The order of ``drops()`` therefore differs from the C++ engine, and
  results are reproducible only to round-off.
* Droplet buffer: at most ``DROP_CAPACITY`` droplets in flight; a droplet beyond that goes to the
  pool (and ``mass_lost``) instead, so mass stays conserved.
* Metal compatibility: no float64 and no 64-bit integers in kernels, only 32-bit atomics (float
  add, int add / or / and), cell flags stored as int32 (8-bit atomics do not exist on Metal),
  ndarray arguments only, 15 buffers per kernel (Metal allows 31).

Taichi initialisation: see :func:`src.mpm.taichi_engine.ensure_taichi` (initialise once, reuse an
existing initialisation, never re-initialise).
"""

import math
import time

import numpy as np

from ..mpm.taichi_engine import Boxes, available, box_funcs, device_name, ensure_taichi, set_arch, ti  # noqa: F401

Q = 19
CX = [0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0]
CY = [0, 0, 0, 1, -1, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 1, -1]
CZ = [0, 0, 0, 0, 0, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0, -1, 1, -1, 1]
W0, WS, WD = 1.0 / 3.0, 1.0 / 18.0, 1.0 / 36.0
WQ = [W0] + [WS] * 6 + [WD] * 12
OPP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17]

FLUID, INTERFACE, GAS, SOLID, MOVING, NO_FLUID_NB, NO_GAS_NB = 1, 2, 4, 8, 16, 32, 64
T_TO_FLUID, T_TO_GAS, T_NEW_IF, T_FLUID_TO_IF, T_DROP = 1, 2, 4, 8, 16
KAPPA, KAPPA_L = 1e-3, 0.1
FRAG_NB = 3  # droplet fragments: at most this many interface neighbours (a sheet has more)

NBINS = 1024
DROP_CAPACITY = 1 << 16
CHUNK = 64  # moving obstacles: host poses re-uploaded every this many steps (the device integrates in float32)
# scalar columns of the bin array (after the 6 (K + 1) force / torque columns)
SC_CLAMP, SC_INJ, SC_COV, SC_COVABS, SC_UNCOV, SC_LOST, SC_DROP, SC_BURIED, SC_NIF, SC_MFL = range(10)
NSC = 10
# persistent device scalars (scal array); the reduction target starts at TOT
S_POOL, S_LOST, S_OBST, S_SPREAD, S_INJ, S_DROPPED, S_MODE, S_SHARE, S_SCALE, S_LVL = range(10)
TOT = 16
# integer counters (icnt array)
I_ND, I_NDOUT, I_NLAND, I_CLAMP = range(4)
# voxelisation tags (vtag array): bits 0-15 stamp + 1, bit 16 uncovered, bits 17-23 decided flag
V_UNC = 1 << 16
LVL_FLUSH = 64

_K: dict = {}


def _kernels() -> dict:
    if _K:
        return _K
    f32, i32 = ti.f32, ti.i32
    vec3, ivec3 = ti.math.vec3, ti.math.ivec3
    mat3 = ti.math.mat3
    vec6 = ti.types.vector(6, f32)
    vec19 = ti.types.vector(19, f32)
    F4 = ti.types.ndarray(dtype=f32, ndim=4)
    F3 = ti.types.ndarray(dtype=f32, ndim=3)
    I3 = ti.types.ndarray(dtype=i32, ndim=3)
    I4 = ti.types.ndarray(dtype=i32, ndim=4)
    F2 = ti.types.ndarray(dtype=f32, ndim=2)
    I2 = ti.types.ndarray(dtype=i32, ndim=2)
    F1 = ti.types.ndarray(dtype=f32, ndim=1)
    I1 = ti.types.ndarray(dtype=i32, ndim=1)

    # ------------------------------------------------------------------ helpers
    @ti.func
    def equilibrium_dr(dr, ux, uy, uz):
        """shifted equilibrium f_eq - w for the density 1 + dr (dr passed separately: rho - 1 of a
        float32 density near 1 would lose 1e-7 per cell and step, which breaks mass conservation)"""
        r = 1.0 + dr
        usq = 1.5 * (ux * ux + uy * uy + uz * uz)
        feq = vec19(0.0)
        so = 0.0
        for i in ti.static(range(1, Q, 2)):
            cu = CX[i] * ux + CY[i] * uy + CZ[i] * uz
            sym = WQ[i] * dr + WQ[i] * r * (4.5 * cu * cu - usq)
            anti = WQ[i] * r * 3.0 * cu
            feq[i] = sym + anti
            feq[i + 1] = sym - anti
            so += feq[i] + feq[i + 1]
        # rest population from the exact density: sum(feq) = dr up to one rounding (analytically equal to
        # W0 dr - W0 r usq; float32 round-off of the moving populations would otherwise bias the mass)
        feq[0] = dr - so
        return feq

    @ti.func
    def equilibrium(r, ux, uy, uz):
        return equilibrium_dr(r - 1.0, ux, uy, uz)

    @ti.func
    def cdir(i):
        """lattice direction i (1..18) without a table (same order as CX, CY, CZ), for dynamic loops"""
        sg = 1 if i % 2 == 1 else -1
        c = ivec3(0)
        if i <= 6:
            a = (i - 1) // 2
            if a == 0:
                c[0] = sg
            elif a == 1:
                c[1] = sg
            else:
                c[2] = sg
        else:
            p = (i - 7) // 2
            if p == 0:
                c = ivec3(sg, sg, 0)
            elif p == 1:
                c = ivec3(sg, 0, sg)
            elif p == 2:
                c = ivec3(0, sg, sg)
            elif p == 3:
                c = ivec3(sg, -sg, 0)
            elif p == 4:
                c = ivec3(sg, 0, -sg)
            else:
                c = ivec3(0, sg, -sg)
        return c

    @ti.func
    def nbr(x, y, z, i, per, nx, ny, nz):
        c = cdir(i)
        return wrap(x + c[0], y + c[1], z + c[2], per, nx, ny, nz)

    @ti.func
    def wrap(x, y, z, per, nx, ny, nz):
        r = ivec3(x, y, z)
        if per[0] != 0:
            if r[0] == 0:
                r[0] = nx
            elif r[0] == nx + 1:
                r[0] = 1
        if per[1] != 0:
            if r[1] == 0:
                r[1] = ny
            elif r[1] == ny + 1:
                r[1] = 1
        if per[2] != 0:
            if r[2] == 0:
                r[2] = nz
            elif r[2] == nz + 1:
                r[2] = 1
        return r

    @ti.func
    def box(obs: ti.template(), k):
        cen = vec3(obs[k, 0], obs[k, 1], obs[k, 2])
        R = mat3(obs[k, 3], obs[k, 4], obs[k, 5], obs[k, 6], obs[k, 7], obs[k, 8], obs[k, 9], obs[k, 10], obs[k, 11])
        h = vec3(obs[k, 12], obs[k, 13], obs[k, 14])
        return cen, R, h

    @ti.func
    def box_vel(obs: ti.template(), k, r):
        """velocity (lattice units) at r relative to the box centre (cells)"""
        return vec3(obs[k, 15], obs[k, 16], obs[k, 17]) + vec3(obs[k, 18], obs[k, 19], obs[k, 20]).cross(r)

    @ti.func
    def status(fl):
        s = 0
        if (fl & NO_FLUID_NB) != 0 and (fl & NO_GAS_NB) == 0:
            s = 1
        elif (fl & NO_GAS_NB) != 0 and (fl & NO_FLUID_NB) == 0:
            s = 2
        return s

    @ti.func
    def add_to_fluid_cell(f: ti.template(), MPR: ti.template(), z, y, x, dm):
        r = MPR[2, z, y, x]
        s = 1.0 + dm / r
        for i in ti.static(range(Q)):
            f[i, z, y, x] = (f[i, z, y, x] + WQ[i]) * s - WQ[i]
        MPR[2, z, y, x] = r * s
        MPR[0, z, y, x] = r * s

    @ti.func
    def flush6(acc: ti.template(), b, slot, a):
        for c in ti.static(range(6)):
            if a[c] != 0.0:
                ti.atomic_add(acc[b, 6 * slot + c], a[c])

    @ti.func
    def copy_cell(f: ti.template(), FL: ti.template(), MPR: ti.template(), u: ti.template(), dz, dy, dx_, sz, sy, sx):
        for i in ti.static(range(Q)):
            f[i, dz, dy, dx_] = f[i, sz, sy, sx]
        FL[0, dz, dy, dx_] = FL[0, sz, sy, sx]
        MPR[0, dz, dy, dx_] = MPR[0, sz, sy, sx]
        MPR[1, dz, dy, dx_] = MPR[1, sz, sy, sx]
        MPR[2, dz, dy, dx_] = MPR[2, sz, sy, sx]
        for a in ti.static(range(3)):
            u[a, dz, dy, dx_] = u[a, sz, sy, sx]
        FL[3, dz, dy, dx_] = FL[3, sz, sy, sx]

    @ti.func
    def sync_ghosts(f: ti.template(), FL: ti.template(), MPR: ti.template(), u: ti.template(), per):
        NX, NY, NZ = FL.shape[3], FL.shape[2], FL.shape[1]
        nx, ny, nz = NX - 2, NY - 2, NZ - 2
        for z, y in ti.ndrange(NZ, NY):
            if per[0] != 0:
                copy_cell(f, FL, MPR, u, z, y, 0, z, y, nx)
                copy_cell(f, FL, MPR, u, z, y, nx + 1, z, y, 1)
        for z, x in ti.ndrange(NZ, NX):
            if per[1] != 0:
                copy_cell(f, FL, MPR, u, z, 0, x, z, ny, x)
                copy_cell(f, FL, MPR, u, z, ny + 1, x, z, 1, x)
        for y, x in ti.ndrange(NY, NX):
            if per[2] != 0:
                copy_cell(f, FL, MPR, u, 0, y, x, nz, y, x)
                copy_cell(f, FL, MPR, u, nz + 1, y, x, 1, y, x)

    # ------------------------------------------------------------------ phases
    @ti.func
    def voxelize(f: ti.template(), FL: ti.template(), MPR: ti.template(), u: ti.template(), SC: ti.template(), obs: ti.template(), acc: ti.template(), K, per, rlo, rhi, fs_on: ti.template()):
        NX, NY, NZ = FL.shape[3], FL.shape[2], FL.shape[1]
        nx, ny, nz = NX - 2, NY - 2, NZ - 2
        NB = acc.shape[0]
        c0 = 6 * (K + 1)
        # 1) stamp cells whose centre is inside a box (first box wins); newly covered cells give their
        #    liquid to the pool; previously covered cells that are free now are marked uncovered
        for z, y, x in ti.ndrange((rlo[2], rhi[2] + 1), (rlo[1], rhi[1] + 1), (rlo[0], rhi[0] + 1)):
            fl = FL[0, z, y, x]
            if not ((fl & SOLID) != 0 and (fl & MOVING) == 0):
                st = -1
                p = vec3(x - 0.5, y - 0.5, z - 0.5)
                nm = ti.cast(obs[K, 7], i32)
                sstep = ti.cast(obs[K, 6], i32)
                for k in range(K):
                    if st < 0:
                        cen, R, h = box(obs, k)
                        q = R.transpose() @ (p - cen)
                        inside = True
                        for b in ti.static(range(3)):
                            code = ti.cast(obs[k, 25 + b], i32)
                            if code >= 0:  # a box axis along a world axis: exact table (double, as the C++ engine)
                                a = code % 3
                                ia = z
                                if a == 0:
                                    ia = x
                                elif a == 1:
                                    ia = y
                                o = 32 + b * nm
                                if code >= 3:
                                    o = 32 + 3 * nm + (b * CHUNK + sstep) * nm
                                if obs[k, o + ia] == 0.0:
                                    inside = False
                            elif ti.abs(q[b]) > h[b]:
                                inside = False
                        if inside:
                            st = k
                if st >= 0:
                    FL[2, z, y, x] = st + 1
                    if (fl & MOVING) == 0:
                        mcell = 0.0
                        if (fl & FLUID) != 0:
                            mcell = MPR[2, z, y, x]
                        elif (fl & INTERFACE) != 0:
                            mcell = MPR[0, z, y, x]
                        if mcell != 0.0:
                            b = (x + NX * (y + NY * z)) % NB
                            ti.atomic_add(acc[b, c0 + SC_COV], mcell)
                            ti.atomic_add(acc[b, c0 + SC_COVABS], ti.abs(mcell))
                        FL[0, z, y, x] = SOLID | MOVING
                        MPR[0, z, y, x] = 0.0
                        MPR[1, z, y, x] = 0.0
                elif (fl & MOVING) != 0:
                    FL[2, z, y, x] = V_UNC
        # 2) decide uncovered cells: liquid neighbours and no gas -> fluid, no liquid -> gas, else interface
        for z, y, x in ti.ndrange((rlo[2], rhi[2] + 1), (rlo[1], rhi[1] + 1), (rlo[0], rhi[0] + 1)):
            if FL[2, z, y, x] == V_UNC:
                has_liq = False
                has_gas = False
                rs = 0.0
                cnt = 0
                for i in range(1, Q):
                    m = nbr(x, y, z, i, per, nx, ny, nz)
                    g = FL[0, m[2], m[1], m[0]]
                    if (g & (FLUID | INTERFACE)) != 0:
                        has_liq = True
                        rs += MPR[2, m[2], m[1], m[0]]
                        cnt += 1
                    if (g & GAS) != 0:
                        has_gas = True
                d = FLUID
                if ti.static(fs_on):
                    if not has_liq:
                        d = GAS
                    elif has_gas:
                        d = INTERFACE
                SC[0, z, y, x] = rs / cnt if cnt > 0 else 1.0
                FL[2, z, y, x] = V_UNC | (d << 17)
        # 3) a fluid decision next to a cell decided gas becomes a full interface cell
        if ti.static(fs_on):
            for z, y, x in ti.ndrange((rlo[2], rhi[2] + 1), (rlo[1], rhi[1] + 1), (rlo[0], rhi[0] + 1)):
                if FL[2, z, y, x] == (V_UNC | (FLUID << 17)):
                    full = 0
                    for i in range(1, Q):
                        m = nbr(x, y, z, i, per, nx, ny, nz)
                        if FL[2, m[2], m[1], m[0]] == (V_UNC | (GAS << 17)):
                            full = 1
                    FL[1, z, y, x] = full
        # 4) initialise the uncovered cells, update obstacle ids
        for z, y, x in ti.ndrange((rlo[2], rhi[2] + 1), (rlo[1], rhi[1] + 1), (rlo[0], rhi[0] + 1)):
            vt = FL[2, z, y, x]
            if (vt & V_UNC) != 0:
                d = (vt >> 17) & 7
                full = FL[1, z, y, x] != 0
                if full:
                    d = INTERFACE
                r = 1.0
                uw = vec3(0.0)
                if d != GAS:
                    r = SC[0, z, y, x]
                    k = FL[3, z, y, x]
                    if k >= 0 and k < K:
                        cen, R, h = box(obs, k)
                        uw = box_vel(obs, k, vec3(x - 0.5, y - 0.5, z - 0.5) - cen)
                feq = equilibrium(r, uw[0], uw[1], uw[2])
                for i in ti.static(range(Q)):
                    f[i, z, y, x] = feq[i]
                FL[0, z, y, x] = d
                MPR[2, z, y, x] = r
                for a in ti.static(range(3)):
                    u[a, z, y, x] = uw[a]
                if d == FLUID or full:
                    MPR[0, z, y, x] = r
                    MPR[1, z, y, x] = 1.0
                    b = (x + NX * (y + NY * z)) % NB
                    ti.atomic_add(acc[b, c0 + SC_UNCOV], r)
                else:
                    MPR[0, z, y, x] = 0.0
                    MPR[1, z, y, x] = 0.0
                FL[3, z, y, x] = -1
                FL[1, z, y, x] = 0
                SC[0, z, y, x] = 0.0
            if (vt & 0xFFFF) != 0:
                FL[3, z, y, x] = (vt & 0xFFFF) - 1
            FL[2, z, y, x] = 0

    @ti.func
    def stream_collide(fs: ti.template(), fd: ti.template(), FL: ti.template(), MPR: ti.template(), u: ti.template(), obs: ti.template(), acc: ti.template(), K, tau0, cs_term, trt, lam, g, uc, wgrav, shydro, has_obs: ti.template(), fs_on: ti.template()):
        NX, NY, NZ = FL.shape[3], FL.shape[2], FL.shape[1]
        nx, ny, nz = NX - 2, NY - 2, NZ - 2
        NB = acc.shape[0]
        c0 = 6 * (K + 1)
        uc2 = uc * uc
        for z, y, x in ti.ndrange((1, nz + 1), (1, ny + 1), (1, nx + 1)):
            fl = FL[0, z, y, x]
            if (fl & (SOLID | GAS)) == 0:
                b = (x + NX * (y + NY * z)) % NB
                ux0, uy0, uz0 = u[0, z, y, x], u[1, z, y, x], u[2, z, y, x]
                rho0 = MPR[2, z, y, x]
                wall_dm = 0.0
                scorr = False
                sn_d = 0.0
                sn_gn = 0.0
                sn = vec3(0.0)
                if ti.static(fs_on):
                    scorr = shydro != 0 and (fl & INTERFACE) != 0
                if scorr:
                    gp = vec3(0.0)
                    ph0 = MPR[1, z, y, x]
                    for i in range(1, Q):
                        ci = cdir(i)
                        pm = MPR[1, z + ci[2], y + ci[1], x + ci[0]]
                        if (FL[0, z + ci[2], y + ci[1], x + ci[0]] & SOLID) != 0:
                            pm = ph0
                        gp += (WS if i <= 6 else WD) * ti.cast(ci, f32) * pm
                    gl = gp.norm()
                    if gl > 1e-8:
                        sn = -gp / gl
                    else:
                        gg = g.norm()
                        if gg > 0.0:
                            sn = -g / gg
                        else:
                            sn = vec3(0.0, 0.0, 1.0)
                    sn_d = ti.min(ti.max(ph0, 0.0), 1.0) - 0.5
                    sn_gn = g.dot(sn)
                fi = vec19(0.0)
                fi[0] = fs[0, z, y, x]
                a_s = vec6(0.0)   # static walls (slot K)
                a_o = vec6(0.0)   # one moving obstacle
                k_o = -1
                for i in ti.static(range(1, Q)):
                    sx, sy, sz = x - CX[i], y - CY[i], z - CZ[i]
                    fsf = FL[0, sz, sy, sx]
                    if (fsf & SOLID) != 0:
                        fout = fs[OPP[i], z, y, x]
                        fin = fout
                        uw = vec3(0.0)
                        r = vec3(x - 0.5 - 0.5 * CX[i], y - 0.5 - 0.5 * CY[i], z - 0.5 - 0.5 * CZ[i])
                        ko = -1
                        moving = False
                        if ti.static(has_obs):
                            ko = FL[3, sz, sy, sx]
                            moving = (fsf & MOVING) != 0 and ko >= 0 and ko < K
                        if moving:
                            cen, R, h = box(obs, ko)
                            r -= cen
                            uw = box_vel(obs, ko, r)
                            inj = 6.0 * WQ[i] * rho0 * (CX[i] * uw[0] + CY[i] * uw[1] + CZ[i] * uw[2])
                            fin += inj
                            wall_dm += inj
                        fi[i] = fin
                        Fv = -vec3(CX[i], CY[i], CZ[i]) * (fout + fin) + uw * (fin - fout)
                        Tv = r.cross(Fv)
                        a6 = vec6(Fv[0], Fv[1], Fv[2], Tv[0], Tv[1], Tv[2])
                        if moving:
                            if k_o >= 0 and k_o != ko:
                                flush6(acc, b, k_o, a_o)
                                a_o = vec6(0.0)
                            k_o = ko
                            a_o += a6
                        else:
                            a_s += a6
                    else:
                        if ti.static(fs_on):
                            if (fsf & GAS) != 0:
                                cu = CX[i] * ux0 + CY[i] * uy0 + CZ[i] * uz0
                                usq = ux0 * ux0 + uy0 * uy0 + uz0 * uz0
                                rA = 1.0
                                if scorr:
                                    rA = 1.0 + 3.0 * rho0 * sn_gn * (-0.5 * (CX[i] * sn[0] + CY[i] * sn[1] + CZ[i] * sn[2]) - sn_d)
                                fi[i] = 2.0 * WQ[i] * ((rA - 1.0) + rA * (4.5 * cu * cu - 1.5 * usq)) - fs[OPP[i], z, y, x]
                            else:
                                fi[i] = fs[i, sz, sy, sx]
                        else:
                            fi[i] = fs[i, sz, sy, sx]
                flush6(acc, b, K, a_s)
                if k_o >= 0:
                    flush6(acc, b, k_o, a_o)
                # mass exchange of interface cells
                dm = wall_dm
                if ti.static(fs_on):
                    if (fl & INTERFACE) != 0:
                        dm *= MPR[1, z, y, x]
                        wall_dm = dm
                        st_c = status(fl)
                        phn = MPR[1, z, y, x]
                        for i in range(1, Q):
                            ci = cdir(i)
                            mx, my, mz = x + ci[0], y + ci[1], z + ci[2]
                            gfl = FL[0, mz, my, mx]
                            if (gfl & (FLUID | INTERFACE)) != 0:
                                io = i + 1 if i % 2 == 1 else i - 1
                                fin = fs[io, mz, my, mx]
                                fout = fs[i, z, y, x]
                                if (gfl & FLUID) != 0:
                                    dm += fin - fout
                                else:
                                    st_n = status(gfl)
                                    se = fin - fout
                                    if st_c != st_n:
                                        if st_c == 0:
                                            se = fin if st_n == 1 else -fout
                                        elif st_c == 1:
                                            se = -fout
                                        else:
                                            se = fin
                                    dm += se * 0.5 * (phn + MPR[1, mz, my, mx])
                # moments
                dr = 0.0
                j = vec3(0.0)
                for i in ti.static(range(Q)):
                    dr += fi[i]
                    j += vec3(CX[i], CY[i], CZ[i]) * fi[i]
                rh = 1.0 + dr
                degenerate = False
                if ti.static(fs_on):
                    degenerate = (fl & INTERFACE) != 0 and (rh < 0.5 or rh > 1.5)
                if degenerate:
                    r0 = ti.max(rh, 1e-3)
                    rc = ti.min(ti.max(rh, 0.5), 1.5)
                    vv = j / r0
                    v2 = vv.dot(vv)
                    if v2 > uc2:
                        vv *= uc / ti.sqrt(v2)
                    fi = equilibrium(rc, vv[0], vv[1], vv[2])
                    rh = rc
                    dr = rc - 1.0
                    j = rc * vv
                if rh < 1e-3:
                    rh = 1e-3
                    dr = rh - 1.0
                if wall_dm != 0.0:
                    ti.atomic_add(acc[b, c0 + SC_INJ], wall_dm)
                mg = rh
                if ti.static(fs_on):
                    if (fl & INTERFACE) != 0 and (wgrav != 0 or (shydro != 0 and (fl & NO_GAS_NB) != 0)):
                        mg = rh * MPR[1, z, y, x]
                Fb = mg * g
                uu = (j + 0.5 * Fb) / rh
                usq = uu.dot(uu)
                if usq > uc2:
                    uu *= uc / ti.sqrt(usq)
                    usq = uc2
                    ti.atomic_add(acc[b, c0 + SC_CLAMP], 1.0)
                feq = equilibrium_dr(dr, uu[0], uu[1], uu[2])
                tau = tau0
                if cs_term > 0.0:
                    pxx, pyy, pzz, pxy, pxz, pyz = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
                    for i in ti.static(range(1, Q)):
                        d = fi[i] - feq[i]
                        pxx += CX[i] * CX[i] * d
                        pyy += CY[i] * CY[i] * d
                        pzz += CZ[i] * CZ[i] * d
                        pxy += CX[i] * CY[i] * d
                        pxz += CX[i] * CZ[i] * d
                        pyz += CY[i] * CZ[i] * d
                    Qn = ti.sqrt(pxx * pxx + pyy * pyy + pzz * pzz + 2.0 * (pxy * pxy + pxz * pxz + pyz * pyz))
                    tau = 0.5 * (tau0 + ti.sqrt(tau0 * tau0 + cs_term * Qn / rh))
                wp = 1.0 / tau
                wm = wp
                if trt != 0:
                    wm = 1.0 / (0.5 + lam / (tau - 0.5))
                uF = uu.dot(Fb)
                so = 0.0
                for i in ti.static(range(1, Q, 2)):
                    o = i + 1
                    cu = CX[i] * uu[0] + CY[i] * uu[1] + CZ[i] * uu[2]
                    cF = CX[i] * Fb[0] + CY[i] * Fb[1] + CZ[i] * Fb[2]
                    fp = 0.5 * (fi[i] + fi[o])
                    fm = 0.5 * (fi[i] - fi[o])
                    ep = 0.5 * (feq[i] + feq[o])
                    em = 0.5 * (feq[i] - feq[o])
                    Sp = (1.0 - 0.5 * wp) * WQ[i] * (-3.0 * uF + 9.0 * cu * cF)
                    Sm = (1.0 - 0.5 * wm) * WQ[i] * 3.0 * cF
                    cp = -wp * (fp - ep) + Sp
                    cm = -wm * (fm - em) + Sm
                    va = fi[i] + cp + cm
                    vb = fi[o] + cp - cm
                    fd[i, z, y, x] = va
                    fd[o, z, y, x] = vb
                    so += va + vb
                # rest population from the exact density sum: the collision (and the mass-neutral Guo
                # term) conserves sum(f) = dr up to one rounding per cell and step
                fd[0, z, y, x] = dr - so
                MPR[2, z, y, x] = rh
                for a in ti.static(range(3)):
                    u[a, z, y, x] = uu[a]
                if (fl & FLUID) != 0:
                    MPR[0, z, y, x] = rh
                else:
                    MPR[0, z, y, x] += dm

    @ti.func
    def surface_update(f: ti.template(), FL: ti.template(), MPR: ti.template(), u: ti.template(), SC: ti.template(), acc: ti.template(), dA: ti.template(), icnt: ti.template(), K, per, g):
        NX, NY, NZ = FL.shape[3], FL.shape[2], FL.shape[1]
        nx, ny, nz = NX - 2, NY - 2, NZ - 2
        NB = acc.shape[0]
        c0 = 6 * (K + 1)
        cap = dA.shape[0]
        # lattice direction along gravity (its largest component; 0: no gravity): 1 / 2 +x / -x, 3 / 4 y, 5 / 6 z
        down = 0
        if ti.abs(g[0]) >= ti.abs(g[1]) and ti.abs(g[0]) >= ti.abs(g[2]):
            if g[0] != 0.0:
                down = 2 if g[0] < 0.0 else 1
        elif ti.abs(g[1]) >= ti.abs(g[2]):
            down = 4 if g[1] < 0.0 else 3
        else:
            down = 6 if g[2] < 0.0 else 5
        # 1) interface cells that fill or empty
        for z, y, x in ti.ndrange((1, nz + 1), (1, ny + 1), (1, nx + 1)):
            t = 0
            fl = FL[0, z, y, x]
            if (fl & INTERFACE) != 0:
                r = MPR[2, z, y, x]
                ms = MPR[0, z, y, x]
                hf = False
                hg = False
                ni = 0
                ha = False
                for i in range(1, Q):
                    m = nbr(x, y, z, i, per, nx, ny, nz)
                    gfl = FL[0, m[2], m[1], m[0]]
                    hf = hf or (gfl & FLUID) != 0
                    hg = hg or (gfl & GAS) != 0
                    if (gfl & INTERFACE) != 0:
                        ni += 1
                    ha = ha or (gfl & (INTERFACE | NO_FLUID_NB)) == INTERFACE  # interface neighbour attached to the liquid
                # droplet (C++ engine, surface_update): a single cell without liquid neighbours, or a cell
                # of a fragment of a few interface cells that touch only each other (no liquid cell within
                # two cells, at most FRAG_NB interface neighbours) with gas below it; it cannot move in the
                # cell scheme. Tested before filling.
                frag = False
                if not hf and ni > 0 and ni <= FRAG_NB and not ha and down != 0:
                    m = nbr(x, y, z, down, per, nx, ny, nz)
                    frag = (FL[0, m[2], m[1], m[0]] & GAS) != 0
                if not hf and (ni == 0 or frag):
                    t = T_TO_GAS | T_DROP
                elif ms > (1.0 + KAPPA) * r or (ms >= (1.0 - KAPPA_L) * r and not hg):
                    t = T_TO_FLUID
                elif ms < -KAPPA * r or (ms <= KAPPA_L * r and not hf):
                    t = T_TO_GAS
            FL[1, z, y, x] = t
        # 2) filled cells: gas neighbours become interface, emptying neighbours are kept
        for z, y, x in ti.ndrange((1, nz + 1), (1, ny + 1), (1, nx + 1)):
            if (FL[1, z, y, x] & T_TO_FLUID) != 0:
                for i in range(1, Q):
                    m = nbr(x, y, z, i, per, nx, ny, nz)
                    gfl = FL[0, m[2], m[1], m[0]]
                    if (gfl & GAS) != 0:
                        ti.atomic_or(FL[1, m[2], m[1], m[0]], T_NEW_IF)
                    elif (gfl & INTERFACE) != 0:
                        ti.atomic_and(FL[1, m[2], m[1], m[0]], ~T_TO_GAS)
        # 3) new interface cells from the average of their liquid neighbours
        for z, y, x in ti.ndrange((1, nz + 1), (1, ny + 1), (1, nx + 1)):
            if (FL[1, z, y, x] & T_NEW_IF) != 0:
                rs = 0.0
                us = vec3(0.0)
                cnt = 0
                for i in range(1, Q):
                    m = nbr(x, y, z, i, per, nx, ny, nz)
                    if (FL[0, m[2], m[1], m[0]] & (FLUID | INTERFACE)) != 0 and (FL[1, m[2], m[1], m[0]] & T_NEW_IF) == 0:
                        rs += MPR[2, m[2], m[1], m[0]]
                        us += vec3(u[0, m[2], m[1], m[0]], u[1, m[2], m[1], m[0]], u[2, m[2], m[1], m[0]])
                        cnt += 1
                r = 1.0
                uv = vec3(0.0)
                if cnt > 0:
                    r = rs / cnt
                    uv = us / cnt
                feq = equilibrium(r, uv[0], uv[1], uv[2])
                for i in ti.static(range(Q)):
                    f[i, z, y, x] = feq[i]
                MPR[2, z, y, x] = r
                for a in ti.static(range(3)):
                    u[a, z, y, x] = uv[a]
                MPR[0, z, y, x] = 0.0
        # 4) emptied cells: fluid neighbours become interface
        for z, y, x in ti.ndrange((1, nz + 1), (1, ny + 1), (1, nx + 1)):
            if (FL[1, z, y, x] & T_TO_GAS) != 0:
                for i in range(1, Q):
                    m = nbr(x, y, z, i, per, nx, ny, nz)
                    if (FL[0, m[2], m[1], m[0]] & FLUID) != 0:
                        ti.atomic_or(FL[1, m[2], m[1], m[0]], T_FLUID_TO_IF)
        # 5) apply the conversions
        for z, y, x in ti.ndrange((1, nz + 1), (1, ny + 1), (1, nx + 1)):
            t = FL[1, z, y, x]
            if t != 0:
                if (t & T_TO_FLUID) != 0:
                    FL[0, z, y, x] = FLUID
                    SC[0, z, y, x] = MPR[0, z, y, x] - MPR[2, z, y, x]
                    MPR[0, z, y, x] = MPR[2, z, y, x]
                elif (t & T_TO_GAS) != 0:
                    FL[0, z, y, x] = GAS
                    SC[0, z, y, x] = MPR[0, z, y, x]
                    MPR[0, z, y, x] = 0.0
                elif (t & T_NEW_IF) != 0:
                    FL[0, z, y, x] = INTERFACE
                elif (t & T_FLUID_TO_IF) != 0:
                    FL[0, z, y, x] = INTERFACE
                    MPR[0, z, y, x] = MPR[2, z, y, x]
        # 6) excess mass to the interface neighbours (fluid neighbours if there is none); droplets
        for z, y, x in ti.ndrange((1, nz + 1), (1, ny + 1), (1, nx + 1)):
            t = FL[1, z, y, x]
            if (t & (T_TO_FLUID | T_TO_GAS)) != 0:
                ex = SC[0, z, y, x]
                SC[0, z, y, x] = 0.0
                if ex != 0.0:
                    b = (x + NX * (y + NY * z)) % NB
                    if (t & T_DROP) != 0 and ex > 0.0:
                        q = ti.atomic_add(icnt[I_ND], 1)
                        if q < cap:
                            dA[q, 0] = ti.cast(x, f32)
                            dA[q, 1] = ti.cast(y, f32)
                            dA[q, 2] = ti.cast(z, f32)
                            dA[q, 3] = u[0, z, y, x]
                            dA[q, 4] = u[1, z, y, x]
                            dA[q, 5] = u[2, z, y, x]
                            dA[q, 6] = ex
                            ti.atomic_add(acc[b, c0 + SC_DROP], ex)
                        else:  # droplet buffer full: the mass joins the pool
                            ti.atomic_add(acc[b, c0 + SC_LOST], ex)
                    else:
                        cnt = 0
                        for i in range(1, Q):
                            m = nbr(x, y, z, i, per, nx, ny, nz)
                            if (FL[0, m[2], m[1], m[0]] & INTERFACE) != 0:
                                cnt += 1
                        if cnt > 0:
                            sh = ex / cnt
                            for i in range(1, Q):
                                m = nbr(x, y, z, i, per, nx, ny, nz)
                                if (FL[0, m[2], m[1], m[0]] & INTERFACE) != 0:
                                    ti.atomic_add(MPR[0, m[2], m[1], m[0]], sh)
                        else:
                            for i in range(1, Q):
                                m = nbr(x, y, z, i, per, nx, ny, nz)
                                if (FL[0, m[2], m[1], m[0]] & FLUID) != 0:
                                    cnt += 1
                            if cnt == 0:
                                ti.atomic_add(acc[b, c0 + SC_LOST], ex)
                            else:
                                sh = ex / cnt
                                for i in range(1, Q):
                                    m = nbr(x, y, z, i, per, nx, ny, nz)
                                    if (FL[0, m[2], m[1], m[0]] & FLUID) != 0:
                                        ti.atomic_add(SC[1, m[2], m[1], m[0]], sh)
        # 7) density increments of fluid cells, fill fractions and neighbour status (staged in tflag)
        for z, y, x in ti.ndrange((1, nz + 1), (1, ny + 1), (1, nx + 1)):
            fl = FL[0, z, y, x] & (FLUID | INTERFACE | GAS | SOLID | MOVING)
            ph = 0.0
            if (fl & FLUID) != 0:
                ph = 1.0
                dmf = SC[1, z, y, x]
                if dmf != 0.0:
                    add_to_fluid_cell(f, MPR, z, y, x, dmf)
                    SC[1, z, y, x] = 0.0
            elif (fl & INTERFACE) != 0:
                ph = ti.min(ti.max(MPR[0, z, y, x] / ti.max(MPR[2, z, y, x], 1e-6), 0.0), 1.0)
                hf = False
                hg = False
                for i in range(1, Q):
                    m = nbr(x, y, z, i, per, nx, ny, nz)
                    gfl = FL[0, m[2], m[1], m[0]]
                    hf = hf or (gfl & FLUID) != 0
                    hg = hg or (gfl & GAS) != 0
                if not hf:
                    fl |= NO_FLUID_NB
                if not hg:
                    fl |= NO_GAS_NB
            FL[1, z, y, x] = fl
            MPR[1, z, y, x] = ph
        for z, y, x in ti.ndrange((1, nz + 1), (1, ny + 1), (1, nx + 1)):
            FL[0, z, y, x] = FL[1, z, y, x]
            FL[1, z, y, x] = 0

    @ti.func
    def count_liquid(FL: ti.template(), MPR: ti.template(), acc: ti.template(), K, with_if: ti.template()):
        """interface cell count and fluid density sum (groups of 8 cells, one atomic per group)"""
        NX, NY, NZ = FL.shape[3], FL.shape[2], FL.shape[1]
        nx, ny, nz = NX - 2, NY - 2, NZ - 2
        NB = acc.shape[0]
        c0 = 6 * (K + 1)
        for z, y, xg in ti.ndrange((1, nz + 1), (1, ny + 1), (nx + 7) // 8):
            x0 = 1 + 8 * xg
            nif = 0.0
            mfl = 0.0
            for x in range(x0, ti.min(x0 + 8, nx + 1)):
                fl = FL[0, z, y, x]
                if (fl & INTERFACE) != 0:
                    nif += 1.0
                elif (fl & FLUID) != 0:
                    mfl += MPR[2, z, y, x]
            b = (x0 + NX * (y + NY * z)) % NB
            if ti.static(with_if):
                if nif != 0.0:
                    ti.atomic_add(acc[b, c0 + SC_NIF], nif)
            if mfl != 0.0:
                ti.atomic_add(acc[b, c0 + SC_MFL], mfl)

    @ti.func
    def advance_drops(f: ti.template(), FL: ti.template(), MPR: ti.template(), obs: ti.template(), acc: ti.template(), dA: ti.template(), dB: ti.template(), land: ti.template(), icnt: ti.template(), K, per, g):
        NX, NY, NZ = FL.shape[3], FL.shape[2], FL.shape[1]
        nx, ny, nz = NX - 2, NY - 2, NZ - 2
        NB = acc.shape[0]
        c0 = 6 * (K + 1)
        cap = dA.shape[0]
        nmax = ivec3(nx, ny, nz)
        for qd in range(cap):
            if qd < ti.min(icnt[I_ND], cap):
                xd = vec3(dA[qd, 0], dA[qd, 1], dA[qd, 2])
                vd = vec3(dA[qd, 3], dA[qd, 4], dA[qd, 5])
                md = dA[qd, 6]
                b = qd % NB
                alive = True
                # cell of the droplet (nearest cell centre, clamped to the padded lattice, wrapped)
                ci = ti.min(ti.max(ti.cast(ti.floor(xd + 0.5), ti.i32), 0), nmax + 1)
                c = wrap(ci[0], ci[1], ci[2], per, nx, ny, nz)
                if (FL[0, c[2], c[1], c[0]] & SOLID) != 0:
                    best = ivec3(-1)
                    for i in range(1, Q):
                        if best[0] < 0:
                            m = nbr(c[0], c[1], c[2], i, per, nx, ny, nz)
                            if (FL[0, m[2], m[1], m[0]] & SOLID) == 0:
                                best = m
                    if best[0] < 0:  # buried: its mass goes to the free surface
                        ti.atomic_add(acc[b, c0 + SC_BURIED], md)
                        alive = False
                    else:
                        uw = vec3(0.0)
                        k = FL[3, c[2], c[1], c[0]]
                        if (FL[0, c[2], c[1], c[0]] & MOVING) != 0 and k >= 0 and k < K:
                            cen, R, h = box(obs, k)
                            uw = box_vel(obs, k, xd - 0.5 - cen)
                        xd = ti.cast(best, f32)
                        vd = uw
                        c = best
                if alive:
                    vd += g
                    sp = vd.norm()
                    nsub = ti.max(1, ti.cast(ti.ceil(sp / 0.5), ti.i32))
                    done = False
                    for s in range(nsub):
                        if not done:
                            xn = xd + vd / nsub
                            for a in ti.static(range(3)):
                                if per[a] != 0:
                                    if xn[a] < 0.5:
                                        xn[a] += nmax[a]
                                    if xn[a] >= nmax[a] + 0.5:
                                        xn[a] -= nmax[a]
                            cni = ti.min(ti.max(ti.cast(ti.floor(xn + 0.5), ti.i32), 0), nmax + 1)
                            cn = wrap(cni[0], cni[1], cni[2], per, nx, ny, nz)
                            fcn = FL[0, cn[2], cn[1], cn[0]]
                            if (fcn & SOLID) != 0:
                                uw = vec3(0.0)
                                r = xn - 0.5
                                slot = K
                                k = FL[3, cn[2], cn[1], cn[0]]
                                if (fcn & MOVING) != 0 and k >= 0 and k < K:
                                    cen, R, h = box(obs, k)
                                    r -= cen
                                    uw = box_vel(obs, k, r)
                                    slot = k
                                dp = md * (vd - uw)
                                tq = r.cross(dp)
                                flush6(acc, b, slot, vec6(dp[0], dp[1], dp[2], tq[0], tq[1], tq[2]))
                                vd = uw
                                done = True
                            else:
                                xd = xn
                                c = cn
                                target = ivec3(-1)
                                if (fcn & (FLUID | INTERFACE)) != 0:
                                    target = c
                                else:
                                    bs = -1e30
                                    for i in range(1, Q):
                                        m = nbr(c[0], c[1], c[2], i, per, nx, ny, nz)
                                        gm = FL[0, m[2], m[1], m[0]]
                                        if (gm & (FLUID | INTERFACE)) != 0:
                                            ci_ = cdir(i)
                                            score = ci_[0] * vd[0] + ci_[1] * vd[1] + ci_[2] * vd[2]
                                            if (gm & INTERFACE) != 0:
                                                score += 10.0
                                            if score > bs:
                                                bs = score
                                                target = m
                                if target[0] >= 0:
                                    li = ti.atomic_add(icnt[I_NLAND], 1)
                                    land[li, 0] = target[0] + NX * (target[1] + NY * target[2])
                                    land[li, 1] = ti.bit_cast(md, ti.i32)
                                    alive = False
                                    done = True
                if alive:
                    o = ti.atomic_add(icnt[I_NDOUT], 1)
                    dB[o, 0] = xd[0]
                    dB[o, 1] = xd[1]
                    dB[o, 2] = xd[2]
                    dB[o, 3] = vd[0]
                    dB[o, 4] = vd[1]
                    dB[o, 5] = vd[2]
                    dB[o, 6] = md
        # landings, in order (one serial task; few per step)
        if K >= 0:
            for li in range(icnt[I_NLAND]):
                t = land[li, 0]
                md = ti.bit_cast(land[li, 1], f32)
                x = t % NX
                y = (t // NX) % NY
                z = t // (NX * NY)
                if (FL[0, z, y, x] & INTERFACE) != 0:
                    MPR[0, z, y, x] += md
                    MPR[1, z, y, x] = ti.min(ti.max(MPR[0, z, y, x] / ti.max(MPR[2, z, y, x], 1e-6), 0.0), 1.0)
                else:
                    add_to_fluid_cell(f, MPR, z, y, x, md)
                    acc[0, c0 + SC_MFL] += md
            icnt[I_ND] = icnt[I_NDOUT]
            icnt[I_NDOUT] = 0
            icnt[I_NLAND] = 0

    @ti.func
    def finalize(acc: ti.template(), scal: ti.template(), frc: ti.template(), icnt: ti.template(), K,
                 fscale, tscale, dt, relax, fs_on: ti.template()):
        S = acc.shape[1]
        NB = acc.shape[0]
        nch = (NB + 31) // 32
        for cc, ch in ti.ndrange(S, nch):
            s = 0.0
            for bb in range(ch * 32, ti.min(ch * 32 + 32, NB)):
                s += acc[bb, cc]
                acc[bb, cc] = 0.0
            if s != 0.0:
                ti.atomic_add(scal[TOT + cc], s)
        # serial bookkeeping (one serial task: the runtime if keeps the loops below inside it)
        if K >= 0:
            c0 = 6 * (K + 1)
            lvl = scal[S_LVL] + 1.0
            flush = lvl >= LVL_FLUSH
            for sl in range(K + 1):
                for a in ti.static(range(6)):
                    sc = fscale if a < 3 else tscale
                    Fv = scal[TOT + 6 * sl + a] * sc
                    frc[sl, a] = Fv
                    frc[sl, 6 + a] += Fv * dt
                    if flush:
                        frc[sl, 12 + a] += frc[sl, 6 + a]
                        frc[sl, 6 + a] = 0.0
            scal[S_LVL] = 0.0 if flush else lvl
            icnt[I_CLAMP] += ti.cast(scal[TOT + c0 + SC_CLAMP] + 0.5, ti.i32)
            inj = scal[TOT + c0 + SC_INJ]
            lost = scal[TOT + c0 + SC_LOST]
            uncov = scal[TOT + c0 + SC_UNCOV]
            pool = scal[S_POOL] + scal[TOT + c0 + SC_COV] - uncov - inj + lost + scal[TOT + c0 + SC_BURIED]
            scal[S_OBST] += scal[TOT + c0 + SC_COVABS] + uncov
            scal[S_INJ] += inj
            scal[S_LOST] += lost
            scal[S_DROPPED] += scal[TOT + c0 + SC_DROP]
            mode = 0.0
            if pool != 0.0:
                out = pool * ti.min(1.0, 1.0 / ti.max(relax, 1.0))
                if ti.abs(out) >= 1e-12:
                    scal[S_SPREAD] += ti.abs(out)
                    nif = scal[TOT + c0 + SC_NIF]
                    mfl = scal[TOT + c0 + SC_MFL]
                    if ti.static(fs_on):
                        if nif > 0.0:
                            mode = 1.0
                            scal[S_SHARE] = out / nif
                    if mode == 0.0:
                        if mfl > 0.0:
                            mode = 2.0
                            scal[S_SCALE] = 1.0 + out / mfl
                        else:
                            scal[S_LOST] += out
                    pool -= out
            scal[S_POOL] = pool
            scal[S_MODE] = mode
            for cc in range(S):
                scal[TOT + cc] = 0.0

    @ti.func
    def distribute(f: ti.template(), FL: ti.template(), MPR: ti.template(), scal: ti.template()):
        NX, NY, NZ = FL.shape[3], FL.shape[2], FL.shape[1]
        nx, ny, nz = NX - 2, NY - 2, NZ - 2
        for z, y, x in ti.ndrange((1, nz + 1), (1, ny + 1), (1, nx + 1)):
            mode = scal[S_MODE]
            if mode != 0.0:
                fl = FL[0, z, y, x]
                if mode == 1.0 and (fl & INTERFACE) != 0:
                    MPR[0, z, y, x] += scal[S_SHARE]
                    MPR[1, z, y, x] = ti.min(ti.max(MPR[0, z, y, x] / ti.max(MPR[2, z, y, x], 1e-6), 0.0), 1.0)
                elif mode == 2.0 and (fl & FLUID) != 0:
                    s = scal[S_SCALE]
                    for i in ti.static(range(Q)):
                        f[i, z, y, x] = (f[i, z, y, x] + WQ[i]) * s - WQ[i]
                    MPR[2, z, y, x] = MPR[2, z, y, x] * s
                    MPR[0, z, y, x] = MPR[2, z, y, x]

    integrate_box = box_funcs()["integrate_box"]

    # ------------------------------------------------------------------ kernels
    @ti.kernel
    def step(fs: F4, fd: F4, FL: I4, MPR: F4, u: F4, SC: F4, obs: F2, acc: F2, scal: F1, frc: F2, dA: F2, dB: F2,
             land: I2, icnt: I1, par: F1, K: i32, has_obs: ti.template(), has_per: ti.template(), fs_on: ti.template(),
             pool_on: ti.template()):
        """one lattice step. Parameters par: tau0, Smagorinsky term, TRT flag, Lambda, g (3), u clamp, interface
        force by mass, surface hydrostatic, force scale, torque scale, dt, pool relaxation, periodic axes (3);
        the voxelisation box (low, high cell index) is row K of obs (few kernel arguments: each one costs host
        time per launch in Taichi 1.7)."""
        tau0, cs_term, trt, lam = par[0], par[1], ti.cast(par[2], i32), par[3]
        g = vec3(par[4], par[5], par[6])
        uc, wgrav, shydro = par[7], ti.cast(par[8], i32), ti.cast(par[9], i32)
        fscale, tscale, dt, relax = par[10], par[11], par[12], par[13]
        per = ivec3(ti.cast(par[14], i32), ti.cast(par[15], i32), ti.cast(par[16], i32))
        rlo = ivec3(ti.cast(obs[K, 0], i32), ti.cast(obs[K, 1], i32), ti.cast(obs[K, 2], i32))
        rhi = ivec3(ti.cast(obs[K, 3], i32), ti.cast(obs[K, 4], i32), ti.cast(obs[K, 5], i32))
        if ti.static(has_obs):
            voxelize(fs, FL, MPR, u, SC, obs, acc, K, per, rlo, rhi, fs_on)
        if ti.static(has_per):
            sync_ghosts(fs, FL, MPR, u, per)
        stream_collide(fs, fd, FL, MPR, u, obs, acc, K, tau0, cs_term, trt, lam, g, uc, wgrav, shydro, has_obs, fs_on)
        if ti.static(fs_on):
            surface_update(fd, FL, MPR, u, SC, acc, dA, icnt, K, per, g)
            count_liquid(FL, MPR, acc, K, True)
            advance_drops(fd, FL, MPR, obs, acc, dA, dB, land, icnt, K, per, g)
        elif ti.static(pool_on):
            count_liquid(FL, MPR, acc, K, False)
        finalize(acc, scal, frc, icnt, K, fscale, tscale, dt, relax, fs_on)
        if ti.static(pool_on):
            distribute(fd, FL, MPR, scal)
        if ti.static(has_obs):  # obstacles advance their pose (lattice units: dt = 1), one serial task
            if K >= 0:
                for k in range(K):
                    integrate_box(obs, k, 1.0)
                obs[K, 6] += 1.0

    @ti.kernel
    def sync_kernel(f: F4, FL: I4, MPR: F4, u: F4, per: ivec3):
        sync_ghosts(f, FL, MPR, u, per)

    @ti.kernel
    def mass_sum(FL: I4, MPR: F4, out: F2):
        NX, NY, NZ = FL.shape[3], FL.shape[2], FL.shape[1]
        nx, ny, nz = NX - 2, NY - 2, NZ - 2
        NB = out.shape[0]
        for z, y, xg in ti.ndrange((1, nz + 1), (1, ny + 1), (nx + 7) // 8):
            x0 = 1 + 8 * xg
            cnt = 0.0
            dr = 0.0
            mi = 0.0
            for x in range(x0, ti.min(x0 + 8, nx + 1)):
                fl = FL[0, z, y, x]
                if (fl & FLUID) != 0:
                    cnt += 1.0
                    dr += MPR[2, z, y, x] - 1.0
                elif (fl & INTERFACE) != 0:
                    mi += MPR[0, z, y, x]
            b = (x0 + NX * (y + NY * z)) % NB
            if cnt != 0.0:
                ti.atomic_add(out[b, 0], cnt)
                ti.atomic_add(out[b, 1], dr)
            if mi != 0.0:
                ti.atomic_add(out[b, 2], mi)

    @ti.kernel
    def reset_impulse(frc: F2, scal: F1):
        for sl, a in ti.ndrange(frc.shape[0], 12):
            frc[sl, 6 + a] = 0.0
        scal[S_LVL] = 0.0

    _K.update(step=step, sync=sync_kernel, mass_sum=mass_sum, reset_impulse=reset_impulse)
    return _K


# ------------------------------------------------------------------------------------------- host helpers

_OFFS = [(CZ[i], CY[i], CX[i]) for i in range(Q)]


def _equilibrium_np(r, ux, uy, uz):
    usq = 1.5 * (ux * ux + uy * uy + uz * uz)
    out = np.empty((Q,) + np.shape(r), np.float64)
    out[0] = W0 * (r - 1.0) - W0 * r * usq
    for i in range(1, Q, 2):
        cu = CX[i] * ux + CY[i] * uy + CZ[i] * uz
        sym = WQ[i] * (r - 1.0) + WQ[i] * r * (4.5 * cu * cu - usq)
        anti = WQ[i] * r * 3.0 * cu
        out[i] = sym + anti
        out[i + 1] = sym - anti
    return out


class TaichiLBMSolver:
    """Taichi free-surface LBM engine; constructor, attributes and methods as
    ``src.native._native.LBMSolver`` (see :class:`src.native.engine_api.LBMEngine`)."""

    backend = "taichi"

    def __init__(self, nx, ny, nz, lo, dx, dt, rho_phys):
        if nx < 1 or ny < 1 or nz < 1:
            raise ValueError("LBM: need at least one cell per axis")
        if dx <= 0 or dt <= 0 or rho_phys <= 0:
            raise ValueError("LBM: dx, dt, rho_phys must be > 0")
        self.arch = ensure_taichi()
        self.device = self.arch
        self._kern = _kernels()
        self.nx, self.ny, self.nz = int(nx), int(ny), int(nz)
        self.NX, self.NY, self.NZ = self.nx + 2, self.ny + 2, self.nz + 2
        if float(self.NX) * self.NY * self.NZ * Q > 4.0e9:
            raise ValueError("LBM: lattice too large")
        self._lo = np.asarray(lo, np.float64).reshape(3)
        self._dx, self._dt, self._rho_phys = float(dx), float(dt), float(rho_phys)
        self.tau0 = 0.6
        self.smagorinsky = 0.0
        self.collision = 1
        self.trt_lambda = 3.0 / 16.0
        self.free_surface = True
        self.u_clamp = 0.4
        self.pool_relax = 64.0
        self.interface_force_by_mass = False
        self.surface_hydrostatic = True
        self._g = (0.0, 0.0, 0.0)
        self._periodic = (False, False, False)
        shp = (self.NZ, self.NY, self.NX)
        nd = ti.ndarray
        self._f = [nd(ti.f32, (Q,) + shp), nd(ti.f32, (Q,) + shp)]
        self._cur = 0
        # FL: flags, staged flags, voxelisation tags, obstacle ids; MPR: mass, fill fraction, density;
        # SC: excess mass / new density, density increments (scratch)
        self._FL = nd(ti.i32, (4,) + shp)
        self._MPR = nd(ti.f32, (3,) + shp)
        self._u = nd(ti.f32, (3,) + shp)
        self._SC = nd(ti.f32, (2,) + shp)
        for a in (self._f[0], self._f[1], self._u, self._SC):
            a.fill(0)
        fl = np.zeros((4,) + shp, np.int32)
        fl[0], fl[3] = SOLID, -1
        self._FL.from_numpy(fl)
        mpr = np.zeros((3,) + shp, np.float32)
        mpr[2] = 1.0
        self._MPR.from_numpy(mpr)
        self._par = nd(ti.f32, (32,))
        self._par_key = None
        self._obs_region = None
        self._scal = None
        self._icnt = nd(ti.i32, (8,))
        self._icnt.fill(0)
        self._drops = [nd(ti.f32, (DROP_CAPACITY, 8)), nd(ti.f32, (DROP_CAPACITY, 8))]
        self._dcur = 0
        self._land = nd(ti.i32, (DROP_CAPACITY, 2))
        self._boxes = Boxes()
        self._obs_dev = nd(ti.f32, (1, 32))
        self._obs_dev.fill(0.0)
        self._obs_dirty_dev = False
        self._obstacles_dirty = False
        self._prev_region = None
        self._pool_possible = False
        self._alloc_forces(0)
        self._steps = 0
        self._acc_time = 0.0
        self._t = (0.0, 0.0, 0.0)
        self._mirror: dict = {}
        self._mass_bins = nd(ti.f32, (NBINS, 3))

    # ------------------------------------------------------------------ parameters
    @property
    def g_lat(self):
        return self._g

    @g_lat.setter
    def g_lat(self, g):
        self._g = tuple(float(a) for a in g)

    @property
    def periodic(self):
        return self._periodic

    @periodic.setter
    def periodic(self, p):
        self._periodic = tuple(bool(a) for a in p)

    def _alloc_forces(self, K: int) -> None:
        self._K = K
        self._acc = ti.ndarray(ti.f32, (NBINS, 6 * (K + 1) + NSC))
        self._acc.fill(0.0)
        scal = ti.ndarray(ti.f32, (TOT + 6 * (K + 1) + NSC,))
        scal.fill(0.0)
        if self._scal is not None:  # keep the pool and mass counters
            old = self._scal.to_numpy()
            new = np.zeros(scal.shape[0], np.float32)
            new[:TOT] = old[:TOT]
            scal.from_numpy(new)
        self._scal = scal
        self._frc = ti.ndarray(ti.f32, (K + 1, 18))
        self._frc.fill(0.0)

    # ------------------------------------------------------------------ setup
    def initialize(self, phi, solid, rho, u) -> None:
        nx, ny, nz = self.nx, self.ny, self.nz
        n = nx * ny * nz
        phi = np.asarray(phi, np.float32).reshape(-1)
        if phi.size != n:
            raise ValueError("phi must have nz*ny*nx entries")
        phi = phi.reshape(nz, ny, nx)
        if solid is not None:
            solid = np.asarray(solid).reshape(-1)
            if solid.size != n:
                raise ValueError("solid must have nz*ny*nx entries")
            solid = solid.reshape(nz, ny, nx) != 0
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
        shp = (self.NZ, self.NY, self.NX)
        I = (slice(1, -1), slice(1, -1), slice(1, -1))
        flags = np.full(shp, SOLID, np.int32)
        obst = np.full(shp, -1, np.int32)
        mass = np.zeros(shp, np.float32)
        uu = np.zeros((3,) + shp, np.float32)
        rr = np.ones(shp, np.float32)
        if not self.free_surface:
            fl = np.full((nz, ny, nx), FLUID, np.int32)
        else:
            fl = np.where(phi >= 1.0, FLUID, np.where(phi <= np.float32(1e-6), GAS, INTERFACE)).astype(np.int32)
        if solid is not None:
            fl[solid] = SOLID
        flags[I] = fl
        if rho is not None:
            rr[I] = rho
        if u is not None:
            liq = (fl != GAS) & (fl != SOLID)
            for a in range(3):
                uu[a][I] = np.where(liq, u[..., a], 0.0)
        per = self._periodic
        fz = np.zeros((Q,) + shp, np.float32)
        phz = np.zeros(shp, np.float32)
        self._np_sync([fz, flags, mass, phz, rr, uu[0], uu[1], uu[2], obst], per)
        # a fluid cell next to gas becomes interface (full)
        gas_nb = np.zeros((nz, ny, nx), bool)
        for i in range(1, Q):
            cz, cy, cx = _OFFS[i]
            gas_nb |= (flags[1 + cz:self.NZ - 1 + cz, 1 + cy:self.NY - 1 + cy, 1 + cx:self.NX - 1 + cx] & GAS) != 0
        fl = flags[I]
        fl = np.where(((fl & FLUID) != 0) & gas_nb, INTERFACE, fl).astype(np.int32)
        flags[I] = fl
        r = rr[I].astype(np.float64)
        feq = _equilibrium_np(r, uu[0][I].astype(np.float64), uu[1][I].astype(np.float64), uu[2][I].astype(np.float64))
        fz[:, 1:-1, 1:-1, 1:-1] = feq.astype(np.float32)
        m = np.where((fl & FLUID) != 0, r, np.where((fl & INTERFACE) != 0, r * np.clip(phi.astype(np.float64), 0.0, 1.0), 0.0))
        mass[I] = m.astype(np.float32)
        gs = (fl & (GAS | SOLID)) != 0
        rI = rr[I]
        rI[gs] = 1.0
        rr[I] = rI
        for a in range(3):
            ua = uu[a][I]
            ua[gs] = 0.0
            uu[a][I] = ua
        # neighbour status and fill fractions (C++: wrapped neighbours, i.e. fresh ghost copies)
        self._np_sync([flags], per)
        fl_nb_f = np.zeros((nz, ny, nx), bool)
        fl_nb_g = np.zeros((nz, ny, nx), bool)
        for i in range(1, Q):
            cz, cy, cx = _OFFS[i]
            nbf = flags[1 + cz:self.NZ - 1 + cz, 1 + cy:self.NY - 1 + cy, 1 + cx:self.NX - 1 + cx]
            fl_nb_f |= (nbf & FLUID) != 0
            fl_nb_g |= (nbf & GAS) != 0
        fl = flags[I] & (FLUID | INTERFACE | GAS | SOLID | MOVING)
        itf = (fl & INTERFACE) != 0
        ph = np.where((fl & FLUID) != 0, 1.0, 0.0).astype(np.float32)
        ph[itf] = np.clip(mass[I][itf] / np.maximum(rr[I][itf], np.float32(1e-6)), 0.0, 1.0)
        fl = fl | np.where(itf & ~fl_nb_f, NO_FLUID_NB, 0) | np.where(itf & ~fl_nb_g, NO_GAS_NB, 0)
        flags[I] = fl.astype(np.int32)
        phz[I] = ph
        self._np_sync([fz, flags, mass, phz, rr, uu[0], uu[1], uu[2], obst], per)
        self._f[0].from_numpy(fz)
        self._f[1].from_numpy(fz)
        self._cur = 0
        self._FL.from_numpy(np.stack([flags, np.zeros_like(flags), np.zeros_like(flags), obst]))
        self._MPR.from_numpy(np.stack([mass, phz, rr]))
        self._u.from_numpy(uu)
        self._SC.fill(0.0)
        self._icnt.fill(0)
        sc = self._scal.to_numpy()
        sc[:] = 0.0
        self._scal.from_numpy(sc)
        self._acc.fill(0.0)
        self._prev_region = None
        self._obs_region = None
        self._obstacles_dirty = self._boxes.K > 0
        self._pool_possible = bool(self.free_surface) or self._boxes.K > 0
        self._mirror.clear()

    @staticmethod
    def _np_sync(arrs, per) -> None:
        """sync_ghosts on host arrays (padded (NZ, NY, NX) or (Q, NZ, NY, NX))"""
        for ax, on in zip((2, 1, 0), per):
            if not on:
                continue
            for a in arrs:
                axis = a.ndim - 3 + ax
                n = a.shape[axis] - 2
                src_lo = [slice(None)] * a.ndim
                dst_lo = [slice(None)] * a.ndim
                src_lo[axis], dst_lo[axis] = n, 0
                a[tuple(dst_lo)] = a[tuple(src_lo)]
                src_hi = [slice(None)] * a.ndim
                dst_hi = [slice(None)] * a.ndim
                src_hi[axis], dst_hi[axis] = 1, n + 1
                a[tuple(dst_hi)] = a[tuple(src_hi)]

    def set_obstacles(self, centers, rotations, half_extents, velocity, omega) -> None:
        K_old = self._boxes.K
        K = self._boxes.set(centers, rotations, half_extents, velocity, omega)
        if K > 32000:
            raise ValueError("LBM: too many obstacles")
        if K != K_old:
            self._alloc_forces(K)
        self._obstacles_dirty = True
        self._obs_dirty_dev = True
        if K:
            self._pool_possible = True

    def obstacle_state(self):
        return self._boxes.state()

    def _packed_obstacles(self, region, m: int) -> np.ndarray:
        """obstacle rows for the kernels in lattice units; row K: voxelisation index box (0-5), steps since the
        upload (6), table stride nm (7). For each box axis along a world axis an exact table of the cell centres
        inside along it, evaluated in double as the C++ engine does (a cell centre exactly on a face is decided
        as there): one table for an axis the box does not move along (column 25 + b: world axis), one per step
        of the next m for an axis it translates along (25 + b: world axis + 3, centres advanced by the
        sequential float64 additions of the C++ engine), none when it turns (25 + b: -1, float32 test)."""
        b, dx = self._boxes, self._dx
        nm = max(self.NX, self.NY, self.NZ)
        axes = [b.table_axes(k, allow_translation=True) for k in range(b.K)]
        per_step = any(t is not None and t[0] == "moving" for ax in axes for t in ax)
        extra = 3 * nm * (1 + (CHUNK if per_step else 0))
        pk = b.packed(origin=self._lo, scale=1.0 / dx, vscale=self._dt / dx, wscale=self._dt, extra=extra)
        pk = np.concatenate([pk[:b.K], np.zeros((1, pk.shape[1]), np.float32)])
        pk[b.K, 0:3], pk[b.K, 3:6] = region[0], region[1]
        pk[b.K, 6], pk[b.K, 7] = 0.0, nm
        n = (self.NX, self.NY, self.NZ)
        for k in range(b.K):
            for bb, t in enumerate(axes[k]):
                if t is None:
                    pk[k, 25 + bb] = -1.0
                    continue
                kind, a, _ = t
                p = self._lo[a] + (np.arange(n[a]) - 0.5) * dx
                h = b.h[k][bb]
                if kind == "static":
                    pk[k, 25 + bb] = a
                    pk[k, 32 + bb * nm:32 + bb * nm + n[a]] = np.abs(p - b.c[k][a]) <= h
                else:
                    pk[k, 25 + bb] = a + 3
                    c, dv = b.c[k][a], self._dt * b.v[k][a]
                    for st in range(m):
                        o = 32 + 3 * nm + (bb * CHUNK + st) * nm
                        pk[k, o:o + n[a]] = np.abs(p - c) <= h
                        c = c + dv
        return pk

    def _region(self, m: int):
        """index box of the cells the voxelisation visits during the next m steps: each box's AABB grown by its
        motion over them (and a cell), joined with the box of the previous chunk (cells covered then)"""
        b = self._boxes
        lo, dx = self._lo, self._dx
        n = (self.nx, self.ny, self.nz)
        reg = None
        T = m * self._dt
        for k in range(b.K):
            grow = (np.linalg.norm(b.v[k]) + np.linalg.norm(b.w[k]) * np.linalg.norm(b.h[k])) * T + dx
            blo, bhi = b.aabb(k, grow)
            i0 = [max(1, int(math.floor((blo[a] - lo[a]) / dx - 0.5)) + 1) for a in range(3)]
            i1 = [min(n[a], int(math.ceil((bhi[a] - lo[a]) / dx - 0.5)) + 1) for a in range(3)]
            if any(i0[a] > i1[a] for a in range(3)):
                continue
            reg = (i0, i1) if reg is None else ([min(reg[0][a], i0[a]) for a in range(3)], [max(reg[1][a], i1[a]) for a in range(3)])
        cur = reg
        p = self._prev_region
        if p is not None:
            reg = p if reg is None else ([min(reg[0][a], p[0][a]) for a in range(3)], [max(reg[1][a], p[1][a]) for a in range(3)])
        self._prev_region = cur
        if reg is None:
            return ((1, 1, 1), (0, 0, 0))
        return (tuple(reg[0]), tuple(reg[1]))

    def _params(self) -> None:
        dx, dt = self._dx, self._dt
        key = (float(self.tau0), float(self.smagorinsky), int(self.collision), float(self.trt_lambda), self._g,
               float(self.u_clamp), bool(self.interface_force_by_mass), bool(self.surface_hydrostatic),
               float(self.pool_relax), self._periodic)
        if key == self._par_key:
            return
        fscale = self._rho_phys * dx ** 4 / dt ** 2
        par = np.zeros(32, np.float32)
        par[0:4] = key[0], 18.0 * math.sqrt(2.0) * key[1] * key[1], float(key[2] == 1), key[3]
        par[4:7] = key[4]
        par[7:10] = key[5], float(key[6]), float(key[7])
        par[10:14] = fscale, fscale * dx, dt, key[8]
        par[14:17] = [float(p) for p in key[9]]
        self._par.from_numpy(par)
        self._par_key = key

    def step(self, n: int = 1) -> None:
        """n lattice steps, launched without waiting for the device. Obstacles: uploaded (host float64 poses,
        voxelisation box) when set, and again every CHUNK steps while they move; in between the device
        advances their poses itself (float32)."""
        kn = self._kern["step"]
        self._params()
        has_per = any(self._periodic)
        fs_on = bool(self.free_surface)
        if fs_on:
            self._pool_possible = True
        left = int(n)
        while left > 0:
            t0 = time.perf_counter()
            K = self._boxes.K
            has_obs = self._obstacles_dirty or K > 0
            m = left
            if has_obs:
                moving = K > 0 and self._boxes.moving()
                m = min(left, CHUNK) if moving else left
                if self._obs_dirty_dev or moving or self._obs_region is None:
                    region = self._region(m)
                    if self._obs_dirty_dev or moving or region != self._obs_region:
                        pk = self._packed_obstacles(region, m)
                        if tuple(self._obs_dev.shape) != pk.shape:
                            self._obs_dev = ti.ndarray(ti.f32, pk.shape)
                        self._obs_dev.from_numpy(pk)
                        self._obs_dirty_dev = False
                        self._obs_region = region
                self._obstacles_dirty = False
            t1 = time.perf_counter()
            for _ in range(m):
                fsrc, fdst = self._f[self._cur], self._f[1 - self._cur]
                dA, dB = self._drops[self._dcur], self._drops[1 - self._dcur]
                kn(fsrc, fdst, self._FL, self._MPR, self._u, self._SC, self._obs_dev, self._acc, self._scal, self._frc,
                   dA, dB, self._land, self._icnt, self._par, K, bool(has_obs), bool(has_per), fs_on, bool(self._pool_possible))
                self._cur = 1 - self._cur
                if fs_on:
                    self._dcur = 1 - self._dcur
            self._boxes.integrate_steps(self._dt, m)
            self._acc_time += m * self._dt
            self._steps += m
            left -= m
            t2 = time.perf_counter()
            self._t = (t1 - t0, (t2 - t1) / max(m, 1), 0.0)
        self._mirror.clear()

    def synchronize(self) -> None:
        """block until all launched work is done (optional engine API; accessors wait by themselves)"""
        ti.sync()

    def reset_force_accumulators(self) -> None:
        self._kern["reset_impulse"](self._frc, self._scal)
        self._acc_time = 0.0
        self._mirror.pop("frc", None)
        self._mirror.pop("scal", None)

    def refresh_periodic(self) -> None:
        self._kern["sync"](self._f[self._cur], self._FL, self._MPR, self._u, ti.math.ivec3(*[int(p) for p in self._periodic]))
        self._mirror.clear()

    def total_mass(self) -> float:
        self._mass_bins.fill(0.0)
        self._kern["mass_sum"](self._FL, self._MPR, self._mass_bins)
        b = self._mass_bins.to_numpy().astype(np.float64)
        s = float(b[:, 0].sum() + b[:, 1].sum() + b[:, 2].sum())
        d = self._drops_raw()
        return s + float(d[:, 6].astype(np.float64).sum()) + float(self._scalars()[S_POOL])

    # ------------------------------------------------------------------ scalar state
    def _scalars(self) -> np.ndarray:
        if "scal" not in self._mirror:
            self._mirror["scal"] = self._scal.to_numpy().astype(np.float64)
        return self._mirror["scal"]

    def _counts(self) -> np.ndarray:
        if "icnt" not in self._mirror:
            self._mirror["icnt"] = self._icnt.to_numpy()
        return self._mirror["icnt"]

    def _drops_raw(self) -> np.ndarray:
        if "drops" not in self._mirror:
            nd = min(int(self._counts()[I_ND]), DROP_CAPACITY)
            self._mirror["drops"] = self._drops[self._dcur].to_numpy()[:nd] if nd else np.zeros((0, 8), np.float32)
        return self._mirror["drops"]

    @property
    def shape(self):
        return (self.nx, self.ny, self.nz)

    @property
    def dx(self) -> float:
        return self._dx

    @property
    def dt(self) -> float:
        return self._dt

    @property
    def rho_phys(self) -> float:
        return self._rho_phys

    @property
    def lo(self):
        return tuple(float(a) for a in self._lo)

    @property
    def steps(self) -> int:
        return self._steps

    @property
    def acc_time(self) -> float:
        return self._acc_time

    @property
    def mass_lost(self) -> float:
        return float(self._scalars()[S_LOST])

    @property
    def mass_obstacles(self) -> float:
        return float(self._scalars()[S_OBST])

    @property
    def mass_injected(self) -> float:
        return float(self._scalars()[S_INJ])

    @property
    def mass_pool(self) -> float:
        return float(self._scalars()[S_POOL])

    @property
    def mass_spread(self) -> float:
        return float(self._scalars()[S_SPREAD])

    @property
    def mass_dropped(self) -> float:
        return float(self._scalars()[S_DROPPED])

    @property
    def num_drops(self) -> int:
        return int(len(self._drops_raw()))

    @property
    def clamped(self) -> int:
        return int(self._counts()[I_CLAMP])

    @property
    def timings(self):
        """(obstacles, stream_collide, surface) host times of the last step [s]: obstacle upload, and the
        launch of the one step kernel (asynchronous; the device time is not waited for)."""
        return self._t

    def drops(self) -> np.ndarray:
        d = self._drops_raw().astype(np.float64)
        out = np.zeros((len(d), 7))
        if len(d):
            vs = self._dx / self._dt
            out[:, 0:3] = self._lo + (d[:, 0:3] - 0.5) * self._dx
            out[:, 3:6] = d[:, 3:6] * vs
            out[:, 6] = d[:, 6]
        return out

    # ------------------------------------------------------------------ fields (read-only snapshots)
    def _host(self, key: str, arr) -> np.ndarray:
        if key not in self._mirror:
            self._mirror[key] = arr.to_numpy()
        return self._mirror[key]

    def _get(self, name: str, key: str, arr, row: int, dtype=None) -> np.ndarray:
        if name not in self._mirror:
            a = self._host(key, arr)[row]
            self._mirror[name] = a.astype(dtype) if dtype is not None else a
        return self._mirror[name]

    def flags(self):
        return self._get("flags", "FL", self._FL, 0, np.uint8)

    def phi(self):
        return self._get("phi", "MPR", self._MPR, 1)

    def mass(self):
        return self._get("mass", "MPR", self._MPR, 0)

    def rho(self):
        return self._get("rho", "MPR", self._MPR, 2)

    def u(self):
        return self._host("u", self._u)

    def f(self):
        return self._host("f", self._f[self._cur])

    def obstacle_id(self):
        return self._get("obst", "FL", self._FL, 3, np.int16)

    # ------------------------------------------------------------------ forces
    def _forces(self) -> np.ndarray:
        if "frc" not in self._mirror:
            self._mirror["frc"] = self._frc.to_numpy().astype(np.float64)
        return self._mirror["frc"]

    def force_last(self):
        return self._forces()[:, 0:3].copy()

    def torque_last(self):
        return self._forces()[:, 3:6].copy()

    def impulse(self):
        f = self._forces()
        return f[:, 6:9] + f[:, 12:15]

    def angular_impulse(self):
        f = self._forces()
        return f[:, 9:12] + f[:, 15:18]


__all__ = ["DROP_CAPACITY", "TaichiLBMSolver", "available", "device_name", "ensure_taichi", "set_arch"]
