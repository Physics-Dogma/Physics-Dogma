"""GPU (NVIDIA Warp) solver of the hair tress: the same discrete elastic rods, air drag, IMC fibre-fibre contact with
regularised Coulomb friction and clamp reactions as the reference engine (:mod:`src.rod.system`, ``cpp/rod``), with a
solver built for the GPU. The reference (implicit Euler, full Newton, exact coupled linear solve) stays the reference and
the fallback; ``examples/p_hair/research.md`` section 8 has the choice of the method, its sources and every attempt.

**Equations.** Exactly the reference's: implicit Euler on all degrees of freedom (node positions and edge twists), the
residual ``R(q1) = M (q1 - q0 - dt v0) / dt^2 + dE/dq(q1) - F_g - F_drag(v1) - F_contact(q1, v1)`` with the same
energies (stretching, bending against the natural curvature, twisting; Bergou et al. 2008/2010, the gradients of Jawed et
al. 2018), Sucker-Brauer drag, IMC edge-edge contact (Tong et al. 2023) and its regularised friction, the clamped roots
following the clamp (positions and the first material director), the reaction at the clamped degrees of freedom summed into
the wrench on the clamp. The rods' step is split into ``substeps`` implicit Euler steps of ``dt / substeps`` with the clamp
pose interpolated, as the reference does with ``NewtonSettings.min_cut`` (the CPU reference with the same substeps is the
exact solution this solver converges to).

**Solver (per substep, a fixed number of sweeps).**

* Every fibre takes a Newton step on its own degrees of freedom with the other fibres frozen at the last iterate (nonlinear
  block Jacobi over the fibres; the contact forces and the fibre's own blocks of the contact Jacobian are evaluated at the
  last iterate of both fibres). The fixed point of the sweeps is the reference's ``R(q1) = 0`` (the residual is exact);
  only the path to it differs.
* The fibre's Newton matrix is an approximation of the reference's (the residual is not): its block-tridiagonal part in
  blocks of one node and one twist (4 x 4), dropping the bending and twisting couplings between nodes two apart (``EI /
  l^3``, about 0.04 N/m for a 70 um fibre at 4.7 mm edges); the Gauss-Newton part of bending and twisting (outer products
  of the curvature and twist gradients; the dropped terms scale with the strain deviations, relative order 1e-2); the
  Gauss-Newton part of the contact normal force (the force times the curvature of the distance is dropped: it is not
  resolved in float32 for nearly parallel fibres); the symmetric part of the friction tangent; each contact pair's
  blocks counted twice on each side (the Jacobi mass splitting of Tonge et al. 2012 and Daviet 2023: an isolated pair's
  relative motion is solved in one sweep without overshoot). Inertia ``m / dt^2`` (1.6 N/m per node at 0.125 ms) dominates
  the dropped terms at the default substep.
* The block-tridiagonal system is solved exactly by block parallel cyclic reduction (the per-strand solver of Daviet 2023
  on 4 x 4 blocks), the twist rows scaled by ``sqrt(EA / GJ)``. One sweep is one kernel: one thread block of 64 threads
  per fibre computes the node stencils, the fibre's sides of its contact pairs, the block rows and the reduction in
  shared memory. The last sweep of a substep also ends the substep (velocities, frames, the next initial guess).
* Step control: a step whose final residual exceeds ``res_tol`` (1e-6 N, four node weights), is not finite or met a
  non-positive pivot is repeated with more sweeps and then more substeps (as the reference cuts a failing step).
* Precision: positions, twists, velocities and the cancelling differences (``x - x0 - dt v``, the strain from
  ``|e|^2 - lbar^2``, segment distances) in float64 (the stretching strain of a 70 um fibre under its weight is 1e-7:
  float32 positions cannot resolve it); the force terms from them in float32 (relative round-off 1e-7, a residual floor of
  about 1e-12 N against a node weight of 2.5e-7 N); the Newton matrix and its solve in float32 (the residual drives the
  iteration, as iterative refinement).

**Contact candidates.** Every step, inside the step's CUDA graph: each edge's box swept from its start to its predicted
end (constant acceleration), inflated by the radius, half the contact reach and half a margin ``M``, in a ``wp.Bvh``
(refitted; rebuilt every 100 steps); overlapping pairs are kept unless their start distance minus the largest predicted
relative motion of their nodes exceeds ``r_a + r_b + reach + M``. Exact: after every substep each node must be within
``M / 2`` of its prediction, otherwise the step is repeated with a larger margin. ``M`` follows the measured deviations.

The clamp wrench of a step is computed from the residual at the clamped degrees of freedom of the final iterate (as the
reference). Contact forces and blocks are summed with shared-memory atomics (the summation order, so the round-off, may
differ between runs).
"""

from __future__ import annotations

import numpy as np

from ..native.warp_util import device, warp
from .system import Clamp, RodSystem

wp = warp()
wp.config.enable_backward = False
wp.set_module_options({"max_unroll": 16, "enable_backward": False})

f64 = wp.float64
vec3d = wp.vec3d
mat33d = wp.mat33d
vec4d = wp.types.vector(length=4, dtype=wp.float64)
vec2 = wp.vec2
vec4 = wp.vec4
mat44 = wp.mat44
vec11 = wp.types.vector(length=11, dtype=wp.float32)
mat11 = wp.types.matrix(shape=(11, 11), dtype=wp.float32)
vec12 = wp.types.vector(length=12, dtype=wp.float32)
mat12 = wp.types.matrix(shape=(12, 12), dtype=wp.float32)



@wp.struct
class Rods:
    nf: int
    ne: int
    nn: int
    dt: f64                                # substep
    idt: float                             # 1 / dt, 1 / dt^2 (float32)
    idt2: float
    idt64: f64
    grav: vec3d
    rho_air: float
    mu_air: float
    air: int
    x: wp.array(dtype=vec3d)               # iterate (input of a sweep)
    th: wp.array(dtype=f64)
    xo: wp.array(dtype=vec3d)              # output of a sweep
    tho: wp.array(dtype=f64)
    x0: wp.array(dtype=vec3d)              # start of the substep
    x0n: wp.array(dtype=vec3d)             # start of the next substep (ping-pong with x0: the fused end of a substep)
    th0: wp.array(dtype=f64)
    v: wp.array(dtype=vec3d)               # velocities of the last substep
    w: wp.array(dtype=f64)
    ax: wp.array(dtype=vec3d)              # accelerations of the last substep (initial guess only)
    ath: wp.array(dtype=f64)
    d1s: wp.array(dtype=vec3d)             # reference frames at the start of the substep
    ts: wp.array(dtype=vec3d)
    refs: wp.array(dtype=f64)
    d1n: wp.array(dtype=vec3d)             # frames at the end of the substep (ping-pong with d1s, ts, refs)
    tn: wp.array(dtype=vec3d)
    refn: wp.array(dtype=f64)
    l_bar: wp.array(dtype=f64)
    l_vor: wp.array(dtype=float)
    node_len: wp.array(dtype=float)
    kbar: wp.array(dtype=vec2)
    mbar: wp.array(dtype=float)
    mass_x: wp.array(dtype=f64)
    mass_t: wp.array(dtype=f64)
    EA: wp.array(dtype=f64)
    EI: wp.array(dtype=float)
    GJ: wp.array(dtype=float)
    radius: wp.array(dtype=f64)
    sig: wp.array(dtype=float)             # twist row scaling sqrt(EA / GJ)
    dragc: wp.array(dtype=wp.vec4)         # per fibre: rho_a d / 2, rho_a d / mu_a, 6.8 a^-0.89, 1.96 a^-0.5
    hess: int                              # 1: Gauss-Newton bending and twisting blocks, 2: full Hessian
    clX0: wp.array(dtype=vec3d)            # clamp: nodes 0 and 1 and the first director in the clamp frame
    clX1: wp.array(dtype=vec3d)
    clm1: wp.array(dtype=vec3d)


@wp.struct
class Contact:
    k: f64
    mu: float
    K1: f64
    K2: float
    self_skip: int
    reach: f64
    split: float                           # contact and friction blocks of each fibre's Newton matrix times split
    pairs: wp.array(dtype=wp.vec2i)        # candidate edge pairs (global edge indices a < b)
    n_pairs: wp.array(dtype=int)           # [0]: count, [1]: overflow
    cap: int
    lo: wp.array(dtype=wp.vec3)
    hi: wp.array(dtype=wp.vec3)
    fcount: wp.array(dtype=int)            # per fibre: its sides of the candidate pairs (own edge, other edge)
    fstart: wp.array(dtype=int)
    ffill: wp.array(dtype=int)
    flist: wp.array(dtype=wp.vec2i)


@wp.struct
class Diag:
    n_act: wp.array(dtype=int)             # active contact pairs of the last evaluation
    pen: wp.array(dtype=f64)               # largest overlap
    res: wp.array(dtype=f64)               # [0] largest |R| over free DOFs at the sweep's input, [1] largest scale term
    work: wp.array(dtype=f64)              # W_drag, W_rr_n, W_rr_f, W_clamp (booked in the residual passes, book = 1)
    book: int
    reldisp: wp.array(dtype=f64)           # [0] largest node displacement relative to the clamp motion since the list
    bad: wp.array(dtype=int)               # non-positive pivots met


# ------------------------------------------------------------------------------------------------ small helpers
@wp.func
def v32(a: vec3d):
    return wp.vec3(float(a[0]), float(a[1]), float(a[2]))


@wp.func
def v64(a: wp.vec3):
    return vec3d(f64(a[0]), f64(a[1]), f64(a[2]))


@wp.func
def cross_mat(a: wp.vec3):
    return wp.mat33(0.0, -a[2], a[1], a[2], 0.0, -a[0], -a[1], a[0], 0.0)


@wp.func
def ptransport(u: wp.vec3, t1: wp.vec3, t2: wp.vec3):
    b = wp.cross(t1, t2)
    nb = wp.length(b)
    if nb < 1.0e-12:
        return u
    b = b / nb
    n1 = wp.cross(t1, b)
    n2 = wp.cross(t2, b)
    return wp.dot(u, t1) * t2 + wp.dot(u, n1) * n2 + wp.dot(u, b) * b


@wp.func
def signed_angle(u: wp.vec3, v: wp.vec3, n: wp.vec3):
    w = wp.cross(u, v)
    a = wp.atan2(wp.length(w), wp.dot(u, v))
    if wp.dot(n, w) < 0.0:
        return -a
    return a


@wp.func
def rotate_axis_angle(v: wp.vec3, z: wp.vec3, th: float):
    if th == 0.0:
        return v
    c = wp.cos(th)
    s = wp.sin(th)
    return c * v + s * wp.cross(z, v) + wp.dot(z, v) * (1.0 - c) * z


@wp.func
def edge_frame(d1s: wp.array(dtype=vec3d), ts: wp.array(dtype=vec3d), e: int, t: wp.vec3):
    """Reference director of edge e transported from the start of the substep to the tangent t."""
    d = ptransport(v32(d1s[e]), v32(ts[e]), t)
    d = d - wp.dot(d, t) * t
    return wp.normalize(d)


@wp.func
def ref_delta(d1a: wp.vec3, ta: wp.vec3, d1b: wp.vec3, tb: wp.vec3, ref_old: float):
    """Change of the reference twist at a node over the substep (added to the stored float64 value)."""
    u = ptransport(d1a, ta, tb)
    u = rotate_axis_angle(u, tb, ref_old)
    return signed_angle(u, d1b, tb)


# ------------------------------------------------------------------------------------------------ elastic stencils (float32)
@wp.func
def put3(H: mat11, r0: int, c0: int, M: wp.mat33):
    for i in range(3):
        for j in range(3):
            H[r0 + i, c0 + j] = H[r0 + i, c0 + j] + M[i, j]
    return H


@wp.func
def assemble_dd(De2: wp.mat33, Df2: wp.mat33, DeDf: wp.mat33, DfDe: wp.mat33, The2: float, Thf2: float, DeThe: wp.vec3,
                DeThf: wp.vec3, DfThe: wp.vec3, DfThf: wp.vec3):
    H = mat11()
    H = put3(H, 0, 0, De2)
    H = put3(H, 0, 4, -De2 + DeDf)
    H = put3(H, 0, 8, -DeDf)
    H = put3(H, 4, 0, -De2 + DfDe)
    H = put3(H, 4, 4, De2 - DeDf - DfDe + Df2)
    H = put3(H, 4, 8, DeDf - Df2)
    H = put3(H, 8, 0, -DfDe)
    H = put3(H, 8, 4, DfDe - Df2)
    H = put3(H, 8, 8, Df2)
    H[3, 3] = The2
    H[7, 7] = Thf2
    for k in range(3):
        H[k, 3] = -DeThe[k]
        H[4 + k, 3] = DeThe[k] - DfThe[k]
        H[8 + k, 3] = DfThe[k]
        H[3, k] = H[k, 3]
        H[3, 4 + k] = H[4 + k, 3]
        H[3, 8 + k] = H[8 + k, 3]
        H[k, 7] = -DeThf[k]
        H[4 + k, 7] = DeThf[k] - DfThf[k]
        H[8 + k, 7] = DfThf[k]
        H[7, k] = H[k, 7]
        H[7, 4 + k] = H[4 + k, 7]
        H[7, 8 + k] = H[8 + k, 7]
    return H


@wp.func
def put_vec(g: vec11, k0: int, v: wp.vec3):
    for k in range(3):
        g[k0 + k] = v[k]
    return g


@wp.func
def grad_hess_bend(ee: wp.vec3, ef: wp.vec3, m1e: wp.vec3, m2e: wp.vec3, m1f: wp.vec3, m2f: wp.vec3, kb1: float, kb2: float,
                   l_i: float, EI: float, want_h: int):
    """Bending at the middle node of edges ee, ef (Jawed et al. 2018 gradEb_hessEb; der.grad_hess_bend)."""
    I3 = wp.identity(n=3, dtype=float)
    ne = wp.length(ee)
    nf = wp.length(ef)
    te = ee / ne
    tf = ef / nf
    chi = 1.0 + wp.dot(te, tf)
    tt = (te + tf) / chi
    d1t = (m1e + m1f) / chi
    d2t = (m2e + m2f) / chi
    kb = 2.0 * wp.cross(te, tf) / chi
    k1 = 0.5 * wp.dot(kb, m2e + m2f)
    k2 = -0.5 * wp.dot(kb, m1e + m1f)
    Dk1De = (-k1 * tt + wp.cross(tf, d2t)) / ne
    Dk1Df = (-k1 * tt - wp.cross(te, d2t)) / nf
    Dk2De = (-k2 * tt - wp.cross(tf, d1t)) / ne
    Dk2Df = (-k2 * tt + wp.cross(te, d1t)) / nf
    gk1 = vec11()
    gk2 = vec11()
    gk1 = put_vec(gk1, 0, -Dk1De)
    gk1 = put_vec(gk1, 4, Dk1De - Dk1Df)
    gk1 = put_vec(gk1, 8, Dk1Df)
    gk2 = put_vec(gk2, 0, -Dk2De)
    gk2 = put_vec(gk2, 4, Dk2De - Dk2Df)
    gk2 = put_vec(gk2, 8, Dk2Df)
    gk1[3] = -0.5 * wp.dot(kb, m1e)
    gk1[7] = -0.5 * wp.dot(kb, m1f)
    gk2[3] = -0.5 * wp.dot(kb, m2e)
    gk2[7] = -0.5 * wp.dot(kb, m2f)
    c0 = EI / l_i
    r1 = k1 - kb1
    r2 = k2 - kb2
    G = c0 * (r1 * gk1 + r2 * gk2)
    E = 0.5 * c0 * (r1 * r1 + r2 * r2)
    H = mat11()
    if want_h == 0:
        return G, H, E
    ne2 = ne * ne
    nf2 = nf * nf
    tto = wp.outer(tt, tt)
    a = wp.outer(wp.cross(tf, d2t), tt)
    b = wp.outer(kb, m2e)
    D2k1De2 = (2.0 * k1 * tto - a - wp.transpose(a)) / ne2 - k1 / (chi * ne2) * (I3 - wp.outer(te, te)) + (b + wp.transpose(b)) / (4.0 * ne2)
    c = wp.outer(wp.cross(te, d2t), tt)
    d = wp.outer(kb, m2f)
    D2k1Df2 = (2.0 * k1 * tto + c + wp.transpose(c)) / nf2 - k1 / (chi * nf2) * (I3 - wp.outer(tf, tf)) + (d + wp.transpose(d)) / (4.0 * nf2)
    D2k1DeDf = -k1 / (chi * ne * nf) * (I3 + wp.outer(te, tf)) + (2.0 * k1 * tto - a + wp.transpose(c) - cross_mat(d2t)) / (ne * nf)
    D2k1DfDe = wp.transpose(D2k1DeDf)
    a2 = wp.outer(wp.cross(tf, d1t), tt)
    b2 = wp.outer(kb, m1e)
    D2k2De2 = (2.0 * k2 * tto + a2 + wp.transpose(a2)) / ne2 - k2 / (chi * ne2) * (I3 - wp.outer(te, te)) - (b2 + wp.transpose(b2)) / (4.0 * ne2)
    c2 = wp.outer(wp.cross(te, d1t), tt)
    d2 = wp.outer(kb, m1f)
    D2k2Df2 = (2.0 * k2 * tto - c2 - wp.transpose(c2)) / nf2 - k2 / (chi * nf2) * (I3 - wp.outer(tf, tf)) - (d2 + wp.transpose(d2)) / (4.0 * nf2)
    D2k2DeDf = -k2 / (chi * ne * nf) * (I3 + wp.outer(te, tf)) + (2.0 * k2 * tto + a2 - wp.transpose(c2) + cross_mat(d1t)) / (ne * nf)
    D2k2DfDe = wp.transpose(D2k2DeDf)
    D2k1Dthe2 = -0.5 * wp.dot(kb, m2e)
    D2k1Dthf2 = -0.5 * wp.dot(kb, m2f)
    D2k2Dthe2 = 0.5 * wp.dot(kb, m1e)
    D2k2Dthf2 = 0.5 * wp.dot(kb, m1f)
    D2k1DeDthe = (0.5 * wp.dot(kb, m1e) * tt - wp.cross(tf, m1e) / chi) / ne
    D2k1DeDthf = (0.5 * wp.dot(kb, m1f) * tt - wp.cross(tf, m1f) / chi) / ne
    D2k1DfDthe = (0.5 * wp.dot(kb, m1e) * tt + wp.cross(te, m1e) / chi) / nf
    D2k1DfDthf = (0.5 * wp.dot(kb, m1f) * tt + wp.cross(te, m1f) / chi) / nf
    D2k2DeDthe = (0.5 * wp.dot(kb, m2e) * tt - wp.cross(tf, m2e) / chi) / ne
    D2k2DeDthf = (0.5 * wp.dot(kb, m2f) * tt - wp.cross(tf, m2f) / chi) / ne
    D2k2DfDthe = (0.5 * wp.dot(kb, m2e) * tt + wp.cross(te, m2e) / chi) / nf
    D2k2DfDthf = (0.5 * wp.dot(kb, m2f) * tt + wp.cross(te, m2f) / chi) / nf
    DD1 = assemble_dd(D2k1De2, D2k1Df2, D2k1DeDf, D2k1DfDe, D2k1Dthe2, D2k1Dthf2, D2k1DeDthe, D2k1DeDthf, D2k1DfDthe, D2k1DfDthf)
    DD2 = assemble_dd(D2k2De2, D2k2Df2, D2k2DeDf, D2k2DfDe, D2k2Dthe2, D2k2Dthf2, D2k2DeDthe, D2k2DeDthf, D2k2DfDthe, D2k2DfDthf)
    H = c0 * (wp.outer(gk1, gk1) + r1 * DD1 + wp.outer(gk2, gk2) + r2 * DD2)
    return G, H, E


@wp.func
def grad_hess_twist(ee: wp.vec3, ef: wp.vec3, mtw: float, mbar: float, l_i: float, GJ: float, want_h: int):
    """Twisting at the middle node (Jawed et al. 2018 gradEt_hessEt; der.grad_hess_twist); mtw the twist."""
    ne = wp.length(ee)
    nf = wp.length(ef)
    te = ee / ne
    tf = ef / nf
    chi = 1.0 + wp.dot(te, tf)
    tt = (te + tf) / chi
    kb = 2.0 * wp.cross(te, tf) / chi
    g = vec11()
    ga = -0.5 / ne * kb
    gc = 0.5 / nf * kb
    g = put_vec(g, 0, ga)
    g = put_vec(g, 8, gc)
    g = put_vec(g, 4, -(ga + gc))
    g[3] = -1.0
    g[7] = 1.0
    c0 = GJ / l_i
    r = mtw - mbar
    G = c0 * r * g
    E = 0.5 * c0 * r * r
    H = mat11()
    if want_h == 0:
        return G, H, E
    a = wp.outer(kb, te + tt)
    b = wp.outer(kb, tf + tt)
    D2mDe2 = -0.25 / (ne * ne) * (a + wp.transpose(a))
    D2mDf2 = -0.25 / (nf * nf) * (b + wp.transpose(b))
    D2mDeDf = 0.5 / (ne * nf) * (2.0 / chi * cross_mat(te) - wp.outer(kb, tt))
    D2mDfDe = wp.transpose(D2mDeDf)
    DD = mat11()
    DD = put3(DD, 0, 0, D2mDe2)
    DD = put3(DD, 0, 4, -D2mDe2 + D2mDeDf)
    DD = put3(DD, 4, 0, -D2mDe2 + D2mDfDe)
    DD = put3(DD, 4, 4, D2mDe2 - (D2mDeDf + D2mDfDe) + D2mDf2)
    DD = put3(DD, 0, 8, -D2mDeDf)
    DD = put3(DD, 8, 0, -D2mDfDe)
    DD = put3(DD, 8, 4, D2mDfDe - D2mDf2)
    DD = put3(DD, 4, 8, D2mDeDf - D2mDf2)
    DD = put3(DD, 8, 8, D2mDf2)
    H = c0 * (wp.outer(g, g) + r * DD)
    return G, H, E


@wp.func
def m44(M: wp.mat33, col: wp.vec3, row: wp.vec3, d: float):
    """The 4 x 4 block [[M, col], [row^T, d]] (a node's 3 positions and a twist)."""
    return mat44(M[0, 0], M[0, 1], M[0, 2], col[0], M[1, 0], M[1, 1], M[1, 2], col[1], M[2, 0], M[2, 1], M[2, 2], col[2],
                 row[0], row[1], row[2], d)


@wp.func
def bend_twist_blocks(ee: wp.vec3, ef: wp.vec3, m1e: wp.vec3, m2e: wp.vec3, m1f: wp.vec3, m2f: wp.vec3, kb1: float,
                      kb2: float, l_i: float, EI: float, mtw: float, mbar: float, GJ: float, want_h: int):
    """Bending and twisting at the middle node of edges ee, ef: the same gradient and Hessian as grad_hess_bend +
    grad_hess_twist (Jawed et al. 2018), returned as the parts of blocks a = (x_{i-1}, theta_{i-1}), b = (x_i, theta_i),
    c = (x_{i+1}): gradient Ga, Gb, Gc and Hessian blocks aa, ab, bb, bc, cc (the (a, c) block is the one dropped from
    the Newton matrix). want_h: 0 gradient only, 1 Gauss-Newton Hessian, 2 full Hessian."""
    I3 = wp.identity(n=3, dtype=float)
    ne = wp.length(ee)
    nf = wp.length(ef)
    te = ee / ne
    tf = ef / nf
    chi = 1.0 + wp.dot(te, tf)
    tt = (te + tf) / chi
    d1t = (m1e + m1f) / chi
    d2t = (m2e + m2f) / chi
    kb = 2.0 * wp.cross(te, tf) / chi
    k1 = 0.5 * wp.dot(kb, m2e + m2f)
    k2 = -0.5 * wp.dot(kb, m1e + m1f)
    Dk1De = (-k1 * tt + wp.cross(tf, d2t)) / ne
    Dk1Df = (-k1 * tt - wp.cross(te, d2t)) / nf
    Dk2De = (-k2 * tt - wp.cross(tf, d1t)) / ne
    Dk2Df = (-k2 * tt + wp.cross(te, d1t)) / nf
    g1a = vec4(-Dk1De[0], -Dk1De[1], -Dk1De[2], -0.5 * wp.dot(kb, m1e))
    g1b = vec4(Dk1De[0] - Dk1Df[0], Dk1De[1] - Dk1Df[1], Dk1De[2] - Dk1Df[2], -0.5 * wp.dot(kb, m1f))
    g1c = vec4(Dk1Df[0], Dk1Df[1], Dk1Df[2], 0.0)
    g2a = vec4(-Dk2De[0], -Dk2De[1], -Dk2De[2], -0.5 * wp.dot(kb, m2e))
    g2b = vec4(Dk2De[0] - Dk2Df[0], Dk2De[1] - Dk2Df[1], Dk2De[2] - Dk2Df[2], -0.5 * wp.dot(kb, m2f))
    g2c = vec4(Dk2Df[0], Dk2Df[1], Dk2Df[2], 0.0)
    c0 = EI / l_i
    r1 = k1 - kb1
    r2 = k2 - kb2
    # twist: gradient of the twist m (-1 on theta_e, +1 on theta_f)
    pa = -0.5 / ne * kb
    pc = 0.5 / nf * kb
    pb = -(pa + pc)
    tga = vec4(pa[0], pa[1], pa[2], -1.0)
    tgb = vec4(pb[0], pb[1], pb[2], 1.0)
    tgc = vec4(pc[0], pc[1], pc[2], 0.0)
    ct = GJ / l_i
    rt = mtw - mbar
    Ga = c0 * (r1 * g1a + r2 * g2a) + ct * rt * tga
    Gb = c0 * (r1 * g1b + r2 * g2b) + ct * rt * tgb
    Gc = c0 * (r1 * g1c + r2 * g2c) + ct * rt * tgc
    E = 0.5 * c0 * (r1 * r1 + r2 * r2) + 0.5 * ct * rt * rt
    Haa = mat44()
    Hab = mat44()
    Hbb = mat44()
    Hbc = mat44()
    Hcc = mat44()
    if want_h == 0:
        return Ga, Gb, Gc, Haa, Hab, Hbb, Hbc, Hcc, E
    if want_h == 1:
        # Gauss-Newton part only (outer products of the curvature and twist gradients): the dropped terms are
        # proportional to the strain deviations (kappa - kappa_bar) l and (m - m_bar), of order 1e-2 here
        Haa = c0 * (wp.outer(g1a, g1a) + wp.outer(g2a, g2a)) + ct * wp.outer(tga, tga)
        Hab = c0 * (wp.outer(g1a, g1b) + wp.outer(g2a, g2b)) + ct * wp.outer(tga, tgb)
        Hbb = c0 * (wp.outer(g1b, g1b) + wp.outer(g2b, g2b)) + ct * wp.outer(tgb, tgb)
        Hbc = c0 * (wp.outer(g1b, g1c) + wp.outer(g2b, g2c)) + ct * wp.outer(tgb, tgc)
        Hcc = c0 * (wp.outer(g1c, g1c) + wp.outer(g2c, g2c)) + ct * wp.outer(tgc, tgc)
        return Ga, Gb, Gc, Haa, Hab, Hbb, Hbc, Hcc, E
    ne2 = ne * ne
    nf2 = nf * nf
    tto = wp.outer(tt, tt)
    a = wp.outer(wp.cross(tf, d2t), tt)
    b = wp.outer(kb, m2e)
    c = wp.outer(wp.cross(te, d2t), tt)
    d = wp.outer(kb, m2f)
    a2 = wp.outer(wp.cross(tf, d1t), tt)
    b2 = wp.outer(kb, m1e)
    c2 = wp.outer(wp.cross(te, d1t), tt)
    d2 = wp.outer(kb, m1f)
    Pe = I3 - wp.outer(te, te)
    Pf = I3 - wp.outer(tf, tf)
    Ief = I3 + wp.outer(te, tf)
    # r1 D2k1 + r2 D2k2, block by block
    De2 = r1 * ((2.0 * k1 * tto - a - wp.transpose(a)) / ne2 - k1 / (chi * ne2) * Pe + (b + wp.transpose(b)) / (4.0 * ne2)) \
        + r2 * ((2.0 * k2 * tto + a2 + wp.transpose(a2)) / ne2 - k2 / (chi * ne2) * Pe - (b2 + wp.transpose(b2)) / (4.0 * ne2))
    Df2 = r1 * ((2.0 * k1 * tto + c + wp.transpose(c)) / nf2 - k1 / (chi * nf2) * Pf + (d + wp.transpose(d)) / (4.0 * nf2)) \
        + r2 * ((2.0 * k2 * tto - c2 - wp.transpose(c2)) / nf2 - k2 / (chi * nf2) * Pf - (d2 + wp.transpose(d2)) / (4.0 * nf2))
    DeDf = r1 * (-k1 / (chi * ne * nf) * Ief + (2.0 * k1 * tto - a + wp.transpose(c) - cross_mat(d2t)) / (ne * nf)) \
        + r2 * (-k2 / (chi * ne * nf) * Ief + (2.0 * k2 * tto + a2 - wp.transpose(c2) + cross_mat(d1t)) / (ne * nf))
    DfDe = wp.transpose(DeDf)
    The2 = r1 * (-0.5 * wp.dot(kb, m2e)) + r2 * (0.5 * wp.dot(kb, m1e))
    Thf2 = r1 * (-0.5 * wp.dot(kb, m2f)) + r2 * (0.5 * wp.dot(kb, m1f))
    DeThe = r1 * (0.5 * wp.dot(kb, m1e) * tt - wp.cross(tf, m1e) / chi) / ne + r2 * (0.5 * wp.dot(kb, m2e) * tt - wp.cross(tf, m2e) / chi) / ne
    DeThf = r1 * (0.5 * wp.dot(kb, m1f) * tt - wp.cross(tf, m1f) / chi) / ne + r2 * (0.5 * wp.dot(kb, m2f) * tt - wp.cross(tf, m2f) / chi) / ne
    DfThe = r1 * (0.5 * wp.dot(kb, m1e) * tt + wp.cross(te, m1e) / chi) / nf + r2 * (0.5 * wp.dot(kb, m2e) * tt + wp.cross(te, m2e) / chi) / nf
    DfThf = r1 * (0.5 * wp.dot(kb, m1f) * tt + wp.cross(te, m1f) / chi) / nf + r2 * (0.5 * wp.dot(kb, m2f) * tt + wp.cross(te, m2f) / chi) / nf
    z3 = wp.vec3(0.0)
    Baa = m44(De2, -DeThe, -DeThe, The2)
    Bab = m44(-De2 + DeDf, -DeThf, DeThe - DfThe, 0.0)
    Bbb = m44(De2 - DeDf - DfDe + Df2, DeThf - DfThf, DeThf - DfThf, Thf2)
    Bbc = m44(DeDf - Df2, z3, DfThf, 0.0)
    Bcc = m44(Df2, z3, z3, 0.0)
    # twist second derivatives (x blocks only)
    at = wp.outer(kb, te + tt)
    bt = wp.outer(kb, tf + tt)
    T2e = -0.25 / ne2 * (at + wp.transpose(at))
    T2f = -0.25 / nf2 * (bt + wp.transpose(bt))
    Tef = 0.5 / (ne * nf) * (2.0 / chi * cross_mat(te) - wp.outer(kb, tt))
    Tfe = wp.transpose(Tef)
    Taa = m44(T2e, z3, z3, 0.0)
    Tab = m44(-T2e + Tef, z3, z3, 0.0)
    Tbb = m44(T2e - (Tef + Tfe) + T2f, z3, z3, 0.0)
    Tbc = m44(Tef - T2f, z3, z3, 0.0)
    Tcc = m44(T2f, z3, z3, 0.0)
    Haa = c0 * (wp.outer(g1a, g1a) + wp.outer(g2a, g2a) + Baa) + ct * (wp.outer(tga, tga) + rt * Taa)
    Hab = c0 * (wp.outer(g1a, g1b) + wp.outer(g2a, g2b) + Bab) + ct * (wp.outer(tga, tgb) + rt * Tab)
    Hbb = c0 * (wp.outer(g1b, g1b) + wp.outer(g2b, g2b) + Bbb) + ct * (wp.outer(tgb, tgb) + rt * Tbb)
    Hbc = c0 * (wp.outer(g1b, g1c) + wp.outer(g2b, g2c) + Bbc) + ct * (wp.outer(tgb, tgc) + rt * Tbc)
    Hcc = c0 * (wp.outer(g1c, g1c) + wp.outer(g2c, g2c) + Bcc) + ct * (wp.outer(tgc, tgc) + rt * Tcc)
    return Ga, Gb, Gc, Haa, Hab, Hbb, Hbc, Hcc, E


# ------------------------------------------------------------------------------------------------ drag (float32)
@wp.func
def drag_phi_c(u: float, k: float, a: float, cb: float, cc: float):
    """drag_phi with the per-fibre constants k = rho_a d / 2, a = rho_a d / mu_a, cb = 6.8 a^-0.89, cc = 1.96 a^-0.5."""
    if u <= 0.0:
        return wp.vec2(0.0, 0.0)
    u011 = wp.exp(0.11 * wp.log(u))
    su = wp.sqrt(u)
    Re = a * u
    den = 1.0 + 3.64e-7 * Re * Re
    phi = k * (1.18 * u * u + cb * u * u011 + cc * u * su - 4.0e-4 * a * u * u * u / den)
    dphi = k * (2.36 * u + 1.11 * cb * u011 + 1.5 * cc * su
                - 4.0e-4 * a * (3.0 * u * u * den - u * u * u * 2.0 * 3.64e-7 * a * a * u) / (den * den))
    return wp.vec2(phi, dphi)


# ------------------------------------------------------------------------------------------------ friction (float32)
@wp.func
def friction_f(vrel: wp.vec3, n: wp.vec3, fn: float, mu: float, K2: float):
    vT = vrel - wp.dot(vrel, n) * n
    u = wp.length(vT)
    x = 0.5 * K2 * u
    g = wp.tanh(x)
    if u > 0.0:
        return -mu * fn * g * (vT / u)
    return wp.vec3(0.0)


@wp.func
def friction_k(vrel: wp.vec3, n: wp.vec3, fn: float, mu: float, K2: float, dt: float):
    """-dF/dx of the regularised Coulomb force at a fixed normal and normal force (symmetric; the exact tangent, as
    the reference; tried and rejected: the chord gamma / u and the mean of both, research.md 8.4)."""
    vT = vrel - wp.dot(vrel, n) * n
    u = wp.length(vT)
    x = 0.5 * K2 * u
    g = wp.tanh(x)
    gu = 0.0
    if x < 1.0e-4:
        gu = 0.5 * K2 * (1.0 - x * x / 3.0)
    else:
        gu = g / u
    dg = 0.5 * K2 * (1.0 - g * g)
    P = wp.identity(n=3, dtype=float) - wp.outer(n, n)
    if u > 0.0:
        vh = vT / u
        return mu * fn * ((dg - gu) * wp.outer(vh, vh) + gu * P) / dt
    return mu * fn * gu * P / dt


# ------------------------------------------------------------------------------------------------ 4x4 block helpers
@wp.func
def m44_from33(M: wp.mat33):
    return mat44(M[0, 0], M[0, 1], M[0, 2], 0.0, M[1, 0], M[1, 1], M[1, 2], 0.0, M[2, 0], M[2, 1], M[2, 2], 0.0,
                 0.0, 0.0, 0.0, 0.0)


@wp.func
def pivot(s: float):
    """Square root of a Cholesky pivot; a non-positive pivot (never expected at the substeps used) is replaced by its
    absolute value and reported by the caller through the sign test."""
    return wp.sqrt(wp.max(wp.abs(s), 1.0e-30))


@wp.func
def chol44(B: mat44):
    """Cholesky factor of a symmetric 4 x 4 block, unrolled, float32 (Warp's 4 x 4 inverse uses float64 cofactors, slow
    on GeForce GPUs). Returns the factor and the number of non-positive pivots met."""
    bad = int(0)
    s0 = B[0, 0]
    if s0 <= 0.0:
        bad = bad + 1
    l00 = pivot(s0)
    i0 = 1.0 / l00
    l10 = B[1, 0] * i0
    l20 = B[2, 0] * i0
    l30 = B[3, 0] * i0
    s1 = B[1, 1] - l10 * l10
    if s1 <= 0.0:
        bad = bad + 1
    l11 = pivot(s1)
    i1 = 1.0 / l11
    l21 = (B[2, 1] - l20 * l10) * i1
    l31 = (B[3, 1] - l30 * l10) * i1
    s2 = B[2, 2] - l20 * l20 - l21 * l21
    if s2 <= 0.0:
        bad = bad + 1
    l22 = pivot(s2)
    i2 = 1.0 / l22
    l32 = (B[3, 2] - l30 * l20 - l31 * l21) * i2
    s3 = B[3, 3] - l30 * l30 - l31 * l31 - l32 * l32
    if s3 <= 0.0:
        bad = bad + 1
    l33 = pivot(s3)
    i3 = 1.0 / l33
    # store the factor with the reciprocals of its diagonal on the diagonal
    L = mat44(i0, 0.0, 0.0, 0.0, l10, i1, 0.0, 0.0, l20, l21, i2, 0.0, l30, l31, l32, i3)
    return L, bad


@wp.func
def chol_solve(L: mat44, b: vec4):
    y0 = b[0] * L[0, 0]
    y1 = (b[1] - L[1, 0] * y0) * L[1, 1]
    y2 = (b[2] - L[2, 0] * y0 - L[2, 1] * y1) * L[2, 2]
    y3 = (b[3] - L[3, 0] * y0 - L[3, 1] * y1 - L[3, 2] * y2) * L[3, 3]
    x3 = y3 * L[3, 3]
    x2 = (y2 - L[3, 2] * x3) * L[2, 2]
    x1 = (y1 - L[2, 1] * x2 - L[3, 1] * x3) * L[1, 1]
    x0 = (y0 - L[1, 0] * x1 - L[2, 0] * x2 - L[3, 0] * x3) * L[0, 0]
    return vec4(x0, x1, x2, x3)


@wp.func
def chol_solve_m(L: mat44, C: mat44):
    c0 = chol_solve(L, vec4(C[0, 0], C[1, 0], C[2, 0], C[3, 0]))
    c1 = chol_solve(L, vec4(C[0, 1], C[1, 1], C[2, 1], C[3, 1]))
    c2 = chol_solve(L, vec4(C[0, 2], C[1, 2], C[2, 2], C[3, 2]))
    c3 = chol_solve(L, vec4(C[0, 3], C[1, 3], C[2, 3], C[3, 3]))
    return mat44(c0[0], c1[0], c2[0], c3[0], c0[1], c1[1], c2[1], c3[1], c0[2], c1[2], c2[2], c3[2], c0[3], c1[3], c2[3], c3[3])


@wp.func
def scale44(M: mat44, sr: float, sc: float):
    """Row 3 times sr, column 3 times sc."""
    return wp.diag(vec4(1.0, 1.0, 1.0, sr)) * M * wp.diag(vec4(1.0, 1.0, 1.0, sc))


# ------------------------------------------------------------------------------------------------ kernels: substep setup
@wp.func
def so3_exp(w: vec3d):
    th = wp.length(w)
    if th < f64(1.0e-15):
        return wp.identity(n=3, dtype=f64)
    k = w / th
    K = mat33d(f64(0.0), -k[2], k[1], k[2], f64(0.0), -k[0], -k[1], k[0], f64(0.0))
    return wp.identity(n=3, dtype=f64) + wp.sin(th) * K + (f64(1.0) - wp.cos(th)) * K * K


@wp.func
def so3_log(R: mat33d):
    c = wp.clamp(f64(0.5) * (R[0, 0] + R[1, 1] + R[2, 2] - f64(1.0)), f64(-1.0), f64(1.0))
    th = wp.acos(c)
    w = f64(0.5) * vec3d(R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1])
    if th < f64(1.0e-9):
        return w
    return w * th / wp.sin(th)


@wp.func
def interp_pose_R(R0: mat33d, R1: mat33d, s: f64):
    return R0 * so3_exp(s * so3_log(wp.transpose(R0) * R1))


@wp.kernel
def k_poses(pose: wp.array(dtype=mat33d), ppos: wp.array(dtype=vec3d), nsub: int, Rs: wp.array(dtype=mat33d),
            ps: wp.array(dtype=vec3d)):
    """Clamp pose at the end of every substep (fractions k / nsub of the step), interpolated as the reference
    (geodesic rotation, linear position)."""
    k = wp.tid()
    if k <= nsub:
        fb = f64(k) / f64(nsub)
        Rk = interp_pose_R(pose[0], pose[1], fb)
        pk = (f64(1.0) - fb) * ppos[0] + fb * ppos[1]
        Rs[k] = Rk
        ps[k] = pk


@wp.kernel
def k_predict(R: Rods, Rs: wp.array(dtype=mat33d), ps: wp.array(dtype=vec3d), kb: int):
    """Start of a substep: save the start state, initial guess (constant acceleration), clamp targets at fraction fb."""
    g = wp.tid()
    i = g // R.nf
    f = g - i * R.nf
    dt = R.dt
    R.x0[g] = R.x[g]
    xg = R.x[g] + dt * R.v[g] + dt * dt * R.ax[g]
    if i < R.ne:
        e = g
        R.th0[e] = R.th[e]
        R.th[e] = R.th[e] + dt * R.w[e] + dt * dt * R.ath[e]
    if i == 0 or i == 1:
        # clamp pose at the end of the substep (interpolated between the step's start and end poses)
        Rc = Rs[kb]
        pc = ps[kb]
        X0 = pc + Rc * R.clX0[f]
        X1 = pc + Rc * R.clX1[f]
        if i == 0:
            xg = X0
            t0 = wp.normalize(X1 - X0)
            e0 = f
            d1 = ptransport(v32(R.d1s[e0]), v32(R.ts[e0]), v32(t0))
            d1 = wp.normalize(d1 - wp.dot(d1, v32(t0)) * v32(t0))
            m1d = Rc * R.clm1[f]
            m1d = m1d - wp.dot(m1d, t0) * t0
            m1 = v32(wp.normalize(m1d))
            th = f64(signed_angle(d1, m1, v32(t0)))
            th_old = R.th0[e0]
            two_pi = f64(2.0 * 3.141592653589793)
            th = th + two_pi * wp.round((th_old - th) / two_pi)
            R.th[e0] = th
        else:
            xg = X1
    R.x[g] = xg


# ------------------------------------------------------------------------------------------------ kernels: assembly
@wp.func
def closest_segments(u1: vec3d, w0: vec3d, w1: vec3d):
    """Ericson 2005 Sec. 5.1.9 for segments (0, u1) and (w0, w1): s, t and the free flags (as the reference)."""
    d1 = u1
    d2 = w1 - w0
    r = -w0
    a = wp.dot(d1, d1)
    e = wp.dot(d2, d2)
    ff = wp.dot(d2, r)
    c = wp.dot(d1, r)
    b = wp.dot(d1, d2)
    den = a * e - b * b
    s = f64(0.0)
    s_fixed = int(0)
    if den > f64(1.0e-10) * a * e:
        s = wp.clamp((b * ff - c * e) / den, f64(0.0), f64(1.0))
    else:
        s = f64(0.0)
        s_fixed = 1
    t = (b * s + ff) / e
    if t < f64(0.0):
        t = f64(0.0)
        s = wp.clamp(-c / a, f64(0.0), f64(1.0))
        s_fixed = 0
    elif t > f64(1.0):
        t = f64(1.0)
        s = wp.clamp((b - c) / a, f64(0.0), f64(1.0))
        s_fixed = 0
    sf = int(0)
    tf = int(0)
    if s_fixed == 0 and s > f64(0.0) and s < f64(1.0):
        sf = 1
    if t > f64(0.0) and t < f64(1.0):
        tf = 1
    return s, t, sf, tf


@wp.func
def seg_dist32(u1: wp.vec3, w0: wp.vec3, w1: wp.vec3):
    """A lower bound of the distance of segments (0, u1) and (w0, w1), float32 (cheap rejection of far candidates;
    the clamping of closest_segments). For nearly parallel segments (sin^2 of their angle below 1e-6, not resolved in
    float32) the fallback pair is an endpoint pair, whose distance exceeds the minimum by at most |u1| sin(angle):
    that bound is subtracted."""
    d2 = w1 - w0
    a = wp.dot(u1, u1)
    e = wp.dot(d2, d2)
    ff = -wp.dot(d2, w0)
    c = -wp.dot(u1, w0)
    b = wp.dot(u1, d2)
    den = a * e - b * b
    s = 0.0
    slack = float(0.0)
    if den > 1.0e-6 * a * e:
        s = wp.clamp((b * ff - c * e) / den, 0.0, 1.0)
    else:
        slack = 1.0e-3 * wp.sqrt(a)
    t = (b * s + ff) / e
    if t < 0.0:
        t = 0.0
        s = wp.clamp(-c / a, 0.0, 1.0)
    elif t > 1.0:
        t = 1.0
        s = wp.clamp((b - c) / a, 0.0, 1.0)
    return wp.length(s * u1 - w0 - t * d2) - slack


# ------------------------------------------------------------------------------------------------ kernels: per-fibre solve
PCR_N = 64                                  # rows per fibre in the parallel cyclic reduction (nodes padded)
PCR_LEVELS = 6


@wp.func_native("__syncthreads();")
def block_sync(dummy: int): ...


# block shared memory through native snippets (Warp has no per-thread shared-memory indexing): a pointer to the
# kernel's one static shared array (sh_block below), element stores, loads and atomic adds
@wp.func_native("((float*)p)[k] = v;")
def sh_st(p: wp.uint64, k: int, v: float): ...


@wp.func_native("return ((float*)p)[k];")
def sh_ld(p: wp.uint64, k: int) -> float: ...


@wp.func
def st44(p: wp.uint64, o: int, M: mat44):
    sh_st(p, o + 0, M[0, 0])
    sh_st(p, o + 1, M[0, 1])
    sh_st(p, o + 2, M[0, 2])
    sh_st(p, o + 3, M[0, 3])
    sh_st(p, o + 4, M[1, 0])
    sh_st(p, o + 5, M[1, 1])
    sh_st(p, o + 6, M[1, 2])
    sh_st(p, o + 7, M[1, 3])
    sh_st(p, o + 8, M[2, 0])
    sh_st(p, o + 9, M[2, 1])
    sh_st(p, o + 10, M[2, 2])
    sh_st(p, o + 11, M[2, 3])
    sh_st(p, o + 12, M[3, 0])
    sh_st(p, o + 13, M[3, 1])
    sh_st(p, o + 14, M[3, 2])
    sh_st(p, o + 15, M[3, 3])


@wp.func
def ld44(p: wp.uint64, o: int):
    return mat44(sh_ld(p, o + 0), sh_ld(p, o + 1), sh_ld(p, o + 2), sh_ld(p, o + 3), sh_ld(p, o + 4), sh_ld(p, o + 5),
                 sh_ld(p, o + 6), sh_ld(p, o + 7), sh_ld(p, o + 8), sh_ld(p, o + 9), sh_ld(p, o + 10), sh_ld(p, o + 11),
                 sh_ld(p, o + 12), sh_ld(p, o + 13), sh_ld(p, o + 14), sh_ld(p, o + 15))


@wp.func
def st3(p: wp.uint64, o: int, v: wp.vec3):
    sh_st(p, o + 0, v[0])
    sh_st(p, o + 1, v[1])
    sh_st(p, o + 2, v[2])


@wp.func
def ld3(p: wp.uint64, o: int):
    return wp.vec3(sh_ld(p, o + 0), sh_ld(p, o + 1), sh_ld(p, o + 2))


@wp.func
def st4(p: wp.uint64, o: int, v: vec4):
    sh_st(p, o + 0, v[0])
    sh_st(p, o + 1, v[1])
    sh_st(p, o + 2, v[2])
    sh_st(p, o + 3, v[3])


@wp.func
def ld4(p: wp.uint64, o: int):
    return vec4(sh_ld(p, o + 0), sh_ld(p, o + 1), sh_ld(p, o + 2), sh_ld(p, o + 3))



# ------------------------------------------------------------------------------------------------ fused sweep (one block per fibre)
ROW = 36                                    # block row i (accumulated with shared atomics): diagonal block B (16), coupling
                                            # C to row i + 1 (16), residual G (4); reused by the reduction (PA, PC, Pr)
FRM = PCR_N * ROW                           # frames of edge i: edge vector, d1, m1, m2 (12 floats)
SH_FLOATS = FRM + PCR_N * 12                # 12 kB per fibre (block): several fibres resident per multiprocessor


@wp.func_native(f"__shared__ float hair_sh[{SH_FLOATS}]; return (uint64_t)hair_sh;")
def sh_block(dummy: int) -> wp.uint64: ...


@wp.func_native("atomicAdd(((float*)p) + k, v);")
def sh_add(p: wp.uint64, k: int, v: float): ...


@wp.func
def add33in44(p: wp.uint64, o: int, M: wp.mat33):
    """Atomic add of a 3 x 3 block into the position block of a 4 x 4 block row (contacts: several pairs per node)."""
    for a in range(3):
        for b in range(3):
            sh_add(p, o + 4 * a + b, M[a, b])


@wp.kernel
def k_sweep(R: Rods, C: Contact, D: Diag, mode: int, last: int, reac: wp.array(dtype=vec3d), clp: wp.array(dtype=vec3d),
            gout: wp.array(dtype=vec4), fuse: int, xs: wp.array(dtype=vec3d), vs: wp.array(dtype=vec3d),
            as_: wp.array(dtype=vec3d), tk: f64, Rs: wp.array(dtype=mat33d), ps: wp.array(dtype=vec3d), kb: int):
    """One sweep for fibre f (thread block of PCR_N threads; thread i owns node i, edge i and block row i):
    the node stencils into shared memory, the fibre's contact pairs (its side of each; the other fibre frozen at the
    sweep's input) into shared accumulators, the block rows, then the block-tridiagonal solve by parallel cyclic
    reduction; xo = x + dq. mode 0: residual only (largest free residual, clamp reactions, work booking).
    fuse: the last sweep of a substep that is not the step's last also ends the substep (the work of k_end with predict,
    for the fibre's own nodes: velocities, frames, the start of the next substep into x0n, xo, tho)."""
    tid = wp.tid()
    f = tid // PCR_N
    i = tid - f * PCR_N
    nf = R.nf
    nn = R.nn
    ne = R.ne
    want_h = mode
    sh = sh_block(0)
    g = i * nf + f
    ro = i * ROW
    Ga = vec4()
    Gb = vec4()
    Gc = vec4()
    Haa = mat44()
    Hab = mat44()
    Hbb = mat44()
    Hbc = mat44()
    Hcc = mat44()
    dt = R.dt
    idt = R.idt
    idt2 = R.idt2
    fo = FRM + i * 12
    xi = vec3d()
    dxi = vec3d()
    # ---------------- phase A: inertia, gravity, stretching of edge i, the frames of edge i (shared)
    if i < nn:
        xi = R.x[g]
        dxi = xi - R.x0[g]
        # inertia and gravity: the cancelling difference x - x0 - dt v in float64, the rest float32
        m = float(R.mass_x[g])
        rx = (m * idt2) * v32(dxi - dt * R.v[g]) - m * v32(R.grav)
        Gb = vec4(rx[0], rx[1], rx[2], 0.0)
        mk = m * idt2
        Hbb = wp.diag(vec4(mk, mk, mk, 0.0))
        if i < ne:
            mt = float(R.mass_t[g])
            th = R.th[g]
            Gb[3] = (mt * idt2) * float(th - R.th0[g] - dt * R.w[g])
            Hbb[3, 3] = mt * idt2
            # stretching of edge i: the strain from |e|^2 - lb^2 in float64 (strains of 1e-7), the rest float32
            ev = R.x[g + nf] - xi
            lb = R.l_bar[g]
            dl2 = wp.dot(ev, ev) - lb * lb
            ev32 = v32(ev)
            L = wp.length(ev32)
            t32 = ev32 / L
            lb32 = float(lb)
            eps = float(dl2) / (lb32 * (L + lb32))
            EA = float(R.EA[f])
            g1 = EA * eps * t32
            Gb = Gb - vec4(g1[0], g1[1], g1[2], 0.0)
            Gc = vec4(g1[0], g1[1], g1[2], 0.0)
            if want_h != 0:
                tt = wp.outer(t32, t32)
                H11 = m44_from33(EA * (tt / lb32 + (eps / L) * (wp.identity(n=3, dtype=float) - tt)))
                Hbb = Hbb + H11
                Hcc = H11
                Hbc = -H11
            # reference director transported to the iterate, material frame
            d1 = edge_frame(R.d1s, R.ts, g, t32)
            d2 = wp.cross(t32, d1)
            cth = wp.cos(float(th))
            sth = wp.sin(float(th))
            st3(sh, fo, ev32)
            st3(sh, fo + 3, d1)
            st3(sh, fo + 6, cth * d1 + sth * d2)
            st3(sh, fo + 9, -sth * d1 + cth * d2)
    block_sync(0)
    # ---------------- phase B: drag on node i, bending and twisting at node i (frames of edges i - 1, i)
    if i < nn:
        if R.air != 0:
            tn = wp.vec3(0.0)
            if i == 0:
                tn = wp.normalize(ld3(sh, fo))
            elif i == ne:
                tn = wp.normalize(ld3(sh, fo - 12))
            else:
                tn = wp.normalize(wp.normalize(ld3(sh, fo - 12)) + wp.normalize(ld3(sh, fo)))
            vel = idt * v32(dxi)
            Ln = R.node_len[g]
            dc = R.dragc[f]
            vt = wp.dot(vel, tn)
            vn = vel - vt * tn
            fd = wp.vec3(0.0)
            Kd = wp.mat33(0.0)
            un = wp.length(vn)
            if un > 0.0:
                pd = drag_phi_c(un, dc[0], dc[1], dc[2], dc[3])
                uh = vn / un
                fd = fd - Ln * pd[0] * uh
                uu = wp.outer(uh, uh)
                Kd = Kd + Ln * (pd[1] * uu + pd[0] / un * (wp.identity(n=3, dtype=float) - wp.outer(tn, tn) - uu))
            ut = wp.abs(vt)
            if ut > 0.0:
                pt = drag_phi_c(ut, dc[0], dc[1], dc[2], dc[3])
                fd = fd - 0.5 * Ln * pt[0] * wp.sign(vt) * tn
                Kd = Kd + 0.5 * Ln * pt[1] * wp.outer(tn, tn)
            Gb = Gb - vec4(fd[0], fd[1], fd[2], 0.0)
            if want_h != 0:
                Hbb = Hbb + m44_from33(Kd * idt)
            if D.book != 0:
                wp.atomic_add(D.work, 0, wp.dot(v64(fd), dxi))
        if i >= 1 and i < ne:
            ee = ld3(sh, fo - 12)
            ef = ld3(sh, fo)
            te = wp.normalize(ee)
            tf = wp.normalize(ef)
            d1e = ld3(sh, fo - 9)
            d1f = ld3(sh, fo + 3)
            refo = R.refs[g]
            dref = ref_delta(d1e, te, d1f, tf, float(refo))
            mtw = float(R.th[g] - R.th[g - nf] + refo) + dref
            kbr = R.kbar[g]
            hm = want_h
            if want_h != 0:
                hm = R.hess
            bGa, bGb, bGc, bHaa, bHab, bHbb, bHbc, bHcc, bE = bend_twist_blocks(
                ee, ef, ld3(sh, fo - 6), ld3(sh, fo - 3), ld3(sh, fo + 6), ld3(sh, fo + 9), kbr[0], kbr[1], R.l_vor[g],
                R.EI[f], mtw, R.mbar[g], R.GJ[f], hm)
            Ga = bGa
            Gb = Gb + bGb
            Gc = Gc + bGc
            if want_h != 0:
                Haa = bHaa
                Hab = bHab
                Hbb = Hbb + bHbb
                Hbc = Hbc + bHbc
                Hcc = Hcc + bHcc
    # node-thread i's contributions to block rows i (b), i - 1 (a), i + 1 (c), in three stages with one writer per row
    # each (float atomics on shared memory are compare-and-swap loops on this GPU)
    st44(sh, ro, Hbb)
    st44(sh, ro + 16, Hbc)
    st4(sh, ro + 32, Gb)
    block_sync(0)
    if i >= 1 and i < nn:
        st44(sh, ro - ROW, ld44(sh, ro - ROW) + Haa)
        st44(sh, ro - ROW + 16, ld44(sh, ro - ROW + 16) + Hab)
        st4(sh, ro - ROW + 32, ld4(sh, ro - ROW + 32) + Ga)
    block_sync(0)
    if i + 1 < nn:
        st44(sh, ro + ROW, ld44(sh, ro + ROW) + Hcc)
        st4(sh, ro + ROW + 32, ld4(sh, ro + ROW + 32) + Gc)
    block_sync(0)
    # ---------------- contacts of this fibre (its side of each candidate pair)
    cs = C.fstart[f]
    cn = C.fcount[f]
    kk = i
    dt = R.dt
    while kk < cn:
        ent = C.flist[cs + kk]             # (own edge, other edge)
        kk = kk + PCR_N
        side = 0
        ea = ent[0]
        eb = ent[1]
        ja = ea // nf
        fa = ea - ja * nf
        jb = eb // nf
        fb = eb - jb * nf
        A0 = ea
        B0 = eb
        xa0 = R.x[A0]
        u1 = R.x[A0 + nf] - xa0
        w0 = R.x[B0] - xa0
        w1 = R.x[B0 + nf] - xa0
        rr = R.radius[fa] + R.radius[fb]
        if seg_dist32(v32(u1), v32(w0), v32(w1)) > float(rr + C.reach) + 1.0e-6:
            continue
        s, t, sfree, tfree = closest_segments(u1, w0, w1)
        dvec = s * u1 - w0 - t * (w1 - w0)
        Dd = wp.length(dvec)
        delta = rr - Dd
        if C.K1 * delta < f64(-20.0):
            continue
        # smooth penalty (float32: the overlap itself is a float64 difference)
        K1 = float(C.K1)
        z = K1 * float(delta)
        spv = float(0.0)
        if z > 30.0:
            spv = float(delta) + wp.log(1.0 + wp.exp(-z)) / K1
        else:
            spv = wp.log(1.0 + wp.exp(z)) / K1
        sig = 1.0 / (1.0 + wp.exp(-z))
        fn = float(C.k) * spv * sig
        nrm = v32(dvec / Dd)
        cw = wp.vec4(float(f64(1.0) - s), float(s), float(-(f64(1.0) - t)), float(-t))
        Ff = wp.vec3(0.0)
        vr = wp.vec3(0.0)
        if C.mu > 0.0:
            vr = v32((f64(cw[0]) * (R.x[A0] - R.x0[A0]) + f64(cw[1]) * (R.x[A0 + nf] - R.x0[A0 + nf])
                      + f64(cw[2]) * (R.x[B0] - R.x0[B0]) + f64(cw[3]) * (R.x[B0 + nf] - R.x0[B0 + nf])) / dt)
            Ff = friction_f(vr, nrm, float(fn), C.mu, C.K2)
        fn32 = float(fn)
        if ea < eb and mode == 0:          # each pair once
            wp.atomic_add(D.n_act, 0, 1)
            wp.atomic_max(D.pen, 0, delta)
        jown = ja
        n0 = A0
        if side == 1:
            jown = jb
            n0 = B0
        c0 = cw[2 * side]
        c1 = cw[2 * side + 1]
        F0 = fn32 * c0 * nrm + c0 * Ff
        F1 = fn32 * c1 * nrm + c1 * Ff
        o0 = jown * ROW
        o1 = (jown + 1) * ROW
        for k in range(3):                 # the residual takes minus the contact force
            sh_add(sh, o0 + 32 + k, -F0[k])
            sh_add(sh, o1 + 32 + k, -F1[k])
        if D.book != 0:
            d0 = R.x[n0] - R.x0[n0]
            d1v = R.x[n0 + nf] - R.x0[n0 + nf]
            wp.atomic_add(D.work, 1, wp.dot(v64(fn32 * c0 * nrm), d0) + wp.dot(v64(fn32 * c1 * nrm), d1v))
            wp.atomic_add(D.work, 2, wp.dot(v64(c0 * Ff), d0) + wp.dot(v64(c1 * Ff), d1v))
        if want_h == 0:
            continue
        # own blocks of the contact Jacobian (3 x 3 per own node pair): the Gauss-Newton part of the IMC normal force,
        # k (sig^2 + spv dsig) g g^T (g = cw (x) n, the distance gradient); the geometric part - k spv sig Hd (force
        # times the curvature of the distance, relative order delta / D ~ 1e-2; for nearly parallel fibres its
        # closest-point term grows like 1 / sin^2 of their angle and is not resolved in float32) is left out of the
        # Newton matrix (the residual is exact)
        nn3 = wp.outer(nrm, nrm)
        dsig = K1 * sig * (1.0 - sig)
        an = float(C.k) * (sig * sig + spv * dsig)
        K00 = an * c0 * c0 * nn3
        K11 = an * c1 * c1 * nn3
        K01 = an * c0 * c1 * nn3
        Kf3 = wp.mat33(0.0)
        if C.mu > 0.0:
            Kf3 = friction_k(vr, nrm, fn32, C.mu, C.K2, float(dt))
        # each side takes its share of the pair's correction (Jacobi between the fibres): the pair's blocks count
        # split times in each fibre's matrix (2: an isolated pair's relative motion in one sweep, no overshoot)
        add33in44(sh, o0, C.split * (K00 + c0 * c0 * Kf3))
        add33in44(sh, o1, C.split * (K11 + c1 * c1 * Kf3))
        add33in44(sh, o0 + 16, C.split * (K01 + c0 * c1 * Kf3))
    block_sync(0)
    # ---------------- block row i
    sg = R.sig[f]
    B = wp.identity(n=4, dtype=float)
    Cr = mat44()
    G = vec4()
    if i < nn:
        B = ld44(sh, ro)
        Cr = ld44(sh, ro + 16)
        G = ld4(sh, ro + 32)
        if mode == 0:
            gout[g] = G                    # the residual row (before the clamp rows are replaced)
        if mode == 0 and i < 2:
            # clamp reaction of node i (the residual at the clamped DOFs, before the clamp rows are replaced)
            fr = -vec3d(f64(G[0]), f64(G[1]), f64(G[2]))
            xi = R.x[g]
            T = wp.cross(xi - clp[0], fr)
            if i == 0:
                T = T + f64(-G[3]) * wp.normalize(R.x[g + nf] - xi)
            reac[2 * (2 * f + i)] = fr
            reac[2 * (2 * f + i) + 1] = T
            if D.book != 0:                # work of the clamp on the fibre: residual times the clamped increments
                wcl = wp.dot(vec3d(f64(G[0]), f64(G[1]), f64(G[2])), xi - R.x0[g])
                if i == 0:
                    wcl = wcl + f64(G[3]) * (R.th[g] - R.th0[g])
                wp.atomic_add(D.work, 3, wcl)
        if i == nn - 1:
            P4 = wp.diag(vec4(1.0, 1.0, 1.0, 0.0))
            B = P4 * B * P4 + wp.diag(vec4(0.0, 0.0, 0.0, 1.0))
            G[3] = 0.0
        if i == 0:
            B = wp.identity(n=4, dtype=float)
            G = vec4()
            Cr = mat44()
        if i == 1:
            P4 = wp.diag(vec4(0.0, 0.0, 0.0, 1.0))
            B = P4 * B * P4 + wp.diag(vec4(1.0, 1.0, 1.0, 0.0))
            Cr = P4 * Cr
            G = vec4(0.0, 0.0, 0.0, G[3])
    rmax = wp.max(wp.max(wp.abs(G[0]), wp.abs(G[1])), wp.max(wp.abs(G[2]), wp.abs(G[3])))
    if mode == 0:
        if f64(rmax) > D.res[1]:         # (an atomic only when larger: one address for every thread)
            wp.atomic_max(D.res, 1, f64(rmax))
        return
    B = scale44(B, sg, sg)
    Cr = scale44(Cr, sg, sg)
    r = vec4(-G[0], -G[1], -G[2], -G[3] * sg)
    block_sync(0)                            # the rows are reused by the reduction below
    # A_i = C_{i-1}^T (the scaled coupling of row i - 1) through shared memory
    A = mat44()
    st44(sh, ro + 16, Cr)
    block_sync(0)
    if i >= 1 and i < nn:
        A = wp.transpose(ld44(sh, ro - ROW + 16))
    block_sync(0)
    st = int(1)
    nbad = int(0)
    for lvl in range(PCR_LEVELS):
        Lc, bad = chol44(B)
        o = i * ROW
        st44(sh, o, chol_solve_m(Lc, A))
        st44(sh, o + 16, chol_solve_m(Lc, Cr))
        st4(sh, o + 32, chol_solve(Lc, r))
        block_sync(0)
        PAp = mat44()
        PCm = mat44()
        Prm = vec4()
        Prp = vec4()
        PAm = mat44()
        PCp = mat44()
        if i - st >= 0:
            om = (i - st) * ROW
            PAm = ld44(sh, om)
            PCm = ld44(sh, om + 16)
            Prm = ld4(sh, om + 32)
        if i + st < PCR_N:
            op = (i + st) * ROW
            PAp = ld44(sh, op)
            PCp = ld44(sh, op + 16)
            Prp = ld4(sh, op + 32)
        block_sync(0)                        # single buffer: the next level writes after every read
        B = B - A * PCm - Cr * PAp
        r = r - A * Prm - Cr * Prp
        A = -(A * PAm)
        Cr = -(Cr * PCp)
        st = st * 2
    Lc, bad = chol44(B)
    nbad = nbad + bad
    zz = chol_solve(Lc, r)
    dxv = wp.vec3(zz[0], zz[1], zz[2])
    if i < nn:
        if last != 0:
            dl = f64(wp.length(dxv))
            if dl > D.res[2]:
                wp.atomic_max(D.res, 2, dl)
        if nbad > 0:
            wp.atomic_add(D.bad, 0, nbad)
    if fuse == 0:
        if i < nn:
            R.xo[g] = R.x[g] + v64(dxv)
            if i < ne:
                R.tho[g] = R.th[g] + f64(zz[3] * sg)
        return
    # ---------------- fused end of the substep (as k_end with predict): the updates of the fibre's nodes in shared
    fo = FRM + i * 12
    st3(sh, fo, dxv)
    block_sync(0)
    if i >= nn:
        return
    dt64 = R.dt
    idt64 = R.idt64
    xi = R.x[g]
    xn = xi + v64(dxv)
    vnew = (xn - R.x0[g]) * idt64
    anew = (vnew - R.v[g]) * idt64
    R.ax[g] = anew
    R.v[g] = vnew
    dev = v32(xn - xs[g] - tk * vs[g] - f64(0.5) * tk * tk * as_[g])
    dlen = f64(wp.length(dev))
    if dlen > D.reldisp[0]:
        wp.atomic_max(D.reldisp, 0, dlen)
    R.x0n[g] = xn
    thnew = f64(0.0)
    wnew = f64(0.0)
    atnew = f64(0.0)
    d1n = wp.vec3(0.0)
    tn = wp.vec3(0.0)
    if i < ne:
        thnew = R.th[g] + f64(zz[3] * sg)
        wnew = (thnew - R.th0[g]) * idt64
        atnew = (wnew - R.w[g]) * idt64
        R.ath[g] = atnew
        R.w[g] = wnew
        R.th0[g] = thnew
        tn = wp.normalize(v32(R.x[g + nf] - xi) + ld3(sh, fo + 12) - dxv)
        d1n = edge_frame(R.d1s, R.ts, g, tn)
        drf = f64(0.0)
        if i >= 1:
            tp = wp.normalize(v32(xi - R.x[g - nf]) + dxv - ld3(sh, fo - 12))
            d1p = edge_frame(R.d1s, R.ts, g - nf, tp)
            drf = f64(ref_delta(d1p, tp, d1n, tn, float(R.refs[g])))
        R.d1n[g] = v64(d1n)
        R.tn[g] = v64(tn)
        R.refn[g] = R.refs[g] + drf
    xg = xn + dt64 * vnew + dt64 * dt64 * anew
    if i < ne:
        R.tho[g] = thnew + dt64 * wnew + dt64 * dt64 * atnew
    if i == 0 or i == 1:
        Rc = Rs[kb + 1]
        pc = ps[kb + 1]
        X0 = pc + Rc * R.clX0[f]
        X1 = pc + Rc * R.clX1[f]
        if i == 0:
            xg = X0
            t0 = wp.normalize(X1 - X0)
            d1c = ptransport(d1n, tn, v32(t0))
            d1c = wp.normalize(d1c - wp.dot(d1c, v32(t0)) * v32(t0))
            m1d = Rc * R.clm1[f]
            m1d = m1d - wp.dot(m1d, t0) * t0
            m1 = v32(wp.normalize(m1d))
            thc = f64(signed_angle(d1c, m1, v32(t0)))
            two_pi = f64(2.0 * 3.141592653589793)
            thc = thc + two_pi * wp.round((thnew - thc) / two_pi)
            R.tho[g] = thc
        else:
            xg = X1
    R.xo[g] = xg


@wp.kernel
def k_end(R: Rods, D: Diag, xs: wp.array(dtype=vec3d), vs: wp.array(dtype=vec3d), as_: wp.array(dtype=vec3d),
          tk: f64, Rs: wp.array(dtype=mat33d), ps: wp.array(dtype=vec3d), kb: int, predict: int):
    """End of substep kb (thread per node): velocities and accelerations, the reference frames of edge g at the final
    iterate (written to the next-frame buffers), the node's deviation from its predicted motion of the step (validity
    of the candidate list); with predict: start of the next substep (x0, the initial guess into xo/tho, clamp targets)."""
    g = wp.tid()
    nf = R.nf
    i = g // nf
    f = g - i * nf
    dt = R.dt
    idt = R.idt64
    x = R.x[g]
    vn = (x - R.x0[g]) * idt
    an = (vn - R.v[g]) * idt
    R.ax[g] = an
    R.v[g] = vn
    # deviation of the node from its predicted motion at this time of the step (constant acceleration from the step's
    # start): the candidate list is exact while it stays below half the margin
    dev = v32(x - xs[g] - tk * vs[g] - f64(0.5) * tk * tk * as_[g])
    dlen = f64(wp.length(dev))
    if dlen > D.reldisp[0]:                # (an atomic only when larger: one address for every thread)
        wp.atomic_max(D.reldisp, 0, dlen)
    th = f64(0.0)
    wn = f64(0.0)
    atn = f64(0.0)
    d1n = wp.vec3(0.0)
    tn = wp.vec3(0.0)
    if i < R.ne:
        th = R.th[g]
        wn = (th - R.th0[g]) * idt
        atn = (wn - R.w[g]) * idt
        R.ath[g] = atn
        R.w[g] = wn
        tn = wp.normalize(v32(R.x[g + nf] - x))
        d1n = edge_frame(R.d1s, R.ts, g, tn)
        dref = f64(0.0)
        if i >= 1:
            tp = wp.normalize(v32(x - R.x[g - nf]))
            d1p = edge_frame(R.d1s, R.ts, g - nf, tp)
            dref = f64(ref_delta(d1p, tp, d1n, tn, float(R.refs[g])))
        R.d1n[g] = v64(d1n)
        R.tn[g] = v64(tn)
        R.refn[g] = R.refs[g] + dref
    if predict == 0:
        return
    R.x0[g] = x
    xg = x + dt * vn + dt * dt * an
    if i < R.ne:
        R.th0[g] = th
        R.tho[g] = th + dt * wn + dt * dt * atn
    if i == 0 or i == 1:
        Rc = Rs[kb + 1]
        pc = ps[kb + 1]
        X0 = pc + Rc * R.clX0[f]
        X1 = pc + Rc * R.clX1[f]
        if i == 0:
            xg = X0
            t0 = wp.normalize(X1 - X0)
            d1 = ptransport(d1n, tn, v32(t0))
            d1 = wp.normalize(d1 - wp.dot(d1, v32(t0)) * v32(t0))
            m1d = Rc * R.clm1[f]
            m1d = m1d - wp.dot(m1d, t0) * t0
            m1 = v32(wp.normalize(m1d))
            thc = f64(signed_angle(d1, m1, v32(t0)))
            two_pi = f64(2.0 * 3.141592653589793)
            thc = thc + two_pi * wp.round((th - thc) / two_pi)
            R.tho[g] = thc
        else:
            xg = X1
    R.xo[g] = xg


@wp.kernel
def k_pair_count(C: Contact, nf: int):
    p = wp.tid()
    if p >= C.n_pairs[0] or p >= C.cap:
        return
    pr = C.pairs[p]
    wp.atomic_add(C.fcount, pr[0] - (pr[0] // nf) * nf, 1)
    wp.atomic_add(C.fcount, pr[1] - (pr[1] // nf) * nf, 1)


@wp.kernel
def k_pair_fill(C: Contact, nf: int):
    p = wp.tid()
    if p >= C.n_pairs[0] or p >= C.cap:
        return
    pr = C.pairs[p]
    fa = pr[0] - (pr[0] // nf) * nf
    fb = pr[1] - (pr[1] // nf) * nf
    k0 = wp.atomic_add(C.ffill, fa, 1)
    C.flist[C.fstart[fa] + k0] = wp.vec2i(pr[0], pr[1])
    k1 = wp.atomic_add(C.ffill, fb, 1)
    C.flist[C.fstart[fb] + k1] = wp.vec2i(pr[1], pr[0])


# ------------------------------------------------------------------------------------------------ kernels: candidates
@wp.kernel
def k_edge_boxes(R: Rods, C: Contact, marg: wp.array(dtype=f64), DT: f64, xpe: wp.array(dtype=vec3d)):
    """Start of a step: the predicted end position of node g (constant acceleration over the step) and the box of edge
    g swept from its start to its predicted end, inflated by the radius, half the contact reach and half the margin
    (two boxes overlap iff the swept edges come within r_a + r_b + reach + margin)."""
    e = wp.tid()
    nf = R.nf
    j = e // nf
    f = e - j * nf
    a = R.x[e]
    pa = a + DT * R.v[e] + f64(0.5) * DT * DT * R.ax[e]
    xpe[e] = pa
    if j == R.ne - 1:
        c = R.x[e + nf]
        xpe[e + nf] = c + DT * R.v[e + nf] + f64(0.5) * DT * DT * R.ax[e + nf]
    if j >= R.ne:
        return
    b = R.x[e + nf]
    pb = b + DT * R.v[e + nf] + f64(0.5) * DT * DT * R.ax[e + nf]
    r = R.radius[f] + f64(0.5) * C.reach + f64(0.5) * marg[0] + f64(1.0e-6)
    lo = vec3d(wp.min(wp.min(a[0], b[0]), wp.min(pa[0], pb[0])), wp.min(wp.min(a[1], b[1]), wp.min(pa[1], pb[1])),
               wp.min(wp.min(a[2], b[2]), wp.min(pa[2], pb[2])))
    hi = vec3d(wp.max(wp.max(a[0], b[0]), wp.max(pa[0], pb[0])), wp.max(wp.max(a[1], b[1]), wp.max(pa[1], pb[1])),
               wp.max(wp.max(a[2], b[2]), wp.max(pa[2], pb[2])))
    C.lo[e] = v32(lo) - wp.vec3(float(r)) - wp.vec3(1.0e-6)
    C.hi[e] = v32(hi) + wp.vec3(float(r)) + wp.vec3(1.0e-6)


@wp.func
def node_motion(R: Rods, g: int, DT: f64):
    """Predicted motion of node g over the step (constant acceleration): DT v, DT^2 a / 2 (float32)."""
    return v32(DT * R.v[g]), v32(f64(0.5) * DT * DT * R.ax[g])


@wp.kernel
def k_find_pairs(R: Rods, C: Contact, bvh: wp.uint64, marg: wp.array(dtype=f64), DT: f64):
    """Candidate pairs of the step: swept boxes overlapping (BVH), then kept only if the two segments can come within
    r_a + r_b + reach + margin during the step: their distance at the start minus the largest relative predicted
    motion of their nodes, max_ij (|DT (v_i - v_j)| + |DT^2 (a_i - a_j)| / 2) (a bound for motions that stay within
    margin / 2 of the prediction, checked after every substep)."""
    a = wp.tid()
    nf = R.nf
    ja = a // nf
    fa = a - ja * nf
    if ja >= R.ne:
        return
    q = wp.bvh_query_aabb(bvh, C.lo[a], C.hi[a])
    b = int(0)
    xa0 = R.x[a]
    u1 = v32(R.x[a + nf] - xa0)
    va0, aa0 = node_motion(R, a, DT)
    va1, aa1 = node_motion(R, a + nf, DT)
    M = marg[0]
    while wp.bvh_query_next(q, b):
        if b <= a:
            continue
        jb = b // nf
        fb = b - jb * nf
        if jb >= R.ne:
            continue
        if fa == fb and wp.abs(ja - jb) <= C.self_skip:
            continue
        w0 = v32(R.x[b] - xa0)
        w1 = v32(R.x[b + nf] - xa0)
        d0 = seg_dist32(u1, w0, w1)
        vb0, ab0 = node_motion(R, b, DT)
        vb1, ab1 = node_motion(R, b + nf, DT)
        rel = wp.max(wp.max(wp.length(va0 - vb0) + wp.length(aa0 - ab0), wp.length(va0 - vb1) + wp.length(aa0 - ab1)),
                     wp.max(wp.length(va1 - vb0) + wp.length(aa1 - ab0), wp.length(va1 - vb1) + wp.length(aa1 - ab1)))
        if d0 - rel > float(R.radius[fa] + R.radius[fb] + C.reach + M) + 1.0e-6:
            continue
        k = wp.atomic_add(C.n_pairs, 0, 1)
        if k < C.cap:
            C.pairs[k] = wp.vec2i(a, b)
        else:
            C.n_pairs[1] = 1


@wp.kernel
def k_energy(R: Rods, out: wp.array(dtype=f64)):
    """Kinetic, gravitational and elastic energy (out[0..2]) of the current state (start frames = current frames)."""
    g = wp.tid()
    i = g // R.nf
    f = g - i * R.nf
    m = R.mass_x[g]
    v = R.v[g]
    wp.atomic_add(out, 0, f64(0.5) * m * wp.dot(v, v))
    wp.atomic_add(out, 1, -m * wp.dot(R.x[g], R.grav))
    if i < R.ne:
        e = g
        wp.atomic_add(out, 0, f64(0.5) * R.mass_t[e] * R.w[e] * R.w[e])
        ev = R.x[g + R.nf] - R.x[g]
        eps = wp.length(ev) / R.l_bar[e] - f64(1.0)
        wp.atomic_add(out, 2, f64(0.5) * R.EA[f] * eps * eps * R.l_bar[e])
    if i >= 1 and i < R.ne:
        ea = g - R.nf
        eb = g
        ee = v32(R.x[g] - R.x[g - R.nf])
        ef = v32(R.x[g + R.nf] - R.x[g])
        te = wp.normalize(ee)
        tf = wp.normalize(ef)
        d1e = v32(R.d1s[ea])
        d1f = v32(R.d1s[eb])
        the = R.th[ea]
        thf = R.th[eb]
        d2e = wp.cross(te, d1e)
        d2f = wp.cross(tf, d1f)
        ce = wp.cos(float(the))
        se = wp.sin(float(the))
        cf = wp.cos(float(thf))
        sf = wp.sin(float(thf))
        m1e = ce * d1e + se * d2e
        m2e = -se * d1e + ce * d2e
        m1f = cf * d1f + sf * d2f
        m2f = -sf * d1f + cf * d2f
        kb = R.kbar[eb]
        lv = R.l_vor[eb]
        Gb_, Hb_, Eb = grad_hess_bend(ee, ef, m1e, m2e, m1f, m2f, kb[0], kb[1], lv, R.EI[f], 0)
        mtw = float(thf - the + R.refs[eb])
        Gt_, Ht_, Et = grad_hess_twist(ee, ef, mtw, R.mbar[eb], lv, R.GJ[f], 0)
        wp.atomic_add(out, 2, f64(Eb + Et))


# ================================================================================================ host side
class GpuHairRods(RodSystem):
    """The hair fibres on the GPU (same constructor as :class:`~src.rod.system.RodSystem`); every fibre must have the same
    number of edges (at most ``PCR_N - 1``) and be clamped at its root (``add_clamp``, one clamp pose for all,
    ``set_all_clamp_poses``).

    ``substeps``: implicit Euler steps per :meth:`step` (power of two, as ``NewtonSettings.min_cut``); ``sweeps``: block
    Jacobi Newton sweeps per substep (fixed). ``diag``: also evaluate the residual and book the work of drag and contact
    after every substep (validation runs; slower). ``res_tol``: largest residual force [N] accepted at the end of a step
    (else the step is repeated with twice the substeps, at most ``max_cut`` times). ``margin_min``: skin of the contact
    candidate list [m] (a cost parameter: the list is exact whatever its value)."""

    def __init__(self, rods, *, substeps: int = 8, sweeps: int = 3, diag: bool = False, margin_min: float = 2e-5,
                 use_graph: bool = True, res_tol: float = 1e-6, max_cut: int = 6, margin_max: float = 5e-3,
                 hess: str = "gauss-newton", contact_split: float = 2.0, **kw) -> None:
        super().__init__(rods, **kw)
        self.dev = device()
        self.substeps = int(substeps)
        self.sweeps = int(sweeps)
        self.diag = bool(diag)
        self.margin_min = float(margin_min)
        self.margin = float(margin_min)
        self.use_graph = bool(use_graph)
        self.res_tol = float(res_tol)
        self.fuse_end = True
        self.cut_sweeps = 3                    # sweeps of a repeated (cut) step: at least this many
        self.max_cut = int(max_cut)
        self.margin_max = float(margin_max)
        self.hess = {"gauss-newton": 1, "full": 2}[hess]
        self.contact_split = float(contact_split)
        ne = {r["n_e"] for r in self.rods}
        if len(ne) != 1:
            raise ValueError("GpuHairRods: every fibre must have the same number of edges")
        self.ne = ne.pop()
        if self.ne + 1 > PCR_N:
            raise ValueError(f"GpuHairRods: at most {PCR_N - 1} edges per fibre")
        self.nn = self.ne + 1
        self.nf = len(self.rods)
        self._uploaded = False
        self._graphs = {}
        self.n_cut_retries = 0
        self.n_list_retries = 0
        self.bvh_rebuild_every = 100
        self._steps_since_bvh = 0
        self.bvh = None

    # ---------------------------------------------------------------- setup
    def _upload(self) -> None:
        nf, ne, nn, dev = self.nf, self.ne, self.nn, self.dev
        if len(self.clamps) != nf or any(cl.rod != k or cl.end != 0 for k, cl in enumerate(self.clamps)):
            raise ValueError("GpuHairRods: one root clamp per fibre, in fibre order")
        # node-major layout on the device: node i of fibre f at i nf + f (edge j at j nf + f)
        nm3 = lambda a: np.ascontiguousarray(np.asarray(a).reshape(nf, -1, 3).transpose(1, 0, 2).reshape(-1, 3))  # noqa: E731
        nm1 = lambda a: np.ascontiguousarray(np.asarray(a).reshape(nf, -1).T.reshape(-1))  # noqa: E731
        ix = np.array([4 * i + c for i in range(nn) for c in range(3)])
        X = nm3([self.x_of(k) for k in range(nf)])
        TH = nm1([self.theta_of(k) for k in range(nf)])
        V = np.stack([self.v[r["off"]:r["off"] + r["ndof"]] for r in self.rods])
        A = np.stack([self.a[r["off"]:r["off"] + r["ndof"]] for r in self.rods])
        R = Rods()
        R.nf, R.ne, R.nn = nf, ne, nn
        R.grav = vec3d(*self.gravity)
        R.air = 1 if self.air is not None else 0
        rho_a, mu_a = self.air if self.air is not None else (1.2, 1.8e-5)
        R.rho_air, R.mu_air = float(rho_a), float(mu_a)
        A3 = lambda a: wp.array(np.ascontiguousarray(a, np.float64), dtype=vec3d, device=dev)  # noqa: E731
        A1 = lambda a, dt=np.float64: wp.array(np.ascontiguousarray(a, dt), device=dev)  # noqa: E731
        R.x, R.xo, R.x0, R.x0n = A3(X), A3(X), A3(X), A3(X)
        R.th, R.tho, R.th0 = A1(TH), A1(TH), A1(TH)
        R.v, R.w = A3(nm3(V[:, ix])), A1(nm1(V[:, 3:4 * ne:4]))
        R.ax, R.ath = A3(nm3(A[:, ix])), A1(nm1(A[:, 3:4 * ne:4]))
        R.d1s, R.ts, R.refs = A3(nm3(self.d1)), A3(nm3(self.tang)), A1(nm1(self.ref))
        R.d1n, R.tn, R.refn = A3(nm3(self.d1)), A3(nm3(self.tang)), A1(nm1(self.ref))
        R.l_bar = A1(nm1([r["l_bar"] for r in self.rods]))
        R.l_vor = A1(nm1([r["l_vor"] for r in self.rods]), np.float32)
        R.node_len = A1(nm1([r["node_len"] for r in self.rods]), np.float32)
        kb = np.stack([r["kbar"] for r in self.rods]).transpose(1, 0, 2).reshape(-1, 2)
        R.kbar = wp.array(np.ascontiguousarray(kb, np.float32), dtype=vec2, device=dev)
        R.mbar = A1(nm1([r["mbar"] for r in self.rods]), np.float32)
        R.mass_x = A1(nm1([r["rhoA"] * r["node_len"] for r in self.rods]))
        R.mass_t = A1(nm1([r["rot_inertia"] * r["l_bar"] for r in self.rods]))
        R.EA = A1([r["EA"] for r in self.rods])
        R.EI = A1([r["EI"] for r in self.rods], np.float32)
        R.GJ = A1([r["GJ"] for r in self.rods], np.float32)
        R.radius = A1([r["radius"] for r in self.rods])
        R.sig = A1([np.sqrt(r["EA"] / r["GJ"]) for r in self.rods], np.float32)
        dk = []
        for r in self.rods:
            d = 2.0 * r["radius"]
            a = rho_a * d / mu_a
            dk.append([0.5 * rho_a * d, a, 6.8 * a ** -0.89, 1.96 * a ** -0.5])
        R.dragc = wp.array(np.asarray(dk, np.float32), dtype=wp.vec4, device=dev)
        R.hess = self.hess
        R.clX0 = A3([cl.X_local[0] for cl in self.clamps])
        R.clX1 = A3([cl.X_local[1] for cl in self.clamps])
        R.clm1 = A3([cl.m1_local for cl in self.clamps])
        self.R = R
        z = lambda n, dt: wp.zeros(n, dtype=dt, device=dev)  # noqa: E731
        cp = self.cp
        C = Contact()
        C.k, C.mu, C.K1, C.K2 = float(cp.k_rod), float(cp.mu_rod), float(cp.K1), float(cp.K2)
        C.self_skip = int(cp.self_skip)
        C.reach = float(cp.reach + 20.0 / cp.K1)
        C.split = float(self.contact_split)
        C.lo, C.hi = z(nf * ne, wp.vec3), z(nf * ne, wp.vec3)
        C.fcount, C.fstart, C.ffill = z(nf, int), z(nf, int), z(nf, int)
        self.C = C
        self._alloc_pairs(max(4096, 2 * nf * ne))
        D = Diag()
        D.n_act, D.pen, D.res, D.work = z(1, int), z(1, f64), z(3, f64), z(4, f64)
        D.book = 0
        D.reldisp, D.bad = z(1, f64), z(1, int)
        self.D = D
        nps = (self.substeps << self.max_cut) + 1          # (one level more than needed)
        self.pose, self.ppos = z(2, mat33d), z(2, vec3d)
        self.Rs, self.ps = z(nps, mat33d), z(nps, vec3d)
        self._bk = [wp.empty_like(a) for a in self._state_arrays()]
        self.xpe = A3(X)
        self.marg = z(1, f64)
        self.h_marg = wp.zeros(1, dtype=f64, device="cpu", pinned=True)
        self._set_margin(self.margin_min)
        self.reac = z(4 * nf, vec3d)
        self.gout = z(nf * nn, vec4)
        self.clp = z(1, vec3d)
        self.en = z(3, f64)
        pin = lambda n, dt: wp.zeros(n, dtype=dt, device="cpu", pinned=True)  # noqa: E731
        self.h_pose, self.h_ppos, self.h_clp = pin(2, mat33d), pin(2, vec3d), pin(1, vec3d)
        self.h_reac = pin(4 * nf, vec3d)
        self.h_npairs = pin(2, int)
        self.h_misc = pin(5, f64)          # reldisp, pen, largest sweep-input residual, final residual, last update
        self.h_nact = pin(2, int)          # active pairs, non-positive pivots
        self.h_work = pin(4, f64)
        self._x_cache = None
        self._uploaded = True

    def _set_margin(self, m: float) -> None:
        self.margin = float(m)
        self.h_marg.numpy()[0] = self.margin
        wp.copy(self.marg, self.h_marg)

    def _alloc_pairs(self, cap: int) -> None:
        C = self.C
        C.cap = int(cap)
        C.pairs = wp.zeros(C.cap, dtype=wp.vec2i, device=self.dev)
        C.n_pairs = wp.zeros(2, dtype=int, device=self.dev)
        C.flist = wp.zeros(2 * C.cap, dtype=wp.vec2i, device=self.dev)
        self._graphs = {}

    def set_all_clamp_poses(self, R, p) -> None:
        for cl in self.clamps:
            cl.set_pose(R, p)

    def set_curvature_scale(self, a: float) -> None:
        """Natural curvature times ``a`` (the pre-roll's ramp of the rest shape; 1: the fibres' own)."""
        if not self._uploaded:
            self._upload()
        if not hasattr(self, "_kbar0"):
            self._kbar0 = self.R.kbar.numpy().copy()
        self.R.kbar.assign((float(a) * self._kbar0).astype(np.float32))

    def _state_arrays(self):
        R = self.R
        return (R.x, R.th, R.v, R.w, R.ax, R.ath, R.d1s, R.ts, R.refs)

    def _restore_backup(self) -> None:
        for a, b in zip(self._state_arrays(), self._bk):
            wp.copy(a, b)

    def _variant(self, xp: int, fp: int, x0p: int = 0):
        """The struct with the iterate buffers (xp), the frame buffers (fp) and the substep-start buffers (x0p)
        exchanged or not."""
        key = (xp, fp, x0p)
        v = self._variants.get(key)
        if v is None:
            R2 = Rods()
            for k in Rods.vars:
                setattr(R2, k, getattr(self.R, k))
            if xp:
                R2.x, R2.xo, R2.th, R2.tho = self.R.xo, self.R.x, self.R.tho, self.R.th
            if fp:
                R2.d1s, R2.d1n, R2.ts, R2.tn, R2.refs, R2.refn = self.R.d1n, self.R.d1s, self.R.tn, self.R.ts, self.R.refn, self.R.refs
            if x0p:
                R2.x0, R2.x0n = self.R.x0n, self.R.x0
            self._variants[key] = v = R2
        return v

    # ---------------------------------------------------------------- one step
    def _launch_substeps(self) -> None:
        """All the device work of one step (captured as a CUDA graph)."""
        C, D, nf, nn = self.C, self.D, self.nf, self.nn
        dev = self.dev
        self._variants = {}
        for a, b in zip(self._bk, self._state_arrays()):
            wp.copy(a, b)
        wp.copy(self.pose, self.h_pose)
        wp.copy(self.ppos, self.h_ppos)
        wp.copy(self.clp, self.h_clp)
        nsub = self.substeps
        wp.launch(k_poses, nsub + 1, inputs=[self.pose, self.ppos, nsub, self.Rs, self.ps], device=dev)
        if C.k > 0.0:
            self._list_in_graph()
        D.reldisp.zero_()
        D.bad.zero_()
        D.res.zero_()
        if self.diag:
            D.work.zero_()
        xp, fp, x0p = 0, 0, 0
        wp.launch(k_predict, nf * nn, inputs=[self._variant(xp, fp, x0p), self.Rs, self.ps, 1], device=dev)
        nblk = nf * PCR_N
        bk = self._bk
        for k in range(nsub):
            last = k == nsub - 1
            tk = self.DT * (k + 1) / nsub
            D.book = 0
            for s in range(self.sweeps):
                lastsw = s == self.sweeps - 1
                fuse = 1 if (lastsw and not last and not self.diag and self.fuse_end) else 0
                wp.launch(k_sweep, nblk, inputs=[self._variant(xp, fp, x0p), C, D, 1, 1 if lastsw else 0, self.reac, self.clp,
                                                 self.gout, fuse, bk[0], bk[2], bk[4], tk, self.Rs, self.ps, k + 1],
                          device=dev, block_dim=PCR_N)
                xp ^= 1
            if fuse:                           # the sweep ended the substep and started the next one
                fp ^= 1
                x0p ^= 1
                continue
            if last or self.diag:
                # residual at the final iterate: clamp reactions (last substep), work booking (diag)
                D.n_act.zero_()
                D.pen.zero_()
                D.book = 1 if self.diag else 0
                wp.launch(k_sweep, nblk, inputs=[self._variant(xp, fp, x0p), C, D, 0, 0, self.reac, self.clp, self.gout, 0,
                                                 bk[0], bk[2], bk[4], tk, self.Rs, self.ps, k + 1], device=dev,
                          block_dim=PCR_N)
            wp.launch(k_end, nf * nn, inputs=[self._variant(xp, fp, x0p), D, bk[0], bk[2], bk[4], tk, self.Rs, self.ps, k + 1,
                                               0 if last else 1], device=dev)
            fp ^= 1
            if not last:
                xp ^= 1
        # the state lives in the canonical buffers between steps
        Rf = self._variant(xp, fp, x0p)
        R = self.R
        if xp:
            wp.copy(R.x, Rf.x)
            wp.copy(R.th, Rf.th)
        if fp:
            wp.copy(R.d1s, Rf.d1s)
            wp.copy(R.ts, Rf.ts)
            wp.copy(R.refs, Rf.refs)
        wp.copy(self.h_reac, self.reac)
        wp.copy(self.h_npairs, C.n_pairs)
        wp.copy(self.h_misc, D.reldisp, dest_offset=0, count=1)
        wp.copy(self.h_misc, D.pen, dest_offset=1, count=1)
        wp.copy(self.h_misc, D.res, dest_offset=2, count=3)
        wp.copy(self.h_nact, D.n_act, dest_offset=0, count=1)
        wp.copy(self.h_nact, D.bad, dest_offset=1, count=1)
        if self.diag:
            wp.copy(self.h_work, D.work)

    def _list_in_graph(self) -> None:
        """Candidate pairs of this step (inside the graph): swept edge boxes, BVH refit (its topology rebuilt now and
        then outside the graph), the pairs, every fibre's list of its sides."""
        R, C, dev = self.R, self.C, self.dev
        nf, ne = self.nf, self.ne
        wp.launch(k_edge_boxes, nf * self.nn, inputs=[R, C, self.marg, self.DT, self.xpe], device=dev)
        self.bvh.refit()
        C.n_pairs.zero_()
        wp.launch(k_find_pairs, nf * ne, inputs=[R, C, self.bvh.id, self.marg, self.DT], device=dev)
        C.fcount.zero_()
        C.ffill.zero_()
        wp.launch(k_pair_count, C.cap, inputs=[C, nf], device=dev)
        wp.utils.array_scan(C.fcount, C.fstart, inclusive=False)
        wp.launch(k_pair_fill, C.cap, inputs=[C, nf], device=dev)

    def step(self, dt: float) -> dict:
        """One step of ``dt``: ``substeps`` implicit Euler substeps of ``sweeps`` sweeps each. A step whose final
        residual is not finite or above ``res_tol`` (or met a non-positive pivot) is repeated with at least ``cut_sweeps``
        sweeps (doubled at every retry, up to 8 cut_sweeps) and from the third retry on twice the substeps each time, at
        most ``max_cut`` times (as the reference cuts a step whose
        Newton iteration fails). The contact list is kept
        while no node has moved more than a quarter of its margin relative to the clamp's rigid motion; a step at whose
        end a node has moved more than half the margin (the list may have missed a pair) is repeated with a new list."""
        if not self._uploaded:
            self._upload()
        C = self.C
        cl = self.clamps[0]
        hp = self.h_pose.numpy()
        hp[0], hp[1] = cl.R0, cl.R
        hpp = self.h_ppos.numpy()
        hpp[0], hpp[1] = cl.p0, cl.p
        self.h_clp.numpy()[0] = cl.p if cl.ref is None else cl.ref
        nsub0, sweeps0 = self.substeps, self.sweeps
        cut = 0
        try:
            for attempt in range(40):
                # retries: more sweeps first (cut_sweeps, then twice as many each time), twice the substeps from the
                # third retry on (dense contact clusters converge slowly under block Jacobi, step size helps less)
                self.substeps, self.sweeps = self._retry_level(nsub0, sweeps0, cut)
                self.R.dt = float(dt) / self.substeps
                self.R.idt = 1.0 / self.R.dt
                self.R.idt2 = 1.0 / (self.R.dt * self.R.dt)
                self.R.idt64 = 1.0 / self.R.dt
                self.DT = float(dt)
                if C.k > 0.0 and (self.bvh is None or self._steps_since_bvh >= self.bvh_rebuild_every):
                    if self.bvh is None:
                        wp.launch(k_edge_boxes, self.nf * self.nn, inputs=[self.R, C, self.marg, self.DT, self.xpe],
                                  device=self.dev)
                        self.bvh = wp.Bvh(C.lo, C.hi)
                        self._graphs = {}
                    else:
                        self.bvh.rebuild()
                    self._steps_since_bvh = 0
                self._run_graph()
                wp.synchronize_device(self.dev)
                npairs, ovf = self.h_npairs.numpy()
                misc = self.h_misc.numpy()
                reldisp, res_final = float(misc[0]), float(misc[3])
                nact, bad = self.h_nact.numpy()
                if C.k > 0.0 and (ovf or npairs > C.cap or not reldisp <= 0.5 * self.margin):
                    # the list was not exact for this step: the step again with a larger capacity / margin
                    self._restore_backup()
                    if ovf or npairs > C.cap:
                        self._alloc_pairs(int(1.5 * max(npairs, C.cap)) + 1024)
                    elif np.isfinite(reldisp):
                        self._set_margin(min(self.margin_max, max(2.0 * self.margin, 4.0 * reldisp)))
                    self.n_list_retries += 1
                    if np.isfinite(reldisp) and reldisp < self.margin_max:
                        continue
                if not (np.isfinite(res_final) and res_final <= self.res_tol and bad == 0 and np.isfinite(reldisp)):
                    self._restore_backup()
                    if cut >= self.max_cut:
                        raise RuntimeError(f"GpuHairRods: step at t = {self.t:.4f} s did not converge with {self.substeps} "
                                           f"substeps (residual {res_final:.3e} N, non-positive pivots {bad})")
                    cut += 1
                    self.n_cut_retries += 1
                    continue
                break
            else:
                raise RuntimeError("GpuHairRods: contact list could not be made exact")
        finally:
            self.substeps, self.sweeps = nsub0, sweeps0
        if C.k > 0.0:
            self._steps_since_bvh += 1
            # margin of the next step: 4 times this step's largest deviation from the predicted sweeps (not below
            # margin_min); a device value, so the graph stays valid
            self._set_margin(min(self.margin_max, max(self.margin_min, 4.0 * reldisp, 0.97 * self.margin)))
            if npairs > 0.9 * C.cap:               # grow before an overflow (the graph is captured again)
                self._alloc_pairs(int(2 * npairs) + 1024)
            elif C.cap > 4 * max(npairs, 2048) and self._steps_since_bvh % 50 == 0:
                self._alloc_pairs(int(2 * max(npairs, 2048)))
        for c in self.clamps:
            c.commit()
        self.t += dt
        self._x_cache = None
        self._frames_synced = False
        reac = self.h_reac.numpy()
        F = reac[0::2].sum(axis=0)
        T = reac[1::2].sum(axis=0)
        ns_, sw_ = self._retry_level(nsub0, sweeps0, cut)
        info = {"iters": ns_ * sw_, "cuts": cut, "clamp_wrench": [(F, T)],
                "stats": {"n_rr": int(nact), "pen_rr": float(max(misc[1], 0.0)), "pen_max": 0.0, "n_contact": 0},
                "res_final": res_final, "dx_last": float(misc[4]), "n_cand": int(npairs),
                "bad_pivots": int(bad), "margin": self.margin}
        if self.diag:
            w = self.h_work.numpy()
            info.update({"W_drag": float(w[0]), "W_rr_n": float(w[1]), "W_rr_f": float(w[2]), "W_clamp": float(w[3]),
                         "W_body_n": 0.0, "W_body_f": 0.0})
        self.last = info
        return info

    def _retry_level(self, nsub0: int, sweeps0: int, cut: int):
        if cut == 0:
            return nsub0, sweeps0
        return nsub0 << max(cut - 2, 0), max(sweeps0, self.cut_sweeps << min(cut - 1, 3))

    def _run_graph(self) -> None:
        if not self.use_graph:
            self._launch_substeps()
            return
        key = (self.C.cap, self.substeps, self.sweeps, self.diag, self.R.dt)
        g = self._graphs.get(key)
        if g is None:
            with wp.ScopedCapture(device=self.dev) as cap:
                self._launch_substeps()
            g = cap.graph
            self._graphs[key] = g
        wp.capture_launch(g)

    def residual_at(self, q, q0, v0, dt: float) -> tuple[np.ndarray, int]:
        """The GPU residual at the reference's DOF vectors (q, q0, v0, substep dt), with the current frames as the start
        frames of the substep: every force term and the contacts within reach. For the tests against
        :meth:`RodSystem.residual`. Returns (residual in the reference's layout, contacts). Changes the device state."""
        if not self._uploaded:
            self._upload()
        nf, nn, ne = self.nf, self.nn, self.ne
        nm3 = lambda a: np.ascontiguousarray(np.asarray(a).reshape(nf, -1, 3).transpose(1, 0, 2).reshape(-1, 3))  # noqa: E731
        nm1 = lambda a: np.ascontiguousarray(np.asarray(a).reshape(nf, -1).T.reshape(-1))  # noqa: E731
        ix = np.array([4 * i + c for i in range(nn) for c in range(3)])
        per = lambda v: np.stack([v[r["off"]:r["off"] + r["ndof"]] for r in self.rods])  # noqa: E731
        Q, Q0, V0 = per(q), per(q0), per(v0)
        R = self.R
        R.x.assign(nm3(Q[:, ix]))
        R.x0.assign(nm3(Q0[:, ix]))
        R.v.assign(nm3(V0[:, ix]))
        R.th.assign(nm1(Q[:, 3:4 * ne:4]))
        R.th0.assign(nm1(Q0[:, 3:4 * ne:4]))
        R.w.assign(nm1(V0[:, 3:4 * ne:4]))
        R.ax.zero_()
        R.dt, R.idt, R.idt2, R.idt64 = dt, 1.0 / dt, 1.0 / dt ** 2, 1.0 / dt
        self.DT = dt
        if self.C.k > 0.0:
            self._set_margin(1e-3)
            if self.bvh is None:
                wp.launch(k_edge_boxes, nf * nn, inputs=[R, self.C, self.marg, self.DT, self.xpe], device=self.dev)
                self.bvh = wp.Bvh(self.C.lo, self.C.hi)
            self._list_in_graph()
        D = self.D
        D.book = 0
        D.n_act.zero_()
        wp.launch(k_sweep, nf * PCR_N, inputs=[R, self.C, D, 0, 0, self.reac, self.clp, self.gout, 0, self._bk[0], self._bk[2],
                                               self._bk[4], 0.0, self.Rs, self.ps, 0], device=self.dev, block_dim=PCR_N)
        gv = self.gout.numpy().reshape(nn, nf, 4).transpose(1, 0, 2)
        out = np.zeros(self.ndof)
        for k, r in enumerate(self.rods):
            o = r["off"]
            out[o + ix] = gv[k, :, :3].reshape(-1)
            out[o + 3:o + 4 * ne:4] = gv[k, :ne, 3]
        self._x_cache = None
        return out, int(D.n_act.numpy()[0])

    # ---------------------------------------------------------------- state access (host)
    def _pull(self) -> None:
        if self._x_cache is None:
            self._x_cache = (self.R.x.numpy().reshape(self.nn, self.nf, 3).transpose(1, 0, 2).copy(),
                             self.R.th.numpy().reshape(self.ne, self.nf).T.copy())

    def x_of(self, k, q=None) -> np.ndarray:
        if q is not None or not self._uploaded:
            return super().x_of(k, q)
        self._pull()
        return self._x_cache[0][k].copy()

    def theta_of(self, k, q=None) -> np.ndarray:
        if q is not None or not self._uploaded:
            return super().theta_of(k, q)
        self._pull()
        return self._x_cache[1][k].copy()

    def all_nodes(self) -> np.ndarray:
        """(nf, nn, 3) node positions."""
        self._pull()
        return self._x_cache[0].copy()

    def sync_frames(self) -> None:
        if not self._uploaded or getattr(self, "_frames_synced", True):
            return
        d1 = self.R.d1s.numpy().reshape(self.ne, self.nf, 3).transpose(1, 0, 2)
        ts = self.R.ts.numpy().reshape(self.ne, self.nf, 3).transpose(1, 0, 2)
        rf = self.R.refs.numpy().reshape(self.ne, self.nf).T
        self.d1 = [d1[k] for k in range(self.nf)]
        self.tang = [ts[k] for k in range(self.nf)]
        self.ref = [rf[k] for k in range(self.nf)]
        self._frames_synced = True

    def sync_frames_force(self) -> None:
        self._frames_synced = False
        self.sync_frames()

    def q_vector(self) -> np.ndarray:
        """The reference's DOF vector q (positions and twists)."""
        self._pull()
        q = np.zeros(self.ndof)
        for k, r in enumerate(self.rods):
            o = r["off"]
            q[o:o + 4 * self.nn - 1].reshape(-1)[np.array([4 * i + c for i in range(self.nn) for c in range(3)])] = \
                self._x_cache[0][k].reshape(-1)
            q[o + 3:o + 4 * self.ne:4] = self._x_cache[1][k]
        return q

    def energies(self) -> dict:
        if not self._uploaded:
            return super().energies()
        self.en.zero_()
        wp.launch(k_energy, self.nf * self.nn, inputs=[self.R, self.en], device=self.dev)
        Ek, Eg, Ee = self.en.numpy()
        return {"kinetic": float(Ek), "gravity": float(Eg), "elastic": float(Ee), "total": float(Ek + Eg + Ee)}

    def get_state(self) -> dict:
        return {"dev": [a.numpy().copy() for a in self._state_arrays()], "t": self.t,
                "clamps": [(c.R0.copy(), c.p0.copy(), c.R.copy(), c.p.copy()) for c in self.clamps]}

    def set_state(self, s: dict) -> None:
        for a, v in zip(self._state_arrays(), s["dev"]):
            a.assign(v)
        self.t = s["t"]
        for cl, (R0, p0, R, p) in zip(self.clamps, s["clamps"]):
            cl.R0, cl.p0, cl.R, cl.p = R0.copy(), p0.copy(), R.copy(), p.copy()
        self._x_cache = None
        self._frames_synced = False
