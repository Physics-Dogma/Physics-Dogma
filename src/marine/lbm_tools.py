"""Warp kernels that act on the arrays of the free-surface LBM engine (:class:`src.lbm.warp_engine.WarpLBMSolver`) between
its steps, with NumPy references of the same arithmetic (the reference and fallback; ``tests/test_marine.py`` checks that
the two agree to float32 round-off).

* :func:`damp_zone`: wave absorbing layer at the end of the numerical wave tank. A momentum source
  ``q = -rho gamma b(x) u`` (target velocity zero) with the exponential blending of Choi & Yoon (2009),
  ``b(x) = (exp(chi^n) - 1) / (exp(1) - 1)``, ``chi`` from 0 at the start of the layer to 1 at its end, as in the
  "forcing zones" of Peric & Abdel-Maksoud (2016, Ship Technol. Res. 63, 1; 2018, Ocean Eng. 147, 132), whose
  theory gives the reflection coefficient of such a layer as a function of ``gamma``, the layer thickness and the wave.
  The source is integrated exactly over the interval since the last call (``u <- u exp(-gamma b dt)``) and applied to the
  populations by the exact difference method (Kupershtokh 2009): ``f_i += f_i^eq(rho, u') - f_i^eq(rho, u)``, which
  changes the momentum only (mass and the non-equilibrium part are kept).
* :func:`columns`: liquid height of chosen columns (wave probes): the sum over the column of the cell fill
  (liquid 1, interface mass / density), times dx.
"""

from __future__ import annotations

import math

import numpy as np

from ..lbm import warp_engine as we

wp = we.wp
FL, IF = we.FL, we.IF


@wp.kernel
def _k_damp(f: wp.array(dtype=float), flags: wp.array(dtype=wp.uint8), u: wp.array(dtype=float), NX: int, NY: int, N: int,
            x0: int, ramp: wp.array(dtype=float), comp: wp.vec3):
    z, y, i = wp.tid()
    x = x0 + i
    n = (x + 1) + NX * ((y + 1) + NY * (z + 1))
    fl = int(flags[n])
    if (fl & (FL | IF)) == 0:
        return
    e = ramp[i]
    if e >= 1.0:
        return
    drho = float(0.0)
    jx = float(0.0)
    jy = float(0.0)
    jz = float(0.0)
    for q in range(19):
        fq = f[q * N + n]
        drho += fq
        jx += float(we.CX[q]) * fq
        jy += float(we.CY[q]) * fq
        jz += float(we.CZ[q]) * fq
    rho = 1.0 + drho
    ux = jx / rho
    uy = jy / rho
    uz = jz / rho
    # damped components: comp[a] = 1 for a damped axis
    vx = ux * (1.0 - comp[0] * (1.0 - e))
    vy = uy * (1.0 - comp[1] * (1.0 - e))
    vz = uz * (1.0 - comp[2] * (1.0 - e))
    fa = we._feq(rho, ux, uy, uz)
    fb = we._feq(rho, vx, vy, vz)
    for q in range(19):
        f[q * N + n] = f[q * N + n] + (fb[q] - fa[q])
    u[n] = u[n] + (vx - ux)
    u[N + n] = u[N + n] + (vy - uy)
    u[2 * N + n] = u[2 * N + n] + (vz - uz)


@wp.kernel
def _k_damp_y(f: wp.array(dtype=float), flags: wp.array(dtype=wp.uint8), u: wp.array(dtype=float), NX: int, NY: int, N: int,
              y0: int, ramp: wp.array(dtype=float), comp: wp.vec3):
    """As _k_damp for a layer along y (cells y0 + j, all x)."""
    z, j, x = wp.tid()
    y = y0 + j
    n = (x + 1) + NX * ((y + 1) + NY * (z + 1))
    fl = int(flags[n])
    if (fl & (FL | IF)) == 0:
        return
    e = ramp[j]
    if e >= 1.0:
        return
    drho = float(0.0)
    jx = float(0.0)
    jy = float(0.0)
    jz = float(0.0)
    for q in range(19):
        fq = f[q * N + n]
        drho += fq
        jx += float(we.CX[q]) * fq
        jy += float(we.CY[q]) * fq
        jz += float(we.CZ[q]) * fq
    rho = 1.0 + drho
    ux = jx / rho
    uy = jy / rho
    uz = jz / rho
    vx = ux * (1.0 - comp[0] * (1.0 - e))
    vy = uy * (1.0 - comp[1] * (1.0 - e))
    vz = uz * (1.0 - comp[2] * (1.0 - e))
    fa = we._feq(rho, ux, uy, uz)
    fb = we._feq(rho, vx, vy, vz)
    for q in range(19):
        f[q * N + n] = f[q * N + n] + (fb[q] - fa[q])
    u[n] = u[n] + (vx - ux)
    u[N + n] = u[N + n] + (vy - uy)
    u[2 * N + n] = u[2 * N + n] + (vz - uz)


@wp.kernel
def _k_columns(flags: wp.array(dtype=wp.uint8), mass: wp.array(dtype=float), rho: wp.array(dtype=float), NX: int, NY: int,
               nz: int, xs: wp.array(dtype=int), y: int, out: wp.array(dtype=float)):
    p = wp.tid()
    x = xs[p] + 1
    s = float(0.0)
    for z in range(nz):
        n = x + NX * ((y + 1) + NY * (z + 1))
        fl = int(flags[n])
        if (fl & FL) != 0:
            s += 1.0
        elif (fl & IF) != 0:
            s += wp.clamp(mass[n] / rho[n], 0.0, 1.0)
    out[p] = s


def blending(chi: np.ndarray, n: float = 2.0) -> np.ndarray:
    """Exponential blending of Choi & Yoon (2009): 0 at chi = 0, 1 at chi = 1."""
    chi = np.clip(chi, 0.0, 1.0)
    return (np.exp(chi ** n) - 1.0) / (math.e - 1.0)


class DampZone:
    """Absorbing layer over the cells ``i0 <= x < i1`` of an engine (interior indices; the layer grows towards ``i1``,
    or towards ``i0`` with ``reverse``)."""

    def __init__(self, eng, i0: int, i1: int, gamma: float, n: float = 2.0, components=(1, 1, 1), reverse: bool = False, axis: int = 0):
        self.eng, self.i0, self.i1 = eng, int(i0), int(i1)
        self.axis = int(axis)
        self.gamma, self.n = float(gamma), float(n)
        self.comp = tuple(float(c) for c in components)
        chi = (np.arange(self.i0, self.i1) + 0.5 - self.i0) / max(self.i1 - self.i0, 1)
        if reverse:
            chi = 1.0 - chi
        self.b = blending(chi, self.n)
        self._dt_last = None
        self._ramp = wp.zeros(self.i1 - self.i0, dtype=float, device=eng._dev)

    def factors(self, dt: float) -> np.ndarray:
        return np.exp(-self.gamma * self.b * dt).astype(np.float32)

    def apply(self, dt: float) -> None:
        """Integrate the source over ``dt`` [s] (call after the engine advanced by dt)."""
        eng = self.eng
        if self._dt_last != dt:
            with eng._lock:
                wp.synchronize_stream(eng._stream)
                self._ramp.assign(self.factors(dt))
                wp.synchronize_stream(eng._dev)
            self._dt_last = dt
        with eng._lock:
            if self.axis == 0:
                wp.launch(_k_damp, (eng._nz, eng._ny, self.i1 - self.i0),
                          inputs=[eng._f[eng._cur], eng._flags, eng._u, eng.NX, eng.NY, eng.N, self.i0, self._ramp, wp.vec3(*self.comp)],
                          stream=eng._stream)
            else:
                wp.launch(_k_damp_y, (eng._nz, self.i1 - self.i0, eng._nx),
                          inputs=[eng._f[eng._cur], eng._flags, eng._u, eng.NX, eng.NY, eng.N, self.i0, self._ramp, wp.vec3(*self.comp)],
                          stream=eng._stream)
            eng._mirrors.clear()


def damp_reference(f: np.ndarray, flags: np.ndarray, i0: int, i1: int, factors: np.ndarray, comp=(1, 1, 1)) -> np.ndarray:
    """NumPy reference of :class:`DampZone` on padded arrays ``f`` (19, NZ, NY, NX) (deviation form) and ``flags``."""
    f = f.astype(np.float64).copy()
    cx, cy, cz, w = (np.array(a, float) for a in (we._CX, we._CY, we._CZ, we._W))
    sl = (slice(1, -1), slice(1, -1), slice(i0 + 1, i1 + 1))
    fs = f[(slice(None),) + sl]
    live = (flags[sl] & (FL | IF)) != 0
    e = np.broadcast_to(factors[None, None, :], live.shape)
    rho = 1.0 + fs.sum(0)
    u = np.stack([np.tensordot(c, fs, axes=(0, 0)) for c in (cx, cy, cz)]) / rho
    v = np.stack([u[a] * (1.0 - comp[a] * (1.0 - e)) for a in range(3)])

    def feq(r, uu):
        usq = 1.5 * (uu ** 2).sum(0)
        cu = np.tensordot(np.stack([cx, cy, cz], 1), uu, axes=(1, 0))
        return w[:, None, None, None] * ((r - 1.0) + r * (3.0 * cu + 4.5 * cu * cu - usq))

    d = feq(rho, v) - feq(rho, u)
    fs[:] = np.where(live & (e < 1.0), fs + d, fs)
    return f


class Probes:
    """Wave probes: liquid height [m] above the bottom of the lattice at chosen x positions (row ``y`` of cells)."""

    def __init__(self, eng, xs_idx, y: int = 0):
        self.eng = eng
        self.n = len(xs_idx)
        self._xs = wp.array(np.asarray(xs_idx, np.int32), dtype=int, device=eng._dev)
        self._out = wp.zeros(self.n, dtype=float, device=eng._dev)
        self.y = int(y)

    def read(self) -> np.ndarray:
        eng = self.eng
        with eng._lock:
            wp.launch(_k_columns, self.n, inputs=[eng._flags, eng._mass, eng._rho, eng.NX, eng.NY, eng._nz, self._xs, self.y,
                                                 self._out], stream=eng._stream)
            wp.synchronize_stream(eng._stream)
        return self._out.numpy().astype(np.float64) * eng._dx


# --------------------------------------------------------------------------------------------- surface pressure integration
@wp.kernel
def _k_wall_pressure(flags: wp.array(dtype=wp.uint8), rho: wp.array(dtype=float), NX: int, NY: int, dims: wp.vec3i, per: wp.vec3i,
                     lo: wp.vec3d, dx: float, xw: wp.array(dtype=wp.vec3), nw: wp.array(dtype=wp.vec3), gma: wp.array(dtype=wp.vec3),
                     delta: float, pscale: float, rho_phys: float, out: wp.array(dtype=float), u: wp.array(dtype=float), N: int,
                     uout: wp.array(dtype=wp.vec3)):
    p = wp.tid()
    x = xw[p]
    xs = x + delta * nw[p]
    X = (float(xs[0]) - float(lo[0])) / dx - 0.5
    Y = (float(xs[1]) - float(lo[1])) / dx - 0.5
    Z = (float(xs[2]) - float(lo[2])) / dx - 0.5
    i0 = int(wp.floor(X))
    j0 = int(wp.floor(Y))
    k0 = int(wp.floor(Z))
    fx = X - float(i0)
    fy = Y - float(j0)
    fz = Z - float(k0)
    rs = float(0.0)
    ws = float(0.0)
    us = wp.vec3(0.0)
    for c in range(8):
        di = c % 2
        dj = (c / 2) % 2
        dk = c / 4
        i = i0 + di
        j = j0 + dj
        k = k0 + dk
        if per[1] != 0:
            j = (j % dims[1] + dims[1]) % dims[1]
        if per[0] != 0:
            i = (i % dims[0] + dims[0]) % dims[0]
        if i < 0 or j < 0 or k < 0 or i >= dims[0] or j >= dims[1] or k >= dims[2]:
            continue
        w = wp.where(di == 1, fx, 1.0 - fx) * wp.where(dj == 1, fy, 1.0 - fy) * wp.where(dk == 1, fz, 1.0 - fz)
        n = (i + 1) + NX * ((j + 1) + NY * (k + 1))
        fl = int(flags[n])
        if (fl & (FL | IF)) != 0:
            rs += w * rho[n]
            ws += w
            us = us + w * wp.vec3(u[n], u[N + n], u[2 * N + n])
    pw = float(0.0)
    uout[p] = wp.vec3(0.0)
    if ws > 1.0e-6:
        ps = (rs / ws - 1.0) / 3.0 * pscale
        # extrapolation to the wall with the normal pressure gradient of the momentum equation, grad p = rho (g - a)
        pw = ps + rho_phys * wp.dot(gma[p], x - xs)
        pw = wp.max(pw, 0.0)
        uout[p] = us / ws
    out[p] = pw


class WallPressure:
    """Pressure force on a body by integration over its exact surface (stress integration, e.g. Inamuro et al. 2000;
    Mei et al. 2002, J. Comput. Phys. 179, 568, compare it with the momentum exchange):
        F = -sum_p p_w n_p dA_p,  T = sum_p (x_p - x_c) x (-p_w n_p dA_p),
    with the wall pressure p_w extrapolated from the lattice pressure at a point ``delta`` = 1.5 dx off the wall along the
    normal (trilinear interpolation over the liquid and interface cells), with the normal pressure gradient of the momentum
    equation, dp/dn = rho (g - a_w) . n (a_w: acceleration of the wall point), the usual Neumann condition of the pressure
    at a moving wall. A wall point where the extrapolated pressure is below the gas pressure (0) lies above the local
    water surface and carries none. The surface points are fixed in the body frame and move with the exact pose, so the
    hydrostatic force follows the draft and the heel continuously, while the lattice sees the body's staircase."""

    def __init__(self, eng, pts_b: np.ndarray, nrm_b: np.ndarray, area: np.ndarray, rho_phys: float, pscale: float, delta_cells: float = 1.5):
        self.eng = eng
        self.pts_b = np.asarray(pts_b, np.float64)
        self.nrm_b = np.asarray(nrm_b, np.float64)
        self.area = np.asarray(area, np.float64)
        self.P = len(self.area)
        d = eng._dev
        self._xw = wp.zeros(self.P, dtype=wp.vec3, device=d)
        self._nw = wp.zeros(self.P, dtype=wp.vec3, device=d)
        self._gma = wp.zeros(self.P, dtype=wp.vec3, device=d)
        self._out = wp.zeros(self.P, dtype=float, device=d)
        self._uout = wp.zeros(self.P, dtype=wp.vec3, device=d)
        self.rho_phys, self.pscale = float(rho_phys), float(pscale)
        self.friction = False          # add the wall-model skin friction (Spalding's law at the sample point)
        self.nu = 1.0e-6
        self.vscale = 1.0              # lattice velocity -> m/s
        self.F_friction = np.zeros(3)
        self.tau_w = np.zeros(len(self.area))
        self.delta = float(delta_cells) * eng._dx
        self.p = np.zeros(self.P)

    def compute(self, x_c, R, v, w, a_lin, a_ang, g=(0.0, 0.0, -9.81)):
        """Force and torque about ``x_c`` [N, N m] for the body pose (x_c, R) with acceleration (a_lin, a_ang)."""
        eng = self.eng
        r = self.pts_b @ R.T
        xw = x_c + r
        nw = self.nrm_b @ R.T
        aw = a_lin + np.cross(a_ang, r) + np.cross(w, np.cross(w, r))
        gma = np.asarray(g) - aw
        with eng._lock:
            wp.synchronize_stream(eng._stream)
            self._xw.assign(xw.astype(np.float32))
            self._nw.assign(nw.astype(np.float32))
            self._gma.assign(gma.astype(np.float32))
            wp.synchronize_stream(eng._dev)
            wp.launch(_k_wall_pressure, self.P, inputs=[eng._flags, eng._rho, eng.NX, eng.NY, eng._dims, eng._per, wp.vec3d(*eng._lo),
                                                       float(eng._dx), self._xw, self._nw, self._gma, float(self.delta), self.pscale,
                                                       self.rho_phys, self._out, eng._u, eng.N, self._uout], stream=eng._stream)
            wp.synchronize_stream(eng._stream)
        self.p = self._out.numpy().astype(np.float64)
        dF = -(self.p * self.area)[:, None] * nw
        if self.friction:
            # skin friction of the wall-stress model: the tangential velocity relative to the wall at the sample point (distance
            # delta) gives u_tau by Spalding's law; tau_w = rho u_tau^2 along that velocity (the same law the lattice uses)
            uf = self._uout.numpy().astype(np.float64) * self.vscale
            vw = v + np.cross(w, r)
            rel = uf - vw
            rel -= (rel * nw).sum(1, keepdims=True) * nw
            ut = np.linalg.norm(rel, axis=1)
            wet = self.p > 0
            utau = spalding_utau_np(ut, self.delta, self.nu)
            self.tau_w = np.where(wet, self.rho_phys * utau ** 2, 0.0)
            dFf = (self.tau_w * self.area / np.maximum(ut, 1e-12))[:, None] * rel
            self.F_friction = dFf.sum(axis=0)
            dF = dF + dFf
        F = dF.sum(axis=0)
        T = np.cross(r, dF).sum(axis=0)
        return F, T


def spalding_utau_np(ut, y, nu, kap=0.41, B=5.2, iters=40):
    """Friction velocity from Spalding's law (vectorised Newton, as _spalding_utau of the engine)."""
    ut = np.maximum(np.asarray(ut, float), 1e-12)
    eb = math.exp(-kap * B)
    u = np.maximum(np.sqrt(nu * ut / y), ut / 30.0)
    for _ in range(iters):
        up = ut / u
        ku = kap * up
        ek = np.exp(np.minimum(ku, 30.0))
        f = up + eb * (ek - 1 - ku - 0.5 * ku ** 2 - ku ** 3 / 6) - y * u / nu
        df = -(1 + eb * kap * (ek - 1 - ku - 0.5 * ku ** 2)) * up / u - y / nu
        u = np.clip(u - f / df, 0.2 * u, 5.0 * u)
    return u


def box_surface_points(parts, spacing: float, y_clip=None):
    """Quadrature points (midpoints of a grid of about ``spacing``) on the outer surface of a union of boxes given in the
    body frame (``parts``: objects with ``center``, ``half``, ``R``). Points inside another part (shared faces) are dropped.
    ``y_clip`` (ylo, yhi): body-frame y range kept (a 2-D slice: the faces of a box spanning a periodic slice are clipped to
    it and its y faces dropped). Returns points, outward normals, areas (body frame)."""
    P, N, A = [], [], []
    for k, p in enumerate(parts):
        h = np.asarray(p.half, float)
        for ax in range(3):
            for sgn in (-1.0, 1.0):
                o1, o2 = [a for a in range(3) if a != ax]
                lo1, hi1 = -h[o1], h[o1]
                lo2, hi2 = -h[o2], h[o2]
                if y_clip is not None:  # axis-aligned parts: local y is body y
                    if ax == 1:
                        continue
                    cy = float(np.asarray(p.center)[1])
                    if o1 == 1:
                        lo1, hi1 = max(lo1, y_clip[0] - cy), min(hi1, y_clip[1] - cy)
                    if o2 == 1:
                        lo2, hi2 = max(lo2, y_clip[0] - cy), min(hi2, y_clip[1] - cy)
                n1 = max(1, int(np.ceil((hi1 - lo1) / spacing)))
                n2 = max(1, int(np.ceil((hi2 - lo2) / spacing)))
                u = lo1 + (np.arange(n1) + 0.5) * (hi1 - lo1) / n1
                v = lo2 + (np.arange(n2) + 0.5) * (hi2 - lo2) / n2
                U, V = np.meshgrid(u, v, indexing="ij")
                loc = np.zeros((U.size, 3))
                loc[:, ax] = sgn * h[ax]
                loc[:, o1] = U.ravel()
                loc[:, o2] = V.ravel()
                nl = np.zeros(3)
                nl[ax] = sgn
                pb = np.asarray(p.center) + loc @ np.asarray(p.R).T
                nb = np.asarray(p.R) @ nl
                da = (hi1 - lo1) / n1 * (hi2 - lo2) / n2
                keep = np.ones(len(pb), bool)
                if y_clip is not None:
                    keep &= (pb[:, 1] >= y_clip[0]) & (pb[:, 1] <= y_clip[1])
                for j, q in enumerate(parts):
                    if j == k:
                        continue
                    ql = (pb - np.asarray(q.center)) @ np.asarray(q.R)
                    keep &= ~np.all(np.abs(ql) < np.asarray(q.half) - 1e-9, axis=1)
                P.append(pb[keep])
                N.append(np.broadcast_to(nb, (int(keep.sum()), 3)))
                A.append(np.full(int(keep.sum()), da))
    return np.concatenate(P), np.concatenate(N), np.concatenate(A)


# --------------------------------------------------------------------------------------------- momentum sources, gathers, height field
@wp.kernel
def _k_add_momentum(f: wp.array(dtype=float), flags: wp.array(dtype=wp.uint8), u: wp.array(dtype=float), N: int,
                    cells: wp.array(dtype=int), du: wp.array(dtype=wp.vec3)):
    """Velocity increment du (lattice) on padded cells by the exact difference method (a body force impulse)."""
    p = wp.tid()
    n = cells[p]
    if (int(flags[n]) & (FL | IF)) == 0:
        return
    drho = float(0.0)
    jx = float(0.0)
    jy = float(0.0)
    jz = float(0.0)
    for q in range(19):
        fq = f[q * N + n]
        drho += fq
        jx += float(we.CX[q]) * fq
        jy += float(we.CY[q]) * fq
        jz += float(we.CZ[q]) * fq
    rho = 1.0 + drho
    ux = jx / rho
    uy = jy / rho
    uz = jz / rho
    d = du[p]
    fa = we._feq(rho, ux, uy, uz)
    fb = we._feq(rho, ux + d[0], uy + d[1], uz + d[2])
    for q in range(19):
        f[q * N + n] = f[q * N + n] + (fb[q] - fa[q])
    u[n] = u[n] + d[0]
    u[N + n] = u[N + n] + d[1]
    u[2 * N + n] = u[2 * N + n] + d[2]


@wp.kernel
def _k_gather_u(f: wp.array(dtype=float), flags: wp.array(dtype=wp.uint8), N: int, cells: wp.array(dtype=int),
                out: wp.array(dtype=wp.vec4)):
    """Velocity (lattice) and a liquid flag of padded cells (from the populations; 0 for gas and solid cells)."""
    p = wp.tid()
    n = cells[p]
    if (int(flags[n]) & (FL | IF)) == 0:
        out[p] = wp.vec4(0.0)
        return
    drho = float(0.0)
    jx = float(0.0)
    jy = float(0.0)
    jz = float(0.0)
    for q in range(19):
        fq = f[q * N + n]
        drho += fq
        jx += float(we.CX[q]) * fq
        jy += float(we.CY[q]) * fq
        jz += float(we.CZ[q]) * fq
    rho = 1.0 + drho
    out[p] = wp.vec4(jx / rho, jy / rho, jz / rho, 1.0)


@wp.kernel
def _k_heightfield(flags: wp.array(dtype=wp.uint8), mass: wp.array(dtype=float), rho: wp.array(dtype=float), NX: int, NY: int,
                   nz: int, step: int, out: wp.array2d(dtype=float)):
    """Liquid column height (cells) of every ``step``-th column: liquid 1, interface mass / density. A column that holds a
    moving obstacle's cell (a floating body) is returned negative (-1): the drawing fills it from its neighbours."""
    j, i = wp.tid()
    x = i * step + 1
    y = j * step + 1
    s = float(0.0)
    mv = int(0)
    for z in range(nz):
        n = x + NX * (y + NY * (z + 1))
        fl = int(flags[n])
        if (fl & FL) != 0:
            s += 1.0
        elif (fl & IF) != 0:
            s += wp.clamp(mass[n] / rho[n], 0.0, 1.0)
        if (fl & we.MV) != 0:
            mv = 1
    out[j, i] = wp.where(mv != 0, -1.0, s)


class CellOps:
    """Momentum sources on, and velocity samples of, arbitrary cell lists (positions in metres -> padded cells)."""

    def __init__(self, eng, cap: int = 4096):
        self.eng = eng
        d = eng._dev
        self.cap = cap
        self._cells = wp.zeros(cap, dtype=int, device=d)
        self._du = wp.zeros(cap, dtype=wp.vec3, device=d)
        self._uo = wp.zeros(cap, dtype=wp.vec4, device=d)

    def cell_index(self, P: np.ndarray) -> np.ndarray:
        eng = self.eng
        ijk = np.floor((np.asarray(P, float) - np.asarray(eng._lo)) / eng._dx).astype(int)
        ijk = np.clip(ijk, 0, np.array([eng._nx, eng._ny, eng._nz]) - 1)
        return (ijk[:, 0] + 1) + eng.NX * ((ijk[:, 1] + 1) + eng.NY * (ijk[:, 2] + 1))

    def add_momentum(self, cells: np.ndarray, du_lat: np.ndarray) -> None:
        eng = self.eng
        n = len(cells)
        if n == 0:
            return
        with eng._lock:
            wp.synchronize_stream(eng._stream)
            self._cells.assign(np.concatenate([cells, np.zeros(self.cap - n, int)]).astype(np.int32))
            self._du.assign(np.concatenate([du_lat, np.zeros((self.cap - n, 3))]).astype(np.float32))
            wp.synchronize_stream(eng._dev)
            wp.launch(_k_add_momentum, n, inputs=[eng._f[eng._cur], eng._flags, eng._u, eng.N, self._cells, self._du], stream=eng._stream)
            eng._mirrors.clear()

    def velocity(self, cells: np.ndarray) -> np.ndarray:
        """(n, 4): lattice velocity and liquid flag of the cells."""
        eng = self.eng
        n = len(cells)
        if n == 0:
            return np.zeros((0, 4))
        with eng._lock:
            wp.synchronize_stream(eng._stream)
            self._cells.assign(np.concatenate([cells, np.zeros(self.cap - n, int)]).astype(np.int32))
            wp.synchronize_stream(eng._dev)
            wp.launch(_k_gather_u, n, inputs=[eng._f[eng._cur], eng._flags, eng.N, self._cells, self._uo], stream=eng._stream)
            wp.synchronize_stream(eng._stream)
        return self._uo.numpy()[:n].astype(np.float64)


class HeightField:
    """Water height [m] over the tank floor on every ``step``-th column (for drawing)."""

    def __init__(self, eng, step: int = 1):
        self.eng, self.step = eng, int(step)
        self.ny = (eng._ny + step - 1) // step
        self.nx = (eng._nx + step - 1) // step
        self._out = wp.zeros((self.ny, self.nx), dtype=float, device=eng._dev)

    def read(self) -> np.ndarray:
        eng = self.eng
        with eng._lock:
            wp.launch(_k_heightfield, (self.ny, self.nx), inputs=[eng._flags, eng._mass, eng._rho, eng.NX, eng.NY, eng._nz, self.step,
                                                                  self._out], stream=eng._stream)
            wp.synchronize_stream(eng._stream)
        h = self._out.numpy().astype(np.float64)
        bad = h < 0
        if bad.any():  # fill the body's footprint from the neighbours (drawing only)
            h[bad] = np.nan
            for _ in range(64):
                m = np.isnan(h)
                if not m.any():
                    break
                p = np.pad(h, 1, mode="edge")
                nb = np.stack([p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]])
                fill = np.nanmean(np.where(np.isnan(nb), np.nan, nb), axis=0)
                h[m] = fill[m]
            h[np.isnan(h)] = np.nanmean(h)
        return h * eng._dx
