"""Boat-following lattice window: the LBM domain moves with the boat by whole cells, the incident waves are imposed in forcing
zones along the window's rim and the outgoing (radiated, diffracted, wake) waves are absorbed there.

* Shift (:meth:`Window.shift`): every per-cell array of the engine (both population buffers, flags, mass, density, velocity,
  fill, obstacle stamps and the per-step work arrays) is moved by (sx, sy) whole cells on the GPU, the lattice origin ``lo``
  moves by (sx, sy) dx, so world coordinates stay world coordinates (boxes, surface sample points, propeller and rudder
  cells), and the strip that enters is filled with the incident wave's state (fill from the linear elevation, hydrostatic
  density of the liquid column above the cell as the engine's own initialisation, Airy velocity, equilibrium populations).
  Then the engine's neighbour status and tile marks are rebuilt over all tiles and its CUDA graphs are captured again (they
  hold ``lo``). Nothing in src/lbm changes: without a Window the engine runs bitwise as before.
* Forcing zones: the momentum source of Peric & Abdel-Maksoud (2018, Ocean Eng. 147, 132, their eq. 5),
  q_i = gamma b (u_i,ref - u_i), with u_ref the incident wave's Airy velocity (instead of 0 in the absorbing layers of
  :class:`src.marine.lbm_tools.DampZone`), integrated exactly over the interval (u <- u_ref + (u - u_ref) exp(-gamma b dt))
  and applied by the exact difference method (Kupershtokh 2009), b the exponential blending of Choi & Yoon (2009) of the
  distance to the nearest window edge. This is the "relaxation towards the incident wave" of wave-generation zones
  (Jacobsen, Fuhrman & Fredsoe 2012, Int. J. Numer. Meth. Fluids 70, 1073; Peric & Abdel-Maksoud 2018 force the volume
  fraction too); the mass-tracking free surface cannot relax the fill without converting cells, so only the momentum is
  forced (as in the absorbing layers, which Peric & Abdel-Maksoud show reach C_R < 1 % with the momentum alone).
"""

from __future__ import annotations

import math

import numpy as np

from ..lbm import warp_engine as we

wp = we.wp
FL, IF, GS = we.FL, we.IF, we.GS


@wp.kernel
def _k_shift_f(dst: wp.array(dtype=float), src: wp.array(dtype=float), C: int, NX: int, NY: int, N: int, nx: int, ny: int,
               sx: int, sy: int, fill: float):
    z, y, x = wp.tid()
    # interior cell (x + 1, y + 1, z + 1) takes the interior cell (x + 1 + sx, y + 1 + sy, z + 1); outside: fill
    n = (x + 1) + NX * ((y + 1) + NY * (z + 1))
    xs = x + sx
    ys = y + sy
    ok = xs >= 0 and xs < nx and ys >= 0 and ys < ny
    m = (xs + 1) + NX * ((ys + 1) + NY * (z + 1))
    for c in range(C):
        if ok:
            dst[c * N + n] = src[c * N + m]
        else:
            dst[c * N + n] = fill


@wp.kernel
def _k_shift_i(dst: wp.array(dtype=int), src: wp.array(dtype=int), NX: int, NY: int, nx: int, ny: int, sx: int, sy: int, fill: int):
    z, y, x = wp.tid()
    n = (x + 1) + NX * ((y + 1) + NY * (z + 1))
    xs = x + sx
    ys = y + sy
    if xs >= 0 and xs < nx and ys >= 0 and ys < ny:
        dst[n] = src[(xs + 1) + NX * ((ys + 1) + NY * (z + 1))]
    else:
        dst[n] = fill


@wp.kernel
def _k_shift_u8(dst: wp.array(dtype=wp.uint8), src: wp.array(dtype=wp.uint8), NX: int, NY: int, nx: int, ny: int, sx: int, sy: int,
                fill: wp.uint8):
    z, y, x = wp.tid()
    n = (x + 1) + NX * ((y + 1) + NY * (z + 1))
    xs = x + sx
    ys = y + sy
    if xs >= 0 and xs < nx and ys >= 0 and ys < ny:
        dst[n] = src[(xs + 1) + NX * ((ys + 1) + NY * (z + 1))]
    else:
        dst[n] = fill


@wp.kernel
def _k_shift_v3(dst: wp.array(dtype=wp.vec3), src: wp.array(dtype=wp.vec3), NX: int, NY: int, nx: int, ny: int, sx: int, sy: int):
    z, y, x = wp.tid()
    n = (x + 1) + NX * ((y + 1) + NY * (z + 1))
    xs = x + sx
    ys = y + sy
    if xs >= 0 and xs < nx and ys >= 0 and ys < ny:
        dst[n] = src[(xs + 1) + NX * ((ys + 1) + NY * (z + 1))]
    else:
        dst[n] = wp.vec3(0.0, 0.0, 0.0)


@wp.kernel
def _k_fill_cells(f0: wp.array(dtype=float), f1: wp.array(dtype=float), flags: wp.array(dtype=wp.uint8), mass: wp.array(dtype=float),
                  rho: wp.array(dtype=float), u: wp.array(dtype=float), N: int, cells: wp.array(dtype=int),
                  fl: wp.array(dtype=wp.uint8), r: wp.array(dtype=float), m: wp.array(dtype=float), uv: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    n = cells[i]
    flags[n] = fl[i]
    mass[n] = m[i]
    v = uv[i]
    rr = r[i]
    rho[n] = rr
    u[n] = v[0]
    u[N + n] = v[1]
    u[2 * N + n] = v[2]
    fe = we._feq(rr, v[0], v[1], v[2])
    for q in range(19):
        f0[q * N + n] = fe[q]
        f1[q * N + n] = fe[q]


@wp.kernel
def _k_force_wave(f: wp.array(dtype=float), flags: wp.array(dtype=wp.uint8), u: wp.array(dtype=float), NX: int, NY: int, N: int,
                  nx: int, ny: int, nz: int, lo: wp.vec3d, dx: float, zw: float, gdt: float, t: float, depth: float, vscale: float,
                  wa: wp.array(dtype=wp.vec4), wb: wp.array(dtype=wp.vec2), nw: int):
    z, y, x = wp.tid()
    n = (x + 1) + NX * ((y + 1) + NY * (z + 1))
    fl = int(flags[n])
    if (fl & (FL | IF)) == 0:
        return
    # distance to the nearest side edge of the window [m]
    xc = float(lo[0]) + (float(x) + 0.5) * dx
    yc = float(lo[1]) + (float(y) + 0.5) * dx
    zc = float(lo[2]) + (float(z) + 0.5) * dx
    de = wp.min(wp.min(float(x) + 0.5, float(nx) - float(x) - 0.5), wp.min(float(y) + 0.5, float(ny) - float(y) - 0.5)) * dx
    if de >= zw:
        return
    chi = 1.0 - de / zw
    b = (wp.exp(chi * chi) - 1.0) / (2.718281828459045 - 1.0)
    e = wp.exp(-gdt * b)
    # incident wave (Airy, finite depth), velocity at the cell (above the still level: the value at the still level)
    zz = wp.min(zc, depth)
    ur = float(0.0)
    vr = float(0.0)
    wr = float(0.0)
    for k in range(nw):
        p = wa[k]       # a, omega, k, chi
        q = wb[k]       # phase, kh
        th = p[2] * (xc * wp.cos(p[3]) + yc * wp.sin(p[3])) - p[1] * t + q[0]
        sh = wp.sinh(q[1])
        ch = wp.cosh(p[2] * zz) / sh
        sz = wp.sinh(p[2] * zz) / sh
        uh = p[0] * p[1] * ch * wp.cos(th)
        ur += uh * wp.cos(p[3])
        vr += uh * wp.sin(p[3])
        wr += p[0] * p[1] * sz * wp.sin(th)
    ur = ur / vscale
    vr = vr / vscale
    wr = wr / vscale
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
    rr = 1.0 + drho
    ux = jx / rr
    uy = jy / rr
    uz = jz / rr
    vx = ur + (ux - ur) * e
    vy = vr + (uy - vr) * e
    vz = wr + (uz - wr) * e
    fa = we._feq(rr, ux, uy, uz)
    fb = we._feq(rr, vx, vy, vz)
    for q in range(19):
        f[q * N + n] = f[q * N + n] + (fb[q] - fa[q])
    u[n] = u[n] + (vx - ux)
    u[N + n] = u[N + n] + (vy - uy)
    u[2 * N + n] = u[2 * N + n] + (vz - uz)


def _copy(a, st):
    c = wp.empty_like(a)
    wp.copy(c, a, stream=st)
    return c


def airy_state(waves, x, y, z, t, depth):
    """Elevation (at x, y) and Airy velocity (at x, y, z, z <= depth) of a sum of regular waves (a, omega, k, chi, phase); z
    measured from the floor (the engine's frame)."""
    eta = np.zeros(np.broadcast(x, y).shape)
    uu = np.zeros(np.broadcast(x, y, z).shape + (3,))
    zz = np.minimum(z, depth)
    for a, om, k, chi, ph in waves:
        th = k * (x * math.cos(chi) + y * math.sin(chi)) - om * t + ph
        eta = eta + a * np.cos(th)
        sh = math.sinh(k * depth)
        uh = a * om * np.cosh(k * zz) / sh * np.cos(th)
        uu[..., 0] += uh * math.cos(chi)
        uu[..., 1] += uh * math.sin(chi)
        uu[..., 2] += a * om * np.sinh(k * zz) / sh * np.sin(th)
    return eta, uu


class Window:
    """The lattice of ``tank`` (a :class:`src.marine.tank.WaveTank` without wavemaker or layers) as a window that follows a
    point; ``waves``: list of (a, omega, k, chi, phase) of the incident field, eta = a cos(k (x cos chi + y sin chi) - omega t
    + phase) in world coordinates."""

    def __init__(self, tank, waves, zone: float, gamma: float):
        self.tank, self.eng = tank, tank.eng
        self.waves = list(waves)
        self.zone, self.gamma = float(zone), float(gamma)
        self.depth = tank.s.depth
        d = self.eng._dev
        nw = max(1, len(self.waves))
        self._wa = wp.array(np.array([[w[0], w[1], w[2], w[3]] for w in self.waves] or [[0, 0, 0, 0]], np.float32), dtype=wp.vec4, device=d)
        self._wb = wp.array(np.array([[w[4], w[2] * self.depth] for w in self.waves] or [[0, 1]], np.float32), dtype=wp.vec2, device=d)
        self.nw = len(self.waves)
        self.shifts = 0
        self.cells_shifted = np.zeros(2, int)

    # ------------------------------------------------------------------ the incident field on the whole lattice
    def init_fields(self, t: float = 0.0, exclude=None):
        """Fill the lattice with the incident wave at time t (fill, hydrostatic density, Airy velocity); ``exclude``: (nx, ny,
        nz) mask of cells without water (floating bodies)."""
        lbm = self.tank.lbm
        xc, yc, zc = lbm.cell_centers()
        X, Y = np.meshgrid(xc, yc, indexing="ij")
        eta, _ = airy_state(self.waves, X, Y, 0.0, t, self.depth)
        dx = self.tank.s.dx
        zb = zc[None, None, :] - 0.5 * dx
        phi = np.clip((self.depth + eta[:, :, None] - zb) / dx, 0.0, 1.0)
        if exclude is not None:
            phi[exclude] = 0.0
        _, U = airy_state(self.waves, X[:, :, None], Y[:, :, None], zc[None, None, :], t, self.depth)
        # density from the linear wave pressure (the engine's own initialisation would take the hydrostatic pressure of the
        # liquid column above the cell, which misses the dynamic pressure of the wave)
        g = float(np.linalg.norm(self.eng._g_lat))
        rho = 1.0 + 3.0 * g * self.pressure_head(X[:, :, None], Y[:, :, None], zc[None, None, :], t) / dx
        u_lat = U / lbm.units.velocity_scale
        lbm._s.initialize(np.ascontiguousarray(phi.transpose(2, 1, 0)).astype(np.float32), None,
                          np.ascontiguousarray(rho.transpose(2, 1, 0)).astype(np.float32),
                          np.ascontiguousarray(u_lat.transpose(2, 1, 0, 3)).astype(np.float32))

    def pressure_head(self, x, y, z, t):
        """Linear incident-wave pressure over rho g [m] at the points (z from the floor): (h - z) + eta cosh(k z) / cosh(k h)
        below the still level, eta + h - z in the crest above it, 0 above the surface."""
        h = self.depth
        dyn = np.zeros(np.broadcast(x, y, z).shape)
        eta = np.zeros(np.broadcast(x, y).shape)
        for a, om, k, chi, ph in self.waves:
            e = a * np.cos(k * (x * math.cos(chi) + y * math.sin(chi)) - om * t + ph)
            eta = eta + e
            dyn = dyn + e * np.cosh(k * np.minimum(z, h)) / math.cosh(k * h)
        head = np.where(z <= h, (h - z) + dyn, eta + h - z)
        return np.maximum(head, 0.0)

    # ------------------------------------------------------------------ forcing zones
    def force(self, dt: float, t: float) -> None:
        eng = self.eng
        if self.nw == 0:
            return
        with eng._lock:
            wp.launch(_k_force_wave, (eng._nz, eng._ny, eng._nx),
                      inputs=[eng._f[eng._cur], eng._flags, eng._u, eng.NX, eng.NY, eng.N, eng._nx, eng._ny, eng._nz, wp.vec3d(*eng._lo),
                              float(eng._dx), self.zone, float(self.gamma * dt), float(t), float(self.depth),
                              float(self.tank.units.velocity_scale), self._wa, self._wb, self.nw], stream=eng._stream)
            eng._mirrors.clear()

    # ------------------------------------------------------------------ shift by whole cells
    def shift(self, sx: int, sy: int, t: float) -> None:
        """Move the window by (sx, sy) cells (positive: towards +x, +y)."""
        if sx == 0 and sy == 0:
            return
        eng = self.eng
        nx, ny, nz = eng._nx, eng._ny, eng._nz
        NX, NY, N = eng.NX, eng.NY, eng.N
        st = eng._stream
        sh = (nz, ny, nx)
        with eng._lock:
            wp.synchronize_stream(st)
            for buf in eng._f:
                tmp = _copy(buf, st)
                wp.launch(_k_shift_f, sh, inputs=[buf, tmp, we.Q, NX, NY, N, nx, ny, sx, sy, 0.0], stream=st)
            for name, C, fill in (("_mass", 1, 0.0), ("_phi", 1, 0.0), ("_rho", 1, 1.0), ("_u", 3, 0.0), ("_excess", 1, 0.0),
                                  ("_eshare", 1, 0.0), ("_drho", 1, 0.0)):
                a = getattr(eng, name)
                tmp = _copy(a, st)
                wp.launch(_k_shift_f, sh, inputs=[a, tmp, C, NX, NY, N, nx, ny, sx, sy, fill], stream=st)
            for name, fill in (("_obst", -1), ("_stamp", -1), ("_tflag", 0), ("_dec", 0), ("_emode", 0)):
                a = getattr(eng, name)
                tmp = _copy(a, st)
                wp.launch(_k_shift_i, sh, inputs=[a, tmp, NX, NY, nx, ny, sx, sy, fill], stream=st)
            for name, fill in (("_flags", GS), ("_cmask", 0), ("_gmask", 0)):
                a = getattr(eng, name)
                tmp = _copy(a, st)
                wp.launch(_k_shift_u8, sh, inputs=[a, tmp, NX, NY, nx, ny, sx, sy, wp.uint8(fill)], stream=st)
            tmp = _copy(eng._du, st)
            wp.launch(_k_shift_v3, sh, inputs=[eng._du, tmp, NX, NY, nx, ny, sx, sy], stream=st)
            wp.synchronize_stream(st)
            eng._lo = eng._lo + np.array([sx, sy, 0.0]) * eng._dx
            # the strip that entered: the incident wave's state
            ix = np.arange(nx)
            iy = np.arange(ny)
            new_x = (ix + sx < 0) | (ix + sx >= nx)
            new_y = (iy + sy < 0) | (iy + sy >= ny)
            I, J = np.meshgrid(ix, iy, indexing="ij")
            colmask = new_x[I] | new_y[J]
            ci, cj = I[colmask], J[colmask]
            if len(ci):
                dx = eng._dx
                lo = eng._lo
                xw = lo[0] + (ci + 0.5) * dx
                yw = lo[1] + (cj + 0.5) * dx
                zc = lo[2] + (np.arange(nz) + 0.5) * dx
                eta, _ = airy_state(self.waves, xw, yw, 0.0, t, self.depth)
                zb = zc[None, :] - 0.5 * dx
                phi = np.clip((self.depth + eta[:, None] - zb) / dx, 0.0, 1.0)     # (M, nz)
                g = float(np.linalg.norm(eng._g_lat))
                rho = 1.0 + 3.0 * g * self.pressure_head(xw[:, None], yw[:, None], zc[None, :], t) / dx
                _, U = airy_state(self.waves, xw[:, None], yw[:, None], zc[None, :], t, self.depth)
                U = U / self.tank.units.velocity_scale
                fl = np.where(phi >= 1.0, FL, np.where(phi <= 1e-6, GS, IF)).astype(np.uint8)
                # a liquid cell under a gas or interface cell of its column becomes interface (as the engine's initialisation)
                gas_above = np.zeros_like(fl, bool)
                gas_above[:, :-1] = fl[:, 1:] == GS
                fl = np.where((fl == FL) & gas_above, IF, fl).astype(np.uint8)
                live = fl != GS
                rho = np.where(live, rho, 1.0)
                U = np.where(live[..., None], U, 0.0)
                mass = np.where(fl == FL, rho, np.where(fl == IF, rho * phi, 0.0))
                K = np.arange(nz)
                cells = ((ci[:, None] + 1) + NX * ((cj[:, None] + 1) + NY * (K[None, :] + 1))).ravel().astype(np.int32)
                d = eng._dev
                args = [wp.array(cells, dtype=int, device=d), wp.array(fl.ravel(), dtype=wp.uint8, device=d),
                        wp.array(rho.ravel().astype(np.float32), dtype=float, device=d), wp.array(mass.ravel().astype(np.float32), dtype=float, device=d),
                        wp.array(U.reshape(-1, 3).astype(np.float32), dtype=wp.vec3, device=d)]
                wp.synchronize_stream(d)
                wp.launch(_k_fill_cells, len(cells), inputs=[eng._f[0], eng._f[1], eng._flags, eng._mass, eng._rho, eng._u, N] + args, stream=st)
            # neighbour status and tile marks over all tiles; voxelisation marks everywhere; graphs again (they hold lo)
            eng._status()
            eng._mV.fill_(1)
            eng._mA.fill_(1)
            eng._mD.fill_(1)
            wp.synchronize_stream(st)
            wp.synchronize_stream(eng._dev)
            eng._graphs = {}
            eng._mirrors.clear()
            eng._dirty = True
        self.shifts += 1
        self.cells_shifted += (sx, sy)

    def follow(self, x_target: np.ndarray, centre_offset=(0.0, 0.0), min_cells: int = 4, t: float = 0.0) -> None:
        """Shift so that the point ``x_target`` (world) stays within ``min_cells`` of the window centre + offset."""
        eng = self.eng
        c = eng._lo[:2] + 0.5 * np.array([eng._nx, eng._ny]) * eng._dx + np.asarray(centre_offset)
        d = (np.asarray(x_target)[:2] - c) / eng._dx
        s = np.where(np.abs(d) >= min_cells, np.round(d).astype(int), 0)
        if s.any():
            self.shift(int(s[0]), int(s[1]), t)


class WindowTank:
    """A wave tank whose lattice is a :class:`Window` following the boat: no wavemaker, forcing zones of width ``zone``
    along all four side edges towards the incident waves, lattice origin at ``lo_xy`` (world) at the start. The interface of
    :class:`src.marine.tank.WaveTank` that :class:`src.marine.coupling.FloatingBody` uses (s.extra_obstacles, t, dt_ctrl,
    units, eng, lbm, step, covered)."""

    def __init__(self, s, waves, lo_xy, zone: float, gamma: float):
        from ..lbm import LBMSimulation, lattice_units
        from .tank import WaveTank
        self.s = s
        om = 2.0 * math.pi / s.period
        from . import waves as wv
        k = wv.wavenumber(om, s.depth)
        self.omega, self.k, self.c = om, k, om / k
        dt = s.c_lat * s.dx / self.c
        self.units = lattice_units(s.dx, nu=1.0e-6, dt=dt, u_char=self.c, height=s.depth, warn=False)
        lo = (float(lo_xy[0]), float(lo_xy[1]), 0.0)
        hi = (lo[0] + s.length, lo[1] + s.width, s.depth + s.air)
        self.lbm = LBMSimulation(lo, hi, units=self.units, smagorinsky=s.smagorinsky, periodic=(False, False, False))
        self.eng = self.lbm._s
        self.nx, self.ny, self.nz = self.lbm.shape
        self.dt_ctrl = s.n_c * self.units.dt
        self.t = 0.0
        self.window = Window(self, waves, zone, gamma)
        ex = self.covered(s.init_exclude) if len(s.init_exclude) else None
        self.window.init_fields(0.0, exclude=ex)
        self._covered = WaveTank.covered
        self._set_obstacles = lambda X, V: WaveTank._set_obstacles(self, X, V)
        self._set_obstacles(0.0, 0.0)

    def covered(self, boxes):
        from .tank import WaveTank
        return WaveTank.covered(self, boxes)

    def sync_lo(self):
        self.lbm.lo = np.asarray(self.eng._lo, float).copy()
        self.lbm.hi = self.lbm.lo + self.lbm.dx * np.asarray(self.lbm.shape)

    def follow(self, x_target, min_cells: int = 4, centre_offset=(0.0, 0.0)):
        self.window.follow(x_target, centre_offset=centre_offset, min_cells=min_cells, t=self.t)
        self.sync_lo()

    def step(self) -> None:
        t1 = self.t + self.dt_ctrl
        if len(self.s.extra_obstacles):
            self._set_obstacles(0.0, 0.0)
        self.lbm.advance(self.dt_ctrl)
        self.window.force(self.dt_ctrl, t1)
        self.t = t1

    def info(self) -> dict:
        s = self.s
        return {"window": True, "cells": int(self.nx * self.ny * self.nz), "shape": [self.nx, self.ny, self.nz], "dx": s.dx,
                "dt": self.units.dt, "zone": self.window.zone, "gamma": self.window.gamma, "shifts": self.window.shifts,
                "cells_shifted": self.window.cells_shifted.tolist()}
