"""Numerical wave tank on the free-surface LBM: piston wavemaker (a moving box in the lattice), absorbing layer, probes.

Layout (x along the tank, z up, the bottom of the lattice at z = 0 is the tank floor):

    x = 0 | piston (box, its face at x_p + X(t)) | ... working section ... | absorbing layer (last ``zone`` metres) | x = Lx

The piston is a kinematic box of the engine moving with the paddle signal X(t) (half-way bounce-back with the
moving-wall term, so the water receives the volume flux of the paddle; the force of the water on the paddle is the
momentum exchange of the engine). Two-dimensional tanks are a thin periodic slice in y (``ny`` cells).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..lbm import LBMSimulation, Obstacle, lattice_units
from . import waves
from .lbm_tools import DampZone, Probes


@dataclass
class TankSettings:
    depth: float = 0.9               # water depth h [m]
    length: float = 9.0              # lattice length Lx [m]
    air: float = 0.15                # air above the still water [m]
    width: float | None = None       # None: 2-D slice of ``ny`` cells, periodic in y
    ny: int = 4
    dx: float = 0.01                 # lattice spacing [m]
    period: float = 0.93             # wave period T [s]
    height: float = 0.027            # target wave height H [m]
    ramp_periods: float = 3.0        # cosine ramp of the paddle signal
    second_order: bool = False       # Madsen (1971) second-order paddle correction
    piston_x: float = 0.15           # mean position of the paddle face [m]
    zone: float | None = None        # absorbing layer length [m] (None: two wavelengths)
    zone_gamma: float | None = None  # source coefficient [1/s] (None: from the wave, see make())
    zone_n: float = 2.0
    refine: bool = False             # two-level lattice of the engine (coarse cells deep in the water, src/lbm/warp_refine.py)
    zone_side: float = 0.0           # layers along the side walls [m] (3-D basins)
    zone_left: float = 0.0           # absorbing layer at x = 0 as well [m] (tanks without a wavemaker)
    c_lat: float = 0.05              # phase speed of the wave in lattice units (sets dt; << c_s = 0.577)
    smagorinsky: float = 0.17         # Lilly (1967) constant; 0.1 lets a spurious near-surface mean current grow (research.md)
    n_c: int = 8                     # lattice steps per control step (paddle update, absorbing layer, probes)
    wavemaker: bool = True
    extra_obstacles: list = field(default_factory=list)
    init_exclude: list = field(default_factory=list)   # obstacles whose cells start without water
    init_wave: bool = False          # start with the paddle's linear wave already in the tank (no ramp)


class WaveTank:
    def __init__(self, s: TankSettings, backend: str | None = None):
        self.s = s
        self.omega = 2.0 * math.pi / s.period
        self.k = waves.wavenumber(self.omega, s.depth)
        self.L = 2.0 * math.pi / self.k
        self.c = self.omega / self.k
        dt = s.c_lat * s.dx / self.c
        units = lattice_units(s.dx, nu=1.0e-6, dt=dt, u_char=self.c, height=s.depth, warn=False)
        self.units = units
        if s.width is None:
            ny = s.ny
            per = (False, True, False)
        else:
            ny = int(round(s.width / s.dx))
            per = (False, False, False)
        hi = (s.length, ny * s.dx, s.depth + s.air)
        self.lbm = LBMSimulation((0.0, 0.0, 0.0), hi, units=units, smagorinsky=s.smagorinsky, periodic=per, backend=backend,
                                 refine=s.refine)
        self.eng = self.lbm._s
        nx, ny, nz = self.lbm.shape
        self.nx, self.ny, self.nz = nx, ny, nz
        # no water where the paddle box stands (its cells would be handed to the surface pool at the first step and raise the level)
        x_fill = s.piston_x if s.wavemaker else 0.0
        vel = None
        if s.init_wave and s.wavemaker:
            # start with the linear progressive wave that the paddle makes already in the tank (eta = a cos(k (x - x_p) - w t)
            # at t = 0, Airy velocities; tapered out over the absorbing layer); the paddle then runs without a ramp
            xc, yc, zc = self.lbm.cell_centers()
            a = 0.5 * s.height
            zone = s.zone if s.zone is not None else 2.0 * self.L
            chi = np.clip((xc - (s.length - zone)) / zone, 0.0, 1.0)
            taper = 1.0 - (np.exp(chi ** 2) - 1.0) / (math.e - 1.0)
            th = self.k * (xc - s.piston_x)
            eta = a * np.cos(th) * taper * (xc >= s.piston_x)
            zb = zc[None, :] - 0.5 * s.dx
            col = np.clip((s.depth + eta[:, None] - zb) / s.dx, 0.0, 1.0)  # (nx, nz)
            phi = np.broadcast_to(col[:, None, :], self.lbm.shape).copy()
            phi[xc < x_fill] = 0.0
            kh = self.k * s.depth
            zz = np.clip(zc, 0.0, s.depth)
            ch = np.cosh(self.k * zz) / math.sinh(kh)
            sh = np.sinh(self.k * zz) / math.sinh(kh)
            vel = np.zeros(self.lbm.shape + (3,), np.float32)
            amp = (a * self.omega * taper)[:, None]
            vel[..., 0] = (amp * np.cos(th)[:, None] * ch[None, :])[:, None, :]
            vel[..., 2] = (amp * np.sin(th)[:, None] * sh[None, :])[:, None, :]
            s.ramp_periods = 0.0
        else:
            phi = self.lbm.fill_box((x_fill, 0.0, 0.0), (hi[0], hi[1], s.depth))
        if len(s.init_exclude):  # no water in the cells the floating bodies cover at the start (the level stays at the depth)
            phi[self.covered(s.init_exclude)] = 0.0
        self.lbm.set_fluid(phi=phi, velocity=vel)
        self.dt_ctrl = s.n_c * units.dt
        # paddle signal
        self.X1 = 0.5 * s.height / waves.piston_biesel(self.k, s.depth)
        self.X2 = 0.0
        if s.second_order:
            self.X1, self.X2 = waves.piston_madsen_second_order(s.height, self.k, s.depth)
        self.t = 0.0
        self._pw = 2.0 * s.piston_x + 0.4  # paddle box thickness (sticks out of the lattice behind x = 0)
        self._ph = 0.5 * (s.depth + s.air) + 0.2
        # absorbing layer
        zone = s.zone if s.zone is not None else 2.0 * self.L
        self.zone = zone
        gamma = s.zone_gamma
        if gamma is None:
            gamma = self.default_gamma()
        self.gamma = gamma
        i1 = nx
        i0 = max(0, int(round((s.length - zone) / s.dx)))
        self.damp = DampZone(self.eng, i0, i1, gamma, n=s.zone_n)
        self.damp_left = None
        if s.zone_left:  # a second layer at x = 0 (no wavemaker: free-decay tests radiate waves both ways)
            self.damp_left = DampZone(self.eng, 0, int(round(s.zone_left / s.dx)), gamma, n=s.zone_n, reverse=True)
        self.damp_side = []
        if s.zone_side and s.width is not None:  # layers along both side walls (a wave basin)
            m = int(round(s.zone_side / s.dx))
            self.damp_side = [DampZone(self.eng, 0, m, gamma, n=s.zone_n, reverse=True, axis=1),
                              DampZone(self.eng, ny - m, ny, gamma, n=s.zone_n, axis=1)]
        self._set_obstacles(0.0, 0.0)

    def default_gamma(self) -> float:
        """Forcing strength of the absorbing layer: gamma = pi omega, the optimum Peric & Abdel-Maksoud (2016) found for a
        layer of two wavelengths with the exponential blending (n = 2) and forcing of the x and z momentum (quoted in
        Peric & Abdel-Maksoud 2018, Ocean Eng. 147, 132, Sect. 2: "gamma_opt ~ pi omega, which gives C_R < 1 % for
        x_d = 2 lambda"); source term q_i = gamma b(x) (u_i,ref - u_i), their eq. (5), u_ref = 0."""
        return math.pi * self.omega

    # ------------------------------------------------------------------ paddle
    def paddle(self, t: float) -> float:
        s = self.s
        tr = s.ramp_periods * s.period
        r = 1.0 if t >= tr else 0.5 * (1.0 - math.cos(math.pi * max(t, 0.0) / tr))
        return r * (self.X1 * math.sin(self.omega * t) + self.X2 * math.sin(2.0 * self.omega * t))

    def _piston_box(self, X: float, V: float) -> Obstacle:
        s = self.s
        cx = s.piston_x + X - 0.5 * self._pw
        return Obstacle(center=(cx, 0.5 * self.ny * s.dx, 0.5 * (s.depth + s.air)),
                        half_extents=(0.5 * self._pw, 0.5 * self.ny * s.dx + 0.5, self._ph), velocity=(V, 0.0, 0.0))

    def _set_obstacles(self, X: float, V: float) -> None:
        """Paddle box plus ``extra_obstacles`` (a list of Obstacle, or a tuple of arrays (C, R, H, V, W) for many boxes)."""
        C, Rm, H, Vv, W = [], [], [], [], []
        if self.s.wavemaker:
            p = self._piston_box(X, V)
            C.append(p.center[None]); Rm.append(p.rotation[None]); H.append(p.half_extents[None]); Vv.append(p.velocity[None]); W.append(p.omega[None])
        ex = self.s.extra_obstacles
        if isinstance(ex, tuple):
            for lst, a in zip((C, Rm, H, Vv, W), ex):
                lst.append(np.asarray(a, float).reshape(-1, *((3, 3) if lst is Rm else (3,))))
        elif ex:
            C.append(np.array([o.center for o in ex])); Rm.append(np.array([o.rotation for o in ex]))
            H.append(np.array([o.half_extents for o in ex])); Vv.append(np.array([o.velocity for o in ex])); W.append(np.array([o.omega for o in ex]))
        if not C:
            self.lbm._s.set_obstacles(np.zeros((0, 3)), np.zeros((0, 3, 3)), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3)))
            return
        self.lbm._s.set_obstacles(np.concatenate(C), np.concatenate(Rm), np.concatenate(H), np.concatenate(Vv), np.concatenate(W))

    def step(self) -> None:
        """One control step: paddle pose and velocity for the interval, n_c lattice steps, absorbing layer."""
        t0, t1 = self.t, self.t + self.dt_ctrl
        if self.s.wavemaker:
            X0, X1 = self.paddle(t0), self.paddle(t1)
            self._set_obstacles(X0, (X1 - X0) / self.dt_ctrl)
        elif len(self.s.extra_obstacles):
            self._set_obstacles(0.0, 0.0)
        self.lbm.advance(self.dt_ctrl)
        self.damp.apply(self.dt_ctrl)
        if self.damp_left is not None:
            self.damp_left.apply(self.dt_ctrl)
        for dz in self.damp_side:
            dz.apply(self.dt_ctrl)
        self.t = t1

    def covered(self, boxes) -> np.ndarray:
        """(nx, ny, nz) mask of the cells whose centres lie inside any of the oriented boxes (the engine's voxelisation).
        ``boxes``: list of Obstacle or a tuple of arrays (C, R, H, ...)."""
        if isinstance(boxes, tuple):
            C, Rm, H = (np.asarray(a, float) for a in boxes[:3])
        else:
            C = np.array([b.center for b in boxes]); Rm = np.array([b.rotation for b in boxes]); H = np.array([b.half_extents for b in boxes])
        dx, lo = self.s.dx, self.lbm.lo
        shape = np.array(self.lbm.shape)
        m = np.zeros(tuple(shape), bool)
        for c, R, h in zip(C, Rm, H):
            e = np.abs(R) @ h
            i0 = np.clip(np.floor((c - e - lo) / dx - 0.5).astype(int), 0, shape - 1)
            i1 = np.clip(np.ceil((c + e - lo) / dx - 0.5).astype(int), 0, shape - 1)
            ax = [lo[a] + dx * (0.5 + np.arange(i0[a], i1[a] + 1)) for a in range(3)]
            P = np.stack(np.meshgrid(*ax, indexing="ij"), axis=-1)
            q = (P - c) @ R
            m[i0[0]:i1[0] + 1, i0[1]:i1[1] + 1, i0[2]:i1[2] + 1] |= np.all(np.abs(q) <= h, axis=-1)
        return m

    def probes(self, xs, y: float | None = None) -> Probes:
        """Wave probes at ``xs`` on the row of cells at ``y`` [m] (default: the tank's centre line; a 2-D slice has one row)."""
        idx = [int(np.clip(round(x / self.s.dx - 0.5), 0, self.nx - 1)) for x in xs]
        j = self.ny // 2 if y is None else int(np.clip(round(y / self.s.dx - 0.5), 0, self.ny - 1))
        return Probes(self.eng, idx, y=j)

    def info(self) -> dict:
        s, u = self.s, self.units
        return {"depth": s.depth, "period": s.period, "height": s.height, "k": self.k, "wavelength": self.L, "c": self.c,
                "kh": self.k * s.depth, "steepness_H_over_L": s.height / self.L, "stroke_S": 2.0 * self.X1, "X2": self.X2,
                "dx": s.dx, "dt": u.dt, "tau": u.tau, "g_lat": float(np.linalg.norm(u.g_lat)),
                "hydrostatic_drho": 3.0 * float(np.linalg.norm(u.g_lat)) * s.depth / s.dx,
                "cells": int(self.nx * self.ny * self.nz), "shape": [self.nx, self.ny, self.nz], "zone": self.zone,
                "zone_gamma": self.gamma, "zone_gamma_over_omega": self.gamma / self.omega, "c_lat": s.c_lat}
