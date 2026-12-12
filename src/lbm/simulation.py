"""Python API of the native D3Q19 lattice Boltzmann engine with a free surface (water).

Example (water in an 8 cm box, a pad pushed into it)::

    from src.lbm import LBMSimulation, Obstacle, lattice_units

    units = lattice_units(dx=2e-3, nu=1e-6, u_char=0.5, height=0.04)
    sim = LBMSimulation(lo=(0, 0, 0), hi=(0.08, 0.08, 0.08), units=units)
    sim.set_fluid(box=((0, 0, 0), (0.08, 0.08, 0.04)))            # hydrostatic start
    sim.set_obstacles([Obstacle(center=(0.04, 0.04, 0.06), half_extents=(0.01, 0.01, 0.004),
                                velocity=(0, 0, -0.05))])
    for _ in range(60):
        sim.advance(1 / 60)
        phi = sim.fill_fraction                 # (nx, ny, nz) view, 1 liquid, 0 gas
        f = sim.obstacle_forces                 # (K, 3) mean force of the water on each box [N]

Collision model: TRT (two relaxation times, magic parameter 3/16) with a Smagorinsky eddy
viscosity and Guo forcing. TRT puts the half-way bounce-back wall at the same place for every
viscosity (unlike BGK, whose wall slip grows with tau), which matters here because the LES makes
the relaxation time vary from cell to cell; the Smagorinsky term supplies the viscosity the grid
needs at the Reynolds numbers of water in a cup, where tau of the molecular viscosity is
``0.5 + O(1e-4)`` and plain BGK or TRT are unstable. ``collision="bgk"`` is available.

Free surface: mass tracking after Koerner et al. (2005) / Thuerey (2007). Gas is at the
reference pressure, so pressures and obstacle forces are gauge values (relative to the gas). The
gas pressure is applied at the surface position inside each interface cell (its fill fraction
along the surface normal, hydrostatic extrapolation to the lattice links), so liquid at rest
presses on the walls with its weight also when the surface lies inside a cell. Droplets, which
the cell scheme cannot move (single cells, and fragments of a few interface cells with no liquid
cell within two cells and gas below them, e.g. spray a wave leaves above the surface), fly as
ballistic particles (:attr:`droplets`) until they meet liquid again.
Backends: the C++ / OpenMP engine (CPU), Warp (NVIDIA GPU) or Taichi (Metal and other GPUs), chosen
automatically by the hardware (:func:`src.native.backends.select_backend`); ``backend=`` or the
environment variable ``SIM_BACKEND`` override the choice. On a GPU backend the field arrays
(:attr:`fill_fraction` etc.) are read-only host copies taken when read instead of zero-copy views.

Domain: closed box with no-slip half-way bounce-back walls, or periodic axes.
Obstacles: kinematic oriented boxes, voxelised to cells each step (staircase), moving
bounce-back; force on each box by Galilean-invariant momentum exchange (Wen et al. 2014). The
liquid a moving box covers, uncovers or pushes is booked through a displacement pool that is
spread over the free surface, so the liquid mass is conserved to round-off for any motion
(:meth:`mass_report`).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..native import backends
from ..native.boxes import OrientedBox, pack_boxes
from .units import LBMUnits, lattice_units

Obstacle = OrientedBox

FLUID, INTERFACE, GAS, SOLID, MOVING = 1, 2, 4, 8, 16
_CX = (0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0)
_CY = (0, 0, 0, 1, -1, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 1, -1)
_CZ = (0, 0, 0, 0, 0, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0, -1, 1, -1, 1)
_W = (1 / 3,) + (1 / 18,) * 6 + (1 / 36,) * 12


def box_fill_fraction(lo: np.ndarray, dx: float, shape: Sequence[int], box_lo, box_hi) -> np.ndarray:
    """Volume fraction of each cell (nx, ny, nz) covered by an axis-aligned box (exact)."""
    fr = []
    for a in range(3):
        e = lo[a] + dx * np.arange(shape[a] + 1)
        ov = np.clip(np.minimum(e[1:], box_hi[a]) - np.maximum(e[:-1], box_lo[a]), 0.0, None) / dx
        fr.append(ov)
    return fr[0][:, None, None] * fr[1][None, :, None] * fr[2][None, None, :]


class LBMSimulation:
    """Free-surface D3Q19 LBM in a box domain.

    Args:
        lo, hi: domain corners [m]; the cell count per axis is ``round((hi - lo) / dx)``.
        dx: grid spacing [m] (taken from ``units`` when given).
        units: lattice scales from :func:`lattice_units`; built from the keyword arguments
            below when omitted.
        nu, rho, gravity, u_char, mach: physical parameters for :func:`lattice_units`.
        smagorinsky: Smagorinsky constant (0 disables the LES term).
        collision: ``"trt"`` (default) or ``"bgk"``.
        free_surface: False for a single-phase flow (every non-solid cell is liquid).
        periodic: periodic axes (x, y, z).
        num_threads: OpenMP threads of the CPU engine (None: keep the current setting).
        backend: ``"auto"`` (default: ``$SIM_BACKEND`` or the hardware), ``"warp"``, ``"taichi"`` or
            ``"cpu"``; the backend in use is :attr:`backend`.
        refine: adaptive lattice (default off: the uniform lattice, bit-identical to a build without the
            option). Two levels: the lattice of ``dx`` stays where the accuracy matters (free surface, walls,
            moving obstacles, ports) and blocks of 2 x 2 x 2 cells deep inside the liquid are replaced by
            coarse cells of ``2 dx`` that advance every second step (Rohde et al. 2006, Schornbaum and Ruede
            2016 transfer, Thuerey and Ruede 2009 region rule; ``src/lbm/amr_research.md``). Mass is conserved to
            round-off at the transfer. The state of the coarse level is consistent after an even number of
            steps (:meth:`advance` rounds to an even count). C++ and Warp engines; no periodic axes.
        refine_margin: coarse cells of plain liquid kept between the coarse region and any other cell
            (default 2 = 4 fine cells; the surface moves at most one cell per step).
    """

    def __init__(
        self,
        lo: Sequence[float],
        hi: Sequence[float],
        dx: float | None = None,
        units: LBMUnits | None = None,
        *,
        nu: float = 1.0e-6,
        rho: float = 1000.0,
        gravity: Sequence[float] = (0.0, 0.0, -9.81),
        u_char: float = 1.0,
        mach: float = 0.1,
        smagorinsky: float = 0.1,
        collision: str = "trt",
        free_surface: bool = True,
        periodic: Sequence[bool] = (False, False, False),
        num_threads: int | None = None,
        backend: str | None = None,
        refine: bool = False,
        refine_margin: int = 2,
    ):
        if num_threads is not None and backends.cpu_available():
            from ..native import set_num_threads

            set_num_threads(int(num_threads))
        if units is None:
            if dx is None:
                raise ValueError("give dx or units")
            units = lattice_units(dx, nu=nu, gravity=gravity, u_char=u_char, rho=rho, mach=mach)
        self.units = units
        self.dx = units.dx
        self.dt = units.dt
        self.lo = np.asarray(lo, dtype=np.float64).reshape(3)
        hi = np.asarray(hi, dtype=np.float64).reshape(3)
        self.shape = tuple(int(max(1, round((hi[a] - self.lo[a]) / self.dx))) for a in range(3))
        self.hi = self.lo + self.dx * np.asarray(self.shape)
        nx, ny, nz = self.shape
        self._s, self.backend = backends.make_engine("lbm", backend, nx, ny, nz, tuple(self.lo), self.dx, self.dt,
                                                     units.rho)
        self._s.tau0 = float(units.tau)
        self._s.g_lat = tuple(float(g) for g in units.g_lat)
        self._s.smagorinsky = float(smagorinsky)
        if collision not in ("trt", "bgk"):
            raise ValueError("collision must be 'trt' or 'bgk'")
        self._s.collision = 1 if collision == "trt" else 0
        self._s.free_surface = bool(free_surface)
        self._s.periodic = tuple(bool(p) for p in periodic)
        self.refine = bool(refine)
        if refine:
            if not hasattr(self._s, "refine"):
                raise NotImplementedError(f"the {self.backend} backend has no grid refinement (use the C++ or Warp engine)")
            if any(periodic) or not free_surface:
                raise NotImplementedError("grid refinement needs the free surface model and closed axes")
            self._s.refine = 1
            self._s.refine_margin = int(refine_margin)
        self._obstacles: list[OrientedBox] = []
        self.initial_mass: float | None = None
        self._port_v = np.zeros((0, 3))

    @property
    def backend_label(self) -> str:
        """Backend and device in use, e.g. ``"Warp · cuda:0 NVIDIA GeForce RTX 5070 Ti"``."""
        return backends.describe(self._s, self.backend)

    # ------------------------------------------------------------------ setup
    def cell_centers(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cell-centre coordinates along x, y, z [m]."""
        return tuple(self.lo[a] + self.dx * (0.5 + np.arange(self.shape[a])) for a in range(3))

    def fill_box(self, box_lo: Sequence[float], box_hi: Sequence[float]) -> np.ndarray:
        """Fill fraction (nx, ny, nz) of an axis-aligned box, for :meth:`set_fluid`."""
        return box_fill_fraction(self.lo, self.dx, self.shape, np.asarray(box_lo, float), np.asarray(box_hi, float))

    def set_fluid(
        self,
        phi: np.ndarray | None = None,
        box: tuple[Sequence[float], Sequence[float]] | None = None,
        solid: np.ndarray | None = None,
        velocity: Sequence[float] | np.ndarray | None = None,
        hydrostatic: bool = True,
    ) -> None:
        """Initialise the liquid.

        Args:
            phi: fill fraction (nx, ny, nz); or
            box: ``(lo, hi)`` of an axis-aligned liquid block.
            solid: (nx, ny, nz) bool mask of static wall cells (besides the domain walls).
            velocity: initial liquid velocity [m/s], (3,) or (nx, ny, nz, 3).
            hydrostatic: start from the hydrostatic pressure of the liquid column above each cell
                (gravity along one axis), which avoids the initial compression wave.
        """
        if phi is None:
            if box is None:
                raise ValueError("give phi or box")
            phi = self.fill_box(*box)
        phi = np.asarray(phi, dtype=np.float64).reshape(self.shape)
        g = self.units.g_lat
        rho = None
        if hydrostatic and np.any(g != 0):
            a = int(np.argmax(np.abs(g)))
            # liquid depth above each cell centre (in cells), along -g
            ph = np.moveaxis(phi, a, -1)
            if g[a] < 0:  # "up" is +axis: sum the cells above
                above = np.cumsum(ph[..., ::-1], axis=-1)[..., ::-1] - ph
            else:
                above = np.cumsum(ph, axis=-1) - ph
            depth = above + 0.5 * ph
            rho = np.moveaxis(1.0 + 3.0 * abs(g[a]) * depth, -1, a)
        uarr = None
        if velocity is not None:
            v = np.asarray(velocity, dtype=np.float64) / self.units.velocity_scale
            uarr = np.broadcast_to(v, self.shape + (3,)).astype(np.float32)
            uarr = np.ascontiguousarray(uarr.transpose(2, 1, 0, 3))
        self._s.initialize(
            np.ascontiguousarray(phi.T, dtype=np.float32),
            None if solid is None else np.ascontiguousarray(np.asarray(solid).T, dtype=np.uint8),
            None if rho is None else np.ascontiguousarray(rho.T, dtype=np.float32),
            uarr,
        )
        self.initial_mass = self.total_mass()

    def set_ports(self, ports: Sequence[tuple]) -> list[int]:
        """Mass sources and sinks: wall cells with a prescribed velocity (up to 4 ports; C++ and Warp engines).

        Each port is ``(box_lo, box_hi, velocity)`` or ``(box_lo, box_hi, velocity, (cx, cy, r))`` (only the cells
        within the disc of radius r about (cx, cy) in the plane): the wall cells (the one-cell layer around the domain or
        static solid cells) whose centres lie in the box inject liquid with the velocity [m/s] (a velocity
        bounce-back with the reference density 1: a port face of area A delivers the volume ``v A`` per
        second, a negative normal velocity draws liquid out). Call after :meth:`set_fluid`, and keep a liquid
        cell in front of a source (gas cells receive nothing; interface cells in front of a source or a stopped port
        are kept). A sink draws from an interface cell only its wetted part, so it delivers less than ``v A`` when the
        liquid in front of it runs out; :attr:`port_volume` is what actually passed (``engine_api.LBMEngine``, Ports).
        Returns the number of cells of each port.
        Ports are not available in the Taichi engine.
        """
        if not hasattr(self._s, "set_ports"):
            raise NotImplementedError(f"the {self.backend} backend has no ports (use the Warp or C++ engine)")
        nx, ny, nz = self.shape
        ids = np.full((nz + 2, ny + 2, nx + 2), -1, np.int16)
        axes = [self.lo[a] + self.dx * (np.arange(self.shape[a] + 2) - 0.5) for a in range(3)]
        counts = []
        for k, port in enumerate(ports):
            blo, bhi = port[0], port[1]
            m = [(axes[a] >= blo[a]) & (axes[a] <= bhi[a]) for a in range(3)]
            sel = m[2][:, None, None] & m[1][None, :, None] & m[0][None, None, :]
            if len(port) > 3 and port[3] is not None:  # disc (cx, cy, r): keep the cells inside it in the xy plane
                cx, cy, r = port[3]
                sel &= (np.hypot(axes[0][None, None, :] - cx, axes[1][None, :, None] - cy) <= r)
            ids[sel] = k
            counts.append(int(sel.sum()))
        self._port_v = np.array([np.asarray(p[2], float) for p in ports], float).reshape(-1, 3)
        # the links of a port cell that end in another wall cell inject nothing (a disc-shaped hole in a wall
        # loses its diagonal links at the rim), so the velocity is raised until the links that do inject
        # deliver the nominal volume rate: sum of 6 w (c . n) over the injecting links = number of cells
        solid = (np.asarray(self._s.flags()) & SOLID) != 0
        self._port_cells, self._port_gain = counts, []
        for k in range(len(ports)):
            v = np.linalg.norm(self._port_v[k])
            n_hat = self._port_v[k] / v if v > 0 else np.array([0.0, 0.0, -1.0])
            G = 0.0
            for i in range(1, 19):
                c = np.array([_CX[i], _CY[i], _CZ[i]])
                tgt = np.roll(ids == k, shift=(c[2], c[1], c[0]), axis=(0, 1, 2))  # cells one link away from a port cell
                for a, ax in enumerate((2, 1, 0)):  # no wrap-around: drop the rolled-in plane
                    if c[a] > 0:
                        tgt[(slice(None),) * ax + (0,)] = False
                    elif c[a] < 0:
                        tgt[(slice(None),) * ax + (-1,)] = False
                G += 6.0 * _W[i] * float(c @ n_hat) * np.count_nonzero(tgt & ~solid)
            self._port_gain.append(counts[k] / abs(G) if abs(G) > 1e-12 else 1.0)
        self._s.set_ports(ids, self._port_lat())
        return counts

    def _port_lat(self) -> np.ndarray:
        return self._port_v * np.asarray(self._port_gain)[:, None] / self.units.velocity_scale

    def set_port_velocity(self, velocities: Sequence[Sequence[float]]) -> None:
        """New velocities [m/s] of the ports (in the order of :meth:`set_ports`), e.g. to start or stop a flow."""
        self._port_v = np.asarray(velocities, float).reshape(-1, 3)
        self._s.set_port_velocity(self._port_lat())

    @property
    def port_volume(self) -> np.ndarray:
        """Liquid volume that has entered through each port since :meth:`set_fluid` [m^3] (negative: a sink)."""
        return np.asarray(self._s.port_mass, float)[: len(self._port_v)] * self.dx**3

    def set_obstacles(self, obstacles: Sequence[OrientedBox]) -> None:
        """Kinematic box obstacles (pose, velocity, angular velocity); call every frame to drive them.

        The boxes are voxelised (cell centres inside a box are solid) at the start of each step.
        Friction / mode / padding of the boxes are ignored (no-slip walls).
        """
        self._obstacles = list(obstacles)
        p = pack_boxes(self._obstacles)
        self._s.set_obstacles(p["centers"], p["rotations"], p["half_extents"], p["velocity"], p["omega"])

    def obstacle_poses(self) -> tuple[np.ndarray, np.ndarray]:
        """Current obstacle centres (K, 3) and rotations (K, 3, 3) as advanced by the engine."""
        return self._s.obstacle_state()

    # ------------------------------------------------------------------ time stepping
    def step(self, n: int = 1) -> None:
        """Advance ``n`` lattice steps of ``dt`` each."""
        self._s.step(int(n))

    def advance(self, T: float) -> int:
        """Advance by ``round(T / dt)`` steps (at least one); resets the force accumulators first."""
        n = max(1, int(round(T / self.dt)))
        if self.refine and n % 2:
            n += 1  # the coarse level needs pairs of steps
        self._s.reset_force_accumulators()
        self._s.step(n)
        sync = getattr(self._s, "synchronize", None)
        if sync is not None:  # GPU engines launch asynchronously: return when the steps are done
            sync()
        return n

    @property
    def coarse_cells(self) -> int:
        """Number of coarse cells (each replaces 8 fine cells); 0 without refinement."""
        return int(self._s.coarse_cells()) if self.refine else 0

    @property
    def time(self) -> float:
        return self._s.steps * self.dt

    @property
    def steps(self) -> int:
        return int(self._s.steps)

    # ------------------------------------------------------------------ fields
    def _interior(self, a: np.ndarray) -> np.ndarray:
        return a[1:-1, 1:-1, 1:-1].transpose(2, 1, 0)

    @property
    def flags(self) -> np.ndarray:
        """(nx, ny, nz) cell flags (bits: 1 liquid, 2 interface, 4 gas, 8 solid, 16 moving), view."""
        return self._interior(self._s.flags())

    @property
    def fill_fraction(self) -> np.ndarray:
        """(nx, ny, nz) liquid fill fraction in [0, 1], zero-copy view."""
        return self._interior(self._s.phi())

    @property
    def density_lattice(self) -> np.ndarray:
        """(nx, ny, nz) lattice density, zero-copy view."""
        return self._interior(self._s.rho())

    @property
    def velocity_lattice(self) -> np.ndarray:
        """(nx, ny, nz, 3) lattice velocity, zero-copy view."""
        return self._s.u()[:, 1:-1, 1:-1, 1:-1].transpose(3, 2, 1, 0)

    @property
    def velocity(self) -> np.ndarray:
        """(nx, ny, nz, 3) velocity [m/s] (zero in gas and solid cells), copy (a transposed view of a new array)."""
        u = self._s.u()[:, 1:-1, 1:-1, 1:-1]
        live = (self._s.flags()[1:-1, 1:-1, 1:-1] & (FLUID | INTERFACE)) != 0
        v = np.where(live, u, np.float32(0.0)) * np.float32(self.units.velocity_scale)
        return v.transpose(3, 2, 1, 0)

    @property
    def pressure(self) -> np.ndarray:
        """(nx, ny, nz) gauge pressure [Pa] (``(rho_lat - 1) / 3`` scaled; zero in gas and solid), copy."""
        p = (self.density_lattice.astype(np.float64) - 1.0) / 3.0 * self.units.pressure_scale
        p[(self.flags & (FLUID | INTERFACE)) == 0] = 0.0
        return p

    def total_mass(self) -> float:
        """Liquid mass [kg]: liquid cells' density, interface cells' tracked mass, droplets in flight and
        the displacement pool not yet spread over the surface (see :meth:`mass_report`)."""
        return float(self._s.total_mass()) * self.units.rho * self.dx**3

    @property
    def droplets(self) -> dict[str, np.ndarray]:
        """Droplet particles in flight: ``position`` (D, 3) [m], ``velocity`` (D, 3) [m/s], ``mass`` (D,) [kg]."""
        d = np.asarray(self._s.drops(), dtype=np.float64).reshape(-1, 7)
        return {"position": d[:, :3], "velocity": d[:, 3:6], "mass": d[:, 6] * self.units.rho * self.dx**3}

    def mass_report(self) -> dict[str, float]:
        """Mass bookkeeping [kg].

        ``initial``, ``current`` (:meth:`total_mass`), ``relative_change``; ``pool_pending``: liquid
        a moving obstacle has pushed into the lattice ahead of the cells it covers (or the reverse),
        held until it is spread over the free surface (the lattice alone differs from ``current``
        by this; it oscillates by about one wetted cell layer of a moving wall); ``droplets``: mass
        in flight as droplet particles. Cumulative counters: ``displaced_by_obstacles`` (mass of
        cells covered or uncovered by moving obstacles), ``spread_over_surface`` (mass the pool
        moved to the free surface), ``dropped`` (mass that left the lattice as droplets),
        ``lost_no_neighbour`` (excess of converted cells without a liquid neighbour, now routed
        through the pool, kept for comparison).

        The liquid mass is the lattice density times the cell volume, so it includes the slight
        compression of the weakly compressible model (about 3 |g_lat| depth / 2 in relative terms).
        """
        s = self.units.rho * self.dx**3
        cur = self.total_mass()
        m0 = self.initial_mass if self.initial_mass else cur
        drops = np.asarray(self._s.drops(), dtype=np.float64).reshape(-1, 7)
        return {
            "initial": m0,
            "current": cur,
            "relative_change": (cur - m0) / m0 if m0 else 0.0,
            "pool_pending": float(self._s.mass_pool) * s,
            "droplets": float(drops[:, 6].sum()) * s,
            "droplet_count": int(len(drops)),
            "lost_no_neighbour": float(self._s.mass_lost) * s,
            "displaced_by_obstacles": float(self._s.mass_obstacles) * s,
            "spread_over_surface": float(self._s.mass_spread) * s,
            "dropped": float(self._s.mass_dropped) * s,
            "velocity_clamped_cells": int(self._s.clamped),
        }

    # ------------------------------------------------------------------ forces
    @property
    def obstacle_forces(self) -> np.ndarray:
        """(K, 3) mean force of the liquid on each obstacle since the last reset [N] (gauge pressure)."""
        t = self._s.acc_time
        return self._s.impulse()[:-1] / t if t > 0 else np.zeros((len(self._obstacles), 3))

    @property
    def obstacle_torques(self) -> np.ndarray:
        """(K, 3) mean torque of the liquid on each obstacle about its centre [N m]."""
        t = self._s.acc_time
        return self._s.angular_impulse()[:-1] / t if t > 0 else np.zeros((len(self._obstacles), 3))

    @property
    def obstacle_forces_last(self) -> np.ndarray:
        """(K, 3) force on each obstacle in the last step [N]."""
        return self._s.force_last()[:-1]

    @property
    def wall_force(self) -> np.ndarray:
        """Mean force of the liquid on the static walls (domain walls and solid cells) [N]."""
        t = self._s.acc_time
        return self._s.impulse()[-1] / t if t > 0 else np.zeros(3)

    @property
    def timings(self) -> dict[str, float]:
        """Wall time of the phases of the last step [s]."""
        o, c, s = self._s.timings
        return {"obstacles": o, "stream_collide": c, "surface": s}
