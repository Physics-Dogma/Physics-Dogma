"""Python API of the native MLS-MPM engine for granular material (sand, gravel).

Example::

    from src.mpm import MPMSimulation, BoxCollider

    sim = MPMSimulation(lo=(0, 0, 0), hi=(0.08, 0.08, 0.08), dx=1e-3)
    sand = sim.add_material("sand")
    sim.add_block((0.02, 0.02, 0.0), (0.06, 0.06, 0.03), sand)       # 8 particles per cell, jittered
    pad = BoxCollider(center=(0.04, 0.04, 0.05), half_extents=(0.01, 0.01, 0.005),
                      velocity=(0, 0, -0.05), friction=0.4)
    sim.set_colliders([pad])
    for _ in range(100):
        sim.advance(1 / 60)                       # one frame, CFL sub-steps inside
        x = sim.positions                         # (N, 3) float32, zero-copy view
        f = sim.collider_forces                   # (K, 3) mean force of the colliders on the sand [N]

Backends: the C++ / OpenMP engine (CPU), Warp (NVIDIA GPU) or Taichi (Metal and other GPUs), chosen
automatically by the hardware (:func:`src.native.backends.select_backend`); ``backend=`` or the
environment variable ``SIM_BACKEND`` override the choice. On a GPU backend the particle arrays
(:attr:`positions` etc.) are host copies taken when read (writes to them are uploaded before the next
step) instead of zero-copy views; fetch them again after stepping.

Conventions: SI units, world frame, gravity default (0, 0, -9.81). The domain box ``[lo, hi]`` is
closed by six walls (``set_wall``); grid nodes on or outside a wall get its boundary condition,
so the material rests about half a cell inside the wall. Colliders are kinematic: the engine
advances their pose with their velocities during ``step`` / ``advance`` and ``set_colliders``
overrides the pose and velocities (call it every frame from the robot). The force a collider
exerts on the material is measured from the grid momentum change at the nodes it touches (the
reaction on the collider is its negative); gravity is applied before the boundary conditions,
so a pile resting on a collider loads it with its weight.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..native import backends
from ..native.boxes import BOUNDARY_TYPES, OrientedBox, pack_boxes
from .materials import DP_FITS, MODELS, GranularMaterial, get_material

BoxCollider = OrientedBox

FACES = {"-x": 0, "+x": 1, "-y": 2, "+y": 3, "-z": 4, "+z": 5}


class MPMSimulation:
    """3D MLS-MPM simulation (APIC transfers, quadratic B-splines, explicit or implicit, CFL time step).

    Args:
        lo, hi: corners of the domain box [m]; walls on all six faces.
        dx: grid spacing [m].
        gravity: gravitational acceleration [m/s^2].
        cfl: CFL number of the automatic time step ``dt = cfl dx / (c_p + v_max)``.
        max_dt: upper bound of the time step [s].
        boundary: wall condition for all faces, ``"sticky"``, ``"slip"`` or ``"separate"``.
        wall_friction: Coulomb friction coefficient of all walls.
        num_threads: OpenMP threads of the CPU engine (None: keep the current setting).
        backend: ``"auto"`` (default: ``$SIM_BACKEND`` or the hardware), ``"warp"``, ``"taichi"`` or
            ``"cpu"``; the backend in use is :attr:`backend`.
        integrator: ``"explicit"`` (default; time step limited by the elastic wave speed) or ``"implicit"``
            (backward Euler grid update, time step limited by the material speed only; Warp backend only,
            see :meth:`set_integrator`).
        implicit_options: options of the implicit solver (:meth:`set_integrator`).
    """

    def __init__(
        self,
        lo: Sequence[float],
        hi: Sequence[float],
        dx: float,
        gravity: Sequence[float] = (0.0, 0.0, -9.81),
        cfl: float = 0.3,
        max_dt: float = 1e-3,
        boundary: str = "separate",
        wall_friction: float = 0.5,
        num_threads: int | None = None,
        backend: str | None = None,
        integrator: str = "explicit",
        implicit_options: dict | None = None,
    ):
        if num_threads is not None and backends.cpu_available():
            from ..native import set_num_threads

            set_num_threads(int(num_threads))
        self.lo = np.asarray(lo, dtype=np.float64).reshape(3)
        self.hi = np.asarray(hi, dtype=np.float64).reshape(3)
        self.dx = float(dx)
        self.cfl = float(cfl)
        self.max_dt = float(max_dt)
        self._s, self.backend = backends.make_engine("mpm", backend, tuple(self.lo), tuple(self.hi), self.dx,
                                                     tuple(float(g) for g in gravity))
        self.materials: list[GranularMaterial] = []
        self._colliders: list[OrientedBox] = []
        for face in FACES:
            self.set_wall(face, boundary, wall_friction)
        self.integrator = "explicit"
        if integrator != "explicit" or implicit_options:
            self.set_integrator(integrator, **(implicit_options or {}))

    @property
    def backend_label(self) -> str:
        """Backend and device in use, e.g. ``"Warp · cuda:0 NVIDIA GeForce RTX 5070 Ti"``."""
        return backends.describe(self._s, self.backend)

    # ------------------------------------------------------------------ setup
    def add_material(self, material: GranularMaterial | str | dict = "sand") -> int:
        """Register a material (preset name, dict or :class:`GranularMaterial`); returns its id."""
        m = get_material(material)
        if m.model not in MODELS:
            raise ValueError(f"model must be one of {sorted(MODELS)}")
        if m.dp_fit not in DP_FITS:
            raise ValueError(f"dp_fit must be one of {sorted(DP_FITS)}")
        h0, h1, h2, h3 = m.h
        mid = self._s.add_material(
            MODELS[m.model], m.E, m.nu, m.density, m.friction_angle, m.cohesion, m.hardening, h0, h1, h2, h3,
            m.volume_correction, DP_FITS[m.dp_fit],
        )
        self.materials.append(m)
        return mid

    def _material_id(self, material) -> int:
        if isinstance(material, (int, np.integer)):
            if not 0 <= material < len(self.materials):
                raise ValueError(f"unknown material id {material}")
            return int(material)
        return self.add_material(material)

    def add_particles(
        self,
        positions: np.ndarray,
        material: int | str | GranularMaterial = 0,
        volumes: float | np.ndarray | None = None,
        velocities: np.ndarray | None = None,
    ) -> slice:
        """Append particles; returns the slice of their indices.

        Args:
            positions: (n, 3) positions [m].
            material: material id from :meth:`add_material` (or a preset / material, registered now).
            volumes: initial volume per particle [m^3], scalar or (n,); default ``(dx / 2)^3``
                (8 particles per cell). Mass = density x volume.
            velocities: (n, 3) initial velocities [m/s], default zero.
        """
        mid = self._material_id(material)
        x = np.ascontiguousarray(positions, dtype=np.float32).reshape(-1, 3)
        n = len(x)
        if volumes is None:
            volumes = (self.dx / 2) ** 3
        vol = np.ascontiguousarray(np.broadcast_to(np.asarray(volumes, dtype=np.float32), (n,)))
        v = None if velocities is None else np.ascontiguousarray(velocities, dtype=np.float32).reshape(n, 3)
        start = self.num_particles
        self._s.add_particles(x, v, vol, mid)
        return slice(start, start + n)

    def add_block(
        self,
        lo: Sequence[float],
        hi: Sequence[float],
        material: int | str | GranularMaterial = 0,
        ppc: int | None = None,
        jitter: float = 1.0,
        velocity: Sequence[float] | None = None,
        seed: int = 0,
    ) -> slice:
        """Fill the box ``[lo, hi]`` with particles, one in each sub-cell of size ``dx / ppc``.

        By default each particle sits at a uniformly random point of its sub-cell (stratified, or
        jittered, sampling: uniform density without the visible rows and the artificial lattice
        symmetry of a regular grid); reproducible for a given ``seed``.

        Args:
            ppc: particles per grid cell along each axis (default: the material's suggestion,
                2 = 8 particles per cell). Particle volume = (dx / ppc)^3.
            jitter: random offset of each particle from its sub-cell centre as a fraction of the
                particle spacing: 1 (default) anywhere in the sub-cell, 0 the regular lattice.
            seed: seed of the random offsets.
        """
        mid = self._material_id(material)
        if ppc is None:
            ppc = self.materials[mid].particles_per_cell_axis
        h = self.dx / ppc
        lo = np.asarray(lo, dtype=np.float64)
        hi = np.asarray(hi, dtype=np.float64)
        axes = [lo[a] + h * (0.5 + np.arange(max(int(np.floor((hi[a] - lo[a]) / h + 1e-9)), 1))) for a in range(3)]
        X, Y, Z = np.meshgrid(*axes, indexing="ij")
        pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
        if jitter > 0:
            pts += np.random.default_rng(seed).uniform(-0.5, 0.5, pts.shape) * min(float(jitter), 1.0) * h
        vel = None if velocity is None else np.tile(np.asarray(velocity, dtype=np.float32), (len(pts), 1))
        return self.add_particles(pts, mid, volumes=h**3, velocities=vel)

    def set_wall(self, face: str | int, mode: str = "separate", friction: float = 0.5) -> None:
        """Boundary condition of a domain face (``"-x"``, ``"+x"``, ..., ``"+z"`` or 0..5)."""
        f = FACES[face] if isinstance(face, str) else int(face)
        if mode not in BOUNDARY_TYPES:
            raise ValueError(f"mode must be one of {sorted(BOUNDARY_TYPES)}")
        self._s.set_wall(f, BOUNDARY_TYPES[mode], float(friction))

    def set_gravity(self, g: Sequence[float]) -> None:
        self._s.set_gravity(tuple(float(a) for a in g))

    def set_colliders(self, colliders: Sequence[OrientedBox]) -> None:
        """Set the kinematic box colliders (poses, velocities, friction). Call every frame to drive them."""
        self._colliders = list(colliders)
        self._s.set_colliders(**pack_boxes(self._colliders))

    def collider_poses(self) -> tuple[np.ndarray, np.ndarray]:
        """Current collider centres (K, 3) and rotations (K, 3, 3), as advanced by the engine."""
        return self._s.collider_state()

    # ------------------------------------------------------------------ time stepping
    def set_integrator(self, integrator: str = "explicit", **options) -> None:
        """Time integrator of the grid update: ``"explicit"`` or ``"implicit"``.

        ``"implicit"`` (Warp backend only): backward Euler for the grid velocities, matrix-free
        Jacobi-preconditioned conjugate gradients on the particle stiffness, walls and colliders as
        constraints of the solve (Coulomb friction and the measured forces from the constraint impulses),
        Drucker-Prager return mapping after the solve; the CFL time step uses the material speed only
        (``cfl dx / v_max``, at most ``max_dt``), not the elastic wave speed. Options: ``method``
        ``"linear"`` (default: one Newton step, Stomakhin et al. 2013) or ``"newton"`` (Newton iterations on
        the elastic trial forces); ``tangent`` ``"plastic"`` (default: no stiffness for separating particles,
        no shear stiffness for yielding ones, from the last return mapping), ``"secant"`` or ``"elastic"``;
        ``tol`` (Newton, default 1e-3), ``cg_tol`` (default 0.01), ``max_newton`` (4), ``max_cg`` (100).
        See :mod:`src.mpm.warp_engine` (implicit section).
        """
        if integrator not in ("explicit", "implicit"):
            raise ValueError("integrator must be 'explicit' or 'implicit'")
        if not hasattr(self._s, "set_integrator"):
            if integrator != "explicit" or options:
                raise NotImplementedError(f"the implicit MPM integrator is only implemented on the Warp backend, "
                                          f"not on {self.backend!r} (use integrator='explicit' or backend='warp')")
            return
        self._s.set_integrator(integrator, **options)
        self.integrator = integrator

    def implicit_stats(self, reset: bool = True) -> dict:
        """Implicit solver statistics since the last reset (steps, Newton and conjugate gradient iterations)."""
        f = getattr(self._s, "implicit_stats", None)
        return f(reset) if f is not None else {"steps": 0, "newton_iterations": 0, "cg_iterations": 0}

    def suggest_dt(self) -> float:
        """CFL time step for the current particle and collider speeds [s]."""
        return min(self._s.suggest_dt(self.cfl), self.max_dt)

    def step(self, dt: float | None = None) -> float:
        """One step (``dt`` default: :meth:`suggest_dt`); returns the dt used."""
        dt = self.suggest_dt() if dt is None else float(dt)
        self._s.step(dt)
        return dt

    def advance(self, T: float) -> int:
        """Advance by ``T`` seconds with CFL sub-steps; returns the number of steps.

        The force accumulators are reset first, so :attr:`collider_forces` afterwards is the mean
        over this interval.
        """
        self._s.reset_force_accumulators()
        return int(self._s.advance(float(T), self.cfl, self.max_dt))

    def reset_force_accumulators(self) -> None:
        self._s.reset_force_accumulators()

    # ------------------------------------------------------------------ state
    @property
    def num_particles(self) -> int:
        return int(self._s.num_particles)

    @property
    def time(self) -> float:
        return float(self._s.time)

    @property
    def steps(self) -> int:
        return int(self._s.steps)

    @property
    def positions(self) -> np.ndarray:
        """(N, 3) float32 positions, writable (CPU: zero-copy view; GPU: host copy uploaded before the next
        step). Fetch again after adding particles or stepping."""
        return self._s.x()

    @property
    def velocities(self) -> np.ndarray:
        """(N, 3) float32 velocities, zero-copy and writable."""
        return self._s.v()

    @property
    def deformation_gradients(self) -> np.ndarray:
        """(N, 3, 3) elastic deformation gradients, zero-copy."""
        return self._s.F()

    @property
    def affine_velocity(self) -> np.ndarray:
        """(N, 3, 3) APIC affine velocity matrices C, zero-copy."""
        return self._s.C()

    @property
    def kirchhoff_stress(self) -> np.ndarray:
        """(N, 6) Kirchhoff stress (xx, yy, zz, xy, xz, yz) [Pa], zero-copy. Cauchy = tau / det(F)."""
        return self._s.tau()

    @property
    def plastic_strain(self) -> np.ndarray:
        """(N,) accumulated plastic strain q (hardening variable), zero-copy."""
        return self._s.q()

    @property
    def masses(self) -> np.ndarray:
        return self._s.mass()

    @property
    def volumes0(self) -> np.ndarray:
        return self._s.vol0()

    @property
    def material_ids(self) -> np.ndarray:
        return self._s.mat()

    @property
    def grid(self) -> np.ndarray:
        """(nz, ny, nx, 4) grid after the last step: velocity (3) and mass, zero-copy."""
        return self._s.grid()

    @property
    def grid_origin(self) -> np.ndarray:
        """World position of grid node (0, 0, 0)."""
        return np.asarray(self._s.origin)

    def total_mass(self) -> float:
        return float(np.sum(self.masses, dtype=np.float64))

    def kinetic_energy(self) -> float:
        v = self.velocities.astype(np.float64)
        return 0.5 * float(np.sum(self.masses * np.sum(v * v, axis=1)))

    def center_of_mass(self) -> np.ndarray:
        m = self.masses.astype(np.float64)
        return (m[:, None] * self.positions).sum(0) / m.sum()

    # ------------------------------------------------------------------ forces
    @property
    def collider_forces(self) -> np.ndarray:
        """(K, 3) mean force of each collider on the material since the last reset [N]."""
        t = self._s.acc_time
        return self._s.collider_impulse() / t if t > 0 else np.zeros((len(self._colliders), 3))

    @property
    def collider_torques(self) -> np.ndarray:
        """(K, 3) mean torque of each collider on the material about the collider centre [N m]."""
        t = self._s.acc_time
        return self._s.collider_angular_impulse() / t if t > 0 else np.zeros((len(self._colliders), 3))

    @property
    def collider_forces_last(self) -> np.ndarray:
        """(K, 3) force of each collider on the material in the last step [N] (noisier)."""
        return self._s.collider_force_last()

    @property
    def wall_force(self) -> np.ndarray:
        """Mean total force of the six domain walls on the material since the last reset [N]."""
        t = self._s.acc_time
        return np.asarray(self._s.wall_impulse()) / t if t > 0 else np.zeros(3)

    @property
    def timings(self) -> dict[str, float]:
        """Wall time of the phases of the last step [s]."""
        b, p, g, q = self._s.timings
        return {"bin": b, "p2g": p, "grid": g, "g2p": q}
