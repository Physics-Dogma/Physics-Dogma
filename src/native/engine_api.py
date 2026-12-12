"""Engine interface shared by the CPU (C++), Warp (NVIDIA GPU) and Taichi (Metal / Vulkan / CUDA) backends.

The Python wrappers :class:`src.mpm.MPMSimulation` and :class:`src.lbm.LBMSimulation` keep their
public API for every backend; internally they talk to an *engine object* (``sim._s``) with exactly
the methods and properties listed here. The reference implementation is the C++ engine
(``cpp/src/mpm.*``, ``cpp/src/lbm.*``, bound in ``cpp/src/bindings.cpp`` as
``src.native._native.MPMSolver`` / ``LBMSolver``); the protocol classes below mirror those bindings
one to one, so a new engine is a drop-in replacement. Do not rename or remove anything here; additions
must be optional (the wrappers use ``getattr`` with a default for anything not listed).

Engine classes and modules (constructor signatures identical to the C++ classes)::

    backend  MPM engine                                   LBM engine
    "cpu"    src.native._native.MPMSolver                 src.native._native.LBMSolver
    "warp"   src.mpm.warp_engine.WarpMPMSolver            src.lbm.warp_engine.WarpLBMSolver
    "taichi" src.mpm.taichi_engine.TaichiMPMSolver        src.lbm.taichi_engine.TaichiLBMSolver

Each GPU engine module should also define ``available() -> bool`` (backend usable on this machine,
cheap, no exception) and may define ``device_name() -> str`` (shown in the status panel). Backend
selection is in :mod:`src.native.backends`.

General conventions
-------------------
* Units: the MPM engine works in SI units throughout. The LBM engine works in lattice units inside
  (``dx = dt = 1``, density 1 at rest); only obstacles (``set_obstacles``), ``lo``, ``dx``, ``dt``,
  ``rho_phys``, forces / torques and ``drops()`` positions / velocities are physical (SI).
* Vectors passed as scalars triples are Python tuples of floats (``(x, y, z)``); arrays are numpy.
* Input arrays are C-contiguous numpy arrays of the dtype given (the wrappers convert); an engine
  must copy what it keeps (callers may reuse their buffers).
* Precision: fields are stored as float32 (CPU: float32 storage, double local arithmetic). GPU
  engines may compute in float32. Force / impulse accumulators and returned forces are float64
  numpy arrays (accumulate per step in float32 if necessary, add into float64 on the host or in
  float64 device arrays).
* Field accessors (``x()``, ``flags()``, ...) return numpy arrays with the shapes below.

  - CPU engine: zero-copy views into the engine's memory, valid until the particle arrays grow
    (``add_particles``); they follow the engine as it steps; writes go straight into the engine.
  - GPU engines: host *mirrors*. An accessor copies the device field to a cached host array when
    the device is newer (after a step) and returns that array (the same object until the next step
    or until the arrays grow). It is a snapshot: it does not change when the engine steps; fetch it
    again after stepping. MPM particle mirrors (``x v C F tau vc q mass vol0``) are write-back:
    every mirror handed out since the last step is uploaded at the start of the next ``step`` /
    ``advance`` / ``suggest_dt``, so ``sim.positions[:, 2] += 0.003`` works on every backend. The
    MPM ``grid()`` and all LBM field mirrors are read-only snapshots (writes are ignored).
* Determinism: the CPU engine is bitwise deterministic for a fixed thread count. GPU engines may
  use float atomics for scatter operations (MPM P2G, reductions), which makes results reproducible
  only to round-off; document it in the engine module.
* Timing properties (``timings``) are wall-clock seconds of the last step's phases; GPU engines
  may report zeros or host-side times (asynchronous launches).
* Optional ``synchronize()`` method (GPU engines): block until all launched work is done. The
  wrappers call it at the end of ``LBMSimulation.advance`` (so wall-clock timings are honest) and
  never require it (``getattr`` with a default). ``step`` may return before the device finished;
  every accessor that returns data must wait for the data it reads (Warp's ``numpy()`` does).
* ``backend`` (str) and ``device`` (str) attributes: optional on the CPU engine (the wrapper fills
  in ``"cpu"``), required on GPU engines (``"warp"`` / ``"taichi"``; device e.g. ``"cuda:0 NVIDIA
  GeForce RTX 5070 Ti"``, ``"metal"``).

Oriented boxes (MPM colliders, LBM obstacles), the arrays of ``set_colliders`` / ``set_obstacles``:
``centers (K, 3) f64`` [m], ``rotations (K, 3, 3) f64`` (row-major, columns are the box axes in the
world frame), ``half_extents (K, 3) f64`` [m], ``velocity (K, 3) f64`` [m/s] of the centre,
``omega (K, 3) f64`` [rad/s] about the centre in the world frame; MPM only: ``friction (K,) f64``
(Coulomb), ``type (K,) int32`` (0 sticky, 1 slip, 2 separate), ``padding (K,) f64`` [m] (contact
distance added to the box). Semantics as ``rsim::OrientedBox`` in ``cpp/src/common.hpp``: signed
distance with the outward normal, ``velocity_at(p) = v + w x (p - c)``, and at the end of every step
the pose is advanced kinematically, ``c += dt v``, ``R = rotvec_to_matrix(dt w) @ R`` followed by
Gram-Schmidt re-orthonormalisation of the columns (only when ``w != 0``). The pose is kept in
float64 on the host (it is tiny). ``set_*`` replaces the boxes (pose and velocities); when the
number of boxes changes the force accumulators are re-allocated as zeros (else they are kept).
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

#: names of the backends, in the order :func:`src.native.backends.select_backend` tries them
BACKENDS = ("warp", "taichi", "cpu")

#: engine class of each backend: (module, MPM class, LBM class); the module is relative to ``src``
ENGINE_CLASSES = {
    "cpu": (("native._native", "MPMSolver"), ("native._native", "LBMSolver")),
    "warp": (("mpm.warp_engine", "WarpMPMSolver"), ("lbm.warp_engine", "WarpLBMSolver")),
    "taichi": (("mpm.taichi_engine", "TaichiMPMSolver"), ("lbm.taichi_engine", "TaichiLBMSolver")),
}

Vec3 = tuple[float, float, float]


@runtime_checkable
class MPMEngine(Protocol):
    """3D MLS-MPM engine (APIC transfers, quadratic B-splines, explicit) for granular material.

    Physics (reference: ``cpp/src/mpm.cpp``):

    * Grid: node spacing ``dx``; ``PAD = 3`` nodes outside the domain on every side;
      ``origin = lo - 3 dx``; nodes per axis ``ceil((hi - lo) / dx - 1e-9) + 1 + 6``. Node (i, j, k)
      sits at ``origin + dx (i, j, k)``. Grid storage (nz, ny, nx, 4): momentum, then after the grid
      update the velocity (3) and the mass (1).
    * Step ``step(dt)``: (1) clamp particle positions to ``[lo - dx, hi + dx]``; (2) P2G with the
      quadratic B-spline weights of ``base = int(X - 0.5)``, ``fx = X - base``, ``X = (x - origin)
      / dx``: node momentum += ``w (m v + A (x_i - x_p))`` with the APIC + stress matrix ``A = -dt 4
      / dx^2 vol0 tau + m C`` (``tau`` symmetric, stored xx yy zz xy xz yz), node mass += ``w m``;
      (3) grid update: nodes with mass <= 0 get zero velocity; else ``v = p / m + dt g``, then the
      domain walls (a node with ``pos[a] <= lo[a] + 1e-9 dx`` gets face ``2a``'s condition with
      inward normal ``+e_a``, ``pos[a] >= hi[a] - 1e-9 dx`` face ``2a + 1`` with normal ``-e_a``;
      axes in order x, y, z), then each collider in order (node with signed distance ``d <
      padding`` gets the box condition with the box normal and ``velocity_at(node)``); the
      boundary condition is ``apply_bc`` of mpm.cpp (sticky: ``v = vb``; separate and ``vn >= 0``:
      unchanged; else the normal part removed and Coulomb friction ``vt *= max(0, 1 + mu vn /
      |vt|)`` when ``vn < 0``). Collider force on the material = sum over nodes of ``m (v_after -
      v_before) / dt``, torque about the box centre ``(pos - c) x dp / dt``; the wall force is the
      same for the six walls together. (4) G2P: ``v_p = sum w v_i``, ``C = 4 / dx^2 sum w v_i (x_i
      - x_p)^T``, ``x += dt v_p`` (clamped as in 1), ``F = (I + dt C) F``; SVD ``F = U diag(s) V^T``
      (warm-started Jacobi in the CPU engine; any accurate SVD with proper rotations U, V is fine),
      Hencky strain ``eps = log(max(|s|, 1e-6))``, sand: Drucker-Prager return mapping
      (``sand_projection`` with cohesion shift ``eps_c``, volume correction ``vc``, hardening
      ``q``), ``F = U exp(eps) V^T``; Kirchhoff stress ``tau = U diag(2 mu eps + lam tr eps)
      U^T``. ``vmax`` = max particle speed after G2P. (5) colliders advance their pose; ``time``,
      ``acc_time`` += dt, ``steps`` += 1.
    * ``suggest_dt(cfl) = cfl dx / (c_max + vb + 1e-12)``, ``c_max`` the largest P-wave speed of the
      materials, ``vb = max(vmax, |v_box| + |w_box| |h_box|)``; before the first step ``vmax`` is
      taken from the particle velocity array.
    * ``advance(T, cfl, max_dt)``: sub-steps ``dt = min(suggest_dt(cfl), max_dt)``; when ``dt >=
      T - t`` the step is the remainder, when ``dt > (T - t) / 2`` it is half the remainder; loop
      while ``t < T (1 - 1e-12)``; returns the number of steps. Does NOT reset the accumulators
      (the wrapper does).
    """

    backend: str
    device: str

    def __init__(self, lo: Vec3, hi: Vec3, dx: float, gravity: Vec3) -> None: ...

    # -- setup
    def add_material(self, model: int, E: float, nu: float, density: float, friction_deg: float, cohesion: float,
                     hardening: bool, h0: float, h1: float, h2: float, h3: float, volume_correction: bool,
                     dp_fit: int = 0) -> int:
        """Register a material, return its id (0, 1, ...). ``model``: 0 sand (Drucker-Prager), 1 elastic
        (Hencky, no plasticity). ``dp_fit``: 0 compression meridian, 1 plane strain, 2 inscribed
        (``MPMMaterial::alpha_of``). Raise ValueError for E <= 0, density <= 0, nu outside (-1, 0.5) or
        dp_fit outside 0..2. Derived: ``mu = E / (2 (1 + nu))``, ``lam = E nu / ((1 + nu) (1 - 2 nu))``,
        ``alpha = alpha_of(friction_deg)``, ``eps_c = cohesion / (3 lam + 2 mu)``, ``wave_speed =
        sqrt((lam + 2 mu) / density)``."""
        ...

    def add_particles(self, x: np.ndarray, v: np.ndarray | None, vol: np.ndarray, mat: int) -> None:
        """Append n particles. ``x (n, 3) f32`` [m], ``v (n, 3) f32`` [m/s] or None (zero), ``vol (n,)
        f32`` initial volume [m^3], ``mat`` material id (ValueError if unknown). New particles: C = 0,
        F = I, tau = 0, vc = 0, q = 0, mass = density vol, SVD warm start identity. Invalidates mirrors."""
        ...

    def set_colliders(self, centers: np.ndarray, rotations: np.ndarray, half_extents: np.ndarray,
                      velocity: np.ndarray, omega: np.ndarray, friction: np.ndarray, type: np.ndarray,
                      padding: np.ndarray) -> None:
        """Kinematic box colliders (module docstring). Called every control step by the scenes."""
        ...

    def collider_state(self) -> tuple[np.ndarray, np.ndarray]:
        """Current (advanced) collider centres (K, 3) f64 and rotations (K, 3, 3) f64, copies."""
        ...

    def set_wall(self, face: int, type: int, friction: float) -> None:
        """Domain wall ``face`` 0..5 = -x, +x, -y, +y, -z, +z; ``type`` 0 sticky, 1 slip, 2 separate
        (default of all faces: separate, friction 0.5). ValueError outside these ranges."""
        ...

    def set_gravity(self, g: Vec3) -> None: ...

    # -- time stepping
    def suggest_dt(self, cfl: float) -> float: ...

    def step(self, dt: float) -> None:
        """One explicit step (ValueError if dt <= 0, RuntimeError if particles exist but no material)."""
        ...

    def advance(self, T: float, cfl: float, max_dt: float) -> int: ...

    def reset_force_accumulators(self) -> None:
        """Zero the collider / wall impulses and ``acc_time`` (the ``*_last`` values are kept)."""
        ...

    # -- scalar state (read-only properties)
    @property
    def num_particles(self) -> int: ...
    @property
    def time(self) -> float: ...           # [s] simulated time
    @property
    def steps(self) -> int: ...
    @property
    def acc_time(self) -> float: ...       # [s] time since reset_force_accumulators
    @property
    def dx(self) -> float: ...
    @property
    def grid_shape(self) -> tuple[int, int, int]: ...   # (nx, ny, nz) nodes incl. padding
    @property
    def origin(self) -> Vec3: ...          # world position of node (0, 0, 0)
    @property
    def lo(self) -> Vec3: ...
    @property
    def hi(self) -> Vec3: ...
    @property
    def vmax(self) -> float: ...           # [m/s] max particle speed after the last G2P
    @property
    def timings(self) -> tuple[float, float, float, float]: ...  # (bin, p2g, grid, g2p) [s]

    def wave_speed(self, mat: int) -> float: ...   # [m/s] P-wave speed of material ``mat``
    def alpha(self, mat: int) -> float: ...        # Klar's alpha = sqrt(2) A / 3 of material ``mat``

    # -- particle fields (N = num_particles); see "Field accessors" in the module docstring
    def x(self) -> np.ndarray: ...       # (N, 3) f32 positions [m]
    def v(self) -> np.ndarray: ...       # (N, 3) f32 velocities [m/s]
    def C(self) -> np.ndarray: ...       # (N, 3, 3) f32 APIC affine velocity (row-major)
    def F(self) -> np.ndarray: ...       # (N, 3, 3) f32 elastic deformation gradient (row-major)
    def tau(self) -> np.ndarray: ...     # (N, 6) f32 Kirchhoff stress xx yy zz xy xz yz [Pa]
    def vc(self) -> np.ndarray: ...      # (N,) f32 volume correction (log volume remembered)
    def q(self) -> np.ndarray: ...       # (N,) f32 accumulated plastic strain
    def mass(self) -> np.ndarray: ...    # (N,) f32 [kg]
    def vol0(self) -> np.ndarray: ...    # (N,) f32 initial volume [m^3]
    def mat(self) -> np.ndarray: ...     # (N,) int32 material id
    def grid(self) -> np.ndarray: ...    # (nz, ny, nx, 4) f32 node velocity (3) and mass after the last step

    # -- forces on the material [N] / torques about the collider centre [N m] (float64 copies)
    def collider_force_last(self) -> np.ndarray: ...       # (K, 3) last step
    def collider_torque_last(self) -> np.ndarray: ...      # (K, 3) last step
    def collider_impulse(self) -> np.ndarray: ...          # (K, 3) [N s] since reset
    def collider_angular_impulse(self) -> np.ndarray: ...  # (K, 3) [N m s] since reset
    def wall_force_last(self) -> Vec3: ...                 # six walls together, last step
    def wall_impulse(self) -> Vec3: ...                    # [N s] since reset


@runtime_checkable
class LBMEngine(Protocol):
    """D3Q19 free-surface lattice Boltzmann engine (reference: ``cpp/src/lbm.cpp``).

    Lattice: ``nx, ny, nz`` interior cells plus one ghost / wall layer on every side, padded sizes
    ``NX = nx + 2`` etc.; padded cell index ``n = x + NX (y + NY z)``, interior x in 1..nx. Cell
    centre of padded index (x, y, z) at ``lo + dx (x - 1/2, y - 1/2, z - 1/2)``. D3Q19 velocity set,
    weights and opposite directions exactly as ``CX, CY, CZ, WQ, OPP`` in lbm.cpp (order matters:
    ``f()`` is indexed by it). Distributions are stored shifted by their weights (``f - w_i``).

    Cell flags (bit field, uint8): 1 fluid (liquid), 2 interface, 4 gas, 8 solid, 16 moving (with
    8: covered by a moving obstacle), 32 interface without fluid neighbour, 64 interface without
    gas neighbour. Ghost cells are solid (8) unless the axis is periodic (then copies of the
    opposite interior plane).

    ``step(n)``: per lattice step (1) voxelise moving obstacles (cell centres inside a box become
    ``SOLID | MOVING`` with ``obstacle_id`` = box index; covered liquid goes to the displacement
    pool, uncovered cells are re-initialised from their liquid neighbours with mass from the pool);
    (2) periodic ghost sync; (3) stream + collide (pull, half-way bounce-back with the moving-wall
    term and momentum-exchange forces, free-surface gas reconstruction with the surface hydrostatic
    pressure, interface mass exchange, degenerate interface reset, TRT or BGK with Smagorinsky and
    Guo forcing, |u| clamp); (4) free-surface cell conversion with excess-mass redistribution and
    droplets (single cells, small fragments) leaving as ballistic particles, droplet advance; (5) a fraction
    ``1 / pool_relax`` of the pool spread over the interface cells; (6) obstacles advance their pose;
    ``acc_time`` += dt, ``steps`` += 1. Every detail as in lbm.cpp.

    Ports (C++ and Warp; not Taichi): ``set_ports(ids, vel)`` marks solid cells (padded array ``ids``,
    -1 none, else port number < 4; flag bit 128 with 8) whose bounce-back injects ``6 w_i (c_i . v)``
    (reference density 1, velocity ``v`` in lattice units) into the liquid / interface cells next to them,
    ``set_port_velocity(vel)`` changes the velocities, ``port_mass`` is the cumulative injected mass per
    port (lattice units, negative for a sink). Call after ``initialize``. Interface cells next to a port (fix of
    2026-11-19, ``results/studies/lbm_port_fix/notes.md``):

    * A drawing link (``c_i . v < 0``, a sink) takes from an interface cell only its wetted part, ``phi`` times the link
      term, as the moving-wall term does (liquid cells: the full term). A sink cannot draw liquid that is not there: next
      to gas it draws nothing, next to a thin film it draws the film. ``port_mass`` books what was actually drawn, so the
      total (lattice + ports) stays exact; the distributions get the full term (velocity boundary condition).
    * A cell whose net port injection ``sum 6 w_i (c_i . v)`` over its port links is negative (in front of a sink) fills
      and empties like any other interface cell (it turns into gas when it runs empty).
    * A cell whose net port injection is zero or positive (in front of a source, or of a stopped port that may become
      one) is kept as an interface cell: it does not turn into gas (nor leave as a droplet), so a source always has a
      cell in front of it to inject into. When such a cell's mass falls below ``-KAPPA rho`` (1e-3), its mass is set to
      0 and the negative part is handed to its neighbours exactly as the excess of an emptied cell (interface neighbours,
      else liquid neighbours, else the pool); its flag stays. Its mass therefore stays above about -1e-3.

    Before the fix every interface cell next to a port was kept and a sink drew the full link term whatever the
    fill: next to a sink, or a stopped port under a moving pool, the cell masses ran to -30 and below (a full cell
    holds 1), unbounded, while the total stayed booked.

    Grid refinement (C++ and Warp; not Taichi, which has no ``refine`` attribute): ``refine = 1`` (set before the
    first step; closed axes and the free surface only) runs the first two steps uniform and then replaces blocks of 2 x 2 x 2
    liquid cells that are at least ``refine_margin`` coarse cells (default 2) away from every interface, gas, wall,
    obstacle and port cell by coarse cells of ``2 dx`` that advance every second step (the transfer of Rohde et al.
    2006 / Schornbaum and Ruede 2016, mass conserving; fine cells in the blocks next to the region get a relaxation
    time floor ``refine_tau_floor``, default 0.55). The covered fine cells carry the coarse density and velocity;
    ``coarse_cells()`` counts the coarse cells; the state (and the exact total mass) is consistent after an even number
    of steps. Scheme, validation and limits: ``src/lbm/amr_research.md``. Default 0: the uniform lattice, bit-identical
    to the engine without the option.
    """

    backend: str
    device: str

    def __init__(self, nx: int, ny: int, nz: int, lo: Vec3, dx: float, dt: float, rho_phys: float) -> None: ...

    # -- parameters (read / write attributes; take effect at the next step)
    tau0: float                     # relaxation time of the molecular viscosity (lattice units), default 0.6
    smagorinsky: float              # Smagorinsky constant Cs (0: off), default 0
    collision: int                  # 0 BGK, 1 TRT (default)
    trt_lambda: float               # TRT magic parameter, default 3/16
    free_surface: bool              # default True
    u_clamp: float                  # |u| limiter (lattice units), default 0.4
    pool_relax: float               # pool time constant [lattice steps], default 64
    interface_force_by_mass: bool   # default False
    surface_hydrostatic: bool       # default True
    g_lat: Vec3                     # body acceleration (lattice units); property with a tuple setter
    periodic: tuple[bool, bool, bool]  # property with a tuple setter; set before initialize
    refine: int                     # grid refinement off (0, default) / on (1), see the class docstring
    refine_margin: int              # coarse cells of plain liquid kept around the coarse region, default 2
    refine_tau_floor: float         # relaxation time floor next to the coarse region, default 0.55

    # -- setup
    def initialize(self, phi: np.ndarray, solid: np.ndarray | None, rho: np.ndarray | None,
                   u: np.ndarray | None) -> None:
        """Initialise all cells. Interior arrays in C order (nz, ny, nx) (flat size nz*ny*nx accepted):
        ``phi f32`` fill fraction (>= 1 fluid, <= 1e-6 gas, else interface; every non-solid cell is
        fluid when ``free_surface`` is False), ``solid uint8`` static wall mask or None, ``rho f32``
        initial lattice density or None (1), ``u f32 (nz, ny, nx, 3)`` initial lattice velocity or
        None. Fluid cells next to gas become (full) interface cells; f = equilibrium; mass = rho
        (fluid), rho phi (interface). Resets the pool / droplet / mass counters and ``clamped``.
        ValueError on a size mismatch."""
        ...

    def set_obstacles(self, centers: np.ndarray, rotations: np.ndarray, half_extents: np.ndarray,
                      velocity: np.ndarray, omega: np.ndarray) -> None:
        """Kinematic box obstacles (module docstring; no friction / type / padding). Voxelised at the
        start of each step. Force arrays get K + 1 rows (row K: static walls)."""
        ...

    def obstacle_state(self) -> tuple[np.ndarray, np.ndarray]:
        """Current (advanced) obstacle centres (K, 3) f64 and rotations (K, 3, 3) f64, copies."""
        ...

    # -- time stepping
    def step(self, n: int = 1) -> None: ...
    def reset_force_accumulators(self) -> None: ...   # zero impulses and acc_time
    def refresh_periodic(self) -> None: ...           # copy the periodic interior planes into the ghosts
    def coarse_cells(self) -> int:
        """Number of coarse cells (C++ and Warp; 0 without refinement)."""
        ...

    def total_mass(self) -> float:
        """Liquid mass in lattice units: sum of rho over fluid cells + mass over interface cells (float64
        sum) + droplet masses + ``mass_pool``."""
        ...

    # -- scalar state (read-only)
    @property
    def shape(self) -> tuple[int, int, int]: ...   # (nx, ny, nz) interior cells
    @property
    def dx(self) -> float: ...
    @property
    def dt(self) -> float: ...
    @property
    def rho_phys(self) -> float: ...
    @property
    def lo(self) -> Vec3: ...
    @property
    def steps(self) -> int: ...
    @property
    def acc_time(self) -> float: ...
    @property
    def mass_lost(self) -> float: ...        # cumulative, lattice units (routed via the pool)
    @property
    def mass_obstacles(self) -> float: ...   # cumulative |mass| displaced by moving obstacles
    @property
    def mass_injected(self) -> float: ...    # cumulative net mass of the moving-wall term
    @property
    def mass_pool(self) -> float: ...        # pending displacement pool (float64)
    @property
    def mass_spread(self) -> float: ...      # cumulative |mass| spread over the surface
    @property
    def mass_dropped(self) -> float: ...     # cumulative mass that left as droplets
    @property
    def num_drops(self) -> int: ...
    @property
    def clamped(self) -> int: ...            # cumulative count of |u|-limited cell updates
    @property
    def timings(self) -> tuple[float, float, float]: ...   # (obstacles, stream_collide, surface) [s]

    def drops(self) -> np.ndarray:
        """(D, 7) f64 droplets in flight: position [m] (``lo + (x_cell - 1/2) dx``), velocity [m/s],
        mass [lattice units]."""
        ...

    # -- padded lattice fields (NZ, NY, NX), ghost layer included; see "Field accessors"
    def flags(self) -> np.ndarray: ...         # uint8
    def phi(self) -> np.ndarray: ...           # f32 fill fraction
    def mass(self) -> np.ndarray: ...          # f32 tracked liquid mass (lattice units)
    def rho(self) -> np.ndarray: ...           # f32 lattice density
    def u(self) -> np.ndarray: ...             # (3, NZ, NY, NX) f32 lattice velocity
    def f(self) -> np.ndarray: ...             # (19, NZ, NY, NX) f32 current distributions minus weights
    def obstacle_id(self) -> np.ndarray: ...   # int16, box index of moving solid cells, -1 otherwise

    # -- forces of the liquid on the obstacles [N] / torques about their centres [N m]; row K = static walls
    def force_last(self) -> np.ndarray: ...       # (K + 1, 3) f64 last step
    def torque_last(self) -> np.ndarray: ...      # (K + 1, 3) f64 last step
    def impulse(self) -> np.ndarray: ...          # (K + 1, 3) f64 [N s] since reset
    def angular_impulse(self) -> np.ndarray: ...  # (K + 1, 3) f64 [N m s] since reset


__all__ = ["BACKENDS", "ENGINE_CLASSES", "LBMEngine", "MPMEngine", "Vec3"]
