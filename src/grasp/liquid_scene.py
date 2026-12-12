"""Rigid Panda carries a cup of water and pours it into a basin (native free-surface LBM, :mod:`src.lbm`).

Scene: a glass cup (open box) on the table, held by the Panda's pads on its side walls (side grasp:
fingers along world ``+y``, jaw axis along world ``x``), and an empty glass basin next to it. Two ways
to couple the cup to the water (``LiquidSettings.frame``):

**World frame** (default, ``frame="world"``). The lattice is fixed in the world and covers the cup's
path and the basin; the cup is five moving box obstacles (:class:`~src.lbm.Obstacle`, plates two
lattice cells thick) set every control step from the arm's forward kinematics with the twist that
carries them to their next pose; the basin is a static wall. The arm lifts the cup, shakes it
sideways, pauses, moves it over the basin and tips it by turning the last joint (about the finger
axis): the water pours out into the basin; then the cup is set upright and held. The force of the
water on the cup is the momentum exchange on its plates (mean over the control step); the water in
the cup and in the basin are read from the fill fraction. The engine conserves the liquid mass with
moving obstacles (covered / uncovered cells and the moving-wall term are booked through a
displacement pool, see :meth:`~src.lbm.LBMSimulation.mass_report`).

``scene="stir"`` (world frame only): no basin; the arm lifts the cup and swirls it like a wine glass,
its centre on a horizontal circle (radius ramped up and down smoothly, no rotation of the cup) with a
period near the cup's first sloshing mode, so the free surface forms a wave that runs round the cup;
then it holds the cup still while the swirl decays and sets it down. ``surface_dh`` in the log is
the height difference of the free surface across the cup (from the fill fraction of the columns
inside the cup).

**Cup frame** (``frame="cup"``). The lattice is the cup's inner volume: the walls are fixed lattice
walls and the cup's motion enters as the uniform inertial body force of its frame,
``g_c = Rᵀ (g - a_O)`` (``R``: the cup's rotation, ``a_O``: acceleration of the cup's centre from the
planned motion, by central differences), set as the lattice gravity every control step. Exact for
translation and for the direction of gravity under tilting; the rotational fictitious forces (Euler
``α × r``, centrifugal ``ω × (ω × r)``, Coriolis ``2 ω × v``) are left out, their largest size is
logged (``neglected_accel``). The water cannot leave the cup (the domain's top is a lid above the rim;
``rim_contact`` counts the steps in which water rises above the rim), so this mode shakes and tilts
the cup (to each side by ``tilt_deg``) instead of pouring. It is cheaper (a lattice of the cup's size).

**Forces.** At rest the force of the water on the cup is its weight ``(0, 0, -m g)``; while the cup
accelerates it is ``m (g - a)`` plus the sloshing part, with ``m`` the water in the cup.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass

import numpy as np

from .material_scene import G, Container, Key, PoseTrack, ScriptedPanda, rigid_twist, rotvec, smoothstep

FLUID, INTERFACE, SOLID, MOVING = 1, 2, 8, 16  # cell flags of src.lbm (imported lazily there with the native module)
FRAMES = ("world", "cup")
SCENES = ("pour", "stir")  # world frame: pour into the basin; swirl the cup and hold it still

MIN_PARALLEL_CELLS = 16384  # the native LBM runs its loops in parallel from this lattice size on
#: cup orientation at rest: its x (where the fingers point) along world +y, its y (the jaw axis) along
#: world -x, as the grasp of the FEM examples
CUP_R0 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def rot_y(a: float) -> np.ndarray:
    """Rotation about world ``y``; ``a > 0`` tips the top of the cup towards ``+x``."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


@dataclass
class LiquidSettings:
    frame: str = "world"                # "world": cup moved through a fixed lattice (pours); "cup": cup-frame lattice
    scene: str = "pour"                 # world frame: "pour" (shake, pour into the basin) or "stir" (swirl, no basin)
    dx: float = 2e-3                    # [m] lattice spacing
    u_char: float | None = None         # [m/s] largest liquid speed (sets dt at Mach 0.1); default 0.9 world, 0.6 cup frame
    smagorinsky: float = 0.1
    cup_xy: tuple = (0.45, 0.0)         # cup on the table at the start (centre of its floor)
    cup_inner: tuple = (0.048, 0.044, 0.048)  # [m] inner size (x along the fingers = world y, y = world x, z)
    cup_wall: float | None = None       # [m] glass thickness; default 2 dx world frame (lattice plates), 3 mm cup frame
    fill_height: float = 0.024          # [m] still water depth
    lift_height: float = 0.06           # [m] cup frame: lift of the cup
    carry_height: float = 0.052         # [m] world frame: bottom of the cup above the table while carried
    shake_amp: float = 0.006            # [m] sideways (world x) shaking amplitude (sine, smooth envelope)
    shake_period: float = 0.4           # [s] (the first sloshing mode of the default cup is at about 0.25 s)
    shake_cycles: int = 4
    tilt_deg: float = 22.0              # cup frame: tilt to each side
    swirl_radius: float = 0.003         # [m] stir: radius of the circle of the cup centre (at full swing)
    swirl_period: float = 0.36          # [s] stir: one circle, slower than the first sloshing mode (about 0.26 s)
    swirl_cycles: int = 8               # stir: circles; the radius ramps up over the first two, down over the last two
    still_s: float = 2.5                # [s] stir: held still while the swirl decays
    basin_xy: tuple = (0.37, 0.0)       # world frame: centre of the basin on the table
    basin_inner: tuple = (0.08, 0.07, 0.03)  # [m] inner size of the basin (world x, y, z)
    pour_x: float = 0.39                # [m] world frame: x of the cup centre while pouring (over the basin)
    pour_angle_deg: float = 120.0       # world frame: tipping angle (top towards the basin, -x)
    pour_s: float = 1.6                 # [s] tipping
    empty_s: float = 1.2                # [s] held tipped
    idle_s: float = 0.3                 # [s]
    dt: float = 0.01                    # [s] control step
    threads: int | None = None          # OpenMP threads of the CPU engine (None: keep)
    backend: str | None = None          # "auto" / "warp" / "taichi" / "cpu" (None: $SIM_BACKEND or auto)
    refine: bool = False                # adaptive lattice: coarse cells (2 dx) deep inside the water (see LBMSimulation)
    refine_margin: int = 2              # coarse cells of plain water kept between the coarse region and the surface / walls
    arm: str = "kinematic"              # "dynamic": our own Panda dynamics, the cup a rigid body in the hand, two-way
                                        # coupled to the water (src/grasp/dynamic_carry.py)
    arm_dt: float = 1e-3                # [s] arm step (dynamic arm); the water is advanced over each arm step
    retime: bool = True                 # dynamic arm: slow down script segments that ask for more than 80 % of a
                                        # joint's velocity limit (the kinematic script is unchanged)
    cup: str = "welded"                 # dynamic arm, Phase 3: "floating": the cup a free rigid body held by the pads
                                        # through friction (cup-frame lattice; src/grasp/dynamic_carry.py)
    grip_force: float = 30.0            # [N] per finger, floating cup
    added_mass: bool = True             # floating cup: the water's mass in the cup body's implicit step (stability)
    lattice_commensurate: bool | None = None  # dynamic arm: lattice step = arm step / integer (no beat of the exchange);
                                              # None: on for the floating cup, off for the welded one
    grasp_pitch_deg: float = 0.0        # the side grasp turned about the jaw axis (Container.pitch_deg); 0: unchanged
    grip_height: float | None = None    # [m] pad centre above the cup's inner floor (None: half the inner height)
    arm_table: bool | None = None       # dynamic arm with contact: arm-table contact (None: on iff grasp_pitch_deg > 0)
    ctrl_contents: bool = False         # dynamic arm: the controller's load model holds the contents (setLoad of the
                                        # filled cup; without it the arm sags under the contents' weight)
    rigid_contact: bool = False         # dynamic arm, welded cup: joint limits and self-collision (Moreau-Jean)


class LiquidCarrySim:
    """Panda + cup of water (see the module docstring). ``step()`` advances one control step of ``dt``."""

    def __init__(self, settings: LiquidSettings | None = None) -> None:
        self.settings = s = settings or LiquidSettings()
        if s.frame not in FRAMES:
            raise ValueError(f"frame must be one of {FRAMES}")
        if s.scene not in SCENES:
            raise ValueError(f"scene must be one of {SCENES}")
        self.world = s.frame == "world"
        self.stir = s.scene == "stir"
        if self.stir and not self.world:
            raise ValueError("the stir scene runs in the world frame")
        wall = s.cup_wall if s.cup_wall is not None else (2.0 * s.dx if self.world else 0.003)
        self.container = C = Container(inner=s.cup_inner, wall=wall, front=True, grip=(0.004, 0.5 * s.cup_inner[2] if s.grip_height is None else s.grip_height),
                                       grasp="side", pitch_deg=s.grasp_pitch_deg)
        from ..lbm import lattice_units

        u_char = s.u_char if s.u_char is not None else (0.9 if self.world else 0.6)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # tau - 1/2 ~ 1e-4 for water: LES, expected
            self.units = lattice_units(s.dx, nu=1.0e-6, u_char=u_char, height=s.fill_height, warn=False)
            if s.arm == "dynamic" and (s.lattice_commensurate if s.lattice_commensurate is not None else s.cup == "floating"):
                # the lattice step an integer fraction of the arm step (the next smaller one): the lattice then takes the
                # same number of steps in every arm step and the exchanged impulse has no beat (with 192 us against 1 ms
                # it alternated between 5 and 6 lattice steps, a 10 % pulse at 196 Hz that the light cup on its stiff pad
                # layer fed back into the cup-frame lattice gravity); a slightly lower lattice Mach number
                n = int(np.ceil(s.arm_dt / self.units.dt - 1e-9))
                self.units = lattice_units(s.dx, nu=1.0e-6, u_char=u_char, height=s.fill_height, warn=False,
                                           dt=s.arm_dt / n)
        self.u_char = u_char
        self._dur_scale = {}
        # dynamic arm: C2 time profiles of the script (zero acceleration at the segment ends), so the reference has no
        # acceleration jumps the torque-rate limit would have to clip; the kinematic script is unchanged
        self._ease_map = {"smooth": "smooth5", "linear": "linear_blend"} if s.arm == "dynamic" else {}
        self._build_track()
        self.retimed = {}
        if s.arm == "dynamic" and s.retime:   # stretch segments whose planned joint speeds exceed the Panda's limits
            from .dynamic_carry import retime_track

            self.retimed = retime_track(self, fixed=("idle", "lift", "shake", "swirl"), rebuild=self._build_track)
        if self.world:
            self._setup_world()
        else:
            self._setup_cup_frame()
        p0, R0 = self.track(0.0)
        self.robot = ScriptedPanda(p0, R0, gap=C.outer_width)
        self.dynamic = s.arm == "dynamic"
        if self.dynamic:   # the planner keeps the scripted IK; the robot is the dynamic arm carrying the cup
            from .dynamic_carry import DynamicCarrier

            self.planner = self.robot
            fill = np.asarray(self.lbm.fill_fraction, np.float64)
            X, Y, Z = np.meshgrid(*self.lbm.cell_centers(), indexing="ij")
            p_w = np.array([(fill * X).sum(), (fill * Y).sum(), (fill * Z).sum()]) / fill.sum()   # water COM, cup frame
            contents = (self.mass, p_w) if s.ctrl_contents and not self.world else None
            arm_table = s.arm_table if s.arm_table is not None else s.grasp_pitch_deg > 0.0
            if s.cup == "floating":   # Phase 3: the cup a free rigid body held by friction
                from .dynamic_carry import FloatingCupCarrier

                # arm-table contact off for the default grasp: the scripted side grasp of the cup on the table puts
                # the wrist below the table; on for the pitched / high grasp (grasp_pitch_deg, grip_height); the water's
                # mass at its centre of mass as added mass of the cup body (FloatingCupCarrier)
                self.robot = FloatingCupCarrier(self.planner, C, arm_dt=s.arm_dt, control_dt=s.dt,
                                                grip_force=s.grip_force, arm_table=arm_table,
                                                added_mass=(self.mass, p_w) if s.added_mass and not self.world else None,
                                                contents=contents)
            elif s.cup == "welded":
                self.robot = DynamicCarrier(self.planner, C, arm_dt=s.arm_dt, control_dt=s.dt, contents=contents)
                if s.rigid_contact:
                    if s.grasp_pitch_deg == 0.0 and s.grip_height is None and s.arm_table is None:
                        from ..robot.nonsmooth import Materials
                        from .dynamic_carry import CUP_MATERIALS

                        self.robot.robot.enable_contact(arm_static=False, materials=Materials(dict(CUP_MATERIALS)))
                    else:   # follow-up: the welded cup's plates as hand geometry, arm-table contact as set
                        self.robot.enable_rigid_contact(C, arm_table=arm_table)
            else:
                raise ValueError("cup must be 'welded' or 'floating'")
            self._loads = []
            self._cup_loads = []
            self._a_A = None
            self._t_fluid = 0.0
            self.dlog = {k: [] for k in ("t", "z", "zd", "tau", "tau_max", "ee_err", "P_arm", "P_mat", "a_cup",
                                         "F_mean", "Q_load", "rate_hits", "wall_arm", "wall_fluid")}
        elif s.arm != "kinematic":
            raise ValueError("arm must be 'kinematic' or 'dynamic'")
        self.t = 0.0
        self.phase = "idle"
        self.message = ""
        self.failed = None
        self.substeps = 0
        self.last_wall = 0.0
        self.force = np.zeros(3)          # force of the water on the cup, world frame [N]
        self.color = "water"              # drawing: "water" (clear water) or "speed" (colour map); build_frame
        self.force_arrow = True           # drawing: arrow of the water's force on the cup
        self.accel = np.zeros(3)          # acceleration of the cup centre [m/s²]
        self.neglected = 0.0              # [m/s²] cup frame: size of the left-out rotational inertial forces
        self.rim_contact = 0
        self.in_cup, self.in_basin = self._held()
        self.log = {k: [] for k in ("t", "phase", "pad_z", "tilt_deg", "F_water", "accel", "mass_rel", "in_cup",
                                    "in_basin", "pool", "droplets", "g_cup", "neglected_accel", "rim", "substeps",
                                    "wall_s", "speed_p99", "speed_max", "coarse_cells") + (("surface_dh",) if self.stir else ())}
        self._record(np.zeros(3))

    # ------------------------------------------------------------ setup
    def _setup_cup_frame(self) -> None:
        from ..lbm import LBMSimulation

        s = self.settings
        lx, ly, lz = s.cup_inner
        # lattice in the cup frame: x along the fingers, y across, z up; origin at the inner floor's
        # corner (-lx/2, -ly/2, 0) of the container frame. It extends above the rim (the lattice walls
        # continue the cup's walls) to at least MIN_PARALLEL_CELLS cells, below which the engine runs
        # its loops on one thread; water above the rim height would spill from the real cup and is
        # counted in ``rim_contact``.
        nx, ny = int(round(lx / s.dx)), int(round(ly / s.dx))
        self.n_rim = int(round(lz / s.dx))
        nz = max(self.n_rim + 2, -(-MIN_PARALLEL_CELLS // (nx * ny)))
        self.lbm = LBMSimulation((-0.5 * lx, -0.5 * ly, 0.0), (0.5 * lx, 0.5 * ly, nz * s.dx), units=self.units,
                                 smagorinsky=s.smagorinsky, num_threads=s.threads, backend=s.backend,
                                 refine=s.refine, refine_margin=s.refine_margin)
        self.lbm.set_fluid(box=((-0.5 * lx, -0.5 * ly, 0.0), (0.5 * lx, 0.5 * ly, s.fill_height)))
        self.mass = self.lbm.total_mass()
        self.volume0 = float(self.lbm.fill_fraction.sum(dtype=np.float64)) * s.dx ** 3
        self.weight = self.mass * G
        self.basin_parts = []

    def basin_parts_local(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """``(centre, half extents)`` of the basin's plates (world axes, centre of its inner floor at the origin)."""
        bx, by, bz = self.settings.basin_inner
        t = self.container.wall
        return [(np.array([0.0, 0.0, -0.5 * t]), np.array([0.5 * bx + t, 0.5 * by + t, 0.5 * t])),
                (np.array([0.5 * (bx + t), 0.0, 0.5 * bz]), np.array([0.5 * t, 0.5 * by + t, 0.5 * bz])),
                (np.array([-0.5 * (bx + t), 0.0, 0.5 * bz]), np.array([0.5 * t, 0.5 * by + t, 0.5 * bz])),
                (np.array([0.0, 0.5 * (by + t), 0.5 * bz]), np.array([0.5 * bx, 0.5 * t, 0.5 * bz])),
                (np.array([0.0, -0.5 * (by + t), 0.5 * bz]), np.array([0.5 * bx, 0.5 * t, 0.5 * bz]))]

    def _setup_world(self) -> None:
        from ..lbm import LBMSimulation

        s = self.settings
        C = self.container
        dx = s.dx
        t = C.wall
        # the basin stands on the table (its floor plate on z = 0); none in the stir scene
        bc = np.array([s.basin_xy[0], s.basin_xy[1], t])
        self.basin_parts = [] if self.stir else [(bc + c, h) for c, h in self.basin_parts_local()]
        # lattice: bounding box of the cup along its whole path and of the basin, 2 cells of margin; the
        # table is the lattice floor; the corner is placed so that the cup's inner faces at the start
        # lie on cell faces (the water block starts without partly covered cells)
        pts = [c + sg * h for c, h in self.basin_parts for sg in (np.array([-1, -1, -1]), np.array([1, 1, 1]))]
        for tt in np.arange(0.0, self.t_end + 1e-9, 0.02):
            c, R = self.cup_pose(tt)
            for _, cc, RR, h in C.world_parts(c, R):
                for sg in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T:
                    pts.append(cc + RR @ (sg * h))
        P = np.array(pts)
        lo, hi = P.min(0) - 2 * dx, P.max(0) + 2 * dx
        lo[2] = 0.0
        c0, _ = self.cup_pose(0.0)
        ref = np.array([c0[0] - 0.5 * s.cup_inner[1], c0[1] - 0.5 * s.cup_inner[0], 0.0])
        lo[:2] = ref[:2] - np.ceil((ref[:2] - lo[:2]) / dx) * dx
        n = np.ceil((hi - lo) / dx - 1e-9).astype(int)
        self.lbm = sim = LBMSimulation(tuple(lo), tuple(lo + n * dx), units=self.units, smagorinsky=s.smagorinsky,
                                       num_threads=s.threads, backend=s.backend, refine=s.refine,
                                       refine_margin=s.refine_margin)
        X, Y, Z = np.meshgrid(*sim.cell_centers(), indexing="ij")
        self._centers = np.stack([X, Y, Z], -1)
        basin = np.zeros(sim.shape, bool)
        for c, h in self.basin_parts:
            basin |= np.all(np.abs(self._centers - c) <= h, axis=-1)
        lx, ly, _ = s.cup_inner
        phi = sim.fill_box((c0[0] - 0.5 * ly, c0[1] - 0.5 * lx, c0[2]), (c0[0] + 0.5 * ly, c0[1] + 0.5 * lx, c0[2] + s.fill_height))
        sim.set_fluid(phi=phi, solid=basin)
        self.mass = sim.total_mass()
        self.volume0 = float(sim.fill_fraction.sum(dtype=np.float64)) * dx ** 3
        self.weight = self.mass * G
        self._basin_box = None if self.stir else (
            bc - np.array([0.5 * s.basin_inner[0], 0.5 * s.basin_inner[1], 0.0]),
            bc + np.array([0.5 * s.basin_inner[0], 0.5 * s.basin_inner[1], s.basin_inner[2] + 0.01]))
        self._set_cup_obstacles(self.robot_free_cup_parts(0.0), dt=None)

    def robot_free_cup_parts(self, tt: float):
        """Cup plates ``(name, centre, R, half)`` at the planned pose of time ``tt`` (before the arm exists)."""
        return self.container.world_parts(*self.cup_pose(tt))

    def _set_cup_obstacles(self, parts0, parts1=None, dt=None) -> None:
        from ..lbm import Obstacle

        obs = []
        for k, (_, c0, R0, h) in enumerate(parts0):
            v = w = np.zeros(3)
            if parts1 is not None:
                _, c1, R1, _ = parts1[k]
                v, w = rigid_twist(c0, R0, c1, R1, dt)
            obs.append(Obstacle(center=c0, rotation=R0, half_extents=h, velocity=v, omega=w))
        self.lbm.set_obstacles(obs)

    # ------------------------------------------------------------ motion
    def _build_track(self) -> None:
        s = self.settings
        C = self.container
        cx, cy = s.cup_xy
        g = C.grip_point()
        self.shake_T = s.shake_cycles * s.shake_period
        self.swirl_T = s.swirl_cycles * s.swirl_period
        if self.stir:
            z0 = C.wall
            z1 = s.carry_height + C.wall
            self.swirl_t0 = s.idle_s + 0.9
            c_dn, c_up = np.array([cx, cy, z0]), np.array([cx, cy, z1])
            keys = [("idle", 0.0, c_dn, 0.0), ("idle", s.idle_s, c_dn, 0.0), ("lift", 0.9, c_up, 0.0),
                    ("swirl", self.swirl_T, c_up, 0.0),  # + the circle of offset()
                    ("still", s.still_s, c_up, 0.0), ("set down", 0.9, c_dn, 0.0), ("settle", 0.5, c_dn, 0.0)]
        elif self.world:
            z0 = C.wall
            z1 = s.carry_height + C.wall
            a = -np.radians(s.pour_angle_deg)
            self.shake_t0 = s.idle_s + 0.9
            # tipping turns the last joint: the cup rotates about the finger axis through the pads
            c_up = np.array([s.pour_x, cy, z1])
            c_pour = c_up + CUP_R0 @ g - rot_y(a) @ CUP_R0 @ g
            keys = [("idle", 0.0, np.array([cx, cy, z0]), 0.0), ("idle", s.idle_s, np.array([cx, cy, z0]), 0.0),
                    ("lift", 0.9, np.array([cx, cy, z1]), 0.0),
                    ("shake", self.shake_T, np.array([cx, cy, z1]), 0.0),  # + the sine offset of shake_offset
                    ("pause", 0.5, np.array([cx, cy, z1]), 0.0),
                    ("move", 0.9, c_up, 0.0),
                    ("pour", s.pour_s, c_pour, a),
                    ("empty", s.empty_s, c_pour, a),
                    ("return", 1.0, c_up, 0.0),
                    ("hold", 1.0, c_up, 0.0)]
        else:
            z0 = C.wall + 1e-4
            z1 = z0 + s.lift_height
            a = np.radians(s.tilt_deg)
            self.shake_t0 = s.idle_s + 0.9
            keys = []
            for name, dur, x, z, ang in [("idle", 0.0, cx, z0, 0.0), ("idle", s.idle_s, cx, z0, 0.0),
                                         ("lift", 0.9, cx, z1, 0.0), ("shake", self.shake_T, cx, z1, 0.0),
                                         ("pause", 0.8, cx, z1, 0.0), ("tilt", 0.6, cx, z1, a),
                                         ("tilt", 0.9, cx, z1, -a), ("tilt", 0.6, cx, z1, 0.0),
                                         ("hold", 0.8, cx, z1, 0.0), ("set down", 0.9, cx, z0, 0.0),
                                         ("settle", 0.3, cx, z0, 0.0)]:
                c0 = np.array([x, cy, z])
                c = c0 + CUP_R0 @ g - rot_y(ang) @ CUP_R0 @ g if ang != 0.0 else c0
                keys.append((name, dur, c, ang))
        T, track, self._phase_end = 0.0, [], []
        for name, dur, c, ang in keys:
            T += dur * self._dur_scale.get(len(track), 1.0)   # retiming (--arm dynamic only)
            p, Rg = C.pad_pose(c, rot_y(ang) @ CUP_R0)
            track.append(Key(T, p, Rg, self._ease_map.get("smooth", "smooth")))
            self._phase_end.append((T, name))
        self._keys = PoseTrack(track)
        self.t_end = T

    def shake_offset(self, t: float) -> float:
        """Sideways (world x) offset of the shaking: ``A sin(2 pi tau / T) sin^2(pi tau / T_shake)``."""
        s = self.settings
        tau = t - self.shake_t0
        if tau <= 0.0 or tau >= self.shake_T:
            return 0.0
        return s.shake_amp * np.sin(2 * np.pi * tau / s.shake_period) * np.sin(np.pi * tau / self.shake_T) ** 2

    def swirl_radius(self, t: float) -> float:
        """Radius of the swirl's circle at time ``t``: smoothstep ramps over two circles at each end."""
        s = self.settings
        tau = t - self.swirl_t0
        if tau <= 0.0 or tau >= self.swirl_T:
            return 0.0
        ramp = min(2.0 * s.swirl_period, 0.5 * self.swirl_T)
        return s.swirl_radius * smoothstep(min(tau, self.swirl_T - tau, ramp) / ramp)

    def offset(self, t: float) -> np.ndarray:
        """Horizontal offset (world x, y) added to the keyframe track: the sideways shaking (pour scene)
        or the swirl's circle, counter-clockwise seen from above (stir scene)."""
        if not self.stir:
            return np.array([self.shake_offset(t), 0.0])
        ph = 2 * np.pi * (t - self.swirl_t0) / self.settings.swirl_period
        return self.swirl_radius(t) * np.array([np.cos(ph), np.sin(ph)])

    def track(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Planned pad midpoint and grasp rotation at time ``t``."""
        p, R = self._keys(t)
        o = self.offset(t)
        return p + np.array([o[0], o[1], 0.0]), R

    def cup_pose(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Planned cup pose (inner-floor centre, rotation) at time ``t``."""
        return self.container.pose_from_pads(*self.track(t))

    def cup_center(self, t: float) -> np.ndarray:
        """Planned centre of the cup's inner volume (origin of the inertial force) at time ``t``."""
        c, R = self.cup_pose(t)
        return c + R @ np.array([0.0, 0.0, 0.5 * self.container.inner[2]])

    @property
    def dt(self) -> float:
        return self.settings.dt

    @property
    def q(self) -> np.ndarray:
        return self.robot.q

    @property
    def finger_joint(self) -> float:
        return self.robot.finger_joint

    @property
    def done(self) -> bool:
        return self.failed is not None or self.phase == "done"

    def expected_end(self) -> float:
        return self.t_end

    def mass_change(self) -> float:
        """Relative change of the liquid mass since the start (lattice, pending pool and droplets)."""
        return self.lbm.total_mass() / self.mass - 1.0

    def success(self) -> bool:
        if self.phase != "done" or self.failed is not None or abs(self.mass_change()) > 1e-3:
            return False
        if self.stir:  # the water stayed in the cup
            return self.in_cup > 0.99 * self.mass
        if self.world:  # most of the water ended up in the basin
            return self.in_basin > 0.8 * self.mass
        return self.rim_contact == 0

    def tilt_deg(self) -> float:
        _, R = self.cup_pose(self.t)
        return float(np.degrees(np.arctan2(R[0, 2], R[2, 2])))

    def _held(self) -> tuple[float, float]:
        """Water [kg] in the cup (inner volume) and in the basin (inner volume plus 1 cm above the rim),
        liquid cells and droplets; cup frame: all of it in the cup, zero in the basin."""
        lbm = self.lbm
        if not self.world:
            return self.lbm.total_mass(), 0.0
        rho = self.units.rho * lbm.dx ** 3
        fill = np.asarray(lbm.fill_fraction, np.float64)
        if hasattr(self, "robot") and getattr(self.robot, "floating", False):
            c, R = self.robot.cup_pose()
        else:
            c, R = self.container.pose_from_pads(*self.robot.mid_frame()) if hasattr(self, "robot") else self.cup_pose(0.0)
        m = fill > 0
        P = self._centers[m]
        local = (P - c) @ R
        in_cup = self._in_cup(local)
        f = fill[m]
        cup, bas = float(f[in_cup].sum()) * rho, 0.0
        if self._basin_box is not None:
            lo, hi = self._basin_box
            bas = float(f[np.all((P > lo) & (P < hi), axis=-1)].sum()) * rho
        d = lbm.droplets  # droplets in flight or resting on a wall
        if len(d["mass"]):
            cup += float(d["mass"][self._in_cup((d["position"] - c) @ R)].sum())
            if self._basin_box is not None:
                bas += float(d["mass"][np.all((d["position"] > lo) & (d["position"] < hi), axis=-1)].sum())
        if self.stir:
            self.surface_dh = self._surface_dh(np.argwhere(m)[in_cup], f[in_cup], local[in_cup])
        return cup, bas

    def _in_cup(self, local) -> np.ndarray:
        """Points (cup frame) of the water in the cup: the inner volume; stir scene: the cup's outer box
        below the rim. The obstacles are voxelised at the pose of the step's start and the water is
        counted at its end, so a moving side wall can sit up to a cell off; as no liquid is inside a
        wall, the outer box counts the water at the inner faces without that one-layer flicker (about
        2 g while the cup swirls)."""
        C = self.container
        if not self.stir:
            return C.inside(local)
        lx, ly, lz = C.inner
        return ((np.abs(local[:, 0]) < 0.5 * lx + C.wall) & (np.abs(local[:, 1]) < 0.5 * ly + C.wall)
                & (local[:, 2] > -C.wall) & (local[:, 2] < lz))

    def _surface_dh(self, ijk, f, local) -> float:
        """Height difference [m] of the free surface across the cup: the water depth of each lattice
        column (sum of the fill fraction times ``dx``) over the columns whose cells lie inside the cup at
        least one cell from its walls (the cup stays upright in the stir scene), highest minus lowest."""
        lx, ly, _ = self.container.inner
        dx = self.lbm.dx
        core = (np.abs(local[:, 0]) < 0.5 * lx - dx) & (np.abs(local[:, 1]) < 0.5 * ly - dx)
        if not core.any():
            return 0.0
        nx, ny, _ = self.lbm.shape
        depth = np.bincount(ijk[core, 0] * ny + ijk[core, 1], weights=f[core], minlength=nx * ny)
        cols = np.unique(ijk[core, 0] * ny + ijk[core, 1])
        return float(depth[cols].max() - depth[cols].min()) * dx

    # ------------------------------------------------------------ step
    def step(self) -> None:
        if self.done:
            return
        if self.dynamic:
            return self._step_dynamic()
        s = self.settings
        t0, t1 = self.t, self.t + s.dt
        self.phase = next((name for T, name in self._phase_end if t1 <= T + 1e-9), "done")
        q0 = self.robot.q.copy()
        p1, R1 = self.track(t1)
        self.robot.track(p1, R1)
        # acceleration of the cup centre at mid-step, from the planned motion
        tm, h = 0.5 * (t0 + t1), 0.5 * s.dt
        a = (self.cup_center(tm + h) - 2.0 * self.cup_center(tm) + self.cup_center(tm - h)) / (h * h)
        g_cup = np.zeros(3)
        if self.world:
            C = self.container
            parts0 = C.world_parts(*C.pose_from_pads(*self.robot.mid_frame(q0)))
            parts1 = C.world_parts(*C.pose_from_pads(*self.robot.mid_frame()))
            self._set_cup_obstacles(parts0, parts1, s.dt)
        else:
            _, Rm = self.cup_pose(tm)
            g_cup = Rm.T @ (np.array([0.0, 0.0, -G]) - a)
            self.lbm._s.g_lat = tuple(float(v) for v in g_cup * self.units.dt ** 2 / self.units.dx)
            # size of the rotational inertial forces left out (at the cup's corners; Coriolis with the
            # 99th percentile of the liquid speed of the last step)
            _, Ra = self.cup_pose(t0)
            _, Rb = self.cup_pose(t1)
            wa, wb = rotvec(Rm @ Ra.T) / h, rotvec(Rb @ Rm.T) / h
            w, alpha = 0.5 * (wa + wb), (wb - wa) / h
            r = 0.5 * float(np.linalg.norm(self.container.inner))
            wn = float(np.linalg.norm(w))
            v_rel = self.log["speed_p99"][-1] if self.log["speed_p99"] else 0.0
            self.neglected = max(self.neglected, float(np.linalg.norm(alpha)) * r + wn * wn * r + 2.0 * wn * v_rel)
        tw = time.perf_counter()
        self.substeps = self.lbm.advance(s.dt)
        self.last_wall = time.perf_counter() - tw
        if self.world:
            self.force = np.asarray(self.lbm.obstacle_forces, float).sum(axis=0)
        else:
            self.force = Rm @ np.asarray(self.lbm.wall_force, float)
            if float(self.lbm.fill_fraction[:, :, self.n_rim:].max()) > 0.05:
                self.rim_contact += 1
        self.accel = a
        self.t = t1
        self.in_cup, self.in_basin = self._held()
        if not np.isfinite(self.force).all():
            self.failed = f"{self.phase} at t = {self.t:.2f} s: non-finite liquid force"
            self.message = self.failed
        if self.t >= self.t_end - 1e-9:
            self.phase = "done"
        self._record(g_cup)

    def _advance_aligned(self, t_target: float) -> tuple[int, float]:
        """Advance the lattice to the arm clock ``t_target`` (whole lattice steps, the fluid clock within half a step
        of the arm's); returns the steps and the time advanced."""
        dt_l = self.units.dt
        n = max(1, int(round((t_target - self._t_fluid) / dt_l)))
        if self.settings.refine and n % 2:
            n += 1
        T = n * dt_l
        self.lbm.advance(T)
        self._t_fluid += T
        return n, T

    def _step_dynamic(self) -> None:
        """One control step with the dynamic arm (:mod:`src.grasp.dynamic_carry`): ``n_sub`` arm steps, the water
        advanced over each with the cup at the arm's actual poses, the mean wrench of the water on the cup applied to
        the hand in the next arm step."""
        s = self.settings
        C, D = self.container, self.robot
        if D.floating:
            return self._step_dynamic_floating()
        t0, t1 = self.t, self.t + s.dt
        self.phase = next((name for T, name in self._phase_end if t1 <= T + 1e-9), "done")
        def plan(t):
            self.planner.track(*self.track(t))
            return self.planner.q.copy()

        q_target = D.targets(plan, t1)
        dta = D.arm_dt
        I_F, T_sum, n_lat, w_arm, w_fl = np.zeros(3), 0.0, 0, 0.0, 0.0
        taus = []
        g = np.array([0.0, 0.0, -G])
        c_in = np.array([0.0, 0.0, 0.5 * C.inner[2]])  # centre of the inner volume, container frame

        def cup_centre(z):
            c, R = C.pose_from_pads(*D.mid_frame(z[:7]))
            return c + R @ c_in, c, R

        o_s, _, _ = cup_centre(D.robot.z)
        v_start = D.point_velocity("hand", o_s)
        w_start = D.robot.dyn.point_jacobian(D.robot.z, "hand", o_s)[1] @ D.robot.zd   # angular velocity of the cup
        com_local = None
        if not self.world:  # water centre of mass in the cup frame (the line of action of its force, see below)
            fill = np.asarray(self.lbm.fill_fraction, np.float64)
            X, Y, Z = np.meshgrid(*self.lbm.cell_centers(), indexing="ij")
            w = fill.sum()
            com_local = np.array([(fill * X).sum(), (fill * Y).sum(), (fill * Z).sum()]) / max(w, 1e-300)
        for k in range(D.n_sub):
            tw = time.perf_counter()
            (z0, zd0), (z1, zd1), Q, tau = D.step(D.reference(k, q_target), self._loads)
            w_arm += time.perf_counter() - tw
            taus.append(tau)
            tw = time.perf_counter()
            if self.world:
                parts0 = C.world_parts(*C.pose_from_pads(*D.mid_frame(z0[:7])))
                parts1 = C.world_parts(*C.pose_from_pads(*D.mid_frame(z1[:7])))
                n_dt = max(1, int(round((t0 + (k + 1) * dta - self._t_fluid) / self.units.dt)))
                self._set_cup_obstacles(parts0, parts1, n_dt * self.units.dt)
                n, T = self._advance_aligned(t0 + (k + 1) * dta)
                F_i = np.asarray(self.lbm.obstacle_forces, float)
                T_i = np.asarray(self.lbm.obstacle_torques, float)
                f = T / dta   # impulse of the water over the lattice steps / arm step
                self._loads = [("hand", f * F_i[j], parts1[j][1], f * T_i[j]) for j in range(len(parts1))]
                F = F_i.sum(axis=0)
                P_mat = -float(sum(F_i[j] @ (parts1[j][1] - parts0[j][1]) + T_i[j] @ rotvec(parts1[j][2] @ parts0[j][2].T)
                                   for j in range(len(parts1))))
            else:
                o0, _, _ = cup_centre(z0)
                o1, c1, Rc = cup_centre(z1)
                a = (D.point_velocity("hand", o1, z1, zd1) - D.point_velocity("hand", o0, z0, zd0)) / dta
                g_cup = Rc.T @ (g - a)
                self.lbm._s.g_lat = tuple(float(v) for v in g_cup * self.units.dt ** 2 / self.units.dx)
                n, T = self._advance_aligned(t0 + (k + 1) * dta)
                F = Rc @ np.asarray(self.lbm.wall_force, float)
                # the cup-frame lattice gives the force on its walls but no moment: the force is applied at the water's
                # centre of mass (exact for water at rest, whose wall force passes through it; the moment of the
                # sloshing about it, d L / dt, is left out)
                self._loads = [("hand", (T / dta) * F, c1 + Rc @ com_local, np.zeros(3))]
                P_mat = -float(F @ (o1 - o0))
            w_fl += time.perf_counter() - tw
            I_F += F * T
            T_sum += T
            n_lat += n
            self.dlog["P_arm"].append(-float(Q @ (z1 - z0)))   # work of the arm on the water with the force it felt
            self.dlog["P_mat"].append(P_mat)                    # work the water received with its own force
        o_e, _, R_e = cup_centre(D.robot.z)
        a_cup = (D.point_velocity("hand", o_e) - v_start) / s.dt
        D.end_control_step(q_target)
        self.substeps = n_lat
        self.last_wall = w_arm + w_fl
        self.force = I_F / T_sum
        self.accel = a_cup
        g_cup = R_e.T @ (g - a_cup) if not self.world else np.zeros(3)
        if not self.world:   # size of the rotational inertial forces the cup-frame lattice leaves out (as the kinematic run)
            w_end = D.robot.dyn.point_jacobian(D.robot.z, "hand", o_e)[1] @ D.robot.zd
            w, alpha = 0.5 * (w_start + w_end), (w_end - w_start) / s.dt
            r = 0.5 * float(np.linalg.norm(C.inner))
            wn = float(np.linalg.norm(w))
            v_rel = self.log["speed_p99"][-1] if self.log["speed_p99"] else 0.0
            self.neglected = max(self.neglected, float(np.linalg.norm(alpha)) * r + wn * wn * r + 2.0 * wn * v_rel)
        self.t = t1
        self.in_cup, self.in_basin = self._held()
        if not np.isfinite(self.force).all() or not np.isfinite(D.robot.z).all():
            self.failed = f"{self.phase} at t = {self.t:.2f} s: non-finite liquid force or arm state"
            self.message = self.failed
        if self.t >= self.t_end - 1e-9:
            self.phase = "done"
        self._record(g_cup)
        L = self.dlog
        L["t"].append(self.t)
        L["z"].append(D.robot.z.copy())
        L["zd"].append(D.robot.zd.copy())
        L["tau"].append(D.robot.tau.copy())
        L["tau_max"].append(np.abs(np.asarray(taus)).max(axis=0))
        from .arm import pose_error
        L["ee_err"].append(float(np.linalg.norm(pose_error(D.arm.fk(D.q), D.arm.fk(q_target))[:3])))
        L["a_cup"].append(a_cup.copy())
        L["F_mean"].append(self.force.copy())
        L["Q_load"].append(np.asarray(Q, float).copy())
        L["wall_arm"].append(w_arm)
        L["rate_hits"].append(int(D.hits["rate"].sum()) - (sum(L["rate_hits"]) if L["rate_hits"] else 0))
        L["wall_fluid"].append(w_fl)

    def _step_dynamic_floating(self) -> None:
        """One control step with the dynamic arm and the floating cup (Phase 3, cup-frame lattice): the arm and the cup
        advance together (Moreau-Jean, :class:`~src.grasp.dynamic_carry.FloatingCupCarrier`), the lattice follows the
        cup body's actual motion, the mean wall force of the water over each arm step acts on the cup body in the next
        arm step (at the water's centre of mass, as in the welded case)."""
        from .arm import pose_error

        s = self.settings
        C, D = self.container, self.robot
        t0, t1 = self.t, self.t + s.dt
        self.phase = next((name for T, name in self._phase_end if t1 <= T + 1e-9), "done")

        def plan(t):
            self.planner.track(*self.track(t))
            return self.planner.q.copy()

        q_target = D.targets(plan, t1)
        dta = D.arm_dt
        I_F, T_sum, n_lat, w_arm, w_fl = np.zeros(3), 0.0, 0, 0.0, 0.0
        taus = []
        g = np.array([0.0, 0.0, -G])
        c_in = np.array([0.0, 0.0, 0.5 * C.inner[2]])

        def centre(state):
            o, R = D.cup_pose(state)
            return o + R @ c_in, o, R

        st = D.cup.state()
        o_s, _, _ = centre(st)
        v_start, w_start = D.cup_point_velocity(o_s, st), st[3].copy()
        fill = np.asarray(self.lbm.fill_fraction, np.float64)
        X, Y, Z = np.meshgrid(*self.lbm.cell_centers(), indexing="ij")
        wsum = fill.sum()
        com_local = np.array([(fill * X).sum(), (fill * Y).sum(), (fill * Z).sum()]) / max(wsum, 1e-300)
        for k in range(D.n_sub):
            tw = time.perf_counter()
            F_used = self._cup_loads[0][0] if self._cup_loads else np.zeros(3)
            loads_used = list(self._cup_loads)
            (z0, zd0), (z1, zd1), Q, tau = D.step(D.reference(k, q_target), [], self._cup_loads)
            s0, s1 = D.cup_s0, D.cup_s1
            w_arm += time.perf_counter() - tw
            taus.append(tau)
            if self.world:   # world-frame lattice: the cup's plates are moving obstacles at the cup body's poses
                from .material_scene import rotvec

                tw = time.perf_counter()
                parts0 = C.world_parts(*D.cup_pose(s0))
                parts1 = C.world_parts(*D.cup_pose(s1))
                n_dt = max(1, int(round((t0 + (k + 1) * dta - self._t_fluid) / self.units.dt)))
                self._set_cup_obstacles(parts0, parts1, n_dt * self.units.dt)
                n, T = self._advance_aligned(t0 + (k + 1) * dta)
                F_i = np.asarray(self.lbm.obstacle_forces, float)
                T_i = np.asarray(self.lbm.obstacle_torques, float)
                f = T / dta
                self._cup_loads = [(f * F_i[j], parts1[j][1], f * T_i[j]) for j in range(len(parts1))]
                F = F_i.sum(axis=0)
                w_fl += time.perf_counter() - tw
                I_F += F * T
                T_sum += T
                n_lat += n
                self.dlog["P_arm"].append(-float(sum(Fj @ (parts1[j][1] - parts0[j][1]) + Tj @ rotvec(parts1[j][2] @ parts0[j][2].T)
                                                     for j, (Fj, _, Tj) in enumerate(loads_used))) if loads_used else 0.0)
                self.dlog["P_mat"].append(-float(sum(F_i[j] @ (parts1[j][1] - parts0[j][1]) + T_i[j] @ rotvec(parts1[j][2] @ parts0[j][2].T)
                                                     for j in range(len(parts1)))))
                continue
            tw = time.perf_counter()
            o0, c0, R0 = centre(s0)
            o1, c1, Rc = centre(s1)
            a = (D.cup_point_velocity(o1, s1) - D.cup_point_velocity(o0, s0)) / dta
            g_cup = Rc.T @ (g - a)
            self.lbm._s.g_lat = tuple(float(v) for v in g_cup * self.units.dt ** 2 / self.units.dx)
            n, T = self._advance_aligned(t0 + (k + 1) * dta)
            F = Rc @ np.asarray(self.lbm.wall_force, float)
            self.dlog.setdefault("a_lat", []).append(a.copy())        # the acceleration the lattice is given
            self.dlog.setdefault("F_step", []).append(F.copy())
            # the water's wall force on the cup body, at the water's centre of mass (as the welded case); with the
            # added mass m_A at p_A in the cup body, only the remainder F + m_A (a_A - g) is explicit
            self._cup_loads = [((T / dta) * F, c1 + Rc @ com_local, np.zeros(3))]
            if D.added is not None:
                (xa0, va0), (xa1, va1) = D.added_point(s0), D.added_point(s1)
                a_A = (va1 - va0) / dta
                if self._a_A is not None:     # the force the cup felt from the water over this step
                    F_used = F_used + D.added[0] * (self._a_A - a_A)
                self._a_A = a_A
                self._cup_loads.append((D.added[0] * (a_A - g), xa1, np.zeros(3)))
            w_fl += time.perf_counter() - tw
            I_F += F * T
            T_sum += T
            n_lat += n
            self.dlog["P_arm"].append(-float(F_used @ ((c1 + Rc @ com_local) - (c0 + R0 @ com_local))))
            self.dlog["P_mat"].append(-float(F @ (o1 - o0)))
        st = D.cup.state()
        o_e, _, R_e = centre(st)
        a_cup = (D.cup_point_velocity(o_e, st) - v_start) / s.dt
        D.end_control_step(q_target)
        self.substeps = n_lat
        self.last_wall = w_arm + w_fl
        self.force = I_F / T_sum
        self.accel = a_cup
        g_cup = R_e.T @ (g - a_cup) if not self.world else np.zeros(3)
        if not self.world:   # size of the rotational inertial forces the cup-frame lattice leaves out
            w_end = st[3]
            w, alpha = 0.5 * (w_start + w_end), (w_end - w_start) / s.dt
            r = 0.5 * float(np.linalg.norm(C.inner))
            wn = float(np.linalg.norm(w))
            v_rel = self.log["speed_p99"][-1] if self.log["speed_p99"] else 0.0
            self.neglected = max(self.neglected, float(np.linalg.norm(alpha)) * r + wn * wn * r + 2.0 * wn * v_rel)
        self.t = t1
        self.in_cup, self.in_basin = self._held()
        if not np.isfinite(self.force).all() or not np.isfinite(D.robot.z).all():
            self.failed = f"{self.phase} at t = {self.t:.2f} s: non-finite liquid force or arm state"
            self.message = self.failed
        if self.t >= self.t_end - 1e-9:
            self.phase = "done"
        self._record(g_cup)
        L = self.dlog
        L["t"].append(self.t)
        L["z"].append(D.robot.z.copy())
        L["zd"].append(D.robot.zd.copy())
        L["tau"].append(D.robot.tau.copy())
        L["tau_max"].append(np.abs(np.asarray(taus)).max(axis=0))
        L["ee_err"].append(float(np.linalg.norm(pose_error(D.arm.fk(D.q), D.arm.fk(q_target))[:3])))
        L["a_cup"].append(a_cup.copy())
        L["F_mean"].append(self.force.copy())
        L["Q_load"].append(np.zeros(8))
        L["wall_arm"].append(w_arm)
        L["rate_hits"].append(int(D.hits["rate"].sum()) - (sum(L["rate_hits"]) if L["rate_hits"] else 0))
        L["wall_fluid"].append(w_fl)

    def _record(self, g_cup) -> None:
        L = self.log
        rep = self.lbm.mass_report()
        L["t"].append(self.t)
        L["phase"].append(self.phase)
        L["pad_z"].append(float(self.robot.mid_frame()[0][2]))
        L["tilt_deg"].append(self.tilt_deg())
        L["F_water"].append(self.force.copy())
        L["accel"].append(self.accel.copy())
        L["g_cup"].append(np.asarray(g_cup, float) * np.ones(3))
        L["mass_rel"].append(self.mass_change())
        L["in_cup"].append(self.in_cup)
        L["in_basin"].append(self.in_basin)
        L["pool"].append(rep["pool_pending"])
        L["droplets"].append(rep["droplets"])
        L["neglected_accel"].append(self.neglected)
        L["rim"].append(self.rim_contact)
        L["substeps"].append(int(self.substeps))
        L["wall_s"].append(float(self.last_wall))
        L["coarse_cells"].append(self.lbm.coarse_cells)
        v = np.linalg.norm(self.lbm.velocity, axis=-1)
        bulk = v[(self.lbm.flags & FLUID) > 0]
        L["speed_p99"].append(float(np.percentile(bulk, 99)) if bulk.size else 0.0)
        L["speed_max"].append(float(v.max()))
        if self.stir:
            L["surface_dh"].append(self.surface_dh)

    def run(self, t_max: float = 60.0, callback=None) -> dict:
        while not self.done and self.t < t_max:
            self.step()
            if callback is not None:
                callback(self)
        return self.arrays()

    def arrays(self) -> dict:
        return {k: (list(v) if k == "phase" else np.asarray(v)) for k, v in self.log.items()}

    # ------------------------------------------------------------ drawing
    #: droplets kept per saved state (the engine caps them well below this)
    MAX_DROPLETS = 4096

    def state(self) -> dict:
        """Everything ``build_frame`` draws with ``color="water"``, as arrays (the video pipeline saves one per frame)."""
        lbm = self.lbm
        d = lbm.droplets
        n = min(len(d["mass"]), self.MAX_DROPLETS)
        pos, mass = np.zeros((self.MAX_DROPLETS, 3), np.float32), np.zeros(self.MAX_DROPLETS, np.float32)
        if n:
            pos[:n], mass[:n] = np.asarray(d["position"], np.float32)[:n], np.asarray(d["mass"], np.float32)[:n]
        flags = np.asarray(lbm.flags)
        return {"fill": np.array(lbm.fill_fraction, np.float32), "solid": ((flags & (SOLID | MOVING)) > 0).astype(np.uint8),
                "q": self.robot.q.copy(), "finger_joint": np.float32(self.finger_joint), "cup_pad": np.concatenate(
                    [self.robot.mid_frame()[0], self.robot.mid_frame()[1].ravel()]).astype(np.float64),
                "force": np.asarray(self.force, np.float32), "n_drop": np.int32(n), "drop_pos": pos, "drop_mass": mass,
                **({"cup_pose": np.concatenate([self.robot.cup_pose()[0], self.robot.cup_pose()[1].ravel()])}
                   if getattr(self.robot, "floating", False) else {})}

    def build_frame(self, *, arrows: bool | None = None, speed_max: float | None = None, color: str | None = None,
                    state: dict | None = None):
        """:class:`~src.rendering.scene_renderer.PandaFrame` of the current state: the water surface
        (marching cubes of the fill fraction, refined for drawing only: walls take the fill of the
        water touching them, one ``[1 2 1] / 4`` smoothing pass, 2x quadratic B-spline upsampling),
        drawn as clear water (``color="water"``, default) or coloured by the liquid speed in figure
        styles (``color="speed"``: world speed in the world frame, speed relative to the cup in the cup
        frame), droplets in flight (small water spheres), the glass cup (and basin), and an arrow of
        the water's force on the cup (red, 5 cm per N, from a point next to the gripper, outside the
        cup beyond the finger; figure styles). ``arrows`` / ``color`` default to the sim's
        :attr:`force_arrow` / :attr:`color`. Copies only, safe to hand to another thread. ``state``: a saved
        :meth:`state` instead of the current one (clear water only; the lattice is not touched)."""
        from ..rendering.iso_surface import WATER_CLEAR_RGB, WATER_RGB, FluidSurface, smooth121
        from ..rendering.particles import ParticleSet
        from ..rendering.scene_renderer import PandaFrame
        from .material_scene import glass_boxes

        arrows = self.force_arrow if arrows is None else arrows
        color = self.color if color is None else color
        if color not in ("water", "speed"):
            raise ValueError(f"color must be 'water' or 'speed', got {color!r}")
        if state is not None and color != "water":
            raise ValueError("a saved state draws clear water only")
        C = self.container
        vmax = speed_max if speed_max is not None else (0.5 if self.world else 0.25)
        if state is None:
            if getattr(self.robot, "floating", False):   # Phase 3: the floating cup at its own simulated pose
                c, R = self.robot.cup_pose()
            else:
                c, R = C.pose_from_pads(*self.robot.mid_frame())
            q, fj, force = self.robot.q.copy(), self.finger_joint, self.force
        elif "cup_pose" in state:
            cp = np.asarray(state["cup_pose"], float)
            c, R = cp[:3], cp[3:].reshape(3, 3)
            q, fj, force = np.asarray(state["q"], float), float(state["finger_joint"]), np.asarray(state["force"], float)
        else:
            cp = np.asarray(state["cup_pad"], float)
            c, R = C.pose_from_pads(cp[:3], cp[3:].reshape(3, 3))
            q, fj, force = np.asarray(state["q"], float), float(state["finger_joint"]), np.asarray(state["force"], float)
        lbm = self.lbm
        origin = lbm.lo + 0.5 * lbm.dx
        if state is None:
            fill = np.array(lbm.fill_fraction, np.float32)
            flags = np.asarray(lbm.flags)
            solid = (flags & (SOLID | MOVING)) > 0
        else:
            fill, solid = np.asarray(state["fill"], np.float32), np.asarray(state["solid"]) > 0
        speed_s = None
        if color == "speed":
            # the speed of the liquid cells around each point (interface cells carry spurious speeds)
            liquid = ((flags & FLUID) > 0).astype(np.float32)
            speed = np.linalg.norm(lbm.velocity, axis=-1).astype(np.float32) * liquid
            speed_s = smooth121(speed) / np.maximum(smooth121(liquid), 1e-6)
        water = FluidSurface(fill, origin=origin, spacing=lbm.dx, speed=speed_s, speed_max=vmax, solid=solid,
                             smooth=1, upsample=2, look="tint" if color == "speed" else "water",
                             rgb=WATER_RGB if color == "speed" else WATER_CLEAR_RGB,
                             pose=None if self.world else (R, c), specular=1.0, shininess=90.0, name="Water")
        water._fill_volume = float(fill.sum(dtype=np.float64)) * lbm.dx ** 3
        water.surface()  # marching cubes here (the stepper thread of the live window), not in the window's draw
        water.absorption_field()
        fluids = [water, glass_boxes([(cc, RR, hh) for _, cc, RR, hh in C.world_parts(c, R)], name="Cup")]
        if self.basin_parts:
            fluids.append(glass_boxes([(cc, np.eye(3), hh) for cc, hh in self.basin_parts], name="Basin"))
        particles = []
        if self.world:
            if state is None:
                d = lbm.droplets
                dm, dp = d["mass"], np.asarray(d["position"], np.float32)
            else:
                n = int(state["n_drop"])
                dm, dp = np.asarray(state["drop_mass"])[:n], np.asarray(state["drop_pos"])[:n]
            if len(dm):
                r = np.cbrt(3.0 * dm / (4.0 * np.pi * self.units.rho)).astype(np.float32)
                particles.append(ParticleSet(dp, radius=r, rgb=WATER_CLEAR_RGB,
                                             specular=1.0, shininess=180.0, cast_shadows=False, name="Droplets"))
        arr = []
        if arrows and np.linalg.norm(force) > 0.05:  # at least 2.5 mm long
            # next to the gripper, outside the cup: beyond the finger on the cup's -y side (the side away
            # from the basin when upright), at the cup's mid height; it moves with the gripper
            o = c + R @ np.array([0.0, -(0.5 * C.inner[1] + C.wall + 0.035), 0.5 * C.inner[2]])
            arr.append((o, 0.05 * force, (0.85, 0.10, 0.10, 1.0), 0.0012))
        return PandaFrame(q_arm=q, nodes_left=np.zeros((0, 3)), nodes_right=np.zeros((0, 3)),
                          umag_left=np.zeros(0), umag_right=np.zeros(0), object_center=np.zeros(3),
                          object_R=np.eye(3), object_size=np.full(3, 0.01), finger_opening=fj,
                          draw_object=False, particles=particles, fluids=fluids, arrows=arr)

    def describe(self) -> dict:
        s = self.settings
        u = self.units
        model = "free-surface LBM, D3Q19 TRT + Smagorinsky LES, " + (
            "world frame, moving cup" if self.world else "in the cup frame")
        out = {"model": model, "backend": self.lbm.backend, "backend_label": self.lbm.backend_label, "frame": s.frame,
               "liquid": "water", "nu": u.nu, "density": u.rho, "dx": u.dx,
               "dt_lattice": u.dt, "tau": u.tau, "mach_of_u_char": u.mach, "u_char": self.u_char,
               "cells": list(self.lbm.shape), "mass": self.mass, "volume": self.volume0, "fill_height": s.fill_height,
               "cup_inner": list(s.cup_inner), "cup_wall": self.container.wall, "shake_amp": s.shake_amp,
               "shake_period": s.shake_period}
        if self.stir:
            out.update({"scene": "stir", "swirl_radius": s.swirl_radius, "swirl_period": s.swirl_period,
                        "swirl_cycles": s.swirl_cycles, "still_s": s.still_s})
        elif self.world:
            out.update({"basin_inner": list(s.basin_inner), "pour_angle_deg": s.pour_angle_deg})
        else:
            out.update({"tilt_deg": s.tilt_deg})
        if self.dynamic:
            out.update({"arm": "dynamic", "arm_dt": s.arm_dt, "cup_payload": self.robot.payload, "retimed": self.retimed})
        return out
