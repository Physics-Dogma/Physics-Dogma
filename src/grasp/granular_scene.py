"""Rigid Panda with sand or gravel (native MLS-MPM, :mod:`src.mpm`): pouring from a held cup, or grabbing with the fingers.

Granular material (Drucker-Prager sand of :mod:`src.mpm.materials`) seeded with one particle at a
random point of each sub-cell (stratified sampling, no lattice pattern); the table is the floor of the
MPM domain. Two scenes:

* ``pour`` (default): the Panda holds a cup of sand (a rigid open box clamped between its pads on the
  side walls), lifts it off the table, moves it aside, tilts it quickly to just before the sand reaches
  the rim and then slowly at a constant rate (``pour_s``) about an axis turned 40 degrees from the
  finger axis (``pour_axis_deg``), so that a corner of the rim is lowest: the top layer avalanches to
  that corner and falls in a narrow stream that builds a conical heap on the table at the angle of
  repose; at the end the cup is turned further (``pour_angle_deg``) to empty it. The force of the material on
  the cup is the load the gripper carries (vertical: the weight of the sand still in the cup plus
  inertia), read every control step; it falls as the cup empties.
* ``grab``: a cone-shaped pile on the table (a little flatter than the angle of repose); the fingers
  point down into it with the jaws open, close until the mean pad force
  reaches ``grip_force`` (or the jaws reach ``gap_min``) and lift. Dry sand between two flat pads is
  not confined across the finger width or below the tips: it is mostly pushed aside while the jaws
  close and the rest flows off when they lift (cohesionless material cannot be picked up this way;
  ``cohesion > 0`` in the material makes moist, clumping sand).

Coupling: every rigid body is a kinematic oriented box (:class:`~src.native.boxes.OrientedBox`): each
finger link is two boxes (fingertip with the pad, finger body;
:func:`~src.grasp.material_scene.finger_boxes`), the cup is five plates (two grid cells thick, so the
grid sees them as walls). They are set every control
step from the arm's forward kinematics with the twist that carries them to their next pose (the
engine advances them within the step, with CFL sub-steps); Coulomb friction between boxes and
material, contact only when approaching (``"separate"``). The force a box exerts on the material is
measured from the grid momentum change at the nodes it touches, as the mean over the control step;
the reaction (material on the body) is its negative.

Resolution and speed (:data:`DEFAULT_DX` by backend, :data:`E_SCALE`): the explicit MPM time step is
limited by the elastic wave speed ``sqrt(E / rho)`` and the grid spacing. On an NVIDIA GPU (Warp) the
example runs a 2 mm grid (gravel 2.5 mm), on the CPU (and Taichi) a 4 mm grid (gravel 5 mm); 8
particles per cell in both. The Young's modulus is 7 times below the preset (the friction angle, which
sets the flow and the angle of repose, is unchanged, and the elastic strain under the pile's own weight
stays below 1 %): the poured pile is the same as with the preset modulus (``scripts/mpm_lbm/validate_mpm_repose.py``
sweep: within 1.5 degrees on 1.5 to 4 mm grids; heap of this scene on Warp: height 21.6 vs 21.4 mm,
local flank slope 35.2 vs 35.8 degrees) at 2.9 times the speed.

Drawing: each MPM particle stands for many grains; by default (``grains=True``) it is drawn as
several small grains with random offsets, sizes and colours
(:class:`~src.rendering.particles.GrainUpsampler`, display only).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .material_scene import Container, Key, PoseTrack, ScriptedPanda, finger_boxes, rigid_twist, rot_axis, top_down_rotation

#: Young's modulus of the example / preset (time step, see the module docstring)
E_SCALE = 1.0 / 7.0
#: default grid spacing [m] by backend and material
DEFAULT_DX = {"warp": {"sand": 2e-3, "gravel": 2.5e-3},
              "taichi": {"sand": 4e-3, "gravel": 5e-3},
              "cpu": {"sand": 4e-3, "gravel": 5e-3}}
SCENES = ("pour", "grab")


#: cup orientation at rest: its x (forward, where the fingers point) along world +y, its y (the jaw
#: axis) along world -x, as the grasp of the FEM examples (fingers along +y, jaw axis along -x)
CUP_R0 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def rot_y(a: float) -> np.ndarray:
    """Rotation about world ``y``; ``a > 0`` tips the top of a container towards ``+x``."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


@dataclass
class GranularSettings:
    scene: str = "pour"
    material: str = "sand"
    E: float | None = None              # [Pa] default: preset × E_SCALE
    cohesion: float | None = None       # [Pa] default: the preset's (dry: 0)
    dx: float | None = None             # [m] MPM grid spacing (default DEFAULT_DX[backend])
    ppc: int = 2                        # particles per cell along each axis
    pile_center: tuple = (0.50, 0.0)    # on the table (z = 0)
    pile_radius: float = 0.05           # [m]
    pile_slope: float = 0.85            # pile height = slope × radius × tan(friction angle)
    mu: float = 0.5                     # friction of the cup and the fingers on the material
    dt: float = 0.01                    # [s] control step
    idle_s: float = 0.2                 # [s] the pile at rest before the arm moves
    threads: int | None = None          # OpenMP threads of the CPU engine (None: keep)
    backend: str | None = None          # "auto" / "warp" / "taichi" / "cpu" (None: $SIM_BACKEND or auto)
    seed: int = 0
    grains: bool = True                 # draw several small grains per MPM particle (display only)
    integrator: str = "explicit"        # MPM time integrator: "explicit" or "implicit" (Warp only)
    implicit_options: dict | None = None  # options of the implicit solver (MPMSimulation.set_integrator)
    cfl: float = 0.3                    # CFL number of the MPM time step
    max_dt: float = 1e-3                # [s] upper bound of the MPM time step
    arm: str = "kinematic"              # "dynamic" (pour scene): our own Panda dynamics, the cup a rigid body in the
                                        # hand, two-way coupled to the sand (src/grasp/dynamic_carry.py)
    arm_dt: float = 1e-3                # [s] arm step (dynamic arm); the MPM is advanced over each arm step
    cup: str = "welded"                 # dynamic arm, Phase 3: "floating": the cup a free rigid body held by the pads
                                        # through friction (src/grasp/dynamic_carry.py)
    grip_force: float = 30.0            # [N] per finger, floating cup
    rigid_contact: bool = False         # dynamic arm, welded cup: joint limits and self-collision (Moreau-Jean)
    grasp_pitch_deg: float = 0.0        # the side grasp turned about the jaw axis (Container.pitch_deg); 0: unchanged
    grip_height: float | None = None    # [m] pad centre above the cup's inner floor (None: half the inner height)
    arm_table: bool | None = None       # dynamic arm with contact: arm-table contact (None: on iff grasp_pitch_deg > 0)
    ctrl_contents: bool = False         # dynamic arm: the controller's load model holds the contents (setLoad of the
                                        # filled cup; without it the arm sags under the contents' weight)
    retime: bool = True                 # dynamic arm: slow down script segments that ask for more than 80 % of a
                                        # joint's velocity limit (the kinematic script is unchanged)
    # pour scene
    cup_xy: tuple = (0.42, 0.0)         # cup on the table at the start (centre of its floor)
    cup_inner: tuple = (0.048, 0.044, 0.048)  # [m] inner size (x forward = world y, y across = world x, z)
    cup_wall: float | None = None       # [m] plate thickness (default 2 dx)
    fill_height: float = 0.026          # [m] sand in the cup at the start
    carry_height: float = 0.075         # [m] cup floor above the table before tipping
    move_dx: float = 0.03               # [m] the cup moves this far forward after the lift
    tilt_deg: float = 60.0              # quick tilt to this angle first (the sand stays in the cup)
    tilt_s: float = 1.0                 # [s]
    pour_end_deg: float = 125.0         # then a slow tilt at a constant rate to this angle: the pour
    pour_s: float = 4.5                 # [s] slow tilt
    pour_angle_deg: float = 145.0       # final tipping angle (the cup is emptied)
    pour_axis_deg: float = -40.0        # tipping axis: world y turned by this angle about z; 0: the finger
                                        # axis (the sand pours over a whole side wall as a wide curtain),
                                        # -40 (default): the front corner of that wall is lowest and the sand
                                        # leaves there in a narrow stream
    empty_s: float = 1.2                # [s] turn to the final angle and hold
    # grab scene
    gap_open: float = 0.06              # [m] pad gap while approaching
    gap_min: float = 0.004              # [m] jaws never close further
    grip_force: float = 2.0             # [N] target mean normal force per pad
    close_speed: float = 0.02           # [m/s]
    creep_speed: float = 0.003          # [m/s] re-closing while lifting
    tip_clearance: float = 0.006        # [m] fingertips above the table at the bottom of the approach
    settle_s: float = 0.15              # [s] at the grip force before lifting
    lift_height: float = 0.06           # [m]


class GranularSim:
    """Panda + MPM pile (see the module docstring). ``step()`` advances one control step of ``dt``."""

    def __init__(self, settings: GranularSettings | None = None) -> None:
        from ..mpm import PRESETS, BoxCollider, MPMSimulation

        self.settings = s = settings or GranularSettings()
        if s.scene not in SCENES:
            raise ValueError(f"scene must be one of {SCENES}")
        self._Box = BoxCollider
        from ..native import backends

        self.preset = preset = PRESETS[s.material]
        bk = backends.select_backend(s.backend, "mpm")
        self.E = float(s.E) if s.E is not None else preset.E * E_SCALE
        kw = {"E": self.E}
        if s.cohesion is not None:
            kw["cohesion"] = float(s.cohesion)
        self.material = preset.with_(**kw)
        self.dx = float(s.dx) if s.dx is not None else DEFAULT_DX.get(bk, DEFAULT_DX["cpu"])[s.material]
        X0, Y0 = s.pile_center
        self.pile_height = s.pile_slope * s.pile_radius * np.tan(np.radians(self.material.friction_angle))
        if s.scene == "pour":
            cx, cy = s.cup_xy
            # room for the heap (about 9 cm across) where the sand lands, beside the cup's start
            lo = (cx - 0.10, cy - 0.07)
            hi = (cx + s.move_dx + 0.07, cy + 0.10)
        else:
            lo, hi = (X0 - 0.075, Y0 - 0.075), (X0 + 0.075, Y0 + 0.075)
        # floor half a cell below the table: the material rests about half a cell inside a wall
        self.mpm = MPMSimulation((lo[0], lo[1], -0.5 * self.dx), (hi[0], hi[1], 0.18 if s.scene == "pour" else 0.14), self.dx,
                                 num_threads=s.threads, wall_friction=0.5, backend=bk, cfl=s.cfl, max_dt=s.max_dt,
                                 integrator=s.integrator, implicit_options=s.implicit_options)
        mid = self.mpm.add_material(self.material)
        self.spacing = self.dx / s.ppc
        if s.scene == "pour":
            self._seed_cup(mid)
        else:
            self._seed_pile(mid)
        self.mass = self.mpm.total_mass()
        self.n_particles = self.mpm.num_particles
        rng = np.random.default_rng(s.seed + 1)
        jit = rng.uniform(0.8, 1.15, self.n_particles) if s.material == "gravel" else np.ones(self.n_particles)
        self.radii = (0.55 * self.spacing * jit).astype(np.float32)  # one bead per particle (grains=False)
        self.grains = None
        if s.grains:
            from ..rendering.particles import GrainUpsampler

            self.grains = GrainUpsampler(self.n_particles, self.spacing, s.material, seed=s.seed + 2)
        self.t = 0.0
        self.message = ""
        self.failed = None
        self.substeps = 0
        self.pad = 1.0 * self.dx  # [m] collider padding of the cup plates: material rests at their drawn faces
        self.last_wall = 0.0
        self._dur_scale = {}
        self.retimed = {}
        # dynamic arm: C2 time profiles of the script (zero acceleration at the segment ends), so the reference has no
        # acceleration or speed jumps the torque-rate limit would have to clip; the kinematic script is unchanged
        self._ease_map = {"smooth": "smooth5", "linear": "linear_blend"} if s.arm == "dynamic" else {}
        if s.scene == "pour":
            self._setup_pour()
        else:
            self._setup_grab()
        self.forces = np.zeros((self.n_boxes, 3))  # force of each box on the material [N]
        self.dynamic = s.arm == "dynamic"
        if self.dynamic:   # the planner keeps the scripted IK; the robot is the dynamic arm carrying the cup
            if s.scene != "pour":
                raise ValueError("the dynamic arm is coupled in the pour scene (the grab scene needs the hand's grasp)")
            from .dynamic_carry import DynamicCarrier, retime_track

            if s.retime:   # stretch segments whose planned joint speeds exceed the Panda's limits
                self.retimed = retime_track(self, fixed=("idle", "lift", "pour"), rebuild=self._setup_pour)
            self.planner = self.robot
            C = self.container
            contents = None
            if s.ctrl_contents:   # the sand block in the cup at the start: its mass at its centre (cup frame)
                X = self.mpm.positions
                c0, R0 = C.pose_from_pads(*self.planner.mid_frame())
                inside = C.inside((X - c0) @ R0, open_top=0.01)
                mm = self.mpm.masses[inside]
                contents = (float(mm.sum()), ((X[inside] - c0) @ R0 * mm[:, None]).sum(axis=0) / mm.sum())
            arm_table = s.arm_table if s.arm_table is not None else s.grasp_pitch_deg > 0.0
            if s.cup == "floating":   # Phase 3: the cup a free rigid body held by friction
                from .dynamic_carry import FloatingCupCarrier

                # arm-table contact off for the default grasp (the wrist is below the table), on for the pitched /
                # high grasp (grasp_pitch_deg, grip_height)
                self.robot = FloatingCupCarrier(self.planner, C, arm_dt=s.arm_dt, control_dt=s.dt,
                                                grip_force=s.grip_force, arm_table=arm_table, contents=contents)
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
            self.dlog = {k: [] for k in ("t", "z", "zd", "tau", "tau_max", "ee_err", "P_arm", "P_mat", "a_cup",
                                         "F_cup", "Q_load", "rate_hits", "wall_arm", "wall_mpm")}
        elif s.arm != "kinematic":
            raise ValueError("arm must be 'kinematic' or 'dynamic'")
        self.log = {k: [] for k in ("t", "phase", "gap", "pad_z", "F_left", "F_right", "grip_left", "grip_right",
                                    "F_cup", "load", "held_mass", "substeps", "wall_s", "kinetic")}
        self._record()

    # ------------------------------------------------------------ setup
    def _seed_pile(self, mid: int) -> None:
        s = self.settings
        hs = self.spacing
        R, H = s.pile_radius, self.pile_height
        g = np.arange(-R + 0.5 * hs, R, hs)
        z = np.arange(0.5 * hs, H, hs)
        X, Y, Z = np.meshgrid(g, g, z, indexing="ij")
        P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
        P += np.random.default_rng(s.seed).uniform(-0.5, 0.5, P.shape) * hs  # anywhere in its sub-cell
        P = P[np.hypot(P[:, 0], P[:, 1]) <= R * (1.0 - P[:, 2] / H)]
        P[:, 2] = np.maximum(P[:, 2], 0.25 * hs)
        P[:, :2] += np.asarray(s.pile_center, float)
        self.mpm.add_particles(P, mid, volumes=hs ** 3)

    def _cup(self) -> Container:
        s = self.settings
        t = s.cup_wall if s.cup_wall is not None else 2.0 * self.dx
        # side grasp: the fingers reach in from behind the back wall and clamp the side walls at mid height
        return Container(inner=s.cup_inner, wall=t, front=True, grip=(0.004, 0.5 * s.cup_inner[2] if s.grip_height is None else s.grip_height),
                         grasp="side", pitch_deg=s.grasp_pitch_deg)

    def _seed_cup(self, mid: int) -> None:
        """Sand block in the cup at its start pose (on the table), half a cell clear of the plates."""
        s = self.settings
        C = self._cup()
        cx, cy = s.cup_xy
        ly, lx, _ = C.inner  # the cup's x (forward) is world y (CUP_R0)
        m = 0.5 * self.dx
        z0 = C.wall
        self.mpm.add_block((cx - 0.5 * lx + m, cy - 0.5 * ly + m, z0 + m),
                           (cx + 0.5 * lx - m, cy + 0.5 * ly - m, z0 + s.fill_height), mid,
                           ppc=s.ppc, jitter=1.0, seed=s.seed)
        self.pile_height = float(s.fill_height)

    def _setup_pour(self) -> None:
        s = self.settings
        self.container = C = self._cup()
        cx, cy = s.cup_xy
        z_rest = C.wall + 1e-4                       # floor plate on the table
        z_up = s.carry_height + C.wall
        x1 = cx + s.move_dx
        # tip about the finger axis through the pads (a turn of the last joint, which has the range
        # for it in this direction): the top goes towards -x, the sand lands where the cup stood
        g = C.grip_point()
        c_up = np.array([x1, cy, z_up])

        b = np.radians(s.pour_axis_deg)
        axis = np.array([-np.sin(b), np.cos(b), 0.0])  # world y turned by b about z

        def tipped(deg):
            Rt = rot_axis(axis, -np.radians(deg))  # the top of the cup goes towards -x
            return c_up + CUP_R0 @ g - Rt @ CUP_R0 @ g, Rt

        # (phase, duration, cup centre, tipping angle, time profile of the segment)
        I = np.eye(3)
        keys = [("idle", 0.0, np.array([cx, cy, z_rest]), I, "smooth"),
                ("idle", s.idle_s, np.array([cx, cy, z_rest]), I, "smooth"),
                ("lift", 0.9, np.array([cx, cy, z_up]), I, "smooth"),
                ("move", 0.7, c_up, I, "smooth"),
                ("tilt", s.tilt_s, *tipped(s.tilt_deg), "smooth"),
                ("pour", s.pour_s, *tipped(s.pour_end_deg), "linear"),   # constant tilting rate
                ("empty", s.empty_s, *tipped(s.pour_angle_deg), "smooth"),
                ("return", 1.0, c_up, I, "smooth"),
                ("settle", 0.5, c_up, I, "smooth")]
        T, track, self._phase_end = 0.0, [], []
        for name, dur, c, Rt, ease in keys:
            T += dur * self._dur_scale.get(len(track), 1.0)   # retiming (--arm dynamic only)
            p, Rg = C.pad_pose(c, Rt @ CUP_R0)
            track.append(Key(T, p, Rg, self._ease_map.get(ease, ease)))
            self._phase_end.append((T, name))
        self.track = PoseTrack(track)
        self.t_end = T
        p0, R0 = self.track(0.0)
        self.robot = ScriptedPanda(p0, R0, gap=C.outer_width)
        self.phase = "idle"
        self.n_boxes = len(C.parts()) + 4

    def _setup_grab(self) -> None:
        s = self.settings
        X0, Y0 = s.pile_center
        self.container = None
        self.R = top_down_rotation()
        self.tip_offset = 0.0095  # fingertip beyond the pad centre along the fingers [m]
        self.p_start = np.array([X0, Y0, self.pile_height + 0.025 + self.tip_offset])
        self.p_bottom = np.array([X0, Y0, s.tip_clearance + self.tip_offset])
        self.p_top = self.p_bottom + np.array([0.0, 0.0, s.lift_height])
        self.robot = ScriptedPanda(self.p_start, self.R, gap=s.gap_open)
        self.phase = "idle" if s.idle_s > 0 else "approach"
        self._phase_t0 = 0.0
        self.settle_t = 0.0
        self.closing_stopped = False
        self.n_boxes = 4
        self.t_end = None

    # ------------------------------------------------------------ queries
    @property
    def dt(self) -> float:
        return self.settings.dt

    @property
    def q(self) -> np.ndarray:
        return self.robot.q

    @property
    def gap(self) -> float:
        return self.robot.gap

    @property
    def finger_joint(self) -> float:
        return self.robot.finger_joint

    @property
    def done(self) -> bool:
        return self.failed is not None or self.phase == "done"

    def expected_end(self) -> float:
        s = self.settings
        if self.t_end is not None:
            return self.t_end
        return s.idle_s + 1.0 + (s.gap_open - 0.02) / s.close_speed + s.settle_s + 1.2 + 1.0

    def container_pose(self, q=None) -> tuple[np.ndarray, np.ndarray]:
        if getattr(self.robot, "floating", False) and q is None:   # Phase 3: the floating cup's own pose
            return self.robot.cup_pose()
        p, Rg = self.robot.mid_frame(q)
        return self.container.pose_from_pads(p, Rg)

    def boxes(self, q=None, gap=None) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
        """``(name, centre, R, half)`` of every collider: the cup plates (pour scene), then the finger boxes."""
        out = []
        if self.container is not None:
            out += self.container.world_parts(*self.container_pose(q))
        return out + finger_boxes(self.robot.finger_frames(q, gap))

    @property
    def _k_fingers(self) -> int:
        return self.n_boxes - 4

    def finger_forces(self) -> tuple[np.ndarray, np.ndarray]:
        """Force of the left and right finger (two boxes each) on the material [N]."""
        k = self._k_fingers
        return self.forces[k:k + 2].sum(0), self.forces[k + 2:k + 4].sum(0)

    def grip(self) -> tuple[float, float]:
        """Normal force of each finger on the material along its pad normal [N] (left, right)."""
        n = self.robot.pad_normals()
        Fl, Fr = self.finger_forces()
        return float(Fl @ n["left"]), float(Fr @ n["right"])

    def grip_force(self) -> float:
        a, b = self.grip()
        return 0.5 * (a + b)

    def cup_force(self) -> np.ndarray:
        """Force of the material on the cup [N] (zero in the grab scene)."""
        return -self.forces[:self._k_fingers].sum(0)

    def load(self) -> float:
        """Vertical load the gripper carries from the material [N]: the downward force of the material on
        the cup and the fingers (its weight, plus inertia; negative when the bodies push it down)."""
        return float(self.forces[:, 2].sum())

    def held_mask(self) -> np.ndarray:
        """Pour: particles in the cup (inner volume, up to 1 cm above the rim). Grab:
        particles between and on the fingers (box spanned by the two finger links in the grasp frame,
        from the finger base to 4 mm beyond the tips, 4 mm margin around the fingers)."""
        X = self.mpm.positions
        if self.container is not None:
            c, R = self.container_pose()
            return self.container.inside((X - c) @ R, open_top=0.01)
        p, R = self.robot.mid_frame()
        L = (X - p) @ R
        m = 0.004
        return ((L[:, 0] > -0.045 - m) & (L[:, 0] < self.tip_offset + m)
                & (np.abs(L[:, 1]) < 0.5 * self.gap + 0.0145 + m) & (np.abs(L[:, 2]) < 0.0105 + m))

    def held_mass(self) -> float:
        return float(self.mpm.masses[self.held_mask()].sum())

    def success(self) -> bool:
        if self.failed is not None or self.phase != "done":
            return False
        if self.container is not None:  # most of the sand poured out of the cup
            return self.log["held_mass"][-1] < 0.2 * self.mass
        return True

    # ------------------------------------------------------------ motion
    def _target_track(self) -> tuple[np.ndarray, np.ndarray, float]:
        t1 = self.t + self.settings.dt
        self.phase = next((name for T, name in self._phase_end if t1 <= T + 1e-9), "done")
        p, R = self.track(t1)
        return p, R, self.robot.gap

    def _next(self, phase: str) -> None:
        self.phase = phase
        self._phase_t0 = self.t + self.settings.dt

    def _target_grab(self) -> tuple[np.ndarray, np.ndarray, float]:
        s = self.settings
        tau = self.t - self._phase_t0
        gap = self.robot.gap
        if self.phase == "idle":
            if tau >= s.idle_s - 1e-9:
                self._next("approach")
            return self.p_start, self.R, gap
        if self.phase == "approach":
            x = min(tau / 1.0, 1.0)
            if x >= 1.0 - 1e-9:
                self._next("squeeze")
            w = x * x * (3 - 2 * x)
            return self.p_start + w * (self.p_bottom - self.p_start), self.R, gap
        if self.phase == "squeeze":
            F = self.grip_force()
            if F >= s.grip_force or self.closing_stopped:
                self.closing_stopped = True
                self.settle_t += s.dt
                if self.settle_t >= s.settle_s:
                    self._next("lift")
            else:
                gap = max(s.gap_min, gap - s.close_speed * s.dt)
                if gap <= s.gap_min + 1e-12:
                    self.closing_stopped = True
                    self.message = f"jaws closed to {1e3 * s.gap_min:.0f} mm at a grip force of {F:.2f} N"
            return self.p_bottom, self.R, gap
        if self.phase in ("lift", "hold"):
            if self.grip_force() < 0.8 * s.grip_force:
                gap = max(s.gap_min, gap - s.creep_speed * s.dt)
            if self.phase == "lift":
                x = min(tau / 1.2, 1.0)
                if x >= 1.0 - 1e-9:
                    self._next("hold")
                w = x * x * (3 - 2 * x)
                return self.p_bottom + w * (self.p_top - self.p_bottom), self.R, gap
            if tau >= 1.0 - 1e-9:
                self._next("done")
            return self.p_top, self.R, gap
        return self.robot.mid_frame()[0], self.R, gap

    # ------------------------------------------------------------ step
    def step(self) -> None:
        if self.done:
            return
        if self.dynamic:
            return self._step_dynamic()
        s = self.settings
        q0, gap0 = self.robot.q.copy(), self.robot.gap
        p1, R1, gap1 = self._target_track() if self.container is not None else self._target_grab()
        self.robot.track(p1, R1)
        self.robot.gap = gap1
        cols = []
        for (name, c0, R0, h), (_, c1, Rr1, _) in zip(self.boxes(q0, gap0), self.boxes()):
            v, w = rigid_twist(c0, R0, c1, Rr1, s.dt)
            cols.append(self._Box(center=c0, rotation=R0, half_extents=h, velocity=v, omega=w, friction=s.mu,
                                  mode="separate", padding=self.pad if not name.startswith(("left_", "right_")) else 0.0))
        t0 = time.perf_counter()
        self.mpm.set_colliders(cols)
        self.substeps = self.mpm.advance(s.dt)
        self.forces = np.asarray(self.mpm.collider_forces, float).copy()
        self.last_wall = time.perf_counter() - t0
        self.t += s.dt
        if self.container is not None and self.t >= self.t_end - 1e-9:
            self.phase = "done"
        if not np.all(np.isfinite(self.mpm.positions[:: max(1, self.n_particles // 500)])):
            self.failed = f"{self.phase} at t = {self.t:.2f} s: non-finite particle positions"
            self.message = self.failed
        self._record()

    def _step_dynamic(self) -> None:
        """One control step with the dynamic arm (:mod:`src.grasp.dynamic_carry`): ``n_sub`` arm steps, the MPM
        advanced over each with the colliders (cup plates, finger boxes) at the arm's actual poses, the mean reaction
        wrench of the sand on them applied to the hand and the fingers in the next arm step."""
        from .arm import pose_error
        from .material_scene import rotvec

        s = self.settings
        D = self.robot
        if D.floating:
            return self._step_dynamic_floating()
        self._target_track()   # the phase of this step

        def plan(t):
            self.planner.track(*self.track(t))
            return self.planner.q.copy()

        q_target = D.targets(plan, self.t + s.dt)
        dta = D.arm_dt
        k_f = self._k_fingers
        I_F, I_cup, w_arm, w_mpm, n_sub = np.zeros((self.n_boxes, 3)), np.zeros(3), 0.0, 0.0, 0
        taus = []

        def bodies(name):
            return "left_finger" if name.startswith("left_") else ("right_finger" if name.startswith("right_") else "hand")

        c_in = np.array([0.0, 0.0, 0.5 * self.container.inner[2]])
        c_s, R_s = self.container_pose()
        v_start = D.point_velocity("hand", c_s + R_s @ c_in)
        for k in range(D.n_sub):
            tw = time.perf_counter()
            (z0, zd0), (z1, zd1), Q, tau = D.step(D.reference(k, q_target), self._loads)
            w_arm += time.perf_counter() - tw
            taus.append(tau)
            tw = time.perf_counter()
            b0 = self.boxes(z0[:7], self.robot.pads.gap(z0[7]))
            b1 = self.boxes(z1[:7], self.robot.pads.gap(z1[7]))
            cols = []
            for (name, c0, R0, h), (_, c1, Rr1, _) in zip(b0, b1):
                v, w = rigid_twist(c0, R0, c1, Rr1, dta)
                cols.append(self._Box(center=c0, rotation=R0, half_extents=h, velocity=v, omega=w, friction=s.mu,
                                      mode="separate", padding=self.pad if not name.startswith(("left_", "right_")) else 0.0))
            self.mpm.set_colliders(cols)
            n_sub += self.mpm.advance(dta)
            F = np.asarray(self.mpm.collider_forces, float).copy()     # the colliders on the sand (mean over the step)
            T = np.asarray(self.mpm.collider_torques, float).copy()
            w_mpm += time.perf_counter() - tw
            # the sand on the robot: the reaction, at the collider centres (torques about them)
            self._loads = [(bodies(b1[j][0]), -F[j], b1[j][1], -T[j]) for j in range(len(b1))]
            I_F += F * dta
            I_cup += -F[:k_f].sum(axis=0) * dta
            self.dlog["P_arm"].append(-float(Q @ (z1 - z0)))
            self.dlog["P_mat"].append(float(sum(F[j] @ (b1[j][1] - b0[j][1]) + T[j] @ rotvec(b1[j][2] @ b0[j][2].T)
                                                for j in range(len(b1)))))
        c_e, R_e = self.container_pose()
        a_cup = (D.point_velocity("hand", c_e + R_e @ c_in) - v_start) / s.dt
        D.end_control_step(q_target)
        self.forces = I_F / s.dt
        self.substeps = n_sub
        self.last_wall = w_arm + w_mpm
        self.t += s.dt
        if self.t >= self.t_end - 1e-9:
            self.phase = "done"
        if not np.all(np.isfinite(self.mpm.positions[:: max(1, self.n_particles // 500)])) or not np.isfinite(D.robot.z).all():
            self.failed = f"{self.phase} at t = {self.t:.2f} s: non-finite particle positions or arm state"
            self.message = self.failed
        self._record()
        L = self.dlog
        L["t"].append(self.t)
        L["z"].append(D.robot.z.copy())
        L["zd"].append(D.robot.zd.copy())
        L["tau"].append(D.robot.tau.copy())
        L["tau_max"].append(np.abs(np.asarray(taus)).max(axis=0))
        L["ee_err"].append(float(np.linalg.norm(pose_error(D.arm.fk(D.q), D.arm.fk(q_target))[:3])))
        L["a_cup"].append(a_cup.copy())
        L["F_cup"].append(I_cup / s.dt)
        L["Q_load"].append(np.asarray(Q, float).copy())
        L["wall_arm"].append(w_arm)
        L["rate_hits"].append(int(D.hits["rate"].sum()) - (sum(L["rate_hits"]) if L["rate_hits"] else 0))
        L["wall_mpm"].append(w_mpm)

    def _step_dynamic_floating(self) -> None:
        """One control step with the dynamic arm and the floating cup (Phase 3): ``n_sub`` arm steps of the arm and the
        cup together (Moreau-Jean, :class:`~src.grasp.dynamic_carry.FloatingCupCarrier`); the MPM advanced over each with
        the cup plates at the cup body's poses and the finger boxes at the fingers'; the mean reaction of the sand on the
        plates acts on the cup body, on the finger boxes on the fingers, in the next arm step."""
        from .arm import pose_error
        from .material_scene import rotvec

        s = self.settings
        D = self.robot
        self._target_track()

        def plan(t):
            self.planner.track(*self.track(t))
            return self.planner.q.copy()

        q_target = D.targets(plan, self.t + s.dt)
        dta = D.arm_dt
        k_f = self._k_fingers
        C = self.container
        I_F, I_cup, w_arm, w_mpm, n_sub = np.zeros((self.n_boxes, 3)), np.zeros(3), 0.0, 0.0, 0
        taus = []

        def bodies(name):
            return "left_finger" if name.startswith("left_") else "right_finger"

        def boxes(z, cup_state):
            return C.world_parts(*D.cup_pose(cup_state)) + finger_boxes(self.robot.finger_frames(z[:7], self.robot.pads.gap(z[7])))

        # the boxes at the end of an arm step are those at the start of the next (same arm and cup state, the same
        # deterministic function): formed once (the cache holds the last end state and its boxes)
        cache = getattr(self, "_box_cache", None)

        def boxes_at(z, cup_state):
            c = self._box_cache
            if c is not None and np.array_equal(c[0], z) and all(np.array_equal(a, b) for a, b in zip(c[1], cup_state)):
                return c[2]
            return boxes(z, cup_state)
        if cache is None:
            self._box_cache = None

        c_in = np.array([0.0, 0.0, 0.5 * C.inner[2]])
        st = D.cup.state()
        c_s, R_s = D.cup_pose(st)
        v_start = D.cup_point_velocity(c_s + R_s @ c_in, st)
        for k in range(D.n_sub):
            tw = time.perf_counter()
            loads_used = list(self._loads)
            cup_used = list(self._cup_loads)
            (z0, zd0), (z1, zd1), Q, tau = D.step(D.reference(k, q_target), self._loads, self._cup_loads)
            s0, s1 = D.cup_s0, D.cup_s1
            w_arm += time.perf_counter() - tw
            taus.append(tau)
            tw = time.perf_counter()
            b0, b1 = boxes_at(z0, s0), boxes(z1, s1)
            self._box_cache = (np.array(z1, float), tuple(np.array(a, float) for a in s1), b1)
            cols = []
            for (name, c0, R0, h), (_, c1, Rr1, _) in zip(b0, b1):
                v, w = rigid_twist(c0, R0, c1, Rr1, dta)
                cols.append(self._Box(center=c0, rotation=R0, half_extents=h, velocity=v, omega=w, friction=s.mu,
                                      mode="separate", padding=self.pad if not name.startswith(("left_", "right_")) else 0.0))
            self.mpm.set_colliders(cols)
            n_sub += self.mpm.advance(dta)
            F = np.asarray(self.mpm.collider_forces, float).copy()
            T = np.asarray(self.mpm.collider_torques, float).copy()
            w_mpm += time.perf_counter() - tw
            # the sand on the bodies: the reaction at the collider centres (torques about them); cup plates on the cup
            self._cup_loads = [(-F[j], b1[j][1], -T[j]) for j in range(k_f)]
            self._loads = [(bodies(b1[j][0]), -F[j], b1[j][1], -T[j]) for j in range(k_f, len(b1))]
            I_F += F * dta
            I_cup += -F[:k_f].sum(axis=0) * dta
            # work of the bodies on the sand with the lagged loads they felt (arm: fingers; cup: its plates)
            P_cup = 0.0
            for (Fj, xj, Tj), (_, c0j, R0j, _), (_, c1j, R1j, _) in zip(cup_used, b0[:k_f], b1[:k_f]):
                P_cup += -float(Fj @ (c1j - c0j) + Tj @ rotvec(R1j @ R0j.T))
            self.dlog["P_arm"].append(-float(Q @ (z1 - z0)) + P_cup)
            self.dlog["P_mat"].append(float(sum(F[j] @ (b1[j][1] - b0[j][1]) + T[j] @ rotvec(b1[j][2] @ b0[j][2].T)
                                                for j in range(len(b1)))))
        st = D.cup.state()
        c_e, R_e = D.cup_pose(st)
        a_cup = (D.cup_point_velocity(c_e + R_e @ c_in, st) - v_start) / s.dt
        D.end_control_step(q_target)
        self.forces = I_F / s.dt
        self.substeps = n_sub
        self.last_wall = w_arm + w_mpm
        self.t += s.dt
        if self.t >= self.t_end - 1e-9:
            self.phase = "done"
        if not np.all(np.isfinite(self.mpm.positions[:: max(1, self.n_particles // 500)])) or not np.isfinite(D.robot.z).all():
            self.failed = f"{self.phase} at t = {self.t:.2f} s: non-finite particle positions or arm state"
            self.message = self.failed
        self._record()
        L = self.dlog
        L["t"].append(self.t)
        L["z"].append(D.robot.z.copy())
        L["zd"].append(D.robot.zd.copy())
        L["tau"].append(D.robot.tau.copy())
        L["tau_max"].append(np.abs(np.asarray(taus)).max(axis=0))
        L["ee_err"].append(float(np.linalg.norm(pose_error(D.arm.fk(D.q), D.arm.fk(q_target))[:3])))
        L["a_cup"].append(a_cup.copy())
        L["F_cup"].append(I_cup / s.dt)
        L["Q_load"].append(np.asarray(Q, float).copy())
        L["wall_arm"].append(w_arm)
        L["rate_hits"].append(int(D.hits["rate"].sum()) - (sum(L["rate_hits"]) if L["rate_hits"] else 0))
        L["wall_mpm"].append(w_mpm)

    def _record(self) -> None:
        L = self.log
        gl, gr = self.grip()
        Fl, Fr = self.finger_forces()
        L["t"].append(self.t)
        L["phase"].append(self.phase)
        L["gap"].append(self.robot.gap)
        L["pad_z"].append(float(self.robot.mid_frame()[0][2]))
        L["F_left"].append(Fl)
        L["F_right"].append(Fr)
        L["grip_left"].append(gl)
        L["grip_right"].append(gr)
        L["F_cup"].append(self.cup_force())
        L["load"].append(self.load())
        L["held_mass"].append(self.held_mass())
        L["substeps"].append(int(self.substeps))
        L["wall_s"].append(float(self.last_wall))
        L["kinetic"].append(self.mpm.kinetic_energy())

    def run(self, t_max: float = 60.0, callback=None) -> dict:
        while not self.done and self.t < t_max:
            self.step()
            if callback is not None:
                callback(self)
        return self.arrays()

    def arrays(self) -> dict:
        return {k: (list(v) if k == "phase" else np.asarray(v)) for k, v in self.log.items()}

    # ------------------------------------------------------------ drawing
    def state(self) -> dict:
        """Everything ``build_frame`` draws, as arrays (the video pipeline saves one per frame; no physics is needed to draw it)."""
        out = {"P": np.array(self.mpm.positions, np.float32), "q": self.robot.q.copy(), "finger_joint": np.float32(self.finger_joint),
               "gap": np.float32(self.robot.gap), "forces": self.forces.copy()}
        if getattr(self.robot, "floating", False):   # Phase 3: the floating cup's own pose (origin, rotation)
            o, R = self.robot.cup_pose()
            out["cup_pose"] = np.concatenate([o, R.ravel()]).astype(np.float64)
        return out

    def build_frame(self, *, arrows: bool = True, state: dict | None = None):
        """:class:`~src.rendering.scene_renderer.PandaFrame` of the current state (copies only, safe to
        hand to another thread): the particles, the cup (translucent) and force arrows (red: force of the
        material on the cup / on each finger, 1.5 cm per N; drawn in figure styles). ``state``: a saved
        :meth:`state` instead of the current one (drawing from saved states)."""
        from ..rendering.particles import ParticleSet
        from ..rendering.scene_renderer import PandaFrame
        from .material_scene import glass_boxes

        st = self.state() if state is None else state
        P = np.array(st["P"], np.float32)
        q, gap, forces = np.asarray(st["q"], float), float(st["gap"]), np.asarray(st["forces"], float)
        kf = self._k_fingers
        if self.grains is not None:
            ps = self.grains.particle_set(P)
        else:
            mk = ParticleSet.gravel if self.settings.material == "gravel" else ParticleSet.sand
            r = self.radii if self.settings.material == "gravel" else float(self.radii[0])  # sand: one radius
            ps = mk(P, radius=r)
        ps.name = self.settings.material.capitalize()
        surfaces, fluids, arr = [], [], []
        k = 0.015  # [m] per N
        red = (0.85, 0.10, 0.10, 1.0)
        if self.container is not None:
            if "cup_pose" in st:   # the floating cup at its own simulated pose
                c, R = np.asarray(st["cup_pose"][:3], float), np.asarray(st["cup_pose"][3:], float).reshape(3, 3)
            else:
                c, R = self.container_pose(q)
            fluids.append(glass_boxes([(cc, RR, h) for _, cc, RR, h in self.container.world_parts(c, R)], name="Cup"))
            F = -forces[:kf].sum(0)
            if arrows and np.linalg.norm(F) > 0.02:
                o = c + R @ np.array([0.0, 0.0, 0.5 * self.container.inner[2]])
                arr.append((o, k * F, red, 0.0012))
        elif arrows:
            Fl, Fr = forces[kf:kf + 2].sum(0), forces[kf + 2:kf + 4].sum(0)
            bx = self.boxes(q, gap)
            for F, b in ((-Fl, bx[0]), (-Fr, bx[2])):
                if np.linalg.norm(F) > 0.05:
                    arr.append((b[1], k * F, red, 0.0012))
        return PandaFrame(q_arm=q.copy(), nodes_left=np.zeros((0, 3)), nodes_right=np.zeros((0, 3)),
                          umag_left=np.zeros(0), umag_right=np.zeros(0), object_center=np.zeros(3),
                          object_R=np.eye(3), object_size=np.full(3, 0.01), finger_opening=float(st["finger_joint"]),
                          surfaces=surfaces, draw_object=False, particles=[ps], fluids=fluids, arrows=arr)

    def describe(self) -> dict:
        s = self.settings
        m = self.material
        return {"scene": s.scene, "model": "MLS-MPM, Drucker-Prager", "backend": self.mpm.backend,
                "backend_label": self.mpm.backend_label, "material": s.material,
                "E": self.E, "E_preset": self.preset.E, "grains_drawn": len(self.grains) if self.grains is not None else 0,
                "grains_per_particle": self.grains.per_particle if self.grains is not None else 0,
                "grain_radius": self.grains.grain_radius if self.grains is not None else None, "nu": m.nu, "density": m.density,
                "friction_angle_deg": m.friction_angle, "cohesion": m.cohesion, "dx": self.dx, "ppc": s.ppc,
                "particles": self.n_particles, "mass": self.mass,
                "pile_radius": s.pile_radius if s.scene == "grab" else None,
                "pile_height": float(self.pile_height) if s.scene == "grab" else None,
                "fill_height": s.fill_height if s.scene == "pour" else None,
                "pour_angle_deg": s.pour_angle_deg if s.scene == "pour" else None,
                "pour_tilt_deg_per_s": (s.pour_end_deg - s.tilt_deg) / s.pour_s if s.scene == "pour" else None,
                "mu": s.mu, "wave_speed": m.wave_speed, "integrator": s.integrator,
                "grip_force_target": s.grip_force if s.scene == "grab" else None,
                "cup_inner": list(s.cup_inner) if s.scene == "pour" else None,
                "cup_wall": self.container.wall if self.container is not None else None,
                **({"arm": "dynamic", "arm_dt": s.arm_dt, "cup_payload": self.robot.payload, "retimed": self.retimed}
                   if self.dynamic else {})}
