"""Beer pong: the Panda throws a ping-pong ball, it bounces once on the table and drops into a goblet of beer (free-surface LBM).

Scene (world frame, table top at z = 0, the Panda base at the origin): a footed beer goblet (:mod:`src.grasp.goblet`) 1 m in front of the
release point, filled to 40 mm below the rim, with ``n_float`` ping-pong balls already floating in it. The thrown ball is held between
the Panda's fingers (the pad midpoint), the arm throws it with the joint-space design of :mod:`src.grasp.beer_pong_throw` (Franka joint
limits respected), the fingers open at the release. The ball then flies in air (:mod:`src.grasp.beer_pong_ball`: drag, Magnus, table
impact and glass contacts) and enters the beer.

Beer: native free-surface D3Q19 lattice Boltzmann (:mod:`src.lbm`, TRT + Smagorinsky, Warp / CPU / Taichi backends) in the goblet's inner
volume (lo = floor of the glass, hi = 10 mm above the rim), the glass as static solid cells, beer as water (rho 1000, nu 1e-6), no foam.

Balls and beer. The balls displace the beer: a ball in the beer zone is a set of moving box obstacles of the lattice (the sphere as columns
of one cell cross section, heights scaled to the exact volume) that the engine voxelises and moves with the moving bounce-back wall; the
liquid mass it covers is conserved by the engine's displacement pool. The force of the beer on the ball is **not** read back from the lattice
by default (``coupling="hydro"``): it is a reduced hydrodynamic model of the ball at the surface (:meth:`BeerPongSim._hydro`): buoyancy
rho g V_cap, quadratic form drag, linear damping of the radiated waves (damping ratio 0.15), air drag above the surface and the added mass in
momentum form (Wagner wetted radius, the slamming impulse of the entry), with the surface height from the lattice (median level of the
columns away from the balls). The ball's rotation is not coupled (the spin is damped with a 0.15 s time constant in the beer). The thrown shell resolves solid contacts against the table, the glass and other balls.
The optional rigid balls use rigid impulses when both contact partners are rigid.

The full two-way coupling by momentum exchange is kept as ``coupling="lbm"`` (the force of the liquid on the obstacles, explicit partitioned
scheme with an added-mass correction ``(m + m_a) a_n = F_liquid + F_air + m g + m_a (3 a_{n-1} - a_{n-2}) / 2``); it reproduces the floating
equilibrium but the bobbing of the floating balls grows (exponentially, e-folding about 0.5 s) whatever the correction, see the README
(attempts of 2026-11-01), so it is not the default.

Idle skip: while the beer is at rest and the thrown ball is far, the lattice is not stepped (the floating balls float on the analytic model
at the nominal level); it starts ``wake_lead`` = 0.6 s before the planned entry. ``idle_skip=False`` steps it from t = 0.
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..lbm import LBMSimulation, lattice_units
from .beer_pong_ball import Ball, BallSpec, World, contacts, glass_impact, propagate
from .beer_pong_throw import PandaHold, Throw, check_throw, load_or_design
from .goblet import GobletSpec
from .shell_ball import ShellBall, contact_frame, shell_glass_impact, shell_table_impact

G = 9.81
RHO_W = 1000.0
PLAN_FILE = Path(__file__).resolve().parents[2] / "examples" / "c_beer_pong" / "throw_plan.json"
FIT_FILE = PLAN_FILE.with_name("ball_fit.json")
BALL_RGB = (0.97, 0.80, 0.14)
BEER_ABSORPTION = (4.0, 14.0, 60.0)
BEER_RGB = (0.80, 0.50, 0.08)
GLASS_RGB = (0.80, 0.88, 0.93)


@dataclass
class BeerPongSettings:
    dx: float = 3e-3               # lattice spacing [m]
    fps: float = 120.0             # control steps per second (the arm and the air flight); the video shows every 4th
    u_char: float = 2.5            # largest liquid speed expected [m/s] (the ball arrives at 3 m/s, the liquid it moves is slower)
    mach: float = 0.25             # lattice Mach number of u_char (u_lat = mach / sqrt(3) = 0.144)
    smagorinsky: float = 0.15
    n_float: int = 0               # balls already floating in the goblet (the default: the thrown ball alone)
    float_radius: float = 0.0245   # their distance from the axis [m]
    D: float = 1.0                 # release point to goblet axis [m] (the video: about 1 m)
    db: float = 0.45               # bounce to goblet axis [m] (the video: 0.45 to 0.5 m; 0.45 keeps the Panda's release speed in its limits)
    T_throw: float = 0.9           # duration of the minimum-jerk throw [s]
    settle_s: float = 2.5          # run on after the entry [s]
    t_max: float = 9.0
    backend: str | None = None
    threads: int = 8
    couple_margin: float = 0.06    # a ball whose bottom is this close above the beer is coupled to the lattice [m]
    nu: float = 1e-6
    spin_tau: float = 0.15         # spin decay in the beer [s]
    coupling: str = "hydro"        # "hydro": reduced hydrodynamic force on the ball (default); "lbm": momentum exchange (unstable, see README)
    idle_skip: bool = True         # do not step the lattice while the beer is at rest and the thrown ball is far (see README)
    wake_lead: float = 0.6         # the lattice starts this long before the planned entry of the thrown ball [s]
    n_sub_min: int = 1             # coupling steps per control step (at least)
    ma_factor: float = 3.0         # added-mass estimate factor
    shell: bool = True             # the table bounce of the ball on the shell FEM (else the rigid rule of BallSpec)
    shell_backend: str = "cpp"      # engine of the shell ball (cpp, warp or python)
    shell_n: int = 10              # shell mesh: n x n quads per cube face (600 elements)
    ball_model: str = "shell"      # table bounce on the full shell ("shell", the reference) or on its reduced model ("rom", src/shell/ball_rom.py)
    shell_threads: int | None = None  # OpenMP threads of the C++ shell during its bounce (None: unchanged; 1 is robust on a loaded machine, same result)
    closeup_factor: float = 1000.0 # slow motion of the close-up of the bounce (video)
    closeup_fps: float = 30.0
    record_closeup: bool = False   # keep the shell snapshots of the bounce (the video needs them)
    ball_spec: BallSpec = field(default_factory=BallSpec)
    goblet: GobletSpec = field(default_factory=GobletSpec)
    heave_damping_ratio: float = 0.15  # reduced hydrodynamic force on an immersed ball


def ball_columns(r: float, dx: float):
    """Sphere of radius ``r`` as columns (one cell cross section, along z): offsets (n, 2) and half heights (n,) scaled so that the
    volume is exactly 4/3 pi r^3."""
    n = int(np.ceil(r / dx))
    ij = np.array([(i, j) for i in range(-n, n + 1) for j in range(-n, n + 1)], float) * dx
    rho2 = (ij ** 2).sum(1)
    keep = rho2 < r * r
    ij, rho2 = ij[keep], rho2[keep]
    h = np.sqrt(r * r - rho2)
    h *= (4.0 / 3.0 * np.pi * r ** 3) / (dx * dx * 2.0 * h.sum())
    return ij, h


def cap_volume(r: float, depth: float) -> float:
    """Volume of a sphere's cap of height ``depth`` (0 to 2r)."""
    d = float(np.clip(depth, 0.0, 2.0 * r))
    return np.pi * d * d * (3.0 * r - d) / 3.0


class BeerPongSim:
    def __init__(self, settings: BeerPongSettings | None = None, throw_plan: dict | None = None) -> None:
        s = self.settings = settings or BeerPongSettings()
        if not np.isfinite(s.heave_damping_ratio) or s.heave_damping_ratio < 0:
            raise ValueError("heave_damping_ratio must be finite and nonnegative")
        self.spec, self.goblet = copy.copy(s.ball_spec), s.goblet
        self.fit = json.loads(FIT_FILE.read_text()) if FIT_FILE.exists() else None
        self.shell = None
        self.bounce_record: dict | None = None
        self.rigid_spec = copy.copy(self.spec)
        if s.shell:
            sy = float(self.fit["sigma_y_Pa"]) if self.fit else 25e6
            self.shell = ShellBall(sy, backend=s.shell_backend, n=s.shell_n, radius=self.spec.radius, mass=self.spec.mass, mu_table=self.spec.mu_table,
                                   projection=s.ball_model == "shell" and s.shell_backend != "warp",
                                   ball_model=s.ball_model, shell_threads=s.shell_threads)
            self.glass_shell = copy.copy(self.shell)
            self.glass_shell.projection = s.shell_backend != "warp"
            self.glass_shell.mu = self.spec.mu_glass
            self.spec.glass_impact = self._shell_glass_impact
            self.spec.table_impact = self._table_impact
        plan_spec = copy.copy(self.spec)
        if self.shell is not None:
            plan_spec.table_impact = shell_table_impact(self.shell)
        self.plan = throw_plan or load_or_design(PLAN_FILE, spec=plan_spec, D=s.D, db=s.db, T=s.T_throw)
        self.hold = PandaHold()
        self.throw = Throw(self.plan["q_w"], self.plan["q_s"], self.plan["T"])
        self.world = World(goblet=self.goblet, xy=tuple(self.plan["goblet_xy"]))
        self.xc, self.yc = self.world.xy
        # ---- lattice
        g = self.goblet
        self.units = lattice_units(s.dx, nu=s.nu, gravity=(0.0, 0.0, -G), u_char=s.u_char, rho=RHO_W, mach=s.mach, warn=False)
        n_lat = max(2, int(round(1.0 / s.fps / self.units.dt)))
        n_lat += n_lat % 2
        self.n_lat = n_lat
        self.dt = n_lat * self.units.dt
        self.z_top = g.height + 0.010
        self.lbm = LBMSimulation(lo=(self.xc - 0.056, self.yc - 0.056, g.floor), hi=(self.xc + 0.056, self.yc + 0.056, self.z_top),
                                 units=self.units, smagorinsky=s.smagorinsky, backend=s.backend, num_threads=s.threads)
        self.dx = self.lbm.dx
        self._setup_liquid()
        # ---- balls: 0 thrown, 1.. floating
        r = self.spec.radius
        self.col_ij, self.col_h = ball_columns(r, self.dx)
        self.balls: list[Ball] = [Ball([0, 0, 0])]
        self.mode = ["held"]
        self.a_prev = [np.zeros(3)]
        self.a_prev2 = [np.zeros(3)]
        z_eq = self.level + r - self._draft()
        tri = [(0.0, 0.0)] if s.n_float == 1 else [(s.float_radius * 1e3 * np.cos(a), s.float_radius * 1e3 * np.sin(a)) for a in np.radians([90.0, 210.0, 330.0])]
        if s.n_float == 2:
            tri = [(-21.0, 0.0), (21.0, 0.0)]
        for k in range(s.n_float):
            x, y = tri[k % len(tri)]
            self.balls.append(Ball([self.xc + 1e-3 * x, self.yc + 1e-3 * y, z_eq]))
            self.mode.append("water")
            self.a_prev.append(np.zeros(3))
            self.a_prev2.append(np.zeros(3))
        self.released = False
        self.lbm_on = not s.idle_skip
        self.t_lbm_on: float | None = 0.0 if self.lbm_on else None
        self.t = 0.0
        self.phase = "wind-up"
        self.failed: str | None = None
        self.message = ""
        self.t_entry: float | None = None
        self.n_table = 0
        self.events: list[tuple[float, str]] = []
        self.event_pos: list[np.ndarray] = []
        self.traj: list[tuple] = []
        self.log: dict[str, list] = {k: [] for k in ("t", "phase", "q", "ball", "ball_v", "ball_mode", "F_ball", "z_float", "wall_s", "wall_lbm_s",
                                                      "mass_rel", "substeps", "speed_max", "n_water", "clamped")}
        self.last_wall = 0.0
        self.opening = 0.040
        self._record(0.0, 0.0, np.zeros((len(self.balls), 3)))
        self.t_hold_end = None
        self.done_flag = False

    # ----------------------------------------------------------------- setup
    def _draft(self) -> float:
        """Submerged depth of a floating ball (cap volume = m / rho_w)."""
        r, m = self.spec.radius, self.spec.mass
        lo, hi = 0.0, 2 * r
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if cap_volume(r, mid) < m / RHO_W else (lo, mid)
        return 0.5 * (lo + hi)

    def _setup_liquid(self) -> None:
        g, s = self.goblet, self.settings
        lbm = self.lbm
        nx, ny, nz = lbm.shape
        xs = lbm.lo[0] + (np.arange(nx) + 0.5) * self.dx - self.xc
        ys = lbm.lo[1] + (np.arange(ny) + 0.5) * self.dx - self.yc
        zs = lbm.lo[2] + (np.arange(nz) + 0.5) * self.dx
        rho = np.hypot(xs[:, None], ys[None, :])[:, :, None]
        ri = g.rho_inner(np.clip(zs, g.floor, g.height))[None, None, :]
        self.solid = (rho > ri) & (zs[None, None, :] <= g.height)
        self.level = g.level_z
        v_balls = s.n_float * s.ball_spec.mass / RHO_W
        a_surf = np.pi * float(g.rho_inner(self.level)) ** 2
        level0 = self.level - v_balls / a_surf
        zlo = zs - 0.5 * self.dx
        phi = np.clip((level0 - zlo) / self.dx, 0.0, 1.0)[None, None, :] * np.ones((nx, ny, 1))
        phi = np.where(self.solid, 0.0, phi)
        lbm.set_fluid(phi=phi, solid=self.solid)
        self.volume0 = float(phi.sum()) * self.dx ** 3
        self.level0 = level0

    # ----------------------------------------------------------------- lattice coupling
    def _set_obstacles(self, balls, dtc: float = 0.0, a_prev=None) -> None:
        """Moving box obstacles of ``balls``. The obstacles move with the mid-step velocity estimate ``v + a_prev dtc / 2`` (not the
        velocity at the start: that is explicit Euler for the heave oscillator and grows by (1 + (w dt)^2)^(1/2) per step)."""
        n = len(self.col_h)
        K = n * len(balls)
        cen = np.zeros((K, 3))
        hh = np.zeros((K, 3))
        vel = np.zeros((K, 3))
        for k, b in enumerate(balls):
            sl = slice(k * n, (k + 1) * n)
            cen[sl, :2] = b.pos[:2] + self.col_ij
            cen[sl, 2] = b.pos[2]
            hh[sl, 0] = hh[sl, 1] = 0.5 * self.dx
            hh[sl, 2] = self.col_h
            vel[sl] = b.vel if a_prev is None else b.vel + 0.5 * dtc * a_prev[k]
        R = np.broadcast_to(np.eye(3), (K, 3, 3)).copy()
        self.lbm._obstacles = [None] * K
        self.lbm._s.set_obstacles(cen, R, hh, vel, np.zeros((K, 3)))

    def _ball_forces(self, nb: int) -> np.ndarray:
        n = len(self.col_h)
        t = self.lbm._s.acc_time
        if nb == 0 or t <= 0:
            return np.zeros((nb, 3))
        f = np.asarray(self.lbm._s.impulse(), float)[:-1] / t
        return f.reshape(nb, n, 3).sum(1)

    def _in_beer_zone(self, b: Ball, enter: bool) -> bool:
        r = self.spec.radius
        rho, z = self.world.to_local(b.pos)
        margin = self.settings.couple_margin if enter else self.settings.couple_margin + 0.012
        return (z - r < self.level + margin) and rho < (0.040 if enter else 0.052) and z > self.goblet.floor

    # ----------------------------------------------------------------- balls
    def _pair_contacts(self) -> None:
        r = self.spec.radius
        idx = [i for i, m in enumerate(self.mode) if m != "held"]
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                A, B = self.balls[idx[a]], self.balls[idx[b]]
                d = B.pos - A.pos
                dist = np.linalg.norm(d)
                if dist < 2 * r and dist > 1e-9:
                    n = d / dist
                    ov = 2 * r - dist
                    A.pos = A.pos - 0.5 * ov * n
                    B.pos = B.pos + 0.5 * ov * n
                    vn = (B.vel - A.vel) @ n
                    if vn < 0:
                        if self.shell is not None and idx[a] == 0:
                            # A is the thrown shell. B is the finite-mass rigid floating ball.
                            rot = contact_frame(-n, A.vel - B.vel)
                            v, omega, rigid_v = self.shell.hit_sphere(
                                rot.T @ A.vel, rot.T @ A.omega, rot.T @ B.vel,
                                self.spec.mass, self.spec.radius)
                            A.vel, A.omega, B.vel = rot @ v, rot @ omega, rot @ rigid_v
                            continue
                        e = self.spec.e_ball if -vn > 0.15 else 0.0
                        j = 0.5 * (1 + e) * vn
                        A.vel = A.vel + j * n
                        B.vel = B.vel - j * n

    def _held_state(self, t: float) -> Ball:
        q = self.throw.q(t)
        p, _ = self.hold.mid_frame(q)
        e = 5e-4
        v = (self.hold.mid_frame(self.throw.q(t + e))[0] - self.hold.mid_frame(self.throw.q(t - e))[0]) / (2 * e)
        return Ball(p, v)

    def _release(self) -> None:
        b = self._held_state(self.throw.t_release)
        b.vel = np.asarray(self.plan["v_release"], float) * 0.0 + b.vel     # the kinematics of the arm give the velocity
        b.omega = np.asarray(self.plan["omega_release"], float)
        self.balls[0] = b
        self.mode[0] = "air"
        self.released = True
        self.events.append((self.throw.t_release, "release"))
        self.event_pos.append(b.pos.copy())

    # ----------------------------------------------------------------- the arm (overridden by beer_pong_dynamic.DynamicBeerPongSim)
    @property
    def t_rel(self) -> float:
        """Release instant of the thrown ball (kinematic arm: the planned one, the fingers open at the speed maximum)."""
        return self.throw.t_release

    def _arm_advance(self, t0: float, t1: float) -> None:
        """Kinematic arm: the held ball at the planned pad midpoint at ``t1``, released at the planned instant."""
        if not self.released:
            if t1 < self.throw.t_release:
                self.balls[0] = self._held_state(t1)
            else:
                self._release()

    def q_now(self) -> np.ndarray:
        """Arm joints at the current time (kinematic: the plan)."""
        return self.throw.q(self.t)

    def step(self) -> None:
        if self.done:
            return
        s = self.settings
        t0, t1 = self.t, self.t + self.dt
        tw = time.perf_counter()
        # ---- arm and the held ball (kinematic: the planned joints; DynamicBeerPongSim: the torque-controlled arm at 1 kHz)
        self._arm_advance(t0, t1)
        tr = self.t_rel
        # ---- air flight of free balls
        h = 5e-4
        if self.mode[0] == "air":
            ta = max(t0, tr) if self.released else t0
            T_air = t1 - ta
            nchunk = int(np.ceil(T_air / 1e-3)) if T_air > 1e-9 else 0
            for k in range(nchunk):
                tc = T_air / nchunk
                ev = propagate(self.spec, self.balls[0], tc, self.world, h)
                for te, name in ev:
                    self.events.append((ta + k * tc + te, name))
                    self.event_pos.append(self.balls[0].pos.copy())
                    if name == "table":
                        self.n_table += 1
                        if self.bounce_record is not None and "t" not in self.bounce_record:
                            self.bounce_record["t"] = ta + k * tc + te
                self._sample_traj(ta + (k + 1) * tc)
        for i in range(1, len(self.balls)):
            if self.mode[i] == "air":
                for te, name in propagate(self.rigid_spec, self.balls[i], self.dt, self.world, h):
                    self.events.append((t0 + te, f"ball{i}_{name}"))
        for i in range(len(self.balls)):
            if self.mode[i] == "air" and self._in_beer_zone(self.balls[i], True):
                self.mode[i] = "water"
                self.a_prev[i] = np.zeros(3)
                self.a_prev2[i] = np.zeros(3)
                if i == 0 and self.t_entry is None:
                    self.t_entry = t1
                    self.events.append((t1, "coupled to the beer"))
                    self.event_pos.append(self.balls[0].pos.copy())
        # ---- lattice with the coupled balls
        if not self.lbm_on and self.released and t1 >= self.t_rel + (self.plan.get("t_flight") or 1.1) - s.wake_lead:
            self.lbm_on = True
            self.t_lbm_on = t1
            self.events.append((t1, "lattice started"))
            self.event_pos.append(self.balls[0].pos.copy())
        wi = [i for i, m in enumerate(self.mode) if m == "water"]
        vmax = max([np.linalg.norm(self.balls[i].vel) for i in wi], default=0.0)
        n_sub = max(4 if vmax > 1.0 else (2 if vmax > 0.3 else 1), s.n_sub_min)
        dtc = self.dt / n_sub
        tl = time.perf_counter()
        F_last = np.zeros((len(self.balls), 3))
        if s.coupling == "hydro":
            hs = self._levels(wi) if self.lbm_on else {}
        for sub in range(n_sub):
            wi = [i for i, m in enumerate(self.mode) if m == "water"]
            if s.coupling == "hydro":
                starts = [self.balls[i].pos.copy() for i in wi]
                for k, i in enumerate(wi):
                    F_last[i] = self._hydro(self.balls[i], hs.get(i, self.level), dtc)
                self._pair_contacts()
                for i in wi:
                    self._glass_contact(self.balls[i])
                vel = [np.clip((self.balls[i].pos - starts[k]) / dtc, -6.0, 6.0) for k, i in enumerate(wi)]
                if self.lbm_on:
                    self._set_obstacles([self._at(starts[k], vel[k]) for k in range(len(wi))])
                    self.lbm.advance(dtc)
            else:
                self._lbm_step(wi, dtc, F_last)
            if 0 in wi:
                self._sample_traj(t0 + (sub + 1) * dtc)
        for i in wi:
            if self.mode[i] == "water" and not self._in_beer_zone(self.balls[i], False):
                self.mode[i] = "air"
        self.t = t1
        self.last_wall = time.perf_counter() - tw
        self._finish_check()
        self._record(self.last_wall, time.perf_counter() - tl, F_last)

    @staticmethod
    def _at(pos, vel) -> Ball:
        return Ball(pos, vel)

    def _lbm_step(self, wi, dtc, F_last) -> None:
        """Two-way coupling by momentum exchange (``coupling="lbm"``): see the module docstring and the README for why it is not the default."""
        s = self.settings
        self._set_obstacles([self.balls[i] for i in wi], dtc, [self.a_prev[i] for i in wi])
        self.lbm.advance(dtc)
        F = self._ball_forces(len(wi))
        for k, i in enumerate(wi):
            b = self.balls[i]
            F_last[i] = F[k]
            rho, z = self.world.to_local(b.pos)
            r = self.spec.radius
            depth = np.clip(self.level - (z - r), 0.0, 2 * r)
            m_a = s.ma_factor * 0.5 * RHO_W * self.spec.volume * float(np.sqrt(depth / (2 * r)))
            f_air = np.clip((z - self.level + r) / (2 * r), 0.0, 1.0)
            a_air = np.zeros(3)
            sp = np.linalg.norm(b.vel)
            if f_air > 0 and sp > 1e-9:
                a_air = -f_air * 0.5 * self.spec.rho_air * self.spec.cd * self.spec.area * sp * b.vel / self.spec.mass
            m = self.spec.mass
            a_new = (F[k] + m * (np.array([0, 0, -G]) + a_air) + m_a * (1.5 * self.a_prev[i] - 0.5 * self.a_prev2[i])) / (m + m_a)
            pos_new = b.pos + (b.vel + 0.5 * dtc * self.a_prev[i]) * dtc
            b.vel = b.vel + dtc * a_new
            b.pos = pos_new
            b.omega = b.omega * np.exp(-dtc / s.spin_tau)
            self.a_prev2[i] = self.a_prev[i]
            self.a_prev[i] = a_new
            self._glass_contact(b)
        self._pair_contacts()

    def _levels(self, wi) -> dict:
        """Beer surface height [m] for the coupled balls: the median over the lattice columns that lie inside the glass, more than 6 mm
        from every ball's footprint (the height of a column is the top of its liquid, fill > 0.5, plus the fill of the cell above). One
        level for all balls: the cup-scale level and slow sloshing, not the local bulge a ball raises around itself (a ring of columns
        around the ball closes a delayed feedback loop through the lattice and the bobbing grows)."""
        lbm = self.lbm
        fill = np.asarray(lbm.fill_fraction)
        nx, ny, nz = fill.shape
        liquid = fill > 0.5
        any_liq = liquid.any(axis=2)
        ktop = nz - 1 - np.argmax(liquid[:, :, ::-1], axis=2)
        above = np.take_along_axis(fill, np.minimum(ktop + 1, nz - 1)[:, :, None], axis=2)[:, :, 0]
        H = lbm.lo[2] + self.dx * (ktop + 1) + self.dx * np.where(ktop + 1 < nz, above, 0.0)
        X = lbm.lo[0] + (np.arange(nx) + 0.5) * self.dx
        Y = lbm.lo[1] + (np.arange(ny) + 0.5) * self.dx
        XX, YY = np.meshgrid(X, Y, indexing="ij")
        valid = any_liq & (np.hypot(XX - self.xc, YY - self.yc) < 0.040) & (H > self.level - 0.02) & (H < self.level + 0.02)
        r = self.spec.radius
        for i in wi:
            q = self.balls[i].pos
            valid &= np.hypot(XX - q[0], YY - q[1]) > r + 0.006
        h = float(np.median(H[valid])) if valid.sum() > 10 else self.level
        return {i: h for i in wi}

    def m_added(self, d: float) -> float:
        """Added mass of the ball with depth ``d`` below the surface (Wagner wetted radius c = 2 sqrt(r d) up to r, then (2/3) pi rho c^3, which is
        the 1/2 rho V of the fully submerged sphere)."""
        r = self.spec.radius
        c = min(2.0 * np.sqrt(r * max(d, 0.0)), r)
        return float(2.0 / 3.0 * np.pi * RHO_W * c ** 3)

    def _hydro(self, b: Ball, h_s: float, T: float) -> np.ndarray:
        """Reduced hydrodynamic model of the ball at the beer surface of local height ``h_s``, integrated over ``T`` (substeps of 0.25 ms):
        buoyancy rho g V_cap, quadratic form drag 1/2 rho Cd A_wet |v| v (Cd 0.5), linear wave-radiation damping (configured damping ratio of the
        heave oscillator), air drag above the surface, and the added mass in momentum form d/dt[(m + m_a(d)) v] = F (the slamming impulse of
        the entry: the momentum the ball gives to the liquid when m_a grows is not returned when it shrinks). Returns the mean liquid force."""
        sp = self.spec
        r, m = sp.radius, sp.mass
        n = max(1, int(np.ceil(T / 2.5e-4)))
        h = T / n
        F_sum = np.zeros(3)
        for _ in range(n):
            z = b.pos[2]
            d0 = float(np.clip(h_s - (z - r), 0.0, 2 * r))
            ma0 = self.m_added(d0)
            xm = b.pos + 0.5 * h * b.vel
            d1 = float(np.clip(h_s - (xm[2] - r), 0.0, 2 * r))
            ma1 = self.m_added(d1)
            V = cap_volume(r, d1)
            a_wet = np.pi * min(r * r, 2 * r * d1 - d1 * d1)
            speed = np.linalg.norm(b.vel)
            cq = 0.5 * RHO_W * 0.5 * a_wet * speed                        # quadratic drag as c * v
            k_h = RHO_W * G * np.pi * max(2 * r * d1 - d1 * d1, 0.0)        # heave stiffness
            cl = self.settings.heave_damping_ratio * 2.0 * np.sqrt(k_h * (m + ma1)) if d1 > 0 else 0.0   # linear damping of radiated waves
            f_air = np.clip((xm[2] - h_s + r) / (2 * r), 0.0, 1.0)
            ca = f_air * 0.5 * sp.rho_air * sp.cd * sp.area * speed
            Fext = np.array([0.0, 0.0, -m * G + RHO_W * G * V])
            v_new = ((m + min(ma0, ma1)) * b.vel + h * Fext) / (m + ma1 + h * (cq + cl + ca))
            F_sum += (Fext - (cq + cl) * 0.5 * (b.vel + v_new)) * h
            b.pos = b.pos + 0.5 * h * (b.vel + v_new)
            b.vel = v_new
            b.omega = b.omega * np.exp(-h / self.settings.spin_tau)
            self._glass_contact(b)
        return F_sum / T

    def _table_impact(self, spec, b: Ball) -> None:
        """Integrate every table impact of the thrown shell from its incident state."""
        s = self.settings
        kw = {}
        if s.record_closeup and self.bounce_record is None:
            kw = dict(record_dt=1.0 / (s.closeup_fps * s.closeup_factor), lead=0.25e-3, tail=0.25e-3)
        rec = self.shell.bounce(b.vel.copy(), float(b.omega[1]), omega=b.omega.copy(), model=s.ball_model, **kw)
        if self.bounce_record is None:
            rec["c0"] = b.pos.copy()
            self.bounce_record = rec
        b.vel = np.asarray(rec["v_out"], float).copy()
        b.omega = np.asarray(rec["omega_out"], float).copy()

    def _shell_glass_impact(self, b, normal):
        shell_glass_impact(self.glass_shell, b, normal)

    def _glass_contact(self, b: Ball) -> None:
        # 2026-11-12, speed: the gap is a distance to the glass section, so it is 1-Lipschitz in the ball position (|d gap| <= |d p|);
        # while the gap at the last evaluated position minus the distance moved since is positive the ball cannot touch the glass and
        # the test is skipped (the result is the same as evaluating it every time; the margin covers the rounding of the bound)
        ref = getattr(b, "_glass_ref", None)
        if ref is not None and ref[1] - float(np.linalg.norm(b.pos - ref[0])) > 1e-9:
            return
        gap, n = self.world.glass_gap(b.pos, self.spec.radius)
        b._glass_ref = (b.pos.copy(), float(gap)) if np.isfinite(gap) and gap > 0.0 else None
        if gap < 0.0:
            b.pos = b.pos - gap * n
            glass_impact(self.spec if b is self.balls[0] else self.rigid_spec, b, n)

    def _sample_traj(self, t: float) -> None:
        self.traj.append((t, *self.balls[0].pos, *self.balls[0].vel))

    # ----------------------------------------------------------------- bookkeeping
    @property
    def done(self) -> bool:
        return self.done_flag

    def _finish_check(self) -> None:
        s = self.settings
        if self.t_entry is not None and self.t >= self.t_entry + s.settle_s:
            self.done_flag = True
        if self.t >= s.t_max:
            self.done_flag = True
            if self.t_entry is None:
                self.message = "the ball never reached the beer"
        if self.t_entry is None and self.released and self.balls[0].pos[2] < 0.03 and self.balls[0].vel[2] < 0 and \
                self.n_table > 4:
            self.done_flag = True
            self.message = "the ball bounced away from the goblet"
        if self.done_flag:
            self.phase = "done"
            return
        if not self.released:
            self.phase = self.throw.phase(self.t)
        elif self.t_entry is None:
            self.phase = "flight"
        else:
            self.phase = "splash" if self.t < self.t_entry + 1.0 else "settle"

    def success(self) -> bool:
        if not self.done or self.failed:
            return False
        b = self.balls[0]
        rho, z = self.world.to_local(b.pos)
        return bool(self.t_entry is not None and self.mode[0] == "water" and rho < self.goblet.rho_inner(max(z, self.goblet.floor))
                    and self.level - 0.03 < z < self.goblet.height and self.n_table >= 1)      # in the goblet, in the beer (or on the balls floating in it)

    def _record(self, wall, wall_lbm, F) -> None:
        L = self.log
        L["t"].append(self.t)
        L["phase"].append(self.phase)
        L["q"].append(self.q_now())
        L["ball"].append(np.array([b.pos for b in self.balls]))
        L["ball_v"].append(np.array([b.vel for b in self.balls]))
        L["ball_mode"].append(list(self.mode))
        L["F_ball"].append(np.array(F))
        L["z_float"].append([b.pos[2] - self.level for b in self.balls[1:]])
        L["wall_s"].append(float(wall))
        L["wall_lbm_s"].append(float(wall_lbm))
        L["mass_rel"].append(self.lbm.total_mass() / (self.units.rho * self.volume0) - 1.0 if len(L["t"]) % 8 == 1 else
                             (L["mass_rel"][-1] if L["mass_rel"] else 0.0))
        L["substeps"].append(self.n_lat)
        L["clamped"].append(0)
        L["speed_max"].append(0.0)
        L["n_water"].append(sum(m == "water" for m in self.mode))

    def arrays(self) -> dict:
        out = {}
        for k, v in self.log.items():
            if k in ("phase", "ball_mode"):
                out[k] = np.asarray(v, dtype="U16") if k == "phase" else np.asarray(v, dtype="U8")
            else:
                out[k] = np.asarray(v)
        out["traj"] = np.asarray(self.traj)
        return out

    def run(self, t_max: float | None = None, callback=None) -> dict:
        while not self.done and (t_max is None or self.t < t_max):
            self.step()
            if callback is not None:
                callback(self)
        return self.arrays()

    # ----------------------------------------------------------------- drawing
    def finger_opening(self) -> float:
        tr = self.t_rel
        gap = 0.040 + 0.045 * np.clip((self.t - tr) / 0.12, 0.0, 1.0) if self.t >= tr else 0.040
        return self.hold.pads.joint_for_gap(gap)

    def build_frame(self):
        from ..rendering.iso_surface import FluidSurface
        from ..rendering.particles import ParticleSet
        from ..rendering.scene_renderer import PandaFrame

        lbm = self.lbm
        fill = np.array(lbm.fill_fraction, np.float32)
        flags = np.asarray(lbm.flags)
        solid = (flags & (8 | 16)) > 0
        origin = lbm.lo + 0.5 * lbm.dx
        beer = FluidSurface(fill, origin=origin, spacing=lbm.dx, solid=solid, smooth=1, upsample=2, look="water", rgb=BEER_RGB,
                            absorption=BEER_ABSORPTION, specular=1.0, shininess=90.0, name="Beer")
        beer._fill_volume = float(fill.sum(dtype=np.float64)) * lbm.dx ** 3
        beer.surface()
        beer.absorption_field()
        m = self.goblet.glass_mesh(64)
        V = np.asarray(m.vertices) + np.array([self.xc, self.yc, 0.0])
        glass = FluidSurface(mesh=(V, np.asarray(m.faces), np.asarray(m.vertex_normals)), rgb=GLASS_RGB, opacity=0.22, specular=0.8,
                             shininess=96.0, name="Goblet")
        pos = np.array([b.pos for b in self.balls], np.float32)
        parts = [ParticleSet(pos[:1], radius=self.spec.radius, rgb=BALL_RGB, specular=0.4, shininess=40.0, min_pixels=0.0,
                             cast_shadows=self.mode[0] != "water", name="Thrown ball"),
                 ]
        if len(pos) > 1:
            parts.append(ParticleSet(pos[1:], radius=self.spec.radius, rgb=BALL_RGB, specular=0.4, shininess=40.0, min_pixels=0.0,
                                     cast_shadows=False, name="Floating balls"))
        d = lbm.droplets
        if len(d["mass"]):
            rr = np.cbrt(3.0 * d["mass"] / (4.0 * np.pi * self.units.rho)).astype(np.float32)
            parts.append(ParticleSet(np.asarray(d["position"], np.float32), radius=rr, rgb=(0.93, 0.70, 0.26), specular=1.0, shininess=180.0,
                                     cast_shadows=False, name="Droplets"))
        q = self.q_now()
        return PandaFrame(q_arm=q.copy(), nodes_left=np.zeros((0, 3)), nodes_right=np.zeros((0, 3)), umag_left=np.zeros(0),
                          umag_right=np.zeros(0), object_center=np.zeros(3), object_R=np.eye(3), object_size=np.full(3, 0.01),
                          finger_opening=self.finger_opening(), draw_object=False, particles=parts, fluids=[beer, glass])

    def describe(self) -> dict:
        u = self.units
        coupling = ("balls move the beer as moving box obstacles; force of the beer on a ball: reduced hydrodynamic model (buoyancy, drag, added mass, wave damping)"
                    if self.settings.coupling == "hydro" else "balls as moving box obstacles with momentum-exchange force (two-way)")
        return {"model": "free-surface LBM D3Q19 TRT + Smagorinsky in the goblet; " + coupling,
                "heave_damping_ratio": self.settings.heave_damping_ratio,
                "backend": self.lbm.backend, "backend_label": self.lbm.backend_label, "liquid": "beer as water (rho 1000, nu 1e-6), no foam",
                "dx": u.dx, "dt_lattice": u.dt, "tau": u.tau, "mach_of_u_char": u.mach, "u_char": u.u_char, "cells": list(self.lbm.shape),
                "cells_total": int(np.prod(self.lbm.shape)), "control_dt": self.dt, "lattice_steps_per_control": self.n_lat,
                "n_float": self.settings.n_float, "goblet_xy": list(self.world.xy)}
