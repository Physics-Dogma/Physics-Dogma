"""Countertop RO water purifier (Bluevua ROPOT style) fills its glass carafe from the raw-water tank, with the
Panda pressing the start button (two free-surface LBM domains, :mod:`src.lbm`).

There is no purification physics: the water passes the four filter cartridges only as a picture (a tube from
the tank outlet through the filters to the nozzle, water drawn moving along it at the speed set by the flow rate
and the tube cross-section). What is simulated is the water in the raw-water tank (drained by the pump) and the
water in the carafe (a jet from the nozzle through the lid hole falls onto the floor, then onto the rising
surface), each by the native free-surface LBM.

Two separate lattices, coupled only by the transferred volume:

* **tank** (inner box 70 x 199 mm, 70 % full): a sink port (wall cells with a prescribed velocity, bottom of
  the tank, 3 x 3 cells) draws ``Q`` out. Slow flow: its time step follows from the compressibility limit of the
  hydrostatic column, not from the jet.
* **carafe** (inner cylinder of 110 mm diameter, 215 mm high): the stream from the nozzle tip to the water is an analytic
  ballistic stream (free fall, continuity, drawn only). The lattice covers the pool and a gap of 15 to 40 mm above it; a
  one-cell source port in its top wall layer (the "virtual nozzle") injects ``Q`` with ``Q / dx^2``, delayed by the free fall
  from the nozzle tip to it; the lattice is rebuilt higher (fields copied) when the water has come within 15 mm of its top.
  Its time step follows from the Mach limit of the speed in the gap.

The sink's volume rate, delayed by the transit time of the tube (length / (Q / tube area)), is the source's:
``Q_source(t) = Q_sink(t - transit)``. The pump runs until the sink has drawn the MAX volume (1700 ml), then stops.

Frame: the CAD frame of ``examples/b_bluevua/cad`` (metres, x right facing the front, y to the back, z up, counter
at z = 0) for both lattices; the drawing places it on the Panda's table with the front of the machine towards the
robot (``x_world = y_cad + 0.58``, ``y_world = 0.17 - x_cad``). The housing is drawn translucent (X-ray) so that the
tube, the filters and the tank water show.
"""

from __future__ import annotations

import json
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .material_scene import ScriptedPanda, rot_axis, smoothstep

G = 9.81
FLUID, INTERFACE, SOLID, MOVING = 1, 2, 8, 16
CAD_DIR = Path(__file__).resolve().parents[2] / "examples" / "b_bluevua" / "cad"
#: CAD frame -> world frame (x_world = R x + t): the machine's front (y_cad = 0) faces the robot
R_WORLD = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
T_WORLD = np.array([0.58, 0.17, 0.0])
CARAFE_WALL_R = 0.055            # inner radius of the glass
PLUG = 0.008                     # depth of the lid's plug (the inlet hole is a tube this long under the lid)

#: drawing of the CAD parts: name -> (rgb, opacity); the housing is translucent (X-ray). The feet (opacity 0.999: drawn after the
#: water, depth-tested against it, invisible to the picture the water refracts) must not show through the carafe's water
STYLE = {
    "purifier_housing": ((0.93, 0.94, 0.95), 0.16), "purifier_side_window": ((0.80, 0.86, 0.90), 0.30),
    "purifier_tray": ((0.92, 0.93, 0.94), 1.0), "purifier_drip_grate": ((0.11, 0.11, 0.12), 1.0),
    "purifier_feet": ((0.07, 0.07, 0.07), 0.999), "purifier_filters": ((0.84, 0.88, 0.91), 0.55),
    "purifier_filter_heads": ((0.78, 0.81, 0.83), 0.75), "purifier_tank": ((0.62, 0.83, 0.96), 0.22),
    "purifier_display_ring": ((0.85, 0.86, 0.87), 1.0), "purifier_display": ((0.04, 0.09, 0.19), 1.0),
    "purifier_display_glow": ((0.18, 0.49, 1.0), 1.0), "purifier_buttons": ((0.72, 0.78, 1.0), 1.0),
    "purifier_guide_panel": ((0.24, 0.26, 0.28), 1.0), "purifier_nozzle": ((0.08, 0.08, 0.08), 1.0),
    "jar_glass": ((0.75, 0.88, 0.95), 0.22), "jar_band": ((0.90, 0.91, 0.92), 1.0), "jar_lid": ((0.17, 0.17, 0.17), 1.0),
    "jar_inlet_rim": ((0.54, 0.56, 0.58), 1.0), "jar_handle": ((0.08, 0.08, 0.08), 1.0),
}


def read_stl(path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (V, 3) and triangles (F, 3) of a binary STL (flat facets: the three vertices of a triangle are its own)."""
    raw = np.fromfile(path, np.uint8)
    n = int(np.frombuffer(raw[80:84].tobytes(), "<u4")[0])
    rec = np.frombuffer(raw[84:84 + 50 * n].tobytes(), np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return rec["v"].reshape(-1, 3).astype(np.float64), np.arange(3 * n).reshape(-1, 3)


def tube_mesh(points, radius: float, n: int = 10, extend: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Cylinders along the segments of a polyline (open ends, each segment lengthened by ``extend`` at both
    ends so that the corners of a bent tube close)."""
    P = np.asarray(points, float)
    V, F = [], []
    ang = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    for a, b in zip(P[:-1], P[1:]):
        d = b - a
        L = np.linalg.norm(d)
        if L < 1e-9:
            continue
        d = d / L
        u = np.cross(d, [0.0, 0.0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0.0, 0.0])
        u /= np.linalg.norm(u)
        w = np.cross(d, u)
        ring = radius * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * w)
        k = sum(len(v) for v in V)
        V += [a - extend * d + ring, b + extend * d + ring]
        for j in range(n):
            j1 = (j + 1) % n
            F += [(k + j, k + j1, k + n + j1), (k + j, k + n + j1, k + n + j)]
    if not V:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    return np.concatenate(V), np.asarray(F, int)


def _with_normals(V, F):
    """Per-vertex normals of a triangle soup (flat shading)."""
    t = V[F]
    nrm = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    N = np.zeros_like(V)
    for k in range(3):
        N[F[:, k]] = nrm
    return V, F, N


def stream_mesh(sim, W, z_hi: float, z_lo: float, n: int = 20):
    """Smooth surface of revolution of the ballistic stream between the heights ``z_hi > z_lo`` (axis of the carafe):
    radius from continuity, ``sim.stream_radius(z)``; vertices (world frame), triangles and smooth vertex normals."""
    z = np.unique(np.concatenate([np.linspace(z_lo, z_hi, 48), [min(z_hi, max(z_lo, sim.z_tip))]]))[::-1]
    r = sim.stream_radius(z)
    dr = np.gradient(r, z)
    ang = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    P = np.stack([sim.ax + r[:, None] * ca[None], sim.ay + r[:, None] * sa[None], np.broadcast_to(z[:, None], (len(z), n))], -1)
    Nn = np.stack([np.broadcast_to(ca[None], (len(z), n)), np.broadcast_to(sa[None], (len(z), n)),
                   np.broadcast_to(-dr[:, None], (len(z), n))], -1)
    Nn = Nn / np.linalg.norm(Nn, axis=-1, keepdims=True)
    F = []
    for i in range(len(z) - 1):
        for j in range(n):
            j1 = (j + 1) % n
            a, b, c, d = i * n + j, i * n + j1, (i + 1) * n + j, (i + 1) * n + j1
            F += [(a, b, d), (a, d, c)]
    Vw = W(P.reshape(-1, 3))
    Nw = Nn.reshape(-1, 3) @ R_WORLD.T
    return Vw, np.asarray(F, int), Nw


@dataclass
class PurifierSettings:
    dx: float = 5e-3                  # [m] lattice spacing of the carafe
    dx_tank: float = 5e-3             # [m] lattice spacing of the tank (its flow is slow: a coarse lattice and a large dt)
    fps: float = 24.0                 # control steps per second (dt = 1 / fps)
    flow_lpm: float = 1.7 * 60 / 330  # [L/min] 1700 ml in 330 s (0.309 L/min)
    max_ml: float = 1700.0            # the pump stops when it has drawn this volume
    u_char: float = 1.6               # [m/s] largest speed of the carafe lattice (the LBM stream falls only one nozzle gap), sets its dt at Mach 0.1
    nozzle_d: float = 0.008           # [m] outlet bore of the machine nozzle: the ballistic stream starts here at Q / area
    nozzle_gap_min: float = 0.015     # [m] the virtual nozzle (top of the carafe lattice) is rebuilt higher when it is closer than this to the water
    nozzle_gap_max: float = 0.040     # [m] ... and then put this high above the water
    mach: float = 0.1
    u_char_tank: float = 0.5          # [m/s] tank (the Mach limit there is far above the compressibility limit)
    max_drho_tank: float = 0.02       # hydrostatic density variation allowed in the tank (sets its dt)
    smagorinsky: float = 0.15         # Smagorinsky constant (0.1 left the surface rough and splashy; 0.15 is inside the usual 0.1 to 0.2)
    tank_depth: float = 0.236         # [m] water depth at the start (70 % of the tank)
    tube_d: float = 0.008             # [m] drawn tube diameter (sets the transit time with the flow rate)
    idle_s: float = 0.5
    approach_s: float = 1.6
    press_s: float = 0.9              # the contact: pushed in, held, pump starts at its end
    retreat_s: float = 1.2
    settle_s: float = 3.0             # after the source stops
    press_depth: float = 0.004        # [m] the button is pushed in
    finger_tilt_deg: float = 20.0     # the fingers point this far below horizontal (the horizontal hand is at its joint limit)
    threads: int | None = None
    backend: str | None = None


class PurifierSim:
    """Panda + purifier (see the module docstring). ``step()`` advances one control step of ``1 / fps``."""

    def __init__(self, settings: PurifierSettings | None = None) -> None:
        from ..lbm import LBMSimulation, lattice_units

        self.settings = s = settings or PurifierSettings()
        self.cad = json.loads((CAD_DIR / "jar_cad.json").read_text())
        dx = s.dx
        self.dt = 1.0 / s.fps
        self.Q = s.flow_lpm * 1e-3 / 60.0                   # [m^3/s]
        self.V_max = s.max_ml * 1e-6
        car = self.cad["carafe_m"]
        mach = self.cad["machine_m"]
        self.ax, self.ay = self.cad["carafe_axis_xy_m"]
        self.ri = 0.5 * car["inner_diameter"]
        self.z_floor = mach["tray_top"] + car["bottom"]
        self.h_in = car["inner_height"]
        self.A_in = float(np.pi * self.ri ** 2)             # [m^2] exact inner cross-section of the carafe
        self.level_max = self.V_max / self.A_in
        # ---------------------------------------------------------------- carafe lattice (a window under a virtual nozzle)
        # The water falls from the nozzle tip to the surface as an analytic ballistic stream (free fall with continuity,
        # drawn, not simulated: a stream a few cells wide is not held together by the free-surface LBM). The lattice
        # covers the pool and a short gap above it only: its top wall layer carries the source port (one cell, the
        # "virtual nozzle"), and the lattice is rebuilt higher (fields copied) when the water has come closer than
        # ``nozzle_gap_min`` to it. The engine's ports are fixed wall cells, so a port cannot move during a run.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # tau - 1/2 ~ 1e-4 for water: LES, expected
            dt_c = s.mach * np.sqrt(1 / 3) * dx / s.u_char
            self.n_c = int(np.ceil(self.dt / dt_c))
            self.units_c = lattice_units(dx, nu=1e-6, u_char=s.u_char, dt=self.dt / self.n_c, height=self.level_max, warn=False)
        self.nx_c = int(np.ceil(2 * self.ri / dx))
        self.nx_c += 1 - self.nx_c % 2                      # odd: the axis through a cell centre (symmetric nozzle)
        self.nz_full = int(round(self.h_in / dx))
        gx = self.lo_c_xy = np.array([self.ax - 0.5 * self.nx_c * dx, self.ay - 0.5 * self.nx_c * dx])
        xc = gx[0] + dx * (0.5 + np.arange(self.nx_c))
        yc = gx[1] + dx * (0.5 + np.arange(self.nx_c))
        self._rc2 = np.hypot(*np.meshgrid(xc - self.ax, yc - self.ay, indexing="ij"))
        self.col_mask = (self._rc2 > 0.025) & (self._rc2 < self.ri - dx)    # columns away from the jet (level)
        self.ring_mask = (self._rc2 > 0.008) & (self._rc2 < 0.025)          # columns around the jet (surface height under it)
        self.z_tip = float(self.cad["machine_m"].get("nozzle_tip", 0.2785))   # the ballistic stream starts at the nozzle tip
        self.d0 = s.nozzle_d
        self.v0 = self.Q / (np.pi * (0.5 * self.d0) ** 2)   # [m/s] speed at the nozzle outlet
        # virtual nozzle: a disc of cells whose inflow speed is closest to the ballistic speed at mid fill (one cell at
        # 5 mm; on finer lattices one cell would inject far too fast, e.g. 7 m/s at 2 mm)
        z_mid = self.z_floor + 0.5 * self.level_max + 0.5 * s.nozzle_gap_max
        v_ref = float(np.sqrt(self.v0 ** 2 + 2 * G * (self.z_tip - z_mid)))
        radii = dx * np.arange(0.6, 6.0, 0.05)
        counts = np.array([np.count_nonzero(self._rc2 <= r) for r in radii])
        best = int(np.argmin(np.abs(self.Q / (counts * dx * dx) - v_ref)))
        self.r_hole, self.n_hole = float(radii[best]), int(counts[best])
        self.v_in = self.Q / (self.n_hole * dx * dx)        # [m/s] speed of the inflow at the virtual nozzle (nominal)
        self.carafe = None
        self._src_prev = 0.0            # [m^3] volume delivered by the earlier windows
        self._err_prev = 0.0            # [m^3] their lattice mass error at the end
        self.rebuilds: list[dict] = []
        self._build_window(int(np.ceil(s.nozzle_gap_max / dx)))
        # ---------------------------------------------------------------- tank lattice
        dxt = s.dx_tank
        tx, ty, tz = mach["tank_x"], (mach["recess_depth"] + 0.004 + 0.002, 0.363 - 0.006 - 0.002), mach["tank_z"]
        t_lo = np.array([tx[0] + 0.002, ty[0], tz[0] + 0.002])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            dt_max = min(s.mach * np.sqrt(1 / 3) * dxt / s.u_char_tank,
                         dxt * np.sqrt(s.max_drho_tank / (3 * G * s.tank_depth)))
            self.n_t = int(np.ceil(self.dt / dt_max))
            self.units_t = lattice_units(dxt, nu=1e-6, u_char=s.u_char_tank, dt=self.dt / self.n_t, height=s.tank_depth, warn=False)
            tn = np.array([int(round((tx[1] - tx[0] - 0.004) / dxt)), int(round((ty[1] - ty[0]) / dxt)),
                           int(np.ceil((s.tank_depth + 0.012) / dxt))])
            t_hi = t_lo + tn * dxt
            self.tank = t = LBMSimulation(tuple(t_lo), tuple(t_hi), units=self.units_t, smagorinsky=s.smagorinsky,
                                          num_threads=s.threads, backend=s.backend)
        self.A_tank = float(tn[0] * tn[1] * dxt * dxt)
        t.set_fluid(box=(tuple(t_lo), (t_hi[0], t_hi[1], t_lo[2] + s.tank_depth)))
        self.V_tank0 = float(t.fill_fraction.sum(dtype=np.float64)) * dxt ** 3
        xs = t_lo[0] + dxt * (np.floor((0.237 - t_lo[0]) / dxt) + 0.5)    # sink at the tank bottom, front left
        ys = t_lo[1] + dxt * (np.floor((0.175 - t_lo[1]) / dxt) + 0.5)
        self.sink_xy = (float(xs), float(ys))
        self.r_sink = max(0.005, 1.5 * dxt)
        n_sink = int(np.count_nonzero(np.hypot(*(np.meshgrid(t.cell_centers()[0] - xs, t.cell_centers()[1] - ys, indexing="ij"))) <= self.r_sink))
        self.n_sink = n_sink
        self.v_sink = self.Q / (n_sink * dxt * dxt)
        t.set_ports([((t_lo[0] - dxt, t_lo[1] - dxt, t_lo[2] - dxt), (t_hi[0] + dxt, t_hi[1] + dxt, t_lo[2]), (0.0, 0.0, -self.v_sink),
                      (xs, ys, self.r_sink))])
        self.t_col = (np.hypot(*np.meshgrid(t.cell_centers()[0] - xs, t.cell_centers()[1] - ys, indexing="ij")) > 0.03)
        # ---------------------------------------------------------------- the drawn water line and the transit time
        self.path = self._line(xs, ys)
        seg = np.linalg.norm(np.diff(self.path, axis=0), axis=1)
        self.s_cum = np.concatenate([[0.0], np.cumsum(seg)])
        self.L_line = float(self.s_cum[-1])
        self.A_tube = np.pi * (0.5 * s.tube_d) ** 2
        self.v_tube = self.Q / self.A_tube
        self.transit_steps = int(round(self.L_line / self.v_tube / self.dt))
        self.transit = self.transit_steps * self.dt           # [s]
        # ---------------------------------------------------------------- schedule and the arm
        self.t_press0 = s.idle_s + s.approach_s               # contact
        self.t_pump = self.t_press0 + s.press_s               # pump on (end of the press)
        self.t_src = self.t_pump + self.transit               # water reaches the nozzle
        self.t_stop_est = self.t_pump + self.V_max / self.Q   # pump off (estimate; set by the drawn volume)
        self.t_end_est = self.t_src + self.V_max / self.Q + s.settle_s
        self._arm_setup()
        self.t = 0.0
        self.k = 0
        self.phase = "idle"
        self.message = ""
        self.failed = None
        self.substeps = 0
        self.last_wall = 0.0
        self.drawn = 0.0                # [m^3] drawn from the tank so far (positive)
        self.f_hist: list[float] = []   # pump command fraction of every control step
        self.k_pump: int | None = None  # first control step with the pump on
        self.stop_k: int | None = None  # control step after which the pump is off
        self._static = None
        self.log = {k: [] for k in ("t", "z_nozzle", "z_surface_jet", "phase", "V_tank", "V_carafe", "V_transit", "level_carafe", "level_tank",
                                    "Q_sink_cmd", "Q_sink", "Q_src", "mass_rel_tank", "mass_rel_carafe", "mass_total_rel",
                                    "jet_r_exit", "jet_r_max", "splash_high_ml", "top_wall_ml", "droplets_g", "substeps", "wall_s", "diag_s")}
        self._prev = {"sink": 0.0, "src": 0.0}
        self.f_cum = [0.0]              # cumulative pump command [control steps]
        self.delivered = 0.0            # cumulative source command delivered to the virtual nozzle [control steps]
        self.delay_steps = self.transit_steps
        self._record(0.0, 0.0, 0.0)

    # ------------------------------------------------------------ carafe window (virtual nozzle) and the ballistic stream
    @property
    def z_top(self) -> float:
        """Height of the top of the carafe lattice (the virtual nozzle's wall layer) [m]."""
        return float(self.carafe.hi[2])

    @property
    def z_nozzle(self) -> float:
        """Height of the liquid cell in front of the virtual nozzle port [m]."""
        return self.z_top - 0.5 * self.settings.dx

    @property
    def src_volume(self) -> float:
        """Volume that has entered the carafe lattice through the virtual nozzle so far [m^3] (all windows)."""
        return self._src_prev + float(self.carafe.port_volume[0])

    def _build_window(self, nz: int) -> None:
        """(Re)build the carafe lattice with ``nz`` layers: fill and velocity copied from the old one, one-cell source port
        in the top wall layer, the volume kept exactly (the difference of the new front cell and of the droplets in flight
        is spread over the top cells of the pool)."""
        from ..lbm import LBMSimulation

        s = self.settings
        dx, nx = s.dx, self.nx_c
        old = self.carafe
        nz = int(min(max(nz, 2), self.nz_full))
        lo = np.array([self.lo_c_xy[0], self.lo_c_xy[1], self.z_floor])
        hi = lo + np.array([nx, nx, nz]) * dx
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            new = LBMSimulation(tuple(lo), tuple(hi), units=self.units_c, smagorinsky=s.smagorinsky, num_threads=s.threads,
                                backend=s.backend)
        phi = np.zeros((nx, nx, nz))
        vel = np.zeros((nx, nx, nz, 3))
        v_old = None
        if old is not None:
            nzo = min(old.shape[2], nz)
            phi[:, :, :nzo] = np.asarray(old.fill_fraction, np.float64)[:, :, :nzo]
            vel[:, :, :nzo] = old.velocity[:, :, :nzo]
            dr = old.droplets
            v_old = float(np.asarray(old.fill_fraction, np.float64).sum() * dx ** 3 + dr["mass"].sum() / self.units_c.rho)
        hole = self._rc2 <= self.r_hole                 # the liquid cells in front of the source port
        phi[hole, nz - 1] = 1.0
        vel[hole, nz - 1] = (0.0, 0.0, -self.v_in)
        err_v = 0.0
        if v_old is not None:                           # keep the volume: spread the difference over the top cells of the pool
            delta = (v_old - float(phi.sum()) * dx ** 3) / dx ** 3         # [cells] to add (negative: remove)
            ii, jj = np.nonzero(self._rc2 < self.ri - 0.5 * dx)
            k0 = np.argmax(phi[ii, jj, :] < 0.5, axis=1)       # first cell of each column that is not (mostly) liquid
            ii, jj = np.concatenate([ii, ii]), np.concatenate([jj, jj])
            kk = np.minimum(np.concatenate([k0, np.maximum(k0 - 1, 0)]), nz - 2)
            for _ in range(6):
                if abs(delta) < 1e-12:
                    break
                cur = phi[ii, jj, kk]
                room = (1.0 - cur) if delta > 0 else cur
                tot = room.sum()
                if tot <= 0:
                    break
                step = min(abs(delta), 0.5 * tot) * (1 if delta > 0 else -1)
                np.add.at(phi, (ii, jj, kk), step * room / tot)
                delta -= step
            err_v = float(delta * dx ** 3)
        solid = np.broadcast_to((self._rc2 > self.ri)[:, :, None], (nx, nx, nz)).copy()
        new.set_fluid(phi=phi, solid=solid, velocity=vel)
        new.set_ports([((lo[0] - dx, lo[1] - dx, hi[2]), (hi[0] + dx, hi[1] + dx, hi[2] + dx), (0.0, 0.0, -self.v_in),
                        (self.ax, self.ay, self.r_hole))])
        if old is not None:
            rep = old.mass_report()
            self._err_prev += (rep["current"] - rep["initial"]) / self.units_c.rho - float(old.port_volume[0])
            self._src_prev += float(old.port_volume[0])
            self.rebuilds.append({"t": self.t, "nz": nz, "volume_residual_ml": 1e6 * err_v,
                                  "volume_old_ml": 1e6 * v_old, "volume_new_ml": 1e6 * float(np.asarray(new.fill_fraction, np.float64).sum() * dx ** 3)})
            del old
        self.carafe = new

    def surface_under_jet(self) -> float:
        """Height of the water surface around the jet [m, absolute]: mean liquid column height of the ring 8 to 25 mm from the axis."""
        col = np.asarray(self.carafe.fill_fraction, np.float64).sum(axis=2) * self.settings.dx
        return self.z_floor + float(col[self.ring_mask].mean())

    def _maybe_rebuild(self) -> None:
        s = self.settings
        if self.carafe.shape[2] >= self.nz_full:
            return
        z_s = self.surface_under_jet()
        if self.z_top - z_s < s.nozzle_gap_min:
            nz = int(np.ceil((z_s + s.nozzle_gap_max - self.z_floor) / s.dx))
            if nz > self.carafe.shape[2]:
                self._build_window(nz)

    def stream_speed(self, z):
        """Speed of the ballistic stream at height ``z`` [m/s] (free fall from the nozzle tip)."""
        z = np.asarray(z, float)
        return np.sqrt(self.v0 ** 2 + 2.0 * G * np.maximum(self.z_tip - z, 0.0))

    def stream_radius(self, z):
        """Radius of the ballistic stream at height ``z`` [m]: continuity, d = d0 sqrt(v0 / v)."""
        return 0.5 * self.d0 * np.sqrt(self.v0 / self.stream_speed(z))

    def flight_time(self, z) -> float:
        """Time of the free fall from the nozzle tip to height ``z`` [s]."""
        return float((self.stream_speed(z) - self.v0) / G)

    def stream_front(self, tau: float) -> float:
        """Height of the front (or tail) ``tau`` seconds after it left the nozzle tip [m]."""
        return self.z_tip - (self.v0 * tau + 0.5 * G * tau * tau) if tau > 0 else self.z_tip

    # ------------------------------------------------------------ geometry of the drawn line
    def _line(self, xs, ys) -> np.ndarray:
        m = self.cad["machine_m"]
        fx, (y1, y2, y3, y4) = m["filter_x"], m["filter_y"]
        z_lo, z_hi = 0.0225, m["feet"] + m["base"] + 0.012 + m["filter_h"] + 0.010   # under the tank / over the cartridge heads
        zb = m["feet"] + m["base"] + 0.014
        xw = m["recess_x0"] - 0.0075                                                  # inside the left wall of the recess
        P = [(xs, ys, m["tank_z"][0] + 0.002), (xs, ys, z_lo), (fx, ys, z_lo), (fx, y4, z_lo), (fx, y4, z_hi),
             (fx, y3, z_hi), (fx, y3, zb), (fx, y2, zb), (fx, y2, z_hi), (fx, y1, z_hi), (fx, y1, zb), (xw, y1, zb),
             (xw, y1, 0.300), (self.ax, self.ay, 0.300), (self.ax, self.ay, 0.2785)]
        return np.asarray(P, float)

    def point_on_line(self, s_: np.ndarray) -> np.ndarray:
        s_ = np.clip(s_, 0.0, self.L_line)
        return np.stack([np.interp(s_, self.s_cum, self.path[:, a]) for a in range(3)], -1)

    def sub_line(self, s0: float, s1: float) -> np.ndarray:
        """Polyline of the line between the path lengths ``s0 < s1``."""
        s0, s1 = max(0.0, s0), min(self.L_line, s1)
        if s1 <= s0:
            return np.zeros((0, 3))
        inner = self.s_cum[(self.s_cum > s0) & (self.s_cum < s1)]
        return self.point_on_line(np.concatenate([[s0], inner, [s1]]))

    # ------------------------------------------------------------ the arm
    def _arm_setup(self) -> None:
        s = self.settings
        d = self.cad["machine_m"]
        cx = 0.5 * (d["panel"] + d["recess_x0"])
        self.button_cad = np.array([cx, -0.004, 0.266])           # front face of the round button
        b = R_WORLD @ self.button_cad + T_WORLD
        tip = 0.0095                                               # pad midpoint to the fingertip along the finger [m]
        self.R_grasp = rot_axis([0.0, 1.0, 0.0], np.radians(s.finger_tilt_deg))   # fingers toward the machine, tipped down
        self.p_touch = b - tip * self.R_grasp[:, 0]
        self.p_press = self.p_touch + np.array([s.press_depth, 0.0, 0.0])
        self.p_away = self.p_touch + np.array([-0.17, 0.05, 0.05])
        self.robot = ScriptedPanda(self._pad_target(0.0), self.R_grasp, gap=0.004)

    def _pad_target(self, t: float) -> np.ndarray:
        s = self.settings
        t1 = s.idle_s
        t2 = t1 + s.approach_s
        t3 = t2 + s.press_s
        t4 = t3 + s.retreat_s
        if t <= t1:
            return self.p_away.copy()
        if t <= t2:
            return self.p_away + (self.p_touch - self.p_away) * smoothstep((t - t1) / s.approach_s)
        if t <= t3:   # pushed in over the first 0.3 s, held, released at the end
            u = (t - t2) / s.press_s
            return self.p_touch + (self.p_press - self.p_touch) * (smoothstep(u / 0.35) - smoothstep((u - 0.8) / 0.2))
        if t <= t4:
            return self.p_touch + (self.p_away - self.p_touch) * smoothstep((t - t3) / s.retreat_s)
        return self.p_away.copy()

    def phase_at(self, t: float) -> str:
        s = self.settings
        if t < s.idle_s:
            return "idle"
        if t < self.t_press0:
            return "approach"
        if t < self.t_pump:
            return "press"
        if t < self.t_pump + s.retreat_s and t < self.t_src:
            return "retreat"
        if t < self.t_src:
            return "transit"
        if self.stop_k is not None and t >= self.t_stop_actual() + self.transit + s.settle_s - 1e-9:
            return "done"
        if self.stop_k is not None and t >= self.t_stop_actual() + self.transit:
            return "settle"
        return "fill"

    def t_stop_actual(self) -> float:
        return (self.stop_k + 1) * self.dt if self.stop_k is not None else self.t_stop_est

    @property
    def done(self) -> bool:
        return self.failed is not None or self.phase == "done"

    def expected_end(self) -> float:
        return self.t_end_est

    # ------------------------------------------------------------ step
    def step(self) -> None:
        if self.done:
            return
        s = self.settings
        t0, t1 = self.t, self.t + self.dt
        k = self.k
        self.robot.track(self._pad_target(t1), self.R_grasp)
        # pump command of this control step: the volume left to draw bounds it
        f = 0.0
        if t0 >= self.t_pump - 1e-9 and self.stop_k is None:
            left = self.V_max - self.drawn
            f = float(min(1.0, max(0.0, left / (self.Q * self.dt))))
            if left <= self.Q * self.dt * (1 + 1e-9):
                self.stop_k = k
        self.f_hist.append(f)
        self.f_cum.append(self.f_cum[-1] + f)
        # source command at the virtual nozzle: the pump command delayed by the transit of the line and the free fall from
        # the nozzle tip to the nozzle height; as a cumulative difference, so that a change of the delay (the nozzle rises)
        # never loses or doubles volume (a catch-up is limited to the pump rate)
        self.delay_steps = self.transit_steps + int(round(self.flight_time(self.z_nozzle) / self.dt))
        target = self.f_cum[max(0, k + 1 - self.delay_steps)]
        f_src = float(min(1.0, max(0.0, target - self.delivered)))
        self.delivered += f_src
        tank_on = f > 0.0 or (self.stop_k is not None and t0 < (self.stop_k + 1) * self.dt + 1.0)
        if f > 0.0 and self.k_pump is None:
            self.k_pump = k
        carafe_on = self.k_pump is not None and k >= self.k_pump + self.transit_steps and (self.stop_k is None or t0 < self.t_stop_actual() + self.transit + s.settle_s)
        tw = time.perf_counter()
        if tank_on:
            self.tank.set_port_velocity([(0.0, 0.0, -self.v_sink * f)])
            self.tank._s.step(self.n_t)
        if carafe_on:
            self._maybe_rebuild()
            self.carafe.set_port_velocity([(0.0, 0.0, -self.v_in * f_src)])
            self.carafe._s.step(self.n_c)
        for sim in (self.tank, self.carafe):
            sync = getattr(sim._s, "synchronize", None)
            if sync is not None:
                sync()
        self.last_wall = time.perf_counter() - tw
        self.substeps = (self.n_t if tank_on else 0) + (self.n_c if carafe_on else 0)
        self.t = t1
        self.k += 1
        self.drawn = -float(self.tank.port_volume[0])
        self.phase = self.phase_at(self.t)
        self._record(f, f_src, self.last_wall)
        if not np.isfinite([self.log["V_tank"][-1], self.log["V_carafe"][-1]]).all():
            self.failed = f"non-finite volume at t = {self.t:.2f} s"
            self.message = self.failed

    # ------------------------------------------------------------ diagnostics
    def volumes(self) -> tuple[float, float]:
        dx = self.settings.dx
        return (float(self.tank.fill_fraction.sum(dtype=np.float64)) * self.settings.dx_tank ** 3,
                float(self.carafe.fill_fraction.sum(dtype=np.float64)) * dx ** 3)

    def _record(self, f: float, f_src: float, wall: float) -> None:
        t0 = time.perf_counter()
        L = self.log
        dx = self.settings.dx
        ft = np.asarray(self.tank.fill_fraction)
        fc = np.asarray(self.carafe.fill_fraction)
        dr_c = self.carafe.droplets
        dxt = self.settings.dx_tank
        mt, mc = float(ft.sum(dtype=np.float64)) * dxt ** 3, float(fc.sum(dtype=np.float64)) * dx ** 3
        mc += float(dr_c["mass"].sum()) / self.units_c.rho
        port_t, port_c = float(self.tank.port_volume[0]), self.src_volume
        in_transit = -port_t - port_c
        col_c = fc.sum(axis=2) * dx
        col_t = ft.sum(axis=2) * dxt
        lvl_c = float(col_c[self.col_mask].mean())
        lvl_t = float(col_t[self.t_col].mean()) if self.t_col.any() else float(col_t.mean())
        rep_t, rep_c = self.tank.mass_report(), self.carafe.mass_report()
        # mass bookkeeping: lattice mass change minus what went through the ports (relative to the water in the tank)
        err_t = (rep_t["current"] - rep_t["initial"]) / self.units_t.rho - port_t
        err_c = (rep_c["current"] - rep_c["initial"]) / self.units_c.rho - float(self.carafe.port_volume[0]) + self._err_prev
        L["t"].append(self.t)
        L["z_nozzle"].append(self.z_nozzle)
        L["z_surface_jet"].append(self.surface_under_jet())
        L["phase"].append(self.phase)
        L["V_tank"].append(mt)
        L["V_carafe"].append(mc)
        L["V_transit"].append(in_transit)
        L["level_carafe"].append(lvl_c)
        L["level_tank"].append(lvl_t)
        L["Q_sink_cmd"].append(f * self.Q)
        # measured volume rates of the control step through the ports
        dt = self.dt
        L["Q_sink"].append((-port_t - self._prev["sink"]) / dt if self.k else 0.0)
        L["Q_src"].append((port_c - self._prev["src"]) / dt if self.k else 0.0)
        self._prev["sink"], self._prev["src"] = -port_t, port_c
        L["mass_rel_tank"].append(err_t / self.V_tank0)
        L["mass_rel_carafe"].append(err_c / self.V_max)
        L["mass_total_rel"].append((mt + mc + in_transit - self.V_tank0) / self.V_tank0)
        # the stream in the lattice (nozzle gap): radius of the liquid cells in the three top layers of the lattice, and of all
        # the liquid above the surface
        rc = np.broadcast_to(self._rc2[:, :, None], fc.shape)
        liq = fc > 0.3
        nzc = fc.shape[2]
        zc = np.arange(nzc) * dx + self.carafe.lo[2] + 0.5 * dx
        lay = slice(max(0, nzc - 3), nzc)
        free = liq[:, :, lay] & (zc[None, None, lay] > self.carafe.lo[2] + lvl_c + 2 * dx)
        L["jet_r_exit"].append(float(rc[:, :, lay][free].max()) if free.any() else 0.0)
        above = liq & (zc[None, None, :] > self.carafe.lo[2] + lvl_c + 2 * dx)
        L["jet_r_max"].append(float(rc[above].max()) if above.any() else 0.0)
        # liquid far from the jet and high above the water: wall splash of the impact (volume above the surface by 80 mm
        # and farther than 30 mm from the axis), and liquid above the surface in the three layers under the lid beyond the hole (r > 25 mm)
        L["splash_high_ml"].append(1e6 * float(fc[(rc > 0.03) & (zc[None, None, :] > self.carafe.lo[2] + lvl_c + 0.08)].sum()) * dx ** 3)
        L["top_wall_ml"].append(1e6 * float(fc[:, :, lay][(rc[:, :, lay] > 0.025) & (zc[None, None, lay] > self.carafe.lo[2] + lvl_c + 2 * dx)].sum()) * dx ** 3)
        L["droplets_g"].append(1e3 * float(dr_c["mass"].sum()))
        L["substeps"].append(int(self.substeps))
        L["wall_s"].append(float(wall))
        L["diag_s"].append(time.perf_counter() - t0)

    def run(self, t_max: float = 120.0, callback=None) -> dict:
        while not self.done and self.t < t_max:
            self.step()
            if callback is not None:
                callback(self)
        return self.arrays()

    def arrays(self) -> dict:
        return {k: (list(v) if k == "phase" else np.asarray(v)) for k, v in self.log.items()}

    def success(self) -> bool:
        if self.phase != "done" or self.failed is not None:
            return False
        V = self.log["V_carafe"][-1]
        return abs(V - self.V_max) < 0.03 * self.V_max and abs(self.log["mass_total_rel"][-1]) < 0.02

    # ------------------------------------------------------------ drawing
    def _static_parts(self):
        from ..rendering.iso_surface import FluidSurface

        if self._static is None:
            out = []
            for name, (rgb, op) in STYLE.items():
                V, F = read_stl(CAD_DIR / f"{name}.stl")
                V = V @ R_WORLD.T + T_WORLD
                out.append(FluidSurface(mesh=_with_normals(V, F), rgb=rgb, opacity=op, specular=0.5, shininess=48.0,
                                        name=name))
            # Opaque bottom plate of the housing (the housing mesh is drawn X-ray): without it the feet under the base show through
            # the translucent housing, and the water of the carafe (which refracts the picture behind it) shows them too.
            m = self.cad["machine_m"]
            z0, z1 = m["feet"] - 0.0025, m["feet"]
            x0, x1, y0, y1 = 0.0, 0.277, 0.0, 0.363
            c = np.array([[x, y, z] for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)], float)
            quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
            F = np.array([t for q in quads for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))])
            Vb = c[F].reshape(-1, 3) @ R_WORLD.T + T_WORLD
            out.append(FluidSurface(mesh=_with_normals(Vb, np.arange(len(Vb)).reshape(-1, 3)), rgb=(0.80, 0.82, 0.84), opacity=1.0,
                                    specular=0.3, shininess=32.0, name="purifier_base_plate"))
            self._static = out
        return self._static

    def line_front(self, t: float | None = None) -> tuple[float, float]:
        """Path lengths of the tail and the front of the water in the line (at time ``t``, default now)."""
        t = self.t if t is None else t
        if t < self.t_pump:
            return 0.0, 0.0
        front = min(self.L_line, self.v_tube * (t - self.t_pump))
        tail = 0.0
        if self.stop_k is not None and t > self.t_stop_actual():
            tail = min(self.L_line, self.v_tube * (t - self.t_stop_actual()))
        return tail, front

    #: droplets kept per saved state
    MAX_DROPLETS = 4096

    def state(self) -> dict:
        """Everything ``build_frame`` draws, as arrays (the video pipeline saves one per frame). The carafe lattice grows by window
        rebuilds: its arrays are padded to the full height ``nz_full`` and ``nz`` says how many layers are real."""
        nz = self.carafe.shape[2]
        fc = np.zeros((self.nx_c, self.nx_c, self.nz_full), np.float32)
        sc = np.zeros(fc.shape, np.uint8)
        fc[:, :, :nz] = np.asarray(self.carafe.fill_fraction, np.float32)
        sc[:, :, :nz] = (np.asarray(self.carafe.flags) & (SOLID | MOVING)) > 0
        d = self.carafe.droplets
        n = min(len(d["mass"]), self.MAX_DROPLETS)
        pos, mass = np.zeros((self.MAX_DROPLETS, 3), np.float32), np.zeros(self.MAX_DROPLETS, np.float32)
        if n:
            pos[:n], mass[:n] = np.asarray(d["position"], np.float32)[:n], np.asarray(d["mass"], np.float32)[:n]
        return {"t": np.float64(self.t), "stop_t": np.float64(self.t_stop_actual() if self.stop_k is not None else np.nan), "q": self.robot.q.copy(), "finger_joint": np.float32(self.robot.finger_joint),
                "z_surf": np.float64(self.surface_under_jet()), "nz": np.int32(nz), "carafe_fill": fc, "carafe_solid": sc,
                "tank_fill": np.asarray(self.tank.fill_fraction, np.float32),
                "tank_solid": ((np.asarray(self.tank.flags) & (SOLID | MOVING)) > 0).astype(np.uint8),
                "n_drop": np.int32(n), "drop_pos": pos, "drop_mass": mass}

    def build_frame(self, state: dict | None = None):
        """:class:`~src.rendering.scene_renderer.PandaFrame`: the CAD parts (housing translucent), the line with
        the water in it moving at ``Q / area``, the nozzle stream, the LBM water of the tank and of the carafe.
        ``state``: a saved :meth:`state` instead of the current one (the lattices are not touched)."""
        from ..rendering.iso_surface import WATER_CLEAR_RGB, FluidSurface
        from ..rendering.particles import ParticleSet
        from ..rendering.scene_renderer import PandaFrame

        dx = self.settings.dx
        st = state
        t = self.t if st is None else float(st["t"])
        if st is not None:    # a sim that only draws: the pump-off time of the saved frame (nan: still on)
            self.stop_k = None if np.isnan(float(st["stop_t"])) else int(round(float(st["stop_t"]) / self.dt)) - 1
        W = lambda P: np.asarray(P, float) @ R_WORLD.T + T_WORLD
        static = self._static_parts()
        fluids = []   # translucent surfaces write depth: inner ones first, the large housing last
        # the line: an empty glass tube, the water in it, tracer beads moving with the water
        tube_w = W(self.path)
        tail, front = self.line_front(t)
        beads = np.zeros((0, 3))
        if front > tail:
            Pw = W(self.sub_line(tail, front))
            V, F = tube_mesh(Pw, 0.37 * self.settings.tube_d, 10, extend=0.3 * self.settings.tube_d)
            fluids.append(FluidSurface(mesh=_with_normals(V, F), rgb=(0.20, 0.50, 0.90), opacity=0.9, specular=0.8,
                                       shininess=96.0, name="Line water"))
            sp = 0.03
            sj = front - sp * np.arange(int(np.floor((front - tail) / sp)) + 1)
            beads = W(self.point_on_line(sj[sj >= tail]))
        particles = []
        if len(beads):
            particles.append(ParticleSet(beads.astype(np.float32), radius=0.0017, rgb=(0.92, 0.97, 1.0), specular=1.0,
                                         shininess=120.0, cast_shadows=False, name="Tracers"))
        # the ballistic stream from the nozzle tip to the water surface
        z_surf = self.surface_under_jet() if st is None else float(st["z_surf"])
        t_on = self.t_src
        t_off = self.t_stop_actual() + self.transit if self.stop_k is not None else None
        if t > t_on:
            z_front = max(self.stream_front(t - t_on), z_surf - 0.002)
            z_tail = self.z_tip if t_off is None or t <= t_off else self.stream_front(t - t_off)
            if z_tail > z_front + 1e-4:
                V, F, N = stream_mesh(self, W, z_tail, z_front)
                fluids.append(FluidSurface(mesh=(V, F, N), rgb=(0.35, 0.62, 0.95), opacity=0.9, specular=0.8, shininess=96.0, name="Stream"))
        V, F = tube_mesh(tube_w, 0.5 * self.settings.tube_d, 12, extend=0.5 * self.settings.tube_d)
        fluids.append(FluidSurface(mesh=_with_normals(V, F), rgb=(0.85, 0.9, 0.95), opacity=0.35, specular=0.6,
                                   shininess=64.0, name="Line"))
        # the LBM water
        for sim, name in ((self.tank, "Tank water"), (self.carafe, "Carafe water")):
            if st is None:
                fill = np.array(sim.fill_fraction, np.float32)
                solid = (np.asarray(sim.flags) & (SOLID | MOVING)) > 0
            else:
                key = "carafe" if sim is self.carafe else "tank"
                fill, solid = np.asarray(st[key + "_fill"], np.float32), np.asarray(st[key + "_solid"]) > 0
                if sim is self.carafe:
                    fill, solid = fill[:, :, :int(st["nz"])], solid[:, :, :int(st["nz"])]
            if sim is self.carafe:    # the stream is the ballistic tube: hide the lattice's own column of it above the pool
                nxc = fill.shape[0]
                near = (self._rc2 < 2.5 * dx)[:, :, None]
                kz = np.arange(fill.shape[2])[None, None, :]
                k_s = int(np.floor((z_surf - sim.lo[2]) / dx)) + 1
                fill = np.where(near & (kz > k_s), np.float32(0.0), fill)
            w = FluidSurface(fill, origin=sim.lo + 0.5 * sim.dx, spacing=sim.dx, solid=solid, smooth=1, upsample=2,
                             look="water", rgb=WATER_CLEAR_RGB, pose=(R_WORLD, T_WORLD), specular=1.0, shininess=90.0,
                             name=name)
            w._fill_volume = float(fill.sum(dtype=np.float64)) * sim.dx ** 3
            w.surface()
            w.absorption_field()
            fluids.append(w)
        fluids += [f for f in static if f.name != "purifier_housing"] + [f for f in static if f.name == "purifier_housing"]
        if st is None:
            d = self.carafe.droplets
            dm, dp = d["mass"], d["position"]
        else:
            n = int(st["n_drop"])
            dm, dp = np.asarray(st["drop_mass"])[:n], np.asarray(st["drop_pos"])[:n]
        # Suppress sub-0.2 mL specks in the image. Keep every droplet in the solver and recorded state.
        visible = dm / self.units_c.rho >= 0.2e-6
        dm, dp = dm[visible], dp[visible]
        if len(dm):
            r = np.cbrt(3.0 * dm / (4.0 * np.pi * self.units_c.rho)).astype(np.float32)
            particles.append(ParticleSet(W(dp).astype(np.float32), radius=r, rgb=WATER_CLEAR_RGB, specular=1.0,
                                         shininess=180.0, cast_shadows=False, name="Droplets"))
        q_arm = self.robot.q.copy() if st is None else np.asarray(st["q"], float)
        fj = self.robot.finger_joint if st is None else float(st["finger_joint"])
        return PandaFrame(q_arm=q_arm, nodes_left=np.zeros((0, 3)), nodes_right=np.zeros((0, 3)),
                          umag_left=np.zeros(0), umag_right=np.zeros(0), object_center=np.zeros(3), object_R=np.eye(3),
                          object_size=np.full(3, 0.01), finger_opening=fj, draw_object=False,
                          particles=particles, fluids=fluids, arrows=[])

    def describe(self) -> dict:
        s = self.settings
        return {"model": "free-surface LBM (D3Q19 TRT + Smagorinsky), two lattices, mass source and sink ports",
                "backend": self.carafe.backend, "backend_label": self.carafe.backend_label, "dx": s.dx, "dx_tank": s.dx_tank,
                "cells_carafe": [self.nx_c, self.nx_c, self.nz_full], "cells_carafe_now": list(self.carafe.shape), "cells_tank": list(self.tank.shape),
                "cells_total": int(self.nx_c ** 2 * self.nz_full + np.prod(self.tank.shape)),
                "dt_carafe": self.units_c.dt, "dt_tank": self.units_t.dt, "steps_per_control_carafe": self.n_c,
                "steps_per_control_tank": self.n_t, "control_dt": self.dt, "mach_carafe": self.units_c.mach,
                "u_char_carafe": s.u_char, "flow_lpm": s.flow_lpm, "Q_m3_s": self.Q, "v_inlet_lattice_m_s": self.v_in,
                "inlet_cells": self.n_hole, "inlet_radius_m": self.r_hole, "nozzle_d_m": self.d0, "nozzle_v0_m_s": self.v0,
                "nozzle_gap_m": [s.nozzle_gap_min, s.nozzle_gap_max], "sink_cells": self.n_sink,
                "v_sink_m_s": self.v_sink, "tank_depth_m": s.tank_depth, "V_tank0_ml": 1e6 * self.V_tank0,
                "line_length_m": self.L_line, "tube_d_m": s.tube_d, "tube_speed_m_s": self.v_tube,
                "transit_s": self.transit, "carafe_max_ml": s.max_ml, "level_max_mm": 1e3 * self.level_max,
                "smagorinsky": s.smagorinsky, "tau_carafe": self.units_c.tau, "rho": self.units_c.rho}
