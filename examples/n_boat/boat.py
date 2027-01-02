#!/usr/bin/env python
"""Boats on waves. Default (``--vessel wamv``): the WAM-V 16 USV, a real vessel with a public model (the Virtual RobotX
simulator's mesh and parameters), at full scale on a short autonomous mission in an irregular, multi-directional sea, with
its reduced model (real time): examples/n_boat/wamv_mission.py.

``--vessel wigley``: the validation case of the engine, a self-propelled 1 m model (Wigley III hull form of Journee 1992,
ballasted for transverse stability) in regular waves made by a piston wavemaker in a basin computed with the project's
free-surface lattice Boltzmann engine (D3Q19, TRT, Smagorinsky LES, wall-stress wall model), 6 degrees of freedom, two-way
coupled (pressure integrated over the exact hull surface; the lattice sees the hull as boxes), or (default of this case) its
reduced model in the irregular sea. Propeller: actuator disk (Hough & Ordway thrust distribution) with a speed autopilot;
rudder: MMG normal-force lifting surface fed by the lattice velocity, with a course autopilot.

    python examples/n_boat/boat.py                               # WAM-V mission (reduced model) -> results/wamv_mission/
    python examples/n_boat/boat.py --video                       # + states/, clips/, video_clean.mp4, video_detailed.mp4
    python examples/n_boat/boat.py --clips-only                  # steps 2 and 3 from the saved states (drawing changes)
    python examples/n_boat/boat.py --interactive                 # live window
    python examples/n_boat/boat.py --vessel wigley [--video]     # Wigley validation case, reduced model -> results/wigley_rom/
    python examples/n_boat/boat.py --vessel wigley --full        # Wigley, LBM basin -> results/wigley_lbm/
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from src.marine import waves  # noqa: E402
from src.marine.coupling import FloatingBody  # noqa: E402
from src.marine.hull import Wigley  # noqa: E402
from src.marine.propulsion import ActuatorDisk, Rudder  # noqa: E402
from src.marine.rigid import RigidBody, rotvec  # noqa: E402

RHO, G = 1000.0, 9.81
OUT = HERE / "results"
PHASES = ["Start", "Head seas", "Turn to port", "Beam seas", "Manual"]
PHASE_RGB = {"Start": (64, 138, 156), "Head seas": (47, 125, 225), "Turn to port": (232, 128, 32),
             "Beam seas": (34, 166, 110), "Manual": (130, 96, 230)}


@dataclass
class SailSettings:
    dx: float = 0.0125
    length: float = 8.0
    width: float = 5.0
    depth: float = 0.5
    air: float = 0.13
    wavelength: float = 1.25       # lambda / L = 1.25 (Journee's range)
    amplitude: float = 0.020       # zeta_a [m] (H = 40 mm, H / lambda = 3.2 %: moderate, below the Stokes limit of about 14 %)
    side_zone: float = 0.5
    hull_L: float = 1.0
    kg_over_d: float = 0.5         # ballast: KG = 0.5 d (Journee's KG = 0.907 d leaves GM_T < 0; free roll needs GM_T > 0)
    speed: float = 0.6             # autopilot speed [m/s] (Fn = 0.19)
    t_start: float = 0.5           # the propeller starts
    t_turn: float = 6.0            # rudder hard over
    turn_heading: float = 90.0     # [deg] change of course (to beam seas) before the course autopilot takes over again
    rudder_deg: float = 30.0
    duration: float = 13.0
    x0: float = 5.4                # start position (bow towards the paddle: head seas)
    y0: float = 3.4
    wall_margin: float = 0.9       # the run stops when the hull centre comes this close to a side or end wall [m]
    c_lat: float = 0.05
    smagorinsky: float = 0.17
    wall_model: bool = True
    implicit: bool = True          # sub-iterated coupling: the sway and yaw added masses are about twice the boat's (research.md)
    # boat-following window (src/marine/window.py): the lattice moves with the boat, the incident wave is imposed in forcing
    # zones along its rim (no paddle, no basin walls); the wave has the lattice's own wavenumber at the paddle frequency
    # sea: "irregular" (default, user 2026-11-23): JONSWAP spectrum with cos-2s spreading (src/marine/seastate.py), a full-scale
    # sea state Froude-scaled to the 1 m model; "regular": the single wave above (wavelength, amplitude)
    sea: str = "irregular"
    sea_scale: float = 100.0       # the 1 m model represents a 100 m ship
    Hs_full: float = 2.5           # [m] full scale (WMO sea state 4 to 5 boundary)
    Tp_full: float = 8.5           # [s] full scale
    sea_gamma: float = 3.3
    sea_s: float = 10.0            # cos-2s spreading parameter (wind waves)
    sea_dir: float = 0.0           # mean direction the waves travel towards [rad]: +x, so the boat (heading -x) starts in head seas
    sea_n: int = 120
    sea_seed: int = 20261123
    rom_nonlinear: bool = True    # reduced model, regular waves: body-nonlinear hydrostatics and Froude-Krylov force (src/marine/hydro_nl.py);
    # irregular sea: linear (the nonlinear pressure integration over 120 components costs about 20 ms a step: not real time)
    window: bool = False
    window_L: float = 4.0
    window_W: float = 3.0
    window_zone: float = 0.8
    omega2_ratio: float = 0.9719   # omega_lat^2 / (g k tanh kh): standing_wave.py at dx 12.5 mm, lambda 1.25 m


def sea_state(s: SailSettings):
    from src.marine.seastate import SeaState
    return SeaState.from_full_scale(s.Hs_full, s.Tp_full, s.sea_scale, gamma=s.sea_gamma, mean_dir=s.sea_dir, s=s.sea_s, n=s.sea_n,
                                    seed=s.sea_seed, depth=s.depth)


class SailSim:
    def __init__(self, s: SailSettings):
        self.s = s
        if s.sea == "irregular" and not s.window:
            raise ValueError("the LBM basin's piston makes regular, long-crested waves only: use --window for the irregular sea, or --sea regular")
        hull = Wigley.model("III", L=s.hull_L)
        hull.KG = s.kg_over_d * hull.d
        self.hull = hull
        hs = hull.hydrostatics()
        self.hs = hs
        lam = s.wavelength
        k = 2 * math.pi / lam
        om = math.sqrt(G * k * math.tanh(k * s.depth))
        self.k, self.omega = k, om
        c_rel = om / k + s.speed
        from src.marine.lbm_tools import CellOps, HeightField, WallPressure  # noqa: PLC0415
        from src.marine.tank import TankSettings, WaveTank  # noqa: PLC0415

        ts = TankSettings(depth=s.depth, length=s.length, air=s.air, width=s.width, dx=s.dx, period=2 * math.pi / om,
                          height=2 * s.amplitude, c_lat=s.c_lat * (om / k) / c_rel, zone=1.6 * lam, zone_gamma=math.pi * om,
                          piston_x=0.15, smagorinsky=s.smagorinsky, zone_side=s.side_zone, init_wave=True)
        m = RHO * hs["V"]
        self.mass = m
        kxx, kyy = 0.40 * hull.B, hull.kyy
        I = np.diag([m * kxx ** 2, m * kyy ** 2, m * kyy ** 2])
        # Soding added-mass estimates: heave and pitch from Capytaine (examples/n_boat/results/capytaine), the others from
        # slender-body strip estimates (sway rho pi d^2 L / 2 per side pair, yaw A22 L^2 / 12, roll 0.2 I, surge 0.05 m);
        # the converged state does not depend on them
        A22 = RHO * math.pi * hull.d ** 2 * hull.L / 2
        A = np.diag([0.05 * m, A22, 0.85 * m, 0.2 * I[0, 0], 0.77 * I[1, 1], A22 * hull.L ** 2 / 12])
        R0 = rotvec(np.array([0.0, 0.0, math.pi]))
        x0 = np.array([s.x0, s.y0, s.depth - hull.d + hull.KG])
        self.body = RigidBody(m, I, hull.boxes(s.dx), x0, R0, dof=(1, 1, 1, 1, 1, 1), added_mass=A)
        ts.init_exclude = self.body.box_arrays()
        ts.extra_obstacles = self.body.box_arrays()
        if s.window:
            from src.marine.window import WindowTank
            ts.wavemaker, ts.length, ts.width, ts.zone, ts.zone_side = False, s.window_L, s.window_W, s.dx, 0.0
            k_lat = k
            for _ in range(50):   # the wavenumber the lattice carries at the paddle frequency (its own dispersion)
                f_ = s.omega2_ratio * G * k_lat * math.tanh(k_lat * s.depth) - om * om
                k_lat -= f_ / (s.omega2_ratio * G * (math.tanh(k_lat * s.depth) + k_lat * s.depth / math.cosh(k_lat * s.depth) ** 2))
            self.k_lat = k_lat
            # the basin's wave eta = a cos(k (x - x_p) - omega t), piston at x_p = 0.15 m; or the irregular sea's components
            wv = [(s.amplitude, om, k_lat, 0.0, -k_lat * 0.15)]
            if s.sea == "irregular":
                def klat(w_):
                    kk = w_ * w_ / G
                    for _ in range(50):
                        f_ = s.omega2_ratio * G * kk * math.tanh(kk * s.depth) - w_ * w_
                        kk -= f_ / (s.omega2_ratio * G * (math.tanh(kk * s.depth) + kk * s.depth / math.cosh(kk * s.depth) ** 2))
                    return kk
                wv = [(a_, w_, klat(w_), c_, p_) for a_, w_, k_, c_, p_ in sea_state(s).components()]
            self.tank = WindowTank(ts, wv, (s.x0 - 0.5 * s.window_L, s.y0 - 0.5 * s.window_W), s.window_zone, math.pi * om)
        else:
            self.tank = WaveTank(ts)
        self.tank.eng.wall_model = 1 if s.wall_model else 0
        P, N, Ar = hull.surface(nx=int(round(hull.L / (0.5 * s.dx))), nz=max(8, int(round(hull.d / (0.5 * s.dx)))),
                                nzf=max(4, int(round(hull.freeboard / (0.5 * s.dx)))))
        self.wpres = WallPressure(self.tank.eng, P, N, Ar, RHO, self.tank.units.pressure_scale)
        self.fb = FloatingBody(self.tank, self.body, self.wpres)
        self.fb.implicit = s.implicit
        self.ops = CellOps(self.tank.eng)
        z_wl = hull.d - hull.KG
        self.prop = ActuatorDisk(centre_b=np.array([-0.5 * hull.L - 0.03, 0.0, z_wl - 0.6 * hull.d]), diameter=0.045)
        self.rudder = Rudder(centre_b=np.array([-0.5 * hull.L - 0.075, 0.0, z_wl - 0.5 * hull.d]), span=0.05, chord=0.04)
        self.fb.extra = [self._prop_force, self._rudder_force]
        self.hf = HeightField(self.tank.eng, step=2)
        # autopilots
        self.u_int = 0.0
        self.target_speed = s.speed
        self.heading_cmd = math.degrees(self.heading())
        self.turn_from = None
        self.manual = False
        self.phase = PHASES[0]
        self.log = {k: [] for k in ("t", "x", "y", "z", "roll", "pitch", "heading", "u", "thrust", "delta", "U_R", "F_N", "Fx", "Fy")}
        self.t_phys = 0.0

    # ------------------------------------------------------------------ geometry helpers
    def heading(self) -> float:
        ex = self.body.R[:, 0]
        return math.atan2(ex[1], ex[0])

    def roll_pitch(self):
        R = self.body.R
        pitch = -math.asin(max(-1.0, min(1.0, R[2, 0])))
        roll = math.atan2(R[2, 1], R[2, 2])
        return roll, pitch

    def forward_speed(self) -> float:
        return float(self.body.v @ self.body.R[:, 0])

    # ------------------------------------------------------------------ propulsion (called by the coupling after each step)
    def _prop_force(self, fb):
        F, T, _ = self.prop.apply(self.ops, self.body, self.tank.dt_ctrl, self.tank.units)
        return F, T

    def _rudder_force(self, fb):
        self.rudder.update_angle(self.tank.dt_ctrl)
        F, T, _ = self.rudder.apply(self.ops, self.body, self.tank.dt_ctrl, self.tank.units)
        return F, T

    # ------------------------------------------------------------------ autopilots and script
    def control(self) -> None:
        s, t, dt = self.s, self.tank.t, self.tank.dt_ctrl
        u = self.forward_speed()
        # speed: PI on the thrust (the propeller's revolutions in practice), feed-forward from a resistance estimate
        if t < s.t_start:
            self.prop.thrust = 0.0
            self.u_int = 0.0
        else:
            ramp = min(1.0, (t - s.t_start) / 1.5)
            e = ramp * self.target_speed - u
            self.u_int = float(np.clip(self.u_int + e * dt, -2.0, 2.0))
            T_ff = 0.5 * RHO * (ramp * self.target_speed) ** 2 * 0.1 * 0.008
            self.prop.thrust = float(np.clip(T_ff + 6.0 * e + 6.0 * self.u_int, 0.0, 3.0))
        if self.manual:
            self.phase = "Manual"
            return
        psi = math.degrees(self.heading())
        if t < s.t_start + 0.5:
            self.phase = "Start"
        elif t < s.t_turn:
            self.phase = "Head seas"
        elif self.phase in ("Head seas", "Start"):
            self.phase = "Turn to port"
            self.turn_from = psi
        if self.phase == "Turn to port":
            self.rudder.command = math.radians(s.rudder_deg)
            turned = (psi - self.turn_from + 540.0) % 360.0 - 180.0
            if turned < 0:
                turned += 360.0
            if turned >= s.turn_heading and turned < 300.0:
                self.phase = "Beam seas"
                self.heading_cmd = psi
        if self.phase in ("Head seas", "Start", "Beam seas"):
            # course autopilot: PD on the heading error
            err = (self.heading_cmd - psi + 540.0) % 360.0 - 180.0
            r = math.degrees(self.body.w[2])
            self.rudder.command = math.radians(float(np.clip(1.5 * err - 0.4 * r, -s.rudder_deg, s.rudder_deg)))

    def step(self) -> None:
        self.control()
        t0 = time.perf_counter()
        if self.s.window:
            self.tank.follow(self.body.x)
        self.fb.step()
        self.t_phys += time.perf_counter() - t0
        b = self.body
        roll, pitch = self.roll_pitch()
        L = self.log
        L["t"].append(self.tank.t); L["x"].append(b.x[0]); L["y"].append(b.x[1]); L["z"].append(b.x[2] - (self.s.depth - self.hull.d + self.hull.KG))
        L["roll"].append(math.degrees(roll)); L["pitch"].append(math.degrees(pitch)); L["heading"].append(math.degrees(self.heading()))
        L["u"].append(self.forward_speed()); L["thrust"].append(self.prop.thrust); L["delta"].append(math.degrees(self.rudder.delta))
        L["U_R"].append(self.rudder.U_R); L["F_N"].append(self.rudder.F_N); L["Fx"].append(self.fb.F[0]); L["Fy"].append(self.fb.F[1])

    @property
    def t(self) -> float:
        return self.tank.t

    def rtf(self) -> float:
        return self.tank.t / max(self.t_phys, 1e-9)

    def frame_state(self) -> dict:
        b = self.body
        roll, pitch = self.roll_pitch()
        return {"t": np.float32(self.t), "x": b.x.astype(np.float32), "R": b.R.astype(np.float32), "H": self.hf.read().astype(np.float32),
                "delta": np.float32(self.rudder.delta),
                "scalars": np.array([self.forward_speed(), self.prop.thrust, math.degrees(self.rudder.delta), math.degrees(self.heading()),
                                     math.degrees(roll), math.degrees(pitch), 1e3 * self.log["z"][-1] if self.log["z"] else 0.0,
                                     self.rudder.U_R, self.rudder.F_N, self.rtf(), PHASES.index(self.phase)], np.float32)}

    def describe(self) -> dict:
        tk = self.tank
        return {"cells": [tk.nx, tk.ny, tk.nz], "n_cells": int(tk.nx * tk.ny * tk.nz), "dx": self.s.dx, "dt": tk.units.dt,
                "boxes": len(self.body.parts), "surface_points": int(self.wpres.P), "mass": self.mass, "hydrostatics": self.hs,
                "GM_T": self.hs["GM_T"], "wave": {"lambda": self.s.wavelength, "zeta_a": self.s.amplitude, "omega": self.omega,
                                                    "T": 2 * math.pi / self.omega}, "hull": {"L": self.hull.L, "B": self.hull.B, "d": self.hull.d,
                                                                                           "KG": self.hull.KG, "freeboard": self.hull.freeboard},
                "propeller_D": self.prop.diameter, "rudder": {"span": self.rudder.span, "chord": self.rudder.chord, "f_alpha": self.rudder.f_alpha},
                "wall_model": self.s.wall_model, "coupling": "implicit" if self.s.implicit else "explicit (Soding)"}


class SailROM:
    """The reduced model of the same boat and scenario (the default path; src/marine/reduced.py): Cummins seakeeping with
    Capytaine's coefficients, MMG manoeuvring terms and viscous roll damping identified from the LBM runs
    (examples/n_boat/results/rom/coefficients.json). Open sea: the incident wave of the basin, no walls. Real time."""

    def __init__(self, s: SailSettings, dt: float = 0.01):
        from src.marine.reduced import BoatROM, Coefficients

        self.s = s
        cp = OUT / "rom" / "coefficients.json"
        coef = Coefficients.load(cp) if cp.exists() else Coefficients()
        self.coef = coef
        v2 = OUT / "capytaine" / "boat_kg0.5_h0.5_v2.json"   # converged mesh with lid, Froude-Krylov part stored (research.md)
        self.rom = BoatROM(v2 if v2.exists() else OUT / "capytaine" / "boat_kg0.5_h0.5.json", coef, dt=dt)
        if s.rom_nonlinear and v2.exists() and s.sea == "regular":
            self.rom.set_nonlinear(True)   # hydrostatics and Froude-Krylov over the instantaneous wetted hull
        if (OUT / "capytaine" / "strips_heave.json").exists():
            self.rom.enable_added_resistance(OUT / "capytaine" / "strips_heave.json")   # Gerritsma & Beukelman (1972)
        self.rom.eta[:] = [s.x0, s.y0, 0.0, 0.0, 0.0, math.pi]
        lam = s.wavelength
        k = 2 * math.pi / lam
        om = math.sqrt(G * k * math.tanh(k * s.depth))
        self.k, self.omega = k, om
        if s.sea == "irregular":
            self.sea = sea_state(s)
            self.rom.set_sea(self.sea.components())
        else:
            self.rom.add_wave(s.amplitude, om, 0.0, phase=-k * 0.15)   # eta = a cos(k (x - 0.15) - omega t), as the LBM basin
        hull = Wigley.model("III", L=s.hull_L)
        hull.KG = s.kg_over_d * hull.d
        self.hull = hull
        self.hs = hull.hydrostatics()
        self.mass = RHO * self.hs["V"]
        self.target_speed = s.speed
        self.heading_cmd = 180.0
        self.turn_from = None
        self.manual = False
        self.phase = PHASES[0]
        self.u_int = 0.0
        self.delta_cmd = 0.0
        self.rate = math.radians(20.0)
        self.thrust = 0.0
        self.log = {k_: [] for k_ in ("t", "x", "y", "z", "roll", "pitch", "heading", "u", "thrust", "delta", "U_R", "F_N")}
        self.t_phys = 0.0
        self.hf_dx = 2 * s.dx
        self.hf_n = (int(round(s.width / self.hf_dx)), int(round(s.length / self.hf_dx)))
        self.prop = type("P", (), {"diameter": 0.045})()
        self.rudder = type("Rd", (), {"span": 0.05, "chord": 0.04, "f_alpha": 6.13 * 1.25 / 3.5,
                                      "centre_b": np.array([-0.5 * hull.L - 0.075, 0.0, hull.d - hull.KG - 0.5 * hull.d])})()

    @property
    def t(self) -> float:
        return self.rom.t

    def heading(self) -> float:
        return self.rom.eta[5]

    def roll_pitch(self):
        return self.rom.eta[3], self.rom.eta[4]

    def forward_speed(self) -> float:
        return float(self.rom.nu[0])

    def rtf(self) -> float:
        return self.rom.t / max(self.t_phys, 1e-9)

    def control(self) -> None:
        s, t, dt = self.s, self.rom.t, self.rom.dt
        u = self.forward_speed()
        if t < s.t_start:
            self.thrust, self.u_int = 0.0, 0.0
        else:
            ramp = min(1.0, (t - s.t_start) / 1.5)
            e = ramp * self.target_speed - u
            self.u_int = float(np.clip(self.u_int + e * dt, -2.0, 2.0))
            T_ff = 0.5 * RHO * (ramp * self.target_speed) ** 2 * 0.1 * 0.008
            self.thrust = float(np.clip(T_ff + 6.0 * e + 6.0 * self.u_int, 0.0, 3.0))
        if not self.manual:
            psi = math.degrees(self.heading())
            if t < s.t_start + 0.5:
                self.phase = "Start"
            elif t < s.t_turn:
                self.phase = "Head seas"
            elif self.phase in ("Head seas", "Start"):
                self.phase = "Turn to port"
                self.turn_from = psi
            if self.phase == "Turn to port":
                self.delta_cmd = math.radians(s.rudder_deg)
                turned = (psi - self.turn_from) % 360.0
                if s.turn_heading <= turned < 300.0:
                    self.phase = "Beam seas"
                    self.heading_cmd = psi
            if self.phase in ("Head seas", "Start", "Beam seas"):
                err = (self.heading_cmd - psi + 540.0) % 360.0 - 180.0
                r = math.degrees(self.rom.nu[5])
                self.delta_cmd = math.radians(float(np.clip(1.5 * err - 0.4 * r, -s.rudder_deg, s.rudder_deg)))
        else:
            self.phase = "Manual"
        self.rom.delta += float(np.clip(self.delta_cmd - self.rom.delta, -self.rate * dt, self.rate * dt))
        self.rom.thrust = self.thrust

    def step(self) -> None:
        t0 = time.perf_counter()
        self.control()
        self.rom.step()
        self.t_phys += time.perf_counter() - t0
        r = self.rom
        L = self.log
        L["t"].append(r.t); L["x"].append(r.eta[0]); L["y"].append(r.eta[1]); L["z"].append(r.eta[2])
        L["roll"].append(math.degrees(r.eta[3])); L["pitch"].append(math.degrees(r.eta[4])); L["heading"].append(math.degrees(r.eta[5]))
        L["u"].append(r.nu[0]); L["thrust"].append(self.thrust); L["delta"].append(math.degrees(r.delta))
        L["U_R"].append(r.last.get("U_R", 0.0)); L["F_N"].append(r.last.get("F_N", 0.0))

    def pose(self):
        r = self.rom
        x = np.array([r.eta[0], r.eta[1], self.s.depth - self.hull.d + self.hull.KG + r.eta[2]])
        return x, r.rotation()

    def frame_state(self) -> dict:
        x, R = self.pose()
        ny, nx = self.hf_n
        h = self.hf_dx
        ox = math.floor((x[0] - 0.5 * nx * h) / h) * h
        oy = math.floor((x[1] - 0.5 * ny * h) / h) * h
        X = ox + (np.arange(nx) + 0.5) * h
        Y = oy + (np.arange(ny) + 0.5) * h
        H = self.s.depth + self.rom.wave_elevation(X[None, :], Y[:, None], self.rom.t)
        roll, pitch = self.roll_pitch()
        return {"t": np.float32(self.t), "x": x.astype(np.float32), "R": R.astype(np.float32), "H": np.asarray(H, np.float32),
                "origin": np.array([ox, oy], np.float32), "delta": np.float32(self.rom.delta),
                "scalars": np.array([self.forward_speed(), self.thrust, math.degrees(self.rom.delta), math.degrees(self.heading()),
                                     math.degrees(roll), math.degrees(pitch), 1e3 * self.rom.eta[2], self.rom.last.get("U_R", 0.0),
                                     self.rom.last.get("F_N", 0.0), self.rtf(), PHASES.index(self.phase)], np.float32)}

    def describe(self) -> dict:
        return {"mode": "rom", "cells": [0, 0, 0], "n_cells": 0, "dx": self.s.dx, "dt": self.rom.dt, "mass": self.mass, "hydrostatics": self.hs,
                "GM_T": self.hs["GM_T"], "wave": {"lambda": self.s.wavelength, "zeta_a": self.s.amplitude, "omega": self.omega, "T": 2 * math.pi / self.omega},
                "hull": {"L": self.hull.L, "B": self.hull.B, "d": self.hull.d, "KG": self.hull.KG, "freeboard": self.hull.freeboard},
                "propeller_D": 0.045, "rudder": {"span": 0.05, "chord": 0.04, "f_alpha": 6.13 * 1.25 / 3.5},
                "coefficients": self.coef.__dict__, "kernel_order": 8,
                "sea": (self.sea.record() if self.s.sea == "irregular" else {"type": "regular"}),
                "drawn": ("incident sea (sum of the linear components) only; no radiated or diffracted waves, no wake")}


# ------------------------------------------------------------------------------------------------ drawing
RUDDER_CENTRE_B = None   # set from the run's metadata (the rudder plate centre in the body frame)


def make_renderer(sim_desc, hull, s: SailSettings, hf_shape, rudder_dims, open_sea: bool = False, rudder_centre_b=None):
    """The hull mesh carries a stern bracket at deck height out to the rudder stock (drawing only: the physics has the rudder as a
    lifting surface rigidly attached to the hull, 75 mm aft of the stern, with nothing in the water between); the rudder mesh is
    the plate with its stock up to the bracket, in the rudder frame whose origin is the plate centre, the axis it turns about
    in the physics (src/marine/propulsion.py, Rudder.apply)."""
    from src.marine.render import BoatRenderer, wigley_mesh
    from src.rendering import meshes as M

    span, chord = rudder_dims
    rb = np.asarray(rudder_centre_b if rudder_centre_b is not None else [-0.5 * hull.L - 0.075, 0.0, 0.0], float)
    z_deck = hull.d - hull.KG + hull.freeboard            # deck height above the CoG (body frame)
    stock_h = z_deck - 0.003 - (rb[2] + 0.5 * span)
    parts = [M.box((0.0, 0.0, 0.0), (chord, 0.004, span)), M.box((0.0, 0.0, 0.5 * span + 0.5 * stock_h), (0.005, 0.005, stock_h))]
    rud = M.merge(parts)
    rud.colors = np.tile([0.25, 0.25, 0.28], (len(rud.vertices), 1))
    hm = wigley_mesh(hull)
    xs = -0.5 * hull.L
    br = M.box((0.5 * (xs + rb[0] - 0.006), 0.0, z_deck - 0.003), (xs - rb[0] + 0.006 + 0.01, 0.008, 0.006))
    br.colors = np.tile([0.25, 0.25, 0.28], (len(br.vertices), 1))
    hm = M.merge([hm, br])
    return BoatRenderer((s.length, s.width), s.depth, hf_shape, 2 * s.dx, hm, rudder_mesh=rud,
                        cell_dx=None if open_sea else s.dx, open_sea=open_sea)


class FollowCamera:
    """Camera that follows the boat smoothly (exponential smoothing of the position and the heading; no jumps)."""

    def __init__(self, x0, heading0, tau: float = 1.2):
        from src.rendering.scene_renderer import FreeCamera

        self.p = np.asarray(x0, float).copy()
        self.h = float(heading0)
        self.tau = tau
        self.cam = FreeCamera(lookat=self.p.copy(), distance=1.9, azimuth=0.0, elevation=-20.0, fovy=45.0)

    def update(self, x, heading, dt):
        a = 1.0 - math.exp(-dt / self.tau)
        self.p += a * (np.asarray(x, float) - self.p)
        d = (heading - self.h + math.pi) % (2 * math.pi) - math.pi
        self.h += 0.5 * a * d
        self.cam.lookat = self.p + np.array([0.0, 0.0, -0.05])
        self.cam.azimuth = math.degrees(self.h) + 35.0   # looking forward along the course, from behind and to starboard
        return self.cam


def panel_rows(sc, t, desc, phase, loaded=True):
    from src.rendering.status_panel import DIM_RGB, Cell, Row

    u, thrust, delta, heading, roll, pitch, heave, U_R, F_N, rtf, _ = [float(v) for v in sc]
    nx, ny, nz = desc["cells"]
    rom = desc.get("mode") == "rom"
    sea = desc.get("sea", {})
    irr = sea.get("type", "irregular") != "regular" and "Hs" in sea
    water = (Row("Water", [Cell("reduced model (Cummins + MMG)")],
                 note="coefficients: Capytaine and LBM runs\nsurface drawn: incident sea only (linear),\nno radiated or diffracted waves, no wake") if rom else
             Row("Water", [Cell("LBM D3Q19, free surface")],
                 note=f"TRT + Smagorinsky LES, wall model\ndx {1e3 * desc['dx']:.1f} mm, {nx}x{ny}x{nz} cells"))
    return [Row("Time", [Cell(f"{t:.2f} s")]),
            Row("Action", [Cell(phase, badge=PHASE_RGB.get(phase, (96, 106, 120)))]),
            Row("Simulated", [Cell("1 m self-propelled model in waves")],
                note=f"Wigley III hull, {desc['mass']:.2f} kg, KG {1e3 * desc['hull']['KG']:.0f} mm, GM_T {1e3 * desc['GM_T']:.0f} mm\n" +
                     (f"irregular sea: JONSWAP Hs {1e3 * sea['Hs']:.0f} mm, Tp {sea['Tp']:.2f} s,\n"
                      f"cos-2s spreading s {sea['s']:g}, {sea['n']} components\n"
                      f"(1:{sea['scale']:.0f} of Hs {sea['Hs_full_scale']:.1f} m, Tp {sea['Tp_full_scale']:.1f} s)" if irr else
                      f"regular waves lambda {desc['wave']['lambda']:.2f} m, H {2e3 * desc['wave']['zeta_a']:.0f} mm, T {desc['wave']['T']:.2f} s"),
                rule=True),
            water,
            Row("Speed", [Cell(f"{u:.2f} m/s"), Cell(f"Fn {u / math.sqrt(G * desc['hull']['L']):.2f}", DIM_RGB, font="small")]),
            Row("Thrust", [Cell(f"{thrust:.2f} N")], note="actuator disk, D 45 mm"),
            Row("Rudder", [Cell(f"{delta:+.1f} deg"), Cell(f"F_N {F_N:+.2f} N", DIM_RGB, font="small")]),
            Row("Heading", [Cell(f"{heading % 360.0:.0f} deg")]),
            Row("Roll / pitch", [Cell(f"{roll:+.1f} deg"), Cell(f"{pitch:+.1f} deg")]),
            Row("Heave", [Cell(f"{heave:+.1f} mm")]),
            Row("Sim speed", [Cell(f"{rtf:.3f}x real time" if rtf < 100 else f"{rtf:.0f}x real time")],
                note="physics only, no rendering" + ("; machine shared (loaded)" if loaded else ""), rule=True)]


def render_clips(run_dir: Path, size=(1920, 1080), fps=30.0):
    """Step 2: clips/main_clean.mp4 and clips/main_detailed.mp4 from the saved states (no physics)."""
    from src.marine.hull import Wigley
    from src.rendering.status_panel import StatusPanel
    from src.utils import video_pipeline as vp

    rd = vp.StateReader(run_dir / "states")
    meta = rd.index["meta"]
    s = SailSettings(**meta["settings"])
    hull = Wigley.model("III", L=s.hull_L)
    hull.KG = s.kg_over_d * hull.d
    f0 = rd.frame(0)
    rom = meta["desc"].get("mode") == "rom"
    rud_b = np.array(meta["rudder_centre_b"])
    rend = make_renderer(meta["desc"], hull, s, f0["H"].shape, (meta["desc"]["rudder"]["span"], meta["desc"]["rudder"]["chord"]), open_sea=rom,
                         rudder_centre_b=rud_b)
    x0 = f0["x"]
    cam = FollowCamera(x0, math.atan2(f0["R"][1, 0], f0["R"][0, 0]))
    panel = StatusPanel()
    times = rd.index["times"]
    with vp.ClipWriter(run_dir / "clips/main_clean.mp4", fps=fps) as wc, vp.ClipWriter(run_dir / "clips/main_detailed.mp4", fps=fps) as wd:
        for i in range(rd.n):
            f = rd.frame(i)
            R = f["R"].astype(np.float64)
            x = f["x"].astype(np.float64)
            d = float(f["delta"])
            Rr = R @ np.array([[math.cos(-d), -math.sin(-d), 0], [math.sin(-d), math.cos(-d), 0], [0, 0, 1.0]])
            Tr = np.eye(4); Tr[:3, :3] = Rr; Tr[:3, 3] = x + R @ rud_b
            rend.set_state(f["H"].astype(np.float64), x, R, Tr, origin=tuple(f["origin"]) if "origin" in f else (0.0, 0.0))
            c = cam.update(x, math.atan2(R[1, 0], R[0, 0]), 1.0 / fps if i else 1e-9)
            img = rend.render(size[0], size[1], c)
            wc.write(img)
            phase = PHASES[int(round(float(f["scalars"][-1])))]
            wd.write(panel.draw(img.copy(), panel_rows(f["scalars"], times[i], meta["desc"], phase)))
            if i % 100 == 0:
                print(f"  frame {i}/{rd.n}", flush=True)


def assemble(run_dir: Path, fps=30.0):
    from src.utils import video_pipeline as vp

    for kind in ("clean", "detailed"):
        r = vp.assemble([vp.Cut(str(run_dir / f"clips/main_{kind}.mp4"))], run_dir / f"video_{kind}.mp4", fps=fps)
        print(f"  video_{kind}.mp4: {r['frames']} frames, {r['seconds']:.2f} s")


# ------------------------------------------------------------------------------------------------ runs
def run(args):
    s = SailSettings(dx=args.dx, duration=args.duration, wall_model=not args.no_wall_model, implicit=not args.explicit, window=args.window)
    if args.sea is not None:
        s.sea = args.sea
    elif args.full and not args.window:
        s.sea = "regular"   # the basin's piston makes regular waves only
    if args.amplitude is not None:
        s.amplitude = args.amplitude
        s.sea = "regular"
    if args.t_turn is not None:
        s.t_turn = args.t_turn
    if args.turn_heading is not None:
        s.turn_heading = args.turn_heading
    if args.window:
        s.window_L, s.window_W = args.window_size
        if args.omega2_ratio is not None:
            s.omega2_ratio = args.omega2_ratio
    sim = SailSim(s) if args.full else SailROM(s)
    desc = sim.describe()
    run_dir = OUT / (args.case or ("wigley_lbm" if args.full else "wigley_rom"))
    run_dir.mkdir(parents=True, exist_ok=True)
    print(json.dumps({k: v for k, v in desc.items() if k != "hydrostatics"}, default=float), flush=True)
    fps = 30.0
    writer = None
    times, phase_ids = [], []
    if args.video or args.states:
        from src.utils import video_pipeline as vp

        writer = vp.StateWriter(run_dir / "states", chunk_frames=60)
    next_frame = 0.0
    t_wall0 = time.perf_counter()
    stop = ""
    while sim.t < s.duration - 1e-9:
        sim.step()
        bx, by = (sim.body.x[0], sim.body.x[1]) if args.full else (s.width, s.width / 2)  # the reduced model is in open water
        if args.full and not s.window and (min(by, s.width - by) < s.wall_margin or bx < 0.15 + s.wall_margin):
            stop = f"stopped at t = {sim.t:.2f} s: the boat came within {s.wall_margin} m of a wall"
            print(stop, flush=True)
            break
        if writer is not None and sim.t >= next_frame - 1e-9:
            writer.add(sim.frame_state())
            times.append(sim.t)
            phase_ids.append(PHASES.index(sim.phase))
            next_frame += 1.0 / fps
        if len(sim.log["t"]) % (200 if args.full else 100) == 0:
            L = sim.log
            print(f"t {sim.t:6.2f} s  [{sim.phase}]  u {L['u'][-1]:.3f} m/s  T {L['thrust'][-1]:.2f} N  rudder {L['delta'][-1]:+.1f}  "
                  f"heading {L['heading'][-1]:+.1f}  roll {L['roll'][-1]:+.2f}  pitch {L['pitch'][-1]:+.2f}  heave {1e3 * L['z'][-1]:+.1f} mm  "
                  f"pos ({L['x'][-1]:.2f}, {L['y'][-1]:.2f})  physics {sim.rtf():.3f}x", flush=True)
    wall = time.perf_counter() - t_wall0
    log = {k: np.array(v) for k, v in sim.log.items()}
    np.savez_compressed(run_dir / "log.npz", **log)
    summary = {"settings": s.__dict__, "desc": desc, "wall_s_total": wall, "physics_s": sim.t_phys, "rtf_physics": sim.rtf(),
               "machine": "GPU shared with another agent's runs (loaded); not a timing of record", "stop": stop,
               "final": {k: float(v[-1]) for k, v in log.items()}}
    if args.full and not s.window:
        summary["mass_rel_change"] = float(sim.tank.lbm.total_mass() / sim.tank.lbm.initial_mass - 1)
    elif args.full:
        summary["window"] = sim.tank.info()   # open boundaries: water enters and leaves, no mass check
    else:
        summary["machine"] = "CPU, the reduced model (Python); not a timing of record"
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    if writer is not None:
        writer.close(times=times, slow=np.ones(len(times)), phases=PHASES, phase_ids=phase_ids,
                     meta={"settings": s.__dict__, "desc": desc, "rudder_centre_b": sim.rudder.centre_b.tolist()})
    print(json.dumps({k: v for k, v in summary.items() if k not in ("desc",)}, indent=1, default=float))
    if args.video:
        render_clips(run_dir)
        assemble(run_dir)


def interactive(args):
    """Live window (OpenCV). The reduced model (default) runs in real time (key T: as fast as it can); the LBM (``--full``)
    runs as fast as it can (key T: wait for real time, which the lattice does not reach). W/S change the autopilot speed,
    A/D give manual rudder (C: back to the course autopilot), Space pauses, Esc quits."""
    import cv2

    from src.rendering.status_panel import StatusPanel

    s = SailSettings(dx=args.dx, duration=1e9, wall_model=not args.no_wall_model, implicit=not args.explicit, window=args.window)
    if args.sea is not None:
        s.sea = args.sea
    elif args.full and not args.window:
        s.sea = "regular"
    sim = SailSim(s) if args.full else SailROM(s)
    desc = sim.describe()
    rom = not args.full
    if rom:
        rend = make_renderer(desc, sim.hull, s, sim.hf_n, (0.05, 0.04), open_sea=True)
        x0 = sim.pose()[0]
    else:
        rend = make_renderer(desc, sim.hull, s, (sim.hf.ny, sim.hf.nx), (sim.rudder.span, sim.rudder.chord), rudder_centre_b=sim.rudder.centre_b)
        x0 = sim.body.x
    cam = FollowCamera(x0, sim.heading())
    panel = StatusPanel()
    realtime, paused = rom, False
    t_wall = time.perf_counter() - sim.t
    frame_dt = 1.0 / 30.0
    while True:
        if not paused:
            if realtime:
                target = time.perf_counter() - t_wall
                while sim.t < target:
                    sim.step()
            else:
                for _ in range(4 if not rom else 20):
                    sim.step()
        f = sim.frame_state()
        R, x = f["R"].astype(float), f["x"].astype(float)
        d = float(f["delta"])
        Rr = R @ np.array([[math.cos(-d), -math.sin(-d), 0], [math.sin(-d), math.cos(-d), 0], [0, 0, 1.0]])
        Tr = np.eye(4); Tr[:3, :3] = Rr; Tr[:3, 3] = x + R @ sim.rudder.centre_b
        rend.set_state(f["H"].astype(np.float64), x, R, Tr, origin=tuple(f["origin"]) if "origin" in f else (0.0, 0.0))
        c = cam.update(x, math.atan2(R[1, 0], R[0, 0]), frame_dt)
        img = rend.render(1280, 720, c)
        img = panel.draw(img, panel_rows(f["scalars"], sim.t, desc, sim.phase, loaded=False))
        cv2.imshow("boat (W/S speed, A/D rudder, C autopilot, T real time / fast, Space pause, Esc)", img[:, :, ::-1])
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if key == ord("w"):
            sim.target_speed = min(1.0, sim.target_speed + 0.05)
        if key == ord("s"):
            sim.target_speed = max(0.0, sim.target_speed - 0.05)
        if key in (ord("a"), ord("d")):
            sim.manual = True
            step = math.radians(5.0 if key == ord("a") else -5.0)
            if rom:
                sim.delta_cmd = float(np.clip(sim.delta_cmd + step, -math.radians(35), math.radians(35)))
            else:
                sim.rudder.command = float(np.clip(sim.rudder.command + step, -math.radians(35), math.radians(35)))
        if key == ord("c"):
            sim.manual = False
            sim.heading_cmd = math.degrees(sim.heading())
            sim.phase = "Beam seas" if sim.t > s.t_turn else "Head seas"
        if key == ord("t"):
            realtime = not realtime
            t_wall = time.perf_counter() - sim.t
        if key == ord(" "):
            paused = not paused
            t_wall = time.perf_counter() - sim.t
    cv2.destroyAllWindows()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vessel", choices=["wamv", "wigley"], default="wamv",
                    help="wamv (default): the WAM-V 16 USV mission; wigley: the 1 m Wigley validation case of the engine")
    ap.add_argument("--calm", action="store_true", help="WAM-V: calm water")
    ap.add_argument("--no-struts", action="store_true", help="WAM-V: without the thruster legs' lateral force")
    ap.add_argument("--dx", type=float, default=0.0125)
    ap.add_argument("--duration", type=float, default=None, help="[s] (default: 30 for the reduced model, 13 for the LBM)")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--states", action="store_true", help="save the states (step 1) without drawing")
    ap.add_argument("--clips-only", action="store_true", help="steps 2 and 3 from the saved states")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--no-wall-model", action="store_true")
    ap.add_argument("--explicit", action="store_true", help="LBM: explicit coupling with Soding's added mass (faster, can go unstable)")
    ap.add_argument("--full", action="store_true", help="the LBM reference instead of the reduced model (not real time)")
    ap.add_argument("--case", default="")
    ap.add_argument("--window", action="store_true", help="LBM: boat-following window instead of the basin (with --full)")
    ap.add_argument("--amplitude", type=float, default=None, help="regular wave amplitude [m] (0: calm water)")
    ap.add_argument("--sea", choices=["irregular", "regular"], default=None, help="irregular (default): JONSWAP + cos-2s; regular: one wave")
    ap.add_argument("--t-turn", type=float, default=None, help="time of the rudder order [s]")
    ap.add_argument("--turn-heading", type=float, default=None, help="change of course before the autopilot takes over [deg]")
    ap.add_argument("--window-size", type=float, nargs=2, default=(4.0, 3.0))
    ap.add_argument("--omega2-ratio", type=float, default=None, help="window: the lattice's dispersion at this dx (standing_wave.py)")
    args = ap.parse_args(argv)
    if args.vessel == "wamv":
        import wamv_mission as wm

        if args.full:
            ap.error("the WAM-V runs its reduced model; its LBM runs are captive_wamv.py (the free-running LBM is the Wigley case)")
        if args.clips_only:
            run_dir = OUT / (args.case or "wamv_mission")
            wm.render_clips(run_dir)
            wm.assemble(run_dir)
        elif args.interactive:
            wm.interactive(args)
        else:
            wm.run(args)
        return
    if args.duration is None:
        args.duration = 13.0 if args.full else 30.0
    if args.clips_only:
        run_dir = OUT / (args.case or ("wigley_lbm" if args.full else "wigley_rom"))
        render_clips(run_dir)
        assemble(run_dir)
    elif args.interactive:
        interactive(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
