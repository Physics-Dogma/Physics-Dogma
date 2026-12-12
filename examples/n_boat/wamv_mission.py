#!/usr/bin/env python
"""The WAM-V 16 USV on a short autonomous mission at sea (the default of boat.py; reduced model, real time).

Vessel: the WAM-V 16 of the Virtual RobotX simulator (VRX mesh, mass and inertia; examples/n_boat/assets/wamv/SOURCE.md),
reduced model src/marine/wamv_rom.py (Capytaine coefficients of both demihulls, nonlinear strip buoyancy, DC motors driving the
VRX propellers (four-quadrant BEMT characteristics, shaft speed as a state, src/marine/propeller.py) with the bollard data and
the surge resistance of Sarda et al. 2016 (re-derived with the thrust at speed), the hull cross-flow drag and the engine-leg
forces identified from LBM captive runs), two fixed stern thrusters steered by differential thrust (no rudder).

Sea: a fetch-limited wind sea, JONSWAP (gamma 3.3) with cos-2s spreading (s = 10), Hs and Tp from the JONSWAP fetch laws
(Hasselmann et al. 1973, in the form of the CERC Shore Protection Manual 1984 / Goda 2010: Hs = 1.6e-3 U^2/g (gF/U^2)^0.5,
Tp = 0.286 U/g (gF/U^2)^(1/3) * 2 pi) for a wind of 8 m/s (Beaufort 4 to 5) over 10 km of fetch: Hs 0.41 m, Tp 2.62 s,
WMO sea state 2 (the upper end), the conditions such a 120 N-thrust USV is operated in (Sarda et al. 2016: "mild sea states").
The waves come from +x.

Mission (line-of-sight waypoint guidance, Fossen 2011, Sect. 10.3.2; PI speed and PD heading control through the common and
differential thrust): transit in head seas to WP1, turn to port, a leg in beam seas to WP2, turn to port, a leg in following
seas to WP3, then hold station at WP3 with the bow into the waves.

    python examples/n_boat/boat.py                      # this mission (headless) -> results/wamv_mission/
    python examples/n_boat/boat.py --video              # + states, clips, video_clean.mp4, video_detailed.mp4
    python examples/n_boat/boat.py --clips-only         # steps 2 and 3 again
    python examples/n_boat/boat.py --interactive        # live window (W/S speed, A/D heading, Space, Esc)
"""
from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from src.marine.seastate import SeaState  # noqa: E402
from src.marine.wamv_rom import CAPY_DEFAULT, Params, WamvROM, load_identified, thrust_one  # noqa: E402

G = 9.81
OUT = HERE / "results"
from src.marine.wamv_rom import CAPY_DEFAULT as CAPY  # noqa: E402
PHASES = ["Start", "Head seas", "Turn to port", "Beam seas", "Following seas", "Station keeping", "Manual"]
PHASE_RGB = {"Start": (64, 138, 156), "Head seas": (47, 125, 225), "Turn to port": (232, 128, 32), "Beam seas": (34, 166, 110),
             "Following seas": (150, 110, 220), "Station keeping": (200, 80, 90), "Manual": (130, 96, 230)}


def fetch_sea(U10: float, fetch: float):
    X = G * fetch / U10 ** 2
    Hs = 1.6e-3 * U10 ** 2 / G * math.sqrt(X)
    Tp = 2.857e-1 * U10 / G * X ** (1.0 / 3.0)     # SPM: Tm = 2.857e-1 U/g X^(1/3) with Tp ~ Tm for JONSWAP growth
    return Hs, Tp


@dataclass
class MissionSettings:
    duration: float = 120.0
    dt: float = 0.01
    U10: float = 8.0
    fetch: float = 10000.0
    Hs: float | None = None           # None: from the fetch laws
    Tp: float | None = None
    gamma: float = 3.3
    s: float = 10.0
    sea_dir: float = math.pi          # the waves travel towards -x (they come from +x)
    n: int = 120
    seed: int = 20261123
    depth: float = 50.0               # deep water for every component (k h > 3)
    speed: float = 1.30               # cruise speed [m/s] (100 % thrust gives 1.54 m/s in calm water)
    waypoints: list = field(default_factory=lambda: [[0.0, 0.0], [38.0, 0.0], [38.0, 26.0], [12.0, 26.0]])
    accept: float = 6.0               # switch to the next waypoint within this distance [m]
    lookahead: float = 10.0           # LOS lookahead distance [m] (about 2 L)
    t_start: float = 1.0
    struts: bool = True
    nonlinear: bool = True
    calm: bool = False


_CMDS = np.linspace(-1.0, 1.0, 401)
_THR = np.array([thrust_one(c) for c in _CMDS])


def cmd_for_thrust(T: float) -> float:
    """Command for a thruster thrust (inverse of the measured curve; zero thrust between -30 % and +20 % is taken at 0)."""
    if T >= 0:
        k = _CMDS >= 0
    else:
        k = _CMDS <= 0
    c, t = _CMDS[k], _THR[k]
    o = np.argsort(t)
    return float(np.interp(T, t[o], c[o]))


class MissionSim:
    def __init__(self, s: MissionSettings):
        self.s = s
        if s.Hs is None or s.Tp is None:
            Hs, Tp = fetch_sea(s.U10, s.fetch)
            s.Hs = s.Hs if s.Hs is not None else Hs
            s.Tp = s.Tp if s.Tp is not None else Tp
        self.sea = SeaState(Hs=s.Hs, Tp=s.Tp, gamma=s.gamma, mean_dir=s.sea_dir, s=s.s, n=s.n, seed=s.seed, depth=s.depth, scale=1.0)
        # the hull's derivatives, its cross-flow drag and the engine-leg model identified from the LBM captive runs (identify_wamv.py)
        prm = load_identified(Params(struts=s.struts, nonlinear=s.nonlinear), OUT / "wamv" / "coefficients.json")
        self.rom = WamvROM(CAPY, prm, dt=s.dt)
        if not s.calm:
            self.rom.set_sea(self.sea.components())
        wp = np.array(s.waypoints, float)
        self.rom.eta[:] = [wp[0, 0], wp[0, 1], 0.0, 0.0, 0.0, math.atan2(wp[1, 1] - wp[0, 1], wp[1, 0] - wp[0, 0])]
        self.wp = wp
        self.k = 1                        # active waypoint
        self.phase = PHASES[0]
        self.u_int = 0.0
        self.manual = False
        self.target_speed = s.speed
        self.psi_d = self.rom.eta[5]
        self.t_phys = 0.0
        self.log = {k: [] for k in ("t", "x", "y", "z", "roll", "pitch", "heading", "u", "v", "r", "cmd_p", "cmd_s", "T_p", "T_s",
                                    "rpm_p", "rpm_s", "psi_d", "wet", "min_imm", "phase")}

    # ------------------------------------------------------------------ guidance and control
    def guidance(self):
        s, r = self.s, self.rom
        x, y, psi = r.eta[0], r.eta[1], r.eta[5]
        if self.k < len(self.wp):
            p0, p1 = self.wp[self.k - 1], self.wp[self.k]
            d1 = math.hypot(p1[0] - x, p1[1] - y)
            if d1 < s.accept and self.k < len(self.wp) - 1:
                self.k += 1
                return self.guidance()
            if self.k == len(self.wp) - 1 and d1 < 2.5:
                self.k = len(self.wp)          # arrived at the last waypoint: station keeping
                return self.guidance()
            # line of sight on the leg p0 -> p1 (cross-track error e, path angle pi_p)
            pi_p = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
            e = -(x - p0[0]) * math.sin(pi_p) + (y - p0[1]) * math.cos(pi_p)
            psi_d = pi_p - math.atan2(e, s.lookahead)
            U_d = self.target_speed * min(1.0, d1 / 8.0 + 0.35) if self.k == len(self.wp) - 1 else self.target_speed
            eps = (psi_d - psi + math.pi) % (2 * math.pi) - math.pi
            U_d *= max(0.35, math.cos(eps))                 # slower while the bow is off the course (tighter turns)
            turning = abs(eps) > math.radians(25)
            leg = ["Head seas", "Beam seas", "Following seas"][min(self.k - 1, 2)]
            self.phase = "Turn to port" if (turning and self.k > 1) else leg
            if r.t < s.t_start + 2.0:
                self.phase = "Start"
            return psi_d, U_d
        # station keeping at the last waypoint: back to it at low speed when more than 4 m off, else bow into the waves and
        # surge to hold the along-wave position (two fixed thrusters: no sway force; the heading is the lateral control)
        p = self.wp[-1]
        self.phase = "Station keeping"
        d = math.hypot(p[0] - x, p[1] - y)
        if d > 5.0 or (getattr(self, "_sk_return", False) and d > 2.5):
            self._sk_return = True
            psi_d = math.atan2(p[1] - y, p[0] - x)
            eps = (psi_d - psi + math.pi) % (2 * math.pi) - math.pi
            # slow while the bow is not on the waypoint: the boat pivots on its differential thrust instead of circling
            return psi_d, min(0.7, 0.15 * d) * max(0.0, math.cos(eps)) ** 3
        self._sk_return = False
        psi_d = s.sea_dir + math.pi                     # heading into the waves
        along = (p[0] - x) * math.cos(psi_d) + (p[1] - y) * math.sin(psi_d)
        return psi_d, float(np.clip(0.25 * along, -0.4, 0.6))

    def control(self):
        s, r, dt = self.s, self.rom, self.rom.dt
        if r.t < s.t_start:
            r.cmd[:] = 0.0
            return
        self.u_int = getattr(self, "u_int", 0.0)
        if self.manual:
            psi_d, U_d = self.psi_d, self.target_speed
            self.phase = "Manual"
        else:
            psi_d, U_d = self.guidance()
        self.psi_d = psi_d
        u, rr, psi = r.nu[0], r.nu[5], r.eta[5]
        # control allocation (Fossen 2011, Ch. 12): the speed controller asks a surge force X_d, the heading controller a yaw
        # moment N_d; the two thrusts T_s, T_p = X_d / 2 +- N_d / (2 y_t) within the measured limits (-51 .. 127 N each), the
        # surge force first (so the boat can pivot on the spot when asked to stop), the yaw moment with what is left; the
        # commands from the measured bollard thrust curve (inverse of wamv_rom.thrust_one). The feed-forward is Sarda's fit
        # D(U_d): by its construction the bollard thrust of the command that holds U_d (the thrust at speed is lower; the
        # propulsion model gives it, and the PI loop takes up the rest)
        from src.marine.wamv import sarda_drag
        e = U_d - u
        self.u_int = float(np.clip(self.u_int + e * dt, -2.0, 2.0))
        X_d = float(sarda_drag(U_d)) + 200.0 * e + 60.0 * self.u_int
        eps = (psi_d - psi + math.pi) % (2 * math.pi) - math.pi
        yt = float(abs(r.prop_b[0, 1]))
        Tmin, Tmax = thrust_one(-1.0), thrust_one(1.0)
        N_d = float(np.clip(250.0 * eps - 400.0 * rr, -yt * (Tmax - Tmin), yt * (Tmax - Tmin)))
        Xc = float(np.clip(0.5 * X_d, Tmin, Tmax))
        mid = 0.5 * (Tmin + Tmax)
        if Xc >= mid:      # under way: the yaw moment first, the common thrust with what is left
            dT = float(np.clip(N_d / (2 * yt), -(Tmax - mid), Tmax - mid))
            Xc = float(np.clip(Xc, Tmin + abs(dT), Tmax - abs(dT)))
        else:              # slowing or stopping: the surge force first, keeping up to +-51 N of differential thrust to pivot
            Xc = max(Xc, Tmin + min(abs(N_d) / (2 * yt), -Tmin))
            room = Xc - Tmin
            dT = float(np.clip(N_d / (2 * yt), -room, room))
        Tp, Ts = Xc - dT, Xc + dT
        r.cmd[:] = [cmd_for_thrust(Tp), cmd_for_thrust(Ts)]

    def step(self):
        t0 = time.perf_counter()
        self.control()
        self.rom.step()
        self.t_phys += time.perf_counter() - t0
        r, L = self.rom, self.log
        L["t"].append(r.t); L["x"].append(r.eta[0]); L["y"].append(r.eta[1]); L["z"].append(r.eta[2])
        L["roll"].append(math.degrees(r.eta[3])); L["pitch"].append(math.degrees(r.eta[4])); L["heading"].append(math.degrees(r.eta[5]))
        L["u"].append(r.nu[0]); L["v"].append(r.nu[1]); L["r"].append(r.nu[5]); L["cmd_p"].append(r.cmd[0]); L["cmd_s"].append(r.cmd[1])
        L["T_p"].append(r.T[0]); L["T_s"].append(r.T[1]); L["psi_d"].append(math.degrees(self.psi_d))
        rpm = r.prop.rpm if r.prop is not None else (0.0, 0.0)
        L["rpm_p"].append(rpm[0]); L["rpm_s"].append(rpm[1])
        L["wet"].append(r.last.get("wet_fraction", 1.0)); L["min_imm"].append(r.last.get("min_immersion", 0.0)); L["phase"].append(PHASES.index(self.phase))

    @property
    def t(self):
        return self.rom.t

    def rtf(self):
        return self.rom.t / max(self.t_phys, 1e-9)

    def pose(self):
        r = self.rom
        z0 = getattr(r, "z_cg_eq", r.hull.KG - r.hull.z_wl)
        return np.array([r.eta[0], r.eta[1], z0 + r.eta[2]]), r.rotation()

    def frame_state(self):
        x, R = self.pose()
        r = self.rom
        rpm = r.prop.rpm if r.prop is not None else np.zeros(2)
        ang = r.prop.angle if r.prop is not None else np.zeros(2)
        return {"t": np.float32(r.t), "x": x.astype(np.float32), "R": R.astype(np.float32), "rpm": np.asarray(rpm, np.float32),
                "prop_angle": np.asarray(ang, np.float32),
                "scalars": np.array([r.nu[0], math.degrees(r.eta[5]), math.degrees(r.eta[3]), math.degrees(r.eta[4]), 100 * r.eta[2],
                                     r.cmd[0], r.cmd[1], r.T[0], r.T[1], math.degrees(r.nu[5]), self.rtf(), PHASES.index(self.phase),
                                     r.last.get("wet_fraction", 1.0)], np.float32)}

    def describe(self):
        hs = self.rom.d["hydrostatics"]
        return {"mode": "wamv_rom", "vessel": "WAM-V 16 (VRX mesh, 180 kg)", "dt": self.rom.dt, "mass": self.rom.m,
                "hull": self.rom.d["hull"], "hydrostatics": hs, "rom": self.rom.describe(),
                "sea": ({"type": "calm"} if self.s.calm else {**self.sea.record(), "U10": self.s.U10, "fetch": self.s.fetch}),
                "drawn": "incident sea only (sum of its linear components, the same as in the physics); no radiated or diffracted waves, no wake"}


# ------------------------------------------------------------------------------------------------ drawing
class FollowCam:
    """Camera that follows the boat smoothly: exponential smoothing of the position and heading, and a slow orbit of the
    viewing angle around the boat over the mission (smooth, no cuts)."""

    def __init__(self, x0, heading0, tau: float = 1.5):
        from src.rendering.scene_renderer import FreeCamera

        self.p = np.asarray(x0, float).copy()
        self.h = float(heading0)
        self.tau = tau
        self.cam = FreeCamera(lookat=self.p.copy(), distance=11.0, azimuth=0.0, elevation=-13.0, fovy=42.0)

    @staticmethod
    def offset(t):
        # azimuth of the camera relative to the boat's heading (deg; 180: from astern, 90: from port), smooth keyframes
        keys = [(0.0, 205.0), (20.0, 215.0), (35.0, 250.0), (55.0, 280.0), (75.0, 230.0), (95.0, 200.0), (1e9, 200.0)]
        for (t0, a0), (t1, a1) in zip(keys[:-1], keys[1:]):
            if t <= t1:
                f = (t - t0) / (t1 - t0)
                f = f * f * (3 - 2 * f)
                return a0 + f * (a1 - a0)
        return keys[-1][1]

    def update(self, x, heading, t, dt):
        a = 1.0 - math.exp(-dt / self.tau)
        self.p += a * (np.asarray(x, float) - self.p)
        d = (heading - self.h + math.pi) % (2 * math.pi) - math.pi
        self.h += 0.6 * a * d
        self.cam.lookat = self.p + np.array([0.0, 0.0, 0.3])
        # FreeCamera.azimuth is the viewing direction: offset 180 looks along the heading (from astern)
        self.cam.azimuth = math.degrees(self.h) + self.offset(t) - 180.0
        return self.cam


def panel_rows(sc, t, desc, phase, machine_txt, rpm=None):
    from src.rendering.status_panel import DIM_RGB, Cell, Row

    u, heading, roll, pitch, heave_cm, cp, cs, Tp_, Ts_, rdeg, rtf, _, wet = [float(v) for v in sc]
    sea = desc["sea"]
    calm = sea.get("type") == "calm"
    rom = desc["rom"]
    return [Row("Time", [Cell(f"{t:.1f} s")]),
            Row("Action", [Cell(phase, badge=PHASE_RGB.get(phase, (96, 106, 120)))]),
            Row("Simulated", [Cell("WAM-V 16 USV, full scale")],
                note=f"VRX hull mesh, {desc['mass']:.0f} kg, LWL {desc['hull']['L']:.2f} m, draft {100 * desc['hull']['d']:.1f} cm\n"
                     "two fixed stern thrusters, differential thrust\n"
                     "12 V DC motors, VRX propellers (D 0.46 m)", rule=True),
            Row("Sea", [Cell("calm" if calm else f"Hs {sea['Hs']:.2f} m, Tp {sea['Tp']:.2f} s")],
                note=("" if calm else f"JONSWAP + cos-2s (s {sea['s']:g}), {sea['n']} components\n"
                      f"wind {sea['U10']:g} m/s over {sea['fetch'] / 1e3:g} km, sea state 2\nwaves from ahead at the start")),
            Row("Model", [Cell("reduced (Cummins + manoeuvring)")],
                note="Capytaine (both demihulls), strip buoyancy,\nhull cross-flow and engine legs from LBM runs\n"
                     "water drawn: incident sea only (linear),\nno radiated or diffracted waves, no wake"),
            Row("Speed", [Cell(f"{u:.2f} m/s"), Cell(f"{u / 0.5144:.1f} kn", DIM_RGB, font="small")]),
            Row("Heading", [Cell(f"{heading % 360.0:.0f} deg"), Cell(f"r {rdeg:+.1f} deg/s", DIM_RGB, font="small")]),
            Row("Thrust", [Cell(f"P {Tp_:+.0f} N"), Cell(f"S {Ts_:+.0f} N")], note=f"commands {100 * cp:+.0f} % / {100 * cs:+.0f} %"),
            *([Row("Propellers", [Cell(f"P {rpm[0]:+.0f}"), Cell(f"S {rpm[1]:+.0f} rpm")],
                   note="shaft speed: motor against the propeller\ntorque at its advance speed (BEMT)")] if rpm is not None else []),
            Row("Roll / pitch", [Cell(f"{roll:+.1f} deg"), Cell(f"{pitch:+.1f} deg")]),
            Row("Heave", [Cell(f"{heave_cm:+.1f} cm")], note=f"tubes wetted over {100 * wet:.0f} % of their length"),
            Row("Sim speed", [Cell(f"{rtf:.0f}x real time")], note="physics only, no rendering\n" + machine_txt, rule=True)]


def render_clips(run_dir: Path, size=(1920, 1080), fps=30.0):
    from src.marine.ocean_render import WamvScene
    from src.rendering.status_panel import StatusPanel
    from src.utils import machine_state as ms
    from src.utils import video_pipeline as vp

    rd = vp.StateReader(run_dir / "states")
    meta = rd.index["meta"]
    desc = meta["desc"]
    comps = [] if desc["sea"].get("type") == "calm" else desc["sea"]["components"]
    sc = WamvScene(comps, LCG=meta["LCG"], KG=meta["KG"], U10=meta["settings"]["U10"])
    f0 = rd.frame(0)
    cam = FollowCam(f0["x"], math.atan2(f0["R"][1, 0], f0["R"][0, 0]))
    panel = StatusPanel()
    times = rd.index["times"]
    mtxt = ms.panel_text(ms.load(run_dir))
    (run_dir / "clips").mkdir(parents=True, exist_ok=True)
    with vp.ClipWriter(run_dir / "clips/main_clean.mp4", fps=fps) as wc, vp.ClipWriter(run_dir / "clips/main_detailed.mp4", fps=fps) as wd:
        for i in range(rd.n):
            f = rd.frame(i)
            R = f["R"].astype(np.float64)
            x = f["x"].astype(np.float64)
            c = cam.update(x, math.atan2(R[1, 0], R[0, 0]), float(times[i]), 1.0 / fps if i else 1e-9)
            sc.set_state(x, R, float(f["t"]), c.position, prop_angle=f.get("prop_angle"))
            img = sc.render(size[0], size[1], c)
            wc.write(img)
            phase = PHASES[int(round(float(f["scalars"][11])))]
            wd.write(panel.draw(img.copy(), panel_rows(f["scalars"], float(times[i]), desc, phase, mtxt, rpm=f.get("rpm"))))
            if i % 300 == 0:
                print(f"  frame {i}/{rd.n}", flush=True)


def assemble(run_dir: Path, fps=30.0):
    from src.utils import video_pipeline as vp

    for kind in ("clean", "detailed"):
        r = vp.assemble([vp.Cut(str(run_dir / f"clips/main_{kind}.mp4"))], run_dir / f"video_{kind}.mp4", fps=fps)
        print(f"  video_{kind}.mp4: {r['frames']} frames, {r['seconds']:.2f} s")


def run(args):
    from src.utils import machine_state as ms

    s = MissionSettings()
    if args.duration is not None:
        s.duration = args.duration
    if getattr(args, "calm", False):
        s.calm = True
    if getattr(args, "no_struts", False):
        s.struts = False
    sim = MissionSim(s)
    desc = sim.describe()
    run_dir = OUT / (args.case or "wamv_mission")
    run_dir.mkdir(parents=True, exist_ok=True)
    print(json.dumps({k: v for k, v in desc.items() if k not in ("hydrostatics", "sea")}, default=float)[:2000], flush=True)
    print(f"sea: Hs {s.Hs:.3f} m, Tp {s.Tp:.3f} s", flush=True)
    writer = None
    times, phase_ids = [], []
    fps = 30.0
    if args.video or args.states:
        from src.utils import video_pipeline as vp

        writer = vp.StateWriter(run_dir / "states", chunk_frames=150)
    m0 = ms.snapshot()
    next_frame = 0.0
    while sim.t < s.duration - 1e-9:
        sim.step()
        if writer is not None and sim.t >= next_frame - 1e-9:
            writer.add(sim.frame_state())
            times.append(sim.t)
            phase_ids.append(PHASES.index(sim.phase))
            next_frame += 1.0 / fps
        if len(sim.log["t"]) % 500 == 0:
            L = sim.log
            print(f"t {sim.t:6.2f} s [{sim.phase}] u {L['u'][-1]:.2f} m/s heading {L['heading'][-1]:+7.1f} (cmd {L['psi_d'][-1]:+7.1f}) "
                  f"T {L['T_p'][-1]:+5.0f}/{L['T_s'][-1]:+5.0f} N roll {L['roll'][-1]:+5.1f} pitch {L['pitch'][-1]:+5.1f} "
                  f"heave {100 * L['z'][-1]:+5.1f} cm pos ({L['x'][-1]:6.1f}, {L['y'][-1]:6.1f}) wet {L['wet'][-1]:.2f} physics {sim.rtf():.0f}x", flush=True)
    m1 = ms.snapshot()
    ms.save(run_dir, m0, m1)
    log = {k: np.array(v) for k, v in sim.log.items()}
    np.savez_compressed(run_dir / "log.npz", **log)
    summary = {"settings": asdict(s), "desc": {k: v for k, v in desc.items() if k != "sea"}, "sea": {k: v for k, v in desc["sea"].items() if k != "components"},
               "physics_s": sim.t_phys, "rtf_physics": sim.rtf(), "machine": {"start": m0, "end": m1},
               "timing_note": "not a timing of record", "final": {k: float(v[-1]) for k, v in log.items()}}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    if writer is not None:
        writer.close(times=times, slow=np.ones(len(times)), phases=PHASES, phase_ids=phase_ids,
                     meta={"settings": asdict(s), "desc": desc, "LCG": sim.rom.hull.LCG, "KG": sim.rom.hull.KG})
    print(json.dumps({k: summary[k] for k in ("physics_s", "rtf_physics")}, default=float))
    if args.video:
        render_clips(run_dir)
        assemble(run_dir)


def interactive(args):
    """Live window (OpenCV), real time: W/S speed, A/D heading (manual), C back to the mission, Space pause, Esc quit."""
    import cv2

    from src.marine.ocean_render import WamvScene
    from src.rendering.status_panel import StatusPanel

    s = MissionSettings(duration=1e9)
    sim = MissionSim(s)
    desc = sim.describe()
    sc = WamvScene(desc["sea"].get("components", []), LCG=sim.rom.hull.LCG, KG=sim.rom.hull.KG, U10=s.U10)
    x0, R0 = sim.pose()
    cam = FollowCam(x0, sim.rom.eta[5])
    panel = StatusPanel()
    paused = False
    t_wall = time.perf_counter() - sim.t
    while True:
        if not paused:
            target = time.perf_counter() - t_wall
            while sim.t < target:
                sim.step()
        f = sim.frame_state()
        x, R = f["x"].astype(float), f["R"].astype(float)
        c = cam.update(x, math.atan2(R[1, 0], R[0, 0]), sim.t, 1.0 / 30.0)
        sc.set_state(x, R, sim.t, c.position, prop_angle=f["prop_angle"])
        img = panel.draw(sc.render(1280, 720, c), panel_rows(f["scalars"], sim.t, desc, sim.phase, "live window", rpm=f["rpm"]))
        cv2.imshow("WAM-V (W/S speed, A/D heading, C mission, Space pause, Esc)", img[:, :, ::-1])
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if key == ord("w"):
            sim.target_speed = min(1.5, sim.target_speed + 0.1)
        if key == ord("s"):
            sim.target_speed = max(-0.5, sim.target_speed - 0.1)
        if key in (ord("a"), ord("d")):
            sim.manual = True
            sim.psi_d += math.radians(10.0 if key == ord("a") else -10.0)
        if key == ord("c"):
            sim.manual = False
        if key == ord(" "):
            paused = not paused
            t_wall = time.perf_counter() - sim.t
    cv2.destroyAllWindows()
