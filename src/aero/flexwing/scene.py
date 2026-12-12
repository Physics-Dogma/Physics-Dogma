"""Flight scene of the flexible-wing glider (interface of the material examples: ``step``, ``build_frame``,
``done``, ``phase``, ...), flown by :class:`~src.aero.flexwing.autopilot.GliderAutopilot` through gusts,
turbulence, a turn and a pull-up.

Timeline (default case ``gusts``; the frame step is 1/60 s, 17 physics steps of 0.98 ms each):

* ``cruise``: level powered flight at 11 m/s, 32 m above the ground, calm air (start from the static
  aeroelastic trim, so the wing starts bent under 1 g);
* ``gust``: a vertical 1-cosine gust (MIL-F-8785C), 2.5 m/s, gradient distance 6 m, then a downward one;
* ``turn``: a 360 deg turn at 40 deg bank (load factor 1.3);
* ``turbulence``: straight flight in Dryden turbulence (light, W_20 = 15 kt, 2 s ramps in and out);
* ``dive``: motor off and folded, glide accelerated to 15 m/s by pitch;
* ``pull-up``: 2 g by the load-factor loop until the path is 20 deg up, then a 0.3 g push-over to level;
* ``glide``: unpowered glide at 10 m/s.

The mean wind blows at 2 m/s from the west throughout. The camera follows the aircraft: it looks at the
centre of mass from behind and above, its azimuth trails the flight track with a 0.7 s lag.
"""

from __future__ import annotations

import math
import time

import numpy as np

from ...robot.panda import Q_READY
from ..dynamics import G
from .aircraft import FlexibleAircraft
from .autopilot import GliderAutopilot
from .glider import build_glider
from .gust import DrydenTurbulence, OneMinusCosineGust, WindField
from .trim import trim

GROUND_Z = -0.80   # [m] world z of the ground (just below the floor of the Panda scene)

PHASES_GUSTS = [("cruise", 4.0), ("gust", 10.0), ("turn", 19.5), ("turbulence", 31.0), ("dive", 36.0),
                ("pull-up", 38.0), ("glide", 46.0)]


class FlexWingSim:
    def __init__(self, *, case: str = "gusts", n_modes: int | None = 6, aero_mode: str = "vlm",
                 dt: float = 1.0 / 60.0, physics_dt: float = 1e-3, deform_scale: float = 1.0,
                 turbulence: str = "light", seed: int = 7, V0: float = 11.0, h0: float = 32.0,
                 adaptive=None) -> None:
        """``adaptive``: None or False for the pure modal (or full, ``n_modes=None``) model, True or an
        :class:`~src.aero.flexwing.adaptive.AdaptiveSettings` for the self-verifying modal wing."""
        self.case = case
        self.cfg = build_glider(n_modes=n_modes)
        self.dt = float(dt)
        self.n_sub = max(1, int(round(dt / physics_dt)))
        tr = trim(self.cfg, V0, 1.0)
        self.adaptive = adaptive is not None and adaptive is not False and n_modes is not None
        if self.adaptive:
            from .adaptive import AdaptiveFlexibleAircraft, AdaptiveSettings

            st_ = adaptive if isinstance(adaptive, AdaptiveSettings) else AdaptiveSettings()
            self.ac = AdaptiveFlexibleAircraft(self.cfg, settings=st_, M_ref=tr["root_bending_moment_Nm"],
                                               tip_ref=abs(tr["tip_deflection_m"]), dt=self.dt / self.n_sub,
                                               aero_mode=aero_mode)
        else:
            self.ac = FlexibleAircraft(self.cfg, dt=self.dt / self.n_sub, aero_mode=aero_mode)
        self.ap = GliderAutopilot(self.ac)
        self.deform_scale = float(deform_scale)
        self.color_max = 0.10  # [m] drawn displacement at the red end of the wing colour map
        self.phases = PHASES_GUSTS
        self.t_end = self.phases[-1][1]
        self.t = 0.0
        self.phase = self.phases[0][0]
        self.message = ""
        self.failed = None
        self.settings = None
        self.V_ref = V0
        self.h_ref = GROUND_Z + h0
        self.heading0 = 0.0
        # wind
        turb = DrydenTurbulence(turbulence, h=h0, V=V0, b=self.cfg.params.span, dt=self.ac.dt, seed=seed)
        self.wind = WindField(mean=(2.0, 0.0, 0.0), turbulence=turb)
        self.wind.gusts = [OneMinusCosineGust(2.5, 6.0, 5.0), OneMinusCosineGust(-2.0, 6.0, 7.5)]
        self.turb_name = turbulence
        # initial state from the static aeroelastic trim (level flight relative to the air)
        self.trim0 = tr
        al = math.radians(tr["alpha_deg"])
        c, s = math.cos(al), math.sin(al)
        R0 = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
        p0 = np.array([-70.0, -20.0, self.h_ref])
        v_air = V0 * np.array([1.0, 0.0, 0.0])
        self.ac.place(p0, R=R0, v=v_air + self.wind.mean)
        st = self.ac.state
        st.eta = tr["eta"].copy()
        self.ap.pitch_trim = al
        self.ap.elev_hold = math.radians(tr["elevator_deg"])
        self.ap.throttle_trim = float(np.clip(tr["drag_N"] / self.ac.thrust(1.0, V0), 0.0, 1.0))
        # lag states at rest for the initial normal wash
        wind0 = self._wind_at_strips()
        _, out, _, _, V = self.ac.loads(st, self._controls_trim(tr), wind0)
        lam = self.ac.aero.lam_coef * V
        st.lag = out.b[None, :] / lam
        if self.adaptive:
            self.ac.reset_bookkeeping()   # the global bound and the validation reference start here
        self.ctrl = self._controls_trim(tr)
        self.prop_angle = 0.0
        self.cam_heading = 0.0
        self.motor_on = True
        self.turn_start = None
        self.pull_stage = "pull"
        self.log = {k: [] for k in ("t", "phase", "wall_s", "substeps", "p", "V", "alpha", "n", "tip_l", "tip_r",
                                    "twist_l", "twist_r", "root_m", "gust_w", "bank", "throttle", "elevator",
                                    "aileron", "eta", "cl_max")}
        self.physics_wall = 0.0
        # extra stills of the recording at the moments of interest
        self.still_times = {"gust_peak": 6.2, "turn": 14.0, "turbulence": 26.5, "pull_up_2g": 37.0}

    @staticmethod
    def _controls_trim(tr):
        from .aircraft import GliderControls

        return GliderControls(elevator=math.radians(tr["elevator_deg"]), throttle=0.4)

    # ------------------------------------------------------------ helpers
    def _wind_at_strips(self) -> np.ndarray:
        st = self.ac.state
        R = st.R
        X = st.p[None] + self.ac.aero.P @ R.T
        y_b = self.ac.aero.P[:, 1]
        return self.wind.velocity(X, self.ac.t, R, y_b)

    def _turb_scale(self, t: float) -> float:
        """Turbulence switched on and off with 2 s smooth ramps inside its phase."""
        a, b = self.phase_start("turbulence"), dict(self.phases)["turbulence"]
        x = min(t - a, b - t) / 2.0
        if x <= 0.0:
            return 0.0
        x = min(x, 1.0)
        return x * x * (3.0 - 2.0 * x)

    def phase_at(self, t: float) -> str:
        for name, end in self.phases:
            if t < end:
                return name
        return "done"

    def phase_start(self, name: str) -> float:
        prev = 0.0
        for n, end in self.phases:
            if n == name:
                return prev
            prev = end
        return prev

    @property
    def done(self) -> bool:
        return self.t >= self.t_end - 1e-9 or self.failed is not None

    @property
    def airspeed(self) -> float:
        return float(self.ac.info.airspeed)

    # ------------------------------------------------------------ guidance
    def _command(self, t: float):
        ac, ap = self.ac, self.ap
        ph = self.phase_at(t)
        V = ac.info.airspeed if ac.steps else self.V_ref
        _, _, heading = _angles(ac.state.R)
        if ph in ("cruise", "gust"):
            return ap.update(V, mode="altitude", V_ref=self.V_ref, h_ref=self.h_ref, heading_ref=self.heading0)
        if ph == "turn":
            # one full turn to the left: bank until the heading has turned by 360 deg
            if self.turn_start is None:
                self.turn_start = heading
                self.turned = 0.0
                self._last_heading = heading
            dpsi = (heading - self._last_heading + math.pi) % (2 * math.pi) - math.pi
            self.turned += dpsi
            self._last_heading = heading
            if self.turned < 2 * math.pi - math.radians(25.0):
                return ap.update(V, mode="altitude", V_ref=self.V_ref, h_ref=self.h_ref,
                                 bank_ref=-math.radians(40.0))
            return ap.update(V, mode="altitude", V_ref=self.V_ref, h_ref=self.h_ref, heading_ref=self.heading0)
        if ph == "turbulence":
            return ap.update(V, mode="altitude", V_ref=self.V_ref, h_ref=self.h_ref, heading_ref=self.heading0)
        if ph == "dive":
            self.motor_on = False
            return ap.update(V, mode="airspeed", V_ref=15.0, heading_ref=self.heading0)
        if ph == "pull-up" or (ph == "glide" and self.pull_stage != "done"):
            # 2 g until the flight path is 20 deg up (at most 1.5 s), then push over at 0.3 g until it is level
            tp = t - self.phase_start("pull-up")
            st = ac.state
            gam = math.atan2(st.v[2], max(np.linalg.norm(st.v[:2]), 0.1))
            if self.pull_stage == "pull" and (gam > math.radians(20.0) or tp > 1.5):
                self.pull_stage = "push"
            if self.pull_stage == "push" and gam < math.radians(3.0):
                self.pull_stage = "done"
            if self.pull_stage != "done":
                n_ref = 1.0 + min(1.0, tp / 0.3) if self.pull_stage == "pull" else 0.3
                return ap.update(V, mode="load", n_ref=n_ref, heading_ref=self.heading0)
        return ap.update(V, mode="airspeed", V_ref=10.0, heading_ref=self.heading0)

    # ------------------------------------------------------------ step
    def step(self) -> None:
        t0 = time.perf_counter()
        ac = self.ac
        for _ in range(self.n_sub):
            tt = ac.t
            ph = self.phase_at(tt)
            for g in self.wind.gusts:
                if g.origin is None and tt >= g.t0:
                    g.arm(ac.state.p, ac.state.v, lead=12.0)
            self.wind.turb_scale = self._turb_scale(tt)
            self.wind.step()
            self.ctrl = self._command(tt)
            if not self.motor_on:
                self.ctrl.throttle = 0.0
            ac.step(self.ctrl, self._wind_at_strips())
        self.physics_wall += time.perf_counter() - t0
        self.t += self.dt
        self.phase = self.phase_at(self.t - 1e-9) if self.t < self.t_end else "done"
        st = ac.state
        if self.motor_on:
            self.prop_angle += min(400.0 * self.ctrl.throttle + 60.0, 160.0) * self.dt  # drawn speed capped
        # camera heading: first-order lag on the track direction
        vh = st.v[:2]
        if np.linalg.norm(vh) > 0.5:
            trk = math.atan2(vh[1], vh[0])
            d = (trk - self.cam_heading + math.pi) % (2 * math.pi) - math.pi
            self.cam_heading += d * min(1.0, self.dt / 0.7)
        if st.p[2] < GROUND_Z + 1.0:
            self.failed = "the glider reached the ground"
        if not np.all(np.isfinite(st.eta)) or np.abs(st.eta).max() > 1e3:
            self.failed = "the elastic state diverged"
        self._log(time.perf_counter() - t0)

    def _log(self, wall: float) -> None:
        L = self.log
        st, w = self.ac.state, self.cfg.wing
        tl, twl = w.tip(0, st.eta)
        trr, twr = w.tip(1, st.eta)
        L["t"].append(self.t)
        L["phase"].append(self.phase)
        L["wall_s"].append(wall)
        L["substeps"].append(self.n_sub)
        L["p"].append(st.p.copy())
        L["V"].append(self.airspeed)
        L["alpha"].append(math.degrees(self.ac.info.alpha))
        L["n"].append(self.ac.info.load_factor)
        L["tip_l"].append(tl)
        L["tip_r"].append(trr)
        L["twist_l"].append(math.degrees(twl))
        L["twist_r"].append(math.degrees(twr))
        L["root_m"].append(abs(w.root_moment(0, st.eta)[0]))
        L["gust_w"].append(self.gust_vertical())
        L["bank"].append(math.degrees(_angles(st.R)[0]))
        L["throttle"].append(self.ctrl.throttle)
        L["elevator"].append(math.degrees(self.ctrl.elevator))
        L["aileron"].append(math.degrees(self.ctrl.aileron))
        # elastic state: modal coordinates, or the full FE DOFs for the adaptive model (its basis grows)
        L["eta"].append(self.ac.full_eta() if self.adaptive else st.eta.copy())
        cl = self.ac.info.cl
        L["cl_max"].append(float(np.max(cl[self.ac.aero.groups == "wing"])) if cl is not None else 0.0)

    def gust_vertical(self) -> float:
        """Vertical wind (gusts and turbulence) at the centre of mass [m/s]."""
        st = self.ac.state
        return float(self.wind.velocity(st.p[None], self.ac.t, st.R, np.zeros(1))[0, 2] - self.wind.mean[2])

    def run(self, t_max: float = 60.0, callback=None) -> None:
        while not self.done and self.t < t_max:
            self.step()
            if callback is not None:
                callback(self)

    # ------------------------------------------------------------ drawing
    def build_frame(self):
        from ...rendering.scene_renderer import PandaFrame
        from .visual import GliderVisual, ground_tiles

        if not hasattr(self, "visual"):
            self.visual = GliderVisual(self.ac.cfg_full if getattr(self, "adaptive", False) else self.cfg)
        st = self.ac.state
        eta = self.ac.full_eta() if getattr(self, "adaptive", False) else st.eta
        T = np.eye(4)
        T[:3, :3] = st.R
        T[:3, 3] = st.p
        surf, tips = self.visual.surfaces(T, eta, self.ctrl.deflections(), self.prop_angle, self.motor_on,
                                          self.deform_scale, self.color_max)
        z = np.zeros((0, 3))
        fr = PandaFrame(q_arm=Q_READY.copy(), nodes_left=z, nodes_right=z, umag_left=np.zeros(0),
                        umag_right=np.zeros(0), object_center=np.zeros(3), object_R=np.eye(3),
                        object_size=np.ones(3), draw_object=False,
                        surfaces=ground_tiles(st.p, GROUND_Z) + surf)
        fr.follow = (st.p.copy(), float(self.cam_heading))  # camera target of this frame
        fr.drawn_tips = tips
        return fr

    def camera(self, frame=None, distance: float = 3.6, elevation: float = -12.0, side: float = 28.0):
        """Follow camera of a frame: behind the aircraft, ``side`` deg off its track, looking down a little."""
        from ...rendering.scene_renderer import FreeCamera

        if frame is not None and hasattr(frame, "follow"):
            p, hd = frame.follow
        else:
            p, hd = self.ac.state.p, self.cam_heading
        return FreeCamera(lookat=np.asarray(p, float), distance=distance, azimuth=math.degrees(hd) - side,
                          elevation=elevation)

    # ------------------------------------------------------------ outputs
    def success(self) -> bool:
        return self.t >= self.t_end - 1e-9 and self.failed is None

    def arrays(self) -> dict:
        return {k: np.asarray(v) for k, v in self.log.items() if len(v)}

    def describe(self) -> dict:
        w = self.cfg.wing
        return {"model": "6-DoF rigid body + clamped wing modes (body-attached frame, inertial coupling), unsteady "
                         "vortex lattice (Wagner lag states, apparent mass) on the deformed wing",
                "structure": "full FE beam" if w.full else (
                    f"adaptive modal ROM ({self.ac.n_modes[0]} modes per half + full-beam snapshots, now "
                    f"{w.sizes[0]} + {w.sizes[1]})" if self.adaptive else f"{w.sizes[0]} modes per half"),
                "aero_mode": self.ac.aero.mode, "physics_dt_s": self.ac.dt, "strips": self.ac.aero.n,
                "backend": None, "backend_label": f"Python (NumPy), {1.0 / self.ac.dt:.0f} Hz"}


def _angles(R):
    from ..control import CessnaController

    return CessnaController.angles(R)


__all__ = ["FlexWingSim", "GROUND_Z", "G"]
