"""The whole drop as a stepwise simulation: hold in the Panda hand, release, free fall from 1.80 m, impacts with the full FEM
model, shell vibration after each impact (full model, coarse step), rigid ballistic flight of the centre of mass in between.

``DropSimulation.step()`` advances the simulated time by one step of the current phase; the phases are

    hold      the ball rests in the closed hand, the fingers then open (kinematic Panda)
    fall      ballistic centre of mass (free fall, no drag), shell at its inflated rest shape
    impact    full FEM model, Newmark step ``dt`` (``ImpactSim``) until the contact has ended
    vibrate   full FEM model of the free shell (no floor, no gravity: free fall does not change the relative motion), step
              ``dt_flight`` for ``vibrate_s`` seconds, so the shell state is carried into the next impact
    flight    ballistic centre of mass, shell state frozen

The same object serves the headless run, the video and the live window.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ball_model import G, Ball, ImpactSim, R_OUT, StepError, relative_state
from ball_scene import BALL_X, DROP_HEIGHT, FLOOR_Z

T_OPEN0, T_OPEN1 = 0.20, 0.35      # the fingers start to open at 0.20 s and are fully open at 0.35 s
T_RELEASE = 0.35                    # the ball starts to fall when the pads have left it
GRIP_JOINT = R_OUT                  # finger slide joint value that closes the pads on the ball (pad gap = ball diameter)
OPEN_JOINT = 0.040


@dataclass
class DropSimulation:
    ball: Ball
    dt: float = 5e-5
    gamma: float = 0.6
    n_impacts: int = 4
    gap0: float = 5e-4
    dt_flight: float = 5e-4
    vibrate_s: float = 0.06
    dt_ballistic: float = 1.0 / 240.0
    record: bool = False
    record_every: tuple = (2, 4, 4, 4)
    t: float = 0.0
    phase: str = "hold"
    done: bool = False
    impacts: list = field(default_factory=list)
    wall: dict = field(default_factory=lambda: {"impact": 0.0, "vibrate": 0.0, "other": 0.0})

    def __post_init__(self) -> None:
        b = self.ball
        self.u = b.u_inf.copy()                  # shell state relative to its COM (rest shape)
        self.v = np.zeros(b.n_dof)
        self.zc = FLOOR_Z + DROP_HEIGHT + R_OUT   # centre-of-mass height in the renderer frame
        self.vc = 0.0
        self.t_release = T_RELEASE
        self.opening = GRIP_JOINT
        self._imp: ImpactSim | None = None
        self._ph_t0 = 0.0                         # simulated time at the start of the phase
        self._v_in = None
        self._vib_left = 0.0
        self._cache = {}
        self._a = None
        self.touch_times: list[float] = []        # global time of the first touch of every impact
        self.t_start_imp = 0.0
        self.history = []                         # (t, zc) at every ballistic step, for plots
        self.world_offset = 0.0

    # ----------------------------------------------------------------------------- helpers
    def finger_opening(self) -> float:
        f = np.clip((self.t - T_OPEN0) / (T_OPEN1 - T_OPEN0), 0.0, 1.0)
        return GRIP_JOINT + (OPEN_JOINT - GRIP_JOINT) * float(f * f * (3.0 - 2.0 * f))

    def render_state(self):
        """(x_world (N, 3) quarter-model node positions in the renderer frame, finger opening)."""
        b = self.ball
        if self.phase == "impact":
            im = self._imp
            x = b.X0 + im.u.reshape(-1, 3)
            off = FLOOR_Z - im.floor_z
            x = x + np.array([BALL_X, 0.0, off])
        else:
            x = b.X0 + self.u.reshape(-1, 3) + np.array([BALL_X, 0.0, self.zc - b.com_displacement(self.u) * 0.0])
        return x, self.finger_opening() if self.t < T_OPEN1 + 0.2 else OPEN_JOINT

    # ----------------------------------------------------------------------------- stepping
    def step(self) -> None:
        t0 = time.perf_counter()
        ph = self.phase
        if ph in ("hold", "fall", "flight"):
            self._ballistic()
            self.wall["other"] += time.perf_counter() - t0
        elif ph == "impact":
            self._impact_step()
            self.wall["impact"] += time.perf_counter() - t0
        elif ph == "vibrate":
            self._vibrate_step()
            self.wall["vibrate"] += time.perf_counter() - t0

    def _ballistic(self) -> None:
        if self.phase == "hold":
            h = min(self.dt_ballistic, self.t_release - self.t)
            self.t += h
            if self.t >= self.t_release - 1e-12:
                self.phase, self.vc, self._ph_t0 = "fall", 0.0, self.t
            return
        zc_touch = FLOOR_Z + R_OUT + self.gap0          # COM height when the lowest point is gap0 above the floor
        # time left until the ball passes that height going down
        a, b_, c = -0.5 * G, self.vc, self.zc - zc_touch
        disc = b_ * b_ - 4 * a * c
        t_hit = (-b_ - np.sqrt(disc)) / (2 * a)
        t_hit = max(t_hit, 0.0)
        h = min(self.dt_ballistic, t_hit)
        self.zc += self.vc * h - 0.5 * G * h * h
        self.vc -= G * h
        self.t += h
        self.history.append((self.t, self.zc))
        if h >= t_hit - 1e-12:
            self._start_impact()

    def _start_impact(self) -> None:
        k = len(self.impacts)
        v_in = -self.vc
        rec = self.record_every[min(k, len(self.record_every) - 1)]
        self._imp = ImpactSim(self.ball, v_in, self.dt, u_rel=self.u, v_rel=self.v, gap0=self.gap0, gamma=self.gamma,
                              record=self.record, record_every=rec)
        self.t_start_imp = self.t
        self.phase = "impact"

    def _impact_step(self) -> None:
        im = self._imp
        im.step()
        self.t = self.t_start_imp + im.t
        if im.done:
            res = im.result()
            self.impacts.append(res)
            self.touch_times.append(self.t_start_imp + res.t_touch)
            self.t_leave = self.t_start_imp + res.t_leave
            self.u, self.v, self._a = res.u, res.v, None
            self.zc, self.vc = FLOOR_Z + R_OUT, res.v_out
            self.phase = "vibrate" if len(self.impacts) < self.n_impacts else "done_impact"
            self._vib_left = self.vibrate_s
            self._cache = {}
            if self.phase == "done_impact":
                self.done, self.phase = True, "end"

    def _vibrate_step(self) -> None:
        b = self.ball
        if self._a is None:
            self._a = b.accel(self.u, self.v, gravity=False)
        h = min(self.dt_flight, self._vib_left)
        self.u, self.v, self._a, _ = b.step(self.u, self.v, self._a, h, contact=None, gravity=False, gamma=self.gamma,
                                            cache=self._cache if h == self.dt_flight else None)
        self.zc += self.vc * h - 0.5 * G * h * h
        self.vc -= G * h
        self.t += h
        self._vib_left -= h
        self.history.append((self.t, self.zc))
        if self._vib_left <= 1e-12:
            self.u, self.v = relative_state(b, self.u, self.v)
            self.ke_rel_end = b.kinetic_relative(self.v)
            self.phase = "flight"
            self.wall.setdefault("vibrate_ke", []).append(self.ke_rel_end)

    def success(self) -> bool:
        """For the live loop's closing line: all requested impacts were simulated."""
        return self.done and len(self.impacts) >= self.n_impacts

    # ----------------------------------------------------------------------------- results
    def run(self, progress=None) -> None:
        n = 0
        while not self.done:
            self.step()
            n += 1
            if progress is not None and n % 20 == 0:
                progress(self)

    def flight_times(self) -> list[float]:
        """Time between the first touch of successive impacts [s] (what the video measurement gives)."""
        return list(np.diff(self.touch_times))
