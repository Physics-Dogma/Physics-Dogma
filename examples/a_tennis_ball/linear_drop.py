"""The whole drop with the package's floating-frame linear dynamic FEM (full or reduced): release at 1.80 m, free fall, impacts,
rebounds. One ``obj.step`` per control step ``dt``; the object substeps itself in an impact (``fem_dynamic.py``)."""

from __future__ import annotations

import sys as _sys
import time
from pathlib import Path

import numpy as np

_sys.path.insert(0, str(Path(__file__).resolve().parent))
from ball_linear import floor_face, start_drop  # noqa: E402

G = 9.81


def com_velocity_z(obj) -> float:
    """Mass-weighted mean vertical velocity of the ball in the world (the rigid translation of the state; the deformation modes
    are mass-orthogonal to it)."""
    if obj.reduced:
        return float((obj.frame_Q @ obj.vr[:3])[2])
    v = obj.world_velocity()
    m = obj.m3[::3]
    return float((m * v[:, 2]).sum() / m.sum())


class LinearDrop:
    def __init__(self, obj, height: float = 1.80, record: bool = True, frame_dt: float = 1.0 / 120.0, t_hold: float = 0.35,
                 record_times=None, dense_window=None, tilt=None) -> None:
        self.obj, self.dt, self.record, self.frame_dt, self.t_hold = obj, obj.dt, record, frame_dt, t_hold
        # extra frames for the smooth close-up (see linear_scene.plan_closeup): one frame at the first step at or after each time of
        # ``record_times`` (sorted), and every step inside ``dense_window = (t0, t1)``
        self.record_times = None if record_times is None else np.sort(np.asarray(record_times, float))
        self._ri = 0
        self.dense_window = dense_window
        self.floor = floor_face()
        start_drop(obj, height, 0.0, self.floor, tilt=tilt)   # tilt: (axis 'x' or 'y', degrees), see start_drop
        self.height = height
        self.t = 0.0
        self.frames = []           # (t, x_world (N,3) float32)
        self.t_series, self.F_series, self.zc_series, self.vc_series = [], [], [], []
        self.impacts = []          # dicts
        self._in_contact, self._cur = False, None
        self.wall_step = 0.0
        self.steps = 0
        self.max_rot = 0.0
        self._next_frame = 0.0
        self.t_end_video = 0.0
        self._v_prev = 0.0
        if record:
            self._store(0.0)

    def _wanted(self) -> bool:
        """The step is inside the dense window or is the first at or after a requested frame time."""
        want = self.dense_window is not None and self.dense_window[0] - 1e-9 <= self.t <= self.dense_window[1] + 1e-9
        rt = self.record_times
        if rt is not None and self._ri < len(rt) and self.t >= rt[self._ri] - 1e-9:
            while self._ri < len(rt) and self.t >= rt[self._ri] - 1e-9:
                self._ri += 1
            want = True
        return want

    def _store(self, t: float) -> None:
        self.frames.append((t, self.obj.world_positions().astype(np.float32)))

    def step(self) -> None:
        o = self.obj
        t0 = time.perf_counter()
        st = o.step([], self.floor)
        self.wall_step += time.perf_counter() - t0
        self.steps += 1
        self.t += self.dt
        F = float(st.forces["floor"].normal)
        vz = com_velocity_z(o)
        self.t_series.append(self.t)
        self.F_series.append(F)
        self.zc_series.append(float(o.frame_p[2]))
        self.vc_series.append(vz)
        if F > 0.05 and not self._in_contact:
            self._in_contact = True
            self._cur = {"t_touch": self.t - 0.5 * self.dt, "v_in": -self._v_prev, "peak": 0.0, "steps": 0}
        if self._in_contact:
            self._cur["peak"] = max(self._cur["peak"], F)
            self._cur["steps"] += 1
            if F < 0.02 and self._cur["peak"] > 5.0:
                self._cur.update(t_leave=self.t - 0.5 * self.dt, v_out=vz)
                self._cur["e"] = vz / self._cur["v_in"]
                self._cur["rot_deg"] = self.max_rot
                self.impacts.append(self._cur)
                self._in_contact = False
        self.max_rot = max(self.max_rot, float(np.degrees(np.arccos(np.clip(0.5 * (np.trace(o.frame_Q) - 1.0), -1.0, 1.0)))))
        self._v_prev = vz
        if self.record and (self._in_contact or (self.impacts and self.t - self.impacts[-1]["t_leave"] < 2 * self.dt) or self.t >= self._next_frame or self._wanted()):
            self._store(self.t)
            self._next_frame = self.t + self.frame_dt

    def run(self, n_impacts: int = 4, t_max: float = 5.0, progress=None) -> None:
        self.n_target = n_impacts
        while len(self.impacts) < n_impacts and self.t < t_max:
            self.step()
            if progress is not None and self.steps % 500 == 0:
                progress(self)
        self.t_end_video = self.t + 0.15

    n_target = 4

    @property
    def done(self) -> bool:
        return len(self.impacts) >= self.n_target or self.t >= 5.0

    @property
    def phase(self) -> str:
        return self.phase_at(self.t)

    def success(self) -> bool:
        return len(self.impacts) >= self.n_target

    def phase_at(self, ts: float) -> str:
        if not self.impacts or ts < self.impacts[0]["t_touch"]:
            return "fall"
        for k, im in enumerate(self.impacts):
            if im["t_touch"] <= ts <= im["t_leave"]:
                return f"impact {k + 1}"
        return "flight"

    def flight_times(self) -> list:
        return list(np.diff(self.touch_times()))

    def touch_times(self) -> list:
        return [im["t_touch"] for im in self.impacts]
