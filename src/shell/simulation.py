"""Backend choice and the run loop of the shell solver."""

from __future__ import annotations

import time

import numpy as np

from .model import ShellModel

BACKENDS = ("warp", "cpp", "python")


def available_backends() -> list[str]:
    out = []
    try:
        from ..native.backends import warp_available

        if warp_available():
            out.append("warp")
    except Exception:
        pass
    try:
        from ..native import AVAILABLE

        if AVAILABLE and hasattr(__import__("src.native", fromlist=["_native"])._native, "ShellSolver"):
            out.append("cpp")
    except Exception:
        pass
    out.append("python")
    return out


def select_backend(prefer: str | None = "auto") -> str:
    import os

    b = (prefer or os.environ.get("SIM_BACKEND", "auto")).lower()
    if b in ("cpu", "c++"):
        b = "cpp"
    if b == "auto":
        return available_backends()[0]
    if b not in BACKENDS:
        raise ValueError(f"unknown shell backend {b!r}; choices: auto, {', '.join(BACKENDS)} (no Taichi engine for shells)")
    if b not in available_backends():
        raise RuntimeError(f"shell backend {b!r} is not available here (available: {available_backends()})")
    return b


def make_engine(model: ShellModel, backend: str = "auto"):
    b = select_backend(backend)
    if b == "python":
        from .reference import ReferenceEngine

        return ReferenceEngine(model)
    if b == "cpp":
        from .cpp_engine import CppEngine

        return CppEngine(model)
    from .warp_engine import WarpEngine

    return WarpEngine(model)


class ShellSim:
    """Engine plus an energy history. ``run`` advances in chunks and records energies at every chunk end."""

    def __init__(self, model: ShellModel, backend: str = "auto"):
        self.model = model
        self.engine = make_engine(model, backend)
        self.backend = self.engine.name
        self.history: list[dict] = []
        self.wall = 0.0

    def record(self):
        e = self.engine.energies()
        e["time"] = self.engine.time
        e["step"] = self.engine.steps
        self.history.append(e)
        return e

    def run(self, n_steps: int, chunk: int = 100, before_chunk=None, after_chunk=None, adapt_dt: bool = True):
        """Advance ``n_steps`` in chunks. With ``adapt_dt`` the time step follows the current element lengths
        (elements shrink in folds) at the start of every chunk; it never exceeds the initial step."""
        done = 0
        eng = self.engine
        while done < n_steps:
            k = min(chunk, n_steps - done)
            if adapt_dt:
                eng.set_dt(min(eng.stable_dt(self.model.dt_safety), self.model.dt))
            if before_chunk is not None:
                before_chunk(self, done)
            t0 = time.perf_counter()
            eng.step(k)
            eng.synchronize()
            self.wall += time.perf_counter() - t0
            done += k
            self.record()
            if after_chunk is not None:
                after_chunk(self, done)

    def energy_balance(self):
        """Relative energy balance error and kinetic / internal ratio of the last record."""
        e = self.history[-1] if self.history else self.record()
        sinks = e["kinetic"] + e["internal"] + e["hourglass"] + e["damping"] + e["contact_dissipation"] + e["contact_potential"]
        ext = e["external"]
        err = (ext - sinks) / max(abs(ext), abs(sinks), 1e-30)
        return dict(error=err, kinetic_over_internal=e["kinetic"] / max(e["internal"] + e["hourglass"], 1e-30))


    def crush(self, plane: int, speed: float, max_disp: float, direction=(0.0, 0.0, -1.0), ramp_time: float = 0.0,
              chunk: int = 200, max_wall: float | None = None, snapshot_every: float | None = None, log=None,
              adapt_dt: bool = True):
        """Drive a rigid plane at ``speed`` (smooth start over ``ramp_time`` simulated seconds) along ``direction``
        until it has moved ``max_disp``; record the platen force at every chunk.

        Returns a dict with ``disp``, ``force`` (force of the can on the plane projected on the push direction, the
        mean over the chunk), ``time``, ``kinetic_over_internal``, ``steps``, ``wall`` and ``snapshots``.
        """
        eng = self.engine
        d = np.asarray(direction, float)
        d = d / np.linalg.norm(d)
        p0 = np.array(eng.plane_positions()[plane])
        rec = dict(disp=[], force=[], time=[], kin_over_int=[], dt=[])
        snaps = []
        next_snap = 0.0
        t_sim = 0.0
        wall0 = time.perf_counter()
        disp = 0.0
        eng.reset_plane_impulse()
        while disp < max_disp:
            if adapt_dt:
                eng.set_dt(min(eng.stable_dt(self.model.dt_safety), self.model.dt))
            dt = eng.dt
            s = 1.0 if ramp_time <= 0 else min(1.0, t_sim / ramp_time)
            s = s * s * (3 - 2 * s)
            eng.set_plane_velocity(plane, d * speed * s)
            eng.reset_plane_impulse()
            t0 = time.perf_counter()
            eng.step(chunk)
            eng.synchronize()
            self.wall += time.perf_counter() - t0
            t_sim += chunk * dt
            imp = np.asarray(eng.plane_impulse_total())[plane]
            F = -float(imp @ d) / (chunk * dt)  # plane pushes into the can along d: force on the plane is -d * F
            disp = float((np.asarray(eng.plane_positions()[plane]) - p0) @ d)
            en = self.record()
            rec["disp"].append(disp)
            rec["force"].append(F)
            rec["time"].append(t_sim)
            rec["dt"].append(dt)
            rec["kin_over_int"].append(en["kinetic"] / max(en["internal"] + en["hourglass"], 1e-30))
            if snapshot_every is not None and disp >= next_snap:
                snaps.append((disp, eng.positions()))
                next_snap += snapshot_every
            if log is not None:
                log(self, rec)
            if max_wall is not None and time.perf_counter() - wall0 > max_wall:
                break
        out = {k: np.array(v) for k, v in rec.items()}
        out["steps"] = eng.steps
        out["wall"] = time.perf_counter() - wall0
        out["snapshots"] = snaps
        return out
