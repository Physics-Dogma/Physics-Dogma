"""Video pipeline helpers of the rod examples (CLAUDE.md: states, clips, two videos).

* :class:`StateRecorder`: step 1, the state of every saved frame (``fps`` per simulated second) to ``<run>/states/``
  (time, Panda joints and finger slide, every rod node, the per-node deformation measure, scene quantities).
* :func:`tube_mesh`: a rod drawn as a tube (rings of ``sides`` vertices along the centreline, ring frames parallel
  transported), per-vertex scalars for the white to red deformation colour map.
* :func:`speed_row_text`: the "simulation speed" row of the detailed video, read from ``<run>/timing.json`` written by
  the example's ``run_timed.py`` (a physics-only run alone on an idle machine); "not measured yet" without it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..utils import video_pipeline as vp


class StateRecorder:
    def __init__(self, directory, fps: float) -> None:
        self.w = vp.StateWriter(directory, chunk_frames=120)
        self.dt = 1.0 / fps
        self.next_t = 0.0
        self.times, self.phase_ids = [], []

    def due(self, t: float) -> bool:
        return t >= self.next_t - 1e-9

    def add(self, t: float, phase_id: int, arrays: dict) -> None:
        self.w.add(arrays)
        self.times.append(t)
        self.phase_ids.append(phase_id)
        self.next_t += self.dt

    def close(self, phases, meta: dict, static: dict | None = None) -> dict:
        return self.w.close(times=self.times, phases=list(phases), phase_ids=self.phase_ids, meta=meta, static=static)


def _perp(t):
    a = np.array([1.0, 0.0, 0.0]) if abs(t[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = a - (a @ t) * t
    return u / np.linalg.norm(u)


def tube_mesh(P, radius: float, scalar=None, sides: int = 8, bands=None):
    """Vertices (N sides, 3), triangles, per-vertex scalars of a tube along the polyline ``P`` (N, 3).
    ``bands``: optional (lo, hi) fraction of each segment drawn as a dark ring at every node (the mesh lines of the
    close-up), returned as a second triangle set ``(V2, F2)``."""
    P = np.asarray(P, float)
    n = len(P)
    T = np.zeros_like(P)
    T[1:-1] = P[2:] - P[:-2]
    T[0], T[-1] = P[1] - P[0], P[-1] - P[-2]
    T /= np.maximum(np.linalg.norm(T, axis=1), 1e-15)[:, None]
    U = np.zeros_like(P)
    U[0] = _perp(T[0])
    for i in range(1, n):
        b = np.cross(T[i - 1], T[i])
        nb = np.linalg.norm(b)
        u = U[i - 1]
        if nb > 1e-12:
            b /= nb
            n1, n2 = np.cross(T[i - 1], b), np.cross(T[i], b)
            u = (u @ T[i - 1]) * T[i] + (u @ n1) * n2 + (u @ b) * b
        u = u - (u @ T[i]) * T[i]
        U[i] = u / np.linalg.norm(u)
    W = np.cross(T, U)
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ring = np.cos(a)[None, :, None] * U[:, None, :] + np.sin(a)[None, :, None] * W[:, None, :]
    V = (P[:, None, :] + radius * ring).reshape(-1, 3)
    F = []
    for i in range(n - 1):
        for k in range(sides):
            a0, a1 = i * sides + k, i * sides + (k + 1) % sides
            b0, b1 = a0 + sides, a1 + sides
            F += [[a0, b0, b1], [a0, b1, a1]]
    F = np.asarray(F, np.int64)
    S = None if scalar is None else np.repeat(np.asarray(scalar, float), sides)
    return V, F, S


def node_bands(P, radius: float, width: float, sides: int = 8):
    """Short dark rings at the nodes (``width`` along the rod, slightly wider than the tube): the rod's discretisation."""
    P = np.asarray(P, float)
    T = np.zeros_like(P)
    T[1:-1] = P[2:] - P[:-2]
    T[0], T[-1] = P[1] - P[0], P[-1] - P[-2]
    T /= np.maximum(np.linalg.norm(T, axis=1), 1e-15)[:, None]
    Vs, Fs = [], []
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    for i in range(len(P)):
        u = _perp(T[i])
        w = np.cross(T[i], u)
        ring = np.cos(a)[:, None] * u + np.sin(a)[:, None] * w
        base = len(Vs) * 2 * sides if False else sum(len(v) for v in Vs)
        V = np.vstack([P[i] - 0.5 * width * T[i] + 1.15 * radius * ring, P[i] + 0.5 * width * T[i] + 1.15 * radius * ring])
        F = []
        for k in range(sides):
            a0, a1 = base + k, base + (k + 1) % sides
            F += [[a0, a0 + sides, a1 + sides], [a0, a1 + sides, a1]]
        Vs.append(V)
        Fs.append(np.asarray(F, np.int64))
    return np.vstack(Vs), np.vstack(Fs)


def speed_row_text(run_dir) -> tuple[str, str]:
    """(value, note) of the simulation-speed row: the physics-only real-time factor of the timing run, or "not measured
    yet" (timing.json is written only by run_timed.py, alone on an idle machine)."""
    p = Path(run_dir) / "timing.json"
    if not p.exists():
        return "not measured yet", "physics only, run_timed.py on an idle machine"
    d = json.loads(p.read_text())
    note = f"physics only, {d.get('sim_s', 0):.1f} s simulated in {d.get('physics_wall_s', 0):.1f} s"
    if d.get("load_before") is not None:
        note += f"\nload before {d['load_before']:.2f}, after {d.get('load_after', float('nan')):.2f}"
    return f"{d['rtf']:.2f}x real time", note
