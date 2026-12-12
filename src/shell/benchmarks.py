"""Benchmark problems of the shell solver used by the tests and the README (small, run on the C++ engine)."""

from __future__ import annotations

import numpy as np

from .imperfection import add_imperfection
from .materials import elastic
from .mesh import cylinder
from .model import Plane, ShellModel
from .simulation import ShellSim


def classical_axial_stress(E, nu, R, t):
    return E * t / (R * np.sqrt(3.0 * (1.0 - nu**2)))


def axial_buckling(imperfection: float = 0.0, kind: str = "modal", seed: int = 0, R=0.05, t=0.5e-3, L=0.06, h=2.5e-3, E=70e9,
                   nu=0.3, speed=0.1, strain_max=0.011, backend="cpp", modal_halfwaves=7, snapshot_drop=0.8):
    """Axial compression of a thin elastic cylinder between two platens (ends fixed radially and circumferentially).

    Returns a dict: ``sigma_ratio`` (mean axial stress over the classical value E t / (R sqrt(3 (1 - nu^2)))) against
    the shortening ``disp``, the peak ratio, and the radial displacement field at the first time the load fell
    below ``snapshot_drop`` times its peak (``w``: shape (nz + 1, n_circ)).
    """
    nz = int(round(L / h))
    nth = int(round(2 * np.pi * R / h))
    X, q = cylinder(R, L, nth, nz)
    X0 = X.copy()
    if imperfection > 0:
        if kind == "random":
            X = add_imperfection(X, q, t, imperfection, "random", seed=seed)
        else:
            X = add_imperfection(X, q, t, imperfection, "modal", modes=[(imperfection, modal_halfwaves, 0, 0.0, L, 0.0)])
    ends = (X[:, 2] < 1e-9) | (X[:, 2] > L - 1e-9)
    fixv = np.zeros((len(X), 3), bool)
    fixv[ends, 0] = True
    fixv[ends, 1] = True
    m = ShellModel.build(X, q, t, elastic(E, nu, 2700), fix_v=fixv)
    m.planes = [Plane(np.array([0, 0, -t / 2]), np.array([0, 0, 1.0]), np.zeros(3), 0.0),
                Plane(np.array([0, 0, L + t / 2]), np.array([0, 0, -1.0]), np.zeros(3), 0.0)]
    sim = ShellSim(m, backend)
    scl = classical_axial_stress(E, nu, R, t)
    area = 2 * np.pi * R * t
    state = {"peak": 0.0, "snap": None}

    def log(s, rec):
        r = rec["force"][-1] / area / scl
        state["peak"] = max(state["peak"], r)
        if state["snap"] is None and state["peak"] > 0.2 and r < snapshot_drop * state["peak"]:
            xs = s.engine.positions()
            state["snap"] = (np.hypot(xs[:, 0], xs[:, 1]) - np.hypot(X0[:, 0], X0[:, 1])).reshape(nz + 1, nth)

    res = sim.crush(1, speed, strain_max * L, ramp_time=0.05 * strain_max * L / speed, log=log)
    res["sigma_ratio"] = res["force"] / area / scl
    res["peak"] = float(res["sigma_ratio"].max())
    res["w"] = state["snap"]
    res["classical_strain"] = scl / E
    res["kinetic_over_internal_max"] = float(res["kin_over_int"][len(res["kin_over_int"]) // 10:].max())
    return res


def axial_wavelength(w: np.ndarray, L: float, central: float = 0.7):
    """Axial half-wavelength of the buckle pattern of a radial displacement field w (nz + 1, n_circ): along the
    meridians with the largest amplitude, the central ``central`` fraction of the length is divided by the mean number
    of sign changes of w (mean removed per meridian); the median over the 12 strongest meridians is returned."""
    nz1, nc = w.shape
    lo, hi = int(nz1 * (1 - central) / 2), int(nz1 * (1 + central) / 2)
    seg = w[lo:hi] - w[lo:hi].mean(axis=0, keepdims=True)
    amp = np.abs(seg).max(axis=0)
    out = []
    for j in np.argsort(-amp)[:12]:
        sgn = np.sign(seg[:, j])
        sgn[sgn == 0] = 1
        n = np.sum(sgn[1:] != sgn[:-1])
        if n > 0:
            out.append((hi - lo - 1) * (L / (nz1 - 1)) / n)
    return float(np.median(out)) if out else float("inf")
