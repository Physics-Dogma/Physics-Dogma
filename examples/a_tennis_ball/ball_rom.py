"""Reduced basis of the linear tennis ball: mass-weighted POD of full-model impact runs at OTHER speeds than the test drop.

Training (each run's snapshots divided by its impact speed so that slow impacts weigh as much as fast ones): the full floating-frame model (``BallDynamic`` without ``rom``) is dropped from 1 mm above the floor at each training
speed; the body-frame state is recorded after every control step (impact, rebound and 12 ms of shell vibration). The rigid part
is removed (mass projection on the six rigid modes), the snapshots are compressed by an SVD in the mass metric, and the first r
left singular vectors, divided by sqrt(m), are the deformation modes ``Phi`` (``B = [R6, Phi]`` in the package's reduced model).
The test drop (1.80 m, 5.94 m/s, then 4.2, 2.9, 2.0 m/s after the bounces) is never a training case.
"""

from __future__ import annotations

import hashlib
import os
import json
import sys as _sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_sys.path.insert(0, str(HERE))

TRAIN_SPEEDS = (1.0, 1.4, 2.0, 2.7, 3.6, 4.8, 7.0)      # m/s, upright; the test impacts are 5.94, 4.16, 3.04, 2.30, 1.77
TRAIN_TILTS = [(4.0, ax, d) for ax in "xy" for d in (-22, -12, -5, 5, 12, 22)] + [(2.0, ax, d) for ax in "xy" for d in (-10, 10)]
# tilted impacts: the contact patch leaves the pole, the basis needs the asymmetric shapes (a bounce is unstable to a small tilt)
TRAIN_CASES = [(v, None, 0.0) for v in TRAIN_SPEEDS] + [(v, ax, d) for v, ax, d in TRAIN_TILTS]
TRAIN_DT = 2.5e-4
TRAIN_TIME = 0.016                              # s of each training run after the start


def _run_case(args):
    E, beta, n, layers, (v_in, axis, deg), penalty, subs = args
    from ball_linear import BallDynamic, floor_face, start_drop

    obj = BallDynamic(E, beta, n=n, n_layers=layers, dt=TRAIN_DT, rho_inf=1.0, penalty_alpha=penalty, impact_substeps=subs)
    floor = floor_face()
    start_drop(obj, 1e-3, v_in, floor, tilt=None if axis is None else (axis, deg))
    S = []
    t0 = time.perf_counter()
    for _ in range(int(TRAIN_TIME / TRAIN_DT)):
        obj.step([], floor)
        S.append(np.asarray(obj.z, np.float32).copy())
    return np.array(S) / v_in, time.perf_counter() - t0, obj.m3.copy(), obj.R6.copy()   # amplitude-normalised: every speed weighs the same


def build_training(E, beta, n, layers, penalty, subs, path: Path, workers: int = 3, log=print) -> dict:
    from multiprocessing import get_context

    t0 = time.perf_counter()
    jobs = [(E, beta, n, layers, c, penalty, subs) for c in TRAIN_CASES]
    with get_context("spawn").Pool(min(workers, len(jobs))) as pool:
        res = pool.map(_run_case, jobs)
    m3, R6 = res[0][2], res[0][3]
    S = np.concatenate([r[0] for r in res])
    sq = np.sqrt(m3)
    Y = S.astype(float).T * sq[:, None]
    Pm = R6.T * m3
    Y = Y - (R6 * sq[:, None]) @ np.linalg.solve(R6.T @ (m3[:, None] * R6), (Pm @ S.astype(float).T))   # remove the rigid part (mass metric)
    U, s, _ = np.linalg.svd(Y, full_matrices=False)
    Phi = (U[:, :120] / sq[:, None]).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, Phi=Phi, s=s, snapshots=len(S), wall=[r[1] for r in res])
    tmp.replace(path)
    log(f"[rom] training {len(S)} amplitude-normalised snapshots from {len(jobs)} full runs ({time.perf_counter() - t0:.0f} s)")
    return {"wall_train_s": time.perf_counter() - t0, "walls": [r[1] for r in res]}


def training_path(E, beta, n, layers, penalty) -> Path:
    h = hashlib.sha1(repr((round(E, 3), round(beta, 12), n, layers, penalty, TRAIN_CASES, TRAIN_DT, TRAIN_TIME)).encode()).hexdigest()[:12]
    cache = Path(os.environ.get("TENNIS_ROM_CACHE", HERE.parents[1] / "results" / "rom"))
    return cache / f"tennis_ball_pod_{h}.npz"


def load_basis(E, beta, n, layers, penalty, subs, r: int, log=print):
    path = training_path(E, beta, n, layers, penalty)
    if not path.exists():
        build_training(E, beta, n, layers, penalty, subs, path, log=log)
    with np.load(path) as d:
        Phi, s = d["Phi"][:, :r].astype(float), d["s"]
    energy = float((s[:r] ** 2).sum() / (s ** 2).sum())
    return Phi, {"static_modes": r, "fixed_interface_modes": 0, "pod_energy": energy, "singular_values_first": s[:10].tolist(),
                 "training_cases": [list(c) for c in TRAIN_CASES], "basis_file": str(path)}
