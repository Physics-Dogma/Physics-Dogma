#!/usr/bin/env python
"""Build the floating-frame reduced model of the shell ball's bounce from the full-model runs of ``ball_rom_collect.py``.

    python examples/c_beer_pong/ball_rom_build.py [--modes 40] [--near 32] [--data DIR] [--out examples/c_beer_pong/ball_rom_model.npz]

Steps: floating-frame decomposition of every training snapshot (centre of mass, mass-weighted best-fit rotation, body-frame deformation of the
translations and the nodal rotations), mass-weighted POD M-orthogonal to the six rigid modes, the near elements (centroid within ``--near``
degrees of the contact pole; every element that yields in the training runs lies within 30.4 degrees) with the nonlinear element kernel,
the reduced stiffness of the far elements, the contact candidates (nodes within 25 degrees; the training runs touch up to 18 degrees), and
the time step from the largest frequency of the reduced linearised system (safety 0.8 as the full model).
"""
import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from src.grasp.shell_ball import ShellBall  # noqa: E402
from src.shell.ball_rom import BallROM, decompose, pod_basis, rigid_modes, symmetrize_basis  # noqa: E402

DATA = "/tmp/claude-1000/-home-jinu/81e73d5b-b232-410a-be0a-2734f28d619f/scratchpad/ballrom/data"


def polar_deg(X):
    return np.degrees(np.arccos(np.clip(-X[:, 2] / np.linalg.norm(X, axis=1), -1.0, 1.0)))


def training_snapshots(ball, data, sub=2, scale=False):
    """Body-frame deformation snapshots of the training runs (every ``sub``-th stored step). With ``scale`` every run's block is divided by its
    root-mean-square M-norm, so the slow impacts (small deformation) weigh as much as the fast ones in the POD."""
    m = ball.model()
    Md = np.stack([m.mass] * 3 + [m.inertia] * 3, 1).reshape(-1)
    S = []
    for f in sorted(glob.glob(str(Path(data) / "train_*.npz"))):
        z = np.load(f)
        d = decompose(z["x"][::sub], z["th"][::sub], m.x0, m.mass)[2]
        if scale:
            d = d / np.sqrt(np.mean(np.sum(Md[None] * d * d, 1)))
        S.append(d)
    return np.concatenate(S)


def build(ball, data=DATA, modes=40, near_deg=32.0, cand_deg=25.0, S=None, symmetric=True, scale=True):
    m = ball.model()
    Xb = m.x0 - (m.mass[:, None] * m.x0).sum(0) / m.mass.sum()
    Md = np.stack([m.mass] * 3 + [m.inertia] * 3, 1).reshape(-1)
    if S is None:
        S = training_snapshots(ball, data, scale=scale)
    P, s = pod_basis(S, Md, rigid_modes(Xb), modes)
    en = np.cumsum(s ** 2) / np.sum(s ** 2)
    asym = None
    if symmetric:
        P, asym = symmetrize_basis(P, m.x0, Md)
    near = np.flatnonzero(polar_deg(m.x0[m.quads].mean(1)) < near_deg)
    cand = np.flatnonzero(polar_deg(Xb) < cand_deg)
    info = dict(snapshots=int(S.shape[0]), pod_modes=modes, pod_energy_missing=float(1 - en[modes - 1]), near_deg=near_deg, cand_deg=cand_deg,
                n_cand=int(len(cand)), sigma_y=ball.sigma_y, symmetric=symmetric, snapshot_scaling=scale,
                basis_asymmetry_before=asym)
    return BallROM.build(ball, P, near, cand, info=info)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", type=int, default=40)
    ap.add_argument("--near", type=float, default=32.0)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--no-scale", action="store_true", help="POD of the unscaled snapshots (the fast impacts dominate)")
    ap.add_argument("--out", default=str(HERE / "ball_rom_model.npz"))
    a = ap.parse_args()
    fit = json.loads((HERE / "ball_fit.json").read_text())
    ball = ShellBall(fit["sigma_y_Pa"])
    t0 = time.perf_counter()
    rom = build(ball, a.data, a.modes, a.near, scale=not a.no_scale)
    rom.save(a.out)
    print(json.dumps(rom.info, indent=1), f"dt {rom.dt:.3e} s", f"({time.perf_counter() - t0:.1f} s) -> {a.out}")


if __name__ == "__main__":
    main()
