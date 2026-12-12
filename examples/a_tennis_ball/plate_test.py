"""Slow compression of the linear ball between two rigid flat plates (static solves, isothermal gas, pressure included) and the
calibration of E on the ITF forward deformation at 80.1 N."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

import numpy as np
from scipy.interpolate import PchipInterpolator

_sys.path.insert(0, str(_Path(__file__).resolve().parent))
from ball_linear import P0_GAUGE, R_OUT, BallStatic, floor_face  # noqa: E402
from plate_tangent import PlateTangentBall  # noqa: E402
from src.grasp.panda_pads import RigidFace  # noqa: E402

FORCE = 80.1


def compress(E: float, closure: float, n: int = 10, layers: int = 2, steps: int = 7,
             mu: float = 0.5, penalty_alpha: float = 20.0, *, p0_gauge: float = P0_GAUGE,
             rho_shell: float | None = None, tangent: bool = False, rom=None, snapshots=None):
    """Plate closures and forces, optionally with log-parameter tangents and POD training snapshots."""
    ball_type = PlateTangentBall if tangent else BallStatic
    b = ball_type(E, n=n, n_layers=layers, gamma_gas=1.0, penalty_alpha=penalty_alpha, support_factor=1.0,
                  p0_gauge=p0_gauge, rho_shell=rho_shell, rom=rom)
    bottom = floor_face(mu)
    top = RigidFace(np.array([0.0, 0.0, 2 * R_OUT]), np.diag([1.0, -1.0, -1.0]), mu=mu, name="top")
    b.place(bottom, [top], (0.0, 0.0), b.ball_to_mesh_axes())
    if snapshots is not None:
        snapshots.append(b.deformation_mesh_frame())
    z_top = float(b.X[:, 2].max())
    cs, Fs = [0.0], [0.0]
    slopes = [np.zeros(2)]
    for k in range(1, steps + 1):
        d = closure * k / steps
        st = b.step([top.moved([0.0, 0.0, z_top - d], top.R)], bottom)
        cs.append(d)
        Fs.append(float(st.forces["top"].normal))
        if snapshots is not None:
            snapshots.append(b.deformation_mesh_frame())
        if tangent:
            slopes.append(b.top_sensitivity.copy())
    if tangent:
        return np.array(cs), np.array(Fs), np.array(slopes)
    return np.array(cs), np.array(Fs)


def delta_at_force(E: float, target_mm: float = 6.2, **kw) -> float:
    c, F = compress(E, 1.4e-3 * target_mm, **kw)
    return float(PchipInterpolator(F, c)(FORCE)), c, F


def calibrate_E(target_mm: float, E0: float = 2e7, tol_mm: float = 0.003, log=print, **kw) -> dict:
    hist = []

    def f(E):
        d, c, F = delta_at_force(E, target_mm, **kw)
        hist.append((E, 1e3 * d))
        log(f"    E = {E:.4e} Pa -> closure at 80.1 N = {1e3 * d:.4f} mm")
        return 1e3 * d - target_mm

    x0, x1 = np.log(E0), np.log(E0 * 1.1)
    f0, f1 = f(np.exp(x0)), f(np.exp(x1))
    for _ in range(8):
        if abs(f1) < tol_mm:
            break
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        x0, f0, x1 = x1, f1, x2
        f1 = f(np.exp(x1))
    return {"target_mm": target_mm, "E": float(np.exp(x1)), "achieved_mm": float(f1 + target_mm), "history": hist}


if __name__ == "__main__":
    import time

    t = time.time()
    c, F = compress(float(_sys.argv[1]) if len(_sys.argv) > 1 else 2e7, 9e-3)
    print(np.round(c * 1e3, 2), np.round(F, 1), time.time() - t)
