"""Calibration of the tennis-ball model (writes ``calibration.json`` next to this file).

1. Young's modulus E: slow compression between two rigid flat plates (quasi-static, isothermal gas, pressure included) to
   80.1 N (18 lbf) must give the ITF forward deformation 0.62 cm (midpoint of 0.495 to 0.74 cm); E is also found for
   the two ends of the band. Secant iteration on ln E.
2. Damping beta (Rayleigh, C = beta K): the first impact at 5.94 m/s (1.80 m drop) must give e_1 = 0.70 (rebound COM speed
   over impact COM speed). Secant iteration on beta.
3. Convergence of e_1 in the time step, at the calibrated (E, beta).

    python examples/a_tennis_ball/calibrate.py [--stage E|beta|dt|all] [--n 16] [--layers 2]
"""

from __future__ import annotations

import argparse
import json
import sys as _sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

_sys.path.insert(0, str(Path(__file__).resolve().parent))
from ball_model import Ball, G, run_impact, shell_mesh  # noqa: E402

HERE = Path(__file__).resolve().parent
FILE = HERE / "calibration.json"
FORCE_ITF = 80.1                       # 18 lbf [N]
DELTA_BAND_MM = (4.95, 6.2, 7.4)       # ITF forward deformation: low end, midpoint (target), high end
V_IN = float(np.sqrt(2.0 * G * 1.80))  # 5.94 m/s
E_TARGET = 0.70


def delta_at_force(ball: Ball, target_mm: float, force: float = FORCE_ITF, steps: int = 8) -> tuple[float, np.ndarray, np.ndarray]:
    closure = 1e-3 * target_mm * 1.35
    c, F = ball.plates(closure, steps=steps)
    return float(PchipInterpolator(F, c)(force)), c, F


def calibrate_E(target_mm: float, mesh, n: int, layers: int, E0: float = 3.0e7, tol_mm: float = 0.003, log=print) -> dict:
    """Secant on ln E so that the closure at 80.1 N equals ``target_mm``."""
    hist = []

    def f(E):
        t0 = time.time()
        b = Ball(E=E, n=n, n_layers=layers, mesh=mesh)
        d, c, F = delta_at_force(b, target_mm)
        hist.append((E, 1e3 * d))
        log(f"    E = {E:.4e} Pa -> closure at 80.1 N = {1e3 * d:.4f} mm ({time.time() - t0:.0f} s)")
        return 1e3 * d - target_mm

    x0, x1 = np.log(E0), np.log(E0 * 1.08)
    f0, f1 = f(np.exp(x0)), f(np.exp(x1))
    for _ in range(8):
        if abs(f1) < tol_mm:
            break
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        x0, f0, x1 = x1, f1, x2
        f1 = f(np.exp(x1))
    return {"target_mm": target_mm, "E": float(np.exp(x1)), "achieved_mm": float(f1 + target_mm), "history": hist}


def calibrate_beta(ball: Ball, dt: float, gamma: float, e_target: float = E_TARGET, b0: float = 6e-6, tol: float = 5e-4, log=print) -> dict:
    hist = []

    def f(beta):
        t0 = time.time()
        ball.set_beta(beta)
        r = run_impact(ball, V_IN, dt, gamma=gamma)
        hist.append((beta, r.e))
        log(f"    beta = {beta:.4e} s -> e_1 = {r.e:.4f}, contact {1e3 * r.contact_time:.2f} ms, peak {r.force.max():.0f} N ({time.time() - t0:.0f} s)")
        return r.e - e_target

    x0, x1 = b0, 1.5 * b0
    f0, f1 = f(x0), f(x1)
    for _ in range(8):
        if abs(f1) < tol:
            break
        x2 = max(x1 - f1 * (x1 - x0) / (f1 - f0), 1e-6)
        x0, f0, x1 = x1, f1, x2
        f1 = f(x1)
    return {"beta": float(x1), "e1": float(f1 + e_target), "history": hist}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["E", "beta", "dt", "all"], default="all")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dt", type=float, default=5e-5)
    ap.add_argument("--gamma", type=float, default=0.6)
    ap.add_argument("--dts", type=float, nargs="*", default=[2e-4, 1e-4, 5e-5, 2.5e-5])
    a = ap.parse_args()
    cal = json.loads(FILE.read_text()) if FILE.exists() else {}
    mesh = shell_mesh(a.n, a.layers)
    cal.update(n=a.n, layers=a.layers, dt=a.dt, gamma=a.gamma)
    if a.stage in ("E", "all"):
        cal["E_band"] = {}
        for tgt in DELTA_BAND_MM:
            print(f"[E] closure at 80.1 N = {tgt} mm", flush=True)
            r = calibrate_E(tgt, mesh, a.n, a.layers, E0=cal.get("E", 3.0e7))
            cal["E_band"][f"{tgt}"] = r
            if tgt == 6.2:
                cal["E"] = r["E"]
            FILE.write_text(json.dumps(cal, indent=1))
    if a.stage in ("beta", "all"):
        print(f"[beta] E = {cal['E']:.4e}, dt {a.dt}, gamma {a.gamma}", flush=True)
        b = Ball(E=cal["E"], n=a.n, n_layers=a.layers, mesh=mesh)
        cal["beta_fit"] = calibrate_beta(b, a.dt, a.gamma)
        cal["beta"] = cal["beta_fit"]["beta"]
        FILE.write_text(json.dumps(cal, indent=1))
    if a.stage in ("dt", "all"):
        b = Ball(E=cal["E"], beta=cal["beta"], n=a.n, n_layers=a.layers, mesh=mesh)
        rows = []
        for dt in a.dts:
            t0 = time.time()
            r = run_impact(b, V_IN, dt, gamma=a.gamma)
            rows.append({"dt": dt, "e1": r.e, "contact_ms": 1e3 * r.contact_time, "peak_N": float(r.force.max()), "wall_s": time.time() - t0})
            print(f"[dt] {rows[-1]}", flush=True)
        cal["dt_convergence"] = rows
        FILE.write_text(json.dumps(cal, indent=1))


if __name__ == "__main__":
    main()
