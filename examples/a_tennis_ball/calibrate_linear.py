"""Calibration of the linear tennis-ball model (writes ``calibration_linear.json``).

    python examples/a_tennis_ball/calibrate_linear.py E <target_mm>     # E from the ITF plate test (static solves), one band at a time
    python examples/a_tennis_ball/calibrate_linear.py beta              # damping for e_1 = 0.70 at 5.94 m/s (full model, ball started 1 mm above the floor)
    python examples/a_tennis_ball/calibrate_linear.py dt                # e_1 against the control step and the impact substeps
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ball_linear import BallDynamic, com_world_velocity, floor_face, start_drop  # noqa: E402

FILE = HERE / "calibration_linear.json"
V_IN = float(np.sqrt(2 * 9.81 * 1.80))
N_MESH, LAYERS = 10, 2
PEN, SUBS = 20.0, 8


def load() -> dict:
    return json.loads(FILE.read_text()) if FILE.exists() else {}


def save(update: dict) -> None:
    d = load()
    for k, v in update.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            d[k].update(v)
        else:
            d[k] = v
    FILE.write_text(json.dumps(d, indent=1))


def first_impact(E: float, beta: float, dt: float, n: int = N_MESH, layers: int = LAYERS, subs: int = SUBS, gap: float = 1e-3,
                 obj=None, rom=None, max_steps: int = 2000):
    """Drop of the ball from ``gap`` above the floor at V_IN; runs until the contact has ended. Returns (e, contact_ms, peak_N, wall_s, obj)."""
    if obj is None:
        obj = BallDynamic(E, beta, n=n, n_layers=layers, dt=dt, rho_inf=1.0, penalty_alpha=PEN, impact_substeps=subs, rom=rom)
    floor = floor_face()
    start_drop(obj, gap, V_IN, floor)
    t0 = time.perf_counter()
    touched, k, F = False, 0, []
    while k < max_steps:
        st = obj.step([], floor)
        k += 1
        f = float(st.forces["floor"].normal)
        F.append(f)
        touched |= f > 1.0
        if touched and f < 0.01:
            break
    vc = com_world_velocity(obj)[2]
    return vc / V_IN, 1e3 * dt * sum(1 for x in F if x > 0.01), max(F), time.perf_counter() - t0, obj


def fit_beta(E: float, dt: float, b0: float = 1e-4, log=print, **kw) -> dict:
    hist = []

    def f(b):
        e, ct, pk, w, _ = first_impact(E, b, dt, **kw)
        hist.append((b, e))
        log(f"    beta = {b:.4e} s -> e_1 = {e:.4f}, contact {ct:.2f} ms, peak {pk:.0f} N ({w:.0f} s)")
        return e - 0.70

    x0, x1 = b0, 1.6 * b0
    f0, f1 = f(x0), f(x1)
    for _ in range(8):
        if abs(f1) < 5e-4:
            break
        x2 = max(x1 - f1 * (x1 - x0) / (f1 - f0), 1e-7)
        x0, f0, x1 = x1, f1, x2
        f1 = f(x1)
    return {"beta": float(x1), "e1": float(f1 + 0.70), "history": hist}


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "E":
        import plate_test

        tgt = float(sys.argv[2])
        r = plate_test.calibrate_E(tgt, n=N_MESH, layers=LAYERS)
        save({"E_band": {f"{tgt}": r}})
        if tgt == 6.2:
            save({"E": r["E"]})
    elif stage == "beta":
        cal = load()
        dt = float(sys.argv[2]) if len(sys.argv) > 2 else 5e-4
        r = fit_beta(cal["E"], dt)
        save({"beta": r["beta"], "beta_fit": r, "dt": dt})
    elif stage == "dt":
        # e_1 against the control step, with the fitted beta and with beta = 0 (the loss that is numerical); one (dt, beta) per call
        cal = load()
        dt = float(sys.argv[2])
        beta = cal["beta"] if sys.argv[3] == "fit" else float(sys.argv[3])
        subs = int(sys.argv[4]) if len(sys.argv) > 4 else SUBS
        e, ct, pk, w, _ = first_impact(cal["E"], beta, dt, subs=subs)
        row = {"dt": dt, "beta": beta, "impact_substeps": subs, "e1": e, "contact_ms": ct, "peak_N": pk, "wall_s": w}
        print(row, flush=True)
        d = load().get("dt_convergence", [])
        d.append(row)
        save({"dt_convergence": d})
