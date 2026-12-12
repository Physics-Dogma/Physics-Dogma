#!/usr/bin/env python
"""Re-analysis of floating_box.py wave runs: incident wave from the Mansard & Funke probes in a window before the waves
reflected by the box come back from the paddle, and the response amplitude period by period (to see the steady state)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.marine import waves  # noqa: E402


def analyze(run_dir: Path, h=0.9, piston_x=0.15, up_lambda=4.0, ramp=3.0):
    r = json.loads((run_dir / "result.json").read_text())
    d = np.load(run_dir / "record.npz")
    t, E, roll = d["t"], d["eta"].T, d["roll"]
    T = r["period"]; om = 2 * math.pi / T; k = waves.wavenumber(om, h); L = 2 * math.pi / k
    cg = 0.5 * om / k * (1 + 2 * k * h / math.sinh(2 * k * h))
    xa = piston_x + L
    xs = np.array([xa, xa + 0.1 * L, xa + 0.25 * L])
    xs = (np.round(xs / 0.005 - 0.5) + 0.5) * 0.005 if r["tank"]["dx"] == 0.005 else xs
    x_body = piston_x + up_lambda * L
    t_front_probe = ramp * T + (xa - piston_x) / cg
    t_body = ramp * T + (x_body - piston_x) / cg
    t_back_probe = t_body + (x_body - piston_x) / cg + (xa - piston_x) / cg  # body reflection, paddle, back to the probes
    t_back_body = t_body + 2 * (x_body - piston_x) / cg
    w = (t > t_front_probe + 2 * T) & (t < t_back_probe)
    nper = int((t[w][-1] - t[w][0]) / T)
    w = (t > t_back_probe - nper * T) & (t < t_back_probe)
    mf = waves.mansard_funke(E[:, w], xs, k, om, t[w])
    per = []
    tt = t_body
    while tt + T < t[-1]:
        m = (t >= tt) & (t < tt + T)
        per.append((round(tt + T / 2, 2), math.degrees(0.5 * (roll[m].max() - roll[m].min()))))
        tt += T
    wr = (t > t_back_body - 4 * T) & (t < min(t_back_body, t[-1]))
    amp = waves.harmonic_amplitudes(roll[wr], om, t[wr], 1)[0]
    return {"case": run_dir.name, "T": T, "omega_over_omegaN": om / 6.78, "t_body": t_body, "t_back_probe": t_back_probe,
            "t_back_body": t_back_body, "incident_window": [float(t[w][0]), float(t[w][-1])], "A_incident": mf[0], "K_R": mf[2],
            "roll_window": [float(t[wr][0]), float(t[wr][-1])], "roll_amp_deg": math.degrees(amp), "RAO": amp / (k * mf[0]),
            "roll_per_period_deg": per}


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(json.dumps(analyze(Path(p)), indent=None, default=float))
