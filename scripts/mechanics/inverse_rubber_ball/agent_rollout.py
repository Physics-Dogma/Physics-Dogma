"""Inspect available measurements, then fit a material to the selected signals.

This case study uses the same seeded fine-mesh observations as identify.py.
Only the observation names and requested validation checks are agent inputs.
"""
import argparse
import json

import numpy as np

from identify import (INITIAL, LOAD, RELEASE, SIGMA_D, SIGMA_Z, TRUTH,
                      fit_observations, measurement_noise, observe)
from rubber_ball import GRAVITY

SIGNALS = ("free_fall_height", "impact_rebound_height", "plate_compression")
CHECKS = ("new_drop_trajectory", "new_load_compression")


def windows(t):
    sampled = np.arange(t.size) % 2 == 0
    free_fall = t < np.sqrt(2 * RELEASE / GRAVITY)
    return sampled & free_fall, sampled & ~free_fall


def sensitivity(signals):
    t, _, _, jac = observe(INITIAL, tangent=True)
    free, impact = windows(t)
    rows = {SIGNALS[0]: jac[:-1][free] / SIGMA_Z,
            SIGNALS[1]: jac[:-1][impact] / SIGMA_Z,
            SIGNALS[2]: jac[-1:] / SIGMA_D}

    def summarize(matrix):
        values = np.linalg.svd(matrix, compute_uv=False)
        return {"rows": len(matrix), "rank": int(np.linalg.matrix_rank(matrix)),
                "singular_values": values.tolist()}

    return {"at_initial_E_Pa_tau_s": INITIAL.tolist(),
            "individual": {name: summarize(rows[name]) for name in signals},
            "combined": summarize(np.vstack([rows[name] for name in signals]))}


def fit_and_check(signals, checks):
    if sensitivity(signals)["combined"]["rank"] < 2:
        raise ValueError("selected measurements cannot distinguish both parameters at the initial material")
    t, z, d, _ = observe(TRUTH, n_diam=8, dt=0.000025)
    noise_z, noise_d = measurement_noise(t.size)
    free, impact = windows(t)
    selected = (free & (SIGNALS[0] in signals)) | (impact & (SIGNALS[1] in signals))
    est, metrics = fit_observations(t[selected], (z + noise_z)[selected], d + noise_d,
                                    RELEASE, LOAD, include_plate=SIGNALS[2] in signals)
    # Fresh test conditions enter only after fitting. Reuse the estimated
    # material unchanged for both predictions.
    height, load = 0.016, 1.6
    _, ref_z, ref_d, _ = observe(TRUTH, height, load, n_diam=8, dt=0.000025)
    _, fit_z, fit_d, _ = observe(est, height, load)
    held_out = {}
    if CHECKS[0] in checks:
        held_out[CHECKS[0]] = {"release_height_m": height,
                               "rmse_mm": 1000 * np.sqrt(np.mean((fit_z - ref_z)**2))}
    if CHECKS[1] in checks:
        held_out[CHECKS[1]] = {"plate_load_n": load, "reference_mm": 1000 * ref_d,
                               "predicted_mm": 1000 * fit_d, "error_mm": 1000 * (fit_d - ref_d)}
    return {"fit_signals": signals, "height_samples_used": int(selected.sum()),
            "fit": metrics, "held_out": held_out}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "fit"):
        sub = commands.add_parser(name)
        sub.add_argument("--signals", nargs="+", choices=SIGNALS, required=True)
        if name == "fit":
            sub.add_argument("--checks", nargs="+", choices=CHECKS, required=True)
    args = parser.parse_args()
    signals = list(dict.fromkeys(args.signals))
    try:
        result = sensitivity(signals) if args.command == "inspect" else fit_and_check(signals, args.checks)
    except ValueError as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
