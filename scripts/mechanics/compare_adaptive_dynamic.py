#!/usr/bin/env python
"""Accuracy of a self-verifying (or pure) ROM grasp run against the FOM run of the same scene
(scripts/mechanics/validate_adaptive_dynamic.py outputs): grip force per phase (mean, relative to the FOM), largest
grip-force difference over the common steps, largest deformation, FOM calls per phase.

    python scripts/mechanics/compare_adaptive_dynamic.py RUN.json FOM.json
"""
import json
import sys

import numpy as np


def main(run, fom):
    a, b = json.load(open(run)), json.load(open(fom))
    La, Lb = a["log"], b["log"]
    n = min(len(La["grip"]), len(Lb["grip"]))
    ga, gb = np.asarray(La["grip"][:n]), np.asarray(Lb["grip"][:n])
    pa, pb = np.asarray(La["phase"][:n]), np.asarray(Lb["phase"][:n])
    out = {"steps": [len(La["grip"]), len(Lb["grip"])], "rtf": [a["rtf"], b["rtf"]], "failed": [a.get("failed"), b.get("failed")],
           "max_abs_grip_diff_N": float(np.abs(ga - gb).max()),
           "max_deformation_mm_common_steps": [1e3 * max(La["deformation_max"][:n]), 1e3 * max(Lb["deformation_max"][:n])],
           "release_s": [a["args"].get("release_s"), b["args"].get("release_s")],
           "max_lift_mm": [1e3 * max(La["lift"]), 1e3 * max(Lb["lift"])]}
    ph = {}
    for p in ("squeeze", "lift", "hold", "release"):
        ma, mb = pa == p, pb == p
        if ma.any() and mb.any():
            ph[p] = {"grip_run": float(ga[ma].mean()), "grip_fom": float(gb[mb].mean()),
                     "rel": float(ga[ma].mean() / gb[mb].mean() - 1.0) if gb[mb].mean() else None}
    out["phases"] = ph
    if "records" in a:
        calls = {}
        for i, r in enumerate(a["records"]):
            p = La["phase"][i] if i < len(La["phase"]) else "?"
            c = calls.setdefault(p, [0, 0])
            c[0] += int(bool(r.get("fom_called")))
            c[1] += 1
        out["fom_calls_per_phase"] = calls
        out["adaptive"] = {k: a["adaptive"].get(k) for k in ("fom_calls", "steps", "r_final", "check_s", "rom_s", "fom_s",
                                                             "update_s", "python_reruns", "rom_failures", "orth_error")}
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main(*sys.argv[1:3])
