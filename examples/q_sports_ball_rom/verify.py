"""Recompute the dynamical and statistical checks, then export the scorecard."""

import csv
import json
from pathlib import Path

import numpy as np
from physics import COUNTS, SPEC, TRUTHS, drop, basis, shell

HERE = Path(__file__).resolve().parent
OUT = HERE / "live_results"
NAMES = {
    "api": "GPT-6.2 Astra",
    "openai": "gpt-oss-20b",
    "microsoft": "Phi-4",
    "nvidia": "Nemotron Nano 8B",
    "meta": "Llama 3.2 3B",
}


def verify():
    refs = json.loads((HERE / "reference_models.json").read_text())
    for b in SPEC:
        p = np.array(TRUTHS[b])
        z, imp, J, Ji = drop(b, p, 0.50, tangent=True)
        for i, v in enumerate(np.eye(3)):
            plus, jp = drop(b, p * np.exp(1e-5 * v), 0.5)
            minus, jm = drop(b, p * np.exp(-1e-5 * v), 0.5)
            np.testing.assert_allclose(
                (plus - minus) / 2e-5, J[:, i], atol=2e-5, rtol=0.005
            )
            np.testing.assert_allclose((jp - jm) / 2e-5, Ji[i], atol=5e-7, rtol=0.005)
        m = shell(b)[2]
        B = basis(b)
        # Galerkin uses the actual projected mass, not an assumed identity.
        gram = B.T @ (m[:, None] * B)
        assert np.linalg.eigvalsh(gram)[0] > 0 and np.linalg.cond(gram) < 1.001
        z, _ = drop(b, p, refs[b]["test_drop_m"])
        v = (z[-1] - z[-2]) / 0.004 - 9.81 * 0.002
        np.testing.assert_allclose(
            z[-1] - SPEC[b][0] + v * v / (2 * 9.81), refs[b]["rebound_m"], atol=1e-7
        )
    rows = []
    records = None
    for provider, name in NAMES.items():
        d = json.loads((OUT / (provider + ".json")).read_text())
        assert d["complete"] and d["final_modes"].keys() == SPEC.keys()
        evidence = d["calls"][0]["request"]["evidence"]["records"]
        if records is None:
            records = evidence
        assert records == evidence
        for b in SPEC:
            props = d["fits"][b]
            v = np.array(
                [
                    props["E_MPa"] * 1e6,
                    props["density_kg_m3"],
                    props["tau_microseconds"] * 1e-6,
                ]
            )
            errors = 100 * abs(v / np.array(TRUTHS[b]) - 1)
            trials = [
                r for k, r in d["selection_trials"].items() if k.startswith(b + "_")
            ]
            ns = [r["modes"] for r in trials]
            assert len(set(ns)) == len(ns) >= 2
            chosen = d["final_modes"][b]
            eligible = [r for r in trials if r["rmse_mm"] <= 5]
            if chosen:
                assert (
                    chosen == min(eligible, key=lambda r: round(r["rom_s"], 7))["modes"]
                )
            else:
                assert not eligible and set(ns) == set(COUNTS)
            for height, trial in [(0.5, t) for t in trials] + (
                [(0.75, d["held_out"][b])] if chosen else []
            ):
                test = drop(b, v, height, trial["modes"])[0]
                ref = drop(b, v, height)[0]
                np.testing.assert_allclose(
                    trial["rmse_mm"],
                    np.sqrt(np.mean((test - ref) ** 2)) * 1000,
                    atol=1e-6,
                )
                np.testing.assert_allclose(
                    trial["speedup"],
                    np.median(trial["full_times"]) / np.median(trial["rom_times"]),
                )
            held = d["held_out"].get(b, {})
            rows.append(
                dict(
                    ball=b,
                    agent=name,
                    review=d["review"][b],
                    E_MPa=props["E_MPa"],
                    rho_kg_m3=v[1],
                    tau_us=props["tau_microseconds"],
                    E_err_pct=errors[0],
                    rho_err_pct=errors[1],
                    tau_err_pct=errors[2],
                    tested=" ".join(map(str, ns)),
                    modes=chosen,
                    rmse_mm=held.get("rmse_mm"),
                    speedup=held.get("speedup"),
                )
            )
    rows.sort(key=lambda r: list(SPEC).index(r["ball"]))
    with (OUT / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    rows = verify()
    print(
        "Verified",
        len(rows),
        "agent-ball pairs;",
        sum(len(r["tested"].split()) for r in rows),
        "distinct selection trials across pairs.",
    )
