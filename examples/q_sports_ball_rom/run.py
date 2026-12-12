"""Run live material-review and ROM-selection agents; save each model call."""

from copy import deepcopy
from functools import partial
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from physics import (
    COUNTS,
    ROOT,
    SIGNALS,
    SPEC,
    TRUTHS,
    compare,
    fit,
    observations,
    timed,
)

sys.path.insert(0, str(ROOT / "scripts/mechanics/inverse_tennis"))
from agents import agent
from openai_agent import tool
from local_agent import decision as local_decision

OUT = Path(__file__).resolve().parent / "live_results"
OUT.mkdir(exist_ok=True)
BALLS = tuple(TRUTHS)
CHOICES = tool(
    "select_signals",
    "Select the records for fitting three material parameters.",
    {
        "signals": {
            "type": "array",
            "items": {"type": "string", "enum": list(SIGNALS)},
        },
        "reason": {"type": "string"},
    },
)


def per_ball(name, desc, options):
    return tool(
        name,
        desc,
        {b: {"type": "string", "enum": options} for b in BALLS}
        | {"reason": {"type": "string"}},
    )


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def run(provider):
    path = OUT / (provider + ".json")
    log = json.loads(path.read_text()) if path.exists() else {"calls": []}
    if log.get("complete"):
        return
    timed.cache_clear()  # Measure new timings for every agent.
    call_index = 0
    port = 19930 + ["api", "meta", "microsoft", "openai", "nvidia"].index(provider)
    with agent(provider, port) as (metadata, send):
        if provider == "openai":
            metadata["max_output_tokens"] = 2800
            send = partial(local_decision, port, provider, max_tokens=2800)
        log["provider"] = metadata

        def ask(instruction, evidence, spec):
            nonlocal call_index
            if provider == "openai":
                spec = deepcopy(spec)
                properties = spec["parameters"]["properties"]
                if "signals" in properties:
                    properties["signals"]["maxItems"] = len(SIGNALS)
                properties["reason"]["maxLength"] = 240
                instruction += " Respond directly. List each signal at most once and keep the reason under 240 characters."
            request = dict(instruction=instruction, evidence=evidence, spec=spec)
            if call_index < len(log["calls"]):
                record = log["calls"][call_index]
                if record["request"] != request:
                    raise RuntimeError("checkpoint evidence mismatch")
                response = record["response"]
            else:
                response = send(instruction, evidence, spec)
                log["calls"].append(dict(request=request, response=response))
                save(path, log)
            call_index += 1
            return response["output"]

        inputs = {
            b: {
                k: np.round(y[::6] if k == "trajectory" else y, 8).tolist()
                for k, y in observations(b).items()
            }
            for b in BALLS
        }
        desc = {
            "compression": "diameter loss (m) at a 1 N load",
            "impulse": "normal contact impulse (N s)",
            "trajectory": "center heights (m) during and after impact",
            "free_fall": "pre-impact acceleration (m/s2)",
        }
        sel = ask(
            "Select informative observations jointly for all specimens to estimate modulus, density and Kelvin-Voigt damping time. The five balls are hollow sports balls with different effective walls. The solver fits all samples. Give one short sentence of reasoning.",
            {
                "available": desc,
                "records": inputs,
                "outer_radius_wall_thickness_m": {
                    b: [SPEC[b][0], SPEC[b][2]] for b in BALLS
                },
            },
            CHOICES,
        )
        selected = tuple(sorted(set(sel["signals"])))
        try:
            fits = {b: fit(b, selected) for b in BALLS}
        except ValueError as exc:
            log.update(complete=True, status="fit_failed", failure=str(exc))
            save(path, log)
            return
        values = {
            b: dict(E_MPa=p[0] / 1e6, density_kg_m3=p[1], tau_microseconds=p[2] * 1e6)
            for b, p in fits.items()
        }
        # Keep the exact estimates shown to the agent if a process was interrupted.
        # Recreated BLAS fits can differ in the last digits across processes.
        if len(log["calls"]) > 1:
            stored = log["calls"][1]["request"]["evidence"]
            for b in BALLS:
                for key in values[b]:
                    np.testing.assert_allclose(
                        values[b][key], stored[b][key], rtol=1e-6
                    )
            values = stored
            fits = {
                b: (v["E_MPa"] * 1e6, v["density_kg_m3"], v["tau_microseconds"] * 1e-6)
                for b, v in values.items()
            }
        review = ask(
            "Assess the fit separately for each named sports ball, using its construction. Density is effective moving mass per wall volume. Damping is an effective assigned model coefficient. Report an advisory approve, flag or reject verdict with a single short reason; truth is hidden.",
            values,
            per_ball("review", "Assess each material", ["approve", "flag", "reject"]),
        )
        active = list(
            BALLS
        )  # Record the independent review and benchmark every identifiable fit.
        log.update(fits=values, selected_signals=selected, review=review)
        history = {b: [] for b in BALLS}
        # Persist timed candidates: resumed runs must present identical evidence.
        bank = log.setdefault("selection_trials", {})
        final = {}
        for step in range(1, len(COUNTS) + 2):
            if not active:
                break
            options = {}
            for b in active:
                seen = history[b]
                untested = [
                    str(n) for n in COUNTS if n not in {v["modes"] for v in seen}
                ]
                eligible = [v for v in seen if v["rmse_mm"] <= 5]
                actions = list(untested)
                if len(seen) >= 2 and eligible:
                    best = min(eligible, key=lambda v: v["rom_s"])
                    actions.append("select_" + str(best["modes"]))
                if not untested and not eligible:
                    actions.append("full")
                options[b] = {"type": "string", "enum": actions}
            instruction = (
                "Choose the next retained mode count to test for each ball, or select a tested model. "
                "Target: fastest tested model with center-height RMSE <=5 mm on the 0.50 m drop. "
                "Test at least two candidates before stopping, and select the fastest eligible tested candidate. "
                "Use full FEM only when no eligible model is found. All choices use the same POD basis."
            )
            evidence = {
                "tested": {b: history[b] for b in active},
                "material": {b: values[b] for b in active},
            }
            decision = ask(
                instruction,
                evidence,
                tool(
                    "choose_modes",
                    "Choose action per ball",
                    options | {"reason": {"type": "string"}},
                ),
            )
            for b in list(active):
                action = decision[b]
                if action not in options[b]["enum"]:
                    raise ValueError("Agent returned an unavailable action")
                if action == "full" or action.startswith("select_"):
                    final[b] = 0 if action == "full" else int(action.split("_")[1])
                    active.remove(b)
                    continue
                n = int(action)
                key = f"{b}_{n}"
                if key not in bank:
                    bank[key] = compare(b, fits[b], 0.5, n)
                    save(path, log)
                history[b].append(
                    {k: round(bank[key][k], 7) for k in ["modes", "rmse_mm", "rom_s"]}
                )
        if active:
            raise RuntimeError("unresolved selection")
        log["final_modes"] = final
        log["held_out"] = {
            b: compare(b, fits[b], 0.75, n) for b, n in final.items() if n
        }
        log["truth_for_scoring"] = TRUTHS
        log["complete"] = True
        save(path, log)
        print(provider, selected, final, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("providers", nargs="+")
    failures = []
    for provider in parser.parse_args().providers:
        try:
            run(provider)
        except Exception as exc:
            failures.append(provider)
            print(provider, type(exc).__name__, str(exc), flush=True)
    sys.exit(bool(failures))
