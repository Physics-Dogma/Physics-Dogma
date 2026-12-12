"""Run a fresh OpenAI Responses API agent against the local rubber-ball FEM."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from agent_rollout import CHECKS, SIGNALS, fit_and_check, sensitivity
from rubber_ball import RADIUS, RUBBER

RESPONSES_URL = "https://api.openai.com/v1/responses"
KEY_FILE = Path.home() / ".config/robotics-simulator/openai_api_key"
DEFAULT_MODEL = "gpt-5-mini-2025-08-07"
TASK = (
    "A synthetic solid rubber ball is dropped and compressed between plates. "
    "The goal is to identify its elastic modulus and damping time, and to check whether "
    "the estimates predict behavior under changed loading. Inspect the available measurements. "
    "Use the inspection to choose informative, nonredundant measurements for fitting and decide "
    "which held-out predictions will test the calibration. State your physical reason for the "
    "selection. The local differentiable FEM optimizer computes all material updates. "
    "After fitting, assess the physical plausibility of each estimate for the modeled "
    "material. Consider sign, units and magnitude. Explain any uncertainty about the material "
    "or loading regime. Use the supplied specimen information and material references, and state "
    "what they support for each parameter. If comparable data are missing, state that the "
    "material-specific magnitude is indeterminate and assess physical admissibility separately. "
    "Optimizer bounds are numerical constraints."
)


def tool(name, description, properties):
    return {"type": "function", "name": name, "description": description, "strict": True,
            "parameters": {"type": "object", "properties": properties,
                           "required": list(properties), "additionalProperties": False}}


def choices(names):
    return {"type": "array", "items": {"type": "string", "enum": list(names)}}


INSPECT = tool("inspect_measurements", "Inspect noise-weighted local sensitivity of available signals.", {})
FIT = tool("fit_and_validate", "Fit the selected signals with FEM and check the selected held-out outputs.", {
    "signals": choices(SIGNALS), "checks": choices(CHECKS), "reason": {"type": "string"},
})
VERDICT = {"type": "string", "enum": ["plausible", "implausible", "indeterminate"]}
PARAMETER_REVIEW = {
    "type": "object",
    "properties": {"verdict": VERDICT, "reason": {"type": "string"}},
    "required": ["verdict", "reason"], "additionalProperties": False,
}
ASSESS = tool("assess_parameter_plausibility", "Record your judgment of the fitted parameters.", {
    "young_modulus": PARAMETER_REVIEW, "kelvin_voigt_time": PARAMETER_REVIEW,
    "overall_verdict": VERDICT, "reason": {"type": "string"},
})


def assessment_context(fit):
    young_pa, tau_s = fit["fit_E_Pa_tau_s"]
    return {
        "model": "Homogeneous solid rubber, small-strain linear elasticity, "
                 "Kelvin-Voigt damping matrix C = tau K with stiffness matrix K.",
        "young_modulus_Pa": young_pa, "kelvin_voigt_time_s": tau_s,
        "bound_status": dict(zip(("young_modulus", "kelvin_voigt_time"),
                                 fit["optimization_bounds_active"])),
        "bound_status_key": "-1 lower bound, 0 interior, 1 upper bound",
        "material_evidence": {
            "specimen": {
                "material_class": "Homogeneous, nearly incompressible solid rubber (synthetic test).",
                "formulation_and_test_temperature": "Unspecified",
                "radius_m": RADIUS,
                "density_kg_m3": RUBBER.density,
                "poisson_ratio": RUBBER.poisson_ratio,
                "loading": "Uniaxial plate compression at equilibrium and transient impact on a rigid floor.",
            },
            "young_modulus_reference": {
                "reference_material": "Pure-gum vulcanizates at different degrees of cross-linking",
                "representative_small_strain_values_MPa": [1.0, 1.5, 2.0],
                "scope": "Published comparison values for the material class. The ball's compound "
                         "is unknown, so these are illustrative magnitudes rather than acceptance limits.",
                "source": "L. A. Wood (1977), section 3, Figure 1, Uniaxial Extension and "
                          "Compression in Stress-Strain Relations of Rubber.",
                "url": "https://nvlpubs.nist.gov/nistpubs/jres/82/jresv82n1p57_A1b.pdf",
            },
            "kelvin_voigt_time_reference": {
                "definition": "Stiffness-proportional damping time for C = tau K; unit: seconds.",
                "passivity": "Damping must dissipate or conserve mechanical energy.",
                "scope": "No rate-dependent material test or numerical reference interval for "
                         "this compound and impact regime is available.",
            },
        },
    }


def read_key(path):
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key and path.is_file():
        key = path.read_text().strip()
    if not key:
        raise ValueError(f"Set OPENAI_API_KEY or provide a key file at {path}.")
    if not key.isascii() or not key.isprintable() or any(c.isspace() for c in key):
        raise ValueError("The API key must contain one token on a single line.")
    return key


def post_response(key, payload):
    request = Request(RESPONSES_URL, data=json.dumps(payload).encode(),
                      headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=120) as response:
            return json.load(response)
    except HTTPError as error:
        # Some provider messages echo part of the credential. Print only the status and error code.
        try:
            code = json.load(error).get("error", {}).get("code")
        except (ValueError, AttributeError):
            code = None
        raise RuntimeError(f"OpenAI HTTP {error.code} ({code or 'no error code'}).") from None


def selected_names(values, available):
    if not isinstance(values, list) or not values or any(v not in available for v in values):
        raise ValueError(f"Select at least one entry from {', '.join(available)}.")
    return list(dict.fromkeys(values))


def run(model, send):
    transcript = {"started_utc": datetime.now(timezone.utc).isoformat(), "requested_model": model,
                  "prompt": TASK, "calls": []}
    inputs = [{"role": "user", "content": TASK}]
    previous_id = None
    spec = INSPECT
    fit_attempts = 0
    while True:
        payload = {"model": model, "input": inputs, "tools": [spec], "parallel_tool_calls": False,
                   "tool_choice": {"type": "function", "name": spec["name"]}}
        if previous_id:
            payload["previous_response_id"] = previous_id
        reply = send(payload)
        if reply.get("status") != "completed":
            raise RuntimeError(f"Model response incomplete ({reply.get('status')}).")
        calls = [item for item in reply["output"] if item["type"] == "function_call"]
        if len(calls) != 1 or calls[0]["name"] != spec["name"]:
            raise RuntimeError("Expected one call to " + spec["name"])
        call = calls[0]
        args = json.loads(call["arguments"])
        if spec is INSPECT:
            result = sensitivity(list(SIGNALS))
            feedback = result
            spec = FIT
        elif spec is FIT:
            fit_attempts += 1
            try:
                signals = selected_names(args["signals"], SIGNALS)
                checks = selected_names(args["checks"], CHECKS)
                result = fit_and_check(signals, checks)
            except ValueError as error:
                if fit_attempts == 2:
                    raise RuntimeError("Model did not select an identifiable experiment after correction.") from error
                result = {"selection_error": str(error)}
                feedback = result
            else:
                feedback = assessment_context(result["fit"])
                transcript["plausibility_context"] = feedback
                spec = ASSESS
        else:
            transcript["parameter_plausibility"] = args
            result = {"recorded": True}
        transcript["calls"].append({"response_id": reply["id"], "model": reply["model"],
                                    "call_id": call["call_id"], "tool": call["name"],
                                    "arguments": args, "result": result, "usage": reply.get("usage")})
        if call["name"] == ASSESS["name"]:
            return transcript
        inputs = [{"type": "function_call_output", "call_id": call["call_id"],
                   "output": json.dumps(feedback, allow_nan=False)}]
        previous_id = reply["id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL") or DEFAULT_MODEL)
    parser.add_argument("--key-file", type=Path, default=KEY_FILE)
    args = parser.parse_args()
    try:
        key = read_key(args.key_file.expanduser())
        result = run(args.model, lambda payload: post_response(key, payload))
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Agent run failed: {error}\n")
    json.dump(result, sys.stdout, indent=2, allow_nan=False)
    print()


if __name__ == "__main__":
    main()
