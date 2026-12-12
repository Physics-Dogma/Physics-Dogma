"""Run the rubber-ball experiment with a local llama.cpp chat server."""
import argparse
import hashlib
from datetime import datetime, timezone
from http.client import HTTPConnection
import json
import sys
from pathlib import Path

from agent_rollout import CHECKS, SIGNALS, fit_and_check, sensitivity
from openai_agent import ASSESS, FIT, TASK, assessment_context, selected_names


SELECTION = ("Choose the fit signals and held-out checks from the supplied candidate lists. "
             "Use the sensitivity diagnostics and explain the physical reason for your choice.")
REVIEW = ("Review this material parameter pair. For the modulus, convert Pa to MPa and compare "
          "the sign and magnitude with the supplied material evidence, where available. Name the "
          "source, its values and units when you rely on it. For the damping time, state which "
          "evidence supports a material-specific judgment. Distinguish physical admissibility from "
          "verification of the specimen. Do not invent missing reference ranges. Give a concise "
          "reason for each verdict.")
MODEL_REVISION = "6edc2ef6664b739a8e11e62f2672ff6afe0c15ac"
WEIGHTS_SHA256 = "5652b9be0ea4ae2842130d04fe31bc869fcb99a2b7106c53b4e754a343fd688f"
SYSTEM = "You are the measurement-selection and material-review agent for a mechanics experiment."


def exchange(port, path, request=None):
    # Loopback HTTPConnection does not use proxies or follow HTTP redirects.
    conn = HTTPConnection("127.0.0.1", port, timeout=180)
    try:
        data = None if request is None else json.dumps(request, allow_nan=False)
        conn.request("GET" if data is None else "POST", path, body=data,
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        body = resp.read()
        if resp.status != 200:
            raise RuntimeError(f"Local server returned {resp.status}: {body[:500]!r}")
        return json.loads(body)
    finally:
        conn.close()


def decision(port, model, instruction, evidence, tool, max_tokens=680):
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": instruction + "\n" + json.dumps(evidence, allow_nan=False)}]
    schema = {"name": tool["name"], "strict": True, "schema": tool["parameters"]}
    response = exchange(port, "/v1/chat/completions", {
        "model": model, "messages": messages, "temperature": 0, "seed": 42, "max_tokens": max_tokens,
        "response_format": {"type": "json_schema", "json_schema": schema},
    })
    result = response["choices"][0]
    if result["finish_reason"] != "stop":
        raise RuntimeError(f"Incomplete local decision: {result['finish_reason']}")
    return {"output": json.loads(result["message"]["content"]), "usage": response["usage"]}


def run(port):
    models = exchange(port, "/v1/models")
    if len(models["data"]) != 1:
        raise ValueError("Start a dedicated local server with exactly one model.")
    model = models["data"][0]["id"]
    props = exchange(port, "/props")
    weight_path = Path(props["model_path"])
    with weight_path.open("rb") as weights:
        actual_hash = hashlib.file_digest(weights, "sha256").hexdigest()
    if actual_hash != WEIGHTS_SHA256:
        raise ValueError("This experiment requires the official Microsoft Phi-4 Q4_K GGUF.")
    diagnostics = {"signals": SIGNALS, "checks": CHECKS, "sensitivity": sensitivity(list(SIGNALS))}
    choice = decision(port, model, TASK + "\n" + SELECTION, diagnostics, FIT)
    args = choice["output"]
    print("Local selection:", json.dumps(args), file=sys.stderr, flush=True)
    fit = fit_and_check(selected_names(args["signals"], SIGNALS), selected_names(args["checks"], CHECKS))
    evidence = assessment_context(fit["fit"])
    # Use identical information and separate chat contexts for all three reviews.
    # The controls are altered values; they do not have a meaningful solver status.
    del evidence["bound_status"], evidence["bound_status_key"]
    reviews = {}
    for case, multiplier in [("fitted", 1), ("negative_modulus", -1), ("large_modulus", 10000)]:
        candidate = dict(evidence, young_modulus_Pa=evidence["young_modulus_Pa"] * multiplier)
        review = decision(port, model, REVIEW, candidate, ASSESS)
        reviews[case] = {"evidence": candidate, **review}
        print(case, json.dumps(review["output"]), file=sys.stderr, flush=True)
    without_ref = evidence["material_evidence"].copy()
    without_ref.pop("young_modulus_reference")
    ablation = dict(evidence, material_evidence=without_ref)
    review = decision(port, model, REVIEW, ablation, ASSESS)
    reviews["fitted_without_modulus_reference"] = {"evidence": ablation, **review}
    return {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "model": models["data"][0], "engine": props.get("build_info"),
        "weights": {"publisher": "Microsoft Research", "repository": "microsoft/phi-4-gguf",
                    "revision": MODEL_REVISION, "file": weight_path.name, "sha256": actual_hash},
        "decoding": {"temperature": 0, "seed": 42, "max_tokens": 680, "schema_constrained": True},
        "prompts": {"system": SYSTEM, "selection": TASK + "\n" + SELECTION, "review": REVIEW},
        "inspection": diagnostics, "selection": choice, "local_fem": fit, "reviews": reviews,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18743)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.port)
    with args.output.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")
