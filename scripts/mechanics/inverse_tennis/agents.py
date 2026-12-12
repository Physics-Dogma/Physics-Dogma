"""Choose observations, run the two-stage inverse problem, then review the result."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from fit import DATA, HERE, SIGNALS, identify

sys.path.insert(0, str(HERE.parent / "inverse_rubber_ball"))
from local_agent import decision, exchange, SYSTEM, WEIGHTS_SHA256, MODEL_REVISION
from openai_agent import KEY_FILE, post_response, read_key, tool

API_MODEL = "gpt-6.2-astra"

BASE = Path.home() / ".cache/robotics-simulator"
LLAMA = BASE / "llama-b12833" / "llama-server"
MODELS = {
    "microsoft": ("microsoft-phi-4-gguf", "Microsoft Phi-4"),
    "meta": ("bartowski--Llama-3.2-3B-Instruct-GGUF", "Meta Llama 3.2 3B Instruct"),
    "openai": ("ggml-org--gpt-oss-20b-GGUF", "OpenAI gpt-oss-20b"),
    "nvidia": (
        "bartowski--nvidia_Llama-3.1-Nemotron-Nano-8B-v1-GGUF",
        "NVIDIA Llama 3.1 Nemotron Nano 8B v1",
    ),
}
SELECT = "Choose one recorded observable for fitting shell Young's modulus under slow compression and one for fitting the shell density at fixed modulus. Use only the listed measurements. Return their identifiers and a short physical reason."
OPTIONS = {"type": "string", "enum": sorted(SIGNALS)}
SELECTION = tool(
    "select", SELECT, {"modulus": OPTIONS, "density": OPTIONS, "reason": {"type": "string"}}
)
SPECIMEN = {
    "object": "New pressurized tennis ball",
    "geometry": (
        "Hollow sphere; unloaded outer diameter 67.0 mm, outer radius 33.5 mm, "
        "shell thickness 3.3 mm, inner radius 30.2 mm."
    ),
    "material": (
        "One effective rubber-plus-felt shell with Poisson ratio 0.49, "
        "enclosing gas at 10 psi gauge pressure in the slow plate test."
    ),
}
INSPECTION = {
    "plate_load": "Reaction on the top plate at prescribed equilibrium closure, with gas pressure and wall thickness specified.",
    "free_fall_acceleration": "Acceleration before contact in a uniform gravitational field with negligible drag.",
    "unloaded_diameter": "Unloaded outer diameter specified as a mesh input.",
    "impact_velocity_change": "Incoming and outgoing center speeds in a normal impact with an instrumented force-time history.",
}
REVIEW = "Assess the physical plausibility of each fitted effective property given the specimen and evidence. Give a short justification. Distinguish consistency with observed ball behavior from an independent measurement of wall material constants."
VERDICT = {"type": "string", "enum": ["plausible", "implausible", "indeterminate"]}
ASSESS = tool("review", REVIEW, {"modulus": VERDICT, "density": VERDICT, "reason": {"type": "string"}})


@contextmanager
def agent(provider, port):
    if provider == "api":
        key = read_key(KEY_FILE)

        def send(instruction, evidence, spec):
            payload = {
                "model": API_MODEL,
                "instructions": SYSTEM,
                "input": instruction + "\n" + json.dumps(evidence),
                "tools": [spec],
                "tool_choice": {"type": "function", "name": spec["name"]},
                "parallel_tool_calls": False,
            }
            out = post_response(key, payload)
            (call,) = [c for c in out["output"] if c["type"] == "function_call"]
            if out["status"] != "completed" or call["name"] != spec["name"]:
                raise RuntimeError("Incomplete API decision")
            return {
                "output": json.loads(call["arguments"]),
                "id": out["id"],
                "model": out["model"],
                "usage": out["usage"],
            }

        yield {"model": API_MODEL, "provider": "OpenAI Responses API"}, send
        return
    subdir, name = MODELS[provider]
    directory = BASE / "models" / subdir
    (weights,) = directory.glob("*.gguf")
    provenance = (
        json.loads((directory / "source.json").read_text())
        if provider != "microsoft"
        else dict(repo="microsoft/phi-4-gguf", revision=MODEL_REVISION, sha256=WEIGHTS_SHA256)
    )
    with weights.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != provenance["sha256"]:
            raise ValueError("Model checksum mismatch")
    args = [
        str(LLAMA),
        "-m",
        str(weights),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--alias",
        provider,
        "-c",
        "4096",
        "-t",
        "4",
        "-np",
        "1",
        "-ngl",
        "0",
        "--jinja",
        "--reasoning-budget",
        "0",
    ]
    env = dict(os.environ, LD_LIBRARY_PATH=str(LLAMA.parent))
    with open(f"/tmp/tennis-llama-{provider}-{port}.log", "w") as log:
        proc = subprocess.Popen(args, env=env, stdout=log, stderr=log)
        try:
            for i in range(120):
                if proc.poll() is not None:
                    raise RuntimeError("Local model failed to start")
                try:
                    if exchange(port, "/health")["status"] == "ok":
                        break
                except (OSError, RuntimeError):
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("Local model was not ready")
            props = exchange(port, "/props")
            if Path(props["model_path"]).resolve() != weights.resolve():
                raise RuntimeError("Unexpected model on port")
            yield dict(
                model=name,
                weights=weights.name,
                engine=props.get("build_info"),
                **provenance,
                temperature=0,
                seed=42,
                reasoning_budget=0,
            ), lambda i, e, s: decision(port, provider, i, e, s)
        finally:
            proc.terminate()
            proc.wait(timeout=30)


def run(provider, port, mesh, recorded_selection=None, diagnostics=False):
    with agent(provider, port) as (metadata, send):
        inspection = {"specimen": SPECIMEN, "observable_candidates": INSPECTION}
        if diagnostics:
            inspection["local_sensitivity"] = json.loads((HERE / "sensitivities.json").read_text())
        selection = (
            recorded_selection
            if recorded_selection is not None
            else send(SELECT, inspection, SELECTION)
        )
        choice = selection["output"]
        selected = [choice["modulus"], choice["density"]]
        print(provider, selected, flush=True)
        fit = identify(selected, mesh=mesh)
        evidence = {
            "specimen": SPECIMEN,
            "measurement_scope": "Separate compression and impact studies on new pressurized tennis balls. Gas mass is modeled separately.",
            "reference": "Dignall (2004) Table 5.1 historical approval mass 57.6 ± 0.9 g, for the whole ball. No independent rubber-plus-felt coupon modulus or shell-density measurement. Graph-derived plate forces have approximately 5 N reading uncertainty.",
            "fit": fit,
        }
        review = send(REVIEW, evidence, ASSESS) if "E_Pa" in fit else None
        return dict(
            utc=datetime.now(timezone.utc).isoformat(),
            agent=metadata,
            system=SYSTEM,
            selection_prompt=SELECT,
            options=inspection,
            selection=selection,
            fit=fit,
            review_prompt=REVIEW,
            material_evidence=evidence,
            review=review,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("provider", choices=["api", *MODELS])
    parser.add_argument("--port", type=int, default=18748)
    parser.add_argument("--mesh", type=int, default=10)
    parser.add_argument(
        "--reuse-selection",
        action="store_true",
        help="Keep the original recorded decision and complete its fit/review.",
    )
    parser.add_argument(
        "--diagnostics", action="store_true", help="Supply a common pre-fit sensitivity matrix."
    )
    args = parser.parse_args()
    output = HERE / (args.provider + ("_sensitivity" if args.diagnostics else "") + ".json")
    recorded = None
    if args.reuse_selection:
        saved = json.loads(output.read_text())
        if saved["options"].get("specimen") != SPECIMEN:
            parser.error("The recorded selection used different specimen information.")
        if args.provider == "api" and saved["agent"]["model"] != API_MODEL:
            parser.error("The recorded selection used a different hosted model.")
        recorded = saved["selection"]
    result = run(args.provider, args.port, args.mesh, recorded, args.diagnostics)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
