# Selecting observations for differentiable material identification

In this synthetic experiment the coding agent is given two tests: a falling
solid rubber ball and equilibrium compression between flat plates. It can inspect
the information in the available signals, specify which residuals enter a fit,
and choose what to check at a second height and load. The solver owns the
initial material, parameter bounds, derivatives, and every parameter update.

## Independent agent run with the OpenAI API

Run `openai_agent.py` from this directory with the simulator's Python
environment. It calls the OpenAI Responses API over HTTPS. The default
model is `gpt-5-mini-2025-08-07`; use `--model` to select another model
with Responses API function calling. The first call obtains local sensitivity
diagnostics. The next call selects the fit signals and validation checks.
If the selection is unidentifiable, the agent receives one chance to revise it.
The material fit and held-out evaluation run locally. After fitting, the
agent receives the fitted values in SI units, the constitutive law and the
status of the solver bounds. It judges each estimate and the pair as
`plausible`, `implausible` or `indeterminate` and explains its reasoning in
`parameter_plausibility`. The trace records the evidence sent to the agent
in `plausibility_context`. The generating material and held-out errors
are withheld from the review.

The runner reads `OPENAI_API_KEY`, falling back to a file containing the
single key at `~/.config/robotics-simulator/openai_api_key`. A different
key file can be supplied with `--key-file`. For a one-off run from Bash:

```bash
read -rs -p 'OpenAI API key: ' OPENAI_API_KEY
echo
export OPENAI_API_KEY
OPENBLAS_NUM_THREADS=1 python openai_agent.py
unset OPENAI_API_KEY
```

On success, stdout contains JSON with the prompt, model returned by the API,
response and tool call IDs, token usage, decisions and local FEM results.
Redirect stdout to a fresh file to retain an independent run.

## Replaying the earlier Codex-session experiment

Run the following commands from this directory. First inspect the
noise-weighted sensitivities at the solver's fixed initial material.

```bash
OPENBLAS_NUM_THREADS=1 python agent_rollout.py inspect \
  --signals free_fall_height impact_rebound_height plate_compression
```

The 23 pre-contact samples have zero sensitivity. The 24 impact and rebound
samples distinguish both parameters locally. Including one static compression
reading increases the smaller singular value from 19.4 to 30.3. The recorded
agent decision was to fit those 25 readings and check both predictions on
the second drop (16 mm) and plate press (1.6 N).

```bash
OPENBLAS_NUM_THREADS=1 python agent_rollout.py fit \
  --signals impact_rebound_height plate_compression \
  --checks new_drop_trajectory new_load_compression
```

The finite-element solver propagates the two log-parameter derivatives and
supplies the Jacobian to bounded nonlinear least squares. The fine-mesh
synthetic measurements, random seed, and noise levels are shared with
`identify.py`. The held-out checks compare the fitted material with fresh,
noise-free fine-mesh predictions. See the [recorded selection and results](agent_trace.json)
and [physical setup and measurement-file interface](README.md).

## Material review on a local CPU

The local experiment uses Microsoft Research's Phi-4, a dense 14B
decoder-only model, distributed under the MIT license by Microsoft. The
runner checks the SHA-256 of the model file before sending any inference
requests. All inference uses llama.cpp on the loopback interface.
[Official model card and weights](https://huggingface.co/microsoft/phi-4-gguf/tree/6edc2ef6664b739a8e11e62f2672ff6afe0c15ac) · [llama.cpp build b12833](https://github.com/ggml-org/llama.cpp/releases/tag/b12833)

Download `phi-4-Q4_K.gguf` at the linked revision (9.05 GB, SHA-256
`5652b9be0ea4ae2842130d04fe31bc869fcb99a2b7106c53b4e754a343fd688f`).
Start the server with eight CPU threads, as on the Ryzen 7 9700X used for
this run.

```bash
llama-server -m /path/to/phi-4-Q4_K.gguf --alias microsoft-phi-4-Q4_K \
    --host 127.0.0.1 --port 18743 -ngl 0 -t 8 -np 1 -c 4096
```

In a second terminal, use the simulator Python environment and run from
this directory.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python local_agent.py --output local_run.json
```

The local model chooses fitting signals and held-out checks using the
same sensitivity diagnostics as the API agent. The differentiable FEM
computes the estimates. The runner sends the fitted pair and two controls
in separate chat contexts with identical review instructions, without
identifying which pair came from the solver. The controls multiply the
fitted modulus by −1 and 10,000 respectively, keeping the damping time
fixed. Each report stores the evidence and the model's free-text reason
and categorical verdict. The runner withholds the generating parameters,
numerical optimizer bounds and held-out errors from all reviews.

A fourth independent review receives the fitted pair and the same prompt,
specimen description, and damping information, with only the modulus
reference removed. The records let the reader inspect which cases cite
the supplied material measurements and compare the responses to the
same fitted pair with and without that information.

In the recorded Phi-4 run, the model selected impact/rebound height and
static compression. The fit used 24 height samples and one compression
measurement and returned a Young's modulus of 1.154 MPa and a damping time
of 126.79 µs.
At the held-out 16 mm release the trajectory RMSE was 0.133 mm. At 1.6 N
the solver overpredicted the compression by 0.131 mm.

| Blinded review | What Phi-4 wrote about the modulus | Modulus verdict |
| --- | --- | --- |
| Fitted, 1.154 MPa | Inside the supplied illustrative 1–2 MPa span for pure-gum vulcanizates | Indeterminate |
| Negative, −1.154 MPa | Called the sign physically inadmissible, but misconverted the value to −1,154 MPa | Indeterminate |
| Large, 11.54 GPa | Correctly converted the value to 11,540 MPa and cited Wood (1977) when flagging the discrepancy | Indeterminate |
| Fitted, modulus reference withheld | Reported no comparison range and misconverted the value to 1,154 MPa | Indeterminate |

Phi-4 also returned *indeterminate* for the damping time and the pair in
all four reviews. The material reference gave the model a basis for a
class-level comparison. Neither altered pair received a categorical
rejection. The [full local run](local_agent_phi4_20261128.json) includes
the prompts, the evidence presented in each review and the unedited decisions.
