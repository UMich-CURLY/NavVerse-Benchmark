# GPT navigation through Codex or Amazon Bedrock

This backend supports the official OpenAI Codex Python SDK with a local Codex
login and Amazon Bedrock through AWS SigV4 authentication. Each episode
uses a strict four-action output schema. Every action turn appends its RGB
observation while retaining the episode history. Near the configured context
threshold, the policy first creates a navigation summary and then compacts the
retained history before continuing. The prompt, parser, image encoding, and audit
fields are shared across the supported simulators. Every action prompt includes
the current policy step and the evaluator's maximum step count. It defines success
from the episode goal, uses SPL to favor shorter successful routes, searches the
most likely target areas first, and widens the search after those areas fail.

## Install and sign in

Use a small CPU-only environment for the SDK server. The NavVerse simulator and
model environments do not need the SDK installed:

```bash
python -m venv "$HOME/.venvs/navverse-gpt"
"$HOME/.venvs/navverse-gpt/bin/pip" install -r baselines/gpt/requirements.txt
export GPT_SERVER_PYTHON="$HOME/.venvs/navverse-gpt/bin/python"
```

Keep the experiment account separate from the Codex account used by your
normal shell. The helper uses its own `CODEX_HOME` (default
`~/.codex-navverse-astra`) and file-based auth cache; it never reads or edits
`~/.codex/auth.json`:

```bash
export GPT_CODEX_HOME="$HOME/.codex-navverse-astra"
baselines/gpt/with_codex_home.sh codex login --device-auth
baselines/gpt/with_codex_home.sh codex login status
```

Complete the device login in a private browser window or a browser profile
signed into the intended second account. The separate home isolates Codex
configuration, credentials, sessions, and logs. Do not copy either account's
credentials between homes or print them.

Use a model available to the account and workspace signed into this isolated home.

## Amazon Bedrock

The Bedrock provider supports `gpt-6-astra` through the Bedrock Runtime Responses
endpoint using the `us.openai.gpt-6-astra` inference profile and implicit prompt
caching by default. Keep the AWS profile on the machine that runs the policy
server. When the simulator is on another host, expose only a loopback server over
an SSH tunnel; do not copy AWS credentials to the simulator host.

```bash
python -u baselines/gpt/serve_gpt.py \
  --provider bedrock --checkpoint gpt-6-astra \
  --bedrock-region us-west-2 --bedrock-profile YOUR_AWS_PROFILE \
  --bedrock-route runtime \
  --port 8800
```

Point each benchmark worker at a corresponding server port:

```bash
navverse-run benchmark --preset benchmark_gpt \
  --gpt_provider bedrock --gpt_bedrock_route runtime --gpt_base_port 8800 \
  --gpt_server_url 'http://127.0.0.1:{port}/act'
```

Each Bedrock episode starts a stored Responses chain. Later decisions send only
the new RGB observation with the preceding `response_id`; the model retains the
earlier observations. Context compaction creates a concise navigation memory and
starts a new chain from that memory. Each result includes raw Bedrock token usage,
the per-turn `context_transport`, and `gpt_runtime` set to `bedrock-runtime`.
`gpt_api_standard_cost` remains an OpenAI Standard API-equivalent for cross-run
comparison; it is not an AWS invoice.

Use `--bedrock-route mantle` for the Mantle server or
`--gpt_bedrock_route mantle` for a locally spawned server.

## NavVerse

Use the included preset and select the NavVerse episode labels to evaluate:

```bash
GPT_SERVER_PYTHON="$GPT_SERVER_PYTHON" \
  baselines/gpt/with_codex_home.sh \
  conda run --no-capture-output -n navverse navverse-run benchmark \
  --preset benchmark_gpt --episode_labels benchmark500:innout_harvard_9 \
  --gpt_max_steps 500 --gpu_ids 5 --num_gpu 1 --no-wandb
```

The preset caps each episode at 500 policy steps and each action at 5 seconds
of simulation time, with 2 cm position and 1 degree yaw tolerances. For a one-call simulator
smoke, add `--gpt_max_steps 1`; that confirms RGB transport and action
execution but does not measure navigation success.

## Implementation

- `policy.py` and `bedrock_policy.py`: Codex and Bedrock model invocation,
  observation history, structured action parsing, summarization/compaction and
  token accounting.
- `gpt_agent.py` and `serve_gpt.py`: NavVerse agent and HTTP server.
- `with_codex_home.sh`: isolated account configuration.

Select `--agent GPT` or the `benchmark_gpt` preset through the standard
NavVerse launcher. Select another available GPT model with `--gpt_model`.
