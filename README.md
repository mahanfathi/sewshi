# sewshi

**One DGX Spark, one API, seven chat models.** Switch models by changing the
`model` field in a request. Your document search stays online while the chat
model changes.

[Quick start](#quick-start) · [Models](#models) · [Clients](docs/clients.md) · [Operations](docs/operations.md) · [Add a model](docs/adding-a-model.md)

sewshi turns a [model registry](config/models.yaml) into a working inference
server. It downloads pinned weights and containers, configures
[llama-swap](https://github.com/mostlygeek/llama-swap) and
[vLLM](https://github.com/vllm-project/vllm), and connects
[Open WebUI](https://github.com/open-webui/open-webui) to the same endpoint
as your coding tools. You can use Chat Completions, Responses, Anthropic
Messages and embeddings from a laptop, or chat from a phone.

```text
Trusted tailnet devices                 DGX Spark  ·  128 GB
                                        ┌──────────────────────────────────┐
Browser ─── HTTPS 443 ── Tailscale ───► │ Open WebUI        127.0.0.1:3000 │
                           Serve        │         │                        │
Agents ─── HTTPS 8443 ────────────────► │ llama-swap        127.0.0.1:9292 │
                                        │    ├── one chat model     (vLLM) │
                                        │    └── embeddings         (vLLM) │
                                        └──────────────────────────────────┘
```

> [!WARNING]
> **Use a trusted, single-user Spark and restrict tailnet access before starting.**
> Open WebUI has no login. The API and dashboard also start without a key.
> Anyone who can reach them can use the models, view sensitive data and
> control the server. Read the [access and privacy guide](SECURITY.md)
> before running `up`. Never expose these services to the public internet.

## Quick start

### 1. Prepare the Spark

The tested target is **Linux ARM64 on NVIDIA GB10 with 128 GB unified memory**.
The lockfile targets Python 3.12 on this platform. See the
[tested versions](docs/validation.md#platform-2026-10-19).

- Install Git, [uv](https://docs.astral.sh/uv/), `curl`, `jq`, `iproute2` and `procps`.
  Use a regular user with a working systemd user session and permission to enable lingering.
- Set up Docker with the Compose plugin, Docker group access, `sg` and NVIDIA
  Container Toolkit with CDI. Stop other inference servers that compete for memory.
- Connect Tailscale, enable [HTTPS certificates](https://tailscale.com/docs/how-to/set-up-https-certificates)
  and give the service user permission to configure [Serve](https://tailscale.com/docs/features/tailscale-serve).
  Inspect `tailscale serve status` first. sewshi manages ports **80, 443 and 8443**
  and can replace existing mappings.
- Budget **over 42 GB of downloads** for the default pair and their images.
  Allow additional disk space for the expanded containers and compiled kernels.
  Check the terms of the [models you select](config/README.md).

### 2. Install and check

Keep the checkout at a stable path without spaces. Generated services refer to it.
Run the commands below from the checkout on the Spark.

```sh
git clone https://github.com/mahanfathi/sewshi.git
cd sewshi
uv run --locked sewshi init
uv run sewshi download
uv run sewshi doctor
```

`uv run --locked sewshi init` syncs the locked Python environment and
automatically installs the [Gitleaks pre-commit and pre-push hooks](docs/README.md#gitleaks-hooks)
for this clone. For development only, use `uv run --locked sewshi init --dev`.

The standard `init` also creates a private `~/.config/sewshi/sewshi.env` with
an API key and a WebUI signing secret if the file is missing.
To require the API key, set `require_api_key: true`
in [config/models.yaml](config/models.yaml) before starting. WebUI login
remains disabled.

`download` fetches the default `coder` and `embed` pair, llama-swap and
their required images. `doctor` checks the whole registry against Hugging Face.
Missing optional models and disabled lingering can produce warnings.
Resolve failures and check warnings for the models you plan to use.

### 3. Start and ask a question

```sh
uv run sewshi up
uv run sewshi status
uv run sewshi info
uv run sewshi api coder -e off --local --send -p 'Explain binary search in two sentences.'
```

`up` enables lingering, installs user services, launches WebUI and applies
the tailnet routes. The first load can take several minutes to compile kernels.
Check the setup output for failures. Open the **Chat** URL from `info` on a
trusted device, or use the **Dashboard** to see which models are running.

To check the default model, run `uv run sewshi accept -k stream_chat`.
On an existing server, add `--model <loaded-alias>` to avoid switching models.
To stop inference and WebUI, run `uv run sewshi down`. Serve routes persist
until you [remove them](docs/operations.md#stop-back-up-and-restore).

## Models

Use `download` once for each optional model. Then select it in WebUI, request
it through the API or warm it up explicitly. Switching affects every client.
Use `current` for the loaded chat model in its fastest mode.

```sh
uv run sewshi download muse-15
uv run sewshi use muse-15
uv run sewshi api muse-15 -e low --local --stream --send -p 'Write a Python iterator.'
uv run sewshi use coder
```

| Alias | Model | Context | Decode (tokens/s) | Warm load |
| --- | --- | ---: | ---: | ---: |
| `coder` | Qwen3.6 35B-A3B · default | 262K | 100–111 | ~70 s |
| `deep` | Qwen3.8 27B · dense coding model | 262K | 23–30 | ~75 s |
| `muse` | Meta Muse Glimmer 30B | 131K | 25–28 | 60–80 s |
| `muse-15` | Meta Muse Glimmer 1.5 30B · experimental | 262K | 44–55 | ~47 s |
| `ornith` | Ornith 1.5 35B-A3B | 262K | 88–95 | 65–72 s |
| `super` | Nemotron 3.5 Super VL 120B-A12B · chat only | 16K | 26–33 | ~2 min |
| `inkling-mini` | Thinking Machines Inkling 2 Mini · launch image | 262K | 45–60 | ~30 s |
| `embed` | Qwen3 Embedding 4B · 2,560 dimensions | 32K | — | ~1 min |

These are [measurements on one Spark](docs/validation.md), with different
prompts and cache states. `embed` stays resident across swaps and took about
40 ms per search query. The [model notes](config/README.md) cover the
Glimmer 1.5 loader patch, image limits and experimental recipes.

### Thinking level

Use the **Thinking** slider in Open WebUI or pass `-e` to `api` or `chat`.
Changing the level on the loaded model takes effect without a reload.

| Models | Off | Low | Medium | High (default) | Max |
| --- | --- | --- | --- | --- | --- |
| `coder`, `deep`, `ornith` | Disabled | 1,024 tokens | 4,096 tokens | Full | — |
| `muse`, `muse-15` | — | Low | Medium | High | Xhigh |
| `super` | Disabled | — | Efficient | Full | — |
| `inkling-mini` | — | Low | Medium | High | Max |

Numeric budgets cap reasoning tokens. Named effort levels give the model
a hint. For a client without a level control, try `coder-instant` or `muse-15-quick`.

## Where to go next

| I want to… | Start here |
| --- | --- |
| Connect Codex, Claude Code or opencode, stream a response or search documents | [Client examples](docs/clients.md) |
| Check the deployment, rotate a key, back up chats or diagnose a failed load | [Operations](docs/operations.md) |
| Tune a recipe, add a model or reproduce a benchmark | [Model onboarding](docs/adding-a-model.md) |
| Run the tests without a GPU or find the implementation | [Developer guide](docs/README.md) |
| Check the origin of bundled templates and patches | [Third-party notices](deploy/THIRD_PARTY.md) |
