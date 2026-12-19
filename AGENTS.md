# Working on sewshi

sewshi is a Python CLI for running open-weight models on one 128 GB DGX Spark.
Read [README.md](README.md) for setup, [docs/README.md](docs/README.md) for
the code map and [docs/operations.md](docs/operations.md) for service changes.
Keep this file and CLAUDE.md identical.

## Working rules

- Treat the checkout as a potentially live deployment. Inspect `git status` first
  and preserve unrelated changes. Commit or publish only on request.
- Never print, copy or commit secrets. Avoid environment dumps, unfiltered
  Docker inspection, expanded Compose configurations and service environments.
  Keep hostnames, personal paths, tailnet details and transcripts out of Git.
- Do not use sudo. Leave privileged host changes to the operator. The optional
  [setup script](scripts/root-setup.sh) changes earlyoom and swappiness.
- Leave Wi-Fi and NetworkManager running. Never run `tailscale up`, `down`,
  `set`, `logout` or `funnel`. Make authorized Serve changes only through
  [scripts/serve.sh](scripts/serve.sh). Keep backends on loopback.
- Ask before downloads over about 30 GB in total or before using experimental
  engine builds or patches. Check existing authorization first.
- Keep persistent processes under systemd or llama-swap. Stop only the test
  processes and containers you started. Restore the intended model after testing.

## Development

Use the repository's uv-managed Python 3.12 environment on Linux ARM64.
Run commands from the checkout. The CLI loads config and deployment templates
relative to the source tree.

```sh
uv sync --locked
uv run --locked pytest -q -rs
uv run sewshi api coder -e off --only json
```

- Prefer offline tests and synthetic fixtures. Set `SEWSHI_HOSTNAME` to
  `spark.example.com` for offline rendering. `sewshi.render.files(registry)`
  returns generated files in memory. Use a temporary file with
  `sewshi.render.validate` to check the router if the pinned binary is installed.
- `sewshi render` writes the real generated configs and user units. `sewshi up`
  applies them, can restart the router, and configures Tailscale Serve.
  `sewshi down` leaves Serve mappings in place. Coordinate live tests with the user.
- Keep imports light. Tab completion runs a fresh CLI process. Import SDKs
  lazily, cap network calls in completion at 0.3 s and keep errors off the terminal.
  The bash and zsh adapters delegate parsing to `sewshi/complete.py`.
- Run opencode in standalone mode. Keep project overrides from changing
  providers or permissions. Use an isolated home for client tests. Check
  [tests/test_opencode.py](tests/test_opencode.py) after changing versions.
  Approvals are a safeguard against mistakes. They do not isolate the process.

## Serving invariants

- [config/models.yaml](config/models.yaml) is the source of truth. Pin every
  model and drafter to a full revision, container by tag and digest, and
  llama-swap by version and checksum. Keep Hub downloads on the host. Mount
  only the Hub store read-only, with `HF_HUB_OFFLINE=1` and separate writable
  kernel caches per image tag.
- One chat model runs at a time. The matrix router keeps the embedding models
  alongside it. Preload the default chat alias first, then embeddings. Route
  background tasks through `current`. Switching thinking variants must reuse
  the running model. Preserve existing thinking keys because WebUI saves them.
- Treat `gpu_memory_utilization` as a startup gate on GB10. Use a fixed
  `kv_cache_gib`. Keep each chat gate at or below 0.75 and all embedding gates
  together at or below 0.20. Monitor `/proc/meminfo` and `/proc/pressure/memory`.
  Require at least 10 GiB available through swaps and 60 seconds after startup.
  Log temperatures for large models and keep the context cap and TTL on `super`.
- Preserve true completion of the previous container's shutdown before a swap.
  Keep the explicit Docker stop and systemd cleanup. Avoid live config watching.
  Include mounted templates and loader changes in the restart fingerprint.
- `sewshi init` owns `~/.config/sewshi/sewshi.env` (0600). Render references
  only. Keep the API key and WebUI signing secret separate. Credentials never
  belong in printed client configs or test fixtures.
- WebUI login is disabled. Its origin, router CORS and redirects must agree
  with the discovered DNS name. Keep the explicit loopback URL for both chat
  and retrieval. Never let a missing retrieval URL send documents elsewhere.

## Models

| Alias | Role | Details to preserve |
| --- | --- | --- |
| `coder` | Default chat and code | Qwen3.6, MTP k=3, fastsafetensors, 12 GiB FP8 KV |
| `deep` | Dense coding model | Qwen3.8, DFlash k=8, patched effort template, cached FP4 tuning |
| `muse` | Original Muse Glimmer | vLLM 0.31.0, DFlash k=15, custom developer and effort handling |
| `muse-15` | Experimental Muse Glimmer 1.5 | vLLM 0.35.0, isolated loader backport, DFlash-2 k=15, text and images only |
| `ornith` | Alternative to coder | Ornith 1.5, MTP k=1 |
| `super` | Experimental chat only | Nemotron 3.5 Super VL, 16K context, 1,800 s idle timeout, no agents |
| `inkling-mini` | Experimental launch image | Inkling 2 Mini, DSpark, image size limited by prefill batch |
| `embed` | Resident document embeddings | Qwen3 Embedding 4B, BF16, 2,560 dimensions, 32K input |

Follow [docs/adding-a-model.md](docs/adding-a-model.md) end to end for a new
model, revised pin or tuning change. Introduce chat replacements under a canary
alias. Move experimental builds to a release only after that comparison passes.
For embeddings, test a copy of the registry separately. Reindex documents when
the vector space changes.

Record measured versions, pins, memory, load times, throughput, failures and
test dates in [docs/validation.md](docs/validation.md). Keep the research
notes, model tables and client examples current. State which live tests
actually ran, including the location of the HTTPS client.
