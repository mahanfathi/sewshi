# Operating sewshi

Run these commands from the checkout on the Spark as the user who installed
sewshi. For a new host, start with the [setup guide](../README.md).

## Verify a deployment

Check the output of `uv run sewshi up` for WebUI setup errors or failed
Tailscale routes. The command can still finish warming the models if either
step fails.

```sh
uv run sewshi status
uv run sewshi api coder -e off --local --send -p 'Reply with pong.'
uv run sewshi api embed --local --send -p 'A short passage.'
uv run sewshi info
```

On a fresh start, expect an active router, a running Open WebUI container,
an answer from `coder` and a 2,560-element vector from `embed`. The CLI prints
the vector length and a few coordinates. These requests can load models.
Omit `--send` to preview a request without running it.

Next, open the chat URL from `info` on another tailnet device. Start a chat
and confirm that the answer streams. For an automated check, copy
[`laptop-smoke.sh`](../scripts/laptop-smoke.sh) to that device and pass the
chat URL as its first argument. If the API requires a key, set
`SEWSHI_API_KEY` on the client first.

## Switch models or free memory

| Task | Command |
| --- | --- |
| Check loaded models and available memory | `uv run sewshi status` |
| Fetch an optional model, its drafter and image | `uv run sewshi download deep` |
| Switch to it and wait for warm-up | `uv run sewshi use deep` |
| Ask the loaded chat model in its fastest mode | `uv run sewshi api current --local --send` |
| Release just that model | `uv run sewshi unload deep` |
| Release all models, including embeddings | `uv run sewshi unload` |

One chat model runs at a time. Switching affects every client. The embedding
model stays loaded across chat swaps. After an unload, the next request for
a model can load it again. Use `down` for a maintenance window.

## Apply updates

[Back up your data](#stop-back-up-and-restore) before changing Open WebUI
versions. Record the current commit with `git rev-parse HEAD` and save local
registry edits. After updating the checkout to your chosen revision, sync
dependencies, refresh the pre-commit hook and fetch the default chat model
and embeddings. The `--dev` setup leaves server secrets untouched.

```sh
uv run --locked sewshi init --dev
uv run sewshi download
```

Repeat `download` with any optional aliases whose pins changed. Then check
the registry, apply the update and test a streaming response.

```sh
uv run sewshi doctor
uv run sewshi up
uv run sewshi accept -k stream_chat
```

`doctor` checks the whole registry against Hugging Face metadata, so unused
models can produce missing-file or image warnings. Investigate failures and
any warning affecting a model you use.

`up` validates the generated configuration, updates Open WebUI and reapplies
Tailscale Serve. A router configuration, unit, mounted template, loader or
secrets file change can restart the router and unload models. If you only
want to write and validate configuration, use `uv run sewshi render`.

- **Changing a recipe** — Follow [Adding a model](adding-a-model.md) before
  replacing a working alias. Use `uv run sewshi accept --model deep` for the
  full checks on a downloaded model. With opencode installed, the local
  suite runs a coding task with `--auto` in a temporary directory. Use
  `-k stream_chat` for just the streaming check. The separate `-k swap` test
  loads every chat model in turn and needs all of them downloaded.
- **Changing the embedding model** — In Open WebUI, go to **Admin Panel →
  Settings → Documents → Reindex Knowledge and Memory Vectors**. Reattach
  files in individual chats where needed. Reindexing skips those files.
- **Rotating the API key** — Run `uv run sewshi init --rotate-key` followed by
  `uv run sewshi up`. Update clients that use the key. Rotation preserves
  the WebUI signing secret and leaves `require_api_key` unchanged.

## Stop, back up and restore

`uv run sewshi down` stops Open WebUI and disables the router. It leaves
Tailscale Serve configured. To **also remove the routes** and prevent the
Serve unit from reapplying them at boot, run these additional commands and
check that the mappings for ports 80, 443 and 8443 are gone.

```sh
systemctl --user disable --now sewshi-serve.service
scripts/serve.sh --off
tailscale serve status
```

With the services stopped, save the following together in an encrypted backup
outside the checkout.

| Keep | What it contains |
| --- | --- |
| Docker volume `sewshi-open-webui` | Open WebUI database, chats, uploads and search index |
| `~/.config/sewshi/sewshi.env` | API key and WebUI signing secret. Preserve file mode `0600`. |
| `~/.config/sewshi/generated/open-webui-embeddings` | Record of which embedding model the index uses |
| Checkout revision and local changes to `config/models.yaml` | Model pins and serving settings |

For recovery, restore the matching checkout, secrets and embedding record.
Before starting Open WebUI, restore its data into an empty Docker volume
named `sewshi-open-webui`. Run `uv run sewshi download` if caches are missing, then
`uv run sewshi up` to restore services and tailnet routes. Repeat the
[deployment checks](#verify-a-deployment) and open a saved chat.

For disk planning, inspect Docker usage with `docker system df`. The Hub
cache (`${HF_HOME:-$HOME/.cache/huggingface}/hub`) may be shared with other
projects. If you move it, use the same absolute `HF_HOME` for `download`,
`doctor` and `up`. Weights can be fetched again while you have access to the pinned
revisions. Compiled kernels under `~/.cache/sewshi/jit` rebuild on first use.

## Troubleshooting

| Symptom | First check |
| --- | --- |
| Router stays in startup | Run `uv run sewshi doctor`. The unit waits for Docker. Check group membership, NVIDIA CDI and port conflicts. |
| Model fails to load | Check `journalctl --user -u sewshi-llama-swap -n 80`. Confirm its image, weights and drafter are present. Model containers run offline. |
| Memory runs low | Unload the chat model and check `status` again. Keep at least 10 GiB available through swaps and one minute after a load. |
| Local API works, HTTPS fails | Check `tailscale serve status` and `journalctl --user -u sewshi-serve -n 40`. Confirm HTTPS is enabled, `jq` is installed and the service user can configure Serve. |
| The Spark was renamed | Clear any stale `SEWSHI_HOSTNAME` override, rerun `up`, check the URLs with `info` and refresh client configs. |
| API works, chat page fails | Check `docker logs --tail 80 sewshi-open-webui` and the WebUI setup messages from `up`. |

Review logs locally. Redact prompts, document text, credentials and device
identifiers before sharing an excerpt.
