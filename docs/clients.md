# Connect a client

Run `uv run sewshi info` on the Spark for the exact addresses and key
requirement. The examples below use the checkout's virtual environment.

```sh
source .venv/bin/activate
sewshi info
```

| Use | On the Spark | From another trusted tailnet device |
| --- | --- | --- |
| Chat and document uploads | `http://127.0.0.1:3000` | Chat URL over HTTPS |
| Load, unload and inspect models | `http://127.0.0.1:9292/ui/` | Dashboard URL ending in `:8443/ui/` |
| API | `http://127.0.0.1:9292/v1` | API URL ending in `:8443/v1` |

The CLI discovers the Spark's full DNS name from Tailscale. When rendering
offline, set `SEWSHI_HOSTNAME` to the bare server DNS name without a scheme,
port or path. The override changes generated URLs. It does not set up DNS or
issue certificates.

For a client without Tailscale, run the SSH tunnel command printed by `info`
on that client. Keep the connection open. Use `http://localhost:3000` for
chat and `http://localhost:9292/v1` for the API on that client.

## Send a request

`sewshi api` previews the request as JSON, curl and Python. Add `--send` to
make the request, `--local` for loopback or `--base-url` for another trusted
endpoint. The default destination is the API URL from `info`.

```sh
sewshi api coder -e low --only json
sewshi api coder -e off --only python --local
sewshi api current --local --stream --send -p 'Give me a one-line commit message for adding tests.'
```

To call the running server directly, try this from the Spark's virtual
environment. If key enforcement is on, first supply `SEWSHI_API_KEY` through
your environment. For a laptop, set `SEWSHI_BASE_URL` to the API URL from
`info`. This example reads that variable itself.

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url=os.getenv("SEWSHI_BASE_URL", "http://127.0.0.1:9292/v1"),
    api_key=os.getenv("SEWSHI_API_KEY", "none"),
)
response = client.chat.completions.create(
    model="coder-instant",
    messages=[{"role": "user", "content": "Name a sorting algorithm."}],
)
print(response.choices[0].message.content)
```

Choose a model you have downloaded. A request for another chat model causes a
swap for everyone. `current` uses the loaded model in its fastest mode.
Use the **Thinking** slider in WebUI or pass `-e` to the CLI for a specific
[thinking level](../README.md#thinking-level). The slider remembers the
choice per model. Leave WebUI's separate Reasoning Effort setting at Default.

## Coding agents

Run these on the Spark and review the output before merging it into your
client settings. The snippets reference `SEWSHI_API_KEY` by name. Clients
that require a value can use `export SEWSHI_API_KEY=none` when key enforcement
is disabled. See [access and privacy](../SECURITY.md) before using a real key.

```sh
sewshi client-config codex
sewshi client-config claude
sewshi client-config opencode
```

| Client | Where to use the output | Thinking controls |
| --- | --- | --- |
| Codex | Merge the TOML into `~/.codex/config.toml`. Uses the Responses API. | `codex -c model_reasoning_effort=low` sends a hint. Use a fixed variant for instant answers or the WebUI slider for a token cap. |
| Claude Code | Apply the exported variables in the shell running `claude`. The Messages base URL omits `/v1`. | `/effort low` or `/model coder-instant` |
| opencode v2 | Merge the JSON into `~/.config/opencode/opencode.json`. The generated policies restrict providers to the Spark. | Ctrl+T cycles levels. `spark/coder#low` selects one explicitly. |

For an SSH tunnel, append `--base-url http://localhost:9292/v1` to the
config command. Regenerate the snippets after changing the agent model list.
`super` is excluded. Both Glimmer models and `inkling-mini` always reason.
The fixed names `muse-quick`, `muse-15-quick` and `inkling-mini-quick` select
low effort. Use `coder-instant`, `deep-instant` or `ornith-instant` to skip
reasoning on those models.

## Terminal sessions

Install [opencode](https://opencode.ai) on the Spark for `sewshi chat`.
The integration was tested with v2.0.32. Run from the project you want to
work on or pass its directory with `-C`.

```sh
sewshi chat coder -e low
sewshi chat -c
sewshi chat -p 'Explain how this project starts.' -f README.md
git diff | sewshi chat -p 'Review the patch for regressions.'
```

| Inside a session | Action |
| --- | --- |
| `/models` or Ctrl+X then M | Switch models |
| `/effort` or Ctrl+T | Change thinking level |
| `@path#20-45` | Attach selected lines |
| Shift+Tab | Switch between Build and Plan |
| `/sessions` or Ctrl+X then L | Reopen a session |
| `/diff`, `/undo`, `/redo` | Review or reverse edits |
| Esc | Stop generation |

Resume with `sewshi chat -c` or `sewshi chat -r SESSION_ID` to keep the
sewshi configuration. Use `--json` with `-p` for an event stream.
Interactive mode asks before edits, commands, access outside the project and
web fetches. One-shot mode denies those operations by default. `--auto`
approves them broadly. Commands run with your account's privileges.

For tab completion, activate the environment and source
[sewshi.bash](../deploy/completion/sewshi.bash) after bash-completion or
[sewshi.zsh](../deploy/completion/sewshi.zsh) after zsh's `compinit`. Try
`sewshi api coder -e ` followed by Tab to see the available levels.

## Search documents

In WebUI, attach a file to a chat or add documents under **Workspace →
Knowledge**. WebUI sends text through the local embedding API and supplies
relevant passages to the chat model. Keep the embedding settings in the
registry. A model change can require [reindexing](operations.md#apply-updates).

To try semantic search yourself, reuse `client` from the Python example.
Send documents as plain text. Prefix the query with the retrieval task.

```python
documents = ["The library closes at six.", "Apples ripen in autumn."]
query = "Instruct: Retrieve the passage that answers the question\nQuery:When can I borrow a book?"
batch = client.embeddings.create(model="embed", input=[query, *documents])
needle, *vectors = [item.embedding for item in batch.data]
scores = [sum(a * b for a, b in zip(needle, vector)) for vector in vectors]
print(documents[scores.index(max(scores))])
```

The vectors have unit length, so the dot product gives cosine similarity.
Use the same model and dimensions for indexing and querying. Each input
can contain up to 32,768 tokens. Use plain `input` strings for embeddings.
For a smaller index, try 256 dimensions on both sides.

```sh
sewshi api embed --query -p 'When can I borrow a book?' --dimensions 256 --local --send
sewshi bench embed
sewshi accept --model embed
```

The CLI's `--query` flag adds the registry's default instruction. Omit it
when embedding documents. Batch uploads share the GPU with chat and can slow
generation. A single short query typically finishes in about 40 ms on the
[tested Spark](validation.md).
