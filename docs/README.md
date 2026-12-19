# sewshi handbook

| Task | Guide |
| --- | --- |
| Deploy on a new DGX Spark | [Quick start](../README.md#quick-start) and [access controls](../SECURITY.md) |
| Use a browser, API, coding agent or semantic search | [Clients](clients.md) |
| Verify, update, back up, recover or stop services | [Operations](operations.md) |
| Choose and configure models | [Registry guide](../config/README.md) |
| Integrate a checkpoint, drafter or engine build | [Model checklist](adding-a-model.md) |
| Compare load times, memory, throughput and correctness | [Validation log](validation.md) |
| Understand experiments and decisions over time | [Research notebook](research-2026-10-19.md) |

## Gitleaks hooks

The [server setup](../README.md#2-install-and-check) command
`uv run --locked sewshi init` enables both Git hooks automatically, even if your
server secrets already exist. For development, the command below sets up
the Python environment and the hooks without creating server secrets.

```sh
uv run --locked sewshi init --dev
```

Cloning alone leaves hooks inactive. If your clone already uses `.githooks`,
pulling the update enables the push check too. Repeat setup to repair a missing scanner.
The [installer](../scripts/install-hooks.sh) downloads the pinned Gitleaks
release for Linux or macOS on ARM64 or x86-64, checks its SHA-256 and places
it under Git's private tools directory. It sets `core.hooksPath` to
`.githooks` for this clone only.

- [Pre-commit](../.githooks/pre-commit) scans staged changes. If it finds a
  secret, remove it and stage the corrected file.
- [Pre-push](../.githooks/pre-push) checks each branch or tag in the push.
  It scans commits reachable from the proposed tip that are absent from
  the remote tip, including merge resolutions. For a new ref or a remote
  tip unavailable locally, it checks the full local history of the proposed
  tip. Deletions have no commits to scan. Tags must resolve to a commit.

Both hooks redact matches and block on findings or scanner errors. A finding
on one ref stops the entire push. **Deleting a secret in a later commit
leaves it in history.** Remove it from every affected outgoing commit before
retrying. For exposed credentials, follow
[SECURITY.md](../SECURITY.md#if-a-key-is-exposed).

**Manual setup.** If you already use other Git hooks, the installer stops to
preserve them. Install [Gitleaks](https://github.com/gitleaks/gitleaks)
on your `PATH` and include both scripts in your hook manager. Propagate each
script's exit status. Pass the original arguments and the complete standard
input to `.githooks/pre-push`, since Git lists the updates there. If multiple
hooks read that input, arrange for each to get a copy.

On other platforms with no existing hooks, install Gitleaks on `PATH` and run
`git config --local core.hooksPath .githooks`. After arranging hooks manually,
use `uv run --locked sewshi init --secrets-only` for server setup. API key
rotation also leaves hooks alone.

## Develop without a Spark GPU

Use a Linux ARM64 machine. The tests use synthetic hostnames, temporary
homes and mock services. They need no running inference server. From the
checkout, install the locked environment and run the suite.

```sh
uv run --locked sewshi init --dev
uv run --locked pytest -q -rs
uv run sewshi api muse-15 -e low --only json
uv run sewshi client-config codex --base-url http://127.0.0.1:9292/v1
```

The last two commands preview a request and a client configuration without
sending either. Some tests skip when optional local tools or cached files are
absent. Install bash, zsh and opencode to exercise their integrations. The
shell tests use pseudo-terminals and the opencode tests use a loopback server.

The [checks workflow](../.github/workflows/checks.yml) runs the test suite
and scans Git history on ARM64. To repeat the scan after setup, run
`.githooks/run-gitleaks --verbose --log-opts="--root --diff-merges=first-parent --all"`. Review
untracked files separately before staging. Keep real hostnames and credentials
out of examples and test fixtures.

## Find the implementation

| Area | Start with |
| --- | --- |
| CLI, subcommands and completion | [cli.py](../sewshi/cli.py), [complete.py](../sewshi/complete.py), [shell adapters](../deploy/completion/) |
| Registry validation and rendering | [registry.py](../sewshi/registry.py), [render.py](../sewshi/render.py), [deployment templates](../deploy/) |
| Host and service checks | [system.py](../sewshi/system.py), [doctor.py](../sewshi/doctor.py), [serve.sh](../scripts/serve.sh) |
| WebUI model menu, thinking controls and retrieval | [webui.py](../sewshi/webui.py), [compose.yaml](../deploy/compose.yaml) |
| Requests and coding agents | [api.py](../sewshi/api.py), [chat.py](../sewshi/chat.py), [clients.py](../sewshi/clients.py) |
| Unit tests and hardware validation | [tests](../tests/), [accept.py](../sewshi/accept.py), [measurement scripts](../scripts/checks/) |

## Check a live change

On an installed Spark, `uv run sewshi render` writes the configuration and
systemd units and validates the router config. `uv run sewshi up` applies
it and can unload the active model. Coordinate a maintenance window first.

```sh
uv run sewshi accept --model coder
uv run sewshi bench coder --runs 5
```

Acceptance exercises real endpoints and can create temporary files, run
agent commands and change the loaded model. The separate `-k swap` check
loads **every** chat model and requires all downloads. Record hardware
measurements in the [validation log](validation.md).

The optional [host setup script](../scripts/root-setup.sh) installs and
configures earlyoom and sets system-wide swappiness to 10 on Debian-based
hosts. It requires administrator privileges and replaces existing earlyoom
settings. Review it before deciding to run it.
