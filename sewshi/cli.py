"""sewshi: run open-weight models on this Spark for every device on the tailnet."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets as token
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request

from . import accept, api, chat, clients, doctor, render, webui
from .registry import CONFIG, CURRENT, ENV_FILE, LEVELS, LOCAL_URL, REPO, load
from .system import (api_key, docker, http, meminfo, run, secrets, systemctl, tailnet_api_url, tailnet_hostname,
                     tailscale_status, username)


def new_api_key():
    return "sk-sewshi-" + token.token_urlsafe(32)


def write_secrets(values):
    """Replace the secrets file atomically, mode 600, never echoing a value."""
    CONFIG.mkdir(parents=True, exist_ok=True, mode=0o700)
    staged = ENV_FILE.with_name(ENV_FILE.name + ".new")
    staged.unlink(missing_ok=True)
    with os.fdopen(os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
        f.writelines(f"{k}={v}\n" for k, v in values.items())
    os.replace(staged, ENV_FILE)


def cmd_init(args):
    if args.rotate_key:
        values = secrets(ENV_FILE)
        values["SEWSHI_API_KEY"] = new_api_key()
        write_secrets(values)
        print(f"Replaced SEWSHI_API_KEY in {ENV_FILE}. Run `sewshi up` to apply it (restarts llama-swap),")
        print("then update the key on your laptop and in your browser's saved password.")
        return

    # Hooks belong to the clone, while the secrets file is shared across clones.
    if not args.secrets_only:
        if (REPO / ".git").exists():  # a file in a linked worktree
            run(["scripts/install-hooks.sh"], cwd=REPO, capture=False)
        else:
            print("No Git checkout found. Skipping Gitleaks hooks.")
    if args.dev:
        return

    if ENV_FILE.exists():
        print(f"{ENV_FILE} already exists; leaving it untouched.")
        return
    write_secrets({"SEWSHI_API_KEY": new_api_key(), "WEBUI_SECRET_KEY": token.token_urlsafe(32)})
    print(f"Created {ENV_FILE} (mode 600) with the API key and Open WebUI's signing secret.")
    print("Values are never printed; read them yourself when you set up a client.")


def install_llama_swap(registry):
    target = registry.llama_swap_bin
    if target.exists():
        return
    spec = registry.llama_swap
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "llama-swap.tar.gz"
        urllib.request.urlretrieve(spec["url"], archive)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        if digest != spec["sha256"]:
            raise SystemExit(f"llama-swap checksum mismatch: got {digest}")
        with tarfile.open(archive) as tar:
            target.parent.mkdir(parents=True, exist_ok=True)
            tar.extract("llama-swap", target.parent, filter="data")
    target.chmod(0o755)
    print(f"Installed llama-swap {spec['version']} to {target}")


def cmd_download(args):
    from huggingface_hub import snapshot_download

    registry = load()
    install_llama_swap(registry)
    # By default, what `sewshi up` loads: the default model and the embedding models beside it.
    models = [registry.model(a) for a in (args.models or [registry.default, *registry.embedding_models])]
    for key in sorted({m.image for m in models} | {"open-webui"}):
        ref = registry.images[key]
        if docker("image", "inspect", ref, check=False).returncode:
            print(f"Pulling {ref}")
            docker("pull", ref, capture=False)
        arch = docker("image", "inspect", "-f", "{{.Architecture}}", ref).stdout.strip()
        if arch != "arm64":
            raise SystemExit(f"{ref} is {arch}, not arm64")
    for m in models:
        for repo, revision in filter(None, [(m.repo, m.revision), m.drafter]):
            print(f"Fetching {repo}@{revision[:12]}")
            snapshot_download(repo, revision=revision, ignore_patterns=list(m.exclude) or None)


def cmd_render(args):
    for path in render.write(load()):
        print(f"wrote {path}")
    print("Run `sewshi up` to apply it (llama-swap restarts only if its config changed).")


def cmd_up(args):
    registry = load()
    secrets()  # fail early without the secrets file
    rendered = render.write(registry)
    run(["loginctl", "enable-linger", username()])
    systemctl("daemon-reload")
    systemctl("enable", render.UNIT.name)
    active = systemctl("is-active", render.UNIT.name, check=False).stdout.strip() == "active"
    fingerprint = render.fingerprint(rendered)
    applied = render.APPLIED.read_text() if render.APPLIED.exists() else None
    # A restart unloads the running model, so restart only when llama-swap runs a stale config.
    restart = not active or applied != fingerprint
    if restart:
        systemctl("restart", render.UNIT.name)
        render.APPLIED.write_text(fingerprint)
    docker("compose", "-f", str(render.COMPOSE), "--env-file", str(ENV_FILE), "up", "-d",
           "--remove-orphans", capture=False)
    print(webui.install(registry))
    # Tailnet exposure: re-applied now and at every boot (tailscaled also persists it).
    systemctl("enable", render.SERVE_UNIT.name)
    if systemctl("restart", render.SERVE_UNIT.name, check=False).returncode:
        print("Tailnet exposure failed; see `systemctl --user status sewshi-serve`.")
    wait_for_router()
    loaded = api.running()
    chat = [alias for alias in loaded if alias in registry.models]
    if restart or not chat:
        cmd_use(argparse.Namespace(model=registry.default))
    else:
        print(f"llama-swap is up to date; {', '.join(chat)} stays loaded.")
    for alias in registry.embedding_models:  # preloaded with the default; a request proves each one answers
        cmd_use(argparse.Namespace(model=alias))
    if note := webui.stale_documents(registry):  # only now that the embedding models answered
        print(note)


def cmd_down(args):
    docker("compose", "-f", str(render.COMPOSE), "--env-file", str(ENV_FILE), "stop", capture=False)
    systemctl("disable", "--now", render.UNIT.name, check=False)
    print("Stopped. `sewshi up` brings everything back.")


def wait_for_router(timeout=120):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if http("GET", LOCAL_URL.removesuffix("/v1") + "/health")[0] == 200:
            return
        time.sleep(1)
    raise SystemExit("llama-swap did not come up; see `journalctl --user -u sewshi-llama-swap`")


def cmd_use(args):
    """Load a model now (swapping out whatever runs) and warm it up."""
    names = load().aliases()
    if args.model not in names:
        raise SystemExit(f"Unknown model {args.model!r}; known: {', '.join(names)}")
    api.use(args.model)


def cmd_unload(args):
    path = f"/api/models/unload/{load().model(args.model).alias}" if args.model else "/api/models/unload"
    status, body = http("POST", LOCAL_URL.removesuffix("/v1") + path, key=api_key(), timeout=300)
    if status != 200:
        raise SystemExit(f"Unload failed ({status}): {body}")
    embedding = load().embedding_models
    gone = [args.model] if args.model else list(embedding)
    if back := [alias for alias in gone if alias in embedding]:
        print(f"Unloaded. {', '.join(back)} loads again with the next embeddings request (or `sewshi use {back[0]}`).")
    else:
        print("Unloaded.")


def cmd_status(args):
    registry = load()
    unit = systemctl("is-active", render.UNIT.name, check=False).stdout.strip()
    print(f"llama-swap   {unit}")
    if unit == "active":
        status, body = http("GET", LOCAL_URL.removesuffix("/v1") + "/running", key=api_key())
        loaded = body.get("running", []) if status == 200 and isinstance(body, dict) else []
        for entry in loaded:
            kind = "  (embeddings)" if entry.get("model") in registry.embedding_models else ""
            print(f"  model      {entry.get('model')}  {entry.get('state')}{kind}")
        if not loaded:
            print("  model      none loaded")
    webui = docker("inspect", "-f", "{{.State.Status}}", "sewshi-open-webui", check=False).stdout.strip()
    print(f"open-webui   {webui or 'absent'}")
    mem = meminfo()
    pressure = Path("/proc/pressure/memory").read_text().split()[1]
    print(f"memory       {mem['MemAvailable']:.1f} of {mem['MemTotal']:.1f} GiB available ({pressure})")
    temps = [int(p.read_text()) / 1000 for p in Path("/sys/class/thermal").glob("thermal_zone*/temp")]
    if temps:
        print(f"temperature  max {max(temps):.0f} C")
    serve = run(["tailscale", "serve", "status"], check=False).stdout.strip() or "not configured"
    https = bool(tailscale_status().get("CertDomains"))
    print(f"tailnet      HTTPS {'on' if https else 'off'}; serve: {serve.splitlines()[0]}")
    print(f"models       {', '.join(registry.aliases())} (default {registry.default})")


def cmd_info(args):
    """Everything a device needs to connect, in one screen. Never prints the key itself."""
    registry = load()
    ts = tailscale_status()
    host = tailnet_hostname(ts)
    short = host.split(".")[0]
    user = username()
    route = run(["ip", "-4", "-o", "route", "get", "1.1.1.1"], check=False).stdout.split()
    lan = route[route.index("src") + 1] if "src" in route else None
    running = api.running()
    loaded = [alias for alias in running if alias in registry.models]
    serve = json.loads(run(["tailscale", "serve", "status", "--json"], check=False).stdout or "{}")
    published = bool(ts.get("CertDomains")) and any(host in key for key in serve.get("Web", {}))
    key = ("no key needed (clients may send any)" if not registry.require_api_key
           else f"key: SEWSHI_API_KEY in {ENV_FILE}")
    variants = sorted({v.removeprefix(m.alias) for m in registry.models.values() for v in m.variants})
    up = api.router_up()
    if up:
        print(f"sewshi on {short}: {', '.join(loaded) or 'no model'} loaded "
              f"(switch in the chat's model menu, the dashboard, or `sewshi use <model>`)")
    else:
        print(f"sewshi on {short}: llama-swap is not running (`sewshi up` starts everything)")
    print(f"Models: {', '.join(registry.models)}; variants {'/'.join(variants)}; `{CURRENT}` = whatever is loaded")
    for m in registry.embedding_models.values():
        state = (("loaded" if m.alias in running else "loads with the first request") + " beside the chat model"
                 if up else "down with llama-swap (`sewshi up`)")
        print(f"Embeddings: {m.alias} ({m.name}, {m.dimensions} numbers per text), {state}; POST /v1/embeddings")
    print()
    print("Tailnet: any device running Tailscale (at home it goes straight over the LAN)")
    if not published:
        print("  ! not published yet: enable HTTPS in the Tailscale admin console, then `sewshi up`")
    print(f"  Chat       https://{host}            (http://{host} redirects here)")
    print(f"  Dashboard  https://{host}:8443/ui/   models, load/unload, logs")
    print(f"  API        https://{host}:8443/v1    {key}")
    print(f"  SSH        ssh {user}@{short}")
    print()
    print("Same network without Tailscale: nothing listens on the LAN, so tunnel over SSH")
    print(f"  ssh -N -L 3000:127.0.0.1:3000 -L 9292:127.0.0.1:9292 {user}@{short}.local")
    if lan:
        print(f"  (if {short}.local does not resolve, use {user}@{lan})")
    print("  then Chat http://localhost:3000, Dashboard http://localhost:9292/ui/, API http://localhost:9292/v1")
    print()
    print("Agents: `sewshi client-config opencode|codex|claude` prints a ready config;")
    print("        on the Spark, `sewshi chat` opens one right in the terminal.")
    print("HTTP:   `sewshi api <model> -e <level>` prints the request as JSON, curl and Python;")
    if registry.embedding_models:
        name = next(iter(registry.embedding_models))
        print(f"        `sewshi api {name}` (and `--query`) the embeddings request.")


def cmd_client_config(args):
    print(clients.render(load(), args.client, args.base_url))


def cmd_chat(args):
    chat.launch(load(), args)


CHAT_KEYS = """\
inside the chat (opencode):
  /models, ctrl+x m      switch model           ctrl+t     cycle the thinking level
  @path, @path#20-45     attach a file          !cmd       run a shell command
  shift+tab              Build <-> Plan agent   esc        stop the answer
  /sessions, ctrl+x l    reopen a session       ctrl+x n   new session
  /undo /redo /diff      review and roll back   /compact   summarize to free context
  ctrl+x e               edit in $EDITOR        ctrl+p     all commands, settings
  ctrl+c, ctrl+d         quit (ctrl+c first clears the input). To come back, use
                         `sewshi chat -r ses_...` or -c, not the `opencode -s ses_...` line
                         opencode prints: plain opencode has none of sewshi's setup.

examples:
  sewshi chat                          the loaded model, here
  sewshi chat deep -e low -C ~/src/app
  sewshi chat -p 'explain this' -f main.py
  git diff | sewshi chat -p 'review this diff'
  sewshi chat -c                       continue the last session here

From the laptop (paths relative to the Spark's home, so the laptop's shell leaves them alone):
  ssh -t user@spark sewshi/.venv/bin/sewshi chat -C sewshi

In the chat, edits, commands, other directories and web fetches ask first; --auto approves them all.
With -p nothing can ask, so they are refused unless --auto (the run still exits 0). Command lines
containing sudo, tailscale up/down/set/logout/funnel/serve, nmcli, spark-vpn or globalprotect are
refused even with --auto: guard rails against mistakes, not a sandbox.
"""


def cmd_api(args):
    """The request for one model at one thinking level (or for embeddings): JSON, curl and Python, or send it."""
    registry = load()
    name = args.model or registry.default
    if name in registry.embedding_models:
        chat_only = {"-e": args.effort, "--system": args.system, "--max-tokens": args.max_tokens, "--stream": args.stream}
        if given := [flag for flag, value in chat_only.items() if value]:
            raise SystemExit(f"{name} is an embedding model: {', '.join(given)} only apply to chat models")
        model = registry.embedding_models[name]
        allowed = model.shorter_vectors
        if args.dimensions is not None and not allowed:
            raise SystemExit(f"{name} gives {model.dimensions} numbers only: its recipe has no matryoshka "
                             "override, so vLLM refuses --dimensions")
        if args.dimensions is not None and (args.dimensions not in allowed if isinstance(allowed, list)
                                            else not 1 <= args.dimensions <= model.dimensions):
            raise SystemExit(f"--dimensions must be {allowed if isinstance(allowed, list) else f'between 1 and {model.dimensions}'} for {name}")
        body = api.embedding_request(registry, name, args.prompt, args.query, args.dimensions)
    else:
        if args.query or args.dimensions is not None:
            raise SystemExit(f"--query and --dimensions only apply to embedding models "
                             f"({', '.join(registry.embedding_models) or 'none in the registry'})")
        body = api.request(registry, name, args.effort, api.PROMPT if args.prompt is None else args.prompt,
                           args.system, args.max_tokens, args.stream)
    if args.only == "json":
        print(api.as_json(body))
        return
    base_url = (args.base_url or (LOCAL_URL if args.local else tailnet_api_url())).rstrip("/")
    keyed = registry.require_api_key
    if args.send:
        api.send(base_url, body, key=api_key() if keyed else None)
        return
    snippets = {"json": api.as_json(body), "curl": api.as_curl(base_url, body, keyed),
                "python": api.as_python(base_url, body, keyed)}
    if args.only:
        print(snippets[args.only])
        return
    print(api.describe(registry, name, body, base_url, keyed))
    titles = {"json": "JSON body", "curl": "curl", "python": "Python (pip install openai)"}
    for kind, text in snippets.items():
        print(f"\n{heading(titles[kind])}\n{text}")
    again = ["sewshi", "api", name, *(["-e", args.effort] if args.effort else []),
             *([f"--prompt={args.prompt}"] if args.prompt is not None else []),  # one word: "-x" stays text
             *(["--query"] if args.query else []),
             *(["--dimensions", str(args.dimensions)] if args.dimensions is not None else []),
             *([f"--system={args.system}"] if args.system else []),
             *(["--max-tokens", str(args.max_tokens)] if args.max_tokens else []),
             *(["--stream"] if args.stream else []), *(["--local"] if args.local else []),
             *(["--base-url", args.base_url] if args.base_url else []), "--send"]
    print(f"\n{heading('Send it from here')}\n{shlex.join(again)}")


def heading(title):
    rule = f"── {title} " + "─" * max(3, 60 - len(title))
    return f"\033[1m{rule}\033[0m" if sys.stdout.isatty() else rule


EPILOG = """\
every day:
  sewshi info                 how to connect (URLs, tunnel, agents)
  sewshi status               what's loaded, memory, temperature
  sewshi chat [model]         a coding agent in this terminal (opencode)
  sewshi api deep -e low      the HTTP request for a model and level: JSON, curl, Python
  sewshi api embed --query    the request for an embedding (embed runs beside every chat model)
  sewshi use deep             switch models now (or pick one in the chat's menu)
  sewshi unload               free the memory

after editing config/models.yaml (the full recipe: docs/adding-a-model.md):
  sewshi download <model>     fetch new weights and images
  sewshi up                   apply (restarts llama-swap only if needed)
  sewshi accept --model <m>   prove it works end to end

<tab> completes commands, options, models, thinking levels, sessions and test names in bash and
zsh: ~/.bashrc and ~/.zshrc source deploy/completion/sewshi.{bash,zsh}.

See README.md in the sewshi checkout.
"""


def build_parser():
    """The whole command line. `main` parses with it; `sewshi __complete` walks it for tab completion."""
    parser = argparse.ArgumentParser(prog="sewshi", description=__doc__, epilog=EPILOG,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True, metavar="<command>", title="commands")

    # Daily use.
    sub.add_parser("info", help="how to connect from other devices").set_defaults(func=cmd_info)
    sub.add_parser("status", help="what's loaded, memory, temperature, tailnet").set_defaults(func=cmd_status)
    p = sub.add_parser("use", help="switch to a model now and warm it up")
    p.add_argument("model", help="a model or variant name, e.g. coder, deep, coder-instant; an embedding "
                                  "model (embed) loads beside the chat model instead")
    p.set_defaults(func=cmd_use)
    p = sub.add_parser("unload", help="unload one model, or all of them, to free memory")
    p.add_argument("model", nargs="?", help="the model to unload (default: every loaded model)")
    p.set_defaults(func=cmd_unload)
    p = sub.add_parser("chat", help="a coding agent in this terminal: chat, edit code, switch models and levels",
                       description="A Claude Code-style agent (opencode) on sewshi's models, in this terminal: chat, "
                                   "read and edit code, run commands, switch models and thinking levels, resume "
                                   "sessions. With -p it answers once and exits.",
                       epilog=CHAT_KEYS, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", nargs="?", help="a model, a variant (coder-instant) or `current` "
                                            "(default: the loaded model)")
    p.add_argument("-e", "--effort", metavar="LEVEL", help="thinking level: off, low, medium, high, max "
                                                           "(default: in the chat, the one picked last with "
                                                           "ctrl+t, else high; with -p, high)")
    p.add_argument("-C", "--cd", metavar="DIR", help="work in DIR (default: here); sessions are kept per directory")
    p.add_argument("-p", "--prompt", help="ask once, print the answer and exit; piped input is appended. "
                                          "Edits and commands are refused unless --auto")
    p.add_argument("-f", "--file", action="append", default=[], metavar="FILE",
                   help="attach a file to the -p prompt (repeatable; images too). In the chat, type @")
    again = p.add_mutually_exclusive_group()
    again.add_argument("-c", "--continue", dest="continue_", action="store_true",
                       help="continue the latest session in DIR")
    again.add_argument("-r", "--resume", metavar="SESSION", help="open a session by id (ses_...)")
    p.add_argument("--auto", action="store_true", help="approve every edit and command without asking")
    p.add_argument("--json", action="store_true", help="with -p: print one JSON event per line")
    p.set_defaults(func=cmd_chat)
    p = sub.add_parser("api", help="the HTTP request for a model and thinking level, or for embeddings",
                       description="Print the OpenAI-compatible request for one model at one thinking level, "
                                   "as the JSON body, a curl command and Python code, or --send it now. For an "
                                   "embedding model, the /v1/embeddings request for one text.",
                       epilog="examples:\n"
                              "  sewshi api coder -e off             thinking off, tailnet URL\n"
                              "  sewshi api inkling-mini -e low --local --only curl | sh\n"
                              "  sewshi api deep -p 'Explain git rebase' --stream --send\n"
                              "  sewshi api embed -p 'a passage to index' --send\n"
                              "  sewshi api embed --query -p 'what to search for' --only python",
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", nargs="?", help="a model, a variant (coder-instant), `current` or an embedding model "
                                            "(default: the default model)")
    p.add_argument("-e", "--effort", metavar="LEVEL",
                   help=f"thinking level: {', '.join(label.lower() for label in LEVELS.values())} (default: the model's own, high)")
    p.add_argument("-p", "--prompt", help="the user message; for an embedding model, the text to embed")
    p.add_argument("--system", help="a system message")
    p.add_argument("--max-tokens", type=int, help="output limit (default: the model's max_output)")
    p.add_argument("--stream", action="store_true", help="stream the answer (server-sent events)")
    p.add_argument("--query", action="store_true",
                   help="embedding models: the text is a search query, so it gets the model's instruction")
    p.add_argument("--dimensions", type=int, metavar="N",
                   help="embedding models: shorter vectors (the first N numbers, rescaled to length 1)")
    where = p.add_mutually_exclusive_group()
    where.add_argument("--local", action="store_true", help="use http://127.0.0.1:9292/v1 instead of the tailnet URL")
    where.add_argument("--base-url", help="any other base URL, e.g. an SSH tunnel's http://localhost:9292/v1")
    show = p.add_mutually_exclusive_group()
    show.add_argument("--only", choices=("json", "curl", "python"), help="print just one snippet, ready to pipe")
    show.add_argument("--send", action="store_true", help="send it and print the response instead")
    p.set_defaults(func=cmd_api)
    p = sub.add_parser("client-config", help="print an agent config (opencode, codex, claude)")
    p.add_argument("client", choices=clients.CLIENTS)
    p.add_argument("--base-url", default=None, help="default: the tailnet HTTPS URL")
    p.set_defaults(func=cmd_client_config)

    # Setup and changes.
    p = sub.add_parser("up", help="install and start everything; restart llama-swap only if its config changed")
    p.set_defaults(func=cmd_up)
    sub.add_parser("down", help="stop llama-swap and Open WebUI").set_defaults(func=cmd_down)
    p = sub.add_parser("download", help="fetch llama-swap, images and pinned model weights")
    p.add_argument("models", nargs="*", help="models to fetch (default: the default model and the "
                                             "embedding models)")
    p.set_defaults(func=cmd_download)
    sub.add_parser("doctor", help="check prerequisites and every pin").set_defaults(func=doctor.main)
    sub.add_parser("render", help="write and validate the generated configs").set_defaults(func=cmd_render)
    p = sub.add_parser("init", help="enable Gitleaks in this clone and create missing server secrets",
                       description="Install the Gitleaks pre-commit and pre-push hooks in Git checkouts and create the "
                                   "server secrets file if missing. Existing secrets are preserved.")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dev", action="store_true", help="set up the checkout without creating server secrets")
    mode.add_argument("--secrets-only", action="store_true",
                      help="create missing server secrets when hooks are managed separately")
    mode.add_argument("--rotate-key", action="store_true", help="replace only the API key")
    p.set_defaults(func=cmd_init)

    # Testing.
    p = sub.add_parser("accept", help="run the end-to-end acceptance tests")
    p.add_argument("--base-url", default=LOCAL_URL, help="e.g. the tailnet URL https://...:8443/v1")
    p.add_argument("--model", help="model to test (default: the default model)")
    p.add_argument("-k", dest="only", help="run only tests whose name contains this (swap runs only this way)")
    p.set_defaults(func=accept.main)
    p = sub.add_parser("bench", help="measure time to first token and decode speed (embeddings: latency, throughput)")
    p.add_argument("model", nargs="?", help="the model to measure (default: the default model)")
    p.add_argument("--base-url", default=LOCAL_URL, help=f"default: {LOCAL_URL}")
    p.add_argument("--runs", type=int, default=3, help="runs per prompt (default: 3)")
    p.set_defaults(func=accept.bench)
    return parser


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["__complete"]:  # a <tab> in bash or zsh (deploy/completion/), not a command of its own
        from . import complete
        return complete.main(build_parser(), argv[1:])
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except subprocess.CalledProcessError as error:
        raise SystemExit(f"{' '.join(map(str, error.cmd))} failed:\n{error.stderr or ''}") from None
    except KeyboardInterrupt:
        raise SystemExit(130) from None
