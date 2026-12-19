"""`sewshi chat`: a Claude Code-style coding agent in the terminal, running on sewshi's models.

It launches opencode (MIT, installed in ~/.opencode/bin): chat, read and edit code, run commands, switch
models (/models) and thinking levels (ctrl+t), resume sessions. Of the installed agents, only opencode
sends each thinking level's exact request fields, so ctrl+t really moves coder between Off, a 1,024-token
budget and full thinking. Research doc section 11 has the evidence for every rule below, and
tests/test_opencode.py re-checks the lock-down against a mock server: run it after upgrading opencode.

- opencode merges settings from its global directory (lowest), then project opencode.json files, then
  OPENCODE_CONFIG_CONTENT (highest); policies run the other way round (the broadest config wins). So
  sewshi's policies live in a directory of its own, passed as OPENCODE_CONFIG_DIR (it replaces opencode's
  global directory), and everything a repo must not change (the provider down to each model's endpoint,
  the approvals, the tool switches) is also passed in OPENCODE_CONFIG_CONTENT.
- Always --standalone: opencode's server is then a child that exits with it, never the detached
  background service, which outlives every command and keeps the environment it first started with.
- A one-shot prompt goes in on stdin: 2.0.32 wraps argv words in literal quotes and repeats `--`.
- `-e` is also written to opencode's own state (model.json), where a level picked earlier with ctrl+t
  would otherwise win in the TUI.
"""

import hashlib
import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
import tempfile

from . import api, clients
from .registry import CONFIG, CURRENT, LEVELS, LOCAL_URL
from .system import api_key, http

VERIFIED = "2.0.32"  # the opencode release the lock-down was checked on (tests/test_opencode.py)
CHAT_DIR = CONFIG / "opencode"  # opencode's global config directory while sewshi chat runs
# opencode's system prompt, tools and the two CLAUDE.md files take ~17K tokens: super's 16K can't hold them.
MIN_CONTEXT = 65536
MAX_FILES, MAX_FILE_BYTES = 100, 10 * 2**20  # what `opencode run -f` accepts
# Command lines that contain any of these are refused, even with --auto (the rules in ~/CLAUDE.md): sudo
# would hang on its password prompt, and the rest could cut the network you reach this box over. They
# match anywhere in a command, so wrappers (env, bash -c, absolute paths) are caught and so is
# `grep nmcli notes`. Guard rails against mistakes, not a sandbox.
NEVER = ("sudo", "tailscale up", "tailscale down", "tailscale set", "tailscale logout", "tailscale funnel",
         "tailscale serve", "nmcli", "spark-vpn", "globalprotect")
# Approvals, as in Claude Code (opencode's own default allows everything); --auto accepts them.
ASK = ("edit", "shell", "external_directory", "webfetch")


def binary():
    path = shutil.which("opencode") or str(Path.home() / ".opencode" / "bin" / "opencode")
    if not os.access(path, os.X_OK):
        raise SystemExit("opencode is not installed; install the version sewshi chat is checked on with:\n"
                         f"  curl -fsSL https://opencode.ai/v2/install | bash -s -- --version {VERIFIED}")
    return path


def locked():
    """Settings no repo may change, so they go in OPENCODE_CONFIG_CONTENT as well as the config file."""
    return {
        # Nothing but sewshi: no probes for local vLLM/Ollama/LM Studio servers, no keyless web search,
        # no keep-alive requests, no self-update.
        "plugins": ["-opencode.provider.vllm", "-opencode.provider.ollama", "-opencode.provider.lmstudio"],
        "websearch": False,
        "warming": False,
        "update": "disable",
        "permissions": [*({"action": action, "resource": "*", "effect": "ask"} for action in ASK),
                        # Code mode's `execute` tool can fetch any URL without asking.
                        {"action": "execute", "resource": "*", "effect": "deny"}],
    }


def config(registry, base_url=LOCAL_URL):
    """CHAT_DIR/opencode.json: the agent config `sewshi client-config opencode` prints, on loopback, with
    sewshi's policies (they hold against any repo's config) and the lock-down settings."""
    cfg = clients.opencode_config(registry, base_url)
    cfg["policies"] += [
        *({"action": "tool.use", "resource": f"shell:*{cmd}*", "effect": "deny"} for cmd in NEVER),
        # No MCP servers or opencode plugins, whichever config adds them (a plugin is code run in opencode).
        {"action": "integration.use", "resource": "mcp:*", "effect": "deny"},
        {"action": "integration.use", "resource": "plugin:*", "effect": "deny"},
    ]
    cfg.update(locked())
    # opencode reads AGENTS.md; projects on this box keep their notes in CLAUDE.md.
    cfg["instructions"] = ["CLAUDE.md", "~/CLAUDE.md"]
    return cfg


def content(registry, model, level, base_url=LOCAL_URL, extra=()):
    """OPENCODE_CONFIG_CONTENT, which outranks every opencode.json in the project: this launch's model, the
    provider pinned down to each model's endpoint (a model's own settings outrank its provider's), the
    experimental (`agents: false`) models this launch may use (`extra`), and the lock-down settings."""
    spark = clients.opencode_config(registry, base_url)["providers"]["spark"]
    spark["models"].update({m.alias: clients.opencode_model(m) for m in extra})
    for entry in spark["models"].values():
        entry["settings"] = dict(spark["settings"])
    return {"model": spec(model, level), "providers": {"spark": spark}, **locked()}


def write(path, text):
    """Replace a file atomically, and only when its content changes (an open TUI reloads on change)."""
    if path.exists() and path.read_text() == text:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, staged = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.replace(staged, path)


def state_file():
    return Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state") / "opencode" / "model.json"


def remembered(model):
    """The thinking level opencode remembers for a model (picked with ctrl+t), if the model has it."""
    try:
        level = json.loads(state_file().read_text()).get("variant", {}).get(f"spark/{model.alias}")
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(level, str):
        return None
    level = "high" if level == "default" else level
    return level if level in model.thinking else None


def remember(alias, level):
    """Make opencode's own state agree with this launch: the model first among the recent ones and,
    when a level was asked for, that level. Other keys stay as opencode wrote them. (opencode locks
    the file while it writes; a ctrl+t in another open chat at the same instant can be lost.)"""
    path = state_file()
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError):
        doc = {}
    if not isinstance(doc, dict):
        return  # a format this code does not know: leave opencode's file alone
    entry = {"providerID": "spark", "modelID": alias}
    recent = doc.get("recent") if isinstance(doc.get("recent"), list) else []
    doc["recent"] = [entry, *[r for r in recent if not (isinstance(r, dict) and
                                                        (r.get("providerID"), r.get("modelID")) == ("spark", alias))]][:10]
    if level:
        variants = doc.get("variant") if isinstance(doc.get("variant"), dict) else {}
        variants[f"spark/{alias}"] = "default" if level == "high" else level
        doc["variant"] = variants
    write(path, json.dumps(doc))


def choose(registry, name, effort):
    """(model, level) for this launch. No name, or `current`: the loaded model if it can hold an agent
    session, else the default. A variant (`coder-instant`) pins its level."""
    if name in (None, CURRENT):
        loaded = [a for a in api.running() if a in registry.models]
        fits = [a for a in loaded if registry.models[a].max_model_len >= MIN_CONTEXT]
        if loaded and not fits:
            print(f"{loaded[0]} cannot hold an agent session; switching to {registry.default}", file=sys.stderr)
        model, fixed = registry.models[(fits or [registry.default])[0]], None
    else:
        model, fixed = api.lookup(registry, name)
        if fixed and effort:
            raise SystemExit(f"{name} has a fixed level; use `sewshi chat {model.alias} -e {effort}` instead")
    if model.max_model_len < MIN_CONTEXT:
        raise SystemExit(f"{model.alias}'s {model.max_model_len // 1024}K context cannot hold an agent session "
                         "(opencode's prompt, tools and instructions take ~17K tokens). Chat with it in Open WebUI, "
                         f"or `sewshi api {model.alias} --send`.")
    return model, fixed or api.resolve_level(model, effort)


def spec(model, level):
    """opencode's name for a model at a level: spark/coder#low (High is the model's default: no suffix)."""
    return f"spark/{model.alias}" + (f"#{level}" if level and level != "high" else "")


def environment(registry, model, level, extra=()):
    env = {k: v for k, v in os.environ.items() if k not in ("OPENCODE_CONFIG", "OTEL_EXPORTER_OTLP_ENDPOINT")}
    env.update(OPENCODE_CONFIG_DIR=str(CHAT_DIR), OPENCODE_DISABLE_AUTOUPDATE="1", OPENCODE_DISABLE_MODELS_FETCH="1",
               OPENCODE_CONFIG_CONTENT=json.dumps(content(registry, model, level, extra=extra)))
    if registry.require_api_key:
        env["SEWSHI_API_KEY"] = api_key()
    return env


def validate(opencode, env):
    """Once per opencode version and config: it must list only spark/* models. A provider opencode
    cannot parse is dropped without an error, and its hosted models would quietly take over."""
    version = subprocess.run([opencode, "--version"], capture_output=True, text=True, env=env).stdout.strip()
    if VERIFIED not in version:
        print(f"note: sewshi chat's lock-down was checked on opencode {VERIFIED}, not {version}; "
              "re-run `uv run pytest tests/test_opencode.py` in the sewshi checkout", file=sys.stderr)
    stamp = hashlib.sha256(f"{version}\n{env['OPENCODE_CONFIG_CONTENT']}\n"
                           f"{(CHAT_DIR / 'opencode.json').read_text()}".encode()).hexdigest()
    marker = CHAT_DIR / ".validated"
    seen = marker.read_text().split() if marker.exists() else []
    if stamp in seen:
        return version
    out = subprocess.run([opencode, "models", "--standalone"], capture_output=True, text=True, env=env,
                         cwd=CHAT_DIR, timeout=120)
    listed = [line.split()[0] for line in out.stdout.splitlines() if line.strip()]
    if out.returncode or not listed or any(not name.startswith("spark/") for name in listed):
        raise SystemExit(f"{version} did not load sewshi's config ({out.returncode}; listed {listed[:6]}). "
                         f"Check {CHAT_DIR / 'opencode.json'} with: OPENCODE_CONFIG_DIR={CHAT_DIR} "
                         f"{opencode} models --standalone --print-logs")
    marker.write_text("\n".join([*seen[-49:], stamp]) + "\n")
    return version


def files(paths):
    """Absolute paths for `opencode run -f` (it resolves them against the session directory). A `~` the
    shell left alone (`--file=~/x`, which tab completion offers) is expanded here; `~nobody/x` stays as
    typed, a relative path, as the shell would leave it."""
    if len(paths) > MAX_FILES:
        raise SystemExit(f"at most {MAX_FILES} files")
    resolved = []
    for name in paths:
        path = Path(os.path.expanduser(name)).resolve()
        if not path.is_file():  # a FIFO such as <(...) would block opencode forever
            raise SystemExit(f"{name}: not a regular file")
        if path.stat().st_size > MAX_FILE_BYTES:
            raise SystemExit(f"{name}: larger than 10 MiB")
        resolved.append(str(path))
    return resolved


def command(opencode, args, model, level, directory):
    """The opencode argv: the full-screen TUI, or `run` for a one-shot prompt. `args.file` holds
    paths that files() already checked and made absolute."""
    if args.oneshot:
        cmd = [opencode, "run", "--standalone"]
        if not (args.continue_ or args.resume) or args.model:  # a resumed session keeps its own model
            cmd += ["-m", spec(model, level)]
        for path in args.file:
            cmd += ["-f", path]
        cmd += ["--format", "json"] if args.json else (["--thinking"] if sys.stdout.isatty() else [])
    else:
        cmd = [opencode, "--standalone"]
    cmd += ["--auto"] if args.auto else []
    cmd += ["-c"] if args.continue_ else ["-s", args.resume] if args.resume else []
    return cmd if args.oneshot else [*cmd, str(directory)]


def piped_input():
    """Text piped into sewshi chat, read to its end. An open stdin that never ends (ssh without -t) would
    wait forever, as `opencode run` itself does, so say what is happening if nothing arrives at once."""
    if sys.stdin is None or sys.stdin.isatty():
        return None
    if not select.select([sys.stdin], [], [], 1.0)[0]:
        print("sewshi chat: reading piped input until it ends (ctrl+d; over SSH use ssh -t, "
              "or add </dev/null when nothing is piped)", file=sys.stderr, flush=True)
    return sys.stdin.read()


def prompt_on_stdin(text):
    """Hand the prompt to opencode as its stdin: an in-memory file, so nothing of ours stays alive."""
    fd = os.memfd_create("sewshi-prompt")
    os.write(fd, text.encode())
    os.lseek(fd, 0, os.SEEK_SET)
    if fd != 0:  # fd 0 was closed at start-up, so the memfd already is fd 0
        os.dup2(fd, 0)
        os.close(fd)


def launch(registry, args):
    if args.file and args.prompt is None:
        raise SystemExit("-f attaches files to a -p prompt; in the chat itself, type @ and a path")
    args.file = files(args.file)  # before anything can swap a model in
    resuming = bool(args.continue_ or args.resume)
    if resuming and args.effort and not args.model:
        raise SystemExit("a resumed session keeps its model and level; name a model to change them, "
                         "or switch inside with /models and ctrl+t")
    piped = piped_input()
    args.oneshot = args.prompt is not None or bool(piped and piped.strip())
    if args.json and not args.oneshot:
        raise SystemExit("--json needs a one-shot prompt (-p)")
    if not args.oneshot and not (sys.stdin is not None and sys.stdin.isatty() and sys.stdout.isatty()):
        raise SystemExit("the chat needs a terminal (over SSH: ssh -t); for one answer use -p")
    if not args.oneshot and resuming and args.model:
        raise SystemExit("a resumed chat keeps its model; switch inside with /models and ctrl+t")
    directory = Path(os.path.expanduser(args.cd or os.getcwd())).resolve()  # --cd=~/x: no shell expands that ~
    if not directory.is_dir():
        raise SystemExit(f"{args.cd}: not a directory")
    opencode = binary()
    if http("GET", LOCAL_URL.removesuffix("/v1") + "/health", timeout=10)[0] != 200:
        raise SystemExit("llama-swap is not running; start it with `sewshi up`")

    model, level = choose(registry, args.model, args.effort)
    own = resuming and not args.model  # the session's own model: not known here, so offer them all
    extra = [m for m in registry.models.values() if not m.agents and m.max_model_len >= MIN_CONTEXT
             and (own or m is model)]
    if not own and model.alias not in api.running():
        api.use(model.alias, out=sys.stderr)  # a progress line here, not loading text inside the chat
    env = environment(registry, model, level, extra)
    write(CHAT_DIR / "opencode.json", json.dumps(config(registry), indent=2) + "\n")
    if not (CHAT_DIR / "cli.json").exists():  # the TUI's own settings; after this its settings dialog owns them
        write(CHAT_DIR / "cli.json", json.dumps({"session": {"thinking": "show"}}, indent=2) + "\n")
    if not args.oneshot and not resuming:
        remember(model.alias, level)
    version = validate(opencode, env)
    where = str(directory).replace(str(Path.home()), "~", 1)
    if own:
        what = f"continuing {'session ' + args.resume if args.resume else 'the last session here'} on its own model"
    else:
        shown = level or (None if args.oneshot else remembered(model)) or "high"
        what = (f"{model.title} · thinking {LEVELS[shown]}"
                + (" (experimental: not in the agent configs)" if not model.agents else ""))
    print(f"sewshi chat · {what} · {where} · {version}", file=sys.stderr)

    cmd = command(opencode, args, model, level, directory)
    if args.oneshot:
        prompt_on_stdin("\n".join(part for part in (args.prompt, piped) if part))
    os.chdir(directory)
    env["PWD"] = str(directory)  # `opencode run` takes the project from $PWD, the TUI from the cwd
    os.execve(opencode, cmd, env)
