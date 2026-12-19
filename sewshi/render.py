"""Render the registry into llama-swap's config, the systemd unit and the Open WebUI compose file."""

import hashlib
import json
import os
import shlex
from string import Template

import yaml

from .registry import (CURRENT, ENV_FILE, GENERATED, HF_CACHE, JIT, LISTEN, LOCAL_URL,
                       REPO, START_PORT, TEMPLATES, UNIT_DIR, WEBUI_PORT)
from .system import run, tailnet_hostname

DEPLOY = REPO / "deploy"
GLIMMER_15 = DEPLOY / "glimmer-1.5"
LLAMA_SWAP_CONFIG = GENERATED / "llama-swap.yaml"
COMPOSE = GENERATED / "compose.yaml"
REDIRECT = GENERATED / "redirect"
UNIT = UNIT_DIR / "sewshi-llama-swap.service"
SERVE_UNIT = UNIT_DIR / "sewshi-serve.service"
APPLIED = GENERATED / ".applied"  # fingerprint of what the running llama-swap was started with
STOP_SECONDS = 30  # vLLM exits in seconds; a swap waits for this at worst
BESIDE = "chat_beside_embeddings"  # the matrix set that keeps the embedding models next to every chat model
# Requests one model may hold (queued plus in flight) before llama-swap answers 429. Its default is 10,
# and Open WebUI never retries: files dropped into a chat upload in parallel, each sending 2 requests at a
# time, and requests waiting for a cold start count too. vLLM queues the work itself.
EMBEDDING_CONCURRENCY = 256


def image_tag(ref):
    return ref.split("@")[0].rsplit(":", 1)[1]


def jit_dirs(registry, model):
    root = JIT / image_tag(registry.images[model.image])
    return {name: root / name for name in ("vllm", "flashinfer", "triton", "modules")}


def docker_run(registry, model):
    """The argv llama-swap runs to start one vLLM container (it runs it without a shell)."""
    jit = jit_dirs(registry, model)
    argv = [
        "docker", "run", "--rm", "--init", "--pull", "never",
        "--name", model.container, "--label", "sewshi.managed=1",
        "--device", "nvidia.com/gpu=all", "--ipc", "host",
        "--ulimit", "memlock=-1", "--ulimit", "stack=67108864",
        "--oom-score-adj", "800", "--log-opt", "max-size=20m",
        # vLLM listens on all interfaces inside the container; the host side is loopback only.
        "-p", "127.0.0.1:${PORT}:8000",
        # Only the hub store: the cache root also holds the user's HF token.
        "-v", f"{HF_CACHE / 'hub'}:/root/.cache/huggingface/hub:ro",
        "-v", f"{jit['vllm']}:/root/.cache/vllm",
        "-v", f"{jit['flashinfer']}:/root/.cache/flashinfer",
        "-v", f"{jit['triton']}:/root/.triton",
        "-e", "HF_HUB_OFFLINE=1",
    ]
    if model.trust_remote_code:
        argv += ["-v", f"{jit['modules']}:/root/.cache/hf_modules",
                 "-e", "HF_MODULES_CACHE=/root/.cache/hf_modules"]
    if model.chat_template:
        argv += ["-v", f"{TEMPLATES}:/templates:ro"]
    if model.glimmer_15_patch:
        argv += ["-v", f"{GLIMMER_15}:/glimmer-1.5:ro", "--entrypoint", "/glimmer-1.5/serve.sh"]
    for key, value in model.env.items():
        argv += ["-e", f"{key}={value}"]
    # The image's entrypoint is `vllm serve`, so the model is the first argument.
    argv += [
        registry.images[model.image], model.repo, "--revision", model.revision,
        "--served-model-name", model.alias, "--host", "0.0.0.0", "--port", "8000",
        "--gpu-memory-utilization", str(model.gpu_memory_utilization),
        "--max-model-len", str(model.max_model_len),
    ]
    if model.kind == "embedding":
        # A Qwen3ForCausalLM checkpoint that vLLM would otherwise serve for chat: pool it into vectors.
        argv += ["--runner", "pooling", "--convert", "embed"]
    if model.kv_cache_gib:
        argv += ["--kv-cache-memory-bytes", str(int(model.kv_cache_gib * 1024**3))]
    if model.tool_parser:
        argv += ["--enable-auto-tool-choice", "--tool-call-parser", model.tool_parser]
    if model.reasoning_parser:
        argv += ["--reasoning-parser", model.reasoning_parser]
    if model.speculative:
        argv += ["--speculative-config", json.dumps(model.speculative, separators=(",", ":"))]
    if model.chat_template:
        argv += ["--chat-template", f"/templates/{model.chat_template}"]
    if model.trust_remote_code:
        argv.append("--trust-remote-code")
    return argv + list(model.args)


def llama_swap_config(registry, *, chat_url=None):
    if chat_url is None:
        chat_url = f"https://{tailnet_hostname()}"
    models = {}
    for m in registry.served.values():
        entry = {
            "name": m.title,
            "description": m.description,
            "cmd": shlex.join(docker_run(registry, m)),
            "cmdStop": f"docker stop -t {STOP_SECONDS} {m.container}",
            "proxy": "http://127.0.0.1:${PORT}",
            # Variants and `current` arrive under other names; vLLM knows only the alias.
            "useModelName": m.alias,
            "checkEndpoint": "/health",
            "ttl": m.ttl,
            # TTL and manual unloads SIGKILL `docker run` after this, which would orphan the container.
            "unloadTimeout": STOP_SECONDS + 15,
        }
        if m.kind == "embedding":
            entry.update({
                # Listed in /v1/models like OpenAI's own embedding models, so the dashboard shows it and
                # can load or unload it; Open WebUI keeps it out of its chat menu (sewshi/webui.py).
                "concurrencyLimit": EMBEDDING_CONCURRENCY,
                # No `out`: llama-swap has no embedding flag, and disableAuto stops it from reading vLLM's
                # /v1/models and calling the model text -> text once it runs.
                "capabilities": {"in": ["text"], "context": m.max_model_len, "disableAuto": True},
                "metadata": {"repo": m.repo, "kind": "embedding", "dimensions": m.dimensions},
            })
            models[m.alias] = entry
            continue
        entry.update({
            "capabilities": {
                "in": ["text", "image"] if "vision" in m.capabilities else ["text"],
                "out": ["text"],
                "tools": "tools" in m.capabilities,
                "context": m.max_model_len,
            },
            "metadata": {"repo": m.repo, "max_output": m.max_output,
                         "reasoning": "reasoning" in m.capabilities},
        })
        if m.variants:
            # Unlisted aliases on the same process: requestable by name (agents), never a reload,
            # and kept out of Open WebUI's menu, which has a Thinking slider instead.
            entry["filters"] = {"setParamsByID": dict(m.variants)}
        models[m.alias] = entry
    # Background tasks (titles, small agents) ask for "current": the first loaded target wins,
    # so they never trigger a swap. The default model comes first; variants answer fastest.
    targets = [next(iter(m.variants), m.alias)
               for m in sorted(registry.models.values(), key=lambda m: m.alias != registry.default)]
    selectors = {CURRENT: {
        "strategy": "warm",
        "targets": targets,
        "name": "current · whatever is loaded (fastest)",
        "description": "The loaded model in its fastest mode (thinking off where possible, otherwise low effort), "
                       "so it never causes a swap. Background tasks use it.",
    }}
    config = {
        "healthCheckTimeout": 1200,
        "logLevel": "info",
        "logToStdout": "proxy,upstream",
        "startPort": START_PORT,
        "sendLoadingState": True,
        "globalTTL": 0,
        # Browsers may read responses only from sewshi's own pages, so a site open on the laptop
        # cannot read prompts, logs or captures (llama-swap strips upstream CORS headers).
        "security": {"cors": {"allowedOrigins": [f"{chat_url}:8443", chat_url, f"http://{LISTEN}"]}},
        "models": models,
        "selectors": selectors,
        # One at a time, in this order: the default model first, so chat is ready soonest.
        "hooks": {"on_startup": {"preload": [registry.default, *registry.embedding_models]}},
    }
    if registry.embedding_models:
        # The matrix router loads a model with the cheapest set that holds it and unloads what is outside
        # that set. This one set holds any one chat model (so they still swap) together with every
        # embedding model: no chat swap unloads them, and they never unload a chat model. A model in no
        # set would run alone and unload them; -validate does not catch that, tests/test_embeddings.py does.
        chat, embedding = " | ".join(registry.models), " & ".join(registry.embedding_models)
        config["routing"] = {"router": {"use": "matrix", "settings": {"matrix": {"sets": {
            BESIDE: f"({chat}) & {embedding}"}}}}}
    if registry.require_api_key:
        config["apiKeys"] = ["${env.SEWSHI_API_KEY}"]
    return config


def template(name, **values):
    return Template((DEPLOY / name).read_text()).substitute(values)


def rag_environment(registry):
    """Open WebUI's settings for documents and knowledge bases: embedded by sewshi's first embedding model
    through llama-swap, not by the small CPU model inside the container. Indented for compose.yaml."""
    if not registry.embedding_models:
        return ""
    model = next(iter(registry.embedding_models.values()))
    # YAML's own double-quoted form (JSON's \ud83d-style surrogate pairs are not valid YAML); $$ is compose's $.
    quoted = lambda text: yaml.safe_dump(text, default_style='"', width=float("inf")).strip().replace("$", "$$")
    lines = [
        "# Documents and knowledge bases: vectors from sewshi's embedding model (llama-swap on loopback).",
        "RAG_EMBEDDING_ENGINE: openai",
        f"RAG_EMBEDDING_MODEL: {quoted(model.alias)}",  # quoted: YAML would read an alias such as `on` as true
        # Without it the RAG base URL falls back to OPENAI_API_BASE_URL (unset: api.openai.com), and
        # document text would leave the box.
        f"RAG_OPENAI_API_BASE_URL: {LOCAL_URL}",
        "RAG_OPENAI_API_KEY: ${SEWSHI_API_KEY:?run sewshi init}",  # compose fills it from --env-file
        # Open WebUI never retries: a 429 from llama-swap (over EMBEDDING_CONCURRENCY) fails the upload.
        # Its default is one chunk per request, every request of a document at once.
        'RAG_EMBEDDING_BATCH_SIZE: "32"',
        'RAG_EMBEDDING_CONCURRENT_REQUESTS: "2"',
        # The model's instruction in front of search queries only (documents get none).
        f"RAG_EMBEDDING_QUERY_PREFIX: {quoted(model.query_prefix)}",
    ]
    return "".join(f"      {line}\n" for line in lines)


def files(registry):
    """Every generated file, keyed by its destination."""
    header = "# Generated by `sewshi render` from config/models.yaml; edit those, not this.\n"
    chat_url = f"https://{tailnet_hostname()}"
    config = llama_swap_config(registry, chat_url=chat_url)
    return {
        LLAMA_SWAP_CONFIG: header + yaml.safe_dump(config, sort_keys=False, width=10**6),
        UNIT: template("sewshi-llama-swap.service", BIN=registry.llama_swap_bin, CONFIG=LLAMA_SWAP_CONFIG,
                       LISTEN=LISTEN, ENV_FILE=ENV_FILE, REPO=REPO),
        SERVE_UNIT: template("sewshi-serve.service", REPO=REPO),
        COMPOSE: template("compose.yaml", IMAGE=registry.images["open-webui"], PORT=WEBUI_PORT,
                          CHAT_URL=chat_url, API=LOCAL_URL, TASK_MODEL=CURRENT, DEFAULT=registry.default,
                          RAG=rag_environment(registry)),
        REDIRECT / "index.html": template("redirect.html", URL=f"{chat_url}/"),
        REDIRECT / "ui" / "index.html": template("redirect.html", URL=f"{chat_url}:8443/ui/"),
    }


def write(registry):
    """Validate the new config first, then replace the live files atomically."""
    rendered = files(registry)
    GENERATED.mkdir(parents=True, exist_ok=True)
    staged = LLAMA_SWAP_CONFIG.with_name(LLAMA_SWAP_CONFIG.name + ".new")
    staged.write_text(rendered[LLAMA_SWAP_CONFIG])
    try:
        validate(registry, staged)
    finally:
        staged.unlink(missing_ok=True)
    for path, content in rendered.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".new")
        temporary.write_text(content)
        os.replace(temporary, path)
    # Create bind-mount sources as this user, or docker would create them root-owned.
    for m in registry.served.values():
        for d in jit_dirs(registry, m).values():
            d.mkdir(parents=True, exist_ok=True)
    return rendered


def fingerprint(rendered):
    """What the running llama-swap must match: config, unit, mounted files and the secrets' version."""
    digest = hashlib.sha256()
    for path in (LLAMA_SWAP_CONFIG, UNIT):
        digest.update(rendered[path].encode())
    # Changes to a template or loader take effect only when the container starts.
    templates = sorted(path for path in TEMPLATES.iterdir() if path.is_file())
    for path in [*templates, GLIMMER_15 / "serve.sh", GLIMMER_15 / "loader.patch"]:
        digest.update(path.name.encode() + path.read_bytes())
    digest.update(str(ENV_FILE.stat().st_mtime_ns).encode())  # a rotated key needs a restart
    return digest.hexdigest()


def validate(registry, config=LLAMA_SWAP_CONFIG):
    if not registry.llama_swap_bin.exists():
        raise SystemExit("llama-swap is not installed; run `sewshi download` first.")
    # -validate needs the key variable set; any value proves the reference resolves.
    result = run([str(registry.llama_swap_bin), "-config", str(config), "-validate"],
                 check=False, env={"SEWSHI_API_KEY": "validate-only", "PATH": "/usr/bin:/bin"})
    if result.returncode:
        raise SystemExit(f"llama-swap rejected the rendered config:\n{result.stdout}{result.stderr}")
