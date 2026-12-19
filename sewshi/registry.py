"""The model registry (config/models.yaml) and the paths sewshi owns."""

from dataclasses import dataclass, field
import json
from pathlib import Path
import os
import re

import yaml

REPO = Path(__file__).resolve().parent.parent
REGISTRY = REPO / "config" / "models.yaml"
TEMPLATES = REPO / "deploy" / "templates"

HOME = Path.home()
CONFIG = HOME / ".config" / "sewshi"
ENV_FILE = CONFIG / "sewshi.env"
GENERATED = CONFIG / "generated"
UNIT_DIR = HOME / ".config" / "systemd" / "user"
BIN = HOME / ".local" / "share" / "sewshi" / "bin"
JIT = HOME / ".cache" / "sewshi" / "jit"
HF_CACHE = Path(os.environ.get("HF_HOME", HOME / ".cache" / "huggingface"))

LISTEN = "127.0.0.1:9292"
LOCAL_URL = f"http://{LISTEN}/v1"
WEBUI_PORT = 3000
START_PORT = 18000
CURRENT = "current"  # llama-swap selector: whatever model is loaded, so background calls never swap

SHA = re.compile(r"^[0-9a-f]{40}$")
PINNED_IMAGE = re.compile(r"^[\w./-]+:[\w.-]+@sha256:[0-9a-f]{64}$")
CAPABILITIES = {"tools", "reasoning", "vision"}
# Thinking levels, lowest first; `high` is always the model's own default and sends nothing.
LEVELS = {"instant": "Off", "low": "Low", "medium": "Medium", "high": "High", "max": "Max"}


@dataclass(frozen=True)
class Model:
    alias: str
    name: str
    repo: str
    revision: str
    image: str
    gpu_memory_utilization: float
    max_model_len: int
    max_output: int = 0  # chat models: the output limit clients are given
    kind: str = "chat"  # chat (`models:`, one at a time) or embedding (`embedding_models:`, always beside)
    dimensions: int | None = None  # embedding models: the length of each vector
    query_prefix: str = ""  # embedding models: what a search query starts with (documents go in as they are)
    kv_cache_gib: float | None = None  # fixed KV cache: deterministic memory, skips GB10 profiling bugs
    description: str = ""
    capabilities: tuple[str, ...] = ()
    tool_parser: str | None = None
    reasoning_parser: str | None = None
    speculative: dict | None = None
    args: tuple[str, ...] = ()
    env: dict = field(default_factory=dict)
    thinking: dict = field(default_factory=dict)  # level -> request parameters (see LEVELS)
    variants: dict = field(default_factory=dict)  # agent-facing name -> that level's parameters
    variant_levels: dict = field(default_factory=dict)  # agent-facing name -> level
    ttl: int = 0
    trust_remote_code: bool = False
    glimmer_15_patch: bool = False  # temporary vLLM 0.35.0 ModelOpt loader backport
    chat_template: str | None = None  # a file in deploy/templates, overriding the repo's template
    agents: bool = True  # offered to coding agents (opencode, Codex, Claude Code)
    exclude: tuple[str, ...] = ()  # download ignore patterns, e.g. original/*

    @property
    def drafter(self):
        """(repo, revision) of a separate draft model, if the recipe uses one."""
        spec = self.speculative or {}
        return (spec["model"], spec.get("revision")) if "model" in spec else None

    @property
    def container(self):
        return f"sewshi-{self.alias}"

    @property
    def shorter_vectors(self):
        """Whether requests may ask for fewer `dimensions`: vLLM allows it only when --hf-overrides sets
        is_matryoshka (any length from 1) or matryoshka_dimensions (those lengths). True, a list or False."""
        found = flag_values(self.args, "--hf-overrides")
        try:
            overrides = json.loads(found[-1]) if found else {}  # the last one wins, as in argparse
        except ValueError:
            return False  # validate() reports it
        if not isinstance(overrides, dict):
            return False
        return overrides.get("matryoshka_dimensions") or bool(overrides.get("is_matryoshka"))

    @property
    def title(self):
        """How menus show the model: the alias first, since every client goes by it."""
        return f"{self.alias} · {self.name}"


@dataclass(frozen=True)
class Registry:
    default: str
    llama_swap: dict
    images: dict
    models: dict  # the chat models: one runs at a time
    require_api_key: bool = True
    embedding_models: dict = field(default_factory=dict)  # loaded beside whichever chat model runs

    @property
    def llama_swap_bin(self):
        return BIN / f"llama-swap-{self.llama_swap['version']}" / "llama-swap"

    @property
    def served(self):
        """Every model llama-swap runs: the chat models, then the embedding models."""
        return {**self.models, **self.embedding_models}

    def model(self, alias):
        try:
            return self.served[alias]
        except KeyError:
            raise SystemExit(f"Unknown model {alias!r}; known: {', '.join(self.served)}") from None

    def aliases(self):
        """Every name a client can request: chat models, their no-reload variants, embedding models
        and `current`."""
        return ([name for m in self.models.values() for name in (m.alias, *m.variants)]
                + list(self.embedding_models) + [CURRENT])


# Fields only a chat model has: an embedding model answers /v1/embeddings and nothing else.
CHAT_ONLY = ("max_output", "capabilities", "tool_parser", "reasoning_parser", "speculative", "thinking",
             "variants", "chat_template", "agents")
EMBEDDING_ONLY = ("dimensions", "query_prefix")
# vLLM flags that only mean something when generating text.
GENERATION_ONLY = {"--enable-auto-tool-choice", "--tool-call-parser", "--reasoning-parser",
                   "--override-generation-config", "--async-scheduling", "--generation-config"}
EMBEDDING_BUDGET = 0.20  # the embedding models' startup gates together, as a share of MemTotal


def arguments(args):
    """vLLM's argv from the registry's list: a YAML mapping or list (`{is_matryoshka: true}`) becomes the
    JSON vLLM parses, not Python's repr of it."""
    return tuple(json.dumps(a, separators=(",", ":")) if isinstance(a, (dict, list)) else str(a) for a in args)


# vLLM flags whose value is a JSON object; anything else makes the container exit at start.
JSON_FLAGS = {"--hf-overrides", "--limit-mm-per-prompt", "--override-generation-config", "--pooler-config",
              "--mm-processor-kwargs", "--default-chat-template-kwargs", "--reasoning-effort-map"}


def flag_values(args, flag):
    """Every value `args` gives `flag`, in either spelling vLLM accepts: `--flag value` or `--flag=value`."""
    values = []
    for i, arg in enumerate(args):
        if arg == flag and i + 1 < len(args):
            values.append(args[i + 1])
        elif arg.startswith(flag + "="):
            values.append(arg[len(flag) + 1:])
    return values


def load(path=REGISTRY):
    raw = yaml.safe_load(Path(path).read_text())
    models, embedding_models, problems = {}, {}, []
    for alias, entry in raw["models"].items():
        entry = dict(entry)
        if misplaced := [key for key in EMBEDDING_ONLY + ("kind",) if key in entry]:
            problems.append(f"model {alias}: {', '.join(misplaced)} belong to embedding_models entries")
            continue
        entry["args"] = arguments(entry.get("args", ()))
        entry["capabilities"] = tuple(entry.get("capabilities", ()))
        entry["exclude"] = tuple(entry.get("exclude", ()))
        # Variants name a thinking level; resolve them to its parameters once, here.
        entry["variant_levels"] = dict(entry.pop("variants", {}))
        rank = {level: i for i, level in enumerate(LEVELS)}  # lowest first; unknown ones fail validation
        thinking = entry["thinking"] = dict(sorted(entry.get("thinking", {}).items(), key=lambda kv: rank.get(kv[0], -1)))
        entry["variants"] = {name: thinking.get(level, {}) if isinstance(level, str) else {}
                             for name, level in entry["variant_levels"].items()}
        models[alias] = Model(alias=alias, **entry)
    for alias, entry in (raw.get("embedding_models") or {}).items():
        entry = dict(entry)
        if misplaced := [key for key in CHAT_ONLY + ("kind",) if key in entry]:
            problems.append(f"embedding model {alias}: {', '.join(misplaced)} only apply to chat models")
            continue
        entry["args"] = arguments(entry.get("args", ()))
        entry["exclude"] = tuple(entry.get("exclude", ()))
        embedding_models[alias] = Model(alias=alias, kind="embedding", agents=False, **entry)
    if problems:
        raise SystemExit("Invalid registry:\n  " + "\n  ".join(problems))
    registry = Registry(raw["default"], raw["llama_swap"], raw["images"], models,
                        bool(raw.get("require_api_key", True)), embedding_models)
    validate(registry)
    return registry


def validate(registry):
    """Fail early on anything that would make a pin float or a budget overrun."""
    problems = []
    if registry.default not in registry.models:
        problems.append(f"default {registry.default!r} is not a model")
    for key, ref in registry.images.items():
        if not PINNED_IMAGE.match(ref) or ref.split("@")[0].endswith((":latest", ":nightly")):
            problems.append(f"image {key} must be a release tag@sha256 digest: {ref}")
    names = {CURRENT}  # llama-swap's selector
    # Both sections in full: `served` merges them, so a clashing alias would hide one of the two.
    for m in [*registry.models.values(), *registry.embedding_models.values()]:
        where = f"{'embedding model' if m.kind == 'embedding' else 'model'} {m.alias}"
        if not SHA.match(m.revision):
            problems.append(f"{where}: revision must be a full 40-char sha")
        # Offline mode would otherwise resolve refs/main, which can be a stale snapshot.
        if m.drafter and not SHA.match(str(m.drafter[1])):
            problems.append(f"{where}: pin the drafter with a full-sha revision inside speculative")
        if m.chat_template and not (TEMPLATES / m.chat_template).is_file():
            problems.append(f"{where}: no template deploy/templates/{m.chat_template}")
        if m.image not in registry.images:
            problems.append(f"{where}: unknown image {m.image!r}")
        if m.glimmer_15_patch and (m.image != "vllm-0.35.0" or m.repo != "meta-models/Muse-Glimmer-1.5-30B-NVFP4"):
            problems.append(f"{where}: glimmer_15_patch requires Muse Glimmer 1.5 NVFP4 on vllm-0.35.0")
        if not 0 < m.gpu_memory_utilization <= 0.75:
            problems.append(f"{where}: gpu_memory_utilization must be in (0, 0.75]")
        if m.tool_parser == "hermes" or m.tool_parser == "qwen3_xml":
            problems.append(f"{where}: use qwen3_coder, never {m.tool_parser}")
        if m.thinking:
            if set(m.thinking) - set(LEVELS):
                problems.append(f"{where}: unknown thinking levels {sorted(set(m.thinking) - set(LEVELS))}")
            if m.thinking.get("high") != {}:
                problems.append(f"{where}: thinking needs `high: {{}}`, the model's own default")
            if any(not params for level, params in m.thinking.items() if level != "high"):
                problems.append(f"{where}: every thinking level except high must set parameters")
        elif "reasoning" in m.capabilities:
            problems.append(f"{where}: a reasoning model needs `thinking` levels")
        for name, level in m.variant_levels.items():
            if not isinstance(level, str) or level not in m.thinking or level == "high":
                problems.append(f"{where}: variant {name} must name a thinking level other than high")
        if set(m.capabilities) - CAPABILITIES:
            problems.append(f"{where}: unknown capabilities {set(m.capabilities) - CAPABILITIES}")
        if "tools" in m.capabilities and not m.tool_parser:
            problems.append(f"{where}: tools need a tool_parser")
        if m.kind == "chat" and m.max_output <= 0:
            problems.append(f"{where}: max_output must be a positive token count")
        if m.kind == "embedding":
            if not isinstance(m.dimensions, int) or m.dimensions <= 0:
                problems.append(f"{where}: dimensions must be the vector length, a positive integer")
            if not isinstance(m.query_prefix, str):
                problems.append(f"{where}: query_prefix must be a string")
            if generation := GENERATION_ONLY & {a.split("=")[0] for a in m.args}:
                problems.append(f"{where}: {sorted(generation)} only apply to chat models")
        managed = {"--gpu-memory-utilization", "--max-model-len", "--speculative-config", "--kv-cache-memory-bytes",
                   "--host", "--port", "--served-model-name", "--revision", "--api-key",
                   "--chat-template", "--trust-remote-code", "--runner", "--convert"}
        if clash := managed & {a.split("=")[0] for a in m.args}:
            problems.append(f"{where}: set {sorted(clash)} through registry fields, not args")
        for flag in sorted(JSON_FLAGS):
            for value in flag_values(m.args, flag):
                try:
                    parsed = json.loads(value)
                except ValueError:
                    parsed = None
                if not isinstance(parsed, dict):
                    problems.append(f"{where}: {flag} takes a JSON object, got {value!r}")
                elif flag == "--override-generation-config":
                    # vLLM applies it to every request, as min(max_tokens, cap): a server-wide ceiling
                    cap = parsed.get("max_new_tokens")
                    if cap is not None and cap != m.max_output:
                        problems.append(f"{where}: max_new_tokens {cap} caps every request; make it max_output ({m.max_output})")
        for name in (m.alias, *m.variants):
            if name in names:
                problems.append(f"{where}: name {name!r} is used twice")
            names.add(name)
    # Embedding models stay loaded beside every chat model, so their startup gates add up with each
    # chat model's: keep them small (the measured footprints are in docs/validation.md).
    if (beside := sum(m.gpu_memory_utilization for m in registry.embedding_models.values())) > EMBEDDING_BUDGET:
        problems.append(f"embedding models: gpu_memory_utilization adds up to {beside:.2f}, over {EMBEDDING_BUDGET}")
    if problems:
        raise SystemExit("Invalid registry:\n  " + "\n  ".join(problems))
