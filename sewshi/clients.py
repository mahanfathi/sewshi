"""Client configs for opencode, Codex and Claude Code. They name SEWSHI_API_KEY, never its value."""

import json

from .registry import CURRENT
from .system import tailnet_api_url

CLIENTS = ("opencode", "codex", "claude")


def agent_models(registry):
    """Models offered to coding agents; experimental ones (`agents: false`) stay in Open WebUI only."""
    return [m for m in registry.models.values() if m.agents]


def window(registry):
    """The smallest agent context, so switching models in a client never overflows a shorter one."""
    return min(m.max_model_len for m in agent_models(registry))


def opencode_model(m):
    """One model's opencode entry: its limits, and its thinking levels as variants."""
    return {
        "name": m.title,
        "capabilities": {
            "tools": "tools" in m.capabilities,
            "input": ["text", "image"] if "vision" in m.capabilities else ["text"],
            "output": ["text"],
            "reasoning": {"supported": "reasoning" in m.capabilities},
        },
        "limit": {"context": m.max_model_len, "output": m.max_output},
        # The thinking levels, cycled with ctrl+t or picked as spark/coder#low; none = the default (high).
        "variants": [{"id": level, "body": params} for level, params in m.thinking.items() if level != "high"],
    }


def opencode_config(registry, base_url):
    """The opencode v2 config as a dict (also the base of `sewshi chat`'s own config)."""
    models = {m.alias: opencode_model(m) for m in agent_models(registry)}
    smallest = min(agent_models(registry), key=lambda m: m.max_model_len)
    models[CURRENT] = {
        "name": "Whatever is loaded (no swap)",
        "capabilities": {"tools": True, "input": ["text"], "output": ["text"], "reasoning": {"supported": False}},
        "limit": {"context": smallest.max_model_len, "output": smallest.max_output},
    }
    config = {
        "$schema": "https://opencode.ai/config.json",
        "providers": {"spark": {
            "name": "Spark (sewshi)",
            "package": "@opencode/ai/providers/openai-compatible",
            "env": ["SEWSHI_API_KEY"],
            "compatibility": {"reasoningField": "reasoning"},
            # Above llama-swap's 1200 s load timeout, so a cold swap never times out.
            "settings": {"baseURL": base_url, "headerTimeout": 1500000, "chunkTimeout": 900000},
            "models": models,
        }},
        "model": f"spark/{registry.default}",
        "agents": {"title": {"model": f"spark/{CURRENT}"}},
        # Deny every other provider: a malformed provider would otherwise fall back to a hosted model.
        "policies": [
            {"action": "provider.use", "resource": "*", "effect": "deny"},
            {"action": "provider.use", "resource": "spark", "effect": "allow"},
        ],
        "share": "disabled",
    }
    return config


def opencode(registry, base_url):
    return json.dumps(opencode_config(registry, base_url), indent=2)


def codex(registry, base_url):
    return "\n".join([
        "# Thinking level: codex -c model_reasoning_effort=none|low|medium|high|xhigh. none turns thinking",
        "# off where supported. Both Glimmer models use low for none. Inkling-mini only thinks less.",
        "# Coder and ornith think fully unless none. For hard caps use opencode or Open WebUI.",
        f'model = "{registry.default}"',
        'model_provider = "spark"',
        f"model_context_window = {window(registry)}",
        "",
        "[model_providers.spark]",
        'name = "Spark (sewshi)"',
        f'base_url = "{base_url}"',
        'env_key = "SEWSHI_API_KEY"',
        'wire_api = "responses"',
    ])


def claude(registry, base_url):
    default = registry.models[registry.default]
    return "\n".join([
        "# Source this in the shell that runs `claude`, with SEWSHI_API_KEY already exported.",
        "# Thinking level: /effort low|medium|high|max (a hint to deep, muse, muse-15 and inkling-mini; coder and",
        "# ornith think fully). Thinking off: /model coder-instant (or deep-instant, ornith-instant).",
        f"export ANTHROPIC_BASE_URL={base_url.removesuffix('/v1')}",
        'export ANTHROPIC_AUTH_TOKEN="$SEWSHI_API_KEY"',
        f"export ANTHROPIC_MODEL={default.alias}",
        f"export ANTHROPIC_DEFAULT_OPUS_MODEL={default.alias}",
        f"export ANTHROPIC_DEFAULT_SONNET_MODEL={default.alias}",
        f"export ANTHROPIC_DEFAULT_HAIKU_MODEL={CURRENT}",
        # Claude Code assumes 200K for model names it does not know.
        f"export CLAUDE_CODE_MAX_CONTEXT_TOKENS={window(registry)}",
        "export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1",
    ])


def render(registry, client, base_url=None):
    return {"opencode": opencode, "codex": codex, "claude": claude}[client](registry, base_url or tailnet_api_url())
