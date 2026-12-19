import json
import re
import shlex

import pytest
import yaml

from sewshi import clients, render, webui
from sewshi.registry import CURRENT, LEVELS, REGISTRY, load


@pytest.fixture
def registry():
    return load()


def write_registry(tmp_path, mutate):
    raw = yaml.safe_load(REGISTRY.read_text())
    mutate(raw)
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def test_registry_pins_everything(registry):
    for m in registry.served.values():
        assert len(m.revision) == 40
        assert "@sha256:" in registry.images[m.image]
    assert registry.default in registry.models


@pytest.mark.parametrize("mutate, message", [
    (lambda r: r["models"]["coder"].update(revision="main"), "full 40-char sha"),
    (lambda r: r["models"]["coder"].update(gpu_memory_utilization=0.9), "(0, 0.75]"),
    (lambda r: r["models"]["coder"].update(tool_parser="hermes"), "never hermes"),
    (lambda r: r["images"].update({"vllm-0.31.0": "vllm/vllm-openai:latest"}), "tag@sha256"),
    (lambda r: r["models"]["coder"]["args"].extend(["--port", "9"]), "registry fields"),
    (lambda r: r["models"]["coder"].update(speculative={"method": "dspark", "model": "x/y"}), "full-sha revision inside"),
    (lambda r: r.update(default="nope"), "is not a model"),
    (lambda r: r["models"]["coder"]["args"].extend(["--override-generation-config", '{"max_new_tokens": 100}']),
     "caps every request"),
])
def test_registry_rejects_unsafe_entries(tmp_path, mutate, message):
    with pytest.raises(SystemExit, match=message.replace("(", r"\(").replace("]", r"\]").replace("[", r"\[")):
        load(write_registry(tmp_path, mutate))


def test_docker_run_is_loopback_and_pinned(registry):
    argv = render.docker_run(registry, registry.models["coder"])
    assert argv[argv.index("-p") + 1] == "127.0.0.1:${PORT}:8000"
    assert "HF_HUB_OFFLINE=1" in argv and "--pull" in argv
    assert any(a.endswith(":/root/.cache/huggingface/hub:ro") for a in argv)  # not the token
    assert not any(a.endswith(":/root/.cache/huggingface:ro") for a in argv)
    spec = json.loads(argv[argv.index("--speculative-config") + 1])
    assert spec["method"] == "mtp"
    assert argv[argv.index("--served-model-name") + 1] == "coder"
    assert "--api-key" not in argv


def test_llama_swap_config_round_trips_through_shell_quoting(registry):
    config = render.llama_swap_config(registry)
    cmd = config["models"]["coder"]["cmd"]
    # llama-swap splits cmd with POSIX shell rules and no shell; this must give back the argv.
    assert shlex.split(cmd) == render.docker_run(registry, registry.models["coder"])
    assert config.get("apiKeys") == (["${env.SEWSHI_API_KEY}"] if registry.require_api_key else None)
    assert "*" not in config["security"]["cors"]["allowedOrigins"]
    assert config["hooks"]["on_startup"]["preload"] == [registry.default, *registry.embedding_models]
    default = registry.models[registry.default]
    assert config["selectors"][CURRENT]["targets"][0] in (default.alias, *default.variants)
    assert list(config["selectors"]) == [CURRENT]  # variants are unlisted aliases, not menu entries
    for m in registry.models.values():
        assert config["models"][m.alias]["name"].startswith(f"{m.alias} · ")
        assert config["models"][m.alias].get("filters", {}).get("setParamsByID", {}) == m.variants


def test_generated_files_hold_no_secrets(registry, monkeypatch):
    monkeypatch.setenv("SEWSHI_API_KEY", "test-only-marker")
    for path, content in render.files(registry).items():
        assert "test-only-marker" not in content, path
    compose = yaml.safe_load(render.files(registry)[render.COMPOSE])
    env = compose["services"]["open-webui"]["environment"]
    assert env["HOST"] == "127.0.0.1" and env["OPENAI_API_KEYS"].startswith("${SEWSHI_API_KEY")
    assert env["TASK_MODEL_EXTERNAL"] == CURRENT
    assert env["WEBUI_AUTH"] == "false" and "WEBUI_ADMIN_PASSWORD" not in env


def test_serve_unit_runs_the_serve_script(registry):
    unit = render.files(registry)[render.SERVE_UNIT]
    assert "/scripts/serve.sh" in unit and "WantedBy=default.target" in unit


def test_unit_listens_on_loopback(registry):
    unit = render.files(registry)[render.UNIT]
    assert "-listen 127.0.0.1:9292" in unit and "0.0.0.0" not in unit


@pytest.mark.parametrize("client", clients.CLIENTS)
def test_client_configs_reference_the_key_by_name(registry, client):
    text = clients.render(registry, client)
    assert "SEWSHI_API_KEY" in text and "sk-sewshi" not in text
    assert "spark.example.com:8443" in text


def test_opencode_config_shape(registry):
    config = json.loads(clients.render(registry, "opencode"))
    spark = config["providers"]["spark"]
    assert config["model"] == f"spark/{registry.default}"
    assert config["agents"]["title"]["model"] == f"spark/{CURRENT}"
    for model in spark["models"].values():
        assert all(isinstance(v, int) for v in model["limit"].values())
        assert isinstance(model["capabilities"]["reasoning"], dict)
    assert spark["settings"]["headerTimeout"] > 1200 * 1000


def test_api_key_switch(tmp_path):
    on = load(write_registry(tmp_path, lambda r: r.update(require_api_key=True)))
    off = load(write_registry(tmp_path, lambda r: r.update(require_api_key=False)))
    assert render.llama_swap_config(on)["apiKeys"] == ["${env.SEWSHI_API_KEY}"]
    assert "apiKeys" not in render.llama_swap_config(off)


def test_experimental_models_stay_out_of_agent_configs(registry):
    hidden = [m.alias for m in registry.models.values() if not m.agents]
    opencode = json.loads(clients.render(registry, "opencode"))["providers"]["spark"]["models"]
    for alias in hidden:
        assert alias not in opencode
    window = min(m.max_model_len for m in registry.models.values() if m.agents)
    assert f"CLAUDE_CODE_MAX_CONTEXT_TOKENS={window}" in clients.render(registry, "claude")
    assert f"model_context_window = {window}" in clients.render(registry, "codex")


def test_thinking_levels_are_well_formed(registry):
    for m in registry.models.values():
        if "reasoning" in m.capabilities:
            assert m.thinking.get("high") == {}, m.alias
            assert list(m.thinking) == [level for level in LEVELS if level in m.thinking], m.alias
        for name, level in m.variant_levels.items():
            assert m.variants[name] == m.thinking[level]


@pytest.mark.parametrize("mutate, message", [
    (lambda r: r["models"]["coder"]["thinking"].pop("high"), "high: {}"),
    (lambda r: r["models"]["coder"]["thinking"].update(turbo={"x": 1}), "unknown thinking levels"),
    (lambda r: r["models"]["coder"]["thinking"].update(low={}), "must set parameters"),
    (lambda r: r["models"]["coder"].update(variants={"coder-fast": "max"}), "variant coder-fast"),
])
def test_registry_rejects_bad_thinking(tmp_path, mutate, message):
    with pytest.raises(SystemExit, match=message.replace("{", r"\{").replace("}", r"\}")):
        load(write_registry(tmp_path, mutate))


def test_webui_thinking_slider_follows_open_webui_rules(registry):
    key = re.compile(r"^[a-zA-Z][a-zA-Z0-9_-]*$")
    for m in registry.models.values():
        row = webui.model_row(m)
        assert row["id"] == m.alias and row["base_model_id"] is None and row["name"] == m.title
        control = row["params"]["model_controls"]["thinking"]
        assert control["display"] == "slider" and len(control["options"]) >= 2
        assert control["default"] in control["options"] and control["options"]["high"]["params"] == {}
        assert all(key.match(k) and o["label"].strip() for k, o in control["options"].items())
        assert {k: o["params"] for k, o in control["options"].items()} == m.thinking


def test_opencode_variants_are_the_thinking_levels(registry):
    models = json.loads(clients.render(registry, "opencode"))["providers"]["spark"]["models"]
    for m in clients.agent_models(registry):
        variants = models[m.alias]["variants"]
        assert [v["id"] for v in variants] == [level for level in m.thinking if level != "high"]
        assert all(v["body"] == m.thinking[v["id"]] and v["id"] != "default" for v in variants)
        assert not set(m.variants) & set(models)  # levels are variants, not extra model entries
