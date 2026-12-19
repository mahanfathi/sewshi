"""The Glimmer 1.5 exception stays confined to its pinned model and image."""

import json
from dataclasses import replace

import pytest

from sewshi import render
from sewshi.registry import flag_values, load, validate


def test_glimmer_patch_is_read_only_and_isolated():
    registry = load()
    for model in registry.served.values():
        argv = render.docker_run(registry, model)
        if model.glimmer_15_patch:
            mount = f"{render.GLIMMER_15}:/glimmer-1.5:ro"
            assert argv.index(mount) < argv.index(registry.images[model.image])
            assert argv[argv.index("--entrypoint") + 1] == "/glimmer-1.5/serve.sh"
            assert (render.GLIMMER_15 / "serve.sh").stat().st_mode & 0o111
            assert (render.GLIMMER_15 / "loader.patch").is_file()
        else:
            assert all("/glimmer-1.5" not in arg for arg in argv)


def test_glimmer_15_target_and_drafter():
    model = load().model("muse-15")
    assert model.glimmer_15_patch
    assert (model.tool_parser, model.reasoning_parser) == ("muse", "muse")
    assert model.drafter[0] == model.repo + "-assistant"
    assert model.speculative["method"] == "dflash"
    assert model.speculative["num_speculative_tokens"] == 15
    assert model.speculative["attention_backend"] == "TRITON_ATTN"


def test_loader_changes_require_a_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(render, "GLIMMER_15", tmp_path)
    monkeypatch.setattr(render, "ENV_FILE", tmp_path / "env")
    render.ENV_FILE.touch()
    rendered = render.files(load())
    script, patch = tmp_path / "serve.sh", tmp_path / "loader.patch"
    script.write_text("original")
    patch.write_text("original")
    initial = render.fingerprint(rendered)
    patch.write_text("updated")
    patched = render.fingerprint(rendered)
    assert patched != initial
    script.write_text("updated")
    assert render.fingerprint(rendered) != patched


@pytest.mark.parametrize("alias,image", [("muse", "vllm-0.35.0"), ("muse-15", "vllm-0.31.0")])
def test_glimmer_patch_requires_the_right_checkpoint_and_image(alias, image):
    registry = load()
    bad = replace(registry.model(alias), image=image, glimmer_15_patch=True)
    with pytest.raises(SystemExit, match="glimmer_15_patch requires"):
        validate(replace(registry, models={**registry.models, alias: bad}))


def test_glimmer_levels_and_agent_efforts():
    model = load().model("muse-15")
    defaults = json.loads(flag_values(model.args, "--default-chat-template-kwargs")[0])
    aliases = json.loads(flag_values(model.args, "--reasoning-effort-map")[0])
    assert aliases == {"none": "low", "minimal": "low", "max": "xhigh"}
    assert {level: (defaults | params.get("chat_template_kwargs", {}))["reasoning_effort"]
            for level, params in model.thinking.items()} == {
        "low": "low", "medium": "medium", "high": "high", "max": "xhigh",
    }
    assert model.variants["muse-15-quick"] == model.thinking["low"]
    assert json.loads(flag_values(model.args, "--limit-mm-per-prompt")[0])["video"] == 0
