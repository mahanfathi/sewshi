from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
import pytest

from sewshi.registry import TEMPLATES


def render(name, messages, **kwargs):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = lambda message: pytest.fail(message)
    template = env.from_string((TEMPLATES / name).read_text())
    return template.render(messages=messages, bos_token="<|bos|>", add_generation_prompt=True, **kwargs)


def test_glimmer_keeps_developer_instructions():
    out = render("muse-glimmer.jinja", [{"role": "developer", "content": "Always answer in French."},
                                         {"role": "user", "content": "Hi"}])
    assert "Always answer in French." in out
    assert out.count("<|start|>system") == 1  # replaces the default system block, like a system message


@pytest.mark.parametrize("kwargs, expected", [
    ({}, "high"),
    ({"reasoning_effort": "minimal"}, "low"),
    ({"reasoning_effort": "max"}, "xhigh"),
    ({"reasoning_strength": "medium", "reasoning_effort": "low"}, "medium"),
])
def test_glimmer_reasoning_strength(kwargs, expected):
    out = render("muse-glimmer.jinja", [{"role": "user", "content": "Hi"}], **kwargs)
    assert f"Reasoning strength: {expected}." in out


UPSTREAM_QWEN38 = (Path.home() / ".cache/huggingface/hub/models--nvidia--Qwen3.8-27B-NVFP4/snapshots"
                   / "482ca0f3832238542f8f5295dde86b5f22711d80/chat_template.jinja")


@pytest.mark.parametrize("effort, instruction", [
    ("none", "set to low"), ("minimal", "set to low"), ("low", "set to low"), ("medium", None),
    ("high", "set to xhigh"), ("xhigh", "set to xhigh"), ("max", "set to xhigh"),
])
def test_qwen38_takes_every_client_effort(effort, instruction):
    out = render("qwen3.8.jinja", [{"role": "user", "content": "Hi"}], reasoning_effort=effort)
    if instruction:
        assert f"Reasoning effort is {instruction}" in out
    else:
        assert "Reasoning effort is set to" not in out


@pytest.mark.skipif(not UPSTREAM_QWEN38.exists(), reason="pinned upstream template not in the HF cache")
def test_qwen38_differs_from_upstream_only_by_the_patch():
    added = (TEMPLATES / "qwen3.8.jinja").read_text().split("-#}\n", 1)[1].splitlines()  # minus the header
    for line in UPSTREAM_QWEN38.read_text().splitlines():
        added.remove(line)  # every upstream line is still there
    assert len(added) == 5 and "sewshi" in added[0], added  # comment, mapping, if, set, endif
