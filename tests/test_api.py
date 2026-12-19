"""`sewshi api` snippets: every model at every thinking level must produce equivalent JSON, curl and Python."""

import io
import json
import shlex
import subprocess
import sys
import types
import urllib.error

import pytest

from sewshi import api, cli
from sewshi.registry import CURRENT, LEVELS, load

REGISTRY = load()
BASE = "https://spark.example.com:8443/v1"
CASES = [(m.alias, level) for m in REGISTRY.models.values() for level in (m.thinking or {None: {}})]


def run_python(snippet, monkeypatch):
    """Execute a generated snippet against a stub OpenAI client; return the request it would send."""
    sent = {}

    class Completions:
        def create(self, **kwargs):
            extra = kwargs.pop("extra_body", {})
            sent.update(kwargs, **extra)
            message = types.SimpleNamespace(content="ok", reasoning=None)
            if kwargs.get("stream"):
                return iter([types.SimpleNamespace(choices=[types.SimpleNamespace(
                    delta=types.SimpleNamespace(content="ok"))])])
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

    class OpenAI:
        def __init__(self, base_url, api_key):
            sent["__client__"] = (base_url, api_key)
            self.chat = types.SimpleNamespace(completions=Completions())

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=OpenAI))
    monkeypatch.setenv("SEWSHI_API_KEY", "test-only-marker")
    exec(compile(snippet, "<snippet>", "exec"), {})
    return sent


@pytest.mark.parametrize("alias, level", CASES)
@pytest.mark.parametrize("stream", [False, True])
def test_every_level_round_trips(alias, level, stream, monkeypatch, capsys):
    model = REGISTRY.models[alias]
    label = LEVELS[level] if level else None
    body = api.request(REGISTRY, alias, label, stream=stream)
    assert body["model"] == alias and body["max_tokens"] == model.max_output
    # Exactly the level's own fields, verbatim and top level (High: none), and nothing from another level.
    assert {k: v for k, v in body.items() if k not in api.STANDARD} == model.thinking.get(level, {})
    assert json.loads(api.as_json(body)) == body
    payload = shlex.split(api.as_curl(BASE, body, key_required=False).replace("\\\n", " "))
    assert json.loads(payload[payload.index("-d") + 1]) == body
    sent = run_python(api.as_python(BASE, body, key_required=False), monkeypatch)
    assert sent.pop("__client__") == (BASE, "none")
    assert sent == body


def test_levels_by_key_or_slider_label():
    coder = REGISTRY.models["coder"]
    assert api.resolve_level(coder, "off") == api.resolve_level(coder, "instant") == "instant"
    assert api.resolve_level(coder, "Medium") == "medium"
    assert api.resolve_level(coder, None) is None
    no_off = next(m for m in REGISTRY.models.values() if m.thinking and "instant" not in m.thinking)
    with pytest.raises(SystemExit, match="offers"):
        api.resolve_level(no_off, "off")


def test_variants_and_current_let_llama_swap_add_the_fields():
    model = next(m for m in REGISTRY.models.values() if m.variant_levels)
    variant, level = next(iter(model.variant_levels.items()))
    body = api.request(REGISTRY, variant)
    assert body["model"] == variant and not set(body) - set(api.STANDARD)
    assert body["max_tokens"] == model.max_output
    with pytest.raises(SystemExit, match="fixed level"):
        api.request(REGISTRY, variant, "high")
    body = api.request(REGISTRY, CURRENT)
    assert "max_tokens" not in body  # whatever is loaded may have a short context (super: 16K)
    with pytest.raises(SystemExit, match="Unknown model"):
        api.request(REGISTRY, "nope")


def test_a_required_key_is_named_never_embedded(monkeypatch):
    body = api.request(REGISTRY, REGISTRY.default, prompt="it's \"quoted\"", system="Be terse.")
    curl = api.as_curl(BASE, body, key_required=True)
    assert '-H "Authorization: Bearer $SEWSHI_API_KEY"' in curl
    python = api.as_python(BASE, body, key_required=True)
    assert 'os.environ["SEWSHI_API_KEY"]' in python
    assert run_python(python, monkeypatch)["__client__"] == (BASE, "test-only-marker")
    assert body["messages"][0] == {"role": "system", "content": "Be terse."}


def test_the_header_names_the_level_and_its_variant():
    model = next(m for m in REGISTRY.models.values() if m.variant_levels)
    variant, level = next(iter(model.variant_levels.items()))
    body = api.request(REGISTRY, model.alias, LEVELS[level])
    text = api.describe(REGISTRY, model.alias, body, BASE, key_required=False)
    assert LEVELS[level] in text and f'"{variant}"' in text and "no API key needed" in text


def test_no_level_means_the_models_own_default():
    for model in REGISTRY.models.values():
        body = api.request(REGISTRY, model.alias)
        assert not set(body) - set(api.STANDARD), model.alias
        assert api.request(REGISTRY, model.alias, "high") == body


ODD = ["it's \"quoted\"", "$HOME $(id) `id` !!", "line one\nline two\r\n\ttab", "trailing backslash \\",
       "unicode: naïve – ✓ 🚀 \u2028 end"]


@pytest.mark.parametrize("prompt", ODD)
def test_odd_prompts_survive_a_real_shell_and_python(prompt, monkeypatch):
    body = api.request(REGISTRY, REGISTRY.default, "low", prompt=prompt, system=prompt)
    stub = 'curl() { for a in "$@"; do printf "%s\\0" "$a"; done; }; '
    out = subprocess.run(["sh", "-c", stub + api.as_curl(BASE, body, key_required=False)], capture_output=True,
                         timeout=10)
    argv = out.stdout.split(b"\0")
    assert json.loads(argv[argv.index(b"-d") + 1]) == body
    sent = run_python(api.as_python(BASE, body, key_required=False), monkeypatch)
    sent.pop("__client__")
    assert sent == body


class Response(io.BytesIO):
    """What urlopen returns, from canned bytes."""
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def sse(*events):
    return Response(b"".join(f"data: {e if isinstance(e, str) else json.dumps(e)}\n\n".encode() for e in events))


def delta(**fields):
    return {"choices": [{"index": 0, "delta": fields, "finish_reason": None}]}


@pytest.fixture
def served(monkeypatch):
    """api.send() against a canned response; returns what it printed."""
    def serve(response, body):
        seen = {}

        def urlopen(req, timeout):
            seen.update(url=req.full_url, auth=req.get_header("Authorization"), body=json.loads(req.data))
            if isinstance(response, Exception):
                raise response
            return response
        monkeypatch.setattr(api.urllib.request, "urlopen", urlopen)
        out = io.StringIO()
        api.send(BASE, body, key="test-only-marker", out=out)
        return out.getvalue(), seen
    return serve


def test_send_streams_thinking_then_the_answer(served):
    body = api.request(REGISTRY, REGISTRY.default, stream=True)
    text, seen = served(sse(delta(reasoning="hmm"), delta(content="po"), delta(content="ng"),
                            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                             "usage": {"prompt_tokens": 5, "completion_tokens": 3}}, "[DONE]"), body)
    assert text.startswith("hmm\n\npong\n") and "[5 prompt + 3 completion tokens" in text
    assert seen == {"url": f"{BASE}/chat/completions", "auth": "Bearer test-only-marker", "body": body}


@pytest.mark.parametrize("events, message", [
    # llama-swap commits HTTP 200 while a cold model loads, then reports a failed start in the stream.
    ([delta(reasoning_content="llama-swap loading model"),
      {"src": "llama-swap", "error": {"message": "upstream command exited prematurely"}}], "exited prematurely"),
    ([delta(content="partial"), {"error": {"message": "engine died"}}], "engine died"),
    ([delta(content="cut off")], "ended early"),
])
def test_send_turns_stream_errors_into_failures(served, events, message):
    body = api.request(REGISTRY, REGISTRY.default, stream=True)
    with pytest.raises(SystemExit, match=message):
        served(sse(*events), body)


def test_send_reports_a_raw_upstream_error_appended_to_the_stream(served):
    body = api.request(REGISTRY, REGISTRY.default, stream=True)
    raw = Response(b'data: {"choices": []}\n\n{"object": "error", "message": "max_tokens too large"}\n')
    with pytest.raises(SystemExit, match="max_tokens too large"):
        served(raw, body)


def test_send_prints_json_and_reports_http_errors(served):
    body = api.request(REGISTRY, REGISTRY.default)
    text, _ = served(Response(b'{"choices": [{"message": {"content": "pong"}}]}'), body)
    assert json.loads(text)["choices"][0]["message"]["content"] == "pong"
    error = urllib.error.HTTPError(BASE, 400, "Bad Request", {}, io.BytesIO(b'{"error": "too long"}'))
    with pytest.raises(SystemExit, match="HTTP 400.*too long"):
        served(error, body)


def test_the_send_hint_repeats_the_request_exactly(monkeypatch, capsys):
    sent = []
    monkeypatch.setattr(api, "send", lambda base_url, body, key=None: sent.append((base_url, body)))
    argv = ["api", REGISTRY.default, "-e", "low", "-p", "it's $HOME", "--system", "terse", "--max-tokens", "100",
            "--stream", "--base-url", "http://localhost:9292/v1"]
    cli.main(argv)
    printed = capsys.readouterr().out
    hint = printed.strip().splitlines()[-1]
    assert hint.startswith("sewshi api ") and hint.endswith("--send")
    cli.main(shlex.split(hint)[1:])
    expected = api.request(REGISTRY, REGISTRY.default, "low", "it's $HOME", "terse", 100, stream=True)
    assert sent == [("http://localhost:9292/v1", expected)]
    assert json.dumps(expected["messages"][1]["content"]) in printed
