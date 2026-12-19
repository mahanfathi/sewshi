"""`sewshi accept` and `sewshi bench`: end-to-end checks through the real client libraries."""

import base64
import http.client as http_client
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from . import api, chat
from .registry import CURRENT, LEVELS, LOCAL_URL, WEBUI_PORT, load
from .system import api_key, http, listeners, meminfo, run, tailnet_hostname

WEATHER_TOOL = {"type": "function", "function": {
    "name": "get_weather",
    "description": "Get the current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
}}


class Context:
    def __init__(self, base_url, model, registry):
        self.base_url, self.model, self.registry = base_url.rstrip("/"), model, registry
        self.key = api_key()
        self.client = openai_client(base_url, self.key)

    @property
    def root(self):
        return self.base_url.removesuffix("/v1")

    @property
    def webui(self):
        """Open WebUI on the same leg as the API: loopback, or the tailnet HTTPS name."""
        host = urlsplit(self.base_url).hostname
        return f"http://127.0.0.1:{WEBUI_PORT}" if host in ("127.0.0.1", "localhost") else f"https://{host}"

    def running(self, every=False):
        """Loaded chat models (every=True: the embedding models too), asked on loopback: the tailnet mount
        only exposes /v1. Embedding models load beside the chat model, so "did this reload anything" is a
        question about the chat models."""
        status, body = http("GET", LOCAL_URL.removesuffix("/v1") + "/running", key=self.key)
        assert status == 200 and isinstance(body, dict), f"/running returned {status}"
        names = [r["model"] for r in body.get("running", [])]
        return sorted(name for name in names if every or name not in self.registry.embedding_models)

    def prefix_hits(self):
        """vLLM's prefix-cache hit counter (tokens) for the model under test, read on loopback."""
        status, text = http("GET", LOCAL_URL.removesuffix("/v1") + f"/upstream/{self.model}/metrics", key=self.key)
        assert status == 200, f"metrics returned {status}"
        return sum(float(line.split()[-1]) for line in str(text).splitlines()
                   if line.startswith("vllm:prefix_cache_hits_total"))

    def warm(self, model):
        self.client.chat.completions.create(model=model, max_tokens=1, messages=[{"role": "user", "content": "hi"}])


def openai_client(base_url, key):
    """The SDKs take ~0.4 s to import, so only the tests that talk through them import them: every other
    command, and every <tab> completion, starts without that wait."""
    import openai
    return openai.OpenAI(base_url=base_url, api_key=key, timeout=1500, max_retries=0)


def anthropic_client(ctx):
    import anthropic
    return anthropic.Anthropic(base_url=ctx.root, auth_token=ctx.key, timeout=1500, max_retries=0)


def reasoning_of(message):
    return getattr(message, "reasoning", None) or getattr(message, "reasoning_content", None) or ""


def test_models_auth(ctx):
    status, body = http("GET", f"{ctx.base_url}/models", key=ctx.key)
    assert status == 200, f"with key: {status}"
    ids = {m["id"] for m in body["data"]}
    assert ctx.registry.default in ids, f"{ctx.registry.default} missing from {sorted(ids)}"
    # Embedding models are listed too (the dashboard loads them); Open WebUI keeps them out of its menu.
    missing = set(ctx.registry.embedding_models) - ids
    assert not missing, f"{sorted(missing)} missing from {sorted(ids)}"
    expected = 401 if ctx.registry.require_api_key else 200
    for headers in ({}, {"key": "deliberately-invalid"}):
        status, _ = http("GET", f"{ctx.base_url}/models", **headers)
        assert status == expected, f"expected {expected} with {headers or 'no key'}, got {status}"
    return f"{len(ids)} models listed; " + ("401 without a valid key" if expected == 401 else "no key required")


def test_stream_chat(ctx):
    start, first, text, reasoning = time.monotonic(), None, "", ""
    stream = ctx.client.chat.completions.create(
        model=ctx.model, stream=True, max_tokens=4096,
        messages=[{"role": "user", "content": "Reply with the single word: pong"}])
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        piece = delta.content or ""
        thought = reasoning_of(delta)
        if (piece or thought) and first is None:
            first = time.monotonic() - start
        text, reasoning = text + piece, reasoning + thought
    assert "pong" in text.lower(), f"unexpected reply {text[:200]!r}"
    return f"first token after {first:.2f}s, {len(reasoning)} chars of reasoning"


def test_tool_call(ctx):
    response = ctx.client.chat.completions.create(
        model=ctx.model, max_tokens=4096, tools=[WEATHER_TOOL],
        messages=[{"role": "user", "content": "What's the weather in Paris right now? Use the tool."}])
    choice = response.choices[0]
    assert choice.finish_reason == "tool_calls", f"finish_reason={choice.finish_reason}: {choice.message.content!r}"
    call = choice.message.tool_calls[0]
    args = json.loads(call.function.arguments)
    assert call.function.name == "get_weather" and "paris" in args.get("city", "").lower(), args
    # Feed the result back and expect a final answer that uses it.
    final = ctx.client.chat.completions.create(model=ctx.model, max_tokens=4096, tools=[WEATHER_TOOL], messages=[
        {"role": "user", "content": "What's the weather in Paris right now? Use the tool."},
        {"role": "assistant", "content": None, "tool_calls": [call.model_dump()]},
        {"role": "tool", "tool_call_id": call.id, "content": json.dumps({"temp_c": 17, "sky": "drizzle"})},
    ])
    answer = final.choices[0].message.content or ""
    assert "17" in answer, f"tool result not used: {answer[:200]!r}"
    return f"called {call.function.name}({args}), then answered with the result"


def test_multi_turn(ctx):
    messages = [{"role": "system", "content": "You are terse."},
                {"role": "user", "content": "Pick a random fruit and tell me only its name."}]
    first = ctx.client.chat.completions.create(model=ctx.model, max_tokens=4096, messages=messages)
    fruit = (first.choices[0].message.content or "").strip()
    assert fruit, "empty first answer"
    messages += [{"role": "assistant", "content": fruit},
                 {"role": "user", "content": "What fruit did you just pick? Answer with its name only."}]
    second = ctx.client.chat.completions.create(model=ctx.model, max_tokens=4096, messages=messages)
    again = second.choices[0].message.content or ""
    assert fruit.lower().strip(". ") in again.lower(), f"{fruit!r} then {again!r}"
    thought = reasoning_of(first.choices[0].message)
    return f"remembered {fruit!r} across turns; reasoning {'present' if thought else 'absent'}"


def test_prefix_replay(ctx):
    """A ~10K-token context answered cold, then from the prefix cache: every answer must stay exact.

    Byte-identical replays are not a usable signal: with MTP and async scheduling, even two
    cache hits differ at temperature 0. Cache corruption (vllm#60174) garbles answers instead,
    so the test asks for exact values buried in ~10K tokens.
    """
    value = lambda i: (i * 7919 + 13) % 100000
    # ~15K tokens, or what fits a short-context model (about 22 tokens per record, 2K answer room).
    count = min(720, (ctx.registry.models[ctx.model].max_model_len - 3072) // 22)
    records = "\n".join(f"Record {i}: meter M{i:04d} read {value(i)} litres." for i in range(count))
    nonce = f"Session {time.time_ns()}."  # a fresh prefix, so the first pass is a cache miss
    # One cold pass, then eight cache hits: if hits garbled even a third of answers, as in #60174,
    # this would pass by luck about 2% of the time.
    passes = [n % count for n in (137, 137, 411, 23, 268, 359, 482, 77, 650)]
    # The model's fastest thinking level (lowest first): thinking off where it can be switched off.
    fastest = next(iter(ctx.registry.models[ctx.model].thinking.values()), {})
    tokens, hits = 0, None
    for n, record in enumerate(passes):
        r = ctx.client.chat.completions.create(  # room for models that always reason first
            model=ctx.model, max_tokens=2048, temperature=0, extra_body=fastest,
            messages=[{"role": "user", "content": f"{nonce}\n{records}\n\nWhat did meter M{record:04d} read? "
                                                  "Answer with the number only."}])
        answer = (r.choices[0].message.content or "").replace(",", "")
        tokens = r.usage.prompt_tokens
        assert str(value(record)) in answer, f"M{record:04d} (pass {n}): expected {value(record)}, got {answer[:80]!r}"
        if n == 0:
            hits = ctx.prefix_hits()
    cached = ctx.prefix_hits() - hits
    assert tokens >= 8000, f"prompt only {tokens} tokens"  # still >= 8K at a 16K context
    assert cached >= 4000 * (len(passes) - 1), (
        f"only {cached:.0f} prompt tokens came from the prefix cache, so cache reuse is untested "
        "(cache blocks larger than this prompt?)")
    return f"{tokens} prompt tokens; {len(passes)} exact answers, {cached:.0f} tokens served from the prefix cache"


def test_variant(ctx):
    model = ctx.registry.models.get(ctx.model)
    if not model or not model.variants:
        return "skipped: no variant"
    variant, params = next(iter(model.variants.items()))
    no_thinking = params.get("chat_template_kwargs", {}).get("enable_thinking") is False
    ctx.warm(ctx.model)
    before = ctx.running()
    r = ctx.client.chat.completions.create(model=variant, max_tokens=2048,
                                           messages=[{"role": "user", "content": "Name a primary colour."}])
    m = r.choices[0].message
    assert m.content, f"{variant} gave no answer"
    if no_thinking:
        assert not reasoning_of(m), f"{variant} still thinks: {reasoning_of(m)[:100]!r}"
    assert ctx.running() == before, f"{variant} caused a swap: {before} -> {ctx.running()}"
    return f"{variant} answered{' without thinking' if no_thinking else ''} without a reload"


def test_current_selector(ctx):
    ctx.warm(ctx.model)
    before = ctx.running()
    r = ctx.client.chat.completions.create(model=CURRENT, max_tokens=512,
                                           messages=[{"role": "user", "content": "Say hi."}])
    assert r.choices[0].message.content, "empty answer"
    assert ctx.running() == before, f"`{CURRENT}` caused a swap: {before} -> {ctx.running()}"
    return f"`{CURRENT}` served by the loaded model {before}"


def test_responses_api(ctx):
    r = ctx.client.responses.create(model=ctx.model, input="Reply with the single word: pong", max_output_tokens=4096)
    assert "pong" in r.output_text.lower(), r.output_text[:200]
    return "/v1/responses works (Codex)"


def test_messages_api(ctx):
    client = anthropic_client(ctx)
    r = client.messages.create(model=ctx.model, max_tokens=4096,
                               messages=[{"role": "user", "content": "Reply with the single word: pong"}])
    text = "".join(b.text for b in r.content if b.type == "text")
    assert "pong" in text.lower(), text[:200]
    return "/v1/messages works (Claude Code)"


def webui_token(ctx):
    """What the browser does without a login: sign in as the built-in user, no password needed."""
    status, body = http("POST", f"{ctx.webui}/api/v1/auths/signin",
                        body={"email": "admin@localhost", "password": "admin"})
    assert status == 200, f"no-login sign-in failed ({status}): {str(body)[:200]}"
    return body["token"]


def webui_chat(ctx, token, question, level=None, max_tokens=None):
    """(answer, reasoning tokens, completion tokens) for one chat through Open WebUI at a Thinking level."""
    body = {"model": ctx.model, "stream": False, "messages": [{"role": "user", "content": question}]}
    if level:  # what the slider sends: the pick, which Open WebUI turns into the level's parameters
        body["params"] = {"model_controls": {ctx.model: {"thinking": level}}}
    if max_tokens:
        body["max_tokens"] = max_tokens
    status, reply = http("POST", f"{ctx.webui}/api/chat/completions", key=token, timeout=1500, body=body)
    assert status == 200, f"chat via Open WebUI at {level or 'default'} ({status}): {str(reply)[:200]}"
    content = ((reply.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    usage = reply["usage"]
    return content, (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"), usage["completion_tokens"]


def test_webui(ctx):
    """Open WebUI without a login: one menu entry per model with a Thinking slider, chat, WebSocket."""
    status, body = http("GET", f"{ctx.webui}/api/config")
    assert status == 200 and body.get("features", {}).get("auth") is False, f"login is on ({status})"
    token = webui_token(ctx)
    status, body = http("GET", f"{ctx.webui}/api/models", key=token)
    menu = {m["id"]: m for m in body.get("data", [])} if status == 200 else {}
    assert set(menu) == {*ctx.registry.models, CURRENT}, f"menu should list each model once: {sorted(menu)}"
    model = ctx.registry.models[ctx.model]
    if len(model.thinking) > 1:
        control = (((menu[ctx.model].get("info") or {}).get("params") or {}).get("model_controls") or {}).get("thinking")
        assert control and list(control["options"]) == list(model.thinking), f"Thinking slider on {ctx.model}: {control}"
    answer, _, _ = webui_chat(ctx, token, "What is 17*23? Reply with the number only.")
    assert "391" in answer, f"chat via Open WebUI: {answer[:200]!r}"
    upgrade = websocket_status(f"{ctx.webui}/ws/socket.io/?EIO=4&transport=websocket",
                               origin=f"https://{tailnet_hostname()}")
    assert upgrade == 101, f"WebSocket upgrade returned {upgrade}"
    return f"no login, {len(menu)} menu entries, Thinking slider {'/'.join(model.thinking)}, WebSocket 101"


def test_thinking(ctx):
    """Every step of the Thinking slider, through Open WebUI: Off skips thinking, a budget caps it,
    and none of it reloads the model. Levels that are only instructions (muse, super's medium) are
    soft, so they are reported, not ranked."""
    model = ctx.registry.models[ctx.model]
    if len(model.thinking) < 2:
        return "skipped: no thinking levels"
    # Makes thinking models work for hundreds to thousands of tokens; the answer is 5.
    puzzle = "How many pairs of positive integers 1<=x<=y<=50 satisfy 1/x+1/y=1/12? Reply with the count only."
    token = webui_token(ctx)
    ctx.warm(ctx.model)
    before = ctx.running()
    report = {}
    for level, params in model.thinking.items():
        answer, reasoning, total = webui_chat(ctx, token, puzzle, level, max_tokens=8192)
        budget = params.get("thinking_token_budget")
        # Only hard-capped levels must leave room to answer; others may think past 8192.
        assert answer.strip() or not (budget or level == "instant"), f"{level}: no answer within 8192 tokens"
        if level == "instant":
            assert (reasoning == 0) if reasoning is not None else total < 200, f"Off still thinks: {reasoning}"
        elif budget:
            assert reasoning is not None and reasoning <= budget + 16, f"{level} exceeded its {budget} budget: {reasoning}"
        report[level] = total  # muse's parser reports no reasoning tokens, so totals are comparable
    if any("thinking_token_budget" in p for p in model.thinking.values()):
        # The cap itself, on a budget every model's thinking exceeds, through the plain API.
        r = ctx.client.chat.completions.create(model=ctx.model, max_tokens=8192, extra_body={"thinking_token_budget": 128},
                                               messages=[{"role": "user", "content": puzzle}])
        capped = r.usage.completion_tokens_details.reasoning_tokens
        assert capped <= 128 + 16 and r.choices[0].message.content, f"a 128-token budget gave {capped} reasoning tokens"
        report["budget 128 -> reasoning"] = capped
    assert ctx.running() == before, f"changing the level reloaded the model: {before} -> {ctx.running()}"
    return "tokens: " + ", ".join(f"{k} {v}" for k, v in report.items()) + "; no reload"


def test_effort(ctx):
    """Every effort name the agents send (Chat, Responses, Messages) is accepted; `none` skips thinking."""
    question = [{"role": "user", "content": "Say hi."}]
    efforts = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
    ctx.warm(ctx.model)
    before = ctx.running()
    for effort in efforts:
        r = ctx.client.chat.completions.create(model=ctx.model, max_tokens=64, reasoning_effort=effort,
                                               messages=question)
        if effort == "none" and "enable_thinking" in str(ctx.registry.models[ctx.model].thinking):
            assert not reasoning_of(r.choices[0].message), "reasoning_effort=none still thinks"
        ctx.client.responses.create(model=ctx.model, input="Say hi.", max_output_tokens=64,
                                    reasoning={"effort": effort})
    client = anthropic_client(ctx)
    for effort in ("low", "medium", "high", "xhigh", "max"):
        client.messages.create(model=ctx.model, max_tokens=64, messages=question,
                               extra_body={"output_config": {"effort": effort}})
    assert ctx.running() == before, f"an effort setting reloaded the model: {before} -> {ctx.running()}"
    return f"chat and responses accept {'/'.join(efforts)}; messages accept low..max; no reload"


def test_api(ctx):
    """`sewshi api`: the exact request it prints, at every thinking level, gets an answer over HTTP."""
    registry = ctx.registry
    model = registry.models[ctx.model]
    before, report = ctx.running(), []
    for level in model.thinking or {None: {}}:
        label = LEVELS.get(level, "default")
        body = api.request(registry, ctx.model, LEVELS.get(level), prompt="Reply with the single word: pong")
        start = time.monotonic()
        status, reply = http("POST", f"{ctx.base_url}/chat/completions", body=body, key=ctx.key, timeout=1500)
        assert status == 200, f"{label}: HTTP {status}: {str(reply)[:200]}"
        message = reply["choices"][0]["message"]
        assert "pong" in (message.get("content") or "").lower(), f"{label}: {str(message)[:200]}"
        report.append(f"{label} {reply['usage']['completion_tokens']} tok/{time.monotonic() - start:.1f}s")
    assert ctx.running() == before, f"a level reloaded the model: {before} -> {ctx.running()}"
    return "every level answers: " + ", ".join(report)


def marked_processes(marker):
    """Our own processes whose environment carries `marker` (everything a launch started inherits it)."""
    found = []
    for proc in Path("/proc").iterdir():
        try:
            if proc.name.isdigit() and marker.encode() in (proc / "environ").read_bytes():
                found.append(proc.name)
        except OSError:
            continue
    return found


def test_chat(ctx):
    """`sewshi chat`: opencode on this model works through a two-turn task in one session (turn two
    needs a word only the conversation holds), edits a file both times, and leaves no process behind.
    Runs on the Spark only: sewshi chat talks to llama-swap on loopback."""
    if urlsplit(ctx.base_url).hostname not in ("127.0.0.1", "localhost"):
        return "skipped: sewshi chat runs on the Spark against loopback"
    if ctx.registry.models[ctx.model].max_model_len < chat.MIN_CONTEXT:
        return f"skipped: {ctx.model}'s context is too short for an agent session"
    try:
        chat.binary()
    except SystemExit:
        return "skipped: opencode is not installed"
    sewshi = str(Path(sys.executable).with_name("sewshi"))
    marker = f"sewshi-accept-{time.time_ns()}"
    env = {**os.environ, "SEWSHI_ACCEPT_RUN": marker}
    before, timings = ctx.running(), []
    clean = lambda line: line.strip().strip(".`*'\"").lower()

    def turn(prompt):
        start = time.monotonic()
        out = run([sewshi, "chat", ctx.model, "-C", tmp, "-r", session, "--auto", "-p", prompt],
                  check=False, timeout=900, stdin=subprocess.DEVNULL, env=env)
        assert out.returncode == 0, f"exit {out.returncode}: {(out.stderr or out.stdout)[-400:]}"
        timings.append(f"{time.monotonic() - start:.0f}s")
        return out.stdout

    with tempfile.TemporaryDirectory(prefix="sewshi-chat-") as tmp:
        notes, session = Path(tmp, "notes.txt"), f"ses_sewshiaccept{int(time.time())}"
        turn('Create a file named notes.txt containing exactly one line: "sewshi accept". Also remember the '
             "code word heron for my next message, but do not write it anywhere.")
        lines = notes.read_text().splitlines() if notes.exists() else None
        assert lines and [clean(l) for l in lines] == ["sewshi accept"], f"after turn one, notes.txt is {lines!r}"
        answer = turn("Append the code word I gave you as a second line of notes.txt. Then reply with only "
                      "the number of lines notes.txt has now.")
        lines = notes.read_text().splitlines() if notes.exists() else None
        assert lines and [clean(l) for l in lines] == ["sewshi accept", "heron"], (
            f"after turn two, notes.txt is {lines!r} (the code word is only in the conversation)")
        last = next((clean(l) for l in reversed(answer.splitlines()) if l.strip()), "")
        assert last in ("2", "two"), f"asked for the line count, got {answer[-200:]!r}"
    assert ctx.running() == before, f"the chat reloaded the model: {before} -> {ctx.running()}"
    for _ in range(20):  # opencode's standalone server exits right after it
        left = marked_processes(marker)
        if not left:
            break
        time.sleep(0.25)
    assert not left, f"processes left behind by sewshi chat: {left}"
    return (f"two turns in one session ({', '.join(timings)}): file written, code word recalled and appended, "
            "lines counted; nothing left running")


def websocket_status(url, origin):
    """Status of a raw WebSocket upgrade request (101 means the socket opened)."""
    parts = urlsplit(url)
    conn_type = http_client.HTTPSConnection if parts.scheme == "https" else http_client.HTTPConnection
    conn = conn_type(parts.hostname, parts.port, timeout=30)
    conn.request("GET", f"{parts.path}?{parts.query}", headers={
        "Upgrade": "websocket", "Connection": "Upgrade", "Origin": origin, "Sec-WebSocket-Version": "13",
        "Sec-WebSocket-Key": base64.b64encode(os.urandom(16)).decode()})
    status = conn.getresponse().status
    conn.close()
    return status


def test_exposure(ctx):
    allowed = ("127.", "[::1]", "0.0.0.0:22", "[::]:22")
    bad = [a for a in listeners() if not a.startswith(allowed) and "%tailscale0" not in a and "%lo" not in a]
    assert not bad, f"listening beyond loopback: {bad}"
    serve = json.loads(run(["tailscale", "serve", "status", "--json"]).stdout or "{}")
    assert not serve.get("AllowFunnel"), "Funnel is on: sewshi would be on the internet"
    # Other sites open in a browser must not be able to read llama-swap's answers (prompts, logs).
    status, headers = http_headers(LOCAL_URL.removesuffix("/v1") + "/health", origin="https://evil.example")
    assert "access-control-allow-origin" not in headers, f"llama-swap allows any origin: {headers}"
    detail = "only loopback, sshd and tailscaled listen; no Funnel; other origins can't read llama-swap"
    if urlsplit(ctx.base_url).hostname.endswith(".ts.net"):
        expected = 401 if ctx.registry.require_api_key else 200
        for path in ("/ui/", "/running", "/v1/models"):
            status, _ = http("GET", ctx.root + path)
            assert status == expected, f"{path} answers {status} without a key over the tailnet"
        if ctx.registry.require_api_key:
            status, _ = http("GET", ctx.root + "/ui/", key=ctx.key)
            assert status == 200, f"dashboard answers {status} with the key"
        detail += "; dashboard " + ("needs the key" if ctx.registry.require_api_key else "open on the tailnet")
    return detail


def http_headers(url, origin):
    """(status, lower-cased headers) of a GET carrying an Origin header."""
    parts = urlsplit(url)
    conn_type = http_client.HTTPSConnection if parts.scheme == "https" else http_client.HTTPConnection
    conn = conn_type(parts.hostname, parts.port, timeout=30)
    conn.request("GET", parts.path, headers={"Origin": origin})
    response = conn.getresponse()
    headers = {k.lower(): v for k, v in response.getheaders()}
    conn.close()
    return response.status, headers


# Five passages and a search query for each, in the same order: each query must land on its own passage.
PASSAGES = [
    "Paris is the capital and largest city of France.",
    "Photosynthesis lets plants turn sunlight, water and carbon dioxide into sugar and oxygen.",
    "The Pacific is the largest and deepest of Earth's five oceans.",
    "A DGX Spark has 128 GB of memory, shared by its Arm CPU and its Blackwell GPU.",
    "In Python, list.sort() sorts the list in place and returns None.",
]
QUERIES = [
    "What is the capital of France?",
    "How do plants make food from light?",
    "Which ocean is the biggest?",
    "How much RAM does the Spark have?",
    "Why does my sorted list come back as None?",
]


def embed(ctx, model, texts, **fields):
    """(vectors, prompt tokens) from the raw HTTP API, as curl and Open WebUI get them (JSON floats)."""
    status, reply = http("POST", f"{ctx.base_url}/embeddings", key=ctx.key, timeout=1500,
                         body={"model": model, "input": texts, **fields})
    assert status == 200, f"{model}: HTTP {status}: {str(reply)[:300]}"
    rows = sorted(reply["data"], key=lambda row: row["index"])
    assert [row["index"] for row in rows] == list(range(len(texts))), f"{model}: answers for the wrong inputs"
    return [row["embedding"] for row in rows], reply["usage"]["prompt_tokens"]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def unit(vector):
    length = math.sqrt(dot(vector, vector))
    return [x / length for x in vector]


def test_embeddings(ctx):
    """Every embedding model, next to the chat model under test: vectors of the registered length and of
    length 1, each search query closest to its own passage, a batch equal to one-by-one requests, the
    OpenAI SDK's base64 transfer, shorter vectors on request, a near-full-length input, a refused
    over-long one, and no chat model reloaded or unloaded."""
    if not ctx.registry.embedding_models:
        return "skipped: no embedding model in the registry"
    if ctx.model in ctx.registry.models:
        ctx.warm(ctx.model)
    before, report = ctx.running(), []
    for m in ctx.registry.embedding_models.values():
        start = time.monotonic()
        docs, _ = embed(ctx, m.alias, PASSAGES)
        assert all(len(v) == m.dimensions for v in docs), f"{m.alias}: {len(docs[0])} numbers, not {m.dimensions}"
        assert all(abs(dot(v, v) - 1) < 2e-3 for v in docs), f"{m.alias}: vectors are not of length 1"
        queries, _ = embed(ctx, m.alias, [m.query_prefix + q for q in QUERIES])
        margins = []
        for i, query in enumerate(queries):
            scores = [dot(query, d) for d in docs]
            best = max(range(len(docs)), key=scores.__getitem__)
            assert best == i, (f"{m.alias}: {QUERIES[i]!r} landed on {PASSAGES[best]!r} "
                               f"({scores[best]:.3f}, its own passage {scores[i]:.3f})")
            margins.append(scores[i] - max(score for j, score in enumerate(scores) if j != i))
        # Batching must not change a vector (padding or attention bugs would).
        alone = [embed(ctx, m.alias, [passage])[0][0] for passage in PASSAGES]
        worst = min(dot(a, b) for a, b in zip(alone, docs))
        assert worst > 0.999, f"{m.alias}: a batch differs from one-by-one requests (cosine {worst:.5f})"
        # The OpenAI SDK asks for base64 and decodes it itself.
        sdk = ctx.client.embeddings.create(model=m.alias, input=PASSAGES[:2])
        assert dot(sdk.data[0].embedding, docs[0]) > 0.999, f"{m.alias}: the OpenAI SDK's vectors differ"
        # Shorter vectors (matryoshka), where the recipe allows them: the first N numbers, rescaled to length 1.
        allowed = m.shorter_vectors
        if allowed:
            n = min(allowed) if isinstance(allowed, list) else min(256, m.dimensions // 2)
            short, _ = embed(ctx, m.alias, PASSAGES[:1], dimensions=n)
            assert len(short[0]) == n, f"{m.alias}: dimensions={n} gave {len(short[0])} numbers"
            assert dot(short[0], unit(docs[0][:n])) > 0.999, f"{m.alias}: dimensions={n} is not the full vector's start"
        # Nearly the whole context in one input (" hello" is one token), and one over it refused with a
        # 400: the server stays up. A fresh first line, or the prefix cache would answer a rerun at once.
        # Its vector is checked too: alone, and behind a short input (other chunk boundaries), it must agree.
        nonce = f"{time.time_ns() % 10**6:06d}"  # short: some tokenizers split digits one by one
        long_text = f"Run {nonce}." + " hello" * (m.max_model_len * 9 // 10 - 16)
        (alone,), tokens = embed(ctx, m.alias, [long_text], cache_salt=f"a{nonce}")
        assert tokens >= m.max_model_len * 8 // 10, f"{m.alias}: the long input was only {tokens} tokens"
        # Another salt, so the prefix cache cannot answer: a real prefill with other chunk boundaries.
        (_, behind), _ = embed(ctx, m.alias, [PASSAGES[0], long_text], cache_salt=f"b{nonce}")
        assert abs(dot(alone, alone) - 1) < 2e-3, f"{m.alias}: the long input's vector is not of length 1"
        assert dot(alone, behind) > 0.999, f"{m.alias}: the long input's vector depends on its batch ({dot(alone, behind):.4f})"
        status, reply = http("POST", f"{ctx.base_url}/embeddings", key=ctx.key, timeout=600,
                             body={"model": m.alias, "input": ["x " * (m.max_model_len + 100)]})
        assert status == 400, f"{m.alias}: an over-long input gave HTTP {status}: {str(reply)[:200]}"
        # Cut to fit instead (README's advice), behind a short input: vLLM <= 0.31 never answered this (#55427).
        status, reply = http("POST", f"{ctx.base_url}/embeddings", key=ctx.key, timeout=120, body={
            "model": m.alias, "input": [PASSAGES[0], "x " * (m.max_model_len + 100)], "truncate_prompt_tokens": -1})
        assert status == 200, f"{m.alias}: a truncated over-long input gave HTTP {status}: {str(reply)[:200]}"
        report.append(f"{m.alias}: {m.dimensions} numbers of length 1, each query on its passage "
                      f"(margin >= {min(margins):.2f}), batch = single, SDK ok"
                      + (f", {n}-number vectors ok" if allowed else "")
                      + f", {tokens}-token input ok, over-long refused or truncated ({time.monotonic() - start:.1f}s)")
    assert ctx.running() == before, f"embedding reloaded a chat model: {before} -> {ctx.running()}"
    missing = set(ctx.registry.embedding_models) - set(ctx.running(every=True))
    assert not missing, f"{sorted(missing)} not loaded after answering"
    return "; ".join(report) + (f"; {before[0]} stayed loaded" if before else "")


def vllm_counter(ctx, model, name):
    """A counter from one vLLM's /metrics, read on loopback (tokens, requests)."""
    status, text = http("GET", LOCAL_URL.removesuffix("/v1") + f"/upstream/{model}/metrics", key=ctx.key)
    assert status == 200, f"{model} metrics returned {status}"
    return sum(float(line.split()[-1]) for line in str(text).splitlines() if line.startswith(name + "{"))


def upload(ctx, token, name, text):
    """A text file into Open WebUI, chunked and embedded before the reply comes (not in the background)."""
    boundary = f"sewshi{time.time_ns()}"
    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n'
            f"Content-Type: text/plain\r\n\r\n{text}\r\n--{boundary}--\r\n").encode()
    request = urllib.request.Request(f"{ctx.webui}/api/v1/files/?process=true&process_in_background=false",
                                     data=body, method="POST", headers={
                                         "Authorization": f"Bearer {token}",
                                         "Content-Type": f"multipart/form-data; boundary={boundary}"})
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        raise AssertionError(f"upload failed ({error.code}): {error.read()[:300]!r}") from None


def test_documents(ctx):
    """Open WebUI's document chat on sewshi's embedding model: its settings point at llama-swap, an upload
    is cut into chunks that the embedding model embeds (its token counter moves), a question finds the
    chunk that answers it, a chat with the file attached answers from it, and the file is deleted again."""
    if not ctx.registry.embedding_models:
        return "skipped: no embedding model in the registry"
    model = next(iter(ctx.registry.embedding_models.values()))  # the one Open WebUI uses
    token = webui_token(ctx)
    status, config = http("GET", f"{ctx.webui}/api/v1/retrieval/embedding", key=token)
    assert status == 200, f"embedding settings ({status})"
    engine, name = config.get("RAG_EMBEDDING_ENGINE"), config.get("RAG_EMBEDDING_MODEL")
    url = (config.get("openai_config") or {}).get("url")
    assert (engine, name, url) == ("openai", model.alias, LOCAL_URL), f"Open WebUI embeds with {engine} {name} at {url}"
    # Four sections of about 1,100 characters each, so Open WebUI cuts several chunks; one holds the code.
    code = f"{time.time_ns() % 10**8:08d}"
    filler = lambda topic: " ".join(f"{topic} note {i}: nothing in this line matters for the question." for i in range(18))
    text = "\n\n".join([filler("Garden"), filler("Kitchen"),
                         f"The vault in the old mill opens with the code {code}. " + filler("Vault"), filler("Garage")])
    # An embedding model under test chats through whatever is loaded; with none, `current` would load the
    # default mid-test, so load it first.
    chat_model = ctx.model if ctx.model in ctx.registry.models else CURRENT
    ctx.warm(chat_model if chat_model != CURRENT or ctx.running() else ctx.registry.default)
    embed(ctx, model.alias, ["warm-up"])  # loads it if something unloaded it: a cold start takes a minute
    before, tokens = ctx.running(), vllm_counter(ctx, model.alias, "vllm:prompt_tokens_total")
    name, file_id, removed = f"sewshi-accept-{code}.txt", None, None
    try:
        file_id = upload(ctx, token, name, text)["id"]
        status, stored = http("GET", f"{ctx.webui}/api/v1/files/{file_id}", key=token)
        processed = (stored.get("data") or {}).get("status") if isinstance(stored, dict) else stored
        assert processed == "completed", f"Open WebUI could not process the file ({status}): {str(processed)[:200]}"
        embedded = vllm_counter(ctx, model.alias, "vllm:prompt_tokens_total") - tokens
        assert embedded > 500, f"{model.alias} embedded only {embedded:.0f} tokens for the upload"
        status, found = http("POST", f"{ctx.webui}/api/v1/retrieval/query/doc", key=token, body={
            "collection_name": f"file-{file_id}", "query": "What is the code of the vault in the old mill?", "k": 1})
        top = ((found.get("documents") or [[]])[0] or [""])[0] if isinstance(found, dict) else ""
        assert status == 200 and code in top, f"search found the wrong chunk ({status}): {str(top)[:120]!r}"
        status, reply = http("POST", f"{ctx.webui}/api/chat/completions", key=token, timeout=1500, body={
            "model": chat_model, "stream": False, "files": [{"type": "file", "id": file_id}],
            "messages": [{"role": "user", "content": "What is the code of the vault in the old mill? "
                                                     "Answer with the code only."}]})
        answer = ((reply.get("choices") or [{}])[0].get("message") or {}).get("content") or "" if status == 200 else ""
        assert code in answer, f"the chat did not answer from the file ({status}): {str(reply)[:200]!r}"
    finally:  # never leave the test file in the user's Open WebUI, even when the upload itself failed
        if file_id is None:
            status, found = http("GET", f"{ctx.webui}/api/v1/files/search?filename={name}&content=false", key=token)
            file_id = found[0]["id"] if status == 200 and isinstance(found, list) and found else None
        if file_id is not None:
            removed = http("DELETE", f"{ctx.webui}/api/v1/files/{file_id}", key=token)[0]
    assert removed == 200, f"deleting the test file {name} answered {removed}"
    assert ctx.running() == before, f"document chat reloaded a chat model: {before} -> {ctx.running()}"
    return (f"{model.alias} embedded the upload ({embedded:.0f} tokens), search found the chunk, "
            f"{chat_model} answered from it, file deleted")


def test_swap(ctx):
    """Swap to every other chat model and back, sampling memory headroom throughout. The embedding models
    are loaded first and must stay loaded, and answer, beside every chat model."""
    home = ctx.model if ctx.model in ctx.registry.models else ctx.registry.default
    others = [a for a in ctx.registry.models if a != home]
    if not others:
        return "skipped: only one chat model"
    beside = list(ctx.registry.embedding_models)
    for alias in beside:  # loads it if something unloaded it
        embed(ctx, alias, ["warm-up"])
    low, settled, timings, done = [meminfo()["MemAvailable"]], [], [], threading.Event()

    def sample():
        while not done.wait(0.5):
            low[0] = min(low[0], meminfo()["MemAvailable"])

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    try:
        for alias in [*others, home]:
            start = time.monotonic()
            r = ctx.client.chat.completions.create(model=alias, max_tokens=3,
                                                   messages=[{"role": "user", "content": "Say OK."}])
            assert r.choices, f"{alias} gave no answer"
            timings.append(f"{alias} {time.monotonic() - start:.0f}s")
            # Background tasks must follow whatever is loaded, not pull the default back in.
            ctx.client.chat.completions.create(model=CURRENT, max_tokens=3,
                                               messages=[{"role": "user", "content": "Say OK."}])
            assert ctx.running() == [alias], f"`{CURRENT}` swapped {alias} out: {ctx.running()}"
            gone = set(beside) - set(ctx.running(every=True))
            assert not gone, f"loading {alias} unloaded {sorted(gone)}"
            for embedder in beside:  # what document chat does next to the model: no swap either way
                embed(ctx, embedder, PASSAGES)
            assert ctx.running() == [alias], f"an embedding request swapped {alias} out: {ctx.running()}"
            time.sleep(60)  # the 10 GiB rule applies 60 s after a model reports healthy
            settled.append(meminfo()["MemAvailable"])
    finally:
        done.set()
        sampler.join()
    assert min(settled) >= 10, f"MemAvailable {min(settled):.1f} GiB 60 s after a load"
    assert low[0] >= 10, f"MemAvailable fell to {low[0]:.1f} GiB during a swap"
    return (f"swaps: {', '.join(timings)}; lowest MemAvailable {low[0]:.1f} GiB during swaps, "
            f"{min(settled):.1f} GiB 60 s after each load"
            + (f"; {', '.join(beside)} stayed loaded and answered beside each" if beside else ""))


TESTS = [  # (milestone, test); `swap` is slow and runs only when asked for with -k
    ("M1", test_models_auth), ("M1", test_stream_chat), ("M1", test_tool_call), ("M1", test_multi_turn),
    ("M1", test_prefix_replay), ("M1", test_exposure), ("M2", test_webui), ("M2", test_thinking),
    ("M3", test_variant), ("M3", test_current_selector), ("M3", test_responses_api), ("M3", test_messages_api),
    ("M3", test_effort), ("M3", test_api), ("M3", test_chat), ("M6", test_embeddings), ("M6", test_documents),
    ("M4", test_swap),
]
# What `sewshi accept --model <an embedding model>` runs: the rest needs a chat model.
EMBEDDING_TESTS = {"models_auth", "exposure", "embeddings", "documents", "swap"}


def main(args):
    registry = load()
    ctx = Context(args.base_url, registry.model(args.model or registry.default).alias, registry)
    embedding = ctx.model in registry.embedding_models
    failed = ran = 0
    print(f"Testing {ctx.model} through {ctx.base_url}")
    for milestone, test in TESTS:
        name = test.__name__.removeprefix("test_")
        if (args.only and args.only not in name) or (not args.only and name == "swap"):
            continue
        if embedding and name not in EMBEDDING_TESTS:
            continue
        ran += 1
        start = time.monotonic()
        try:
            verdict, detail = "PASS", test(ctx)
        except (Exception, SystemExit) as error:  # report every failure, keep going
            verdict, detail = "FAIL", f"{type(error).__name__}: {error}"
            failed += 1
        print(f"{verdict}  [{milestone}] {name:16} {time.monotonic() - start:6.1f}s  {detail}", flush=True)
    if not ran:
        applicable = sorted(EMBEDDING_TESTS) if embedding else [t.__name__.removeprefix("test_") for _, t in TESTS]
        raise SystemExit(f"no test matches -k {args.only!r} for {ctx.model}; its tests: {', '.join(applicable)}")
    if failed:
        raise SystemExit(f"{failed} test(s) failed")


def bench_embeddings(args, model):
    """Embedding latency and throughput, one request at a time: a search query, a batch of 32 passages of
    about 350 tokens (Open WebUI sends 32 chunks of about 250) and one text of about 11K tokens (less on
    a model with a shorter context)."""
    url, key = f"{args.base_url.rstrip('/')}/embeddings", api_key()

    def post(texts):
        start = time.monotonic()
        status, reply = http("POST", url, key=key, timeout=1500, body={"model": model.alias, "input": texts})
        if status != 200:
            raise SystemExit(f"{model.alias}: HTTP {status}: {str(reply)[:300]}")
        return time.monotonic() - start, reply["usage"]["prompt_tokens"]

    post(["warm-up"])
    # A unique first line in every input defeats any prefix cache: each run embeds new text.
    sentences = lambda n: " ".join(f"Meter M{j:04d} read {j * 7919 % 100000} litres on day {j % 31 + 1}." for j in range(n))
    cases = {
        "query": (lambda run: [f"{model.query_prefix}Run {run} at {time.time()}: which meter read the most?"],
                  args.runs * 10),
        "batch": (lambda run: [f"Passage {i} of run {run} at {time.time()}. "
                               f"{sentences(min(17, (model.max_model_len - 40) // 21))}" for i in range(32)],
                  args.runs),
        # About 20 tokens a sentence: 560 is ~11K tokens, cut to fit a shorter context.
        "long": (lambda run: [f"Run {run} at {time.time()}.\n{sentences(min(560, model.max_model_len * 9 // 10 // 21))}"],
                 args.runs),
    }
    for label, (texts, runs) in cases.items():
        times, tokens = [], 0
        for run in range(runs):
            seconds, tokens = post(texts(run))
            times.append(seconds)
        middle = statistics.median(times)
        print(f"{model.alias} {label:5} {tokens:5} tok: {middle:6.3f}s, {tokens / middle:7.0f} tok/s "
              f"(median of {runs}, range {min(times):.3f}-{max(times):.3f}s)", flush=True)


def bench(args):
    """Single-user latency: time to first token and decode speed, short and 8K-token prompts (embedding
    models: query latency and indexing throughput)."""
    registry = load()
    model = args.model or registry.default
    if model in registry.embedding_models:
        return bench_embeddings(args, registry.embedding_models[model])
    client = openai_client(args.base_url, api_key())
    client.chat.completions.create(model=model, max_tokens=3, messages=[{"role": "user", "content": "hi"}])
    long_doc = "\n".join(f"Line {i}: the quick brown fox jumps over the lazy dog {i}." for i in range(450))
    prompts = {"short": "Write a 400-word story about a lighthouse keeper.",
               "long": long_doc + "\n\nSummarise the text above in 400 words."}
    for label, prompt in prompts.items():
        ttfts, speeds, prompt_tokens = [], [], 0
        for run in range(args.runs):
            # A unique first line defeats the prefix cache, so every run measures a cold prefill.
            text = f"Run {run} at {time.time()}.\n{prompt}"
            start, first, usage = time.monotonic(), None, None
            stream = client.chat.completions.create(
                model=model, max_tokens=512, temperature=0.6, stream=True, stream_options={"include_usage": True},
                messages=[{"role": "user", "content": text}])
            for chunk in stream:
                if chunk.usage:
                    usage = chunk.usage
                if chunk.choices and first is None:
                    delta = chunk.choices[0].delta
                    if delta.content or reasoning_of(delta):
                        first = time.monotonic()
            end = time.monotonic()
            ttfts.append(first - start)
            speeds.append((usage.completion_tokens - 1) / (end - first))
            prompt_tokens = usage.prompt_tokens
        # Speculative decoding makes speed depend on the text, so show the spread, not just the median.
        print(f"{model} {label:5} prompt {prompt_tokens:5} tok: TTFT {statistics.median(ttfts):5.2f}s, "
              f"decode {statistics.median(speeds):6.1f} tok/s (median of {args.runs}, "
              f"range {min(speeds):.1f}-{max(speeds):.1f})", flush=True)
