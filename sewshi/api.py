"""Talking to llama-swap's OpenAI-compatible API: `sewshi api`, and what `use` and `chat` share.

`sewshi api` shows one model at one thinking level as the HTTP request, a curl command and Python code,
or sends it. A thinking level is nothing but extra request-body fields (the registry's `thinking` map),
so the snippets carry them verbatim: top-level JSON for curl, `extra_body` for the OpenAI Python SDK.
For an embedding model it shows the /v1/embeddings request instead: a document as it is, or a search
query behind the model's instruction (`--query`). Snippets name `$SEWSHI_API_KEY` when a key is required
and never contain its value. `running()` and `use()` ask llama-swap what is loaded and load a model.
"""

import http.client as http_client
import json
import os
import shlex
import sys
import time
import urllib.error
import urllib.request

from .registry import CURRENT, LEVELS, LOCAL_URL, load
from .system import api_key, http

PROMPT = "In one sentence, what are you good at?"
# What `sewshi api embed` embeds when no -p is given: a passage, and a query that should find it.
DOCUMENT = "sewshi serves open-weight language models from a DGX Spark to every device on the tailnet."
QUERY = "Which machine runs the models?"
# Fields the OpenAI SDK takes as keyword arguments; everything else rides in extra_body.
STANDARD = ("model", "messages", "max_tokens", "stream", "stream_options")


def resolve_level(model, name):
    """A thinking level by its key or its slider label (`off` = `instant`); None = the model's default."""
    if name is None:
        return None
    wanted = name.strip().lower()
    if not model.thinking and wanted == "high":  # High is every model's own default
        return None
    for key, label in LEVELS.items():
        if wanted in (key, label.lower()) and key in model.thinking:
            return key
    offered = ", ".join(LEVELS[k].lower() for k in model.thinking) or "none (no thinking levels)"
    raise SystemExit(f"{model.alias} has no {name!r} thinking level; it offers: {offered}")


def lookup(registry, name):
    """(model, fixed level) for a model, a variant (`coder-instant`) or `current` (None, None)."""
    if name in registry.models:
        return registry.models[name], None
    if name in registry.embedding_models:
        raise SystemExit(f"{name} is an embedding model: it answers /v1/embeddings, not chats "
                         f"(`sewshi api {name}` shows the request)")
    for model in registry.models.values():
        if name in model.variant_levels:
            return model, model.variant_levels[name]
    if name == CURRENT:
        return None, None
    raise SystemExit(f"Unknown model {name!r}; known: {', '.join(registry.aliases())}")


def request(registry, name, level=None, prompt=PROMPT, system=None, max_tokens=None, stream=False):
    """The chat-completion body for a model, variant or `current`, at one thinking level."""
    model, fixed = lookup(registry, name)
    if level and name not in registry.models:
        raise SystemExit(f"{name} has a fixed level; name its model with -e instead, e.g. "
                         f"sewshi api {model.alias if model else registry.default} -e {level}")
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    body = {"model": name, "messages": messages}
    # Reasoning models can spend a small budget on thinking alone, so ask for the model's full output
    # limit. `current` may be any model (super's context is 16K), so it keeps the server's default.
    if max_tokens or model:
        body["max_tokens"] = max_tokens or model.max_output
    if stream:
        body.update(stream=True, stream_options={"include_usage": True})
    if name in registry.models:  # a variant's fields are added by llama-swap, not the client
        body.update(model.thinking.get(resolve_level(model, level), {}))
    return body


def embedding_request(registry, name, text=None, query=False, dimensions=None):
    """The /v1/embeddings body for an embedding model: one document as it is, or one search query behind
    the model's instruction, which is how it was trained to tell the two apart."""
    model = registry.embedding_models[name]
    text = (QUERY if query else DOCUMENT) if text is None else text
    body = {"model": name, "input": [model.query_prefix + text if query else text]}
    if dimensions is not None:
        body["dimensions"] = dimensions
    return body


def endpoint(body):
    """Where a body goes: embeddings carry `input`, chats `messages`."""
    return "embeddings" if "input" in body else "chat/completions"


def as_json(body):
    return json.dumps(body, indent=2, ensure_ascii=False)


def as_curl(base_url, body, key_required):
    parts = [f"curl {'-N ' if body.get('stream') else ''}{shlex.quote(f'{base_url}/{endpoint(body)}')}",
             "-H 'Content-Type: application/json'"]
    if key_required:
        parts.append('-H "Authorization: Bearer $SEWSHI_API_KEY"')
    parts.append(f"-d {shlex.quote(json.dumps(body, ensure_ascii=False))}")
    return " \\\n  ".join(parts)


def py(value):
    """A Python literal for a JSON value (double-quoted strings, True/False/None)."""
    if isinstance(value, dict):
        return "{" + ", ".join(f"{py(k)}: {py(v)}" for k, v in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(py(v) for v in value) + "]"
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    return repr(value)


def as_python(base_url, body, key_required):
    kwargs = {k: v for k, v in body.items() if k in STANDARD or endpoint(body) == "embeddings"}
    extra = {k: v for k, v in body.items() if k not in kwargs}
    call = [f"    {k}={py(v)}," for k, v in kwargs.items()]
    if extra:
        call.append(f"    extra_body={py(extra)},  # the thinking level")
    key = 'os.environ["SEWSHI_API_KEY"])' if key_required else '"none")  # no key needed'
    lines = (["import os", ""] if key_required else []) + [
        "from openai import OpenAI",
        "",
        f"client = OpenAI(base_url={py(base_url)}, api_key={key}",
    ]
    if endpoint(body) == "embeddings":
        return "\n".join(lines + ["response = client.embeddings.create(", *call, ")",
                                  "vector = response.data[0].embedding  # unit length: a dot product compares two",
                                  "print(len(vector), vector[:4])"])
    if body.get("stream"):
        return "\n".join(lines + ["stream = client.chat.completions.create(", *call, ")", "for chunk in stream:",
                                  "    if chunk.choices:  # delta.reasoning carries the thinking, if any",
                                  '        print(chunk.choices[0].delta.content or "", end="", flush=True)',
                                  "print()"])
    return "\n".join(lines + ["response = client.chat.completions.create(", *call, ")",
                              "message = response.choices[0].message",
                              "print(message.content)",
                              '# The thinking, when there is any: getattr(message, "reasoning", None)'])


def send(base_url, body, key=None, out=sys.stdout):
    """POST the body and show what comes back: the response JSON, or the stream as it arrives. Any
    error (an HTTP status, an error inside the stream, a cut connection) exits non-zero with it."""
    headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
    req = urllib.request.Request(f"{base_url}/{endpoint(body)}", data=json.dumps(body).encode(),
                                 headers=headers, method="POST")
    try:
        start = time.monotonic()
        with urllib.request.urlopen(req, timeout=1500) as response:
            if body.get("stream"):
                show_stream(response, out)
            else:
                raw = response.read()
                try:
                    reply = json.loads(raw)
                except ValueError:
                    raise SystemExit(f"Not JSON: {raw[:500].decode(errors='replace')}") from None
                if endpoint(body) == "embeddings":
                    show_vectors(reply, time.monotonic() - start, out)
                else:
                    print(json.dumps(reply, indent=2, ensure_ascii=False), file=out)
    except urllib.error.HTTPError as error:
        raise SystemExit(f"HTTP {error.code}: {error.read().decode(errors='replace')[:2000]}") from None
    except urllib.error.URLError as error:
        raise SystemExit(f"Cannot reach {base_url}: {error.reason}") from None
    except BrokenPipeError:  # stdout closed early (`... --send | head`): stop quietly
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        raise SystemExit(0) from None
    except (http_client.HTTPException, ConnectionError, TimeoutError) as error:
        raise SystemExit(f"Connection to {base_url} failed: {error!r}") from None


def show_vectors(reply, seconds, out):
    """An embeddings response, without thousands of numbers: each vector's length, norm and first values."""
    try:
        rows = sorted(reply["data"], key=lambda row: row["index"])
        vectors = [row["embedding"] for row in rows]
    except (KeyError, TypeError):
        raise SystemExit(f"Unexpected response: {json.dumps(reply)[:500]}") from None
    for i, vector in enumerate(vectors):
        if not isinstance(vector, list):  # encoding_format base64
            print(f"[{i}] {len(vector)} characters of base64", file=out)
            continue
        norm = sum(x * x for x in vector) ** 0.5
        head = ", ".join(f"{x:.4f}" for x in vector[:4])
        print(f"[{i}] {len(vector)} numbers, length {norm:.3f}: [{head}, ...]", file=out)
    usage = reply.get("usage") or {}
    print(f"[{reply.get('model')}: {usage.get('prompt_tokens', '?')} tokens in {seconds:.2f}s]", file=out)


def show_stream(response, out):
    """Print server-sent events: the thinking dimmed, then the answer, then the token counts. llama-swap
    commits HTTP 200 before a cold model has started, so a failed start arrives inside the stream: as
    an `error` event, or as the upstream's error body appended raw."""
    start, usage, finish, thinking, done = time.monotonic(), None, None, False, False
    for raw in response:
        line = raw.decode(errors="replace").rstrip("\r\n")
        if not line or line.startswith((":", "event:", "id:", "retry:")):
            continue
        if not line.startswith("data:"):
            rest = response.read().decode(errors="replace")
            raise SystemExit(f"\nError from the server: {(line + rest).strip()[:2000]}")
        data = line[5:].strip()
        if data == "[DONE]":
            done = True
            break
        try:
            chunk = json.loads(data)
        except ValueError:
            raise SystemExit(f"\nError from the server: {data[:2000]}") from None
        if chunk.get("error"):
            error = chunk["error"]
            raise SystemExit(f"\nError from the server: {error.get('message', error) if isinstance(error, dict) else error}")
        usage = chunk.get("usage") or usage
        for choice in chunk.get("choices", []):
            finish = choice.get("finish_reason") or finish
            delta = choice.get("delta") or {}
            reasoning = delta.get("reasoning") or delta.get("reasoning_content")
            if reasoning:
                thinking = True
                print(f"\033[2m{reasoning}\033[0m" if out.isatty() else reasoning, end="", file=out, flush=True)
            if delta.get("content"):
                if thinking:
                    print("\n", file=out)
                    thinking = False
                print(delta["content"], end="", file=out, flush=True)
    print(file=out)
    if not done:
        raise SystemExit("The stream ended early (the model was unloaded, or llama-swap restarted).")
    if finish == "length":
        print("[stopped at max_tokens; reasoning models may need a larger limit]", file=out)
    if usage:
        print(f"[{usage['prompt_tokens']} prompt + {usage['completion_tokens']} completion tokens "
              f"in {time.monotonic() - start:.1f}s]", file=out)


def describe_embedding(registry, name, body, base_url, key_required):
    """The header above an embedding model's snippets: what comes back, and how queries differ."""
    model = registry.embedding_models[name]
    size = body.get("dimensions") or model.dimensions
    lines = [f"{model.title}: each input becomes {size} numbers of length 1, so a dot product compares two "
             "(the higher, the closer in meaning)"]
    if model.query_prefix:
        asked = body["input"][0].startswith(model.query_prefix)
        lines.append(("This input is a search query: it starts with the model's instruction" if asked
                      else "This input is a document: documents go in as they are; search queries start with "
                           "the model's instruction (--query adds it)") + f": {json.dumps(model.query_prefix)}")
    lines.append(f"POST {base_url}/embeddings  (OpenAI-compatible; "
                 + ("Authorization: Bearer $SEWSHI_API_KEY)" if key_required else "no API key needed)"))
    return "\n".join(lines)


def describe(registry, name, body, base_url, key_required):
    """The header above the snippets: what is asked for, where, and the other ways to say it."""
    if name in registry.embedding_models:
        return describe_embedding(registry, name, body, base_url, key_required)
    model, fixed = lookup(registry, name)
    fields = {k: v for k, v in body.items() if k not in STANDARD}
    lines = []
    if model is None:
        lines.append(f"{CURRENT}: whatever model is loaded, in its fastest mode; it never causes a swap")
    elif fixed:
        lines.append(f"{name}: {model.title} at thinking {LEVELS[fixed]}; llama-swap adds "
                     f"{json.dumps(model.thinking[fixed])} itself")
    elif model.thinking:
        level = next((k for k, v in model.thinking.items() if v == fields), "high")
        lines.append(f"{model.title}, thinking {LEVELS[level]}"
                     + (f": adds {json.dumps(fields)}" if fields else " (its default: adds nothing)"))
        choices = ", ".join(LEVELS[k].lower() + (" (default)" if k == "high" else "") for k in model.thinking)
        lines.append(f"Levels: {choices}; pick one with -e")
        same = [v for v, lvl in model.variant_levels.items() if lvl == level]
        if same:
            lines.append(f"Same level by name: \"model\": \"{same[0]}\" (llama-swap adds the fields)")
    else:
        lines.append(model.title)
    lines.append(f"POST {base_url}/chat/completions  (OpenAI-compatible; "
                 + ("Authorization: Bearer $SEWSHI_API_KEY)" if key_required else "no API key needed)"))
    return "\n".join(lines)


def running():
    """Models llama-swap has loaded or is loading (asked on loopback), embedding models included."""
    status, body = http("GET", LOCAL_URL.removesuffix("/v1") + "/running", key=api_key())
    return [r["model"] for r in body.get("running", [])] if status == 200 and isinstance(body, dict) else []


def router_up():
    """Whether llama-swap answers at all (its /running is empty both when nothing is loaded and when it is down)."""
    return http("GET", LOCAL_URL.removesuffix("/v1") + "/health", timeout=10)[0] == 200


def use(name, out=sys.stdout):
    """Load a model or variant now and warm it: a chat model with a 3-token answer (it swaps out the chat
    model that runs), an embedding model with one embedding (it loads beside the chat model)."""
    if not router_up():
        raise SystemExit("llama-swap is not running; start it with `sewshi up`")
    if name in load().embedding_models:
        print(f"Loading {name} beside the chat model...", file=out, flush=True)
        path, warm = "embeddings", {"model": name, "input": ["warm-up"]}
    else:
        print(f"Loading {name} (a swap can take a few minutes)...", file=out, flush=True)
        path, warm = "chat/completions", {"model": name, "max_tokens": 3, "stream": False,
                                          "messages": [{"role": "user", "content": "Say OK."}]}
    start = time.monotonic()
    status, body = http("POST", f"{LOCAL_URL}/{path}", key=api_key(), timeout=1500, body=warm)
    if status != 200:
        raise SystemExit(f"{name} failed to load ({status}): {str(body)[:500]}")
    print(f"{name} is ready ({time.monotonic() - start:.0f}s).", file=out, flush=True)
