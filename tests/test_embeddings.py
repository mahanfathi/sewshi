"""Embedding models: a registry section of their own, served beside the chat models, never offered as one.

A fixture adds `embed` (and, where a second one matters, `embed-small`) to a copy of the real registry,
so these checks hold whatever config/models.yaml lists today."""

import copy
import io
import json
import shlex
import shutil
import subprocess
import sys
import types

import pytest
import yaml

from sewshi import api, chat, cli, clients, complete, render, webui
from sewshi.registry import CURRENT, REGISTRY as REGISTRY_FILE, load

BASE = "https://spark.example.com:8443/v1"
PREFIX = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
ENTRY = {
    "name": "Qwen3 Embedding 4B",
    "description": "Text to vectors, for search and document chat.",
    "repo": "Qwen/Qwen3-Embedding-4B",
    "revision": "5cf2132abc99cad020ac570b19d031efec650f2b",
    "image": "vllm-0.32.0",
    "gpu_memory_utilization": 0.08,
    "kv_cache_gib": 4.5,
    "max_model_len": 32768,
    "dimensions": 2560,
    "query_prefix": PREFIX,
    "args": ["--max-num-seqs", 32, "--max-num-batched-tokens", 16384, "--hf-overrides", '{"is_matryoshka":true}',
             "--load-format", "fastsafetensors"],
}


def registry_with(tmp_path, mutate=lambda raw: None, **entries):
    raw = yaml.safe_load(REGISTRY_FILE.read_text())
    raw["embedding_models"] = copy.deepcopy(entries or {"embed": ENTRY})
    mutate(raw)
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return load(path)


@pytest.fixture
def registry(tmp_path):
    return registry_with(tmp_path)


# The registry.

def test_an_embedding_model_is_served_but_never_a_chat_model(registry):
    embed = registry.embedding_models["embed"]
    assert embed.kind == "embedding" and embed.dimensions == 2560 and embed.query_prefix == PREFIX
    assert "embed" not in registry.models and registry.model("embed") is embed
    assert list(registry.served)[-1] == "embed" and registry.aliases()[-2:] == ["embed", CURRENT]
    assert not embed.agents and not embed.thinking and not embed.capabilities


@pytest.mark.parametrize("mutate, message", [
    (lambda r: r["embedding_models"]["embed"].update(thinking={"high": {}}), "only apply to chat models"),
    (lambda r: r["embedding_models"]["embed"].update(max_output=10), "only apply to chat models"),
    (lambda r: r["embedding_models"]["embed"].update(tool_parser="qwen3_coder"), "only apply to chat models"),
    (lambda r: r["embedding_models"]["embed"].pop("dimensions"), "dimensions must be"),
    (lambda r: r["embedding_models"]["embed"].update(revision="main"), "full 40-char sha"),
    (lambda r: r["embedding_models"]["embed"]["args"].extend(["--reasoning-parser", "qwen3"]), "only apply to chat"),
    (lambda r: r["embedding_models"]["embed"]["args"].extend(["--runner", "generate"]), "registry fields"),
    (lambda r: r["embedding_models"]["embed"].update(gpu_memory_utilization=0.3), "adds up to 0.30"),
    (lambda r: r["embedding_models"]["embed"]["args"].extend(["--pooler-config", "{bad json"]), "takes a JSON object"),
    (lambda r: r["embedding_models"]["embed"]["args"].append("--hf-overrides={is_matryoshka: true}"), "takes a JSON object"),
    (lambda r: r["embedding_models"]["embed"]["args"].extend(["--hf-overrides", "[1, 2]"]), "takes a JSON object"),
    (lambda r: r["models"]["coder"].update(dimensions=8), "belong to embedding_models"),
    (lambda r: r["embedding_models"].update(coder=copy.deepcopy(ENTRY), embed=None) or r["embedding_models"].pop("embed"),
     "used twice"),
    (lambda r: r["embedding_models"].update(current=r["embedding_models"].pop("embed")), "used twice"),
    (lambda r: r.update(default="embed"), "is not a model"),
])
def test_the_registry_keeps_the_two_kinds_apart(tmp_path, mutate, message):
    with pytest.raises(SystemExit, match=message):
        registry_with(tmp_path, mutate)


# What runs.

def test_vllm_pools_the_checkpoint_into_vectors(registry):
    argv = render.docker_run(registry, registry.embedding_models["embed"])
    assert argv[argv.index("--runner") + 1] == "pooling" and argv[argv.index("--convert") + 1] == "embed"
    assert argv[argv.index("--served-model-name") + 1] == "embed"
    assert argv[argv.index("-p") + 1] == "127.0.0.1:${PORT}:8000" and "HF_HUB_OFFLINE=1" in argv
    for flag in ("--tool-call-parser", "--reasoning-parser", "--speculative-config", "--chat-template"):
        assert flag not in argv


def test_llama_swap_keeps_the_embedding_models_beside_every_chat_model(registry):
    config = render.llama_swap_config(registry)
    assert config["hooks"]["on_startup"]["preload"] == [registry.default, "embed"]  # chat first
    assert set(config["hooks"]["on_startup"]["preload"]) <= set(config["models"])  # typos are dropped silently
    sets = config["routing"]["router"]["settings"]["matrix"]["sets"]
    assert config["routing"]["router"]["use"] == "matrix" and list(sets) == [render.BESIDE]
    # -validate misses a model in no set (it would run alone and unload the embedding models).
    chat, _, embedding = sets[render.BESIDE].partition(") & ")
    assert chat.lstrip("(").split(" | ") == list(registry.models) and embedding.split(" & ") == ["embed"]
    entry = config["models"]["embed"]
    assert "unlisted" not in entry and entry["useModelName"] == "embed"  # the dashboard lists it
    assert entry["concurrencyLimit"] > 10 and entry["capabilities"]["disableAuto"] is True
    assert entry["metadata"] == {"repo": "Qwen/Qwen3-Embedding-4B", "kind": "embedding", "dimensions": 2560}
    assert "filters" not in entry and "out" not in entry["capabilities"]
    assert CURRENT not in config["models"] and "embed" not in config["selectors"][CURRENT]["targets"]
    assert shlex.split(entry["cmd"]) == render.docker_run(registry, registry.embedding_models["embed"])


def test_without_embedding_models_nothing_changes(tmp_path):
    plain = registry_with(tmp_path, lambda raw: raw.pop("embedding_models"))
    config = render.llama_swap_config(plain)
    assert "routing" not in config and config["hooks"]["on_startup"]["preload"] == [plain.default]


def test_the_rendered_config_passes_llama_swaps_own_check(registry, tmp_path):
    if not registry.llama_swap_bin.exists():
        pytest.skip("llama-swap is not installed")
    path = tmp_path / "llama-swap.yaml"
    path.write_text(render.files(registry)[render.LLAMA_SWAP_CONFIG])
    render.validate(registry, path)  # raises with llama-swap's complaint


# The API and `sewshi api`.

def run_python(snippet, monkeypatch):
    """Execute a generated snippet against a stub OpenAI client; return the embeddings call it makes."""
    sent = {}

    class Embeddings:
        def create(self, **kwargs):
            sent.update(kwargs)
            return types.SimpleNamespace(data=[types.SimpleNamespace(embedding=[0.6, 0.8])])

    class OpenAI:
        def __init__(self, base_url, api_key):
            sent["__client__"] = (base_url, api_key)
            self.embeddings = Embeddings()

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=OpenAI))
    monkeypatch.setenv("SEWSHI_API_KEY", "test-only-marker")
    exec(compile(snippet, "<snippet>", "exec"), {})
    return sent


@pytest.mark.parametrize("query", [False, True])
@pytest.mark.parametrize("dimensions", [None, 256])
@pytest.mark.parametrize("text", [None, "it's \"quoted\" $HOME `id`\nline two"])
def test_snippets_send_the_same_embeddings_request(registry, monkeypatch, query, dimensions, text):
    body = api.embedding_request(registry, "embed", text, query, dimensions)
    expected = (api.QUERY if query else api.DOCUMENT) if text is None else text
    assert body["input"] == [(PREFIX if query else "") + expected] and body["model"] == "embed"
    assert body.get("dimensions") == dimensions
    assert api.endpoint(body) == "embeddings"
    curl = api.as_curl(BASE, body, key_required=False)
    assert f"{BASE}/embeddings" in curl
    stub = 'curl() { for a in "$@"; do printf "%s\\0" "$a"; done; }; '
    out = subprocess.run(["sh", "-c", stub + curl], capture_output=True, timeout=10)
    argv = out.stdout.split(b"\0")
    assert json.loads(argv[argv.index(b"-d") + 1]) == body
    sent = run_python(api.as_python(BASE, body, key_required=False), monkeypatch)
    assert sent.pop("__client__") == (BASE, "none") and sent == body


def test_shorter_vectors_only_where_the_recipe_allows_them(tmp_path, registry, monkeypatch):
    assert registry.embedding_models["embed"].shorter_vectors is True
    without = registry_with(tmp_path, lambda raw: raw["embedding_models"]["embed"].update(args=["--max-num-seqs", 8]))
    listed = registry_with(tmp_path, lambda raw: raw["embedding_models"]["embed"].update(
        args=["--hf-overrides", {"matryoshka_dimensions": [256, 1024]}]))  # a YAML mapping: rendered as JSON
    assert without.embedding_models["embed"].shorter_vectors is False
    assert listed.embedding_models["embed"].shorter_vectors == [256, 1024]
    assert '{"matryoshka_dimensions":[256,1024]}' in listed.embedding_models["embed"].args
    for chosen, argv, message in ((without, ["--dimensions", "256"], "refuses --dimensions"),
                                  (listed, ["--dimensions", "512"], r"must be \[256, 1024\]")):
        monkeypatch.setattr(cli, "load", lambda: chosen)
        with pytest.raises(SystemExit, match=message):
            cli.main(["api", "embed", *argv])


def test_a_flag_written_with_an_equals_sign_counts_too(tmp_path):
    equals = registry_with(tmp_path, lambda raw: raw["embedding_models"]["embed"].update(
        args=["--max-num-seqs", 8, '--hf-overrides={"is_matryoshka":true}']))
    assert equals.embedding_models["embed"].shorter_vectors is True


def test_the_header_says_how_queries_differ_from_documents(registry):
    document = api.embedding_request(registry, "embed")
    query = api.embedding_request(registry, "embed", query=True)
    text = api.describe(registry, "embed", document, BASE, key_required=False)
    assert "2560 numbers" in text and "a document" in text and f"{BASE}/embeddings" in text
    assert "--query adds it" in text and json.dumps(PREFIX) in text
    assert "a search query" in api.describe(registry, "embed", query, BASE, key_required=True)
    assert "256 numbers" in api.describe(registry, "embed", api.embedding_request(registry, "embed", dimensions=256),
                                         BASE, key_required=False)


def test_embedding_models_answer_no_chats(registry):
    with pytest.raises(SystemExit, match="embedding model: it answers /v1/embeddings"):
        api.request(registry, "embed")


@pytest.fixture
def cli_registry(registry, monkeypatch):
    monkeypatch.setattr(cli, "load", lambda: registry)
    return registry


@pytest.mark.parametrize("argv, message", [
    (["api", "embed", "--dimensions", "0"], "between 1 and 2560"),
    (["api", "embed", "--dimensions=-5"], "between 1 and 2560"),
    (["api", "embed", "--dimensions", "4096"], "between 1 and 2560"),
    (["api", "coder", "--dimensions", "0"], "only apply to embedding models"),
    (["api", "embed", "-e", "low"], "-e only apply to chat models"),
    (["api", "embed", "--stream", "--system", "x"], "--system, --stream only apply"),
    (["api", "coder", "--query"], "only apply to embedding models"),
    (["api", "coder", "--dimensions", "8"], "only apply to embedding models"),
])
def test_sewshi_api_refuses_what_does_not_apply(cli_registry, argv, message):
    with pytest.raises(SystemExit, match=message):
        cli.main(argv)


@pytest.mark.parametrize("text", ["it's $HOME", "-x", "--help"])
def test_the_send_hint_repeats_an_embeddings_request_exactly(cli_registry, monkeypatch, capsys, text):
    sent = []
    monkeypatch.setattr(api, "send", lambda base_url, body, key=None: sent.append((base_url, body)))
    cli.main(["api", "embed", "--query", f"--prompt={text}", "--dimensions", "512", "--local"])
    printed = capsys.readouterr().out
    hint = printed.strip().splitlines()[-1]
    assert hint.startswith("sewshi api embed ") and hint.endswith("--send")
    cli.main(shlex.split(hint)[1:])
    assert sent == [("http://127.0.0.1:9292/v1", api.embedding_request(cli_registry, "embed", text, True, 512))]


@pytest.mark.parametrize("shell", ["sh", "zsh"])
def test_the_curl_snippet_quotes_its_url(registry, shell):
    if not shutil.which(shell):
        pytest.skip(f"{shell} is not installed")
    body = api.embedding_request(registry, "embed")
    stub = 'curl() { printf "%s" "$1"; }; '
    url = "http://[::1]:9292/v1"
    out = subprocess.run([shell, "-c", stub + api.as_curl(url, body, key_required=False)], capture_output=True,
                         text=True, timeout=10)
    assert out.stdout == f"{url}/embeddings", (shell, out.stderr)


class Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_send_shows_each_vector_without_printing_thousands_of_numbers(registry, monkeypatch):
    body = api.embedding_request(registry, "embed")
    reply = {"model": "embed", "data": [{"index": 1, "embedding": [0.0, 1.0] + [0.0] * 2558},
                                        {"index": 0, "embedding": [0.6, 0.8] + [0.0] * 2558}],
             "usage": {"prompt_tokens": 17}}
    seen = {}

    def urlopen(req, timeout):
        seen.update(url=req.full_url, body=json.loads(req.data))
        return Response(json.dumps(reply).encode())
    monkeypatch.setattr(api.urllib.request, "urlopen", urlopen)
    out = io.StringIO()
    api.send(BASE, body, out=out)
    lines = out.getvalue().splitlines()
    assert seen == {"url": f"{BASE}/embeddings", "body": body}
    assert lines[0] == "[0] 2560 numbers, length 1.000: [0.6000, 0.8000, 0.0000, 0.0000, ...]"
    assert lines[1].startswith("[1] 2560 numbers") and lines[2].startswith("[embed: 17 tokens in ")
    assert len(out.getvalue()) < 500


# Tab completion.

@pytest.fixture
def completing(registry, monkeypatch):
    complete.registry.cache_clear()
    monkeypatch.setattr(complete, "registry", lambda: registry)
    monkeypatch.setattr(complete, "loaded", lambda: ())
    return registry


def offered(*before, typed=""):
    return [value for value, _ in complete.complete(cli.build_parser(), list(before), typed).items]


def test_tab_offers_the_embedding_model_where_it_applies(completing, monkeypatch):
    chat_models = list(completing.models)
    for line in (["use"], ["unload"], ["download"], ["bench"], ["accept", "--model"]):
        assert offered(*line) == chat_models + ["embed"], line
    assert offered("api") == chat_models + ["embed", CURRENT]
    assert "embed" not in offered("chat")
    notes = dict(complete.complete(cli.build_parser(), ["use"], "").items)
    assert notes["embed"] == "Qwen3 Embedding 4B · embeddings"
    monkeypatch.setattr(complete, "loaded", lambda: ("coder", "embed"))
    assert offered("unload") == ["coder", "embed"]
    assert dict(complete.complete(cli.build_parser(), ["api"], "").items)[CURRENT] == "whatever is loaded: coder"
    monkeypatch.setattr(complete, "loaded", lambda: ("embed",))  # no chat model loaded: current loads the default
    assert dict(complete.complete(cli.build_parser(), ["api"], "").items)[CURRENT] == \
        f"whatever is loaded, else {completing.default}"
    assert dict(complete.complete(cli.build_parser(), ["chat"], "").items)[CURRENT].endswith(f"else {completing.default}")


def test_tab_offers_only_the_options_that_fit_the_model_on_the_line(completing):
    chat_only, embedding_only = {"-e", "--effort", "--system", "--max-tokens", "--stream"}, {"--query", "--dimensions"}
    after_embed = set(offered("api", "embed", typed="-"))
    assert not after_embed & chat_only and embedding_only <= after_embed and "--send" in after_embed
    after_coder = set(offered("api", "coder", typed="-"))
    assert chat_only <= after_coder and not after_coder & embedding_only
    assert not set(offered("api", typed="-")) & embedding_only  # no model named: the default, a chat model
    later = {value for value, _ in complete.complete(cli.build_parser(), ["api"], "--q", ["embed"]).items}
    assert "--query" in later and not later & chat_only  # the model may come later on the line
    assert embedding_only | chat_only <= set(offered("api", "$M", typed="-"))  # cannot tell: everything


def test_tab_offers_dimensions_only_where_the_recipe_takes_them(tmp_path, monkeypatch):
    without = registry_with(tmp_path, lambda raw: raw["embedding_models"]["embed"].update(args=["--max-num-seqs", 8]))
    monkeypatch.setattr(complete, "registry", lambda: without)
    monkeypatch.setattr(complete, "loaded", lambda: ())
    offered_here = set(offered("api", "embed", typed="--"))
    assert "--query" in offered_here and "--dimensions" not in offered_here


def test_options_and_tests_still_complete_while_the_registry_is_broken(monkeypatch):
    def broken():
        raise SystemExit("Invalid registry: model coder: revision must be a full 40-char sha")
    monkeypatch.setattr(complete, "registry", broken)
    monkeypatch.setattr(complete, "loaded", lambda: ())
    assert "--auto" in offered("chat", typed="--") and "--rotate-key" in offered("init", typed="--")
    assert "--query" in offered("api", typed="--")  # cannot tell the model's kind: everything
    assert "swap" in offered("accept", "-k") and "chat" in offered("accept", "--model", "embed", "-k")


def test_tab_after_an_embedding_model_and_e_says_there_are_no_levels(completing):
    answer = complete.complete(cli.build_parser(), ["api", "embed", "-e"], "")
    assert answer.kind == "message" and answer.label == "embed is an embedding model: it has no thinking levels"
    assert "chats need a chat model" in complete.complete(cli.build_parser(), ["chat", "embed", "-e"], "").label


# Agents and the chat never see it.

def test_agent_configs_and_sewshi_chat_leave_it_out(registry, monkeypatch):
    opencode = json.loads(clients.render(registry, "opencode"))["providers"]["spark"]["models"]
    assert "embed" not in opencode
    for client in ("codex", "claude"):
        assert "embed" not in clients.render(registry, client)
    assert "embed" not in json.dumps(chat.content(registry, registry.models["coder"], None))
    monkeypatch.setattr(api, "running", lambda: ["embed"])  # only the embedding model is loaded
    model, level = chat.choose(registry, None, None)
    assert model.alias == registry.default
    with pytest.raises(SystemExit, match="embedding model"):
        chat.choose(registry, "embed", None)


# Open WebUI.

def test_open_webui_embeds_documents_with_sewshis_model(registry, monkeypatch):
    monkeypatch.setenv("SEWSHI_API_KEY", "test-only-marker")
    text = render.files(registry)[render.COMPOSE]
    assert "test-only-marker" not in text
    env = yaml.safe_load(text)["services"]["open-webui"]["environment"]
    assert env["RAG_EMBEDDING_ENGINE"] == "openai" and env["RAG_EMBEDDING_MODEL"] == "embed"
    # Unset, it falls back to OpenAI's own URL: document text would leave the box.
    assert env["RAG_OPENAI_API_BASE_URL"] == "http://127.0.0.1:9292/v1"
    # One $: compose fills it in from --env-file ($$ would be a literal dollar sign).
    assert env["RAG_OPENAI_API_KEY"] == env["OPENAI_API_KEYS"] == "${SEWSHI_API_KEY:?run sewshi init}"
    assert env["RAG_EMBEDDING_QUERY_PREFIX"] == PREFIX  # a real newline, as the model was trained
    assert "RAG_EMBEDDING_CONTENT_PREFIX" not in env  # documents go in as they are


@pytest.mark.parametrize("prefix, rendered", [
    ("Cost: $5\nQuery:", "Cost: $$5\nQuery:"),  # compose turns $$ into $
    ("Instruct: Given a question 🔎, retrieve passages\nQuery:", None),  # JSON would write a surrogate pair
    ("tab\there \u2028 and \"quotes\" \\ ünïcode\nQuery:", None),
])
def test_any_query_prefix_reaches_open_webui_intact(tmp_path, prefix, rendered):
    odd = registry_with(tmp_path, lambda raw: raw["embedding_models"]["embed"].update(query_prefix=prefix))
    # libyaml: the same scanner rules as compose's Go parser, which refuses surrogate escapes
    env = yaml.load(render.files(odd)[render.COMPOSE], Loader=yaml.CSafeLoader)["services"]["open-webui"]["environment"]
    assert env["RAG_EMBEDDING_QUERY_PREFIX"] == (rendered or prefix)


def test_without_embedding_models_open_webui_keeps_its_own(tmp_path):
    plain = registry_with(tmp_path, lambda raw: raw.pop("embedding_models"))
    env = yaml.safe_load(render.files(plain)[render.COMPOSE])["services"]["open-webui"]["environment"]
    assert not [key for key in env if key.startswith("RAG_")]


class FakeWebUI:
    """Open WebUI's model API as webui.install() uses it: rows by id, every call recorded."""

    def __init__(self, rows=(), files=0, knowledge=0, memories=0, photos=0, kb_files=0, refuse=()):
        self.rows = {row["id"]: dict(row) for row in rows}
        self.calls, self.refuse = [], set(refuse)
        self.set(files, knowledge, memories, photos, kb_files)

    def set(self, files=0, knowledge=0, memories=0, photos=0, kb_files=0):
        """Files attached to single chats (collection file-<id>), files in a knowledge base (its id), chat
        photos (no vectors), knowledge bases and memories. files=-1 makes the files list fail."""
        self.files = None if files < 0 else (
            [{"id": f"f{i}", "meta": {"collection_name": f"file-f{i}"}} for i in range(files)]
            + [{"id": f"k{i}", "meta": {"collection_name": "kb-1"}} for i in range(kb_files)]
            + [{"id": f"p{i}", "meta": {"content_type": "image/jpeg"}} for i in range(photos)])
        self.knowledge, self.memories = knowledge, memories

    def __call__(self, method, url, body=None, key=None, timeout=30):
        path = url.split(":3000", 1)[1]
        self.calls.append((method, path, body))
        if path == "/health":
            return 200, {"status": True}
        if path == "/api/v1/auths/signin":
            return 200, {"token": "t"}
        if path == "/api/v1/models/all":
            return 200, [dict(row) for row in self.rows.values()]
        if path in ("/api/v1/models/create", "/api/v1/models/model/update") and body["id"] in self.refuse:
            return 400, "refused"
        if path == "/api/v1/models/create":
            self.rows[body["id"]] = dict(body)
            return 200, body
        if path == "/api/v1/models/model/update":
            row = self.rows[body["id"]]
            row.update({k: v for k, v in body.items() if k != "id"})
            return 200, row
        if path.endswith("/delete"):
            return 200, True
        if path.startswith("/api/v1/files/?content=false"):
            if self.files is None:
                return 500, "x"
            page = int(path.rsplit("page=", 1)[1]) if "page=" in path else 1
            return 200, {"items": self.files[(page - 1) * 50:page * 50], "total": len(self.files)}
        if path == "/api/v1/knowledge/":
            return 200, {"items": [{"id": str(i)} for i in range(self.knowledge)], "total": self.knowledge}
        if path == "/api/v1/memories/":
            return 200, [{"id": str(i)} for i in range(self.memories)]
        return 404, "not found"


@pytest.fixture(autouse=True)
def marker(tmp_path, monkeypatch):
    """Where sewshi up records which model Open WebUI's vectors came from: never the real one."""
    path = tmp_path / "generated" / "open-webui-embeddings"
    monkeypatch.setattr(webui, "EMBEDDED_WITH", path)
    return path


def test_open_webui_gets_an_inactive_hidden_row_for_each_embedding_model(registry, monkeypatch):
    fake = FakeWebUI()
    monkeypatch.setattr(webui, "http", fake)
    said = webui.install(registry)
    assert said.endswith("; embed kept out of its model menu") and "embed" not in said.split(";")[0]
    row = fake.rows["embed"]
    assert row["is_active"] is False and row["meta"]["hidden"] is True and row["meta"]["sewshi"] is True
    assert row["base_model_id"] is None and row["name"] == "embed · Qwen3 Embedding 4B" and row["params"] == {}
    # Idempotent: nothing to write the second time.
    fake.calls.clear()
    webui.install(registry)
    assert not [c for c in fake.calls if c[1].startswith("/api/v1/models/") and c[1] != "/api/v1/models/all"]
    # Someone switched it on in the admin pages and added a system prompt: off again, the prompt kept.
    fake.rows["embed"].update(is_active=True, params={"system": "keep me"})
    webui.install(registry)
    assert fake.rows["embed"]["is_active"] is False and fake.rows["embed"]["params"] == {"system": "keep me"}


def test_a_chat_models_own_switch_survives_and_a_dropped_embedding_model_goes(tmp_path, registry, monkeypatch):
    fake = FakeWebUI()
    monkeypatch.setattr(webui, "http", fake)
    webui.install(registry)
    fake.rows["coder"]["is_active"] = False  # the user disabled a chat model: that is theirs to decide
    plain = registry_with(tmp_path, lambda raw: raw.pop("embedding_models"))
    webui.install(plain)
    assert fake.rows["coder"]["is_active"] is False
    assert ("POST", "/api/v1/models/model/delete", {"id": "embed"}) in fake.calls


def test_a_new_embedding_model_says_which_documents_need_re_indexing(tmp_path, registry, monkeypatch, marker):
    fake = FakeWebUI()
    monkeypatch.setattr(webui, "http", fake)
    assert webui.stale_documents(registry) == ""  # first time, nothing stored yet: just recorded
    assert marker.read_text().startswith("Qwen/Qwen3-Embedding-4B@5cf2132")
    assert webui.stale_documents(registry) == ""  # same model: nothing to say
    fake.set(files=3, kb_files=53, knowledge=1, memories=2, photos=4)  # more than one page of files
    newer = registry_with(tmp_path, lambda raw: raw["embedding_models"]["embed"].update(revision="a" * 40))
    said = webui.stale_documents(newer)
    assert "1 knowledge base, 2 memories were embedded by another model: re-index them" in said
    assert "3 files attached to single chats were embedded by another model" in said  # the KB's files: re-indexed
    assert "a" * 40 in marker.read_text()
    assert webui.stale_documents(newer) == ""  # said once
    # A new query instruction changes no stored vector (documents go in without it): nothing to re-index.
    reworded = registry_with(tmp_path, lambda raw: raw["embedding_models"]["embed"].update(
        revision="a" * 40, query_prefix="Instruct: Find code\nQuery:"))
    assert webui.stale_documents(reworded) == ""


def test_documents_that_cannot_be_counted_leave_the_record_alone(tmp_path, registry, monkeypatch, marker):
    monkeypatch.setattr(webui, "http", FakeWebUI(files=-1))
    said = webui.stale_documents(registry)
    assert "Could not count Open WebUI's documents (files: 500)" in said and not marker.exists()  # asked again


def test_photos_need_no_re_indexing_but_memories_do(tmp_path, registry, monkeypatch, marker):
    fake = FakeWebUI(photos=4)
    monkeypatch.setattr(webui, "http", fake)
    assert webui.stale_documents(registry) == ""  # chat photos were never embedded
    fake.set(memories=2)
    newer = registry_with(tmp_path, lambda raw: raw["embedding_models"]["embed"].update(revision="b" * 40))
    said = webui.stale_documents(newer)
    assert "2 memories were embedded by another model" in said and "attach them again" not in said


def test_back_to_open_webuis_own_model_counts_as_a_change(tmp_path, registry, monkeypatch, marker):
    monkeypatch.setattr(webui, "http", FakeWebUI(files=2))
    # No record yet means Open WebUI's own model made the stored vectors: its 2 chat files need attaching again.
    assert webui.stale_documents(registry).startswith("2 files attached to single chats")
    plain = registry_with(tmp_path, lambda raw: raw.pop("embedding_models"))
    assert "2 files attached" in webui.stale_documents(plain)
    assert marker.read_text().strip() == webui.OPEN_WEBUI_DEFAULT


def test_a_refused_row_leaves_the_others_done(registry, monkeypatch):
    fake = FakeWebUI(refuse={"deep"})
    monkeypatch.setattr(webui, "http", fake)
    said = webui.install(registry)
    assert fake.rows["embed"]["is_active"] is False  # written first: embed never reaches the chat menu
    assert "coder" in fake.rows and "inkling-mini" in fake.rows  # the rows after deep were written too
    assert "saving these Open WebUI rows failed: deep (400" in said and "deep" not in said.split(";")[0]


def test_with_llama_swap_down_use_says_so_instead_of_blaming_the_model(monkeypatch):
    monkeypatch.setattr(api, "http", lambda *a, **k: (0, "<urlopen error [Errno 111] Connection refused>"))
    for name in ("embed", "coder"):
        with pytest.raises(SystemExit, match="llama-swap is not running; start it with `sewshi up`"):
            api.use(name, out=io.StringIO())
