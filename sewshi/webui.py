"""Keep Open WebUI's model list in line with the registry, through its own API.

Each model with thinking levels gets an Open WebUI model row with the same id as the llama-swap
model. The row carries a built-in "model control": a Thinking slider next to the model picker whose
steps send the registry's request parameters. The choice is saved per model in the user's
settings, so it sticks across chats and devices, and it never reloads anything.

Each embedding model gets an inactive row instead: llama-swap lists it, and Open WebUI would otherwise
offer it as a chat model. Inactive, it is gone from the menu, @-mentions, the arena and task models
(a chat request gets "Model not found"), while document search still reaches it by name.
"""

import time

from .registry import GENERATED, LEVELS, WEBUI_PORT
from .system import http

WEBUI = f"http://127.0.0.1:{WEBUI_PORT}"
OLD_INSTANT_FILTER = "instant"  # the on/off switch the slider replaced
# Which embedding model Open WebUI's stored document vectors came from, as of the last `sewshi up`.
EMBEDDED_WITH = GENERATED / "open-webui-embeddings"
OPEN_WEBUI_DEFAULT = "sentence-transformers/all-MiniLM-L6-v2 (Open WebUI's own)"


def sign_in():
    """A token for the built-in user Open WebUI creates when login is off (WEBUI_AUTH=false)."""
    status, body = http("POST", f"{WEBUI}/api/v1/auths/signin", body={"email": "admin@localhost", "password": "admin"})
    return body.get("token") if status == 200 and isinstance(body, dict) else None


def thinking_control(model):
    return {
        "label": "Thinking",
        "display": "slider",
        "default": "high",
        "description": "How long the model thinks before it answers. Applies to every chat with this model "
                       "from the next message; never reloads the model.",
        "options": {level: {"label": LEVELS[level], "params": params} for level, params in model.thinking.items()},
    }


def model_row(model):
    """The Open WebUI row for a model: same id, same title and description, plus the slider."""
    return {
        "id": model.alias,
        "base_model_id": None,  # overrides the llama-swap model of the same id in place
        "name": model.title,
        "meta": {"description": model.description, "sewshi": True},
        "params": {"model_controls": {"thinking": thinking_control(model)}},
        "is_active": True,
    }


def embedding_row(model):
    """An embedding model's row: inactive, so Open WebUI drops it from its model list, and hidden too, in
    case someone switches it back on in the admin pages (sewshi up switches it off again)."""
    return {
        "id": model.alias,
        "base_model_id": None,
        "name": model.title,
        "meta": {"description": model.description, "sewshi": True, "hidden": True},
        "params": {},
        "is_active": False,
    }


def embedded_with(registry):
    """What Open WebUI embeds documents with: sewshi's first embedding model, or its own default. The
    query prefix is left out: documents are stored without it, so changing it re-indexes nothing."""
    model = next(iter(registry.embedding_models.values()), None)
    if model is None:
        return OPEN_WEBUI_DEFAULT
    return f"{model.repo}@{model.revision} dimensions={model.dimensions}"


def stale_documents(registry):
    """Vectors from two embedding models never mix: Chroma refuses the new length, and Open WebUI then finds
    nothing in old collections without saying so. When the model changed since it was last recorded, count
    what was embedded with the old one and say how to re-index it. `sewshi up` runs this only once the
    embedding models answered, so a model that fails to start is not recorded (and the note comes again)."""
    now = embedded_with(registry)
    before = EMBEDDED_WITH.read_text().strip() if EMBEDDED_WITH.exists() else OPEN_WEBUI_DEFAULT
    if before == now:
        return ""
    token = sign_in()
    counts = count_embedded(token) if token else "no sign-in"
    if isinstance(counts, str):
        return f"Could not count Open WebUI's documents ({counts}); the embedding change is not recorded yet."
    EMBEDDED_WITH.parent.mkdir(parents=True, exist_ok=True)
    EMBEDDED_WITH.write_text(now + "\n")
    stored = {what: n for what, n in counts.items() if what != "chat files" and n}
    singular = {"knowledge bases": "knowledge base", "memories": "memory"}
    lines = []
    if stored:
        found = ", ".join(f"{n} {what if n != 1 else singular[what]}" for what, n in stored.items())
        lines.append(f"{found} were embedded by another model: re-index them in Open WebUI's Admin Panel > "
                     "Settings > Documents > Reindex Knowledge and Memory Vectors.")
    if counts["chat files"]:
        n = counts["chat files"]
        lines.append(f"{n} {'files' if n != 1 else 'file'} attached to single chats were embedded by another "
                     "model and are not re-indexed: attach them again where you still need them.")
    return " ".join(lines)


def count_embedded(token, page_size=50):
    """{knowledge bases, memories, chat files} that hold vectors, or what failed. A file holds vectors only
    when Open WebUI processed it (its meta names a collection: a knowledge base's id, or file-<id> for a file
    attached to a single chat); chat photos and avatars hold none. Re-indexing covers knowledge bases (their
    files included) and memories, not chat files."""
    chat_files, page = 0, 1
    while True:
        status, body = http("GET", f"{WEBUI}/api/v1/files/?content=false&page={page}", key=token)
        if status != 200 or not isinstance(body, dict):
            return f"files: {status}"
        items = body.get("items") or []
        chat_files += sum(1 for item in items
                          if str((item.get("meta") or {}).get("collection_name") or "").startswith("file-"))
        if len(items) < page_size or page * page_size >= body.get("total", 0):
            break
        page += 1
    status, body = http("GET", f"{WEBUI}/api/v1/knowledge/", key=token)
    if status != 200 or not isinstance(body, dict):
        return f"knowledge bases: {status}"
    knowledge = body.get("total", len(body.get("items") or []))
    status, body = http("GET", f"{WEBUI}/api/v1/memories/", key=token)
    if status != 200 or not isinstance(body, list):
        return f"memories: {status}"
    return {"knowledge bases": knowledge, "memories": len(body), "chat files": chat_files}


def install(registry, timeout=180):
    """Create or update every model's row, drop rows and the filter sewshi no longer uses. Idempotent."""
    deadline = time.monotonic() + timeout
    while http("GET", f"{WEBUI}/health")[0] != 200:
        if time.monotonic() > deadline:
            return "Open WebUI did not come up; the Thinking slider was not installed"
        time.sleep(2)
    token = sign_in()
    if not token:
        return "Open WebUI requires a login, so the Thinking slider was not installed"
    http("DELETE", f"{WEBUI}/api/v1/functions/id/{OLD_INSTANT_FILTER}/delete", key=token)  # 404 when gone
    status, rows = http("GET", f"{WEBUI}/api/v1/models/all", key=token)
    if status != 200:
        return f"reading Open WebUI's models failed ({status})"
    existing = {row["id"]: row for row in rows}
    # Embedding rows first: they keep a model that cannot chat out of the menu.
    embedding = {m.alias: embedding_row(m) for m in registry.embedding_models.values()}
    wanted = {**embedding, **{m.alias: model_row(m) for m in registry.models.values() if len(m.thinking) > 1}}
    failed = []
    for model_id, row in existing.items():
        if model_id not in wanted and (row.get("meta") or {}).get("sewshi"):
            http("POST", f"{WEBUI}/api/v1/models/model/delete", body={"id": model_id}, key=token)
    for model_id, row in wanted.items():
        current = existing.get(model_id)
        if current is None:
            status, body = http("POST", f"{WEBUI}/api/v1/models/create", body=row, key=token)
        elif (current.get("name") != row["name"]
              or any((current.get("meta") or {}).get(k) != v for k, v in row["meta"].items())
              or (current.get("params") or {}).get("model_controls") != row["params"].get("model_controls")
              or (model_id in embedding and current.get("is_active") is not False)):
            # Merge into the stored row, so edits made in Open WebUI (system prompt, tags, hidden,
            # disabled) survive; Open WebUI keeps is_active when the update leaves it out. Embedding
            # models are switched off again whoever switched them on.
            update = {"id": model_id, "name": row["name"],
                      "meta": {**(current.get("meta") or {}), **row["meta"]},
                      "params": {**(current.get("params") or {}), **row["params"]}}
            if model_id in embedding:
                update["is_active"] = False
            status, body = http("POST", f"{WEBUI}/api/v1/models/model/update", body=update, key=token)
        else:
            continue
        if status != 200:  # keep going: one refused row must not leave the others undone
            failed.append(f"{model_id} ({status}: {str(body)[:120]})")
    sliders = [alias for alias in wanted if alias not in embedding and not any(f.startswith(f"{alias} (") for f in failed)]
    hidden = [a for a in embedding if not any(f.startswith(f"{a} (") for f in failed)]
    said = (f"Thinking slider ready in Open WebUI for {', '.join(sliders) or 'no model'}"
            + (f"; {', '.join(hidden)} kept out of its model menu" if hidden else ""))
    return said + (f"; saving these Open WebUI rows failed: {'; '.join(failed)}" if failed else "")
