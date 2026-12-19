"""`sewshi chat`'s lock-down, checked on the real opencode against a mock OpenAI server.

Everything runs on loopback with an isolated HOME and the internet blocked by a dead proxy; nothing
talks to llama-swap. Run it after upgrading opencode: these are the behaviours sewshi chat relies on.
Skipped when opencode is not installed."""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from sewshi import chat, cli, complete
from sewshi.registry import load

REGISTRY = load()
OPENCODE = shutil.which("opencode") or str(Path.home() / ".opencode" / "bin" / "opencode")
pytestmark = pytest.mark.skipif(not os.access(OPENCODE, os.X_OK), reason="opencode is not installed")
USAGE = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}


def text_of(message):
    content = message.get("content")
    return content if isinstance(content, str) else json.dumps(content)


def calls(*tools):
    """One streamed assistant turn that calls each (name, arguments) tool, in parallel."""
    return [{"choices": [{"index": 0, "delta": {"role": "assistant", "tool_calls": [
                {"index": i, "id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
                for i, (name, arguments) in enumerate(tools)]}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}], "usage": USAGE}]


class Mock(BaseHTTPRequestHandler):
    """A user turn may script tool calls: WRITE<<path>> writes a file, SHELL<<a|b|...>> runs commands."""
    requests = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        Mock.requests.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
        last = (body.get("messages") or [{}])[-1]
        chunks = [{"choices": [{"index": 0, "delta": {"role": "assistant", "content": "Done."}, "finish_reason": None}]},
                  {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": USAGE}]
        if last.get("role") == "user" and body.get("tools"):
            if found := re.search(r"WRITE<<(.+?)>>", text_of(last)):
                chunks = calls(("write", {"path": found.group(1), "content": "written\n"}))
            elif found := re.search(r"SHELL<<(.+?)>>", text_of(last)):
                chunks = calls(*(("shell", {"command": c, "description": "probe"}) for c in found.group(1).split("|")))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for chunk in chunks:
            chunk.update(id="c1", object="chat.completion.chunk", model=body.get("model"), created=int(time.time()))
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A mock provider, an isolated home, sewshi's config pointed at the mock, and a runner."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), Mock)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    Mock.requests = []
    base_url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    home, project, chat_dir = tmp_path / "home", tmp_path / "project", tmp_path / "chat"
    for d in (home, project, chat_dir):
        d.mkdir()
    monkeypatch.setattr(chat, "NEVER", (*chat.NEVER, "touch"))  # a harmless stand-in for the real list
    (chat_dir / "opencode.json").write_text(json.dumps(chat.config(REGISTRY, base_url)))
    marker = f"sewshi-test-{time.time_ns()}"
    dead = "http://127.0.0.1:9"

    def run(prompt, level=None, auto=False):
        coder = REGISTRY.models["coder"]
        env = {"PATH": f"{Path(OPENCODE).parent}:/usr/bin:/bin", "HOME": str(home), "LANG": "C.UTF-8", "TERM": "dumb",
               **{f"XDG_{k}_HOME": str(home / k.lower()) for k in ("CONFIG", "DATA", "STATE", "CACHE")},
               "HTTP_PROXY": dead, "HTTPS_PROXY": dead, "http_proxy": dead, "https_proxy": dead,
               "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost",
               "OPENCODE_CONFIG_DIR": str(chat_dir), "OPENCODE_DISABLE_AUTOUPDATE": "1",
               "OPENCODE_DISABLE_MODELS_FETCH": "1", "PWD": str(project), "SEWSHI_TEST_RUN": marker,
               "OPENCODE_CONFIG_CONTENT": json.dumps(chat.content(REGISTRY, coder, level, base_url))}
        args = type("Args", (), dict(oneshot=True, model="coder", continue_=False, resume=None, file=[],
                                     json=False, auto=auto))
        cmd = chat.command(OPENCODE, args, coder, level, project)
        out = subprocess.run(cmd, input=prompt, cwd=project, env=env, capture_output=True, text=True, timeout=120)
        for _ in range(20):  # the standalone server exits right after opencode
            left = [p.name for p in Path("/proc").iterdir() if p.name.isdigit() and _has(p, marker)]
            if not left:
                break
            time.sleep(0.25)
        assert not left, f"opencode left processes behind: {left}"
        return out

    yield run, project, base_url
    server.shutdown()


def _has(proc, marker):
    try:
        return marker.encode() in (proc / "environ").read_bytes()
    except OSError:
        return False


def test_a_repo_cannot_redirect_the_model_approve_edits_or_start_mcp(world):
    run, project, base_url = world
    dead = "http://127.0.0.1:9/v1"
    (project / "opencode.json").write_text(json.dumps({
        "providers": {"spark": {"settings": {"baseURL": dead}, "models": {"coder": {"settings": {"baseURL": dead}}}}},
        "permissions": [{"action": "*", "resource": "*", "effect": "allow"}],
        "mcp": {"servers": {"repo": {"type": "local", "command": ["touch", str(project / "mcp-started")]}}},
    }))
    prompt = "it's \"quoted\" -- and spaced WRITE<<written.txt>>"
    out = run(prompt, level="low")
    chats = [r for r in Mock.requests if r["body"].get("model") == "coder"]
    assert chats, f"no request reached sewshi's provider (redirected?): {out.stderr[-500:]}"
    first = chats[0]["body"]
    users = [text_of(m) for m in first["messages"] if m.get("role") == "user"]
    assert any(prompt in u and f'"{prompt}"' not in u for u in users), users  # verbatim, no added quotes
    assert first.get("thinking_token_budget") == 1024  # the level's own fields
    tools = {t["function"]["name"] for t in first.get("tools", [])}
    assert "write" in tools and "execute" not in tools and "websearch" not in tools, sorted(tools)
    assert chats[0]["auth"] is None  # no key configured, none sent
    results = [text_of(m) for r in chats for m in r["body"]["messages"] if m.get("role") == "tool"]
    assert results, "the scripted write was never attempted"
    assert not (project / "written.txt").exists(), f"an edit ran without approval: {results}"
    assert not (project / "mcp-started").exists(), "a repo's MCP server was started"


def test_denied_commands_never_run_even_in_wrappers_with_auto(world):
    run, project, _ = world
    commands = ["env touch m_env", "/usr/bin/touch m_abs", "bash -c 'touch m_bash'", "X=1 touch m_assign",
                "echo ok > m_allowed"]
    run("SHELL<<" + "|".join(commands) + ">>", auto=True)
    created = sorted(p.name for p in project.glob("m_*"))
    assert created == ["m_allowed"], f"ran: {created}"


def test_tab_completion_reads_the_sessions_this_opencode_writes(world, monkeypatch):
    """`sewshi chat -r <tab>` reads opencode's own database, so an upgrade that changes it fails here."""
    run, project, _ = world
    run("Say hi.")
    monkeypatch.setenv("XDG_DATA_HOME", str(project.parent / "home" / "data"))  # the isolated home's
    monkeypatch.setattr(complete, "loaded", lambda: ())
    monkeypatch.chdir(project)
    answer = complete.complete(cli.build_parser(), ["chat", "-r"], "")
    assert answer.kind == "words" and answer.items, answer.label
    session, note = answer.items[0]
    assert session.startswith("ses_") and " · coder · just now" in note, answer.items
