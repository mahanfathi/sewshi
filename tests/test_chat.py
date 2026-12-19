"""`sewshi chat`: the opencode config, command lines, state and launch flow, without starting opencode.
tests/test_opencode.py runs the real opencode against a mock server."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import textwrap

import pytest

from sewshi import api, chat, clients
from sewshi.registry import CURRENT, LOCAL_URL, load

REGISTRY = load()
OPENCODE = "/opt/opencode"


def args(**overrides):
    base = dict(model=None, effort=None, cd=None, prompt=None, file=[], continue_=False, resume=None,
                auto=False, json=False, oneshot=False)
    return argparse.Namespace(**{**base, **overrides})


def wildcard(text, pattern):
    """opencode 2.0.32's util/wildcard.ts match(), which policies use."""
    escaped = re.sub(r"[.+^${}()|[\]\\]", lambda m: "\\" + m.group(0), pattern).replace("*", ".*").replace("?", ".")
    if escaped.endswith(" .*"):
        escaped = escaped[:-3] + "( .*)?"
    return re.fullmatch(escaped, text, re.S) is not None


def denied(cfg, command):
    rules = [p for p in cfg["policies"] if p["action"] == "tool.use"]
    last = next((p for p in reversed(rules) if wildcard(f"shell:{command}", p["resource"])), None)
    return bool(last and last["effect"] == "deny")


def test_config_is_the_agent_config_on_loopback_and_locked_down():
    cfg = chat.config(REGISTRY)
    spark = cfg["providers"]["spark"]
    assert spark["settings"]["baseURL"] == LOCAL_URL and list(cfg["providers"]) == ["spark"]
    for m in clients.agent_models(REGISTRY):  # every agent model, with its thinking levels as variants
        assert [v["id"] for v in spark["models"][m.alias]["variants"]] == [k for k in m.thinking if k != "high"]
    assert not {m.alias for m in REGISTRY.models.values() if not m.agents} & set(spark["models"])
    assert cfg["policies"][:2] == [{"action": "provider.use", "resource": "*", "effect": "deny"},
                                   {"action": "provider.use", "resource": "spark", "effect": "allow"}]
    integrations = {p["resource"] for p in cfg["policies"] if p["action"] == "integration.use" and p["effect"] == "deny"}
    assert integrations == {"mcp:*", "plugin:*"}
    assert {p["action"] for p in cfg["permissions"] if p["effect"] == "ask"} == set(chat.ASK)
    assert {"action": "execute", "resource": "*", "effect": "deny"} in cfg["permissions"]
    assert cfg["websearch"] is False and cfg["update"] == "disable" and cfg["warming"] is False
    assert cfg["instructions"] == ["CLAUDE.md", "~/CLAUDE.md"]


@pytest.mark.parametrize("command", ["sudo -n true", "env sudo ls", "/usr/bin/sudo ls", "tailscale down",
                                     "/usr/bin/tailscale down", "env tailscale down", "X=1 tailscale logout",
                                     "bash -c 'tailscale up --ssh'", "command tailscale set --ssh=false",
                                     "nohup nmcli radio wifi off", "timeout 5 spark-vpn up", "globalprotect connect"])
def test_never_catches_the_command_in_any_wrapper(command):
    assert denied(chat.config(REGISTRY), command)


@pytest.mark.parametrize("command", ["tailscale status", "ls -la", "git push", "python3 -m pytest"])
def test_never_leaves_ordinary_commands_alone(command):
    assert not denied(chat.config(REGISTRY), command)


def test_content_pins_what_a_repo_must_not_change():
    coder = REGISTRY.models["coder"]
    hidden = [m for m in REGISTRY.models.values() if not m.agents]
    pinned = chat.content(REGISTRY, coder, "low", extra=hidden)
    assert pinned["model"] == "spark/coder#low"
    spark = pinned["providers"]["spark"]
    assert spark["settings"]["baseURL"] == LOCAL_URL
    for entry in spark["models"].values():  # a model's own settings outrank its provider's
        assert entry["settings"] == spark["settings"]
    assert {m.alias for m in hidden} <= set(spark["models"])
    for key, value in chat.locked().items():
        assert pinned[key] == value
    assert "policies" not in pinned  # policies stay in the config directory, where broader configs win


@pytest.mark.parametrize("level, suffix", [(None, ""), ("high", ""), ("low", "#low"), ("instant", "#instant")])
def test_spec_names_the_level_except_the_default(level, suffix):
    assert chat.spec(REGISTRY.models["coder"], level) == f"spark/coder{suffix}"


def test_the_tui_and_a_one_shot_command(tmp_path):
    coder = REGISTRY.models["coder"]
    assert chat.command(OPENCODE, args(), coder, None, tmp_path) == [OPENCODE, "--standalone", str(tmp_path)]
    assert chat.command(OPENCODE, args(auto=True, continue_=True), coder, None, tmp_path) == [
        OPENCODE, "--standalone", "--auto", "-c", str(tmp_path)]
    cmd = chat.command(OPENCODE, args(oneshot=True, file=["/abs/main.py"], json=True), coder, "low", tmp_path)
    assert cmd == [OPENCODE, "run", "--standalone", "-m", "spark/coder#low", "-f", "/abs/main.py", "--format", "json"]
    assert "--" not in cmd  # 2.0.32 sends everything after -- twice
    # A resumed session keeps its own model unless one is named.
    resumed = chat.command(OPENCODE, args(oneshot=True, resume="ses_x"), coder, None, tmp_path)
    assert "-m" not in resumed and resumed[-2:] == ["-s", "ses_x"]
    moved = chat.command(OPENCODE, args(oneshot=True, resume="ses_x", model="coder"), coder, None, tmp_path)
    assert moved[3:5] == ["-m", "spark/coder"]


def test_files_must_be_regular_and_small(tmp_path):
    with pytest.raises(SystemExit, match="not a regular file"):
        chat.files([str(tmp_path)])
    big = tmp_path / "big.bin"
    big.write_bytes(b"\0" * (chat.MAX_FILE_BYTES + 1))
    with pytest.raises(SystemExit, match="10 MiB"):
        chat.files([str(big)])
    small = tmp_path / "a.py"
    small.write_text("x = 1\n")
    assert chat.files([str(small)]) == [str(small.resolve())]


def test_a_tilde_the_shell_left_alone_still_means_home(tmp_path, monkeypatch):
    """`--file=~/x` reaches sewshi with the ~ (shells expand it only at a word's start), and tab completion
    offers that spelling. A ~ that names no user is a plain relative name (an Office lock file `~$x.docx`)."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    for name in ("a.py", "~$budget.xlsx"):
        (tmp_path / name).write_text("x = 1\n")
    assert chat.files(["~/a.py", "~$budget.xlsx"]) == [str(tmp_path / "a.py"), str(tmp_path / "~$budget.xlsx")]


def test_a_tilde_in_cd_too(tmp_path, monkeypatch, launcher):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "proj").mkdir()
    _, argv, env = launcher(cd="~/proj")[-1]
    assert argv[-1] == str((tmp_path / "proj").resolve()) and env["PWD"] == argv[-1]
    with pytest.raises(SystemExit, match="not a directory"):
        launcher(cd="~nobody-here/x")


def test_model_choice(monkeypatch):
    small = next((m for m in REGISTRY.models.values() if m.max_model_len < chat.MIN_CONTEXT), None)
    monkeypatch.setattr(api, "running", lambda: [])
    assert chat.choose(REGISTRY, None, None) == (REGISTRY.models[REGISTRY.default], None)
    monkeypatch.setattr(api, "running", lambda: ["deep"])
    assert chat.choose(REGISTRY, None, "off") == (REGISTRY.models["deep"], "instant")
    assert chat.choose(REGISTRY, CURRENT, None)[0].alias == "deep"
    owner = next(m for m in REGISTRY.models.values() if m.variant_levels)
    variant, level = next(iter(owner.variant_levels.items()))
    assert chat.choose(REGISTRY, variant, None) == (owner, level)
    with pytest.raises(SystemExit, match="fixed level"):
        chat.choose(REGISTRY, variant, "high")
    if small:  # super: too short a context for an agent session, so never chosen implicitly
        with pytest.raises(SystemExit, match="cannot hold an agent session"):
            chat.choose(REGISTRY, small.alias, None)
        monkeypatch.setattr(api, "running", lambda: [small.alias])
        assert chat.choose(REGISTRY, None, None)[0].alias == REGISTRY.default


def test_environment(monkeypatch):
    monkeypatch.setattr(os, "environ", {"PATH": "/usr/bin", "OPENCODE_CONFIG": "/elsewhere.json"})
    monkeypatch.setattr(chat, "api_key", lambda: "test-only-marker")
    env = chat.environment(REGISTRY, REGISTRY.models["coder"], "low")
    assert set(env) == {"PATH", "OPENCODE_CONFIG_DIR", "OPENCODE_CONFIG_CONTENT", "OPENCODE_DISABLE_AUTOUPDATE",
                        "OPENCODE_DISABLE_MODELS_FETCH"} | ({"SEWSHI_API_KEY"} if REGISTRY.require_api_key else set())
    assert env["OPENCODE_CONFIG_DIR"] == str(chat.CHAT_DIR)
    assert json.loads(env["OPENCODE_CONFIG_CONTENT"])["model"] == "spark/coder#low"


def test_remember_keeps_opencode_state_and_moves_the_model_first(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    path = chat.state_file()
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"recent": [{"providerID": "spark", "modelID": "deep"},
                                           {"providerID": "spark", "modelID": "coder"}],
                                "variant": {"spark/deep": "low"}, "favorite": ["x"]}))
    chat.remember("coder", "high")
    doc = json.loads(path.read_text())
    assert [r["modelID"] for r in doc["recent"]] == ["coder", "deep"]
    assert doc["variant"] == {"spark/deep": "low", "spark/coder": "default"} and doc["favorite"] == ["x"]
    assert chat.remembered(REGISTRY.models["coder"]) == "high"
    assert chat.remembered(REGISTRY.models["deep"]) == "low"
    chat.remember("deep", None)  # no -e: the level picked with ctrl+t stays
    assert json.loads(path.read_text())["variant"]["spark/deep"] == "low"
    path.write_text(json.dumps({"variant": {"spark/coder": ["low"], "spark/deep": "max"}}))
    assert chat.remembered(REGISTRY.models["coder"]) is None  # not a level at all
    assert chat.remembered(REGISTRY.models["deep"]) is None  # a level deep does not have


class Execed(Exception):
    pass


class Terminal:
    def isatty(self):
        return True


@pytest.fixture
def launcher(tmp_path, monkeypatch):
    """launch() with every side effect recorded instead of done."""
    calls = []
    monkeypatch.setattr(chat, "CHAT_DIR", tmp_path / "chatdir")
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(chat, "binary", lambda: OPENCODE)
    monkeypatch.setattr(chat, "http", lambda *a, **k: (200, "OK"))
    monkeypatch.setattr(chat, "validate", lambda opencode, env: calls.append(("validate",)) or "opencode v2.0.32")
    monkeypatch.setattr(chat, "piped_input", lambda: None)
    monkeypatch.setattr(chat, "prompt_on_stdin", lambda text: calls.append(("stdin", text)))
    monkeypatch.setattr(api, "running", lambda: ["coder"])
    monkeypatch.setattr(api, "use", lambda name, out=None: calls.append(("use", name)))
    monkeypatch.setattr(os, "chdir", lambda d: calls.append(("chdir", str(d))))

    def execve(path, argv, env):
        calls.append(("exec", argv, env))
        raise Execed

    monkeypatch.setattr(os, "execve", execve)

    def run(**overrides):
        calls.clear()
        # A terminal on both ends, installed now: pytest swaps its own capture back in after set-up.
        monkeypatch.setattr(sys, "stdin", Terminal())
        monkeypatch.setattr(sys, "stdout", Terminal())
        with pytest.raises(Execed):
            chat.launch(REGISTRY, args(**overrides))
        return calls
    return run


def test_launch_a_chat_on_the_loaded_model(launcher, tmp_path):
    calls = launcher(cd=str(tmp_path))
    assert ("use", "coder") not in calls  # already loaded: no swap
    _, argv, env = calls[-1]
    assert argv == [OPENCODE, "--standalone", str(tmp_path)] and env["PWD"] == str(tmp_path)
    assert json.loads(env["OPENCODE_CONFIG_CONTENT"])["model"] == "spark/coder"
    state = json.loads(chat.state_file().read_text())
    assert state["recent"][0] == {"providerID": "spark", "modelID": "coder"}


def test_launch_one_shot_checks_files_first_and_never_touches_state(launcher, tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="not a regular file"):
        launcher(model="deep", prompt="explain", file=["missing.py"])  # before any swap
    source = tmp_path / "main.py"
    source.write_text("print(1)\n")
    calls = launcher(model="deep", effort="low", prompt="explain", file=[str(source)], cd=str(tmp_path))
    kinds = [c[0] for c in calls]
    assert kinds.index("use") < kinds.index("validate") < kinds.index("stdin") < kinds.index("exec")
    _, argv, _ = calls[-1]
    assert argv[:5] == [OPENCODE, "run", "--standalone", "-m", "spark/deep#low"] and ["-f", str(source)] == argv[5:7]
    assert ("stdin", "explain") in calls
    assert not chat.state_file().exists()  # -p runs leave opencode's ctrl+t picks alone


def test_launch_resume_rules(launcher):
    calls = launcher(continue_=True)
    assert not any(c[0] == "use" for c in calls)  # the session's own model, unknown here
    with pytest.raises(SystemExit, match="resumed session keeps its model and level"):
        launcher(continue_=True, prompt="next", effort="low")
    with pytest.raises(SystemExit, match="resumed chat keeps its model"):
        launcher(resume="ses_x", model="deep")
    calls = launcher(resume="ses_x", model="deep", prompt="next")  # one-shot: moves the session to deep
    assert ("use", "deep") in calls and calls[-1][1][3:5] == ["-m", "spark/deep"]


def run_python(code, stdin=subprocess.DEVNULL, closed=False):
    """Run code in a fresh interpreter (it rewires fd 0, which pytest's own process must keep)."""
    program = textwrap.dedent(code)
    cmd = [sys.executable, "-c", program]
    if closed:
        cmd = ["sh", "-c", f'exec "$0" -c "$1" <&-', sys.executable, program]
    return subprocess.run(cmd, stdin=None if closed else stdin, capture_output=True, text=True, timeout=30,
                          cwd=Path(__file__).parent.parent)


def test_a_prompt_reaches_stdin_even_when_fd_0_was_closed():
    code = """
        import os
        from sewshi import chat
        chat.prompt_on_stdin('it\\'s "quoted"\\nline two')
        print(os.read(0, 100).decode())
    """
    for closed in (False, True):
        out = run_python(code, closed=closed)
        assert out.stdout == 'it\'s "quoted"\nline two\n', out.stderr


def test_slow_piped_input_is_waited_for_and_announced():
    code = """
        from sewshi import chat
        print(repr(chat.piped_input()))
    """
    out = subprocess.run(f'(sleep 2; printf "FAILED test_x") | "{sys.executable}" -c "$CODE"', shell=True,
                         capture_output=True, text=True, timeout=30, cwd=Path(__file__).parent.parent,
                         env={**os.environ, "CODE": textwrap.dedent(code)})
    assert out.stdout.strip() == "'FAILED test_x'" and "reading piped input" in out.stderr


def test_validate_refuses_hosted_models_and_caches_success(tmp_path, monkeypatch):
    monkeypatch.setattr(chat, "CHAT_DIR", tmp_path)
    (tmp_path / "opencode.json").write_text("{}")
    fake = tmp_path / "opencode"
    env = {"OPENCODE_CONFIG_CONTENT": "{}", "PATH": os.environ["PATH"]}
    fake.write_text("#!/bin/sh\n[ \"$1\" = --version ] && echo 'opencode v2.0.32' && exit 0\n"
                    "printf 'spark/coder\\nopencode/big-pickle\\n'\n")
    fake.chmod(0o755)
    with pytest.raises(SystemExit, match="did not load sewshi's config"):
        chat.validate(str(fake), env)
    fake.write_text("#!/bin/sh\n[ \"$1\" = --version ] && echo 'opencode v2.0.32' && exit 0\n"
                    "printf 'spark/coder\\nspark/current\\n'\n")
    assert chat.validate(str(fake), env) == "opencode v2.0.32"
    fake.write_text("#!/bin/sh\n[ \"$1\" = --version ] && echo 'opencode v2.0.32' && exit 0\nexit 1\n")
    assert chat.validate(str(fake), env) == "opencode v2.0.32"  # cached: the list is not asked again
