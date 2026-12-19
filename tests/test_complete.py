"""Tab completion: the engine behind `sewshi __complete`, and the real bash and zsh typing into it."""

import fcntl
import io
import os
from pathlib import Path
import pty
import re
import select
import shutil
import signal
import socket
import sqlite3
import struct
import subprocess
import sys
import termios
import time
from contextlib import redirect_stdout

import pytest

from sewshi import accept, api, cli, complete
from sewshi.registry import LEVELS, LOCAL_URL, REPO, load

REGISTRY = load()
PARSER = cli.build_parser()
REAL_LOADED = complete.loaded.__wrapped__
SMALL = next((m for m in REGISTRY.models.values() if not complete.holds_a_session(m)), None)


@pytest.fixture(autouse=True)
def nothing_loaded(monkeypatch):
    """Unit tests decide what llama-swap has loaded. (The real-shell tests run the real engine, which
    asks the live one for 0.3 s at most; none of their checks depends on the answer.)"""
    monkeypatch.setattr(complete, "loaded", lambda: ())


def ask(*before, typed="", after=()):
    return complete.complete(PARSER, list(before), typed, list(after))


def values(answer):
    return [value for value, _ in answer.items]


# What fits where.

def test_commands_complete_in_help_order_and_the_hidden_one_stays_hidden():
    answer = ask()
    assert (answer.kind, answer.tag) == ("words", "commands")
    assert values(answer) == list(complete.commands(PARSER))
    assert dict(answer.items)["use"] == "switch to a model now and warm it up"
    assert "__complete" not in values(answer) and "__complete" not in PARSER.format_help()
    assert values(ask(typed="-")) == ["-h", "--help"]
    assert ask("nonsense").kind == ask("info").kind == "none"


def test_every_argument_that_takes_a_value_says_what_it_completes():
    seen = set()
    for name, (sub, _) in complete.commands(PARSER).items():
        for action in sub._actions:
            if action.nargs == 0:
                continue
            seen.add((name, action.dest))
            assert (name, action.dest) in complete.VALUES or (name, action.dest) in complete.FREE \
                or action.choices, f"sewshi {name} {action.dest}: add it to complete.VALUES or complete.FREE"
    assert set(complete.VALUES) | complete.FREE <= seen, "complete.py names arguments the CLI no longer has"


def test_models_come_in_registry_order_with_what_is_loaded(monkeypatch):
    monkeypatch.setattr(complete, "loaded", lambda: ("deep",))
    answer = ask("use")
    assert values(answer) == list(REGISTRY.served)  # chat models, then embedding models
    notes = dict(answer.items)
    assert notes[REGISTRY.default].endswith("· default") and notes["deep"] == "Qwen3.8 27B · loaded"
    assert values(ask("unload")) == ["deep"] and ask("unload").label == "loaded model"
    assert values(ask("download", "coder", "muse")) == [m for m in REGISTRY.served if m not in ("coder", "muse")]
    for command in (["bench"], ["accept", "--model"]):
        assert values(ask(*command)) == list(REGISTRY.served)


def test_nothing_loaded_means_every_model_can_be_unloaded():
    assert values(ask("unload")) == list(REGISTRY.served)


def test_variants_wait_until_their_model_is_typed():
    assert not set(values(ask("use"))) & {v for m in REGISTRY.models.values() for v in m.variants}
    for model in REGISTRY.models.values():
        for variant in model.variants:
            assert variant in values(ask("use", typed=f"{model.alias}-"))
            assert variant in values(ask("api", typed=f"{model.alias}-"))
            assert (variant in values(ask("chat", typed=f"{model.alias}-"))) == complete.holds_a_session(model)


def test_chat_offers_only_models_that_can_hold_an_agent_session():
    offered = values(ask("chat"))
    assert offered == [m.alias for m in REGISTRY.models.values() if complete.holds_a_session(m)] + ["current"]
    if SMALL:
        assert SMALL.alias in values(ask("api"))


def test_current_says_what_chat_would_really_use(monkeypatch):
    assert dict(ask("api").items)["current"] == f"whatever is loaded, else {REGISTRY.default}"  # the selector's first target
    assert dict(ask("chat").items)["current"] == f"whatever is loaded, else {REGISTRY.default}"
    monkeypatch.setattr(complete, "loaded", lambda: ("deep",))
    assert dict(ask("chat").items)["current"] == "whatever is loaded: deep"
    if SMALL:
        monkeypatch.setattr(complete, "loaded", lambda: (SMALL.alias,))
        assert dict(ask("chat").items)["current"].endswith(f"too small for a session: {REGISTRY.default})")
        assert dict(ask("api").items)["current"] == f"whatever is loaded: {SMALL.alias}"


@pytest.mark.parametrize("alias", REGISTRY.models)
@pytest.mark.parametrize("command", ["chat", "api"])
def test_levels_are_the_named_models_and_every_one_is_accepted(command, alias):
    model = REGISTRY.models[alias]
    if command == "chat" and not complete.holds_a_session(model):
        assert ask(command, alias, "-e").kind == "message"  # chat would refuse the model anyway
        return
    for answer in (ask(command, alias, "-e"), ask(command, alias, "--effort"), ask(command, "-e", after=[alias])):
        assert answer.tag == "levels" and answer.label == f"thinking level of {alias}"
        offered = values(answer)
        assert offered == ([LEVELS[key].lower() for key in model.thinking] or ["high"])
        assert [api.resolve_level(model, value) for value in offered] == (list(model.thinking) or [None])
        assert dict(answer.items)["high"] == "the model's own default"


def test_level_descriptions_say_what_the_request_gets():
    notes = dict(ask("api", "coder", "-e").items)
    assert notes["off"] == "enable_thinking=false" and notes["low"] == "thinking_token_budget=1024"
    assert dict(ask("api", "muse", "-e").items)["max"] == "reasoning_strength=xhigh"


def test_levels_without_a_model_follow_the_one_the_command_would_use(monkeypatch):
    assert ask("api", "-e").label == f"thinking level of {REGISTRY.default}"
    monkeypatch.setattr(complete, "loaded", lambda: ("muse",))
    assert ask("chat", "-e").label == "thinking level of muse"
    assert ask("chat", "current", "-e").label == "thinking level of muse"
    if SMALL:  # too small for a session: chat swaps to the default
        monkeypatch.setattr(complete, "loaded", lambda: (SMALL.alias,))
        assert ask("chat", "-e").label == f"thinking level of {REGISTRY.default}"


def test_levels_that_the_command_would_refuse_say_why():
    switch_inside = "a resumed chat keeps its model and level; switch inside with /models and ctrl+t"
    name_a_model = "a resumed session keeps its level; name a model to change it"
    for line, said in ((["api", "current", "-e"], "fixed level"), (["api", "coder-instant", "-e"], "fixed level"),
                       (["api", "nope", "-e"], "there is no model called nope"),
                       (["api", "$M", "-e"], "cannot tell which model $M is"),
                       (["chat", "-c", "-e"], switch_inside), (["chat", "deep", "-c", "-e"], switch_inside),
                       (["chat", "-r", "ses_x", "-e"], switch_inside), (["chat", "-ce"], switch_inside),
                       (["chat", "-c", "-p", "x", "-e"], name_a_model)):
        answer = ask(*line)
        assert answer.kind == "message" and said in answer.label, line
    assert ask("chat", "deep", "-c", "-p", "x", "-e").tag == "levels"  # a -p run may name a model
    assert ask("chat", typed="-celo").label == switch_inside  # -c in the typed word counts too
    if SMALL:
        assert "too small" in ask("chat", SMALL.alias, "-e").label
        for variant in SMALL.variants:  # chat would refuse the variant's model too: no advice to name it
            assert ask("chat", variant, "-e").label == f"{variant} is too small for an agent session"


def test_words_after_the_cursor_fill_in_the_line(tmp_path, monkeypatch):
    assert ask("chat", "-e", after=["muse"]).label == "thinking level of muse"
    assert ask("chat", typed="--effort=", after=["deep"]).label == "thinking level of deep"
    assert "coder" not in values(ask("download", after=["coder"]))
    assert not {"-r", "--resume"} & set(values(ask("chat", typed="-", after=["-c"])))
    assert ask("use", after=["deep"]).tag == "models"  # but never which argument is being typed
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    (tmp_path / "opencode").mkdir()
    opencode_db(tmp_path, [("ses_here", str(tmp_path), "Here", None, None, None, time.time() * 1000)])
    assert values(ask("chat", "-r", after=["-C", str(tmp_path)])) == ["ses_here"]


def test_option_values_in_every_spelling_argparse_takes():
    for line, typed, prefix in ((["api", "deep", "--effort"], "", ""), (["api", "deep", "-e"], "l", ""),
                                (["api", "deep"], "--effort=l", "--effort="), (["api", "deep"], "--eff=l", "--eff="),
                                (["api", "deep"], "-e=l", "-e="), (["api", "deep"], "-el", "-e"),
                                (["chat", "deep", "-p", "x"], "-cel", "-ce"),
                                (["chat", "deep", "-p", "x"], "-ce=l", "-ce="), (["chat", "deep", "-p", "x"], "-ce=", "-ce=")):
        answer = ask(*line, typed=typed)
        assert answer.label == "thinking level of deep" and answer.prefix == prefix, (line, typed)
    assert (ask("chat", typed="-Csom").kind, ask("chat", typed="-Csom").prefix) == ("dirs", "-C")
    assert (ask("chat", typed="-cC=som").kind, ask("chat", typed="-cC=som").prefix) == ("dirs", "-cC=")
    # Values attached to their option, abbreviations and runs of flags are read like argparse does.
    for line in (["chat", "-elow"], ["chat", "--effort=low"], ["chat", "--eff", "low"], ["chat", "-e", "low"],
                 ["chat", "-cp", "two words"]):
        assert ask(*line).tag == "models", line
    assert ask("chat", "-e", "low", "deep", "-e").label == "thinking level of deep"


def test_options_already_given_or_ruled_out_are_not_offered_again():
    options = values(ask("chat", typed="-"))
    assert options[:2] == ["-e", "--effort"] and options[-2:] == ["-h", "--help"]  # never --auto first
    after = values(ask("chat", "-c", "-f", "x", typed="-"))
    assert not {"-c", "--continue", "-r", "--resume"} & set(after) and "-f" in after  # -f repeats
    assert "--base-url" not in values(ask("api", "--local", typed="-"))
    assert "--only" not in values(ask("api", "--send", typed="--"))
    assert ask("chat", "--", typed="-x").tag == "models"  # after --, only positional arguments


def test_paths_choices_and_free_text():
    assert ask("chat", "-C").kind == "dirs" and ask("chat", "--file").kind == "files"
    assert values(ask("client-config")) == list(cli.clients.CLIENTS)
    only = ask("api", "--only")
    assert values(only) == ["json", "curl", "python"] and only.label == "print just one snippet, ready to pipe"
    for line in (["chat", "-p"], ["api", "--system"], ["api", "--max-tokens"], ["bench", "--runs"]):
        assert ask(*line).kind == "message" and ask(*line).label, line


def test_help_texts_are_cut_at_the_first_clause_only():
    for _, (sub, _) in complete.commands(PARSER).items():
        for action in sub._actions:
            assert not re.search(r"\b(e\.g|i\.e)$", complete.gist(action.help)), action.help
    assert dict(ask("api", typed="--").items)["--base-url"] == \
        "any other base URL, e.g. an SSH tunnel's http://localhost:9292/v1"


def test_tests_and_urls():
    names = values(ask("accept", "-k"))
    assert names == [test.__name__.removeprefix("test_") for _, test in accept.TESTS]
    assert dict(ask("accept", "-k").items)["swap"].startswith("M4, slow")
    for line in (["api", "--base-url"], ["accept", "--base-url"], ["bench", "--base-url"],
                 ["client-config", "codex", "--base-url"]):
        assert values(ask(*line)) == [LOCAL_URL, "https://spark.example.com:8443/v1", complete.TUNNEL_URL], line


# opencode's sessions.

def opencode_db(data, rows):
    """An opencode database with the columns completion reads."""
    path = data / "opencode" / "opencode.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE session_v2 (id TEXT, directory TEXT, title TEXT, model TEXT, parent_id TEXT,"
               " time_archived INTEGER, time_updated INTEGER)")
    db.executemany("INSERT INTO session_v2 VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    db.commit()
    db.close()


def test_sessions_are_opencodes_in_the_chat_directory_newest_first(tmp_path, monkeypatch):
    home, project, other = tmp_path / "home", tmp_path / "home" / "project", tmp_path / "other"
    for d in (project, other):
        d.mkdir(parents=True)
    now = time.time() * 1000
    opencode_db(tmp_path / "data", [
        ("ses_old", str(project), "Old", '{"id": "coder", "providerID": "spark"}', None, None, now - 3 * 86400e3),
        ("ses_new", str(project), "New", '{"id": "deep", "providerID": "spark", "variant": "low"}', None, None,
         now - 7200e3),
        ("ses_child", str(project), "Sub-agent", None, "ses_new", None, now),
        ("ses_archived", str(project), "Archived", None, None, now, now),
        ("ses_elsewhere", str(other), None, '{"id": "mimo", "providerID": "opencode"}', None, None, now),
    ])
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(project)
    answer = ask("chat", "-r")
    assert answer.items == [("ses_new", "New · deep/low · 2h ago"), ("ses_old", "Old · coder · 3d ago")]
    assert answer.label == "session in ~/project"
    assert ask("chat", "-C", str(other), "-r").items == [("ses_elsewhere", "untitled · opencode/mimo · just now")]
    assert values(ask("chat", "--cd=~/project", "--resume")) == ["ses_new", "ses_old"]  # sewshi chat expands it too
    assert ask("chat", "-C", str(tmp_path), "-r").label == f"no opencode sessions in {tmp_path} yet"
    for unknown in ("$HOME", "$(git rev-parse --show-toplevel)", "`pwd`"):
        assert ask("chat", "-C", unknown, "-r").label == f"cannot tell which directory {unknown} is; type its path"


def test_a_missing_or_changed_opencode_database_is_never_created_or_mistaken_for_no_sessions(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    (tmp_path / "opencode").mkdir()
    assert ask("chat", "-r").label.startswith("no opencode sessions")
    assert not (tmp_path / "opencode" / "opencode.db").exists()  # read-only: nothing created
    db = sqlite3.connect(tmp_path / "opencode" / "opencode.db")
    db.execute("CREATE TABLE session_v3 (id TEXT)")  # what an opencode upgrade could do
    db.close()
    assert ask("chat", "-r").label.startswith("cannot read opencode's sessions")


# llama-swap, asked on every model list.

def test_llama_swap_gets_a_fraction_of_a_second(monkeypatch):
    with socket.socket() as hung:  # accepts connections, never answers
        hung.bind(("127.0.0.1", 0))
        hung.listen()
        monkeypatch.setattr(complete, "LOCAL_URL", f"http://127.0.0.1:{hung.getsockname()[1]}/v1")
        start = time.monotonic()
        assert REAL_LOADED() == ()
        assert time.monotonic() - start < 1
    monkeypatch.setattr(complete, "LOCAL_URL", "http://127.0.0.1:9/v1")  # nothing listens
    assert REAL_LOADED() == ()

    def broken(*args, **kwargs):
        raise OSError("down")
    monkeypatch.setattr(complete, "http", broken)
    assert REAL_LOADED() == ()

    def no_key():
        raise KeyError("SEWSHI_API_KEY")
    monkeypatch.setattr(complete, "registry", lambda: type("Keyed", (), {"require_api_key": True})())
    monkeypatch.setattr(complete, "api_key", no_key)
    assert REAL_LOADED() == ()


# The answers the shells get.

def test_bash_gets_matches_with_descriptions_cut_where_readline_replaces():
    commands = complete.offer("commands", "command", [("use", "switch"), ("unload", "free"), ("up", "start")])
    lines = list(complete.for_bash(commands, "u"))
    assert lines[0] == "words\tcommands\tcommand\t"
    assert lines[1:] == ["use     (switch)", "unload  (free)", "up      (start)"]
    assert list(complete.for_bash(commands, "us"))[1:] == ["use"]  # one left: just the value
    assert list(complete.for_bash(commands, "u", comp_type="37"))[1:] == ["use", "unload", "up"]  # menu-complete
    level = ask("api", "deep", typed="--effort=me")
    assert list(complete.for_bash(level, "--effort=me"))[1:] == ["medium"]
    assert list(complete.for_bash(level, "--effort=me", breaks=":"))[1:] == ["--effort=medium"]
    assert list(complete.for_bash(level, r"--effort\=me"))[1:] == ["--effort=medium"]  # an escaped = splits nothing
    assert list(complete.for_bash(level, "'--effort=me"))[1:] == ["--effort=medium"]  # nor a quoted one
    url = ask("api", "--base-url")
    for raw, reply in (("http://127.0.0.1:9", "9292/v1"), ("'http://127.0.0.1:9", LOCAL_URL),
                       ('"http://127.0.0.1:9', LOCAL_URL), (r"http\://127.0.0.1\:9", LOCAL_URL),
                       ("http://127.0.0.1:9'2", "292/v1")):  # readline starts after the quote, not the :
        assert list(complete.for_bash(url, raw))[1:] == [reply], raw
    assert list(complete.for_bash(url, "http://127.0.0.1:9", breaks=""))[1:] == [LOCAL_URL]
    eq_url = ask("api", typed="--base-url='http://127.0.0.1:9")
    assert list(complete.for_bash(eq_url, "--base-url='http://127.0.0.1:9"))[1:] == [LOCAL_URL]
    narrow = list(complete.for_bash(complete.offer("t", "t", [("a", "x" * 200), ("b", "y")]), "", columns=40))
    assert len(narrow[1]) == 39 and narrow[1].endswith("…") and narrow[2] == "b  (y)"
    wide = list(complete.for_bash(complete.offer("t", "t", [("a", "漢" * 60), ("b", "y")]), "", columns=40))
    assert complete.columns_of(wide[1]) <= 39


def test_bash_paths_say_what_readline_keeps_and_needs():
    def path(typed, breaks="=:"):
        answer = ask("chat", typed=typed) if typed.startswith("-") else ask("chat", "-f", typed=typed)
        return list(complete.for_bash(answer, typed, breaks=breaks))
    assert path("log:1") == ["files\tfiles\tfile\t", "log:1", "log:", ""]
    assert path("--cd=som") == ["dirs\tdirectories\tdirectory\t--cd=", "som", "", ""]
    assert path("--cd=som", breaks=":") == ["dirs\tdirectories\tdirectory\t--cd=", "som", "", "--cd="]
    assert path("-Csom") == ["dirs\tdirectories\tdirectory\t-C", "som", "", "-C"]
    assert path("'my d") == ["files\tfiles\tfile\t", "my d", "", ""]


def test_zsh_gets_every_candidate_escaped_for_describe_and_its_prompt_expansion():
    lines = list(complete.for_zsh(ask("api", "--base-url")))
    assert lines[0] == "words\turls\tbase URL\t"
    assert lines[1] == r"http\://127.0.0.1\:9292/v1:loopback, on the Spark"
    tricky = complete.Answer("words", "t", "100% in a%Bb", [("a:b", "C:\\path \x1b]0;x\x07 \x9b2J done")])
    assert list(complete.for_zsh(tricky)) == ["words\tt\t100%% in a%%Bb\t", r"a\:b:C:\\path ]0;x 2J done"]


def test_bash_lines_split_as_bash_splits_them():
    split = complete.split_line
    assert split("sewshi use co", 13) == (["use"], "co", [], False)
    assert split("sewshi use ", 11) == (["use"], "", [], False)
    assert split("sewshi chat -p 'two words' de", 29) == (["chat", "-p", "'two words'"], "de", [], False)
    assert split(r"sewshi chat -C my\ d", 20) == (["chat", "-C"], r"my\ d", [], False)
    assert split("sewshi chat -e  muse", 15) == (["chat", "-e"], "", ["muse"], False)  # the cursor mid-line
    assert split("sewshi use co", 11) == (["use"], "", [], False)  # at a word's start: the rest is its suffix
    assert split("sewshi api --only json > som", 28) == (["api", "--only", "json"], "som", [], True)
    assert split("sewshi api 2>err --only j", 25) == (["api", "--only"], "j", [], False)
    assert split("sewshi x $'a\\'b' c", 18) == (["x", "$'a\\'b'"], "c", [], False)
    for word in ("$(git -C a b)", '"$(cat "my file.txt")"', "${x:-a b}", "`echo a b`", "$((1 + (2)))"):
        line = f"sewshi chat -p {word} de"
        assert split(line, len(line)) == (["chat", "-p", word], "de", [], False), word


def run_zsh(*words, index):
    out = io.StringIO()
    with redirect_stdout(out):
        complete.main(PARSER, ["zsh", str(index), "--", *words])
    return out.getvalue().splitlines()


def test_a_tab_prints_only_the_answer(monkeypatch, capsys):
    assert run_zsh("use", "co", index=1)[0] == "words\tmodels\tmodel\t"
    assert run_zsh("api", "-e", "", "muse", index=2)[0] == "words\tlevels\tthinking level of muse\t"
    cli.main(["__complete", "bash", "9", "80", "=:", "18", "--", "sewshi chat -e 'lo"])
    assert capsys.readouterr().out.splitlines()[1:] == ["low"]
    cli.main(["__complete", "bash", "9", "80", "=:", "28", "--", "sewshi api --only json > som"])
    assert capsys.readouterr().out.splitlines()[0].startswith("files")  # a redirection's target

    def broken():
        raise SystemExit("Invalid registry: ...")
    monkeypatch.setattr(complete, "registry", broken)
    cli.main(["__complete", "zsh", "1", "--", "use", ""])
    captured = capsys.readouterr()
    assert captured.out == "none\tvalues\tvalue\t\n" and "Invalid registry" in captured.err
    cli.main(["__complete", "zsh", "0", "--", ""])  # commands need no registry
    assert capsys.readouterr().out.startswith("words\tcommands")
    cli.main(["__complete", "bash", "9", "--", "sewshi "])  # a malformed call: no candidates, no traceback
    assert capsys.readouterr().out == "none\tvalues\tvalue\t\n"
    with pytest.raises(SystemExit, match="usage"):
        cli.main(["__complete", "fish", "--", ""])


def test_a_tab_does_not_import_the_slow_sdks(tmp_path):
    """Every <tab> runs this; openai and anthropic alone would make it ten times slower."""
    script = ("import sys\nfrom sewshi import cli\n"
              "for words in (['1', '--', 'use', ''], ['2', '--', 'chat', '-r', ''], ['2', '--', 'accept', '-k', ''],"
              " ['3', '--', 'chat', 'deep', '-e', ''], ['2', '--', 'api', '--base-url', '']):\n"
              "    cli.main(['__complete', 'zsh', *words])\n"
              "print(sorted({'openai', 'anthropic', 'huggingface_hub'} & set(sys.modules)), file=sys.stderr)\n")
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True,
                         env={**os.environ, "XDG_DATA_HOME": str(tmp_path)})
    assert out.stderr.strip().splitlines()[-1] == "[]"


def test_words_reach_the_engine_unquoted():
    assert [complete.unquote(w) for w in ("'my dir'", '"open', r"a\ b", "~/x", "", "two words")] == \
        ["my dir", "open", "a b", "~/x", "", "two words"]


# The real shells: deploy/completion/ sourced into bash and zsh in a pseudo-terminal, typed into.

SCRIPTS = REPO / "deploy" / "completion"
CLEAN = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b[()][0-9A-Za-z]|\x1b[=>78]|\x1b\][^\x07]*\x07|[\r\x07\x08]")


class Terminal:
    """An interactive shell in a pseudo-terminal, with `sewshi` a function that prints its arguments.
    The user's readline and bash-completion files stay out, and zsh uses emacs keys whatever $EDITOR is."""

    def __init__(self, argv, setup, cwd, inputrc="/dev/null", **env):
        self.pid, self.fd = pty.fork()
        if self.pid == 0:  # the shell; never back into pytest
            try:
                os.chdir(cwd)
                os.execvpe(argv[0], argv, {**os.environ, "TERM": "xterm-256color", "HISTFILE": "/dev/null",
                                           "INPUTRC": str(inputrc), "BASH_COMPLETION_USER_FILE": "/dev/null", **env})
            finally:
                os._exit(127)
        fcntl.ioctl(self.fd, termios.TIOCSWINSZ, struct.pack("HHHH", 60, 200, 0, 0))
        self.screen = ""
        self.type(setup + "\r")
        self.expect("READY2")  # the output, not the echo of the command that prints it

    def type(self, keys):
        os.write(self.fd, keys.encode())

    def read(self, seconds):
        if select.select([self.fd], [], [], seconds)[0]:
            self.screen += CLEAN.sub("", os.read(self.fd, 65536).decode(errors="replace"))

    def expect(self, pattern, timeout=15):
        end = time.monotonic() + timeout
        while not (found := re.search(pattern, self.screen)):
            if time.monotonic() > end:
                raise AssertionError(f"never saw {pattern!r} in: {self.screen[-1500:]!r}")
            self.read(0.1)
        self.screen = self.screen[found.end():]
        return found

    def settle(self, quiet=0.6):
        """Everything printed until the screen has been quiet for `quiet` seconds."""
        while select.select([self.fd], [], [], quiet)[0]:
            self.read(0)
        seen, self.screen = self.screen, ""
        return seen

    def cancel(self):
        """ctrl+c once the shell is idle: during a completion it would stop that, not the line."""
        self.settle()
        self.type("\x03")
        self.settle()

    def close(self):
        os.kill(self.pid, signal.SIGKILL)
        os.waitpid(self.pid, 0)
        os.close(self.fd)


ECHO = {"zsh": "sewshi() {{ print -r -- \"ARGS<$*>\" }}", "bash": "sewshi() {{ echo \"ARGS<$*>\"; }}"}
SHELLS = {
    "zsh": (["zsh", "-f", "-i"],
            "bindkey -e; autoload -Uz compinit; compinit -u -D;"  # oh-my-zsh's matcher-list:
            " zstyle ':completion:*' matcher-list 'm:{{[:lower:][:upper:]}}={{[:upper:][:lower:]}}' 'r:|=*' 'l:|=* r:|=*';"
            " zstyle ':completion:*:descriptions' format '[%d]'; zstyle ':completion:*:messages' format '[%d]';"
            " source {scripts}/sewshi.zsh; " + ECHO["zsh"] + "; PS1='$ '; print READY$((1+1))"),
    "bash": (["bash", "--norc", "--noprofile", "-i"],
             "source /usr/share/bash-completion/bash_completion; source {scripts}/sewshi.bash;"
             " bind 'set bell-style none'; bind 'set completion-display-width 0'; " + ECHO["bash"] +
             "; PS1='$ '; echo READY$((1+1))"),
    "bash without bash-completion": (["bash", "--norc", "--noprofile", "-i"],
                                     "source {scripts}/sewshi.bash; bind 'set bell-style none';"
                                     " bind 'set completion-display-width 0'; " + ECHO["bash"] +
                                     "; PS1='$ '; echo READY$((1+1))"),
}


def shell_or_skip(shell):
    if not shutil.which(SHELLS[shell][0][0]) or (
            shell == "bash" and not Path("/usr/share/bash-completion/bash_completion").exists()):
        pytest.skip(f"no {shell} here")


def wrapper(tmp_path, log=None):
    """A stand-in for the venv's sewshi that also writes to stderr, and logs each run."""
    path = tmp_path / "noisy-sewshi"
    path.write_text("#!/bin/sh\n" + (f"echo run >> {log}\n" if log else "") +
                    f"echo NOISE >&2\nexec {REPO / '.venv' / 'bin' / 'sewshi'} \"$@\"\n")
    path.chmod(0o755)
    return path


@pytest.mark.parametrize("shell", SHELLS)
def test_tab_completes_in_a_real_shell(shell, tmp_path):
    shell_or_skip(shell)
    argv, setup = SHELLS[shell]
    for d in ("somedir", "my dir", "Bob's dir/inner", "dir:a"):
        (tmp_path / d).mkdir(parents=True)
    for f in ("somefile", "log:12.txt", "my file.txt", "John's notes.txt"):  # somefile: -C offers directories only
        (tmp_path / f).touch()
    term = Terminal(argv, setup.format(scripts=SCRIPTS), tmp_path, HOME=str(tmp_path))
    try:
        for keys, completed, ran in [
            ("sewshi use co", "coder", "use coder"),
            ("sewshi cl", "client-config", "client-config"),
            ("sewshi chat deep --effort=me", "medium", "chat deep --effort=medium"),
            ("sewshi chat deep -eme", "medium", "chat deep -emedium"),
            ("sewshi api --base-url=http://127.0.0.1:9", "9292/v1", f"api --base-url={LOCAL_URL}"),
            ("sewshi api --base-url 'http://127.0.0.1:9", "9292/v1", f"api --base-url {LOCAL_URL}"),
            ("sewshi chat -C som", "somedir", "chat -C somedir/"),
            ("sewshi chat --cd=som", "somedir", "chat --cd=somedir/"),
            ("sewshi chat -C my\\ d", "dir", "chat -C my dir/"),
            ("sewshi chat -f log:1", "12.txt", "chat -f log:12.txt"),
            ("sewshi chat -p \"two words\" de", "deep", "chat -p two words deep"),
            ('sewshi chat -p "$(echo a b)" de', "deep", "chat -p a b deep"),
            ("sewshi chat -f 'my f", "ile", "chat -f my file.txt"),
            ('sewshi chat -f "John\'s', "notes", "chat -f John's notes.txt"),
            ("sewshi chat --file='my f", "ile", "chat --file=my file.txt"),
            ("sewshi chat -C dir:", "a", "chat -C dir:a/"),
            ("sewshi chat -Csom", "somedir", "chat -Csomedir/"),
            ("sewshi chat -C~/som", "somedir", "chat -C~/somedir/"),
            ("sewshi chat -C$HOME/som", "somedir", f"chat -C{tmp_path}/somedir/"),
        ]:
            term.type(keys + "\t")
            term.expect(re.escape(completed))
            term.type("\r")
            term.expect(re.escape(f"ARGS<{ran.rstrip('/')}") + "/?>")  # zsh drops a completed slash at enter
        term.type("sewshi chat -C Bo\t")  # into a directory whose name needs quoting, then within it
        term.expect("dir/")
        term.type("in\t\r")
        term.expect(re.escape("ARGS<chat -C Bob's dir/inner") + "/?>")
        term.type("sewshi chat deep -e \t\t")  # several matches: the list, with what each level sends
        for text in ("off", "enable_thinking=false", "medium", "thinking_token_budget=4096"):
            term.expect(re.escape(text))
        term.cancel()
        term.type("sewshi api -e  muse" + "\x02" * 5 + "\t\t")  # the cursor before the model named after it
        term.expect(re.escape("reasoning_strength=xhigh"))
        term.cancel()
        if shell == "zsh":
            term.type("sewshi chat -p \t")  # free text: zsh says what to type
            term.expect(re.escape("[ask once, print the answer and exit]"))
            term.cancel()
            term.type("sewshi chat deep -\t\t\r")  # a second tab takes the first option: -e, never --auto
            term.expect(re.escape("ARGS<chat deep -e>"))
    finally:
        term.close()


@pytest.mark.parametrize("shell", SHELLS)
def test_engine_errors_never_reach_the_screen(shell, tmp_path):
    shell_or_skip(shell)
    argv, setup = SHELLS[shell]
    term = Terminal(argv, setup.format(scripts=SCRIPTS) + f"; _sewshi_bin={wrapper(tmp_path)}", tmp_path)
    try:
        term.settle()
        term.type("sewshi use co\t\r")
        term.expect(re.escape("ARGS<use coder>"))
        term.type("sewshi use \t\t")
        assert "NOISE" not in term.settle()
    finally:
        term.close()


def test_bash_keeps_the_line_when_the_engine_is_gone_even_under_set_u(tmp_path):
    shell_or_skip("bash")
    argv, setup = SHELLS["bash"]
    term = Terminal(argv, setup.format(scripts=SCRIPTS) + "; set -u; _sewshi_bin=/nonexistent", tmp_path)
    try:
        term.settle()
        term.type("sewshi chat --effort=me\tdium\r")  # nothing to complete, but the typed line survives
        term.expect(re.escape("ARGS<chat --effort=medium>"))
    finally:
        term.close()


@pytest.mark.parametrize("shell", ["bash", "zsh"])
def test_the_scripts_find_sewshi_through_a_symlink_and_despite_cdpath(shell, tmp_path):
    """bash-completion's loader, or a dotfiles repo, may reach the script through a symlink."""
    if not shutil.which(shell):
        pytest.skip(f"no {shell} here")
    link = tmp_path / f"sewshi.{shell}"
    link.symlink_to(SCRIPTS / f"sewshi.{shell}")
    script = (f"cd {SCRIPTS} && source ./sewshi.{shell} && echo \"$_sewshi_bin\" && cd {tmp_path} && "
              f"source {link.name} && echo \"$_sewshi_bin\"")
    if shell == "zsh":
        script = "autoload -Uz compinit; compinit -u -D; " + script
    out = subprocess.run([shell, "-f" if shell == "zsh" else "--norc", "-c", script], capture_output=True, text=True,
                         env={**os.environ, "CDPATH": f".:{tmp_path}"}, check=True)
    assert out.stdout.splitlines() == [str(REPO / ".venv" / "bin" / "sewshi")] * 2, out.stdout


def test_zsh_asks_once_per_tab_whatever_the_matcher_list(tmp_path):
    shell_or_skip("zsh")
    argv, setup = SHELLS["zsh"]
    log = tmp_path / "runs"
    term = Terminal(argv, setup.format(scripts=SCRIPTS) + f"; _sewshi_bin={wrapper(tmp_path, log)}", tmp_path)
    try:
        term.settle()
        log.write_text("")
        term.type("sewshi use mini\t\r")  # only the third matcher (substring) finds inkling-mini
        term.expect(re.escape("ARGS<use inkling-mini>"))
        assert log.read_text().count("run") == 1
    finally:
        term.close()


@pytest.mark.parametrize("shell", ["bash", "bash without bash-completion"])
def test_bash_lists_paths_sorted_and_menu_complete_inserts_bare_values(shell, tmp_path):
    shell_or_skip(shell)
    argv, setup = SHELLS[shell]
    for name in (f"d_{c}" for c in "jihgfedcba"):
        (tmp_path / name).mkdir()
    term = Terminal(argv, setup.format(scripts=SCRIPTS), tmp_path)
    try:
        term.settle()
        term.type("sewshi chat -C d_\t\t")
        listed = re.findall(r"^d_[a-j]/", term.settle(), re.M)
        assert listed == sorted(listed) and len(listed) == 10, listed
    finally:
        term.close()
    inputrc = tmp_path / "inputrc"
    inputrc.write_text("TAB: menu-complete\n")
    term = Terminal(argv, setup.format(scripts=SCRIPTS), tmp_path, inputrc=inputrc)
    try:
        term.type("sewshi chat deep -e \t\r")  # menu-complete inserts the first value: no description
        term.expect(re.escape("ARGS<chat deep -e off>"))
    finally:
        term.close()


@pytest.mark.parametrize("shell", ["bash", "bash without bash-completion"])
def test_bash_paths_when_readline_replaces_more_or_less_than_the_path(shell, tmp_path):
    """No '=' in COMP_WORDBREAKS (lldpcli's completion leaves it so), and completion-ignore-case."""
    shell_or_skip(shell)
    argv, setup = SHELLS[shell]
    (tmp_path / "somedir").mkdir()
    (tmp_path / "log:12.txt").touch()
    term = Terminal(argv, setup.format(scripts=SCRIPTS) + "; COMP_WORDBREAKS=${COMP_WORDBREAKS//=/}", tmp_path,
                    HOME=str(tmp_path))
    try:
        for keys, ran in (("sewshi chat --cd=som", "chat --cd=somedir/"), ("sewshi chat --cd=~/som", "chat --cd=~/somedir/")):
            term.type(keys + "\t\r")
            term.expect(re.escape(f"ARGS<{ran}>"))
    finally:
        term.close()
    inputrc = tmp_path / "inputrc"
    inputrc.write_text("set completion-ignore-case on\n")
    term = Terminal(argv, setup.format(scripts=SCRIPTS), tmp_path, inputrc=inputrc)
    try:
        term.type("sewshi chat -f LOG:1\t\r")  # a case-folded match readline cannot put in: leave the line be
        term.expect(re.escape("ARGS<chat -f LOG:1>"))
    finally:
        term.close()


def test_zsh_recovers_from_a_tab_cut_short_and_speaks_without_a_format_style(tmp_path):
    shell_or_skip("zsh")
    argv, setup = SHELLS["zsh"]
    slow, flag, log = tmp_path / "slow-sewshi", tmp_path / "slow", tmp_path / "runs"
    slow.write_text(f"#!/bin/sh\necho run >> {log}\n[ -e {flag} ] && sleep 3\n"
                    f"exec {REPO / '.venv' / 'bin' / 'sewshi'} \"$@\"\n")
    slow.chmod(0o755)
    term = Terminal(argv, setup.format(scripts=SCRIPTS) + f"; _sewshi_bin={slow}", tmp_path)
    try:
        term.type("sewshi use co\t\r")  # fills the answer kept for a <tab>
        term.expect(re.escape("ARGS<use coder>"))
        flag.touch()
        term.type("sewshi chat deep -e \t")
        time.sleep(0.8)
        term.type("\x03")  # ctrl+c while the engine runs: zsh keeps the line
        term.settle()
        flag.unlink()
        term.type("\t")  # the same line again: asked anew, not the models kept from `use`
        term.expect(re.escape("enable_thinking=false"))
        assert log.read_text().count("run") == 3
    finally:
        term.close()
    bare = setup.replace("zstyle ':completion:*:descriptions' format '[%d]'; zstyle ':completion:*:messages' format '[%d]';", "")
    assert bare != setup
    term = Terminal(argv, bare.format(scripts=SCRIPTS), tmp_path)  # oh-my-zsh sets no format style
    try:
        term.type("sewshi api nope -e \t")
        term.expect(re.escape("there is no model called nope"))
    finally:
        term.close()
