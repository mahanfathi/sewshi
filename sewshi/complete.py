"""Tab completion for bash and zsh: `sewshi __complete` answers every <tab>.

deploy/completion/sewshi.bash and sewshi.zsh are only glue: they hand over the command line and where
the cursor is, and this module reads the line the way argparse will (cli.build_parser) and answers with
commands, options or values: models from config/models.yaml, the thinking levels of the model named on
the line (before or after the cursor), opencode's sessions, test names, URLs. Nothing is generated or
cached, so a new command, option or model completes at once. Only a new argument that takes a value
needs a line in VALUES (or FREE, for free text); tests/test_complete.py fails until it has one.

The shells ask in their own terms:
  zsh   `sewshi __complete zsh INDEX -- WORD...`: zsh's words after `sewshi`, the one at INDEX cut at the
        cursor. It gets every candidate as `value:description` and does the matching itself, so the
        user's matcher-list (case-insensitive, substring) applies.
  bash  `sewshi __complete bash COMP_TYPE COLUMNS BREAKS POINT -- COMP_LINE`: the raw line, split here by
        bash's quoting rules, so it reads the same with or without bash-completion (BREAKS: which of `=`
        and `:` are in COMP_WORDBREAKS). It gets only the matching candidates, with descriptions when
        it is about to list several, each cut to the part readline replaces.
The answer starts with `kind<TAB>tag<TAB>label<TAB>prefix`:
  kind    `words` (the candidates follow, one per line), `files` or `dirs` (the shell completes paths
          itself), `message` (free text: zsh shows the label) or `none`
  prefix  what the typed word holds before the value (`--effort=`, `-e`); zsh sets it aside
For paths, bash gets three lines instead of candidates: the path typed so far, then what each path
loses and gains to fit what readline replaces (it splits words at `:`, and at `=` only when that is in
COMP_WORDBREAKS).
A <tab> must never hang or print into the line: llama-swap gets 0.3 s, opencode's database is opened
read-only, and any error means no candidates (the reason goes to stderr, which the scripts drop).
"""

import argparse
from dataclasses import dataclass, field
from functools import cache
import json
import os
from pathlib import Path
import re
import shlex
import sys
import time
import traceback
import unicodedata

from .registry import CURRENT, LEVELS, LOCAL_URL, load
from .system import api_key, http, tailnet_api_url

TUNNEL_URL = "http://localhost:9292/v1"  # the far end of `sewshi info`'s SSH tunnel
USAGE = ("usage: sewshi __complete zsh INDEX -- WORD...\n"
         "       sewshi __complete bash COMP_TYPE COLUMNS BREAKS POINT -- COMP_LINE")


@dataclass
class Answer:
    kind: str = "none"  # words, files, dirs, message or none
    tag: str = "values"  # zsh's name for the group: models, levels, ...
    label: str = "value"  # what the candidates are; zsh shows it above them
    items: list = field(default_factory=list)  # (value, description)
    prefix: str = ""  # what the typed word holds before the value: `--effort=`, `-e`


@dataclass
class Line:
    """What the words on the line say, before and after the cursor."""
    command: str | None = None
    given: dict = field(default_factory=dict)  # dest -> the value(s) on the line
    typed: str = ""  # the value being typed


def offer(tag, label, items):
    return Answer("words", tag, label, list(items))


def message(label):
    return Answer("message", label=label)


# What the values come from.

@cache
def registry():
    return load()


@cache
def loaded():
    """What llama-swap has loaded, if it answers at once: a <tab> never waits for it."""
    try:
        key = api_key() if registry().require_api_key else None
        status, body = http("GET", LOCAL_URL.removesuffix("/v1") + "/running", key=key, timeout=0.3)
    except (Exception, SystemExit):  # no secrets file, or no registry
        return ()
    if status != 200 or not isinstance(body, dict):
        return ()
    return tuple(entry.get("model") for entry in body.get("running", []))


def holds_a_session(model):
    from .chat import MIN_CONTEXT
    return model.max_model_len >= MIN_CONTEXT


def chat_pick():
    """The model `sewshi chat` takes when none is named: the loaded one if it can hold a session."""
    models = registry().models
    fits = [alias for alias in loaded() if alias in models and holds_a_session(models[alias])]
    return (fits or [registry().default])[0]


def model_items(fits=lambda model: True):
    """The models that fit, in the registry's order, with their names and what is loaded."""
    up = loaded()
    for model in registry().models.values():
        if fits(model):
            notes = [model.name]
            if model.alias == registry().default:
                notes.append("default")
            if model.alias in up:
                notes.append("loaded")
            yield model.alias, " · ".join(notes)


def embedding_items(fits=lambda model: True):
    """The embedding models: they load beside the chat model, never instead of it."""
    up = loaded()
    for model in registry().embedding_models.values():
        if fits(model):
            yield model.alias, " · ".join([model.name, "embeddings", *(["loaded"] if model.alias in up else [])])


def variant_items(line, fits=lambda model: True):
    """Variants (coder-instant) once the typed word names their model. Agents pick levels by these
    names and people with -e, so they stay out of the list until asked for."""
    for model in registry().models.values():
        if fits(model) and line.typed.startswith(f"{model.alias}-"):
            for name, level in model.variant_levels.items():
                yield name, f"{model.alias} at thinking {LEVELS[level]}"


def current_item(chat=False):
    """`current` routes to the loaded model. sewshi chat swaps one too small for a session out, and loads
    the default when nothing answers (llama-swap may be busy or down: say both)."""
    up = [alias for alias in loaded() if alias in registry().models]  # not the embedding models
    if not up:  # llama-swap's selector then loads its first target: the default's fastest variant
        return CURRENT, f"whatever is loaded, else {chat_pick() if chat else registry().default}"
    if chat and chat_pick() not in up:
        return CURRENT, f"whatever is loaded ({up[0]} is too small for a session: {chat_pick()})"
    return CURRENT, f"whatever is loaded: {up[0]}"


def models(line):
    return offer("models", "model", [*model_items(), *embedding_items()])


def switchable(line):
    return offer("models", "model", [*model_items(), *variant_items(line), *embedding_items()])


def unloadable(line):
    up = loaded()
    shown = lambda m: not up or m.alias in up
    return offer("models", "loaded model" if up else "model", [*model_items(shown), *embedding_items(shown)])


def agent_models(line):
    return offer("models", "model", [*model_items(holds_a_session), *variant_items(line, holds_a_session),
                                     current_item(chat=True)])


def api_models(line):
    return offer("models", "model", [*model_items(), *variant_items(line), *embedding_items(), current_item()])


def downloads(line):
    named = set(line.given.get("models", ()))
    fresh = lambda m: m.alias not in named
    return offer("models", "model", [*model_items(fresh), *embedding_items(fresh)])


def unknowable(value):
    """A value the shell has yet to expand ($M, $(...), `...`): what it will be, completion cannot know."""
    return isinstance(value, str) and ("$" in value or "`" in value)


def levels(line):
    """The thinking levels of the model named on the line, else of the one the command would use. Where
    the command would refuse a level, say why, as it would."""
    models, name = registry().models, line.given.get("model")
    if unknowable(name):
        return message(f"cannot tell which model {name} is")
    if line.command == "chat" and (line.given.get("continue_") or line.given.get("resume")):
        if line.given.get("prompt") is None:  # sewshi chat refuses any model or level on a resumed chat
            return message("a resumed chat keeps its model and level; switch inside with /models and ctrl+t")
        if name is None:
            return message("a resumed session keeps its level; name a model to change it")
    if name in registry().embedding_models:
        return message(f"{name} is an embedding model: it has no thinking levels"
                       + ("; chats need a chat model" if line.command == "chat" else ""))
    if line.command == "chat" and name in (None, CURRENT):
        name = chat_pick()
    name = name or registry().default
    model = models.get(name)
    if model is None:
        owner = next((m for m in models.values() if name in m.variant_levels), None)
        if owner and line.command == "chat" and not holds_a_session(owner):
            return message(f"{name} is too small for an agent session")
        if owner or name == CURRENT:
            return message(f"{name} has a fixed level; name its model to pick one")
        return message(f"there is no model called {name}")
    if line.command == "chat" and not holds_a_session(model):
        return message(f"{name} is too small for an agent session")
    items = [(LEVELS[key].lower(), sends(params)) for key, params in model.thinking.items()]
    return offer("levels", f"thinking level of {model.alias}", items or [("high", sends({}))])


def sends(params):
    """What a level adds to the request: {'chat_template_kwargs': {'enable_thinking': False}} ->
    enable_thinking=false. High adds nothing."""
    if not params:
        return "the model's own default"
    return " ".join(f"{key}={value if isinstance(value, str) else json.dumps(value)}"
                    for key, value in leaves(params))


def leaves(mapping):
    for key, value in mapping.items():
        yield from leaves(value) if isinstance(value, dict) else [(key, value)]


def opencode_db():
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "opencode" / "opencode.db"


def sessions(line):
    """opencode's sessions in the chat's directory (-C, else here), newest first, read from its own
    database, read-only. A schema an opencode upgrade changed says so instead of `no sessions`."""
    import sqlite3

    if unknowable(line.given.get("cd")):
        return message(f"cannot tell which directory {line.given['cd']} is; type its path")
    directory = Path(os.path.expanduser(line.given.get("cd") or ".")).resolve()  # as sewshi chat does
    where = str(directory).replace(str(Path.home()), "~", 1)
    db = opencode_db()
    if not db.is_file():
        return message(f"no opencode sessions in {where} yet")
    try:
        connection = sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True, timeout=0.2)
        try:
            rows = connection.execute(
                "SELECT id, title, model, time_updated FROM session_v2 WHERE directory = ?"
                " AND parent_id IS NULL AND time_archived IS NULL ORDER BY time_updated DESC LIMIT 50",
                (str(directory),)).fetchall()
        finally:
            connection.close()
    except (sqlite3.Error, ValueError):
        return message("cannot read opencode's sessions (did an opencode upgrade change its database?)")
    if not rows:
        return message(f"no opencode sessions in {where} yet")
    return offer("sessions", f"session in {where}",
                 [(id_, " · ".join(filter(None, (title or "untitled", used(model), ago(updated)))))
                  for id_, title, model, updated in rows])


def used(model):
    """The model a session ran on: coder/low, or provider/model for one that is not sewshi's."""
    try:
        spec = json.loads(model or "{}")
        name = spec.get("id", "")
        if spec.get("providerID") not in (None, "spark"):
            name = f"{spec['providerID']}/{name}"
        return name + (f"/{spec['variant']}" if spec.get("variant") else "")
    except (ValueError, AttributeError, TypeError):
        return ""


def ago(milliseconds):
    try:
        seconds = max(0.0, time.time() - float(milliseconds or 0) / 1000)
    except (TypeError, ValueError):
        return ""
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60)):
        if seconds >= size:
            return f"{int(seconds // size)}{unit} ago"
    return "just now"


def tests(line):
    from .accept import EMBEDDING_TESTS, TESTS

    try:  # after --model <an embedding model>, accept runs only these
        embedding = "model" in line.given and line.given["model"] in registry().embedding_models
    except (Exception, SystemExit):  # a registry that does not load: offer every test
        embedding = False
    return offer("tests", "test", [(name, milestone + (", slow: runs only when named" if name == "swap" else ""))
                                   for milestone, test in TESTS
                                   if (name := test.__name__.removeprefix("test_")) in EMBEDDING_TESTS or not embedding])


def urls(line):
    choices = [(LOCAL_URL, "loopback, on the Spark")]
    try:
        choices.append((tailnet_api_url(timeout=0.3), "the tailnet, through tailscale serve"))
    except SystemExit:  # offline: the other URLs still work
        pass
    choices.append((TUNNEL_URL, "an SSH tunnel's end (sewshi info)"))
    return offer("urls", "base URL", choices)


def files(line):
    return Answer("files", "files", "file")


def directories(line):
    return Answer("dirs", "directories", "directory")


# Every argument that takes a value, by (command, dest): what <tab> offers. Arguments with `choices`
# offer those; FREE ones are free text, where zsh shows what to type.
VALUES = {
    ("use", "model"): switchable,
    ("unload", "model"): unloadable,
    ("chat", "model"): agent_models, ("chat", "effort"): levels, ("chat", "cd"): directories,
    ("chat", "file"): files, ("chat", "resume"): sessions,
    ("api", "model"): api_models, ("api", "effort"): levels, ("api", "base_url"): urls,
    ("client-config", "base_url"): urls,
    ("download", "models"): downloads,
    ("accept", "base_url"): urls, ("accept", "model"): models, ("accept", "only"): tests,
    ("bench", "model"): models, ("bench", "base_url"): urls,
}
FREE = {("chat", "prompt"), ("api", "prompt"), ("api", "system"), ("api", "max_tokens"), ("api", "dimensions"),
        ("bench", "runs")}


# Reading the line the way argparse will.

def commands(parser):
    """name -> (subparser, help) for the parser's subcommands, in --help's order."""
    action = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    helps = {choice.dest: choice.help for choice in action._choices_actions}
    return {name: (sub, helps.get(name) or "") for name, sub in action.choices.items()}


def positionals(parser):
    return [action for action in parser._actions if not action.option_strings]


def takes_value(action):
    return action.nargs != 0


def options_in(parser, word):
    """The options a word names, each with the value attached to it (None: the value is the next word),
    as argparse reads them: --effort=low, --eff low (an unambiguous prefix), -e=low, -elow, and runs of
    flags such as -cp 'msg' or -ce low. Empty for a word argparse would refuse."""
    known = parser._option_string_actions
    name, eq, value = word.partition("=")
    if word in known:
        return [(known[word], None)]
    if eq and name in known:
        return [(known[name], value)]
    if word.startswith("--"):
        matches = {action for string, action in known.items() if string.startswith(name)}
        return [(matches.pop(), value if eq else None)] if len(matches) == 1 else []
    found = []
    for i in range(1, len(word)):  # -cp: the flag -c, then -p, whose value is the next word
        action = known.get(f"-{word[i]}")
        if action is None:
            return []
        if takes_value(action):
            rest = word[i + 1:]
            if i > 1 and rest.startswith("="):  # -ce=low: argparse drops the = after a run of flags
                return [*found, (action, rest[1:])]
            return [*found, (action, rest or None)]
        found.append((action, None))
    return found


class Reader:
    """argparse's reading of a command line, one word at a time."""

    def __init__(self, parser):
        self.top, self.parser, self.command = parser, parser, None
        self.used, self.given, self.loose = set(), {}, []
        self.waiting, self.ended, self.lost = None, False, False

    def read(self, word):
        if self.waiting:  # the value of the option before it
            self.value(self.waiting, word)
        elif word == "--" and not self.ended:
            self.ended = True  # only positional arguments after this
        elif word.startswith("-") and word != "-" and not self.ended:
            for action, value in options_in(self.parser, word):
                self.used.add(action)
                if not takes_value(action):
                    self.given[action.dest] = True
                elif value is None:
                    self.waiting = action
                else:
                    self.value(action, value)
        elif self.command is None:
            found = commands(self.top).get(word)
            if found is None:
                self.lost = True  # not a sewshi command
            else:
                self.command, self.parser, self.used = word, found[0], set()
        else:
            self.loose.append(word)

    def value(self, action, value):
        self.waiting = None
        if isinstance(action, argparse._AppendAction) or action.nargs in ("*", "+"):
            self.given.setdefault(action.dest, []).append(value)
        else:
            self.given[action.dest] = value


TYPED = object()  # the positional slot the typed word fills


def complete(parser, before, typed, after=()):
    """What fits the word being typed (`typed`) between the words `before` and `after` the cursor (all
    unquoted), as an Answer. The words after the cursor fill in the line (a model named later, -c given
    later) but never change what the typed word is."""
    reader = Reader(parser)
    for word in before:
        reader.read(word)
    if reader.lost:
        return Answer()  # nothing sensible to offer
    waiting, ended, count = reader.waiting, reader.ended, len(reader.loose)
    option = typed.startswith("-") and not ended and not waiting
    if reader.command:
        if waiting:
            reader.waiting = None  # the typed word is its value
        elif not option:
            reader.loose.append(TYPED)
        for word in after:
            reader.read(word)
        rest = list(reader.loose)
        for action in positionals(reader.parser):  # given out in order, as argparse does
            if action.nargs in ("*", "+"):
                reader.given[action.dest], rest = [w for w in rest if w is not TYPED], []
            elif rest and (word := rest.pop(0)) is not TYPED:
                reader.given[action.dest] = word
    line = Line(reader.command, reader.given, typed)

    if waiting:
        return values(line, waiting)
    if option:
        found = options_in(reader.parser, typed)
        if found and takes_value(found[-1][0]) and found[-1][1] is not None:  # --effort=me, -eme, -ceme
            action, value = found[-1]
            line.given.update((flag.dest, True) for flag, _ in found[:-1])
            line.typed = value
            answer = values(line, action)
            answer.prefix = typed[:len(typed) - len(value)]
            return answer
        return options(reader.parser, reader.used, line)
    if line.command is None:
        return offer("commands", "command", [(name, about) for name, (_, about) in commands(parser).items()])
    slot = next_slot(reader.parser, count)
    return values(line, slot) if slot else Answer()


def next_slot(parser, count):
    """The positional argument the next word fills, after `count` positional words."""
    for action in positionals(parser):
        if action.nargs in ("*", "+") or count == 0:
            return action
        count -= 1
    return None


def values(line, action):
    """What an argument takes: its VALUES entry, else its choices, else free text."""
    if provider := VALUES.get((line.command, action.dest)):
        return provider(line)
    if action.choices:
        label = gist(action.help) or action.metavar or action.dest
        return offer("values", label, [(str(choice), "") for choice in action.choices])
    return message(gist(action.help) or (action.metavar or action.dest).lower())


# Options a command takes only with one kind of model (by dest): sewshi api refuses the others.
CHAT_ONLY = {"api": {"effort", "system", "max_tokens", "stream"}}
EMBEDDING_ONLY = {"api": {"query", "dimensions"}}


def fits_the_model(line, action):
    """False for an option the command would refuse with the model on the line (else its default). Only
    these options read the registry, so the rest still complete while config/models.yaml is broken."""
    chat_only = action.dest in CHAT_ONLY.get(line.command, ())
    if not chat_only and action.dest not in EMBEDDING_ONLY.get(line.command, ()):
        return True
    name = line.given.get("model")
    if unknowable(name):
        return True  # $M: cannot tell, so offer everything
    try:
        model = registry().embedding_models.get(name or registry().default)
    except (Exception, SystemExit):  # a registry that does not load: cannot tell either
        return True
    if chat_only:
        return model is None
    return model is not None and (action.dest != "dimensions" or bool(model.shorter_vectors))


def options(parser, used, line=None):
    """The options still open: not given yet (unless repeatable), not ruled out by one that was, and
    taken with the model on the line."""
    closed = {action for action in used if not isinstance(action, argparse._AppendAction)}
    for group in parser._mutually_exclusive_groups:
        if used & set(group._group_actions):
            closed |= set(group._group_actions)
    shown = [action for action in parser._actions
             if action.option_strings and action not in closed and action.help != argparse.SUPPRESS
             and (line is None or fits_the_model(line, action))]
    shown.sort(key=lambda action: isinstance(action, argparse._HelpAction))  # -h, --help last
    return offer("options", "option", [(string, gist(action.help)) for action in shown for string in action.option_strings])


def gist(text):
    """The first clause of a help text, which is what fits on a completion line ("e.g. " goes on)."""
    text = re.split(r" \(|; |(?<!e\.g)(?<!i\.e)\. ", (text or "").replace("%%", "%"))[0]
    return text.strip().rstrip(".")


# Words as the shells give them.

def unquote(word):
    """A word as the command will get it: 'my dir' -> my dir. The word being typed may have a quote
    still open; it is closed first."""
    for closing in ("", "'", '"'):
        try:
            parts = shlex.split(word + closing)
        except ValueError:
            continue
        return parts[0] if len(parts) == 1 else word
    return word


REDIRECTION = re.compile(r"\d*(?:<<<|<<-?|<>|<&|>>|>&|>\||<|>)|&>>?")


def words_of(line):
    """(start, end, is_redirection) for each word of a bash command line, quotes and escapes kept as they
    are: split at unquoted blanks, with `<` and `>` operators as words of their own. Quotes, escapes and
    substitutions ($(...), ${...}, `...`) are skipped whole, blanks inside them included."""
    found, i, n = [], 0, len(line)
    while i < n:
        if line[i] in " \t\n":
            i += 1
        elif operator := REDIRECTION.match(line, i):
            found.append((i, operator.end(), True))
            i = operator.end()
        else:
            start = i
            while i < n and line[i] not in " \t\n<>":
                i = past(line, i)
            found.append((start, i, False))
    return found


def past(line, i):
    """The index just past the shell construct at line[i]: an escape, a quoted string, a substitution,
    or else one character."""
    n, char = len(line), line[i]
    if char == "\\":
        return min(i + 2, n)
    if char == "'":
        end = line.find("'", i + 1)
        return n if end < 0 else end + 1
    if line.startswith("$'", i):  # backslashes escape here, as in double quotes
        i += 2
        while i < n and line[i] != "'":
            i += 2 if line[i] == "\\" else 1
        return min(i + 1, n)
    if char == '"':
        i += 1
        while i < n and line[i] != '"':
            i = past(line, i) if line[i] == "\\" or line.startswith(("$(", "${", "`"), i) else i + 1
        return min(i + 1, n)
    if char == "`":
        i += 1
        while i < n and line[i] != "`":
            i += 2 if line[i] == "\\" else 1
        return min(i + 1, n)
    if line.startswith(("$(", "${"), i):
        opening, closing = line[i + 1], ")" if line[i + 1] == "(" else "}"
        depth, i = 1, i + 2
        while i < n and depth:
            depth += {opening: 1, closing: -1}.get(line[i], 0)
            i = i + 1 if line[i] in (opening, closing) else past(line, i)
        return i
    return i + 1


def split_line(line, point):
    """A bash command line (COMP_LINE, the cursor at POINT) as (raw words before the cursor's word, that
    word up to the cursor, raw words after it, whether that word is a redirection's target). The
    command itself, redirections and their targets are left out, as argparse never sees them."""
    point = max(0, min(point, len(line)))
    spans = words_of(line)
    current = next((s for s in spans if not s[2] and s[0] <= point <= s[1]), None)
    if current is None:
        current = (point, point, False)
        spans = sorted([*spans, current])
    at = spans.index(current)
    target = at > 0 and spans[at - 1][2]
    before, after, skip = [], [], True  # skip the command word
    for index, (start, end, redirection) in enumerate(spans):
        if index == at:
            continue
        if redirection or (index > 0 and spans[index - 1][2]):
            continue
        if skip:
            skip = False
            continue
        (before if index < at else after).append(line[start:end])
    return before, line[current[0]:point], after, target


def readline_start(raw, breaks):
    """Where readline starts the text it replaces in `raw` (the typed word up to the cursor): after a quote
    still open, else after the last unquoted, unescaped break character among `breaks`."""
    start, quote, opened, i = 0, None, 0, 0
    while i < len(raw):
        char = raw[i]
        if quote:
            if char == quote:
                quote = None
            elif char == "\\" and quote == '"':
                i += 1
        elif char == "\\":
            i += 1
        elif char in "'\"":
            quote, opened = char, i
        elif char in breaks:
            start = i + 1
        i += 1
    return opened + 1 if quote else start


# Answering the shell.

def plain(text):
    """One line of printable text: the protocol is lines of tab-separated fields, and a session title
    could hold terminal escapes."""
    return " ".join("".join(" " if unicodedata.category(c) == "Cc" else c for c in str(text)).split())


def header(answer, label=None):
    return "\t".join(map(plain, (answer.kind, answer.tag, answer.label if label is None else label, answer.prefix)))


def for_zsh(answer):
    """_describe splits `value:description` at the first bare colon and drops backslashes, and the label
    goes through prompt expansion, so all three are escaped."""
    yield header(answer, label=plain(answer.label).replace("%", "%%"))
    for value, note in answer.items:
        value = plain(value).replace("\\", "\\\\").replace(":", "\\:")
        note = plain(note).replace("\\", "\\\\")
        yield f"{value}:{note}" if note else value


def columns_of(text):
    """Terminal columns: wide East Asian characters take two, combining marks none."""
    return sum(0 if unicodedata.combining(c) else 2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)


def clip(text, limit):
    if columns_of(text) <= limit:
        return text
    out, used = "", 0
    for char in text:
        if used + columns_of(char) > limit - 1:
            break
        out, used = out + char, used + columns_of(char)
    return out + "…"


def for_bash(answer, raw, comp_type="9", columns=80, breaks="=:"):
    """bash's COMPREPLY for the typed word `raw` (as typed, up to the cursor): only the candidates that
    match, each cut to what readline replaces, described when bash is about to list several."""
    typed = unquote(raw)
    keep = len(unquote(raw[:readline_start(raw, breaks)]))  # what readline leaves of the typed word
    yield header(answer)
    if answer.kind in ("files", "dirs"):
        start = len(answer.prefix)  # the path starts after --cd= or -C
        yield typed[start:]  # the path typed so far, which bash completes itself
        yield typed[start:keep] if keep > start else ""  # what readline keeps of the path (log: in log:1)
        yield typed[keep:start] if keep < start else ""  # what it replaces before the path (--cd=)
        return
    found = [(answer.prefix + plain(value), plain(note)) for value, note in answer.items
             if (answer.prefix + plain(value)).startswith(typed)]
    if len(found) < 2 or comp_type in ("37", "42") or not any(note for _, note in found):
        # One candidate, or bash is inserting them (menu-complete, insert-completions): bare values.
        yield from (value[keep:] for value, _ in found)
        return
    width = max(columns_of(value[keep:]) for value, _ in found)
    for value, note in found:  # bash lists these as they are, and inserts only what they all share
        shown = value[keep:] + " " * (width - columns_of(value[keep:]))
        yield clip(f"{shown}  ({note})", max(columns - 1, width + 6)) if note else value[keep:]


def main(parser, argv):
    """`sewshi __complete zsh INDEX -- WORD...` or `sewshi __complete bash COMP_TYPE COLUMNS BREAKS POINT --
    COMP_LINE`: print the answer, and nothing else."""
    if argv[:1] not in (["bash"], ["zsh"]) or "--" not in argv:
        raise SystemExit(USAGE)
    split = argv.index("--")
    shell, settings, rest = argv[0], argv[1:split], argv[split + 1:]
    try:
        if shell == "zsh":
            index = int(settings[0])
            words = [unquote(word) for word in rest]
            answer = complete(parser, words[:index], words[index] if index < len(words) else "", words[index + 1:])
            lines = list(for_zsh(answer))
        else:
            comp_type, columns, breaks, point = settings
            before, raw, after, target = split_line(rest[0] if rest else "", int(point))
            answer = files(None) if target else complete(parser, [unquote(w) for w in before], unquote(raw),
                                                          [unquote(w) for w in after])
            lines = list(for_bash(answer, raw, comp_type, int(columns) if columns.isdigit() else 80, breaks))
    except (Exception, SystemExit):  # a broken registry or database, a malformed call: no candidates
        traceback.print_exc()
        lines = [header(Answer())]
    sys.stdout.write("".join(f"{line}\n" for line in lines))
