"""What a shell command would do, as far as its text tells.

This follows bash's own rules for quotes, comments and newlines; `shlex` does not, so a command
could be hidden from it (DECISIONS.md, M4). Whatever cannot be read with certainty makes the
command opaque, and no rule can allow an opaque command.
"""

import re
import shlex
from dataclasses import dataclass

OPERATOR = re.compile(
    r"&>>|&>|<<<|<<-|<<|<>|<&|<|>>|>&|>\||>"  # redirections
    r"|&&|\|\||\|&|\||;;&|;;|;&|;|&|\n|\(|\)"  # ends of commands
)
WRITES = {">", ">>", ">|", "&>", "&>>", ">&", "<>"}
READS = {"<", "<<<", "<&", "<<", "<<-"}
HARMLESS_TARGETS = {"/dev/null", "/dev/stdout", "/dev/stderr"}
CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")  # bash drops NULs, for example

SYNTAX = {
    "if", "then", "elif", "else", "fi", "for", "select", "while", "until", "do", "done",
    "case", "esac", "function", "time", "coproc", "{", "}", "!", "[[",
}  # fmt: skip
RUNS_TEXT = {"eval", "exec", "source", ".", "trap"}
SHELLS = {"bash", "sh", "dash", "zsh", "ksh"}
MOVES = {"cd", "pushd", "popd"}
ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\+?=")

# Commands that run without asking, inside a sandbox, unless an option matches the expression.
# git accepts shortened options. pytest runs the project's code: only the sandbox limits it.
ROUTINE: dict[tuple[str, ...], str | None] = {
    ("git", "status"): None,
    ("git", "diff"): r"--ou",
    ("git", "log"): r"--ou",
    ("ls",): None,
    ("pwd",): None,
    ("cat",): None,
    ("head",): None,
    ("tail",): None,
    ("wc",): None,
    ("pytest",): None,
    ("python", "-m", "pytest"): None,
    ("python3", "-m", "pytest"): None,
    ("ruff", "check"): r"--(?:fix|add-noqa|output-file|config)|-[a-z]*o",
}


@dataclass(frozen=True, slots=True)
class Command:
    """One simple command: its words, without their quotes."""

    words: tuple[str, ...]
    computed: bool = False  # a word is expanded by the shell, so its value is unknown

    @property
    def text(self) -> str:
        """What rules match. Quotes remain only where a word would look like several."""
        return " ".join(
            shlex.quote(w) if not w or re.search(r"[\s'\"\\]", w) else w for w in self.words
        )

    @property
    def routine(self) -> bool:
        for prefix, writing_option in ROUTINE.items():
            if self.words[: len(prefix)] == prefix:
                if writing_option is None:
                    return True
                rest = self.words[len(prefix) :]
                return not self.computed and not any(re.match(writing_option, w) for w in rest)
        return False


@dataclass(frozen=True, slots=True)
class Analysis:
    commands: tuple[Command, ...]
    writes: tuple[str, ...]  # files written by redirections or tee
    opaque: str | None  # why the text does not tell what will run


def analyse(command: str) -> Analysis:
    return _Scanner(command).run()


class _Scanner:
    """After an opaque construct it carries on, so that deny rules still see most commands."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.at = 0
        self.commands: list[Command] = []
        self.writes: list[str] = []
        self.opaque: str | None = None
        self.moves = False
        self._new_command()
        self._new_word()

    def _new_command(self) -> None:
        self.words: list[tuple[str, bool]] = []  # with whether each is computed
        self.redirection: str | None = None  # waiting for its target

    def _new_word(self) -> None:
        self.word: str | None = None  # None between words; "" is a word, written ''
        self.computed = False
        self.quoted = False

    def _give_up(self, reason: str) -> None:
        self.opaque = self.opaque or reason

    def _add(self, text: str) -> None:
        self.word = (self.word or "") + text

    def run(self) -> Analysis:
        text = self.text
        if CONTROL_CHARACTERS.search(text):
            self._give_up("control characters")
        while self.at < len(text):
            char = text[self.at]
            self.quoted |= char in "\\'\""
            if char == "\\":
                self._backslash()
            elif char == "'":
                end = text.find("'", self.at + 1)
                if end < 0:
                    self._give_up("an unclosed quote")
                    end = len(text)
                self._add(text[self.at + 1 : end])
                self.at = end + 1
            elif char == '"':
                self._double_quotes()
            elif char in "$`":
                self._expansion(quoted=False)
            elif char in " \t":
                self._end_word()
                self.at += 1
            elif char == "#" and self.word is None:
                end = text.find("\n", self.at)
                self.at = end if end >= 0 else len(text)
            elif match := OPERATOR.match(text, self.at):
                self.at = match.end()
                self._operator(match[0])
            else:
                self.computed |= char in "*?[{~"
                self._add(char)
                self.at += 1
        self._end_command()
        if self.moves and any(not name.startswith("/") for name in self.writes):
            self._give_up("a relative file name after cd")
        return Analysis(tuple(self.commands), tuple(self.writes), self.opaque)

    def _backslash(self) -> None:
        escaped = self.text[self.at + 1 : self.at + 2]
        if not escaped:
            self._give_up("an unfinished line")
        elif escaped != "\n":  # which would continue the line
            self._add(escaped)
        self.at += 2

    def _double_quotes(self) -> None:
        self._add("")
        self.at += 1
        while self.at < len(self.text):
            char = self.text[self.at]
            if char == '"':
                self.at += 1
                return
            if char in "$`":
                self._expansion(quoted=True)
            elif char == "\\" and self.text[self.at + 1 : self.at + 2] in tuple('$`"\\\n'):
                self._backslash()
            else:
                self._add(char)
                self.at += 1
        self._give_up("an unclosed quote")

    def _expansion(self, *, quoted: bool) -> None:
        """At a `$` or a backtick."""
        rest = self.text[self.at :]
        if rest[0] == "`" or rest.startswith("$("):
            self._give_up("command substitution")
        elif rest.startswith("${") and not re.match(r"\$\{\w+\}", rest):
            self._give_up("a computed value")  # some forms can run commands
        elif rest.startswith("$[") or (not quoted and rest.startswith(("$'", '$"'))):
            self._give_up("special quoting")
        self.computed = True
        self._add(rest[0])
        self.at += 1

    def _operator(self, operator: str) -> None:
        if operator in WRITES | READS:
            descriptor = self.word and self.word.isdigit() and not self.quoted  # as in 2>
            if not descriptor or operator.startswith("&"):
                self._end_word()
            self._new_word()
            if self.redirection:
                self._give_up("an unfinished redirection")
            if operator in ("<<", "<<-"):
                self._give_up("a heredoc")
            self.redirection = operator
            return
        self._end_command()
        if operator in "()":
            self._give_up("a subshell, function or process substitution")

    def _end_word(self) -> None:
        word, computed, operator = self.word, self.computed, self.redirection
        if word is None:
            return
        self._new_word()
        if operator is None:
            self.words.append((word, computed))
            return
        self.redirection = None
        if operator in (">&", "<&"):
            if not re.fullmatch(r"[0-9]+-?|-", word):
                self._give_up("a file name after >&")  # bash expands it twice, even in quotes
        elif operator in WRITES:
            self._write(word, computed)

    def _write(self, name: str, computed: bool) -> None:
        if computed:
            self._give_up("a computed file name")
        elif name not in HARMLESS_TARGETS:
            self.writes.append(name)

    def _end_command(self) -> None:
        self._end_word()
        if self.redirection:
            self._give_up("an unfinished redirection")
        words = self.words
        self._new_command()
        while words:
            first, computed = words[0]
            if first in SYNTAX:  # the command that follows still counts
                self._give_up("shell syntax")
            elif ASSIGNMENT.match(first):  # a command of its own: PATH=x can change the next
                self.commands.append(Command((first,), computed))
            else:
                break
            words = words[1:]
        if not words:
            return
        self.commands.append(Command(tuple(w for w, _ in words), any(c for _, c in words)))
        self._look_inside(words[0], words[1:])

    def _look_inside(self, first: tuple[str, bool], arguments: list[tuple[str, bool]]) -> None:
        name = first[0].rpartition("/")[2]
        plain = [word for word, _ in arguments if not word.startswith("-")]
        if first[1]:
            self._give_up("a computed command name")
        elif name in RUNS_TEXT:
            self._give_up(f"{name}, which runs other text")
        elif name in SHELLS and (
            not plain or any(re.match(r"-[a-zA-Z]*c", word) for word, _ in arguments)
        ):
            self._give_up(f"{name}, which runs other text")
        elif name in MOVES:
            self.moves = True
        elif name == "tee":
            for word, computed in arguments:
                if not word.startswith("-"):
                    self._write(word, computed)
                elif word not in ("-a", "--append", "-i", "-p"):
                    self._give_up("an unusual option of tee")
