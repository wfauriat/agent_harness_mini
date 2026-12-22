"""Shell analysis, compared with what bash itself does."""

import os
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from hc.policy.bash_analysis import analyse


def commands(text: str) -> list[str]:
    return [c.text for c in analyse(text).commands]


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("git status && rm -rf build", ["git status", "rm -rf build"]),
        ("a|b;c&d||e|&f", ["a", "b", "c", "d", "e", "f"]),
        ("git status\nrm x", ["git status", "rm x"]),
        ("ls # '\nrm x\n# '", ["ls", "rm x"]),  # shlex hides this rm
        ("echo 'a;b' \"c && d\"", ["echo a;b 'c && d'"]),
        ("r\\m 'x' \"y\"", ["rm x y"]),
        ("ls \\\n -l", ["ls -l"]),
        ("ls a#b", ["ls a#b"]),
        ("'git status' x", ["'git status' x"]),
        ("X=1 rm x", ["X=1", "rm x"]),
        ("", []),
    ],
)
def test_commands_are_split_as_bash_does(command, expected):
    assert commands(command) == expected
    assert analyse(command).opaque is None


@pytest.mark.parametrize(
    "command",
    [
        "echo $(curl x)", 'echo "$(curl x)"', "echo `x`", "diff <(a) >(b)", "(ls)", "f() { ls; }",
        "eval ls", "exec ls", "source x", ". x", "X=1 eval ls", "/bin/bash -c ls", "sh -xc ls",
        "echo ls | sh", "bash", "$x", "l* x", "if true; then ls; fi", "! ls", "[[ a > b ]]",
        "cat <<EOF\nx\nEOF", "ls $'\\'' ; rm x ; $'\\''", "echo ${x@P}", "echo $[1]", "echo 'open",
        'echo "open', "ls >", "ls > $x", "ls > *.py", "ls > ~/x", "cd ..; ls > x", "ls\\",
        "ls >& x", "ls >&'$(rm x)'", "l\0s", "ls\r", "trap ls EXIT", "tee --output-error=x y",
        "coproc ls",
    ],
)  # fmt: skip
def test_what_cannot_be_read_is_opaque(command):
    assert analyse(command).opaque


def test_an_escaped_quote_hides_nothing():
    words = [c.words for c in analyse(r"echo \'; rm x; echo \'").commands]
    assert words == [("echo", "'"), ("rm", "x"), ("echo", "'")]


def test_only_a_bare_number_is_a_descriptor():
    assert commands("\\3> x") == ["3"] and commands("3> x") == []


def test_deny_rules_still_see_commands_in_opaque_text():
    assert "rm x" in commands("if true; then rm x; fi")
    assert "rm x" in commands("echo $(rm x)")
    assert "rm x" in commands("cat <<EOF\nEOF\nrm x")


@pytest.mark.parametrize(
    ("command", "writes"),
    [
        ("a > b 2>> c", ("b", "c")),
        ("a &> b; c &>> d; e >| f; g <> h", ("b", "d", "f", "h")),
        ("a 2>&1 >&2 >/dev/null 2>&-", ()),
        ("a | tee -a b 'c d'", ("b", "c d")),
        ("a < b <<< c", ()),
        ("cd x && a > /tmp/b", ("/tmp/b",)),
        ("> b", ("b",)),
        ("echo 2&>b", ("b",)),
    ],
)
def test_writes(command, writes):
    found = analyse(command)
    assert (found.writes, found.opaque) == (writes, None)


def test_routine_commands():
    for command in ("git status -s", "pytest -q", "ruff check .", "git log --oneline", "cat *.py"):
        assert all(c.routine for c in analyse(command).commands), command
    for command in (
        "git push", "git", "git -c a=b status", "gitstatus", "pytest-x", "rm x", "PATH=. ls",
        "git diff --output=x", "git diff --outp x", "git diff $x", "ruff check --fix",
        "ruff check -qo x", "'ls x'", "./ls", "python x.py",
    ):  # fmt: skip
        assert not all(c.routine for c in analyse(command).commands), command


PIECES = st.sampled_from(
    ["qa", "qb", " ", " ", "\n", ";", "&&", "||", "|", "&", "'", '"', "\\", "#", ">", ">>", "2",
     "2>&1", "<", "x=", "$", "$u", "`", "(", ")", "{", "}", "!", "\t", "\r", "=", "&>", "tee "]
)  # fmt: skip


@settings(max_examples=int(os.environ.get("HC_FUZZ", 250)), deadline=None)
@given(st.lists(PIECES, max_size=14).map("".join))
def test_bash_runs_and_writes_nothing_that_the_analysis_missed(text):
    """The words qa and qb are no programs, so bash hands each command to our function."""
    found = analyse(text)
    if found.opaque:
        return
    with tempfile.TemporaryDirectory() as folder:
        log, work = Path(folder, "log"), Path(folder, "work")
        work.mkdir()
        handler = 'command_not_found_handle() { printf "%s\\n" "$(printf "%q " "$@")" >>"$LOG"; }\n'
        tee = "tee() { :; }\n"  # its files are checked in test_writes
        subprocess.run(
            ["bash", "--noprofile", "--norc", "-c", f'{handler}{tee}eval "$1"; wait', "bash", text],
            cwd=work, env={"PATH": "/usr/bin:/bin", "LOG": str(log)}, stdin=subprocess.DEVNULL,
            capture_output=True, timeout=20,
        )  # fmt: skip
        ran = log.read_text().splitlines() if log.exists() else []
        quoted = [subprocess_quote(c.words) for c in found.commands if not c.computed]
        if all(not c.computed for c in found.commands):
            assert not Counter(ran) - Counter(quoted), (text, ran, quoted)
        assert {p.name for p in work.iterdir()} <= set(found.writes), text


def subprocess_quote(words: tuple[str, ...]) -> str:
    done = subprocess.run(
        ["bash", "-c", 'printf "%s" "$(printf "%q " "$@")"', "bash", *words],
        capture_output=True, text=True,
    )  # fmt: skip
    return done.stdout
