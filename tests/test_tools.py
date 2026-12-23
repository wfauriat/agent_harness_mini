import os
import shutil

import pytest

from hc.core.types import ToolCall
from hc.policy.paths import PathError, confine
from hc.sandbox.local import LocalSandbox
from hc.session.blobs import BlobStore
from hc.tools.base import ToolRegistry, simple_schema
from hc.tools.builtin import builtin_tools
from hc.tools.builtin.todo import TodoArgs
from hc.tools.executor import ToolExecutor
from hc.tools.walk import glob_regex
from tests.fakes import AllowAllPolicy, FakeCheckpoints, RecordingSink, make_context


class Bench:
    """Calls the real tools through the real executor, on a temporary workspace."""

    def __init__(self, tmp_path, **options) -> None:
        self.root = tmp_path / "work"
        self.root.mkdir()
        self.blobs = tmp_path / "blobs"
        self.ctx = make_context(self.root, self.blobs, **options)
        self.executor = ToolExecutor(
            ToolRegistry(builtin_tools()), AllowAllPolicy(), RecordingSink()
        )

    def write(self, name: str, text: str) -> None:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode())

    async def round(self, *calls: tuple[str, dict]):
        made = [ToolCall(id=str(i), name=n, arguments=a) for i, (n, a) in enumerate(calls)]
        message, _ = await self.executor.run_round(made, self.ctx)
        return [(r.is_error, r.content[0].text) for r in message.tool_results()]

    async def ok(self, name: str, **arguments) -> str:
        [(is_error, text)] = await self.round((name, arguments))
        assert not is_error, text
        return text

    async def error(self, name: str, **arguments) -> str:
        [(is_error, text)] = await self.round((name, arguments))
        assert is_error, text
        return text


@pytest.fixture
def bench(tmp_path):
    return Bench(tmp_path)


@pytest.fixture
async def shell_bench(tmp_path):
    sandbox = LocalSandbox()
    yield Bench(tmp_path, sandbox=sandbox)
    await sandbox.close()


# -- acceptance tests of M3 ------------------------------------------------


async def test_a_read_after_an_edit_in_one_step_sees_the_edit(bench):
    bench.write("a.py", "x = 1\n")
    await bench.ok("read_file", path="a.py")
    edit = {"path": "a.py", "old_string": "1", "new_string": "2"}
    out = await bench.round(("edit_file", edit), ("read_file", {"path": "a.py"}))
    assert out == [(False, "Edited a.py."), (False, "     1\tx = 2")]


async def test_an_edit_after_an_outside_change_is_stale(bench):
    bench.write("a.py", "x = 1\n")
    await bench.ok("read_file", path="a.py")
    bench.write("a.py", "x = 1  # by the user\n")
    text = await bench.error("edit_file", path="a.py", old_string="1", new_string="2")
    assert "changed since you last read it" in text
    text = await bench.error("write_file", path="a.py", content="")
    assert "changed since you last read it" in text
    assert "by the user" in (bench.root / "a.py").read_text()


async def test_long_output_keeps_head_and_tail_and_can_be_read_in_full(shell_bench):
    text = await shell_bench.ok("bash", command="seq 1 50000")
    assert len(text) < 30_500
    assert text.startswith("1\n2\n") and text.endswith("\n49999\n50000")
    path = text.split("The full output is in ")[1].split(" ;")[0]
    assert len(open(path).read().splitlines()) == 50_000
    # The saved file is outside the workspace; the model can open it all the same.
    assert await shell_bench.ok("read_file", path=path, offset=25_000, limit=1) == (
        " 25000\t25000\n[lines 25000 to 25000 of 50000; continue with offset=25001]"
    )
    assert "25000:25000" in await shell_bench.ok(
        "grep", path=path, pattern="^25000$", output="lines"
    )


async def test_a_command_that_reads_input_fails_at_once_and_says_why(shell_bench):
    for command in ("read -r x", "python3 -c 'input()'"):
        text = await shell_bench.error("bash", command=command, timeout_s=5)
        assert "nobody is at the keyboard" in text and "Killed" not in text
    text = await shell_bench.error("bash", command="ls missing")
    assert "Exit code 2" in text and "keyboard" not in text


# -- reading ---------------------------------------------------------------


async def test_read_file_pages(bench):
    bench.write("a.txt", "".join(f"line {i}\n" for i in range(1, 11)))
    text = await bench.ok("read_file", path="a.txt", offset=4, limit=2)
    assert text == "     4\tline 4\n     5\tline 5\n[lines 4 to 5 of 10; continue with offset=6]"
    assert "only 10 lines" in await bench.error("read_file", path="a.txt", offset=11)
    bench.write("empty", "")
    assert "empty" in await bench.ok("read_file", path="empty")


async def test_read_file_stops_at_the_budget_without_a_gap(tmp_path):
    bench = Bench(tmp_path, max_output_chars=2000)
    bench.write("a.txt", "x" * 70 + "\n" + "y\n" * 5000)
    text = await bench.ok("read_file", path="a.txt")
    assert len(text) <= 2000 and "omitted" not in text
    following = int(text.rsplit("offset=", 1)[1].rstrip("]"))
    assert (await bench.ok("read_file", path="a.txt", offset=following)).startswith(
        f"{following:>6}"
    )
    bench.write("wide", "z" * 100_000)
    assert "100,000 characters in all" in await Bench.ok(bench, "read_file", path="wide")


async def test_read_errors_say_what_to_do(bench):
    bench.write("src/app.py", "")
    bench.write("binary", "a\0b")
    (bench.root / "latin").write_bytes(b"caf\xe9")
    (bench.root / "big").write_bytes(b"a" * 10_000_001)
    os.mkfifo(bench.root / "pipe")
    for path, expected in {
        "app.py": "did you mean src/app.py?",
        "src/ap.py": "did you mean src/app.py?",
        "src": "use list_files",
        "binary": "binary",
        "latin": "not UTF-8",
        "big": "search it with grep",
        "pipe": "not a regular file",
        "../secret": "outside the workspace",
    }.items():
        assert expected in await bench.error("read_file", path=path)


# -- changing --------------------------------------------------------------


async def test_edit_needs_a_unique_match(bench):
    bench.write("a.py", "a = 1\nb = 1\n")
    arguments = {"path": "a.py", "old_string": "1", "new_string": "2"}
    assert "read the file with read_file" in await bench.error("edit_file", **arguments)
    await bench.ok("read_file", path="a.py")
    assert "occurs 2 times" in await bench.error("edit_file", **arguments)
    missing = arguments | {"old_string": "     1\ta = 1"}
    assert "contains the line numbers" in await bench.error("edit_file", **missing)
    missing = arguments | {"old_string": "import os"}
    assert "It must match exactly" in await bench.error("edit_file", **missing)
    assert "old_string" in await bench.error("edit_file", **arguments | {"old_string": ""})
    assert "the same" in await bench.error("edit_file", **arguments | {"new_string": "1"})
    assert bench.ctx.checkpoints.taken == []
    await bench.ok("edit_file", **arguments, replace_all=True)
    assert (bench.root / "a.py").read_text() == "a = 2\nb = 2\n"
    # Its own edit does not make the file stale.
    await bench.ok("edit_file", path="a.py", old_string="a = 2", new_string="a = 3")
    assert [before for _, before in bench.ctx.checkpoints.taken] == [
        b"a = 1\nb = 1\n",
        b"a = 2\nb = 2\n",
    ]


async def test_edit_keeps_line_endings_and_mode(bench):
    bench.write("a.sh", "one\r\ntwo\r\nthree\r\n")
    (bench.root / "a.sh").chmod(0o755)
    assert "\r" not in await bench.ok("read_file", path="a.sh")
    await bench.ok("edit_file", path="a.sh", old_string="one\ntwo", new_string="1\n2")
    assert (bench.root / "a.sh").read_bytes() == b"1\r\n2\r\nthree\r\n"
    assert (bench.root / "a.sh").stat().st_mode & 0o777 == 0o755


async def test_write_file(bench):
    assert "Created new/a.py (2 lines)" in await bench.ok(
        "write_file", path="new/a.py", content="a\nb\n"
    )
    assert "Replaced" in await bench.ok("write_file", path="new/a.py", content="c")
    bench.write("theirs", "precious")
    assert "read the file" in await bench.error("write_file", path="theirs", content="")
    assert isinstance(bench.ctx.checkpoints, FakeCheckpoints)
    assert [before for _, before in bench.ctx.checkpoints.taken] == [None, b"a\nb\n"]
    assert "protected" in await bench.error("write_file", path=".git/hooks/pre-commit", content="")


# -- finding ---------------------------------------------------------------


def fill(bench: Bench) -> None:
    bench.write("src/a.py", "import os\nX = 1\n")
    bench.write("src/deep/b.py", "x = 2\nx = 3\n")
    bench.write("notes.md", "x marks\n")
    bench.write(".github/ci.yml", "x: 1\n")
    bench.write("blob.bin", "x\0")
    for hidden in (".git/x", "node_modules/x.js", ".venv/x.py", "sub/.env", "key.pem"):
        bench.write(hidden, "x = secret\n")
    (bench.root / "link.py").symlink_to("/etc/passwd")


async def test_list_files(bench):
    fill(bench)
    everything = ["src/a.py", "src/deep/b.py", "notes.md", ".github/ci.yml", "blob.bin"]
    for age, name in enumerate(everything):
        os.utime(bench.root / name, (1e9 - age, 1e9 - age))
    assert (await bench.ok("list_files")).split("\n") == everything
    assert await bench.ok("list_files", pattern="*.py") == "src/a.py\nsrc/deep/b.py"
    assert await bench.ok("list_files", pattern="src/*.py") == "src/a.py"
    assert await bench.ok("list_files", pattern="*.py", path="src/deep") == "src/deep/b.py"
    assert await bench.ok("list_files", pattern="*.rs") == "No files match."


@pytest.mark.parametrize("engine", ["rg", "python"])
async def test_grep(bench, engine, monkeypatch):
    rg = shutil.which("rg")
    if engine == "rg" and not rg:
        pytest.skip("rg is not installed")
    monkeypatch.setattr(shutil, "which", lambda name: rg if engine == "rg" else None)
    fill(bench)
    assert await bench.ok("grep", pattern="x") == (".github/ci.yml\nnotes.md\nsrc/deep/b.py")
    assert await bench.ok("grep", pattern="^x = ", output="lines") == (
        "src/deep/b.py:1:x = 2\nsrc/deep/b.py:2:x = 3"
    )
    assert await bench.ok("grep", pattern="x", glob="*.py", output="count", ignore_case=True) == (
        "src/a.py:1\nsrc/deep/b.py:2"
    )
    assert (
        await bench.ok("grep", pattern="X", path="src/a.py", output="lines") == "src/a.py:2:X = 1"
    )
    assert "Try ignore_case" in await bench.ok("grep", pattern="absent")
    assert await bench.ok("grep", pattern="--files", ignore_case=True) == "No matches."
    assert "parse error" in await bench.error("grep", pattern="(")


async def test_a_runaway_expression_is_killed(bench, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    grep = bench.executor.registry.get("grep")
    grep.timeout_s = 0.7
    bench.write("a", "a" * 40 + "b")
    assert "timed out" in await bench.error("grep", pattern="(a+)+$")


@pytest.mark.parametrize(
    ("pattern", "matches", "rejects"),
    [
        ("*.py", ["a.py", "x/a.py"], ["a.pyc"]),
        ("./src/**/*.py", ["src/a.py", "src/x/y/a.py"], ["a.py"]),
        ("src/*", ["src/a"], ["src/x/a"]),
        ("**", ["a", "a/b"], []),
        ("*.{py,js}", ["a.py", "b/a.js"], ["a.rs"]),
        ("[ab]?.t", ["ax.t"], ["cx.t", "a/.t"]),
        ("[!a].t", ["b.t"], ["a.t"]),
        ("a+(b", ["a+(b"], ["aab"]),
    ],
)
def test_globs(pattern, matches, rejects):
    regex = glob_regex(pattern)
    assert all(regex.fullmatch(m) for m in matches)
    assert not any(regex.fullmatch(r) for r in rejects)


# -- the rest --------------------------------------------------------------


async def test_bash_reports_failures(shell_bench):
    assert await shell_bench.ok("bash", command="true") == "(no output)"
    text = await shell_bench.error("bash", command="echo partial; sleep 9", timeout_s=0.3)
    assert "partial" in text and "Killed: still running after 0.3 s" in text
    assert "directory and variables are lost" in text
    started = await shell_bench.ok("bash", command="echo up; sleep 9", background=True)
    handle = started.split("handle ")[1].split(".")[0]
    assert "[Still running.]" in await shell_bench.ok("bash_output", handle=handle)
    assert "no background command 'x'" in await shell_bench.error("bash_output", handle="x")


async def test_todo(bench):
    items = [{"text": "read", "status": "done"}, {"text": "fix"}]
    assert await bench.ok("todo", items=items) == "[x] read\n[ ] fix"
    assert "items.0.status" in await bench.error("todo", items=[{"text": "a", "status": "?"}])


def test_confine(tmp_path):
    root = tmp_path / "work"
    root.mkdir()
    (root / "out").symlink_to(tmp_path)
    (root / "loop").symlink_to("loop")
    assert confine(root, "a/../b") == root / "b"
    assert confine(root, str(root / "id_generator.py")) == root / "id_generator.py"
    bad = ["..", "../work2", "/etc/passwd", "out/x", "a\0b", "loop"]
    protected = [
        ".git",
        ".git/config",
        "key.pem",
        "a/key.pem",
        "a/.env.local",
        "id_rsa",
        "x/.git/y",
    ]
    for path in bad + protected:
        with pytest.raises(PathError):
            confine(root, path)


def test_blobs_are_stored_once(tmp_path):
    store = BlobStore(tmp_path / "blobs")
    assert store.put(b"a") == store.put(b"a") != store.put(b"b")
    assert len(list(store.root.iterdir())) == 2


def test_schemas_are_flat_and_every_tool_is_registered():
    schema = simple_schema(TodoArgs.model_json_schema())
    item = schema["properties"]["items"]["items"]
    assert item["properties"]["status"]["enum"] == ["pending", "in_progress", "done"]
    specs = ToolRegistry(builtin_tools()).specs()
    assert "$" not in "".join(str(s.input_schema) for s in specs)
    assert [s.name for s in specs] == [
        "bash", "bash_output", "edit_file", "grep", "list_files", "read_file", "todo", "write_file",
    ]  # fmt: skip


def test_a_field_named_title_survives():
    schema = {"title": "Args", "properties": {"title": {"title": "Title", "type": "string"}}}
    assert simple_schema(schema) == {"properties": {"title": {"type": "string"}}}
