"""Sessions on disk: the log, resuming, undo and the wire log."""

import asyncio
import json
import os
import signal
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path
from typing import Any

import httpx
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from hc.cli import main
from hc.context.manager import project
from hc.core.errors import HarnessError
from hc.core.types import FileSnapshot, ModelResponse, Role, SystemNote, Usage, text_message
from hc.policy.approval import ApprovalResponse
from hc.policy.permissions import Mode, PermissionEngine
from hc.providers.base import Completed, ModelRequest
from hc.providers.ollama import OllamaProvider
from hc.providers.scripted import ScriptedProvider, answer, tool_call
from hc.runtime.loop import AgentLoop, TurnEnd
from hc.sandbox.base import Sandbox, SandboxError
from hc.sandbox.bwrap import BwrapSandbox
from hc.sandbox.local import LocalSandbox
from hc.session.blobs import MissingBlob
from hc.session.checkpoints import Snapshots, turns, undo
from hc.session.redact import MARK, redact, redact_json
from hc.session.resume import resume
from hc.session.store import DiskStore, SessionError, SessionMeta, sessions_folder
from hc.session.wire import WireLog
from hc.tools.base import ToolContext, ToolRegistry, text_output
from hc.tools.builtin import builtin_tools
from hc.tools.executor import ToolExecutor
from hc.tools.files import FileTracker
from hc.tools.shaping import shape_output
from tests.fakes import (
    AllowAllPolicy,
    NoSandbox,
    RecordingSink,
    ScriptedApprovals,
    assert_append_only,
    assert_every_call_answered,
)
from tests.test_types import ONE_OF_EACH

TOKEN = "ghp_" + "a1B2" * 9


class Session:
    """A session on disk with the real tools and a scripted model. Resumes one that exists."""

    def __init__(
        self,
        folder: Path,
        script: Iterable[ModelResponse | Exception] = (),
        *,
        sandbox: Sandbox | None = None,
        answers: Iterable[str | ApprovalResponse | None] | None = None,
        **loop_options: Any,
    ) -> None:
        self.root = folder / "work"
        self.root.mkdir(exist_ok=True)
        existing = [p.parent.name for p in folder.glob("sessions/*/meta.json")]
        if existing:
            self.store = DiskStore.load(folder / "sessions", existing[0])
        else:
            meta = SessionMeta(
                workspace=self.root, provider="scripted", model="m", prompt_profile="p"
            )
            self.store = DiskStore.create(folder / "sessions", meta)
        self.ctx = ToolContext(
            workspace=self.root,
            session_id=self.store.meta.id,
            sandbox=sandbox or NoSandbox(),
            files=FileTracker(),
            checkpoints=Snapshots(self.store, self.store.blobs, self.root),
            blobs=self.store.blobs,
        )
        self.engine = PermissionEngine(
            Mode.DEFAULT, approvals=ScriptedApprovals(answers or ()), record=self.store.append
        )
        policy = AllowAllPolicy() if answers is None else self.engine
        self.unknown = resume(self.store, self.ctx, self.engine)
        self.provider = ScriptedProvider(script)
        self.loop = AgentLoop(
            provider=self.provider,
            model="m",
            system="s",
            executor=ToolExecutor(ToolRegistry(builtin_tools()), policy, RecordingSink()),
            store=self.store,
            sink=RecordingSink(),
            **loop_options,
        )

    async def turn(self, text: str = "go") -> TurnEnd:
        return await self.loop.run_turn(text, self.ctx)

    def undo(self, turn: int | None = None):
        done = undo(self.store, self.store.blobs, self.root, turn)
        self.ctx.files.recall(self.store.events)
        return done

    def close(self) -> None:
        self.store.close()

    @property
    def log(self) -> Path:
        return self.store.folder / "events.jsonl"


def write(path: str, content: str) -> ModelResponse:
    return tool_call("write_file", path=path, content=content)


def edit(path: str, old: str, new: str) -> ModelResponse:
    return tool_call("edit_file", path=path, old_string=old, new_string=new)


def files(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): p.read_text() for p in root.rglob("*") if p.is_file()}


# -- acceptance tests of M5 ------------------------------------------------


def a_sandbox(folder: Path) -> Sandbox:
    try:
        sandbox = BwrapSandbox()
        sandbox.check(folder)
        return sandbox
    except SandboxError:
        return LocalSandbox()


async def killed_turn(folder: str, marker: str) -> None:
    """Runs in a process of its own, which is killed during the sleep."""
    sandbox = a_sandbox(Path(folder))
    script = [write("a", "one"), tool_call("bash", command=f"sleep {marker}")]
    await Session(Path(folder), script, sandbox=sandbox).turn("the first request")


async def test_a_killed_session_can_be_resumed(tmp_path):
    marker = f"60.{os.getpid()}"
    code = "import asyncio, sys; from tests.test_session import killed_turn as k; "
    child = subprocess.Popen(
        [sys.executable, "-c", code + "asyncio.run(k(*sys.argv[1:]))", str(tmp_path), marker],
        cwd=Path(__file__).parents[1],
    )
    sleeping = f"sleep\0{marker}\0".encode()

    def asleep() -> bool:
        return any(_command_line(p) == sleeping for p in Path("/proc").glob("[0-9]*"))

    for _ in range(500):
        if asleep() or child.poll() is not None:
            break
        await asyncio.sleep(0.02)
    assert asleep()
    with pytest.raises(SessionError, match="in use by another process"):
        Session(tmp_path)
    child.send_signal(signal.SIGKILL)
    child.wait()
    for _ in range(100):
        if not asleep():
            break
        await asyncio.sleep(0.02)
    assert not (asleep() and a_sandbox(tmp_path).confines)  # the sandbox dies with the harness

    session = Session(tmp_path, [answer("I see.")])
    assert [c.arguments["command"] for c in session.unknown] == [f"sleep {marker}"]
    assert await session.turn("continue") is TurnEnd.ANSWERED
    messages = project(session.store.events)
    assert_every_call_answered(messages)
    [result] = messages[4].tool_results()
    assert result.is_error and "its outcome is unknown" in result.content[0].text
    assert "The shell starts again" in messages[5].text()
    assert [m.text() for m in messages[-2:]] == ["continue", "I see."]
    assert session.store.meta.title == "the first request"
    session.close()


def _command_line(process: Path) -> bytes:
    try:
        return (process / "cmdline").read_bytes()
    except OSError:
        return b""


async def test_a_log_cut_off_anywhere_loads_up_to_the_last_whole_event(tmp_path):
    session = Session(tmp_path)
    for event in ONE_OF_EACH:
        session.store.append(event)
    session.close()
    whole = session.log.read_bytes()
    ends = [i + 1 for i, byte in enumerate(whole) if byte == 10]
    for size in [*range(0, len(whole), 11), *ends, *(end - 1 for end in ends)]:
        session.log.write_bytes(whole[:size])
        count = sum(end - 1 <= size for end in ends)
        with closing(DiskStore.load(tmp_path / "sessions", session.store.meta.id)) as store:
            assert list(store.events) == ONE_OF_EACH[:count], size
            store.append(ONE_OF_EACH[0])  # not glued to what was cut off
        with closing(DiskStore.load(tmp_path / "sessions", session.store.meta.id)) as store:
            assert list(store.events) == [*ONE_OF_EACH[:count], ONE_OF_EACH[0]]


@pytest.mark.parametrize(
    ("damage", "problem"),
    [
        (lambda lines: [lines[0][:-9], *lines[1:]], "line 1 "),
        (lambda lines: [lines[0], lines[1].replace(b'"model_step"', b'"other"')], "line 2 "),
        (lambda lines: [lines[0].replace(b'version": 1', b'version": 2')], "newer version"),
    ],
)
def test_a_damaged_log_is_an_error_and_is_left_alone(tmp_path, damage, problem):
    session = Session(tmp_path)
    for event in ONE_OF_EACH:
        session.store.append(event)
    session.close()
    session.log.write_bytes(b"".join(damage(session.log.read_bytes().splitlines(keepends=True))))
    before = session.log.read_bytes()
    for _ in range(2):  # the lock is free again after a failure
        with pytest.raises(SessionError, match=problem):
            DiskStore.load(tmp_path / "sessions", session.store.meta.id)
    assert session.log.read_bytes() == before


async def test_undo_restores_deletes_and_says_what_it_cannot(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    sandbox = LocalSandbox()
    script = [
        tool_call("read_file", path="a"),
        edit("a", "1", "2"),
        write("new/b", "created"),
        tool_call("bash", command="echo by the shell > c; ls"),
        tool_call("bash", command="git status"),
        edit("a", "2", "3"),
        answer("done"),
    ]
    session = Session(tmp_path, script, sandbox=sandbox)
    (session.root / "a").write_text("x = 1\n")
    await session.turn("change things\x1b[2K")
    await sandbox.close()
    session.close()
    assert files(session.root) == {"a": "x = 3\n", "new/b": "created", "c": "by the shell\n"}

    sessions_folder().parent.mkdir(parents=True)
    (tmp_path / "sessions").rename(sessions_folder())
    assert main(["undo", session.store.meta.id]) == 0
    assert files(session.root) == {"a": "x = 1\n", "c": "by the shell\n"}
    out = capsys.readouterr().out
    for line in (
        "  change things\\x1b[2K",
        "restored  a",
        "deleted   new/b",
        "left behind: the empty folder new",
        "NOT undone: whatever else these commands changed:\n  echo by the shell > c; ls\n",
    ):
        assert line in out
    assert "git status" not in out and "changed since" not in out
    assert main(["undo", session.store.meta.id]) == 1
    assert "there is no turn to undo" in capsys.readouterr().err
    assert main(["undo", "nope"]) == 1
    assert f"the latest are {session.store.meta.id}" in capsys.readouterr().err


# -- resuming --------------------------------------------------------------


def spent(response: ModelResponse, tokens: int) -> ModelResponse:
    return response.model_copy(update={"usage": Usage(input_tokens=tokens, output_tokens=10)})


async def test_resuming_restores_what_the_log_implies(tmp_path):
    def price(usage: Usage) -> float:
        return usage.input_tokens / 1000

    script = [
        tool_call("read_file", path="a"),
        tool_call("bash", command="make"),
        write("b", "new"),
        spent(answer("done"), 700),
    ]
    sandbox = LocalSandbox()
    answers = ["allow_session", "allow_once"]
    first = Session(tmp_path, script, sandbox=sandbox, answers=answers, price=price)
    (first.root / "a").write_text("1")
    await first.turn()
    first.close()

    (first.root / "a").write_text("changed by the user")
    script = [
        tool_call("bash", command="make"),  # still granted, so nobody is asked
        edit("b", "new", "newer"),  # read before the restart
        edit("a", "1", "2"),
        answer("done"),
    ]
    again = Session(tmp_path, script, sandbox=sandbox, answers=["allow_once"] * 2, price=price)
    assert again.unknown == []
    assert again.loop.cost_usd == again.store.meta.cost_usd == pytest.approx(1.0)
    request = again.loop._request()
    assert 710 < again.loop.budget.used(request) < 800  # measured, plus the note
    await again.turn()
    await sandbox.close()
    assert_append_only([*first.provider.requests, *again.provider.requests])
    notes = [e.message.text() for e in again.store.events if isinstance(e, SystemNote)]
    assert len(notes) == 2 and "The shell starts again" in notes[0]
    assert "These files changed since you last saw them: a." in notes[1]
    assert (again.root / "b").read_text() == "newer"
    last = [r for m in project(again.store.events) for r in m.tool_results()][-1]
    assert last.is_error and "changed since you last read it" in last.content[0].text
    again.close()


async def test_resuming_twice_adds_nothing_twice(tmp_path):
    script = [tool_call("bash", command="true"), answer("done")]
    sandbox = LocalSandbox()
    session = Session(tmp_path, script, sandbox=sandbox)
    await session.turn()
    await sandbox.close()
    for _ in range(3):
        count = len(session.store.events)
        session.close()
        session = Session(tmp_path)
    assert len(session.store.events) == count  # pyright: ignore[reportPossiblyUnboundVariable]
    session.close()


def test_a_full_disk_does_not_corrupt_the_log(tmp_path, monkeypatch):
    session = Session(tmp_path)
    first, second = ONE_OF_EACH[:2]
    session.store.append(first)
    write_all = os.write

    def half(handle: int, data: bytes) -> int:
        write_all(handle, data[: len(data) // 2])
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "write", half)
    with pytest.raises(SessionError, match="No space left"):
        session.store.append(second)
    monkeypatch.undo()
    session.store.append(second)
    session.close()
    with closing(DiskStore.load(tmp_path / "sessions", session.store.meta.id)) as store:
        assert list(store.events) == [first, second]


async def test_awkward_text_survives(tmp_path):
    text = "a\u2028b\x85c\x0cd\x1ce"  # str.splitlines splits at each of these
    session = Session(tmp_path, [tool_call("list_files"), answer(text)])
    open(os.fsencode(session.root) + b"/caf\xe9", "w").close()
    await session.turn(text)
    before = project(session.store.events)
    session.close()
    session = Session(tmp_path)
    assert project(session.store.events) == before
    assert before[2].tool_results()[0].content[0].text == "caf?"
    session.close()


def test_ids_cannot_lead_elsewhere(tmp_path):
    for name in ("../x", "", ".", "a/b"):
        with pytest.raises(SessionError, match="there is no session"):
            DiskStore.load(tmp_path, name)


# -- redaction -------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "sk-ant-api03-" + "aB3-" * 10,
        TOKEN,
        "AKIAIOSFODNN7EXAMPLE",
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.dBjftJeZ4CVPmB92K27u",
        "-----BEGIN RSA PRIVATE KEY-----\n     2\tMIIEow\n-----END RSA PRIVATE KEY-----",
        "-----BEGIN PRIVATE KEY-----\nMIIEow",
    ],
)
def test_known_secrets_are_removed(text):
    assert redact(f"before {text}") == f"before {MARK}"


def test_named_secrets_are_removed_but_code_is_not():
    value = "q8Zt3LmX0pWv7RkY"
    for text in (
        f'API_KEY="{value}"', f"password: {value}", f"db_token => {value}",
        f"Authorization: Bearer {value}", f"https://user:{value}@host/x",
    ):  # fmt: skip
        assert value not in redact(text) and MARK in redact(text), text
    assert redact_json({"api_key": value, "n": [1, None]}) == {"api_key": MARK, "n": [1, None]}
    for text in (
        "max_tokens = 4096", "token = tokenizer.next_token2()", "secret_name = settings_module",
        "sk-learn-is-a-library-for-machine-learning", "task-list-1234567890-abcdefghijkl",
        "def reset_password(user_id_1234, new):", "https://example.com:8080/a@b",
    ):  # fmt: skip
        assert redact(text) == text


async def test_secrets_reach_neither_the_log_nor_the_blobs_but_snapshots_are_exact(tmp_path):
    session = Session(
        tmp_path, [tool_call("read_file", path="a"), edit("a", "x", "y"), answer("done")]
    )
    (session.root / "a").write_text(f"x {TOKEN}\n")
    await session.turn(f"use {TOKEN}")
    shape_output(text_output(f"token {TOKEN}\n" + "x\n" * 4000), 1000, session.store.blobs)
    assert TOKEN in project(session.store.events)[0].text()  # the model still sees it
    session.undo()
    assert (session.root / "a").read_text() == f"x {TOKEN}\n"
    session.close()
    holding = [p.name for p in session.store.folder.rglob("*") if TOKEN.encode() in _read(p)]
    snapshots = [e.blob for e in session.store.events if isinstance(e, FileSnapshot)]
    assert len(holding) == 1 and set(holding) == set(snapshots)
    assert all(p.stat().st_mode & 0o077 == 0 for p in [session.store.folder, session.log])


def _read(path: Path) -> bytes:
    return path.read_bytes() if path.is_file() else b""


# -- undo ------------------------------------------------------------------


async def test_undo_keeps_a_copy_of_what_someone_else_changed(tmp_path):
    script = [
        write("a", "by the agent"),
        write("b", "by the agent"),
        write("c", "x"),
        answer("done"),
    ]
    session = Session(tmp_path, [*script, tool_call("read_file", path="a"), answer("done")])
    await session.turn()
    (session.root / "a").write_text("by the user")
    (session.root / "b").unlink()
    (session.root / "c").unlink()
    (session.root / "c").symlink_to("/etc/passwd")
    await session.turn("read it")  # which does not make it the agent's version
    done = session.undo(1)
    assert [(name, copy.read_text()) for name, copy in done.overwritten] == [("a", "by the user")]
    assert done.deleted == ["a"] and [name for name, _ in done.failed] == ["c"]
    assert (session.root / "c").is_symlink()
    session.close()


async def test_undo_brings_back_a_deleted_script(tmp_path):
    session = Session(
        tmp_path, [tool_call("read_file", path="s"), edit("s", "1", "2"), answer("done")]
    )
    (session.root / "s").write_text("1")
    (session.root / "s").chmod(0o755)
    await session.turn()
    (session.root / "s").unlink()
    assert session.undo().restored == ["s"]
    assert (session.root / "s").read_text() == "1"
    assert (session.root / "s").stat().st_mode & 0o777 == 0o755
    session.close()


async def test_undo_changes_nothing_if_a_snapshot_is_missing(tmp_path):
    script = [write("a", "1"), answer("done"), write("a", "2"), write("b", "2"), answer("done")]
    session = Session(tmp_path, script)
    await session.turn()
    await session.turn()
    for blob in session.store.blobs.root.iterdir():
        blob.write_bytes(b"damaged")
    with pytest.raises(MissingBlob, match="is damaged"):
        session.undo()
    assert files(session.root) == {"a": "2", "b": "2"} and len(turns(session.store.events)) == 2
    session.close()


NAMES = st.sampled_from(["a", "b", "d/a"])
STEPS = st.one_of(
    st.tuples(st.just("turn"), st.lists(st.tuples(NAMES, st.sampled_from("123")), max_size=3)),
    st.tuples(st.just("undo"), st.integers(0, 4)),
    st.tuples(st.just("restart"), st.none()),
)


@settings(max_examples=int(os.environ.get("HC_FUZZ", 60)), deadline=None)
@given(st.lists(STEPS, max_size=10))
def test_undo_returns_to_the_start_of_any_turn(steps):
    """Compared with a plain list of what the files and the conversation were."""

    async def check(folder: Path) -> None:
        session = Session(folder)
        history: list[tuple[dict[str, str], tuple[Any, ...]]] = []
        for number, (kind, detail) in enumerate(steps):
            if kind == "turn":
                history.append((files(session.root), project(session.store.events)))
                session.provider.script = [*(write(name, text) for name, text in detail)]
                session.provider.script.append(answer("done"))
                await session.turn(f"turn {number}")
                results = [r for m in project(session.store.events) for r in m.tool_results()]
                assert not any(r.is_error for r in results), results
            elif kind == "undo" and detail < len(history):
                expected_files, expected_messages = history[detail]
                done = session.undo(detail + 1)
                assert done.failed == done.overwritten == []
                assert files(session.root) == expected_files
                assert project(session.store.events) == expected_messages
                del history[detail:]
            elif kind == "restart":
                session.close()
                session = Session(folder)
            assert len(turns(session.store.events)) == len(history)
        session.close()

    with tempfile.TemporaryDirectory() as folder:
        asyncio.run(check(Path(folder)))


# -- the wire log ----------------------------------------------------------


@pytest.mark.parametrize("mode", ["off", "on", "full"])
async def test_the_wire_log_keeps_bodies_and_answers(tmp_path, mode):
    lines = (Path(__file__).parent / "fixtures/ollama/tool_call.ndjson").read_bytes()
    path = tmp_path / "wire.jsonl"
    provider = OllamaProvider(
        num_ctx=16384,
        transport=httpx.MockTransport(lambda request: httpx.Response(200, content=lines)),
        wire=WireLog(path, mode),
    )
    request = ModelRequest(
        model="m", system="s", tools=(), messages=(text_message(Role.USER, TOKEN),),
        max_output_tokens=10, reasoning="off",
    )  # fmt: skip
    events = [event async for event in provider.stream(request)]
    if mode == "off":
        return assert_missing(path)
    sent, received = map(json.loads, path.read_text().splitlines())
    assert sent["id"] == received["id"] and "error" not in received
    assert sent["body"] == redact_json(provider.request_body(request))
    assert sent["body"]["messages"][-1]["content"] == MARK
    last = events[-1]
    assert isinstance(last, Completed) and last.response.message.raw
    assert received["response"]["message"] == last.response.message.raw[0]
    assert received["response"]["eval_count"] == last.response.usage.output_tokens
    assert received.get("chunks") == (
        [json.loads(line) for line in lines.splitlines()] if mode == "full" else None
    )
    assert path.stat().st_mode & 0o077 == 0


def assert_missing(path: Path) -> None:
    assert not path.exists()


async def test_the_wire_log_records_failures_and_hides_a_secret_split_over_chunks(tmp_path):
    chunks = [{"message": {"content": piece}} for piece in (TOKEN[:9], TOKEN[9:])]
    done = {"done": True, "done_reason": "stop"}
    bodies = iter(
        [
            httpx.Response(200, text="\n".join(map(json.dumps, [*chunks, done]))),
            httpx.Response(200, text=json.dumps(chunks[0]) + "\n" + json.dumps({"error": "died"})),
            httpx.Response(400, text="bad request"),
        ]
    )
    path = tmp_path / "wire.jsonl"
    provider = OllamaProvider(
        num_ctx=16384,
        transport=httpx.MockTransport(lambda request: next(bodies)),
        wire=WireLog(path, "full"),
    )
    request = ModelRequest(
        model="m", system="s", tools=(), messages=(), max_output_tokens=10, reasoning="off"
    )
    for _ in range(3):
        try:
            async for _ in provider.stream(request):
                pass
        except HarnessError:
            pass
    responses = [json.loads(line) for line in path.read_text().splitlines()][1::2]
    assert TOKEN[9:] not in path.read_text()
    assert responses[0]["chunks"].startswith("[withheld")
    assert [r.get("error") for r in responses] == [
        None,
        "Ollama failed while answering: died",
        "HTTP 400: bad request",
    ]
    assert responses[1]["response"]["message"]["content"] == TOKEN[:9]
