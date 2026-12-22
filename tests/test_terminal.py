"""The terminal, interruption, and the commands."""

import asyncio
import contextlib
import fcntl
import io
import json
import os
import pty
import select
import subprocess
import sys
import termios
import time
from collections.abc import Iterable
from pathlib import Path

import httpx
import pytest

import hc.runtime.agent
from hc.cli import main
from hc.config import SandboxSettings, load_profile
from hc.context.manager import project
from hc.core.types import Interruption, ModelResponse, StopReason, SystemNote, ToolCall, Usage
from hc.policy.approval import ApprovalRequest
from hc.policy.permissions import Mode
from hc.providers.base import ReasoningDelta, TextDelta
from hc.providers.ollama import OllamaProvider
from hc.providers.scripted import ScriptedProvider, answer, call, respond, thought, tool_call
from hc.runtime.agent import Agent, new_session, open_agent
from hc.runtime.loop import TurnEnd
from hc.runtime.sink import StepReport
from hc.sandbox.base import SandboxError
from hc.sandbox.bwrap import BwrapSandbox
from hc.sandbox.local import LocalSandbox
from hc.session.store import DiskStore, sessions_folder
from hc.tools.base import error_output, text_output
from hc.ui.chat import Chat
from hc.ui.keyboard import Keyboard
from hc.ui.terminal import Flow, Terminal, make_console
from tests.fakes import CTX, Echo, Harness, assert_every_call_answered


class Typist(Keyboard):
    """Types the given lines, one for each question. None is a Ctrl-C at the prompt."""

    def __init__(self, *lines: str | None) -> None:
        self.lines = list(lines)
        self.forgotten = 0

    def ask(self, prompt: str) -> str:
        if not self.lines:
            raise EOFError
        line = self.lines.pop(0)
        if line is None:
            raise KeyboardInterrupt
        return line

    async def line(self) -> str:
        return self.ask("")

    def forget_typed_ahead(self) -> None:
        self.forgotten += 1


class Screen:
    def __init__(self, *lines: str | None, width: int = 80, tty: bool = False, **options) -> None:
        self.file = io.StringIO()
        console = make_console(file=self.file, width=width, force_terminal=tty, color_system=None)
        self.terminal = Terminal(console, Typist(*lines), **options)

    @property
    def text(self) -> str:
        return self.file.getvalue()


def scripted(
    folder: Path, script: Iterable[ModelResponse | Exception], terminal: Terminal, mode: Mode
) -> Agent:
    root = folder / "work"
    root.mkdir(exist_ok=True)
    try:
        BwrapSandbox().check(root)
        sandbox = SandboxSettings()
    except SandboxError:
        sandbox = SandboxSettings(kind="local")
    profile = load_profile("local", folder / "none")
    store = new_session(folder / "sessions", root, profile)
    return open_agent(
        store, profile, mode, terminal, approvals=terminal, sandbox=sandbox,
        provider=ScriptedProvider(script),
    )  # fmt: skip


def log(folder: Path) -> DiskStore:
    root = folder / "sessions"
    return DiskStore.load(root, next(root.iterdir()).name)


# -- acceptance tests of M7 ------------------------------------------------


def chat_in_a_terminal(folder: str, marker: str) -> None:
    """Runs in a process of its own, with a pseudo-terminal as its controlling terminal."""
    fcntl.ioctl(0, termios.TIOCSCTTY, 0)
    script = [
        tool_call("bash", command=f"echo started; sleep {marker}"),
        answer("Go on."),
        tool_call("write_file", path="a", content="1"),
        answer("As you like."),
    ]
    keyboard = Keyboard()
    terminal = Terminal(keyboard=keyboard)
    with asyncio.Runner() as runner:
        agent = scripted(Path(folder), script, terminal, Mode.DEFAULT)
        chat = Chat(runner, agent, terminal, keyboard)
        chat.run()
        runner.run(chat.agent.close())
    print("the chat has ended")


def command_in_a_terminal(*arguments: str) -> None:
    fcntl.ioctl(0, termios.TIOCSCTTY, 0)
    sys.exit(main(list(arguments)))


class Pty:
    def __init__(self, function: str, *arguments: str, **environment: str) -> None:
        self.master, slave = pty.openpty()
        code = f"import sys; from tests.test_terminal import {function} as f; f(*sys.argv[1:])"
        self.process = subprocess.Popen(
            [sys.executable, "-c", code, *arguments],
            stdin=slave, stdout=slave, stderr=slave, start_new_session=True,
            cwd=Path(__file__).parents[1],
            env=os.environ | {"TERM": "xterm", "COLUMNS": "100"} | environment,
        )  # fmt: skip
        os.close(slave)
        self.seen = self.all = ""

    def wait_for(self, text: str, timeout_s: float = 15) -> None:
        self.wait_for_one_of(text, timeout_s=timeout_s)

    def wait_for_one_of(self, *texts: str, timeout_s: float = 15) -> str:
        """Looks only at what came after the text that was waited for before."""
        deadline = time.monotonic() + timeout_s
        while not (found := [text for text in texts if text in self.seen]):
            left = deadline - time.monotonic()
            assert left > 0, f"none of {texts} appeared in {self.seen!r}"
            if select.select([self.master], [], [], left)[0]:
                with contextlib.suppress(OSError):
                    new = os.read(self.master, 65536).decode(errors="replace")
                    self.seen += new
                    self.all += new
        first = min(found, key=self.seen.index)
        self.seen = self.seen.split(first, 1)[1]
        return first

    def type(self, text: str) -> None:
        os.write(self.master, text.encode())

    def press_ctrl_c_until(self, text: str) -> None:
        """Python misses one that comes just before its line editor starts to wait for input."""
        for _ in range(10):
            self.type("\x03")
            with contextlib.suppress(AssertionError):
                return self.wait_for(text, 1)
        raise AssertionError(f"{text!r} did not appear in {self.seen!r}")

    def close(self) -> int:
        self.process.kill()
        os.close(self.master)
        return self.process.wait()


def running(marker: str) -> bool:
    for process in Path("/proc").glob("[0-9]*/cmdline"):
        with contextlib.suppress(OSError):
            if process.read_bytes() == f"sleep\0{marker}\0".encode():
                return True
    return False


def eventually(condition) -> bool:
    for _ in range(200):
        if condition():
            return True
        time.sleep(0.02)
    return False


@pytest.mark.parametrize("presses", [1, 2])
def test_ctrl_c_during_a_command(tmp_path, presses):
    marker = f"63.{os.getpid()}{presses}"
    terminal = Pty("chat_in_a_terminal", str(tmp_path), marker)
    try:
        terminal.wait_for("> ")
        terminal.type("run it\n")
        terminal.wait_for("allow?")
        terminal.type("y\n")
        assert eventually(lambda: running(marker))
        terminal.type("\x03" * presses)
        terminal.wait_for("Interrupted.")
        assert eventually(lambda: not running(marker))
        terminal.wait_for("> ")
        terminal.type("and now?\n")
        terminal.wait_for("Go on.")

        terminal.wait_for("> ")
        terminal.type("write\n")  # interrupted while it asks
        terminal.wait_for("allow?")
        terminal.type("\x03")
        terminal.wait_for("Interrupted.")
        terminal.wait_for("> ")
        terminal.type("never mind\n")
        terminal.wait_for("As you like.")
        terminal.wait_for("> ")
        terminal.press_ctrl_c_until("Ctrl-C again to leave")
        terminal.press_ctrl_c_until("the chat has ended")
    finally:
        terminal.close()

    store = log(tmp_path)
    messages = project(store.events)
    assert_every_call_answered(messages)
    results = [r.content[0].text for m in messages for r in m.tool_results()]
    assert results[0].startswith("Interrupted while running; its effects may be partial.")
    assert "its directory and variables are lost" in results[0]
    assert results[1] == "Not run: interrupted by the user."
    assert [m.text() for m in messages if m.text() in ("Go on.", "As you like.")] == [
        "Go on.",
        "As you like.",
    ]
    cuts = [e for e in store.events if isinstance(e, Interruption)]
    assert [(e.reason, len(e.call_ids)) for e in cuts] == [("user", 1), ("user", 1)]
    assert not (tmp_path / "work/a").exists()
    store.close()


@pytest.mark.parametrize("tty", [False, True])
async def test_hide_thinking_collapses_the_panel(tty):
    shown, hidden = Screen(tty=tty), Screen(tty=tty, hide_thinking=True)
    for screen in (shown, hidden):
        for word in ("let ", "me ", "see\nwhat ", "is there"):
            await screen.terminal.stream(ReasoningDelta(text=word))
        await screen.terminal.stream(TextDelta(text="\n\nThe answer"))
        await screen.terminal.stream(TextDelta(text=" is 4."))
        screen.terminal.close_block()
    assert "╭─ thinking\n│ let me see\n│ what is there\n╰─ 0 s\nThe answer is 4.\n" in shown.text
    assert "let me" not in hidden.text
    assert hidden.text.endswith("thought for 0 s (hidden)\nThe answer is 4.\n")


# -- interruption ----------------------------------------------------------


async def interrupt(harness: Harness, when) -> None:
    turn = asyncio.create_task(harness.loop.run_turn("go", CTX))
    while not when():
        await asyncio.sleep(0.001)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn


async def test_an_interrupted_round_keeps_the_results_that_it_has():
    slow = Echo("slow", parallel_safe=False)
    slow.timeout_s = 60
    calls = [call("echo", text="a"), call("slow", text="hang"), call("echo", text="b")]
    h = Harness([respond(*calls), answer("ok")], [Echo(), slow])
    await interrupt(h, lambda: slow.log)
    results = [r.content[0].text for m in project(h.store.events) for r in m.tool_results()]
    assert results == [
        "a",
        "Interrupted while running; its effects may be partial.",
        "Not run: interrupted by the user.",
    ]
    last = h.store.events[-1]
    assert isinstance(last, Interruption) and last.call_ids == (calls[1].id, calls[2].id)
    assert await h.loop.run_turn("go on", CTX) is TurnEnd.ANSWERED
    assert_every_call_answered(project(h.store.events))
    assert not any(isinstance(e, SystemNote) for e in h.store.events)


async def test_the_model_hears_that_its_answer_was_interrupted():
    h = Harness([answer("one"), answer("two"), answer("three")])
    streaming = asyncio.Event()

    async def hang(event):
        streaming.set()
        await asyncio.Event().wait()

    stream, h.sink.stream = h.sink.stream, hang
    await interrupt(h, streaming.is_set)
    h.sink.stream = stream
    await h.loop.run_turn("again", CTX)
    texts = [m.text() for m in project(h.store.events)]
    assert texts == [
        "go", "again", "The user interrupted your last answer before it was complete.", "two",
    ]  # fmt: skip
    await h.loop.run_turn("more", CTX)
    assert len([e for e in h.store.events if isinstance(e, SystemNote)]) == 1


# -- what is shown ---------------------------------------------------------


def test_streamed_text_is_wrapped_between_words():
    out: list[str] = []
    flow = Flow(out.append, "| ", 24)
    for piece in ("The quick br", "own fox jum", "ps over\n\n  def f():\n", "x" * 30, " end"):
        flow.feed(piece)
    flow.close()
    assert "".join(out) == (
        "| The quick brown fox\n| jumps over\n| \n|   def f():\n" + f"| {'x' * 30}\n| end\n"
    )


async def test_tool_calls_and_results():
    screen = Screen()
    show = screen.terminal
    first, second = call("grep", pattern="x", output="lines"), call("read_file", path="a")
    await show.stream(TextDelta(text="Looking."))
    await show.tool_started(first)
    await show.tool_started(second)
    await show.tool_finished(first.id, text_output("\n".join(map(str, range(20)))))
    await show.tool_finished(second.id, error_output("a does not exist"))
    edit = ToolCall(
        id="e", name="edit_file", arguments={"path": "b", "old_string": "1", "new_string": "2"}
    )
    await show.tool_started(edit)
    diff = "--- a/b\n+++ b/b\n@@ -1 +1 @@\n-1\n+2"
    await show.tool_finished("e", text_output("Edited b.", display=diff))
    assert screen.text == (
        "Looking.\n● grep x  output=lines\n● read_file a\n"
        "● grep x  output=lines\n  └ 0\n    1\n    2\n    3\n    ... 12 more lines ...\n"
        "    16\n    17\n    18\n    19\n"
        "● read_file a\n  ✗ a does not exist\n"
        "● edit_file b\n  --- a/b\n  +++ b/b\n  @@ -1 +1 @@\n  -1\n  +2\n"
    )


async def test_nothing_that_is_shown_can_control_the_terminal():
    evil = "\x1b[2J\x1b]52;c;aGk=\x07\r\u202e[red]x[/red] :smile:"
    screen = Screen("n", tty=True)
    show = screen.terminal
    await show.stream(ReasoningDelta(text=evil))
    await show.stream(TextDelta(text=evil))
    bad = call("bash", command=evil, note=evil)
    await show.tool_started(bad)
    await show.tool_finished(bad.id, text_output(evil, display=evil))
    await show.note(evil)
    await show.refusal(evil)
    for character in ("\x1b", "\r", "\u202e"):
        assert character not in screen.text
    assert "[red]x[/red] :smile:" in screen.text


def report(**fields) -> StepReport:
    values = {
        "usage": Usage(input_tokens=2000, output_tokens=100), "cost_usd": 0.0, "turn": 2,
        "stop": StopReason.TOOL_USE, "step": 3, "max_steps": 40, "latency_ms": 0, "ttft_ms": None,
        "context_tokens": 4096, "window": 16384,
    }  # fmt: skip
    return StepReport.model_validate(values | fields)


async def test_the_footer():
    screen = Screen(width=200)
    ollama = Usage(input_tokens=2000, output_tokens=100, prefill_ms=500, decode_ms=2500)
    claude = Usage(
        input_tokens=50, output_tokens=100, cache_read_tokens=12_000, cache_write_tokens=300
    )
    await screen.terminal.step(report(usage=ollama))
    await screen.terminal.step(report(usage=claude, cost_usd=0.0123, stop=StopReason.END_TURN))
    await screen.terminal.step(report(summary=True))
    assert screen.text.splitlines() == [
        "[turn 2, step 3/40] 2,000 in (0.5 s, 4,000 tok/s incl. cache) · "
        "100 out (2.5 s, 40 tok/s) · context 25% · tool use",
        "[turn 2, step 3/40] 50 in · 100 out · cache 12,000 read, 300 written · $0.0123 · "
        "context 25% · end turn",
        "[turn 2, step 3/40, summary] 2,000 in · 100 out · tool use",
    ]


async def test_steps_and_turns_are_counted():
    h = Harness([tool_call("echo", text="a"), answer("1"), answer("2")])
    await h.loop.run_turn("go", CTX)
    await h.loop.run_turn("go", CTX)
    assert [(s.turn, s.step, s.stop) for s in h.sink.steps] == [
        (1, 1, StopReason.TOOL_USE), (1, 2, StopReason.END_TURN), (2, 1, StopReason.END_TURN),
    ]  # fmt: skip


# -- approvals -------------------------------------------------------------


def wants(name: str, tool: str = "bash", detail: str = "make") -> ApprovalRequest:
    return ApprovalRequest(
        call_id=name, tool=tool, summary=f"Run in {name}", detail=detail, risk="high",
        session_scope="this exact command",
    )  # fmt: skip


async def test_approval_answers():
    async def ask(*lines: str, count: int = 1):
        screen = Screen(*lines)
        given = await screen.terminal.request([wants(str(i)) for i in range(count)])
        keyboard = screen.terminal.keyboard
        assert isinstance(keyboard, Typist) and keyboard.forgotten == 1 and not keyboard.lines
        return [(a.choice, a.feedback) for a in given.values()], screen.text

    assert (await ask("y"))[0] == [("allow_once", None)]
    assert (await ask("S"))[0] == [("allow_session", None)]
    assert (await ask("n"))[0] == [("deny", None)]
    assert (await ask("use pnpm"))[0] == [("deny", "use pnpm")]
    given, text = await ask("", "x", "a", "yes")  # a slip decides nothing; `a` needs several
    assert given == [("allow_once", None)] and text.count("allow? ") == 4
    assert "[high risk] Run in 0\n    make\n" in text
    assert (await ask("n", "a", count=3))[0] == [
        ("deny", None), ("allow_once", None), ("allow_once", None),
    ]  # fmt: skip
    given, text = await ask("s", "d", count=3)
    assert given == [("allow_session", None), ("deny", None), ("deny", None)]
    assert "These 3 calls need your approval" in text and "3. [high risk]" in text
    assert "Allowed until the session ends: this exact command." in text


async def test_an_approved_diff_is_not_shown_twice():
    screen = Screen("y")
    show, diff = screen.terminal, "@@ -1 +1 @@\n-1\n+2"
    await show.request([wants("1", tool="edit_file", detail=diff)])
    for number, display in (("1", diff), ("2", diff)):
        edit = ToolCall(id=number, name="edit_file", arguments={"path": "a"})
        await show.tool_started(edit)
        await show.tool_finished(number, text_output("Edited a.", display=display))
    assert screen.text.count("+2") == 2  # when asked, and for the call that needed no answer
    assert "● edit_file a\n  └ done\n● edit_file a\n  @@" in screen.text


async def test_a_command_is_shown_in_full_before_it_is_approved():
    command = "\n".join(f"line {i}" for i in range(500))
    screen = Screen("n")
    await screen.terminal.request([wants("a", detail=command)])
    assert "    line 250\n" in screen.text and "more lines" not in screen.text


async def test_typing_during_a_turn():
    master, slave = pty.openpty()
    keyboard = Keyboard(slave)
    os.write(master, b"y\n")  # before the question
    await asyncio.sleep(0.05)
    keyboard.forget_typed_ahead()
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.05):
            await keyboard.line()
    os.write(master, "é\nnext\n".encode())
    assert [await keyboard.line(), await keyboard.line()] == ["é", "next"]
    os.close(master)
    os.close(slave)


async def test_typing_through_a_pipe(tmp_path):
    read, write = os.pipe()
    os.write(write, b"one\\\ntwo\nthree")
    os.close(write)
    keyboard = Keyboard(read)
    assert keyboard.ask("> ") == "one\ntwo"
    assert await keyboard.line() == "three"
    with pytest.raises(EOFError):
        keyboard.ask("> ")
    os.close(read)


# -- the chat and the commands ---------------------------------------------


def test_commands_in_a_chat(tmp_path):
    screen = Screen(
        "/help", "/nope", "/tmp is full", "write it", "y", None, "/mode plan", "again",
        "/think off", "/undo 1", "/undo", "", "/exit",
    )  # fmt: skip
    script = [
        answer("Then free some space."),
        tool_call("write_file", path="a", content="1"), answer("Done."),
        tool_call("write_file", path="b", content="1"), answer("I cannot."),
    ]  # fmt: skip
    with asyncio.Runner() as runner:
        agent = scripted(tmp_path, script, screen.terminal, Mode.DEFAULT)
        keyboard = screen.terminal.keyboard
        assert keyboard
        chat = Chat(runner, agent, screen.terminal, keyboard)
        chat.run()
        assert chat.agent is not agent and chat.agent.loop.reasoning == "off"
        runner.run(chat.agent.close())
    text = screen.text
    assert text.count("/undo [turn]") == 2 and "Not a command: /nope" in text
    assert "Then free some space." in text and "Plan mode is read-only" in text
    assert "Took back:\n  /tmp is full\n  write it\n  again\ndeleted   a\n0 turns left" in text
    assert "! there is no turn to undo" in text
    assert list((tmp_path / "work").iterdir()) == []
    store = log(tmp_path)
    notes = [e.message.text() for e in store.events if isinstance(e, SystemNote)]
    assert notes == ["The user switched to plan mode: read-only; describe changes instead of "
                     "making them."]  # fmt: skip
    store.close()


@pytest.fixture
def commands(tmp_path, monkeypatch):
    """`hc` with its files in a temporary folder and a scripted model."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    config = tmp_path / "home/.config/hc/config.toml"
    config.parent.mkdir(parents=True)
    config.write_text('[sandbox]\nkind = "local"\n')
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)

    def script(*responses: ModelResponse | Exception) -> None:
        provider = ScriptedProvider(responses)
        monkeypatch.setattr(hc.runtime.agent, "_provider", lambda profile, wire: provider)

    return script


def sessions() -> list[Path]:
    return sorted(sessions_folder().glob("*"))


def test_run_prints_the_answer_and_nothing_else(commands, capsys):
    commands(respond(thought("hm"), *answer("It is 4.").message.parts))
    assert main(["run", "what is it?"]) == 0
    out, err = capsys.readouterr()
    assert out == "It is 4.\n" and "│ hm" in err and "hc resume" in err
    commands(tool_call("write_file", path="a", content="1"), answer("I cannot."))
    assert main(["run", "--hide-thinking", "write"]) == 0  # plan mode unless told otherwise
    assert "Plan mode is read-only" in capsys.readouterr().err and not Path("a").exists()
    commands(respond(*answer("half").message.parts, stop=StopReason.MAX_TOKENS))
    assert main(["run", "write"]) == 1
    assert len(sessions()) == 3


def test_chat_and_resume(commands, monkeypatch, capsys):
    def type_in(*lines: str) -> None:
        monkeypatch.setattr("hc.ui.keyboard.Keyboard", lambda: Typist(*lines))

    commands(answer("Hello."))
    type_in("hi there")
    assert main(["chat"]) == 0
    assert "Hello." in capsys.readouterr().out
    type_in()
    commands()
    assert main(["chat"]) == 0  # nothing was said, so nothing is kept
    assert len(sessions()) == 1 and "hc resume" not in capsys.readouterr().out
    commands(answer("Hello again."))
    type_in("and now?")
    assert main(["resume", "--mode", "plan"]) == 0
    out = capsys.readouterr().out
    assert "Resuming 'hi there', 1 turns so far." in out and "Hello again." in out
    events = (sessions()[0] / "events.jsonl").read_text()
    assert [json.loads(line)["kind"] for line in events.splitlines()].count("model_step") == 2


def test_mistakes_are_explained(commands, tmp_path, capsys, monkeypatch):
    def error(*arguments: str) -> str:
        assert main(list(arguments)) == 1
        return capsys.readouterr().err

    assert "contains your home directory" in error("run", "--workspace", str(tmp_path), "x")
    assert "is not a folder" in error("run", "--workspace", "none", "x")
    assert "no profile named 'x'" in error("run", "--profile", "x", "x")
    assert "confines nothing" in error("run", "--mode", "autonomous", "x")
    assert "there are no sessions yet" in error("resume")
    Path(".hc.toml").write_text('[[rules]]\nverdict = "allow"\ntool = "*"\n')
    assert "only add ask and deny" in error("run", "x")
    assert sessions() == []  # none of them left anything behind


async def test_what_the_user_should_know_before_starting(tmp_path):
    def reply(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/generate":
            assert json.loads(request.content)["options"] == {"num_ctx": 16384}
            return httpx.Response(200, json={})
        model = {"name": "qwen3:8b", "model": "qwen3:8b", "size": 100, "size_vram": 75}
        return httpx.Response(200, json={"models": [model]})

    screen = Screen()
    agent = scripted(tmp_path, [], screen.terminal, Mode.DEFAULT)
    assert await agent.prepare() == []
    (tmp_path / "work/a.py").write_text("")
    agent.loop.provider = OllamaProvider(num_ctx=16384, transport=httpx.MockTransport(reply))
    warnings = await agent.prepare()
    assert "Only 75% of the model fits on the GPU" in warnings[0]
    assert "ruff is not available" in warnings[1] or isinstance(agent.ctx.sandbox, LocalSandbox)
    await agent.close()
