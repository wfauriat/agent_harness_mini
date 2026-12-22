"""The terminal: shows a turn as it happens, and asks for approvals.

Whatever comes from the model, a file or a command is shown without control characters, which
could otherwise rewrite the screen.
"""

import re
import time
from collections.abc import Callable
from typing import Any, Literal

from rich.cells import cell_len
from rich.console import Console
from rich.text import Text

from hc.core.types import ToolCall, Usage
from hc.policy.approval import ApprovalRequest, ApprovalResponse, visible
from hc.providers.base import ReasoningDelta, StreamEvent, TextDelta
from hc.runtime.sink import StepReport
from hc.tools.base import ToolOutput
from hc.ui.keyboard import Keyboard

HEAD, TAIL = 4, 4  # lines of a result
DIFF_LINES = 60
APPROVAL_LINES = 200
MAX_TITLE = 160
MAX_WIDTH = 100  # of the thinking panel
SHOWN_AS_DIFF = {"content", "old_string", "new_string"}
RISK_STYLE = {"low": "green", "medium": "yellow", "high": "bold red"}
HELP = "y = allow once, s = allow for the session, n = deny, or type what to do instead"
HELP_MANY = HELP + "; a = allow all of them once, d = deny all"


def make_console(**options: Any) -> Console:
    """Without markup: `[red]` in a file is text."""
    return Console(markup=False, highlight=False, emoji=False, soft_wrap=True, **options)


class Flow:
    """Wraps streamed text at word boundaries and puts a prefix before every line."""

    def __init__(self, write: Callable[[str], None], prefix: str, width: int) -> None:
        self.write = write
        self.prefix = prefix
        self.width = max(20, width - cell_len(prefix))
        self.column = 0
        self.space = self.word = ""
        self.at_start = True

    def feed(self, text: str) -> None:
        for piece in re.split(r"(\s)", text):
            if piece == "\n":
                self._put_word()
                self._new_line()
            elif piece.isspace():
                self._put_word()
                self.space += "    " if piece == "\t" else " "
            else:
                self.word += piece  # its end may still be on the way

    def close(self) -> None:
        self._put_word()
        if self.column:
            self._new_line()

    def _put_word(self) -> None:
        if not self.word:
            return
        size = cell_len(self.space + self.word)
        if self.column and self.column + size > self.width:
            self._new_line()
            size = cell_len(self.word)
        self._start()
        self.write(self.space + self.word)
        self.column += size
        self.space = self.word = ""

    def _new_line(self) -> None:
        self._start()
        self.write("\n")
        self.column, self.space, self.at_start = 0, "", True

    def _start(self) -> None:
        if self.at_start:
            self.write(self.prefix)
            self.at_start = False


class Terminal:
    """An `EventSink` and an `ApprovalPort`."""

    def __init__(
        self,
        console: Console | None = None,
        keyboard: Keyboard | None = None,
        *,
        hide_thinking: bool = False,
    ) -> None:
        self.console = console or make_console()
        self.keyboard = keyboard
        self.hide_thinking = hide_thinking
        self._open: Literal["thinking", "answer"] | None = None
        self._flow: Flow | None = None
        self._words = 0
        self._since = 0.0
        self._running: dict[str, ToolCall] = {}
        self._last_title: str | None = None  # the call whose title was printed last
        self._approved: dict[str, str] = {}  # the diffs that the user was asked about

    def print(self, text: str = "", style: str = "", end: str = "\n") -> None:
        self.console.print(Text(text, style=style), end=end)

    # -- the model's answer ------------------------------------------------

    async def stream(self, event: StreamEvent) -> None:
        match event:
            case ReasoningDelta():
                self._think(visible(event.text))
            case TextDelta():
                self._answer(visible(event.text))
            case _:  # calls are shown when they start
                pass

    def _think(self, text: str) -> None:
        if self._open != "thinking":
            self.close_block()
            self._open, self._words, self._since = "thinking", 0, time.monotonic()
            if self.hide_thinking:
                if self.console.is_terminal:
                    self.print("thinking...", "dim", end="")
            else:
                self.print("╭─ thinking", "dim")
                width = min(self.console.width, MAX_WIDTH)
                self._flow = Flow(lambda s: self.print(s, "dim", end=""), "│ ", width)
        self._words += len(re.findall(r"\S+", text))
        if self._flow:
            self._flow.feed(text)

    def _answer(self, text: str) -> None:
        if self._open != "answer":
            text = text.lstrip()  # models start with blank lines
            if not text:
                return
            self.close_block()
            self._open = "answer"
        self.print(text, end="")

    def close_block(self) -> None:
        """End what is being streamed; also after an interruption."""
        block, self._open = self._open, None
        if block == "answer":
            self.print()
        elif block == "thinking":
            seconds = time.monotonic() - self._since
            if self._flow:
                self._flow.close()
                self._flow = None
                self.print(f"╰─ {seconds:.0f} s", "dim")
            else:
                if self.console.is_terminal:
                    self.console.file.write("\r\x1b[K")
                self.print(f"thought for {seconds:.0f} s (hidden)", "dim")

    async def step(self, report: StepReport) -> None:
        self.close_block()
        self.print(_footer(report), "dim")

    # -- tool calls --------------------------------------------------------

    async def tool_started(self, call: ToolCall) -> None:
        self.close_block()
        self._running[call.id] = call
        self._title(call)

    def _title(self, call: ToolCall) -> None:
        main, rest = _arguments(call)
        line = Text("● ", style="cyan") + Text(call.name, style="bold")
        line.append(f" {main}" if main else "")
        line.append(f"  {rest}" if rest else "", style="dim")
        self.console.print(line)
        self._last_title = call.id

    async def tool_finished(self, call_id: str, out: ToolOutput) -> None:
        call = self._running.pop(call_id, None)
        if call and self._last_title != call_id:  # calls that ran together
            self._title(call)
        parts = [part.text for part in out.content]
        if out.display:
            if visible(out.display) == self._approved.pop(call_id, None):
                self.print("  └ done", "dim")  # the diff is on the screen already
            else:
                self._diff(out.display, DIFF_LINES)
            parts = parts[1:]  # the first only says that the file was changed
        text = visible("\n".join(parts)).strip("\n")
        if text:
            lines = text.split("\n")
            if len(lines) > HEAD + TAIL + 1:
                hidden = len(lines) - HEAD - TAIL
                lines[HEAD:-TAIL] = [f"... {hidden} more lines ..."]
            for number, line in enumerate(lines):
                sign = ("✗ " if out.is_error else "└ ") if number == 0 else "  "
                self.print(f"  {sign}{line}", "red" if out.is_error else "dim")

    def _diff(self, diff: str, limit: int) -> None:
        lines = visible(diff).split("\n")
        for line in lines[:limit]:
            styles = {"+": "green", "-": "red", "@": "cyan"}
            style = "dim" if line.startswith(("+++", "---")) else styles.get(line[:1], "")
            self.print(f"  {line}", style)
        if len(lines) > limit:
            self.print(f"  ... {len(lines) - limit} more lines ...", "dim")

    # -- messages ----------------------------------------------------------

    async def note(self, text: str) -> None:
        self.message(text)

    async def refusal(self, category: str | None) -> None:
        self.message(f"The model declined to answer{f' ({category})' if category else ''}.")

    def message(self, text: str) -> None:
        self.close_block()
        self.print(f"! {visible(text)}", "yellow")

    # -- approvals ---------------------------------------------------------

    async def request(self, requests: list[ApprovalRequest]) -> dict[str, ApprovalResponse]:
        """All the calls of a round on one screen, then a question for each."""
        self.close_block()
        assert self.keyboard is not None
        count = len(requests)
        what = "This needs" if count == 1 else f"These {count} calls need"
        self.print(f"\n{what} your approval:")
        for number, request in enumerate(requests, 1):
            line = Text(f"{number}. " if count > 1 else "", style="bold")
            line.append(f"[{request.risk} risk] ", style=RISK_STYLE[request.risk])
            line.append(request.summary, style="bold")
            self.console.print(line)
            if request.tool in ("edit_file", "write_file"):
                self._diff(request.detail, APPROVAL_LINES)
                self._approved[request.call_id] = request.detail
            else:  # a command is always shown in full
                for text in request.detail.split("\n"):
                    self.print(f"    {text}")
        self.print(HELP if count == 1 else HELP_MANY, "dim")
        self.keyboard.forget_typed_ahead()
        self.console.bell()

        answers: dict[str, ApprovalResponse] = {}
        for number, request in enumerate(requests, 1):
            response = await self._answer_for(request, number if count > 1 else None)
            if isinstance(response, ApprovalResponse):
                answers[request.call_id] = response
                continue
            choice = "allow_once" if response == "a" else "deny"
            left = [r.call_id for r in requests if r.call_id not in answers]
            return answers | {i: ApprovalResponse(choice=choice) for i in left}
        return answers

    async def _answer_for(
        self, request: ApprovalRequest, number: int | None
    ) -> ApprovalResponse | Literal["a", "d"]:
        assert self.keyboard is not None
        while True:
            self.print(f"{number}. allow? " if number else "allow? ", "bold", end="")
            self.console.file.flush()
            typed = (await self.keyboard.line()).strip()
            match typed.lower():
                case "y" | "yes":
                    return ApprovalResponse(choice="allow_once")
                case "s":
                    self.print(f"Allowed until the session ends: {request.session_scope}.", "dim")
                    return ApprovalResponse(choice="allow_session")
                case "n" | "no":
                    return ApprovalResponse(choice="deny")
                case "a" if number:
                    return "a"
                case "d" if number:
                    return "d"
                case answer if len(answer) > 2:
                    return ApprovalResponse(choice="deny", feedback=typed)
                case _:  # a slip of the finger must not decide anything
                    self.print(HELP_MANY if number else HELP, "dim")


def _arguments(call: ToolCall) -> tuple[str, str]:
    """The argument that says most, and the others."""
    if call.raw_arguments is not None:
        return _short(call.raw_arguments, MAX_TITLE), ""
    given = {k: v for k, v in call.arguments.items() if k not in SHOWN_AS_DIFF}
    key = next((k for k in ("command", "path", "pattern", "handle") if k in given), None)
    if call.name == "grep" and "pattern" in given:
        key = "pattern"
    main = _short(str(given.pop(key)), MAX_TITLE) if key else ""
    return main, _short(" ".join(f"{k}={v}" for k, v in given.items()), 80)


def _short(text: str, limit: int) -> str:
    first, *more = visible(text).split("\n")
    first = first if len(first) <= limit else first[:limit] + "..."
    return f"{first} (+{len(more)} lines)" if more else first


def _footer(report: StepReport) -> str:
    where = f"turn {report.turn}, step {report.step}/{report.max_steps}"
    if report.summary:
        where += ", summary"
    parts = [f"[{where}] {_tokens(report.usage)}"]
    if report.usage.cache_read_tokens is not None:
        read, written = report.usage.cache_read_tokens, report.usage.cache_write_tokens or 0
        parts.append(f"cache {read:,} read, {written:,} written")
        parts.append(f"${report.cost_usd:.4f}")
    if report.context_tokens and not report.summary:
        parts.append(f"context {report.context_tokens / report.window:.0%}")
    return " · ".join([*parts, report.stop.replace("_", " ")])


def _tokens(usage: Usage) -> str:
    def timed(tokens: int, ms: float | None, remark: str = "") -> str:
        if not ms:
            return ""
        return f" ({ms / 1000:.1f} s, {tokens / ms * 1000:,.0f} tok/s{remark})"

    # Ollama counts the whole prompt, also the part that it had in its cache (DECISIONS.md, P4).
    read = timed(usage.input_tokens, usage.prefill_ms, " incl. cache")
    written = timed(usage.output_tokens, usage.decode_ms)
    return f"{usage.input_tokens:,} in{read} · {usage.output_tokens:,} out{written}"
