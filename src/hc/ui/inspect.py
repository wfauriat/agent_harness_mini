"""Looking at a recorded session: what the model saw, what it answered, and what that took."""

import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from hc.core.errors import HarnessError
from hc.core.types import (
    Checkpoint,
    Compaction,
    Event,
    Interruption,
    Message,
    ModelStep,
    OpaquePart,
    Rewind,
    SystemNote,
    TextPart,
    ToolCall,
    ToolRound,
    UserInput,
)
from hc.policy.approval import visible
from hc.session.store import SessionMeta
from hc.telemetry.steps import StepRecord, step_records
from hc.ui.table import table

type Line = tuple[str, str]  # text and style

HEADER = (
    "turn", "step", "in", "out", "cache read", "cache written", "prefill s", "decode s",
    "first token s", "total s", "cost $", "stop", "tools",
)  # fmt: skip


def overview(meta: SessionMeta) -> str:
    lines = [
        f"Session    {meta.id}",
        f"Title      {meta.title}",
        f"Started    {meta.created.astimezone():%Y-%m-%d %H:%M}",
        f"Workspace  {meta.workspace}",
        f"Model      {meta.model} ({meta.provider}), prompt {meta.prompt_profile}",
    ]
    if meta.prices:
        lines.append(f"Cost       ${meta.cost_usd:.4f}")
    return visible("\n".join(lines))


# -- the conversation ------------------------------------------------------


def conversation(events: Sequence[Event], *, thinking: bool = False) -> Iterator[Line]:
    """Every message in the order in which the model saw it, complete.

    A request contains everything above it, back to the last compaction, except turns that had
    been undone by then. The system prompt and the tools are only in the wire log.
    """
    undone = _undone(events)
    records = iter(step_records(events))
    turn = 0
    names: dict[str, str] = {}
    for event in events:
        match event:
            case Checkpoint():
                turn += 1
                later = event.snapshot_id in undone
                turn_text = f"Turn {turn}" if not later else "A turn that was undone later"
                turn -= later
                yield f"\n━━ {turn_text} ━━", "bold"
            case Rewind():
                yield "\n(Undone up to here; the model no longer sees that.)", "yellow"
            case UserInput():
                yield from _block("user", event.message.text(), "green")
            case SystemNote():
                yield from _block("note from the harness", event.message.text(), "yellow")
            case ModelStep():
                record = next(records)
                yield f"\n── step {record.step}: {_size(record)} ──", "cyan"
                yield from _answer(event.response.message, thinking)
                names |= {c.id: c.name for c in event.response.message.tool_calls()}
                if not event.response.message.parts:
                    yield f"(no answer: {event.response.stop_detail or record.stop})", "red"
            case ToolRound():
                for result in event.message.tool_results():
                    name = names.get(result.call_id, "?")
                    head = f"{'error' if result.is_error else 'result'} of {name}"
                    text = "\n".join(part.text for part in result.content)
                    yield from _block(head, text, "red" if result.is_error else "magenta")
            case Compaction():
                if event.usage:
                    next(records)
                yield "\n── compaction: this replaces everything above ──", "cyan"
                yield from _block("summary", event.summary.text(), "green")
            case Interruption():
                yield f"\n(Interrupted by the {event.reason}.)", "yellow"
            case _:
                pass  # permissions and snapshots: the model does not see them


def _undone(events: Sequence[Event]) -> set[str]:
    live: list[str] = []
    undone: set[str] = set()
    for event in events:
        if isinstance(event, Checkpoint):
            live.append(event.snapshot_id)
        elif isinstance(event, Rewind):
            start = live.index(event.to_checkpoint)
            undone |= set(live[start:])
            del live[start:]
    return undone


def _size(record: StepRecord) -> str:
    return f"{record.usage.prompt_tokens:,} tokens in, {record.usage.output_tokens:,} out"


def _answer(message: Message, thinking: bool) -> Iterator[Line]:
    for part in message.parts:
        match part:
            case OpaquePart(kind="reasoning"):
                text = part.visible_text or ""
                if thinking:
                    yield from _block("thinking", text or "(not visible)", "dim")
                else:
                    yield f"[thinking: {len(text.split()):,} words, see --thinking]", "dim"
            case TextPart():
                yield from _block("answer", part.text, "")
            case ToolCall():
                given = part.raw_arguments
                if given is None:
                    given = json.dumps(part.arguments, ensure_ascii=False, indent=2)
                yield from _block(f"call of {part.name}", given, "blue")
            case _:
                pass


def _block(head: str, text: str, style: str) -> Iterator[Line]:
    yield f"[{head}]", f"bold {style}".strip()
    yield visible(text).strip("\n"), "dim" if style == "dim" else ""


# -- the steps -------------------------------------------------------------


def step_table(records: Sequence[StepRecord]) -> str:
    if not records:
        return "No step was completed."

    def seconds(ms: float | None) -> str:
        return "" if ms is None else f"{ms / 1000:.1f}"

    rows = []
    for r in records:
        usage = r.usage
        rows.append(
            (
                f"{'undone ' if r.undone else ''}{r.turn}",
                "summary" if r.step is None else str(r.step),
                f"{usage.input_tokens:,}",
                f"{usage.output_tokens:,}",
                "" if usage.cache_read_tokens is None else f"{usage.cache_read_tokens:,}",
                "" if usage.cache_write_tokens is None else f"{usage.cache_write_tokens:,}",
                seconds(usage.prefill_ms),
                seconds(usage.decode_ms),
                seconds(r.ttft_ms),
                seconds(r.latency_ms),
                f"{r.cost_usd:.4f}" if r.cost_usd else "",
                (r.stop or "").replace("_", " "),
                visible(_tools(r)),
            )
        )
    calls = sum(len(r.calls) for r in records)
    errors = sum(sum(r.failed) for r in records)
    total = f"{len(records)} requests, {calls} tool calls"
    if errors:
        total += f", {errors} of them failed (✗)"
    prompt = sum(r.usage.prompt_tokens for r in records)
    if cached := sum(r.usage.cache_read_tokens or 0 for r in records):
        total += f"; {cached / prompt:.0%} of the input came from the cache"
    if cost := sum(r.cost_usd for r in records):
        total += f"; ${cost:.4f}"
    return f"{table(HEADER, rows, left=('stop', 'tools'))}\n{total}"


def _tools(record: StepRecord) -> str:
    failed = [*record.failed, *[False] * len(record.calls)]
    return ", ".join(
        f"{name} ✗" if bad else name for name, bad in zip(record.calls, failed, strict=False)
    )


# -- the wire --------------------------------------------------------------


def wire(path: Path) -> Iterator[Line]:
    """The requests exactly as they were sent, and the answers, both as JSON."""
    try:
        lines = path.read_bytes().split(b"\n")
    except FileNotFoundError:
        raise HarnessError("this session has no wire log: it ran with --wire off") from None
    numbers: dict[str, int] = {}
    for line in filter(None, lines):
        try:
            record: dict[str, Any] = json.loads(line)
        except ValueError:
            yield "\n(A record that was not written to its end.)", "red"
            continue
        if record["kind"] == "request":
            number = numbers[record["id"]] = len(numbers) + 1
            yield f"\n━━ request {number} to {record['provider']}, {record['at']} ━━", "bold"
            shown = record["body"]
        else:
            number = numbers.get(record["id"], "?")
            yield f"\n━━ response {number}, {record['at']} ━━", "bold"
            if error := record.get("error"):
                yield visible(f"problem: {error}"), "red"
            shown = record["response"]
        yield visible(json.dumps(shown, ensure_ascii=False, indent=2)), ""
