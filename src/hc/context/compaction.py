"""Replacing the history with a summary, so that work can go on in the same window."""

from collections.abc import Awaitable, Callable, Sequence
from typing import Protocol

from hc.context.manager import ContextBudget
from hc.core.log import live_events
from hc.core.types import (
    Compaction,
    Event,
    Message,
    ModelResponse,
    ModelStep,
    Role,
    StopReason,
    TextPart,
    ToolCall,
    ToolResult,
    ToolRound,
    UserInput,
    text_message,
)
from hc.providers.base import ModelRequest, Reasoning

INSTRUCTION = """Summarise this session so that work can continue from the summary alone. \
Include: the user's goal and constraints; decisions taken and why; files created or modified \
(with paths); commands that matter and their outcomes; current state of tests; open problems; \
the next steps. Quote exact identifiers, paths and error messages. Omit pleasantries.
Describe only what was done, and keep it apart from what is planned.
Answer with the summary as plain text. Do not call any tool."""

SUMMARY_HEAD = "[Summary of the work so far in this session]"
FACTS_HEAD = "[Facts from the log. Where the summary says something else, these are right.]"
GO_ON = "[Go on from there with the next step. Do not repeat what is already done.]"
MAX_REQUEST = 4000  # characters of the user's request that are kept word for word
SHORT_RESULT = 600
MAX_COMMANDS = 5
MAX_FILES = 20

type Ask = Callable[[ModelRequest], Awaitable[ModelResponse]]
type Preamble = Callable[[], Awaitable[str]]


class Compactor(Protocol):
    async def __call__(
        self, request: ModelRequest, events: Sequence[Event], ask: Ask, budget: ContextBudget
    ) -> Compaction:
        """Called between steps, when every call has its result."""
        ...


class Summariser:
    """Asks the model for the summary, on the session's own prompt, tools and history.

    A model can claim in a summary that work is done which it only planned. So the harness adds
    what it knows for certain: the environment, which was in the first message, the user's last
    request in their own words, and from the log what was really changed and run.
    """

    def __init__(
        self, preamble: Preamble | None = None, *, reasoning: Reasoning | None = None
    ) -> None:
        self.preamble = preamble
        self.reasoning = reasoning  # None keeps the session's

    async def __call__(
        self, request: ModelRequest, events: Sequence[Event], ask: Ask, budget: ContextBudget
    ) -> Compaction:
        text, usage = None, None
        facts = _facts(events)
        ask_for = text_message(Role.USER, f"{INSTRUCTION}\n\n{facts}")
        for messages in (request.messages, _shortened(request.messages)):
            fork = request.model_copy(
                update={
                    "messages": (*messages, ask_for),
                    "max_output_tokens": budget.reserve,
                    "reasoning": self.reasoning or request.reasoning,
                }
            )
            if not budget.fits(fork):
                continue
            response = await ask(fork)
            usage = response.usage
            if response.stop is StopReason.CONTEXT_OVERFLOW:
                continue
            text = response.message.text().strip()
            if text and response.stop is StopReason.MAX_TOKENS:
                text += "\n[The summary was cut off here.]"
            break
        texts = [await self.preamble()] if self.preamble else []
        if asked := _latest_request(events):
            texts.append(f"[The user's latest request, word for word]\n{asked}")
        texts.append(f"{SUMMARY_HEAD}\n{text or _earlier_summary(events)}")
        texts.append(facts)
        texts.append(GO_ON)  # last, or the model starts again with the request
        parts = tuple(TextPart(text=text + "\n\n") for text in texts)
        message = Message(role=Role.USER, parts=parts)
        return Compaction(summary=message, replaced_until=events[-1].id, usage=usage)


def _shortened(messages: tuple[Message, ...]) -> tuple[Message, ...]:
    """With only the start and end of long tool results, for a history that is too long to send."""

    def cut(part: TextPart) -> TextPart:
        text, half = part.text, SHORT_RESULT // 2
        if len(text) <= SHORT_RESULT:
            return part
        return TextPart(text=f"{text[:half]}\n[... cut ...]\n{text[-half:]}")

    return tuple(
        message.model_copy(
            update={
                "parts": tuple(
                    r.model_copy(update={"content": [cut(p) for p in r.content]})
                    for r in message.tool_results()
                )
            }
        )
        if message.role is Role.TOOL
        else message
        for message in messages
    )


def _latest_request(events: Sequence[Event]) -> str:
    requests = [e.request for e in live_events(events) if isinstance(e, UserInput)]
    text = requests[-1] if requests else ""
    if len(text) <= MAX_REQUEST:
        return text
    half = MAX_REQUEST // 2
    return f"{text[:half]}\n[... cut ...]\n{text[-half:]}"


def _earlier_summary(events: Sequence[Event]) -> str:
    """When the model gave no summary: less useful, but the session goes on."""
    none = "(The model wrote no summary.)"
    for event in reversed(live_events(events)):
        if isinstance(event, Compaction):
            texts = (part.text for part in event.summary.parts if isinstance(part, TextPart))
            earlier = next((t for t in texts if t.startswith(SUMMARY_HEAD)), "")
            return f"{none} The one before it:\n{earlier.removeprefix(SUMMARY_HEAD).strip()}"
    return none


def _facts(events: Sequence[Event]) -> str:
    calls: dict[str, ToolCall] = {}
    changed: dict[str, None] = {}  # in order, each once
    read: dict[str, None] = {}
    commands: list[str] = []
    for event in live_events(events):
        if isinstance(event, ModelStep):
            calls = {call.id: call for call in event.response.message.tool_calls()}
        elif isinstance(event, ToolRound):
            for result in event.message.tool_results():
                call = calls[result.call_id]
                path = str(call.arguments.get("path"))
                if call.name == "bash":
                    commands.append(_outcome(call, result))
                elif call.name in ("edit_file", "write_file") and not result.is_error:
                    changed[path] = None
                elif call.name == "read_file" and not result.is_error:
                    read[path] = None
    lines = [FACTS_HEAD, f"Files changed so far: {', '.join(changed) or 'none'}"]
    lines += ["Last commands:", *commands[-MAX_COMMANDS:]] if commands else ["Commands run: none"]
    if seen := [*dict.fromkeys([*changed, *read])][-MAX_FILES:]:
        lines.append(
            f"No longer in view, so read them again before you change them: {', '.join(seen)}"
        )
    return "\n".join(lines)


def _outcome(call: ToolCall, result: ToolResult) -> str:
    """The command and the end of its output, where most programs say how it went."""
    output = "\n".join(part.text for part in result.content).strip().splitlines()
    state = "failed" if result.is_error else "succeeded"
    end = " | ".join(line.strip()[-200:] for line in output[-2:])
    return f"- {str(call.arguments.get('command'))[:200]} : {state} : {end}"
