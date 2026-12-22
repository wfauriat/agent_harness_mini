"""What the model sees of the event log, and how much room is left."""

import json
from collections.abc import Iterable, Sequence

from hc.core.log import live_events
from hc.core.types import (
    Compaction,
    Event,
    Message,
    ModelResponse,
    ModelStep,
    OpaquePart,
    Role,
    SystemNote,
    ToolRound,
    UserInput,
)
from hc.providers.base import ModelRequest

USER, SYSTEM = Role.USER, Role.SYSTEM
CHARS_PER_TOKEN = 3  # on the low side for code, so that estimates err towards too large
MESSAGE_OVERHEAD = 8  # role markers and the like


def estimate_tokens(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN + 1


def estimate_message(message: Message, *, reasoning: bool = True) -> int:
    # raw repeats the parts in the vendor's form, so it is not counted
    size = MESSAGE_OVERHEAD
    for part in message.parts:
        if isinstance(part, OpaquePart):
            size += estimate_tokens(json.dumps(part.payload)) if reasoning else 0
        else:
            size += estimate_tokens(part.model_dump_json())
    return size


def _last_input(messages: Sequence[Message]) -> int:
    """The position of the last message that is not the model's or a tool's; -1 if none."""
    ends = (i for i in reversed(range(len(messages))) if messages[i].role in (USER, SYSTEM))
    return next(ends, -1)


class ContextBudget:
    """Measures requests: the last one exactly, from its usage, and what was added by estimate.

    With `drops_reasoning`, the model's template leaves out all reasoning from before the last
    user message or note, so that every new one makes the prompt smaller.
    """

    def __init__(
        self, window: int, reserve: int, threshold: float = 0.8, *, drops_reasoning: bool = False
    ) -> None:
        self.window = window
        self.reserve = reserve  # room kept for the output
        self.threshold = threshold
        self.drops_reasoning = drops_reasoning
        self._known: tuple[Message, ...] = ()
        self._known_tokens = 0
        self._known_reasoning = 0  # tokens that the next user message or note removes
        self._after_compaction = 0

    def observe(self, request: ModelRequest, response: ModelResponse) -> None:
        if not (response.usage.prompt_tokens and response.message.parts):
            return
        if request.messages[: len(self._known)] != self._known or any(
            m.role in (USER, SYSTEM) for m in request.messages[len(self._known) :]
        ):
            self._known_reasoning = 0
        self._known = (*request.messages, response.message)
        self._known_tokens = response.usage.prompt_tokens + response.usage.output_tokens
        # The estimate of the rest is high, so this is low, and the budget stays on the safe side.
        rest = estimate_message(response.message, reasoning=False)
        self._known_reasoning += max(0, response.usage.output_tokens - rest)

    def recall(self, events: Sequence[Event]) -> None:
        """After a resume or an undo: take the last measured size that still holds."""
        self._known, self._known_tokens, self._known_reasoning = (), 0, 0
        messages = project(events)
        position = {id(message): i for i, message in enumerate(messages)}
        for event in live_events(events):
            if isinstance(event, ModelStep) and id(event.response.message) in position:
                before = messages[: position[id(event.response.message)]]
                self.observe(_history(before), event.response)

    def used(self, request: ModelRequest) -> int:
        n = len(self._known)
        if n and request.messages[:n] == self._known:
            added = request.messages[n:]
            dropped = self.drops_reasoning and _last_input(added) >= 0
            size = self._known_tokens - (self._known_reasoning if dropped else 0)
            return size + sum(map(estimate_message, added))
        tools = json.dumps([tool.model_dump() for tool in request.tools])
        fixed = estimate_tokens(request.system) + estimate_tokens(tools)
        last = _last_input(request.messages) if self.drops_reasoning else -1
        return fixed + sum(
            estimate_message(message, reasoning=i > last)
            for i, message in enumerate(request.messages)
        )

    def compacted(self, request: ModelRequest) -> None:
        """Called with the first request after a compaction."""
        self._after_compaction = self.used(request)

    def room(self, request: ModelRequest) -> int:
        """Tokens left for the output."""
        return self.window - self.used(request)

    def needs_compaction(self, request: ModelRequest) -> bool:
        used = self.used(request)
        worked = any(message.role is Role.ASSISTANT for message in request.messages)
        if self.fits(request) and (not worked or used <= 1.5 * self._after_compaction):
            return False  # there is nothing to summarise yet, or little since the last time
        return used + self.reserve > self.threshold * self.window

    def fits(self, request: ModelRequest) -> bool:
        return self.room(request) >= self.reserve


def _history(messages: tuple[Message, ...]) -> ModelRequest:
    return ModelRequest(
        model="", system="", tools=(), messages=messages, max_output_tokens=0, reasoning="off"
    )


def project(events: Iterable[Event]) -> tuple[Message, ...]:
    """The messages since the last compaction, starting with its summary."""
    messages: list[Message] = []
    for event in live_events(events):
        match event:
            case UserInput() | ToolRound() | SystemNote():
                messages.append(event.message)
            case ModelStep():
                # An overflow or an immediate refusal has no content; APIs reject empty messages.
                if event.response.message.parts:
                    messages.append(event.response.message)
            case Compaction():
                messages = [event.summary]
            case _:
                pass  # kept for audit, invisible to the model
    return tuple(messages)
