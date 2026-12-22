"""What the model sees of the event log, and how much room is left. Compaction arrives in M6."""

import json
from collections.abc import Iterable, Sequence

from hc.core.types import (
    Checkpoint,
    Compaction,
    Event,
    Message,
    ModelResponse,
    ModelStep,
    Rewind,
    SystemNote,
    ToolRound,
    UserInput,
)
from hc.providers.base import ModelRequest

CHARS_PER_TOKEN = 3  # on the low side for code, so that estimates err towards too large
MESSAGE_OVERHEAD = 8  # role markers and the like


def estimate_tokens(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN + 1


def estimate_message(message: Message) -> int:
    # raw repeats the parts in the vendor's form, so it is not counted
    size = sum(estimate_tokens(part.model_dump_json()) for part in message.parts)
    return size + MESSAGE_OVERHEAD


class ContextBudget:
    """Measures requests: the last one exactly, from its usage, and what was added by estimate."""

    def __init__(self, window: int, reserve: int, threshold: float = 0.8) -> None:
        self.window = window
        self.reserve = reserve  # room kept for the output
        self.threshold = threshold
        self._known: tuple[Message, ...] = ()
        self._known_tokens = 0

    def observe(self, request: ModelRequest, response: ModelResponse) -> None:
        if response.usage.prompt_tokens and response.message.parts:
            self._known = (*request.messages, response.message)
            self._known_tokens = response.usage.prompt_tokens + response.usage.output_tokens

    def recall(self, events: Sequence[Event]) -> None:
        """After a resume: take the last measured size that still holds."""
        usage = {
            id(e.response.message): e.response.usage for e in events if isinstance(e, ModelStep)
        }
        messages = project(events)
        for end in range(len(messages), 0, -1):
            if (last := usage.get(id(messages[end - 1]))) and last.prompt_tokens:
                self._known = messages[:end]
                self._known_tokens = last.prompt_tokens + last.output_tokens
                return

    def used(self, request: ModelRequest) -> int:
        n = len(self._known)
        if n and request.messages[:n] == self._known:
            return self._known_tokens + sum(map(estimate_message, request.messages[n:]))
        tools = json.dumps([tool.model_dump() for tool in request.tools])
        fixed = estimate_tokens(request.system) + estimate_tokens(tools)
        return fixed + sum(map(estimate_message, request.messages))

    def room(self, request: ModelRequest) -> int:
        """Tokens left for the output."""
        return self.window - self.used(request)

    def needs_compaction(self, request: ModelRequest) -> bool:
        return self.used(request) + self.reserve > self.threshold * self.window

    def fits(self, request: ModelRequest) -> bool:
        return self.room(request) >= self.reserve


def project(events: Iterable[Event]) -> tuple[Message, ...]:
    """The messages since the last compaction, starting with its summary."""
    messages: list[Message] = []
    at_checkpoint: dict[str, list[Message]] = {}
    for event in events:
        match event:
            case UserInput() | ToolRound() | SystemNote():
                messages.append(event.message)
            case ModelStep():
                # An overflow or an immediate refusal has no content; APIs reject empty messages.
                if event.response.message.parts:
                    messages.append(event.response.message)
            case Compaction():
                messages = [event.summary]
            case Checkpoint():
                at_checkpoint[event.snapshot_id] = list(messages)
            case Rewind():
                messages = list(at_checkpoint[event.to_checkpoint])
            case _:
                pass  # kept for audit, invisible to the model
    return tuple(messages)
