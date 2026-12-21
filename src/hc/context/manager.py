"""What the model sees of the event log. Budget and compaction arrive in M6."""

from collections.abc import Iterable

from hc.core.types import (
    Checkpoint,
    Compaction,
    Event,
    Message,
    ModelStep,
    Rewind,
    SystemNote,
    ToolRound,
    UserInput,
)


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
