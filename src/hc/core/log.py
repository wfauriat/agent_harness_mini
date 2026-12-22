"""Reading the event log."""

from collections.abc import Iterable

from hc.core.types import Checkpoint, Event, Rewind


def live_events(events: Iterable[Event]) -> list[Event]:
    """The events that still count: without the turns that an undo took back."""
    live: list[Event] = []
    start: dict[str, int] = {}
    for event in events:
        if isinstance(event, Rewind):
            del live[start[event.to_checkpoint] :]
            continue
        if isinstance(event, Checkpoint):
            start[event.snapshot_id] = len(live)
        live.append(event)
    return live
