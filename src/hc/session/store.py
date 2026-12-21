"""The event log port, and an in-memory log. The JSON Lines log arrives in M5."""

from collections.abc import Sequence
from typing import Protocol

from hc.core.types import Event


class SessionStore(Protocol):
    @property
    def events(self) -> Sequence[Event]: ...
    def append(self, event: Event) -> None: ...
    def flush_durably(self) -> None: ...


class MemoryStore:
    def __init__(self) -> None:
        self._events: list[Event] = []

    @property
    def events(self) -> Sequence[Event]:
        return tuple(self._events)

    def append(self, event: Event) -> None:
        self._events.append(event)

    def flush_durably(self) -> None:
        pass
