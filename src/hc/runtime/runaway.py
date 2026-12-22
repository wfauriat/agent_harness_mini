"""Noticing a turn that goes in circles."""

import json
from collections import Counter

from hc.core.types import ToolCall, ToolResult

NOTE_AFTER = 3  # identical calls
STOP_AFTER = 5
FAILURES = 4  # in a row


class Runaway:
    """Counts the calls of one turn.

    A successful write starts the count of other calls again: running the same tests after each
    change is progress. Identical writes still add up, so editing back and forth is noticed.
    """

    def __init__(self) -> None:
        self._writes: Counter[tuple[str, str]] = Counter()
        self._others: Counter[tuple[str, str]] = Counter()
        self._failures = 0

    def record(self, call: ToolCall, result: ToolResult, *, writes: bool) -> None:
        self._failures = self._failures + 1 if result.is_error else 0
        arguments = call.raw_arguments or json.dumps(call.arguments, sort_keys=True)
        if writes and not result.is_error:
            self._writes[call.name, arguments] += 1
            self._others.clear()
        else:
            self._others[call.name, arguments] += 1

    @property
    def _most(self) -> tuple[str, int]:
        counts = [*self._writes.most_common(1), *self._others.most_common(1)]
        return max(((name, n) for (name, _), n in counts), key=lambda x: x[1], default=("", 0))

    @property
    def repeated(self) -> str | None:
        name, count = self._most
        return name if count >= NOTE_AFTER else None

    @property
    def failing(self) -> bool:
        return self._failures >= FAILURES

    @property
    def must_stop(self) -> bool:
        return self._most[1] >= STOP_AFTER
