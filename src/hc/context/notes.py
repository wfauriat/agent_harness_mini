"""Short messages from the harness, appended before a model step when they are due.

They are used rarely: each one stays in the context until the next compaction, and on Qwen3 it
makes the template drop the model's earlier reasoning.
"""

from collections.abc import Iterable

from hc.core.log import live_events
from hc.core.types import Event, Frozen, ModelStep, ToolRound

BUDGET_SHARE = 0.8


class Note(Frozen):
    key: str
    text: str


class TurnState(Frozen):
    """What the notes depend on."""

    changed_files: tuple[str, ...] = ()  # since the model last saw them
    step: int = 0
    max_steps: int = 40
    repeated: str | None = None  # a tool that was called again and again in the same way
    failing: bool = False  # the last calls all failed
    interrupted: bool = False  # the last answer, before it was complete
    compacted: bool = False  # just now, so the model has lost what it was told
    todo: str | None = None


class NotePolicy:
    def __init__(self) -> None:
        self._active: dict[str, str] = {}

    def due(self, state: TurnState) -> list[Note]:
        """New notes only. One that was sent is not repeated until its reason has gone away and
        come back, or its text changes."""
        if state.compacted:
            self._active = {}
        notes = _notes(state)
        fresh = [note for note in notes if self._active.get(note.key) != note.text]
        self._active = {note.key: note.text for note in notes}
        return fresh


def _notes(state: TurnState) -> list[Note]:
    notes: list[Note] = []

    def add(key: str, text: str) -> None:
        notes.append(Note(key=key, text=text))

    if state.compacted and state.todo:
        add("todo", f"The task list as it stands:\n{state.todo}")
    if state.interrupted:
        add("interrupted", "The user interrupted your last answer before it was complete.")
    if state.changed_files:
        names = ", ".join(state.changed_files[:20])
        more = f" and {len(state.changed_files) - 20} more" if len(state.changed_files) > 20 else ""
        add(
            "files",
            f"These files changed since you last saw them: {names}{more}. The user or a command "
            "did that. Read them again before you edit them.",
        )
    if state.repeated:
        add(
            "repeated",
            f"You have made the same {state.repeated} call three times. Its result will not "
            "change by itself. Say what you think is wrong, then try something different.",
        )
    if state.failing:
        add(
            "failing",
            "Your last calls all failed. Stop and read the errors. If you cannot solve this, "
            "tell the user what you tried.",
        )
    if state.step >= BUDGET_SHARE * state.max_steps:
        add(
            "budget",
            "Most of the steps for this turn are used. Finish what you are doing, then say what "
            "is done and what is not.",
        )
    return notes


def current_todo(events: Iterable[Event]) -> str | None:
    """The task list, from the last call that succeeded; None if nothing is left to do."""
    todo: str | None = None
    calls: set[str] = set()
    for event in live_events(events):
        if isinstance(event, ModelStep):
            calls = {c.id for c in event.response.message.tool_calls() if c.name == "todo"}
        elif isinstance(event, ToolRound):
            for result in event.message.tool_results():
                if result.call_id in calls and not result.is_error:
                    todo = result.content[0].text
    return todo if todo and any(mark in todo for mark in ("[ ]", "[>]")) else None
