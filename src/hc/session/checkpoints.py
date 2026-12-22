"""File snapshots, and undoing turns with them.

The log says before each write what the file held, so an undo needs nothing else: not the process
that made the changes, and not a clean end of the session.
"""

import os
import stat
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from hc.core.types import (
    Checkpoint,
    Event,
    FileSnapshot,
    ModelStep,
    PermissionDecision,
    Rewind,
    ToolRound,
    UserInput,
)
from hc.policy.bash_analysis import analyse
from hc.policy.paths import PathError, confine, open_beneath
from hc.session.blobs import BlobStore
from hc.session.store import SessionError, SessionStore
from hc.tools.files import FileError, MissingFile, digest, load, save


class Checkpoints(Protocol):
    def snapshot(self, path: Path, before: bytes | None) -> None:
        """Called before a tool writes `path`. `before` is None for a file that is new."""
        ...


class Snapshots:
    """Keeps the content in the session's blobs, byte for byte: redacting it would make an undo
    damage the file."""

    def __init__(self, store: SessionStore, blobs: BlobStore, workspace: Path) -> None:
        self.store = store
        self.blobs = blobs
        self.root = workspace.resolve()

    def snapshot(self, path: Path, before: bytes | None) -> None:
        blob = mode = None
        if before is not None:
            blob = self.blobs.put(before).name
            mode = stat.S_IMODE(path.lstat().st_mode)
        name = path.relative_to(self.root).as_posix()
        self.store.append(FileSnapshot(path=name, blob=blob, mode=mode))


@dataclass(slots=True)
class Turn:
    checkpoint: str
    events: list[Event] = field(default_factory=list)

    @property
    def request(self) -> str:
        return next((e.message.text() for e in self.events if isinstance(e, UserInput)), "")


def turns(events: Sequence[Event]) -> list[Turn]:
    """The turns that still count, oldest first."""
    found: list[Turn] = []
    for event in events:
        match event:
            case Checkpoint():
                found.append(Turn(event.snapshot_id))
            case Rewind():
                while found and found.pop().checkpoint != event.to_checkpoint:
                    pass
            case _ if found:
                found[-1].events.append(event)
            case _:
                pass
    return found


@dataclass(slots=True)
class Undone:
    requests: list[str]
    restored: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)  # path and reason
    # Changed by something else after the agent's last write; with a copy of what was there.
    overwritten: list[tuple[str, Path]] = field(default_factory=list)
    empty_folders: list[str] = field(default_factory=list)
    commands: list[str] = field(default_factory=list)  # whose effects remain


def undo(store: SessionStore, blobs: BlobStore, workspace: Path, turn: int | None = None) -> Undone:
    """Take back a turn, counted from 1, and all later ones; by default only the last."""
    current = turns(store.events)
    if not current:
        raise SessionError("there is no turn to undo")
    turn = len(current) if turn is None else turn
    if not 1 <= turn <= len(current):
        raise SessionError(f"there is no turn {turn}; the session has turns 1 to {len(current)}")
    dropped = current[turn - 1 :]
    events = [event for t in dropped for event in t.events]

    first: dict[str, FileSnapshot] = {}
    for event in events:
        if isinstance(event, FileSnapshot):
            first.setdefault(event.path, event)
    before = {name: blobs.get(s.blob) if s.blob else None for name, s in first.items()}

    root = workspace.resolve()
    written = _last_writes(events, root)
    result = Undone([t.request for t in dropped], commands=_commands(events))
    for name, content in before.items():
        try:
            _restore(root, name, content, first[name].mode, written, blobs, result)
        except (PathError, FileError, OSError) as error:
            result.failed.append((name, str(error)))
    store.append(Rewind(to_checkpoint=dropped[0].checkpoint))
    store.flush_durably()
    return result


def _restore(
    root: Path,
    name: str,
    content: bytes | None,
    mode: int | None,
    written: dict[str, str | None],
    blobs: BlobStore,
    result: Undone,
) -> None:
    path = confine(root, name)
    if path != root / name:
        raise FileError("a link has taken its place")
    try:
        now = load(root, path, name)
    except MissingFile:
        now = None
    if now == content:
        return
    if now is not None and digest(now) != written.get(name):
        result.overwritten.append((name, blobs.put(now)))
    if content is None:
        path.unlink()
        result.deleted.append(name)
        if path.parent != root and not any(path.parent.iterdir()):
            result.empty_folders.append(path.parent.relative_to(root).as_posix())
        return
    save(root, path, content, name, new=now is None)
    if now is None and mode is not None:
        handle = open_beneath(root, path, os.O_RDONLY)
        os.fchmod(handle, mode)
        os.close(handle)
    result.restored.append(name)


def _last_writes(events: Sequence[Event], root: Path) -> dict[str, str | None]:
    """The hash of each file after the agent's last write to it. Reading it later does not count:
    the agent may have read what the user had changed."""
    found: dict[str, str | None] = {}
    writing: set[str] = set()
    for event in events:
        if isinstance(event, FileSnapshot):
            writing.add(event.path)
            found[event.path] = None  # unknown, if the session stopped here
        elif isinstance(event, ToolRound):
            found |= {name: event.files_seen.get(str(root / name)) for name in writing}
            writing.clear()
    return found


def _commands(events: Sequence[Event]) -> list[str]:
    """Commands that ran and may have changed something."""
    found: list[str] = []
    waiting: dict[str, str] = {}
    for event in events:
        match event:
            case ModelStep():
                calls = event.response.message.tool_calls()
                waiting = {c.id: str(c.arguments.get("command")) for c in calls if c.name == "bash"}
            case PermissionDecision(decision="deny" | "ask_denied"):
                waiting.pop(event.call_id, None)
            case ToolRound():
                found += waiting.values()
                waiting = {}
            case _:
                pass
    found += waiting.values()  # the session may have stopped while they ran
    return [command for command in dict.fromkeys(found) if not _only_reads(command)]


def _only_reads(command: str) -> bool:
    analysis = analyse(command)
    runs_code = any("pytest" in c.words for c in analysis.commands)
    return (
        not analysis.opaque
        and not analysis.writes
        and not runs_code
        and all(c.routine for c in analysis.commands)
    )
