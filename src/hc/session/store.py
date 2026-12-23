"""The event log: in memory for tests, and on disk as JSON Lines.

A session is a folder: `events.jsonl` is the source of truth, `meta.json` describes it for
people, `blobs` holds large outputs and file snapshots, and `wire.jsonl` the model traffic.
"""

import contextlib
import fcntl
import json
import os
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, Self
from uuid import uuid4

from pydantic import Field, TypeAdapter, ValidationError

from hc.core.errors import HarnessError
from hc.core.types import Event, Frozen, UserInput
from hc.session.blobs import BlobStore
from hc.session.redact import redact_json
from hc.telemetry.steps import Prices

SCHEMA_VERSION = 1
SESSION_ID = re.compile(r"[\w-]+")
ONE_EVENT: TypeAdapter[Event] = TypeAdapter(Event)


class SessionError(HarnessError):
    pass


class SessionStore(Protocol):
    @property
    def events(self) -> Sequence[Event]: ...
    def append(self, event: Event) -> None: ...
    def flush_durably(self, cost_usd: float | None = None) -> None:
        """Called at the end of each turn, with the cost of the session so far."""
        ...


class MemoryStore:
    def __init__(self) -> None:
        self._events: list[Event] = []

    @property
    def events(self) -> Sequence[Event]:
        return tuple(self._events)

    def append(self, event: Event) -> None:
        self._events.append(event)

    def flush_durably(self, cost_usd: float | None = None) -> None:
        pass


class SessionMeta(Frozen):
    """For listing sessions, and for finding the workspace again."""

    id: str = Field(
        default_factory=lambda: f"{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:4]}",
        pattern=SESSION_ID.pattern,
    )
    title: str = ""  # the start of the first request
    created: datetime = Field(default_factory=lambda: datetime.now(UTC))
    workspace: Path
    provider: str
    model: str
    prompt_profile: str
    cost_usd: float = 0.0
    prices: Prices | None = None  # of the model when the session began


def sessions_folder() -> Path:
    data = os.environ.get("XDG_DATA_HOME") or "~/.local/share"
    return Path(data).expanduser() / "hc/sessions"


def latest_session(root: Path) -> str:
    """The one that was used last."""
    logs = [log for log in root.glob("*/events.jsonl") if (log.parent / "meta.json").is_file()]
    if not logs:
        raise SessionError("there are no sessions yet")
    return max(logs, key=lambda log: log.stat().st_mtime).parent.name


class DiskStore(MemoryStore):
    """Holds the session's lock until it is closed, so that there is one writer.

    Memory keeps the events as they are; on disk, secrets are redacted.
    """

    def __init__(self, folder: Path) -> None:
        """Opens an existing folder; use `create` or `load`."""
        super().__init__()
        self.folder = folder
        self.blobs = BlobStore(folder / "blobs")
        self._lock = _lock(folder)
        try:
            self.meta = SessionMeta.model_validate_json((folder / "meta.json").read_bytes())
            self._log = os.open(
                folder / "events.jsonl", os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_CLOEXEC, 0o600
            )
        except (OSError, ValidationError) as error:
            os.close(self._lock)
            raise SessionError(f"session {folder.name} cannot be opened: {error}") from error
        self._size = 1  # not known to be empty yet
        try:
            self._size = self._read_log()
        except BaseException:
            self.close()
            raise

    @classmethod
    def create(cls, root: Path, meta: SessionMeta) -> Self:
        folder = root / meta.id
        folder.mkdir(parents=True, mode=0o700)
        _write_meta(folder, meta)
        return cls(folder)

    @classmethod
    def load(cls, root: Path, session_id: str) -> Self:
        return cls(find_session(root, session_id))

    def _read_log(self) -> int:
        """Reads the events and returns the size of the log, without a torn last line.

        The torn line is cut off, or the next event would be appended to it.
        """
        path = self.folder / "events.jsonl"
        data = path.read_bytes()
        events, size = parse_log(data, path)
        self._events += events
        if size < len(data):
            os.ftruncate(self._log, size)
        elif size > len(data):  # complete, except for the end of its line
            self._write(b"\n")
        return size

    def append(self, event: Event) -> None:
        line = to_line(event.model_dump(mode="json"))
        try:
            self._write(line)
        except OSError as error:
            os.ftruncate(self._log, self._size)  # half a line would corrupt the log
            raise SessionError(f"the session could not be saved: {error}") from error
        self._size += len(line)
        super().append(event)
        if isinstance(event, UserInput) and not self.meta.title:
            title = " ".join(event.request.split())[:80]
            self._update_meta(title=redact_json(title))

    def _write(self, data: bytes) -> None:
        while data:
            data = data[os.write(self._log, data) :]

    def flush_durably(self, cost_usd: float | None = None) -> None:
        os.fsync(self._log)
        if cost_usd is not None and cost_usd != self.meta.cost_usd:
            self._update_meta(cost_usd=cost_usd)

    def _update_meta(self, **changes: Any) -> None:
        self.meta = self.meta.model_copy(update=changes)
        _write_meta(self.folder, self.meta)

    def close(self) -> None:
        """A session in which nothing happened is not kept."""
        if not self._events and not self._size:
            for name in ("events.jsonl", "meta.json", ".lock"):
                (self.folder / name).unlink(missing_ok=True)
            with contextlib.suppress(OSError):  # not empty after all
                self.folder.rmdir()
        os.close(self._log)
        os.close(self._lock)


def parse_log(data: bytes, path: Path) -> tuple[list[Event], int]:
    """The events, and the size of their lines. The size leaves out a torn last line, and counts
    the end of the last line even if it is missing."""

    def corrupt(line: int, why: object) -> SessionError:
        return SessionError(f"line {line} of {path} cannot be read: {why}")

    # Bytes, because str.splitlines also splits at characters that JSON leaves as they are.
    *lines, rest = data.split(b"\n")
    if rest:
        lines.append(rest)
    events: list[Event] = []
    size = 0
    for number, line in enumerate(lines, 1):
        try:
            raw = json.loads(line)
        except ValueError as error:
            if number < len(lines):
                raise corrupt(number, error) from error
            break
        if isinstance(raw, dict) and raw.get("schema_version", 1) > SCHEMA_VERSION:
            raise corrupt(number, "it was written by a newer version")
        try:
            events.append(ONE_EVENT.validate_python(raw))
        except ValidationError as error:
            raise corrupt(number, error) from error
        size += len(line) + 1
    return events, size


def read_session(folder: Path) -> tuple[SessionMeta, list[Event]]:
    """Only reads, so it needs no lock: the session may be in use."""
    try:
        meta = SessionMeta.model_validate_json((folder / "meta.json").read_bytes())
        data = (folder / "events.jsonl").read_bytes()
    except (OSError, ValidationError) as error:
        raise SessionError(f"session {folder.name} cannot be read: {error}") from error
    return meta, parse_log(data, folder / "events.jsonl")[0]


def find_session(root: Path, session_id: str) -> Path:
    folder = root / session_id
    if not SESSION_ID.fullmatch(session_id) or not (folder / "meta.json").is_file():
        recent = sorted((p.parent.name for p in root.glob("*/meta.json")), reverse=True)[:5]
        known = f"the latest are {', '.join(recent)}" if recent else "there are none yet"
        raise SessionError(f"there is no session {session_id!r}; {known}")
    return folder


def to_line(value: Any) -> bytes:
    """One line of JSON without secrets. File names may hold characters that are not UTF-8."""
    text = json.dumps(redact_json(value), ensure_ascii=False)
    return text.encode(errors="replace") + b"\n"


def _lock(folder: Path) -> int:
    """The system releases the lock if the process dies."""
    handle = os.open(folder / ".lock", os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(handle)
        raise SessionError(f"session {folder.name} is in use by another process") from None
    return handle


def _write_meta(folder: Path, meta: SessionMeta) -> None:
    partial = folder / "meta.json.tmp"
    with contextlib.suppress(FileNotFoundError):
        partial.unlink()
    partial.write_text(meta.model_dump_json(indent=2) + "\n")
    partial.replace(folder / "meta.json")
