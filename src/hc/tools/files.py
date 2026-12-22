"""What the file tools share: reading safely, and tracking what the model has read."""

import difflib
import hashlib
import os
import stat
from collections.abc import Iterable
from pathlib import Path

from hc.core.log import live_events
from hc.core.types import Compaction, Event, ToolRound
from hc.policy.paths import confine, open_beneath
from hc.session.blobs import BlobStore

MAX_FILE_BYTES = 10_000_000


class FileError(ValueError):
    """The message is written for the model."""


class MissingFile(FileError):
    pass


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FileTracker:
    """The version of each file the model last saw, or wrote."""

    def __init__(self) -> None:
        self.seen: dict[Path, tuple[str, float]] = {}  # content hash and mtime
        self._new: dict[str, str] = {}

    def mark(self, path: Path, data: bytes) -> None:
        self.seen[path] = (digest(data), path.lstat().st_mtime)
        self._new[str(path)] = digest(data)

    def take_new(self) -> dict[str, str]:
        """The hashes noted since the last call, for the event log."""
        new, self._new = self._new, {}
        return new

    def recall(self, events: Iterable[Event]) -> None:
        """Rebuild from the log. After a compaction the model no longer has the contents, so it
        must read a file again before it may change it."""
        seen: dict[str, str] = {}
        for event in live_events(events):
            if isinstance(event, ToolRound):
                seen |= event.files_seen
            elif isinstance(event, Compaction):
                seen = {}
        self.seen = {Path(path): (known, 0.0) for path, known in seen.items()}
        self._new = {}

    def changed(self, root: Path) -> list[str]:
        """Files in the workspace that are no longer as the model last saw them."""
        found: list[str] = []
        for path, (known, mtime) in self.seen.items():
            if not path.is_relative_to(root):
                continue
            name = path.relative_to(root).as_posix()
            try:
                now = path.lstat().st_mtime
                if now == mtime:
                    continue
                if digest(load(root, path, name)) == known:
                    self.seen[path] = (known, now)
                    continue
            except (OSError, FileError):
                name += " (deleted)" if not path.exists() else ""
            found.append(name)
        return sorted(found)

    def problem(self, path: Path, data: bytes) -> str | None:
        """Why the model may not write over `data`, if it may not."""
        if path not in self.seen:
            return "read the file with read_file before changing it"
        if self.seen[path][0] != digest(data):
            return "the file changed since you last read it; read it again"
        return None


def readable_path(root: Path, blobs: BlobStore, user_path: str) -> Path:
    """Like confine, but saved outputs of this session, outside the workspace, can be read too."""
    path = Path(user_path)
    if path.is_absolute() and path.parent == blobs.root and not path.is_symlink():
        return path
    return confine(root, user_path)


def load(root: Path, path: Path, name: str) -> bytes:
    """The content of a path that `readable_path` or `confine` returned."""
    root = root.resolve()
    if not path.is_relative_to(root):  # a saved output
        root = path.parent
    try:
        descriptor = open_beneath(root, path, os.O_RDONLY)
    except (FileNotFoundError, NotADirectoryError):
        raise MissingFile(f"{name} does not exist{_suggestion(root, path)}") from None
    except OSError as error:
        raise FileError(f"{name} cannot be opened: {error.strerror}") from None
    if problem := _unreadable(os.fstat(descriptor)):
        os.close(descriptor)
        raise FileError(f"{name} is {problem}")
    with open(descriptor, "rb") as file:
        return file.read()


def _unreadable(info: os.stat_result) -> str | None:
    if stat.S_ISDIR(info.st_mode):
        return "a directory; use list_files to see what is in it"
    if not stat.S_ISREG(info.st_mode):
        return "not a regular file"
    if info.st_size > MAX_FILE_BYTES:
        return f"larger than {MAX_FILE_BYTES:,} bytes; search it with grep"
    return None


def save(root: Path, path: Path, data: bytes, name: str, *, new: bool) -> None:
    """Write a path that `confine` returned. A new file must not exist by now."""
    flags = os.O_WRONLY | (os.O_CREAT | os.O_EXCL if new else os.O_TRUNC)
    try:
        descriptor = open_beneath(root.resolve(), path, flags, create_folders=new)
    except OSError as error:
        raise FileError(f"{name} cannot be written: {error.strerror}") from None
    with open(descriptor, "wb") as file:
        file.write(data)


def decode(data: bytes, name: str) -> str:
    if b"\0" in data[:8192]:
        raise FileError(f"{name} is a binary file")
    try:
        return data.decode()
    except UnicodeDecodeError as error:
        raise FileError(f"{name} is not UTF-8 text: {error.reason} at byte {error.start}") from None


def _suggestion(root: Path, path: Path) -> str:
    from hc.tools.walk import walk_files

    files = [f.relative_to(root).as_posix() for f in walk_files(root)]
    same_name = [f for f in files if Path(f).name == path.name]
    wanted = path.relative_to(root).as_posix()
    near = same_name[:3] or difflib.get_close_matches(wanted, files, n=3)
    return f"; did you mean {' or '.join(near)}?" if near else ""
