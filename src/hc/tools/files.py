"""What the file tools share: reading safely, and tracking what the model has read."""

import difflib
import hashlib
from pathlib import Path

from hc.policy.paths import confine
from hc.session.blobs import BlobStore

MAX_FILE_BYTES = 10_000_000


class FileError(ValueError):
    """The message is written for the model."""


class FileTracker:
    """The version of each file the model last saw, or wrote."""

    def __init__(self) -> None:
        self.seen: dict[Path, tuple[str, float]] = {}  # content hash and mtime

    def mark(self, path: Path, data: bytes) -> None:
        self.seen[path] = (hashlib.sha256(data).hexdigest(), path.stat().st_mtime)

    def problem(self, path: Path, data: bytes) -> str | None:
        """Why the model may not write over `data`, if it may not."""
        if path not in self.seen:
            return "read the file with read_file before changing it"
        if self.seen[path][0] != hashlib.sha256(data).hexdigest():
            return "the file changed since you last read it; read it again"
        return None


def readable_path(root: Path, blobs: BlobStore, user_path: str) -> Path:
    """Like confine, but saved outputs of this session, outside the workspace, can be read too."""
    path = Path(user_path)
    if path.is_absolute() and path.parent == blobs.root and not path.is_symlink():
        return path
    return confine(root, user_path)


def load(root: Path, path: Path, name: str) -> bytes:
    if path.is_dir():
        raise FileError(f"{name} is a directory; use list_files to see what is in it")
    if not path.exists():
        raise FileError(f"{name} does not exist{_suggestion(root, path)}")
    if not path.is_file():
        raise FileError(f"{name} is not a regular file")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise FileError(f"{name} is larger than {MAX_FILE_BYTES:,} bytes; search it with grep")
    return path.read_bytes()


def decode(data: bytes, name: str) -> str:
    if b"\0" in data[:8192]:
        raise FileError(f"{name} is a binary file")
    try:
        return data.decode()
    except UnicodeDecodeError as error:
        raise FileError(f"{name} is not UTF-8 text: {error.reason} at byte {error.start}") from None


def _suggestion(root: Path, path: Path) -> str:
    from hc.tools.walk import walk_files

    files = [f.relative_to(root.resolve()).as_posix() for f in walk_files(root)]
    same_name = [f for f in files if Path(f).name == path.name]
    wanted = path.relative_to(root.resolve()).as_posix() if path.is_relative_to(root) else path.name
    near = same_name[:3] or difflib.get_close_matches(wanted, files, n=3)
    return f"; did you mean {' or '.join(near)}?" if near else ""
