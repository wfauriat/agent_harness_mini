"""Confining the paths a model supplies to the workspace."""

import contextlib
import os
from fnmatch import fnmatch
from pathlib import Path, PurePath

PROJECT_CONFIG = ".hc.toml"

# Matched against each component of the path, so at any depth.
PROTECTED = (
    ".git",
    ".env*",
    "*.pem",
    "id_rsa*",
    "id_dsa*",
    "id_ecdsa*",
    "id_ed25519*",
    PROJECT_CONFIG,  # it can hold deny rules
)
FOLDER = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC


class PathError(ValueError):
    pass


class ProtectedPathError(PathError):
    pass


def is_protected(relative: PurePath) -> bool:
    return any(fnmatch(part, pattern) for part in relative.parts for pattern in PROTECTED)


def confine(root: Path, user_path: str) -> Path:
    """The canonical path, or PathError if it leaves the workspace or is protected.

    This only checks. Open the result with `open_beneath`, which refuses a link that was
    swapped in after the check.
    """
    root = root.resolve()
    try:
        target = (root / user_path).resolve()
    except (ValueError, OSError, RuntimeError) as error:  # NUL bytes, symlink loops
        raise PathError(f"{user_path!r} is not a usable path: {error}") from error
    if not target.is_relative_to(root):
        raise PathError(f"{user_path} is outside the workspace")
    if is_protected(target.relative_to(root)):
        raise ProtectedPathError(f"{user_path} is protected")
    return target


def open_beneath(root: Path, path: Path, flags: int, *, create_folders: bool = False) -> int:
    """Open a canonical path under `root` without following any link, and return the descriptor.

    Each folder is opened relative to the one before it, so nothing can be swapped in between.
    """
    parts = path.relative_to(root).parts or (".",)
    folder = os.open(root, FOLDER)
    try:
        for name in parts[:-1]:
            if create_folders:
                with contextlib.suppress(FileExistsError):
                    os.mkdir(name, dir_fd=folder)
            inner = os.open(name, FOLDER | os.O_NOFOLLOW, dir_fd=folder)
            os.close(folder)
            folder = inner
        flags |= os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK  # a FIFO must not block
        return os.open(parts[-1], flags, 0o666, dir_fd=folder)
    finally:
        os.close(folder)
