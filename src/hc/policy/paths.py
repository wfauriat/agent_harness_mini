"""Confining the paths a model supplies to the workspace."""

from fnmatch import fnmatch
from pathlib import Path, PurePath

# Matched against each component of the path, so at any depth.
PROTECTED = (".git", ".env*", "*.pem", "id_rsa*", "id_dsa*", "id_ecdsa*", "id_ed25519*")


class PathError(ValueError):
    pass


def is_protected(relative: PurePath) -> bool:
    return any(fnmatch(part, pattern) for part in relative.parts for pattern in PROTECTED)


def confine(root: Path, user_path: str) -> Path:
    """The canonical path, or PathError if it leaves the workspace or is protected.

    This checks a path; the caller opens it a moment later. A symlink swapped in between is
    not caught here (DECISIONS.md, M3, known risks).
    """
    root = root.resolve()
    try:
        target = (root / user_path).resolve()
    except (ValueError, OSError, RuntimeError) as error:  # NUL bytes, symlink loops
        raise PathError(f"{user_path!r} is not a usable path: {error}") from error
    if not target.is_relative_to(root):
        raise PathError(f"{user_path} is outside the workspace")
    if is_protected(target.relative_to(root)):
        raise PathError(f"{user_path} is protected")
    return target
