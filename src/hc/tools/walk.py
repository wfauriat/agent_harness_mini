"""Walking the workspace, and glob patterns with the same meaning in every tool."""

import os
import re
from collections.abc import Iterator
from pathlib import Path, PurePath

from hc.policy.paths import is_protected

IGNORED_DIRS = {".git", "node_modules", "__pycache__", ".venv"}


def walk_files(root: Path) -> Iterator[Path]:
    """Regular files in a stable order, without ignored or protected ones or symlinks."""
    try:
        entries = sorted(os.scandir(root.resolve()), key=lambda entry: entry.name)
    except OSError:
        return  # unreadable, or deleted meanwhile
    for entry in entries:
        if is_protected(PurePath(entry.name)):
            continue
        if entry.is_dir(follow_symlinks=False):
            if entry.name not in IGNORED_DIRS:
                yield from walk_files(Path(entry.path))
        elif entry.is_file(follow_symlinks=False):
            yield Path(entry.path)


def glob_regex(pattern: str) -> re.Pattern[str]:
    """`*` stays within a directory, `**` does not, `{a,b}` is a choice.

    A pattern without a slash matches file names at any depth.
    """
    pattern = pattern.removeprefix("./")
    if "/" not in pattern:
        pattern = f"**/{pattern}"
    out, depth = "", 0
    for token in re.findall(r"\*\*/|\*\*|\[!?[^\]/]+\]|.", pattern.lstrip("/"), re.DOTALL):
        match token:
            case "**/":
                out += "(?:.*/)?"
            case "**":
                out += ".*"
            case "*":
                out += "[^/]*"
            case "?":
                out += "[^/]"
            case "{":
                out, depth = out + "(?:", depth + 1
            case "}" if depth:
                out, depth = out + ")", depth - 1
            case "," if depth:
                out += "|"
            case _ if len(token) > 1:
                body = token[1:-1].replace("\\", "\\\\")
                out += f"[^{body[1:]}]" if body.startswith("!") else f"[{body}]"
            case _:
                out += re.escape(token)
    return re.compile(out + ")" * depth, re.DOTALL)
