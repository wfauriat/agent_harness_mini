"""Walking the workspace, and glob patterns with the same meaning in every tool."""

import os
import re
from collections.abc import Iterator
from pathlib import Path, PurePath

from hc.policy.paths import FOLDER, is_protected, open_beneath

IGNORED_DIRS = {".git", "node_modules", "__pycache__", ".venv"}


def walk_files(root: Path, start: Path | None = None) -> Iterator[Path]:
    """Regular files under `start`, which `confine` returned, or under the whole workspace.

    In a stable order, without ignored or protected files, and without following links.
    """
    root = root.resolve()
    start = start or root
    try:
        folder = open_beneath(root, start, FOLDER)
    except OSError:
        return  # unreadable, or deleted meanwhile
    yield from _walk(folder, start)


def _walk(folder: int, path: Path) -> Iterator[Path]:
    try:
        with os.scandir(folder) as listing:
            entries = sorted(listing, key=lambda entry: entry.name)
        for entry in entries:
            if is_protected(PurePath(entry.name)):
                continue
            if entry.is_dir(follow_symlinks=False):
                if entry.name in IGNORED_DIRS:
                    continue
                try:
                    inner = os.open(entry.name, FOLDER | os.O_NOFOLLOW, dir_fd=folder)
                except OSError:
                    continue
                yield from _walk(inner, path / entry.name)
            elif entry.is_file(follow_symlinks=False):
                yield path / entry.name
    finally:
        os.close(folder)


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
