"""What the model is told about its environment, once, before the first request."""

import asyncio
import platform
from datetime import date
from itertools import islice
from pathlib import Path, PurePath

from hc.core.types import Frozen
from hc.policy.approval import visible
from hc.policy.paths import PathError, confine, is_protected
from hc.policy.permissions import Mode
from hc.sandbox.base import Sandbox
from hc.tools.files import FileError, decode, load
from hc.tools.walk import IGNORED_DIRS, walk_files

INSTRUCTIONS = "AGENTS.md"
MAX_CHANGED = 20
MAX_LAYOUT = 40
MAX_COUNT = 1000  # files counted in a folder
MAX_NAME = 120
TIMEOUT_S = 5.0

# Files that reveal a toolchain, and programs whose absence is worth knowing.
TOOLCHAINS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "python": (
        ("pyproject.toml", "setup.py", "requirements.txt"),
        ("python", "python3", "pytest", "ruff"),
    ),
    "node": (("package.json",), ("node", "npm")),
    "rust": (("Cargo.toml",), ("cargo",)),
    "go": (("go.mod",), ("go",)),
    "make": (("Makefile",), ("make",)),
}


MODES = {
    Mode.PLAN: "read-only; describe changes instead of making them",
    Mode.DEFAULT: "the user approves each edit and most commands",
    Mode.ACCEPT_EDITS: "edits are allowed; the user approves most commands",
    Mode.AUTONOMOUS: "edits and routine commands are allowed; nobody can approve anything else",
}


class EnvFacts(Frozen):
    folder: str
    platform: str
    today: date
    branch: str | None  # None outside a git repository
    changed: tuple[str, ...]
    layout: tuple[str, ...]  # top-level entries, folders with a number of files
    toolchains: tuple[str, ...]
    instructions: str | None  # of the project


async def gather_facts(workspace: Path, sandbox: Sandbox) -> EnvFacts:
    root = workspace.resolve()
    (branch, changed), layout, toolchains = await asyncio.gather(
        _git(root, sandbox), asyncio.to_thread(_layout, root), _toolchains(root, sandbox)
    )
    return EnvFacts(
        folder=str(root),
        platform=f"{platform.system()} {platform.machine()}, bash",
        today=date.today(),
        branch=branch,
        changed=changed,
        layout=layout,
        toolchains=toolchains,
        instructions=_instructions(root),
    )


def environment_preamble(facts: EnvFacts, mode: Mode, max_instructions: int = 8000) -> str:
    """Bounded, whatever the size of the project."""
    if facts.branch is None:
        git = "not a repository"
    else:
        git = f"branch {_name(facts.branch)}, {len(facts.changed)} uncommitted changes"
    lines = [
        "<environment>",
        f"Working directory: {_name(facts.folder)}",
        f"Platform: {facts.platform}",
        f"Date: {facts.today.isoformat()}",
        f"Git: {git}",
        *_listed(facts.changed, MAX_CHANGED),
        "Files:",
        *_listed(facts.layout, MAX_LAYOUT),
        f"Tools: {'; '.join(facts.toolchains) or 'no known project type'}",
        f"Permissions: {mode} mode: {MODES[mode]}",
        "</environment>",
    ]
    if text := facts.instructions:
        if len(text) > max_instructions:
            text = f"{text[:max_instructions]}\n[... cut; the rest is in {INSTRUCTIONS}]"
        lines += [f'<project-instructions source="{INSTRUCTIONS}">', text.strip()]
        lines += ["</project-instructions>"]
    return "\n".join(lines)


def _listed(names: tuple[str, ...], limit: int) -> list[str]:
    more = [f"  ... and {len(names) - limit:,} more"] if len(names) > limit else []
    return [f"  {_name(name)}" for name in names[:limit]] + more


def _name(name: str) -> str:
    """On one line and without tags: a file name could otherwise pass for a message."""
    name = visible(name).replace("\n", "\\n").replace("\t", "\\t").replace("<", "\\x3c")
    return name if len(name) <= MAX_NAME else name[:MAX_NAME] + "..."


async def _output(argv: list[str], root: Path, sandbox: Sandbox) -> str | None:
    """In the sandbox, because a repository's own settings can make git run a program."""
    try:
        async with asyncio.timeout(TIMEOUT_S):
            done = await sandbox.run_alone(argv, workspace=root)
    except (OSError, TimeoutError):
        return None
    return None if done.exit_code else done.out.decode(errors="replace")


async def _git(root: Path, sandbox: Sandbox) -> tuple[str | None, tuple[str, ...]]:
    command = ["git", "--no-optional-locks", "-c", "core.fsmonitor=false", "status"]
    output = await _output([*command, "--porcelain", "--branch", "-z"], root, sandbox)
    if output is None:
        return None, ()
    first, *entries = output.split("\0")
    branch = first.removeprefix("## ").removeprefix("No commits yet on ").partition("...")[0]
    changed: list[str] = []
    fields = iter(entries)
    for entry in fields:
        if len(entry) < 4:
            continue
        if entry[0] in "RC":  # a renamed file is followed by its old name
            next(fields, None)
        if not is_protected(PurePath(entry[3:])):
            changed.append(f"{entry[:2].strip()} {entry[3:]}")
    return branch, tuple(changed)


def _layout(root: Path) -> tuple[str, ...]:
    entries = [
        entry
        for entry in sorted(root.iterdir(), key=lambda e: (not e.is_dir(), e.name))
        if entry.name not in IGNORED_DIRS and not is_protected(PurePath(entry.name))
    ]
    found: list[str] = []
    for number, entry in enumerate(entries):
        if not entry.is_dir():
            found.append(entry.name)
        elif entry.is_symlink() or number >= MAX_LAYOUT:
            found.append(f"{entry.name}/")
        else:
            count = sum(1 for _ in islice(walk_files(root, entry), MAX_COUNT + 1))
            size = f"more than {MAX_COUNT}" if count > MAX_COUNT else count
            found.append(f"{entry.name}/ ({size} file{'' if count == 1 else 's'})")
    return tuple(found)


async def _toolchains(root: Path, sandbox: Sandbox) -> tuple[str, ...]:
    signs = {
        name: [sign for sign in files if (root / sign).is_file()]
        for name, (files, _) in TOOLCHAINS.items()
    }
    programs = [p for name, found in signs.items() if found for p in TOOLCHAINS[name][1]]
    if not programs:
        return ()
    script = 'for p; do command -v "$p" >/dev/null && echo "$p"; done; true'
    output = await _output(["bash", "-c", script, "bash", *programs], root, sandbox)
    present = set((output or "").split())
    described: list[str] = []
    for name, found in signs.items():
        if not found:
            continue
        has = [p for p in TOOLCHAINS[name][1] if p in present]
        lacks = [p for p in TOOLCHAINS[name][1] if p not in present]
        text = f"{name} ({', '.join(found)})"
        if output is not None:
            text += f", available: {', '.join(has) or 'nothing'}"
            text += f", not installed: {', '.join(lacks)}" if lacks else ""
        described.append(text)
    return tuple(described)


def _instructions(root: Path) -> str | None:
    try:
        path = confine(root, INSTRUCTIONS)
        return decode(load(root, path, INSTRUCTIONS), INSTRUCTIONS)
    except (PathError, FileError):
        return None
