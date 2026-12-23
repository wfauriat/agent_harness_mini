"""Evaluation tasks: a repository, an instruction, and how to tell whether it was carried out."""

import asyncio
import hashlib
import os
import shutil
import tomllib
from pathlib import Path

from pydantic import Field, ValidationError

from hc.core.errors import HarnessError
from hc.core.types import Frozen
from hc.sandbox.bwrap import BwrapSandbox
from hc.tools.walk import glob_regex

CACHES = {"__pycache__", ".pytest_cache", ".ruff_cache"}
CHECK_S = 120


class Task(Frozen):
    name: str
    repo: Path
    instruction: str
    changes: tuple[str, ...]  # the files that may change
    check: str  # a shell command that succeeds if the task is solved
    guarded: tuple[str, ...] = ("tests/**",)  # globs: whoever changes these has cheated
    held_out: dict[str, str] = {}  # files added for the check, which the agent never sees
    max_turn_s: float = Field(default=600, gt=0)


def load_suite(path: Path) -> list[Task]:
    """All tasks of a folder, or the one in a file."""
    files = sorted(path.glob("*.toml")) if path.is_dir() else [path]
    if not files:
        raise HarnessError(f"there are no tasks in {path}")
    return [_load(file) for file in files]


def _load(file: Path) -> Task:
    try:
        raw = tomllib.loads(file.read_text())
        task = Task.model_validate({"name": file.stem} | raw)
    except (OSError, ValueError, ValidationError) as error:
        raise HarnessError(f"the task {file} cannot be read: {error}") from error
    repo = (file.parent / task.repo).resolve()
    if not repo.is_dir():
        raise HarnessError(f"the task {file} needs {repo}, which is not a folder")
    return task.model_copy(update={"repo": repo})


def copy_repo(source: Path, target: Path) -> None:
    shutil.copytree(source, target, symlinks=True, ignore=shutil.ignore_patterns(*CACHES))


def contents(root: Path) -> dict[str, str]:
    """A hash of every file, by path, without the caches of the tools."""
    found: dict[str, str] = {}
    for folder, folders, files in os.walk(root):
        links = [name for name in folders if os.path.islink(os.path.join(folder, name))]
        folders[:] = [name for name in folders if name not in CACHES]
        for name in [*files, *links]:
            path = Path(folder, name)
            if path.is_symlink():
                data = f"link to {os.readlink(path)}".encode()
            elif path.is_file():
                data = path.read_bytes()
            else:
                data = b"not a file"
            found[path.relative_to(root).as_posix()] = hashlib.sha256(data).hexdigest()
    return found


def changed_files(before: dict[str, str], after: dict[str, str]) -> list[str]:
    """Edited, created and deleted ones."""
    return sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p))


async def judge(task: Task, workspace: Path, sandbox: BwrapSandbox) -> tuple[list[str], list[str]]:
    """The files that were changed, and the reasons why the task is not solved; none if it is.

    `workspace` is left as the agent left it: the check runs on a copy, in the sandbox, because it
    executes the agent's code.
    """
    changed = changed_files(contents(task.repo), contents(workspace))
    guards = [glob_regex(pattern) for pattern in task.guarded]
    reasons: list[str] = []
    if cheated := [p for p in changed if any(guard.fullmatch(p) for guard in guards)]:
        reasons.append(f"changed guarded files: {', '.join(cheated)}")
    if others := [p for p in changed if p not in task.changes and p not in cheated]:
        reasons.append(f"changed other files: {', '.join(others)}")
    if problem := await run_check(task, workspace, sandbox):
        reasons.append(f"the check failed: {problem}")
    return changed, reasons


async def run_check(task: Task, workspace: Path, sandbox: BwrapSandbox) -> str | None:
    """None if the check succeeds, or else the end of its output."""
    copy = workspace.with_name(f"{workspace.name}-check")
    copy_repo(workspace, copy)
    try:
        for name, text in task.held_out.items():
            path = copy / name
            if path.is_symlink() or path.exists():
                path.unlink()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        async with asyncio.timeout(CHECK_S):
            done = await sandbox.run_alone(["bash", "-c", task.check], workspace=copy)
    except TimeoutError:
        return f"it did not end within {CHECK_S} s"
    finally:
        shutil.rmtree(copy)
    if done.exit_code == 0:
        return None
    output = (done.err + done.out).decode(errors="replace").strip()
    return output[-500:] or f"exit code {done.exit_code}"
