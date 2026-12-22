"""Telling the model at once which problems its edit introduced."""

import asyncio
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from hc.core.types import Frozen
from hc.policy.paths import PathError, confine
from hc.tools.base import Effect, Tool, ToolContext, ToolOutput, text_part
from hc.tools.files import FileError, load

MAX_REPORTED = 20
MAX_MESSAGE = 300


class Problem(Frozen):
    line: int
    code: str
    message: str

    @property
    def key(self) -> tuple[str, str]:
        """Without line numbers, which an edit shifts; some messages mention one too."""
        return self.code, re.sub(r"\bline \d+", "line", self.message)


async def ruff(name: str, content: bytes, ctx: ToolContext) -> list[Problem] | None:
    """The problems in a Python file with this content; None if ruff cannot tell."""
    argv = ["ruff", "check", "--output-format=json", "--no-cache", "--force-exclude"]
    argv += [f"--stdin-filename={name}", "-"]
    try:
        done = await ctx.sandbox.run_alone(argv, workspace=ctx.workspace.resolve(), stdin=content)
        return [
            Problem(
                line=(found.get("location") or {}).get("row", 0),
                code=found.get("code") or "syntax-error",
                message=" ".join(found["message"].split())[:MAX_MESSAGE],
            )
            for found in json.loads(done.out)
        ]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None  # not installed, or a configuration that it rejects


class LintFeedback:
    """A pair of hooks. Comparing the file before and after the edit leaves out every problem
    that was there already, whoever made it."""

    def __init__(self) -> None:
        self._before: dict[Path, bytes | None] = {}

    async def before(self, tool: Tool[Any], args: BaseModel, ctx: ToolContext) -> None:
        if path := _python_file(tool, args, ctx):
            self._before[path] = _content(path, ctx)

    async def after(
        self, tool: Tool[Any], args: BaseModel, out: ToolOutput, ctx: ToolContext
    ) -> ToolOutput | None:
        path = _python_file(tool, args, ctx)
        if path is None:
            return None
        before, after = self._before.pop(path, None), _content(path, ctx)
        if out.is_error or after is None:
            return None
        name = path.relative_to(ctx.workspace.resolve()).as_posix()
        old, new = await asyncio.gather(ruff(name, before or b"", ctx), ruff(name, after, ctx))
        if old is None or new is None:
            return None
        known = Counter(problem.key for problem in old)
        added: list[Problem] = []
        for problem in new:
            if known[problem.key]:
                known[problem.key] -= 1
            else:
                added.append(problem)
        if not added:
            return None
        lines = [f"{name}:{p.line}: {p.code} {p.message}" for p in added[:MAX_REPORTED]]
        if len(added) > MAX_REPORTED:
            lines.append(f"... and {len(added) - MAX_REPORTED} more")
        text = "\n".join(["\nThis edit introduced new problems:", *lines])
        return out.model_copy(update={"content": (*out.content, text_part(text))})


def _python_file(tool: Tool[Any], args: BaseModel, ctx: ToolContext) -> Path | None:
    name = getattr(args, "path", None)
    if not tool.effect & Effect.WRITE or not isinstance(name, str):
        return None
    try:
        path = confine(ctx.workspace, name)
    except PathError:
        return None
    return path if path.suffix in (".py", ".pyi") else None


def _content(path: Path, ctx: ToolContext) -> bytes | None:
    try:
        return load(ctx.workspace, path, path.name)
    except FileError:
        return None
