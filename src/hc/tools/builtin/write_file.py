from pathlib import Path

from pydantic import Field

from hc.policy.paths import PathError, confine
from hc.tools.base import (
    Args,
    Effect,
    Tool,
    ToolContext,
    ToolOutput,
    error_output,
    text_output,
    unified_diff,
)
from hc.tools.files import FileError, MissingFile, load, save


class WriteFileArgs(Args):
    path: str = Field(description="Path relative to the workspace root")
    content: str = Field(description="The whole content of the file")


class WriteFile(Tool[WriteFileArgs]):
    name = "write_file"
    description = (
        "Create a file, or replace the whole content of one you have read. To change part of a "
        "file, use edit_file."
    )
    input_model = WriteFileArgs
    effect = Effect.WRITE

    async def run(self, args: WriteFileArgs, ctx: ToolContext) -> ToolOutput:
        data = args.content.encode()
        try:
            path, before = self._current(args, ctx)
            ctx.checkpoints.snapshot(path, before)
            save(ctx.workspace, path, data, args.path, new=before is None)
        except (PathError, FileError) as error:
            return error_output(str(error))
        ctx.files.mark(path, data)
        verb = "Created" if before is None else "Replaced"
        return text_output(
            f"{verb} {args.path} ({len(args.content.splitlines())} lines).",
            display=self._diff(args, before),
        )

    def problem(self, args: WriteFileArgs, ctx: ToolContext) -> str | None:
        try:
            self._current(args, ctx)
        except (PathError, FileError) as error:
            return str(error)
        return None

    def preview(self, args: WriteFileArgs, ctx: ToolContext) -> str:
        try:
            _, before = self._current(args, ctx)
        except (PathError, FileError) as error:
            return f"[As things are now, this fails: {error}]\n{args.content}"
        return self._diff(args, before)

    @staticmethod
    def _current(args: WriteFileArgs, ctx: ToolContext) -> tuple[Path, bytes | None]:
        """The path and what it holds now; None if there is no such file."""
        path = confine(ctx.workspace, args.path)
        try:
            before = load(ctx.workspace, path, args.path)
        except MissingFile:
            return path, None
        if problem := ctx.files.problem(path, before):
            raise FileError(f"{args.path} was not written: {problem}")
        return path, before

    @staticmethod
    def _diff(args: WriteFileArgs, before: bytes | None) -> str:
        return unified_diff((before or b"").decode(errors="replace"), args.content, args.path)
