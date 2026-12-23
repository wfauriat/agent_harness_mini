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
from hc.tools.files import FileError, decode, load, save
from hc.tools.mismatch import explain


class EditFileArgs(Args):
    path: str = Field(description="Path relative to the workspace root")
    old_string: str = Field(
        min_length=1,
        description="Exact text to replace, without line numbers. It must occur once in the file: "
        "include the lines around it if needed",
    )
    new_string: str = Field(description="Text to put in its place")
    replace_all: bool = Field(False, description="Replace every occurrence")


class EditFile(Tool[EditFileArgs]):
    name = "edit_file"
    description = (
        "Replace an exact string in a file. Read the file first. Prefer this to write_file for "
        "changing an existing file."
    )
    input_model = EditFileArgs
    effect = Effect.WRITE

    async def run(self, args: EditFileArgs, ctx: ToolContext) -> ToolOutput:
        try:
            path, before, after, count = self._edit(args, ctx)
            ctx.checkpoints.snapshot(path, before)
            save(ctx.workspace, path, after, args.path, new=False)
        except (PathError, FileError) as error:
            return error_output(str(error))
        ctx.files.mark(path, after)
        times = f" ({count} replacements)" if count > 1 else ""
        diff = unified_diff(before.decode(), after.decode(), args.path)
        return text_output(f"Edited {args.path}{times}.", display=diff)

    def problem(self, args: EditFileArgs, ctx: ToolContext) -> str | None:
        try:
            self._edit(args, ctx)
        except (PathError, FileError) as error:
            return str(error)
        return None

    def preview(self, args: EditFileArgs, ctx: ToolContext) -> str:
        try:
            _, before, after, _ = self._edit(args, ctx)
        except (PathError, FileError) as error:  # an earlier call of the round may change that
            wanted = unified_diff(args.old_string, args.new_string, args.path)
            return f"[As the file is now, this fails: {error}]\n{wanted}"
        return unified_diff(before.decode(), after.decode(), args.path)

    def _edit(self, args: EditFileArgs, ctx: ToolContext) -> tuple[Path, bytes, bytes, int]:
        """The file, its content before and after, and the number of replacements."""
        path = confine(ctx.workspace, args.path)
        data = load(ctx.workspace, path, args.path)
        text = decode(data, args.path)
        if problem := ctx.files.problem(path, data):
            raise FileError(f"{args.path} was not edited: {problem}")

        old, new = args.old_string, args.new_string
        crlf = "\r\n" in text and "\n" not in text.replace("\r\n", "")
        if crlf:
            # read_file does not show carriage returns, so the model cannot know about them.
            old, new = (s.replace("\r\n", "\n").replace("\n", "\r\n") for s in (old, new))
        if old == new:
            raise FileError("old_string and new_string are the same")
        count = text.count(old)
        if count == 0:
            reason = explain(text.replace("\r\n", "\n") if crlf else text, args.old_string)
            reason = reason or (
                "It must match exactly, including spaces, and without line numbers. Read the file "
                "again."
            )
            raise FileError(f"old_string was not found in {args.path}. {reason}")
        if count > 1 and not args.replace_all:
            raise FileError(
                f"old_string occurs {count} times in {args.path}. Include more of the lines "
                "around it, or set replace_all."
            )
        return path, data, text.replace(old, new).encode(), count
