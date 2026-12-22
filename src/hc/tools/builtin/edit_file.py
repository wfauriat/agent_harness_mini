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
from hc.tools.files import FileError, decode, load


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
            path = confine(ctx.workspace, args.path)
            data = load(ctx.workspace, path, args.path)
            text = decode(data, args.path)
        except (PathError, FileError) as error:
            return error_output(str(error))
        if problem := ctx.files.problem(path, data):
            return error_output(f"{args.path} was not edited: {problem}")

        old, new = args.old_string, args.new_string
        if "\r\n" in text and "\n" not in text.replace("\r\n", ""):
            # read_file does not show carriage returns, so the model cannot know about them.
            old, new = (s.replace("\r\n", "\n").replace("\n", "\r\n") for s in (old, new))
        if old == new:
            return error_output("old_string and new_string are the same")
        count = text.count(old)
        if count == 0:
            return error_output(
                f"old_string was not found in {args.path}. It must match exactly, including "
                "spaces, and without line numbers. Read the file again."
            )
        if count > 1 and not args.replace_all:
            return error_output(
                f"old_string occurs {count} times in {args.path}. Include more of the lines "
                "around it, or set replace_all."
            )
        changed = text.replace(old, new)
        ctx.checkpoints.snapshot(path, data)
        path.write_bytes(changed.encode())
        ctx.files.mark(path, changed.encode())
        times = f" ({count} replacements)" if count > 1 else ""
        return text_output(
            f"Edited {args.path}{times}.", display=unified_diff(text, changed, args.path)
        )
