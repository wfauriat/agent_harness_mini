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
from hc.tools.files import FileError, load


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
        try:
            path = confine(ctx.workspace, args.path)
            before = load(ctx.workspace, path, args.path) if path.exists() else None
        except (PathError, FileError) as error:
            return error_output(str(error))
        if before is not None and (problem := ctx.files.problem(path, before)):
            return error_output(f"{args.path} was not written: {problem}")
        data = args.content.encode()
        ctx.checkpoints.snapshot(path, before)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        ctx.files.mark(path, data)
        verb = "Created" if before is None else "Replaced"
        old = (before or b"").decode(errors="replace")
        return text_output(
            f"{verb} {args.path} ({len(args.content.splitlines())} lines).",
            display=unified_diff(old, args.content, args.path),
        )
