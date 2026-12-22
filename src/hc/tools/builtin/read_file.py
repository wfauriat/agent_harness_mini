from pydantic import Field

from hc.policy.paths import PathError
from hc.tools.base import Args, Effect, Tool, ToolContext, ToolOutput, error_output, text_output
from hc.tools.files import FileError, decode, load, readable_path

MAX_LINE = 2000


class ReadFileArgs(Args):
    path: str = Field(description="Path relative to the workspace root")
    offset: int = Field(1, ge=1, description="Number of the first line to return (default 1)")
    limit: int = Field(
        2000, ge=1, le=5000, description="Maximum number of lines (default 2000, at most 5000)"
    )


class ReadFile(Tool[ReadFileArgs]):
    name = "read_file"
    description = (
        "Read a text file. Each line is shown after its number and a tab. Always read a file "
        "before you edit it. For a long file, use grep first, then offset and limit."
    )
    input_model = ReadFileArgs
    effect = Effect.READ
    parallel_safe = True

    async def run(self, args: ReadFileArgs, ctx: ToolContext) -> ToolOutput:
        try:
            path = readable_path(ctx.workspace, ctx.blobs, args.path)
            data = load(ctx.workspace, path, args.path)
            text = decode(data, args.path)
        except (PathError, FileError) as error:
            return error_output(str(error))
        ctx.files.mark(path, data)
        # Not splitlines(), which also splits at form feeds and other rare characters.
        lines = text.replace("\r\n", "\n").removesuffix("\n").split("\n")
        if not text:
            return text_output("(the file is empty)")
        if args.offset > len(lines):
            return error_output(f"{args.path} has only {len(lines)} lines")

        # Stop at the budget here: a gap in the middle of a file would be easy to miss.
        budget = self.output_budget(ctx) - 200
        shown: list[str] = []
        for number, line in enumerate(lines[args.offset - 1 :][: args.limit], args.offset):
            if len(line) > MAX_LINE:
                line = f"{line[:MAX_LINE]} [... line cut, {len(line):,} characters in all]"
            row = f"{number:>6}\t{line}"
            budget -= len(row) + 1
            if budget < 0 and shown:
                break
            shown.append(row)
        last = args.offset + len(shown) - 1
        if last < len(lines):
            shown.append(
                f"[lines {args.offset} to {last} of {len(lines)}; continue with offset={last + 1}]"
            )
        return text_output("\n".join(shown))
