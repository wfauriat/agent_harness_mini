import asyncio

from pydantic import Field

from hc.policy.paths import PathError, confine
from hc.tools.base import Args, Effect, Tool, ToolContext, ToolOutput, error_output, text_output
from hc.tools.walk import glob_regex, walk_files

MAX_ENTRIES = 200


class ListFilesArgs(Args):
    pattern: str = Field(
        "**", description="Glob on the path, such as *.py (any folder) or src/**/*.py"
    )
    path: str = Field(".", description="Folder to look in, relative to the workspace root")


class ListFiles(Tool[ListFilesArgs]):
    name = "list_files"
    description = (
        "List files by name, most recently changed first. Use it to find files or to see what a "
        "project contains. To search inside files, use grep."
    )
    input_model = ListFilesArgs
    effect = Effect.READ
    parallel_safe = True

    async def run(self, args: ListFilesArgs, ctx: ToolContext) -> ToolOutput:
        try:
            folder = confine(ctx.workspace, args.path)
        except PathError as error:
            return error_output(str(error))
        if not folder.is_dir():
            return error_output(f"{args.path} is not a folder")
        root = ctx.workspace.resolve()

        def find() -> list[str]:
            regex = glob_regex(args.pattern)
            # The pattern may be meant relative to the folder or to the workspace.
            found = [
                p
                for p in walk_files(root, folder)
                if regex.fullmatch(p.relative_to(folder).as_posix())
                or regex.fullmatch(p.relative_to(root).as_posix())
            ]
            found.sort(key=lambda p: p.lstat().st_mtime, reverse=True)
            return [p.relative_to(root).as_posix() for p in found]

        names = await asyncio.to_thread(find)
        if not names:
            return text_output("No files match.")
        shown = names[:MAX_ENTRIES]
        if len(names) > len(shown):
            shown.append(f"[{len(names) - len(shown):,} more; use a narrower pattern]")
        return text_output("\n".join(shown))
