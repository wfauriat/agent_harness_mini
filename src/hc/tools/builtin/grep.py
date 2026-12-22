import asyncio
import contextlib
import shutil
import sys
from pathlib import Path
from typing import Literal

from pydantic import Field

from hc.policy.paths import PROTECTED, PathError
from hc.tools.base import Args, Effect, Tool, ToolContext, ToolOutput, error_output, text_output
from hc.tools.files import readable_path
from hc.tools.walk import IGNORED_DIRS

Mode = Literal["files", "lines", "count"]


class GrepArgs(Args):
    pattern: str = Field(description="Regular expression")
    path: str = Field(".", description="File or folder, relative to the workspace root")
    glob: str | None = Field(None, description="Only search files that match, such as *.py")
    output: Mode = Field(
        "files",
        description="files (default): matching paths. lines: matching lines with numbers. "
        "count: number of matching lines per file",
    )
    ignore_case: bool = Field(False, description="Ignore upper and lower case (default false)")


class Grep(Tool[GrepArgs]):
    name = "grep"
    description = (
        "Search inside files with a regular expression. Use it to find where something is defined "
        'or used before reading files. Returns file paths; use output="lines" to see the lines. '
        "To find files by name, use list_files."
    )
    input_model = GrepArgs
    effect = Effect.READ
    parallel_safe = True
    timeout_s = 30.0

    async def run(self, args: GrepArgs, ctx: ToolContext) -> ToolOutput:
        root = ctx.workspace.resolve()
        try:
            path = readable_path(root, ctx.blobs, args.path)
        except PathError as error:
            return error_output(str(error))
        if not path.exists():
            return error_output(f"{args.path} does not exist")
        inside = path.is_relative_to(root)
        target = path.relative_to(root) if inside else path
        rg = shutil.which("rg")
        if rg and inside:
            # Confined, because rg could follow a link that was swapped in while it searched.
            argv = ctx.sandbox.one_off(_ripgrep(rg, args, target), workspace=root)
        else:
            argv = _fallback(args, target)
        process = await asyncio.create_subprocess_exec(
            *argv,
            cwd=root,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out, err = await process.communicate()
        finally:
            if process.returncode is None:  # timed out or interrupted
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
                await process.wait()
        if process.returncode == 1 and not err:
            hint = "" if args.ignore_case else " Try ignore_case, or a shorter pattern."
            return text_output(f"No matches.{hint}")
        if not out and process.returncode:
            return error_output(f"grep failed: {err.decode(errors='replace').strip()}")
        lines = out.decode(errors="replace").rstrip("\n").split("\n")
        return text_output("\n".join(line.removeprefix("./") for line in lines))


def _ripgrep(rg: str, args: GrepArgs, target: Path) -> list[str]:
    """Without .gitignore rules, so that results do not depend on whether rg is installed."""
    mode = {
        "files": ["--files-with-matches"],
        "lines": ["--line-number", "--no-heading", "--with-filename", "--max-columns=500"],
        "count": ["--count", "--with-filename"],
    }[args.output]
    argv = [rg, "--no-config", "--color=never", "--hidden", "--no-ignore", "--sort=path", *mode]
    if args.ignore_case:
        argv.append("--ignore-case")
    if args.glob:
        argv.append(f"--glob={args.glob.removeprefix('./')}")
    argv += [f"--glob=!{name}" for name in (*sorted(IGNORED_DIRS), *PROTECTED)]
    return [*argv, "--regexp", args.pattern, "--", str(target)]


def _fallback(args: GrepArgs, target: Path) -> list[str]:
    argv = [sys.executable, "-I", "-m", "hc.tools.pygrep", f"--mode={args.output}"]
    if args.ignore_case:
        argv.append("--ignore-case")
    if args.glob:
        argv.append(f"--glob={args.glob}")
    return [*argv, "--", args.pattern, str(target)]
