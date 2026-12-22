import re

from pydantic import Field

from hc.sandbox.base import ExecResult
from hc.tools.base import Args, Effect, Tool, ToolContext, ToolOutput, error_output, text_output

MAX_TIMEOUT_S = 600.0

# Signs that a failed command wanted a person at the keyboard.
READS_INPUT = re.compile(r"(?:^|[;&|(]|\bdo|\bthen)\s*(?:read|select)\b", re.MULTILINE)
INPUT_ERRORS = re.compile(
    r"EOFError|EOF when reading|end of file on standard input|not a (?:tty|terminal)"
    r"|terminal is required|no tty present|Inappropriate ioctl|could not read (?:User|Pass)",
    re.IGNORECASE,
)
NO_INPUT = (
    "[The command asked for input, but nobody is at the keyboard. Pass the answer as an argument, "
    "pipe it in, or use a non-interactive flag such as --yes.]"
)


class BashArgs(Args):
    command: str = Field(description="The command to run")
    timeout_s: float = Field(
        120,
        gt=0,
        le=MAX_TIMEOUT_S,
        description="Seconds before it is killed (default 120, at most 600)",
    )
    background: bool = Field(
        False, description="Return at once; for servers and watchers. Read with bash_output"
    )


class Bash(Tool[BashArgs]):
    name = "bash"
    description = (
        "Run a shell command, for example to run tests. The working directory and variables carry "
        "over between calls. There is no keyboard input. To read, search or edit files, use the "
        "other tools instead."
    )
    input_model = BashArgs
    effect = Effect.EXECUTE
    timeout_s = MAX_TIMEOUT_S + 30  # the command's own timeout comes first

    async def run(self, args: BashArgs, ctx: ToolContext) -> ToolOutput:
        cwd = ctx.workspace.resolve()
        if args.background:
            handle = await ctx.sandbox.start_background(args.command, cwd=cwd)
            return text_output(
                f"Started in the background with handle {handle}. Read its output with "
                f"bash_output; stop it with `kill -- -{handle}`."
            )
        result = await ctx.sandbox.exec(args.command, cwd=cwd, timeout_s=args.timeout_s)
        return _report(args, result)


def _report(args: BashArgs, result: ExecResult) -> ToolOutput:
    lines = [result.output.rstrip("\n")] if result.output.strip() else []
    failed = result.exit_code != 0
    if result.timed_out:
        lines.append(f"[Killed: still running after {args.timeout_s:g} s.]")
    elif failed:
        lines.append(f"[Exit code {result.exit_code}.]")
        if INPUT_ERRORS.search(result.output) or READS_INPUT.search(args.command):
            lines.append(NO_INPUT)
    if result.state_lost:
        lines.append(
            "[The shell was restarted in the workspace root; its directory and variables are lost.]"
        )
    text = "\n".join(lines) or "(no output)"
    return error_output(text) if failed else text_output(text)


class BashOutputArgs(Args):
    handle: str = Field(description="The handle that bash returned")


class BashOutput(Tool[BashOutputArgs]):
    name = "bash_output"
    description = "Read the new output of a background command started with bash."
    input_model = BashOutputArgs
    effect = Effect.READ

    async def run(self, args: BashOutputArgs, ctx: ToolContext) -> ToolOutput:
        result = await ctx.sandbox.read_background(args.handle)
        state = "Still running" if result.exit_code is None else f"Ended: code {result.exit_code}"
        return text_output(f"{result.output.rstrip() or '(no new output)'}\n[{state}.]")
