"""The persistent shell protocol, shared by the sandboxes.

Each command is written to the standard input of one long-lived bash, followed by a line that
prints a random sentinel and the exit code. Output is read until the sentinel appears.
"""

import asyncio
import contextlib
import os
import re
import shlex
import signal
from collections.abc import Callable, Mapping, Sequence
from fnmatch import fnmatch
from pathlib import Path
from uuid import uuid4

from hc.sandbox.base import ExecResult, SandboxError

BASH = ("bash", "--noprofile", "--norc")
KEEP_BYTES = 5_000_000  # kept from each end of an output, to bound memory
BACKGROUND_READ_S = 10.0
SECRET_NAMES = ("*KEY*", "*TOKEN*", "*SECRET*", "*PASSWORD*", "*CREDENTIAL*", "ANTHROPIC_*")
NON_INTERACTIVE = {
    "PAGER": "cat",
    "GIT_PAGER": "cat",
    "GIT_EDITOR": "true",
    "EDITOR": "true",
    "CI": "1",
    "DEBIAN_FRONTEND": "noninteractive",
    "TERM": "dumb",
    "NO_COLOR": "1",
}
ESCAPES = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")


def shell_environment(source: Mapping[str, str]) -> dict[str, str]:
    """The environment without secrets, set up so that programs do not wait for a person."""
    kept = {
        name: value
        for name, value in source.items()
        if name != "BASH_ENV" and not any(fnmatch(name.upper(), p) for p in SECRET_NAMES)
    }
    return kept | NON_INTERACTIVE


def clean(output: bytes) -> str:
    text = ESCAPES.sub("", output.decode(errors="replace")).replace("\r\n", "\n")
    if "\r" not in text:
        return text
    # A progress bar rewrites its line; keep what a person would see at the end.
    return "\n".join(line.rstrip("\r").rpartition("\r")[2] for line in text.split("\n"))


class _Capture:
    """Keeps the head and the tail of a stream."""

    def __init__(self) -> None:
        self.head = bytearray()
        self.tail = bytearray()
        self.dropped = 0

    def add(self, data: bytes | bytearray) -> None:
        room = KEEP_BYTES - len(self.head)
        self.head += data[:room]
        self.tail += data[room:]
        if len(self.tail) > 2 * KEEP_BYTES:
            self._trim()

    def _trim(self) -> None:
        excess = max(0, len(self.tail) - KEEP_BYTES)
        del self.tail[:excess]
        self.dropped += excess

    def text(self) -> str:
        self._trim()
        gap = f"\n[... {self.dropped:,} bytes were not kept ...]\n" if self.dropped else ""
        return clean(bytes(self.head) + gap.encode() + bytes(self.tail))


class PersistentShell:
    """One bash process, restarted when a command ends or outlives it."""

    def __init__(
        self,
        argv: Callable[[Path], Sequence[str]],
        env: Mapping[str, str],
        scratch: str,
        *,
        own_pids: bool = False,
    ) -> None:
        self.argv = argv  # called with the starting directory each time a shell starts
        self.env = env
        self.scratch = scratch  # a directory, as seen by the shell, for background output
        self.own_pids = own_pids  # the shell has a process namespace, which dies with it
        self.directory: Path | None = None  # after the last command
        self._process: asyncio.subprocess.Process | None = None
        self._output: asyncio.StreamReader | None = None
        self._output_pipe: asyncio.ReadTransport | None = None
        self._lock = asyncio.Lock()
        self._read_up_to: dict[str, int] = {}  # by background handle

    async def exec(self, command: str, *, cwd: Path, timeout_s: float) -> ExecResult:
        async with self._lock:
            process = self._process or await self._start(cwd)
            capture = _Capture()
            deadline = asyncio.timeout(timeout_s)
            try:
                async with deadline:
                    code = await self._run(process, command, capture)
            except TimeoutError:
                if not deadline.expired():
                    raise
                await self._stop()
                return self._result(None, capture, timed_out=True, state_lost=True)
            except BaseException:  # an interruption must not leave the command running
                await self._stop()
                raise
            if code is None:  # the command ended the shell itself, for example with `exit`
                code = await process.wait()
                await self._stop()
                return self._result(code, capture, state_lost=True)
            return self._result(code, capture)

    @staticmethod
    def _result(code: int | None, capture: _Capture, **flags: bool) -> ExecResult:
        return ExecResult(
            exit_code=code, output=capture.text(), truncated=capture.dropped > 0, **flags
        )

    async def _start(self, cwd: Path) -> asyncio.subprocess.Process:
        # Our own pipe: with asyncio's, wait() blocks until every holder of the pipe is gone and
        # all output is read, which may never happen after a timeout.
        read_end, write_end = os.pipe()
        try:
            self._process = await asyncio.create_subprocess_exec(
                *self.argv(cwd),
                cwd=cwd,
                env=dict(self.env),
                stdin=asyncio.subprocess.PIPE,
                stdout=write_end,
                stderr=write_end,
                start_new_session=True,
            )
        except BaseException:
            os.close(read_end)
            raise
        finally:
            os.close(write_end)
        reader = self._output = asyncio.StreamReader()
        self._output_pipe, _ = await asyncio.get_running_loop().connect_read_pipe(
            lambda: asyncio.StreamReaderProtocol(reader), open(read_end, "rb", buffering=0)
        )
        return self._process

    async def _run(
        self, process: asyncio.subprocess.Process, command: str, capture: _Capture
    ) -> int | None:
        """The exit code, or None if the shell ended."""
        assert process.stdin and self._output
        sentinel = f"__hc_{uuid4().hex}"
        # As an argument of eval, an unclosed quote or heredoc cannot swallow the sentinel.
        script = (
            f"eval {shlex.quote(command)} </dev/null\n"
            f'printf \'\\n%s %s %s\\n\' {sentinel} "$?" "$(builtin pwd -P 2>/dev/null)"\n'
        )
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            process.stdin.write(script.encode())
            await process.stdin.drain()

        marker = f"\n{sentinel} ".encode()
        end = re.compile(re.escape(marker) + rb"(\d+) ([^\n]*)\n")
        pending = bytearray()  # may hold the start of the marker
        try:
            while chunk := await self._output.read(65536):
                pending += chunk
                if match := end.search(pending):
                    self.directory = Path(os.fsdecode(match[2])) if match[2] else None
                    code = int(match[1])
                    del pending[match.start() :]
                    return code
                if marker not in pending:  # else the rest of its line is on the way
                    capture.add(pending[: -len(marker)])
                    del pending[: -len(marker)]
            return None
        finally:  # also on a timeout, when the last output matters most
            capture.add(pending)

    async def _stop(self) -> None:
        process, self._process = self._process, None
        self.directory = None
        if process is None:
            return
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        if self._output_pipe:
            self._output_pipe.close()
        if process.stdin:
            process.stdin.close()
        await process.wait()

    # -- background commands -----------------------------------------------

    async def start_background(self, command: str, *, cwd: Path) -> str:
        # Started by the shell, so it shares its directory, variables and network. setsid gives
        # it its own process group, which outlives a foreground command that times out.
        output = f"{self.scratch}/{uuid4().hex}"
        # A subshell, so that `exit` cannot skip the last part; mv, so the code appears whole.
        wrapper = '( eval "$1" ); echo "$?" >"$2.part"; mv "$2.part" "$2.exit"'
        result = await self.exec(
            f"setsid bash -c {shlex.quote(wrapper)} bash {shlex.quote(command)} {output} "
            f">{output} 2>&1 </dev/null & ln -s {output} {self.scratch}/$!; echo $!",
            cwd=cwd,
            timeout_s=BACKGROUND_READ_S,
        )
        handle = result.output.strip()
        if not handle.isdigit():
            raise SandboxError(f"could not start the command: {result.output}")
        self._read_up_to[handle] = 0
        return handle

    async def read_background(self, handle: str) -> ExecResult:
        if handle not in self._read_up_to:
            known = ", ".join(self._read_up_to) or "none"
            raise SandboxError(f"no background command {handle!r}; known: {known}")
        path, start = f"{self.scratch}/{handle}", self._read_up_to[handle]
        # The status is read before the output, or the last lines could be missed.
        result = await self.exec(
            f"( cd / && [ -e {path} ] || exit 9; "
            f'code="$(readlink {path}).exit"; '
            # Looked up twice: the command may end between the first look and kill.
            f'state=$(cat "$code" 2>/dev/null || {{ kill -0 {handle} 2>/dev/null '
            f'&& echo running; }} || cat "$code" 2>/dev/null || echo killed); '
            f"size=$(stat -L -c %s {path}); "
            f"tail -c +{start + 1} {path} | head -c $((size - {start})); "
            f'printf "\\n%s %s" "$size" "$state" )',
            cwd=Path("/"),
            timeout_s=BACKGROUND_READ_S,
        )
        if result.exit_code != 0:
            del self._read_up_to[handle]
            raise SandboxError(f"background command {handle} ended when the shell was restarted")
        output, _, status = result.output.rpartition("\n")
        size, state = status.split()
        self._read_up_to[handle] = int(size)
        code = {"running": None, "killed": -signal.SIGKILL}.get(state)
        if state.isdigit():
            code = int(state)
        return ExecResult(exit_code=code, output=output, truncated=result.truncated)

    async def close(self) -> None:
        async with self._lock:
            await self._stop()
            if not self.own_pids:
                for handle in self._read_up_to:
                    if _is_ours(int(handle), self.scratch):
                        with contextlib.suppress(ProcessLookupError):
                            os.killpg(int(handle), signal.SIGKILL)
            self._read_up_to.clear()


def _is_ours(pid: int, scratch: str) -> bool:
    """A process id can be reused, so check the command line before killing."""
    try:
        return scratch.encode() in Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False
