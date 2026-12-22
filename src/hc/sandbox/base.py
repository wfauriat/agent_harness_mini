"""The sandbox port: where shell commands run."""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from hc.core.errors import HarnessError
from hc.core.types import Frozen
from hc.sandbox.process import Finished


class SandboxError(HarnessError):
    pass


class ExecResult(Frozen):
    exit_code: int | None  # None after a timeout, or while a background command runs
    output: str  # stdout and stderr, interleaved
    truncated: bool = False  # the middle of an enormous output was not kept
    timed_out: bool = False
    state_lost: bool = False  # the shell ended: directory and variables are reset


class Sandbox(Protocol):
    @property
    def confines(self) -> bool:
        """Whether commands are cut off from the network and from files outside the workspace."""
        ...

    @property
    def directory(self) -> Path | None:
        """Where the next command will run; None if a new shell will start for it."""
        ...

    async def run_alone(
        self, argv: Sequence[str], *, workspace: Path, stdin: bytes | None = None
    ) -> Finished:
        """Run a program apart from the shell, confined, on a read-only workspace."""
        ...

    async def exec(self, command: str, *, cwd: Path, timeout_s: float) -> ExecResult:
        """Run in the persistent shell. `cwd` is where a new shell starts."""
        ...

    async def start_background(self, command: str, *, cwd: Path) -> str:
        """Start a command and return its handle, which is its process id."""
        ...

    async def read_background(self, handle: str) -> ExecResult:
        """The output since the last read."""
        ...

    async def close(self) -> None: ...
