"""An unconfined shell, for development and tests only. It is not a sandbox."""

import os
import tempfile
from collections.abc import Sequence
from pathlib import Path

from hc.sandbox.base import ExecResult
from hc.sandbox.process import Finished, run_process
from hc.sandbox.shell import BASH, PersistentShell, shell_environment


class LocalSandbox:
    confines = False

    def __init__(self) -> None:
        self._scratch = tempfile.TemporaryDirectory(prefix="hc-")
        self._shell = PersistentShell(
            lambda cwd: BASH, shell_environment(os.environ), self._scratch.name
        )

    @property
    def directory(self) -> Path | None:
        return self._shell.directory

    async def run_alone(
        self, argv: Sequence[str], *, workspace: Path, stdin: bytes | None = None
    ) -> Finished:
        env = shell_environment(os.environ)
        return await run_process(argv, cwd=workspace, env=env, stdin=stdin)

    async def exec(self, command: str, *, cwd: Path, timeout_s: float) -> ExecResult:
        return await self._shell.exec(command, cwd=cwd, timeout_s=timeout_s)

    async def start_background(self, command: str, *, cwd: Path) -> str:
        return await self._shell.start_background(command, cwd=cwd)

    async def read_background(self, handle: str) -> ExecResult:
        return await self._shell.read_background(handle)

    async def close(self) -> None:
        await self._shell.close()
        self._scratch.cleanup()
