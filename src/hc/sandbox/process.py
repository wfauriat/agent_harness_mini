"""Running one program to its end, and never leaving it behind."""

import asyncio
import contextlib
from collections.abc import Mapping, Sequence
from pathlib import Path

from hc.core.types import Frozen


class Finished(Frozen):
    exit_code: int
    out: bytes
    err: bytes


async def run_process(
    argv: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str] | None = None,
    stdin: bytes | None = None,
) -> Finished:
    process = await asyncio.create_subprocess_exec(
        *argv,
        cwd=cwd,
        env=env,
        stdin=asyncio.subprocess.DEVNULL if stdin is None else asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await process.communicate(stdin)
    finally:
        if process.returncode is None:  # timed out or interrupted
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()
    assert process.returncode is not None
    return Finished(exit_code=process.returncode, out=out, err=err)
