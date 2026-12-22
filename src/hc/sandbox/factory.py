"""Opening the sandbox that the configuration and the mode call for."""

from pathlib import Path

from hc.config import SandboxSettings
from hc.policy.permissions import Mode
from hc.sandbox.base import Sandbox, SandboxError
from hc.sandbox.bwrap import BwrapSandbox
from hc.sandbox.local import LocalSandbox


def open_sandbox(settings: SandboxSettings, mode: Mode, workspace: Path) -> Sandbox:
    """Never falls back to an unconfined shell: that has to be configured."""
    if settings.kind == "local":
        if mode is Mode.AUTONOMOUS:
            raise SandboxError(
                "autonomous mode needs a sandbox, but the configuration says kind = 'local', "
                "which confines nothing"
            )
        return LocalSandbox()
    # Plan mode only reads, so there even an allowed command cannot change the workspace.
    sandbox = BwrapSandbox(read_only=settings.read_only, writable=mode is not Mode.PLAN)
    try:
        sandbox.check(workspace)
    except SandboxError as error:
        raise SandboxError(f"cannot start in {mode} mode: {error}") from error
    return sandbox
