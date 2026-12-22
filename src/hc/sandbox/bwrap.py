"""The sandbox: the persistent shell under bubblewrap.

Commands see the system read-only, the workspace, and nothing else: no network, no home
directory, no other processes. Protected files are hidden, and `.git` is read-only, because the
user's own git would run a hook that a command planted there.
"""

import os
import subprocess
from collections.abc import Sequence
from pathlib import Path, PurePath

from hc.policy.paths import is_protected
from hc.sandbox.base import ExecResult, SandboxError
from hc.sandbox.process import Finished, run_process
from hc.sandbox.shell import BASH, PersistentShell, shell_environment

SYSTEM = ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/etc")
APPARMOR_HINT = (
    "On Ubuntu 24.04 and later, AppArmor stops bubblewrap until its profile is installed; "
    "README.md says how."
)


class BwrapSandbox:
    """`read_only` lists more folders that commands may read, such as a virtual environment.
    If one has a `bin` folder, its programs come first on the PATH.
    """

    confines = True

    def __init__(self, *, read_only: Sequence[Path] = (), writable: bool = True) -> None:
        self.read_only = [folder.expanduser().resolve() for folder in read_only]
        for folder in self.read_only:
            if not folder.is_dir():
                raise SandboxError(f"the read-only folder {folder} does not exist")
        self.writable = writable  # whether commands may change the workspace
        env = shell_environment(os.environ)
        programs = [str(f / "bin") for f in self.read_only if (f / "bin").is_dir()]
        env["PATH"] = ":".join([*programs, env.get("PATH", "/usr/bin:/bin")])
        self.env = env
        self._shell = PersistentShell(
            lambda cwd: [*self._bwrap(cwd, self.writable), *BASH], env, "/tmp", own_pids=True
        )

    def _bwrap(self, workspace: Path, writable: bool) -> list[str]:
        """Later mounts cover earlier ones."""
        argv = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session"]
        for folder in SYSTEM:
            argv += ["--ro-bind-try", folder, folder]
        argv += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
        for folder in map(str, self.read_only):
            argv += ["--ro-bind", folder, folder]
        root = str(workspace)
        argv += ["--bind" if writable else "--ro-bind", root, root]
        for path, kind in _protected_paths(root):
            match kind:
                case "git":
                    argv += ["--ro-bind", path, path]
                case "folder":
                    argv += ["--tmpfs", path, "--remount-ro", path]
                case _:  # opening a device is refused in here, so this reads as "no permission"
                    argv += ["--ro-bind", "/dev/null", path]
        return [*argv, "--chdir", root]

    @property
    def directory(self) -> Path | None:
        return self._shell.directory

    async def run_alone(
        self, argv: Sequence[str], *, workspace: Path, stdin: bytes | None = None
    ) -> Finished:
        command = self._alone(argv, workspace)
        return await run_process(command, cwd=workspace, env=self.env, stdin=stdin)

    def _alone(self, argv: Sequence[str], workspace: Path) -> list[str]:
        program = argv[0]
        visible = ["--ro-bind", program, program] if program.startswith("/") else []
        return [*self._bwrap(workspace, writable=False), *visible, *argv]

    def check(self, workspace: Path) -> None:
        """Raises SandboxError, with the reason, if bubblewrap does not work here."""
        argv = self._alone(["true"], workspace.resolve())
        try:
            done = subprocess.run(argv, capture_output=True, text=True, timeout=20)
        except FileNotFoundError:
            raise SandboxError("the sandbox needs bubblewrap: `bwrap` is not installed") from None
        except subprocess.TimeoutExpired:
            raise SandboxError("the sandbox did not start within 20 s") from None
        if done.returncode:
            reason = done.stderr.strip()
            hint = f" {APPARMOR_HINT}" if "ermission" in reason or "not permitted" in reason else ""
            raise SandboxError(f"the sandbox does not start: {reason}.{hint}")

    async def exec(self, command: str, *, cwd: Path, timeout_s: float) -> ExecResult:
        return await self._shell.exec(command, cwd=cwd, timeout_s=timeout_s)

    async def start_background(self, command: str, *, cwd: Path) -> str:
        return await self._shell.start_background(command, cwd=cwd)

    async def read_background(self, handle: str) -> ExecResult:
        return await self._shell.read_background(handle)

    async def close(self) -> None:
        await self._shell.close()


def _protected_paths(root: str) -> list[tuple[str, str]]:
    """Every protected path, also in folders that the tools ignore. Links are left out: what
    they point to is hidden in its own right, or not in the sandbox at all."""
    found: list[tuple[str, str]] = []
    for folder, folders, files in os.walk(root):
        for name in [*folders, *files]:
            path = os.path.join(folder, name)
            if is_protected(PurePath(name)) and not os.path.islink(path):
                kind = "git" if name == ".git" else "folder" if name in folders else "file"
                found.append((path, kind))
        folders[:] = [name for name in folders if not is_protected(PurePath(name))]
    return found
