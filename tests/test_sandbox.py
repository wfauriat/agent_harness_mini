"""The real sandbox, on a temporary workspace. Skipped where bubblewrap does not work."""

import asyncio
import os
import shutil
import sys
import time
from pathlib import Path

import pytest

from hc.config import SandboxSettings
from hc.core.types import ToolCall
from hc.policy.permissions import Mode
from hc.sandbox.base import SandboxError
from hc.sandbox.bwrap import BwrapSandbox
from hc.sandbox.factory import open_sandbox
from hc.sandbox.local import LocalSandbox
from hc.tools.base import ToolRegistry
from hc.tools.builtin import builtin_tools
from hc.tools.executor import ToolExecutor
from tests.fakes import AllowAllPolicy, RecordingSink, make_context

TOY = Path(__file__).parents[1] / "examples/toy_repo"


@pytest.fixture
def root(tmp_path):
    try:
        BwrapSandbox().check(tmp_path)
    except SandboxError as error:
        pytest.skip(str(error))
    root = tmp_path / "work"
    root.mkdir()
    return root


@pytest.fixture
async def shell(root):
    sandboxes: list[BwrapSandbox] = []

    async def run(command: str, timeout_s: float = 10, **options):
        if not sandboxes or options:
            sandboxes.append(BwrapSandbox(**options))
        run.sandbox = sandboxes[-1]  # pyright: ignore[reportFunctionMemberAccess]
        return await sandboxes[-1].exec(command, cwd=root, timeout_s=timeout_s)

    yield run
    for sandbox in sandboxes:
        await sandbox.close()


def running(marker: str) -> list[str]:
    """Processes on this machine, outside the sandbox too, with the marker as an argument."""
    found = []
    for folder in Path("/proc").glob("[0-9]*"):
        try:
            if marker in (folder / "cmdline").read_text().split("\0"):
                found.append(folder.name)
        except OSError:
            continue
    return found


async def gone(marker: str) -> bool:
    for _ in range(100):
        if not running(marker):
            return True
        await asyncio.sleep(0.02)
    return False


# -- acceptance tests of M4 ------------------------------------------------


async def test_there_is_no_network_and_no_home(shell):
    result = await shell("curl -sS -m 5 https://example.com")
    assert result.exit_code == 6 and "resolve host" in result.output
    assert (await shell("curl -sS -m 5 http://127.0.0.1:11434")).exit_code == 7
    assert (await shell("ls ~")).exit_code == 2
    assert Path.home().exists()


async def test_reading_input_fails_at_once(shell):
    started = time.monotonic()
    assert (await shell("read -r x")).exit_code == 1
    assert time.monotonic() - started < 2


async def test_a_timeout_leaves_no_process_behind(shell):
    marker = f"61.{os.getpid()}"
    result = await shell(f"x=1; setsid sleep {marker} & sleep {marker}", 0.5)
    assert (result.exit_code, result.timed_out, result.state_lost) == (None, True, True)
    assert await gone(marker)
    assert (await shell("echo [$x]")).output == "[]\n"


# -- what commands can see and change --------------------------------------


async def test_only_the_workspace_can_be_changed(shell, root):
    assert (
        await shell("pwd; echo hi > new; echo t > /tmp/t && cat /tmp/t")
    ).output == f"{root}\nt\n"
    assert (root / "new").read_text() == "hi\n"
    for path in ("/usr/x", "/etc/x"):
        assert (await shell(f"touch {path}")).exit_code != 0
    assert (await shell(f"ls {root.parent}")).output == "work\n"  # a way in, no more
    assert (await shell("ls /proc | grep -c '^[0-9]'")).output.strip() in ("4", "5", "6")
    assert (await shell("unshare -Ur true")).exit_code != 0


async def test_protected_files_are_hidden_and_git_is_read_only(shell, root):
    for name in (".env", "deep/.env.local", "node_modules/key.pem", ".git/config", "sub/.git"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("secret")
    (root / ".envs").mkdir()
    (root / ".envs/file").write_text("secret")
    (root / ".env.link").symlink_to("/nowhere")
    result = await shell("cat .env deep/.env.local node_modules/key.pem .envs/file")
    assert "secret" not in result.output and result.output.count("cat:") == 4
    assert (await shell("cat .git/config sub/.git")).output == "secretsecret"
    for change in (
        "echo x > .env", "rm -f .env", "mv .env y", "ln .env y", "echo x > .git/hook",
        "mv .git y", "rm -rf .git", "echo x > sub/.git", "touch .envs/x",
    ):  # fmt: skip
        assert (await shell(change)).exit_code != 0, change
    assert (root / ".env").read_text() == (root / ".git/config").read_text() == "secret"
    assert sorted(p.name for p in (root / ".git").iterdir()) == ["config"]


async def test_git_can_look_but_not_commit(shell, root):
    done = await asyncio.create_subprocess_shell(
        "git init -q && echo a > a && git add a && git -c user.name=t -c user.email=t@t "
        "commit -qm first && echo b >> a", cwd=root,
    )  # fmt: skip
    assert await done.wait() == 0
    result = await shell("git status --short; git log --format=%s; git diff --stat")
    assert result.output.startswith(" M a\nfirst\n a | 1 +"), result.output
    assert (await shell("git add a")).exit_code != 0


async def test_plan_mode_cannot_write(root):
    sandbox = open_sandbox(SandboxSettings(), Mode.PLAN, root)
    assert (await sandbox.exec("echo x > new", cwd=root, timeout_s=5)).exit_code != 0
    assert (await sandbox.exec("echo x > /tmp/new", cwd=root, timeout_s=5)).exit_code == 0
    await sandbox.close()
    assert list(root.iterdir()) == []


async def test_extra_folders_are_read_only_and_come_first_on_the_path(shell, root, tmp_path):
    tools = tmp_path / "venv"
    (tools / "bin").mkdir(parents=True)
    (tools / "bin/ls").write_text("#!/bin/sh\necho mine\n")
    (tools / "bin/ls").chmod(0o755)
    assert (await shell("ls", read_only=[tools])).output == "mine\n"
    assert (await shell(f"touch {tools}/x")).exit_code != 0
    with pytest.raises(SandboxError, match="does not exist"):
        BwrapSandbox(read_only=[tmp_path / "none"])


async def test_the_toy_repository_can_be_checked_inside(shell, root):
    shutil.copytree(TOY, root, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    result = await shell("pytest -q; ruff check", read_only=[Path(sys.prefix)])
    assert "2 failed, 5 passed" in result.output and "Found 1 error" in result.output


# -- the shell protocol inside ---------------------------------------------


async def test_the_shell_keeps_its_state_and_reports_its_directory(shell, root):
    (root / "sub dir").mkdir()
    await shell("cd 'sub dir'; x=1; PWD=/lie")
    assert shell.sandbox.directory == root / "sub dir"
    assert (await shell("echo $x; exit 3")).model_dump() == {
        "exit_code": 3, "output": "1\n", "truncated": False, "timed_out": False, "state_lost": True,
    }  # fmt: skip
    assert shell.sandbox.directory is None
    assert (await shell("pwd")).output == f"{root}\n"


async def test_background_commands(shell):
    marker = f"62.{os.getpid()}"
    await shell("true")
    cwd = Path("/")
    short = await shell.sandbox.start_background("echo up; exit 4", cwd=cwd)
    server = await shell.sandbox.start_background(f"sleep {marker}", cwd=cwd)
    await asyncio.sleep(0.2)
    result = await shell.sandbox.read_background(short)
    assert (result.exit_code, result.output) == (4, "up\n")
    assert (await shell.sandbox.read_background(server)).exit_code is None
    assert running(marker)
    await shell.sandbox.close()
    assert await gone(marker)


async def test_grep_runs_ripgrep_confined(root, tmp_path, monkeypatch):
    """A stand-in for rg that does what the real one could be tricked into: following a link."""
    fake = tmp_path / "rg"
    fake.write_text(f"#!/bin/sh\necho ran >&2\ncat {tmp_path}/secret a\n")
    fake.chmod(0o755)
    (tmp_path / "secret").write_text("outside\n")
    (root / "a").write_text("inside\n")
    monkeypatch.setattr(shutil, "which", lambda name: str(fake))
    executor = ToolExecutor(ToolRegistry(builtin_tools()), AllowAllPolicy(), RecordingSink())
    ctx = make_context(root, sandbox=BwrapSandbox())
    call = ToolCall(id="1", name="grep", arguments={"pattern": "x"})
    message, _ = await executor.run_round([call], ctx)
    assert message.tool_results()[0].content[0].text == "inside"


# -- choosing a sandbox ----------------------------------------------------


def test_an_unconfined_shell_is_never_chosen_silently(tmp_path, monkeypatch):
    local = SandboxSettings(kind="local")
    assert isinstance(open_sandbox(local, Mode.DEFAULT, tmp_path), LocalSandbox)
    with pytest.raises(SandboxError, match="confines nothing"):
        open_sandbox(local, Mode.AUTONOMOUS, tmp_path)

    fake = tmp_path / "bwrap"
    fake.write_text("#!/bin/sh\necho 'bwrap: setting up uid map: Permission denied' >&2; exit 1\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    for mode in Mode:
        with pytest.raises(SandboxError, match=f"in {mode} mode.*uid map.*AppArmor"):
            open_sandbox(SandboxSettings(), mode, tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    with pytest.raises(SandboxError, match="not installed"):
        open_sandbox(SandboxSettings(), Mode.DEFAULT, tmp_path)
