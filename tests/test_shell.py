"""The persistent shell, run unconfined but only on harmless commands in a temporary folder."""

import asyncio
import os
import time

import pytest

from hc.sandbox.base import SandboxError
from hc.sandbox.local import LocalSandbox
from hc.sandbox.shell import KEEP_BYTES, clean, shell_environment


@pytest.fixture
async def shell(tmp_path):
    sandbox = LocalSandbox()

    async def run(command: str, timeout_s: float = 10):
        return await sandbox.exec(command, cwd=tmp_path, timeout_s=timeout_s)

    run.sandbox = sandbox  # pyright: ignore[reportFunctionMemberAccess]
    yield run
    await sandbox.close()


def alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as stat:
            return stat.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


async def gone(pid: int) -> bool:
    for _ in range(100):
        if not alive(pid):
            return True
        await asyncio.sleep(0.02)
    return False


async def test_state_carries_over_and_output_is_exact(shell, tmp_path):
    (tmp_path / "sub").mkdir()
    await shell("cd sub; export A=1; b=2; f() { echo in f; }")
    result = await shell("pwd; echo $A$b; f; printf 'no newline'; echo err >&2")
    assert result.output == f"{tmp_path}/sub\n12\nin f\nno newlineerr\n"
    assert (await shell("printf x")).output == "x"
    assert (await shell("false")).exit_code == 1
    assert (await shell("true")).output == ""


@pytest.mark.parametrize(
    "command", ["echo 'open", 'echo "open', "cat <<EOF\nnever closed", "if true; then", "echo $(ls"]
)
async def test_unfinished_syntax_does_not_hang_or_break_the_shell(shell, command):
    await shell("x=kept")
    result = await shell(command, 5)
    assert not result.timed_out
    assert (await shell("echo $x")).output == "kept\n"


async def test_tracing_does_not_confuse_the_protocol(shell):
    await shell("set -xv")
    assert "+ echo hi" in (await shell("echo hi")).output
    assert (await shell("false")).exit_code == 1


async def test_reading_input_fails_at_once(shell):
    started = time.monotonic()
    assert (await shell("read -r x")).exit_code == 1
    assert (await shell("cat")).output == ""
    assert time.monotonic() - started < 2


async def test_timeout_kills_the_whole_group_and_restarts(shell):
    await shell("x=lost")
    result = await shell("sleep 60 & echo $!; sleep 60", 0.5)
    assert (result.exit_code, result.timed_out, result.state_lost) == (None, True, True)
    assert await gone(int(result.output))
    assert (await shell("echo [$x]")).output == "[]\n"


async def test_cancellation_kills_the_command(shell, tmp_path):
    task = asyncio.create_task(shell("echo $$ >pid; sleep 60"))
    pid = tmp_path / "pid"
    while not (pid.exists() and pid.read_text().strip()):
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert await gone(int(pid.read_text()))
    assert (await shell("echo ok")).output == "ok\n"


async def test_exit_ends_the_shell_but_not_the_session(shell):
    result = await shell("echo bye; exit 3")
    assert (result.exit_code, result.output, result.state_lost) == (3, "bye\n", True)
    assert (await shell("echo back")).output == "back\n"


async def test_enormous_output_is_bounded(shell):
    result = await shell(
        f"echo first; head -c {3 * KEEP_BYTES} /dev/zero | tr '\\0' a; echo; echo end"
    )
    assert result.truncated and len(result.output) < 2 * KEEP_BYTES + 100
    assert result.output.startswith("first\n") and result.output.endswith("a\nend\n")


async def test_a_flood_of_output_can_be_timed_out(shell):
    result = await shell("yes", 0.3)
    assert result.timed_out and result.output.startswith("y\ny\n")
    assert (await shell("echo ok")).output == "ok\n"


async def test_a_process_that_escapes_the_group_does_not_block_a_restart(shell):
    result = await shell("setsid sleep 3 & sleep 60", 0.3)  # keeps the output pipe open
    assert result.timed_out
    assert (await shell("echo ok", 2)).output == "ok\n"


async def test_background_commands(shell):
    sandbox = shell.sandbox
    await shell("export V=shared")
    cwd = "/"
    handle = await sandbox.start_background("echo $V; sleep 0.3; echo done; exit 4", cwd=cwd)
    server = await sandbox.start_background("echo up; sleep 60", cwd=cwd)
    await asyncio.sleep(0.1)
    first = await sandbox.read_background(handle)
    assert (first.exit_code, first.output) == (None, "shared\n")
    await asyncio.sleep(0.5)
    second = await sandbox.read_background(handle)
    assert (second.exit_code, second.output) == (4, "done\n")
    # A foreground timeout does not take the server down, closing the sandbox does.
    await shell("sleep 60", 0.2)
    assert (await sandbox.read_background(server)).exit_code is None
    with pytest.raises(SandboxError, match="no background command '1'"):
        await sandbox.read_background("1")
    await sandbox.close()
    assert await gone(int(server))


async def test_killed_background_command_is_reported(shell):
    handle = await shell.sandbox.start_background("sleep 60", cwd="/")
    await shell(f"kill -- -{handle}; sleep 0.1")
    assert (await shell.sandbox.read_background(handle)).exit_code not in (None, 0)


async def test_secrets_stay_out_of_the_environment(monkeypatch, tmp_path):
    for name in ("MY_API_KEY", "GH_TOKEN", "ANTHROPIC_BASE_URL", "db_secret", "BASH_ENV"):
        monkeypatch.setenv(name, "leak")
    sandbox = LocalSandbox()
    output = (await sandbox.exec("env", cwd=tmp_path, timeout_s=10)).output
    await sandbox.close()
    assert "leak" not in output
    assert "PAGER=cat" in output and "CI=1" in output
    assert shell_environment({"PATH": "/bin"})["PATH"] == "/bin"
    assert "MY_API_KEY" in os.environ


def test_clean():
    assert clean(b"\x1b[31mred\x1b[0m \x1b]0;title\x07ok\r\n") == "red ok\n"
    assert clean(b"10%\r50%\r100%\nnext") == "100%\nnext"
    assert clean(b"caf\xc3\xa9 \xff") == "café \ufffd"
