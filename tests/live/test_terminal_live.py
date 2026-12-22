"""The real command, in a pseudo-terminal, with the real model."""

import re
import shutil
import sys
import time
from pathlib import Path

import pytest

from tests.test_terminal import Pty

pytestmark = pytest.mark.ollama
STEP_S = 120  # 4,096 tokens, the most that one step may take, need about 95 s
TOY = Path(__file__).parents[2] / "examples/toy_repo"


def test_a_turn_is_shown_while_it_happens(tmp_path):
    root, home = tmp_path / "toy", tmp_path / "home"
    shutil.copytree(TOY, root, ignore=shutil.ignore_patterns("__pycache__", ".*_cache"))
    config = home / ".config/hc/config.toml"
    config.parent.mkdir(parents=True)
    config.write_text(f'[sandbox]\nread_only = ["{sys.prefix}"]\n')
    terminal = Pty(
        "command_in_a_terminal", "chat", "--workspace", str(root), "--wire", "full",
        HOME=str(home), XDG_DATA_HOME=str(tmp_path / "data"),
    )  # fmt: skip
    try:
        terminal.wait_for("/help for help", 60)
        terminal.wait_for("> ", 60)
        terminal.type("Set BULK_PERCENT to 7 in shop/pricing.py. Nothing else.\n")
        terminal.wait_for("╭─ thinking", 30)
        started = time.monotonic()
        terminal.wait_for("╰─", STEP_S)
        streamed = time.monotonic() - started
        terminal.wait_for("tok/s) · context", 5)
        while terminal.wait_for_one_of("allow? ", "end turn", timeout_s=STEP_S) == "allow? ":
            terminal.type("y\n")
        terminal.wait_for("> ", 5)
        terminal.type("/exit\n")
        terminal.wait_for("hc resume", 10)
    finally:
        print(terminal.all)
        terminal.close()
    assert "BULK_PERCENT = 7\n" in (root / "shop/pricing.py").read_text()
    assert streamed > 0.5  # it did not appear all at once
    shown = re.sub(r"\x1b\[[0-9;?]*[a-zA-Z]", "", terminal.all)
    footers = re.findall(
        r"\[turn 1, step \d+/40\] .* incl. cache\) · .* tok/s\) · context \d+%", shown
    )
    assert len(footers) >= 2 and "● edit_file shop/pricing.py" in shown
    assert "-BULK_PERCENT = 5" in shown and "+BULK_PERCENT = 7" in shown
