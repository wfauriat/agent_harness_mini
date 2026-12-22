"""Compaction in the middle of a real task."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from hc.config import SandboxSettings, load_profile
from hc.context.manager import project
from hc.core.types import Compaction, ModelStep, SystemNote
from hc.policy.permissions import Mode
from hc.runtime.agent import new_session, open_agent
from hc.runtime.loop import TurnEnd
from tests.fakes import RecordingSink

pytestmark = pytest.mark.ollama
TOY = Path(__file__).parents[2] / "examples/toy_repo"


async def test_a_task_is_finished_after_a_compaction(tmp_path):
    root = tmp_path / "toy"
    shutil.copytree(TOY, root, ignore=shutil.ignore_patterns("__pycache__", ".*_cache"))
    # Due from about 2,450 tokens of prompt: after the first test run and some reading.
    profile = load_profile("local", tmp_path / "none").model_copy(
        update={"compaction_threshold": 0.4}
    )
    store = new_session(tmp_path / "sessions", root, profile)
    sandbox = SandboxSettings(read_only=(Path(sys.prefix),))
    agent = open_agent(store, profile, Mode.AUTONOMOUS, RecordingSink(), sandbox=sandbox)
    end = await agent.run(
        "The bulk discount in the shop package should start at 10 items, but it starts at 11. Run "
        "`pytest tests/test_pricing.py` to see it fail, find and fix the bug, and run the same "
        "tests again."
    )
    await agent.close()
    for event in store.events:
        match event:
            case ModelStep():
                calls = [(c.name, c.arguments) for c in event.response.message.tool_calls()]
                print(event.response.usage.input_tokens, "tokens:", calls)
            case Compaction():
                print("SUMMARY", event.summary.text())
            case SystemNote():
                print("NOTE", event.message.text())
            case _:
                pass
    print(end, project(store.events)[-1].text())
    assert end is TurnEnd.ANSWERED
    kinds = [event.kind for event in store.events]
    middle = kinds.index("compaction")
    assert "tool_round" in kinds[:middle] and "tool_round" in kinds[middle:]
    check = [sys.executable, "-m", "pytest", "-q", "tests/test_pricing.py"]
    assert subprocess.run(check, cwd=root, capture_output=True).returncode == 0
