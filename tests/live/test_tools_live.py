"""The model uses the real tools on a copy of the toy repository. No shell before the sandbox."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from hc.config import load_profile
from hc.context.manager import project
from hc.core.types import ToolRound
from hc.providers.ollama import OllamaProvider
from hc.runtime.loop import AgentLoop, Limits
from hc.session.store import MemoryStore
from hc.tools.base import ToolRegistry
from hc.tools.builtin import builtin_tools
from hc.tools.executor import ToolExecutor
from tests.fakes import AllowAllPolicy, RecordingSink, make_context

pytestmark = pytest.mark.ollama
TOY = Path(__file__).parents[2] / "examples/toy_repo"


async def test_the_model_fixes_a_bug_with_the_file_tools(tmp_path):
    root = tmp_path / "toy"
    shutil.copytree(TOY, root, ignore=shutil.ignore_patterns("__pycache__", ".*_cache"))
    profile, sink, store = load_profile("local"), RecordingSink(), MemoryStore()
    tools = [t for t in builtin_tools() if not t.name.startswith("bash")]
    loop = AgentLoop(
        provider=OllamaProvider(num_ctx=profile.options["num_ctx"]),
        model=profile.model,
        system="You are a coding agent. Use the tools to inspect and change files. Be brief.",
        executor=ToolExecutor(ToolRegistry(tools), AllowAllPolicy(), sink),
        store=store,
        sink=sink,
        limits=Limits(max_steps=12, max_turn_s=100, max_output_tokens=2000),
        reasoning=profile.reasoning,
        options=profile.options,
    )
    end = await loop.run_turn(
        "The bulk discount in the shop package should start at 10 items, but it starts at 11. "
        "Find the bug and fix it.",
        make_context(root, tmp_path / "blobs", max_output_chars=6000),
    )
    for message in project(store.events):
        for call in message.tool_calls():
            print("CALL", call.name, call.arguments)
        for result in message.tool_results():
            print("  ->", "ERROR" if result.is_error else "ok", result.content[0].text[:150])
    print(end, project(store.events)[-1].text())
    assert any(isinstance(e, ToolRound) for e in store.events)
    check = [sys.executable, "-m", "pytest", "-q", "tests/test_pricing.py"]
    assert subprocess.run(check, cwd=root, capture_output=True).returncode == 0
