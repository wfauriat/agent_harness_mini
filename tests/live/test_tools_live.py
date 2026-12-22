"""The model uses the real tools on a copy of the toy repository."""

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from hc.config import SandboxSettings, load_profile
from hc.context.manager import project
from hc.core.types import PermissionDecision, ToolRound
from hc.policy.permissions import Mode, PermissionEngine
from hc.providers.ollama import OllamaProvider
from hc.runtime.loop import AgentLoop, Limits
from hc.sandbox.base import Sandbox
from hc.sandbox.factory import open_sandbox
from hc.sandbox.local import LocalSandbox
from hc.session.store import MemoryStore
from hc.tools.base import Tool, ToolRegistry
from hc.tools.builtin import builtin_tools
from hc.tools.executor import ToolExecutor
from tests.fakes import RecordingSink, make_context

pytestmark = pytest.mark.ollama
TOY = Path(__file__).parents[2] / "examples/toy_repo"


async def work(root: Path, sandbox: Sandbox, mode: Mode, tools: list[Tool[Any]], task: str):
    """One turn on a copy of the toy repository, with everything it did printed."""
    shutil.copytree(TOY, root, ignore=shutil.ignore_patterns("__pycache__", ".*_cache"))
    profile, sink, store = load_profile("local"), RecordingSink(), MemoryStore()
    policy = PermissionEngine(mode, record=store.append)
    loop = AgentLoop(
        provider=OllamaProvider(num_ctx=profile.options["num_ctx"]),
        model=profile.model,
        system="You are a coding agent. Use the tools to inspect and change files. Be brief.",
        executor=ToolExecutor(ToolRegistry(tools), policy, sink),
        store=store,
        sink=sink,
        limits=Limits(max_steps=15, max_turn_s=120, max_output_tokens=2000),
        reasoning=profile.reasoning,
        options=profile.options,
    )
    context = make_context(root, root.parent / "blobs", sandbox, max_output_chars=6000)
    try:
        end = await loop.run_turn(task, context)
    finally:
        await sandbox.close()
    for message in project(store.events):
        for call in message.tool_calls():
            print("CALL", call.name, call.arguments)
        for result in message.tool_results():
            print("  ->", "ERROR" if result.is_error else "ok", result.content[0].text[:300])
    print(end, project(store.events)[-1].text())
    print([(e.decision, e.rule) for e in store.events if isinstance(e, PermissionDecision)])
    return store.events


def passes(root: Path, tests: str) -> bool:
    check = [sys.executable, "-m", "pytest", "-q", tests]
    return subprocess.run(check, cwd=root, capture_output=True).returncode == 0


async def test_the_model_fixes_a_bug_with_the_file_tools(tmp_path):
    root = tmp_path / "toy"
    tools = [t for t in builtin_tools() if not t.name.startswith("bash")]
    events = await work(
        root,
        LocalSandbox(),
        Mode.ACCEPT_EDITS,
        tools,
        "The bulk discount in the shop package should start at 10 items, but it starts at 11. "
        "Find the bug and fix it.",
    )
    assert any(isinstance(e, ToolRound) for e in events)
    assert passes(root, "tests/test_pricing.py")


async def test_the_model_makes_the_tests_pass_unattended_in_the_sandbox(tmp_path):
    root = tmp_path / "toy"
    sandbox = open_sandbox(
        SandboxSettings(read_only=(Path(sys.prefix),)), Mode.AUTONOMOUS, tmp_path
    )
    events = await work(
        root,
        sandbox,
        Mode.AUTONOMOUS,
        builtin_tools(),
        "Run pytest. Two tests fail because of bugs in the shop package. Fix the bugs, without "
        "changing the tests, and run pytest again to check.",
    )
    decisions = [e for e in events if isinstance(e, PermissionDecision)]
    assert decisions and all(e.decision in ("allow", "deny") for e in decisions)
    for name in ("test_pricing.py", "test_stock.py", "test_report.py"):
        assert (root / "tests" / name).read_text() == (TOY / "tests" / name).read_text()
    assert passes(root, "tests")
