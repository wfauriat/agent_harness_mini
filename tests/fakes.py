"""Shared fakes and helpers for the unit tests."""

import asyncio
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from hc.core.types import Message, ModelResponse, ToolCall
from hc.policy.approval import ApprovalRequest, ApprovalResponse
from hc.policy.permissions import Decision, Verdict
from hc.providers.base import ModelRequest, StreamEvent
from hc.providers.scripted import ScriptedProvider
from hc.runtime.loop import AgentLoop
from hc.runtime.sink import StepReport
from hc.sandbox.base import ExecResult, Sandbox
from hc.sandbox.process import Finished, run_process
from hc.session.blobs import BlobStore
from hc.session.store import MemoryStore
from hc.tools.base import Effect, Tool, ToolContext, ToolOutput, ToolRegistry, text_output
from hc.tools.executor import Prepared, ToolExecutor
from hc.tools.files import FileTracker


class FakeCheckpoints:
    def __init__(self) -> None:
        self.taken: list[tuple[Path, bytes | None]] = []

    def snapshot(self, path: Path, before: bytes | None) -> None:
        self.taken.append((path, before))


class NoSandbox:
    """Counts as confined, so that permissions are decided as they are in practice."""

    confines = True

    def __init__(self) -> None:
        self.directory: Path | None = None

    async def run_alone(
        self, argv: Sequence[str], *, workspace: Path, stdin: bytes | None = None
    ) -> Finished:
        return await run_process(argv, cwd=workspace, stdin=stdin)

    async def exec(self, command: str, *, cwd: Path, timeout_s: float) -> ExecResult:
        raise AssertionError("this test should not run commands")

    async def start_background(self, command: str, *, cwd: Path) -> str:
        raise AssertionError("this test should not run commands")

    async def read_background(self, handle: str) -> ExecResult:
        raise AssertionError("this test should not run commands")

    async def close(self) -> None:
        pass


def make_context(
    workspace: Path, blobs: Path | None = None, sandbox: Sandbox | None = None, **options: Any
) -> ToolContext:
    return ToolContext(
        workspace=workspace,
        session_id="test",
        sandbox=sandbox or NoSandbox(),
        files=FileTracker(),
        checkpoints=FakeCheckpoints(),
        blobs=BlobStore(blobs or workspace / "unused-blobs"),
        **options,
    )


CTX = make_context(Path("/nonexistent"))


class EchoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str


class Echo(Tool[EchoArgs]):
    """Returns its text. Misbehaves on request, and logs when it starts and ends."""

    description = "Return the text."
    input_model = EchoArgs
    effect = Effect.READ
    timeout_s = 0.05

    def __init__(self, name: str = "echo", parallel_safe: bool = True) -> None:
        self.name = name
        self.parallel_safe = parallel_safe
        self.log: list[str] = []

    async def run(self, args: EchoArgs, ctx: ToolContext) -> ToolOutput:
        self.log.append(f"start {args.text}")
        if args.text == "crash":
            raise RuntimeError("boom")
        if args.text == "own timeout":
            raise TimeoutError("socket")
        await asyncio.sleep(10 if args.text == "hang" else 0.005)
        self.log.append(f"end {args.text}")
        return text_output(args.text)


class AllowAllPolicy:
    async def decide_round(
        self, prepared: Sequence[Prepared], ctx: ToolContext
    ) -> dict[str, Decision]:
        return {p.call.id: Decision(verdict=Verdict.ALLOW) for p in prepared}


class ScriptedApprovals:
    """Gives its answers in order, over all rounds. The answer None never comes."""

    def __init__(self, answers: Iterable[ApprovalResponse | str | None] = ()) -> None:
        self.answers = list(answers)
        self.asked: list[list[ApprovalRequest]] = []

    async def request(self, requests: list[ApprovalRequest]) -> dict[str, ApprovalResponse]:
        self.asked.append(requests)
        given = {}
        for request in requests:
            answer = self.answers.pop(0)
            if answer is None:
                await asyncio.Event().wait()
            if isinstance(answer, str):
                answer = ApprovalResponse.model_validate({"choice": answer})
            given[request.call_id] = answer
        return given


class RecordingSink:
    def __init__(self) -> None:
        self.streamed: list[StreamEvent] = []
        self.notes: list[str] = []
        self.refusals: list[str | None] = []
        self.finished: list[str] = []
        self.steps: list[StepReport] = []

    async def stream(self, event: StreamEvent) -> None:
        self.streamed.append(event)

    async def tool_started(self, call: ToolCall) -> None:
        pass

    async def tool_finished(self, call_id: str, out: ToolOutput) -> None:
        self.finished.append(call_id)

    async def note(self, text: str) -> None:
        self.notes.append(text)

    async def refusal(self, category: str | None) -> None:
        self.refusals.append(category)

    async def step(self, report: StepReport) -> None:
        self.steps.append(report)


class Harness:
    """A loop on a scripted provider, with everything it touched within reach."""

    def __init__(
        self,
        script: Iterable[ModelResponse | Exception],
        tools: list[Tool[Any]] | None = None,
        policy: Any = None,
        context_window: int = 200_000,
        **loop_options: Any,
    ) -> None:
        self.provider = ScriptedProvider(script, context_window=context_window)
        self.store = MemoryStore()
        self.sink = RecordingSink()
        registry = ToolRegistry([Echo()] if tools is None else tools)
        self.executor = ToolExecutor(registry, policy or AllowAllPolicy(), self.sink)
        self.loop = AgentLoop(
            provider=self.provider,
            model="test-model",
            system="You are a test.",
            executor=self.executor,
            store=self.store,
            sink=self.sink,
            **loop_options,
        )


def assert_every_call_answered(messages: Sequence[Message]) -> None:
    """Each message with calls is followed at once by its results, in the same order."""
    for i, message in enumerate(messages):
        if ids := [c.id for c in message.tool_calls()]:
            assert i + 1 < len(messages), "calls without results at the end"
            assert [r.call_id for r in messages[i + 1].tool_results()] == ids


def assert_append_only(requests: Sequence[ModelRequest]) -> None:
    for before, after in zip(requests, requests[1:], strict=False):
        assert after.messages[: len(before.messages)] == before.messages
        assert (after.system, after.tools) == (before.system, before.tools)
