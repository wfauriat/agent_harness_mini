"""Shared fakes and helpers for the unit tests."""

import asyncio
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from hc.core.types import Message, ModelResponse, ToolCall, Usage
from hc.policy.permissions import Decision, Verdict
from hc.providers.base import ModelRequest, StreamEvent
from hc.providers.scripted import ScriptedProvider
from hc.runtime.loop import AgentLoop
from hc.session.store import MemoryStore
from hc.tools.base import Effect, Tool, ToolContext, ToolOutput, ToolRegistry, text_output
from hc.tools.executor import Prepared, ToolExecutor

CTX = ToolContext(workspace=Path("/nonexistent"), session_id="test")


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


class RecordingSink:
    def __init__(self) -> None:
        self.streamed: list[StreamEvent] = []
        self.notes: list[str] = []
        self.refusals: list[str | None] = []
        self.finished: list[str] = []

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

    async def usage(self, usage: Usage, cost_usd: float) -> None:
        pass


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
