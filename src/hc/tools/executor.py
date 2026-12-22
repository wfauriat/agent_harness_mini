"""Prepare, decide and execute one round of tool calls."""

import asyncio
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from hc.core.errors import HarnessError
from hc.core.types import Message, Role, ToolCall, ToolResult
from hc.policy.permissions import Decision, PermissionPolicy
from hc.runtime.hooks import HookBlocked, HookBus
from hc.runtime.sink import EventSink
from hc.tools.base import (
    Tool,
    ToolContext,
    ToolOutput,
    ToolRegistry,
    error_output,
    validate_call,
)
from hc.tools.shaping import shape_output

HOOK_TIMEOUT_S = 10.0


@dataclass(frozen=True, slots=True)
class Prepared:
    """A call after lookup and validation. Either `error` is set, or `tool` and `args` are."""

    call: ToolCall
    tool: Tool[Any] | None = None
    args: BaseModel | None = None
    error: ToolOutput | None = None


@dataclass(slots=True)
class Progress:
    """How far a round has come, by position: what an interruption leaves to be answered."""

    started: set[int] = field(default_factory=set)
    results: dict[int, ToolResult] = field(default_factory=dict)
    durations_ms: dict[str, int] = field(default_factory=dict)


def as_result(call: ToolCall, out: ToolOutput) -> ToolResult:
    return ToolResult(call_id=call.id, content=list(out.content), is_error=out.is_error)


def ordered_batches[P: Prepared](prepared: Sequence[P]) -> list[list[P]]:
    """Consecutive parallel-safe calls form one batch; every other call runs alone."""
    batches: list[list[P]] = []
    previous_safe = False
    for p in prepared:
        safe = p.error is None and p.tool is not None and p.tool.parallel_safe
        if safe and previous_safe:
            batches[-1].append(p)
        else:
            batches.append([p])
        previous_safe = safe
    return batches


class ToolExecutor:
    def __init__(
        self,
        registry: ToolRegistry,
        policy: PermissionPolicy,
        sink: EventSink,
        hooks: HookBus | None = None,
    ) -> None:
        self.registry = registry
        self.policy = policy
        self.sink = sink
        self.hooks = hooks or HookBus()

    def prepare(self, call: ToolCall) -> Prepared:
        tool = self.registry.get(call.name)
        if tool is None:
            known = ", ".join(self.registry.names)
            return Prepared(
                call, error=error_output(f"Unknown tool {call.name!r}. Available tools: {known}.")
            )
        args = validate_call(tool, call)
        if isinstance(args, ToolOutput):
            return Prepared(call, tool, error=args)
        return Prepared(call, tool, args)

    async def run_round(
        self, calls: Sequence[ToolCall], ctx: ToolContext, progress: Progress | None = None
    ) -> tuple[Message, dict[str, int]]:
        prepared: list[Prepared] = []
        seen: set[str] = set()
        for call in calls:
            # Decisions are keyed by id, so a repeated id could borrow another call's approval.
            if call.id in seen:
                prepared.append(Prepared(call, error=error_output("Not run: repeated call id.")))
            else:
                prepared.append(self.prepare(call))
            seen.add(call.id)
        decisions = await self.policy.decide_round([p for p in prepared if p.error is None], ctx)
        return await self.execute(prepared, decisions, ctx, progress)

    async def execute(
        self,
        prepared: Sequence[Prepared],
        decisions: Mapping[str, Decision],
        ctx: ToolContext,
        progress: Progress | None = None,
    ) -> tuple[Message, dict[str, int]]:
        """Run calls whose decisions are already made. Asks nobody."""
        done = progress or Progress()

        async def one(position: int, p: Prepared) -> None:
            started = time.monotonic()
            await self.sink.tool_started(p.call)
            done.started.add(position)
            out = await self._run_one(p, decisions.get(p.call.id), ctx)
            done.results[position] = as_result(p.call, out)
            done.durations_ms[p.call.id] = int((time.monotonic() - started) * 1000)
            await self.sink.tool_finished(p.call.id, out)

        position = 0
        for batch in ordered_batches(prepared):
            async with asyncio.TaskGroup() as group:
                for p in batch:
                    group.create_task(one(position, p))
                    position += 1
        results = tuple(done.results[i] for i in range(len(prepared)))
        return Message(role=Role.TOOL, parts=results), done.durations_ms

    async def _run_one(
        self, p: Prepared, decision: Decision | None, ctx: ToolContext
    ) -> ToolOutput:
        if p.error is not None:
            return p.error
        if decision is None or not decision.allowed:
            message = decision.message_for_model if decision else ""
            return error_output(message or "Not permitted.")
        assert p.tool is not None and p.args is not None
        deadline = asyncio.timeout(p.tool.timeout_s)
        try:
            async with deadline:
                for hook in self.hooks.pre:
                    await hook(p.tool, p.args, ctx)
                out = await p.tool.run(p.args, ctx)
        except HookBlocked as error:
            out = error_output(f"{p.tool.name} was blocked: {error}")
        except HarnessError as error:  # its message is meant to be read
            out = error_output(f"{p.tool.name} failed: {error}")
        except Exception as error:  # a failing tool is a result; cancellation still propagates
            if deadline.expired():
                out = error_output(f"{p.tool.name} timed out after {p.tool.timeout_s:g} s.")
            else:
                out = error_output(f"{p.tool.name} failed: {type(error).__name__}: {error}")
        for hook in self.hooks.post:
            try:
                async with asyncio.timeout(HOOK_TIMEOUT_S):
                    out = await hook(p.tool, p.args, out, ctx) or out
            except Exception as error:  # the call itself was done, so its result stands
                await self.sink.note(f"A check after {p.tool.name} failed: {error!r}")
        return shape_output(out, p.tool.output_budget(ctx), ctx.blobs)
