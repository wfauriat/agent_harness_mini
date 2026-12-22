"""The port through which the loop reports to an interface."""

from typing import Protocol

from hc.core.types import Frozen, StopReason, ToolCall, Usage
from hc.providers.base import StreamEvent
from hc.tools.base import ToolOutput


class StepReport(Frozen):
    """One answer of the model."""

    usage: Usage
    cost_usd: float
    stop: StopReason
    turn: int
    step: int
    max_steps: int
    latency_ms: int
    ttft_ms: int | None
    context_tokens: int  # taken by the conversation now
    window: int
    summary: bool = False  # a request on the side, for a compaction


class EventSink(Protocol):
    async def stream(self, event: StreamEvent) -> None: ...
    async def tool_started(self, call: ToolCall) -> None: ...
    async def tool_finished(self, call_id: str, out: ToolOutput) -> None: ...
    async def note(self, text: str) -> None: ...
    async def refusal(self, category: str | None) -> None: ...
    async def step(self, report: StepReport) -> None: ...
