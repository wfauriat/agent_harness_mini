"""The provider port: a neutral request in, a stream of neutral events out."""

from collections.abc import AsyncIterator
from typing import Any, Literal, Protocol

from hc.core.types import Frozen, Message, ModelResponse

Reasoning = Literal["off", "low", "medium", "high", "xhigh", "max"]


class Capabilities(Frozen):
    context_window: int  # what the harness budgets against
    reasoning_visibility: Literal["raw", "summary", "none"]
    reasoning_replay: Literal["template", "signed_verbatim", "none"]
    cache: Literal["implicit_prefix", "explicit_breakpoints", "none"]
    sampling_controls: bool
    logprobs: bool
    phase_timings: bool
    max_parallel_sessions: int | None


class ToolSpec(Frozen):
    name: str
    description: str
    input_schema: dict[str, Any]
    stream_input: bool = False


class ModelRequest(Frozen):
    model: str
    system: str  # frozen for the session
    tools: tuple[ToolSpec, ...]  # frozen for the session, sorted by name
    messages: tuple[Message, ...]  # projection of the event log
    max_output_tokens: int
    reasoning: Reasoning
    options: dict[str, Any] = {}


class TextDelta(Frozen):
    kind: Literal["text"] = "text"
    text: str


class ReasoningDelta(Frozen):
    kind: Literal["reasoning"] = "reasoning"
    text: str


class ToolCallStarted(Frozen):
    kind: Literal["tool_start"] = "tool_start"
    call_id: str
    name: str


class ToolArgsDelta(Frozen):
    kind: Literal["tool_args"] = "tool_args"
    call_id: str
    fragment: str  # partial JSON, for display only


class Completed(Frozen):
    kind: Literal["completed"] = "completed"
    response: ModelResponse


StreamEvent = TextDelta | ReasoningDelta | ToolCallStarted | ToolArgsDelta | Completed


class Provider(Protocol):
    name: str
    capabilities: Capabilities

    def stream(self, req: ModelRequest) -> AsyncIterator[StreamEvent]: ...
