"""A provider that replays predetermined responses, for tests."""

import itertools
import json
from collections.abc import AsyncIterator, Iterable
from typing import Any

from hc.core.errors import HarnessBug
from hc.core.types import (
    Message,
    ModelResponse,
    OpaquePart,
    Part,
    Role,
    StopReason,
    TextPart,
    ToolCall,
    Usage,
)
from hc.providers.base import (
    Capabilities,
    Completed,
    ModelRequest,
    ReasoningDelta,
    StreamEvent,
    TextDelta,
    ToolArgsDelta,
    ToolCallStarted,
)

_ids = itertools.count(1)


def call(name: str, /, **arguments: Any) -> ToolCall:
    return ToolCall(id=f"call_{next(_ids)}", name=name, arguments=arguments)


def thought(text: str) -> OpaquePart:
    return OpaquePart(
        vendor="scripted", kind="reasoning", payload={"thinking": text}, visible_text=text
    )


def respond(*parts: Part, stop: StopReason | None = None, **fields: Any) -> ModelResponse:
    """A response made of any parts. The stop reason follows from them unless given."""
    message = Message(role=Role.ASSISTANT, parts=parts, vendor="scripted")
    if stop is None:
        stop = StopReason.TOOL_USE if message.tool_calls() else StopReason.END_TURN
    fields.setdefault("usage", Usage(input_tokens=100, output_tokens=10))
    return ModelResponse(message=message, stop=stop, **fields)


def tool_call(name: str, /, **arguments: Any) -> ModelResponse:
    return respond(call(name, **arguments))


def answer(text: str) -> ModelResponse:
    return respond(TextPart(text=text))


class ScriptedProvider:
    name = "scripted"

    def __init__(
        self, script: Iterable[ModelResponse | Exception], *, context_window: int = 200_000
    ) -> None:
        self.script = list(script)
        self.requests: list[ModelRequest] = []
        self.capabilities = Capabilities(
            context_window=context_window,
            reasoning_visibility="raw",
            reasoning_replay="none",
            cache="none",
            sampling_controls=False,
            logprobs=False,
            phase_timings=False,
            max_parallel_sessions=None,
        )

    async def stream(self, req: ModelRequest) -> AsyncIterator[StreamEvent]:
        self.requests.append(req)
        if not self.script:
            raise HarnessBug("the script has no response left")
        response = self.script.pop(0)
        if isinstance(response, Exception):
            raise response
        for part in response.message.parts:
            match part:
                case TextPart(text=text):
                    for piece in text.splitlines(keepends=True):
                        yield TextDelta(text=piece)
                case OpaquePart(kind="reasoning", visible_text=str(text)):
                    yield ReasoningDelta(text=text)
                case ToolCall():
                    yield ToolCallStarted(call_id=part.id, name=part.name)
                    yield ToolArgsDelta(call_id=part.id, fragment=json.dumps(part.arguments))
        yield Completed(response=response)
