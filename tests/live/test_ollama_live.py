"""Run with `uv run pytest -m ollama tests/live`. Needs the local server and qwen3:8b."""

from pathlib import Path

import pytest

from hc.config import load_profile
from hc.context.manager import ContextBudget, project
from hc.core.types import (
    Message,
    ModelResponse,
    ModelStep,
    Role,
    StopReason,
    TextPart,
    ToolCall,
    ToolResult,
    ToolRound,
    text_message,
)
from hc.providers.base import Completed, ModelRequest, ReasoningDelta, TextDelta
from hc.providers.ollama import OllamaProvider
from hc.runtime.loop import AgentLoop, Limits, TurnEnd
from hc.session.store import MemoryStore
from hc.tools.base import ToolRegistry
from hc.tools.executor import ToolExecutor
from tests.fakes import CTX, AllowAllPolicy, Echo, RecordingSink

pytestmark = pytest.mark.ollama
PROFILE = load_profile("local")
PROVIDER = OllamaProvider(num_ctx=PROFILE.options["num_ctx"])


def request(text: str) -> ModelRequest:
    return ModelRequest(
        model=PROFILE.model,
        system="Be brief.",
        tools=(),
        messages=(text_message(Role.USER, text),),
        max_output_tokens=1000,
        reasoning=PROFILE.reasoning,
        options=PROFILE.options,
    )


async def last_response(asked: ModelRequest) -> ModelResponse:
    last = [event async for event in PROVIDER.stream(asked)][-1]
    assert isinstance(last, Completed)
    return last.response


async def test_reasoning_and_text_stream_with_timings():
    events = [e async for e in PROVIDER.stream(request("What is 12 + 30?"))]
    last = events[-1]
    assert isinstance(last, Completed)
    assert sum(isinstance(e, ReasoningDelta) for e in events) > 1
    assert sum(isinstance(e, TextDelta) for e in events) > 1
    assert "42" in last.response.message.text()
    usage = last.response.usage
    print(usage)
    assert usage.input_tokens and usage.output_tokens
    assert usage.prefill_ms and usage.decode_ms


async def test_oversized_prompt_is_an_overflow():
    events = [e async for e in PROVIDER.stream(request("x = 7919\n" * 12_000))]
    assert isinstance(events[0], Completed)
    assert events[0].response.stop is StopReason.CONTEXT_OVERFLOW


async def test_a_tool_round_through_the_loop():
    echo = Echo("read_secret")
    echo.description = "Returns the secret for a key. Pass the key as text."
    sink, store = RecordingSink(), MemoryStore()
    loop = AgentLoop(
        provider=PROVIDER,
        model=PROFILE.model,
        system="Use the tools you are given.",
        executor=ToolExecutor(ToolRegistry([echo]), AllowAllPolicy(), sink),
        store=store,
        sink=sink,
        limits=Limits(max_steps=5, max_output_tokens=1000),
        reasoning=PROFILE.reasoning,
        options=PROFILE.options,
    )
    end = await loop.run_turn("Look up the secret for key K7Q and tell me what it is.", CTX)
    assert end is TurnEnd.ANSWERED
    rounds = [e for e in store.events if isinstance(e, ToolRound)]
    result = rounds[0].message.parts[0]
    assert isinstance(result, ToolResult) and not result.is_error
    assert "K7Q" in project(store.events)[-1].text()
    steps = [e.response.usage for e in store.events if isinstance(e, ModelStep)]
    assert steps[1].input_tokens > steps[0].input_tokens


async def test_estimates_of_code_are_not_too_low():
    shop = Path(__file__).parents[2] / "examples/toy_repo/shop"
    code = "\n".join(p.read_text() for p in sorted(shop.glob("*.py")))
    asked = request(code + "\nReply ok.").model_copy(update={"reasoning": "off"})
    first = await last_response(asked)
    budget = ContextBudget(PROVIDER.num_ctx, 1000)
    cold = budget.used(asked)
    budget.observe(asked, first)
    more = text_message(Role.USER, code + "\nReply ok again.")
    longer = asked.model_copy(update={"messages": (*asked.messages, first.message, more)})
    warm, second = budget.used(longer), await last_response(longer)
    print("cold", cold, first.usage.prompt_tokens, "warm", warm, second.usage.prompt_tokens)
    for estimate, real in (
        (cold, first.usage.prompt_tokens),
        (warm, second.usage.prompt_tokens),
    ):
        assert real <= estimate < 2 * real


async def test_replayed_calls_reach_the_model():
    """The calls of a message with text: the model must be able to say what it called."""
    parts = (
        TextPart(text="Reading both files."),
        ToolCall(id="1", name="read_file", arguments={"path": "walrus.py"}),
        ToolCall(id="2", name="read_file", arguments={"path": "otter.py"}),
    )
    empty = [TextPart(text="(empty file)")]
    history = (
        text_message(Role.USER, "Read the two files."),
        Message(role=Role.ASSISTANT, parts=parts),
        Message(
            role=Role.TOOL,
            parts=(ToolResult(call_id="1", content=empty), ToolResult(call_id="2", content=empty)),
        ),
        text_message(Role.USER, "Which two paths did you read? Name them."),
    )
    asked = request("").model_copy(update={"messages": history, "reasoning": "off"})
    text = (await last_response(asked)).message.text()
    print(text)
    assert "walrus.py" in text and "otter.py" in text
