import json
from pathlib import Path

import httpx
import pytest

from hc.core.errors import HarnessBug, ProviderError, ProviderRateLimited, ProviderUnavailable
from hc.core.types import (
    Message,
    ModelResponse,
    OpaquePart,
    Role,
    StopReason,
    TextPart,
    ToolCall,
    ToolResult,
    text_message,
)
from hc.providers.base import (
    Completed,
    ModelRequest,
    ReasoningDelta,
    TextDelta,
    ToolCallStarted,
    ToolSpec,
)
from hc.providers.ollama import OllamaProvider, render_messages

FIXTURES = Path(__file__).parent / "fixtures/ollama"
GOLDEN = Path(__file__).parent / "golden/ollama_request.json"
SPEC = ToolSpec(name="read_file", description="Read a file.", input_schema={"type": "object"})
REQUEST = ModelRequest(
    model="qwen3:8b",
    system="Be brief.",
    tools=(SPEC,),
    messages=(text_message(Role.USER, "hi"),),
    max_output_tokens=100,
    reasoning="high",
    options={"seed": 0},
)


def provider(handler) -> OllamaProvider:
    return OllamaProvider(num_ctx=8192, transport=httpx.MockTransport(handler))


def replying(text: str, status: int = 200) -> OllamaProvider:
    return provider(lambda request: httpx.Response(status, text=text))


async def play(source: OllamaProvider, request: ModelRequest = REQUEST):
    *deltas, last = [event async for event in source.stream(request)]
    assert isinstance(last, Completed)
    return deltas, last.response


async def play_fixture(name: str):
    return await play(replying((FIXTURES / f"{name}.ndjson").read_text()))


def lines(*messages: dict, reason: str = "stop") -> str:
    chunks = [{"message": m, "done": False} for m in messages]
    return "\n".join(map(json.dumps, [*chunks, {"done": True, "done_reason": reason}]))


# -- recordings ------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "stop", "calls", "tokens"),
    [
        ("tool_call", StopReason.TOOL_USE, ["a.py"], (162, 148)),
        ("parallel_tool_calls", StopReason.TOOL_USE, ["a.py", "b.py"], (163, 144)),
        ("tool_answer", StopReason.END_TURN, [], (326, 100)),
        ("thinking", StopReason.END_TURN, [], (22, 511)),
        ("no_thinking", StopReason.END_TURN, [], (28, 23)),
    ],
)
async def test_recordings_convert(name, stop, calls, tokens):
    deltas, response = await play_fixture(name)
    assert response.stop is stop
    assert [c.arguments["path"] for c in response.message.tool_calls()] == calls
    usage = response.usage
    assert (usage.input_tokens, usage.output_tokens) == tokens
    assert usage.prefill_ms and usage.decode_ms and usage.load_ms
    assert usage.cache_read_tokens is None

    thinking = "".join(d.text for d in deltas if isinstance(d, ReasoningDelta))
    reasoning = [p for p in response.message.parts if isinstance(p, OpaquePart)]
    assert "".join(p.visible_text or "" for p in reasoning) == thinking
    assert bool(thinking) == (name != "no_thinking")
    assert "".join(d.text for d in deltas if isinstance(d, TextDelta)) == response.message.text()
    started = [d.call_id for d in deltas if isinstance(d, ToolCallStarted)]
    assert started == [c.id for c in response.message.tool_calls()]


async def test_replay_equals_what_the_server_accepted_in_the_recording():
    _, response = await play_fixture("tool_call")
    recorded = json.loads((FIXTURES / "tool_answer.request.json").read_text())["messages"][2]
    assert render_messages([response.message]) == [recorded]


# -- rendering -------------------------------------------------------------


def native(vendor: str = "ollama", **raw) -> Message:
    calls = tuple(
        ToolCall(id=c["id"], name=c["function"]["name"], arguments=c["function"]["arguments"])
        for c in raw.get("tool_calls", [])
    )
    return Message(role=Role.ASSISTANT, parts=calls, vendor=vendor, raw=(raw,))


def read(id: str, path: str) -> dict:
    return {"id": id, "function": {"name": "read_file", "arguments": {"path": path}}}


def results(*items: ToolResult) -> Message:
    return Message(role=Role.TOOL, parts=items)


def test_golden_request():
    """After an intended change, delete the golden file and run the test twice."""
    ok = [TextPart(text="x = 1")]
    foreign = Message(
        role=Role.ASSISTANT,
        vendor="anthropic",
        raw=({"signature": "secret"},),
        parts=(
            OpaquePart(vendor="anthropic", kind="reasoning", payload={"signature": "secret"}),
            TextPart(text="Reading."),
            ToolCall(id="f", name="read_file", arguments={"path": "é.py"}),
        ),
    )
    request = REQUEST.model_copy(
        update={
            "messages": (
                text_message(Role.USER, "Read the files."),
                native(content="", thinking="one call", tool_calls=[read("1", "a.py")]),
                results(ToolResult(call_id="1", content=ok)),
                native(content="\n\n", thinking="blank text", tool_calls=[read("2", "b.py")]),
                results(ToolResult(call_id="2", content=[TextPart(text="gone")], is_error=True)),
                native(content="Both.", tool_calls=[read("3", "c.py"), read("4", "d.py")]),
                results(ToolResult(call_id="3", content=ok), ToolResult(call_id="4", content=ok)),
                text_message(Role.SYSTEM, "Step budget at 80%."),
                foreign,
                results(ToolResult(call_id="f", content=ok)),
            )
        }
    )
    body = OllamaProvider(num_ctx=8192).request_body(request)
    if not GOLDEN.exists():
        GOLDEN.write_text(json.dumps(body, indent=2, ensure_ascii=False) + "\n")
        pytest.fail("golden file written; review it and run again")
    assert body == json.loads(GOLDEN.read_text())


def test_reasoning_off_and_a_changed_window():
    source = OllamaProvider(num_ctx=8192)
    off = REQUEST.model_copy(update={"reasoning": "off", "tools": ()})
    assert source.request_body(off)["think"] is False
    assert "tools" not in source.request_body(off)
    with pytest.raises(HarnessBug, match="num_ctx"):
        source.request_body(REQUEST.model_copy(update={"options": {"num_ctx": 4096}}))


# -- edge cases ------------------------------------------------------------


async def test_missing_ids_are_synthesised():
    nameless = {"function": {"name": "read_file", "arguments": {}}}
    _, response = await play(replying(lines({"tool_calls": [nameless, nameless]})))
    assert [c.id for c in response.message.tool_calls()] == ["call_1_0", "call_1_1"]


async def test_calls_left_in_the_text_are_recovered():
    good = '<tool_call>\n{"name": "read_file", "arguments": {"path": "a.py"}}\n</tool_call>'
    bad = '<tool_call>\n{"name": "read_file", "arguments": {"path": a.py}}\n</tool_call>'
    _, response = await play(replying(lines({"content": "Look:\n"}, {"content": good + bad})))
    first, second = response.message.tool_calls()
    assert response.stop is StopReason.TOOL_USE
    assert (first.name, first.arguments, first.raw_arguments) == (
        "read_file", {"path": "a.py"}, None,
    )  # fmt: skip
    assert second.name == "read_file" and "a.py}" in (second.raw_arguments or "")
    assert response.message.text() == "Look:\n"
    assert render_messages([response.message])[0]["content"] == f"Look:\n{good}{bad}"


async def test_a_call_at_the_end_of_the_reasoning_is_recovered():
    """Recorded: the model forgot to close its reasoning before the call."""
    deltas, response = await play_fixture("call_in_thinking")
    [found] = response.message.tool_calls()
    assert (found.name, found.arguments) == ("read_file", {"path": "shop/pricing.py"})
    assert response.stop is StopReason.TOOL_USE
    assert [d.call_id for d in deltas if isinstance(d, ToolCallStarted)] == [found.id]
    # It is sent back outside the reasoning, which the template drops in later turns.
    [native] = render_messages([response.message])
    assert native["thinking"].endswith("Let me read the file to locate that line.")
    assert native["content"].startswith("<tool_call>\n{") and "tool_calls" not in native


async def test_a_call_that_is_only_thought_about_does_not_run():
    block = '<tool_call>\n{"name": "bash", "arguments": {"command": "rm x"}}\n</tool_call>'
    for message in (
        {"thinking": f"I could do {block} but that is wrong.", "content": ""},
        {"thinking": f"I will not do {block}", "content": "Shall I delete x?"},
        {"thinking": block.removesuffix("</tool_call>"), "content": ""},
    ):
        _, response = await play(replying(lines(message)))
        assert response.message.tool_calls() == []
        assert render_messages([response.message])[0]["thinking"] == message["thinking"]


async def test_stop_reasons():
    async def stop(reason: str) -> ModelResponse:
        return (await play(replying(lines({"content": "a"}, reason=reason))))[1]

    assert (await stop("length")).stop is StopReason.MAX_TOKENS
    other = await stop("unload")
    assert (other.stop, other.stop_detail) == (StopReason.OTHER, "unload")


async def test_overflow_is_a_stop_reason():
    text = '{"error":"the input length exceeds the context length"}'
    deltas, response = await play(replying(text, 400))
    assert (deltas, response.stop) == ([], StopReason.CONTEXT_OVERFLOW)


@pytest.mark.parametrize(
    ("status", "text", "error", "message"),
    [
        (400, "bad schema", HarnessBug, "bad schema"),
        (404, "model not found", ProviderError, "ollama pull qwen3:8b"),
        (503, "server busy", ProviderRateLimited, "busy"),
        (500, "crash", ProviderError, "crash"),
        (200, '{"error": "runner died"}', ProviderError, "runner died"),
        (200, '{"message": {"content": "a"}}', ProviderError, "before the response was complete"),
        (200, "<html>", ProviderError, "not JSON"),
    ],
)
async def test_errors_are_translated(status, text, error, message):
    with pytest.raises(error, match=message):
        await play(replying(text, status))


async def test_unreachable_server():
    def refuse(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(ProviderUnavailable, match="ollama serve"):
        await play(provider(refuse))
