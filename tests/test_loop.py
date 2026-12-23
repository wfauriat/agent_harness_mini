import asyncio

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from hc.context.manager import project
from hc.core.errors import HarnessBug, ProviderError, ProviderRateLimited
from hc.core.types import (
    Compaction,
    Message,
    ModelStep,
    Role,
    StopReason,
    TextPart,
    ToolResult,
    Usage,
    text_message,
)
from hc.providers.base import ReasoningDelta, TextDelta, ToolArgsDelta, ToolCallStarted
from hc.providers.scripted import answer, call, respond, thought, tool_call
from hc.runtime.loop import Limits, TurnEnd
from tests.fakes import CTX, Echo, Harness, assert_append_only, assert_every_call_answered


async def test_call_result_answer_gives_the_expected_projection():
    first, second, last = tool_call("echo", text="one"), tool_call("echo", text="two"), answer("ok")
    h = Harness([first, second, last])
    assert await h.loop.run_turn("go", CTX) is TurnEnd.ANSWERED

    def result(step, text):
        part = ToolResult(call_id=step.message.tool_calls()[0].id, content=[TextPart(text=text)])
        return Message(role=Role.TOOL, parts=(part,))

    assert project(h.store.events) == (
        text_message(Role.USER, "go"),
        first.message,
        result(first, "one"),
        second.message,
        result(second, "two"),
        last.message,
    )


async def test_requests_only_grow_across_steps_and_turns():
    h = Harness([tool_call("echo", text="a"), answer("one"), tool_call("nope"), answer("two")])
    await h.loop.run_turn("first", CTX)
    await h.loop.run_turn("second", CTX)
    assert [len(r.messages) for r in h.provider.requests] == [1, 3, 5, 7]
    assert_append_only(h.provider.requests)


async def test_bad_calls_reach_the_model_as_error_results():
    h = Harness([respond(call("nope"), call("echo", wrong=1)), answer("sorry")])
    assert await h.loop.run_turn("go", CTX) is TurnEnd.ANSWERED
    assert [r.is_error for r in h.provider.requests[1].messages[-1].tool_results()] == [True, True]


async def test_refusal_answers_its_calls_and_runs_nothing():
    echo = Echo()
    refusal = respond(
        call("echo", text="a"), call("echo", text="b"), stop=StopReason.REFUSAL, stop_detail="cyber"
    )
    h = Harness([refusal], [echo])
    assert await h.loop.run_turn("go", CTX) is TurnEnd.REFUSED
    assert h.sink.refusals == ["cyber"]
    assert echo.log == []
    assert_every_call_answered(project(h.store.events))


async def test_truncated_call_is_not_run_and_is_retried_with_more_room():
    echo = Echo()
    cut = [respond(call("echo", text="a"), stop=StopReason.MAX_TOKENS) for _ in range(3)]
    h = Harness(
        [*cut, answer("ok")], [echo], limits=Limits(max_output_tokens=100, hard_output_cap=300)
    )
    assert await h.loop.run_turn("go", CTX) is TurnEnd.ANSWERED
    assert echo.log == []
    assert [r.max_output_tokens for r in h.provider.requests] == [100, 200, 300, 300]
    assert_every_call_answered(project(h.store.events))


async def test_truncated_answer_is_reported():
    h = Harness([respond(TextPart(text="and then"), stop=StopReason.MAX_TOKENS)])
    assert await h.loop.run_turn("go", CTX) is TurnEnd.TRUNCATED
    assert "cut off" in h.sink.notes[0]


def only_reasoning():
    return respond(thought("Hm. " * 9), stop=StopReason.MAX_TOKENS)


async def test_a_step_of_nothing_but_reasoning_is_repeated_with_a_note():
    script = [only_reasoning(), tool_call("echo", text="a"), only_reasoning(), answer("Done.")]
    h = Harness(script)
    assert await h.loop.run_turn("go", CTX) is TurnEnd.ANSWERED
    assert [r.reasoning for r in h.provider.requests] == ["high"] * 4  # never twice in a row
    assert "Do not think it all through again" in h.provider.requests[1].messages[-1].text()
    assert len(h.sink.notes) == 2 and h.sink.notes[0].endswith("take the next step.")
    assert_append_only(h.provider.requests)


async def test_after_two_such_steps_one_goes_without_reasoning():
    cut = [only_reasoning(), only_reasoning()]
    h = Harness([*cut, tool_call("echo", text="a"), answer("Done.")])
    assert await h.loop.run_turn("go", CTX) is TurnEnd.ANSWERED
    assert [r.reasoning for r in h.provider.requests] == ["high", "high", "off", "high"]
    assert h.sink.notes[1].endswith("without thinking.")


async def test_reasoning_that_does_not_stop_ends_the_turn():
    h = Harness([only_reasoning() for _ in range(9)])
    assert await h.loop.run_turn("go", CTX) is TurnEnd.TRUNCATED
    assert len(h.provider.requests) == 3
    assert h.sink.notes[-1] == "The model used its whole output limit for reasoning."


async def test_an_overflow_does_not_bring_the_reasoning_back():
    async def compact(request, events, ask, budget):
        message = text_message(Role.USER, "summary")
        return Compaction(summary=message, replaced_until=events[-1].id)

    cut = [only_reasoning(), only_reasoning()]
    h = Harness([*cut, respond(stop=StopReason.CONTEXT_OVERFLOW), answer("Done.")], compact=compact)
    assert await h.loop.run_turn("go", CTX) is TurnEnd.ANSWERED
    assert [r.reasoning for r in h.provider.requests] == ["high", "high", "off", "off"]


async def test_pauses_resume_up_to_a_cap():
    def pause():
        return respond(TextPart(text="..."), stop=StopReason.PAUSED)

    h = Harness([pause(), answer("ok")])
    assert await h.loop.run_turn("go", CTX) is TurnEnd.ANSWERED
    h = Harness([pause() for _ in range(10)])
    assert await h.loop.run_turn("go", CTX) is TurnEnd.STOPPED
    assert len(h.provider.requests) == 6


async def test_overflow_ends_the_turn_and_adds_no_empty_message():
    h = Harness([respond(stop=StopReason.CONTEXT_OVERFLOW)])
    assert await h.loop.run_turn("go", CTX) is TurnEnd.CONTEXT_FULL
    assert len(project(h.store.events)) == 1


async def test_limits_stop_the_turn():
    def endless():
        return [tool_call("echo", text="a") for _ in range(10)]

    h = Harness(endless(), limits=Limits(max_steps=3))
    assert await h.loop.run_turn("go", CTX) is TurnEnd.STEP_LIMIT
    assert len(h.provider.requests) == 3
    h = Harness(endless(), limits=Limits(max_cost_usd=0.25), price=lambda usage: 0.1)
    assert await h.loop.run_turn("go", CTX) is TurnEnd.COST_LIMIT
    assert len(h.provider.requests) == 3
    # The cap is per session, so the next turn does not start.
    assert await h.loop.run_turn("again", CTX) is TurnEnd.COST_LIMIT
    assert len(h.provider.requests) == 3
    h = Harness(endless(), limits=Limits(max_turn_s=0))
    assert await h.loop.run_turn("go", CTX) is TurnEnd.TIME_LIMIT


async def test_rate_limits_wait_and_other_errors_stop_the_turn():
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    limited = ProviderRateLimited("slow down")
    h = Harness([limited, limited, answer("ok")], sleep=sleep)
    assert await h.loop.run_turn("go", CTX) is TurnEnd.ANSWERED
    assert len(waits) == 2 and waits[1] > waits[0]
    assert len(h.sink.notes) == 2

    h = Harness([limited] * 6, sleep=sleep)
    with pytest.raises(ProviderRateLimited):
        await h.loop.run_turn("go", CTX)
    h = Harness([HarnessBug("400"), answer("ok")])
    with pytest.raises(HarnessBug):
        await h.loop.run_turn("go", CTX)
    assert await h.loop.run_turn("again", CTX) is TurnEnd.ANSWERED


async def test_stream_without_a_response_is_a_provider_error():
    h = Harness([])

    async def broken(req):
        yield TextDelta(text="par")

    h.provider.stream = broken
    with pytest.raises(ProviderError, match="before the response was complete"):
        await h.loop.run_turn("go", CTX)


async def test_deltas_reach_the_sink_and_timings_are_measured():
    h = Harness(
        [respond(thought("hmm"), TextPart(text="a\nb"), call("echo", text="x")), answer("done")]
    )
    await h.loop.run_turn("go", CTX)
    kinds = [type(e) for e in h.sink.streamed[:5]]
    assert kinds == [ReasoningDelta, TextDelta, TextDelta, ToolCallStarted, ToolArgsDelta]
    step = next(e for e in h.store.events if isinstance(e, ModelStep))
    assert step.response.ttft_ms is not None
    assert step.response.usage == Usage(input_tokens=100, output_tokens=10)


async def test_cancelled_round_leaves_a_usable_session():
    hang = Echo()
    hang.timeout_s = 30
    h = Harness([tool_call("echo", text="hang"), answer("ok")], [hang])
    turn = asyncio.create_task(h.loop.run_turn("go", CTX))
    while not hang.log:
        await asyncio.sleep(0.001)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    assert_every_call_answered(project(h.store.events))
    assert await h.loop.run_turn("again", CTX) is TurnEnd.ANSWERED


CALLS = st.sampled_from([("echo", {"text": "a"}), ("echo", {"text": "crash"}), ("nope", {})])
STEPS = st.tuples(st.lists(CALLS, max_size=3), st.sampled_from(StopReason))


@settings(max_examples=100, deadline=None)
@given(st.lists(st.lists(STEPS, min_size=1, max_size=5), min_size=1, max_size=3))
def test_invariants_hold_for_any_sequence_of_stops(turns):
    async def play() -> None:
        h = Harness([])
        for steps in turns:
            h.provider.script[:] = [
                respond(*(call(name, **args) for name, args in calls), stop=stop)
                for calls, stop in steps
            ] + [answer("done")]
            await h.loop.run_turn("go", CTX)
            assert_every_call_answered(project(h.store.events))
        assert_append_only(h.provider.requests)

    asyncio.run(play())


async def test_an_empty_answer_is_questioned_once():
    empty = respond(thought("I should answer."), stop=StopReason.END_TURN)
    h = Harness([empty, answer("Done.")])
    assert await h.loop.run_turn("go", CTX) is TurnEnd.ANSWERED
    assert "Your last answer was empty" in project(h.store.events)[-2].text()
    h = Harness([empty, tool_call("echo", text="a"), empty])
    assert await h.loop.run_turn("go", CTX) is TurnEnd.STOPPED
    assert h.sink.notes == ["The model gave no answer."]
