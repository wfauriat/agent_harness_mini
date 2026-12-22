from hc.context.manager import ContextBudget, project
from hc.core.types import Compaction, ModelStep, Role, StopReason, Usage, text_message
from hc.providers.base import ModelRequest
from hc.providers.scripted import answer, call, respond, tool_call
from hc.runtime.loop import Limits, TurnEnd
from tests.fakes import CTX, Harness, assert_every_call_answered

SMALL = {"context_window": 1000, "limits": Limits(max_output_tokens=200)}
SUMMARY = text_message(Role.USER, "summary")


class Compactor:
    def __init__(self, summary=SUMMARY) -> None:
        self.seen: list[ModelRequest] = []
        self.summary = summary

    async def __call__(self, request, events, ask, budget):
        self.seen.append(request)
        return Compaction(summary=self.summary, replaced_until=events[-1].id)


async def test_request_over_the_window_is_not_sent_but_compacted():
    compactor = Compactor()
    h = Harness([answer("ok")], compact=compactor, **SMALL)
    assert await h.loop.run_turn("x" * 6000, CTX) is TurnEnd.ANSWERED
    assert len(compactor.seen) == 1
    assert [r.messages for r in h.provider.requests] == [(SUMMARY,)]


async def test_request_that_cannot_be_made_to_fit_is_never_sent():
    too_long = text_message(Role.USER, "y" * 6000)
    for compactor in (None, Compactor(too_long)):
        h = Harness([answer("ok")], compact=compactor, **SMALL)
        assert await h.loop.run_turn("x" * 6000, CTX) is TurnEnd.CONTEXT_FULL
        assert h.provider.requests == []


async def test_compaction_starts_from_the_reported_size_and_after_the_results():
    # The text is tiny; only the usage reveals that the window is nearly full.
    big = respond(call("echo", text="a"), usage=Usage(input_tokens=590, output_tokens=20))
    compactor = Compactor()
    h = Harness([big, answer("ok")], compact=compactor, **SMALL)
    assert await h.loop.run_turn("go", CTX) is TurnEnd.ANSWERED
    assert len(compactor.seen) == 1
    assert_every_call_answered(compactor.seen[0].messages)


async def test_an_overflow_compacts_and_retries_once():
    def overflow():
        return respond(stop=StopReason.CONTEXT_OVERFLOW)

    h = Harness([overflow(), answer("ok")], compact=Compactor())
    assert await h.loop.run_turn("go", CTX) is TurnEnd.ANSWERED
    assert h.provider.requests[1].messages == (SUMMARY,)
    h = Harness([overflow(), overflow(), answer("no")], compact=Compactor())
    assert await h.loop.run_turn("go", CTX) is TurnEnd.CONTEXT_FULL
    assert len(h.provider.requests) == 2


async def test_a_larger_retry_never_asks_for_more_than_the_room_left():
    cut = respond(
        call("echo", text="a"),
        stop=StopReason.MAX_TOKENS,
        usage=Usage(input_tokens=400, output_tokens=200),
    )
    h = Harness([cut, answer("ok")], **SMALL)
    await h.loop.run_turn("go", CTX)
    # Doubling the cap would give 400, but the history already takes over 600 of 1,000.
    assert 200 < h.provider.requests[1].max_output_tokens < 400


async def test_exact_sizes_are_used_only_for_the_history_they_measured():
    h = Harness([tool_call("echo", text="a"), answer("ok")])
    await h.loop.run_turn("go", CTX)
    request, budget = h.provider.requests[1], ContextBudget(1000, 100)
    estimate = budget.used(request)
    step = next(e for e in h.store.events if isinstance(e, ModelStep))
    usage = Usage(input_tokens=5, cache_read_tokens=400, cache_write_tokens=50, output_tokens=45)
    budget.observe(h.provider.requests[0], step.response.model_copy(update={"usage": usage}))
    assert 500 < budget.used(request) < 560
    shorter = request.model_copy(update={"messages": (SUMMARY,)})
    assert budget.used(shorter) < estimate
    assert project(h.store.events)
