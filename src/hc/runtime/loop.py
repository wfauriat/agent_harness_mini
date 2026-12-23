"""The agent loop: a state machine driven by normalised stop reasons."""

import asyncio
import random
import time
from collections.abc import Awaitable, Callable, Iterator, Sequence
from enum import StrEnum
from typing import Any
from uuid import uuid4

from hc.context.compaction import Compactor, Preamble
from hc.context.manager import ContextBudget, project
from hc.context.notes import NotePolicy, TurnState, current_todo
from hc.core.errors import ProviderError, ProviderRateLimited
from hc.core.log import live_events
from hc.core.types import (
    Checkpoint,
    Compaction,
    Event,
    Frozen,
    Interruption,
    Message,
    ModelResponse,
    ModelStep,
    Role,
    StopReason,
    SystemNote,
    TextPart,
    ToolCall,
    ToolResult,
    ToolRound,
    Usage,
    UserInput,
    text_message,
)
from hc.providers.base import Completed, ModelRequest, Provider, Reasoning
from hc.runtime.runaway import Runaway
from hc.runtime.sink import EventSink, StepReport
from hc.session.store import SessionStore
from hc.tools.base import Effect, ToolContext, error_output
from hc.tools.executor import Progress, ToolExecutor, as_result

MAX_RESUMES = 5
EMPTY_ANSWER = (
    "Your last answer was empty: it had neither text nor a tool call. Go on with the task, or tell "
    "the user the result."
)
ONLY_REASONING = (
    "Your last answer used up its whole output limit with reasoning, before it came to a tool call "
    "or an answer. That reasoning is lost. Do not think it all through again: take the next step "
    "now, with one tool call or a short answer."
)
MAX_LOST = 2  # the step after that many goes without reasoning
MAX_RATE_LIMIT_WAITS = 5


class Limits(Frozen):
    max_steps: int = 40  # per turn
    max_cost_usd: float | None = None  # per session
    max_turn_s: float | None = None  # checked between steps
    max_output_tokens: int = 4096
    hard_output_cap: int = 8192  # for the retry after a truncated tool call


class TurnEnd(StrEnum):
    ANSWERED = "answered"
    TRUNCATED = "truncated"
    REFUSED = "refused"
    CONTEXT_FULL = "context_full"
    STOPPED = "stopped"  # an unexpected stop reason, or too many pauses
    RUNAWAY = "runaway"  # the same call again and again
    STEP_LIMIT = "step_limit"
    COST_LIMIT = "cost_limit"
    TIME_LIMIT = "time_limit"


class AgentLoop:
    def __init__(
        self,
        *,
        provider: Provider,
        model: str,
        system: str,
        executor: ToolExecutor,
        store: SessionStore,
        sink: EventSink,
        limits: Limits | None = None,
        reasoning: Reasoning = "high",
        options: dict[str, Any] | None = None,
        compact: Compactor | None = None,
        compaction_threshold: float = 0.8,
        preamble: Preamble | None = None,
        price: Callable[[Usage], float] = lambda usage: 0.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.provider = provider
        self.model = model
        self.system = system
        self.tools = executor.registry.specs()
        self.executor = executor
        self.store = store
        self.sink = sink
        self.limits = limits or Limits()
        self.reasoning: Reasoning = reasoning
        self.options = options or {}
        self.compact = compact
        self.preamble = preamble  # put before the first request
        self.budget = ContextBudget(
            window=provider.capabilities.context_window,
            reserve=self.limits.max_output_tokens,
            threshold=compaction_threshold,
            drops_reasoning=provider.capabilities.reasoning_replay == "template",
        )
        self.price = price
        self.sleep = sleep
        self.cost_usd = sum(map(price, _usages(store.events)))
        self.recall()
        self._turn = self._step = 0
        self._unfinished: list[str] = []

    def recall(self) -> None:
        """Rebuild from the log what depends on the conversation, after a resume or an undo."""
        self.notes = NotePolicy()
        self.budget.recall(self.store.events)

    async def run_turn(self, user_text: str, ctx: ToolContext) -> TurnEnd:
        """Cancel the task to interrupt the turn: the conversation stays valid."""
        self._unfinished = []
        try:
            return await self._run_turn(user_text, ctx)
        except asyncio.CancelledError:
            self.store.append(Interruption(call_ids=tuple(self._unfinished), reason="user"))
            raise
        finally:
            self.store.flush_durably(self.cost_usd)

    async def _run_turn(self, user_text: str, ctx: ToolContext) -> TurnEnd:
        # Before the request, so that undoing the turn removes the request as well.
        interrupted = _cut_off(self.store.events)
        self.store.append(Checkpoint(snapshot_id=uuid4().hex))
        self._turn = sum(isinstance(e, Checkpoint) for e in live_events(self.store.events))
        await self._record_input(user_text)
        started = time.monotonic()
        steps = resumes = 0
        overflowed = reminded = False
        lost = 0  # steps in a row that were nothing but reasoning
        runaway = Runaway()
        output_cap = self.limits.max_output_tokens
        while True:
            if reached := self._limit_reached(steps, time.monotonic() - started):
                await self.sink.note(f"Stopped: {reached.replace('_', ' ')} reached.")
                return reached
            steps += 1
            self._step = steps
            self._append_notes(steps, runaway, ctx, interrupted=interrupted and steps == 1)
            if self.budget.needs_compaction(self._request()) and await self._compact(ctx):
                self._append_notes(steps, runaway, ctx, compacted=True)
            request = self._request()
            if not self.budget.fits(request):
                return await self._context_full()
            room = self.budget.room(request)
            request = request.model_copy(update={"max_output_tokens": min(output_cap, room)})
            if lost == MAX_LOST:
                request = request.model_copy(update={"reasoning": "off"})
            response = await self._model_step(request)
            calls = response.message.tool_calls()
            if calls or response.message.text().strip():
                lost = 0
            match response.stop:
                case StopReason.TOOL_USE | StopReason.END_TURN if calls:
                    await self._tool_round(calls, runaway, ctx)
                    if runaway.must_stop:
                        await self.sink.note("Stopped: the model keeps making the same call.")
                        return TurnEnd.RUNAWAY
                case StopReason.END_TURN if response.message.text().strip():
                    return TurnEnd.ANSWERED
                case StopReason.END_TURN:
                    if reminded:
                        await self.sink.note("The model gave no answer.")
                        return TurnEnd.STOPPED
                    reminded = True
                    note = text_message(Role.SYSTEM, EMPTY_ANSWER)
                    self.store.append(SystemNote(message=note))
                case StopReason.MAX_TOKENS if calls:
                    # A truncated call can still parse, as a valid but shortened object.
                    self._answer_unrun(
                        calls,
                        "Not run: the output limit was reached while writing this call. "
                        "Split large content into smaller steps.",
                    )
                    output_cap = max(output_cap, min(output_cap * 2, self.limits.hard_output_cap))
                case StopReason.MAX_TOKENS if response.message.text().strip():
                    await self.sink.note("The answer was cut off at the output limit.")
                    return TurnEnd.TRUNCATED
                case StopReason.MAX_TOKENS:
                    text = "The model used its whole output limit for reasoning."
                    if lost == MAX_LOST:
                        await self.sink.note(text)
                        return TurnEnd.TRUNCATED
                    lost += 1
                    how = " without thinking" if lost == MAX_LOST else ""
                    await self.sink.note(f"{text} It is asked to take the next step{how}.")
                    note = text_message(Role.SYSTEM, ONLY_REASONING)
                    self.store.append(SystemNote(message=note))
                case StopReason.PAUSED if not calls and resumes < MAX_RESUMES:
                    resumes += 1  # the unchanged history is sent again
                case StopReason.REFUSAL:
                    self._answer_unrun(calls, "Not run: the response was declined.")
                    await self.sink.refusal(response.stop_detail)
                    return TurnEnd.REFUSED
                case StopReason.CONTEXT_OVERFLOW:
                    # The estimate was too low. Compact and try again, once per turn.
                    self._answer_unrun(calls, "Not run: the context window is full.")
                    if overflowed or not await self._compact(ctx):
                        return await self._context_full()
                    overflowed = True
                    self._append_notes(steps, runaway, ctx, compacted=True)
                case _:
                    self._answer_unrun(calls, "Not run: the response ended unexpectedly.")
                    detail = f" ({response.stop_detail})" if response.stop_detail else ""
                    await self.sink.note(f"The model stopped: {response.stop}{detail}.")
                    return TurnEnd.STOPPED

    def _limit_reached(self, steps: int, elapsed_s: float) -> TurnEnd | None:
        limits = self.limits
        if steps >= limits.max_steps:
            return TurnEnd.STEP_LIMIT
        if limits.max_cost_usd is not None and self.cost_usd >= limits.max_cost_usd:
            return TurnEnd.COST_LIMIT
        if limits.max_turn_s is not None and elapsed_s >= limits.max_turn_s:
            return TurnEnd.TIME_LIMIT
        return None

    async def _context_full(self) -> TurnEnd:
        await self.sink.note("The conversation no longer fits the context window.")
        return TurnEnd.CONTEXT_FULL

    def _request(self) -> ModelRequest:
        return ModelRequest(
            model=self.model,
            system=self.system,
            tools=self.tools,
            messages=project(self.store.events),
            max_output_tokens=self.limits.max_output_tokens,
            reasoning=self.reasoning,
            options=self.options,
        )

    async def _record_input(self, user_text: str) -> None:
        parts = [TextPart(text=user_text)]
        if self.preamble and not project(self.store.events):
            parts.insert(0, TextPart(text=await self.preamble() + "\n\n"))
        self.store.append(UserInput(message=Message(role=Role.USER, parts=tuple(parts))))

    def _append_notes(
        self,
        step: int,
        runaway: Runaway,
        ctx: ToolContext,
        *,
        compacted: bool = False,
        interrupted: bool = False,
    ) -> None:
        state = TurnState(
            changed_files=tuple(ctx.files.changed(ctx.workspace.resolve())),
            step=step,
            max_steps=self.limits.max_steps,
            repeated=runaway.repeated,
            failing=runaway.failing,
            compacted=compacted,
            interrupted=interrupted,
            todo=current_todo(self.store.events) if compacted else None,
        )
        if notes := self.notes.due(state):
            text = "\n\n".join(note.text for note in notes)
            self.store.append(SystemNote(message=text_message(Role.SYSTEM, text)))

    async def _compact(self, ctx: ToolContext) -> bool:
        """Runs between steps only, when every call has its result."""
        if self.compact is None:
            return False
        await self.sink.note("The context window is filling up; summarising the session.")
        done = await self.compact(self._request(), self.store.events, self._ask, self.budget)
        self.store.append(done)
        self.budget.compacted(self._request())
        ctx.files.recall(self.store.events)  # the model no longer has the files in view
        return True

    async def _ask(self, request: ModelRequest) -> ModelResponse:
        """A request on the side: its answer is neither shown nor part of the conversation."""
        response = await self._stream_with_waits(request, shown=False)
        await self._report(response, summary=True)
        return response

    async def _report(self, response: ModelResponse, *, summary: bool = False) -> None:
        cost = self.price(response.usage)
        self.cost_usd += cost
        await self.sink.step(
            StepReport(
                usage=response.usage,
                cost_usd=cost,
                stop=response.stop,
                turn=self._turn,
                step=self._step,
                max_steps=self.limits.max_steps,
                latency_ms=response.latency_ms,
                ttft_ms=response.ttft_ms,
                context_tokens=response.usage.prompt_tokens + response.usage.output_tokens,
                window=self.budget.window,
                summary=summary,
            )
        )

    async def _model_step(self, request: ModelRequest) -> ModelResponse:
        response = await self._stream_with_waits(request)
        self.store.append(ModelStep(response=response, model=self.model))
        self.budget.observe(request, response)
        await self._report(response)
        return response

    async def _stream_with_waits(
        self, request: ModelRequest, *, shown: bool = True
    ) -> ModelResponse:
        waits = 0
        while True:
            try:
                return await self._stream(request, shown)
            except ProviderRateLimited:
                if waits == MAX_RATE_LIMIT_WAITS:
                    raise
                delay = 5 * 2**waits * random.uniform(0.8, 1.2)
                waits += 1
                await self.sink.note(f"Rate limited; trying again in {delay:.0f} s.")
                await self.sleep(delay)

    async def _stream(self, request: ModelRequest, shown: bool) -> ModelResponse:
        started = time.monotonic()
        ttft_ms: int | None = None

        def elapsed_ms() -> int:
            return int((time.monotonic() - started) * 1000)

        response: ModelResponse | None = None
        async for event in self.provider.stream(request):
            if isinstance(event, Completed):
                response = event.response
                continue
            if ttft_ms is None:
                ttft_ms = elapsed_ms()
            if shown:
                await self.sink.stream(event)
        if response is None:
            raise ProviderError("the stream ended before the response was complete")
        return response.model_copy(update={"latency_ms": elapsed_ms(), "ttft_ms": ttft_ms})

    async def _tool_round(self, calls: list[ToolCall], runaway: Runaway, ctx: ToolContext) -> None:
        progress = Progress()
        try:
            message, durations = await self.executor.run_round(calls, ctx, progress)
        except BaseException as error:  # never leave a call without a result
            by_user = isinstance(error, asyncio.CancelledError)
            message = self._cut_round(calls, progress, by_user)
            self._record_round(message, progress.durations_ms, ctx)
            raise
        self._record_round(message, durations, ctx)
        for call, result in zip(calls, message.tool_results(), strict=True):
            tool = self.executor.registry.get(call.name)
            writes = tool is not None and bool(tool.effect & Effect.WRITE)
            runaway.record(call, result, writes=writes)

    def _record_round(self, message: Message, durations: dict[str, int], ctx: ToolContext) -> None:
        seen = ctx.files.take_new()
        self.store.append(ToolRound(message=message, durations_ms=durations, files_seen=seen))

    def _cut_round(self, calls: list[ToolCall], progress: Progress, by_user: bool) -> Message:
        """The results that there are, and for the other calls what is known about them."""
        results: list[ToolResult] = []
        for position, call in enumerate(calls):
            if result := progress.results.get(position):
                results.append(result)
                continue
            self._unfinished.append(call.id)
            if position not in progress.started:
                text = f"Not run: {'interrupted by the user' if by_user else 'the round failed'}."
            elif not by_user:
                text = "Outcome unknown: the round was cut short."
            else:
                text = "Interrupted while running; its effects may be partial."
                tool = self.executor.registry.get(call.name)
                if tool and tool.effect & Effect.EXECUTE:
                    text += " The shell was restarted: its directory and variables are lost."
            results.append(as_result(call, error_output(text)))
        return Message(role=Role.TOOL, parts=tuple(results))

    def _answer_unrun(self, calls: list[ToolCall], reason: str) -> None:
        if calls:
            results = tuple(as_result(call, error_output(reason)) for call in calls)
            message = Message(role=Role.TOOL, parts=results)
            self.store.append(ToolRound(message=message, durations_ms={}))


def _cut_off(events: Sequence[Event]) -> bool:
    """Whether the last turn was interrupted while the model was answering. When a call was
    interrupted, its result says so already."""
    last = next((e for e in reversed(live_events(events)) if not isinstance(e, SystemNote)), None)
    return isinstance(last, Interruption) and not last.call_ids


def _usages(events: Sequence[Event]) -> Iterator[Usage]:
    """Of every request that was paid for, including those of undone turns."""
    for event in events:
        if isinstance(event, ModelStep):
            yield event.response.usage
        elif isinstance(event, Compaction) and event.usage:
            yield event.usage
