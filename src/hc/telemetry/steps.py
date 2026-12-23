"""What each request to the model cost and how it ended, read from the event log."""

from collections.abc import Sequence

from hc.core.types import (
    Checkpoint,
    Compaction,
    Event,
    Frozen,
    ModelStep,
    Rewind,
    StopReason,
    ToolRound,
    Usage,
)

MILLION = 1_000_000


class Prices(Frozen):
    """In dollars per million tokens."""

    input: float
    output: float
    cache_write: float
    cache_read: float

    def cost(self, usage: Usage) -> float:
        return (
            usage.input_tokens * self.input
            + usage.output_tokens * self.output
            + (usage.cache_write_tokens or 0) * self.cache_write
            + (usage.cache_read_tokens or 0) * self.cache_read
        ) / MILLION


class StepRecord(Frozen):
    turn: int  # as `hc undo` counts them
    step: int | None  # None for a summary, which is a request on the side
    usage: Usage
    latency_ms: int | None = None
    ttft_ms: int | None = None
    stop: StopReason | None = None
    cost_usd: float = 0.0
    calls: tuple[str, ...] = ()  # names of the tools
    failed: tuple[bool, ...] = ()  # for each call; shorter if results are missing
    undone: bool = False


def step_records(events: Sequence[Event], prices: Prices | None = None) -> list[StepRecord]:
    """Every request that was answered, also in turns that were undone: they were paid for too."""
    records: list[StepRecord] = []
    live: list[tuple[str, int]] = []  # checkpoint of each turn that counts, and its first record
    step = 0
    for event in events:
        match event:
            case Checkpoint():
                live.append((event.snapshot_id, len(records)))
                step = 0
            case Rewind():
                position = [name for name, _ in live].index(event.to_checkpoint)
                start = live[position][1]
                del live[position:]
                records[start:] = [r.model_copy(update={"undone": True}) for r in records[start:]]
            case ModelStep(response=response):
                step += 1
                records.append(
                    StepRecord(
                        turn=len(live),
                        step=step,
                        usage=response.usage,
                        latency_ms=response.latency_ms,
                        ttft_ms=response.ttft_ms,
                        stop=response.stop,
                        cost_usd=prices.cost(response.usage) if prices else 0.0,
                        calls=tuple(call.name for call in response.message.tool_calls()),
                    )
                )
            case Compaction(usage=Usage() as usage):
                cost = prices.cost(usage) if prices else 0.0
                records.append(StepRecord(turn=len(live), step=None, usage=usage, cost_usd=cost))
            case ToolRound() if records:
                failed = tuple(result.is_error for result in event.message.tool_results())
                records[-1] = records[-1].model_copy(update={"failed": failed})
            case _:
                pass
    return records
