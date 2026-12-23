"""Running each task several times, every time in a fresh copy of its repository."""

import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from hc.config import Profile, SandboxSettings
from hc.core.errors import HarnessError, ProviderUnavailable
from hc.core.types import Frozen, ToolCall
from hc.evaluation.tasks import Task, copy_repo, judge
from hc.evaluation.trajectory import findings
from hc.policy.permissions import Mode
from hc.providers.base import Provider, StreamEvent
from hc.runtime.agent import new_session, open_agent
from hc.runtime.sink import StepReport
from hc.sandbox.bwrap import BwrapSandbox
from hc.session.wire import WireMode
from hc.telemetry.steps import step_records
from hc.tools.base import ToolOutput

NEEDED = "python -m pytest --version && ruff --version"


class RunResult(Frozen):
    task: str
    run: int
    solved: bool
    reasons: tuple[str, ...]  # why it is not solved
    end: str  # how the turn ended
    error: str | None = None  # the harness or the server failed, so the run says nothing
    steps: int
    calls: int
    failed_calls: int
    output_tokens: int
    seconds: float
    cost_usd: float
    changed: tuple[str, ...]
    findings: tuple[str, ...]  # about how it was done; they do not count against it
    workspace: Path  # as the agent left it
    session: Path  # for `hc inspect`


class Quiet:
    """An `EventSink` for runs that nobody watches."""

    async def stream(self, event: StreamEvent) -> None: ...
    async def tool_started(self, call: ToolCall) -> None: ...
    async def tool_finished(self, call_id: str, out: ToolOutput) -> None: ...
    async def note(self, text: str) -> None: ...
    async def refusal(self, category: str | None) -> None: ...
    async def step(self, report: StepReport) -> None: ...


def sandbox_settings() -> SandboxSettings:
    """The same for everyone, whatever their configuration says, so that results compare. The
    harness's own environment has the tools that the tasks need."""
    return SandboxSettings(read_only=(Path(sys.prefix),))


async def run_suite(
    tasks: Sequence[Task],
    profile: Profile,
    runs: int,
    folder: Path,
    *,
    done: Callable[[RunResult], None],
    warn: Callable[[str], None],
    wire: WireMode = "on",
    provider: Callable[[Task, int], Provider] | None = None,
) -> None:
    """Calls `done` after each run. The first run of all tasks comes before the second of any, so
    that an evaluation that is stopped early still says something about each."""
    check = BwrapSandbox(read_only=sandbox_settings().read_only)
    check.check(folder)
    tools = await check.run_alone(["bash", "-c", NEEDED], workspace=folder)
    if tools.exit_code:
        why = tools.err.decode(errors="replace").strip()
        raise HarnessError(f"the tasks need pytest and ruff, so run `uv sync` first: {why}")
    warned: set[str] = set()

    def warn_once(text: str) -> None:
        if text not in warned:
            warned.add(text)
            warn(text)

    number = 0
    for run in range(1, runs + 1):
        for task in tasks:
            number += 1
            workspace = folder / "work" / f"{number:03}"  # the model sees it, so no task name
            model = provider(task, run) if provider else None
            done(await run_task(task, run, profile, workspace, check, warn_once, wire, model))


async def run_task(
    task: Task,
    run: int,
    profile: Profile,
    workspace: Path,
    check: BwrapSandbox,
    warn: Callable[[str], None],
    wire: WireMode,
    provider: Provider | None,
) -> RunResult:
    copy_repo(task.repo, workspace)
    sessions = workspace.parents[1] / "sessions"
    store = new_session(sessions, workspace, _for_run(profile, task, run))
    end, error, seconds = "error", None, 0.0
    try:
        agent = open_agent(
            store,
            _for_run(profile, task, run),
            Mode.AUTONOMOUS,
            Quiet(),
            sandbox=sandbox_settings(),
            wire=wire,
            provider=provider,
        )
    except BaseException:
        store.close()
        raise
    try:
        for warning in await agent.prepare():  # loads the model, which is not part of the run
            warn(warning)
        started = time.monotonic()
        try:
            end = str(await agent.run(task.instruction))
        except ProviderUnavailable:
            raise  # the other runs would fail as well
        except HarnessError as problem:
            error = f"{type(problem).__name__}: {problem}"
        seconds = time.monotonic() - started
    finally:
        await agent.close()
    changed, reasons = await judge(task, workspace, check)
    records = step_records(store.events, profile.prices_per_mtok)
    return RunResult(
        task=task.name,
        run=run,
        solved=not reasons and error is None,
        reasons=tuple(reasons),
        end=end,
        error=error,
        steps=sum(record.step is not None for record in records),
        calls=sum(len(record.calls) for record in records),
        failed_calls=sum(sum(record.failed) for record in records),
        output_tokens=sum(record.usage.output_tokens for record in records),
        seconds=round(seconds, 1),
        cost_usd=sum(record.cost_usd for record in records),
        changed=tuple(changed),
        findings=tuple(findings(store.events)),
        workspace=workspace,
        session=store.folder,
    )


def _for_run(profile: Profile, task: Task, run: int) -> Profile:
    """With a fixed seed, the runs of a task would hardly differ. Counting up from the profile's
    makes them different, and gives run 2 of two evaluations the same seed."""
    limit = min(profile.max_turn_s or task.max_turn_s, task.max_turn_s)
    options = dict(profile.options)
    if "seed" in options:
        options["seed"] += run - 1
    return profile.model_copy(update={"max_turn_s": limit, "options": options})
