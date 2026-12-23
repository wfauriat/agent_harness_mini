"""What the runs of an evaluation add up to."""

import json
import math
from collections.abc import Sequence
from pathlib import Path
from statistics import fmean
from typing import Any

from hc.config import Profile
from hc.context.prompts import load_prompt
from hc.evaluation.runner import RunResult
from hc.policy.approval import visible
from hc.ui.table import table

HEADER = ("task", "solved", "rate", "95% interval", "steps", "seconds", "failed calls", "$ each")


def interval(solved: int, runs: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson's interval for a success rate. It stays sensible for few runs, and for rates of 0
    and 1, where the usual formula gives a width of zero."""
    if not runs:
        return 0.0, 1.0
    rate = solved / runs
    middle = rate + z * z / (2 * runs)
    spread = z * math.sqrt(rate * (1 - rate) / runs + z * z / (4 * runs * runs))
    scale = 1 + z * z / runs
    return max(0.0, (middle - spread) / scale), min(1.0, (middle + spread) / scale)


def summary(name: str, results: Sequence[RunResult]) -> dict[str, Any]:
    """Runs in which the harness or the server failed are counted apart: they do not say whether
    the agent can do the task."""
    valid = [r for r in results if r.error is None]
    solved = sum(r.solved for r in valid)
    low, high = interval(solved, len(valid))
    calls = sum(r.calls for r in valid)

    def mean(values: list[float]) -> float | None:
        return fmean(values) if values else None

    return {
        "task": name,
        "runs": len(valid),
        "errors": len(results) - len(valid),
        "solved": solved,
        "rate": solved / len(valid) if valid else None,
        "interval": [low, high],
        "mean_steps": mean([r.steps for r in valid]),
        "mean_seconds": mean([r.seconds for r in valid]),
        "failed_calls": sum(r.failed_calls for r in valid) / calls if calls else None,
        "cost_per_solved": sum(r.cost_usd for r in results) / solved if solved else None,
    }


def summaries(results: Sequence[RunResult]) -> list[dict[str, Any]]:
    """One for each task, and one for all together if there are several."""
    tasks = dict.fromkeys(r.task for r in results)
    rows = [summary(task, [r for r in results if r.task == task]) for task in tasks]
    return rows + [summary("all", results)] if len(rows) > 1 else rows


def report(results: Sequence[RunResult]) -> str:
    def show(value: float | None, form: str) -> str:
        return "" if value is None else format(value, form)

    rows = []
    for s in summaries(results):
        low, high = s["interval"]
        cost = s["cost_per_solved"]
        rows.append(
            (
                s["task"],
                f"{s['solved']}/{s['runs']}",
                show(s["rate"], ".0%"),
                f"{low:.0%} to {high:.0%}" if s["runs"] else "",
                show(s["mean_steps"], ".1f"),
                show(s["mean_seconds"], ".0f"),
                show(s["failed_calls"], ".0%"),
                show(cost, ".4f") if cost else "",
            )
        )
    lines = [table(HEADER, rows, left=("task",))]
    if errors := sum(r.error is not None for r in results):
        lines.append(f"{errors} runs are left out, because the harness or the server failed.")
    if notes := [line for r in results for line in _notes(r)]:
        lines += ["", *notes]
    return "\n".join(lines)


def save(
    path: Path, suite: Path, name: str, profile: Profile, results: Sequence[RunResult]
) -> None:
    """Everything that is needed to compare this evaluation with another one."""
    data = {
        "suite": str(suite),
        "profile": {"name": name} | profile.model_dump(mode="json"),
        "prompt": load_prompt(profile.prompt_profile).id,
        "summary": summaries(results),
        "runs": [r.model_dump(mode="json") for r in results],
    }
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def _notes(result: RunResult) -> list[str]:
    """Of a run that was not solved, or where something is odd."""
    problems = [*([result.error] if result.error else result.reasons), *result.findings]
    if not problems:
        return []
    texts = [" | ".join(visible(p).split("\n")[-3:]) for p in problems]
    return [
        f"{result.task} {result.run}: {'solved, but' if result.solved else 'not solved'}",
        *(f"  - {text}" for text in texts),
        f"  hc inspect {result.session}",
    ]


def one_line(result: RunResult) -> str:
    outcome = "ERROR" if result.error else "solved" if result.solved else "not solved"
    text = f"{result.task} {result.run}: {outcome}, {result.steps} steps, {result.seconds:.0f} s"
    return text if result.end == "answered" else f"{text}, ended with {result.end}"
