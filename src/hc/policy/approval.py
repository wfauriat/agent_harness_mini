"""Asking the user. The terminal's side of this port arrives in M7."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Protocol

from hc.core.types import Frozen
from hc.policy.bash_analysis import analyse

if TYPE_CHECKING:
    from hc.tools.base import ToolContext
    from hc.tools.executor import Prepared

Risk = Literal["low", "medium", "high"]

# For the risk label only. No decision may depend on a list of dangerous commands.
STRIKING = {
    "rm", "mv", "dd", "truncate", "shred", "chmod", "chown", "kill", "pkill", "sudo", "su",
    "curl", "wget", "ssh", "scp", "rsync",
}  # fmt: skip


class ApprovalRequest(Frozen):
    call_id: str
    tool: str
    summary: str
    detail: str  # the diff of an edit, or the whole command
    risk: Risk
    session_scope: str  # what "allow for the session" would allow


class ApprovalResponse(Frozen):
    choice: Literal["allow_once", "allow_session", "deny"]
    feedback: str | None = None  # passed on to the model


class ApprovalPort(Protocol):
    async def request(self, requests: list[ApprovalRequest]) -> dict[str, ApprovalResponse]:
        """One answer per call id. A call without an answer is denied."""
        ...


def visible(text: str) -> str:
    """Invisible and control characters spelled out: they could hide part of a command."""
    return "".join(c if c in "\n\t" or c.isprintable() else ascii(c)[1:-1] for c in text)


def describe(p: Prepared, ctx: ToolContext) -> ApprovalRequest:
    """What will happen, from the validated arguments; never the model's account of it."""
    assert p.tool is not None and p.args is not None
    command = getattr(p.args, "command", None)
    if isinstance(command, str):
        folder = ctx.sandbox.directory or ctx.workspace.resolve()
        how = "Run in the background" if getattr(p.args, "background", False) else "Run"
        summary, detail = f"{how} in {folder}", command
        scope = "this exact command, in this directory"
        risk = _risk(command)
    else:
        path = getattr(p.args, "path", None)
        summary = f"{p.tool.name} {path}" if path else p.tool.name
        detail = p.tool.preview(p.args, ctx) or p.args.model_dump_json(indent=2)
        scope = f"{p.tool.name} on {path}" if path else "this exact call"
        risk = "low" if path else "medium"  # an edit can be undone
    return ApprovalRequest(
        call_id=p.call.id,
        tool=p.tool.name,
        summary=visible(summary),
        detail=visible(detail),
        risk=risk,
        session_scope=visible(scope),
    )


def _risk(command: str) -> Risk:
    analysis = analyse(command)
    striking = any(c.words[0].rpartition("/")[2] in STRIKING for c in analysis.commands)
    return "high" if analysis.opaque or striking else "medium"
