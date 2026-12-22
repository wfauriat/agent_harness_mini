"""Continuing a session in a new process."""

from hc.context.manager import project
from hc.core.types import Message, Role, SystemNote, ToolCall, ToolRound, text_message
from hc.policy.permissions import PermissionEngine
from hc.session.store import SessionStore
from hc.tools.base import ToolContext, error_output
from hc.tools.executor import as_result

UNKNOWN = (
    "The harness stopped while this call was in progress; its outcome is unknown. Check the "
    "state before continuing."
)
NEW_SHELL = text_message(
    Role.SYSTEM,
    "The session was resumed. The shell starts again in the workspace root: its directory, "
    "variables and background commands are gone, and files may have changed.",
)


def resume(store: SessionStore, ctx: ToolContext, engine: PermissionEngine) -> list[ToolCall]:
    """Rebuild what is not in the log itself. Create the loop afterwards.

    Returns the calls whose outcome is unknown, for the user to hear about.
    """
    engine.recall(store.events)
    ctx.files.recall(store.events)
    messages = project(store.events)
    if not messages:
        return []
    unanswered = messages[-1].tool_calls()
    if unanswered:
        results = tuple(as_result(call, error_output(UNKNOWN)) for call in unanswered)
        store.append(ToolRound(message=Message(role=Role.TOOL, parts=results), durations_ms={}))
    used_shell = any(call.name == "bash" for m in messages for call in m.tool_calls())
    if used_shell and messages[-1] != NEW_SHELL:
        store.append(SystemNote(message=NEW_SHELL))
    store.flush_durably()
    return unanswered
