import pytest
from pydantic import TypeAdapter, ValidationError

from hc.context.manager import project
from hc.core.types import (
    Checkpoint,
    Compaction,
    Event,
    FileSnapshot,
    Interruption,
    Message,
    ModelStep,
    PermissionDecision,
    Rewind,
    Role,
    SessionGrant,
    SystemNote,
    ToolResult,
    ToolRound,
    UserInput,
    text_message,
)
from hc.providers.scripted import call, respond, thought

USER = text_message(Role.USER, "hi")
CALL = call("echo", text="é", nested={"b": [1, None], "a": 2.5})
RESPONSE = respond(thought("hmm"), CALL)
RESULTS = Message(role=Role.TOOL, parts=(ToolResult(call_id=CALL.id, content=[]),))

ONE_OF_EACH: list[Event] = [
    UserInput(message=USER),
    ModelStep(response=RESPONSE, model="m"),
    PermissionDecision(
        call_id=CALL.id, decision="allow", rule=None, grant=SessionGrant(tool="bash", pattern="x")
    ),
    ToolRound(message=RESULTS, durations_ms={CALL.id: 3}, files_seen={"/a": "hash"}),
    SystemNote(message=text_message(Role.SYSTEM, "note")),
    Interruption(call_ids=(CALL.id,), reason="ctrl-c"),
    Checkpoint(snapshot_id="s"),
    FileSnapshot(path="a", blob="hash", mode=0o644),
    Compaction(summary=USER, replaced_until="x"),
    Rewind(to_checkpoint="s"),
]


@pytest.mark.parametrize("event", ONE_OF_EACH, ids=lambda e: e.kind)
def test_events_survive_json(event: Event):
    adapter: TypeAdapter[Event] = TypeAdapter(Event)
    assert adapter.validate_json(adapter.dump_json(event)) == event


def test_unknown_fields_and_reassignment_are_rejected():
    with pytest.raises(ValidationError):
        Message.model_validate({"role": "user", "parts": [], "rolle": 1})
    with pytest.raises(ValidationError):
        USER.role = Role.TOOL  # pyright: ignore[reportAttributeAccessIssue]


def test_projection_skips_audit_events():
    assert project(ONE_OF_EACH[:6]) == (
        USER,
        RESPONSE.message,
        RESULTS,
        text_message(Role.SYSTEM, "note"),
    )


def test_projection_starts_at_the_last_compaction():
    summary = text_message(Role.USER, "summary")
    later = text_message(Role.USER, "later")
    events = [
        UserInput(message=USER),
        Compaction(summary=summary, replaced_until="x"),
        UserInput(message=later),
    ]
    assert project(events) == (summary, later)


def test_projection_rewinds_to_a_checkpoint_even_across_a_compaction():
    events = [
        UserInput(message=USER),
        Checkpoint(snapshot_id="s"),
        UserInput(message=text_message(Role.USER, "undone")),
        Compaction(summary=text_message(Role.USER, "summary"), replaced_until="x"),
        Rewind(to_checkpoint="s"),
    ]
    assert project(events) == (USER,)
