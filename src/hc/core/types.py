"""The neutral data model: parts, messages, responses and events."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class Frozen(BaseModel):
    """Fields cannot be reassigned. This is shallow: do not mutate a dict or list inside."""

    model_config = ConfigDict(frozen=True, extra="forbid")


# -- parts and messages ----------------------------------------------------


class TextPart(Frozen):
    type: Literal["text"] = "text"
    text: str


class ToolCall(Frozen):
    type: Literal["tool_call"] = "tool_call"
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str | None = None  # the original text, only if it could not be parsed


class ToolResult(Frozen):
    type: Literal["tool_result"] = "tool_result"
    call_id: str
    content: list[TextPart]
    is_error: bool = False


class OpaquePart(Frozen):
    """A vendor payload that is replayed verbatim and never interpreted."""

    type: Literal["opaque"] = "opaque"
    vendor: str
    kind: Literal["reasoning", "other"]
    payload: dict[str, Any]
    visible_text: str | None = None


Part = Annotated[TextPart | ToolCall | ToolResult | OpaquePart, Field(discriminator="type")]


class Role(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"  # all results of one round of calls
    SYSTEM = "system"  # operator notes appended during the session


class Message(Frozen):
    role: Role
    parts: tuple[Part, ...]
    vendor: str | None = None
    raw: tuple[dict[str, Any], ...] | None = None  # vendor content, for exact replay

    def tool_calls(self) -> list[ToolCall]:
        return [p for p in self.parts if isinstance(p, ToolCall)]

    def tool_results(self) -> list[ToolResult]:
        return [p for p in self.parts if isinstance(p, ToolResult)]

    def text(self) -> str:
        return "".join(p.text for p in self.parts if isinstance(p, TextPart))


def text_message(role: Role, text: str) -> Message:
    return Message(role=role, parts=(TextPart(text=text),))


# -- responses -------------------------------------------------------------


class StopReason(StrEnum):
    END_TURN = "end_turn"
    TOOL_USE = "tool_use"
    MAX_TOKENS = "max_tokens"
    PAUSED = "paused"
    REFUSAL = "refusal"
    CONTEXT_OVERFLOW = "context_overflow"
    OTHER = "other"


class Usage(Frozen):
    """Optional fields are None when the provider does not report them."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    prefill_ms: float | None = None
    decode_ms: float | None = None
    load_ms: float | None = None

    @property
    def prompt_tokens(self) -> int:
        """The whole prompt: cached tokens are reported apart from input_tokens."""
        return self.input_tokens + (self.cache_read_tokens or 0) + (self.cache_write_tokens or 0)


class ModelResponse(Frozen):
    message: Message
    stop: StopReason
    usage: Usage = Usage()
    request_id: str | None = None
    stop_detail: str | None = None
    latency_ms: int = 0  # this and ttft_ms are measured by the loop
    ttft_ms: int | None = None


# -- events ----------------------------------------------------------------


class EventBase(Frozen):
    id: str = Field(default_factory=lambda: uuid4().hex)
    at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    schema_version: int = 1


class UserInput(EventBase):
    kind: Literal["user_input"] = "user_input"
    message: Message  # the environment preamble may come before what the user typed

    @property
    def request(self) -> str:
        """What the user typed."""
        last = self.message.parts[-1]
        return last.text if isinstance(last, TextPart) else ""


class ModelStep(EventBase):
    kind: Literal["model_step"] = "model_step"
    response: ModelResponse
    model: str


class ToolRound(EventBase):
    kind: Literal["tool_round"] = "tool_round"
    message: Message
    durations_ms: dict[str, int]  # by call id; empty when nothing ran
    files_seen: dict[str, str] = {}  # content hashes of files read or written, by path


class SessionGrant(Frozen):
    tool: str
    pattern: str


class PermissionDecision(EventBase):
    kind: Literal["permission"] = "permission"
    call_id: str
    decision: Literal["allow", "deny", "ask_allowed", "ask_denied"]
    rule: str | None
    grant: SessionGrant | None = None  # what the user allowed for the rest of the session


class SystemNote(EventBase):
    kind: Literal["system_note"] = "system_note"
    message: Message


class Compaction(EventBase):
    kind: Literal["compaction"] = "compaction"
    summary: Message
    replaced_until: str  # id of the last event summarised
    usage: Usage | None = None  # of the request for the summary
    vendor_payload: dict[str, Any] | None = None


class Checkpoint(EventBase):
    kind: Literal["checkpoint"] = "checkpoint"
    snapshot_id: str


class FileSnapshot(EventBase):
    """A file as it was before a tool wrote to it."""

    kind: Literal["file_snapshot"] = "file_snapshot"
    path: str  # in the workspace
    blob: str | None  # None if there was no such file
    mode: int | None = None


class Interruption(EventBase):
    kind: Literal["interruption"] = "interruption"
    call_ids: tuple[str, ...]
    reason: str


class Rewind(EventBase):
    kind: Literal["rewind"] = "rewind"
    to_checkpoint: str  # snapshot_id of a Checkpoint


Event = Annotated[
    UserInput
    | ModelStep
    | ToolRound
    | PermissionDecision
    | SystemNote
    | Compaction
    | Checkpoint
    | FileSnapshot
    | Interruption
    | Rewind,
    Field(discriminator="kind"),
]
