"""The tool interface, the registry and argument validation."""

from abc import ABC, abstractmethod
from enum import Flag, auto
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from hc.core.types import Frozen, TextPart, ToolCall
from hc.providers.base import ToolSpec


class Effect(Flag):
    """What a tool can do to the world; drives permissions and scheduling."""

    NONE = 0
    READ = auto()
    WRITE = auto()
    EXECUTE = auto()
    NETWORK = auto()
    INTERACT = auto()


class ToolContext(Frozen):
    """What a tool may use. Later milestones add the sandbox, read tracker and so on."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    workspace: Path
    session_id: str


class ToolOutput(Frozen):
    content: tuple[TextPart, ...]
    is_error: bool = False
    display: str | None = None  # richer rendering for the interface, such as a diff


def text_output(text: str) -> ToolOutput:
    return ToolOutput(content=(TextPart(text=text),))


def error_output(text: str) -> ToolOutput:
    return ToolOutput(content=(TextPart(text=text),), is_error=True)


class Tool[In: BaseModel](ABC):
    name: str
    description: str
    input_model: type[In]
    effect: Effect
    parallel_safe: bool = False
    timeout_s: float = 120.0
    max_output_chars: int = 30_000

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.name,
            description=self.description,
            input_schema=self.input_model.model_json_schema(),
        )

    @abstractmethod
    async def run(self, args: In, ctx: ToolContext) -> ToolOutput: ...


class ToolRegistry:
    def __init__(self, tools: list[Tool[Any]]) -> None:
        self._tools = {t.name: t for t in tools}
        if len(self._tools) != len(tools):
            raise ValueError("two tools have the same name")

    @property
    def names(self) -> list[str]:
        return sorted(self._tools)

    def specs(self) -> tuple[ToolSpec, ...]:
        """In a fixed order, because it is part of the cached prompt prefix."""
        return tuple(self._tools[name].spec() for name in self.names)

    def get(self, name: str) -> Tool[Any] | None:
        return self._tools.get(name)


def validate_call(tool: Tool[Any], call: ToolCall) -> BaseModel | ToolOutput:
    """The validated arguments, or an error result that tells the model what to fix."""
    if call.raw_arguments is not None:
        return error_output(
            f"The arguments for {tool.name} are not a valid JSON object: "
            f"{call.raw_arguments[:2000]}"
        )
    try:
        return tool.input_model.model_validate(call.arguments)
    except ValidationError as error:
        problems = [
            f"- {'.'.join(map(str, e['loc'])) or 'arguments'}: {e['msg']}" for e in error.errors()
        ]
        return error_output("\n".join([f"Invalid arguments for {tool.name}:", *problems]))
