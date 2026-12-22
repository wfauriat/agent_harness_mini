"""The tool interface, the registry and argument validation."""

import difflib
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Flag, auto
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from hc.core.types import Frozen, TextPart, ToolCall
from hc.providers.base import ToolSpec
from hc.sandbox.base import Sandbox
from hc.session.blobs import BlobStore
from hc.session.checkpoints import Checkpoints
from hc.tools.files import FileTracker


class Effect(Flag):
    """What a tool can do to the world; drives permissions and scheduling."""

    NONE = 0
    READ = auto()
    WRITE = auto()
    EXECUTE = auto()
    NETWORK = auto()
    INTERACT = auto()


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolContext:
    """What a tool may use. M6 adds the diagnostics service."""

    workspace: Path
    session_id: str
    sandbox: Sandbox
    files: FileTracker
    checkpoints: Checkpoints
    blobs: BlobStore
    max_output_chars: int = 30_000  # lowered for models with a small context window


class Args(BaseModel):
    """Base class for tool arguments: an unknown field is an error, not a silent surprise."""

    model_config = ConfigDict(extra="forbid")


class ToolOutput(Frozen):
    content: tuple[TextPart, ...]
    is_error: bool = False
    display: str | None = None  # richer rendering for the interface, such as a diff


def text_output(text: str, display: str | None = None) -> ToolOutput:
    return ToolOutput(content=(text_part(text),), display=display)


def error_output(text: str) -> ToolOutput:
    return ToolOutput(content=(text_part(text),), is_error=True)


def text_part(text: str) -> TextPart:
    """File names that are not UTF-8 hold characters that no request can carry."""
    return TextPart(text=text.encode(errors="replace").decode())


def unified_diff(before: str, after: str, name: str) -> str:
    lines = difflib.unified_diff(
        before.splitlines(), after.splitlines(), f"a/{name}", f"b/{name}", lineterm=""
    )
    return "\n".join(lines)


def simple_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Without `$ref`s, which some servers drop, and without pydantic's generated titles."""
    definitions = schema.get("$defs", {})

    def simplify(node: Any, is_properties: bool = False) -> Any:
        if isinstance(node, list):
            return [simplify(item) for item in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            target = definitions[node["$ref"].rsplit("/", 1)[-1]]
            return simplify(target | {k: v for k, v in node.items() if k != "$ref"})
        return {
            key: simplify(value, key == "properties" and not is_properties)
            for key, value in node.items()
            if is_properties or key not in ("title", "$defs")
        }

    return simplify(schema)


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
            input_schema=simple_schema(self.input_model.model_json_schema()),
        )

    def output_budget(self, ctx: ToolContext) -> int:
        return min(self.max_output_chars, ctx.max_output_chars)

    def problem(self, args: In, ctx: ToolContext) -> str | None:
        """Why the call would fail as things are now, if that is known without running it."""
        return None

    def preview(self, args: In, ctx: ToolContext) -> str | None:
        """What the call would change, such as a diff, for the user to approve."""
        return None

    @abstractmethod
    async def run(self, args: In, ctx: ToolContext) -> ToolOutput: ...


class ToolRegistry:
    def __init__(
        self, tools: list[Tool[Any]], descriptions: Mapping[str, str] | None = None
    ) -> None:
        """`descriptions` replace those of the tools they name, for another kind of model."""
        self._tools = {t.name: t for t in tools}
        if len(self._tools) != len(tools):
            raise ValueError("two tools have the same name")
        self._descriptions = dict(descriptions or {})

    @property
    def names(self) -> list[str]:
        return sorted(self._tools)

    def specs(self) -> tuple[ToolSpec, ...]:
        """In a fixed order, because it is part of the cached prompt prefix."""
        specs = (self._tools[name].spec() for name in self.names)
        return tuple(
            spec.model_copy(update={"description": self._descriptions[spec.name]})
            if spec.name in self._descriptions
            else spec
            for spec in specs
        )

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
