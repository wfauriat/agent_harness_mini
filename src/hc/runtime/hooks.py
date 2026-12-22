"""Code that runs around every tool call."""

from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import BaseModel

from hc.core.errors import HarnessError
from hc.tools.base import Tool, ToolContext, ToolOutput

type PreHook = Callable[[Tool[Any], BaseModel, ToolContext], Awaitable[None]]
type PostHook = Callable[
    [Tool[Any], BaseModel, ToolOutput, ToolContext], Awaitable[ToolOutput | None]
]


class HookBlocked(HarnessError):
    """Raised by a pre-hook to refuse a call. The model sees the message."""


class HookBus:
    """A pre-hook may block a call that was permitted. A post-hook may return a changed output."""

    def __init__(self) -> None:
        self.pre: list[PreHook] = []
        self.post: list[PostHook] = []
