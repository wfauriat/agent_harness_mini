from typing import Literal

from pydantic import Field

from hc.tools.base import Args, Effect, Tool, ToolContext, ToolOutput, text_output

MARKS = {"pending": "[ ]", "in_progress": "[>]", "done": "[x]"}


class TodoItem(Args):
    text: str
    status: Literal["pending", "in_progress", "done"] = "pending"


class TodoArgs(Args):
    items: list[TodoItem] = Field(description="The whole list; it replaces the previous one")


class Todo(Tool[TodoArgs]):
    """Keeps no state: the current list is the last successful call in the event log."""

    name = "todo"
    description = (
        "Write the task list that the user sees. Use it for work with three or more steps, and "
        "update it when a step is done."
    )
    input_model = TodoArgs
    effect = Effect.NONE

    async def run(self, args: TodoArgs, ctx: ToolContext) -> ToolOutput:
        rows = [f"{MARKS[item.status]} {item.text}" for item in args.items]
        return text_output("\n".join(rows) or "The task list is empty.")
