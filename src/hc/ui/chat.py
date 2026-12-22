"""A conversation in the terminal.

The prompt is read outside the event loop, and each turn runs inside it. Python's own handling of
Ctrl-C then does what is wanted: at the prompt it clears the line, and during a turn it cancels the
turn, which leaves the conversation valid.
"""

import asyncio
import re

from hc.core.errors import HarnessError
from hc.policy.approval import visible
from hc.policy.permissions import Mode
from hc.providers.base import Reasoning
from hc.runtime.agent import Agent
from hc.runtime.loop import TurnEnd
from hc.session.checkpoints import Undone, turns
from hc.ui.keyboard import Keyboard
from hc.ui.terminal import Terminal

KNOWN = ("/mode", "/think", "/undo", "/help")
COMMANDS = """\
/mode plan|default|accept_edits|autonomous   what the agent may do without asking
/think on|off     whether the model thinks first (slower, more careful)
/undo [turn]      take back the last turn, or that turn and all later ones
/help             this list
/exit             leave; so do Ctrl-D, and Ctrl-C twice
Ctrl-C during a turn interrupts it. A line that ends with \\ goes on in the next one."""


class Chat:
    def __init__(
        self, runner: asyncio.Runner, agent: Agent, terminal: Terminal, keyboard: Keyboard
    ) -> None:
        self.runner = runner
        self.agent = agent
        self.terminal = terminal
        self.keyboard = keyboard
        self.thinking: Reasoning = agent.loop.reasoning if agent.loop.reasoning != "off" else "high"

    def run(self) -> None:
        interrupted = False
        while True:
            try:
                self.terminal.print()
                text = self.keyboard.ask("> ").strip()
            except EOFError:
                self.terminal.print()
                return
            except KeyboardInterrupt:
                if interrupted:
                    self.terminal.print()
                    return
                interrupted = True
                self.terminal.print("\n(Ctrl-C again to leave)", "dim")
                continue
            interrupted = False
            if text in ("/exit", "/quit"):
                return
            if not text:
                continue
            try:
                word = text.split()[0]
                if word in KNOWN or re.fullmatch(r"/\w*", text):  # "/tmp is full" is a message
                    self.command(text)
                else:
                    self.turn(text)
            except HarnessError as error:
                self.terminal.message(str(error))

    def turn(self, text: str) -> TurnEnd | None:
        """None if the user interrupted it."""
        task: asyncio.Task[TurnEnd] | None = None

        async def run() -> TurnEnd:
            nonlocal task
            task = asyncio.current_task()
            return await self.agent.run(text)

        try:
            return self.runner.run(run())
        except (KeyboardInterrupt, asyncio.CancelledError):
            if task and not task.done():
                # A second Ctrl-C came before the turn had ended. The next one must not start
                # until it has written its last results. A third Ctrl-C leaves the program.
                self.runner.run(_ended(task))
            self.terminal.message("Interrupted. The conversation goes on with your next message.")
            return None

    def command(self, text: str) -> None:
        name, _, argument = text.partition(" ")
        argument = argument.strip()
        match name:
            case "/mode" if argument in list(Mode):
                self.agent = self.runner.run(self.agent.switch(Mode(argument)))
                self.terminal.print(f"Mode: {argument}", "dim")
            case "/think" if argument in ("on", "off"):
                self.agent.loop.reasoning = self.thinking if argument == "on" else "off"
                self.terminal.print(f"Thinking: {argument}", "dim")
            case "/undo" if not argument or argument.isdigit():
                self.terminal.print(undo_report(self.agent.undo(int(argument or 0) or None)))
                left = len(turns(self.agent.store.events))
                self.terminal.print(f"{left} turn{'' if left == 1 else 's'} left", "dim")
            case "/help":
                self.terminal.print(COMMANDS, "dim")
            case _:
                self.terminal.print(f"Not a command: {visible(text)}\n{COMMANDS}", "dim")


async def _ended(task: asyncio.Task[TurnEnd]) -> None:
    await asyncio.wait({task})


def undo_report(done: Undone) -> str:
    lines = ["Took back:"]
    lines += [f"  {visible(' '.join(request.split()))[:100]}" for request in done.requests]
    lines += [f"restored  {name}" for name in done.restored]
    lines += [f"deleted   {name}" for name in done.deleted]
    if not (done.restored or done.deleted or done.failed):
        lines.append("No file needed to be restored.")
    lines += [
        f"{name} had been changed since by something else. That version is saved in {copy}"
        for name, copy in done.overwritten
    ]
    lines += [f"NOT restored: {name}: {reason}" for name, reason in done.failed]
    lines += [f"left behind: the empty folder {name}" for name in done.empty_folders]
    if done.commands:
        lines.append("NOT undone: whatever else these commands changed:")
        lines += ["  " + visible(command).replace("\n", "\n  ") for command in done.commands]
    return "\n".join(lines)
