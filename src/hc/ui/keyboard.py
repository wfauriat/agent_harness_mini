"""Reading what the user types, at the prompt and in the middle of a turn."""

import asyncio
import contextlib
import os
import termios


class Keyboard:
    """One reader for both cases, or one would swallow what is meant for the other."""

    def __init__(self, fd: int = 0) -> None:
        self.fd = fd
        self.interactive = os.isatty(self.fd)
        self._typed = b""

    def ask(self, prompt: str) -> str:
        """At the prompt, with line editing and history. Ctrl-C raises KeyboardInterrupt."""
        if self.interactive and self.fd == 0:
            with contextlib.suppress(ImportError):
                import readline  # noqa: F401
            text = input(prompt)
        else:
            text = self._blocking_line()
        while text.endswith("\\"):  # goes on in the next line
            more = input("... ") if self.interactive and self.fd == 0 else self._blocking_line()
            text = f"{text[:-1]}\n{more}"
        return text

    async def line(self) -> str:
        """During a turn. It can be cancelled, by Ctrl-C or a timeout."""
        loop = asyncio.get_running_loop()
        while b"\n" not in self._typed:
            ready = loop.create_future()
            try:
                loop.add_reader(self.fd, lambda f=ready: f.done() or f.set_result(None))
            except PermissionError:  # a file is always ready
                self._read()
                continue
            try:
                await ready
            finally:
                loop.remove_reader(self.fd)
            self._read()
        return self._take_line()

    def forget_typed_ahead(self) -> None:
        """An answer typed before the question was on the screen is not an answer to it."""
        if self.interactive:
            termios.tcflush(self.fd, termios.TCIFLUSH)
            self._typed = b""

    def _blocking_line(self) -> str:
        while b"\n" not in self._typed:
            self._read()
        return self._take_line()

    def _read(self) -> None:
        data = os.read(self.fd, 65536)
        if not data and not self._typed:
            raise EOFError
        self._typed += data or b"\n"

    def _take_line(self) -> str:
        line, _, self._typed = self._typed.partition(b"\n")
        return line.decode(errors="replace").removesuffix("\r")
