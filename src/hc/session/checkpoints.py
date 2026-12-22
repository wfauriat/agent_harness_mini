"""File snapshots for undo. The manager itself arrives in M5; this is its port."""

from pathlib import Path
from typing import Protocol


class Checkpoints(Protocol):
    def snapshot(self, path: Path, before: bytes | None) -> None:
        """Called before a tool writes `path`. `before` is None for a file that is new."""
        ...
