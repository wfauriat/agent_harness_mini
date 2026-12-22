"""Prompt profiles: the system prompt, and tool descriptions that differ from the built-in ones.

Files are frozen for a session. Their identifier is part of the session's metadata.
"""

import hashlib
import re
from pathlib import Path

from hc.core.errors import HarnessError
from hc.core.types import Frozen

FOLDER = Path(__file__).parent


class Prompt(Frozen):
    id: str  # the name, and a hash of the file
    system: str
    descriptions: dict[str, str]  # by tool


def load_prompt(name: str) -> Prompt:
    known = sorted(path.stem for path in FOLDER.glob("*.md"))
    if name not in known:
        raise HarnessError(f"no prompt profile {name!r}; known profiles: {', '.join(known)}")
    text = (FOLDER / f"{name}.md").read_text()
    system, *rest = re.split(r"^=== tool: (\w+)\n", text, flags=re.MULTILINE)
    return Prompt(
        id=f"{name}@{hashlib.sha256(text.encode()).hexdigest()[:8]}",
        system=system.strip(),
        descriptions={
            tool: description.strip()
            for tool, description in zip(rest[::2], rest[1::2], strict=True)
        },
    )
