"""Keeping tool output within a budget, without losing any of it."""

from hc.core.types import TextPart
from hc.session.blobs import BlobStore
from hc.session.redact import redact
from hc.tools.base import ToolOutput


def shape_output(out: ToolOutput, max_chars: int, blobs: BlobStore) -> ToolOutput:
    """Keep the head and the tail; save the full text and say where it is."""
    text = "\n".join(part.text for part in out.content)
    if len(text) <= max_chars:
        return out
    saved = blobs.put(redact(text).encode())
    half = max_chars // 2
    # Cut at line ends where there is one nearby.
    head_end = text.rfind("\n", half // 2, half) + 1 or half
    tail_start = text.find("\n", len(text) - half, len(text) - half // 2) + 1 or len(text) - half
    marker = (
        f"\n[... {tail_start - head_end:,} characters omitted. The full output is in {saved} ; "
        "use grep or read_file on that path ...]\n"
    )
    shaped = text[:head_end] + marker + text[tail_start:]
    return out.model_copy(update={"content": (TextPart(text=shaped),)})
