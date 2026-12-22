"""The wire log: what was sent to the model and what came back, exactly but for secrets.

Providers write to it. Headers never reach it. In full mode it also keeps the raw stream.
"""

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from hc.session.redact import redact_json
from hc.session.store import to_line

WireMode = Literal["off", "on", "full"]


class WireLog:
    def __init__(self, path: Path | None = None, mode: WireMode = "on") -> None:
        self.path = path if mode != "off" else None
        self.full = mode == "full"

    def request(self, provider: str, body: dict[str, Any]) -> "Exchange":
        exchange = Exchange(self)
        self.write({"kind": "request", "id": exchange.id, "provider": provider, "body": body})
        return exchange

    def write(self, record: dict[str, Any]) -> None:
        if self.path is None:
            return
        line = to_line({"at": datetime.now(UTC).isoformat(), **record})
        handle = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        with open(handle, "ab") as file:
            file.write(line)


class Exchange:
    """One request, waiting for its response."""

    def __init__(self, log: WireLog) -> None:
        self.log = log
        self.id = uuid4().hex[:12]
        self.chunks: list[Any] = []

    def chunk(self, chunk: Any) -> None:
        if self.log.full:
            self.chunks.append(chunk)

    def done(self, response: Any, error: str | None = None) -> None:
        """`response` is assembled from the stream, as far as it came."""
        record: dict[str, Any] = {"kind": "response", "id": self.id, "response": response}
        if error:
            record["error"] = error
        if self.log.full:
            # A secret that is spread over chunks would not be recognised in them.
            hidden = json.dumps(redact_json(response)) != json.dumps(response)
            record["chunks"] = "[withheld: the response contained a secret]"
            if not hidden:
                record["chunks"] = self.chunks
        self.log.write(record)
