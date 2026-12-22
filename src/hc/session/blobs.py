"""Content-addressed files of a session: large outputs and file snapshots."""

import hashlib
import os
from pathlib import Path

from hc.core.errors import HarnessError


class MissingBlob(HarnessError):
    pass


class BlobStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def put(self, data: bytes) -> Path:
        path = self.root / hashlib.sha256(data).hexdigest()
        if not path.exists():
            self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
            partial = path.with_suffix(f".{os.getpid()}.tmp")
            partial.write_bytes(data)
            partial.replace(path)  # so that a blob is never half written
        return path

    def get(self, digest: str) -> bytes:
        try:
            data = (self.root / digest).read_bytes()
        except OSError as error:
            raise MissingBlob(f"a saved file cannot be read: {error}") from error
        if hashlib.sha256(data).hexdigest() != digest:
            raise MissingBlob(f"the saved file {self.root / digest} is damaged")
        return data
