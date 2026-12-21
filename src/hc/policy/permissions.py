"""Permission decisions. The engine itself arrives in M4; this is its port."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol

from hc.core.types import Frozen

if TYPE_CHECKING:
    from hc.tools.base import ToolContext
    from hc.tools.executor import Prepared


class Verdict(StrEnum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


class Decision(Frozen):
    verdict: Verdict
    rule: str | None = None  # what decided it, for the audit log
    message_for_model: str = ""

    @property
    def allowed(self) -> bool:
        return self.verdict is Verdict.ALLOW


class PermissionPolicy(Protocol):
    async def decide_round(
        self, prepared: Sequence[Prepared], ctx: ToolContext
    ) -> Mapping[str, Decision]:
        """Decide every call, by call id, asking the user at most once."""
        ...
