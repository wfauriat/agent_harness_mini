"""Permission decisions: rules, the mode, and the user, in code the model cannot influence."""

from __future__ import annotations

import asyncio
import glob
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING, Any, Literal, Protocol

from pydantic import BaseModel

from hc.core.types import Event, Frozen, PermissionDecision, SessionGrant
from hc.policy.approval import ApprovalPort, ApprovalResponse, describe
from hc.policy.bash_analysis import analyse
from hc.policy.paths import PathError, ProtectedPathError, confine
from hc.tools.base import Effect, Tool, ToolContext
from hc.tools.files import readable_path

if TYPE_CHECKING:
    from hc.tools.executor import Prepared

FILE_WRITERS = ("edit_file", "write_file")
SESSION_GRANT = "user, for the session"


class Mode(StrEnum):
    PLAN = "plan"  # read-only
    DEFAULT = "default"  # reads run; edits and commands ask
    ACCEPT_EDITS = "accept_edits"  # edits in the workspace run too
    AUTONOMOUS = "autonomous"  # like accept_edits, but what would be asked is denied


class Verdict(StrEnum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


class Rule(Frozen):
    verdict: Verdict
    tool: str  # a glob on the tool's name
    pattern: str = "*"  # a glob on the path in the workspace, or on the command
    source: str = "user"

    def matches(self, tools: Sequence[str], text: str) -> bool:
        return any(fnmatchcase(t, self.tool) for t in tools) and fnmatchcase(text, self.pattern)

    def __str__(self) -> str:
        return f"{self.source}: {self.verdict} {self.tool} {self.pattern}"


class Decision(Frozen):
    verdict: Verdict
    rule: str | None = None  # what decided it, for the audit log
    message_for_model: str = ""

    @property
    def allowed(self) -> bool:
        return self.verdict is Verdict.ALLOW


NO_ANSWER = Decision(
    verdict=Verdict.DENY,
    rule="no answer",
    message_for_model="Not run: it needs the user's approval, and nobody answered.",
)


class PermissionPolicy(Protocol):
    async def decide_round(
        self, prepared: Sequence[Prepared], ctx: ToolContext
    ) -> Mapping[str, Decision]:
        """Decide every call, by call id, asking the user at most once."""
        ...


@dataclass(frozen=True, slots=True)
class Subject:
    """One thing a call touches. Every subject must be allowed."""

    text: str  # what patterns match
    tools: tuple[str, ...]  # whose rules apply
    reads_only: bool = False
    writes_file: bool = False
    routine: bool = False  # a command that needs no rule inside a sandbox


@dataclass(frozen=True, slots=True)
class Access:
    subjects: tuple[Subject, ...]
    whole: str  # the call as a session grant names it
    unclear: str | None = None  # why no rule can allow it


def access_of(tool: Tool[Any], args: BaseModel, ctx: ToolContext) -> Access:
    """What a call touches. Raises PathError for a path that no answer could permit."""
    command = getattr(args, "command", None)
    if isinstance(command, str):
        return _shell_access(tool.name, command, ctx)
    reads_only = not tool.effect & ~Effect.READ
    path = getattr(args, "path", None)
    if isinstance(path, str):
        root = ctx.workspace.resolve()
        target = readable_path(root, ctx.blobs, path) if reads_only else confine(root, path)
        inside = target.is_relative_to(root)  # a saved output is not
        text = target.relative_to(root).as_posix() if inside else str(target)
    else:
        text = args.model_dump_json()
    writes = tool.effect == Effect.WRITE and isinstance(path, str)
    return Access((Subject(text, (tool.name,), reads_only, writes),), text)


def _shell_access(tool: str, command: str, ctx: ToolContext) -> Access:
    found = analyse(command)
    subjects = [Subject(c.text, (tool,), routine=c.routine) for c in found.commands]
    unclear = f"it contains {found.opaque}" if found.opaque else None
    root = ctx.workspace.resolve()
    folder = ctx.sandbox.directory or root
    for name in found.writes:
        try:
            target = confine(root, str(folder / name))
        except ProtectedPathError:
            raise
        except PathError as error:
            unclear = unclear or f"it writes to a file: {error}"
        else:
            text = target.relative_to(root).as_posix()
            subjects.append(Subject(text, FILE_WRITERS, writes_file=True))
    if not subjects:
        unclear = unclear or "it contains no command"
    return Access(tuple(subjects), f"{folder}$ {command}", unclear)


class PermissionEngine:
    """Deny rules come first, then what the user granted for the session, then ask rules, allow
    rules and the mode. What remains is asked, or denied when nobody can be asked."""

    def __init__(
        self,
        mode: Mode,
        rules: Sequence[Rule] = (),
        approvals: ApprovalPort | None = None,
        *,
        record: Callable[[PermissionDecision], None] = lambda event: None,
        approval_timeout_s: float | None = None,
    ) -> None:
        self.mode = mode
        self.rules = list(rules)
        self.approvals = approvals
        self.record = record
        self.approval_timeout_s = approval_timeout_s
        self.session_grants: list[Rule] = []

    def recall(self, events: Iterable[Event]) -> None:
        """Rebuild the session's grants from the log."""
        self.session_grants = [
            _session_rule(event.grant)
            for event in events
            if isinstance(event, PermissionDecision) and event.grant
        ]

    def classify(self, tool: Tool[Any], args: BaseModel, ctx: ToolContext) -> Decision:
        """Asks nobody and changes nothing, so it is safe to call twice."""
        try:
            access = access_of(tool, args, ctx)
        except PathError as error:
            return Decision(verdict=Verdict.DENY, rule="paths", message_for_model=str(error))
        for subject in access.subjects:
            if rule := self._matching(Verdict.DENY, subject):
                return Decision(
                    verdict=Verdict.DENY,
                    rule=str(rule),
                    message_for_model=f"Denied by a rule: {tool.name} on {subject.text!r}. Do not "
                    "try to get around it; choose another approach, or ask the user.",
                )
        if any(grant.matches((tool.name,), access.whole) for grant in self.session_grants):
            return Decision(verdict=Verdict.ALLOW, rule=SESSION_GRANT)
        if access.unclear:
            return self._unresolved(access.unclear)
        reasons: list[str] = []
        for subject in access.subjects:
            if rule := self._matching(Verdict.ASK, subject):
                return self._unresolved(str(rule))
            if self.mode is Mode.PLAN and (subject.writes_file or tool.effect & Effect.WRITE):
                return self._unresolved("it changes a file")  # whatever the rules allow
            if rule := self._matching(Verdict.ALLOW, subject):
                reasons.append(str(rule))
            elif reason := self._allowed_by_mode(subject, ctx):
                reasons.append(reason)
            else:
                return self._unresolved(f"no rule allows {subject.text!r}")
        return Decision(verdict=Verdict.ALLOW, rule="; ".join(dict.fromkeys(reasons)))

    def _matching(self, verdict: Verdict, subject: Subject) -> Rule | None:
        return next(
            (
                rule
                for rule in self.rules
                if rule.verdict is verdict and rule.matches(subject.tools, subject.text)
            ),
            None,
        )

    def _allowed_by_mode(self, subject: Subject, ctx: ToolContext) -> str | None:
        if subject.reads_only:
            return "reading"
        if subject.routine and ctx.sandbox.confines:
            return "routine command"
        if subject.writes_file and self.mode in (Mode.ACCEPT_EDITS, Mode.AUTONOMOUS):
            return f"{self.mode} mode"
        return None

    def _unresolved(self, why: str) -> Decision:
        if self.mode is Mode.PLAN:
            message = (
                "Plan mode is read-only: describe the change instead of making it. "
                f"(Not allowed: {why}.)"
            )
        elif self.mode is Mode.AUTONOMOUS or self.approvals is None:
            message = (
                f"Not allowed in this unattended run: {why}. Nobody can approve it; choose "
                "another approach."
            )
        else:
            return Decision(verdict=Verdict.ASK, rule=why)
        return Decision(verdict=Verdict.DENY, rule=f"{self.mode}: {why}", message_for_model=message)

    async def decide_round(
        self, prepared: Sequence[Prepared], ctx: ToolContext
    ) -> dict[str, Decision]:
        decisions: dict[str, Decision] = {}
        may_change = False  # by an earlier call of this round
        for p in prepared:
            assert p.tool is not None and p.args is not None
            decision = self.classify(p.tool, p.args, ctx)
            if decision.verdict is Verdict.ASK and not may_change:
                # A question about a call that cannot work would waste the user's attention.
                if problem := p.tool.problem(p.args, ctx):
                    decision = Decision(
                        verdict=Verdict.DENY, rule="it would fail", message_for_model=problem
                    )
            decisions[p.call.id] = decision
            may_change |= bool(p.tool.effect & (Effect.WRITE | Effect.EXECUTE))
        pending = [p for p in prepared if decisions[p.call.id].verdict is Verdict.ASK]
        answers = await self._ask(pending, ctx) if pending else {}
        for p in prepared:
            before = decisions[p.call.id]
            if before.verdict is not Verdict.ASK:
                self._record(p, "allow" if before.allowed else "deny", before.rule)
                continue
            answer = answers.get(p.call.id)
            decision = self.resolve(p, answer, ctx) if answer else NO_ANSWER
            decisions[p.call.id] = decision
            granted = answer is not None and answer.choice == "allow_session"
            self._record(
                p,
                "ask_allowed" if decision.allowed else "ask_denied",
                f"{decision.rule} (asked because: {before.rule})",
                self.session_grants[-1] if granted else None,
            )
        return decisions

    def _record(
        self,
        p: Prepared,
        decision: Literal["allow", "deny", "ask_allowed", "ask_denied"],
        rule: str | None,
        granted: Rule | None = None,
    ) -> None:
        grant = SessionGrant(tool=granted.tool, pattern=granted.pattern) if granted else None
        self.record(
            PermissionDecision(call_id=p.call.id, decision=decision, rule=rule, grant=grant)
        )

    async def _ask(self, pending: list[Prepared], ctx: ToolContext) -> dict[str, ApprovalResponse]:
        assert self.approvals is not None
        deadline = asyncio.timeout(self.approval_timeout_s)
        try:
            async with deadline:
                return await self.approvals.request([describe(p, ctx) for p in pending])
        except TimeoutError:
            if not deadline.expired():
                raise
            return {}

    def resolve(self, p: Prepared, answer: ApprovalResponse, ctx: ToolContext) -> Decision:
        if answer.choice == "deny":
            note = f" Their answer: {answer.feedback}" if answer.feedback else ""
            return Decision(
                verdict=Verdict.DENY,
                rule="user",
                message_for_model=f"The user declined this call.{note}",
            )
        if answer.choice == "allow_once":
            return Decision(verdict=Verdict.ALLOW, rule="user")
        assert p.tool is not None and p.args is not None
        self.session_grants.append(grant_for(p.tool, p.args, ctx))
        return Decision(verdict=Verdict.ALLOW, rule=SESSION_GRANT)


def grant_for(tool: Tool[Any], args: BaseModel, ctx: ToolContext) -> Rule:
    """Exactly what the user saw, for a command with its directory: `rm -rf *` approved in one
    folder must not run in another, nor `rm -rf build src` after `rm -rf build`."""
    whole = access_of(tool, args, ctx).whole
    return _session_rule(SessionGrant(tool=tool.name, pattern=glob.escape(whole)))


def _session_rule(grant: SessionGrant) -> Rule:
    return Rule(verdict=Verdict.ALLOW, tool=grant.tool, pattern=grant.pattern, source="session")
