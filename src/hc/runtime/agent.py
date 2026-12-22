"""Putting a session together from its configuration."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from hc.config import Profile, SandboxSettings
from hc.context.compaction import Summariser
from hc.context.preamble import environment_preamble, gather_facts
from hc.context.prompts import load_prompt
from hc.core.errors import HarnessError
from hc.core.types import ToolCall
from hc.policy.approval import ApprovalPort
from hc.policy.permissions import Mode, PermissionEngine, Rule
from hc.providers.base import Provider
from hc.providers.ollama import OllamaProvider
from hc.runtime.hooks import HookBus
from hc.runtime.loop import AgentLoop, Limits, TurnEnd
from hc.runtime.sink import EventSink
from hc.sandbox.factory import open_sandbox
from hc.session.checkpoints import Snapshots
from hc.session.resume import resume
from hc.session.store import DiskStore, SessionMeta
from hc.session.wire import WireLog, WireMode
from hc.tools.base import ToolContext, ToolRegistry
from hc.tools.builtin import builtin_tools
from hc.tools.diagnostics import LintFeedback
from hc.tools.executor import ToolExecutor
from hc.tools.files import FileTracker


def new_session(root: Path, workspace: Path, profile: Profile) -> DiskStore:
    meta = SessionMeta(
        workspace=workspace.resolve(),
        provider=profile.provider,
        model=profile.model,
        prompt_profile=load_prompt(profile.prompt_profile).id,
    )
    return DiskStore.create(root, meta)


@dataclass(frozen=True, slots=True)
class Agent:
    loop: AgentLoop
    ctx: ToolContext
    engine: PermissionEngine
    store: DiskStore
    unanswered: list[ToolCall]  # calls of an earlier process whose outcome is unknown
    prompt_changed: bool  # since the session began

    async def run(self, text: str) -> TurnEnd:
        return await self.loop.run_turn(text, self.ctx)

    async def close(self) -> None:
        await self.ctx.sandbox.close()
        self.store.close()


def open_agent(
    store: DiskStore,
    profile: Profile,
    mode: Mode,
    sink: EventSink,
    *,
    approvals: ApprovalPort | None = None,
    rules: Sequence[Rule] = (),
    sandbox: SandboxSettings | None = None,
    wire: WireMode = "on",
    provider: Provider | None = None,
) -> Agent:
    """A new session, or one that goes on: the log tells which."""
    workspace = store.meta.workspace
    prompt = load_prompt(profile.prompt_profile)
    ctx = ToolContext(
        workspace=workspace,
        session_id=store.meta.id,
        sandbox=open_sandbox(sandbox or SandboxSettings(), mode, workspace),
        files=FileTracker(),
        checkpoints=Snapshots(store, store.blobs, workspace),
        blobs=store.blobs,
        max_output_chars=profile.max_tool_output,
    )
    engine = PermissionEngine(mode, rules, approvals, record=store.append)
    unanswered = resume(store, ctx, engine)
    provider = provider or _provider(profile, WireLog(store.folder / "wire.jsonl", wire))

    async def preamble() -> str:
        facts = await gather_facts(workspace, ctx.sandbox)
        return environment_preamble(facts, profile.max_tool_output)

    lint, hooks = LintFeedback(), HookBus()
    hooks.pre.append(lint.before)
    hooks.post.append(lint.after)
    # A template that drops reasoning anyway leaves nothing to gain from reasoning here.
    template = provider.capabilities.reasoning_replay == "template"
    loop = AgentLoop(
        provider=provider,
        model=profile.model,
        system=prompt.system,
        executor=ToolExecutor(
            ToolRegistry(builtin_tools(), prompt.descriptions), engine, sink, hooks
        ),
        store=store,
        sink=sink,
        limits=Limits(max_steps=profile.max_steps, max_output_tokens=profile.max_output_tokens),
        reasoning=profile.reasoning,
        options=profile.options,
        compact=Summariser(preamble, reasoning="off" if template else None),
        compaction_threshold=profile.compaction_threshold,
        preamble=preamble,
    )
    changed = store.meta.prompt_profile != prompt.id
    return Agent(loop, ctx, engine, store, unanswered, changed)


def _provider(profile: Profile, wire: WireLog) -> Provider:
    if profile.provider == "ollama":
        return OllamaProvider(num_ctx=profile.options["num_ctx"], wire=wire)
    raise HarnessError(f"the provider {profile.provider!r} is not available yet")
