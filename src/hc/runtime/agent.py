"""Putting a session together from its configuration."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import islice
from pathlib import Path

from hc.config import Profile, SandboxSettings
from hc.context.compaction import Summariser
from hc.context.manager import project
from hc.context.preamble import MODES, environment_preamble, gather_facts
from hc.context.prompts import load_prompt
from hc.core.errors import HarnessError
from hc.core.types import Role, SystemNote, ToolCall, text_message
from hc.policy.approval import ApprovalPort
from hc.policy.permissions import Mode, PermissionEngine, Rule
from hc.providers.base import Provider
from hc.providers.ollama import OllamaProvider
from hc.runtime.hooks import HookBus
from hc.runtime.loop import AgentLoop, Limits, TurnEnd
from hc.runtime.sink import EventSink
from hc.sandbox.factory import open_sandbox
from hc.session.checkpoints import Snapshots, Undone, undo
from hc.session.resume import resume
from hc.session.store import DiskStore, SessionMeta
from hc.session.wire import WireLog, WireMode
from hc.tools.base import ToolContext, ToolRegistry
from hc.tools.builtin import builtin_tools
from hc.tools.diagnostics import LintFeedback, ruff
from hc.tools.executor import ToolExecutor
from hc.tools.files import FileTracker
from hc.tools.walk import walk_files


def new_session(root: Path, workspace: Path, profile: Profile) -> DiskStore:
    workspace = workspace.resolve()
    if not workspace.is_dir():
        raise HarnessError(f"the workspace {workspace} is not a folder")
    if Path.home().resolve().is_relative_to(workspace):
        raise HarnessError(
            f"{workspace} contains your home directory, and the agent may change everything in "
            "its workspace. Start in the folder of a project, or name one with --workspace."
        )
    meta = SessionMeta(
        workspace=workspace,
        provider=profile.provider,
        model=profile.model,
        prompt_profile=load_prompt(profile.prompt_profile).id,
        prices=profile.prices_per_mtok,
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
    _open: Callable[[Mode], "Agent"]  # the same session again

    async def run(self, text: str) -> TurnEnd:
        return await self.loop.run_turn(text, self.ctx)

    async def switch(self, mode: Mode) -> "Agent":
        """The session in another mode, which needs a new sandbox. This object is done."""
        await self.ctx.sandbox.close()
        agent = self._open(mode)
        if project(self.store.events):  # otherwise the preamble will say it
            text = f"The user switched to {mode} mode: {MODES[mode]}."
            self.store.append(SystemNote(message=text_message(Role.SYSTEM, text)))
        return agent

    def undo(self, turn: int | None = None) -> Undone:
        done = undo(self.store, self.store.blobs, self.ctx.workspace, turn)
        self.ctx.files.recall(self.store.events)
        self.loop.recall()
        return done

    async def prepare(self) -> list[str]:
        """Load the model, and return what the user should know before starting."""
        warnings: list[str] = []
        if self.prompt_changed:
            warnings.append("The harness's prompt has changed since this session began.")
        provider = self.loop.provider
        if isinstance(provider, OllamaProvider):
            share = await provider.load(self.loop.model)
            if share < 1:
                warnings.append(
                    f"Only {share:.0%} of the model fits on the GPU, so it will be slow. Close "
                    "programs that use the GPU, or lower num_ctx."
                )
        root = self.ctx.workspace
        python = any(p.suffix == ".py" for p in islice(walk_files(root), 2000))
        if python and await ruff("x.py", b"", self.ctx) is None:
            warnings.append(
                "ruff is not available in the sandbox, so edits are not checked. The setting "
                "read_only can make it available; see the README."
            )
        return warnings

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
    again = partial(
        open_agent, store, profile, sink=sink, approvals=approvals, rules=rules,
        sandbox=sandbox, wire=wire, provider=provider,
    )  # fmt: skip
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
        return environment_preamble(facts, mode, profile.max_tool_output)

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
        limits=Limits(
            max_steps=profile.max_steps,
            max_cost_usd=profile.max_cost_usd,
            max_turn_s=profile.max_turn_s,
            max_output_tokens=profile.max_output_tokens,
        ),
        reasoning=profile.reasoning,
        options=profile.options,
        compact=Summariser(preamble, reasoning="off" if template else None),
        compaction_threshold=profile.compaction_threshold,
        preamble=preamble,
        price=profile.prices_per_mtok.cost if profile.prices_per_mtok else lambda usage: 0.0,
    )
    changed = store.meta.prompt_profile != prompt.id
    return Agent(loop, ctx, engine, store, unanswered, changed, lambda mode: again(mode=mode))


def _provider(profile: Profile, wire: WireLog) -> Provider:
    if profile.provider == "ollama":
        return OllamaProvider(num_ctx=profile.options["num_ctx"], wire=wire)
    raise HarnessError(f"the provider {profile.provider!r} is not available yet")
