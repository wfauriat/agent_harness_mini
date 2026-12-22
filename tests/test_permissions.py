from pathlib import Path

import pytest

from hc.config import load_rules, load_sandbox_settings
from hc.context.manager import project
from hc.core.errors import HarnessError
from hc.core.types import PermissionDecision, ToolCall
from hc.policy.approval import ApprovalRequest, ApprovalResponse, visible
from hc.policy.permissions import Mode, PermissionEngine, Rule, Verdict
from hc.providers.scripted import answer, tool_call
from hc.sandbox.local import LocalSandbox
from hc.tools.base import ToolRegistry
from hc.tools.builtin import builtin_tools
from hc.tools.executor import ToolExecutor
from tests.fakes import (
    Echo,
    Harness,
    RecordingSink,
    ScriptedApprovals,
    assert_every_call_answered,
    make_context,
)

ALLOW, ASK, DENY = Verdict.ALLOW, Verdict.ASK, Verdict.DENY
EDIT = {"path": "a.py", "old_string": "1", "new_string": "2"}


def rule(verdict: Verdict, tool: str, pattern: str = "*") -> Rule:
    return Rule(verdict=verdict, tool=tool, pattern=pattern)


class Desk:
    """The engine with the real tools and scripted answers; commands do not run."""

    def __init__(self, tmp_path: Path, mode=Mode.DEFAULT, rules=(), answers=(), **options) -> None:
        self.root = tmp_path / "work"
        self.root.mkdir(exist_ok=True)
        (self.root / "a.py").write_text("x = 1\n")
        self.ctx = make_context(self.root, tmp_path / "blobs")
        self.approvals = ScriptedApprovals(answers)
        self.log: list[PermissionDecision] = []
        self.engine = PermissionEngine(
            mode, rules, self.approvals, record=self.log.append, **options
        )
        self.executor = ToolExecutor(ToolRegistry(builtin_tools()), self.engine, RecordingSink())

    def classify(self, name: str, **arguments):
        p = self.executor.prepare(ToolCall(id="1", name=name, arguments=arguments))
        assert p.tool and p.args, p.error
        return self.engine.classify(p.tool, p.args, self.ctx)

    def verdict(self, name: str, **arguments) -> Verdict:
        return self.classify(name, **arguments).verdict

    def bash(self, command: str) -> Verdict:
        return self.verdict("bash", command=command)

    async def round(self, *calls: tuple[str, dict]):
        made = [ToolCall(id=str(i), name=n, arguments=a) for i, (n, a) in enumerate(calls)]
        message, _ = await self.executor.run_round(made, self.ctx)
        return [(r.is_error, r.content[0].text) for r in message.tool_results()]


# -- acceptance tests of M4 ------------------------------------------------


def test_every_part_of_a_command_must_be_allowed(tmp_path):
    desk = Desk(tmp_path, rules=[rule(ALLOW, "bash", "git status*")])
    assert desk.bash("git status -s") is ALLOW
    assert desk.bash("git status && rm -rf build") is ASK
    assert desk.bash("git status\nrm -rf build") is ASK
    assert desk.bash("echo $(curl x)") is ASK


async def test_a_round_asks_once(tmp_path):
    desk = Desk(tmp_path, answers=["deny", "deny", "deny"])
    out = await desk.round(
        ("bash", {"command": "make a"}),
        ("bash", {"command": "make b"}),
        ("read_file", {"path": "a.py"}),
        ("write_file", {"path": "b.py", "content": "new\n"}),
    )
    assert [[r.call_id for r in asked] for asked in desk.approvals.asked] == [["0", "1", "3"]]
    assert [is_error for is_error, _ in out] == [True, True, False, True]
    assert not (desk.root / "b.py").exists()


async def test_plan_mode_denies_an_edit_and_says_what_to_do(tmp_path):
    desk = Desk(tmp_path, Mode.PLAN, [rule(ALLOW, "edit_file"), rule(ALLOW, "bash")])
    [(is_error, text)] = await desk.round(("edit_file", EDIT))
    assert is_error and "Plan mode is read-only: describe the change" in text
    assert desk.bash("ls > b.py") is DENY
    assert desk.verdict("read_file", path="a.py") is ALLOW
    assert desk.bash("ls") is ALLOW
    assert desk.approvals.asked == []


# -- modes and rules -------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "edit", "unknown_command"),
    [
        (Mode.PLAN, DENY, DENY),
        (Mode.DEFAULT, ASK, ASK),
        (Mode.ACCEPT_EDITS, ALLOW, ASK),
        (Mode.AUTONOMOUS, ALLOW, DENY),
    ],
)
def test_modes(tmp_path, mode, edit, unknown_command):
    desk = Desk(tmp_path, mode)
    assert desk.verdict("edit_file", **EDIT) is edit
    assert desk.bash("ls > notes") is edit  # a redirection is a write like any other
    assert desk.bash("make") is unknown_command
    assert desk.bash("pytest -q | tail -3") is ALLOW
    assert desk.verdict("todo", items=[]) is ALLOW
    assert desk.verdict("list_files") is ALLOW


def test_deny_wins_then_ask_then_allow(tmp_path):
    rules = [
        rule(ALLOW, "*"),
        rule(ASK, "bash", "git push*"),
        rule(DENY, "bash", "rm *"),
        rule(DENY, "edit_file", "gen/*"),
    ]
    desk = Desk(tmp_path, rules=rules)
    assert desk.bash("make && git commit -m x") is ALLOW
    assert desk.bash("make && git push") is ASK
    assert desk.bash("git push; rm x") is DENY
    assert desk.bash("echo $(rm x)") is DENY
    assert desk.bash("echo $(make)") is ASK  # opaque: not even `allow *` covers it
    assert desk.verdict("edit_file", **EDIT | {"path": "x/../gen/a"}) is DENY
    assert desk.bash("make > gen/a") is DENY
    assert "Denied by a rule" in desk.classify("bash", command="rm x").message_for_model


def test_paths_are_judged_after_links_are_followed(tmp_path):
    desk = Desk(tmp_path, Mode.ACCEPT_EDITS, [rule(DENY, "*", "secret/*")])
    (desk.root / "secret").mkdir()
    (desk.root / "alias").symlink_to("secret")
    assert desk.verdict("read_file", path="alias/x") is DENY
    for path in ("../x", ".env", ".git/config", ".hc.toml"):
        assert desk.verdict("write_file", path=path, content="") is DENY
    for target in (".env", ".git/config", ".hc.toml", "alias/x"):
        assert desk.bash(f"ls > {target}") is DENY
    assert desk.bash("ls > /somewhere") is ASK


def test_relative_targets_follow_the_shell(tmp_path):
    desk = Desk(tmp_path, Mode.ACCEPT_EDITS, [rule(DENY, "write_file", "gen/*")])
    assert desk.bash("ls > x") is ALLOW
    desk.ctx.sandbox.directory = desk.root / "gen"  # pyright: ignore[reportAttributeAccessIssue]
    assert desk.bash("ls > x") is DENY


def test_nothing_is_routine_without_a_sandbox(tmp_path):
    desk = Desk(tmp_path)
    assert desk.bash("cat /etc/passwd") is ALLOW
    desk.ctx = make_context(desk.root, sandbox=LocalSandbox())
    assert desk.bash("cat /etc/passwd") is ASK


# -- asking ----------------------------------------------------------------


async def test_answers(tmp_path):
    no = ApprovalResponse(choice="deny", feedback="use pnpm")
    desk = Desk(tmp_path, answers=[no, "allow_once"])
    write = {"path": "b", "content": "new"}
    out = await desk.round(("bash", {"command": "npm install"}), ("write_file", write))
    assert out[0] == (True, "The user declined this call. Their answer: use pnpm")
    assert (desk.root / "b").read_text() == "new"
    assert [(e.call_id, e.decision) for e in desk.log] == [
        ("0", "ask_denied"),
        ("1", "ask_allowed"),
    ]
    assert desk.log[0].rule == "user (asked because: no rule allows 'npm install')"
    assert desk.verdict("write_file", **write) is ASK  # it was allowed once


async def test_a_session_grant_covers_only_what_was_shown(tmp_path):
    desk = Desk(tmp_path, rules=[rule(ASK, "bash", "rm *")], answers=["allow_session"] * 2)
    command = "rm -rf build *[ab]"
    prepared = [
        desk.executor.prepare(ToolCall(id=str(i), name=n, arguments=a))
        for i, (n, a) in enumerate([("bash", {"command": command}), ("edit_file", EDIT)])
    ]
    decisions = await desk.engine.decide_round(prepared, desk.ctx)
    assert all(d.allowed for d in decisions.values())
    assert desk.bash(command) is ALLOW
    for other in (command + " src", "rm -rf build src a", "rm -rf build"):
        assert desk.bash(other) is ASK
    desk.ctx.sandbox.directory = desk.root / "sub"  # pyright: ignore[reportAttributeAccessIssue]
    assert desk.bash(command) is ASK
    desk.ctx.sandbox.directory = desk.root  # pyright: ignore[reportAttributeAccessIssue]
    assert desk.verdict("edit_file", **EDIT | {"new_string": "3"}) is ALLOW
    assert desk.verdict("edit_file", **EDIT | {"path": "b.py"}) is ASK
    desk.engine.rules.append(rule(DENY, "bash", "rm *"))
    assert desk.bash(command) is DENY


async def test_silence_is_a_no(tmp_path):
    desk = Desk(tmp_path, answers=[None], approval_timeout_s=0.05)
    [(is_error, text)] = await desk.round(("bash", {"command": "make"}))
    assert is_error and "nobody answered" in text
    desk.engine.approvals = None
    assert desk.bash("make") is DENY

    class Forgetful:
        async def request(self, requests: list[ApprovalRequest]) -> dict[str, ApprovalResponse]:
            return {}

    desk.engine.approvals = Forgetful()
    [(is_error, text)] = await desk.round(("bash", {"command": "make"}))
    assert is_error and "nobody answered" in text


async def test_nobody_is_asked_about_a_call_that_cannot_work(tmp_path):
    desk = Desk(tmp_path, answers=["allow_once"] * 2)
    [(is_error, text)] = await desk.round(("edit_file", EDIT))
    assert is_error and "read the file with read_file before changing it" in text
    [(is_error, text)] = await desk.round(("write_file", {"path": "a.py", "content": ""}))
    assert is_error and "read the file with read_file before changing it" in text
    assert desk.approvals.asked == [] and desk.log[0].rule == "it would fail"
    # The second edit works only after the first, so there it is for the user to decide.
    second = EDIT | {"old_string": "x = 2", "new_string": "x = 3"}
    await desk.round(("read_file", {"path": "a.py"}))
    out = await desk.round(("edit_file", EDIT), ("edit_file", second))
    assert [is_error for is_error, _ in out] == [False, False] and len(desk.approvals.asked) == 1
    assert (desk.root / "a.py").read_text() == "x = 3\n"


async def test_requests_show_what_will_happen(tmp_path):
    desk = Desk(tmp_path, answers=["deny"] * 4)
    await desk.round(("read_file", {"path": "a.py"}))
    await desk.round(
        ("edit_file", EDIT),
        ("edit_file", EDIT | {"old_string": "absent"}),
        ("bash", {"command": "make\x1b[2K\rls\u202e"}),
        ("bash", {"command": "rm -rf build", "background": True}),
    )
    [[edit, failing, hidden, risky]] = desk.approvals.asked
    assert "-x = 1\n+x = 2" in edit.detail and edit.risk == "low"
    assert "this fails: old_string was not found" in failing.detail
    assert hidden.detail == "make\\x1b[2K\\rls\\u202e"
    assert (risky.summary, risky.risk) == (f"Run in the background in {desk.root}", "high")
    assert visible("é\t\n日本") == "é\t\n日本"


async def test_decisions_are_logged_before_the_calls_run(tmp_path):
    seen: list[str] = []

    class Peek(Echo):
        async def run(self, args, ctx):
            seen.extend(e.kind for e in harness.store.events)
            return await super().run(args, ctx)

    engine = PermissionEngine(Mode.PLAN)
    script = [tool_call("echo", text="a"), answer("done")]
    harness = Harness(script, tools=[Peek()], policy=engine)
    engine.record = harness.store.append
    await harness.loop.run_turn("go", make_context(tmp_path))
    assert seen == ["checkpoint", "user_input", "model_step", "permission"]
    assert_every_call_answered(project(harness.store.events))


# -- configuration ---------------------------------------------------------


def test_a_project_can_only_tighten_the_rules(tmp_path):
    user, project = tmp_path / "config.toml", tmp_path / ".hc.toml"
    entry = '[[rules]]\nverdict = "{}"\ntool = "bash"\npattern = "make*"\n'
    user.write_text(entry.format("allow") + '[sandbox]\nread_only = ["/opt/venv"]\n')
    project.write_text(entry.format("deny"))
    assert [str(r) for r in load_rules(tmp_path, user)] == [
        "user: allow bash make*",
        "project: deny bash make*",
    ]
    assert load_sandbox_settings(user).read_only == (Path("/opt/venv"),)
    for text, problem in {
        entry.format("allow"): "only add ask and deny",
        '[sandbox]\nkind = "local"\n': "not sandbox",
        entry.format("perhaps"): "not valid",
        "[[rules]": "cannot be read",
    }.items():
        project.write_text(text)
        with pytest.raises(HarnessError, match=problem):
            load_rules(tmp_path, user)
