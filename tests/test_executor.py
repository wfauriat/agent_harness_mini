from hc.core.types import ToolCall
from hc.policy.permissions import Decision, Verdict
from hc.providers.scripted import call
from hc.tools.base import ToolRegistry
from hc.tools.executor import ToolExecutor
from tests.fakes import CTX, AllowAllPolicy, Echo, RecordingSink


def make(*tools: Echo, policy=None) -> ToolExecutor:
    return ToolExecutor(ToolRegistry(list(tools)), policy or AllowAllPolicy(), RecordingSink())


async def results(executor: ToolExecutor, *calls: ToolCall):
    message, _ = await executor.run_round(calls, CTX)
    assert [r.call_id for r in message.tool_results()] == [c.id for c in calls]
    return [(r.is_error, r.content[0].text) for r in message.tool_results()]


async def test_bad_calls_give_error_results_that_say_what_to_fix():
    broken = ToolCall(id="broken", name="echo", arguments={}, raw_arguments='{"text": ')
    out = await results(
        make(Echo()), call("nope"), call("echo", txt="a"), broken, call("echo", text="fine")
    )
    assert [is_error for is_error, _ in out] == [True, True, True, False]
    assert "Unknown tool 'nope'. Available tools: echo" in out[0][1]
    assert "- text: Field required" in out[1][1] and "- txt: Extra inputs" in out[1][1]
    assert "not a valid JSON object" in out[2][1]


async def test_failing_tools_give_error_results():
    out = await results(
        make(Echo()),
        call("echo", text="crash"),
        call("echo", text="hang"),
        call("echo", text="own timeout"),
    )
    assert out[0] == (True, "echo failed: RuntimeError: boom")
    assert out[1] == (True, "echo timed out after 0.05 s.")
    assert out[2] == (True, "echo failed: TimeoutError: socket")


async def test_safe_calls_overlap_and_others_keep_their_place():
    read, write = Echo("read"), Echo("write", parallel_safe=False)
    write.log = read.log  # one shared timeline
    await results(
        make(read, write),
        call("read", text="a"),
        call("read", text="b"),
        call("write", text="c"),
        call("read", text="d"),
    )
    assert read.log[:2] == ["start a", "start b"]
    assert read.log[4:] == ["start c", "end c", "start d", "end d"]


async def test_denied_undecided_and_repeated_calls_do_not_run():
    class Partial:
        async def decide_round(self, prepared, ctx):
            deny = Decision(verdict=Verdict.DENY, message_for_model="No.")
            allow = Decision(verdict=Verdict.ALLOW)
            return {"1": deny, "3": allow}

    echo = Echo()
    calls = [
        ToolCall(id=i, name="echo", arguments={"text": t})
        for i, t in [("1", "a"), ("2", "b"), ("3", "ok"), ("3", "sneaky")]
    ]
    out = await results(make(echo, policy=Partial()), *calls)
    assert out == [
        (True, "No."),
        (True, "Not permitted."),
        (False, "ok"),
        (True, "Not run: repeated call id."),
    ]
    assert echo.log == ["start ok", "end ok"]
