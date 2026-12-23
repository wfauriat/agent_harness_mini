"""`hc inspect`, and the step records behind it."""

import json
import re
from pathlib import Path

import httpx
import pytest

import hc.runtime.agent
from hc.cli import main
from hc.config import SandboxSettings, load_profile
from hc.core.errors import ProviderError
from hc.core.types import (
    Checkpoint,
    Compaction,
    ModelStep,
    Rewind,
    Role,
    Usage,
    UserInput,
    text_message,
)
from hc.policy.permissions import Mode
from hc.providers.ollama import OllamaProvider, chat_template
from hc.providers.scripted import ScriptedProvider, answer, call, respond, thought, tool_call
from hc.runtime.agent import new_session, open_agent
from hc.session.store import read_session, sessions_folder
from hc.telemetry.steps import Prices, step_records
from hc.ui.inspect import conversation, step_table
from hc.ui.table import table
from tests.fakes import RecordingSink
from tests.test_ollama import FIXTURES

PRICES = Prices(input=4, output=20, cache_write=5, cache_read=0.2)
LOCAL = SandboxSettings(kind="local")


@pytest.fixture(autouse=True)
def data(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    (tmp_path / "work").mkdir()
    return tmp_path


def start(folder: Path, script=(), **changes):
    profile = load_profile("local", folder / "none").model_copy(update=changes)
    store = new_session(sessions_folder(), folder / "work", profile)
    provider = ScriptedProvider(script)
    return open_agent(
        store, profile, Mode.DEFAULT, RecordingSink(), sandbox=LOCAL, provider=provider
    )


def shown(events, **options) -> str:
    return "\n".join(text for text, _ in conversation(events, **options))


# -- acceptance test of M8 -------------------------------------------------


async def test_the_step_table_and_the_wire_bodies_of_a_recorded_session(data, monkeypatch, capsys):
    """A recorded stream, through the real adapter, so that the wire log is a real one."""
    stream = (FIXTURES / "call_in_thinking.ndjson").read_bytes()
    replies = iter([stream, b'{"message":{"content":"Done."},"done":true,"done_reason":"stop"}\n'])
    bodies = []

    def serve(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, content=next(replies))

    def provider(profile, wire):
        return OllamaProvider(num_ctx=16384, wire=wire, transport=httpx.MockTransport(serve))

    monkeypatch.setattr(hc.runtime.agent, "_provider", provider)
    profile = load_profile("local", data / "none")
    store = new_session(sessions_folder(), data / "work", profile)
    agent = open_agent(store, profile, Mode.DEFAULT, RecordingSink(), sandbox=LOCAL)
    await agent.run("fix it")
    try:  # the session is still open, so its lock is held
        assert main(["inspect", store.meta.id, "--wire"]) == 0
    finally:
        await agent.close()
    out = capsys.readouterr().out
    first, second = (json.dumps(body, ensure_ascii=False, indent=2) for body in bodies)
    assert out.index("request 1 to ollama") < out.index(first) < out.index("response 1")
    assert out.index("response 1") < out.index(second)
    header, *rows = out[out.rindex("turn  step") :].splitlines()
    assert header.split()[:4] == ["turn", "step", "in", "out"] and "prefill s" in header
    assert re.match(r" +1 +1 .* tool use +\w+", rows[0]) and "end turn" in rows[1]
    assert rows[2].startswith("2 requests, 1 tool calls")


# -- the conversation ------------------------------------------------------


async def test_the_conversation_is_what_the_model_saw(data):
    (data / "work/a.txt").write_text("first line\nsecond \x1b[2J line\n")
    script = [
        respond(thought("Let me look."), call("read_file", path="a.txt")),
        tool_call("read_file", path="gone.txt"),
        answer("It has two lines."),
    ]
    agent = start(data, script)
    await agent.run("What is in a.txt?")
    await agent.close()
    _, events = read_session(agent.store.folder)
    text = shown(events)
    parts = [
        "━━ Turn 1 ━━", "[user]", "<environment>", "What is in a.txt?", "── step 1: 100 tokens in",
        "[thinking: 3 words", "[call of read_file]", "[result of read_file]",
        "second \\x1b[2J line",
        "── step 2", "[error of read_file]", "── step 3", "[answer]", "It has two lines.",
    ]  # fmt: skip
    positions = [text.index(part) for part in parts]
    assert positions == sorted(positions)
    assert "Let me look." not in text and "Let me look." in shown(events, thinking=True)
    assert "read_file, read_file" not in (steps := step_table(step_records(events)))
    assert "read_file ✗" in steps and "3 requests, 2 tool calls, 1 of them failed" in steps


async def test_undone_turns_are_marked_and_counted_as_undo_counts_them(data):
    agent = start(data, [answer("one"), answer("two"), answer("three")])
    await agent.run("first")
    await agent.run("second")
    agent.undo()
    await agent.run("third")
    await agent.close()
    _, events = read_session(agent.store.folder)
    text = shown(events)
    order = [
        "━━ Turn 1",
        "━━ A turn that was undone later",
        "second",
        "no longer sees",
        "━━ Turn 2",
    ]
    positions = [text.index(part) for part in order]
    assert positions == sorted(positions) and "━━ Turn 3" not in text
    assert [(r.turn, r.undone) for r in step_records(events)] == [(1, False), (2, True), (2, False)]


def test_a_compaction_replaces_what_is_above():
    summary = text_message(Role.USER, "We were busy.")
    events = [
        Checkpoint(snapshot_id="1"),
        UserInput(message=text_message(Role.USER, "go")),
        ModelStep(response=answer("a"), model="m"),
        Compaction(summary=summary, replaced_until="x", usage=Usage(input_tokens=7)),
        ModelStep(response=answer("b"), model="m"),
        Compaction(summary=summary, replaced_until="x"),  # without a request to the model
    ]
    text = shown(events)
    assert text.count("this replaces everything above") == 2 and "── step 2: 100 tokens" in text
    assert [(r.step, r.usage.input_tokens) for r in step_records(events)] == [
        (1, 100), (None, 7), (2, 100),
    ]  # fmt: skip
    assert "summary" in step_table(step_records(events))


def test_undoing_several_turns_at_once():
    def turn(name):
        return [Checkpoint(snapshot_id=name), ModelStep(response=answer(name), model="m")]

    events = [*turn("1"), *turn("2"), *turn("3"), Rewind(to_checkpoint="2"), *turn("4")]
    records = [(r.turn, r.undone) for r in step_records(events)]
    assert records == [(1, False), (2, True), (3, True), (2, False)]


# -- the rest of the command -----------------------------------------------


async def test_a_session_in_use_with_half_a_line_can_be_read(data, capsys):
    agent = start(data, [answer("one")])
    await agent.run("first")
    log = agent.store.folder / "events.jsonl"
    with open(log, "ab") as file:
        file.write(b'{"kind": "model_')
    size = log.stat().st_size
    assert main(["inspect"]) == 0  # the latest
    assert "one" in capsys.readouterr().out
    assert log.stat().st_size == size  # only a writer may repair it
    await agent.close()


async def test_a_session_without_a_wire_log_says_so(data, capsys):
    agent = start(data, [answer("one")])
    await agent.run("first")
    await agent.close()
    assert main(["inspect", "--wire"]) == 1
    assert "--wire off" in capsys.readouterr().err
    assert main(["inspect", "gone"]) == 1
    assert "there is no session 'gone'" in capsys.readouterr().err


async def test_the_template_comes_from_ollama():
    def serve(request: httpx.Request) -> httpx.Response:
        known = json.loads(request.content) == {"model": "qwen3:8b"}
        return httpx.Response(200 if known else 404, json={"template": "{{ .System }}"})

    transport = httpx.MockTransport(serve)
    assert await chat_template("qwen3:8b", transport=transport) == "{{ .System }}"
    with pytest.raises(ProviderError, match="does not show other"):
        await chat_template("other", transport=transport)


# -- cost ------------------------------------------------------------------


def test_the_cost_of_a_step_counts_cached_tokens_apart():
    usage = Usage(
        input_tokens=1_000, output_tokens=2_000, cache_read_tokens=100_000, cache_write_tokens=3_000
    )
    assert PRICES.cost(usage) == pytest.approx(0.004 + 0.04 + 0.02 + 0.015)


async def test_the_prices_of_the_profile_reach_the_session_and_its_limit(data):
    usage = Usage(input_tokens=1_000, output_tokens=0, cache_read_tokens=9_000)
    agent = start(
        data, [tool_call("read_file", path="x").model_copy(update={"usage": usage})] * 9,
        prices_per_mtok=PRICES, max_cost_usd=0.01,
    )  # fmt: skip
    assert str(await agent.run("go")) == "cost_limit"
    await agent.close()
    meta, events = read_session(agent.store.folder)
    records = step_records(events, meta.prices)
    assert meta.cost_usd == pytest.approx(sum(r.cost_usd for r in records)) == 2 * 0.0058
    assert "90% of the input came from the cache; $0.0116" in step_table(records)


def test_a_table_leaves_out_empty_columns():
    rows = [("a", "", "1"), ("bcd", "", "22")]
    assert table(("x", "y", "z"), rows, left=("x",)) == "x     z\na     1\nbcd  22"
