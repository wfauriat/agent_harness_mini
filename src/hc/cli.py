"""Command line entry point."""

import argparse
import asyncio
import sys
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from hc.core.errors import HarnessError

if TYPE_CHECKING:
    from hc.policy.approval import ApprovalPort
    from hc.runtime.agent import Agent
    from hc.ui.terminal import Terminal

MODES = ("plan", "default", "accept_edits", "autonomous")  # imports are left to the commands


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hc")
    commands = parser.add_subparsers(dest="command", required=True)

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--profile", default="local", help="from the configuration file")
    shared.add_argument("--hide-thinking", action="store_true", help="show only that it thinks")
    shared.add_argument(
        "--wire", choices=["off", "on", "full"], default="on", help="log of the model traffic"
    )
    where = argparse.ArgumentParser(add_help=False)
    where.add_argument("--workspace", type=Path, default=Path(), help="default: this folder")

    chat = commands.add_parser("chat", parents=[shared, where], help="talk to the agent")
    chat.add_argument("--mode", choices=MODES, default="default")
    chat.set_defaults(run=_chat)

    run = commands.add_parser("run", parents=[shared, where], help="one task, without questions")
    run.add_argument("--mode", choices=MODES, default="plan", help="default: plan, read-only")
    run.add_argument("task")
    run.set_defaults(run=_run)

    resume = commands.add_parser("resume", parents=[shared], help="continue a session")
    resume.add_argument("session", nargs="?", help="default: the latest")
    resume.add_argument("--mode", choices=MODES, default="default")
    resume.set_defaults(run=_chat)

    undo = commands.add_parser("undo", help="take back the last turn of a session")
    undo.add_argument("session")
    undo.add_argument("--turn", type=int, help="take back this turn and all later ones")
    undo.set_defaults(run=_undo)

    inspect = commands.add_parser("inspect", help="look at a recorded session")
    inspect.add_argument("session", nargs="?", help="or its folder; default: the latest")
    inspect.add_argument("--thinking", action="store_true", help="show the reasoning in full")
    inspect.add_argument("--wire", action="store_true", help="the exact requests and answers")
    inspect.add_argument(
        "--template", action="store_true", help="how Ollama turns a request into the prompt"
    )
    inspect.set_defaults(run=_inspect)

    evaluate = commands.add_parser("eval", help="run a suite of tasks and report how it went")
    evaluate.add_argument("suite", type=Path, help="a folder of tasks, or one of its files")
    evaluate.add_argument("--profile", default="local", help="from the configuration file")
    evaluate.add_argument("--runs", type=positive, default=3, help="of each task; default: 3")
    evaluate.add_argument("--wire", choices=["off", "on", "full"], default="on")
    evaluate.set_defaults(run=_eval)

    probe = commands.add_parser("probe", help="measure a local model server")
    probe.add_argument("target", choices=["ollama"])
    probe.add_argument("--model", default="qwen3:8b")
    probe.add_argument("--host", default="http://localhost:11434")
    probe.add_argument("--only", help="comma-separated probes, e.g. P1,P4")
    probe.add_argument("--record", type=Path, help="save raw streams and results here")
    probe.set_defaults(run=_probe)

    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except HarnessError as error:
        print(f"hc: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


def positive(text: str) -> int:
    if (number := int(text)) < 1:
        raise ValueError
    return number


def _chat(args: argparse.Namespace) -> int:
    from hc.session.checkpoints import turns
    from hc.ui.chat import Chat
    from hc.ui.keyboard import Keyboard
    from hc.ui.terminal import Terminal

    keyboard = Keyboard()
    terminal = Terminal(keyboard=keyboard, hide_thinking=args.hide_thinking)
    with asyncio.Runner() as runner:
        agent = _open(args, terminal, approvals=terminal)
        chat = Chat(runner, agent, terminal, keyboard)
        try:
            meta = agent.store.meta
            terminal.print(f"{meta.model} in {meta.workspace}, {args.mode} mode. /help for help.")
            if args.command == "resume":
                count = len(turns(agent.store.events))
                terminal.print(f"Resuming {meta.title!r}, {count} turns so far.", "dim")
            _warn(args, terminal)
            for call in agent.unanswered:
                terminal.message(f"It is not known how this ended: {call.name} {call.arguments}")
            for warning in runner.run(agent.prepare()):
                terminal.message(warning)
            chat.run()
        finally:
            session = chat.agent.store.meta.id
            runner.run(chat.agent.close())
        if chat.agent.store.events:
            terminal.print(f"To go on with this session: hc resume {session}", "dim")
    return 0


def _run(args: argparse.Namespace) -> int:
    from hc.context.manager import project
    from hc.runtime.loop import TurnEnd
    from hc.ui.terminal import Terminal, make_console

    terminal = Terminal(make_console(stderr=True), hide_thinking=args.hide_thinking)
    with asyncio.Runner() as runner:
        agent = _open(args, terminal, approvals=None)
        try:
            _warn(args, terminal)
            for warning in runner.run(agent.prepare()):
                terminal.message(warning)
            end = runner.run(agent.run(args.task))
            answer = project(agent.store.events)[-1].text().strip()
        finally:
            terminal.close_block()
            session = agent.store.meta.id
            runner.run(agent.close())
    if not sys.stdout.isatty():  # otherwise it is on the screen already
        print(answer)
    terminal.print(f"[{end}] To go on with this session: hc resume {session}", "dim")
    return 0 if end is TurnEnd.ANSWERED else 1


def _warn(args: argparse.Namespace, terminal: "Terminal") -> None:
    if args.mode == "autonomous":
        terminal.message(
            "Autonomous mode: edits and routine commands run without asking. Use it on a copy, or "
            "where everything is committed."
        )


def _open(
    args: argparse.Namespace, terminal: "Terminal", approvals: "ApprovalPort | None"
) -> "Agent":
    from hc.config import load_profile, load_rules, load_sandbox_settings
    from hc.policy.permissions import Mode
    from hc.runtime.agent import new_session, open_agent
    from hc.session.store import DiskStore, latest_session, sessions_folder

    profile = load_profile(args.profile)
    root = sessions_folder()
    if args.command == "resume":
        store = DiskStore.load(root, args.session or latest_session(root))
    else:
        store = new_session(root, args.workspace, profile)
    try:
        return open_agent(
            store,
            profile,
            Mode(args.mode),
            terminal,
            approvals=approvals,
            rules=load_rules(store.meta.workspace),
            sandbox=load_sandbox_settings(),
            wire=args.wire,
        )
    except BaseException:
        store.close()
        raise


def _undo(args: argparse.Namespace) -> int:
    from hc.session.checkpoints import undo
    from hc.session.store import DiskStore, sessions_folder
    from hc.ui.chat import undo_report

    with closing(DiskStore.load(sessions_folder(), args.session)) as store:
        workspace = store.meta.workspace
        if not workspace.is_dir():
            raise HarnessError(f"the workspace {workspace} is not there")
        done = undo(store, store.blobs, workspace, args.turn)
    print(f"In {workspace}:\n{undo_report(done)}")
    return 1 if done.failed else 0


def _inspect(args: argparse.Namespace) -> int:
    from hc.providers.ollama import chat_template
    from hc.session.store import find_session, latest_session, read_session, sessions_folder
    from hc.telemetry.steps import step_records
    from hc.ui.inspect import conversation, overview, step_table, wire
    from hc.ui.terminal import Terminal

    given = args.session
    if given and "/" in given:  # the evaluation keeps its sessions elsewhere
        folder = Path(given)
    else:
        root = sessions_folder()
        folder = find_session(root, given or latest_session(root))
    meta, events = read_session(folder)
    terminal = Terminal()
    terminal.print(overview(meta))
    if args.template:
        if meta.provider != "ollama":
            raise HarnessError(
                f"only Ollama shows its template, and this model ran on {meta.provider}"
            )
        terminal.print("\n" + asyncio.run(chat_template(meta.model)))
    if args.wire:
        for text, style in wire(folder / "wire.jsonl"):
            terminal.print(text, style)
    if args.thinking or not (args.template or args.wire):
        for text, style in conversation(events, thinking=args.thinking):
            terminal.print(text, style)
    terminal.print("\n" + step_table(step_records(events, meta.prices)))
    return 0


def _eval(args: argparse.Namespace) -> int:
    from hc.config import load_profile
    from hc.evaluation.report import one_line, report, save
    from hc.evaluation.runner import RunResult, run_suite
    from hc.evaluation.tasks import load_suite
    from hc.session.store import sessions_folder

    profile = load_profile(args.profile)
    tasks = load_suite(args.suite)
    folder = sessions_folder().with_name("evals") / f"{datetime.now():%Y%m%d-%H%M%S}"
    folder.mkdir(parents=True, mode=0o700)
    results: list[RunResult] = []

    def done(result: RunResult) -> None:
        results.append(result)
        save(folder / "report.json", args.suite, args.profile, profile, results)
        print(f"[{len(results)}/{len(tasks) * args.runs}] {one_line(result)}", flush=True)

    def warn(text: str) -> None:
        print(f"! {text}", file=sys.stderr, flush=True)

    intro = f"{len(tasks)} tasks, {args.runs} runs each, {profile.model}. Everything is in {folder}"
    print(intro, flush=True)
    try:
        asyncio.run(
            run_suite(tasks, profile, args.runs, folder, done=done, warn=warn, wire=args.wire)
        )
    finally:  # also when it is stopped early
        if results:
            print(f"\n{report(results)}")
    return 0


def _probe(args: argparse.Namespace) -> int:
    from hc.providers.ollama_probe import run_probes

    only = set(args.only.upper().split(",")) if args.only else None
    return run_probes(args.host, args.model, only=only, record=args.record)


if __name__ == "__main__":
    raise SystemExit(main())
