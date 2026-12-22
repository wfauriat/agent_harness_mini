"""Command line entry point."""

import argparse
import sys
from contextlib import closing
from pathlib import Path

from hc.core.errors import HarnessError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hc")
    commands = parser.add_subparsers(dest="command", required=True)

    probe = commands.add_parser("probe", help="measure a local model server")
    probe.add_argument("target", choices=["ollama"])
    probe.add_argument("--model", default="qwen3:8b")
    probe.add_argument("--host", default="http://localhost:11434")
    probe.add_argument("--only", help="comma-separated probes, e.g. P1,P4")
    probe.add_argument("--record", type=Path, help="save raw streams and results here")
    probe.set_defaults(run=_probe)

    undo = commands.add_parser("undo", help="take back the last turn of a session")
    undo.add_argument("session")
    undo.add_argument("--turn", type=int, help="take back this turn and all later ones")
    undo.set_defaults(run=_undo)

    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except HarnessError as error:
        print(f"hc: {error}", file=sys.stderr)
        return 1


def _probe(args: argparse.Namespace) -> int:
    from hc.providers.ollama_probe import run_probes

    only = set(args.only.upper().split(",")) if args.only else None
    return run_probes(args.host, args.model, only=only, record=args.record)


def _undo(args: argparse.Namespace) -> int:
    from hc.policy.approval import visible
    from hc.session.checkpoints import undo
    from hc.session.store import DiskStore, sessions_folder

    with closing(DiskStore.load(sessions_folder(), args.session)) as store:
        workspace = store.meta.workspace
        if not workspace.is_dir():
            raise HarnessError(f"the workspace {workspace} is not there")
        done = undo(store, store.blobs, workspace, args.turn)

    print(f"Took back {len(done.requests)} turn(s) in {workspace}:")
    for request in done.requests:
        print(f"  {visible(' '.join(request.split()))[:100]}")
    for name in done.restored:
        print(f"restored  {name}")
    for name in done.deleted:
        print(f"deleted   {name}")
    if not (done.restored or done.deleted or done.failed):
        print("No file needed to be restored.")
    for name, copy in done.overwritten:
        print(f"{name} had been changed since by something else. That version is saved in {copy}")
    for name, reason in done.failed:
        print(f"NOT restored: {name}: {reason}")
    for name in done.empty_folders:
        print(f"left behind: the empty folder {name}")
    if done.commands:
        print("NOT undone: whatever else these commands changed:")
        for command in done.commands:
            print("  " + visible(command).replace("\n", "\n  "))
    return 1 if done.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
