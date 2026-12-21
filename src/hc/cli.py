"""Command line entry point."""

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hc")
    commands = parser.add_subparsers(dest="command", required=True)
    probe = commands.add_parser("probe", help="measure a local model server")
    probe.add_argument("target", choices=["ollama"])
    probe.add_argument("--model", default="qwen3:8b")
    probe.add_argument("--host", default="http://localhost:11434")
    probe.add_argument("--only", help="comma-separated probes, e.g. P1,P4")
    probe.add_argument("--record", type=Path, help="save raw streams and results here")
    args = parser.parse_args(argv)

    from hc.providers.ollama_probe import run_probes

    only = set(args.only.upper().split(",")) if args.only else None
    return run_probes(args.host, args.model, only=only, record=args.record)


if __name__ == "__main__":
    raise SystemExit(main())
