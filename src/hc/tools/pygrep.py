"""A small stand-in for ripgrep, run as its own process.

A separate process can be killed: a badly behaved regular expression would otherwise block the
whole harness, because `re` never yields.
"""

import argparse
import os
import re
import sys
from pathlib import Path

from hc.policy.paths import open_beneath
from hc.tools.walk import glob_regex, walk_files

MAX_COLUMNS = 500


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["files", "lines", "count"], required=True)
    parser.add_argument("--ignore-case", action="store_true")
    parser.add_argument("--glob")
    parser.add_argument("pattern")
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    try:
        regex = re.compile(args.pattern, re.IGNORECASE if args.ignore_case else 0)
    except re.error as error:
        print(f"regex parse error: {error}", file=sys.stderr)
        return 2
    wanted = glob_regex(args.glob) if args.glob else None
    cwd = Path.cwd().resolve()
    target = cwd / args.path  # canonical already
    inside = target.is_relative_to(cwd)  # otherwise it is a saved output
    root = cwd if inside else target.parent
    found = False
    for path in [target] if target.is_file() else walk_files(root, target):
        name = path.relative_to(cwd).as_posix() if inside else str(path)
        if wanted and not wanted.fullmatch(name):
            continue
        try:
            with open(open_beneath(root, path, os.O_RDONLY), "rb") as file:
                data = file.read()
        except OSError:
            continue
        if b"\0" in data[:8192]:
            continue
        count = 0
        for number, line in enumerate(data.decode(errors="replace").splitlines(), 1):
            if not regex.search(line):
                continue
            count += 1
            if args.mode == "files":
                print(name)
                break
            if args.mode == "lines":
                print(f"{name}:{number}:{line[:MAX_COLUMNS]}")
        if count and args.mode == "count":
            print(f"{name}:{count}")
        found |= count > 0
    return 0 if found else 1


if __name__ == "__main__":
    sys.exit(main())
