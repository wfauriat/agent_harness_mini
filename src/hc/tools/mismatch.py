"""Saying why a text was not found in a file, so that the next attempt can be right.

Models that are told only that there is no match tend to send the same text again (DECISIONS.md,
M8). This only explains: an edit that does not match exactly is never applied, because it could
end up in the wrong place.
"""

import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from difflib import SequenceMatcher, get_close_matches

SLACK = 3  # lines that may be missing or too many
MAX_QUOTED = 30  # lines
MAX_COMPARED = 5000  # lines of a file in which similar lines are searched
MAX_NAMED = 3  # differences
SIMILAR = 0.75
LINE_NUMBER = re.compile(r"^ *\d+(?:  |\t)", re.MULTILINE)
ESCAPES = (("\\n", "\n", "a line break"), ("\\t", "\t", "a tab"), ('\\"', '"', "a quote"))


@dataclass(frozen=True, slots=True)
class Pair:
    """Lines of the wanted text and the lines of the file in their place. Either can be empty."""

    wanted: range
    found: range


def explain(text: str, wanted: str) -> str | None:
    """Sentences for the model; None if nothing in the file resembles the wanted text."""
    slip, corrected = _slip(text, wanted)
    if corrected in text:
        return slip
    lines, sought = text.split("\n"), corrected.split("\n")
    pairs = _align(lines, sought)
    if pairs is None:
        return slip
    differences = list(_differences(lines, sought, pairs))
    if not differences:
        return slip
    first, last = pairs[0].found.start, pairs[-1].found.stop
    more = len(differences) - MAX_NAMED
    named = "; ".join(differences[:MAX_NAMED]) + (f"; and {more} more" if more > 0 else "")
    out = [slip] if slip else []
    out.append(f"The closest text is in {_lines(range(first, last))}, but {named}.")
    if any(
        _indent(_comparable(w, sought, lines[f])) != _indent(sought[w])
        for w, f in _same_lines(pairs)
    ):
        out.append("Check the indentation of new_string as well.")
    if any(not pair.wanted for pair in pairs):
        out.append("Repeat in new_string what should stay.")
    if last - first > MAX_QUOTED:
        out.append("Read these lines again.")
        return " ".join(out)
    quoted = "\n".join(lines[first:last])
    return f"{' '.join(out)} For old_string, copy from the exact text of the file:\n{quoted}"


def _slip(text: str, wanted: str) -> tuple[str | None, str]:
    """A mistake in how the text was written down, and the text without it."""
    unnumbered = LINE_NUMBER.sub("", wanted)
    if unnumbered.strip() and unnumbered != wanted and unnumbered in text:
        return "old_string contains the line numbers that read_file prints. Leave them out.", (
            unnumbered
        )
    corrected, names = wanted, []
    for written, meant, name in ESCAPES:
        if written in corrected:
            corrected = corrected.replace(written, meant)
            names.append((written, name))
            if corrected in text:
                break
    # Source code can contain \n for good reasons. Without any line break it is suspicious.
    if names and (corrected in text or ("\\n" in wanted and "\n" not in wanted)):
        written, name = names[0]
        return (
            f"old_string was escaped twice: it contains a backslash and {written[1]} where the "
            f"file has {name}. In the JSON of the call, write {written}, not \\{written}, and do "
            "the same in new_string."
        ), corrected
    return None, wanted


def _plain(line: str) -> str:
    return " ".join(line.split())


def _align(lines: list[str], sought: list[str]) -> list[Pair] | None:
    """The place in the file that has most of the wanted lines, apart from white space."""
    file, want = [_plain(line) for line in lines], [_plain(line) for line in sought]
    positions: dict[str, list[int]] = {}
    for number, line in enumerate(want):
        if line:
            positions.setdefault(line, []).append(number)
    if not positions:
        return None
    # Each line of the file that is wanted votes for where the wanted text would start.
    votes = Counter(i - j for i, line in enumerate(file) for j in positions.get(line, ()))
    if votes:
        near = range(-SLACK, SLACK + 1)
        start = max(votes, key=lambda s: (sum(votes[s + d] for d in near), votes[s], -s))
    elif sum(map(len, positions.values())) == 1 and len(file) <= MAX_COMPARED:
        [line] = positions
        close = get_close_matches(line, filter(None, file), n=1, cutoff=SIMILAR)
        if not close:
            return None
        [number], place = positions[line], file.index(close[0])
        return [Pair(range(number, number + 1), range(place, place + 1))]
    else:
        return None
    low, high = max(0, start - SLACK), min(len(file), start + len(want) + SLACK)
    matcher = SequenceMatcher(None, want, file[low:high], autojunk=False)
    pairs = [Pair(range(a, b), range(low + c, low + d)) for _, a, b, c, d in matcher.get_opcodes()]
    # Lines of the file before and after the wanted text do not belong to it.
    if len(pairs[0].wanted) < len(pairs[0].found):
        stop = pairs[0].found.stop
        pairs[0] = Pair(pairs[0].wanted, range(stop - len(pairs[0].wanted), stop))
    if len(pairs[-1].wanted) < len(pairs[-1].found):
        begin = pairs[-1].found.start
        pairs[-1] = Pair(pairs[-1].wanted, range(begin, begin + len(pairs[-1].wanted)))
    pairs = [pair for pair in pairs if pair.wanted or pair.found]
    matched = sum(bool(want[w]) for w, f in _same_lines(pairs) if want[w] == file[f])
    return pairs if 2 * matched >= sum(map(len, positions.values())) else None


def _same_lines(pairs: list[Pair]) -> Iterator[tuple[int, int]]:
    """Positions in the wanted text and in the file, where both have as many lines."""
    for pair in pairs:
        if len(pair.wanted) == len(pair.found):
            yield from zip(pair.wanted, pair.found, strict=True)


def _differences(lines: list[str], sought: list[str], pairs: list[Pair]) -> Iterator[str]:
    spaces: list[str] = []
    for pair in pairs:
        if not pair.wanted:
            yield f"old_string leaves out {_lines(pair.found)}"
        elif not pair.found:
            line = sought[pair.wanted.start].strip()
            what = f"the line `{_short(line)}`" if line else "an empty line"
            yield f"old_string has {what}, which is not there in the file"
        elif len(pair.wanted) != len(pair.found):
            yield f"{_lines(pair.found)} are different"
        else:
            for w, f in zip(pair.wanted, pair.found, strict=True):
                want, have = sought[w], _comparable(w, sought, lines[f])
                if _plain(want) != _plain(have):
                    yield f"line {f + 1} is different"
                elif want != have:
                    spaces.append(_white_space(f + 1, want, have))
    if spaces:
        yield spaces[0] + (", and other lines differ in white space too" if spaces[1:] else "")


def _comparable(number: int, sought: list[str], have: str) -> str:
    """The part of a line of the file that this wanted line stands for: the wanted text may start
    and end in the middle of a line."""
    want = sought[number]
    if number == 0 and have.endswith(want) or number == len(sought) - 1 and have.startswith(want):
        return want
    return have.lstrip() if number == 0 and not _indent(want) else have


def _white_space(number: int, want: str, have: str) -> str:
    if have.rstrip("\r") == want:
        return f"line {number} ends with a carriage return (\\r)"
    if _indent(want) != _indent(have):
        mine, theirs = _count(_indent(want)), _count(_indent(have))
        return f"line {number} starts with {theirs} in the file and with {mine} in old_string"
    if want.strip() != have.strip():
        return f"line {number} has other spaces between its words"
    return f"line {number} has other white space at its end"


def _indent(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def _count(indent: str) -> str:
    for character, name in ((" ", "space"), ("\t", "tab")):
        if indent and not indent.strip(character):
            return f"{len(indent)} {name}{'s' if len(indent) > 1 else ''}"
    return "a mix of tabs and spaces" if indent else "no space"


def _lines(numbers: range) -> str:
    """As read_file counts them, from 1."""
    if len(numbers) == 1:
        return f"line {numbers.start + 1}"
    return f"lines {numbers.start + 1} to {numbers.stop}"


def _short(text: str) -> str:
    return text if len(text) <= 80 else text[:80] + "..."
