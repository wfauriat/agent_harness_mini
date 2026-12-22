"""Removing secrets from what is written to disk. Only recognisable forms are caught."""

import math
import re
from collections import Counter
from typing import Any

MARK = "[redacted]"
KNOWN_FORMS = re.compile(
    r"(?<![\w-])(?:"
    r"sk-(?=[\w-]*\d)[\w-]{20,}"  # Anthropic, OpenAI
    r"|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_\w{30,}|glpat-[\w-]{20,}"
    r"|xox[abeprs]-[\w-]{10,}|AKIA[0-9A-Z]{16}|AIza[\w-]{35}"
    r"|eyJ[\w-]{10,}\.eyJ[\w-]{10,}\.[\w-]{10,}"  # JSON web tokens
    r")|-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)",
    re.DOTALL,
)
SECRET_NAME = r"(?:token|secret|passw(?:or)?d|api[_-]?key|access[_-]?key|credentials?)"
NAMED = re.compile(
    rf"({SECRET_NAME}[\w-]*[\"']?\s*(?:[:=]|=>)\s*[\"']?|\bbearer\s+)([\w+/=.~-]{{12,}})(?![\w(\[])",
    re.IGNORECASE,
)
IN_URL = re.compile(r"(://[^\s/:@]+:)[^\s/@]+(?=@)")


def redact(text: str) -> str:
    text = KNOWN_FORMS.sub(MARK, text)
    text = IN_URL.sub(rf"\1{MARK}", text)
    return NAMED.sub(lambda m: m[1] + (MARK if _looks_random(m[2]) else m[2]), text)


def redact_json(value: Any, name: str = "") -> Any:
    """The same for every string in a JSON value; `name` is the key it was found under."""
    match value:
        case str():
            named = re.search(SECRET_NAME, name, re.IGNORECASE) and _looks_random(value)
            return MARK if named else redact(value)
        case dict():
            return {key: redact_json(item, key) for key, item in value.items()}
        case list() | tuple():
            return [redact_json(item, name) for item in value]
        case _:
            return value


def _looks_random(value: str) -> bool:
    """Unlike the identifiers that follow such names in code."""
    if len(value) < 12 or not (re.search(r"\d", value) and re.search(r"[A-Za-z]", value)):
        return False
    counts = Counter(value).values()
    return -sum(n / len(value) * math.log2(n / len(value)) for n in counts) > 3
