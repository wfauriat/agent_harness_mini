"""Settings from the user's configuration file, and rules from the project's.

A project's file comes with the repository, so it is not trusted: it can only add restrictions.
"""

import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from hc.core.errors import HarnessError
from hc.core.types import Frozen
from hc.policy.paths import PROJECT_CONFIG
from hc.policy.permissions import Rule, Verdict
from hc.providers.base import Reasoning
from hc.telemetry.steps import Prices

USER_CONFIG = Path("~/.config/hc/config.toml")

DEFAULTS = """
[profiles.local]
provider = "ollama"
model = "qwen3:8b"
prompt_profile = "small"
reasoning = "high"
max_output_tokens = 4096
max_tool_output = 6000             # about 2,000 tokens, an eighth of the window
[profiles.local.options]
num_ctx = 16384                    # the largest that stays on the GPU: DECISIONS.md, P1
temperature = 0.6
top_p = 0.95
top_k = 20
seed = 0
"""


class Profile(Frozen):
    provider: str
    model: str
    prompt_profile: str
    reasoning: Reasoning
    max_output_tokens: int
    max_steps: int = 40  # per turn
    max_turn_s: float | None = None  # checked between steps
    max_cost_usd: float | None = None  # per session
    prices_per_mtok: Prices | None = None  # None for a model that costs nothing
    max_tool_output: int = 30_000  # characters of one tool result
    compaction_threshold: float = 0.8  # share of the window, with room for the output
    options: dict[str, Any] = {}


class SandboxSettings(Frozen):
    kind: Literal["bwrap", "local"] = "bwrap"  # local confines nothing
    read_only: tuple[Path, ...] = ()  # more folders that commands may read


def _read(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return tomllib.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise HarnessError(f"{path} cannot be read: {error}") from error


def load_sandbox_settings(path: Path | None = None) -> SandboxSettings:
    path = path or USER_CONFIG.expanduser()
    try:
        return SandboxSettings.model_validate(_read(path).get("sandbox", {}))
    except ValidationError as error:
        raise HarnessError(f"the [sandbox] settings in {path} are not valid: {error}") from error


def load_rules(workspace: Path, path: Path | None = None) -> list[Rule]:
    """The user's rules, then the project's, which may ask or deny but not allow."""
    rules = _rules(path or USER_CONFIG.expanduser(), "user")
    project = workspace / PROJECT_CONFIG
    if unknown := _read(project).keys() - {"rules"}:
        names = ", ".join(sorted(unknown))
        raise HarnessError(f"{project}: a project may only contain rules, not {names}")
    for rule in (added := _rules(project, "project")):
        if rule.verdict is Verdict.ALLOW:
            raise HarnessError(f"{project}: a project may only add ask and deny rules, not {rule}")
    return rules + added


def _rules(path: Path, source: str) -> list[Rule]:
    try:
        return [
            Rule.model_validate(entry | {"source": source})
            for entry in _read(path).get("rules", [])
        ]
    except (ValidationError, TypeError) as error:
        raise HarnessError(f"the rules in {path} are not valid: {error}") from error


def load_profile(name: str = "local", path: Path | None = None) -> Profile:
    """A user profile with a built-in name changes only the settings it mentions."""
    path = path or USER_CONFIG.expanduser()
    built_in = tomllib.loads(DEFAULTS)["profiles"]
    own = _read(path).get("profiles", {})
    if name not in built_in and name not in own:
        known = ", ".join(sorted(built_in | own))
        raise HarnessError(f"no profile named {name!r}; known profiles: {known}")
    base, changes = built_in.get(name, {}), own.get(name, {})
    options = base.get("options", {}) | changes.get("options", {})
    return Profile.model_validate(base | changes | {"options": options})
