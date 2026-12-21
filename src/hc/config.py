"""Profiles: built-in defaults, overridden by the user's configuration file."""

import tomllib
from pathlib import Path
from typing import Any

from hc.core.errors import HarnessError
from hc.core.types import Frozen
from hc.providers.base import Reasoning

USER_CONFIG = Path("~/.config/hc/config.toml")

DEFAULTS = """
[profiles.local]
provider = "ollama"
model = "qwen3:8b"
prompt_profile = "small"
reasoning = "high"
max_output_tokens = 4096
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
    options: dict[str, Any] = {}


def load_profile(name: str = "local", path: Path | None = None) -> Profile:
    """A user profile with a built-in name changes only the settings it mentions."""
    path = path or USER_CONFIG.expanduser()
    built_in = tomllib.loads(DEFAULTS)["profiles"]
    own = tomllib.loads(path.read_text()).get("profiles", {}) if path.exists() else {}
    if name not in built_in and name not in own:
        known = ", ".join(sorted(built_in | own))
        raise HarnessError(f"no profile named {name!r}; known profiles: {known}")
    base, changes = built_in.get(name, {}), own.get(name, {})
    options = base.get("options", {}) | changes.get("options", {})
    return Profile.model_validate(base | changes | {"options": options})
