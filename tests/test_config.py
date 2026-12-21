import pytest

from hc.config import load_profile
from hc.core.errors import HarnessError


def test_user_settings_override_only_what_they_mention(tmp_path):
    path = tmp_path / "config.toml"
    assert load_profile("local", path).options["num_ctx"] == 16384
    path.write_text('[profiles.local]\nmodel = "other"\n[profiles.local.options]\nseed = 7\n')
    profile = load_profile("local", path)
    assert (profile.model, profile.reasoning) == ("other", "high")
    assert (profile.options["seed"], profile.options["num_ctx"]) == (7, 16384)
    with pytest.raises(HarnessError, match="known profiles: local"):
        load_profile("nope", path)
