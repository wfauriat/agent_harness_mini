# Harness companion

A small coding-agent harness, built milestone by milestone from `SPEC.md`.
Deviations and measurements are in `DECISIONS.md`.

    uv sync
    uv run pytest                 # offline unit tests
    uv run hc probe ollama        # measure the local Ollama server

`examples/toy_repo` is broken on purpose: two failing tests and one lint error.

Live tests are skipped unless selected:

    uv run pytest -m ollama tests/live

## Safety

Commands run in a sandbox (bubblewrap): no network, no home directory, a read-only system, and a
workspace in which protected files (`.env*`, keys) are hidden and `.git` is read-only. The agent
therefore cannot commit. The harness does not start if the sandbox does not work.

**Ubuntu 24.04 and later** stop bubblewrap through AppArmor ("setting up uid map: Permission
denied"). Install the profile that Ubuntu ships for it:

    apt-get download apparmor-profiles
    dpkg-deb --fsys-tarfile apparmor-profiles_*.deb |
      tar -xO ./usr/share/apparmor/extra-profiles/bwrap-userns-restrict |
      sudo tee /etc/apparmor.d/bwrap-userns-restrict >/dev/null
    sudo apparmor_parser -r /etc/apparmor.d/bwrap-userns-restrict

| Mode | Reading, routine commands | Edits in the workspace | Other commands |
| :-- | :-- | :-- | :-- |
| `plan` | run | denied | denied |
| `default` | run | ask | ask |
| `accept_edits` | run | run | ask |
| `autonomous` | run | run | denied |

Routine commands are `git status`, `git diff`, `git log`, `ls`, `pwd`, `cat`, `head`, `tail`, `wc`,
`pytest` and `ruff check`, without options that write files.

## Configuration

`~/.config/hc/config.toml`:

    [sandbox]
    # Folders that commands may read besides the workspace. If one has a bin folder, its programs
    # come first on the PATH. Without this, tools installed in your home directory are missing.
    read_only = ["~/Documents/Sandbox/agent_harness_mini/.venv"]

    [[rules]]
    verdict = "allow"          # or "ask", "deny"; deny wins over ask, and ask over allow
    tool = "bash"
    pattern = "make test*"     # for file tools, a path in the workspace, such as "docs/*"

A project can add `ask` and `deny` rules in `.hc.toml`, but nothing that loosens these settings.
A deny rule on a path binds the file tools and redirections; it does not hide the file from `cat`
or from searches.
