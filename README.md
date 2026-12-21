# Harness companion

A small coding-agent harness, built milestone by milestone from `SPEC.md`.
Deviations and measurements are in `DECISIONS.md`.

    uv sync
    uv run pytest                 # offline unit tests
    uv run hc probe ollama        # measure the local Ollama server

`examples/toy_repo` is broken on purpose: two failing tests and one lint error.

Live tests are skipped unless selected:

    uv run pytest -m ollama tests/live
