# Harness companion: build specification

*Specification for a minimal, runnable coding-agent harness. Written 21 December 2026, to start a separate build session.*

---

## 0. Purpose, and how this document relates to the note

**What is to be built.** A small but functional coding-agent harness in Python that implements the architecture of the long-form note *Anatomy of an agent harness*. It has three model providers behind one interface:

- a **scripted** provider, which replays predetermined responses, for tests;
- a **local Ollama** provider, driving `qwen3:8b` on this machine, for free experiments with full visibility of reasoning, requests and timings;
- a **Claude** provider, driving a larger model through Anthropic's API, behind an explicit flag and a cost cap.

**Two readers, two uses.**

- *The building session* (a Claude Code session or a person) uses this specification as the authority on **what to build**: scope, interfaces, behaviours and acceptance tests. It is written to be sufficient on its own.
- *The learner* uses the note as the authority on **why**. Every milestone below cites the sections of the note it implements, so the build doubles as a training path: read the cited sections, build the milestone, check its acceptance tests, then compare the result with the note.

**The note.** `/home/ai-user/Documents/Sandbox/miscMD/Notes/AI_late_2026/agent_harness/agent_harness_architecture.md`, about 36,000 words. Do not read it whole. For each milestone, read only the cited sections; `grep -n '^##' agent_harness_architecture.md` lists the headings. Its code sketches were never executed, and they leave helpers undefined. Treat them as design, not as code to paste.

**When the two disagree.** This specification wins for the companion. Every deviation from the note, or from this specification, is recorded in `DECISIONS.md` with its reason. Deviations that reveal a flaw in the note are worth feeding back into it later.

---

## 1. Scope

**In scope for version 1.**

- The neutral data model, the event log and its projection (note, Chapter 2).
- Three providers behind one `Provider` port, each declaring its capabilities (Chapter 3; Sections 14.4 and 3.5).
- Seven tools: `read_file`, `list_files`, `grep`, `edit_file`, `write_file`, `bash`, `todo`. The executor keeps the order the model gave (Chapter 4).
- The permission engine, an approval prompt once per round, path confinement and a bubblewrap sandbox for the shell (Chapter 5).
- The system prompt, the environment preamble, notes during the session, and diagnostics after edits (Chapter 6).
- The context budget and whole-history compaction (Chapter 7).
- The loop with its state machine, limits, runaway detection and interruption (Chapter 8).
- JSON Lines persistence, resume and undo (Chapter 9).
- One read-only `explore` sub-agent tool (Chapter 10).
- Per-step telemetry, cost accounting and a small evaluation suite (Chapter 11).
- A terminal interface built for transparency (Section 8.6).

**Out of scope for version 1.** MCP; LangChain and LangGraph; web and IDE front-ends; containers and microVMs; git worktrees and the writing `task` sub-agent; `web_fetch` and exposure tracking; language servers and embeddings; server-side compaction; OpenTelemetry export. The stretch milestones of Section 13 pick some of these up.

---

## 2. Target environment

As checked on this machine on 21 December 2026:

| Item | Value |
| :----------- | :--------------------------------------------- |
| System | Linux, Intel i7-12700H (20 threads), 15 GB RAM |
| GPU | NVIDIA RTX 4060 Laptop, 8 GB VRAM |
| Python | 3.12.3; `uv` available at `/usr/local/bin/uv` |
| Sandboxing | `bwrap` (bubblewrap) at `/usr/bin/bwrap`; `docker` also present |
| Ollama | 0.17.5, serving `http://localhost:11434` |
| Local model | `qwen3:8b`: 8.2B parameters, Q4_K_M, 5.2 GB, maximum context 40,960, capabilities `tools` and `thinking` |
| Other | `git`; `rg` may be a shell alias only, so detect it with `shutil.which` |

**Project location.** A new git repository at `~/Documents/Sandbox/harness-companion/`, separate from the notes repository. Copy this file into it as `SPEC.md` at milestone M0.

**Memory budget for the local model.** The weights take about 5.2 GB of the 8 GB. Qwen3-8B has 36 layers, 8 key-value heads and a head dimension of 128, so its KV cache costs about 0.15 MB per token at 16-bit precision: roughly 2.4 GB for 16,384 tokens. Expect about 12k–16k tokens of context fully on the GPU at 16-bit, and about 24k–32k if the Ollama server runs with an 8-bit KV cache (`OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`). Changing those settings means restarting the Ollama service, which is the user's decision. Milestone M0 measures the real figure.

---

## 3. Architecture

### 3.1 Package layout

```text
harness-companion/
  pyproject.toml            uv-managed; Python 3.12
  SPEC.md                   copy of this file
  DECISIONS.md              deviations and their reasons
  README.md                 how to run, profiles, safety notes
  src/hc/
    core/types.py           parts, messages, stop reasons, usage, events
    core/errors.py          harness exceptions (ProviderRateLimited, ...)
    providers/base.py       Provider, ModelRequest, StreamEvent, Capabilities
    providers/scripted.py
    providers/ollama.py
    providers/anthropic.py
    tools/base.py           Tool, Effect, ToolContext, ToolRegistry, validate_call
    tools/builtin/          read_file, list_files, grep, edit_file, write_file, bash, todo
    tools/executor.py       Prepared, ordered_batches, ToolExecutor
    tools/shaping.py        output caps, offloading to blobs
    tools/diagnostics.py    ruff-based diagnostics service
    policy/permissions.py   Verdict, Rule, Decision, PermissionEngine
    policy/bash_analysis.py
    policy/paths.py         confine
    policy/approval.py      ApprovalPort and its terminal implementation
    sandbox/base.py         Sandbox protocol
    sandbox/shell.py        persistent shell protocol (sentinel, timeouts)
    sandbox/local.py        unconfined shell: development and tests only
    sandbox/bwrap.py        bubblewrap sandbox around the same shell
    context/prompts/        system prompt per prompt profile (small.md, large.md)
    context/preamble.py     EnvFacts, environment_preamble
    context/notes.py        Note, NotePolicy
    context/manager.py      budget, projection, compaction
    runtime/loop.py         AgentLoop
    runtime/hooks.py        HookBus
    runtime/subagents.py    the explore tool
    session/store.py        JSON Lines event log, resume
    session/wire.py         wire log: request bodies and raw stream
    session/checkpoints.py  file snapshots, undo
    telemetry/steps.py      per-step records, cost
    ui/terminal.py          rendering, approvals, interrupts
    cli.py
  tests/                    unit tests: no network, no Ollama
  tests/live/               marked tests: ollama, paid
  examples/toy_repo/        a small Python project with failing tests
  evals/tasks/              task definitions for the mini-evaluation
```

### 3.2 Dependencies

- **Runtime:** `pydantic` 2, `httpx` (Ollama), `anthropic` (latest release; check the version at M10), `rich` (terminal).
- **Development:** `pytest`, `pytest-asyncio`, `hypothesis`, `ruff`, `pyright`.
- **Standard library** for the command line (`argparse`) and configuration (`tomllib`).

---

## 4. Normative interfaces

Signatures and fields are binding. Bodies follow the cited sections of the note, with the corrections listed here.

### 4.1 Core types (note, Sections 2.2–2.4)

- `Frozen`: a pydantic base model with `frozen=True, extra="forbid"`.
- Parts, as a discriminated union on `type`:
  - `TextPart(text)`.
  - `ToolCall(id, name, arguments: dict, raw_arguments: str | None)`.
  - `ToolResult(call_id, content: list[TextPart], is_error)`.
  - `OpaquePart(vendor, kind: Literal["reasoning", "other"], payload: dict, visible_text: str | None)`.
  - Images are out of scope for version 1.
- `OpaquePart.kind` extends the note. It lets the interface and telemetry treat reasoning uniformly across vendors. Ollama thinking is `kind="reasoning"` with `payload={"thinking": text}` and `visible_text=text`. Claude thinking is `kind="reasoning"` with the signed block as payload.
- `Message(role: Role, parts: tuple[Part, ...], vendor: str | None, raw: tuple[dict, ...] | None)`. `Role` is `user`, `assistant`, `tool` or `system`.
- `StopReason`: `END_TURN`, `TOOL_USE`, `MAX_TOKENS`, `PAUSED`, `REFUSAL`, `CONTEXT_OVERFLOW`, `OTHER`.
- `Usage`: `input_tokens`, `output_tokens`. Optional fields default to `None` when a provider does not report them:
  - `cache_read_tokens`, `cache_write_tokens` (Claude);
  - `prefill_ms`, `decode_ms`, `load_ms` (Ollama).
- `ModelResponse(message, stop, usage, request_id: str | None, stop_detail: str | None, latency_ms, ttft_ms)`. The time to first token is measured by the harness.
- Events, as a discriminated union on `kind`, each with `id`, `at` and `schema_version`:
  - `UserInput`, `ModelStep`, `ToolRound`, `PermissionDecision`, `SystemNote`, `Compaction`, `Checkpoint`, as in the note;
  - `Interruption(call_ids, reason)`;
  - `Rewind(to_checkpoint)`.

### 4.2 Provider port (Sections 3.1 and 14.4)

```python
Reasoning = Literal["off", "low", "medium", "high", "xhigh", "max"]

class Capabilities(Frozen):
    context_window: int                 # what the harness budgets against
    reasoning_visibility: Literal["raw", "summary", "none"]
    reasoning_replay: Literal["template", "signed_verbatim", "none"]
    cache: Literal["implicit_prefix", "explicit_breakpoints", "none"]
    sampling_controls: bool             # temperature, seed accepted
    logprobs: bool
    phase_timings: bool                 # prefill and decode times reported
    max_parallel_sessions: int | None

class ToolSpec(Frozen):
    name: str
    description: str
    input_schema: dict
    stream_input: bool = False          # Claude: eager input streaming

class ModelRequest(Frozen):
    model: str
    system: str                         # frozen for the session
    tools: tuple[ToolSpec, ...]         # frozen, sorted by name
    messages: tuple[Message, ...]       # projection of the event log
    max_output_tokens: int
    reasoning: Reasoning
    options: dict[str, Any] = {}        # provider-specific, from the profile

# Stream events: TextDelta, ReasoningDelta, ToolCallStarted, ToolArgsDelta,
# Completed(response). Tools run only after Completed.

class Provider(Protocol):
    name: str
    capabilities: Capabilities
    def stream(self, req: ModelRequest) -> AsyncIterator[StreamEvent]: ...
```

`reasoning` maps per provider:

- **Ollama:** `off` sends `think: false`; every other value sends `think: true`.
- **Claude:** the value goes to `output_config.effort`. Thinking cannot be disabled on Claude Opus 5.5, so `off` becomes `low`, and the substitution is recorded in `DECISIONS.md`.

### 4.3 Tools and executor (Sections 4.1–4.5)

- `Effect` is a `Flag` with `READ`, `WRITE`, `EXECUTE`, `NETWORK`, `INTERACT`, plus `NONE = 0`.
- `Tool[In: BaseModel]` has `name`, `description`, `input_model`, `effect`, `parallel_safe`, `timeout_s`, `max_output_chars` and `async run(args, ctx) -> ToolOutput`.
- `ToolContext` holds `workspace`, `session_id`, `sandbox`, `files` (the read tracker), `checkpoints`, `diagnostics` and `blobs`.
- `ToolExecutor` has three methods:
  - `prepare(call) -> Prepared`, which looks up the tool and validates the arguments;
  - `run_round(calls, ctx)`, which prepares, calls `policy.decide_round`, then calls `execute`;
  - `execute(prepared, decisions, ctx)`, which asks nobody.
- `ordered_batches`: consecutive parallel-safe calls form one batch; every other call runs alone; batches run in the model's order; results return in call order as one `TOOL` message.
- Ordinary exceptions, timeouts and blocked hooks become error results. Cancellation propagates.

### 4.4 Permissions and approval (Sections 5.2–5.5)

- Modes: `plan`, `default`, `accept_edits`, `autonomous`.
- `PermissionEngine.classify(tool, args, ctx) -> Decision` is pure. Deny rules win. Every subject (path or sub-command) must be allowed. What the mode does not allow is *unresolved*: denied in `plan` and `autonomous`, asked otherwise.
- `decide_round(prepared, ctx) -> dict[call_id, Decision]` asks at most once per round.
- `resolve(prepared, ApprovalResponse) -> Decision` turns an `allow_session` answer into a session rule.
- `ApprovalPort.request(list[ApprovalRequest]) -> dict[call_id, ApprovalResponse]`.

### 4.5 Sandbox (Section 5.7)

```python
class Sandbox(Protocol):
    async def exec(self, command: str, *, cwd: Path, timeout_s: float) -> ExecResult: ...
    async def start_background(self, command: str, *, cwd: Path) -> str: ...
    async def read_background(self, handle: str) -> ExecResult: ...
    async def close(self) -> None: ...
```

### 4.6 Loop, sink and store (Chapters 8 and 9)

- `AgentLoop.run_turn(user_text, ctx)` follows Section 8.2, with these corrections:
  - a refusal gives every tool call a synthetic result;
  - an answer cut off at the output limit without a tool call is reported to the user;
  - due notes are appended as a `SystemNote` before each step.
- `EventSink` has `stream`, `tool_started`, `tool_finished`, `note`, `refusal`, `usage(usage, cost_usd)` and `approval_needed`.
- `SessionStore` offers `append(event)`, `flush_durably()`, `load(id)` and `events`. It holds one writer lock per session.

---

## 5. Providers in detail

### 5.1 Scripted provider (Section 11.2)

It takes a list of `ModelResponse`s, or of short builders such as `tool_call("read_file", path=...)` and `answer("...")`. It records every `ModelRequest` it receives, and it can emit stream deltas so that interface code is exercised too. Every unit test uses it.

### 5.2 Ollama provider (native `/api/chat`)

**Capabilities.**

- `context_window`: the profile's `num_ctx` (Section 2), never the model's 40,960.
- `reasoning_visibility`: `raw`. `reasoning_replay`: `template`. `cache`: `implicit_prefix`.
- `sampling_controls`: true. `phase_timings`: true. `logprobs`: per probe P6. `max_parallel_sessions`: 1.

**Request body.** `POST /api/chat`:

- `model`, `stream: true`, and `keep_alive` (for example `"30m"`).
- `think`: from `reasoning`.
- `tools`: in the form `{"type": "function", "function": {"name", "description", "parameters"}}`, sorted by name.
- `options`: `num_ctx`, `num_predict` (the output cap), `temperature`, `top_p`, `top_k` and `seed`, all from the profile. `num_ctx` must stay constant during a session, because changing it reloads the model.
- `messages`:
  - the system prompt as a `system` message;
  - user messages;
  - assistant messages with `content`, `thinking` and `tool_calls`, whose `arguments` are JSON objects;
  - one `tool` message per result, with `content`, plus `tool_name` if probe P2 confirms the field.
- The harness sends `thinking` for every assistant message. The model's chat template decides what is rendered: in Qwen3's template, thinking is kept only for messages after the last user message.

**Stream parsing.** The stream is newline-delimited JSON.

- `message.thinking` deltas become `ReasoningDelta`, and `message.content` deltas become `TextDelta`.
- `message.tool_calls` become `ToolCall`s. Ids are synthesised (`call_<step>_<n>`) when absent, and results are matched by order.
- The final chunk has `done: true`, `done_reason`, `prompt_eval_count`, `eval_count`, and the durations `load_duration`, `prompt_eval_duration` and `eval_duration` in nanoseconds. These fill `Usage`.
- `done_reason` maps as follows: `"stop"` with tool calls is `TOOL_USE`; `"stop"` otherwise is `END_TURN`; `"length"` is `MAX_TOKENS`; anything else is `OTHER`.
- `raw` on the assistant message stores the assembled `{content, thinking, tool_calls}` exactly as received.

**Guarding the window.** Ollama may silently drop the start of a prompt that exceeds `num_ctx` (probe P5). The harness never relies on that. Before each request it estimates the request size: the exact size of the last request, from `prompt_eval_count` and any cached-prefix information probe P4 reveals, plus an estimate of what was added since (Section 7.1). It compacts before sending if the request would not fit with the output reserve.

**Errors.** Connection refused raises `ProviderUnavailable`, with a message naming `ollama serve`. A missing model raises an error naming `ollama pull`. A 400 raises `HarnessBug` with the body.

### 5.3 Claude provider (Section 3.2, Appendix D)

**Status.** It is built and tested on recordings in M10, and runs live only with `--provider anthropic` and a cost cap. Before writing it, check every SDK call against Anthropic's current documentation, for example with the claude-api skill. Appendix D of the note is the checklist of what to check, not a substitute for the documentation.

**Behaviour.** As in the note's adapter:

- the `anthropic` SDK's `AsyncAnthropic` client, with a streaming call;
- model `claude-opus-5-5` by default, configurable in the profile;
- effort set explicitly from `reasoning` (`high` by default);
- adaptive thinking with `display: "summarized"`;
- a cache breakpoint on the system prompt, plus top-level automatic caching;
- server-side refusal fallbacks (`fallbacks: "default"` with the beta flag of Appendix D.1);
- eager input streaming on `edit_file` and `write_file`;
- no forced `tool_choice`;
- the vendor's content replayed verbatim from `raw`;
- all results of a round in one user message;
- notes as mid-conversation `system` messages.

**Capabilities.**

- `context_window`: 1,000,000. `reasoning_visibility`: `summary`. `reasoning_replay`: `signed_verbatim`. `cache`: `explicit_breakpoints`.
- `sampling_controls`: false. `logprobs`: false. `phase_timings`: false.

**Credentials.** The SDK resolves them from the environment. None appear in code, configuration files, logs or the wire log.

**Cost control.**

- `Limits.max_cost_usd` defaults to 1.00 for this provider.
- Cost is computed from usage with the prices in the profile: by default $4 input, $20 output, $5 cache write and $0.20 cache read per million tokens.
- The turn stops when the cap is reached.
- Live tests are marked `paid`, never run by default, and need the user's explicit approval in the session.

### 5.4 Prompt profiles

The system prompt and tool descriptions come from a *prompt profile* named in the configuration, not from code. `small` is tuned for an 8B model: short, explicit, few tools. `large` follows the note's Section 6.2 skeleton for frontier models. Both are versioned files, and the profile's identifier is recorded in each session's metadata.

---

## 6. Tools

| Tool | Effect | Parallel | Behaviour (note section) |
| :-------- | :------ | :---- | :---------------------------------------------- |
| `read_file` | read | yes | Numbered lines, `offset` and `limit` (default 2,000, maximum 5,000), size cap. Records the hash and mtime for staleness checks. Records diagnostics when the file is first read (4.1, 6.7) |
| `list_files` | read | yes | Glob over paths, sorted by modification time, ignoring `.git`, `node_modules`, `__pycache__` and `.venv` (4.3) |
| `grep` | read | yes | Regular-expression search. Modes `files` (the default), `lines` and `count`. Uses `rg` if found, otherwise a Python fallback (4.3, 6.5) |
| `edit_file` | write | no | Exact unique replacement, with `replace_all`. Rejects stale files. Takes a snapshot first. Returns a diff for the interface. The post-hook appends new diagnostics (4.3, 6.7) |
| `write_file` | write | no | Creates or overwrites a file. Requires a prior read if the file exists. Takes a snapshot first |
| `bash` | execute | no | Persistent shell in the sandbox. Timeout with a process-group kill. Output cap, keeping the head and tail. Background mode with a companion `bash_output` tool (4.3, 5.7) |
| `todo` | none | no | Replaces the visible task list; it is re-injected after compaction (4.3, 6.4) |
| `explore` | read | yes | Read-only sub-agent (M9) (10.2) |

**Shell environment** (Section 4.3):

- every command runs with standard input from `/dev/null`;
- `PAGER=cat`, `GIT_PAGER=cat`, `GIT_EDITOR=true`, `CI=1`, `TERM=dumb`, `NO_COLOR=1`;
- escape codes are stripped from the output;
- the environment is scrubbed of anything matching `*KEY*`, `*TOKEN*`, `*SECRET*` or `ANTHROPIC_*`;
- a command that fails on input gets an explanation in its result.

**Output shaping** (Section 4.4):

- each output is capped at a per-tool character budget, keeping the head and the tail;
- the full text is saved under `blobs/<sha256>`, and an explicit marker in the output gives that path.

**Diagnostics** (Section 6.7):

- the service runs `ruff check --output-format=json <file>` inside the sandbox, for Python files;
- the post-hook reports only new problems, as a multiset difference on `(code, message)`, capped at 20.

---

## 7. Permissions and sandbox

**Rules.** Rules come from TOML:

```toml
[[rules]]
verdict = "allow"
tool = "bash"
pattern = "pytest*"
```

User-level configuration may allow, ask or deny. Project-level configuration (`.hc.toml` in the workspace) may only add `ask` and `deny` rules (Section 12.1). Every decision is recorded as a `PermissionDecision` event, with the rule that decided it.

**Shell analysis** (Section 5.3). Version 1 is deliberately conservative:

- split on `&&`, `||`, `;` and `|` with `shlex`, respecting quotes, and treat each part as a subject;
- treat `$(`, backticks, `<(`, `>(`, `eval`, `exec`, `source`, `bash -c` and `sh -c` as opaque, which means ask;
- treat any `>` or `>>` redirection, or `tee`, as a write checked against the path policy;
- if parsing fails, ask.

Default allow prefixes: `git status`, `git diff`, `git log`, `ls`, `pwd`, `cat`, `head`, `tail`, `wc`, `pytest`, `python -m pytest`, `ruff check`.

**Paths** (Section 5.4):

- `confine` resolves the path, checks containment in the workspace, and rejects protected patterns (`.git/**`, `.env*`, `**/*.pem`, `**/id_*`);
- file tools also run their filesystem access through the same confinement;
- the remaining symlink race is closed by running the shell in the sandbox, and is recorded in `DECISIONS.md`.

**Sandbox** (Section 5.7). The persistent-shell protocol lives in `sandbox/shell.py` and is shared by two sandboxes. `sandbox/local.py` runs the shell unconfined, in the workspace; it exists so the shell tool can be built and tested before M4, and the harness refuses it in `autonomous` mode. `sandbox/bwrap.py`, the default from M4 on, runs one persistent `bash --noprofile --norc` process per session under bubblewrap:

- `--unshare-all` (network included), `--die-with-parent`, `--new-session`;
- read-only binds of `/usr`, `/bin`, `/lib`, `/lib64` and `/etc`;
- the workspace bound read-write at its real path, with that path as the working directory;
- a private `/tmp`; no home directory.

Each command is written to the shell's standard input, followed by a sentinel that echoes the exit code. On timeout, the process group is killed and the shell restarted, and the model is told that shell state was lost. Network access stays off in version 1. If `bwrap` fails, the harness refuses `autonomous` mode and says why.

**Approval interface** (Section 5.5):

- one screen per round, listing each pending call with the exact command or diff and a risk label;
- the choices are allow once, allow for the session, or deny with optional feedback;
- an optional timeout resolves to deny;
- in `autonomous` mode, unresolved calls are denied.

---

## 8. Context and what the model sees

- **System prompt** (Section 6.2): frozen per session, taken from the prompt profile, with no dynamic data.
- **Environment preamble** (Section 6.3): in the first user message, bounded and tagged. It holds the working directory, platform and shell, date, git branch and up to 20 changed files, up to 40 top-level entries with file counts, detected toolchains, and the contents of `AGENTS.md` if present.
- **Notes** (Section 6.4): `NotePolicy.due(state)` covers files changed outside the agent, the task list after compaction, the step budget at 80%, and runaway warnings. Notes are deduplicated by key and text, and appended as `SystemNote` events.
- **Budget** (Section 7.1): `W = capabilities.context_window`, the output reserve comes from the profile, and the compaction threshold defaults to 0.8. Tests set it low to force compaction.
- **Compaction** (Section 7.5):
  - only at a boundary, where every call has its result;
  - a fork request on the same system prompt, tools and model, with the summary instruction of Section 7.5;
  - the whole history is replaced by the summary, with no kept tail;
  - it is recorded as a `Compaction` event, followed by a task-list note.
- **Projection** (Section 2.4): the messages since the last compaction, starting with its summary.

---

## 9. Loop, limits and interruption

- **State machine:** Section 8.1, with the corrections of Section 4.6 above.
- **Limits** (`Limits`): `max_steps` per turn (default 40 locally, 60 on Claude), `max_cost_usd` per session, a wall-clock limit per turn, `max_output_tokens`, and `hard_output_cap` for the retry after a truncated tool call.
- **Runaway detection** (Section 8.4):
  - the same tool with the same arguments three times in a turn triggers a note, and five times stops the turn;
  - four consecutive error results trigger a note.
- **Interruption** (Section 8.3):
  - Ctrl-C cancels the turn task;
  - a call that never started gets the result "Not run: interrupted by the user";
  - a call interrupted while running gets "Interrupted while running; its effects may be partial";
  - an `Interruption` event is recorded, and the session stays usable.
- **Retries** (Section 8.4): transport retries are left to the SDK or to `httpx`. Persistent rate limits mean waiting, with jitter, and telling the user. A 400 stops the turn and shows the error.

---

## 10. Persistence

Each session is a directory `~/.local/share/hc/sessions/<id>/` (Section 9.1):

- `events.jsonl`, the source of truth: versioned events, appended one line at a time, synced to disk at the end of each turn, with one writer guarded by a lock file;
- `wire.jsonl`, the transparency log (Section 11);
- `meta.json`: title, created, provider, model, prompt profile id, workspace, cost so far;
- `blobs/<sha256>`, for large outputs and file snapshots.

**Resume** (Section 9.2). Load the log, ignore a torn last line, rebuild the projection, session grants, read tracker and cost, and answer any dangling call with "outcome unknown; check the state before continuing".

**Undo** (Section 9.3):

- a checkpoint is recorded at the start of each turn;
- `hc undo <session> [--turn N]` restores the files modified since that checkpoint, deletes the files created since, and records a `Rewind` event;
- the log itself is never truncated;
- undo says plainly what it cannot restore: anything the shell changed outside snapshotted files.

**Redaction.** Strings that look like keys or tokens are redacted before anything is written to disk.

---

## 11. Transparency and telemetry

This section is the point of the local provider, and it is a first-class requirement.

**Terminal** (`ui/terminal.py`, built with `rich`):

- reasoning streams in a dimmed panel; `--hide-thinking` collapses it;
- the answer text streams normally;
- tool calls appear as they start, with their arguments, then their results, truncated, with diffs for edits;
- approvals as in Section 7;
- a footer after each step shows:
  - input and output tokens;
  - for Ollama: prefill and decode times, with tokens per second for each;
  - for Claude: cache reads and writes, and the step's cost;
  - the stop reason and the step and turn counters.

**Wire log** (`wire.jsonl`). One record per request and per response, containing the exact request body and the assembled response: the raw NDJSON chunks for Ollama, the final message for Claude. With `--wire full`, the raw stream events are kept too. Headers are never logged. The log can be switched off with `--wire off`.

**Inspection** (`hc inspect <session>`):

- the projection as the model saw it, step by step;
- a step table: tokens, cache counters or phase timings, latency, time to first token, stop reason, cost;
- `--wire` prints the request bodies;
- `--thinking` prints the reasoning in full;
- `--template` (Ollama only) prints the model's chat template (`ollama show <model> --template`), so the rendering of a request can be followed by hand.

**Cost.** Ollama steps cost $0. Claude steps are priced from the profile's prices, aggregated per turn and per session, and stored in `meta.json`.

---

## 12. Configuration and command line

**Configuration.** User configuration lives at `~/.config/hc/config.toml`, with profiles. Example:

```toml
[profiles.local]
provider = "ollama"
model = "qwen3:8b"
prompt_profile = "small"
reasoning = "high"                 # think on
max_output_tokens = 4096
[profiles.local.options]
num_ctx = 16384                    # set from probe P1
temperature = 0.6
top_p = 0.95
top_k = 20
seed = 0

[profiles.claude]
provider = "anthropic"
model = "claude-opus-5-5"
prompt_profile = "large"
reasoning = "high"
max_output_tokens = 32000
max_cost_usd = 1.00
prices_per_mtok = { input = 4.0, output = 20.0, cache_write = 5.0, cache_read = 0.20 }
```

**Commands.**

| Command | Purpose |
| :--------------------------- | :--------------------------------------------- |
| `hc probe ollama` | Run the verification probes of Section 14 and print a report |
| `hc chat [--profile P] [--mode M] [--workspace DIR]` | Interactive multi-turn session |
| `hc run [--profile P] [--mode M] [--workspace DIR] "task"` | One turn, non-interactive; needs `plan` or `autonomous` mode, or approvals by deny |
| `hc resume <id>` | Continue a session |
| `hc undo <id> [--turn N]` | Rewind files and projection |
| `hc inspect <id> [--wire] [--thinking] [--template]` | Transparency views |
| `hc eval <suite> [--profile P] [--runs K]` | Run the mini-evaluation |

The workspace defaults to the current directory. Never point a session in `autonomous` mode at a real repository: use `examples/toy_repo` or a copy.

---

## 13. Milestones

Each milestone cites the note sections that explain it, lists its deliverables, and ends with acceptance tests. Tags: **[unit]** runs offline in the default test suite; **[ollama]** needs the local server; **[paid]** calls Claude and needs the user's approval. After each milestone, run the tests, report the results, update `DECISIONS.md`, and propose a commit.

**M0. Project set-up and probes** (note: Sections 3.5 and 14.4).

Deliverables:

- the repository, `pyproject.toml` and the `SPEC.md` copy;
- `examples/toy_repo` (about five modules, two failing tests, one lint error);
- `hc probe ollama`.

*Done when* the probes of Section 14 have run, their results are written in `DECISIONS.md`, and `num_ctx` for the `local` profile is chosen from probe P1.

**M1. Core types, scripted provider, bare loop** (Chapters 1, 2 and 8).

*Done when:*

- **[unit]** a scripted three-step session (tool call, result, answer) produces the expected projection;
- **[unit]** every recorded request extends the previous one (the append-only invariant);
- **[unit]** a call to an unknown tool, or with invalid arguments, gives an error result, not an exception;
- **[unit]** a refusal or a truncated tool call leaves every call with a result.

**M2. Ollama provider** (Chapter 3, Section 14.4).

*Done when:*

- **[unit]** recorded NDJSON fixtures from M0 convert to `ModelResponse`s, with reasoning, tool calls, usage and timings filled in;
- **[unit]** a neutral conversation renders to the expected `/api/chat` body (golden file);
- **[ollama]** a live call returns streamed reasoning and text, with nonzero prefill and decode timings;
- **[unit]** a request estimated above `num_ctx` minus the reserve is never sent; compaction is triggered instead.

**M3. Tools and executor** (Chapter 4).

Deliverables: the seven tools, the executor and output shaping, plus `sandbox/shell.py` and the unconfined `sandbox/local.py`, so that the shell tool can run before M4.

*Done when:*

- **[unit]** `[edit_file A, read_file A]` in one step reads the edited content;
- **[unit]** an edit after an outside change to the file is rejected as stale;
- **[unit]** a 50,000-line output is capped, keeping head and tail, with the blob path in the marker;
- **[unit]** `read -r x` in the shell fails at once with an explanation, instead of waiting for the timeout.

**M4. Permissions, sandbox, approvals** (Chapter 5).

*Done when:*

- **[unit]** a Hypothesis test over generated paths, symlinks included, never sees `confine` escape the workspace;
- **[unit]** `git status && rm -rf build` is not allowed by a `git status*` rule, and `echo $(curl x)` is asked about;
- **[unit]** three parallel calls that need approval produce one `ApprovalPort.request`;
- **[unit]** in the sandbox, `curl` fails for lack of network, and `ls ~` shows no home directory;
- **[unit]** `plan` mode denies an edit with the plan-mode message.

**M5. Persistence, resume, undo** (Chapter 9).

*Done when:*

- **[unit]** killing the process during a `sleep 60` and then resuming gives a valid transcript, with the call marked "outcome unknown";
- **[unit]** a torn last line is ignored, and a corrupt earlier line raises an error;
- **[unit]** undoing a turn restores edited files, deletes created ones, and prints what it could not restore.

**M6. What the model sees, and context** (Chapters 6 and 7).

*Done when:*

- **[unit]** the system prompt and tool list are byte-identical across every request of a session;
- **[unit]** the preamble respects its bounds on a repository with 500 changed files;
- **[unit]** notes are not repeated while their text is unchanged;
- **[ollama]** with the compaction threshold set low, the agent finishes a toy task after a compaction;
- **[unit]** an edit that introduces a lint error gets that error, and only that one, in its result.

**M7. Terminal and interruption** (Sections 5.5, 8.3 and 8.6).

*Done when:*

- **[unit]** Ctrl-C during a long `bash` call leaves a valid transcript, and the process group is gone;
- **[ollama]** reasoning, text, tool calls and the per-step footer display while streaming;
- **[unit]** `--hide-thinking` collapses the reasoning panel.

**M8. Telemetry and mini-evaluation** (Chapter 11).

Deliverables:

- `evals/tasks/*.toml`, five to eight tasks on `toy_repo`, each with an instruction, the files expected to change, a checker command, and a guard that the test files are unchanged;
- `hc eval`;
- `hc inspect`.

*Done when:*

- **[ollama]** each task runs at least three times, and the report gives the success rate with an interval, the mean number of steps and the mean duration;
- **[unit]** a run that edits a test file is scored as a failure;
- **[unit]** `hc inspect` shows the step table and the wire bodies of a recorded session.

**M9. Explore sub-agent** (Chapter 10).

*Done when:*

- **[unit]** an `explore` call starts a child loop with read-only tools and its own transcript, and only its report enters the parent's context;
- **[unit]** a sub-agent cannot start a sub-agent;
- **[ollama]** three `explore` calls in one step complete. On Ollama they run one after another, because `max_parallel_sessions` is 1, and that is expected.

**M10. Claude provider** (Section 3.2, Appendix D, Section 13.9).

*Done when:*

- **[unit]** recorded Claude responses (captured once, under the user's approval and a $0.50 cap) convert to neutral form and back to identical content;
- **[unit]** golden request bodies cover four things: the cache breakpoint, the effort setting, all results of a round in one message, and notes as `system` messages;
- **[unit]** the wire-invariant test of Section 13.9 passes on a scripted multi-step session rendered through the Claude adapter: same system prompt and tools, history only extended, thinking blocks replayed with their signatures;
- **[paid]** one live session on `toy_repo` completes under the cost cap, with cache reads above zero from the third step on;
- **[ollama]** the same evaluation task, run once with each profile, gives a side-by-side report.

**Stretch milestones**, in a suggested order:

- **S1. Raw Ollama mode.** A provider variant that renders the Qwen3 chat template in Python, calls `/api/generate` with `raw: true`, and parses `<think>` and `<tool_call>` itself (Section 3.5). It gives the exact prompt text and allows experiments with how reasoning is replayed.
- **S2. Shell analysis with tree-sitter** (Section 5.3).
- **S3. The writing `task` sub-agent with git worktrees** (Section 10.4).
- **S4. `web_fetch` with exposure tracking** (Section 5.8).
- **S5. A model approver** (Section 5.6), using the local model as judge for the Claude session, measured against logged human decisions.
- **S6. OpenTelemetry export** (Section 13.8).
- **S7. Tasks built from real repository history** (Section 11.3).

---

## 14. Verify first: probes for M0

These are facts the specification depends on but could not confirm without running the model. `hc probe ollama` runs each one and prints the answer. The answers go into `DECISIONS.md`, and the adapter is written from them.

| Probe | Question | How to answer it |
| :---- | :-------------------------------- | :------------------------------------------ |
| P1 | Largest `num_ctx` that stays fully on the GPU | Load with 8k, 12k, 16k, 24k and 32k; read the `PROCESSOR` column of `ollama ps` (100% GPU, or a GPU/CPU split) and the decode speed |
| P2 | Does `/api/chat` accept and use `tool_name` on `tool` messages? Do returned tool calls carry an `id`? | Send a tool round; inspect the response |
| P3 | Do tool calls arrive in a single chunk while streaming? | Stream a tool-calling request; log the chunks |
| P4 | On a repeated prefix, does `prompt_eval_count` count all prompt tokens or only those processed? | Send the same conversation twice, then extended by one message; compare counts and `prompt_eval_duration` |
| P5 | What happens when a prompt exceeds `num_ctx`: an error, or silent truncation? | Send an oversized prompt with a small `num_ctx` |
| P6 | Are log-probabilities available on 0.17.5? | Request them; check the response fields |
| P7 | How do `think: true` and `think: false` affect qwen3's output and timing? | Same prompt both ways; compare `thinking`, `eval_count` and time |
| P8 | Is a run reproducible with a fixed `seed` and the profile's sampling settings? | Same request three times; compare outputs |

---

## 15. Expected differences between the local and Claude providers

| Aspect | Ollama, qwen3:8b | Claude, Opus 5.5 |
| :--------------- | :-------------------------------------- | :-------------------------------------- |
| Reasoning | Raw text, fully visible | A summary, or empty by default; signed; never raw |
| Reasoning replay | The template drops it from earlier turns | Must be replayed verbatim; edited history fails a check |
| Caching | Automatic prefix reuse, one session | Explicit breakpoints; read and write counters; priced |
| Telemetry | Prefill and decode times, token counts | Token and cache counters, request id; time to first token measured locally |
| Control | Temperature, seed, sampling | No sampling parameters; reproducibility only statistical |
| Context | About 16k–32k on this GPU | One million tokens; compaction rarely triggers |
| Stop reasons | Stop and length | Also refusal (with category) and paused turns |
| Cost and data | Free; nothing leaves the machine | Billed per token; code and outputs go to the vendor |
| Capability | Frequent tool and edit errors, loops | Far stronger; prompts tuned for the 8B model may be too prescriptive |

These differences are a feature. The local provider exercises the error paths; the Claude provider exercises the strict protocol rules. A harness that passes both evaluation runs and the wire tests is unlikely to be relying on one vendor's leniency.

---

## 16. Working rules for the building session

- Read this specification fully before starting. For each milestone, read the cited note sections.
- Build one milestone at a time. Do not start the next until the current one's acceptance tests pass, or until the user accepts a documented exception.
- The build is serial by default. Use the parallel plan of Section 17 only if the user asks for it, and only after the user has reviewed the M1 interfaces.
- Unit tests never touch the network or Ollama. Live tests are marked `ollama` or `paid`, and skipped unless selected.
- **Never call Anthropic's API without the user's explicit go-ahead in the session and a cost cap.** Record captured fixtures, then test offline.
- Check SDK usage against current documentation rather than memory. For Claude, use the claude-api skill or Anthropic's docs. For Ollama, use the probes.
- Run sessions against `examples/toy_repo` or a temporary copy, never against the user's real repositories in `autonomous` mode.
- Keep `DECISIONS.md` current: every deviation, every probe result, and every place where the note turned out to be wrong or vague.
- Propose a commit at the end of each milestone. Commit only when the user agrees.

---

## 17. Optional: a parallel build plan

The default build is serial (Section 16). This plan is an alternative for the middle of the build, used only if the user chooses it after reviewing M1. It saves wall-clock time on milestones M2 to M5. The cost is several times more tokens during that phase, and a coarser review: four or five modules arrive at once instead of one at a time. It follows the note's own rules for sub-agents (Sections 10.3 and 10.4): fan out only work that is independent and checked automatically, give each writer its own worktree, and verify every claim.

### 17.1 Dependency order

```text
M0 ─► M1 ─► [freeze] ─┬─► W1  M2   Ollama adapter ────────────┐
                      ├─► W2  M3   tools and executor ────────┤
                      ├─► W3  M4   policy, shell, sandbox ────┼─► merge ─► M6 ─► M7 ─► M8 ─► M9 ─► M10 live
                      ├─► W4  M5   persistence and undo ──────┤
                      └─► W5  M10a Claude adapter, offline ───┘
```

- **Serial, done by the orchestrator:**
  - M0 and M1;
  - the merge;
  - M6 and M7, which wire context, notes, compaction, the terminal and interruption into the loop and cut across every module;
  - M8 and M9;
  - the live part of M10, with the user.
- **Parallel:** workers W1 to W5, each in its own git worktree, against the interfaces frozen at the end of M1.

### 17.2 The freeze point, at the end of M1

Before any worker starts, the orchestrator has the following merged on the main branch:

- **Core and providers:** `core/types.py` and `core/errors.py` complete; `providers/base.py` (`Provider`, `Capabilities`, `ModelRequest`, the stream events) and `providers/scripted.py`.
- **Tool interfaces:** `tools/base.py` (`Tool`, `Effect`, `ToolContext`, `ToolOutput`, `ToolRegistry`, the signature of `validate_call`), and the `Prepared` record with the signatures of `ToolExecutor`.
- **Protocols, bodies left to the workers:**
  - `Sandbox` and `ExecResult`;
  - `Decision`, `Verdict` and `ApprovalPort`, with a `PermissionEngine` protocol (`classify`, `decide_round`, `resolve`);
  - `SessionStore`, `CheckpointManager`, `Diagnostics` and `EventSink`.
- **Shared fakes**, in `tests/fakes.py`:
  - `FakeSandbox`, which records commands and returns scripted results;
  - `ScriptedApprovals`, `AllowAllPolicy`, `InMemoryStore`, `FakeCheckpoints` and `FakeDiagnostics`.
- **Recordings:** the recorded Ollama streams from the M0 probes, in `tests/fixtures/ollama/`.
- **The M1 acceptance tests**, passing.
- **A git tag**, `interfaces-v1`.

The user reviews these interfaces before the fan-out. This is the most valuable review of the whole build: every later module is written against them.

### 17.3 Worker briefs

Each worker receives its brief, the paths of this specification and of the note, and the tag to branch from. A brief says which files the worker owns, what it reads, what it must not touch, and when it is done.

**W1. Ollama adapter (M2).**

- **Owns:** `providers/ollama.py`, `tests/test_ollama*.py`, `tests/live/test_ollama_live.py`.
- **Reads:** this specification's Sections 4.2, 5.2 and 14, the probe results in `DECISIONS.md`, and the note's Sections 3.1, 3.5, 3.6 and 14.4.
- **Resources:** the only worker allowed to call the Ollama server.
- **Done when:** the M2 acceptance tests pass.

**W2. Tools and executor (M3).**

- **Owns:** `tools/` except `tools/base.py` and `tools/diagnostics.py`; `tests/test_tools*.py` and `tests/test_executor*.py`.
- **Reads:** Sections 4.3 and 6, and the note's Chapter 4.
- **Uses:** `FakeSandbox` for the shell tool, `FakeCheckpoints` for the snapshots taken before writes, and `AllowAllPolicy` or `ScriptedApprovals` for the executor.
- **Done when:** the M3 acceptance tests pass, except the shell-input test, which belongs to W3.

**W3. Policy, shell and sandbox (M4).**

- **Owns:** `policy/` except the terminal implementation of the approval port, which belongs to M7; `sandbox/`; `tests/test_policy*.py` and `tests/test_sandbox*.py`.
- **Reads:** Sections 4.4, 4.5 and 7, and the note's Chapter 5 (Sections 5.1 to 5.5, 5.7 and 5.9).
- **Done when:**
  - the M4 acceptance tests pass;
  - `read -r x` fails at once instead of waiting for the timeout;
  - a timed-out command leaves no process behind.

**W4. Persistence and undo (M5).**

- **Owns:** `session/`, `tests/test_session*.py`.
- **Reads:** Section 10 and the note's Chapter 9.
- **Done when:** the M5 acceptance tests pass, adapted to isolation. A crash is simulated by a log that ends with a model step whose calls have no results. The end-to-end version, killing the process during a `sleep 60`, runs after the merge.

**W5. Claude adapter, offline (M10a).**

- **Owns:** `providers/anthropic.py`, `tests/test_anthropic*.py`, `tests/fixtures/anthropic/`.
- **Reads:** Section 5.3, the note's Section 3.2, Appendix D and Section 13.9, and Anthropic's current documentation for every SDK call (the claude-api skill if available).
- **Constraint:** no network calls at all. Tests replace the SDK's HTTP transport with a mock, and response fixtures are written by hand from the documented formats. The real recordings are captured later, in the live part of M10, under the user's approval and cap.
- **Done when:** the golden request bodies, the conversion tests on the hand-written fixtures, and the wire-invariant test of the note's Section 13.9 all pass.

### 17.4 Rules for the orchestrator and the workers

- **One worktree per worker,** on a branch `w<n>-<name>` created from the tag `interfaces-v1`. When Claude Code runs the build, each worker is a sub-agent started with worktree isolation.
- **Ownership is strict.** A worker edits only the files its brief lists. The frozen interfaces and `tests/fakes.py` are read-only for workers; a worker may add fakes inside its own test files.
- **Interface changes go through the orchestrator.** A worker that needs one stops and writes a short request: what, why, and which tests it affects. The orchestrator decides. If it accepts, it changes the main branch, tags `interfaces-v1.1`, records the change in `DECISIONS.md`, and tells every worker to rebase.
- **Resources:** only W1 runs tests marked `ollama`. Nobody runs tests marked `paid`.
- **Never weaken a test to make it pass,** and never edit another milestone's tests. A worker that cannot meet its acceptance tests within its budget stops and reports why.
- **Budget:** each worker has a step budget, about 150 tool calls. On reaching it, the worker reports what is done and what is not.
- **Report format:** files changed; tests added; the acceptance commands with a summary of their output; proposed entries for `DECISIONS.md`; open questions.

**The orchestrator verifies before merging.** It does not take a worker's "tests pass" on trust.

1. Re-run the worker's acceptance tests in the worker's worktree.
2. Read the diff for any change outside the worker's files or to the interfaces.
3. Merge one branch at a time, in the order W3, W2, W4, W1, W5, running the full unit suite, `ruff` and `pyright` after each merge.
4. After the last merge, run an integration smoke test: a scripted session through the real executor, the real policy, the bubblewrap sandbox and the real store, plus the end-to-end crash-and-resume test that W4 deferred.

**User checkpoints:** the M1 interfaces before the fan-out; the merged result before M6; and every paid call.

### 17.5 Kickoff prompt for the parallel variant
<!-- 
> We are building the "harness companion" specified in `/home/ai-user/Documents/Sandbox/miscMD/Notes/AI_late_2026/agent_harness/companion_spec.md`, using the parallel plan of its Section 17. Read the specification fully first. It cites the long-form note `agent_harness_architecture.md` in the same folder for rationale: read only the cited sections. Create the project at `~/Documents/Sandbox/harness-companion/` (with git) and copy the specification there as `SPEC.md`. Do M0 and M1 yourself, then stop and show me the frozen interfaces and the shared fakes listed in Section 17.2. When I approve, start workers W1 to W5 as sub-agents, each in its own git worktree with its brief from Section 17.3. Enforce the rules of Section 17.4, verify each worker's results yourself before merging, and show me the merged result before starting M6. Never call the Anthropic API without my explicit go-ahead and a cost cap. -->

---

## 18. Kickoff prompt for the new session

Start the session in `~/Documents/Sandbox/`, or in the new project folder once it exists, and paste:

> We are building the "harness companion" specified in `/home/ai-user/Documents/Sandbox/agent_harness_mini/companion_spec.md`. Read that specification fully first. It cites the long-form note `agent_harness_architecture.md` in the same folder for rationale: read only the sections each milestone cites, never the whole note. Create the project at `~/Documents/Sandbox/agent_harness_mini/` (with git), copy the specification there as `SPEC.md`, and start with milestone M0: set up the project with uv, build `examples/toy_repo`, and implement and run `hc probe ollama`. Report the probe results and the `num_ctx` you recommend before writing the Ollama adapter. Then proceed milestone by milestone: after each, run the tests, show me the acceptance results, update `DECISIONS.md`, and propose a commit. Never call the Anthropic API without my explicit go-ahead and a cost cap.
