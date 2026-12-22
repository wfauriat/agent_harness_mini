# Decisions, deviations and measurements

## M0 (21 December 2026)

### Deviations from the specification

- **Location.** The project lives in `agent_harness_mini/`, as the kickoff prompt says, not in
  `harness-companion/` (SPEC Section 2). The Python package is still `hc`.
- **Extra module.** The probes are in `src/hc/providers/ollama_probe.py`, which Section 3.1 does not list.
- **Extra probe P9**, on what the chat template does with the harness's messages. It uses Ollama's
  undocumented `_debug_render_only` field, which returns the exact prompt text.
- **`anthropic` is not a dependency yet.** It is added at M10, when its version is checked.

### Probe results

Ollama 0.17.5, `qwen3:8b` Q4_K_M, RTX 4060 Laptop 8 GB, 16-bit KV cache (server defaults).
Raw data: `tests/fixtures/ollama/`. Repeat with `uv run hc probe ollama`.

**P1. Window size.** Decode speed is for a short prompt.

| `num_ctx` | On GPU | Size | Decode |
| ---: | ---: | ---: | ---: |
| 8,192 | 100% | 6.56 GB | 47 tok/s |
| 12,288 | 100% | 7.18 GB | 46 tok/s |
| **16,384** | **100%** | **7.79 GB** | **46 tok/s** |
| 18,432 | 89% | 8.10 GB | 22 tok/s |
| 24,576 | 83% | 9.07 GB | 16 tok/s |
| 32,768 | 74% | 10.33 GB | 11 tok/s |

With 10,730 prompt tokens at 16,384: prefill 1,790 tok/s, decode 36 tok/s.
The GPU then holds 7.2 of 8.2 GB (7,239 of 8,188 MiB), with almost nothing else running on it.

**P2. Tool messages.** `tool_name` is accepted but does not change this model's prompt. Returned
calls carry an `id` and `function.index`. `done_reason` is `"stop"` for tool calls.

**P3. Tool calls while streaming.** Each call arrives whole, in one chunk. Two calls came in two
chunks, so the adapter must accumulate over chunks. Arguments are JSON objects.

**P4. Prefix reuse.** `prompt_eval_count` always counts the whole prompt. Only
`prompt_eval_duration` shows a cache hit: 2,911 tokens took 1,383 ms cold and 24 ms repeated.

**P5. Overflow.** Silent by default. One oversized message is cut to `num_ctx`; in a long history,
the oldest messages are dropped. While decoding, the window slides and output runs past `num_ctx`.
`"truncate": false` turns the first case into a 400 ("the input length exceeds the context
length"), and `"shift": false` stops decoding at the window with `done_reason: "length"`.

**P6. Log-probabilities.** Available (`logprobs`, `top_logprobs`).

**P7. Thinking.** Same short question: 511 output tokens in 11.6 s with thinking, 23 in 1.9 s
without. Both correct.

**P8. Reproducibility.** Three runs with seed 0 were identical, also after an unrelated prompt;
seed 1 differed. One prompt of up to 80 output tokens, without thinking, so not a general guarantee.

**P9. Template rendering.**

- A tool call is **dropped from the prompt** when its message also has text (`content`).
- A later `system` message is **moved into the first system block**, which changes the prefix.
- Tool definitions are rendered as a Go struct dump, not JSON. Token counts confirm that the model
  receives this (162 tokens, against 181 with JSON).
- A new user message drops earlier thinking and moves the `/think` marker, so the prefix cache is
  lost from the previous user message onwards.

### Consequences

- `num_ctx = 16384` for the `local` profile (confirmed by the user).
- The Ollama adapter (M2) should:
  - send `truncate: false` and `shift: false`, as a backstop to the harness's own budget;
  - when a message has both text and calls, append the calls to `content` as `<tool_call>` text
    (P9 confirms that this is rendered). `raw` keeps the original. Deviates from SPEC Section 5.2;
  - render `SystemNote`s inside a tagged `user` message, not as `system`. This drops thinking from
    before the note, which is the lesser cost;
  - map a tool call with `done_reason: "stop"` to `TOOL_USE`, as the specification says.
- `prompt_eval_count` can be used directly as the exact size of the last request (M2, M6).
- At session start, check `/api/ps` and warn if the model is not fully on the GPU.
- The append-only invariant (M1) holds for the neutral request, not for the rendered Qwen3 prompt.

## M1 (21 December 2026)

### Additions and deviations

- **`run_turn` returns a `TurnEnd`** (answered, truncated, refused, step limit...), where the note returns
  nothing. `hc run` and the evaluation need to know how a turn ended.
- **`latency_ms` is only on `ModelResponse`**, as SPEC Section 4.1 says; the note also has it on `ModelStep`.
  The loop measures it, with `ttft_ms`.
- **`EventSink` lives in `runtime/sink.py`**, which Section 3.1 does not list, so that the executor can use it
  without importing the loop.
- **`ToolExecutor` is already complete except for hooks and output shaping** (M3 and M6), because the M1 tests
  on bad calls need it.
- **Interfaces grow with their milestone.** `ToolContext` has only `workspace` and `session_id`;
  `EventSink.approval_needed`, `PermissionEngine.classify` and `resolve`, and `SessionStore.load` come with
  M3 to M5. For the parallel plan of Section 17 they would have to be added first.
- **Deferred:** compaction, notes and runaway detection to M6, the precise interruption messages and the
  `Interruption` event to M7. Until then an overflow ends the turn with a message, and a round that is cut
  short gives every call the result "Outcome unknown".
- **Not planned:** steering in mid-turn (note, Section 8.5). The specification does not ask for it.

### Problems found in the note's sketches

- **Overflow loops.** `CONTEXT_OVERFLOW` compacts and continues without a counter, though Section 8.1 says
  "retries the step once". M6 must count.
- **Overflow leaves an empty assistant message** in the projection, which vendor APIs reject. The projection
  skips messages without parts.
- **A stream without `Completed`** makes `_model_step` fail on an unbound variable. It is a `ProviderError` here.
- **Repeated call ids.** Results and decisions are keyed by id, so a second call with the same id could run on
  the first one's approval. Here the second is refused.
- **Timeouts.** `except TimeoutError` also catches a tool's own `TimeoutError` and reports the wrong cause.
  Checking `deadline.expired()` tells them apart.
- **Calls with an unexpected stop reason.** The `case _ if not calls` arm lets calls run after `OTHER` or a sixth
  `PAUSED`. Here calls run only after `TOOL_USE` or `END_TURN`.
- **"Immutable and hashable"** (Section 2.2) is too strong: `frozen=True` is shallow, and a message that holds a
  dict is not hashable.
- **Checkpoint order.** The loop records `UserInput` before `Checkpoint`, so rewinding to the checkpoint would
  keep the undone request. M5 should record the checkpoint first.

## M2 (21 December 2026)

### Additions and deviations

- **`src/hc/config.py`**, not listed in Section 3.1, holds the profiles. `local` is built in, with
  `num_ctx = 16384`; `~/.config/hc/config.toml` overrides single settings.
- **Every request sends `truncate: false` and `shift: false`**, so an overflow is an error, not a silent cut.
  The adapter turns that error into `CONTEXT_OVERFLOW`.
- **Calls are written into `content` as `<tool_call>` text** when the message also has text, even just white
  space, or has several calls. The template drops the calls in the first case, and puts them all into one
  `<tool_call>` block in the second, which is not Qwen's format. This is tied to the Qwen3 template: check it
  again (`hc probe ollama --only P9`) before using another model.
- **Notes are `user` messages** in `<system-note>` tags (M0, P9).
- **Failed results start with `Error: `**, because the template cannot show `is_error`.
- **Calls that arrive as text are recovered** (note, Section 3.5): `<tool_call>` text in the answer is parsed,
  and malformed JSON goes back to the model as an error result.
- **Budget guard.** `ContextBudget` takes the size of the last request from its usage and estimates what was
  added, at 3 characters per token. Measured on the toy repository's code: 883 estimated for 682 real tokens
  from nothing, 1,565 for 1,353 with a measured history. Text full of digits is denser (about 2.3 characters
  per token in the P1 filler) and can be underestimated; the overflow error then triggers the compaction.
- **The threshold bites early.** Section 7.1 of the note counts the output reserve inside the 80%, so with
  16,384 tokens and a reserve of 4,096 compaction is due at about 9,000 tokens of prompt.
- **The larger output cap after a truncated call** is limited to the room left, or it would itself overflow.
- **An overflow compacts and retries once per turn**, which closes the endless loop found in M1.

### Deferred

- **Compaction itself** (the summary request) is M6. M2 has the trigger, tested with a stand-in compactor.
  Until M6, a session that no longer fits ends its turn with a message.
- **The wire log** (Section 11) has no milestone in the specification. Planned for M5, with the session
  directory, since `hc inspect` in M8 reads it.
- **The warning when the model is not fully on the GPU** comes with the command line in M7.

## M3 (22 December 2026)

### Additions and deviations

- **`confine` is built now**, not in M4, because every file tool needs it. M4 adds the Hypothesis test.
- **Protected files match at any depth**, by path component. The note's patterns miss a `key.pem` in the
  workspace root and a `.env` in a subfolder. Private keys are `id_rsa*`, `id_dsa*`, `id_ecdsa*` and
  `id_ed25519*`: the specified `id_*` would also hide ordinary files such as `id_generator.py`.
- **The model can read saved outputs.** They lie outside the workspace, so `read_file` and `grep` accept paths
  directly inside this session's blob folder. The marker of Section 4.4 would otherwise name a file that
  `confine` refuses. From M4 on, the sandboxed shell will not see that folder.
- **`read_file` counts from line 1**, like the numbers it prints (the note: 0). It stops at its budget and names
  the next offset, since a gap in the middle of a file is easy to miss.
- **`ToolContext.max_output_chars`** lowers every tool's cap. The default of 30,000 characters is about 10,000
  tokens, most of the local model's window. The command line will set it from the profile.
- **`edit_file` keeps line endings.** `read_text` and `write_text`, as in the note, would turn CRLF into LF
  throughout the file.
- **Search runs in its own process** in both variants. A runaway regular expression never yields in Python, so it
  would freeze the harness and its timeout. Neither variant applies `.gitignore`, so that results do not depend
  on whether `rg` is installed. `rg` is not installed here (it is a shell function); its variant was tested once
  through that function, and its unit test is skipped without `rg`.
- **A failed command (nonzero exit code) is an error result.** A shell that restarts says that its state is lost.
- **`ExecResult`** also has `timed_out` and `state_lost`. A background handle is a process id, so the model can
  stop the command with `kill`.
- **`bash_output` is a separate tool**, so there are eight. `todo` keeps no state: the list is the last successful
  `todo` call in the log.
- **Tool schemas are flattened**: no `$ref`s and no generated titles.

### The shell protocol

- **Commands are passed through `eval`** with quoting. Written plainly, as the note describes, an unclosed quote
  swallows the sentinel and the shell hangs until the timeout.
- **The output pipe is our own.** With asyncio's, `process.wait()` never returned after a command was killed in a
  flood of output.
- **At most 10 MB of an output is kept**, head and tail, so `yes` cannot fill the memory.
- **Known limits.** Waiting for input is recognised by heuristics (`read` in the command, or known error messages).
  `exec >file` in the persistent shell hides the sentinel, so that command ends by timeout.

### Known risks until M4

- **`LocalSandbox` confines nothing** except that secrets are removed from its environment.
- **Symlink race.** `confine` checks a path and the tool opens it a moment later. A background command could swap
  in a symlink in between. The sandbox limits what such a command can reach, but the file tools run outside it, so
  a link could still lead them out of the workspace. M4 must decide whether to accept or close this.

### Live observations (`qwen3:8b`, file tools only, copy of the toy repository)

- It found and fixed the pricing bug in 11 tool calls and 77 s, with no malformed call or edit.
- All eight tool definitions cost about 960 tokens. Ollama drops defaults and limits from the schemas, so the
  descriptions state them.
- It lost several searches to upper and lower case, so an empty result now suggests `ignore_case`.
