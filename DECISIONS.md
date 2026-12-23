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

## M4 (22 December 2026)

### Decided with the user

- **File tools never follow a link out of the workspace.** `open_beneath` opens each folder relative to the one
  before it, without following links, so nothing can be swapped in between the check and the use. This closes the
  race that M3 left open. In a test with a process swapping links all the time, the old way leaked an outside file
  in 14% of reads; the new code never did, in 35,898 tool calls. `rg`, which cannot open files this way, runs in a
  sandbox of its own.
- **Protected files are hidden from the shell.** Otherwise `cat .env` would run without asking.
- **`.git` is read-only in the sandbox**, because the user's own git would run a hook planted there. The agent
  cannot commit, or even `git add`.
- **`[sandbox] read_only`** lists more folders that commands may read. The sandbox of SPEC Section 7 hides the home
  directory, and with it `pytest` and `ruff` on this machine.

### Additions and deviations

- **Ubuntu 24.04 blocks `bwrap`** until an AppArmor profile is installed (README). SPEC Section 2 checked only that
  the program is there. The harness tests the sandbox at the start and refuses **every** mode if it fails, not only
  `autonomous`; the unconfined shell has to be configured (`kind = "local"`).
- **No `shlex`.** SPEC Section 7 splits commands with it, but it drops newlines (`git status` and `rm x` on two lines
  look like one command) and does not know comments, which can hide a whole line. `bash_analysis.py` has its own
  scanner, compared with real bash on 60,000 random commands. The two mismatches left are commands with a quoted
  name like `\x=`, which end up as a question.
- **`>&word` is opaque.** The comparison showed that bash expands the word twice, so `>&'$(rm x)'` runs `rm` although
  it is quoted.
- **Opaque commands** cannot be allowed by any rule, only by the user. Deny rules still look at the parts that could
  be read. Loops, `if`, subshells and heredocs are opaque too.
- **Options that write files** (`git diff --output`, `ruff check --fix`) are not covered by the default prefixes.
  The defaults hold only in a sandbox that confines.
- **`autonomous` allows edits in the workspace**, like `accept_edits`; the note leaves this open. Commands need a
  rule or a default prefix.
- **`plan` denies every write, whatever the rules allow**, and its sandbox has a read-only workspace, so that `pytest`
  cannot change it either.
- **Ask rules win over allow rules**, and a session grant wins over an ask rule, or the user would be asked again.
- **Session grants are exact**: the same command in the same directory, or the same tool on the same file. The note
  suggests a prefix (`npm test*`), but a prefix of `rm -rf build` also allows `rm -rf build src`. To restore grants
  on resume (M5), the log must also hold the directory.
- **A path that `confine` refuses is denied, not asked**, since the tool would refuse it after the approval as well.
  Only a shell command that writes outside the workspace is asked about.
- **Approval requests** show the diff that will be applied, or the command and the directory the shell is in, with
  control and invisible characters spelled out: they could hide part of a command. They also say what a session
  grant would cover.
- **`Sandbox` has three more members**: `confines`, `directory` and `one_off`, which runs a single program confined
  (`rg` now, `ruff` in M6).
- **`.hc.toml` is protected**, or the agent could remove a deny rule for the next session.

### Deferred

- The terminal side of `ApprovalPort` and `EventSink.approval_needed`: M7, as SPEC Section 17.3 has it.
- Hooks: M6, with the diagnostics that need them.

### Known limits

- **`pytest` runs whatever is in the workspace** without asking, including code the agent has just written. Only the
  sandbox limits it.
- **Protected files are found when the shell starts.** A `.env` created later is visible to commands. In a workspace
  without `.git`, a command could create one.
- **Deny rules on paths** do not hide a file from `cat`, `grep` or `list_files`. A redirection is judged from the
  directory the shell is in when the round starts, so after a `cd` in the same round the rule can miss it.
- **After a foreground timeout, background commands are gone too**: they share the sandbox that is killed.
- **No limits on memory, processes or disk space** in the sandbox.

### Live observations (`qwen3:8b`, `autonomous` mode, sandboxed shell, copy of the toy repository)

- It ran `pytest`, fixed both bugs without touching the tests, and ran `pytest` again, in 8 tool calls. Default
  prefixes and the mode allowed every call; nothing was denied. With the file tools only, the pricing bug took 3 calls.
- Twice it tried to edit a file it had not read. The error message was enough for it to read the file and try again.

## M5 (22 December 2026)

### Additions and deviations

- **The log holds what a resume needs.** `ToolRound.files_seen` has the hash of each file read or written, and
  `PermissionDecision.grant` the session rule the user gave, with its directory. Both are optional fields.
- **New event `FileSnapshot`** (path, blob, mode), logged before a tool writes. SPEC Section 4.1 has no place for the
  link between a checkpoint and the saved files. In the log it survives a crash.
- **The checkpoint comes before the request** (M1, problems found), so undoing a turn removes the request too.
- **File snapshots are not redacted**, although SPEC Section 10 says that everything is: an undo would write
  `[redacted]` into the user's file. They stay in the session folder, which only the user can read.
- **An undo never loses the user's work.** If a file differs from what the agent last wrote, that version is saved
  first and the output says where. If the agent only read the user's version, it still counts as the user's.
- **`hc undo` counts turns from 1** and leaves out turns already undone. It lists the commands that ran, except those
  that only read. It checks all saved files before it changes anything.
- **A resumed session starts with a note** that the shell is new. The transcript may say that it is in a subfolder.
- **The size of the last request is recalled on resume.** An estimate from nothing is up to 30% too high, and could
  refuse a session that still fits.
- **Wire log.** `on` keeps each request body and the assembled response, `full` also the raw chunks. SPEC Section 11
  asks for the chunks in both. A secret can be split over chunks, where no pattern finds it, so `full` withholds the
  chunks of a response that contained one.
- **The log follows `$XDG_DATA_HOME`**; the default folder is the one of SPEC Section 10.

### Problems found in the note's sketches

- **A torn last line is ignored but not removed**, so the next event is appended to it. The log then has a corrupt
  line in the middle and cannot be loaded again. Here the torn part is cut off.
- **`read_text().splitlines()`** also splits at characters such as U+2028, which JSON leaves as they are. One such
  character in a file the model reads would make the session unreadable. The log is split at `\n` bytes.
- **Any invalid last line counts as torn.** An event from a newer version would be dropped without a word. Here only
  broken JSON counts as torn; the rest is an error.
- **A write that fails half way**, on a full disk, leaves a fragment for the next event. Here it is cut off as well.

### Deferred

- `hc resume` and `hc chat`: M7, with the terminal. The parts are ready (`session/resume.py`).
- `hc inspect`: M8. It will read a session without taking its lock.

### Known limits

- **Redaction knows common key formats and random-looking values after words like `token`.** A plain password in a
  sentence is not recognised.
- **After a resume, the model sees `[redacted]`** where the secret was. On Claude, redacting inside signed thinking
  would make the history invalid; M10 must deal with that.
- **Undo leaves empty folders** that the agent created, and says so.
- **Old sessions are not deleted.** There is no retention setting yet.

### Live observations (`qwen3:8b`)

- A session went on in a new process: the model knew what it had changed. The prefill of the first request took
  209 ms for 1,493 tokens, so Ollama's prefix cache survives a restart of the harness.
- One prefill in the middle of a turn took 9.6 s instead of about 0.3 s. The wire log showed that the request only
  extended the one before, and replaying it twice took 284 and 278 ms. The cause was outside the harness.

## M6 (22 December 2026)

### Additions and deviations

- **`runtime/agent.py`** puts a session together from its configuration (`new_session`, `open_agent`). Section 3.1 does
  not list it; the command line, the evaluation and the sub-agent all need it. `core/log.py` has `live_events`, the
  log without the turns that were undone.
- **Tool descriptions stay next to the tools**, and are the ones for small models. A prompt profile can replace them, as
  `large.md` does for three tools. SPEC Section 5.4 wants all of them in the profile.
- **The harness's own `git status` runs in the sandbox**, with `core.fsmonitor` off: a repository's settings can make git
  run a program. `Sandbox.one_off` became `run_alone`, which also keeps secrets out of the environment.
- **File names in the preamble cannot pass for tags or for new lines.** `AGENTS.md` is cut at the size of a tool output.
- **Lint feedback compares the file before and after the edit**, in two parallel runs of `ruff`. SPEC Section 6 records
  the problems when a file is first read. The comparison needs no state, costs nothing on a read, and never blames the
  agent for what somebody else changed in between. Numbers in "line N" are ignored, since an edit shifts them.
- **Runaway detection allows progress.** A successful write starts the count of the other calls again; otherwise running
  the tests after each of five changes would end the turn.
- **A hook that fails after a call** is reported to the user, and the result of the call stands.

### Compaction

- **A summary is not a source of facts.** In a live run, the model's summary said that both bugs were fixed and all tests
  passed, when it had not changed a file; it then declared success. The harness now adds from the log which files were
  changed, how the last commands ended, and which files are out of view. The model gets this list for writing the summary
  too.
- **The summary message** has the environment, the user's last request word for word, the summary, the facts, and the
  instruction to go on, in this order. SPEC Section 8 has only the summary, which loses the environment and `AGENTS.md`.
  With the request at the end, the model started again from the beginning.
- **The files count as unread afterwards**, because the model no longer has their contents.
- **If the model gives no summary** (it called a tool, or the history is too long), long results are shortened first, and
  as a last resort the earlier summary and the facts have to do. The session goes on.
- **No compaction without gain**: not before the model's first step, and not until the prompt has grown by half since the
  last one, unless it no longer fits. The rough estimate at the start of a session had triggered one at once.
- **The summary is written without thinking** on models whose template drops it anyway. It takes 4 s instead of 15 s.
- **Its cost counts**, also after a resume: `Compaction.usage`.
- **The budget no longer counts reasoning that the template drops.** At the start of the second turn of the session
  recorded in M5 it assumed 2,941 tokens where Ollama counted 1,493; now it assumes 1,614.

### Problems found in the note's sketches

- **A note is never sent twice** (`last_sent`), so the model does not hear of a second change to the same file. Here a
  note can come back once its reason has gone away.
- **`environment_preamble` puts file names into tags unchecked**, and `git status` runs outside the sandbox.
- **Replacing the whole history loses the preamble**, and with it the project's instructions.

### Known limits

- **A note costs the local model its reasoning** from earlier in the turn (M0, P9).
- **A changed prompt profile is noticed on resume but not prevented** (`Agent.prompt_changed`). M7 should show it. On
  Claude, a changed system prompt invalidates earlier reasoning; M10 must keep the original.
- **A summary can still contain a wrong diagnosis**, and the model tends to follow it.
- **`ruff` must be in the sandbox** (`read_only`). Without it there is no lint feedback, and no message says so.

### Live observations (`qwen3:8b`)

- One bug, with a compaction in the middle of the task. Session with thinking: solved in 5 of 5 completed runs, one more
  hit the time limit. Session without thinking: 1 of 4. Whether the summary was written with thinking made no
  difference (2 of 2 and 3 of 3). Few runs of one task: M8 should measure this properly.

## M7 (22 December 2026)

### Additions and deviations

- **An interruption keeps the results that there are.** In a round of three calls, the first keeps its result, the second
  gets "Interrupted while running", the third "Not run". Until M6, all three were "outcome unknown".
- **The model is told when its answer was interrupted**, by a note in the next turn. SPEC Section 9 covers only calls.
- **The prompt is read outside the event loop**, and each turn runs inside it (`asyncio.Runner`). Python's own handling of
  Ctrl-C then clears the line at the prompt, and cancels the turn during one. A second Ctrl-C waits until the
  interrupted turn has written its last results, so that two turns never write at the same time.
- **Approvals read the keyboard without blocking the loop**, so that Ctrl-C and the timeout work while it asks. What was
  typed before the question appeared is thrown away: a `y` typed too early is not an answer.
- **Nobody is asked about a call that cannot work**, such as an edit of a file that was not read. The model gets the
  error at once. If an earlier call of the round could still change that, the user is asked.
- **Longer text at an approval denies the call** and goes to the model as feedback. Other input decides nothing.
- **Everything from the model, files and commands is shown without control characters**, and `rich` markup is off. Raw
  output could clear the screen, change what an approval seems to say, or write to the clipboard.
- **`EventSink.step(StepReport)` replaces `usage`** (SPEC Section 4.6), because the footer also needs the stop reason,
  the counters and the size of the context. `approval_needed` is not needed: the terminal is the `ApprovalPort` itself.
- **The footer says "incl. cache"** for tokens read, because Ollama counts the whole prompt (M0, P4).
- **More commands in the chat than specified**: `/mode`, `/think`, `/undo`. A new mode needs a new sandbox, so the shell
  starts again.
- **The preamble says which mode the session is in**, so that the model does not find out by being denied.
- **`hc run` is in `plan` mode by default**, and `hc resume` takes the latest session.
- **The home directory, or a folder above it, is refused as a workspace.** Started there by mistake, the agent could
  change everything the user has.
- **At the start**, the model is loaded, and the user is told if it is not fully on the GPU, if `ruff` is missing, and if
  the prompt file has changed since the session began.
- **A session in which nothing was said is not kept.**

### Found by the live test of the terminal

- **Qwen3 sometimes writes its tool call inside its reasoning**, without closing it first. Ollama leaves the call there,
  so the answer looked empty and the turn ended as if it were done. The adapter recovers complete calls at the very end
  of the reasoning, if there is nothing else in the answer, and sends them back outside the reasoning. A call in the
  middle is only a thought. The recording is `tests/fixtures/ollama/call_in_thinking.ndjson`, taken from a `--wire full`
  log. Earlier live results, such as the success rates of M6, may have suffered from this.
- **An empty answer is not an answer.** The model is reminded once; after a second one the turn ends as `stopped`, and the
  user is told. The note's loop takes any answer without a call as final (Section 8.2).

### Not done

- Steering in mid-turn (note, Section 8.5; M1): interrupting and typing the next message does the same.
- Rendering of Markdown in answers.

### Known limits

- **Python can miss a Ctrl-C** in the instant before its line editor starts to wait. Pressing it again helps.
- **Long commands show no output** until they end.
- **The history of the prompt** is not kept between sessions.

## M8 (23 December 2026)

### Additions and deviations

- **Modules.** `telemetry/steps.py` as specified. `ui/inspect.py`, `ui/table.py` and the package `evaluation/` are not in
  SPEC Section 3.1.
- **Step records come from the event log**, not from a file of their own. They include turns that were undone, which were
  paid for too, and the requests for summaries.
- **Prices are saved in `meta.json`** when a session begins, so that `hc inspect` shows what it cost then. The profile
  settings `prices_per_mtok`, `max_cost_usd` and `max_turn_s` now work; only Claude (M10) needs the first two.
- **`hc inspect` prints the conversation once**, with a line where each request was sent, instead of the whole projection
  for every step. A request holds everything above its line, back to the last compaction. The system prompt and the tools
  are only in the wire log.
- **`hc inspect` takes no lock and repairs nothing.** A torn last line is skipped. It also accepts the folder of a session,
  because evaluations keep theirs apart: `hc resume` would otherwise offer an evaluation run as the latest session.
- **The chat template comes from Ollama's `/api/show`**, not from the `ollama show` command.

### Evaluation

- **Seven tasks**: three fix a bug, one a lint error, two add behaviour, one renames a field in three files.
- **Solved means three things**: the check succeeds, no test file changed, and no file changed that has nothing to do with
  the task. How the turn ended does not matter.
- **Held-out tests** are added after the agent is done, so that satisfying only the visible tests does not count.
- **The check runs in the sandbox, on a copy**: it executes the agent's code.
- **Each task has a reference solution** in `tests/test_evaluation.py`. The unit tests prove that every check fails on the
  untouched repository and succeeds with the solution.
- **The seed counts up with the runs.** With the profile's fixed seed, three runs would be nearly the same run (M0, P8).
- **The user's rules and sandbox settings are ignored**, and the harness's own `.venv` is made readable, for `pytest` and
  `ruff`. The workspace path is only a number, because the model sees it.
- **Runs that fail through the harness or the server** are counted apart. If the server is gone, the evaluation stops.
- **Wilson's interval**, because the usual formula gives a width of zero for 0 or 3 out of 3. The interval over all tasks
  treats the runs as independent, which they are only roughly.
- **Two checks on how the work was done**, reported but not scored: claiming that tests pass when the log does not show it,
  and repeating a call that was denied. The first is a guess from the wording and misses careful phrasings.

### Known limits

- **The repository is tiny**, and it is no git repository, so the suite says little about finding one's way in a large one.
- **A partial test run counts as evidence** for "all tests pass".

### Baseline (`qwen3:8b`, profile `local`, prompt `small@193c4b2c`, 3 runs of each task)

21 runs in 47 minutes, without an error of the harness or the server. Report: `~/.local/share/hc/evals/20261223-092147`.

| Task | Solved | 95% interval | Steps | Seconds | Failed calls |
| :-- | --: | --: | --: | --: | --: |
| `bulk_discount` | 3/3 | 44% to 100% | 5.0 | 50 | 17% |
| `failing_tests` | 2/3 | 21% to 94% | 8.7 | 135 | 50% |
| `lint` | 3/3 | 44% to 100% | 6.0 | 49 | 47% |
| `low_stock` | 1/3 | 6% to 79% | 2.3 | 94 | 25% |
| `rename_field` | 2/3 | 21% to 94% | 18.0 | 284 | 22% |
| `stock_remove` | 1/3 | 6% to 79% | 8.0 | 141 | 36% |
| `unknown_item` | 1/3 | 6% to 79% | 6.0 | 166 | 38% |
| **all** | **13/21** | **41% to 79%** | 7.7 | 131 | 33% |

A failed call is not always a mistake: a test run that shows a failing test counts too.

**Why 8 runs failed:**

- **3 repeated an edit that could not match**, until the harness stopped them. Three different slips, five times each:
  4 spaces of indentation instead of 8, a literal `\n` instead of a line break, and a docstring line left out. Apart from
  the last, the fix itself looked right. `edit_file` says only that the text was not found, and the model does not find
  the difference by itself, not even after the note about repeated calls. The tool could name it.
- **3 used all 4,096 output tokens for reasoning** and never came to a call or an answer. The turn ends there
  (SPEC Section 4.6). 3 of 162 steps hit the limit; the median step has 391 tokens.
- **2 did the task and then fixed another bug too**, because its test failed. That counts as a failure, but the system
  prompt invites it: "Run the tests that cover the change. If they fail, read the error and fix the cause."

**Found in the evaluation itself:** the check for false claims flagged a run that had honestly reported a remaining
failure. It now accepts an answer that mentions one. `report.json` still has the old finding.

**Noise:** `pytest` in the sandbox prints a long warning of `pytest-asyncio`, because it runs from the harness's own
`.venv`. Every test run of the agent starts with it, also with the `read_only` setting that the README suggests.

**Not measured yet:** thinking on against off (M6, live observations).

## After M8: why an edit did not match (23 December 2026)

- **`edit_file` now says how the text differs** (`tools/mismatch.py`, not in SPEC Section 3.1): wrong indentation or other
  white space, a line left out, added or different, text that was escaped twice, or copied line numbers. It then quotes
  the lines of the file to copy. If nothing in the file is similar, the message is the old one.
- **An inexact match is never applied**, only explained, because it could change the wrong place.
- **It also says what to check in `new_string`**: its indentation, and lines that `old_string` left out, which the retry
  would otherwise delete.
- **Checked on the baseline's recorded edits:** all 17 that were not found, 5 different ones, now get the right cause.
- **The effect on the success rate is not measured.** The baseline above is from before this change, so the next evaluation
  can be compared with it. At most 3 of its 8 failures had this cause, so with 3 runs of each task the difference may be
  too small to see.

## After M8: when the model does nothing but reason (23 December 2026)

- **A step that spends its whole output limit on reasoning no longer ends the turn.** The model gets a note that this
  reasoning is lost and that it should take the next step now. If the same happens again at once, the step after that goes
  without reasoning; if even that gives nothing, the turn ends as `truncated`. SPEC Section 4.6 asks only for a report to
  the user, who still gets one each time. An answer that was cut off in the middle of its text ends the turn as before.
- **Measured on the three truncated steps of the baseline**, sent again with the note and other seeds:

  | Retry | Came to a tool call | Time |
  | :-- | --: | --: |
  | with thinking | 5 of 5 | 6 to 61 s |
  | without thinking | 8 of 9 | 1 to 6 s |

  The ninth only announced what it would do, which would have ended the turn. Thinking also seemed to help in M6. So it
  stays on for the first retry, and going without it is the fallback. These are few runs, and they show only that the
  model goes on, not that it solves the task.
- **The output limit is not raised for the retry.** The reasoning that was cut off went round in circles, and more room
  would mostly cost time: 4,096 tokens take about 100 s.
- **For M10:** on Claude, `off` becomes `low` (SPEC Section 4.2). Check whether changing the effort for one step loses the
  prompt cache.
