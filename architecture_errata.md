# Errata and amendments: *Anatomy of an agent harness*

23 December 2026. Applies to `agent_harness_architecture.md`, sha256 `e0159bd9ca5580ee...` (find passages by section, since
line numbers will shift). The original is in `miscMD/Notes/AI_late_2026/agent_harness/`; the copy here is identical.

**Source.** Building the companion harness, milestones M0 to M8. `DECISIONS.md` has the details, under the milestone given
with each entry. **Verdict:** the architecture held. Most corrections concern the code sketches, which were never run.

**Not checked:** the Claude adapter (3.2, D), the other vendors (3.3, 3.4), approval by a model (5.6), untrusted content
(5.8), sub-agents (10), MCP (12.2), the frameworks (13) and the inference chapter (14), except where an entry names them.

## A. Correct first: these lose data or allow too much

**A1. Section 9.1, `load`: a torn last line is skipped but stays in the file.** (M5) The next event is appended to it. That
event is lost, and after one more the log has a corrupt line in the middle and cannot be loaded at all.
*Change:* cut the torn part off when a writer opens the log, and cut off half a line when `append` fails, on a full disk for
example. Treat only broken JSON as torn: the sketch also drops a last line that is valid JSON but fails validation, such as
an event of a newer version.

**A2. Section 9.1, `load`: `read_text().splitlines()` splits inside events.** (M5) It also splits at characters such as
U+2028, which JSON may contain unescaped. One of them in a file that the model reads makes the session unreadable.
*Change:* `data = log.read_bytes()` and `data.split(b"\n")`.

**A3. Section 5.3, last paragraph, and `grant_for` in 5.2: a session grant by prefix is too broad.** (M4) Approving
`rm -rf build` as `rm -rf build*` also allows `rm -rf build src`.
*Change:* a grant covers the exact command in the same directory, or the same tool on the same file. Prefixes belong in rules
that the user writes.

**A4. Section 5.4, `PROTECTED`: the patterns miss files.** (M3) `fnmatch` finds `.env` but not `sub/.env`, and `sub/key.pem`
but not `key.pem` or `id_rsa` in the workspace root. `**/id_*` also hides harmless files such as `src/id_generator.py`.
*Change:* compare each component of the path with `.git`, `.env*`, `*.pem`, `id_rsa*`, `id_dsa*`, `id_ecdsa*` and
`id_ed25519*`. Add the harness's own project configuration, or the agent can remove a deny rule for the next session (M4).

**A5. Section 4.5, `execute`: results and decisions are keyed by call id.** (M1) If a model repeats an id in one round, the
second call can run on the approval of the first.
*Change:* refuse a repeated id in `run_round`, before anything is decided.

**A6. Section 6.3: file names go into the tagged preamble unchecked.** (M6) A file name can contain a line break or a closing
tag. `git status` can also run a program that the repository's settings name (`core.fsmonitor`).
*Change:* escape names, and run the harness's own git in the sandbox with `core.fsmonitor` off.

## B. The loop

**B1. Section 8.2: the overflow retry has no counter,** although Section 8.1 says "once". (M1) If the compacted history still
does not fit, the loop goes on until its step limit.
*Change:* compact for an overflow once per turn, then end the turn with a message.

**B2. Section 8.2: the checkpoint comes after `UserInput`.** (M1, M5) Going back to it keeps the request that was undone.
*Change:* swap the two lines, and say in Section 9.3 that a checkpoint precedes the request.

**B3. Section 8.2: calls can run after an unexpected stop reason.** (M1) `case _ if not calls` lets the calls of `OTHER`, or of
a sixth `PAUSED`, fall through to the executor.
*Change:* run calls only after `TOOL_USE` and `END_TURN`; otherwise give them synthetic results and end the turn.

**B4. Section 8.2: any answer without a call is final, even an empty one.** (M7) The turn then ends as if it were done.
*Change:* remind the model once, then end the turn and tell the user.

**B5. Sections 8.1 and 8.2, `MAX_TOKENS` without a call: there may be no text either.** (After M8) A reasoning model can use the
whole limit for reasoning. This caused 3 of the 8 failures in our baseline.
*Change:* add a row to the table: "only reasoning: append a note that asks for the next step; if it happens twice in a row,
switch reasoning off for one step; then end the turn".

**B6. Section 8.2, `_model_step`: a stream that ends without `Completed`** leaves `response` unbound. (M1)
*Change:* raise `ProviderError`.

**B7. Section 7.5, `view`: a response without content becomes an empty message,** after an overflow or an immediate refusal.
Vendor APIs reject it. (M1) *Change:* leave out messages without parts.

**B8. Section 8.3, `run_interruptible`: finished results of a cut round are lost.** (M7) They exist only inside `execute`, and
`close_dangling_calls` gives every call the same text, although the prose asks for two.
*Change:* let the executor record what has started and finished in an object that the loop can read. Also tell the model in the
next turn if its *answer* was interrupted.

**B9. Section 8.4: counting identical calls punishes normal work.** (M6) Running the tests after each of five edits is no
runaway. *Change:* a successful write starts the count again.

## C. Tools and context

**C1. Section 4.5, `_run_one`: `except TimeoutError` also catches the tool's own.** (M1) A socket timeout is then reported as
the tool's time limit. *Change:* `async with asyncio.timeout(...) as deadline`, and check `deadline.expired()`.

**C2. Section 4.3, `EditFile`: `read_text` and `write_text` turn CRLF into LF in the whole file.** (M3)
*Change:* read and write bytes. If the whole file uses CRLF, convert `old_string` and `new_string`, because the model does not
see the difference.

**C3. Section 4.3, `EditFile`: "old_string not found; re-read the file" is not enough.** (After M8) In our baseline the model
sent the same edit five times in 3 of 21 runs. Section 4.4 already asks for informative errors.
*Change:* name the difference (indentation, a line left out, text escaped twice) and quote the lines of the file. Never apply an
inexact match.

**C4. Section 7.5: the summary is treated as a source of facts.** (M6) One summary said that both bugs were fixed and all tests
passed, when no file had changed. The model then declared success.
*Change:* add facts from the log to the summary message: files changed, how the last commands ended, files that must be read
again.

**C5. Section 7.5: replacing the whole history loses the environment and the project's instructions,** which are in the first
user message. (M6) *Change:* the new first message has the preamble, the user's last request word for word, the summary, the
facts, and the instruction to go on, in this order. Mark all files as unread.

**C6. Section 6.4, `NotePolicy`: `last_sent` never forgets.** (M6) A second change to the same file is not reported.
*Change:* drop a key when its reason has gone away.

**C7. Section 6.7: comparing with problems "recorded at first read" can blame the agent** for what the user changed in between.
(M6) *Change:* check the content just before and just after the edit. This needs no state and costs nothing on a read.

**C8. Section 7.1: the output reserve counts towards the 80% threshold.** (M2) That hardly matters with a large window. With
16,384 tokens and a reserve of 4,096, compaction is due at about 9,000. *Change:* one sentence that says so.

**C9. Section 2.2: "immutable and hashable" is too strong.** (M1) `frozen=True` is shallow, and a part that holds a dict, such
as `ToolCall`, is not hashable. *Change:* "fields cannot be reassigned; do not change a dict or list inside".

**C10. Sections 5.4 and 5.7: the sandbox has practical limits worth a sentence.** (M4) Ubuntu 24.04 blocks bubblewrap until an
AppArmor profile is installed. Hiding the home directory also hides tools installed there, such as `pytest`. Protected files
must be hidden from the shell too, or `cat .env` reads them.

## D. Addition: small local models

Sections 3.5 and 14.4 cover tool-call parsing. These points about `qwen3:8b` on Ollama 0.17.5 are missing. They are properties
of one model, template and server, so give them as examples of what to check.

- **Read the chat template.** It drops a tool call whose message also has text, moves later `system` messages to the top, and
  drops earlier reasoning at each new user message. (M0, P9) Notes are therefore sent as tagged `user` messages.
- **The server may cut a prompt that is too long without a word.** Ask it for an error instead. (M0, P5)
- **Calls can arrive inside the reasoning,** when the model forgets to close it. The answer then looks empty. (M7)
- **A fixed seed makes repeated runs nearly identical.** An evaluation must vary it. (M0, P8; M8)
- **Error messages, limits and notes carry more weight** than with a frontier model: they decide whether it recovers (B4, B5,
  C3).

## E. Worth stressing

- **Completion checks** (Section 6.7) are only a paragraph. They are the remedy for an answer that merely announces the next
  step, which Section 8.2 calls normal. The companion does not have them yet.
- **"If the tests fail, fix the cause"**, as the companion's system prompt says, widens the task. In 2 of our 21 runs the agent also repaired an
  unrelated bug, because its test failed. Section 6.2 could say: only failures that the change caused. (M8)
- **Held-out tests** (Section 11.3) are cheap, and so is a reference solution for each task, which proves that the check can
  tell the difference. (M8)

## Applying this

Suggested order: A, then B1 to B5, C2 and C4, which change what a reader would build; then the rest. Appendix B needs matching
lines for A1, A5, B4, B5 and C4. The PDF and the audio script have to follow afterwards.
