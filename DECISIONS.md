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
