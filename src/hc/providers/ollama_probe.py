"""The verification probes of SPEC Section 14, plus P9 on template rendering.

Probes run one after another: they share one GPU, and overlap would spoil the timings.
"""

import json
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from rich.console import Console

CTX = 8192  # constant for P2-P4 and P6-P9, so the model is not reloaded
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 0}
P1_GRID = (8192, 12288, 16384, 24576, 32768)
P1_STEP = 2048

SYSTEM = {"role": "system", "content": "You are a coding assistant. Use tools to read files."}
QUESTION = {"role": "user", "content": "What is the value of x in a.py? Read the file first."}
READ_FILE = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a text file.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Relative path."}},
            "required": ["path"],
        },
    },
}


@dataclass
class Reply:
    """An assembled stream, with the raw chunks kept."""

    chunks: list[dict[str, Any]] = field(default_factory=list)
    thinking: str = ""
    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_call_chunks: int = 0
    wall_s: float = 0.0

    @property
    def final(self) -> dict[str, Any]:
        return self.chunks[-1] if self.chunks else {}

    def ms(self, key: str) -> float:
        return round(self.final.get(key, 0) / 1e6, 1)

    @property
    def decode_tps(self) -> float:
        return rate(self.final.get("eval_count", 0), self.final.get("eval_duration", 0))

    def as_message(self) -> dict[str, Any]:
        message: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.thinking:
            message["thinking"] = self.thinking
        if self.tool_calls:
            message["tool_calls"] = self.tool_calls
        return message


def rate(count: int, nanoseconds: int) -> float:
    return round(count / (nanoseconds / 1e9), 1) if nanoseconds else 0.0


def assemble(chunks: list[dict[str, Any]]) -> Reply:
    reply = Reply(chunks=chunks)
    for chunk in chunks:
        message = chunk.get("message", {})
        reply.thinking += message.get("thinking", "")
        reply.content += message.get("content", "")
        if calls := message.get("tool_calls"):
            reply.tool_calls += calls
            reply.tool_call_chunks += 1
    return reply


def largest_full_gpu(rows: list[dict[str, Any]]) -> int | None:
    """Largest num_ctx below every split size: a later full size would be a fluke."""
    split = min((r["num_ctx"] for r in rows if not r["full_gpu"]), default=None)
    full = [r["num_ctx"] for r in rows if r["full_gpu"] and (split is None or r["num_ctx"] < split)]
    return max(full, default=None)


def filler(lines: int) -> str:
    return "\n".join(f"value_{i} = compute({i * 7919 % 1000})" for i in range(lines))


class Prober:
    def __init__(
        self,
        host: str,
        model: str,
        record: Path | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self.record = record
        self.http = httpx.Client(base_url=host, timeout=180, transport=transport)

    # -- transport ---------------------------------------------------------

    def body(
        self,
        messages: list[dict[str, Any]],
        *,
        num_ctx: int = CTX,
        num_predict: int = 64,
        think: bool = False,
        tools: bool = False,
        **extra: Any,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "stream": True,
            "think": think,
            "keep_alive": "5m",
            "messages": messages,
            "options": {**SAMPLING, "num_ctx": num_ctx, "num_predict": num_predict},
        }
        if tools:
            body["tools"] = [READ_FILE]
        return body | extra

    def chat(self, messages: list[dict[str, Any]], *, save: str | None = None, **kw: Any) -> Reply:
        body = self.body(messages, **kw)
        started = time.perf_counter()
        with self.http.stream("POST", "/api/chat", json=body) as response:
            if response.is_error:
                response.read()
                raise httpx.HTTPStatusError(
                    f"{response.status_code}: {response.text}",
                    request=response.request,
                    response=response,
                )
            lines = [line for line in response.iter_lines() if line]
        reply = assemble([json.loads(line) for line in lines])
        reply.wall_s = round(time.perf_counter() - started, 2)
        if save and self.record:
            self.record.mkdir(parents=True, exist_ok=True)
            (self.record / f"{save}.request.json").write_text(json.dumps(body, indent=2) + "\n")
            (self.record / f"{save}.ndjson").write_text("\n".join(lines) + "\n")
        return reply

    def render(self, messages: list[dict[str, Any]], **kw: Any) -> str | None:
        """The exact prompt text, from Ollama's undocumented debug field."""
        body = self.body(messages, tools=True, think=True, **kw)
        body |= {"stream": False, "_debug_render_only": True}
        data = self.http.post("/api/chat", json=body).raise_for_status().json()
        return data.get("_debug_info", {}).get("rendered_template")

    def raw_tokens(self, prompt: str) -> int:
        body = {
            "model": self.model,
            "prompt": prompt,
            "raw": True,
            "stream": False,
            "options": {"num_ctx": CTX, "num_predict": 1},
        }
        data = self.http.post("/api/generate", json=body).raise_for_status().json()
        return data["prompt_eval_count"]

    def loaded(self) -> dict[str, Any]:
        models = self.http.get("/api/ps").raise_for_status().json()["models"]
        return next(m for m in models if m["name"] == self.model)

    # -- probes ------------------------------------------------------------

    def _load(self, num_ctx: int) -> dict[str, Any]:
        prompt = {"role": "user", "content": filler(60) + "\nExplain this file at length."}
        reply = self.chat([prompt], num_ctx=num_ctx, num_predict=48)
        info = self.loaded()
        size, vram = info["size"], info["size_vram"]
        return {
            "num_ctx": num_ctx,
            "full_gpu": vram >= size,
            "gpu_percent": round(100 * vram / size),
            "size_gb": round(size / 1e9, 2),
            "decode_tps": reply.decode_tps,
            "load_s": round(reply.ms("load_duration") / 1000, 1),
        }

    def p1(self) -> dict[str, Any]:
        rows = [self._load(n) for n in P1_GRID]
        best = largest_full_gpu(rows)
        split = min((r["num_ctx"] for r in rows if not r["full_gpu"]), default=None)
        if best and split:
            for n in range(best + P1_STEP, split, P1_STEP):
                rows.append(self._load(n))
                if not rows[-1]["full_gpu"]:
                    break
        best = largest_full_gpu(rows)
        out: dict[str, Any] = {
            "rows": sorted(rows, key=lambda r: r["num_ctx"]),
            "largest_full_gpu": best,
        }
        if best:  # an almost full window shows the speeds a long session will see
            prompt = {"role": "user", "content": filler(best // 18) + "\nSummarise this file."}
            reply = self.chat([prompt], num_ctx=best, num_predict=64)
            out["filled"] = {
                "prompt_tokens": reply.final["prompt_eval_count"],
                "prefill_tps": rate(
                    reply.final["prompt_eval_count"], reply.final["prompt_eval_duration"]
                ),
                "decode_tps": reply.decode_tps,
            }
        return out

    def p2(self) -> dict[str, Any]:
        first = self.chat(
            [SYSTEM, QUESTION], think=True, tools=True, num_predict=400, save="tool_call"
        )
        if not first.tool_calls:
            return {"error": "the model made no tool call", "content": first.content}
        call = first.tool_calls[0]
        history = [SYSTEM, QUESTION, first.as_message()]
        out: dict[str, Any] = {
            "tool_call": call,
            "has_id": "id" in call,
            "done_reason": first.final["done_reason"],
        }
        base = {"role": "tool", "content": "x = 41"}
        named = {**base, "tool_name": call["function"]["name"]}
        answer = self.chat(
            [*history, named], think=True, tools=True, num_predict=400, save="tool_answer"
        )
        out["accepts_tool_name"] = True  # an error status would have raised
        out["answer_uses_result"] = "41" in answer.content
        out["tool_name_changes_prompt"] = self.render([*history, named]) != self.render(
            [*history, base]
        )
        return out

    def p3(self) -> dict[str, Any]:
        ask = {"role": "user", "content": "Read a.py and b.py. Call the tool twice, in one reply."}
        reply = self.chat(
            [SYSTEM, ask], think=True, tools=True, num_predict=600, save="parallel_tool_calls"
        )
        with_calls = [
            c["message"]["tool_calls"]
            for c in reply.chunks
            if c.get("message", {}).get("tool_calls")
        ]
        return {
            "calls": len(reply.tool_calls),
            "chunks_with_calls": len(with_calls),
            "calls_per_chunk": [len(c) for c in with_calls],
            "arguments_are_objects": all(
                isinstance(c["function"]["arguments"], dict) for c in reply.tool_calls
            ),
            "done_reason": reply.final["done_reason"],
            "total_chunks": len(reply.chunks),
        }

    def p4(self) -> dict[str, Any]:
        # A unique first line guarantees that the first request finds nothing cached.
        text = f"# {uuid.uuid4()}\n{filler(250)}\nReply with the word ok."
        messages: list[dict[str, Any]] = [{"role": "user", "content": text}]

        def row(label: str, reply: Reply) -> dict[str, Any]:
            return {
                "request": label,
                "prompt_eval_count": reply.final["prompt_eval_count"],
                "prompt_eval_ms": reply.ms("prompt_eval_duration"),
            }

        first = self.chat(messages, num_predict=16)
        rows = [row("cold", first), row("identical", self.chat(messages, num_predict=16))]
        messages += [first.as_message(), {"role": "user", "content": "Reply ok again."}]
        rows.append(row("extended", self.chat(messages, num_predict=16)))
        changed = [{"role": "user", "content": f"# {uuid.uuid4()}\n{text}"}]
        rows.append(row("changed first line", self.chat(changed, num_predict=16)))
        return {"rows": rows}

    def p5(self) -> dict[str, Any]:
        small = 2048
        start = "The secret word is PELICAN.\n"
        ask = "\nWhat is the secret word? Answer with one word, or 'unknown'."
        out: dict[str, Any] = {"num_ctx": small}
        one = [{"role": "user", "content": start + filler(250) + ask}]
        history = [
            {"role": "system", "content": "Answer briefly."},
            {"role": "user", "content": start},
            {"role": "assistant", "content": "Noted."},
            {"role": "user", "content": filler(160)},
            {"role": "assistant", "content": "Ok."},
            {"role": "user", "content": filler(60) + ask},
        ]
        cases: list[tuple[str, list[dict[str, Any]], dict[str, Any]]] = [
            ("one long message", one, {}),
            ("long history", history, {}),
            ("long history, truncate=false", history, {"truncate": False}),
        ]
        for label, messages, extra in cases:
            try:
                reply = self.chat(messages, num_ctx=small, num_predict=16, **extra)
                out[label] = {
                    "prompt_eval_count": reply.final["prompt_eval_count"],
                    "answer": reply.content,
                    "saw_start": "PELICAN" in reply.content.upper(),
                }
            except httpx.HTTPStatusError as error:
                out[label] = {"rejected": str(error)}
        # The window can also fill up while decoding.
        repeat = [{"role": "user", "content": filler(160) + "\nRepeat this file exactly."}]
        modes: list[tuple[str, dict[str, Any]]] = [
            ("default", {}),
            ("shift=false", {"shift": False}),
        ]
        for label, extra in modes:
            reply = self.chat(repeat, num_ctx=small, num_predict=300, **extra)
            total = reply.final["prompt_eval_count"] + reply.final["eval_count"]
            out[f"overflow while decoding, {label}"] = {
                "prompt_plus_output": total,
                "passed_the_window": total > small,
                "done_reason": reply.final["done_reason"],
            }
        return out

    def p6(self) -> dict[str, Any]:
        reply = self.chat(
            [{"role": "user", "content": "Say hi."}], num_predict=4, logprobs=True, top_logprobs=2
        )
        found = [c["logprobs"] for c in reply.chunks if c.get("logprobs")]
        return {"available": bool(found), "sample": found[0][0] if found else None}

    def p7(self) -> dict[str, Any]:
        ask = {"role": "user", "content": "Is 221 prime? Answer in one sentence."}
        out: dict[str, Any] = {}
        for think in (True, False):
            reply = self.chat(
                [ask], think=think, num_predict=1200, save="thinking" if think else "no_thinking"
            )
            out[f"think={str(think).lower()}"] = {
                "thinking_chars": len(reply.thinking),
                "content": reply.content.strip(),
                "eval_count": reply.final["eval_count"],
                "done_reason": reply.final["done_reason"],
                "wall_s": reply.wall_s,
            }
        return out

    def p8(self) -> dict[str, Any]:
        ask = [{"role": "user", "content": "Write a four-line poem about compilers."}]

        def text(seed: int = 0) -> str:
            options = {**SAMPLING, "seed": seed, "num_ctx": CTX, "num_predict": 80}
            return self.chat(ask, options=options).content

        runs = [text() for _ in range(3)]
        self.chat([{"role": "user", "content": filler(50)}], num_predict=8)
        after_other = text()
        return {
            "three_runs_identical": len(set(runs)) == 1,
            "identical_after_another_prompt": after_other == runs[-1],
            "other_seed_differs": text(seed=1) != runs[-1],
        }

    def p9(self) -> dict[str, Any]:
        call = {
            "role": "assistant",
            "content": "",
            "thinking": "THOUGHT",
            "tool_calls": [{"function": {"name": "read_file", "arguments": {"path": "a.py"}}}],
        }
        result = {"role": "tool", "content": "x = 41"}
        plain = self.render([SYSTEM, QUESTION, call, result])
        if plain is None:
            return {"error": "this server does not support _debug_render_only"}
        spoken = self.render([SYSTEM, QUESTION, {**call, "content": "SPOKEN"}, result]) or ""
        note = {"role": "system", "content": "LATENOTE"}
        noted = self.render([SYSTEM, QUESTION, call, result, note]) or ""
        turn = [{"role": "assistant", "content": "41"}, {"role": "user", "content": "Thanks."}]
        later = self.render([SYSTEM, QUESTION, call, result, *turn]) or ""
        call_text = '<tool_call>\n{"name": "read_file", "arguments": {"path":"a.py"}}\n</tool_call>'
        inlined = {**call, "content": f"SPOKEN\n{call_text}"}
        workaround = self.render([SYSTEM, QUESTION, inlined, result]) or ""
        tools_line = next((x for x in plain.splitlines() if x.startswith('{"type"')), "")
        # Is that line what the model really receives? Compare real token counts.
        prompt = self.render([SYSTEM, QUESTION]) or ""
        as_json = prompt.replace(tools_line, json.dumps(READ_FILE))
        real = self.chat([SYSTEM, QUESTION], think=True, tools=True, num_predict=1)
        return {
            "tool_definition_as_rendered": tools_line,
            "prompt_tokens": {
                "sent through /api/chat": real.final["prompt_eval_count"],
                "debug rendering, sent raw": self.raw_tokens(prompt),
                "same with a JSON definition": self.raw_tokens(as_json),
            },
            "inlined_call_text_is_rendered": call_text in workaround,
            "call_kept_when_message_has_text": '"path":"a.py"' in spoken,
            "late_system_note_moved_to_top": "LATENOTE" in noted.split("<|im_end|>")[0],
            "thinking_kept_within_turn": "THOUGHT" in plain,
            "thinking_kept_after_new_user_message": "THOUGHT" in later,
            "old_user_message_unchanged_by_new_turn": later.startswith(
                plain.split("<|im_start|>assistant")[0]
            ),
        }


def run_probes(
    host: str, model: str, *, only: set[str] | None = None, record: Path | None = None
) -> int:
    console = Console()
    prober = Prober(host, model, record)
    # P5 and P1 reload the model with other window sizes, so they run last.
    order = ["P2", "P3", "P4", "P6", "P7", "P8", "P9", "P5", "P1"]
    if unknown := (only or set()) - set(order):
        console.print(f"Unknown probes: {', '.join(sorted(unknown))}")
        return 2
    try:
        results: dict[str, Any] = {
            "server": prober.http.get("/api/version").raise_for_status().json(),
            "model": model,
        }
    except httpx.ConnectError:
        console.print(f"Cannot reach Ollama at {host}. Start it with `ollama serve`.")
        return 1
    failed = False
    for name in order:
        if only and name not in only:
            continue
        probe: Callable[[], dict[str, Any]] = getattr(prober, name.lower())
        started = time.perf_counter()
        try:
            results[name] = probe()
        except (httpx.HTTPError, KeyError, StopIteration) as error:
            results[name] = {"error": repr(error)}
        failed |= "error" in results[name]
        console.rule(f"{name} ({time.perf_counter() - started:.1f}s)")
        console.print_json(json.dumps(results[name], ensure_ascii=False))
    if record:
        record.mkdir(parents=True, exist_ok=True)
        path = record / "probe_results.json"
        if only and path.exists():  # a partial run updates the earlier results
            results = json.loads(path.read_text()) | results
        path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    return int(failed)
