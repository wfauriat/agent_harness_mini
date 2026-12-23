"""The Ollama provider, on the native /api/chat endpoint.

What it works around was measured by `hc probe ollama`; see DECISIONS.md, M0.
"""

import json
import re
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx

from hc.core.errors import (
    HarnessBug,
    ProviderError,
    ProviderRateLimited,
    ProviderUnavailable,
)
from hc.core.types import (
    Message,
    ModelResponse,
    OpaquePart,
    Part,
    Role,
    StopReason,
    TextPart,
    ToolCall,
    Usage,
)
from hc.providers.base import (
    Capabilities,
    Completed,
    ModelRequest,
    ReasoningDelta,
    StreamEvent,
    TextDelta,
    ToolArgsDelta,
    ToolCallStarted,
)
from hc.session.wire import WireLog

VENDOR = "ollama"
DEFAULT_HOST = "http://localhost:11434"
OVERFLOW = "exceeds the context length"
CALL_TEXT = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL)
# Complete calls at the very end. One in the middle of the reasoning is only a thought.
LAST_CALLS = re.compile(r"(?:\s*<tool_call>(?:(?!</?tool_call>).)*</tool_call>)+\s*\Z", re.DOTALL)
CALL_NAME = re.compile(r'"name"\s*:\s*"([^"]+)"')


class OllamaProvider:
    name = VENDOR

    def __init__(
        self,
        *,
        num_ctx: int,
        host: str = DEFAULT_HOST,
        keep_alive: str = "30m",
        transport: httpx.AsyncBaseTransport | None = None,
        wire: WireLog | None = None,
    ) -> None:
        self.num_ctx = num_ctx
        self.host = host
        self.keep_alive = keep_alive
        self.transport = transport
        self.wire = wire or WireLog()
        self.capabilities = Capabilities(
            context_window=num_ctx,
            reasoning_visibility="raw",
            reasoning_replay="template",
            cache="implicit_prefix",
            sampling_controls=True,
            logprobs=True,
            phase_timings=True,
            max_parallel_sessions=1,
        )

    def request_body(self, req: ModelRequest) -> dict[str, Any]:
        if req.options.get("num_ctx", self.num_ctx) != self.num_ctx:
            raise HarnessBug("num_ctx must not change during a session: it reloads the model")
        body: dict[str, Any] = {
            "model": req.model,
            "stream": True,
            "keep_alive": self.keep_alive,
            "think": req.reasoning != "off",
            # By default Ollama drops the start of a long prompt without a word.
            "truncate": False,
            "shift": False,
            "options": {
                **req.options,
                "num_ctx": self.num_ctx,
                "num_predict": req.max_output_tokens,
            },
            "messages": [
                {"role": "system", "content": req.system},
                *render_messages(req.messages),
            ],
        }
        if req.tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.input_schema,
                    },
                }
                for tool in req.tools
            ]
        return body

    async def load(self, model: str) -> float:
        """Load the model with this window, and return the share of it that is on the GPU."""
        body = {"model": model, "keep_alive": self.keep_alive, "options": {"num_ctx": self.num_ctx}}
        async with self._client() as client:
            try:
                response = await client.post("/api/generate", json=body)  # no prompt: only loads
                if response.is_error:
                    self._error(response, model)
                running = (await client.get("/api/ps")).json()["models"]
            except httpx.ConnectError as error:
                raise self._unreachable() from error
            except httpx.TransportError as error:
                raise ProviderError(f"Connection to Ollama lost: {error!r}") from error
        sizes = [(m["size_vram"], m["size"]) for m in running if model in (m["name"], m["model"])]
        return sizes[0][0] / sizes[0][1] if sizes and sizes[0][1] else 1.0

    def _client(self) -> httpx.AsyncClient:
        timeout = httpx.Timeout(300, connect=5)  # loading and prefill can take a while
        return httpx.AsyncClient(base_url=self.host, timeout=timeout, transport=self.transport)

    def _unreachable(self) -> ProviderUnavailable:
        return ProviderUnavailable(
            f"Cannot reach Ollama at {self.host}. Start it with `ollama serve`."
        )

    async def stream(self, req: ModelRequest) -> AsyncIterator[StreamEvent]:
        body = self.request_body(req)
        reply = _Reply(id_prefix=f"call_{len(req.messages)}")
        exchange = self.wire.request(VENDOR, body)
        problem: str | None = "abandoned before it was complete"
        try:
            async with (
                self._client() as client,
                client.stream("POST", "/api/chat", json=body) as response,
            ):
                if response.is_error:
                    await response.aread()
                    problem = f"HTTP {response.status_code}: {response.text}"
                    yield Completed(response=self._error(response, req.model))
                    return
                async for line in response.aiter_lines():
                    if line.strip():
                        chunk = json.loads(line)
                        exchange.chunk(chunk)
                        for event in reply.feed(chunk):
                            yield event
            problem = None if reply.final else "the stream ended early"
        except ProviderError as error:
            problem = str(error)
            raise
        except httpx.ConnectError as error:
            problem = repr(error)
            raise self._unreachable() from error
        except httpx.TransportError as error:
            problem = repr(error)
            raise ProviderError(f"Connection to Ollama lost: {error!r}") from error
        except json.JSONDecodeError as error:
            problem = f"a line that is not JSON: {error.doc!r}"
            raise ProviderError(f"Ollama sent a line that is not JSON: {error.doc!r}") from error
        finally:  # also when the turn is interrupted
            exchange.done(reply.received(), problem)
        yield Completed(response=reply.finish())

    def _error(self, response: httpx.Response, model: str) -> ModelResponse:
        """Raise the matching harness error; an overflow is a stop reason instead."""
        text = response.text
        match response.status_code:
            case 400 if OVERFLOW in text:
                message = Message(role=Role.ASSISTANT, parts=(), vendor=VENDOR)
                return ModelResponse(
                    message=message, stop=StopReason.CONTEXT_OVERFLOW, stop_detail=text
                )
            case 404:
                raise ProviderError(f"{text} Install the model with `ollama pull {model}`.")
            case 429 | 503:
                raise ProviderRateLimited(text)
            case status if status < 500:
                raise HarnessBug(f"Ollama rejected the request ({status}): {text}")
            case status:
                raise ProviderError(f"Ollama failed ({status}): {text}")


async def chat_template(
    model: str, host: str = DEFAULT_HOST, transport: httpx.AsyncBaseTransport | None = None
) -> str:
    """The Go template that turns a request into the text the model reads."""
    async with httpx.AsyncClient(base_url=host, transport=transport) as client:
        try:
            response = await client.post("/api/show", json={"model": model})
        except httpx.TransportError as error:
            raise ProviderUnavailable(f"Cannot reach Ollama at {host}: {error!r}") from error
    if response.is_error:
        raise ProviderError(f"Ollama does not show {model}: {response.text}")
    return response.json()["template"]


# -- neutral to Ollama -----------------------------------------------------


def render_messages(messages: Sequence[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    names: dict[str, str] = {}  # tool name by call id
    for message in messages:
        match message.role:
            case Role.USER:
                out.append({"role": "user", "content": message.text()})
            case Role.SYSTEM:
                # The template would move a system message to the top of the prompt.
                note = f"<system-note>\n{message.text()}\n</system-note>"
                out.append({"role": "user", "content": note})
            case Role.ASSISTANT:
                names |= {c.id: c.name for c in message.tool_calls()}
                out.append(_render_assistant(message))
            case Role.TOOL:
                for result in message.tool_results():
                    text = "\n".join(p.text for p in result.content)
                    out.append(
                        {
                            "role": "tool",
                            "tool_name": names.get(result.call_id, ""),
                            # The template has no place for an error flag.
                            "content": f"Error: {text}" if result.is_error else text,
                        }
                    )
    return out


def _render_assistant(message: Message) -> dict[str, Any]:
    if message.vendor == VENDOR and message.raw:
        native: dict[str, Any] = dict(message.raw[0])
        if message.tool_calls() and not native.get("tool_calls") and not native["content"].strip():
            # The calls were in the reasoning, which the template drops later on.
            if last := LAST_CALLS.search(native.get("thinking", "")):
                native["thinking"] = native["thinking"][: last.start()]
                native["content"] = last[0].strip()
    else:  # another vendor's reasoning is not replayed
        native = {"content": message.text()}
        if calls := message.tool_calls():
            native["tool_calls"] = [
                {"id": c.id, "function": {"name": c.name, "arguments": c.arguments}} for c in calls
            ]
    calls = native.get("tool_calls", [])
    text = native.get("content", "")
    if calls and (text or len(calls) > 1):
        # The template drops the calls of a message with text, and puts several calls into one
        # <tool_call> block. Written as text, they reach the model in the format it was trained on.
        del native["tool_calls"]
        native["content"] = "\n".join([*filter(None, [text.strip()]), *map(_call_text, calls)])
    return {"role": "assistant", "content": "", **native}


def _call_text(call: dict[str, Any]) -> str:
    function = call["function"]
    payload = {"name": function["name"], "arguments": function["arguments"]}
    return f"<tool_call>\n{json.dumps(payload, ensure_ascii=False)}\n</tool_call>"


# -- Ollama to neutral -----------------------------------------------------


class _Reply:
    """Assembles the chunks of one response."""

    def __init__(self, id_prefix: str) -> None:
        self.id_prefix = id_prefix
        self.thinking = ""
        self.content = ""
        self.native_calls: list[dict[str, Any]] = []
        self.calls: list[ToolCall] = []
        self.final: dict[str, Any] | None = None

    def feed(self, chunk: dict[str, Any]) -> list[StreamEvent]:
        if "error" in chunk:
            raise ProviderError(f"Ollama failed while answering: {chunk['error']}")
        events: list[StreamEvent] = []
        message = chunk.get("message", {})
        if thinking := message.get("thinking"):
            self.thinking += thinking
            events.append(ReasoningDelta(text=thinking))
        if content := message.get("content"):
            self.content += content
            events.append(TextDelta(text=content))
        for native in message.get("tool_calls") or ():
            self.native_calls.append(native)
            function = native["function"]
            call = ToolCall(
                id=native.get("id") or self._new_id(),
                name=function["name"],
                arguments=function.get("arguments") or {},
            )
            self.calls.append(call)
            events += _announce(call)
        if chunk.get("done"):
            self.final = chunk
            if not self.calls:
                events += self._calls_from_text()
        return events

    def raw(self) -> dict[str, Any]:
        """The message as received, for replay."""
        raw: dict[str, Any] = {"content": self.content}
        if self.thinking:
            raw["thinking"] = self.thinking
        if self.native_calls:
            raw["tool_calls"] = self.native_calls
        return raw

    def received(self) -> dict[str, Any]:
        """The whole response, assembled, for the wire log."""
        return (self.final or {}) | {"message": self.raw()}

    def finish(self) -> ModelResponse:
        if self.final is None:
            raise ProviderError("Ollama closed the stream before the response was complete")
        parts: list[Part] = []
        if self.thinking:
            parts.append(
                OpaquePart(
                    vendor=VENDOR,
                    kind="reasoning",
                    payload={"thinking": self.thinking},
                    visible_text=self.thinking,
                )
            )
        text = self.content
        if self.calls and not self.native_calls:
            text = CALL_TEXT.sub("", text)
        if text.strip():
            parts.append(TextPart(text=text))
        parts += self.calls

        reason = self.final.get("done_reason")
        match reason:
            case "stop":
                stop = StopReason.TOOL_USE if self.calls else StopReason.END_TURN
            case "length":
                stop = StopReason.MAX_TOKENS
            case _:
                stop = StopReason.OTHER
        return ModelResponse(
            message=Message(
                role=Role.ASSISTANT, parts=tuple(parts), vendor=VENDOR, raw=(self.raw(),)
            ),
            stop=stop,
            stop_detail=reason,
            usage=Usage(
                input_tokens=self.final.get("prompt_eval_count", 0),
                output_tokens=self.final.get("eval_count", 0),
                prefill_ms=self._ms("prompt_eval_duration"),
                decode_ms=self._ms("eval_duration"),
                load_ms=self._ms("load_duration"),
            ),
        )

    def _calls_from_text(self) -> list[StreamEvent]:
        """Calls the server failed to recognise arrive as text: in the answer, or at the end of
        the reasoning if the model forgot to close it."""
        events: list[StreamEvent] = []
        source = self.content
        if not source.strip():
            last = LAST_CALLS.search(self.thinking)
            source = last[0] if last else ""
        for text in CALL_TEXT.findall(source):
            try:
                data = json.loads(text)
                call = ToolCall(id=self._new_id(), name=data["name"], arguments=data["arguments"])
            except (ValueError, KeyError, TypeError):  # the executor reports it to the model
                name = CALL_NAME.search(text)
                call = ToolCall(
                    id=self._new_id(),
                    name=name[1] if name else "unknown",
                    arguments={},
                    raw_arguments=text,
                )
            self.calls.append(call)
            events += _announce(call)
        return events

    def _new_id(self) -> str:
        return f"{self.id_prefix}_{len(self.calls)}"

    def _ms(self, key: str) -> float | None:
        assert self.final is not None
        return self.final[key] / 1e6 if key in self.final else None


def _announce(call: ToolCall) -> list[StreamEvent]:
    fragment = call.raw_arguments or json.dumps(call.arguments, ensure_ascii=False)
    return [
        ToolCallStarted(call_id=call.id, name=call.name),
        ToolArgsDelta(call_id=call.id, fragment=fragment),
    ]
