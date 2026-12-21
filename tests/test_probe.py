import json

import httpx

from hc.providers.ollama_probe import Prober, assemble, largest_full_gpu, rate


def test_largest_full_gpu_stops_at_first_split():
    rows = [
        {"num_ctx": n, "full_gpu": full}
        for n, full in [(8, True), (16, True), (24, False), (32, True)]
    ]
    assert largest_full_gpu(rows) == 16
    assert largest_full_gpu([{"num_ctx": 8, "full_gpu": False}]) is None


def test_assemble_joins_deltas_and_counts_call_chunks():
    call = {"function": {"name": "f", "arguments": {}}}
    reply = assemble(
        [
            {"message": {"thinking": "a"}},
            {"message": {"thinking": "b"}},
            {"message": {"tool_calls": [call]}},
            {"message": {"content": "c"}},
            {"done": True, "eval_count": 10, "eval_duration": 500_000_000},
        ]
    )
    assert (reply.thinking, reply.content, reply.tool_call_chunks) == ("ab", "c", 1)
    assert reply.decode_tps == 20.0
    assert rate(5, 0) == 0.0


def test_chat_records_exact_request_and_stream(tmp_path):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, text='{"message":{"content":"hi"}}\n{"done":true}\n')

    prober = Prober("http://test", "m", tmp_path, httpx.MockTransport(handler))
    assert prober.chat([{"role": "user", "content": "x"}], save="s").content == "hi"
    assert json.loads((tmp_path / "s.request.json").read_text()) == seen[0]
    assert len((tmp_path / "s.ndjson").read_text().splitlines()) == 2
