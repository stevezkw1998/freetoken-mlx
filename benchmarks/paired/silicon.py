"""One frozen chat request via the unmodified SiliconBench HTTP client.

This is a loopback transport test. The server accepts exactly one fixed body,
then closes. There is no general-purpose endpoint or leaderboard submission.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import math
import secrets
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

from paired_protocol import (
    CHAT_CASES,
    DATA,
    check_source,
    datafile,
    digest,
    positive,
    require,
)

CHAT_HASH = CHAT_CASES["chat-0"][3]
NAMES = {
    "ft": "freetoken-mlx-offload",
    "stock": "mlx-lm-stock",
    "resident": "freetoken-mlx-resident",
    "rapid": "rapid-mlx-disk-stream-component",
    "metal": "vllm-metal-offload-component",
    "streamlx": "streamlx-numbered-adapter",
}


def get_client(source):
    check_source("silicon", source)
    spec = importlib.util.spec_from_file_location(
        "siliconbench_pinned", source / "scripts/benchmark.py"
    )
    client = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(client)
    require(
        client.PROMPTS_REVISION == DATA["sili-chat.json"][0].split("/")[3],
        "wrong SiliconBench prompt revision",
    )
    return client


def encode_chat(tok, prompt, key="chat-0"):
    _, length, limit, hashed = CHAT_CASES[key]
    msgs = prompt["messages"]
    require(
        len(msgs) == 1
        and set(msgs[0]) == {"role", "content"}
        and msgs[0]["role"] == "user"
        and isinstance(msgs[0]["content"], str)
        and prompt["max_tokens"] == limit,
        "only the frozen single-turn user request is supported",
    )
    ids = tok.apply_chat_template(
        msgs, add_generation_prompt=True, tokenize=True, enable_thinking=False
    )
    require(len(ids) == length and digest(ids) == hashed, "wrong Q4 chat template")
    return ids


def audit_reply(reply, record):
    n, chunks = len(record["tokens"]), len(record["parts"])
    require(
        type(reply.completion_tokens) is int
        and reply.completion_tokens == n
        and type(reply.prompt_tokens) is int
        and reply.prompt_tokens == len(record["prompt"]),
        "missing or inconsistent server token usage",
    )
    require(
        chunks == reply.tokens_generated
        and chunks > 0
        and reply.content == "".join(record["parts"])
        and not reply.reasoning,
        "client lost or substituted output",
    )
    require(
        positive(reply.ttft)
        and reply.total_time > reply.ttft
        and math.isclose(
            reply.throughput, (n - 1) / (reply.total_time - reply.ttft), rel_tol=1e-6
        ),
        "client clock or denominator changed",
    )
    return {
        "prompt_length": reply.prompt_tokens,
        "input_sha256": digest(record["prompt"]),
        "output_sha256": digest(record["tokens"]),
        "content_sha256": digest(reply.content),
        "completion_tokens": n,
        "content_chunks": chunks,
        "finish_reason": record["finish"],
        "ttft_s": reply.ttft,
        "total_s": reply.total_time,
        "decode_tps": reply.throughput,
        "upstream_itl_ms": reply.inter_token_latency,
    }


def loopback(client, prompt, arm, encode, generate):
    """MLX stays on the calling thread. The aiohttp client runs in a second thread."""
    import aiohttp

    nonce = secrets.token_hex(16)
    limit, name = prompt["max_tokens"], NAMES[arm]
    expected = {
        "model": name,
        "messages": prompt["messages"],
        "max_tokens": limit,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False},
    }
    record = {"tokens": [], "parts": [], "finish": None, "failed": True}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def setup(self):
            super().setup()
            self.connection.settimeout(5)

        def send(self, obj):
            data = json.dumps(obj, allow_nan=False, ensure_ascii=False)
            self.wfile.write(("data: " + data + "\n\n").encode())
            self.wfile.flush()

        def do_POST(self):
            size = int(self.headers.get("Content-Length", "0"))
            if not (
                self.path == "/v1/chat/completions"
                and self.headers.get("X-Pilot") == nonce
                and 0 < size <= 65536
                and json.loads(self.rfile.read(size)) == expected
            ):
                self.send_error(400)
                return
            ids = record["prompt"] = encode(prompt)
            require(0 < len(ids) + limit <= 512, "would truncate input")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            for r in generate(ids, limit):
                tokens = record["tokens"]
                require(
                    record["finish"] is None
                    and r.prompt_tokens == len(ids)
                    and r.generation_tokens == len(tokens) + 1 <= limit,
                    "unexpected stream token count",
                )
                tokens.append(int(r.token))
                if r.text:
                    record["parts"].append(r.text)
                record["finish"] = r.finish_reason
                self.send(
                    {
                        "model": name,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": r.text},
                                "finish_reason": r.finish_reason,
                            }
                        ],
                    }
                )
            n = len(record["tokens"])
            require(
                n > 0
                and (
                    record["finish"] == "stop"
                    or (n == limit and record["finish"] == "length")
                ),
                "invalid completion",
            )
            self.send(
                {
                    "model": name,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": len(ids),
                        "completion_tokens": n,
                        "total_tokens": n + len(ids),
                    },
                }
            )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            record["failed"] = False

    class Once(HTTPServer):
        def handle_error(self, *_):
            record["failed"] = True

    async def fetch(url):
        async with aiohttp.ClientSession(
            headers={"X-Pilot": nonce},
            trust_env=False,
            timeout=aiohttp.ClientTimeout(total=600),
        ) as session:
            return await client.benchmark_single(session, url, name, prompt, limit)

    with ThreadPoolExecutor(max_workers=1) as pool:
        with Once(("127.0.0.1", 0), Handler) as server:
            server.timeout = 10
            pending = pool.submit(
                asyncio.run, fetch(f"http://127.0.0.1:{server.server_port}")
            )
            server.handle_request()
        require(not record["failed"], "one-shot local generation or request failed")
        reply = pending.result(timeout=10)
    return dict(audit_reply(reply, record), backend=name)


def chat_pilot(model, tok, data, source, arm, meter, key):
    import mlx.core as mx
    from mlx_lm.generate import stream_generate

    client = get_client(source)
    rows = json.loads(datafile(data, "sili-chat.json").read_bytes())
    require(
        len(rows) == 100 and rows[0]["name"] == "p025_medium_out64", "wrong chat split"
    )

    def generate(ids, limit):
        with patch(
            "mlx_lm.generate.maybe_set_recommended_wired_limit", return_value=None
        ):
            yield from stream_generate(
                model, tok, ids, max_tokens=limit, prefill_step_size=4, max_kv_size=512
            )

    results = []
    for _ in range(2):
        mx.random.seed(42)
        finish = meter()
        row = loopback(
            client,
            rows[CHAT_CASES[key][0]],
            arm,
            lambda prompt: encode_chat(tok, prompt, key),
            generate,
        )
        results.append(dict(row, counters=finish()))
    return results
