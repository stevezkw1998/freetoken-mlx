"""Opt-in CPU checks with the pinned upstream client and offline input files."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from paired_protocol import CHAT_CASES, datafile, digest, fileset, sha
from silicon import CHAT_HASH, audit_reply, encode_chat, get_client, loopback


class InvalidUsage(unittest.TestCase):
    def test_missing_or_approximate_usage(self):
        for n in (None, 0, 2, 4, 3.0, True):
            record = {"tokens": [1, 2, 3], "prompt": [0], "parts": ["ab", "c"]}
            with self.assertRaisesRegex(ValueError, "usage"):
                audit_reply(
                    SimpleNamespace(completion_tokens=n, prompt_tokens=1), record
                )

    def test_tool_call_rejected(self):
        with self.assertRaisesRegex(ValueError, "single-turn"):
            encode_chat(
                None,
                {
                    "messages": [{"role": "user", "content": "", "tool_calls": []}],
                    "max_tokens": 64,
                },
            )


@unittest.skipUnless(
    os.getenv("FT_PAIRED_CPU") == "1", "needs CPU fixture and pinned checkouts"
)
class UpstreamClient(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = get_client(Path(os.environ["FT_TEST_SILICON"]))
        cls.prompt = {
            "messages": [{"role": "user", "content": "test"}],
            "name": "synthetic",
            "max_tokens": 3,
        }

    def test_uneven_content_chunks(self):
        def stream(ids, n):
            self.assertEqual(n, 3)
            for i, text in enumerate(("", "one two", " three"), 1):
                yield SimpleNamespace(
                    text=text,
                    token=i,
                    generation_tokens=i,
                    prompt_tokens=len(ids),
                    finish_reason="length" if i == n else None,
                )

        r = loopback(self.client, self.prompt, "ft", lambda _: [7, 8], stream)
        self.assertEqual(r["backend"], "freetoken-mlx-offload")
        self.assertEqual(
            (r["prompt_length"], r["completion_tokens"], r["content_chunks"]), (2, 3, 2)
        )
        self.assertEqual(r["content_sha256"], digest("one two three"))

    def test_short_truncation_rejected(self):
        def stream(ids, n):
            yield SimpleNamespace(
                text="bad",
                token=1,
                generation_tokens=1,
                prompt_tokens=len(ids),
                finish_reason="length",
            )

        with self.assertRaisesRegex(ValueError, "one-shot"):
            loopback(self.client, self.prompt, "ft", lambda _: [7, 8], stream)

    def test_real_mlx_cpu_stream(self):
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.generate import stream_generate
        from tiny import build

        self.assertEqual(mx.default_device().type, mx.cpu)
        with tempfile.TemporaryDirectory() as root:
            build(Path(root))
            model, tok = load(root)
            tok._eos_token_ids = set()

            def generate(ids, n):
                with patch(
                    "mlx_lm.generate.maybe_set_recommended_wired_limit",
                    return_value=None,
                ):
                    yield from stream_generate(
                        model,
                        tok,
                        ids,
                        max_tokens=n,
                        prefill_step_size=4,
                        max_kv_size=512,
                    )

            prompt = dict(self.prompt, max_tokens=16)
            r = loopback(self.client, prompt, "stock", lambda _: [1, 3, 8], generate)
            self.assertEqual((r["prompt_length"], r["completion_tokens"]), (3, 16))
            self.assertGreater(r["content_chunks"], 1)


@unittest.skipUnless(
    os.getenv("FT_TEST_DATA"), "needs local input files and tokenizer metadata"
)
class FrozenInputs(unittest.TestCase):
    def test_real_tokenizers(self):
        from mlx_lm.tokenizer_utils import load
        from quality import arc_examples, wiki_windows

        data = Path(os.environ["FT_TEST_DATA"])
        chats = json.loads(datafile(data, "sili-chat.json").read_bytes())
        prompt = chats[0]
        for weights in ("q4", "bf16"):
            directory = data / weights
            for name, h in fileset(weights).items():
                if not name.endswith(".safetensors"):
                    self.assertEqual(sha(directory / name), h)
            tok = load(directory)
            windows = wiki_windows(data, tok)
            self.assertEqual(
                digest(windows),
                "d1cc1ce6b038330c5c3738ea53202d205a6233a938be313ce9357ef1f8e443fa",
            )
            examples, h = arc_examples(data, tok)
            self.assertEqual(len(examples), 16)
            self.assertEqual(
                h, "ca3d7ccc615ccf998b60d4c951df04bfefd279bb256d6627d4081bd12fdfa0a5"
            )
            if weights == "q4":
                self.assertEqual(digest(encode_chat(tok, prompt)), CHAT_HASH)
                for key, (index, length, limit, hashed) in CHAT_CASES.items():
                    tokens = encode_chat(tok, chats[index], key)
                    self.assertEqual(digest(tokens), hashed)
                    self.assertEqual(len(tokens), length)
                    self.assertLessEqual(len(tokens) + limit, 512)
                with self.assertRaisesRegex(ValueError, "wrong Q4"):
                    encode_chat(tok, chats[8], "chat-0")
            else:
                with self.assertRaisesRegex(ValueError, "wrong Q4"):
                    encode_chat(tok, prompt)
