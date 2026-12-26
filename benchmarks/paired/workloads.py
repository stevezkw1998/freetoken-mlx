"""Token and timing boundaries shared by all local engines."""

from __future__ import annotations

import itertools
import json
import math
import sys
from time import perf_counter_ns
from unittest.mock import patch

from paired_protocol import PROMPTS, SNAPSHOTS, digest, positive, require


def token_record(ids, generated, offsets, requested):
    require(
        len(offsets) == len(generated) == requested and requested >= 2, "short output"
    )
    require(
        offsets[0] > 0 and all(a < b for a, b in itertools.pairwise(offsets)),
        "non-monotonic token clock",
    )
    return {
        "prompt_length": len(ids),
        "input_sha256": digest(ids),
        "token_ids": generated,
        "offsets_ns": offsets,
        "ttft_s": offsets[0] / 1e9,
        "decode_tps": (requested - 1) * 1e9 / (offsets[-1] - offsets[0]),
    }


def decode(model, ids, targets=None, count=32):
    """32 greedy yields including EOS or the frozen Q4 continuation, no tokenizer work."""
    import mlx.core as mx
    from mlx_lm.generate import generate_step
    from trial import Replay

    sampler = Replay(mx, targets) if targets is not None else None
    prompt = mx.array(ids)
    mx.random.seed(42)
    mx.eval(prompt)
    generated, scores, offsets = [], [], []
    start = perf_counter_ns()
    for t, lp in generate_step(
        prompt,
        model,
        max_tokens=count,
        sampler=sampler,
        max_kv_size=512,
        prefill_step_size=4,
    ):
        offsets.append(perf_counter_ns() - start)
        generated.append(int(t))
        scores.append(lp)
    mx.synchronize()
    result = token_record(ids, generated, offsets, count)
    top1 = [int(mx.argmax(lp).item()) for lp in scores]
    logp = [float(x[token].item()) for x, token in zip(scores, generated, strict=True)]
    require(all(math.isfinite(v) for v in logp), "non-finite generation score")
    if targets is None:
        require(top1 == generated, "non-greedy output")
    else:
        require(
            generated == targets
            and len(sampler.predictions) == count + 1
            and [int(v.item()) for v in sampler.predictions[:count]] == top1,
            "forced history or lookahead mismatch",
        )
    return dict(result, chosen_logprobs=logp, top1_ids=top1)


def apple(model, tok, config, prompt_n, count, meter):
    """Use upstream benchmark.main, with a preloaded local model and per-token tap."""
    import mlx.core as mx
    from mlx_lm import benchmark

    stream = benchmark.stream_generate
    records = []

    def observed(m, t, prompt, **kw):
        require(
            m is model
            and t is tok
            and len(prompt) == prompt_n
            and kw == {"max_tokens": count, "prefill_step_size": 4},
            "MLX-LM protocol drift",
        )
        ids, offsets = [], []
        finish = meter()
        start = perf_counter_ns()
        for resp in stream(m, t, prompt, **kw):
            offsets.append(perf_counter_ns() - start)
            ids.append(int(resp.token))
            yield resp
        mx.synchronize()
        require(
            resp.generation_tokens == count
            and resp.finish_reason == "length"
            and positive(resp.prompt_tps)
            and positive(resp.generation_tps),
            "short Apple run",
        )
        records.append(
            dict(
                token_record(prompt, ids, offsets, count),
                counters=finish(),
                upstream_prompt_tps=resp.prompt_tps,
                upstream_generation_tps=resp.generation_tps,
            )
        )

    argv = [
        "mlx_lm.benchmark",
        "--model",
        "preloaded",
        "-p",
        str(prompt_n),
        "-g",
        str(count),
        "-n",
        "1",
        "-b",
        "1",
        "--prefill-step-size",
        "4",
    ]
    original = tok._eos_token_ids
    try:
        with (
            patch.object(benchmark, "load", return_value=(model, tok, config)),
            patch.object(benchmark, "stream_generate", observed),
            patch.object(sys, "argv", argv),
            patch(
                "mlx_lm.generate.maybe_set_recommended_wired_limit", return_value=None
            ),
        ):
            benchmark.main()
    finally:
        tok._eos_token_ids = original
    require(
        len(records) == 2 and records[0]["input_sha256"] == records[1]["input_sha256"],
        "expected one Apple warmup and one identical trial",
    )
    return records


def measure(spec, job, model, tok, path, data, silicon, meter):
    key, phase = job["key"], spec["phase"]
    if phase in ("apple", "apple-long"):
        shape = (2048, 128) if phase == "apple-long" else (32, 32)
        return apple(
            model, tok, json.loads((path / "config.json").read_bytes()), *shape, meter
        )
    if phase.startswith("silicon"):
        from silicon import chat_pilot

        return chat_pilot(model, tok, data, silicon, job["arm"], meter, key)
    if phase == "quality":
        from quality import arc_examples, score_arc, score_windows, wiki_windows

        if key == "wiki":
            windows = wiki_windows(data, tok)
            finish = meter()
            result = score_windows(model, windows)
        else:
            examples, h = arc_examples(data, tok)
            require(
                h == "ca3d7ccc615ccf998b60d4c951df04bfefd279bb256d6627d4081bd12fdfa0a5",
                "ARC tokenization changed",
            )
            finish = meter()
            result = dict(score_arc(model, tok, examples), input_sha256=h)
        return [dict(result, counters=finish())]
    ids = tok.encode(PROMPTS[key], add_special_tokens=False)
    require(
        ids == SNAPSHOTS[spec["weights"]]["prompts"][key]["prompt_ids"],
        "wrong input IDs",
    )
    targets = None
    if phase == "replay":
        from traces import load_trace

        targets = load_trace(key)["token_ids"]
    rows = []
    for _ in range(2 if phase == "replay" else 1):
        finish = meter()
        rows.append(dict(decode(model, ids, targets), counters=finish()))
    return rows
