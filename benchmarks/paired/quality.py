"""Two frozen test-split diagnostics. No corpus text in result records."""

from __future__ import annotations

import math
from statistics import fmean
from unittest.mock import patch

from paired_protocol import WINDOWS_SHA, datafile, digest, require


def wiki_windows(path, tokenizer):
    import pyarrow.parquet as pq

    # First 16 eligible rows ordered by sha256("freetoken-wt2-v1:<row>").
    # Eligibility: >=200 Unicode characters, >=33 tokens without special tokens.
    ids = (
        1958,
        707,
        912,
        286,
        568,
        962,
        896,
        2780,
        2520,
        2193,
        258,
        3593,
        1113,
        4184,
        1769,
        4281,
    )
    text = pq.read_table(datafile(path, "wikitext.parquet"), columns=["text"])["text"]
    require(len(text) == 4358, "wrong WikiText split")
    windows = [
        (i, tokenizer.encode(text[i].as_py(), add_special_tokens=False)[:33])
        for i in ids
    ]
    require(digest(windows) == WINDOWS_SHA, "WikiText tokenization mismatch")
    return [tokens for _, tokens in windows]


def score_windows(model, windows):
    """Call MLX-LM's scorer on the same logits as the token-level audit."""
    import mlx.core as mx
    from mlx import nn
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.perplexity import eval_ppl

    require(windows and all(len(row) == 33 for row in windows), "wrong window length")
    lp, top, margins = [], [], []

    def chunked(prompt):
        pos = len(lp) // 32
        require(prompt.tolist() == [windows[pos][:-1]], "scorer input drift")
        cache = make_prompt_cache(model)
        parts = []
        for i in range(0, 32, 4):
            step = model(prompt[:, i : i + 4], cache=cache)
            mx.eval(step, [kv.state for kv in cache])
            parts.append(step)
        logits = mx.concatenate(parts, axis=1).astype(mx.float32)
        targets = mx.array(windows[pos][1:])[None, :, None]
        chosen = mx.take_along_axis(nn.log_softmax(logits), targets, axis=-1)
        require(mx.all(mx.isfinite(logits)).item(), "non-finite quality logits")
        lp.extend(chosen.flatten().tolist())
        top.extend(mx.argmax(logits, axis=-1).flatten().tolist())
        best = mx.topk(logits, 2, axis=-1)
        margins.extend(mx.abs(best[..., 0] - best[..., 1]).flatten().tolist())
        return logits

    ppl, _ = eval_ppl(chunked, mx.array(windows), batch_size=1)
    require(
        len(lp) == 32 * len(windows) and all(math.isfinite(p) for p in lp),
        "missing target probabilities",
    )
    nll = -fmean(lp)
    require(
        math.isclose(math.log(ppl), nll, abs_tol=2e-5),
        "upstream cross-entropy mismatch",
    )
    return {
        "nll": nll,
        "ppl": ppl,
        "target_logprobs": lp,
        "top1_ids": top,
        "top_two_margins": margins,
        "input_sha256": digest(windows),
        "positions": len(lp),
    }


def arc_examples(path, tokenizer):
    import pyarrow.parquet as pq

    docs = pq.read_table(datafile(path, "arc-easy.parquet"))
    require(len(docs) == 2376, "wrong ARC split")
    examples, token_lists = [], []
    for doc in docs.slice(0, 16).to_pylist():
        # ARC-Easy task v1.0 in the pinned lm-evaluation-harness.
        question = "Question: " + doc["question"] + "\nAnswer:"
        choices = doc["choices"]["text"]
        target = doc["choices"]["label"].index(doc["answerKey"])
        prefix = tokenizer.encode(question, add_special_tokens=True)
        for choice in choices:
            seq = tokenizer.encode(question + " " + choice, add_special_tokens=True)
            require(
                choice
                and seq[: len(prefix)] == prefix
                and len(prefix) < len(seq) <= 512,
                "ambiguous ARC tokenization or truncation",
            )
            token_lists.append(seq)
        examples.append((question, choices, target))
    return examples, digest(token_lists)


def score_arc(model, tokenizer, examples):
    """Use the actual MLXLM combined-string tokenization and conditional scoring."""
    from lm_eval.api.instance import Instance
    from mlx_lm import evaluate

    with patch.object(evaluate, "load", return_value=(model, tokenizer)):
        lm = evaluate.MLXLM(
            "local", batch_size=1, max_tokens=512, use_chat_template=False
        )
    process, score = lm._process_prompt, lm._score_fn
    results = []
    # MLXLM reuses a prefix KV per question. Only reduce its step size.
    with (
        patch.object(
            lm, "_process_prompt", side_effect=lambda x: process(x, step_size=4)
        ),
        patch.object(
            lm,
            "_score_fn",
            side_effect=lambda x, cache: score(x, cache=cache, step_size=4),
        ),
    ):
        for question, choices, target in examples:
            requests = [
                Instance(
                    request_type="loglikelihood",
                    doc={},
                    arguments=(question, " " + c),
                    idx=i,
                )
                for i, c in enumerate(choices)
            ]
            values = [x for x, _ in lm.loglikelihood(requests)]
            require(
                len(values) == len(choices) and all(math.isfinite(x) for x in values),
                "incomplete ARC scores",
            )
            pred = max(range(len(values)), key=values.__getitem__)
            norm = max(range(len(values)), key=lambda i: values[i] / len(choices[i]))
            results.append(
                {
                    "log_likelihoods": values,
                    "prediction": pred,
                    "normalized": norm,
                    "correct": pred == target,
                    "normalized_correct": norm == target,
                }
            )
    return {
        "questions": len(results),
        "acc": fmean(r["correct"] for r in results),
        "acc_norm": fmean(r["normalized_correct"] for r in results),
        "rows": results,
    }
