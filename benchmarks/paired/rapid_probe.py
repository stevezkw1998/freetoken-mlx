"""Isolate Q4 numerical differences using a small synthetic CPU model only."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from engines import install_rapid, rapid_modules, snapshot_cache
from paired_protocol import PINS, require
from summary import differences, mismatches
from tiny import build
from workloads import apple, decode


def sequential_sum(layer, x):
    """Independent resident control with the same reduction order as the disk path."""
    import mlx.core as mx

    probabilities = mx.softmax(layer.gate(x), axis=-1, precise=True)
    k = layer.top_k
    choice = mx.argpartition(-probabilities, kth=k - 1, axis=-1)[..., :k]
    scores = mx.take_along_axis(probabilities, choice, axis=-1)
    terms = layer.switch_mlp(x, choice) * scores[..., None]
    routed = mx.zeros_like(x)
    for rank in range(k):
        routed = routed + terms[..., rank, :]
    return routed + mx.sigmoid(layer.shared_expert_gate(x)) * layer.shared_expert(x)


def probe(folder, source):
    import mlx.core as mx
    from mlx_lm import load

    require(
        sys.platform.startswith("linux") and mx.default_device().type == mx.cpu,
        "Linux CPU fixture only",
    )
    cfg = build(folder)
    patcher, adapter = rapid_modules(source)
    from rapid_mlx.offset_reader import fetch_expert_bundle

    index = json.loads((folder / "model.safetensors.index.json").read_bytes())[
        "weight_map"
    ]
    files = {name: mx.load(str(folder / name)) for name in set(index.values())}
    checked = set()
    for i in range(cfg["num_hidden_layers"]):
        for j in range(cfg["num_experts"]):
            bundle = fetch_expert_bundle(adapter, folder, i, j)
            for proj, arrays in bundle.items():
                for part, x in arrays.items():
                    name = f"model.layers.{i}.mlp.experts.{j}.{proj}.{part}"
                    y = files[index[name]][name]
                    require(
                        x.dtype == y.dtype and mx.array_equal(x, y).item(),
                        "wrong direct fetch",
                    )
                    checked.add(name)
    require(
        checked == {name for name in index if ".experts." in name},
        "incomplete leaf set",
    )
    ids = [1, 2, 3, 4, 5, 6, 7]

    def capture(model, tok):
        logits = model(mx.array([ids]))
        mx.eval(logits)
        greedy, replay = decode(model, ids), decode(model, ids, list(range(32)))
        with contextlib.redirect_stdout(io.StringIO()):
            warm, timed = apple(model, tok, cfg, 32, 32, lambda: dict)
        require(warm["token_ids"] == timed["token_ids"], "Apple repeat drift")
        return (
            logits,
            greedy["token_ids"],
            replay["top1_ids"],
            replay["chosen_logprobs"],
            warm["token_ids"],
        )

    def compare(a, b):
        return {
            "logits_max_abs": mx.max(mx.abs(a[0] - b[0])).item(),
            "greedy": mismatches(a[1], b[1]),
            "forced_top1": mismatches(a[2], b[2]),
            "forced_logp": differences(a[3], b[3]),
            "apple": mismatches(a[4], b[4]),
        }

    ref, tokenizer = load(str(folder))
    stock = capture(ref, tokenizer)
    with patch.object(adapter.moe_block_cls, "__call__", sequential_sum):
        control = capture(ref, tokenizer)
    budget = 8 * 27648
    model, tok, cache, close = install_rapid(mx, folder, cfg, budget, patcher)
    try:
        trial = capture(model, tok)
        info = snapshot_cache(mx, "rapid", cache, {"slots": 8, "cache_bytes": budget})
        require(info["retained_bytes"] == budget and info["misses"] > 8, "no eviction")
    finally:
        close()
    require(not patcher.is_installed(adapter.moe_block_cls), "patch left installed")
    return {
        "scope": "synthetic Q4 CPU fixture only",
        "source": PINS["rapid"][1],
        "leaves": len(checked),
        "layers": 2,
        "experts_per_layer": 12,
        "routed": 4,
        "cache": info,
        "stock_vs_rapid": compare(stock, trial),
        "sequential_vs_rapid": compare(control, trial),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as root:
        print(json.dumps(probe(Path(root), args.source), indent=2, allow_nan=False))
