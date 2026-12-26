"""FreeToken side of the cross-framework CPU fixture. Only accepts tiny models."""

from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path
from unittest.mock import patch

from engines import cli_args
from paired_protocol import digest, require, sha


def run(folder):
    require(sys.platform.startswith("linux"), "Linux CPU only")
    cfg = json.loads((folder / "config.json").read_bytes())
    shards = sorted(folder.glob("*.safetensors"))
    required = {
        "num_hidden_layers": 2,
        "hidden_size": 128,
        "moe_intermediate_size": 128,
        "shared_expert_intermediate_size": 256,
        "vocab_size": 256,
        "num_experts": 12,
        "num_experts_per_tok": 4,
        "norm_topk_prob": False,
        "rope_theta": 1_000_000,
        "model_type": "qwen2_moe",
    }
    require(
        all(cfg[k] == v for k, v in required.items())
        and len(shards) == 2
        and all(p.stat().st_size < 4 << 20 for p in shards),
        "synthetic small shards only",
    )

    import mlx.core as mx
    from freetoken import cli, mlx_backend
    from mlx import nn
    from tiny import cpu_platform, write_tokenizer

    require(mx.default_device().type == mx.cpu, "CPU only")
    write_tokenizer(folder)
    opts = {
        "cache_bytes": 8 * 3 * 128 * 128 * 2,
        "slots": 8,
        "ft_cache_policy": "lru",
        "mlx_limit_gib": 4,
        "allocator_mib": 32,
        "headroom_gib": 4,
    }
    argv = cli_args(opts, folder, "offload", "1 2 3 4 5 6 7") + ["--no-grouped-gemv"]
    output = io.StringIO()
    loaded = []
    load = mlx_backend.load_model_with_freetoken_cache
    with cpu_platform():
        model_class = mlx_backend._mlx_imports()[6]
    forward = model_class.__call__
    steps = []
    lengths = []

    def tap(model, *pos, **kw):
        out = forward(model, *pos, **kw)
        lengths.append(out.shape[1])
        if out.shape[1] == 1:
            steps.append(out[0, -1])
        return out

    def observe(*a, **kw):
        result = load(*a, **kw)
        loaded.append(result[2])
        return result

    # CPU-only fixtures replace the platform discovery used by ft generate.
    # No generated IDs, scores or expert data are simulated.
    with (
        cpu_platform(),
        patch.object(model_class, "__call__", tap),
        patch.object(mlx_backend, "_memory_pressure_available", return_value=16 << 30),
        patch.object(
            mx,
            "device_info",
            return_value={
                "memory_size": 16 << 30,
                "max_recommended_working_set_size": 12 << 30,
            },
        ),
        patch.object(mlx_backend, "load_model_with_freetoken_cache", observe),
        patch("mlx_lm.generate.maybe_set_recommended_wired_limit", return_value=None),
        contextlib.redirect_stdout(output),
    ):
        status = cli.main(argv)
    lines = output.getvalue().splitlines()
    report = json.loads(lines[-1])
    greedy = [int(k) for k in lines[0].split()]
    require(
        status == 0
        and report["generated_tokens"] == len(greedy) == 32
        and report["expert_cache"]["evictions"] > 0
        and report["grouped_gemv"] is False
        and report["expert_cache"]["capacity"] == 8
        and len(loaded) == 1,
        "invalid CPU CLI fixture",
    )
    require(
        lengths == [6] + [1] * 33 and len(steps) == 33,
        f"unexpected prefill or lookahead {lengths}",
    )
    scores = mx.stack(steps[:32])
    # Keep the original dtype for the sampler boundary.
    rounded = scores - mx.logsumexp(scores, axis=-1, keepdims=True)
    require(
        mx.argmax(rounded, axis=-1).tolist() == greedy, "different CLI score boundary"
    )
    inputs = mx.array([list(range(1, 33))])
    logits = loaded[0](inputs).astype(mx.float32)
    targets = mx.array(list(range(2, 34)))[None, :, None]
    lp = mx.take_along_axis(nn.log_softmax(logits), targets, axis=-1)
    require(mx.all(mx.isfinite(logits)).item(), "invalid CPU logits")
    return {
        "greedy": greedy,
        "greedy_logits": scores.astype(mx.float32).tolist(),
        "greedy_logprob": rounded.astype(mx.float32).tolist(),
        "logprobs": lp.flatten().tolist(),
        "logits": logits.tolist(),
        "weights": digest([sha(p) for p in shards]),
    }


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), allow_nan=False))
