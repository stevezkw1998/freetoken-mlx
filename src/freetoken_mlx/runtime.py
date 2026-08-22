from __future__ import annotations

import json
import platform
import resource
import time
from pathlib import Path

from .cache import ExpertLRU

SUPPORTED_MODEL_TYPE = "qwen2_moe"


def run_demo(prompt: str, cache_size: int, json_output: bool = False):
    """Download-free executable proof of cache/streaming/metrics plumbing."""
    cache = ExpertLRU(cache_size, lambda expert_id: f"expert-{expert_id}")
    text = "FreeToken-MLX demo: experts stream through an LRU cache."
    started = time.perf_counter()
    for index, token in enumerate(text.split(" ")):
        cache.get(index % (cache_size + 1))
        cache.get(index % (cache_size + 1))  # observable hit
        if not json_output:
            print(("" if index == 0 else " ") + token, end="", flush=True)
    elapsed = time.perf_counter() - started
    generated = len(text.split(" "))
    stats = {"mode": "demo", "prompt": prompt, "generated_tokens": generated,
             "elapsed_s": elapsed, "tok_s": generated / elapsed if elapsed else 0.0,
             "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9,
             "expert_cache": cache.snapshot()}
    if not json_output:
        print()
    print(json.dumps(stats, indent=2))
    return stats


def _require_mlx():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("FreeToken-MLX requires Apple Silicon (macOS arm64)")
    try:
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_lm.generate import stream_generate
        from mlx_lm.models.activations import swiglu
        from mlx_lm.tokenizer_utils import load as load_tokenizer
        from mlx_lm.utils import load_model
    except ImportError as exc:
        raise RuntimeError("MLX dependencies missing; run: python -m pip install -e .") from exc
    return mx, nn, stream_generate, swiglu, load_tokenizer, load_model


class PackedExpertSource:
    """Owns lazy packed expert arrays outside the nn.Module parameter tree."""

    def __init__(self, mx, up, down, gate):
        self.mx, self.arrays = mx, (up, down, gate)

    def load(self, expert_id: int):
        weights = tuple(a[expert_id] for a in self.arrays)
        self.mx.eval(*weights)
        return weights


def _make_streaming_switch(mx, nn, swiglu, source, capacity, stats_sink):
    class StreamingSwitchGLU(nn.Module):
        def __init__(self):
            super().__init__()
            self.cache = ExpertLRU(capacity, source.load)
            stats_sink.append(self.cache)

        def __call__(self, x, indices):
            # Routing ids are tiny; materializing them is the synchronization
            # point that lets us fetch only experts used by this forward pass.
            ids = sorted(set(int(v) for v in indices.reshape(-1).tolist()))
            result = mx.zeros((*x.shape[:-1], indices.shape[-1], source.arrays[1].shape[-2]), dtype=x.dtype)
            for expert_id in ids:
                up, down, gate = self.cache.get(expert_id)
                expert_y = swiglu(mx.matmul(x, gate.T), mx.matmul(x, up.T))
                expert_y = mx.matmul(expert_y, down.T)
                mask = (indices == expert_id)[..., None]
                result = result + mx.where(mask, expert_y[..., None, :], 0)
            return result

    return StreamingSwitchGLU()


def load_streaming_model(model_id: str, cache_size: int):
    mx, nn, stream_generate, swiglu, load_tokenizer, load_model = _require_mlx()
    from huggingface_hub import snapshot_download

    model_path = Path(snapshot_download(model_id))
    model, config = load_model(model_path, lazy=True, strict=False)
    if config.get("model_type") != SUPPORTED_MODEL_TYPE:
        raise ValueError(f"only model_type={SUPPORTED_MODEL_TYPE!r} is supported")
    if config.get("quantization") or config.get("quantization_config"):
        raise ValueError("this PoC supports BF16/FP16 Qwen2-MoE weights only")

    caches = []
    for layer in model.layers:
        switch = layer.mlp.switch_mlp
        source = PackedExpertSource(mx, switch.up_proj.weight, switch.down_proj.weight, switch.gate_proj.weight)
        layer.mlp.switch_mlp = _make_streaming_switch(mx, nn, swiglu, source, cache_size, caches)
    # Evaluate the dense parameter tree after experts have been detached.
    mx.eval(model.parameters())
    tokenizer = load_tokenizer(model_path, eos_token_ids=config.get("eos_token_id"))
    return mx, stream_generate, model, tokenizer, caches


def run(model_id: str, prompt: str, max_tokens: int, cache_size: int, json_output: bool = False):
    mx, stream_generate, model, tokenizer, caches = load_streaming_model(model_id, cache_size)
    if tokenizer.chat_template:
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False)
    mx.reset_peak_memory()
    started = time.perf_counter()
    final = None
    for response in stream_generate(model, tokenizer, prompt, max_tokens=max_tokens):
        final = response
        if not json_output:
            print(response.text, end="", flush=True)
    mx.synchronize()
    elapsed = time.perf_counter() - started
    generated = final.generation_tokens if final else 0
    stats = {"generated_tokens": generated, "elapsed_s": elapsed, "tok_s": generated / elapsed if elapsed else 0.0,
             "peak_mlx_gb": mx.get_peak_memory() / 1e9, "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9,
             "expert_cache": {k: sum(c.snapshot()[k] for c in caches) for k in ("hits", "misses", "loads", "evictions", "resident")},
             "cache_capacity_per_layer": cache_size}
    if not json_output:
        print()
    print(json.dumps(stats, indent=2))
    return stats
