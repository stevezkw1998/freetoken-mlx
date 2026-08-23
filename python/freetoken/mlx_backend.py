"""Minimal, real MLX backend for Qwen1.5-MoE on Apple Silicon."""

from __future__ import annotations

import argparse
import glob
import json
import platform
import re
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from freetoken.expert_banks import ExpertBanks
from freetoken.mlx_cache import MLXOffloadMoeCache

SUPPORTED_MODEL_TYPE = "qwen2_moe"


def _mlx_imports():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("the MLX backend requires Apple Silicon (macOS arm64)")
    try:
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_lm.generate import stream_generate
        from mlx_lm.models.activations import swiglu
        from mlx_lm.tokenizer_utils import load as load_tokenizer
        from mlx_lm.models.qwen2_moe import Model, ModelArgs
        from mlx_lm.utils import load_config
    except ImportError as exc:
        raise RuntimeError("MLX backend dependencies are missing; install freetoken[mlx]") from exc
    return mx, nn, stream_generate, swiglu, load_tokenizer, load_config, Model, ModelArgs


class _LayerExpertSource:
    """FreeToken bank of independent, lazy safetensors expert rows."""

    def __init__(self, rows: tuple[Any, ...]):
        self.rows = rows


def _make_materializer(mx):
    def materialize(source: _LayerExpertSource, expert_id: int):
        expert = source.rows[expert_id]
        arrays = [v for projection in expert for v in projection.values() if isinstance(v, mx.array)]
        mx.eval(*arrays)
        return expert

    return materialize


def _linear(mx, x, projection: dict[str, Any]):
    if "scales" in projection:
        y = mx.quantized_matmul(
            x,
            projection["weight"],
            projection["scales"],
            projection.get("biases"),
            transpose=True,
            group_size=projection["group_size"],
            bits=projection["bits"],
            mode=projection.get("mode", "affine"),
        )
    else:
        y = mx.matmul(x, projection["weight"].T)
    if "bias" in projection:
        y = y + projection["bias"]
    return y


def _make_cached_switch(mx, nn, swiglu, cache: MLXOffloadMoeCache, layer_id: int):
    class FreeTokenMLXSwitchGLU(nn.Module):
        def __init__(self):
            super().__init__()
            self._layer_id = layer_id

        def __call__(self, x, indices):
            # Routing tensors are tiny (batch=1, top-k); this is the explicit
            # synchronization point before FreeToken admits selected experts.
            routed = [int(v) for v in indices.reshape(-1).tolist()]
            expert_ids = list(dict.fromkeys(routed))
            output = None
            for expert_id in expert_ids:
                up, gate, down = cache.ensure_expert(self._layer_id, expert_id)
                expert_y = swiglu(_linear(mx, x, gate), _linear(mx, x, up))
                expert_y = _linear(mx, expert_y, down)
                mask = (indices == expert_id)[..., None]
                routed_y = mx.where(mask, expert_y[..., None, :], 0)
                output = routed_y if output is None else output + routed_y
            if output is None:
                raise RuntimeError("Qwen router selected no experts")
            # Bound the lazy graph to one MoE layer. Without this synchronization,
            # evicted expert weights remain referenced by the full 24-layer graph
            # until logits are evaluated and a 16 GiB machine eventually OOMs.
            mx.eval(output)
            mx.clear_cache()
            return output

    return FreeTokenMLXSwitchGLU()


def load_model_with_freetoken_cache(model_path: str, cache_size: int, *, verbose: bool = True):
    (mx, nn, stream_generate, swiglu, load_tokenizer, load_config,
     Model, ModelArgs) = _mlx_imports()
    model_path = Path(model_path)
    config = load_config(model_path)
    if config.get("model_type") != SUPPORTED_MODEL_TYPE:
        raise ValueError(
            f"MLX backend supports exactly model_type={SUPPORTED_MODEL_TYPE!r}; "
            f"got {config.get('model_type')!r}"
        )
    model = Model(ModelArgs.from_dict(config))
    num_experts = int(config.get("num_experts", config.get("num_local_experts", 0)))
    num_layers = int(config["num_hidden_layers"])

    # Keep raw per-expert tensors independent. mlx-lm's normal sanitize() stacks
    # all 60 experts per layer; evaluating one slice can then materialize that
    # whole stack and defeats offload on a 16 GiB Mac.
    expert_re = re.compile(
        r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\."
        r"(up_proj|gate_proj|down_proj)\.(weight|scales|biases|bias)$"
    )
    rows: list[list[dict[str, dict[str, Any]]]] = [
        [dict() for _ in range(num_experts)] for _ in range(num_layers)
    ]
    dense_weights = {}
    for weight_file in glob.glob(str(model_path / "model*.safetensors")):
        for name, value in mx.load(weight_file).items():
            match = expert_re.match(name)
            if match is None:
                dense_weights[name] = value
                continue
            layer_id, expert_id = int(match.group(1)), int(match.group(2))
            projection, field = match.group(3), match.group(4)
            rows[layer_id][expert_id].setdefault(projection, {})[field] = value

    sources = []
    for layer_id, layer_rows in enumerate(rows):
        packed_rows = []
        for expert_id, row in enumerate(layer_rows):
            missing = {"up_proj", "gate_proj", "down_proj"} - row.keys()
            if missing:
                raise ValueError(
                    f"expert bank missing layer={layer_id} expert={expert_id}: {sorted(missing)}"
                )
            packed_rows.append((row["up_proj"], row["gate_proj"], row["down_proj"]))
        sources.append(_LayerExpertSource(tuple(packed_rows)))

    banks = ExpertBanks("bf16", {"experts": tuple(sources)})
    log = (lambda message: print(message, file=sys.stderr, flush=True)) if verbose else None
    cache = MLXOffloadMoeCache(
        banks, num_experts, cache_size, _make_materializer(mx), log=log
    )
    for layer_id, layer in enumerate(model.layers):
        if getattr(getattr(layer, "mlp", None), "switch_mlp", None) is None:
            raise ValueError(f"Qwen2-MoE layer {layer_id} has no switch_mlp expert bank")
        # Detach the stacked expert modules from the model parameter tree. Dense
        # weights are evaluated normally; expert rows are evaluated only on miss.
        layer.mlp.switch_mlp = _make_cached_switch(mx, nn, swiglu, cache, layer_id)
    model.load_weights(list(dense_weights.items()), strict=False)
    model.eval()
    mx.eval(model.parameters())
    tokenizer = load_tokenizer(model_path, eos_token_ids=config.get("eos_token_id"))
    return mx, stream_generate, model, tokenizer, cache


def run(args: argparse.Namespace) -> int:
    if args.batch_size != 1:
        raise ValueError("the first MLX backend supports only --batch-size 1")
    mx, stream_generate, model, tokenizer, cache = load_model_with_freetoken_cache(
        args.model, args.moe_cache_size, verbose=not args.quiet_cache
    )
    prompt = args.prompt
    if not args.raw_prompt and getattr(tokenizer, "chat_template", None):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=False,
        )
    started = time.perf_counter()
    generated = 0
    for response in stream_generate(model, tokenizer, prompt, max_tokens=args.max_tokens):
        print(response.text, end="", flush=True)
        generated = response.generation_tokens
    mx.synchronize()
    print()
    report = {
        "backend": "mlx",
        "model_type": SUPPORTED_MODEL_TYPE,
        "generated_tokens": generated,
        "elapsed_seconds": time.perf_counter() - started,
        "expert_cache": cache.stats(),
    }
    print(json.dumps(report, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ft generate")
    parser.add_argument("--backend", choices=("mlx",), required=True)
    parser.add_argument("--model", required=True, help="HF model id or local snapshot path")
    parser.add_argument("--prompt", default="Hello")
    parser.add_argument("--max-tokens", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--moe-cache-size", type=int, default=16)
    parser.add_argument("--quiet-cache", action="store_true")
    parser.add_argument(
        "--raw-prompt", action="store_true",
        help="do not apply the tokenizer chat template (lowest-memory smoke test)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_tokens < 1:
        raise ValueError("--max-tokens must be at least 1")
    return run(args)


__all__ = ["load_model_with_freetoken_cache", "main"]
