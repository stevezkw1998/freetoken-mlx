"""Guarded layer-0 routing evidence extractor.

Tests import this module without MLX.  The expensive backend is deliberately
late-bound in ``extract`` so the central guarded runner can provide the pinned
MLX-LM environment and local snapshot.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct


PROMPTS = {
    "en": "The small router follows a clear path through the quiet model today, while each token records a stable expert decision for this careful replay and comparison. The same sentence is repeated with different ordinary words so tokenization is comfortably long, deterministic, and useful for inspecting every position in the first layer without involving any expert feed forward computation.",
    "zh": "小路由器今天沿着安静模型中的清晰路径前进，每个词元都记录稳定的专家选择，方便这次谨慎的重放与比较。请保持语义连贯并继续说明过程，同时重复更多描述，让输入足够长，覆盖第一层中连续的三十二个位置，并且只检查路由、注意力和归一化输入，不执行专家网络。",
    "code": "def route_token(value):\n    result = value + 1\n    # Keep this tiny function deterministic while the router records every expert choice.\n    return result\n\nvalues = list(range(16))\noutputs = []\nfor item in values:\n    outputs.append(route_token(item))\nfor item, output in zip(values, outputs):\n    print(item, output)\n\n# Repeat a few straightforward statements to make the fixed prompt long enough.\nsummary = {\"count\": len(outputs), \"first\": outputs[0], \"last\": outputs[-1]}\nprint(summary)\n",
}
TOKENS = 32


def _header(path: Path) -> dict:
    with path.open("rb") as stream:
        raw = stream.read(8)
        if len(raw) != 8:
            raise ValueError(f"truncated safetensors header: {path.name}")
        size = struct.unpack("<Q", raw)[0]
        if size > 256 * 1024 * 1024:
            raise ValueError("unreasonable safetensors header")
        return json.loads(stream.read(size))


def inspect_snapshot(model: Path) -> dict:
    """Read only config/index/header metadata; never maps tensor payloads."""
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    architecture = config.get("architectures", [])
    if "Qwen2MoeForCausalLM" not in architecture and "Qwen2MoeForConditionalGeneration" not in architecture:
        raise ValueError("snapshot is not Qwen2-MoE")
    index_path = model / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        shards = sorted({model / name for name in index.get("weight_map", {}).values()})
    else:
        shards = sorted(model.glob("model-*.safetensors"))
    if len(shards) != 8 or not all(path.is_file() for path in shards):
        raise ValueError("expected eight local safetensor shards")
    keys = set()
    for shard in shards:
        keys.update(_header(shard))
    required = {
        "model.embed_tokens.weight", "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_attention_layernorm.weight",
    }
    if not required & keys:
        raise ValueError("layer-0 Qwen weights not found")
    return {"architecture": architecture, "model_type": config.get("model_type"),
            "shards": [path.name for path in shards], "tensor_count": len(keys)}


def _backend_extract(model: Path, prompts: dict[str, list[int]]) -> dict:
    """Run the pinned layer-0 backend supplied by the guarded environment.

    The backend is intentionally imported here, never at module import time.
    It must return route IDs/weights and post-attention-normal input vectors;
    experts and shared FFN are not part of this extraction.
    """
    try:
        import mlx.core as mx  # type: ignore
    except ImportError as exc:
        raise RuntimeError("pinned MLX-LM backend is required for guarded extraction") from exc
    import numpy as np  # type: ignore
    mx.set_memory_limit(768 << 20)
    mx.set_cache_limit(32 << 20)
    index = {}
    for shard in sorted(model.glob("model-*.safetensors")):
        with shard.open("rb") as stream:
            size = struct.unpack("<Q", stream.read(8))[0]
            for key, value in json.loads(stream.read(size)).items():
                if key != "__metadata__":
                    index[key] = (shard, size, value)

    def tensor(key, rows=None):
        shard, header_size, info = index[key]
        shape = tuple(info["shape"])
        if info["dtype"] != "BF16":
            raise ValueError(f"{key} is not BF16")
        lo, hi = info["data_offsets"]
        fd = os.open(shard, os.O_RDONLY)
        try:
            if rows is None:
                raw = os.pread(fd, hi - lo, 8 + header_size + lo)
                out_shape = shape
            else:
                if len(shape) != 2:
                    raise ValueError(f"{key} is not a matrix")
                stride = shape[1] * 2
                chunks = [os.pread(fd, stride, 8 + header_size + lo + int(row) * stride) for row in rows]
                raw = b"".join(chunks)
                out_shape = (len(rows), shape[1])
        finally:
            os.close(fd)
        bits = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        return mx.array(bits.view(np.float32).reshape(out_shape)).astype(mx.bfloat16)

    def linear(x, name, bias=False):
        y = x @ tensor(f"model.layers.0.{name}.weight").T
        if bias:
            y = y + tensor(f"model.layers.0.{name}.bias")
        return y

    traces = {}
    for name, ids in prompts.items():
        x = tensor("model.embed_tokens.weight", ids)[None, :, :]
        h = mx.fast.rms_norm(x, tensor("model.layers.0.input_layernorm.weight"), 1e-6)
        _, length, hidden = h.shape
        heads = 16
        head_dim = hidden // heads
        q, k, v = [linear(h, f"self_attn.{part}_proj", True).reshape(1, length, heads, head_dim).transpose(0, 2, 1, 3)
                   for part in ("q", "k", "v")]
        q = mx.fast.rope(q, head_dim, traditional=False, base=1e6, scale=1, offset=0)
        k = mx.fast.rope(k, head_dim, traditional=False, base=1e6, scale=1, offset=0)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=head_dim ** -0.5, mask="causal")
        attn = linear(attn.transpose(0, 2, 1, 3).reshape(1, length, hidden), "self_attn.o_proj")
        post = mx.fast.rms_norm(x + attn, tensor("model.layers.0.post_attention_layernorm.weight"), 1e-6)
        logits = linear(post, "mlp.gate")
        weights = mx.softmax(logits, axis=-1, precise=True)
        route_ids = mx.argpartition(-weights, kth=3, axis=-1)[..., :4]
        route_weights = mx.take_along_axis(weights, route_ids, axis=-1)
        mx.eval(route_ids, route_weights, post)
        float_bits = np.asarray(post.astype(mx.float32)).view(np.uint32)
        bits = (float_bits >> 16).astype(np.uint16)[0].tolist()
        traces[name] = {"ids": np.asarray(route_ids)[0].astype(int).tolist(),
                        "weights": np.asarray(route_weights.astype(mx.float32))[0].astype(float).tolist(),
                        "input_bits": bits}
    return traces


def extract(model: Path, out: Path) -> dict:
    """Extract three 32-token traces and write JSON plus BF16 hidden-state bits."""
    metadata = inspect_snapshot(model)
    try:
        from tokenizers import Tokenizer  # type: ignore
    except ImportError as exc:
        raise RuntimeError("tokenizers is required in the guarded environment") from exc
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    tokenizer_sha256 = hashlib.sha256((model / "tokenizer.json").read_bytes()).hexdigest()
    prompts = {}
    for name, text in PROMPTS.items():
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if len(ids) < TOKENS:
            raise ValueError(f"{name} prompt tokenized to fewer than {TOKENS} IDs")
        prompts[name] = ids[:TOKENS]
    evidence = _backend_extract(model, prompts)
    if set(evidence) != set(PROMPTS):
        raise RuntimeError("backend omitted a prompt trace")
    out.mkdir(parents=True, exist_ok=True)
    payload = {"schema": 1, "method": "qwen2_moe.layer0.router_top4_post_attn_norm_input",
               "provenance": {"model": model.name, "weights": "local safetensors",
                              "tokenizer_sha256": tokenizer_sha256,
                              "weight_files": sorted(path.name for path in model.glob("model-*.safetensors")),
                              "experts": False, "shared_ffn": False, "embedding_access": "pread_rows"},
               "snapshot": metadata, "prompts": PROMPTS, "prompt_ids": prompts,
               "traces": evidence}
    (out / "routes.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    extract(args.model, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
