"""Shared offline protocol for the M4 pilot. No MLX import in the supervisor."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROMPTS = json.loads((HERE / "prompts.json").read_text(encoding="utf-8"))
MODELS = {
    "bf16": ("Qwen/Qwen1.5-MoE-A2.7B", "1a758c50ecb6350748b9ce0a99d2352fd9fc11c9", 8),
    "q4": ("mlx-community/Qwen1.5-MoE-A2.7B-4bit", "11aaad5b454a361ae33f19fb47b72bc74b3c3b55", 2),
}
SETTINGS = {
    "tokens": 32, "seed": 42, "memory_gib": 10, "allocator_mib": 256,
    "headroom_gib": 2, "expert_mib": 256, "kv_size": 512, "prefill": 2048,
    "batch": 1, "sampler": "greedy argmax", "eos": "ignore and count",
    "serialization": "raw UTF-8, add_special_tokens=False",
    "timeout_s": 180, "profile": "performance",
}


def snapshot_path(group: str) -> Path:
    from huggingface_hub.constants import HF_HUB_CACHE

    repo, revision, _ = MODELS[group]
    return Path(HF_HUB_CACHE) / ("models--" + repo.replace("/", "--")) / "snapshots" / revision


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def manifest(group: str) -> dict:
    """Read only local metadata, small tokenizer files and safetensors headers."""
    from freetoken.mlx_backend import _checkpoint_storage

    repo, revision, count = MODELS[group]
    path = snapshot_path(group)
    config = json.loads((path / "config.json").read_bytes())
    shards = sorted(path.glob("model*.safetensors"))
    if len(shards) != count or any(not f.is_file() for f in shards):
        raise ValueError("incomplete snapshot")
    quant = config.get("quantization")
    if config["model_type"] != "qwen2_moe" or quant != (
        {"bits": 4, "group_size": 64} if group == "q4" else None
    ):
        raise ValueError("unexpected checkpoint")
    size, dense = _checkpoint_storage(path)
    return {
        "repo": repo, "revision": revision, "checkpoint_bytes": size,
        "dense_bytes": dense, "quantization": quant, "config_dtype": config["torch_dtype"],
        "experts": config["num_experts"] * config["num_hidden_layers"],
        "files_sha256": {
            f.name: sha256(f.read_bytes()) for f in sorted(path.iterdir())
            if f.suffix in {".txt", ".json"} and f.is_file()
        },
        "shards": [
            {"file": f.name, "bytes": f.stat().st_size,
             "hf_blob_id": f.resolve().name if f.is_symlink() and
             len(f.resolve().name) == 64 and all(c in "0123456789abcdef" for c in f.resolve().name)
             else None}
            for f in shards
        ],
    }
