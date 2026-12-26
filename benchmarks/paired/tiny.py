"""CPU-only synthetic fixture. No real weights or hardware benchmark output."""

from __future__ import annotations

import json
from pathlib import Path


def build(root: Path, q4=True, *, dense_q4=False, tokenizer_dir=None):
    if dense_q4 and not q4:
        raise ValueError("dense Q4 fixture requires Q4 routed experts")
    import mlx.core as mx
    from mlx import nn
    from mlx.utils import tree_flatten
    from mlx_lm.models.qwen2_moe import Model, ModelArgs

    cfg = {
        "model_type": "qwen2_moe",
        "hidden_size": 128,
        "intermediate_size": 256,
        "moe_intermediate_size": 128,
        "shared_expert_intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_experts": 60 if dense_q4 else 12,
        "num_experts_per_tok": 4,
        "norm_topk_prob": False,
        "rms_norm_eps": 1e-6,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "vocab_size": 256,
        "eos_token_id": 255,
    }
    if tokenizer_dir is not None:
        # Keep random, tiny weights but cover the true ID space and template.
        from paired_protocol import fileset, require, sha

        require(dense_q4, "public tokenizer fixture is Q4 only")
        cfg.update(vocab_size=151936, eos_token_id=151643, bos_token_id=151643)
        for name, expected in fileset("q4").items():
            if name in ("config.json", "model.safetensors.index.json") or name.endswith(
                ".safetensors"
            ):
                continue
            src = tokenizer_dir / name
            require(sha(src) == expected, "wrong tokenizer assets")
            with (root / name).open("xb") as f:
                f.write(src.read_bytes())
    mx.random.seed(31)
    model = Model(ModelArgs.from_dict(cfg))
    model.set_dtype(mx.float16 if q4 else mx.bfloat16)
    if q4:
        cfg["quantization"] = {"group_size": 64, "bits": 4}
        nn.quantize(
            model,
            group_size=64,
            bits=4,
            class_predicate=lambda name, m: (
                (dense_q4 and isinstance(m, nn.Linear))
                or (".switch_mlp." in name and name.endswith("_proj"))
            ),
        )
    shards = [{}, {}]
    for key, val in tree_flatten(model.parameters()):
        if ".switch_mlp." in key:
            for j in range(cfg["num_experts"]):
                leaf = key.replace(".switch_mlp.", f".experts.{j}.")
                shards[j % 2][leaf] = val[j]
        else:
            shards[0][key] = val
    mapping = {}
    for i, weights in enumerate(shards, 1):
        file = f"model-{i:05}-of-00002.safetensors"
        mx.save_safetensors(str(root / file), weights, metadata={"format": "mlx"})
        mapping.update({k: file for k in weights})
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": mapping})
    )
    (root / "config.json").write_text(json.dumps(cfg))
    if tokenizer_dir is None:
        write_tokenizer(root)
    return cfg


def write_tokenizer(root):
    from tokenizers import Tokenizer, models, pre_tokenizers

    if any(root.glob("tokenizer*.json")):
        raise FileExistsError("refusing to overwrite tokenizer")
    tokenizer = Tokenizer(
        models.WordLevel({str(i): i for i in range(256)}, unk_token="0")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(root / "tokenizer.json"))
    (root / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "eos_token": "255",
                "unk_token": "0",
                "model_max_length": 512,
            }
        )
    )


def cpu_platform():
    """Stub only the local platform check. Production imports still run."""
    import sys
    from types import SimpleNamespace
    from unittest.mock import patch

    import mlx.core as mx
    from freetoken import mlx_backend

    if not sys.platform.startswith("linux") or mx.default_device().type != mx.cpu:
        raise RuntimeError("synthetic test requires Linux with MLX CPU")
    platform = SimpleNamespace(system=lambda: "Darwin", machine=lambda: "arm64")
    return patch.object(mlx_backend, "platform", platform)
