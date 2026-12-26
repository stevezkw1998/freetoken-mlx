"""Optional llama-bench CPU CLI smoke test, never a cross-engine speed score."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

from paired_protocol import check_source, git, positive, require


def tiny_gguf(path):
    import gguf
    import numpy as np

    rng = np.random.default_rng(42)
    writer = gguf.GGUFWriter(str(path), arch="qwen2moe")
    writer.add_name("synthetic Qwen2MoE fixture")
    writer.add_vocab_size(256)
    writer.add_tokenizer_model("no_vocab")
    writer.add_context_length(512)
    writer.add_embedding_length(128)
    writer.add_head_count(4)
    writer.add_head_count_kv(4)
    writer.add_rope_dimension_count(32)
    writer.add_layer_norm_rms_eps(1e-6)
    writer.add_block_count(2)
    writer.add_feed_forward_length(256)
    writer.add_expert_feed_forward_length(128)
    writer.add_expert_shared_feed_forward_length(256)
    writer.add_expert_count(12)
    writer.add_expert_used_count(4)
    writer.add_expert_weights_norm(False)

    def weight(name, *shape):
        value = np.ones(shape) if "norm" in name else rng.normal(0, 0.02, size=shape)
        writer.add_tensor(name + ".weight", value.astype(np.float32))

    weight("token_embd", 256, 128)
    weight("output", 256, 128)
    weight("output_norm", 128)
    for layer in range(2):
        pre = f"blk.{layer}."
        for name in ("attn_norm", "ffn_norm", "ffn_gate_inp_shexp"):
            weight(pre + name, 128)
        for name in ("attn_q", "attn_k", "attn_v"):
            weight(pre + name, 128, 128)
            writer.add_tensor(pre + name + ".bias", np.zeros(128, dtype=np.float32))
        weight(pre + "attn_output", 128, 128)
        weight(pre + "ffn_gate_inp", 12, 128)
        for proj in ("gate", "up", "down"):
            weight(pre + f"ffn_{proj}_exps", 12, 128, 128)
            dims = (128, 256) if proj == "down" else (256, 128)
            weight(pre + f"ffn_{proj}_shexp", *dims)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def audit(rows):
    require(
        len(rows) == 2
        and {(r["n_prompt"], r["n_gen"]) for r in rows} == {(32, 0), (0, 32)},
        "wrong prompt-processing or generation shape",
    )
    for r in rows:
        require(
            r["n_gpu_layers"] == 0 and r["n_threads"] == 1 and r["n_depth"] == 0,
            "unexpected CPU fixture placement",
        )
        require(
            len(r["samples_ns"]) == len(r["samples_ts"]) == 2, "missing timing sample"
        )
        for ns, tps in zip(r["samples_ns"], r["samples_ts"], strict=True):
            require(
                positive(ns)
                and positive(tps)
                and math.isclose(tps, 32e9 / ns, rel_tol=1e-5),
                "llama-bench timing format changed",
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--binary", required=True, type=Path)
    args = p.parse_args()
    require(
        sys.platform.startswith("linux"),
        "the synthetic smoke test is for Linux CPU only",
    )
    pin = check_source("gguf", args.source)
    require(
        not git(args.source, "status", "--porcelain", "--", "gguf-py/gguf"),
        "modified GGUF writer",
    )
    sys.path.insert(0, str(args.source.resolve() / "gguf-py"))
    with tempfile.TemporaryDirectory() as root:
        file = Path(root) / "test.gguf"
        tiny_gguf(file)
        output = subprocess.check_output(
            [
                str(args.binary),
                "-m",
                str(file),
                "-ngl",
                "0",
                "-t",
                "1",
                "-r",
                "2",
                "-p",
                "32",
                "-n",
                "32",
                "-b",
                "32",
                "-ub",
                "32",
                "-o",
                "json",
            ],
            timeout=90,
        )
        rows = json.loads(output)
        audit(rows)
        require(
            all(
                len(row["build_commit"]) >= 8 and pin.startswith(row["build_commit"])
                for row in rows
            ),
            "llama-bench does not advertise the required source revision",
        )
        print(
            json.dumps(
                {
                    "scope": "synthetic Linux CPU transport only",
                    "source": pin,
                    "binary_commit": rows[0].get("build_commit"),
                    "format": "GGUF",
                    "shapes": ["pp32", "tg32"],
                    "repetitions": 2,
                    "gpu_layers": 0,
                    "samples_verified": 4,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
