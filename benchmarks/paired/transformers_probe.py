"""Check an unmerged, pinned Transformers change with synthetic BF16 data on CPU.

No model is fetched. The header-only path calls register(), never tensor reads.
The tiny path exercises from_pretrained(), the real byte reader and generate().
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from paired_protocol import EXPERT, HERE, SNAPSHOTS, digest, fileset, git, require, sha
from prepare_inputs import HEADERS, header
from summary import differences, mismatches

COMMIT = "3a11816051e8c708256e8690b5e8e96dad6fb68d"


def setup(source):
    require(sys.platform.startswith("linux"), "this probe is Linux CPU only")
    require(
        git(source, "rev-parse", "HEAD") == COMMIT
        and not git(source, "status", "--porcelain", "--", "src/transformers"),
        "wrong PR code",
    )
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        OMP_NUM_THREADS="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
    )
    sys.path.insert(0, str(source.resolve() / "src"))
    import torch
    import transformers
    from transformers.integrations import experts_offload as eo

    require(
        Path(transformers.__file__).resolve().parent
        == source.resolve() / "src/transformers"
        and Path(eo.__file__).resolve().parent
        == source.resolve() / "src/transformers/integrations",
        "wrong Transformers import",
    )
    require(torch.__version__ == "2.10.0+cpu", "use CPU-only PyTorch")
    torch.set_num_threads(1)
    return torch, eo


def public_layout(torch, eo, data, kind):
    model = SNAPSHOTS[kind]["model"]
    config = data / kind / "config.json"
    require(sha(config) == fileset(kind)["config.json"], "wrong config")
    cfg = json.loads(config.read_bytes())
    spec = SimpleNamespace(
        hidden_dim=cfg["hidden_size"],
        intermediate_dim=cfg["moe_intermediate_size"],
        num_experts=cfg["num_experts"],
    )
    arrays = {}
    for part, (offset, h) in zip(model["shards"], HEADERS[kind], strict=True):
        hdr = header(
            data / (kind + "-headers") / (part["file"] + ".json"),
            None,
            part,
            offset,
            h,
            offline=True,
        )
        for key, value in hdr.items():
            if ".experts." in key:
                arrays[key] = value
    # A shape-only facade. No artificial checkpoint payloads or disk-read claims.
    reader = SimpleNamespace(
        tensors=arrays, shape=lambda name: tuple(arrays[name]["shape"])
    )
    store = eo.ExpertStore(
        reader, 55 * EXPERT["bf16"], torch.device("cpu"), torch.bfloat16, io_threads=1
    )
    keys = set()
    for i in range(cfg["num_hidden_layers"]):
        key = "model.layers." + str(i) + ".mlp.experts"
        try:
            keys.update(store.register(key, spec))
        except ValueError as exc:
            require(
                kind == "q4" and "Missing or incompatible expert tensor" in str(exc),
                "unexpected registration failure",
            )
            return {
                "direct_float_registration": False,
                "tested": "incompatible packed Q4 shape",
            }
    require(
        kind == "bf16"
        and keys == set(arrays)
        and len(keys) == 4320
        and all(x["dtype"] == "BF16" for x in arrays.values()),
        "unexpected layout",
    )
    store.allocate(materialize=False)
    require(
        len(store.pools) == 1
        and store.num_slots == 55
        and store.pools[0].banks is None,
        "unexpected BF16 cache plan",
    )
    return {
        "direct_float_registration": True,
        "tested": "shape-only",
        "leaves": len(keys),
        "planned_slots": store.num_slots,
        "planned_expert_bytes": store.pools[0].slot_bytes,
    }


def fixture(torch, root):
    from safetensors.torch import save_file
    from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM

    torch.manual_seed(31)
    cfg = Qwen2MoeConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_hidden_layers=2,
        num_experts=12,
        num_experts_per_tok=4,
        norm_topk_prob=False,
        max_position_embeddings=512,
        rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0},
        eos_token_id=None,
        pad_token_id=0,
    )
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    original = Qwen2MoeForCausalLM(cfg).to(dtype=torch.bfloat16).eval()
    cfg.save_pretrained(root)
    config_path = root / "config.json"
    normalized = json.loads(config_path.read_bytes())
    # MLX-LM reads the older flat field, Transformers normalizes to a mapping.
    normalized["rope_theta"] = normalized["rope_parameters"]["rope_theta"]
    config_path.write_text(json.dumps(normalized))
    banks = [{}, {}]
    for name, tensor in original.state_dict().items():
        if ".mlp.experts." not in name:
            banks[0][name] = tensor.contiguous()
            continue
        prefix, part = name.rsplit(".", 1)
        names = ["gate_proj", "up_proj"] if part == "gate_up_proj" else ["down_proj"]
        require(part in ("gate_up_proj", "down_proj"), "unknown layout")
        for expert, row in enumerate(tensor):
            for proj, weights in zip(names, row.chunk(len(names), dim=0), strict=True):
                banks[expert % 2][f"{prefix}.{expert}.{proj}.weight"] = (
                    weights.clone().contiguous()
                )
    where = {}
    for idx, bank in enumerate(banks, 1):
        file = f"model-{idx:05}-of-00002.safetensors"
        save_file(bank, root / file, metadata={"format": "pt"})
        where.update(dict.fromkeys(bank, file))
    size = sum(x.numel() * x.element_size() for bank in banks for x in bank.values())
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": size}, "weight_map": where})
    )
    return original


def run_fixture(torch, root, mlx_python, kernel):
    from transformers import Qwen2MoeForCausalLM

    base = fixture(torch, root)
    budget = 8 * 3 * 128 * 128 * 2
    opts = {
        "cache_bytes": budget,
        "cache_policy": "lru",
        "io_threads": 0,
        "prefetch_depth": 0,
        "prefill_readahead_routes": 0,
        "experts_implementation": kernel,
        "mps_commit": False,
    }
    kwargs = {
        "local_files_only": True,
        "attn_implementation": "eager",
        "dtype": torch.bfloat16,
        "output_loading_info": True,
        "trust_remote_code": False,
    }
    resident, info = Qwen2MoeForCausalLM.from_pretrained(
        root, experts_implementation="eager", **kwargs
    )
    require(
        not info["missing_keys"] and not info["unexpected_keys"], "wrong resident load"
    )
    for k, a in base.state_dict().items():
        require(torch.equal(a, resident.state_dict()[k]), "resident tensors changed")
    offload, info = Qwen2MoeForCausalLM.from_pretrained(
        root,
        device_map={"": "cpu", "experts.*": "disk"},
        experts_offload=opts,
        **kwargs,
    )
    require(
        not info["missing_keys"] and not info["unexpected_keys"], "wrong streaming load"
    )
    store = offload.experts_offload_store
    require(
        store.pools[0].banks is None
        and all(
            l.mlp.experts.gate_up_proj is None and l.mlp.experts.down_proj is None
            for l in offload.model.layers
        ),
        "eager substitution",
    )
    prompt = torch.tensor([[1, 2, 3, 4, 5, 6, 7]])
    history = torch.tensor([list(range(1, 34))])

    @torch.no_grad()
    def observe(model):
        generation = model.generate(
            prompt,
            max_new_tokens=32,
            do_sample=False,
            pad_token_id=0,
            return_dict_in_generate=True,
            output_logits=True,
        )
        tokens = generation.sequences[0, 7:].tolist()
        steps = torch.cat(generation.logits, dim=0).float()
        require(steps.argmax(-1).tolist() == tokens, "different Torch score boundary")
        require(len(tokens) == 32, "incomplete decode")
        logits = model(history[:, :-1]).logits.float()
        require(torch.isfinite(logits).all().item(), "nonfinite logits")
        logp = logits.log_softmax(-1).gather(2, history[:, 1:, None]).flatten().tolist()
        return tokens, logits, logp, steps

    ref, test = observe(resident), observe(offload)
    stats = store.stats()
    require(
        stats["read_calls"] > 0
        and stats["read_bytes"] > 0
        and stats["evictions"] > 0
        and stats["slots"] == 8
        and stats["peak_cache_bytes"] <= budget,
        "ineffective offload",
    )
    pairs = {}
    if mlx_python:
        # Isolate MLX from the experimental Torch environment. Share the exact
        # same temporary checkpoint with the actual FreeToken CLI generation.
        cmd = [str(mlx_python), "-B", str(HERE / "bf16_fixture.py"), str(root)]
        other = json.loads(subprocess.check_output(cmd, timeout=180))
        require(
            other["weights"]
            == digest([sha(f) for f in sorted(root.glob("*.safetensors"))]),
            "different synthetic checkpoints",
        )
        logits = torch.tensor(other["logits"])
        require(
            logits.shape == ref[1].shape and torch.isfinite(logits).all().item(),
            "incomplete CPU cross-check",
        )
        for label, result in (("torch_resident", ref), ("torch_offloaded", test)):
            first = mismatches(result[0], other["greedy"])["first_one_based"]
            detail = None
            if first is not None:
                pos = first - 1
                ids = [result[0][pos], other["greedy"][pos]]
                detail = {
                    "one_based": first,
                    "ids_torch_then_ft": ids,
                    "torch_logits": result[3][pos, ids].tolist(),
                    "ft_logits": [other["greedy_logits"][pos][j] for j in ids],
                    "ft_sampler_logp": [other["greedy_logprob"][pos][j] for j in ids],
                }
            pairs[label + "_vs_ft_mlx_cpu"] = {
                "first_branch": detail,
                "greedy": mismatches(result[0], other["greedy"]),
                "forced_top1": mismatches(
                    result[1].argmax(-1)[0].tolist(), logits.argmax(-1)[0].tolist()
                ),
                "forced_logp": differences(result[2], other["logprobs"]),
                "full_logits_max_abs": (result[1] - logits).abs().max().item(),
            }
    return {
        **pairs,
        "kernel": kernel,
        "prefetch": False,
        "dtype": "bfloat16",
        "layers": 2,
        "experts": 12,
        "routed": 4,
        "shards": 2,
        "cache_byte_limit": budget,
        "store_counters": stats,
        "greedy": mismatches(ref[0], test[0]),
        "forced_top1": mismatches(
            ref[1].argmax(-1)[0].tolist(), test[1].argmax(-1)[0].tolist()
        ),
        "forced_logp": differences(ref[2], test[2]),
        "full_logits_max_abs": (ref[1] - test[1]).abs().max().item(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument(
        "--mlx-python", type=Path, help="optional separate MLX CPU Python interpreter"
    )
    p.add_argument(
        "--kernel", choices=("grouped_mm", "batched_mm"), default="batched_mm"
    )
    args = p.parse_args()
    torch, eo = setup(args.source)
    result = {
        "scope": "unmerged PR, synthetic BF16 Linux CPU only",
        "source": COMMIT,
        "headers": {k: public_layout(torch, eo, args.data, k) for k in ("bf16", "q4")},
    }
    with tempfile.TemporaryDirectory() as root:
        result["fixture"] = run_fixture(torch, Path(root), args.mlx_python, args.kernel)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
