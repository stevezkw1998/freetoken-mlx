"""Map the original numbered Qwen expert leaves to StreamLX's pool interface.

The unmodified, pinned checkout supplies the pool, eviction, I/O, forward pass
and layer wrappers. No checkpoint conversion or monkeypatch survives loading.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch


@dataclass(frozen=True)
class ExpertRows:
    rows: tuple
    shape: tuple
    row_stride: int
    name: str
    dtype: str

    def expert_range(self, index):
        if not 0 <= index < len(self.rows):
            raise IndexError("expert outside the layer")
        loc = self.rows[index]
        return loc.path, loc.abs_start, self.row_stride


def index_rows(index, cfg, *, header_sizes=None):
    """A virtual [experts, out, packed_in] view. Rows can cross shards."""
    if (
        cfg.get("model_type") != "qwen2_moe"
        or cfg.get("quantization") != {"group_size": 64, "bits": 4}
        or cfg.get("freetoken_expert_quantization")
        or index._switch
    ):
        raise ValueError("expected numbered global affine Q4 experts")
    layers, experts = cfg["num_hidden_layers"], cfg["num_experts"]
    hidden, inner = cfg["hidden_size"], cfg["moe_intermediate_size"]
    if hidden % 64 or inner % 64:
        raise ValueError("incomplete affine groups")
    expected = set()
    for layer in range(layers):
        triple = {}
        for projection in ("up_proj", "gate_proj", "down_proj"):
            out, inn = (hidden, inner) if projection == "down_proj" else (inner, hidden)
            parts = {}
            for part in ("weight", "scales", "biases"):
                weight = part == "weight"
                shape = (out, inn // (8 if weight else 64))
                dtype = "U32" if weight else "F16"
                stride = out * shape[1] * (4 if weight else 2)
                rows = []
                for expert in range(experts):
                    name = (
                        f"model.layers.{layer}.mlp.experts.{expert}.{projection}.{part}"
                    )
                    loc = index.tensors.get(name)
                    if loc is None or loc.shape != shape or loc.dtype != dtype:
                        raise ValueError(f"bad expert tensor {name}")
                    end = (
                        Path(loc.path).stat().st_size
                        if header_sizes is None
                        else header_sizes[Path(loc.path).name]
                    )
                    if loc.abs_start < 8 or loc.abs_start + stride > end:
                        raise ValueError("expert tensor out of bounds")
                    rows.append(loc)
                    expected.add(name)
                parts[part] = ExpertRows(
                    tuple(rows), (experts, *shape), stride, rows[0].name, dtype
                )
            triple[projection] = parts
        index._switch[f"layers.{layer}"] = triple
    if expected != {key for key in index.tensors if ".experts." in key}:
        raise ValueError("unexpected expert tensor")
    return index


def load_stream(model_dir, cfg, budget):
    """Invoke upstream load_streaming_model, keeping the exact original files."""
    from streamlx import integrate
    from streamlx.stindex import SafetensorsIndex

    size = 3 * cfg["hidden_size"] * cfg["moe_intermediate_size"] * 9 // 16
    layers = cfg["num_hidden_layers"]
    slots, spare = divmod(budget, size * layers)
    if spare or not cfg["num_experts_per_tok"] <= slots < cfg["num_experts"]:
        raise ValueError("budget must hold top-k through E-1 whole experts per layer")

    class NumberedPool(integrate.StreamingSwitchMLP):
        def _fill_requests(self, pairs, target):
            # Upstream assumes consecutive expert IDs are physically adjacent.
            # They need not share a file here. The upstream preadv planner can
            # still coalesce *actual* neighbouring byte ranges after this step.
            requests = []
            for pair in pairs:
                requests.extend(super()._fill_requests([pair], target))
            return requests

    def make_index(path):
        return index_rows(SafetensorsIndex(path), cfg)

    with (
        patch.object(integrate, "SafetensorsIndex", make_index),
        patch.object(integrate, "StreamingSwitchMLP", NumberedPool),
    ):
        model, tokenizer, pools, reader = integrate.load_streaming_model(
            str(model_dir),
            budget,
            k=cfg["num_experts_per_tok"],
            trust_remote_code=False,
        )
    if (
        set(pools) != set(range(layers))
        or integrate.pool_bytes(pools) != budget
        or any(p.n_slots != slots or p.expert_bytes != size for p in pools.values())
    ):
        reader.close()
        raise ValueError("StreamLX did not wrap every layer at the requested budget")
    return model, tokenizer, pools, reader
