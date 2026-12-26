"""Small native ftmetal arm for one unquantized Qwen MoE layer.

The checkpoint index is deliberately accepted separately: this keeps the replay harness from
having to discover or load any non-expert tensors.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlx.core as mx

from ftmetal.layers.quantization.moe import ExpertSchemes, MoEConfig, moe_method
from ftmetal.models.loader import FuseRule, WeightRules
from ftmetal.models.qwen3_5_moe.weight import mlx_layout
from ftmetal.moe.offload_cache import OffloadMoeCache
from ftmetal.moe.slot_pools import plan_slot_layout
from ftmetal.moe.source import ExpertSource


_EXPERT_PREFIX = "model.layers.0.mlp.experts."


class Arm:
    """Native BF16 ExpertSource/OffloadMoeCache for layer 0 (60 experts, top-4)."""

    def __init__(self, model: Path, index: dict[str, str], slots: int) -> None:
        self.model = Path(model)
        self._closed = False

        # Load only the 180 layer-0 expert tensors, and retain MLX's lazy mappings.
        selected: dict[str, mx.array] = {}
        for file in sorted({str(Path(path)) for name, path in index.items() if name.startswith(_EXPERT_PREFIX)}):
            loaded = mx.load(file)
            selected.update(
                (name, tensor)
                for name, tensor in loaded.items()
                if name.startswith(_EXPERT_PREFIX)
            )
        state, expert_bytes = mlx_layout(selected)

        rules = WeightRules(
            renames=(("language_model.model.", "model."),),
            segments=(("switch_mlp", "experts"),),
            fuses=(FuseRule("gate_up_proj", ("gate_proj", "up_proj")),),
            expert_segment="experts",
        )
        self.source = ExpertSource(str(self.model), rules, state, expert_bytes)
        cfg = MoEConfig(
            num_experts=60,
            top_k=4,
            hidden=2048,
            intermediate=1408,
            schemes=ExpertSchemes.uniform(None),
            activation="silu",
            dtype=mx.bfloat16,
            strategy="offload",
        )
        self.method = moe_method(cfg)
        layout = {role: spec for role, spec in self.method.layout().items() if not spec.resident}
        slot_layout = plan_slot_layout(
            slots,
            [layout],
            60,
            4,
            grouping="per-layer",
            counts=None,
            prefill_overlap=False,
            buffer_placement="overlay",
        )
        self.cache = OffloadMoeCache(
            slot_layout=slot_layout,
            source=self.source,
            prefill_overlap=False,
            prefill_overlap_min_tokens=128,
            victim_cache_bytes=0,
            pairs=None,
            split_lookup=False,
            cache_policy="lru",
            run_coordinator=True,
        )

    def ensure(self, ids: list[int], step: int) -> list[int]:
        return self.cache.ensure_experts(0, ids, step)

    def forward(self, x: mx.array, ids: mx.array, weights: mx.array, handles: list[int]) -> mx.array:
        slots = mx.array(handles, dtype=mx.int32).reshape(ids.shape)
        return self.method.apply_slots(self.cache.layer_banks(0), x, weights, ids, slots)

    def projections(self, handle: int) -> tuple[mx.array, mx.array, mx.array]:
        banks = self.cache.layer_banks(0)
        gate_up = banks["gate_up_proj.weight"][handle]
        gate, up = mx.split(gate_up, 2, axis=0)
        return up, gate, banks["down_proj.weight"][handle]

    def stats(self) -> dict[str, Any]:
        stats = self.cache.stats()
        return {
            "hits": list(stats.hits),
            "misses": list(stats.misses),
            "lookup_hits": list(stats.lookup_hits),
            "requests": list(stats.requests),
            "bytes_read": list(stats.bytes_read),
            "read_wait_ns": list(stats.read_wait_ns),
            "experts_read": list(stats.experts_read),
            "capacity": self.cache.slot_layout.num_slots,
            "physical_bank_bytes": self.cache.nbytes,
        }

    def close(self) -> None:
        if not self._closed:
            self.cache.shutdown()
            self._closed = True

