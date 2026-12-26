"""Private, single-layer MLX expert arm for the Qwen1.5-MoE replay kit.

This module deliberately contains no model loading or inference orchestration.  It
only adapts the current FreeToken MLX expert-bank/cache implementation to the
layer-0 replay checkpoint.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any


class MlxArm:
    """Materialize and run layer-0 BF16 experts without a second cache lookup."""

    def __init__(self, model: Path, index: dict[str, str], slots: int):
        if slots < 1:
            raise ValueError("slots must be at least 1")
        self.model = Path(model)
        self._closed = False

        import mlx.core as mx

        from freetoken.expert_banks import ExpertBanks
        from freetoken.mlx_backend import (
            _LayerExpertSource,
            _ShardPool,
            _linear,
            _make_materializer,
        )
        from freetoken.mlx_cache import MLXOffloadMoeCache

        self._mx = mx
        self._linear = _linear
        self._swiglu = self._load_swiglu()
        self._shards = _ShardPool(mx, capacity=1)

        rows = []
        for expert_id in range(60):
            projections = []
            for projection in ("up_proj", "gate_proj", "down_proj"):
                key = self._find_key(index, expert_id, projection)
                projections.append({"weight": (str(index[key]), key)})
            rows.append(tuple(projections))

        source = _LayerExpertSource(tuple(rows))
        banks = ExpertBanks("bf16", {"experts": (source,)})
        materialize = _make_materializer(mx, self._shards, eager=True)
        self._cache = MLXOffloadMoeCache(
            banks, num_experts=60, cache_size=slots, materialize=materialize,
            eviction_policy="lru",
        )

    def _load_swiglu(self):
        original = os.environ.get("ORIG")
        if not original:
            raise RuntimeError("ORIG must identify the pinned FreeToken environment")
        path = Path(original) / ".venv/lib/python3.12/site-packages/mlx_lm/models/activations.py"
        if not path.is_file():
            raise RuntimeError(f"pinned mlx_lm activations.py is missing: {path}")
        spec = importlib.util.spec_from_file_location(
            "_freetoken_replay_mlx_lm_activations", path,
        )
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load pinned mlx_lm activations.py: {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        try:
            return module.swiglu
        except AttributeError as exc:
            raise RuntimeError(f"pinned mlx_lm activations.py has no swiglu: {path}") from exc

    @staticmethod
    def _find_key(index: dict[str, str], expert_id: int, projection: str) -> str:
        # HF Qwen1.5-MoE safetensors use the first spelling.  The second is
        # accepted for converted checkpoints which retain the switch_mlp node.
        prefixes = (
            f"model.layers.0.mlp.experts.{expert_id}.{projection}.weight",
            f"model.layers.0.mlp.switch_mlp.experts.{expert_id}.{projection}.weight",
        )
        for key in prefixes:
            if key in index:
                return key
        raise KeyError(
            f"missing layer-0 expert tensor for expert={expert_id} "
            f"projection={projection}"
        )

    def ensure(self, ids: list[int], step: int) -> list[Any]:
        """Return cache handles in exactly the requested route order."""
        del step  # The shared cache is request-counted, not externally step-aware.
        if self._closed:
            raise RuntimeError("MLX arm is closed")
        return [self._cache.ensure_expert(0, int(expert_id)) for expert_id in ids]

    def projections(self, handle: Any) -> tuple[Any, Any, Any]:
        """Return materialized arrays in the replay contract's UP/GATE/DOWN order."""
        up, gate, down = handle
        return up["weight"], gate["weight"], down["weight"]

    def forward(self, x: Any, ids: Any, weights: Any, handles: list[Any]) -> Any:
        """Run already-materialized routed experts and reduce their weighted output."""
        if self._closed:
            raise RuntimeError("MLX arm is closed")
        if len(handles) != int(ids.shape[-1]):
            raise ValueError("handles must contain one entry per routed expert")

        output = None
        route_ids = ids.reshape(-1)
        for route, handle in enumerate(handles):
            up, gate, down = self.projections(handle)
            gate_y = self._linear(self._mx, x, {"weight": gate})
            up_y = self._linear(self._mx, x, {"weight": up})
            hidden = self._swiglu(gate_y, up_y)
            expert_y = self._linear(self._mx, hidden, {"weight": down})
            # Match FreeTokenMLXSwitchGLU's eager route mask/reduction.  The
            # handles are aligned to route positions, while the mask retains
            # the reference behavior for the [batch, top_k] route tensor.
            mask = (ids == route_ids[route])[..., None]
            routed_y = self._mx.where(mask, expert_y[..., None, :], 0)
            output = routed_y if output is None else output + routed_y
        if output is None:
            raise ValueError("handles must not be empty")
        scores = self._mx.reshape(weights, (weights.shape[0], weights.shape[-1], 1))
        return (output * scores).sum(axis=-2)

    def stats(self) -> dict[str, int]:
        stats = dict(self._cache.stats())
        stats.update({"opens": self._shards.opens, "shard_hits": self._shards.hits})
        return stats

    def close(self) -> None:
        if self._closed:
            return
        self._cache._slots.clear()
        self._cache._probation.clear()
        self._cache._protected.clear()
        self._shards.clear()
        self._closed = True


Arm = MlxArm


__all__ = ["Arm", "MlxArm"]
