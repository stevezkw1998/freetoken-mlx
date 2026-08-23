"""Torch-free MLX implementation of FreeToken's expert-bank slot cache."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Callable

from freetoken.expert_banks import ExpertBanks


class MLXOffloadMoeCache:
    """Unified cross-layer LRU cache for evaluated MLX expert weights.

    This is the Apple-Silicon counterpart of ``moe.offload_cache.OffloadMoeCache``:
    the cache is shared across layers, admits only routed expert rows from registered
    banks, and exposes hit/miss/eviction counters. Unified memory replaces the CUDA
    pinned-host/PCIe copy operation; ``materialize`` is the backend-specific transfer.
    """

    def __init__(self, banks: ExpertBanks, num_experts: int, cache_size: int,
                 materialize: Callable[[Any, int], Any], *,
                 log: Callable[[str], None] | None = None) -> None:
        if cache_size < 1:
            raise ValueError("MLX expert cache size must be at least 1")
        sources = banks.sources.get("experts", ())
        if not sources or num_experts < 1:
            raise ValueError("MLX expert banks must contain layers and experts")
        self.banks = banks
        self.num_layers = len(sources)
        self.num_experts = num_experts
        self.cache_size = cache_size
        self._materialize = materialize
        self._log = log
        self._slots: OrderedDict[tuple[int, int], Any] = OrderedDict()
        self.hits = self.misses = self.loads = self.evictions = 0

    def ensure_expert(self, layer_id: int, expert_id: int) -> Any:
        if not 0 <= layer_id < self.num_layers:
            raise IndexError(f"layer id {layer_id} outside expert bank")
        if not 0 <= expert_id < self.num_experts:
            raise IndexError(f"expert id {expert_id} outside expert bank")
        key = (layer_id, expert_id)
        if key in self._slots:
            self.hits += 1
            value = self._slots.pop(key)
            self._slots[key] = value
            self._emit("hit", key)
            return value

        # Materialize before mutating the LRU so a failed bank load is atomic.
        value = self._materialize(self.banks.sources["experts"][layer_id], expert_id)
        self.misses += 1
        self.loads += 1
        if len(self._slots) == self.cache_size:
            evicted, _ = self._slots.popitem(last=False)
            self.evictions += 1
            self._emit("evict", evicted)
        self._slots[key] = value
        self._emit("miss", key)
        return value

    def _emit(self, event: str, key: tuple[int, int]) -> None:
        if self._log is not None:
            self._log(f"expert_cache event={event} layer={key[0]} expert={key[1]}")

    def resize(self, cache_size: int) -> None:
        """Shrink the resident set immediately; growth only changes admission capacity."""
        if cache_size < 1:
            raise ValueError("MLX expert cache size must be at least 1")
        while len(self._slots) > cache_size:
            evicted, _ = self._slots.popitem(last=False)
            self.evictions += 1
            self._emit("evict", evicted)
        self.cache_size = cache_size

    def stats(self) -> dict[str, int]:
        return {"hits": self.hits, "misses": self.misses, "loads": self.loads,
                "evictions": self.evictions, "resident": len(self._slots),
                "capacity": self.cache_size}


__all__ = ["MLXOffloadMoeCache"]
