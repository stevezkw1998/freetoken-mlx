from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Callable, Generic, Hashable, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    loads: int = 0
    evictions: int = 0


class ExpertLRU(Generic[K, V]):
    """Small observable LRU. A failed load never changes cache state."""

    def __init__(self, capacity: int, loader: Callable[[K], V]):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self.loader = loader
        self._items: OrderedDict[K, V] = OrderedDict()
        self.stats = CacheStats()

    def get(self, key: K) -> V:
        if key in self._items:
            self.stats.hits += 1
            self._items.move_to_end(key)
            return self._items[key]
        value = self.loader(key)
        self.stats.misses += 1
        self.stats.loads += 1
        if len(self._items) == self.capacity:
            self._items.popitem(last=False)
            self.stats.evictions += 1
        self._items[key] = value
        return value

    def snapshot(self) -> dict:
        return {**asdict(self.stats), "resident": len(self._items), "capacity": self.capacity}

