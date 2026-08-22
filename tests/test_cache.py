import unittest

from freetoken_mlx.cache import ExpertLRU


class ExpertLRUTest(unittest.TestCase):
    def test_hit_and_eviction_order(self):
        loaded = []
        cache = ExpertLRU(2, lambda key: loaded.append(key) or f"expert-{key}")
        self.assertEqual(cache.get(1), "expert-1")
        cache.get(2)
        cache.get(1)  # refresh 1, so 2 is LRU
        cache.get(3)
        cache.get(2)
        self.assertEqual(loaded, [1, 2, 3, 2])
        self.assertEqual(cache.snapshot(), {"hits": 1, "misses": 4, "loads": 4, "evictions": 2, "resident": 2, "capacity": 2})

    def test_failed_load_does_not_mutate(self):
        cache = ExpertLRU(1, lambda key: (_ for _ in ()).throw(OSError("disk")))
        with self.assertRaises(OSError):
            cache.get(7)
        self.assertEqual(cache.snapshot()["resident"], 0)
        self.assertEqual(cache.snapshot()["misses"], 0)

    def test_capacity_validation(self):
        with self.assertRaises(ValueError):
            ExpertLRU(0, lambda key: key)


if __name__ == "__main__":
    unittest.main()

