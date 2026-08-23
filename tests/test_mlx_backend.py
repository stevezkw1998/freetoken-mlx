from __future__ import annotations

import unittest

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.activations import swiglu

from freetoken.mlx_backend import (
    _LayerExpertSource,
    _ShardPool,
    _make_cached_switch,
    _make_materializer,
)
from freetoken.expert_banks import ExpertBanks
from freetoken.mlx_cache import MLXOffloadMoeCache


class MLXExpertComputeTest(unittest.TestCase):
    def test_switch_returns_one_output_per_route(self):
        identity = {"weight": mx.eye(2)}
        doubled = {"weight": 2 * mx.eye(2)}
        rows = (((identity, identity, identity), (doubled, doubled, identity)),)
        cache = MLXOffloadMoeCache(
            ExpertBanks("bf16", {"experts": rows}),
            2, 2, lambda source, expert: source[expert]
        )
        switch = _make_cached_switch(mx, nn, swiglu, cache, 0, 1 << 60)
        x = mx.array([[[1.0, 2.0]]])
        indices = mx.array([[[0, 1]]])
        actual = switch(x, indices, overlap=x)
        expected = mx.stack(
            (swiglu(x, x), swiglu(2 * x, 2 * x)), axis=-2
        )
        self.assertEqual(actual.shape, (1, 1, 2, 2))
        np.testing.assert_allclose(np.array(actual), np.array(expected), rtol=1e-5)


class ShardPoolTest(unittest.TestCase):
    def test_selected_array_is_removed_from_retained_mapping(self):
        first = object()
        second = object()

        class FakeMX:
            calls = 0

            @classmethod
            def load(cls, path):
                cls.calls += 1
                return {"first": first, "second": second}

        pool = _ShardPool(FakeMX, capacity=1)
        self.assertIs(pool.take("shard", "first"), first)
        self.assertNotIn("first", pool._mappings["shard"])
        self.assertIs(pool.take("shard", "second"), second)
        self.assertEqual((pool.opens, pool.hits, FakeMX.calls), (1, 1, 1))

        # A consumed key requires a fresh parse instead of being kept alive by
        # the shard pool after the expert cache releases it.
        self.assertIs(pool.take("shard", "first"), first)
        self.assertEqual((pool.opens, FakeMX.calls), (2, 2))

    def test_lazy_materializer_defers_array_evaluation(self):
        class Array:
            pass

        class FakeMX:
            array = Array
            eval_calls = 0

            @staticmethod
            def load(path):
                return {"up": Array(), "gate": Array(), "down": Array()}

            @classmethod
            def eval(cls, *arrays):
                cls.eval_calls += 1

        refs = (
            {"weight": ("shard", "up")},
            {"weight": ("shard", "gate")},
            {"weight": ("shard", "down")},
        )
        source = _LayerExpertSource((refs,))
        pool = _ShardPool(FakeMX, capacity=0)

        _make_materializer(FakeMX, pool, eager=False)(source, 0)
        self.assertEqual(FakeMX.eval_calls, 0)
        _make_materializer(FakeMX, pool, eager=True)(source, 0)
        self.assertEqual(FakeMX.eval_calls, 1)


if __name__ == "__main__":
    unittest.main()
