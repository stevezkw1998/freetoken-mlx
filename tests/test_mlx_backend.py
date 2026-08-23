from __future__ import annotations

import unittest

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.activations import swiglu

from freetoken.mlx_backend import _make_cached_switch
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
        actual = switch(x, indices)
        expected = mx.stack(
            (swiglu(x, x), swiglu(2 * x, 2 * x)), axis=-2
        )
        self.assertEqual(actual.shape, (1, 1, 2, 2))
        np.testing.assert_allclose(np.array(actual), np.array(expected), rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
