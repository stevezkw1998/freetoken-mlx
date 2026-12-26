"""Secondary, repacked-layout control. The native CLI paths are out of scope."""

from __future__ import annotations

import contextlib
import importlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from paired_protocol import check_source, git
from tiny import build


def get_component(source):
    """Import the unmodified storage/compute modules without the multimodal server."""
    check_source("vlm", source)
    files = (
        "moe_offload.py",
        "models/switch_layers.py",
        "models/activations.py",
        "models/linear.py",
        "models/quantized.py",
        "quant_utils.py",
        "quantization/one_bit.py",
    )
    for name in files:
        rel = "mlx_vlm/" + name
        if git(source, "hash-object", rel) != git(source, "rev-parse", f"HEAD:{rel}"):
            raise ValueError("changed MLX-VLM implementation")
    # Empty package paths only. No mocked storage, math, model or policy.
    for part in ("", ".models", ".quantization"):
        key = "checked_vlm" + part
        package = sys.modules[key] = ModuleType(key)
        package.__path__ = [str(source / "mlx_vlm" / part.lstrip("."))]
    return importlib.import_module("checked_vlm.moe_offload")


@unittest.skipUnless(
    os.getenv("FT_PAIRED_CPU") == "1" and os.getenv("FT_TEST_VLM"),
    "needs CPU environment and pinned MLX-VLM",
)
class RepackTest(unittest.TestCase):
    def test_q4_repack_and_forward(self):
        import mlx.core as mx
        from mlx_lm import load
        from workloads import decode

        self.assertEqual(mx.default_device().type, mx.cpu)
        with tempfile.TemporaryDirectory() as root, patch.dict(sys.modules):
            vlm = get_component(Path(os.environ["FT_TEST_VLM"]).resolve())
            source, dest = Path(root) / "original", Path(root) / "repacked"
            source.mkdir()
            build(source)
            with contextlib.redirect_stdout(io.StringIO()):
                vlm.repack(str(source), str(dest))
            mapping = json.loads(
                (source / "model.safetensors.index.json").read_bytes()
            )["weight_map"]
            shards = {
                name: mx.load(str(source / name)) for name in set(mapping.values())
            }
            names = vlm.plan(mapping)["experts"]
            checked = 0
            for layer, leaves in names.items():
                path = next((dest / "experts").glob(f"layer_*{layer}.safetensors"))
                arrays = mx.load(str(path))
                for key, name, mode in leaves:
                    self.assertIsNone(mode)
                    self.assertTrue(
                        mx.array_equal(arrays[key], shards[mapping[name]][name]).item()
                    )
                    checked += 1
            self.assertEqual(checked, 216)
            ref, _ = load(str(source))
            model, _ = load(str(source), lazy=True)
            # Same MLX-LM trunk; only the routed projections use the repacked files.
            budget = 8 * 27648
            store = vlm.patch_model(model, str(dest), expert_cache_gb=budget / 1e9)
            self.assertEqual(store.swapped, 2)
            mx.eval(model.parameters())
            ids = [1, 2, 3, 4, 5, 6, 7]
            x = mx.array([ids])
            self.assertEqual(mx.max(mx.abs(ref(x) - model(x))).item(), 0)
            for targets in (None, list(range(32))):
                a, b = (decode(m, ids, targets) for m in (ref, model))
                for key in ("token_ids", "top1_ids", "chosen_logprobs"):
                    self.assertEqual(a[key], b[key])
            stats = store.stats()
            self.assertEqual(stats["budget_bytes"], budget)
            self.assertEqual(stats["resident_bytes"], budget)
            self.assertGreater(stats["evictions"], 0)
            self.assertGreater(stats["metadata_reloads"], 0)
