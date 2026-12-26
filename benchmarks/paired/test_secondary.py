"""Falsifiable smoke test for the separate mlx-moe-offload repacker.

The pinned command and MLX-LM version fail together. An isolated component
comparison does not make that command a functioning or cache-matched baseline.
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from paired_protocol import check_source
from tiny import build


@unittest.skipUnless(
    os.getenv("FT_PAIRED_CPU") == "1" and os.getenv("FT_TEST_HUCK"),
    "needs CPU environment and pinned mlx-moe-offload",
)
class SecondaryRepack(unittest.TestCase):
    def test_pinned_cli_and_reference_retention(self):
        import mlx.core as mx
        from mlx_lm import load
        from workloads import decode

        self.assertEqual(mx.default_device().type, mx.cpu)
        source = Path(os.environ["FT_TEST_HUCK"]).resolve()
        check_source("huck", source)
        self.enterContext(patch.object(sys, "path", [str(source), *sys.path]))
        from mlx_moe_offload import patch_model, repack, run

        self.assertEqual(
            Path(run.__file__).resolve().parent, source / "mlx_moe_offload"
        )
        with (
            tempfile.TemporaryDirectory() as root,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            src, dst = Path(root) / "original", Path(root) / "repacked"
            src.mkdir()
            build(src)
            repack.repack(str(src), str(dst))
            self.assertTrue((dst / "resident-0001.safetensors").is_file())
            self.assertEqual(list(dst.glob("model*.safetensors")), [])
            argv = ["run", "--offload", str(dst), "--max-tokens", "1"]
            # Keep this probe bounded even though the CLI never reaches generation.
            with (
                patch.object(sys, "argv", argv + ["--cache-limit-gb", "0.032"]),
                self.assertRaisesRegex(FileNotFoundError, "No safetensors found"),
            ):
                run.main()

            ref, _ = load(str(src))
            model, _ = load(str(src), lazy=True)
            store = patch_model(model, str(dst), lru_experts=1)
            self.assertEqual(store.swapped, 2)
            mx.eval(model.parameters())
            first = store.get(0, 0)[0][0]
            mx.eval(first)
            store.get(0, 1)
            self.assertNotIn((0, 0), store._lru)
            self.assertIs(first, store._maps[0]["e0.gate_proj.weight"])
            ids = [1, 2, 3, 4, 5, 6, 7]
            x = mx.array([ids])
            self.assertEqual(mx.max(mx.abs(ref(x) - model(x))).item(), 0)
            for targets in (None, list(range(32))):
                a, b = (decode(m, ids, targets) for m in (ref, model))
                for key in ("token_ids", "top1_ids", "chosen_logprobs"):
                    self.assertEqual(a[key], b[key])
            self.assertGreater(store.stats()["misses"], 0)
