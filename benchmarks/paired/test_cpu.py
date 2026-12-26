"""Opt-in real MLX CPU integration. No real checkpoint, Mac or timing claims."""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import tempfile
from pathlib import Path
from unittest import TestCase, skipUnless
from unittest.mock import patch

from paired_protocol import check_source, plan
from tiny import build, cpu_platform


@skipUnless(
    os.getenv("FT_PAIRED_CPU") == "1",
    "opt in with the isolated MLX CPU test environment",
)
class CPUIntegration(TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
        import mlx.core as mx

        if mx.default_device().type != mx.cpu:
            raise RuntimeError("requires the CPU-only test environment")
        cls.metal = Path(os.environ["FT_TEST_METAL"]).resolve()
        cls.stream = Path(os.environ["FT_TEST_STREAM"]).resolve()
        check_source("metal", cls.metal)
        check_source("streamlx", cls.stream)
        cls.rapid = Path(os.environ["FT_TEST_RAPID"]).resolve()
        check_source("rapid", cls.rapid)
        cls.mx = mx

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        self.cfg = build(self.path)
        self.spec = plan(48, "q4", "streamlx", "pilot")
        self.spec.update(layers=2, slots=8, cache_bytes=8 * 27648)
        from freetoken import mlx_backend

        self.enterContext(cpu_platform())
        self.enterContext(
            patch.object(
                mlx_backend, "_memory_pressure_available", return_value=30 << 30
            )
        )
        self.enterContext(
            patch.object(
                self.mx,
                "device_info",
                return_value={
                    "memory_size": 48 << 30,
                    "max_recommended_working_set_size": 36 << 30,
                },
            )
        )

    def test_replay_greedy_logprobs_and_scores(self):
        from engines import snapshot_cache, with_model
        from mlx_lm import load
        from quality import score_arc, score_windows
        from workloads import apple, decode

        mx = self.mx
        ref, _ = load(str(self.path))
        ids = [1, 2, 3, 4, 5, 6, 7]
        expected = ref(mx.array([ids]))
        mx.eval(expected)
        windows = [list(range(1, 34)), list(range(38, 71))]
        examples = [("1 2 3 4 5", ["6 7", "8", "9 10 11 12 13", "14"], 1)]
        reference = None
        for arm in ("stock", "resident", "ft", "metal", "streamlx"):
            with self.subTest(arm=arm):

                def observe(model, tok, cache, arm=arm):
                    logits = model(mx.array([ids]))
                    self.assertEqual(mx.max(mx.abs(logits - expected)).item(), 0)
                    greedy = decode(model, ids)
                    forced = decode(model, ids, targets=list(range(32)))
                    self.assertNotEqual(forced["top1_ids"], forced["token_ids"])
                    quality = score_windows(model, windows)
                    arc = score_arc(model, tok, examples)
                    with contextlib.redirect_stdout(io.StringIO()):
                        warm, timed = apple(model, tok, self.cfg, 32, 32, lambda: dict)
                    self.assertEqual(warm["token_ids"], timed["token_ids"])
                    stats = snapshot_cache(mx, arm, cache, self.spec)
                    if stats:
                        self.assertEqual(
                            stats["retained_bytes"], self.spec["cache_bytes"]
                        )
                        self.assertGreater(stats["misses"], 0)
                    return (
                        greedy["token_ids"],
                        forced["top1_ids"],
                        forced["chosen_logprobs"],
                        quality,
                        arc,
                        warm["token_ids"],
                    )

                path = self.metal if arm == "metal" else self.stream
                events = []
                result = with_model(
                    mx,
                    self.spec,
                    {"arm": arm, "key": "en"},
                    self.path,
                    path,
                    observe,
                    lambda name, events=events, **kw: events.append(name),
                )
                self.assertIn("loaded", events)
                if arm == "stock":
                    reference = result
                else:
                    self.assertEqual(result, reference)
        self.assertIsNotNone(reference)
        self.assertEqual(len(reference[0]), 32)
        self.assertEqual(reference[3]["positions"], 64)
        self.assertTrue(math.isfinite(reference[3]["ppl"]))

    def test_original_quantization_pattern(self):
        """A second fixture uses the public Q4 head, gate, attention and shared layout."""
        from engines import snapshot_cache, with_model
        from mlx_lm import load

        mx = self.mx
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            cfg = build(path, dense_q4=True)
            self.assertEqual(cfg["num_experts"], 60)
            ref, _ = load(root)
            self.assertEqual(ref.model.embed_tokens.weight.dtype, mx.float16)
            trunk = ref.model.layers[0]
            for layer in (
                ref.lm_head,
                trunk.mlp.gate,
                trunk.mlp.shared_expert.gate_proj,
                trunk.mlp.shared_expert_gate,
                trunk.self_attn.q_proj,
            ):
                self.assertEqual(layer.weight.dtype, mx.uint32)
                self.assertEqual(layer.scales.dtype, mx.float16)
            prompt = mx.array([[1, 2, 3, 4, 5, 6, 7]])
            expected = ref(prompt)
            mx.eval(expected)
            for arm, source in (
                ("stock", None),
                ("ft", None),
                ("resident", None),
                ("metal", self.metal),
                ("streamlx", self.stream),
                ("rapid", self.rapid),
            ):
                with self.subTest(arm=arm):

                    def capture(model, tok, cache, arm=arm):
                        out = model(prompt)
                        mx.eval(out)
                        stats = snapshot_cache(mx, arm, cache, self.spec)
                        if stats:
                            self.assertEqual(
                                stats["retained_bytes"], self.spec["cache_bytes"]
                            )
                            from review import check_cache

                            check_cache(stats, self.spec, arm)
                            if arm == "streamlx":
                                self.assertEqual(stats["misses"], 0)
                                self.assertGreater(stats["sweep_experts"], 0)
                            else:
                                self.assertGreater(stats["misses"], 0)
                        self.assertTrue(mx.all(mx.isfinite(out)).item())
                        self.assertTrue(
                            mx.array_equal(
                                mx.argmax(out, -1), mx.argmax(expected, -1)
                            ).item()
                        )
                        return mx.max(mx.abs(out - expected)).item()

                    delta = with_model(
                        mx,
                        self.spec,
                        {"arm": arm, "key": "en"},
                        path,
                        source,
                        capture,
                        lambda *_, **kw: None,
                    )
                    if arm == "rapid":
                        # This path has an independent four-term sequential reduction.
                        self.assertLess(delta, 0.01)
                    else:
                        self.assertEqual(delta, 0)

    def test_rapid_shared_loader(self):
        from engines import snapshot_cache, with_model

        mx = self.mx
        spec = dict(self.spec, baseline="rapid")
        events = []

        def observe(model, tok, cache):
            logits = model(mx.array([[1, 2, 3, 4, 5, 6, 7]]))
            mx.eval(logits)
            self.assertEqual(logits.shape, (1, 7, 256))
            return snapshot_cache(mx, "rapid", cache, spec)

        stats = with_model(
            mx,
            spec,
            {"arm": "rapid", "key": "en"},
            self.path,
            self.rapid,
            observe,
            lambda name, **kw: events.append(name),
        )
        self.assertIn("loaded", events)
        self.assertEqual(stats["retained_bytes"], spec["cache_bytes"])
        self.assertGreater(stats["misses"], spec["slots"])

    def test_rapid_direct_fetch_and_reduction(self):
        from rapid_probe import probe

        with tempfile.TemporaryDirectory() as root:
            stats = probe(Path(root), self.rapid)
        self.assertEqual(stats["leaves"], 216)
        self.assertEqual(stats["cache"]["retained_bytes"], 8 * 27648)
        for key in ("stock_vs_rapid", "sequential_vs_rapid"):
            for metric in ("greedy", "forced_top1", "apple"):
                self.assertEqual(stats[key][metric]["disagreements"], 0)
        # Stock performs a vector reduction. Compare all values against an
        # independent resident control that accumulates the four terms in order.
        self.assertEqual(stats["sequential_vs_rapid"]["logits_max_abs"], 0)
        self.assertEqual(
            stats["sequential_vs_rapid"]["forced_logp"]["maximum_absolute"], 0
        )
        self.assertGreater(stats["stock_vs_rapid"]["logits_max_abs"], 0)
        self.assertGreater(
            stats["stock_vs_rapid"]["forced_logp"]["maximum_absolute"], 0
        )

    def test_unmodified_generate_entrypoint(self):
        from importlib import import_module

        from engines import cli_args
        from freetoken import cli

        generate = import_module("mlx_lm.generate")
        # 0.31.3 checks mx.metal.is_available() itself. Newer versions
        # infer a wired limit from the CPU fixture's synthetic device_info.
        if hasattr(generate, "maybe_set_recommended_wired_limit"):
            self.enterContext(
                patch.object(
                    generate, "maybe_set_recommended_wired_limit", return_value=None
                )
            )
        for mode in ("auto", "offload"):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(
                    cli.main(cli_args(self.spec, self.path, mode, "1 2 3 4")), 0
                )
            report = json.loads(buf.getvalue().splitlines()[-1])
            self.assertEqual(report["generated_tokens"], 32)
            self.assertEqual(
                report["residency"]["selected"], "resident" if mode == "auto" else mode
            )
            if mode == "offload":
                self.assertEqual(report["expert_cache"]["capacity"], 8)
                self.assertGreater(report["expert_cache"]["evictions"], 0)

    def test_bf16_bytes_only(self):
        # MLX CPU GatherMM cannot execute BF16. Exercise storage and decoding only.
        from component import metal_functions
        from mlx_lm import load

        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            build(path, q4=False)
            model, _ = load(root, lazy=True)
            offload, find = metal_functions(self.metal)
            stacks = find(model, path)
            self.assertEqual(len(stacks), 6)
            store = offload(model, stacks, 8 * 3 * 128 * 128 * 2)
            try:
                for name, stack in stacks.items():
                    for j, row in enumerate(store.fetch(stack, list(range(12)))()):
                        key = name.replace(".switch_mlp.", f".experts.{j}.") + ".weight"
                        file = stack.byte_ranges_in_file(j)[0].path
                        expected = self.mx.load(str(file))[key]
                        self.assertTrue(
                            self.mx.array_equal(expected, row["weight"]).item()
                        )
                        self.assertEqual(row["weight"].dtype, self.mx.bfloat16)
            finally:
                store.close()

    def test_bad_index(self):
        import sys

        from stream_adapter import index_rows

        sys.path.insert(0, str(self.stream))
        from streamlx.stindex import SafetensorsIndex

        raw = SafetensorsIndex(str(self.path))
        with self.assertRaises(KeyError):
            raw.switch_triples(0)
        raw.tensors.pop("model.layers.1.mlp.experts.3.up_proj.scales")
        with self.assertRaisesRegex(ValueError, "bad expert tensor"):
            index_rows(raw, self.cfg)
