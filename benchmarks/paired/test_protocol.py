"""Pure-Python negative tests. All fabricated counters stay in temporary fixtures."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import run_paired as runner
import safety
from paired_protocol import (
    EXPERT,
    GIB,
    HERE,
    M4,
    SNAPSHOTS,
    digest,
    expected_packages,
    plan,
    schedule,
)
from review import APPLE, ARC, WIKI, arc_reference, check_quality, inspect
from summary import review


class BudgetRoundTrip(unittest.TestCase):
    def test_rapid_uses_the_exact_decimal_gb_budget(self):
        from engines import rapid_budget_gb

        for slots in (55, 96, 192):
            budget = slots * EXPERT["q4"]
            self.assertEqual(int(rapid_budget_gb(budget) * 1e9), budget)


def dummy_sample():
    return {
        "pressure": 1,
        "free_pct": 80,
        "thermal": 0,
        "swap_used_mib": 0,
        "used_bytes": 8 * GIB,
        "available_bytes": 36 * GIB,
        "low_power": False,
        "ac_power": True,
    }


def dummy_host(_):
    return {
        "chip": "Apple M TEST ONLY",
        "memory_bytes": 48 * GIB,
        "macos": "15.0",
        "build": "TEST",
        "python": "3.12.0",
        "arch": "arm64",
        "metal_packages": safety.MAC_PACKAGES,
    }


def dummy_versions(phase):
    versions, pins = expected_packages(phase)
    return versions | pins


def fixture(spec, job, divergent=False):
    from workloads import token_record

    key, arm = job["key"], job["arm"]
    offloaded = arm in ("ft", "metal", "streamlx", "rapid")
    cache = None
    if offloaded:
        cache = {
            "unit": {
                "ft": "expert",
                "rapid": "expert",
                "streamlx": "layer_pool",
                "metal": "projection",
            }[arm],
            "policy": "lru",
            "hits": 5,
            "misses": 11,
            "cap_bytes": spec["cache_bytes"],
            "retained_bytes": spec["cache_bytes"],
            "sweep_experts": 0,
            "sweep_resident": 0,
            "preadv_requested_bytes": 5,
            "preadv_calls": 1,
        }
        cache["capacity"] = cache["resident"] = spec["slots"] * (
            3 if arm == "metal" else 1
        )

    process = {
        "phys_footprint_bytes": 20,
        "lifetime_peak_rss_bytes": 50,
        "lifetime_peak_footprint_bytes": 30,
        "diskio_bytesread": 10,
    }
    c = {
        "mlx_peak_bytes": 43,
        "mlx_active_bytes": 42,
        "mlx_cache_bytes": 1,
        "before": process,
        "after": process,
        "disk_read_bytes": 0,
        "expert_cache": cache,
        "elapsed_ns": 40000,
    }
    if spec["phase"].startswith("silicon"):
        from paired_protocol import CHAT_CASES
        from silicon import NAMES

        _, length, limit, hashed = CHAT_CASES[key]
        row = {
            "input_sha256": hashed,
            "prompt_length": length,
            "backend": NAMES[arm],
            "completion_tokens": limit,
            "content_chunks": limit - 1,
            "finish_reason": "length",
            "output_sha256": "e" * 64,
            "content_sha256": "a" * 64,
            "ttft_s": 1e-6,
            "total_s": 2e-6,
            "decode_tps": (limit - 1) * 1e6,
        }
    elif spec["phase"].startswith("apple"):
        shape = spec["workload"]
        n = shape["generated"]
        row = dict(
            token_record(
                [0] * shape["prompt"], list(range(n)), list(range(1, n + 1)), n
            ),
            upstream_prompt_tps=1,
            upstream_generation_tps=1,
        )
        row["input_sha256"] = APPLE[shape["prompt"]]
    else:
        prompt = SNAPSHOTS["q4"]["prompts"][key]["prompt_ids"]
        if spec["phase"] == "replay":
            name = "02-q4-offload-en" if key == "en" else f"q4-offload-{key}"
            historical = json.loads((M4 / "raw" / (name + ".json")).read_bytes())
            ids = next(
                e["token_ids"]
                for e in historical["trial"]["events"]
                if e["event"] == "done"
            )
        else:
            ids = list(range(32))
        if divergent:
            ids[7] = 444
        row = dict(
            token_record(prompt, ids, list(range(1, 33)), 32),
            chosen_logprobs=[-1.0] * 32,
            top1_ids=ids.copy(),
        )
    row["counters"] = c
    rows = [deepcopy(row) for _ in range(spec["workload"]["repeats"])]
    events = [
        {
            "event": "begin",
            "spec_sha256": digest(spec),
            "job": job,
            "process": process,
            "device": "metal",
            "recommended_bytes": 45 * GIB,
        },
        {"event": "loaded", "load_ns": 1, "peak_mlx_bytes": 1},
    ]
    if arm == "ft":
        events.append(
            {
                "event": "ft_config",
                "overlap": True,
                "grouped_gemv": False,
                "eval_interval": 8,
            }
        )
    events.append({"event": "complete", "samples": rows, "process": process})
    for e in events:
        e["stream"] = "stdout"
    trial = {
        "events": events,
        "returncode": 0,
        "stop_reason": None,
        "oom_evidence": None,
        "sampled_peak_rss_bytes": 44,
        "peak_footprint_bytes": 30,
        "sampling": {"supported": True},
        "before": dummy_sample(),
        "after": dummy_sample(),
    }
    pages = {"resident_pages": 3, "total_pages": 6, "page_size": 16384, "fraction": 0.5}
    return {
        "admission": [dummy_sample() for _ in range(safety.NORMAL_COUNT)],
        "reason": None,
        "phase": spec["phase"],
        "job": job,
        "probes": [dummy_sample() for _ in range(3)],
        "trial": trial,
        "pages_before": pages,
        "pages_after": pages,
    }


class ProtocolTests(unittest.TestCase):
    def test_tiers_and_unsupported_cases(self):
        for item in [
            (16, "q4", "rapid", "pilot"),
            (64, "bf16", "rapid", "pilot"),
            (16, "q4", "stock", "pilot"),
            (16, "q4", "resident", "pilot"),
            (16, "q4", "metal", "apple"),
            (48, "bf16", "metal", "pilot"),
            (48, "q4", "stock", "apple-long"),
            (64, "bf16", "streamlx", "pilot"),
            (64, "bf16", "stock", "replay"),
            (64, "bf16", "stock", "apple"),
            (48, "q4", "stock", "pilot", 55, "bad_policy"),
            (64, "bf16", "stock", "pilot", 55, "slru"),
            (16, "q4", "streamlx", "pilot", 55),
            (8, "q4", "metal", "pilot"),
            (16, "q4", "metal", "pilot", 192),
            (16, "q4", "metal", "silicon"),
            (256, "bf16", "stock", "silicon"),
        ]:
            with self.subTest(item=item), self.assertRaises(ValueError):
                plan(*item)
        self.assertEqual(
            plan(16, "q4", "metal", "pilot")["cache_bytes"], 55 * EXPERT["q4"]
        )
        self.assertEqual(
            plan(64, "bf16", "stock", "quality")["cache_bytes"], 55 * EXPERT["bf16"]
        )
        self.assertEqual(
            plan(256, "q4", "streamlx", "replay")["cache_bytes"], 96 * EXPERT["q4"]
        )

    def test_sweep_only_is_separate_from_normal_cache_misses(self):
        from review import check_cache

        spec = plan(48, "q4", "streamlx", "quality")
        cache = {
            "unit": "layer_pool",
            "policy": "lru",
            "capacity": 96,
            "resident": 96,
            "hits": 0,
            "misses": 0,
            "cap_bytes": spec["cache_bytes"],
            "retained_bytes": spec["cache_bytes"],
            "preadv_requested_bytes": spec["cache_bytes"],
            "preadv_calls": 1,
            "sweep_experts": 96,
            "sweep_resident": 0,
        }
        check_cache(cache, spec, "streamlx")
        for field in ("sweep_experts", "preadv_calls", "preadv_requested_bytes"):
            with self.assertRaisesRegex(ValueError, "no StreamLX read activity"):
                check_cache(dict(cache, **{field: 0}), spec, "streamlx")

    def test_order_and_aggregate(self):
        for phase in ("replay", "apple", "apple-long", "silicon-panel"):
            for baseline in ("metal", "streamlx", "rapid", "stock", "resident"):
                spec = plan(64, "q4", baseline, phase, 192)
                names = list(dict.fromkeys(job["key"] for job in spec["jobs"]))
                for key in names:
                    order = [r["arm"] for r in spec["jobs"] if r["key"] == key]
                    self.assertEqual(order[::2].count("ft"), 2)
                    self.assertEqual(order[1::2].count("ft"), 2)
                records = [fixture(stage, job) for stage, job in schedule(spec)]
                self.assertEqual(review(spec, records[:-1], 0)["summaries"], {})
                result = review(spec, records, 0)
                self.assertTrue(result["complete"])
                for key in names:
                    for state in ("fresh_process", "repeat_new_kv"):
                        s = result["summaries"][key][state]
                        self.assertEqual(s["n"], 4)
                        self.assertIsNone(
                            s["metrics"]["request_disk_read_bytes"][
                                "paired_ft_over_baseline"
                            ]
                        )

    def test_panel_refuses_matched_inter_round_drift(self):
        plan_data = plan(48, "q4", "stock", "silicon-panel")
        self.assertEqual(plan_data["total_workers"], 38)
        order = schedule(plan_data)
        records = [fixture(stage, job) for stage, job in order[:16]]
        for record in records[-2:]:
            for row in record["trial"]["events"][-1]["samples"]:
                row["output_sha256"] = "c" * 64
        result = review(plan_data, records, 0)
        self.assertEqual(result["status"], "output_divergence")
        self.assertFalse(result["checks"][-1]["stable_across_rounds"])
        self.assertFalse(result["summaries"])

    def test_divergent_pilot_prevents_speed_comparison(self):
        spec = plan(48, "q4", "stock", "apple")
        first, second = schedule(spec)[:2]
        records = [fixture(*first), fixture(*second, divergent=True)]
        result = review(spec, records, 0)
        self.assertEqual(result["status"], "output_divergence")
        self.assertEqual(
            result["checks"][0]["samples"][0]["output"]["first_one_based"], 8
        )
        self.assertFalse(result["summaries"])
        with self.assertRaisesRegex(ValueError, "continued"):
            review(spec, records + [fixture(*schedule(spec)[2])], 0)

    def test_reject_damaged_successes(self):
        spec = plan(48, "q4", "metal", "replay")
        job = spec["jobs"][0]
        for key in (
            "offsets_ns",
            "chosen_logprobs",
            "top1_ids",
            "token_ids",
            "input_sha256",
            "decode_tps",
            "ttft_s",
            "capacity",
            "disk_read_bytes",
            "thermal",
            "swap",
            "oom",
            "mlx_peak_bytes",
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                rec = fixture(spec, job)
                trial = rec["trial"]
                row = trial["events"][-1]["samples"][0]
                if key == "capacity":
                    row["counters"]["expert_cache"]["capacity"] += 1
                elif key == "disk_read_bytes":
                    row["counters"][key] += 1
                elif key == "mlx_peak_bytes":
                    row["counters"][key] = spec["mlx_limit_gib"] * GIB + 1
                elif key == "oom":
                    trial["oom_evidence"] = "metal out of memory"
                elif key == "thermal":
                    rec["probes"][1]["thermal"] = 1
                elif key == "swap":
                    rec["probes"][1]["swap_used_mib"] = 256
                elif key in ("decode_tps", "ttft_s"):
                    row[key] *= 2
                elif key == "input_sha256":
                    row[key] = "0" * 64
                elif key == "chosen_logprobs":
                    row[key][0] = float("nan")
                elif key == "token_ids":
                    row[key][0] += 1
                else:
                    row[key].pop()
                inspect(rec, spec, job, 0)

    def test_probes_and_admission(self):
        spec = plan(48, "q4", "stock", "pilot")
        self.assertIsNone(safety.unsafe(dummy_sample(), spec, 0, True))
        for k, x in (
            ("ac_power", False),
            ("free_pct", 54),
            ("pressure", 2),
            ("thermal", 1),
            ("low_power", True),
            ("swap_used_mib", 64),
            ("available_bytes", 19 * GIB),
            ("available_bytes", None),
        ):
            with (
                self.subTest(key=k),
                patch.object(
                    safety, "sample", return_value=dict(dummy_sample(), **{k: x})
                ),
                patch.object(safety.monitor, "run_guarded") as run,
            ):
                self.assertTrue(safety.supervise([], spec, 0)["reason"])
                run.assert_not_called()

    def test_guard_stops_at_first_warning(self):
        spec = plan(48, "q4", "metal", "pilot")
        probes = [dummy_sample()] * 8 + [
            dict(dummy_sample(), pressure=2),
            dummy_sample(),
        ]
        with (
            patch.object(safety, "sample", side_effect=probes),
            patch.object(safety.time, "sleep"),
        ):
            result = safety.supervise(
                [sys.executable, "-c", "import time; time.sleep(5)"], spec, 0
            )
        self.assertEqual(result["reason"], "pressure")
        self.assertEqual(result["probes"][1]["pressure"], 2)
        self.assertNotEqual(result["trial"]["returncode"], 0)

    def test_refusal_record_and_corruption(self):
        spec = plan(48, "q4", "stock", "pilot")
        before = dict(dummy_sample(), thermal=1)
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            record = {
                "status": "thermal",
                "complete": False,
                "attempted": 0,
                "before_hash": before,
                "not_attempted": 6,
                "plan": spec,
                "machine": dummy_host(None),
            }
            runner.write(folder / "refusal.json", record)
            self.assertEqual(runner.verify(folder, None), record)
            runner.write(folder / "attempt-000.json", {})
            with self.assertRaisesRegex(ValueError, "conflicting refusal"):
                runner.verify(folder, None)

    def test_hash_gate_and_redaction(self):
        from paired_protocol import ProtocolError, sha

        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "example"
            file.write_bytes(b"abc")
            calls = []
            self.assertEqual(sha(file), sha(file, lambda: calls.append(True)))
            self.assertEqual(calls, [True])
        self.assertEqual(runner.sanitized(ProtocolError("pressure")), "pressure")
        self.assertEqual(runner.sanitized(OSError("secret path")), "OSError")

    def test_linux_cannot_run(self):
        if sys.platform == "darwin":
            self.skipTest("Linux negative test only")
        with tempfile.TemporaryDirectory() as d:
            cmd = [
                sys.executable,
                "-B",
                str(HERE / "run_paired.py"),
                "run",
                "--ram-gib",
                "48",
                "--baseline",
                "stock",
                "--model",
                d,
                "--out",
                d + "/none",
            ]
            p = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(p.returncode, 2)
            self.assertIn("independent Apple Silicon", p.stderr)
            self.assertFalse((Path(d) / "none").exists())

    def test_guarded_cli_roundtrip_and_edit(self):
        # All process/environment data are intentionally inert fixture values.
        for k, handler in {
            "host": dummy_host,
            "packages": dummy_versions,
            "sample": dummy_sample,
            "verify_files": lambda *a, **kw: {},
            "residency": lambda *a: {},
            "exclusive": contextlib.nullcontext,
        }.items():
            self.enterContext(patch.object(runner, k, handler))
        self.enterContext(patch.object(runner.time, "sleep"))

        def worker(args, spec, job, *rest):
            return fixture(spec, job)

        self.enterContext(patch.object(runner, "attempt", worker))
        with (
            tempfile.TemporaryDirectory() as d,
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            out = Path(d) / "fixture"
            args = ["--out", str(out)]
            cmd = ["run", "--ram-gib", "48", "--baseline", "stock", "--model", d, *args]
            self.assertEqual(runner.main(cmd), 0)
            self.assertEqual(runner.main(["verify", *args]), 0)
            self.assertEqual(runner.main(cmd), 2)
            f = out / "attempt-000.json"
            row = json.loads(f.read_bytes())
            row["job"]["arm"] = "resident"
            f.write_text(json.dumps(row))
            self.assertEqual(runner.main(["verify", *args]), 2)

    def test_wiki_nll(self):
        import math

        case = {
            "input_sha256": WIKI,
            "positions": 512,
            "top1_ids": [0] * 512,
            "top_two_margins": [0.2] * 512,
            "target_logprobs": [-1.0] * 512,
            "nll": 1,
            "ppl": math.e,
        }
        check_quality(case, "wiki", None)
        with self.assertRaises(ValueError):
            check_quality(dict(case, ppl=1.99), "wiki", None)

    @unittest.skipUnless(os.getenv("FT_TEST_DATA"), "requires local ARC input")
    def test_arc_scoring(self):
        data = Path(os.environ["FT_TEST_DATA"])
        rows = []
        for lengths, target in arc_reference(data):
            rows.append(
                {
                    "prediction": target,
                    "normalized": target,
                    "correct": True,
                    "normalized_correct": True,
                    "log_likelihoods": [-0.01 if i == target else -9 for i in range(4)],
                }
            )
        case = {
            "input_sha256": ARC,
            "rows": rows,
            "questions": 16,
            "acc": 1,
            "acc_norm": 1,
        }
        check_quality(case, "arc", data)
        rows[3].update(correct=False)
        with self.assertRaises(ValueError):
            check_quality(case, "arc", data)
