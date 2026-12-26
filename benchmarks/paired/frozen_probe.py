"""Exercise full frozen inputs on a generated Q4 model. No performance records."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from engines import snapshot_cache, with_model
from paired_protocol import BASELINES, COMPONENTS, PHASES, packages, plan, require
from review import check_cache, check_quality, check_tokens
from tiny import build, cpu_platform
from workloads import measure


def probe(args, path):
    import mlx.core as mx
    from freetoken import mlx_backend

    require(
        sys.platform.startswith("linux") and mx.default_device().type == mx.cpu,
        "Linux MLX CPU only",
    )
    packages(args.phase)
    spec = plan(64, "q4", args.baseline, args.phase, 96)
    # No full-size checkpoint, real host metadata or synthetic trial counters.
    cfg = build(path, dense_q4=True, tokenizer_dir=args.data / "q4")
    spec.update(layers=2, slots=8, cache_bytes=8 * 27648)
    keys = list(dict.fromkeys(row["key"] for row in spec["jobs"]))
    seen = {}
    checks = {}
    for arm in ("ft", args.baseline):
        for key in keys:
            job = {"arm": arm, "key": key, "round": 0}
            print("synthetic CPU", args.phase, arm, key, file=sys.stderr, flush=True)

            def capture(model, tokenizer, cache, job=job):
                rows = measure(
                    spec,
                    job,
                    model,
                    tokenizer,
                    path,
                    args.data,
                    args.silicon,
                    lambda: dict,
                )
                check_cache(
                    snapshot_cache(mx, job["arm"], cache, spec), spec, job["arm"]
                )
                return rows

            with (
                cpu_platform(),
                patch.object(
                    mlx_backend, "_memory_pressure_available", return_value=30 << 30
                ),
                patch.object(
                    mx,
                    "device_info",
                    return_value={
                        "memory_size": 64 << 30,
                        "max_recommended_working_set_size": 40 << 30,
                    },
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rows = with_model(
                    mx, spec, job, path, args.source, capture, lambda *a, **kw: None
                )
            require(len(rows) == spec["workload"]["repeats"], "missing repeat")
            for row in rows:
                if args.phase == "quality":
                    check_quality(row, key, args.data)
                else:
                    check_tokens(row, spec, job)
            if args.phase == "quality":
                core = (
                    ("top1_ids", "target_logprobs", "top_two_margins", "ppl", "nll")
                    if key == "wiki"
                    else ("rows", "acc", "acc_norm")
                )
                info = (
                    {"positions": 512}
                    if key == "wiki"
                    else {"questions": 16, "choices": 64}
                )
            elif args.phase.startswith("silicon"):
                core = (
                    "output_sha256",
                    "content_sha256",
                    "completion_tokens",
                    "finish_reason",
                )
                info = {
                    "prompt": rows[0]["prompt_length"],
                    "completion": rows[0]["completion_tokens"],
                }
            else:
                core = ("token_ids",)
                if args.phase in ("pilot", "replay"):
                    core += ("top1_ids", "chosen_logprobs")
                info = {
                    "prompt": rows[0]["prompt_length"],
                    "generated": len(rows[0]["token_ids"]),
                }
            fingerprints = [{k: row[k] for k in core} for row in rows]
            if arm == "ft":
                seen[key] = fingerprints
            else:
                checks[key] = dict(
                    info,
                    samples_per_arm=len(rows),
                    repeats_stable=all(
                        x == fs[0] for fs in (seen[key], fingerprints) for x in fs
                    ),
                    equal_fields={
                        k: all(
                            a[k] == b[k]
                            for a, b in zip(seen[key], fingerprints, strict=True)
                        )
                        for k in core
                    },
                )
    return {
        "scope": "generated tiny weights with frozen public inputs on Linux CPU only",
        "phase": args.phase,
        "arm": "ft",
        "baseline": args.baseline,
        "layers": cfg["num_hidden_layers"],
        "vocab": cfg["vocab_size"],
        "experts_per_layer": cfg["num_experts"],
        "checks": checks,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--silicon", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--baseline", choices=BASELINES, default="stock")
    p.add_argument("--phase", required=True, choices=PHASES)
    args = p.parse_args()
    if args.baseline in COMPONENTS and not args.source:
        p.error("component check requires --source")
    if args.phase.startswith("silicon") and not args.silicon:
        p.error("chat check requires --silicon")
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    with tempfile.TemporaryDirectory() as directory:
        print(json.dumps(probe(args, Path(directory)), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
