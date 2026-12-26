"""Verify the measurement path before producing a paired summary."""

from __future__ import annotations

import itertools
import math
from statistics import fmean

from paired_protocol import (
    CHAT_CASES,
    GIB,
    SNAPSHOTS,
    datafile,
    digest,
    positive,
    require,
)
from safety import NORMAL_COUNT, unsafe
from silicon import NAMES

APPLE = {
    32: "ec78781d4ce68432332d5979f3a7941583e83d759d15e98596262cb5c9df4350",
    2048: "85035698524c1c06d7cd8679dd5ab5474e1bc4b8e32a01b06046dd406f37cdd9",
}
TARGETS = {
    "en": "49713eafa432e22ac30d58657977a1c9271bfbaacb4e3537ce8bd904eba8ea7f",
    "zh": "73eed3fcb39412ddef707151ed9e6c45c920c78fce4dd5dc3ca6d4661239c312",
    "code": "86f56b7542e0e13a373c9b0a3bc96a4570be48cd42b0e6cf9322c975109f1c6f",
}
WIKI = "d1cc1ce6b038330c5c3738ea53202d205a6233a938be313ce9357ef1f8e443fa"
ARC = "ca3d7ccc615ccf998b60d4c951df04bfefd279bb256d6627d4081bd12fdfa0a5"


def natural(x):
    return type(x) is int and x >= 0


def tokens(xs, n):
    return len(xs) == n and all(natural(x) and x < 151936 for x in xs)


def probabilities(xs, n):
    return len(xs) == n and all(
        type(v) in (int, float) and math.isfinite(v) and v <= 1e-5 for v in xs
    )


def arc_reference(data):
    import pyarrow.parquet as pq

    require(data is not None, "quality verification requires the pinned data directory")
    docs = pq.read_table(datafile(data, "arc-easy.parquet")).slice(0, 16).to_pylist()
    reference = [
        (
            [len(s) for s in row["choices"]["text"]],
            row["choices"]["label"].index(row["answerKey"]),
        )
        for row in docs
    ]
    require(
        digest(reference)
        == "bb6fd017697c2b47f7f43fd51f0928cbbfaf9a42045ff3827fe5f55ac3a98c8d",
        "ARC target mismatch",
    )
    return reference


def check_quality(r, key, data):
    if key == "wiki":
        require(
            r["input_sha256"] == WIKI
            and r["positions"] == 512
            and tokens(r["top1_ids"], 512)
            and probabilities(r["target_logprobs"], 512)
            and len(r["top_two_margins"]) == 512
            and all(
                type(v) in (int, float) and math.isfinite(v) and v >= 0
                for v in r["top_two_margins"]
            ),
            "incomplete WikiText diagnostics",
        )
        nll = -fmean(r["target_logprobs"])
        require(
            positive(r["ppl"])
            and math.isclose(nll, r["nll"])
            and math.isclose(nll, math.log(r["ppl"]), abs_tol=2e-5),
            "wrong NLL or PPL",
        )
    else:
        require(
            key == "arc"
            and r["input_sha256"] == ARC
            and len(r["rows"]) == r["questions"] == 16,
            "incomplete ARC diagnostics",
        )
        for row, (lengths, target) in zip(r["rows"], arc_reference(data), strict=True):
            values = row["log_likelihoods"]
            require(probabilities(values, 4), "missing alternatives")
            p = max(range(4), key=values.__getitem__)
            q = max(range(4), key=lambda i: values[i] / lengths[i])
            require(
                row["prediction"] == p
                and row["normalized"] == q
                and row["correct"] is (p == target)
                and row["normalized_correct"] is (q == target),
                "wrong ARC label",
            )
        require(
            r["acc"] == fmean(x["correct"] for x in r["rows"])
            and r["acc_norm"] == fmean(x["normalized_correct"] for x in r["rows"]),
            "wrong ARC score",
        )


def check_tokens(r, spec, job):
    phase = spec["phase"]
    if phase.startswith("silicon"):
        _, length, limit, hashed = CHAT_CASES[job["key"]]
        n, k = r["completion_tokens"], r["content_chunks"]
        require(
            r["input_sha256"] == hashed
            and r["prompt_length"] == length
            and r["backend"] == NAMES[job["arm"]]
            and natural(n)
            and natural(k)
            and 1 < k <= n <= limit
            and (
                r["finish_reason"] == "stop"
                or (n == limit and k > 1 and r["finish_reason"] == "length")
            ),
            "invalid chat usage",
        )
        require(
            all(
                len(r[key]) == 64 and int(r[key], 16) >= 0
                for key in ("output_sha256", "content_sha256")
            ),
            "invalid chat hashes",
        )
        require(
            positive(r["ttft_s"])
            and r["total_s"] > r["ttft_s"]
            and math.isclose(
                r["decode_tps"], (n - 1) / (r["total_s"] - r["ttft_s"]), rel_tol=1e-6
            ),
            "client clock or denominator changed",
        )
        return
    n = spec["workload"]["generated"]
    offsets = r["offsets_ns"]
    require(
        tokens(r["token_ids"], n)
        and len(offsets) == n
        and all(natural(x) for x in offsets)
        and offsets[0] > 0
        and all(a < b for a, b in itertools.pairwise(offsets)),
        "short output or non-monotonic clock",
    )
    require(
        math.isclose(r["ttft_s"], offsets[0] / 1e9)
        and math.isclose(r["decode_tps"], (n - 1) * 1e9 / (offsets[-1] - offsets[0])),
        "bad timing",
    )
    if phase.startswith("apple"):
        length = spec["workload"]["prompt"]
        require(
            r["prompt_length"] == length
            and r["input_sha256"] == APPLE[length]
            and positive(r["upstream_prompt_tps"])
            and positive(r["upstream_generation_tps"]),
            "Apple random prompt or upstream metric drift",
        )
    else:
        ids = SNAPSHOTS[spec["weights"]]["prompts"][job["key"]]["prompt_ids"]
        require(
            r["prompt_length"] == len(ids)
            and r["input_sha256"] == digest(ids)
            and tokens(r["top1_ids"], n)
            and probabilities(r["chosen_logprobs"], n),
            "wrong prompt, scores or predictions",
        )
        if phase == "pilot":
            require(r["token_ids"] == r["top1_ids"], "greedy output mismatch")
        else:
            require(
                digest(r["token_ids"]) == TARGETS[job["key"]],
                "forced continuation mismatch",
            )


def check_cache(stat, spec, arm):
    if arm in ("stock", "resident"):
        require(stat is None, "resident cache substitution")
        return
    unit, multiplier = {
        "ft": ("expert", 1),
        "rapid": ("expert", 1),
        "metal": ("projection", 3),
        "streamlx": ("layer_pool", 1),
    }[arm]
    capacity = spec["slots"] * multiplier
    require(
        stat["unit"] == unit
        and stat["policy"] == (spec["ft_cache_policy"] if arm == "ft" else "lru")
        and stat["capacity"] == capacity
        and natural(stat["resident"])
        and 0 < stat["resident"] <= capacity
        and natural(stat["hits"])
        and natural(stat["misses"])
        and (arm == "streamlx" or stat["misses"] > 0),
        "cache policy or capacity drift",
    )
    budget = spec["cache_bytes"]
    expected = budget if arm == "streamlx" else stat["resident"] * budget // capacity
    require(
        stat["cap_bytes"] == budget and stat["retained_bytes"] == expected,
        "cache byte drift",
    )
    if arm == "streamlx":
        require(
            natural(stat["sweep_experts"])
            and natural(stat["sweep_resident"])
            and stat["misses"] + stat["sweep_experts"] > 0
            and natural(stat["preadv_requested_bytes"])
            and stat["preadv_requested_bytes"] > 0
            and natural(stat["preadv_calls"])
            and stat["preadv_calls"] > 0,
            "no StreamLX read activity",
        )


def check_process(p):
    require(
        positive(p["phys_footprint_bytes"])
        and p["lifetime_peak_footprint_bytes"] >= p["phys_footprint_bytes"]
        and positive(p["lifetime_peak_rss_bytes"])
        and natural(p["diskio_bytesread"]),
        "missing Darwin process metrics",
    )


def check_pages(p):
    require(
        natural(p["resident_pages"])
        and natural(p["total_pages"])
        and p["resident_pages"] <= p["total_pages"]
        and p["total_pages"] > 0
        and p["page_size"] in (4096, 16384)
        and math.isclose(p["fraction"], p["resident_pages"] / p["total_pages"]),
        "bad page residency",
    )


def inspect(record, spec, job, initial_swap, data=None):
    """Only complete, guarded attempts are eligible for review."""
    require(
        record["phase"] == spec["phase"]
        and record["job"] == job
        and not record["reason"],
        "out-of-order or incomplete job",
    )
    admission, probes = record["admission"], record["probes"]
    require(
        len(admission) == NORMAL_COUNT
        and len(probes) >= 3
        and all(
            not unsafe(r, spec, initial_swap, launching=True)
            for r in admission + probes[:1]
        )
        and all(not unsafe(r, spec, initial_swap) for r in probes),
        "guard failed",
    )
    trial = record["trial"]
    require(
        trial["returncode"] == 0
        and trial["stop_reason"] is None
        and not trial["oom_evidence"]
        and trial["sampling"]["supported"]
        and positive(trial["sampled_peak_rss_bytes"])
        and positive(trial["peak_footprint_bytes"])
        and trial["before"] == probes[0]
        and trial["after"] == probes[-1],
        "unverified worker",
    )
    check_pages(record["pages_before"])
    check_pages(record["pages_after"])
    events = trial["events"]
    names = (
        ["begin", "loaded"]
        + (["ft_config"] if job["arm"] == "ft" else [])
        + ["complete"]
    )
    require(
        [e["event"] for e in events] == names
        and all(e["stream"] == "stdout" for e in events),
        "unknown worker event sequence",
    )
    start, load, done = events[0], events[1], events[-1]
    require(
        start["job"] == job
        and start["spec_sha256"] == digest(spec)
        and start["device"] == "metal"
        and spec["mlx_limit_gib"] * GIB <= start["recommended_bytes"] * 0.9,
        "wrong worker",
    )
    require(
        positive(load["load_ns"])
        and positive(load["peak_mlx_bytes"])
        and load["peak_mlx_bytes"] <= spec["mlx_limit_gib"] * GIB,
        "missing load metrics",
    )
    if job["arm"] == "ft":
        ft = events[2]
        require(
            ft["overlap"] is True
            and ft["eval_interval"] == 8
            and ft["grouped_gemv"] is (spec["weights"] == "bf16"),
            "unexpected FT execution path",
        )
    check_process(start["process"])
    check_process(done["process"])
    prev = start["process"]["diskio_bytesread"]
    require(len(done["samples"]) == spec["workload"]["repeats"], "missing repeat")
    for row in done["samples"]:
        c = row["counters"]
        before, after = c["before"], c["after"]
        check_process(before)
        check_process(after)
        require(
            prev <= before["diskio_bytesread"] <= after["diskio_bytesread"]
            and c["disk_read_bytes"]
            == after["diskio_bytesread"] - before["diskio_bytesread"],
            "disk read mismatch",
        )
        prev = after["diskio_bytesread"]
        require(
            positive(c["elapsed_ns"])
            and positive(c["mlx_peak_bytes"])
            and 0
            < c["mlx_active_bytes"]
            <= c["mlx_peak_bytes"]
            <= spec["mlx_limit_gib"] * GIB
            and natural(c["mlx_cache_bytes"]),
            "missing MLX or clock metrics",
        )
        check_cache(c["expert_cache"], spec, job["arm"])
        if spec["phase"] == "quality":
            check_quality(row, job["key"], data)
        else:
            check_tokens(row, spec, job)
            require(
                row.get("total_s", row["ttft_s"]) * 1e9 <= c["elapsed_ns"]
                and row.get("offsets_ns", [0])[-1] <= c["elapsed_ns"],
                "clock outside measurement",
            )
    require(prev <= done["process"]["diskio_bytesread"], "process counter reset")
    return done["samples"]
