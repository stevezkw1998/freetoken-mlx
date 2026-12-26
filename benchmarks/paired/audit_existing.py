"""Recompute descriptive comparisons from public archives, never pool devices."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from paired_protocol import GIB, M4, SNAPSHOTS, check_source, digest, git, require, sha
from review import TARGETS

M1 = {
    "m1-pro-three-arm-replay.jsonl": "60039eb906c01e7fe90bbfd5cb3910934521fd996254f00ed09d5562f784559f",
    "m1-pro-three-arm-replay-fnocache.jsonl": "40721181c0923501fbc9ab8103fec9252d157940ce2cc7c7c91647e066bacc51",
}
M5 = {
    "m5p48-q4-replay.jsonl": "d11496017316811a1a3382fd390f7a731136edde864e0db13a44efa13229d122",
    "m5p48-q4-parity.jsonl": "4bed85622c94505a25c2f46934aebc47e9d12f0c4f0bc4e72b8514504c7fd4bf",
    "m5p48-q4-replay.csv": "bff37480e73b2587d3c34b5e9ccbbdf3e4a3e194fdd88707c89126a6539a541a",
    "m5p48-q4-parity.csv": "d022222db3544268a1630bbb8fd22e6e01551db3581d24b92629286862b7c90f",
}
BF = {
    "matched64-bf16-greedy-m4pro64.zip": "dd94fb59235802faacc305f2619678228e61a86f5690e8c87d1eb201ae558ac0",
    "bf16-diagnostics-v2-results-m4pro64.zip": "991e81c81cda89046a32f15e0e81eb82a4194714b3013701fa9879826d0ff372",
}
OTHER_TRACE = "d26a280f26d0c65071a7c09aa65982d200807fff62c54fda1b32d6a6a6ffe1bb"


def done(worker):
    require(
        worker["returncode"] == 0
        and not worker["stop_reason"]
        and not worker.get("oom_evidence"),
        "incomplete worker",
    )
    rows = [e for e in worker["events"] if e["event"] == "done"]
    require(len(rows) == 1, "missing final event")
    row = rows[0]
    offsets = row["offsets_ns"]
    require(
        len(row["token_ids"]) == len(offsets) == 32
        and all(0 < a < b for a, b in itertools.pairwise(offsets)),
        "bad archive clock",
    )
    tps = row.get("steady_tps", row.get("tps", row.get("decode_tps")))
    require(
        math.isclose(row["ttft_s"], offsets[0] / 1e9)
        and math.isclose(tps, 31e9 / (offsets[-1] - offsets[0])),
        "archive tps mismatch",
    )
    return dict(row, rate=tps)


def historical_metal(current):
    base = M4 / "metal/results"
    csv_path = base / "trials.csv"
    require(
        sha(csv_path)
        == "23570653afe72e7b9048bb0bae1bcc2a02e6b6c1b1de503e31ee2c091252fe70",
        "unexpected historical CSV",
    )
    manifest = json.loads((base / "replay/manifest.json").read_bytes())
    result = {
        "archive_commit": manifest["commit"],
        "measured_component": manifest["vllm_metal"],
        "mlx_lm": manifest["mlx_lm_commit"],
        "replay_expected": len(manifest["plan"]),
    }
    if current:
        result["source_checked"] = check_source("metal", current)
        blobs = {
            k: git(current, "rev-parse", "HEAD:vllm_metal/" + k + ".py")
            for k in manifest["upstream_blobs"]
        }
        require(blobs == manifest["upstream_blobs"], "component code changed")
        result["identical_imported_blobs"] = blobs
    with csv_path.open() as fp:
        lines = list(csv.DictReader(fp))
    for phase in ("replay", "greedy", "bounded-pilot", "pilot", "pilot2", "pilot3"):
        result[phase + "_attempts"] = dict(
            Counter(row["status"] for row in lines if row["series"] == phase)
        )
    result["greedy_expected"] = len(
        json.loads((base / "greedy/manifest.json").read_bytes())["plan"]
    )
    groups = defaultdict(dict)
    for line in lines:
        if line["series"] != "replay" or line["status"] != "ok":
            continue
        raw = json.loads((base / "replay" / line["file"]).read_bytes())
        row = done(raw["trial"])
        key, arm = raw["prompt"], raw["backend"]
        require(
            raw["status"] == "ok"
            and digest(row["token_ids"]) == TARGETS[key]
            and row["cache"]["retained_bytes"] == 267632640
            and row["cache"]["hits"] == 0
            and math.isclose(row["rate"], float(line["decode_tps"]))
            and row["decode_disk_read_bytes"] == int(line["read_bytes"]),
            "unexpected historical trial",
        )
        group = groups[(raw["repeat"], key)]
        require(arm not in group, "duplicate arm")
        group[arm] = {
            "index": raw["index"],
            "tps": row["rate"],
            "ttft_s": row["ttft_s"],
            "footprint_bytes": int(line["footprint_bytes"]),
            "mlx_peak_bytes": int(line["mlx_peak_bytes"]),
            "rss_peak_bytes": int(line["rss_peak_bytes"]),
            "disk_read_bytes": int(line["read_bytes"]),
            "pages_before": float(line["before_fraction"]),
            "cache": row["cache"],
            "predictions": row["top1_ids"],
            "logprobs": row["chosen_logprobs"],
        }
    pairs = []
    for (repeat, key), arms in groups.items():
        require(set(arms) == {"ft", "metal"}, "incomplete archive pair")
        a, b = arms["ft"], arms["metal"]
        mismatch = sum(
            x != y
            for x, y in zip(a.pop("predictions"), b.pop("predictions"), strict=True)
        )
        gap = [
            abs(x - y)
            for x, y in zip(a.pop("logprobs"), b.pop("logprobs"), strict=True)
        ]
        require(len(gap) == 32, "missing historical logprobs")
        pairs.append(
            {
                "round": repeat,
                "prompt": key,
                "first": min(arms, key=lambda k: arms[k]["index"]),
                "arms": arms,
                "top1_disagreements": mismatch,
                "max_chosen_logp_gap": max(gap),
                "relative_pct": {
                    k: 100 * (a[k] / b[k] - 1)
                    for k in (
                        "tps",
                        "ttft_s",
                        "footprint_bytes",
                        "rss_peak_bytes",
                        "disk_read_bytes",
                    )
                },
            }
        )
    result.update(
        completed_pairs=pairs,
        complete=False,
        scope="descriptive fixed history only, no aggregate engine ranking",
    )
    return result


def replay(folder, hashes, is_m1):
    for name, h in hashes.items():
        require(sha(folder / name) == h, "unexpected archive")
    output = {}
    for name in hashes:
        if not name.endswith("jsonl"):
            continue
        meta, *rows = map(json.loads, (folder / name).read_bytes().splitlines())
        order = [(i, arm) for i, block in enumerate(meta["orders"]) for arm in block]
        require(
            [(r["block"], r["engine"]) for r in rows] == order,
            "missing or reordered worker",
        )
        revision = meta["checkpoint_revision"] if is_m1 else meta["model"]["revision"]
        require(
            revision == SNAPSHOTS["q4"]["model"]["revision"], "unexpected archive model"
        )
        by_arm = defaultdict(list)
        parity = "parity" in name
        trace = None
        for row in rows:
            w = row["worker"]
            r = done(w)
            ids = (
                r["prompt_ids"]
                if is_m1
                else next(e["prompt_ids"] for e in w["events"] if e["event"] == "input")
            )
            require(
                ids == SNAPSHOTS["q4"]["prompts"]["en"]["prompt_ids"],
                "unexpected archive prompt",
            )
            trace = trace or digest(r["token_ids"])
            require(
                trace == digest(r["token_ids"]) and (parity or trace == OTHER_TRACE),
                "unexpected or divergent archive tokens",
            )
            if parity:
                require(row["exact_match_to_stock"], "failed M5 parity")
                continue
            pages = row["file_residency_pre"]
            by_arm[row["engine"]].append(
                {
                    "tps": r["rate"],
                    "ttft_s": r["ttft_s"],
                    "footprint_gib": r["lifetime_peak_phys_bytes"] / GIB,
                    "pre_resident_pct": 100
                    * sum(s["resident"] for s in pages)
                    / sum(s["pages"] for s in pages),
                    "read_mib": r["process_disk_read_bytes"] / (1 << 20),
                    "swap_growth_mib": w["max_swap_growth_mib"],
                }
            )
        item = {
            "workers": len(rows),
            "tokens_sha256": trace,
            "exact_greedy_ids": 32 if parity else None,
        }
        for engine, trials in by_arm.items():
            require(len(trials) == 3, "unexpected replication count")
            item[engine] = {
                k: {
                    "median": median(s[k] for s in trials),
                    "low": min(s[k] for s in trials),
                    "high": max(s[k] for s in trials),
                }
                for k in trials[0]
            }
        output[name] = item
    return output


def bf16(folder):
    logs = {}
    for name, h in BF.items():
        source = folder / name
        require(sha(source) == h, "unexpected BF16 archive")
        with zipfile.ZipFile(source) as z:
            for key in z.namelist():
                if key.endswith(".jsonl"):
                    meta, *rows = map(json.loads, z.read(key).splitlines())
                    require(
                        meta["model"]["revision"]
                        == SNAPSHOTS["bf16"]["model"]["revision"],
                        "wrong BF16 revision",
                    )
                    logs[key] = {r["engine"]: done(r["worker"]) for r in rows}
    greedy = logs["greedy64.jsonl"]
    diag = logs["diagnostic64-grouped.jsonl"]
    ungrouped = logs["diagnostic64-ungrouped.jsonl"]["offload"]
    a, b = diag["stock"], diag["offload"]
    require(
        greedy["resident"]["token_ids"] == greedy["stock"]["token_ids"]
        and all(
            a[k] == diag["resident"][k] and b[k] == ungrouped[k]
            for k in ("top1_ids", "chosen_logprobs", "token_ids")
        )
        and a["token_ids"] == b["token_ids"],
        "control or history changed",
    )

    def mismatches(x, y):
        return [i + 1 for i, (p, q) in enumerate(zip(x, y, strict=True)) if p != q]

    diff = mismatches(greedy["stock"]["token_ids"], greedy["offload"]["token_ids"])
    gap = [
        abs(x - y)
        for x, y in zip(a["chosen_logprobs"], b["chosen_logprobs"], strict=True)
    ]
    raw = {
        k: {
            t: v
            for t, v in diag[k]["diagnostic"]["raw_calls"][8].items()
            if t in ("chosen_a", "chosen_b")
        }
        for k in ("stock", "offload")
    }
    return {
        "greedy_first_disagreement_one_based": diff[0],
        "same_history_top1_disagreements_one_based": mismatches(
            a["top1_ids"], b["top1_ids"]
        ),
        "grouped_and_ungrouped_same_top1_and_scores": True,
        "rounded_chosen_logprob_changes": sum(v != 0 for v in gap),
        "max_absolute_gap": max(gap),
        "eighth_raw_logits_12299_then_429": raw,
        "formal_timing": False,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("metal", "m1", "m5", "bf16"):
        p.add_argument("--" + k, type=Path)
    args = p.parse_args()
    results = {"m4": historical_metal(args.metal)}
    if args.m1:
        results["m1"] = replay(args.m1, M1, True)
    if args.m5:
        results["m5"] = replay(args.m5, M5, False)
    if args.bf16:
        results["m4_pro"] = bf16(args.bf16)
    print(json.dumps(results, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
