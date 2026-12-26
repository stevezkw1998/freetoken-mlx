"""Count checked-in evidence and probe the SiliconBench scorer with generated labels.

These are archive counts, including superseded runs, not live leaderboard ranks.
No participant text, local paths or raw timing records are emitted.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from paired_protocol import HERE, datafile, git, require

SOURCES = json.loads((HERE / "sources.json").read_bytes())


def control(source):
    scripts = source / "correctness" / "scripts"
    with tempfile.TemporaryDirectory() as root:
        folder = Path(root)
        labels = folder / "labels"
        categories = folder / "categories"
        responses = folder / "responses"
        output = folder / "scores"
        classes = [f"Class {i}" for i in range(8)]
        categories.write_text(json.dumps(dict.fromkeys(classes)))
        labels.write_text(
            "".join(
                json.dumps({"id": i, "gold_category": k}) + "\n"
                for i, k in enumerate(classes)
            )
        )
        argv = [
            sys.executable,
            "-B",
            str(scripts / "score_f1.py"),
            "--labels",
            str(labels),
            "--responses",
            str(responses),
            "--categories",
            str(categories),
            "--output",
            str(output),
        ]

        def score(n):
            responses.write_text(
                "".join(
                    json.dumps(
                        {"id": i, "content": json.dumps({"category": k}), "error": None}
                    )
                    + "\n"
                    for i, k in enumerate(classes[:n])
                )
            )
            subprocess.run(argv, capture_output=True, check=True, timeout=60)
            return json.loads(output.read_bytes())

        correct, missing = score(8), score(7)
        require(
            correct["f1_weighted"] == correct["exact_match"] == 1
            and math.isclose(correct["f1_macro"], 8 / 9),
            "upstream OOV metric handling changed",
        )
        require(
            missing["n_scored"] == 7
            and missing["n_missing_responses"] == 1
            and missing["f1_weighted"] == 1,
            "upstream missing-response handling changed",
        )
        return {
            "scope": "synthetic scorer controls only",
            "complete_weighted": correct["f1_weighted"],
            "complete_macro": correct["f1_macro"],
            "scored_after_one_missing": missing["n_scored"],
            "weighted_after_one_missing": missing["f1_weighted"],
        }


def coverage(data, chat):
    from mlx_lm.tokenizer_utils import load
    from paired_protocol import CHAT_CASES, fileset, sha
    from silicon import encode_chat

    details = {}
    for weight in ("q4", "bf16"):
        directory = data / weight
        for name, h in fileset(weight).items():
            if not name.endswith(".safetensors"):
                require(sha(directory / name) == h, "wrong tokenizer metadata")
        tok = load(directory)
        sizes, first = [], {}
        for i, r in enumerate(chat):
            ids = tok.apply_chat_template(
                r["messages"],
                add_generation_prompt=True,
                tokenize=True,
                enable_thinking=False,
            )
            n = r["max_tokens"]
            sizes.append((len(ids), n))
            if len(ids) + n <= 512:
                first.setdefault((r["name"].split("_")[1], n), i)
        if weight == "q4":
            require(
                list(first.values()) == [v[0] for v in CHAT_CASES.values()],
                "panel selection drift",
            )
            for key, (index, _, _, _) in CHAT_CASES.items():
                encode_chat(tok, chat[index], key)
        lengths = [n for n, _ in sizes]
        details[weight] = {
            "shortest": min(lengths),
            "longest": max(lengths),
            "first": lengths[0],
            "fits_including_generation": {
                str(cap): sum(n + k <= cap for n, k in sizes)
                for cap in (512, 1024, 2048, 4096)
            },
        }
    return details


def silicon(root, data):
    chat, agent = (
        json.loads(datafile(data, f"sili-{name}.json").read_bytes())
        for name in ("chat", "agent")
    )
    require(len(chat) == len(agent) == 100, "prompt set drift")
    messages = [row["messages"] for row in agent]
    docs = [
        (p, json.loads(p.read_bytes()))
        for p in sorted((root / "results").rglob("*.json"))
    ]
    runs = [
        (p, d["concurrency_results"]) for p, d in docs if "concurrency_results" in d
    ]
    cells = [r for p, rs in runs for r in rs]
    subset = [rs for p, rs in runs if "Qwen3.6-35B-A3B-4bit" in p.parts]
    return {
        "tokenizer_only": coverage(data, chat),
        "result_json": len(docs),
        "files_with_cells": len(runs),
        "cells": len(cells),
        "cells_with_failures": sum(r.get("failed", 0) > 0 for r in cells),
        "availability": Counter(str(r.get("server_usage_available")) for r in cells),
        "qwen36_files": len(subset),
        "qwen36_cells": sum(map(len, subset)),
        "correctness_json": len(list((root / "correctness").rglob("*.json"))),
        "single_user_chats": sum(
            len(v["messages"]) == 1 and v["messages"][0]["role"] == "user" for v in chat
        ),
        "agent_requests_with_tool_fields": sum(
            any("tool_calls" in m or "tool_call_id" in m for m in item)
            for item in messages
        ),
        "agent_call_messages": sum(
            bool(m.get("tool_calls")) for item in messages for m in item
        ),
        "agent_tool_replies": sum(
            "tool_call_id" in m for item in messages for m in item
        ),
        "scorer": control(root),
    }


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return sum(1 for _ in csv.DictReader(f))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--sources", type=Path, required=True, help="directories named owner_project"
    )
    p.add_argument("--data", type=Path, required=True)
    args = p.parse_args()
    checked = {}

    def repo(name, *subtrees):
        root = (args.sources / name.replace("/", "_")).resolve()
        pin = git(root, "rev-parse", "HEAD")
        require(
            pin == SOURCES[name]["commit"]
            and not git(root, "status", "--porcelain", "--", *subtrees),
            f"unverified {name}",
        )
        checked[name] = pin
        return root

    sb = repo(
        "WindChimeRan/SiliconBench",
        ":(glob)results/**/*.json",
        ":(glob)correctness/**/*.json",
        "correctness/scripts/score_f1.py",
        "correctness/scripts/jsonl_io.py",
    )
    llm = repo("Humanoid-Intel/llmcheck-data", "data/benchmarks.json")
    mac = repo("enescingoz/mac-llm-bench", "results")
    alex = repo("AlexHiesch/apple-silicon-llm-bench", ":(glob)results/**/*.csv")
    smoke = repo("odysa/mlx-inference-bench", "results-smoke/results.csv")
    mtp = repo(
        "mganesh1610/apple-silicon-mlx-mtp-benchmark", ":(glob)results/**/*.json"
    )
    rows = json.loads((llm / "data/benchmarks.json").read_bytes())["benchmarks"]
    raw = [
        json.loads(p.read_bytes())["runtime"] for p in (mac / "results").rglob("*.json")
    ]
    csvs = list((alex / "results").rglob("*.csv"))
    output = {
        "scope": "repository inventory, includes retests and superseded files",
        "pins": checked,
        "siliconbench": silicon(sb, args.data),
        "llmcheck": {
            "rows": len(rows),
            "by_provenance": Counter(r["provenance"] for r in rows),
            "freetoken": sum("freetoken" in r["engine"].lower() for r in rows),
        },
        "mac_llm_bench": {
            "raw": len(raw),
            "engines": Counter(r["name"] for r in raw),
            "unknown_versions": sum(r["version"] == "unknown" for r in raw),
        },
        "alex": {"csv_files": len(csvs), "rows": sum(map(csv_rows, csvs))},
        "odysa_smoke_rows": csv_rows(smoke / "results-smoke/results.csv"),
        "mtp_json_files": len(list((mtp / "results").rglob("*.json"))),
    }
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
