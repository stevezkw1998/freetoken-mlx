"""Recompute trial measurements and summarize complete, paired schedules offline."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import re

from compare import HERE, ROOT, SETTINGS, classify, schedule, ready
from component import METAL_SHA, LM_SHA
from traces import REVISION, Q4, load_trace, ids_hash

SOURCE_PATHS = {
    **{name: HERE / name for name in
       ("compare.py", "component.py", "trial.py", "pages.py", "monitor.py", "traces.py", "requirements.txt")},
    **{name: HERE.parent / name for name in ("guard.py", "series.py", "inputs.json", "prompts.json")},
    "mlx_backend.py": ROOT / "python/freetoken/mlx_backend.py",
    "mlx_cache.py": ROOT / "python/freetoken/mlx_cache.py",
}
PINNED_PACKAGES = {"mlx": "0.32.5", "mlx-metal": "0.32.5", "mlx-lm": "0.32.3.dev12+g4cfc64784",
                   "numpy": "2.4.6", "transformers": "5.25.1", "tokenizers": "0.23.3",
                   "huggingface-hub": "2.8.0", "safetensors": "0.8.0"}
PINNED_UPSTREAM_BLOBS = {"__init__": "dc728c3cbe04384fe517ddcfd4ef156fb5139006",
                        "hub": "4ab0365c650c79ee5271895596fb4d5ff4c98d89",
                        "moe_offload": "0473953900107e4da5a632c96c0ee071290338e8",
                        "safetensors_offload": "334a6d36df0884bb52382d1cb00d8074f9f5c924",
                        "utils": "d984c1d86939fda7a866301b778a955f8610a745"}
HISTORICAL_SOURCE_SHA256 = {
    "ddbf3469c465ebff024a5c0e205617c8f94472e0": {
        "compare.py": "7b72daf2af2d8cb1de00f33175ce181f77553f014b8cd45e16a1205914471f2b",
        "component.py": "c65b131bf6e641690266753461d0ca64a4b69c913532fdfcf701a458a5ad07b3",
        "monitor.py": "37d0b78817228f2127bf88c012779a8efe5631451ad5a4fbf6d2759b9bf77a59",
        "trial.py": "c8642a8674e69b6eaba8d02d142067a7c1d0af88a2c4471f72e9e30125feef70"},
    "75841009b28ae8ae971a5ae4eeb31d1329f2c89b": {
        "compare.py": "6ad9064c8109c6a4953f22a3c4c1b5b4ae7100adfeb2bf2b96d6dfe21399890c",
        "component.py": "779c2e28c8c1ce936ab259c2e1160647a272a0150b4253cf1a8c18d563ba2d19",
        "monitor.py": "5c9b74ea0f0ca6b2ece48213e3a707b3c4a329fcdf394100b37e07462df35f76",
        "trial.py": "bea97735977d2e1e12dff676412bd3c867dd383c14d3564f34cd5702c0c23041"},
    "e3d1e08931f13efdb7c9cb5ba4bdff1946629585": {
        "compare.py": "6ad9064c8109c6a4953f22a3c4c1b5b4ae7100adfeb2bf2b96d6dfe21399890c",
        "component.py": "c65b131bf6e641690266753461d0ca64a4b69c913532fdfcf701a458a5ad07b3",
        "monitor.py": "5c9b74ea0f0ca6b2ece48213e3a707b3c4a329fcdf394100b37e07462df35f76",
        "trial.py": "bea97735977d2e1e12dff676412bd3c867dd383c14d3564f34cd5702c0c23041"},
}
RESUMED_COMMITS = {"ebfa060ceaa17be8a92ec7abd488b2a7cdb5ceaa":
                   "7690ddc06fddc47c3f1b3d17273c2b9ee9bd7f3c0e9d9b17db9ec1194363c1b7"}


def check_manifest(manifest):
    assert manifest["vllm_metal"] == METAL_SHA and manifest["mlx_lm_commit"] == LM_SHA
    assert manifest["checkpoint"] == dict(
        revision=REVISION, tokenizer_sha256=Q4["model"]["files_sha256"]["tokenizer.json"],
        expert_bytes=4_866_048, budget_bytes=267_632_640)
    old = manifest["commit"] in {
        "75841009b28ae8ae971a5ae4eeb31d1329f2c89b", "e3d1e08931f13efdb7c9cb5ba4bdff1946629585"}
    expected = dict(SETTINGS, prefill=2048, allocator_mib=256, free_floor_pct=50) if old else SETTINGS
    assert manifest["settings"] == expected and manifest["packages"] == PINNED_PACKAGES
    assert set(manifest["source_sha256"]) == set(SOURCE_PATHS)
    assert manifest["upstream_blobs"] == PINNED_UPSTREAM_BLOBS
    for name, digest in manifest["source_sha256"].items():
        assert name in SOURCE_PATHS and SOURCE_PATHS[name].is_file(), name
        historical = HISTORICAL_SOURCE_SHA256.get(manifest["commit"], {}).get(name)
        actual = historical if historical else hashlib.sha256(SOURCE_PATHS[name].read_bytes()).hexdigest()
        assert actual == digest, name
    assert manifest["traces"] == {k: load_trace(k) for k in ("en", "zh", "code")}
    phase = manifest["phase"]
    assert manifest["mode"] == ("greedy" if phase == "greedy" else "replay")
    plan = [] if phase == "dry-run" else [list(case) for case in schedule(phase)]
    if old and phase == "pilot":
        plan.reverse()
    assert manifest["plan"] == plan
    return plan


def check_row(row, manifest):
    admission = row.get("admission", [])
    safe_admission = admission and all(None not in state.values() and state["pressure"] < 4 and state["free_pct"] > 25
                                       for state in admission)
    if not safe_admission:
        assert row["status"] == "not_launched" and not row.get("trial")
    trace = manifest["traces"][row["prompt"]]
    trial = row.get("trial")
    if not trial:
        assert row["status"] == "not_launched"
        return
    assert classify(trial) == row["status"]
    if row["status"] == "ok":
        assert trial["min_free_pct"] > 25 and trial["max_pressure"] < 4
        assert trial["max_swap_growth_mib"] < 512
        assert ready(admission, manifest["settings"]["free_floor_pct"])
    if row["status"] != "ok":
        return
    events = {e["event"]: e for e in trial["events"]}
    start, inp, done = events["start"], events["input"], events["done"]
    assert start["mode"] == manifest["mode"] and start["backend"] == row["backend"]
    assert start["prompt"] == row["prompt"] and events["loading"]["device"] == "gpu"
    assert inp["ids"] == trace["prompt_ids"] and inp["ids_sha256"] == trace["prompt_ids_sha256"]
    assert events["loaded"]["budget_bytes"] == done["cache"]["retained_bytes"] == 267_632_640
    assert done["cache"]["resident"] == (55 if row["backend"] == "ft" else 165)
    assert done["cache"]["misses"] > 0
    token_events = [e for e in trial["events"] if e["event"] == "token"]
    ids = [e["token_id"] for e in token_events]
    ns = [e["offset_ns"] for e in token_events]
    assert ids == done["token_ids"] and ids_hash(ids) == done["token_ids_sha256"]
    assert len(ids) == len(done["top1_ids"]) == len(done["chosen_logprobs"]) == 32
    assert all(math.isfinite(x) for x in done["chosen_logprobs"])
    assert ids == (trace["token_ids"] if manifest["mode"] == "replay" else done["top1_ids"])
    assert ns == done["offsets_ns"] and ns[0] > 0 and all(a < b for a, b in zip(ns, ns[1:]))
    assert math.isclose(done["ttft_s"], ns[0]/1e9)
    assert math.isclose(done["decode_tps"], 31e9/(ns[-1] - ns[0]))
    phys = done["process_after_decode"]
    assert trial["before"]["pressure"] < 4 and trial["after"]["pressure"] < 4
    assert trial["before"]["free_pct"] > 25 and trial["after"]["free_pct"] > 25
    assert trial["after"]["swap_used_mib"] - trial["before"]["swap_used_mib"] < 512
    assert phys["lifetime_peak_footprint_bytes"] >= phys["phys_footprint_bytes"] > 0
    assert phys["diskio_bytesread"] - done["process_before_decode"]["diskio_bytesread"] == done["decode_disk_read_bytes"]
    assert done["mlx_peak_bytes"] > 0 and done["rss_peak_bytes"] > 0
    for key in ("pages_before", "pages_after"):
        state = row[key]
        assert math.isclose(state["fraction"], state["resident_pages"]/state["total_pages"])
    return dict(load_s=events["loaded"]["load_s"], ttft_s=done["ttft_s"],
                decode_tps=done["decode_tps"], mlx_peak_bytes=done["mlx_peak_bytes"],
                footprint_bytes=phys["lifetime_peak_footprint_bytes"], rss_peak_bytes=done["rss_peak_bytes"],
                before_fraction=row["pages_before"]["fraction"], after_fraction=row["pages_after"]["fraction"],
                read_bytes=done["decode_disk_read_bytes"], swap_before_mib=trial["before"]["swap_used_mib"],
                swap_after_mib=trial["after"]["swap_used_mib"], hits=done["cache"]["hits"],
                misses=done["cache"]["misses"], token_sha256=done["token_ids_sha256"])


def verify(folder, allow_incomplete=False, require_greedy_parity=False):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    plan = check_manifest(manifest)
    cases, summary = {}, []
    i = 0
    files = sorted(folder.glob("[0-9][0-9]-*.json"))
    prior = {}
    for file in files:
        row = json.loads(file.read_bytes())
        r, k, backend = plan[i]
        base = f"{i:02d}-{backend}-{k}"
        name = file.name
        if name == base + ".json":
            assert base not in prior
            retry_no = 0
        else:
            prefix = base + ".retry"
            assert name.startswith(prefix) and name.endswith(".json")
            retry_no = int(name[len(prefix):-5])
            assert retry_no == len(prior.get(base, []))
            assert 1 <= retry_no <= 2
            previous = prior[base][-1]
            assert previous["status"] in {"not_launched", "preflight_pressure"}
            assert not previous.get("trial") or previous["trial"].get("returncode") is None
            assert "resumed_commit" in row and "driver_sha256" in row
        prior.setdefault(base, []).append(row)
        if "resumed_commit" in row:
            expected_driver = RESUMED_COMMITS.get(row["resumed_commit"])
            if row["resumed_commit"] == manifest["commit"]:
                expected_driver = manifest["source_sha256"]["compare.py"]
            assert expected_driver and row["driver_sha256"] == expected_driver
        assert (row["index"], row["repeat"], row["prompt"], row["backend"]) == (i, r, k, backend)
        metrics = check_row(row, manifest)
        summary.append(dict(series=folder.name, file=file.name, repeat=r, prompt=k,
                            backend=backend, status=row["status"], **(metrics or {})))
        if metrics:
            cases[r, k, backend] = row["trial"]["events"][-1]
            i += 1
    print(folder.name, f"{len(cases)}/{len(plan)} completed")
    if len(cases) != len(plan):
        if not allow_incomplete or (require_greedy_parity and manifest["mode"] == "greedy"):
            raise AssertionError("incomplete schedule")
        print("Incomplete schedule. No paired summary.")
        return summary
    for key in ("en", "zh", "code"):
        repeats = sorted({r for r, k, _ in cases if k == key})
        if not repeats:
            continue
        for r in repeats:
            a, b = (cases[r, key, engine] for engine in ("ft", "metal"))
            diffs = [i+1 for i, (x, y) in enumerate(zip(a["top1_ids"], b["top1_ids"])) if x != y]
            print(key, r, "top-1 mismatches (1-based)", diffs)
            if require_greedy_parity and manifest["mode"] == "greedy":
                assert not diffs, f"greedy mismatch at {key} repeat {r}: {diffs}"
            if manifest["mode"] == "replay":
                delta = max(abs(x-y) for x,y in zip(a["chosen_logprobs"], b["chosen_logprobs"]))
                print("max absolute chosen logprob delta", delta)
        for engine in ("ft", "metal"):
            subset = [s for s in summary if s["prompt"] == key and s["backend"] == engine and s["status"] == "ok"]
            print(key, engine, "medians", {
                field: round(median(t[field] for t in subset), 4)
                for field in ("ttft_s", "decode_tps", "mlx_peak_bytes", "footprint_bytes")})
    return summary


def main():
    if not __debug__:
        raise RuntimeError("do not disable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="permit an incomplete pilot/replay and omit paired summaries")
    parser.add_argument("--require-greedy-parity", action="store_true")
    args = parser.parse_args()
    rows = [row for folder in args.folders for row in verify(
        folder, args.allow_incomplete, args.require_greedy_parity)]
    if args.csv:
        with args.csv.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
                                    lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
