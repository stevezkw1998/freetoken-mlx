"""Recompute published timing, hashes and capacities from the original events."""

import json
import math
from pathlib import Path
import sys

from protocol import HERE, PROMPTS, ROOT, SETTINGS, sha256


def ids_hash(ids):
    return sha256(json.dumps(ids, separators=(",", ":")).encode("ascii"))


def check(record):
    reference = json.loads((HERE / "inputs.json").read_bytes())["snapshots"][record["group"]]
    assert record["settings"] == SETTINGS and record["model"] == reference["model"]
    for name, digest in record["sources_sha256"].items():
        folder = ROOT / "python/freetoken" if name.startswith("mlx_") else HERE
        assert sha256((folder / name).read_bytes()) == digest, name
    assert record["prompt_sha256"] == sha256(PROMPTS[record["prompt"]].encode())
    if record["status"] == "not_launched":
        assert "trial" not in record and record["preflight"]["reason"]
        return None
    trial = record["trial"]
    events = {e["event"]: e for e in trial["events"]}
    if record["status"] != "ok":
        assert trial["stop_reason"] or trial["returncode"] or "done" not in events
        return None
    assert trial["returncode"] == 0 and not trial["stop_reason"]
    inputs, done = events["input"], events["done"]
    for key, value in reference["prompts"][record["prompt"]].items():
        assert inputs[key] == value
    assert inputs["prompt_sha256"] == record["prompt_sha256"]
    assert inputs["prompt_ids_sha256"] == ids_hash(inputs["prompt_ids"])
    assert done["token_ids_sha256"] == ids_hash(done["token_ids"])
    times = done["offsets_ns"]
    assert len(times) == len(done["token_ids"]) == done["generated_tokens"] == SETTINGS["tokens"]
    tokens = [e for e in trial["events"] if e["event"] == "token"]
    assert [e["token_id"] for e in tokens] == done["token_ids"]
    assert [e["offset_ns"] for e in tokens] == times
    assert times[0] > 0 and all(x < y for x, y in zip(times, times[1:]))
    assert math.isclose(events["first"]["ttft_s"], times[0] / 1e9)
    assert math.isclose(done["steady_tps"], (len(times) - 1) * 1e9 / (times[-1] - times[0]))
    assert events["loaded"]["load_s"] > 0 and done["peak_mlx_bytes"] > 0 and done["peak_rss_bytes"] > 0
    if record["mode"] == "offload":
        capacity = done["cache"]["capacity"]
        assert capacity == events["loaded"]["initial_capacity"]
        assert capacity == {"bf16": 15, "q4": 55}[record["group"]]
        assert done["cache"]["loads"] > 0
    return inputs["prompt_ids_sha256"]


def main(folder):
    seen = {}
    paths = sorted(folder.glob("*.json"))
    assert paths
    for path in paths:
        record = json.loads(path.read_bytes())
        key = record["prompt"]
        digest = check(record)
        if digest:
            assert seen.setdefault(key, digest) == digest
        trial = record.get("trial")
        if trial is None:
            print(path.name, record["status"])
            continue
        events = {e["event"]: e for e in trial["events"]}
        before, after = trial["before"]["swap_used_mib"], trial["after"]["swap_used_mib"]
        print(path.name, record["status"], f"system swap MiB {before} -> {after}", end=" ")
        if digest:
            done = events["done"]
            print(f"load {events['loaded']['load_s']:.3f}s, TTFT {events['first']['ttft_s']:.3f}s,"
                  f" {done['steady_tps']:.3f} tok/s, MLX {done['peak_mlx_bytes']/2**30:.3f} GiB,"
                  f" RSS {done['peak_rss_bytes']/2**30:.3f} GiB")
        else:
            print("token events", sum(e["event"] == "token" for e in trial["events"]))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run the verifier without -O")
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "raw")
