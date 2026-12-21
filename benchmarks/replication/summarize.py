"""Verify the frozen replay and report per-arm medians from the JSONL."""
import json
from pathlib import Path
from statistics import median
import sys

d = Path(__file__).resolve().parent
frozen = json.loads((d / "fixed_tokens.json").read_text())
rows = [json.loads(x) for x in Path(sys.argv[1]).read_text().splitlines() if x.strip()]
meta = rows.pop(0)
expected = [(block, arm) for block, order in enumerate(meta["orders"]) for arm in order]
assert meta["admitted"] and [(r["block"],r["engine"]) for r in rows] == expected, "Incomplete or reordered run"
results = {}
prompts = []
for r in rows:
    w = r["worker"]
    assert w["returncode"] == 0 and not w["stop_reason"]
    done = [e for e in w["events"] if e["event"] == "done"]
    assert len(done) == 1
    e = done[0]
    assert e["capacity"] == (55 if r["engine"] == "ft55" else 192)
    assert e["token_ids"] == frozen and len(frozen) == 32
    prompts.append(e["prompt_ids"])
    a = r["file_residency_pre"]
    assert len(a) == 2 and all(0 <= x["resident"] <= x["pages"] for x in a)
    assert 0 < e["ttft_s"] and 0 < e["tps"] and 0 < e["lifetime_peak_phys_bytes"]
    results.setdefault(r["engine"], []).append((e["ttft_s"], e["tps"], e["lifetime_peak_phys_bytes"]/2**30,
        100*sum(x["resident"] for x in a)/sum(x["pages"] for x in a),
        w["max_swap_growth_mib"], e["process_disk_read_bytes"]/2**20,
        e["stats"].get("fetched_bytes")))
assert all(x == prompts[0] for x in prompts)
print("arm       n   TTFT(s)  tok/s  peak(GiB)  pre-cache range  max swap(MiB)  disk read(MiB)  logical read(MiB)")
for arm, v in results.items():
    t, rates, mem, cache, swap, disk, logical = zip(*v)
    logical_med = f"{median(logical)/2**20:.1f}" if None not in logical else "n/a"
    print(f"{arm:9s} {len(v)} {median(t):9.3f} {median(rates):6.3f} {median(mem):10.3f}    "
          f"{min(cache):5.1f}–{max(cache):.1f}%       {max(swap):8.1f}       {median(disk):8.1f}        {logical_med}")
