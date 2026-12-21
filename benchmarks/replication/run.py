"""Run the fixed-token replay in fresh guarded workers; write a shareable JSONL."""
import argparse
import ctypes as c
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
from guard import run_guarded, snapshot

D = Path(__file__).resolve().parent
REV = "11aaad5b454a361ae33f19fb47b72bc74b3c3b55"
OMLX = "6581c2b4ccdc914665674c2d2575adae214b8942"

def admit(n):
    rows = []
    for i in range(n):
        rows.append(snapshot())
        if i < n - 1:
            time.sleep(5 if n == 7 else 1)
    good = all(None not in r.values() and r["free_pct"] >= 50 and r["pressure"] == 1
               for r in rows)
    return good and max(r["swap_used_mib"] for r in rows) - min(r["swap_used_mib"] for r in rows) < 64, rows

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Pinned Hugging Face snapshot directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--omlx", type=Path, help="Add the optional oMLX 192-slot reference arm")
    parser.add_argument("--f-nocache", action="store_true", help="Separate sensitivity run, oMLX arm only")
    args = parser.parse_args()
    if args.f_nocache and not args.omlx:
        parser.error("--f-nocache requires --omlx")
    if sys.platform != "darwin" or platform.machine() != "arm64":
        parser.error("Requires native Apple Silicon Python on macOS")
    model = args.model.resolve()
    if model.name != REV or not (model / "config.json").is_file():
        parser.error(f"Use the pinned snapshot folder named {REV}")
    shards = sorted(model.glob("model*.safetensors"))
    if len(shards) != 2 or not all(p.is_file() for p in shards):
        parser.error("Expected the two checkpoint shards")
    root = D.parents[1]
    def revision(path):
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    envpath = [str(root / "python")]
    if args.omlx:
        omlx_repo = args.omlx.resolve()
        if revision(omlx_repo) != OMLX:
            parser.error(f"Pin oMLX to {OMLX}")
        envpath.append(str(omlx_repo))
    os.environ["PYTHONPATH"] = os.pathsep.join(envpath)
    os.environ["PYTHONNOUSERSITE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    def sysctl(name):
        return subprocess.check_output(["sysctl", "-n", name], text=True).strip()
    if int(sysctl("hw.memsize")) != 16 << 30:
        parser.error("Protocol targets a 16 GiB Mac")
    orders = (("ft55", "omlx", "ft192"), ("ft192", "omlx", "ft55"),
              ("omlx", "ft55", "ft192")) if args.omlx else (
              ("ft55", "ft192"), ("ft192", "ft55"), ("ft55", "ft192"))
    with tempfile.TemporaryDirectory(prefix="ft-replay-") as tmp:
        dylib = Path(tmp) / "read_counters.dylib"
        subprocess.run(["xcrun", "clang", "-O2", "-dynamiclib", str(D / "read_counters.c"), "-o", str(dylib)], check=True)
        probe = c.CDLL(str(dylib))
        probe.residency.argtypes = [c.c_char_p, c.POINTER(c.c_uint64), c.POINTER(c.c_uint64)]
        with args.output.open("x", encoding="utf-8") as output:
            def append(record):
                output.write(json.dumps(record) + "\n")
                output.flush()
            ok, readings = admit(7)
            append({"meta": "fixed-replay-v1", "hardware": sysctl("hw.model"), "macos": platform.mac_ver()[0],
                    "python": platform.python_version(), "freetoken": revision(root),
                    "omlx": OMLX if args.omlx else None, "omlx_f_nocache": args.f_nocache,
                    "checkpoint_revision": REV, "orders": orders, "admission": readings, "admitted": ok})
            if not ok:
                raise SystemExit("Memory preflight failed. Close background apps and retry to a new output file.")
            for block, order in enumerate(orders):
                for engine in order:
                    ok, readings = admit(3)
                    if not ok:
                        append({"block": block, "engine": engine, "admission_failed": readings})
                        raise SystemExit("Memory preflight failed mid-run; partial results preserved.")
                    states = []
                    for shard in shards:
                        n, total = c.c_uint64(), c.c_uint64()
                        if probe.residency(os.fsencode(shard), c.byref(n), c.byref(total)):
                            raise RuntimeError("mincore failed")
                        states.append({"file": shard.name, "resident": n.value, "pages": total.value})
                    print(f"Block {block + 1}/3: {engine}", flush=True)
                    result = run_guarded([sys.executable, str(D / "worker.py"), engine, str(model), "en",
                                          "on" if args.f_nocache else "off", str(dylib)], 90)
                    append({"block": block, "engine": engine, "file_residency_pre": states, "worker": result})
                    if result["stop_reason"] or result["returncode"] != 0:
                        print(json.dumps(result["events"][-1:] if result["events"] else []))
                        raise SystemExit("Worker stopped or failed; partial results preserved.")
    print(f"Replay complete. Summarize with: python {D / 'summarize.py'} <your-output.jsonl>")

if __name__ == "__main__":
    main()
