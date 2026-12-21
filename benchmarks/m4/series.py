"""Serial follow-up to a reviewed pilot. Stop the series on any failed trial."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

from guard import snapshot
from protocol import HERE, MODELS, PROMPTS, manifest
from run import output, preflight


def ready(samples, floor):
    # Require a full 30 s window at normal pressure with <64 MiB swap growth.
    window = samples[-7:]
    return (len(window) == 7 and all(None not in s.values() and s["pressure"] == 1
            and s["free_pct"] >= floor for s in window)
            and max(s["swap_used_mib"] for s in window) - window[0]["swap_used_mib"] < 64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=MODELS)
    parser.add_argument("mode", choices=("offload", "stock", "resident"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("prompts", nargs="+", choices=PROMPTS)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    ram = int(output("sysctl", "-n", "hw.memsize"))
    model = manifest(args.group)
    floor = 60 if args.group == "bf16" else 45
    name = f"{args.group}-{args.mode}"
    with (args.folder / f"{name}.jsonl").open("x", encoding="utf-8") as log:
        for prompt in args.prompts:
            samples = []
            for i in range(25):
                if i:
                    time.sleep(5)
                state = snapshot()
                samples.append(state)
                check = preflight(state, model, args.mode, ram)
                eligible = not check["reason"] and ready(samples, floor)
                row = dict(utc=datetime.now(timezone.utc).isoformat(), group=args.group,
                           mode=args.mode, prompt=prompt, check=check, floor_pct=floor,
                           eligible=eligible)
                print(json.dumps(row, sort_keys=True), file=log, flush=True)
                if eligible:
                    break
                if check["reason"] in ("pressure", "missing_reading") or (
                        args.mode != "offload" and check["reason"] == "insufficient_budget"):
                    return 2
            else:
                return 2
            path = args.folder / "raw" / f"{name}-{prompt}.json"
            command = [sys.executable, str(HERE / "run.py"), args.group, args.mode, prompt, str(path)]
            if subprocess.run(command).returncode:
                return 1
            print("completed", name, prompt, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
