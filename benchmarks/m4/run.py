#!/usr/bin/env python3
"""Collect one guarded attempt. Run serially on an Apple Silicon Mac."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

from guard import run_guarded, snapshot
from protocol import HERE, MODELS, PROMPTS, ROOT, SETTINGS, manifest, sha256

sys.path.insert(0, str(ROOT / "python"))


def preflight(state: dict, model: dict, mode: str, ram: int) -> dict:
    """Mirror the backend's resident or dense+expert reserve, before MLX starts."""
    if mode == "offload":
        required = int(model["dense_bytes"] * 1.1) + ((512 + SETTINGS["expert_mib"]) << 20)
    else:
        required = int(model["checkpoint_bytes"] * 1.05) + (512 << 20)
    usable = min(
        SETTINGS["memory_gib"] << 30,
        max(0, ram * (state["free_pct"] or 0) // 100 - (SETTINGS["headroom_gib"] << 30)),
    )
    reason = None
    if None in state.values():
        reason = "missing_reading"
    elif state["pressure"] >= 4 or state["free_pct"] <= 20:
        reason = "pressure"
    elif required > usable:
        reason = "insufficient_budget"
    elif mode != "offload" and state["pressure"] != 1:
        reason = "resident_pressure"
    return dict(readings=state, required_bytes=required, budget_bytes=usable, reason=reason)


def output(*args: str) -> str:
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=MODELS)
    parser.add_argument("mode", choices=("stock", "offload", "resident"))
    parser.add_argument("prompt", choices=PROMPTS)
    parser.add_argument("output", type=Path, help="new JSON file, never overwritten")
    args = parser.parse_args()
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("requires Apple Silicon macOS")
    if args.output.exists():
        parser.error("choose a new output file")
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    model = manifest(args.group)
    ram = int(output("sysctl", "-n", "hw.memsize"))
    chip = output("sysctl", "-n", "machdep.cpu.brand_string")
    hardware = dict(chip=chip, memory_bytes=ram, macos=platform.mac_ver()[0],
                    build=output("sw_vers", "-buildVersion"), arch=platform.machine())
    packages = {p: version(p) for p in (
        "mlx", "mlx-metal", "mlx-lm", "transformers", "tokenizers", "huggingface-hub",
        "safetensors", "numpy", "freetoken",
    )}
    record = {
        "schema": 1, "started_utc": datetime.now(timezone.utc).isoformat(),
        "group": args.group, "mode": args.mode, "prompt": args.prompt,
        "commit": output("git", "rev-parse", "HEAD"),
        "sources_sha256": {p.name: sha256(p.read_bytes()) for p in (
            HERE / "prompts.json", HERE / "protocol.py", HERE / "guard.py",
            HERE / "run.py", HERE / "worker.py", ROOT / "python/freetoken/mlx_backend.py",
            ROOT / "python/freetoken/mlx_cache.py",
        )},
        "hardware": hardware, "python": platform.python_version(), "packages": packages,
        "model": model, "settings": SETTINGS,
        "prompt_sha256": sha256(PROMPTS[args.prompt].encode("utf-8")),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        check = preflight(snapshot(), model, args.mode, ram)
        record["preflight"] = check
        if check["reason"]:
            record["status"] = "not_launched"
        else:
            command = [sys.executable, str(HERE / "worker.py"), args.group, args.mode, args.prompt]
            trial = run_guarded(command, SETTINGS["timeout_s"])
            record["trial"] = trial
            events = {e.get("event"): e for e in trial["events"]}
            if trial["stop_reason"]:
                record["status"] = trial["stop_reason"]
            elif trial["returncode"] and trial["oom_evidence"]:
                record["status"] = "oom"
            elif trial["returncode"] or events.get("done", {}).get("generated_tokens") != SETTINGS["tokens"]:
                record["status"] = "failed"
            else:
                record["status"] = "ok"
        json.dump(record, out, indent=2, ensure_ascii=False, sort_keys=True)
        out.write("\n")
    print(args.group, args.mode, args.prompt, record["status"], check, flush=True)
    return 0 if record["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
