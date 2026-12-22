"""Offline preparation and serial M4 trials. See README before running."""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import distribution, version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

from component import LM_SHA, METAL_SHA, check_source
from pages import residency
from traces import load_trace, validate_checkpoint

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from guard import snapshot
from monitor import physical, run_guarded
from protocol import ROOT, snapshot_path
from series import ready

SETTINGS = dict(batch=1, tokens=32, kv=512, prefill=4, seed=42, eos="ignore",
                memory_limit_gib=10, allocator_mib=32, timeout_s=120, file_cache="OS default",
                free_floor_pct=55, stable_samples=7, sample_interval_s=1, max_wait_samples=91)


def schedule(phase):
    if phase == "pilot":
        return [(0, "en", b) for b in ("ft", "metal")]
    plan = []
    for repeat in range(2 if phase == "replay" else 1):
        for idx, key in enumerate(("en", "zh", "code")):
            pair = ("ft", "metal") if (idx + repeat) % 2 == 0 else ("metal", "ft")
            plan.extend((repeat, key, backend) for backend in pair)
    return plan


def output(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def metadata(source, path):
    lm_info = json.loads(distribution("mlx-lm").read_text("direct_url.json"))
    if lm_info["vcs_info"]["commit_id"] != LM_SHA or version("mlx") != "0.32.5":
        raise ValueError("install the pinned environment")
    sources = [HERE / f for f in ("compare.py", "component.py", "trial.py", "pages.py",
                                "monitor.py", "traces.py", "requirements.txt")]
    sources += [HERE.parent / f for f in ("guard.py", "series.py", "inputs.json", "prompts.json")]
    sources += [ROOT / "python/freetoken" / f for f in ("mlx_backend.py", "mlx_cache.py")]
    return dict(schema=1, commit=output("git", "rev-parse", "HEAD"),
                source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                vllm_metal=METAL_SHA, upstream_blobs=check_source(source), mlx_lm_commit=LM_SHA,
                packages={p: version(p) for p in ("mlx", "mlx-metal", "mlx-lm", "numpy",
                          "transformers", "tokenizers", "huggingface-hub", "safetensors")},
                chip=output("sysctl", "-n", "machdep.cpu.brand_string"),
                memory_bytes=int(output("sysctl", "-n", "hw.memsize")),
                macos=platform.mac_ver()[0], build=output("sw_vers", "-buildVersion"),
                python=platform.python_version(), settings=SETTINGS,
                checkpoint=validate_checkpoint(path),
                traces={k: load_trace(k) for k in ("en", "zh", "code")})


def admission():
    samples = []
    for i in range(SETTINGS["max_wait_samples"]):
        if i:
            time.sleep(SETTINGS["sample_interval_s"])
        state = snapshot()
        samples.append(state)
        if None in state.values() or state["pressure"] >= 4 or state["free_pct"] <= 25:
            break
        if ready(samples, SETTINGS["free_floor_pct"]):
            return samples, True
    return samples, False


def classify(trial):
    if trial["stop_reason"]:
        return trial["stop_reason"]
    if trial["returncode"] and trial["oom_evidence"]:
        return "oom"
    if trial["returncode"] or not trial["events"] or trial["events"][-1]["event"] != "done":
        return "failed"
    if (None in trial["after"].values() or trial["after"]["pressure"] >= 4
            or trial["after"]["free_pct"] <= 25
            or trial["after"]["swap_used_mib"] - trial["before"]["swap_used_mib"] >= 512):
        return "postflight_stop"
    return "ok"


def next_attempt(folder, name):
    """Never repeat a launched worker. Retain each refused preflight."""
    prior = sorted(folder.glob(name + "*.json"))
    for file in prior:
        row = json.loads(file.read_bytes())
        if row["status"] == "ok":
            return None
        if (row["status"] not in {"not_launched", "preflight_pressure"}
                or row.get("trial", {}).get("returncode") is not None):
            raise ValueError("a launched worker failed, review the series before starting over")
    if len(prior) > 2:
        raise ValueError("admission retry limit")
    return name if not prior else f"{name}.retry{len(prior)}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("dry-run", "pilot", "replay", "greedy"))
    parser.add_argument("--source", type=Path, required=True, help="pinned vLLM-Metal checkout")
    parser.add_argument("--out", type=Path, required=True, help="new results directory")
    parser.add_argument("--resume", action="store_true", help="continue after a refused launch only")
    args = parser.parse_args()
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("requires Apple Silicon macOS")
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    source, path = args.source.resolve(), snapshot_path("q4")
    config = metadata(source, path)
    if physical() is None:
        parser.error("physical counters unavailable")
    mode = "greedy" if args.phase == "greedy" else "replay"
    plan = [] if args.phase == "dry-run" else schedule(args.phase)
    config.update(phase=args.phase, mode=mode, plan=[list(p) for p in plan])
    if args.resume:
        original = json.loads((args.out / "manifest.json").read_bytes())
        # Only the supervisor gained resume support. Require identical worker,
        # monitor, trace, cache, engine, package, machine and schedule fields.
        original["source_sha256"]["compare.py"] = config["source_sha256"]["compare.py"]
        original["commit"] = config["commit"]
        if config != original:
            parser.error("cannot resume with changed inputs or environment")
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        with (args.out / "manifest.json").open("x") as f:
            json.dump(config, f, indent=2, sort_keys=True)
            f.write("\n")
    if args.phase == "dry-run":
        print("No inference.", config["checkpoint"], snapshot(), residency(path))
        return 0
    for index, (repeat, key, backend) in enumerate(plan):
        name = f"{index:02d}-{backend}-{key}"
        if args.resume:
            name = next_attempt(args.out, name)
            if name is None:
                continue
        print(name, "checking pressure", flush=True)
        samples, ok = admission()
        row = dict(started_utc=datetime.now(timezone.utc).isoformat(), index=index, repeat=repeat,
                   prompt=key, backend=backend, admission=samples, status="not_launched")
        if args.resume:
            row.update(resumed_commit=config["commit"], driver_sha256=config["source_sha256"]["compare.py"])
        if ok:
            row["pages_before"] = residency(path)
            command = [sys.executable, str(HERE / "trial.py"), backend, mode, key, str(source),
                       str(config["checkpoint"]["budget_bytes"])]
            trial = run_guarded(command, SETTINGS["timeout_s"])
            row.update(trial=trial, pages_after=residency(path), status=classify(trial))
        with (args.out / (name + ".json")).open("x") as f:
            json.dump(row, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
        print(name, row["status"], flush=True)
        if row["status"] != "ok":
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
