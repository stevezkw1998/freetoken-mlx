"""Plan offline, supervise serial workers on an independent Mac, or verify a run."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from paired_protocol import (
    BASELINES,
    COMPONENTS,
    EXPERT,
    GIB,
    HERE,
    PHASES,
    ROOT,
    TIERS,
    ProtocolError,
    check_source,
    code_manifest,
    datafile,
    digest,
    expected_packages,
    git,
    packages,
    plan,
    require,
    schedule,
    verify_files,
)

# isort: split
from pages import residency
from safety import COOLDOWN_S, MAC_PACKAGES, exclusive, host, sample, supervise, unsafe
from summary import review


def utc():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    payload = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())


def canonical(spec):
    return plan(
        spec["ram_gib"],
        spec["weights"],
        spec["baseline"],
        spec["phase"],
        spec["slots"],
        spec["ft_cache_policy"],
    )


def validate_manifest(meta):
    spec = meta["plan"]
    require(digest(spec) == digest(canonical(spec)), "unexpected plan")
    require(meta["code"] == code_manifest(), "different local source files")
    require(
        len(meta["repo_head"]) == 40 and int(meta["repo_head"], 16) > 0, "bad revision"
    )
    validate_machine(meta["machine"], spec)
    for phase in {s["phase"] for s, _ in schedule(spec)}:
        versions, repos = expected_packages(phase)
        require(meta["packages"][phase] == versions | repos, "wrong runtime versions")
    require(
        meta["cooldown_s"] == COOLDOWN_S
        and not unsafe(meta["before_hash"], spec, None, True),
        "inadmissible preflight",
    )


def validate_machine(m, spec):
    require(
        m["arch"] == "arm64"
        and m["chip"].startswith("Apple M")
        and m["memory_bytes"] == spec["ram_gib"] * GIB
        and m["metal_packages"] == MAC_PACKAGES
        and m["python"].startswith("3.12.")
        and int(m["macos"].split(".")[0]) >= 15
        and m["build"],
        "wrong measurement environment",
    )


def verify(folder, data):
    if (folder / "refusal.json").exists():
        require(
            {p.name for p in folder.glob("*.json")} == {"refusal.json"},
            "conflicting refusal",
        )
        result = json.loads((folder / "refusal.json").read_bytes())
        spec = result["plan"]
        validate_machine(result["machine"], spec)
        reason = unsafe(result["before_hash"], spec, None, True)
        require(
            reason
            and reason == result["status"]
            and result["complete"] is False
            and result["attempted"] == 0
            and result["not_attempted"] == len(schedule(spec))
            and digest(spec) == digest(canonical(spec)),
            "invalid refusal record",
        )
        return result
    meta = json.loads((folder / "manifest.json").read_bytes())
    validate_manifest(meta)
    if (folder / "input-error.json").exists():
        require(
            {p.name for p in folder.glob("*.json")}
            == {"input-error.json", "manifest.json"},
            "unexpected attempt after input error",
        )
        failure = json.loads((folder / "input-error.json").read_bytes())
        require(
            failure["status"] in ("invalid_checkpoint", "hash_guard"),
            "invalid input error",
        )
        return {
            "status": failure["status"],
            "complete": False,
            "attempted": 0,
            "not_attempted": len(schedule(meta["plan"])),
        }
    records, previous = [], digest(meta)
    for i, f in enumerate(sorted(folder.glob("attempt-*.json"))):
        row = json.loads(f.read_bytes())
        require(
            f.name == f"attempt-{i:03}.json" and row["previous_sha256"] == previous,
            "missing, edited or reordered attempt",
        )
        previous = digest(row)
        records.append(row)
    result = review(meta["plan"], records, meta["before_hash"]["swap_used_mib"], data)
    result.update(last_sha256=previous, manifest_sha256=digest(meta))
    path = folder / "summary.json"
    if path.exists():
        require(
            digest(json.loads(path.read_bytes())) == digest(result),
            "inconsistent summary",
        )
    elif result["complete"]:
        raise ValueError("unfinalized attempt set")
    return result


def clean_env():
    env = {
        k: os.environ[k]
        for k in ("HOME", "PATH", "TMPDIR", "LANG", "LC_ALL")
        if k in os.environ
    }
    return dict(
        env,
        PYTHONNOUSERSITE="1",
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
    )


def path_or_none(path):
    return str(path.resolve()) if path else None


def sanitized(exc):
    return str(exc) if isinstance(exc, ProtocolError) else type(exc).__name__


def attempt(args, spec, job, identity, meta):
    phase = spec["phase"]
    initial = meta["before_hash"]["swap_used_mib"]
    require(code_manifest() == meta["code"], "code changed during run")
    verify_files(args.model, spec["weights"], identity)
    if spec["baseline"] in COMPONENTS:
        check_source(spec["baseline"], args.source)
    if phase.startswith("silicon"):
        check_source("silicon", args.silicon)
    ctx = {
        "parent": os.getpid(),
        "spec": spec,
        "job": job,
        "initial_swap": initial,
        "identity": identity,
        "machine": meta["machine"],
        "packages": meta["packages"][phase],
        "model_dir": path_or_none(args.model),
        "source": path_or_none(args.source),
        "silicon": path_or_none(args.silicon),
        "data": path_or_none(args.data),
        "source_hash": digest(meta["code"]),
    }
    with tempfile.TemporaryDirectory() as temp:
        state = Path(temp) / "private.json"
        write(state, ctx)
        command = [sys.executable, "-B", str(HERE / "paired_worker.py"), str(state)]
        before = residency(args.model)
        with patch.dict(os.environ, clean_env(), clear=True):
            record = supervise(command, spec, initial)
    record["pages_before"] = before
    try:
        record["pages_after"] = residency(args.model)
        verify_files(args.model, spec["weights"], identity)
        require(code_manifest() == meta["code"], "code changed during run")
        if spec["baseline"] in COMPONENTS:
            check_source(spec["baseline"], args.source)
        if phase.startswith("silicon"):
            check_source("silicon", args.silicon)
    except Exception as exc:  # noqa: BLE001 - stop on any postcheck failure
        record.update(
            reason=record["reason"] or "postcheck_failed",
            postcheck_error=sanitized(exc),
        )
    return record


def run(args, spec):
    machine = host(
        spec
    )  # Refuse Linux, Rosetta and mismatched tiers before opening a checkpoint.
    if spec["baseline"] in COMPONENTS:
        check_source(spec["baseline"], args.source)
    if spec["phase"].startswith("silicon"):
        check_source("silicon", args.silicon)
        require(args.data, "supply the frozen chat set")
        datafile(args.data, "sili-chat.json")
    if spec["phase"] == "quality":
        require(args.data, "supply the frozen quality inputs")
        datafile(args.data, "arc-easy.parquet")
        datafile(args.data, "wikitext.parquet")
    order = schedule(spec)
    versions = {s["phase"]: packages(s["phase"]) for s in [spec] + [order[0][0]]}
    folder = args.out
    require(not folder.exists(), "use a new run directory")
    with exclusive():
        initial = sample()
        reason = unsafe(initial, spec, None, launching=True)
        folder.mkdir(parents=True, exist_ok=False)
        if reason:
            result = {
                "status": reason,
                "complete": False,
                "before_hash": initial,
                "attempted": 0,
                "not_attempted": len(order),
                "plan": spec,
                "machine": machine,
            }
            write(folder / "refusal.json", result)
            return result
        meta = {
            "plan": spec,
            "machine": machine,
            "packages": versions,
            "code": code_manifest(),
            "repo_head": git(ROOT, "rev-parse", "HEAD"),
            "before_hash": initial,
            "started": utc(),
            "cooldown_s": COOLDOWN_S,
            "file_cache": "default OS cache after full SHA256 verification",
        }
        validate_manifest(meta)
        write(folder / "manifest.json", meta)
        try:

            def check_hash_pressure():
                risk = unsafe(sample(), spec, initial["swap_used_mib"], launching=True)
                require(not risk, f"hash preflight stopped: {risk}")

            identity = verify_files(
                args.model, spec["weights"], check=check_hash_pressure
            )
        except Exception as exc:
            status = (
                "hash_guard"
                if isinstance(exc, ProtocolError)
                and str(exc).startswith("hash preflight")
                else "invalid_checkpoint"
            )
            write(
                folder / "input-error.json", {"status": status, "error": sanitized(exc)}
            )
            raise
        records, previous = [], digest(meta)
        for i, (stage, job) in enumerate(order):
            if i:
                time.sleep(COOLDOWN_S)
            print(
                f"{i + 1}/{len(order)} {stage['phase']} {job['key']} {job['arm']}",
                file=sys.stderr,
                flush=True,
            )
            started = utc()
            try:
                record = attempt(args, stage, job, identity, meta)
            except (KeyboardInterrupt, Exception) as exc:  # noqa: BLE001 - retain the failed attempt
                record = {
                    "reason": "interrupted"
                    if isinstance(exc, KeyboardInterrupt)
                    else "attempt_error",
                    "error": sanitized(exc),
                    "trial": None,
                }
            record.update(
                phase=stage["phase"],
                job=job,
                previous_sha256=previous,
                started=started,
                ended=utc(),
            )
            records.append(record)
            try:
                result = review(spec, records, initial["swap_used_mib"], args.data)
            except Exception as exc:  # noqa: BLE001 - invalidate this observation
                record.update(
                    reason="invalid_measurement", validation_error=sanitized(exc)
                )
                result = review(spec, records, initial["swap_used_mib"], args.data)
            write(folder / f"attempt-{i:03}.json", record)
            previous = digest(record)
            if result["status"] != "incomplete":
                break
        result.update(last_sha256=previous, manifest_sha256=digest(meta))
        write(folder / "summary.json", result)
        return verify(folder, args.data)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="command", required=True)
    for command in ("plan", "run"):
        q = subs.add_parser(command)
        q.add_argument("--ram-gib", type=int, choices=TIERS, required=True)
        q.add_argument("--weights", choices=EXPERT, default="q4")
        q.add_argument("--baseline", choices=BASELINES, required=True)
        q.add_argument("--phase", choices=PHASES, default="pilot")
        q.add_argument("--slots", type=int, choices=(55, 96, 192))
        q.add_argument("--ft-policy", choices=("lru", "slru"), default="lru")
        if command == "run":
            q.add_argument("--model", type=Path, required=True)
            q.add_argument("--source", type=Path)
            q.add_argument("--silicon", type=Path)
            q.add_argument("--data", type=Path)
            q.add_argument("--out", type=Path, required=True)
    q = subs.add_parser("verify")
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--data", type=Path)
    args = p.parse_args(argv)
    try:
        if args.command == "verify":
            result = verify(args.out, args.data)
        else:
            spec = plan(
                args.ram_gib,
                args.weights,
                args.baseline,
                args.phase,
                args.slots,
                args.ft_policy,
            )
            if args.command == "plan":
                print(json.dumps(spec, indent=2))
                return 0
            result = run(args, spec)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0 if result["complete"] else 2
    except (ValueError, RuntimeError) as exc:
        print("Refused:", str(exc), file=sys.stderr)
    except Exception as exc:  # noqa: BLE001 - do not display arbitrary paths
        print("Refused:", type(exc).__name__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
