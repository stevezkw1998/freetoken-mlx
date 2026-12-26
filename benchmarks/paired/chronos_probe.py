"""Read-only registration and archive audit. Never creates or submits a result."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

from paired_protocol import check_source, git, require


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    source = p.parse_args().source.resolve()
    pin = check_source("chronos", source)
    require(
        not git(source, "status", "--porcelain", "--", "results/submitted"),
        "modified archive",
    )
    sys.path.insert(0, str(source))
    from mlx_chronos import engines, protocol
    from mlx_chronos.submit import SubmissionError, load_publishable_result

    require(
        Path(engines.__file__).resolve().parent == source / "mlx_chronos",
        "wrong source",
    )
    names = ("freetoken-mlx", "generic", "openai")
    for name in names:
        try:
            engines.get_engine(name)
        except ValueError:
            continue
        raise ValueError("registry changed, review integration")
    versions, outcomes = Counter(), Counter()
    dry_runs = []
    for file in sorted((source / "results/submitted").glob("*.json")):
        data = json.loads(file.read_bytes())
        v = data["meta"]["benchmark_protocol"]["version"]
        versions[v] += 1
        try:
            load_publishable_result(file)
        except SubmissionError:
            outcomes["rejected_as_new"] += 1
            continue
        # Use only the upstream dry-run branch, with its own update check disabled.
        command = [
            sys.executable,
            "-B",
            "-m",
            "mlx_chronos.cli",
            "submit",
            "--file",
            str(file),
            "--dry-run",
        ]
        process = subprocess.run(
            command,
            cwd=source,
            check=False,
            capture_output=True,
            timeout=15,
            env={**os.environ, "MLX_CHRONOS_DISABLE_UPDATE_CHECK": "1"},
        )
        require(
            process.returncode == 0
            and b"Dry run only" in (process.stdout + process.stderr),
            "upstream dry run did not confirm local validation",
        )
        dry_runs.append({"protocol": v, "engine": data["engine"]["name"]})
        outcomes["passing_as_new"] += 1
    require(versions and dry_runs, "missing published archive or passing control")
    print(
        json.dumps(
            {
                "pin": pin,
                "engines": sorted(engines.ENGINES),
                "unregistered": names,
                "current_protocol": protocol.BASELINE_PROTOCOL_VERSION,
                "accepted_protocols": sorted(protocol.PUBLIC_PROTOCOL_VERSIONS),
                "archived_records": versions,
                "validation": outcomes,
                "dry_runs_of_existing_controls": dry_runs,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
