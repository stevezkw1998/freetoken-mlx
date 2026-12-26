"""List or fetch only the pinned public research dependencies. Never install them."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from paired_protocol import HERE, PINS, git, require

INDEX = json.loads((HERE / "sources.json").read_bytes())
# Git sparse checkout patterns, scoped to the subtrees consumed by the probes.
DEPENDENCIES = {
    "metal": ("vllm-project/vllm-metal", ["/vllm_metal/"]),
    "streamlx": ("srcterm/streamlx", ["/streamlx/"]),
    "rapid": ("raullenchai/Rapid-MLX", ["/rapid_mlx/"]),
    "vlm": (
        "Blaizzy/mlx-vlm",
        [
            "/mlx_vlm/moe_offload.py",
            "/mlx_vlm/models/",
            "/mlx_vlm/quant_utils.py",
            "/mlx_vlm/quantization/",
        ],
    ),
    "huck": ("huckiyang/mlx-moe-offload", ["/mlx_moe_offload/"]),
    "chronos": (
        "igurss/mlx-chronos",
        ["/mlx_chronos/", "/results/submitted/", "/pyproject.toml"],
    ),
    "silicon": (
        "WindChimeRan/SiliconBench",
        [
            "/scripts/benchmark.py",
            "/results/**/*.json",
            "/correctness/**/*.json",
            "/correctness/scripts/",
        ],
    ),
    "llmcheck": (
        "Humanoid-Intel/llmcheck-data",
        ["/data/benchmarks.json", "/tools/LICENSE"],
    ),
    "mac": ("enescingoz/mac-llm-bench", ["/results/**/*.json"]),
    "alex": ("AlexHiesch/apple-silicon-llm-bench", ["/results/**/*.csv"]),
    "odysa": ("odysa/mlx-inference-bench", ["/results-smoke/results.csv"]),
    "mtp": ("mganesh1610/apple-silicon-mlx-mtp-benchmark", ["/results/**/*.json"]),
}


def fetch(root, name, pin, paths):
    dest = root / name.replace("/", "_")
    dest.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1"}

    def run(*args):
        subprocess.run(
            ["git", "-C", str(dest), *args], check=True, timeout=300, env=env
        )

    run("init", "-q")
    run("remote", "add", "origin", f"https://github.com/{name}.git")
    run("fetch", "-q", "--no-tags", "--depth=1", "--filter=blob:none", "origin", pin)
    run(
        "sparse-checkout",
        "set",
        "--no-cone",
        "/README.md",
        "/LICENSE*",
        "/NOTICE*",
        *paths,
    )
    run("switch", "--detach", "-q", pin)
    require(
        git(dest, "rev-parse", "HEAD") == pin
        and not git(dest, "status", "--porcelain"),
        "source verification failed",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("targets", nargs="+", choices=tuple(DEPENDENCIES))
    p.add_argument(
        "--fetch-into",
        type=Path,
        help="opt in to GitHub reads and new local directories",
    )
    args = p.parse_args()
    for key in dict.fromkeys(args.targets):
        repo, paths = DEPENDENCIES[key]
        pin = INDEX[repo]["commit"]
        if key in PINS:
            require(pin == PINS[key][1], "inconsistent pin")
        print(key, INDEX[repo]["tree"], flush=True)
        if args.fetch_into:
            fetch(args.fetch_into, repo, pin, paths)


if __name__ == "__main__":
    main()
