"""Frozen local comparison plan. Imports only the standard library."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
M4 = HERE.parent / "m4"
sys.path[:0] = [str(ROOT / "python"), str(M4), str(M4 / "metal")]

SNAPSHOTS = json.loads((M4 / "inputs.json").read_bytes())["snapshots"]
PROMPTS = json.loads((M4 / "prompts.json").read_bytes())
PINS = {
    "huck": ("mlx_moe_offload", "df04c001b8fc4ace51730dd6877ef01b4cf53bff"),
    "rapid": ("rapid_mlx", "022f1f90a5797d56ace082342f348bbe4ede607f"),
    "gguf": ("tools/llama-bench", "9835ebd03ce75497e8c6ab04397d1ef4a5c47ebe"),
    "chronos": ("mlx_chronos", "83b2c9a957e24583a08b8fc94dead23e8cb70330"),
    "vlm": ("mlx_vlm/moe_offload.py", "a1d023773434adafc01e065689e3ad566d53497d"),
    "metal": ("vllm_metal", "23112426d13b0443c841b757376ae10f5d1a4e04"),
    "streamlx": ("streamlx", "a4e63fd4eeb22c9ce2c907e89d889a58a03ef961"),
    "silicon": ("scripts/benchmark.py", "f82eafc4bf45fb460f778081682b7226291ddceb"),
}
LM = "4cfc6478473b0668ede3eb0cc93f2a9181a15052"
EVAL = "65a25f43a712bceced763bcb2a1e31e16936253f"
GIB = 1 << 30
EXPERT = {"q4": 4_866_048, "bf16": 17_301_504}
TIERS = (16, 48, 64, 256)
BASELINES = ("stock", "resident", "metal", "streamlx", "rapid")
COMPONENTS = ("metal", "streamlx", "rapid")
RAPID_FILES = (
    "__init__",
    "disk_stream_patch",
    "expert_cache",
    "offset_reader",
    "registry",
    "qwen2_moe_forward",
)
CHAT_CASES = {
    "chat-0": (
        0,
        325,
        64,
        "78675686a1cb4e6e9f60998b4f6c224dbe01a7cd4d2520d1cb9a87a43f9f6c38",
    ),
    "chat-6": (
        6,
        49,
        256,
        "14e5aabb9da17a0d5521233f97307acca8c3fe63cce61b73db40be5a9433c4f6",
    ),
    "chat-8": (
        8,
        72,
        64,
        "93b5cc426ef7f1893aa3bab51d458dc7256e27cdaf1e6f4cb8f9a0df62077f6b",
    ),
    "chat-13": (
        13,
        209,
        256,
        "b5eb59e2dfa0a8fc206e112f8b93c04ee5a67c6876af7e6d3825528fbaa2aa0a",
    ),
}
PHASES = (
    "pilot",
    "quality",
    "replay",
    "apple",
    "apple-long",
    "silicon",
    "silicon-panel",
)
DATA = {
    "wikitext.parquet": (
        (
            "Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/"
            "wikitext-2-raw-v1/test-00000-of-00001.parquet"
        ),
        "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
    ),
    "arc-easy.parquet": (
        (
            "allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/"
            "ARC-Easy/test-00000-of-00001.parquet"
        ),
        "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177",
    ),
    "sili-agent.json": (
        (
            "windchimeran/SiliconBench/resolve/3e9fa20c6fc6de333c5cb40e5da46d001194443c/"
            "agent_benchmark_prompts.json"
        ),
        "76d3ff55f4026a50679fd60becd07a9cad93549dc46d98a59bcd642c90d0f81e",
    ),
    "sili-chat.json": (
        (
            "windchimeran/SiliconBench/resolve/3e9fa20c6fc6de333c5cb40e5da46d001194443c/"
            "chat_benchmark_prompts.json"
        ),
        "3bd0cb44d6719032c4019a49df611cda2b3e0d7694affda3b47fdfc304ffeddd",
    ),
}
WINDOWS_SHA = "364c8928a445a227410c77f4c95e736ad9eb649f0d3c99306b1f34b6012ec14e"


class ProtocolError(ValueError):
    """A local validation message suitable for sanitized failure records."""


def require(condition, reason):
    if not condition:
        raise ProtocolError(reason)


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def digest(obj):
    value = json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False)
    return hashlib.sha256(value.encode()).hexdigest()


def sha(path, check=None):
    with path.open("rb") as f:
        if check is None:
            return hashlib.file_digest(f, "sha256").hexdigest()
        h = hashlib.sha256()
        total = 0
        while chunk := f.read(1 << 20):
            h.update(chunk)
            total += len(chunk)
            if total >= 256 << 20:
                check()
                total = 0
        check()
        return h.hexdigest()


def datafile(directory, name):
    path = directory / name
    require(sha(path) == DATA[name][1], f"wrong pinned file: {name}")
    return path


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def check_source(which, path):
    subtree, commit = PINS[which]
    require(path and (path / subtree).exists(), f"missing {which} checkout")
    require(git(path, "rev-parse", "HEAD") == commit, f"wrong {which} commit")
    paths = (
        [f"rapid_mlx/{name}.py" for name in RAPID_FILES]
        if which == "rapid"
        else [subtree]
    )
    require(
        not git(path, "status", "--porcelain", "--", *paths), f"modified {which} source"
    )
    return commit


def expected_packages(phase):
    expected = {
        "mlx": "0.32.5",
        "numpy": "2.4.6",
        "tokenizers": "0.23.3",
        "transformers": "5.25.1",
        "safetensors": "0.8.0",
        "psutil": "7.2.2",
    }
    repos = {"mlx-lm": LM}
    if phase == "quality":
        expected["pyarrow"] = "25.0.1"
        repos["lm-eval"] = EVAL
    if phase.startswith("silicon"):
        expected["aiohttp"] = "3.14.5"
    return expected, repos


def packages(phase):
    expected, repos = expected_packages(phase)
    for name, version in expected.items():
        require(metadata.version(name) == version, f"incorrect {name} version")
    for name, commit in repos.items():
        info = json.loads(
            metadata.distribution(name).read_text("direct_url.json") or "{}"
        )
        require(
            info.get("vcs_info", {}).get("commit_id") == commit, f"incorrect {name} pin"
        )
        expected[name] = commit
    return expected


def fileset(weights):
    model = SNAPSHOTS[weights]["model"]
    index = (
        {
            "model.safetensors.index.json": "ece1b223efe32f4349d0dfa2a522249ac10bcb89369ed25b222c35175cd90b53"
        }
        if weights == "bf16"
        else {}
    )
    return (
        model["files_sha256"]
        | index
        | {s["file"]: s["hf_blob_id"] for s in model["shards"]}
    )


def verify_files(path, weights, previous=None, check=None):
    """Hash once before measurement. Recheck size and file identity between workers."""
    expected = fileset(weights)
    model = SNAPSHOTS[weights]["model"]
    require(
        {f.name for f in path.glob("*.safetensors")}
        == {s["file"] for s in model["shards"]},
        "wrong model shards",
    )
    # A local extension can silently alter tokenizer or model behavior.
    extra = {
        p.name
        for p in path.iterdir()
        if p.suffix in (".py", ".json", ".jinja", ".tiktoken", ".model")
        and p.name not in expected
    }
    require(
        not extra, "unexpected executable code, config, template or tokenizer assets"
    )
    files = {}
    for name, hashed in expected.items():
        p = path / name

        def identity(p=p):
            st = p.stat()
            return [st.st_size, st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns]

        before = identity()
        if previous is None or not name.endswith(".safetensors"):
            if name.endswith(".safetensors"):
                listed = next(r for r in model["shards"] if r["file"] == name)
                require(before[0] == listed["bytes"], "wrong shard size")
            require(
                sha(p, check if name.endswith(".safetensors") else None) == hashed
                and before == identity(),
                f"file integrity: {name}",
            )
        files[name] = before
    if previous is not None:
        require(previous == files, "snapshot changed after initial verification")
    cfg = json.loads((path / "config.json").read_bytes())
    require(
        cfg.get("model_type") == "qwen2_moe"
        and cfg.get("num_hidden_layers") == 24
        and cfg.get("num_experts") == 60
        and cfg.get("num_experts_per_tok") == 4
        and cfg.get("norm_topk_prob") is False
        and cfg.get("quantization") == model["quantization"],
        "unsupported router or quantization",
    )
    return files


def plan(ram, weights, baseline, phase, slots=None, policy="lru"):
    require(
        ram in TIERS
        and weights in EXPERT
        and baseline in BASELINES
        and phase in PHASES,
        "unsupported configuration",
    )
    require(
        weights == "q4" or ram >= 64,
        "BF16 protocol requires an independent 64+ GiB host",
    )
    require(
        weights == "q4" or phase in ("pilot", "quality"),
        "BF16 limited to parity and quality diagnostics",
    )
    require(
        weights == "q4" or baseline != "streamlx", "StreamLX adapter only supports Q4"
    )
    require(
        baseline != "rapid" or (ram >= 48 and weights == "q4"),
        "Rapid-MLX component requires Q4 and 48+ GiB",
    )
    require(baseline in COMPONENTS or ram >= 48, "no resident arms on 16 GiB")
    require(phase != "replay" or weights == "q4", "replay reference is Q4 only")
    require(
        not phase.startswith("silicon") or (ram >= 48 and weights == "q4"),
        "SiliconBench pilot requires 48+ GiB and the Q4 chat template",
    )
    require(
        phase != "apple-long" or (ram >= 64 and weights == "q4"),
        "long Apple shape requires 64+ GiB and Q4",
    )
    require(
        phase not in ("apple", "quality") or ram >= 48,
        "only short pilot or replay on 16 GiB",
    )
    require(
        policy in ("lru", "slru") and (policy == "lru" or weights == "q4"),
        "secondary SLRU arm requires Q4",
    )
    if slots is None:
        slots = 55 if baseline != "streamlx" else 96
    require(slots in (55, 96, 192), "unsupported cache size")
    require(
        slots >= 96 or baseline != "streamlx", "StreamLX needs at least 24 x 4 slots"
    )
    require(slots == 55 or weights == "q4", "only 55 slots in BF16")
    require(ram >= 48 or slots <= 96, "avoid the larger cache on a 16 GiB host")
    cap = 8 if ram == 16 else (12 if weights == "q4" else 36)
    # One process at a time. Each performance worker also repeats once with
    # a new KV cache. Counterbalance the two orders within every prompt.
    keys = {
        "quality": ["wiki", "arc"],
        "apple": ["apple"],
        "apple-long": ["apple-long"],
        "silicon": ["chat-0"],
        "silicon-panel": list(CHAT_CASES),
    }.get(phase, list(PROMPTS))
    repetitions = (
        4 if phase in ("replay", "apple", "apple-long", "silicon-panel") else 1
    )
    jobs = []
    for i in range(repetitions):
        for j, key in enumerate(keys):
            arms = ["ft", baseline]
            if (i in (1, 2)) ^ (j % 2 == 1):
                arms.reverse()
            for arm in arms:
                jobs.append({"key": key, "round": i, "arm": arm})
    workloads = {
        "pilot": {
            "prompt": "raw en/zh/code",
            "generated": 32,
            "sampler": "greedy",
            "eos": "count",
            "repeats": 1,
        },
        "quality": {
            "wikitext_windows": 16,
            "scored_per_window": 32,
            "arc_easy_questions": 16,
            "scoring": "conditional log likelihood",
            "repeats": 1,
        },
        "replay": {
            "prompt": "raw en/zh/code",
            "generated": 32,
            "sampler": "forced",
            "eos": "count",
            "repeats": 2,
        },
        "apple": {
            "prompt": 32,
            "generated": 32,
            "sampler": "greedy",
            "eos": "disabled",
            "repeats": 2,
        },
        "apple-long": {
            "prompt": 2048,
            "generated": 128,
            "sampler": "greedy",
            "eos": "disabled",
            "repeats": 2,
        },
        "silicon-panel": {
            "cases": {
                key: {"prompt": row[1], "max_generated": row[2], "input_sha256": row[3]}
                for key, row in CHAT_CASES.items()
            },
            "sampler": "greedy",
            "eos": "stop",
            "repeats": 2,
        },
        "silicon": {
            "prompt": 325,
            "max_generated": 64,
            "sampler": "greedy",
            "eos": "stop",
            "repeats": 2,
        },
    }
    gate = phase not in ("pilot", "quality")
    return {
        "protocol": "paired-v1",
        "workload": workloads[phase],
        "gate_workers": 6 if gate else 0,
        "total_workers": len(jobs) + (6 if gate else 0),
        "ram_gib": ram,
        "weights": weights,
        "baseline": baseline,
        "phase": phase,
        "slots": slots,
        "cache_bytes": slots * EXPERT[weights],
        "mlx_limit_gib": cap,
        "allocator_mib": 32,
        "headroom_gib": 4 if ram == 16 else 8,
        "model": SNAPSHOTS[weights]["model"]["repo"],
        "revision": SNAPSHOTS[weights]["model"]["revision"],
        "source_lm": LM,
        "source_baseline": PINS[baseline][1] if baseline in PINS else LM,
        "source_client": PINS["silicon"][1] if phase.startswith("silicon") else None,
        "checkpoint_files_digest": digest(fileset(weights)),
        "batch": 1,
        "concurrency": 1,
        "layers": 24,
        "experts_per_layer": 60,
        "routed": 4,
        "norm_topk_prob": False,
        "prefill_step": 4,
        "ft_cache_policy": policy,
        "seed": 0 if phase.startswith("apple") else 42,
        "kv_cap_tokens": 512
        if phase in ("pilot", "replay", "silicon", "silicon-panel")
        else None,
        "jobs": jobs,
        "trials_per_key": repetitions,
    }


def stages(spec):
    if spec["gate_workers"]:
        yield plan(
            spec["ram_gib"],
            spec["weights"],
            spec["baseline"],
            "pilot",
            spec["slots"],
            spec["ft_cache_policy"],
        )
    yield spec


def schedule(spec):
    return [(stage, job) for stage in stages(spec) for job in stage["jobs"]]


def code_manifest():
    sources = sorted(HERE.glob("*.py")) + sorted(HERE.glob("requirements*.txt"))
    sources += [
        M4 / name for name in ("guard.py", "inputs.json", "prompts.json", "protocol.py")
    ]
    sources += [
        M4 / "metal" / name
        for name in ("component.py", "trial.py", "traces.py", "monitor.py", "pages.py")
    ]
    sources += [
        M4 / "raw" / name
        for name in (
            "02-q4-offload-en.json",
            "q4-offload-zh.json",
            "q4-offload-code.json",
        )
    ]
    sources += [
        ROOT / "python/freetoken" / name
        for name in ("cli.py", "mlx_backend.py", "mlx_cache.py", "expert_banks.py")
    ]
    return {str(p.relative_to(ROOT)): sha(p) for p in sources}
