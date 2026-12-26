"""Batch-one engines for the isolated, supervised worker."""

from __future__ import annotations

import io
import json
import math
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

from paired_protocol import GIB, PROMPTS, RAPID_FILES, check_source, require


def cli_args(spec, path, mode, prompt):
    return [
        "generate",
        "--backend",
        "mlx",
        "--model",
        str(path),
        "--prompt",
        prompt,
        "--max-tokens",
        "32",
        "--raw-prompt",
        "--batch-size",
        "1",
        "--profile",
        "performance",
        "--quiet-cache",
        "--residency",
        mode,
        "--moe-cache-size",
        str(spec["slots"]),
        "--cache-policy",
        spec["ft_cache_policy"],
        "--memory-limit-gb",
        str(spec["mlx_limit_gib"]),
        "--allocator-cache-mb",
        str(spec["allocator_mib"]),
        "--system-headroom-gb",
        str(spec["headroom_gib"]),
        "--expert-cache-budget-gb",
        str(spec["cache_bytes"] / GIB),
    ]


def install_metal(mx, path, cfg, budget, functions):
    from mlx_lm.utils import load

    offload, find = functions
    model, tok = load(str(path), lazy=True)
    stacks = find(model, path)
    require(
        len(stacks) == cfg["num_hidden_layers"] * 3
        and all(s.num_experts == cfg["num_experts"] for s in stacks.values()),
        "incomplete vLLM-Metal expert discovery",
    )
    from freetoken.mlx_backend import _expert_quantization, _expert_storage_bytes

    expected = _expert_storage_bytes(
        cfg["hidden_size"], cfg["moe_intermediate_size"], _expert_quantization(cfg)
    )
    require(
        all(s.expert_bytes * 3 == expected for s in stacks.values()),
        "unexpected vLLM-Metal projection bytes",
    )
    store = offload(model, stacks, budget)
    try:
        mx.eval(model.parameters())
    except BaseException:
        store.close()
        raise
    return model, tok, store


def rapid_modules(source):
    """Only the six modules required by the upstream direct-layout component."""
    check_source("rapid", source)
    sys.path.insert(0, str(source.resolve()))
    from rapid_mlx import disk_stream_patch, registry

    adapter = registry.get_adapter("qwen2_moe")
    require(
        adapter.tensor_template.layout == "direct"
        and adapter.num_experts == 60
        and adapter.streaming_forward.__module__ == "rapid_mlx.qwen2_moe_forward",
        "Rapid-MLX adapter drift",
    )
    for module in RAPID_FILES:
        name = "rapid_mlx" + ("." + module if module != "__init__" else "")
        require(
            Path(sys.modules[name].__file__).resolve()
            == source.resolve() / "rapid_mlx" / (module + ".py"),
            "wrong Rapid-MLX import",
        )
    return disk_stream_patch, adapter


def rapid_budget_gb(budget):
    # Upstream truncates int(decimal_GB * 1e9). At 55 slots ordinary division
    # rounds down by one byte, which can evict an entire additional expert.
    gb = budget / 1e9
    if int(gb * 1e9) < budget:
        gb = math.nextafter(gb, math.inf)
    require(int(gb * 1e9) == budget, "cannot represent the exact Rapid-MLX budget")
    return gb


def install_rapid(mx, path, cfg, budget, patcher):
    from mlx.utils import tree_flatten
    from mlx_lm import load

    require(
        cfg.get("model_type") == "qwen2_moe"
        and cfg.get("norm_topk_prob") is False
        and cfg.get("quantization") == {"bits": 4, "group_size": 64}
        and cfg.get("num_experts_per_tok") == 4,
        "unsupported Rapid-MLX weights",
    )
    model, tok = load(str(path), lazy=True)
    result = patcher.install(
        model, "qwen2_moe", path, cache_budget_gb=rapid_budget_gb(budget)
    )

    def close():
        patcher.uninstall(result.moe_block_cls, result.orig_call)

    try:
        require(
            result.num_moe_layers_patched == cfg["num_hidden_layers"]
            and result.cache._budget_bytes == budget,
            "incomplete Rapid-MLX install",
        )
        # Upstream needs the lazy stack objects for quantization attributes only.
        # Evaluate just the shared trunk to keep its work inside the load boundary.
        leaves = tree_flatten(model.parameters())
        trunk = [x for key, x in leaves if ".switch_mlp." not in key]
        require(
            len(leaves) - len(trunk) == 9 * cfg["num_hidden_layers"] and trunk,
            "unrecognized lazy expert layout",
        )
        mx.eval(trunk)
    except BaseException:
        close()
        raise
    return model, tok, result.cache, close


def snapshot_cache(mx, arm, cache, spec):
    """Measure retained MLX arrays. The cap excludes transient stacks and KV."""
    if arm in ("stock", "resident"):
        require(cache is None, "resident arm unexpectedly uses an offload cache")
        return None
    budget = spec["cache_bytes"]
    slots = spec["slots"]
    if arm == "ft":
        require(
            cache.cache_size == slots
            and cache.eviction_policy == spec["ft_cache_policy"],
            "FreeToken resized its cache or changed policy",
        )
        sizes = [
            sum(
                a.nbytes
                for proj in row
                for a in proj.values()
                if isinstance(a, mx.array)
            )
            for row in cache._slots.values()
        ]
        stats = dict(unit="expert", policy=cache.eviction_policy, **cache.stats())
    elif arm == "rapid":
        sizes = [
            sum(x.nbytes for proj in row.values() for x in proj.values())
            for row, _ in cache._store.values()
        ]
        require(
            cache._budget_bytes == budget
            and cache.total_bytes == sum(sizes)
            and sizes == [n for _, n in cache._store.values()],
            "expert byte counter drift",
        )
        stats = {
            "unit": "expert",
            "policy": "lru",
            "capacity": slots,
            "resident": len(sizes),
            "hits": cache.hits,
            "misses": cache.misses,
        }
    elif arm == "metal":
        require(cache._cache_bytes == budget, "projection byte cap changed")
        sizes = [
            sum(x.nbytes for x in row.values()) for row, _ in cache._entries.values()
        ]
        require(cache.bytes == sum(sizes), "projection counter drift")
        stats = {
            "unit": "projection",
            "policy": "lru",
            "capacity": slots * 3,
            "resident": len(sizes),
            "hits": cache.hits,
            "misses": cache.misses,
            "reserved_bytes": cache.reserved_bytes,
        }
    else:
        require(arm == "streamlx", "unknown arm")
        pools, reader = cache
        require(
            len(pools) == spec["layers"]
            and all(p.n_slots * len(pools) == slots for p in pools.values()),
            "pool resized",
        )
        sizes = [
            sum(a.nbytes for part in p.pool.values() for a in part.values())
            for p in pools.values()
        ]
        require(sum(sizes) == budget, "pool byte cap changed")
        stats = {
            "unit": "layer_pool",
            "policy": "lru",
            "capacity": slots,
            "resident": sum(len(p.id2slot) for p in pools.values()),
            "hits": sum(p.hits for p in pools.values()),
            "misses": sum(p.misses for p in pools.values()),
            "sweep_experts": sum(p.sweep_experts for p in pools.values()),
            "sweep_resident": sum(p.sweep_resident for p in pools.values()),
            "preadv_requested_bytes": reader.bytes_read,
            "preadv_calls": reader.reads,
        }
    if arm != "streamlx":
        require(
            len(sizes) == stats["resident"]
            and all(n * stats["capacity"] == budget for n in sizes),
            "unexpected retained row size",
        )
    require(0 < sum(sizes) <= budget, "empty or overfull cache")
    return dict(stats, cap_bytes=budget, retained_bytes=sum(sizes))


def with_model(mx, spec, job, path, source, measure, emit):
    """Run one measurement callback. FreeToken goes through ft generate.

    Only the measurement boundary and load stopwatch replace CLI functions.
    Resident uses the CLI's auto decision and refuses an offload substitution.
    """
    from freetoken import cli, mlx_backend
    from mlx_lm import utils

    arm = job["arm"]
    cfg = json.loads((path / "config.json").read_bytes())
    budget = spec["cache_bytes"]
    prompt = PROMPTS.get(job["key"], PROMPTS["en"])
    argv = cli_args(spec, path, "offload" if arm == "ft" else "auto", prompt)
    args = mlx_backend.build_parser().parse_args(argv[1:])
    decision = mlx_backend._select_residency(args, path, None, mx)
    if arm in ("stock", "resident"):
        require(decision["selected"] == "resident", "resident memory gate")
    else:
        require(
            decision["offload_expert_cache_budget_bytes"] >= budget,
            "offload budget would be clamped",
        )

    def loaded(start):
        mx.synchronize()
        emit(
            "loaded",
            load_ns=perf_counter_ns() - start,
            peak_mlx_bytes=mx.get_peak_memory(),
        )

    if arm in ("ft", "resident"):
        cache = None
        samples = []
        target = (
            (mlx_backend, "load_model_with_freetoken_cache")
            if arm == "ft"
            else (utils, "load")
        )
        load = getattr(*target)

        def timed(*pos, **kw):
            nonlocal cache
            if arm == "ft":
                require(
                    kw["expert_cache_budget_bytes"] == budget and kw["async_overlap"],
                    "wrong CLI budget or overlap policy",
                )
            start = perf_counter_ns()
            result = load(*pos, **kw)
            loaded(start)
            if arm == "ft":
                cache = result[4]
                require(
                    cache.cache_size == spec["slots"]
                    and result[7]["expert_bytes"] * cache.cache_size == budget,
                    "FreeToken cache clamped",
                )
                emit(
                    "ft_config",
                    grouped_gemv=result[7]["grouped_gemv"],
                    shard_capacity=result[6].capacity,
                    eval_interval=8,
                    overlap=True,
                )
            return result

        def observe(module, stream, model, tok, draft, parsed):
            require(
                draft is None
                and (cache is not None) == (arm == "ft")
                and parsed.raw_prompt
                and parsed.prompt == prompt
                and parsed.batch_size == 1,
                "unexpected CLI generation path",
            )
            samples.append(measure(model, tok, cache))
            return {}

        sink = io.StringIO()
        with (
            patch.object(*target, timed),
            patch.object(mlx_backend, "_generate", observe),
            redirect_stdout(sink),
        ):
            status = cli.main(argv)
        require(status == 0 and len(samples) == 1, "ft generate failed")
        report = json.loads(sink.getvalue().splitlines()[-1])
        require(
            report["residency"]["selected"]
            == ("offload" if arm == "ft" else "resident"),
            "wrong CLI residency",
        )
        return samples[0]

    if arm == "metal":
        from component import metal_functions

        check_source(arm, source)
        functions = metal_functions(source)
    elif arm == "rapid":
        patcher, _ = rapid_modules(source)
    elif arm == "streamlx":
        check_source(arm, source)
        os.environ.update(
            STREAMLX_KEEPALIVE="0", STREAMLX_EVICT="lru", STREAMLX_LOOKUP="0"
        )
        sys.path.insert(0, str(source))
        import streamlx
        from stream_adapter import load_stream
        from streamlx import integrate

        require(
            all(
                Path(m.__file__).resolve().parent == source.resolve() / "streamlx"
                for m in (streamlx, integrate)
            ),
            "wrong StreamLX import",
        )
    else:
        require(arm == "stock", "unknown engine")
    mx.set_memory_limit(spec["mlx_limit_gib"] * GIB)
    mx.set_cache_limit(spec["allocator_mib"] << 20)
    mx.reset_peak_memory()
    cache = close = None
    start = perf_counter_ns()
    if arm == "metal":
        model, tok, cache = install_metal(mx, path, cfg, budget, functions)
        close = cache.close
    elif arm == "rapid":
        model, tok, cache, close = install_rapid(mx, path, cfg, budget, patcher)
    elif arm == "streamlx":
        model, tok, pools, reader = load_stream(path, cfg, budget)
        cache, close = (pools, reader), reader.close
    else:
        model, tok = utils.load(str(path))
    try:
        loaded(start)
        return measure(model, tok, cache)
    finally:
        if close:
            close()
