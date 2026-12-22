"""The upstream offload component only. No vLLM engine, server or scheduler."""

import logging
from pathlib import Path
import subprocess
import sys
from types import ModuleType

METAL_SHA = "c867ff5a1cd5e5e1b04178bf3f21cd49bdcfdc64"
LM_SHA = "4cfc6478473b0668ede3eb0cc93f2a9181a15052"


def check_source(path: Path):
    """Require the unmodified upstream checkout, including the imported modules."""
    def git(*args):
        return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()

    if git("rev-parse", "HEAD") != METAL_SHA or git("status", "--porcelain", "--", "vllm_metal"):
        raise ValueError("wrong or modified vLLM-Metal checkout")
    return {name: git("rev-parse", f"HEAD:vllm_metal/{name}.py")
            for name in ("__init__", "moe_offload", "safetensors_offload", "utils", "hub")}


def metal_functions(path: Path):
    # Only the two dependencies of moe_offload on the serving package.
    # Load all storage, switching, reading, quantization and cache code upstream.
    logger = ModuleType("vllm.logger")
    logger.init_logger = logging.getLogger
    math_utils = ModuleType("vllm.utils.math_utils")
    math_utils.cdiv = lambda n, d: -(-n // d)
    # The worker has no vLLM runtime. Remove only the two temporary names,
    # retaining mlx-lm modules loaded during import (class identity matters).
    helpers = {"vllm.logger": logger, "vllm.utils.math_utils": math_utils}
    if helpers.keys() & sys.modules.keys():
        raise RuntimeError("use the isolated component environment")
    sys.path.insert(0, str(path))
    sys.modules.update(helpers)
    try:
        from vllm_metal import moe_offload, safetensors_offload
        from mlx_lm.models.qwen2_moe import SwitchGLU
        if moe_offload.SwitchGLU is not SwitchGLU:
            raise RuntimeError("mlx-lm class identity mismatch")
        for mod in (moe_offload, safetensors_offload):
            if Path(mod.__file__).resolve().parent != path.resolve() / "vllm_metal":
                raise RuntimeError("wrong import origin")
        return moe_offload.offload_experts, safetensors_offload.find_expert_stacks
    finally:
        for name in helpers:
            del sys.modules[name]
        sys.path.pop(0)


def install_metal(mx, path, budget, load, functions):
    offload, find = functions
    model, tok = load(str(path), lazy=True)
    stacks = find(model, path)
    if len(stacks) != 72 or any(s.num_experts != 60 or 165 * s.expert_bytes != budget
                                for s in stacks.values()):
        raise ValueError("unexpected expert layout or projection size")
    store = offload(model, stacks, budget)
    if store._cache_bytes != budget:
        raise ValueError("wrong projection budget")
    mx.eval(model.parameters())
    return model, tok, store


def cache_record(mx, backend, cache, budget):
    """Check actual retained projection arrays, counting data, scales and biases."""
    if backend == "ft":
        stats = cache.stats()
        rows = list(cache._slots.values())
        sized = [sum(a.nbytes for p in row for a in p.values() if isinstance(a, mx.array))
                 for row in rows]
        if stats["capacity"] != 55 or len(sized) != 55 or any(n * 55 != budget for n in sized):
            raise ValueError("FreeToken cache resized or not full")
        result = dict(unit="expert", policy=cache.eviction_policy, **stats)
    else:
        sized = [sum(a.nbytes for a in row.values()) for row, _ in cache._entries.values()]
        if cache._cache_bytes != budget or cache.bytes != budget or len(sized) != 165:
            raise ValueError("vLLM-Metal cache mismatch")
        result = dict(unit="projection", policy="lru", resident=len(sized),
                      hits=cache.hits, misses=cache.misses, reserved_bytes=cache.reserved_bytes)
    if sum(sized) != budget:
        raise ValueError("retained tensor budget mismatch")
    return dict(result, retained_bytes=sum(sized))
