"""Private fresh-process worker. Always launch through run.py for safety."""

from __future__ import annotations

import contextlib
import io
import json
import resource
import sys
from time import perf_counter_ns
import traceback
from unittest.mock import patch

from protocol import PROMPTS, ROOT, SETTINGS, sha256, snapshot_path

sys.path.insert(0, str(ROOT / "python"))
OUT = sys.stdout


def emit(event, **fields):
    print(json.dumps(dict(event=event, **fields), separators=(",", ":")), file=OUT, flush=True)


def ids_hash(ids):
    return sha256(json.dumps(ids, separators=(",", ":")).encode("ascii"))


def decode(mx, model, tokenizer, text, cache=None):
    """Use the same token-yield boundary on both engines, including any EOS."""
    from mlx_lm.generate import generate_step

    ids = tokenizer.encode(text, add_special_tokens=False)
    prompt = mx.array(ids)
    mx.eval(prompt)
    emit("input", prompt_ids=ids, prompt_sha256=sha256(text.encode()),
         prompt_ids_sha256=ids_hash(ids), eos_ids=sorted(tokenizer.eos_token_ids))
    mx.random.seed(SETTINGS["seed"])
    options = dict(max_tokens=SETTINGS["tokens"], max_kv_size=SETTINGS["kv_size"],
                   prefill_step_size=SETTINGS["prefill"])
    tokens, offsets = [], []
    initial = cache.cache_size if cache is not None else None
    start = perf_counter_ns()
    for token, _ in generate_step(prompt, model, **options):
        elapsed = perf_counter_ns() - start
        offsets.append(elapsed)
        tokens.append(token)
        emit("token", token_id=token, offset_ns=elapsed)
        if len(tokens) == 1:
            emit("first", ttft_s=elapsed / 1e9)
    mx.synchronize()
    if len(tokens) != SETTINGS["tokens"]:
        raise ValueError("short generation")
    if cache is not None and cache.cache_size != initial:
        emit("capacity_changed", final_capacity=cache.cache_size)
        raise ValueError("resized cache")
    emit("done", generated_tokens=len(tokens), token_ids=tokens,
         token_ids_sha256=ids_hash(tokens), offsets_ns=offsets,
         steady_tps=(len(tokens) - 1) * 1e9 / (offsets[-1] - offsets[0]),
         peak_mlx_bytes=mx.get_peak_memory(),
         peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
         cache=cache.stats() if cache is not None else None)
    return {"generated_tokens": len(tokens), "elapsed_seconds": offsets[-1] / 1e9}


def run(group, mode, key):
    emit("start", group=group, mode=mode, prompt=key)
    import mlx.core as mx
    import mlx_lm.utils as utils
    from freetoken import cli, mlx_backend

    if mx.default_device().type != mx.gpu:
        raise RuntimeError("requires Metal GPU")
    model_path, text = str(snapshot_path(group)), PROMPTS[key]
    cache = None
    offload = mode == "offload"
    original = mlx_backend.load_model_with_freetoken_cache if offload else utils.load

    def timed_load(*args, **kwargs):
        nonlocal cache
        if offload and kwargs["expert_cache_budget_bytes"] != SETTINGS["expert_mib"] << 20:
            emit("budget_clamped", effective_bytes=kwargs["expert_cache_budget_bytes"])
            raise ValueError("expert budget clamped")
        start = perf_counter_ns()
        result = original(*args, **kwargs)
        mx.synchronize()
        duration = (perf_counter_ns() - start) / 1e9
        extra = {}
        if offload:
            cache = result[4]
            extra = dict(backend=result[7], shard_capacity=result[6].capacity,
                         async_overlap=kwargs["async_overlap"], eval_interval=8)
        emit("loaded", load_s=duration, peak_mlx_bytes=mx.get_peak_memory(),
             initial_capacity=cache.cache_size if offload else None, **extra)
        return result

    if mode == "stock":
        mx.set_memory_limit(SETTINGS["memory_gib"] << 30)
        mx.set_cache_limit(SETTINGS["allocator_mib"] << 20)
        mx.reset_peak_memory()
        model, tokenizer = timed_load(model_path)
        decode(mx, model, tokenizer, text)
        return 0

    def common_generate(module, stream, model, tokenizer, draft, args):
        if draft is not None or (offload and cache is None):
            raise ValueError("unexpected path")
        return decode(module, model, tokenizer, args.prompt, cache)

    argv = [
        "generate", "--backend", "mlx", "--model", model_path, "--prompt", text,
        "--raw-prompt", "--quiet-cache", "--max-tokens", str(SETTINGS["tokens"]),
        "--profile", SETTINGS["profile"], "--residency", mode,
        "--memory-limit-gb", str(SETTINGS["memory_gib"]),
        "--allocator-cache-mb", str(SETTINGS["allocator_mib"]),
        "--system-headroom-gb", str(SETTINGS["headroom_gib"]),
        "--expert-cache-budget-gb", str(SETTINGS["expert_mib"] / 1024),
    ]
    # Keep the CLI's actual residency, safety and loader path. Intercept only
    # the timer boundary and replace the text streamer with the common decoder.
    target = (mlx_backend, "load_model_with_freetoken_cache") if offload else (utils, "load")
    with patch.object(*target, timed_load), patch.object(mlx_backend, "_generate", common_generate), \
            contextlib.redirect_stdout(io.StringIO()):
        return cli.main(argv)


if __name__ == "__main__":
    try:
        status = run(*sys.argv[1:])
    except Exception as exc:
        emit("error", exception=type(exc).__name__)
        traceback.print_exc()  # private guard input, never exported
        status = 1
    sys.exit(status)
