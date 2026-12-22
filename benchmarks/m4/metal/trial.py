"""One guarded, fresh batch-one worker. Start via compare.py."""

import json
from pathlib import Path
import resource
import sys
from time import perf_counter_ns
import traceback

from component import cache_record, install_metal, metal_functions
from traces import ids_hash, load_trace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from protocol import PROMPTS, ROOT, snapshot_path
from monitor import physical

sys.path.insert(0, str(ROOT / "python"))


def emit(event, **fields):
    print("M4EVENT " + json.dumps(dict(event=event, **fields), allow_nan=False), flush=True)


class Replay:
    """Select the frozen ID only after the model computed a finite prediction."""

    def __init__(self, mx, targets):
        self.mx = mx
        self.targets = targets
        self.predictions = []

    def __call__(self, scores):
        mx = self.mx
        best = mx.argmax(scores, axis=-1)
        confidence = mx.take_along_axis(scores, best[:, None], axis=-1).squeeze(-1)
        position = len(self.predictions)
        self.predictions.append(best)
        # generate_step looks ahead once. The last prediction is never fed back.
        if position == len(self.targets):
            return best
        return mx.where(mx.isfinite(confidence), self.targets[position], 0).astype(mx.uint32)


def decode(mx, generate, model, ids, trace, mode):
    x = mx.array(ids)
    mx.eval(x)
    mx.random.seed(42)
    sampler = Replay(mx, trace) if mode == "replay" else None
    tokens, offsets, scores = [], [], []
    before = physical()
    start = perf_counter_ns()
    for token, logprobs in generate(x, model, max_tokens=32, sampler=sampler,
                                    max_kv_size=512, prefill_step_size=2048):
        offsets.append(perf_counter_ns() - start)
        tokens.append(int(token))
        scores.append(logprobs)
        emit("token", token_id=int(token), offset_ns=offsets[-1])
    mx.synchronize()
    after = physical()
    peak = mx.get_peak_memory()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if not before or not after or not after["lifetime_peak_footprint_bytes"]:
        raise RuntimeError("missing process counters")
    if len(tokens) != 32 or (sampler and (tokens != trace or len(sampler.predictions) != 33)):
        raise ValueError("wrong output length, trace or lookahead")
    # Inspect unmodified scores only after timing and memory counters are frozen.
    top = [int(mx.argmax(lp).item()) for lp in scores]
    if sampler and top != [int(p.item()) for p in sampler.predictions[:32]]:
        raise ValueError("prediction audit failed")
    if not sampler and top != tokens:
        raise ValueError("greedy prediction mismatch")
    chosen = [float(lp[t].item()) for lp, t in zip(scores, tokens, strict=True)]
    return dict(token_ids=tokens, token_ids_sha256=ids_hash(tokens), offsets_ns=offsets,
                ttft_s=offsets[0] / 1e9, decode_tps=31e9 / (offsets[-1] - offsets[0]),
                top1_ids=top, chosen_logprobs=chosen, mlx_peak_bytes=peak, rss_peak_bytes=rss,
                process_before_decode=before, process_after_decode=after,
                decode_disk_read_bytes=after["diskio_bytesread"] - before["diskio_bytesread"])


def run(backend, mode, prompt, source, budget):
    emit("start", backend=backend, mode=mode, prompt=prompt)
    import mlx.core as mx
    from mlx_lm.generate import generate_step
    from mlx_lm.utils import load
    from freetoken.mlx_backend import load_model_with_freetoken_cache

    if mx.default_device().type != mx.gpu or not mx.metal.is_available():
        raise RuntimeError("Metal required")
    trace = load_trace(prompt)
    path = snapshot_path("q4")
    functions = metal_functions(Path(source)) if backend == "metal" else None
    mx.set_memory_limit(10 << 30)
    mx.set_cache_limit(256 << 20)
    mx.reset_peak_memory()
    emit("loading", device="gpu")
    start = perf_counter_ns()
    if backend == "metal":
        model, tok, cache = install_metal(mx, path, budget, load, functions)
    else:
        _, _, model, tok, cache, _, pool, info = load_model_with_freetoken_cache(
            str(path), 55, verbose=False, memory_limit_gb=10, allocator_cache_mb=256,
            profile="performance", cache_policy="auto", async_overlap=True,
            grouped_gemv=True, expert_cache_budget_bytes=budget)
        if cache.cache_size * info["expert_bytes"] != budget or pool.capacity != 2:
            raise ValueError("initial FreeToken capacity mismatch")
    try:
        mx.synchronize()
        duration = (perf_counter_ns() - start) / 1e9
        emit("loaded", load_s=duration, mlx_peak_bytes=mx.get_peak_memory(),
             budget_bytes=budget, physical=physical())
        ids = tok.encode(PROMPTS[prompt], add_special_tokens=False)
        if ids != trace["prompt_ids"]:
            raise ValueError("tokenizer mismatch")
        emit("input", ids=ids, ids_sha256=ids_hash(ids), eos_ids=sorted(tok.eos_token_ids))
        result = decode(mx, generate_step, model, ids, trace["token_ids"], mode)
        emit("done", **result, cache=cache_record(mx, backend, cache, budget))
    finally:
        if backend == "metal":
            cache.close()


if __name__ == "__main__":
    try:
        run(*sys.argv[1:5], int(sys.argv[5]))
    except Exception as exc:
        # No exception strings or raw stderr in the public trace.
        emit("error", kind=type(exc).__name__,
             frames=[f.name for f in traceback.extract_tb(exc.__traceback__)[-6:]])
        traceback.print_exc()
        sys.exit(1)
