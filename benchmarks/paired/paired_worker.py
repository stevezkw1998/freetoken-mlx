"""One supervised process. Start with run_paired.py, never as a server."""

from __future__ import annotations

import json
import os
import resource
import sys
import threading
from pathlib import Path
from time import perf_counter_ns

from engines import snapshot_cache, with_model
from paired_protocol import (
    GIB,
    ProtocolError,
    code_manifest,
    digest,
    packages,
    plan,
    require,
    verify_files,
)

# isort: split
from monitor import physical
from safety import host, sample, unsafe
from workloads import measure

OUTPUT = sys.stdout


def emit(event, **fields):
    print(
        "M4EVENT " + json.dumps(dict(event=event, **fields), allow_nan=False),
        file=OUTPUT,
        flush=True,
    )


def read_process():
    rec = physical()
    require(rec and rec["phys_footprint_bytes"] > 0, "missing Darwin process counters")
    return dict(
        rec,
        lifetime_peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
    )


def collect(mx, spec, job, model, tokenizer, cache, model_dir, data, silicon):
    def meter():
        mx.synchronize()
        require(mx.get_memory_limit() == spec["mlx_limit_gib"] * GIB, "wrong MLX limit")
        require(
            mx.get_peak_memory() <= mx.get_memory_limit(),
            "MLX cap exceeded before request",
        )
        mx.reset_peak_memory()
        before = read_process()
        start = perf_counter_ns()

        def finish():
            mx.synchronize()
            elapsed = perf_counter_ns() - start
            after = read_process()
            require(
                mx.get_peak_memory() <= mx.get_memory_limit(),
                "MLX cap exceeded in request",
            )
            delta = after["diskio_bytesread"] - before["diskio_bytesread"]
            require(delta >= 0, "disk counter reset")
            return {
                "elapsed_ns": elapsed,
                "before": before,
                "after": after,
                "disk_read_bytes": delta,
                "mlx_peak_bytes": mx.get_peak_memory(),
                "mlx_active_bytes": mx.get_active_memory(),
                "mlx_cache_bytes": mx.get_cache_memory(),
                "expert_cache": snapshot_cache(mx, job["arm"], cache, spec),
            }

        return finish

    return measure(spec, job, model, tokenizer, model_dir, data, silicon, meter)


def watch(parent):
    tick = threading.Event()
    while not tick.wait(0.5):
        if os.getppid() != parent:
            os._exit(70)


def run(ctx):
    require(ctx["parent"] == os.getppid() > 1, "detached worker")
    threading.Thread(target=watch, args=(ctx["parent"],), daemon=True).start()
    spec, job = ctx["spec"], ctx["job"]
    require(
        plan(
            spec["ram_gib"],
            spec["weights"],
            spec["baseline"],
            spec["phase"],
            spec["slots"],
            spec["ft_cache_policy"],
        )
        == spec
        and job in spec["jobs"],
        "unexpected job",
    )
    require(
        host(spec) == ctx["machine"] and digest(code_manifest()) == ctx["source_hash"],
        "changed worker",
    )
    require(packages(spec["phase"]) == ctx["packages"], "changed environment")
    path = Path(ctx["model_dir"])
    source = Path(ctx["source"]) if ctx["source"] else None
    silicon = Path(ctx["silicon"]) if ctx["silicon"] else None
    data = Path(ctx["data"]) if ctx["data"] else None
    verify_files(path, spec["weights"], ctx["identity"])

    import mlx.core as mx

    require(
        mx.metal.is_available() and mx.default_device().type == mx.gpu,
        "requires Metal GPU",
    )
    info = mx.device_info()
    recommended = int(info["max_recommended_working_set_size"])
    require(
        info["memory_size"] == spec["ram_gib"] * GIB
        and spec["mlx_limit_gib"] * GIB <= recommended * 0.9,
        "insufficient recommended memory",
    )
    require(
        unsafe(sample(), spec, ctx["initial_swap"], launching=True) is None,
        "unsafe before model load",
    )
    mx.random.seed(spec["seed"])
    before = read_process()
    emit(
        "begin",
        device="metal",
        job=job,
        spec_sha256=digest(spec),
        recommended_bytes=recommended,
        process=before,
    )

    def callback(model, tok, cache):
        return collect(mx, spec, job, model, tok, cache, path, data, silicon)

    samples = with_model(mx, spec, job, path, source, callback, emit)
    mx.synchronize()
    emit("complete", samples=samples, process=read_process())


if __name__ == "__main__":
    try:
        run(json.loads(Path(sys.argv[1]).read_bytes()))
    except Exception as exc:  # noqa: BLE001 - redact third-party exceptions
        # Keep only classes and known OOM markers. Never publish local error text.
        from guard import _OOM_PHRASES

        marker = next((s for s in _OOM_PHRASES if s in str(exc).lower()), None)
        emit(
            "error",
            category=type(exc).__name__,
            oom_marker=marker,
            condition=str(exc) if isinstance(exc, ProtocolError) else None,
        )
        raise SystemExit(1) from None
