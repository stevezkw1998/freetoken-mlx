# FreeToken-MLX: 55 vs. 192 slots on a 16 GiB Mac

Replays the same 32 output token IDs (not greedy sampling) through Qwen1.5-MoE-A2.7B Q4. Run FreeToken at 55 and 192 global expert slots, three fresh processes per arm; optionally add oMLX at 192 total slots (8 per layer). Same token stream does not imply identical expert routing across engines.

## Run

Prerequisites: Apple Silicon macOS, 16 GiB unified memory, native Python 3.12, Git, `uv`, Apple Command Line Tools (`xcrun clang --version`), and room for an approximately 8.5 GB public model download if not already cached. Close other memory-heavy apps. No sudo, cache purge, or system settings change. The harness stops and saves partial records on memory pressure or a failed trial.

From a fresh directory:

```sh
git clone --single-branch --branch bench/m1-pro-replay https://github.com/stevezkw1998/freetoken-mlx.git
cd freetoken-mlx
uv venv --python 3.12
uv pip sync benchmarks/replication/requirements.txt
MODEL=$(.venv/bin/python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("mlx-community/Qwen1.5-MoE-A2.7B-4bit", revision="11aaad5b454a361ae33f19fb47b72bc74b3c3b55"))')
.venv/bin/python benchmarks/replication/run.py --model "$MODEL" --output freetoken-replay.jsonl
.venv/bin/python benchmarks/replication/summarize.py freetoken-replay.jsonl
```

If the checkpoint is already in your Hugging Face cache, you can instead set `MODEL` to the local `snapshots/11aaad5b454a361ae33f19fb47b72bc74b3c3b55` directory. To include the optional oMLX library reference in the same run:

```sh
git clone https://github.com/jundot/omlx.git ../omlx-replay
git -C ../omlx-replay checkout --detach 6581c2b4ccdc914665674c2d2575adae214b8942
.venv/bin/python benchmarks/replication/run.py --model "$MODEL" --omlx ../omlx-replay --output three-arm-replay.jsonl
.venv/bin/python benchmarks/replication/summarize.py three-arm-replay.jsonl
```

The reference calls the pinned oMLX library directly, not the server/UI. `F_NOCACHE` is off for the primary comparison. To explore it separately, repeat the reference run with `--f-nocache` and a different output filename; that flag only affects the oMLX arm. Do not combine those runs as one condition.

## What to send back

Start with the summary and any failed/aborted trial. The JSONL includes model revision, Mac hardware identifier, macOS version, run order, slot counts, token IDs, phase timing and memory counters. Review it before sharing; model checkpoints, machine-local scripts and credentials are not needed.

TTFT excludes checkpoint loading; decode tok/s uses the interval between first and last tokens. Peak physical footprint is the worker's lifetime maximum and is not MLX allocator peak or system-wide RAM. We record pre-run shard residency (`mincore`), worker-attributed decode disk bytes, and swap growth. oMLX's `fetched_bytes` is logical shard traffic (not necessarily physical I/O). The file cache is observed, not forced cold or made identical; compare within the same host and keep cache-state differences in view. The fixed single-prompt replay is a small footprint/throughput check, not a model-quality benchmark or a general engine ranking.

## Independent replication

See the [M1 Pro results and verified raw logs](results/README.md) contributed by eatingDream.
