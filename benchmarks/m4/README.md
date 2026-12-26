# Qwen1.5-MoE on a 16 GiB Apple M4

For the separate pinned BF16 first-layer component comparison of
FreeToken-metal and FreeToken-MLX, see the [M4 expert replay](expert-replay/README.md).
Its timings and memory counters are not whole-model measurements.

One serial pilot on 2026-12-21 UTC. Each completed row is a single fresh
process. Prompt and cache state affect the timings. No earlier measurements
are included.

**FreeToken Q4 offload completed all three prompts.** Four processes were
launched for this path. The first was stopped for system memory pressure,
then the same English case succeeded after recovery. There were no observed
Metal OOMs or worker timeouts. No stock generation ran, so this pilot cannot
establish a throughput comparison or speedup.

| Q4 offload trial | IDs returned | Load s | TTFT s | Subsequent tok/s | MLX peak GiB | Worker peak RSS GiB | System swap MiB before → after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [English, stopped](raw/01-q4-offload-en.json) | 0 | — | — | — | — | — | 4555.31 → 5639.12 |
| [English, retry](raw/02-q4-offload-en.json) | 32 | 1.136 | 3.656 | 6.332 | 1.694 | 0.503 | 5495.12 → 6169.44 |
| [Chinese](raw/q4-offload-zh.json) | 32 | 0.987 | 2.391 | 5.572 | 1.694 | 0.660 | 6033.44 → 6112.88 |
| [Python](raw/q4-offload-code.json) | 32 | 0.979 | 4.478 | 5.294 | 1.730 | 0.670 | 6056.81 → 6607.56 |

The original single-snapshot gate admitted the first English worker at
pressure level 2 with 34% reported free. It emitted only its start event.
The guard sent SIGTERM at pressure level 4. Its sampled RSS high was 0.673 GiB, with no completed load,
allocator peak or in-process RSS reading. System swap grew 967.88 MiB during
monitoring and 1,083.81 MiB between the two endpoint samples. Other processes
can affect both readings. After [30 seconds at level 1](pressure.jsonl),
the English retry passed. The [subsequent admission log](q4-offload.jsonl)
records the waits before the Chinese and Python trials. All three completed
runs started at level 1, reached level 2, and recorded a low of 29% free.

All three completions used 55 expert slots throughout, with two shard mappings,
segmented LRU, shared-expert overlap and an evaluation interval of eight layers.
The cache counted **zero hits** on all three prompts. There were 3,843, 3,737
and 4,230 misses for English, Chinese and Python respectively. These trials show generation under a small
cache budget. They provide no evidence of a cache-hit benefit.

[Download the trial-level CSV](results.csv). It includes the four launched
Q4 offload trials, including the pressure stop. Blank cells mean the metric
was not recorded. Control paths rejected before launch are documented below
and are not counted as trials in the CSV. Memory columns use bytes for worker
metrics and MiB for system swap.

### Controls and limits

The [BF16 stock](bf16-stock.jsonl), [Q4 stock](q4-stock.jsonl) and
[FreeToken Q4 resident](q4-resident.jsonl) checks found 4.72 GiB available
after headroom. Estimated resident requirements were 28.50 GiB for BF16
and 8.81 GiB for Q4. Each check ended the corresponding group before loading
weights. They count as **zero inference attempts**. The resident Q4 pair
would share native execution and full expert residency. Comparing either
against 55-slot offload would change expert capacity.
[Stock](recheck/q4-stock.jsonl) and [resident](recheck/q4-resident.jsonl)
were checked again when pressure had returned to level 1. The budget was
still 4.72 GiB. Even the 60% high reading in the first BF16 observation window
would only have allowed 7.60 GiB after headroom.

[BF16 offload](bf16-offload.jsonl) had a smaller 4.56 GiB estimated
requirement. It passed the byte-budget check throughout the first two-minute
window, but only two of 25 readings reached 60% free, and they were separated
by a dip. The higher threshold was a pilot safety decision after the initial
pressure stop. The free percentage had already fallen by 27 points during
one Q4 offload trial. The BF16 dense payload alone is about 2.07 GiB larger.
A [second two-minute check](recheck/bf16-offload.jsonl) ranged from 34% to
53% free. Neither window met the sustained threshold. No BF16 inference
process started. These admission limits describe the conditions of this pilot
and leave performance under lower system load unmeasured.

## Measurement boundaries

The measured worker and supervisor are pinned at [99c3aeb](https://github.com/stevezkw1998/freetoken-mlx/commit/99c3aeb9413bad258585b7ef144a6a4b69854bda)
on top of runtime revision `2d5bd339ab599a36e663ef90a813fc0adc5ad0a9`.
Each trace contains the exact worker, supervisor, protocol, prompt and runtime
file hashes. The follow-up scheduler and offline checks accompany these results.
The existing FreeToken source and the installed MLX packages were left unchanged.

* **Input.** [Three original prompts](prompts.json) are passed as raw UTF-8,
  including the Python indentation. No chat template or special tokens are
  added. [Offline inputs](inputs.json) contain the checkpoint revisions,
  Hugging Face cache blob IDs (from symlinks, without rehashing weight payloads),
  SHA-256 of tokenizer files and configs, and input IDs. The raw tokenizer
  gives the same 13 English, 10 Chinese and 25 Python tokens on both snapshots.
  Token hashes use compact ASCII JSON integer arrays. The verifier compares
  successful runtime inputs with those offline IDs.
* **Execution.** Single sequence on Metal, seed 42, default greedy argmax,
  no draft or sampling filters. Each process starts a new unquantized KV
  cache capped at 512 tokens, with prefill step 2048. The common
  `mlx_lm.generate.generate_step` loop yields exactly 32 IDs, counting EOS
  like any other ID. No detokenization or terminal streaming. Token events
  are timestamped before writing them to a private file. This small logging
  cost is included between yields.
* **Paths.** Stock uses the eager `mlx_lm.utils.load` loader. The worker invokes
  `freetoken.cli.main(["generate", ...])` with the performance profile,
  timing the real loader and substituting the common token loop for the CLI's
  text streamer in this process only. FreeToken resident delegates to the same
  native loader as stock. Both keep all 1,440 experts if they pass admission.
  Offload instead keeps dense/shared weights plus a bounded expert bank.
  It is a separate capacity experiment. The Q4 checkpoint has global affine
  4-bit quantization (group 64, with unquantized tensors retained).
  This is distinct from quantizing routed experts alone.
* **Timing.** Load covers the loader, including tokenizer construction, through
  synchronization in a new process. It excludes imports, admission and prompt
  encoding. Filesystem caches were left alone. TTFT starts just before calling
  `generate_step` on evaluated input IDs and ends at the first yielded token.
  It includes prefill and the generator's own lookahead. Subsequent throughput
  is `31e9 / (offset_ns[31] - offset_ns[0])`. It describes this short window.
  The final synchronization is outside the timed interval.
* **Memory.** MLX peak is allocator high water across load and generation.
  RSS is the Darwin worker's independent `ru_maxrss` in bytes through final
  synchronization. It can be lower than the MLX counter. Neither is total
  physical device use. The supervisor also samples `ps` RSS for interrupted
  workers. Swap is system-wide background activity, measured before launch
  and after exit. The monitor's `max_swap_growth_mib`, `max_pressure` and
  `min_free_pct` cover live polling only. The separate post-exit reading
  can fall outside those extrema.

## Separate vLLM-Metal comparison

The [paired Q4 component benchmark](metal/README.md) reuses the three
32-token traces from this pilot in a shared MLX generation loop. Five
fixed replay pairs completed. The greedy check stopped before launch.
The software and memory settings differ from this pilot, so keep their
timings separate.

## Replay

Use Apple Silicon macOS with sufficient free memory. This run used macOS
26.6.2 (25G83), arm64 and Python 3.12.13. From the repository root, set up a
virtual environment and populate the two pinned cache entries if needed.
No network access is used for inference.

```sh
uv venv --python 3.12.13 --seed
uv pip install -e '.[mlx]' mlx==0.32.1 mlx-metal==0.32.1 mlx-lm==0.31.3 \
  transformers==5.15.1 tokenizers==0.22.2 huggingface-hub==1.28.0 \
  safetensors==0.8.0 numpy==2.4.6 pytest
.venv/bin/hf download Qwen/Qwen1.5-MoE-A2.7B --revision 1a758c50ecb6350748b9ce0a99d2352fd9fc11c9
.venv/bin/hf download mlx-community/Qwen1.5-MoE-A2.7B-4bit --revision 11aaad5b454a361ae33f19fb47b72bc74b3c3b55
.venv/bin/python -m pytest -q benchmarks/m4/test_pilot.py
.venv/bin/python benchmarks/m4/audit.py
```

[run.py](run.py) records one fresh process or a preflight refusal. The command
below reproduces the invocation used for the first English attempt. **Only
start from normal pressure.** Prefer [series.py](series.py) for new trials,
which waits for sustained recovery before invoking the same runner. Use new
output locations for each series. A saved pressure stop must be reviewed
before any further attempt.

```sh
mkdir -p results/m4/raw
.venv/bin/python benchmarks/m4/inputs.py results/m4/inputs.json
.venv/bin/python benchmarks/m4/check_memory.py results/m4/pressure.jsonl
# Historical single-process command, shown for provenance
# .venv/bin/python benchmarks/m4/run.py q4 offload en results/m4/raw/01-q4-offload-en.json
# The retry used the same arguments with 02-q4-offload-en.json after recovery.
.venv/bin/python benchmarks/m4/series.py q4 offload results/m4 en
```

Inspect the pilot first. The following commands represent separate groups.
Run them one at a time, only while safe. Exit 2 from a valid series invocation
indicates a scheduler refusal or an expired recovery window. Exit 1 means the
runner's own final preflight refused, a worker failed, or monitoring stopped
the trial. Inspect the trace before proceeding.

```sh
.venv/bin/python benchmarks/m4/series.py q4 offload results/m4/followup zh code
.venv/bin/python benchmarks/m4/series.py bf16 stock results/m4/followup en zh code
.venv/bin/python benchmarks/m4/series.py q4 stock results/m4/followup en zh code
.venv/bin/python benchmarks/m4/series.py q4 resident results/m4/followup en zh code
.venv/bin/python benchmarks/m4/series.py bf16 offload results/m4/followup en zh code
# Separate recheck after a recovery delay
.venv/bin/python benchmarks/m4/series.py q4 stock results/m4/recheck en zh code
.venv/bin/python benchmarks/m4/series.py q4 resident results/m4/recheck en zh code
.venv/bin/python benchmarks/m4/series.py bf16 offload results/m4/recheck en zh code
.venv/bin/python benchmarks/m4/audit.py results/m4/raw
.venv/bin/python benchmarks/m4/audit.py results/m4/followup/raw
```

The MLX guideline is 10 GiB with 256 MiB of allocator cache. A separate
256 MiB expert budget is fixed for offload. The worker rejects any clamp or
change in capacity. Usable memory is the smaller of 10 GiB and the macOS
`memory_pressure -Q` estimate minus 2 GiB of headroom. Resident admission
uses 1.05 times checkpoint bytes plus 512 MiB. Offload uses 1.10 times dense
payload bytes plus 512 MiB and the expert budget. These are estimates.

The follow-up series polls every five seconds for up to two minutes per prompt.
It requires seven consecutive normal readings over 30 seconds, less than
64 MiB of swap growth within that window, and at least 45% reported free for
Q4 or 60% for BF16. Each worker is monitored roughly twice a second and stopped
on pressure level 4 or higher, 20% free or less, swap growth of 768 MiB,
missing system pressure, free percentage or swap readings, or a 180 s timeout.
A missing process RSS sample is tolerated. Only the benchmark child is terminated.
There was no system cache purge or termination of other applications.
