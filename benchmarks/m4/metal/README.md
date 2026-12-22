# Paired Q4 expert offload on an Apple M4

This benchmark isolates two expert-offload implementations in the same
`mlx_lm.generate.generate_step` loop. It runs one local request per fresh
process. There is no vLLM server, paged attention, batching scheduler, HTTP
path or detokenization. These timings cannot predict serving throughput.

## What completed on the 16 GiB M4

**Five paired 32-token replays completed on 2026-12-22 UTC.** The
[planned schedule](results/replay/manifest.json) finished 10 of 12 workers.
English and Chinese ran in both orders. Python ran once per component.
FreeToken decoded faster in each of the four English and Chinese pairs.
The Python pair was within 0.01 token/s, with a longer first-token wait
for FreeToken. The small sample, incomplete reversal and unequal starting
file cache prevent a general speedup estimate.

In all five pairs, FreeToken's recorded MLX peak and process peak physical
footprint were lower. Peak RSS varied by run. No completed replay saw a
sampled increase in system swap. Both implementations recorded **zero expert
cache hits** throughout these replays, so the results cannot establish a hit-rate
advantage for either eviction policy.

The rows follow launch order. Each adjacent pair used the same input and
32 continuation IDs. `ft` is FreeToken, `metal` is the upstream vLLM-Metal
offload component, and `code` denotes Python. Memory columns show peaks.
Shard residency and system swap show values before and after each worker.

| Replay | Load s | TTFT s | Decode tok/s | MLX GiB | Physical GiB | RSS GiB | Resident shard pages | Swap MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [00-ft-en](results/replay/00-ft-en.json) | 0.789 | 2.356 | 7.204 | 1.701 | 1.985 | 1.116 | 30.0% → 34.2% | 1031 → 1031 |
| [01-metal-en](results/replay/01-metal-en.json) | 0.871 | 2.414 | 5.369 | 1.720 | 2.084 | 1.237 | 31.3% → 33.1% | 1031 → 1015 |
| [02-metal-zh](results/replay/02-metal-zh.json) | 0.923 | 2.217 | 5.222 | 1.719 | 2.107 | 1.205 | 28.5% → 29.3% | 991 → 983 |
| [03-ft-zh](results/replay/03-ft-zh.json) | 0.817 | 1.943 | 6.514 | 1.701 | 1.966 | 1.301 | 22.9% → 33.7% | 919 → 919 |
| [04-ft-code](results/replay/04-ft-code.json) | 1.069 | 4.956 | 5.699 | 1.704 | 1.950 | 0.831 | 0.0% → 27.4% | 879 → 863 |
| [05-metal-code](results/replay/05-metal-code.json) | 0.946 | 4.276 | 5.705 | 1.722 | 2.117 | 1.099 | 22.8% → 27.1% | 863 → 847 |
| [06-metal-en](results/replay/06-metal-en.json) | 0.889 | 2.414 | 6.522 | 1.720 | 2.137 | 1.143 | 15.4% → 31.3% | 839 → 839 |
| [07-ft-en.retry1](results/replay/07-ft-en.retry1.json) | 0.919 | 2.399 | 7.653 | 1.701 | 1.974 | 1.003 | 0.0% → 31.0% | 831 → 831 |
| [08-ft-zh.retry2](results/replay/08-ft-zh.retry2.json) | 0.981 | 2.158 | 5.477 | 1.701 | 1.973 | 0.616 | 0.0% → 28.3% | 799 → 791 |
| [09-metal-zh.retry2](results/replay/09-metal-zh.retry2.json) | 0.949 | 2.067 | 5.258 | 1.719 | 2.086 | 1.135 | 4.4% → 28.8% | 783 → 783 |

**Output checks.** With the same fixed histories, both components chose
the same natural top-1 ID at all 160 paired positions. The largest absolute
difference in log probability for a replayed ID was 0.015625. At position
26 in Python both preferred ID 330 while the historical continuation
required 1946. The next prediction still consumed 1946 in both runs.
The separate [greedy admission check](results/greedy/00-ft-en.json)
recorded 52% to 54% free over 91 samples. It stopped before launching
the first worker. **Free-running greedy agreement remains untested.**

**Launch refusals.** Eight replay checks blocked a launch. One final
preflight for English fell to 54% free. Four waits for Chinese elapsed
before later admission. All three waits for the second Python pair failed
to meet the floor, including the [last attempt](results/replay/10-metal-code.retry2.json).
The driver stopped before either worker of that pair launched. There was
no replay worker failure. No missing measurement is imputed.

## Exactly what is compared

* The model is the **base** [mlx-community Qwen1.5-MoE-A2.7B-4bit](https://huggingface.co/mlx-community/Qwen1.5-MoE-A2.7B-4bit/tree/11aaad5b454a361ae33f19fb47b72bc74b3c3b55)
  snapshot. The [upstream documentation](https://github.com/vllm-project/vllm-metal/blob/c867ff5a1cd5e5e1b04178bf3f21cd49bdcfdc64/docs/moe_offload.md)
  uses Chat in its CLI example. This snapshot has 24 layers of 60 experts,
  top four per token, stored as individual projections. The offline check
  verifies both shard sizes and Hugging Face cache blob IDs, the config and
  tokenizer files, and 12,960 packed weight, scale and bias headers. It
  does not reread entire shard payloads to hash them.
* Both arms use MLX 0.32.5 and [mlx-lm 4cfc647](https://github.com/ml-explore/mlx-lm/tree/4cfc6478473b0668ede3eb0cc93f2a9181a15052)
  as pinned by [vLLM-Metal c867ff5](https://github.com/vllm-project/vllm-metal/blob/c867ff5a1cd5e5e1b04178bf3f21cd49bdcfdc64/pyproject.toml).
  This isolated environment is specific to the comparison. It does not
  change the FreeToken package's normal dependency constraints.
* **metal** uses upstream [find_expert_stacks](https://github.com/vllm-project/vllm-metal/blob/c867ff5a1cd5e5e1b04178bf3f21cd49bdcfdc64/vllm_metal/safetensors_offload.py)
  and [offload_experts](https://github.com/vllm-project/vllm-metal/blob/c867ff5a1cd5e5e1b04178bf3f21cd49bdcfdc64/vllm_metal/moe_offload.py)
  on a lazy-loaded model before evaluating the remaining parameters. Following
  the component approach in [issue 1634](https://github.com/vllm-project/vllm-metal/issues/1634),
  [component.py](component.py) supplies only Python logging and integer ceiling
  division in place of importing a serving stack. The upstream switch layers,
  eight-thread pread path and global projection LRU are unmodified. No proposed
  layer partition or one-sided file-cache bypass is applied.
* **ft** uses [FreeToken's loader](../../../python/freetoken/mlx_backend.py)
  in performance mode with overlap and segmented LRU. It uses MLX shard
  mappings, two cached shard mappings and eight-layer evaluation intervals.
  Q4 uses quantized matmul. The two backends differ in both execution and
  storage, so timings reflect the whole component.
* Each 4-bit group of 64 has F16 scales and biases. Each projection costs
  1,441,792 packed bytes plus 180,224 metadata bytes. Three projections
  give 4,866,048 bytes per expert. **267,632,640 bytes** buys 55 complete
  experts or 165 projection entries. This is the exact retained tensor
  cap in both implementations. The verifier requires it to be filled at
  completion. Transient stacks, KV, shared/dense tensors and allocator
  buffers are outside this cap. The upstream store computes a 583,925,760-byte
  reserve for a full layer and its stacked projections. This is a sizing estimate. Hit and miss counts have different units.

## Protocol

The original [raw prompts](../prompts.json) are UTF-8, without chat templates
or special tokens. Only IDs from the successful earlier M4 Q4 traces are reused
([English](../raw/02-q4-offload-en.json), [Chinese](../raw/q4-offload-zh.json),
[Python](../raw/q4-offload-code.json)). Earlier timings, local oMLX results
and stock residency checks use different conditions and are excluded.
The saved IDs came from FreeToken, so agreement with them is not an independent
quality measure. SHA-256 for ID lists uses compact JSON arrays of integers.

The pilot is separate. The replay plan has two fresh processes per prompt
per implementation, with order reversed for the second repetition. Greedy
is a separate single pass per arm and prompt. Both use batch one, seed 42,
32 yields including any EOS, a new 512-token unquantized KV cache, prefill
step 4, 10 GiB MLX guideline and 32 MiB allocator cache.

[trial.py](trial.py) forces each replay ID after evaluating a finite top-1
score. It retains the original score vectors for a post-timing check of
natural top-1 IDs and the log probabilities assigned to the chosen tokens.
The native generator computes one lookahead prediction before each yield,
including a final unused prediction. Replay uses all 32 frozen IDs, then
returns the unused argmax. Greedy uses the native argmax sampler throughout.
A forced ID match tests the replay mechanism. Only free-running greedy
tests end-to-end output agreement.

Load is timed from loader invocation through synchronization, including
tokenizer construction. Imports and encoding are excluded. TTFT starts
immediately before calling the generator and includes prefill and lookahead.
Subsequent throughput is 31 divided by seconds from first to last token.
Token event writes are inside those intervals. Timing ends at the last yield.
The worker then synchronizes before recording memory and checking scores.

MLX allocator peak, Darwin process lifetime maximum physical footprint
(`proc_pid_rusage` V4), and worker peak RSS (`ru_maxrss`) are distinct
counters recorded through that synchronization. The supervisor also polls
process counters for interrupted runs. Swap before/after describes the
whole machine. Monitor extrema cover live polls. The post-exit sample is
checked separately. Shard-page residency is measured using Darwin `mincore`
before and after each process. The OS file cache is left intact and
uncontrolled. The worker's disk-read delta covers prefill and decode.
This OS counter includes other reads and cannot measure SSD bandwidth.

## Reproduce

Use an Apple Silicon Mac with memory headroom. The measured system ran macOS
26.6.2, build 25G83, and Python 3.12.13. From the project root, create an
isolated environment for both arms. The external checkout is read-only during
measurement. Only initial setup requires network access.

```sh
B=benchmarks/m4/metal
uv venv --python 3.12.13 .venv-metal
P=.venv-metal/bin/python
uv pip install --python "$P" -r "$B/requirements.txt"
mkdir -p results
git clone https://github.com/vllm-project/vllm-metal.git results/vllm-metal-src
S=results/vllm-metal-src
git -C "$S" checkout --detach c867ff5a1cd5e5e1b04178bf3f21cd49bdcfdc64
.venv-metal/bin/hf download mlx-community/Qwen1.5-MoE-A2.7B-4bit --revision 11aaad5b454a361ae33f19fb47b72bc74b3c3b55
"$P" -m pytest -q "$B"
"$P" "$B/compare.py" dry-run --source "$S" --out results/metal/dry-run
"$P" "$B/compare.py" pilot --source "$S" --out results/metal/pilot
"$P" "$B/verify.py" results/metal/pilot
```

Inspect each phase before starting the next. Each fresh schedule needs
a new output directory. Do not run workers directly or in parallel.
The supervisor requires seven normal pressure readings one second
apart, at least 55% reported
free and less than 64 MiB swap growth over the window. It waits for up
to 91 readings, then performs one last preflight. The monitor polls about
every 250 ms and stops its own child on pressure level 4 or higher, 25% free
or less, at least 512 MiB additional swap, loss of a required system reading
or a 120 s timeout. A refusal or failure stops the schedule. No cache purge
or changes to other processes are used.

```sh
"$P" "$B/compare.py" replay --source "$S" --out results/metal/replay
"$P" "$B/verify.py" results/metal/replay
"$P" "$B/compare.py" greedy --source "$S" --out results/metal/greedy
"$P" "$B/verify.py" --require-greedy-parity results/metal/greedy
```

A launch refusal leaves a record on disk. After recovery, repeat that
phase's command with `--resume` and its original output directory. The
driver skips completed cases and writes a new numbered attempt for a
refusal, up to two retries. An error or stop in a launched worker ends the
series. Inspect the cause before planning another experiment.

## Pilot history and audit trail

* The first [English pilot](results/pilot/00-metal-en.json) failed during
  switch discovery. Restoring the entire import table had created two
  different Python class identities for the same switch layer. The adapter
  now removes only its temporary helpers and checks class identity.
* With prefill step 2,048, a 256 MiB allocator cache and a 50% admission
  floor, the upstream component loaded twice. Both runs stopped before
  yielding a token when **system-wide** swap grew by
  [568.31 MiB](results/pilot2/00-metal-en.json) and
  [518.69 MiB](results/pilot3/00-metal-en.json), respectively. The guard
  terminated the worker. There was no observed OOM. See the
  [recovery samples](results/recovery.json) between these attempts.
  These runs provide no paired speed measurement.
* We reduced the prefill step and allocator cache for **both** arms and
  raised the admission floor. The retained expert budget stayed fixed.
  The [new paired pilot](results/bounded-pilot) completed on English.
  All pilot attempts are excluded from the replay and greedy results.
* [Initial](results/dry-run/manifest.json) and
  [revised](results/bounded-dry-run/manifest.json) preflight manifests
  record the software, inputs and settings. The [replay](results/replay)
  started at `ddbf346`. The resume change at `ebfa060` affected only
  orchestration and its test. Resumed rows retain the driver hash and
  revision. The measured worker and both model implementations were unchanged.

The [trial CSV](results/trials.csv) has one row per recorded attempt,
including refused launches. The per-attempt JSON files preserve the full
admission history, token IDs, scores, timing offsets and memory counters.
To check the archive offline from the project root, use the environment above.
The default check rejects incomplete schedules. The archive includes
interrupted pilots and an incomplete replay, so the CSV command explicitly
permits partial series. Their rows remain available for inspection and the
verifier omits aggregate summaries for them. Use a new CSV output path.

```sh
R="$B/results"
mkdir -p results
"$P" "$B/verify.py" "$R/bounded-pilot"
"$P" "$B/verify.py" --allow-incomplete "$R/dry-run" "$R/pilot" "$R/pilot2" "$R/pilot3" \
  "$R/bounded-dry-run" "$R/bounded-pilot" "$R/replay" "$R/greedy" \
  --csv results/metal-recomputed.csv
cmp "$R/trials.csv" results/metal-recomputed.csv
```
