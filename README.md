# FreeToken-MLX

## Research paper: FreeToken-MLX: Memory-Bounded MoE Inference on Apple Silicon

**Kewen Zhu (2026)** · Author manuscript, revision 2 (December 23, 2026), arXiv submission under consideration.

[Paper page (abstract and citation)](https://stevezkw1998.github.io/freetoken-mlx/) · [PDF (revision 2)](https://stevezkw1998.github.io/freetoken-mlx/freetoken-mlx-paper-v2.pdf) · [Original PDF](https://stevezkw1998.github.io/freetoken-mlx/freetoken-mlx-paper.pdf) · [BibTeX](https://stevezkw1998.github.io/freetoken-mlx/cite.bib)

**Abstract.** Mixture-of-experts (MoE) models activate few parameters per token, but expert storage can exceed edge-device memory. We present FreeToken-MLX, an Apple Silicon backend inside FreeToken that executes selected experts with MLX and switches between safe resident inference and bounded expert offload. On a 16GB M4, stock BF16 MLX failed before token one while BF16 offload completed generation at 1.88 tok/s. Controlled Q4 fixed-token replays show that reducing the global cache from 192 to 55 slots lowers peak process footprint by 23.0% on M4 and 24.9% on an independent M1 Pro, with comparable and 2.2% lower median decode rates, respectively. Against the vLLM-Metal offload component, five paired M4 Q4 replays at equal retained bytes showed 4.8–7.9% lower peak process footprint and workload-dependent decode rates. On an independent 48 GiB M5 Pro where Q4 fits natively, offload reduced peak process footprint by 77.0% but reduced median decode from 142.962 to 19.838 tok/s (7.2× slower). A separate M5 Pro Q4 greedy pilot matched 32/32 output IDs. In contrast, BF16 offload on an independent 64 GiB M4 Pro diverged from native MLX at the eighth generated token, preventing the planned timing comparison. A bounded Metal operator check reproduced small numerical differences, without establishing full-model equivalence. These results identify operating boundaries for one model, not universal speed or quality improvements.

**Independent reproduction and credits.** [16 GiB M1 Pro logs](https://github.com/stevezkw1998/freetoken-mlx/tree/522573626f12215bcc2e6f75c8e69263e4179081/benchmarks/replication/results) and [48 GiB M5 Pro Q4 results](https://github.com/stevezkw1998/freetoken-mlx/issues/2#issuecomment-7949882028) were contributed by eatingDream. [64 GiB M4 Pro BF16 pilot](https://github.com/stevezkw1998/freetoken-mlx/issues/2#issuecomment-8001029582) and [diagnostics](https://github.com/stevezkw1998/freetoken-mlx/issues/2#issuecomment-8015917390) were contributed by chrisdag; the exact-match gate failed, and formal timing replay was not run. They are acknowledged in the manuscript; Qwen4 has no measured result.

**Run Qwen1.5-MoE on a 16GB Apple Silicon Mac with MLX.** FreeToken-MLX
supports local text generation with `Qwen/Qwen1.5-MoE-A2.7B` at batch size 1.
In offload mode, it loads routed experts on demand, keeps dense and shared
weights resident, and evicts cold experts from a bounded LRU cache. It is
designed for Apple Silicon users whose Qwen MoE checkpoint does not fit safely
in resident MLX memory.

[Quick start](#quick-start) · [16GB M4 pilot](benchmarks/m4/README.md) ·
[M4 BF16 expert replay, FreeToken-metal vs FreeToken-MLX](benchmarks/m4/expert-replay/README.md) ·
[Performance tuning guide](docs/MLX_PERFORMANCE_TUNING_GUIDE.md) ·
[Experimental tiny-cache results](benchmarks/m4/cache-retention/README.md) ·
[Engineering knowledge log](docs/knowledge/moe-offload-experiment-log.md) ·
[Benchmark CSV](benchmarks/m4/results.csv) ·
[Independent M1 Pro replication](#independent-m1-pro-replication) · [Cite this release](CITATION.cff)

### Reproduce the published M4 pilot

Audit the shipped traces without MLX, model weights, or an Apple GPU. From a
fresh checkout, with Python 3.10+:

```sh
git clone --depth 1 --branch m4-pilot-v1 https://github.com/stevezkw1998/freetoken-mlx.git
cd freetoken-mlx
python3 benchmarks/m4/audit.py
```

This checks the recorded inputs, token timings, and cache capacities; it does
not run new inference. To rerun on Apple Silicon, follow the [pinned setup and
guarded run commands](benchmarks/m4/README.md#replay). The pilot completed three
Q4 offload runs and stopped one for system pressure. No stock process ran,
so the pilot does not measure a speedup.

> [!IMPORTANT]
> FreeToken-MLX is an independently maintained research fork of
> [FlashML-org/FreeToken](https://github.com/FlashML-org/FreeToken). It is not an
> official FlashML release. The project preserves FreeToken's codebase and core
> expert-bank architecture instead of building a separate inference framework.

## Why this project exists

Native `mlx-lm` is the fastest path when a model safely fits in unified memory.
Large BF16 MoE checkpoints do not always fit: on the 16GB test Mac, stock
`mlx-lm` loaded Qwen1.5-MoE with a reported 28.63GB peak and failed before its
first generated token. FreeToken-MLX makes that same model runnable by keeping
dense/shared weights resident while loading only routed experts through the
real FreeToken expert bank and bounded LRU cache.

The default hybrid policy therefore optimizes for both speed and availability:

- use native resident MLX when checkpoint size, MLX's working-set limit, and
  current macOS memory pressure say it is safe;
- use FreeToken expert offload when native residency would risk OOM;
- refuse to start when neither path can preserve the requested system headroom.

## Core contributions

| Contribution | Practical value |
| --- | --- |
| Real FreeToken reuse | Expert bank, cache admission, hit/miss tracking, eviction, and offload participate in actual token generation. |
| Adaptive hybrid residency | Keeps native MLX performance for models that fit and switches before loading when resident inference is unsafe. |
| Expert-only quantization | Dense, attention, router, and shared-expert weights stay BF16 while routed experts use uniform Q4 or opt-in projection-aware precision. |
| Unified memory budgeting | Accounts for dense weights, expert cache, optional speculative draft, runtime reserve, and current macOS pressure. |
| Evidence-driven optimization | Reports rejected optimizations and controlled A/B results instead of presenting every experiment as a speedup. |

## Measured value

For a separate [M4 pilot with raw token timings and memory logs](benchmarks/m4/README.md),
see the English, Chinese and Python trials on the global Q4 checkpoint. Stock
resident runs failed admission, so the pilot reports no relative speedup.

### Independent M1 Pro replication

On a 16 GiB M1 Pro, [eatingDream](https://github.com/jundot/omlx/discussions/5990#discussioncomment-20605969)
independently reproduced the lower memory footprint of the 55-slot cache.
Using the same Qwen1.5-MoE-A2.7B Q4 checkpoint, one English prompt and a fixed
32-token replay, reducing FreeToken from 192 to 55 global expert-cache slots
gave the following medians (three runs per configuration on each Mac):

| 16 GiB Mac | Peak process footprint, 192 → 55 | Decode rate, 192 → 55 |
| --- | ---: | ---: |
| M4 (project run) | 2.565 → 1.976 GiB (−23.0%) | 7.487 → 7.485 tok/s |
| M1 Pro (independent run) | 2.645 → 1.987 GiB (−24.9%) | 9.456 → 9.246 tok/s |

These are within-device comparisons on one fixed replay, not measurements of
generation quality or general speedup. Peak process footprint is not total
system RAM or the MLX allocator peak.

[Reproduce the replay](https://github.com/stevezkw1998/freetoken-mlx/tree/522573626f12215bcc2e6f75c8e69263e4179081/benchmarks/replication) ·
[Results, oMLX reference and checksummed M1 Pro logs](https://github.com/stevezkw1998/freetoken-mlx/tree/522573626f12215bcc2e6f75c8e69263e4179081/benchmarks/replication/results)

### Earlier measurements

Results below are from an Apple M4 with 16GB unified memory, batch size 1. They
are reproducible measurements for the stated prompts and versions, not general
performance guarantees.

| Qwen1.5-MoE-A2.7B path | Result | Peak MLX memory |
| --- | ---: | ---: |
| Stock `mlx-lm`, BF16 | Metal OOM before token 1 | 28.63GB reported |
| FreeToken offload, BF16 (conservative cache) | 1.88 tok/s | 5.83GB |
| FreeToken offload, BF16 (safe expanded cache, 128 tokens) | 2.05 tok/s | 9.03GB |
| FreeToken BF16-dense/Q4-experts | 4.49 tok/s | 7.93GB |
| Native resident MLX, full Q4 | selected automatically when safe | about 8.8GB |

In a controlled Q4-expert cache sweep (64 tokens, three fresh processes per
point, rotating order, and 45-second cooldowns), increasing the cache from 55
to 275 experts raised measured peak MLX memory from 5.33GB to 6.42GB, reduced
cache misses by 31.4%, and raised median throughput from 3.02 to 3.16 tok/s.
Run ranges overlapped, so this is evidence for a reliable miss-memory tradeoff
and only a modest throughput trend, not a large or statistically conclusive gain.

The evidence supports a practical tradeoff. Retain native MLX when residency is
safe, and keep the model usable through bounded FreeToken offload when native
MLX would fail. Offload performance depends on cache size, memory pressure, and
the prompt, so these measurements are not general speedup guarantees.

See the [performance tuning and failure guide](docs/MLX_PERFORMANCE_TUNING_GUIDE.md)
for the controlled methodology, accepted optimizations, rejected experiments,
and the evidence behind the current defaults.

The [NeurIPS 2026 ML for Systems Workshop draft](paper/main.tex) and its
[submission-readiness audit](paper/SUBMISSION_READINESS.md) summarize the
design, controlled results, limitations, and relationship to upstream FreeToken.

## Supported scope

- Apple Silicon (`macOS arm64`)
- `Qwen/Qwen1.5-MoE-A2.7B` (`model_type=qwen2_moe`)
- batch size 1 and local text generation
- BF16, globally quantized MLX checkpoints, and BF16-dense/quantized-expert checkpoints

There is intentionally no server, distributed runtime, multi-model expansion,
mock expert path, or custom CUDA/Triton/Metal kernel in this first backend.

## Quick start

```bash
git clone https://github.com/stevezkw1998/freetoken-mlx.git
cd freetoken-mlx
uv venv --python 3.12 --seed
uv pip install -e '.[mlx]'
.venv/bin/ft generate --backend mlx --model Qwen/Qwen1.5-MoE-A2.7B --prompt 'Hello' --raw-prompt --max-tokens 1 --batch-size 1 --moe-cache-size 4
```

The first run downloads the model from Hugging Face. The final JSON report
includes the chosen residency path, decision budgets, throughput, peak MLX
memory, and real expert-cache counters.

## How it works

The first MLX backend supports only `Qwen/Qwen1.5-MoE-A2.7B`, batch size 1, and
local generation. Dense Qwen operations use MLX; routed experts are detached
from the model and served through FreeToken's unified cross-layer expert bank
and LRU offload cache. Each selected expert is materialized on a cache miss and
computed by MLX. Cache hit, miss, and eviction events are written to stderr.

```bash
uv venv --python 3.12 --seed && uv pip install -e '.[mlx]' && .venv/bin/ft generate --backend mlx --model Qwen/Qwen1.5-MoE-A2.7B --prompt 'Hello' --raw-prompt --max-tokens 1 --batch-size 1 --moe-cache-size 4
```

This path does not build or import the CUDA extensions on macOS. A small cache
such as 4 is recommended on 16 GiB Macs and makes eviction easy to observe.
By default FreeToken caps MLX at 90% of Metal's recommended working set and
limits the allocator's free-buffer cache to 256 MiB, leaving macOS and other
applications headroom. Use `--memory-limit-gb` to lower the cap further.

Residency is adaptive by default. Before loading weights, FreeToken estimates
the native mlx-lm peak from the target and optional draft checkpoints, reserves
2GB for macOS and other processes, checks MLX's recommended working set, and
queries current macOS memory pressure. It uses native resident mlx-lm when all
budgets are safe and switches to the real FreeToken expert bank/offload path
otherwise. The JSON report records the selected path, budgets, estimate, and
reason under `residency`. Use `--system-headroom-gb` to reserve more memory, or
`--residency resident|offload` to override the decision for measurement and
debugging. Mixed expert-only checkpoints always select FreeToken offload. When
speculative decoding is enabled, the resident draft is deducted from the expert
cache budget; FreeToken refuses to start if the requested headroom cannot be kept.

For longer generations, `--profile performance` uses a benchmarked larger
expert cache, evaluates the MLX graph every eight MoE layers, lets decode
materialize expert weights in that bounded graph, and dispatches the selected
top-4 experts through MLX's installed BF16 GEMV template. Quantized experts use
an adaptive segmented LRU: its protected segment stays small during short
requests, then retains experts that prove hot over a longer decode. It also
submits the independent shared expert before CPU cache admission, overlapping
its Metal compute with safetensors lookup on misses. On an M4 16GB, Qwen1.5-MoE-A2.7B
BF16 generated 32 tokens at 1.88 tok/s versus 1.43 tok/s for the stable profile,
with identical output and a 5.83GB MLX peak. In an interleaved same-session A/B,
shared-expert overlap reduced the 32-token median from 17.56 to 17.01 seconds;
a 64-token pair took 34.45 versus 33.95 seconds. Pass `--no-async-overlap` or
`--no-grouped-gemv` to isolate either optimization:

```bash
.venv/bin/ft generate --backend mlx --model Qwen/Qwen1.5-MoE-A2.7B --prompt Hello --raw-prompt --max-tokens 32 --profile performance --quiet-cache
```

For controlled Pareto measurements, `--expert-cache-budget-gb` caps only the
expert cache and is still clamped by FreeToken's live safe-memory budget.

The BF16 performance profile now uses otherwise-idle safe budget for a larger
expert cache. With the same fixed 10GB MLX limit and 3.2GB system headroom, it
raised capacity from 121 to 304 experts. In controlled runs, misses fell from
2,353 to 1,949 over 32 tokens and from 9,672 to 8,183 over 128 tokens. The
128-token run improved from 64.59 to 62.33 seconds (about 3.6%, or 2.05 tok/s),
while peak MLX memory rose from 5.86GB to 9.03GB. The budget remains bounded by
current macOS memory pressure, dense/runtime/draft reserves, and the explicit
MLX limit; `--profile stable` retains the conservative 20% BF16 cache fraction.

To profile the real offload path without adding synchronization points, append
`--detailed-timing`. The JSON report separates shard opens, cache admission,
Python graph construction, explicit evaluations, and router synchronization.
`route_sync_ms` includes the dependent MLX graph completed before expert IDs
can be read on the CPU; it is not merely the cost of converting four indices.

Quantized expert checkpoints automatically retain parsed mappings for up to
eight safetensors shards while still removing each consumed expert array from
the mapping. This avoids repeatedly parsing thousands of packed weight/scale/
bias entries without keeping evicted expert weights alive. With a fixed
600-expert cache and the same 10GB MLX limit, this raised full-Q4 decode from
roughly 3.6 to 5.0 tok/s and BF16-dense/Q4-expert decode from 3.20 to 4.42 tok/s
on the test M4. Pure BF16 keeps the conservative one-shard default because
retaining more mappings did not improve its measured throughput. Override the
automatic choice with `--shard-cache-size` when profiling another checkpoint.

With a fixed 864-expert cache, the adaptive policy changed a 32-token mixed-Q4
run by only one miss (1,128 versus 1,127 for LRU). Over 128 generated tokens it
reduced misses from 3,801 to 3,489 (8.2%) and reduced elapsed time from a
two-run LRU mean of 18.47 seconds to 17.12 seconds in the validation run, about
4% higher throughput. Peak MLX memory remained 8.02GB. `--profile stable` and
pure-BF16 checkpoints retain the original LRU policy; use `--cache-policy lru`
to reproduce the baseline explicitly.

MLX affine-quantized checkpoints are also served through the same FreeToken
expert bank and cache. Packed weights, scales, and biases are loaded only for
selected experts; the JSON report identifies the format in
`expert_quantization`. On the same M4 16GB, the 4-bit checkpoint below generated
32 tokens at 4.35 tok/s (7.35 seconds), versus 1.88 tok/s for BF16. Its 5.71GB
peak included 1,286 real cache misses and 439 evictions:

```bash
.venv/bin/ft generate --backend mlx --model mlx-community/Qwen1.5-MoE-A2.7B-4bit --prompt Hello --raw-prompt --max-tokens 32 --profile performance --residency offload --quiet-cache
```

Speculative decoding is opt-in because it trades memory for speed and depends
on target/draft agreement. FreeToken checks that both tokenizers have identical
token IDs before generation. With the matching Qwen1.5 0.5B draft and the
default two-token proposal, 64-token interleaved A/B runs on the test M4
improved from a 12.77-second baseline to 11.45 seconds (about 11.5%); 57.8% of
output tokens came from the draft. Peak MLX memory rose from 5.71GB to 6.31GB.
Short 8-token generation was slower, so do not enable this for very short
replies:

```bash
.venv/bin/ft generate --backend mlx --model mlx-community/Qwen1.5-MoE-A2.7B-4bit --draft-model mlx-community/Qwen1.5-0.5B-4bit --num-draft-tokens 2 --prompt Hello --raw-prompt --max-tokens 64 --profile performance --residency offload --quiet-cache
```

A grouped quantized-expert experiment was rejected rather than shipped as a
claimed optimization: dynamically stacking the four cached packed rows for
MLX `gather_qmm` increased the 32-token median from 7.08 to 7.92 seconds. A
future custom packed layout would need cache slots that are already contiguous;
rewriting a Metal kernel is not justified by the current evidence.

#### BF16 dense + quantized routed experts

FreeToken can preserve the dense, attention, router, and shared-expert BF16
weights while quantizing only the routed expert bank. This mixed checkpoint is
specific to the FreeToken bank contract (`freetoken_expert_quantization` in
`config.json`) and is created shard-by-shard, so the original 28.6GB checkpoint
never has to be resident as one MLX model during conversion. The full conversion
used a measured 5.03GB MLX peak on the test machine:

```bash
.venv/bin/ft mlx-quantize-experts --model Qwen/Qwen1.5-MoE-A2.7B --output ./Qwen1.5-MoE-A2.7B-BF16-Q4Experts --bits 4 --group-size 64
.venv/bin/ft generate --backend mlx --model ./Qwen1.5-MoE-A2.7B-BF16-Q4Experts --prompt Hello --raw-prompt --max-tokens 32 --profile performance --quiet-cache
```

On the M4 16GB test machine, stock mlx-lm loaded the BF16 checkpoint with a
reported 28.63GB peak but failed with a Metal out-of-memory error before its
first generated token. FreeToken's unquantized BF16 offload path generated at
1.88 tok/s. The mixed BF16-dense/Q4-expert checkpoint generated 32 tokens at
4.49 tok/s (three-process median) with a 7.93GB peak: about 2.39x the FreeToken
BF16 throughput, while stock mlx-lm could not complete the same BF16-model
request. Expert quantization changes model numerics, so deployments must
evaluate quality on their own workload; 4-bit is the recommended default. A
2-bit experiment reached 6.18 tok/s but visibly damaged the single-prompt sample
output and is not recommended. These smoke tests are not a systematic quality
evaluation.

Projection-aware expert precision is also available as an experimental opt-in.
For example, this keeps `down_proj` at Q4 while using Q3 for `gate_proj` and
`up_proj`:

```bash
.venv/bin/ft mlx-quantize-experts --model Qwen/Qwen1.5-MoE-A2.7B --output ./Qwen1.5-MoE-A2.7B-BF16-Q3UpGate-Q4Down --bits 3 --down-bits 4 --group-size 64
.venv/bin/ft generate --backend mlx --model ./Qwen1.5-MoE-A2.7B-BF16-Q3UpGate-Q4Down --prompt Hello --raw-prompt --max-tokens 128 --profile performance --quiet-cache
```

In a fixed-pressure, equal-memory, interleaved 128-token A/B, this layout used
1,015 cache slots instead of uniform Q4's 864, reduced misses from 3,489 to
2,822, and improved the paired mean from 17.52 to 15.77 seconds (7.31 to 8.12
tok/s, about 11.1%). Both peaked near 8.03GB. With both layouts forced to 864
slots over 64 tokens, it was still about 3.4% faster and used about 0.62GB less
peak memory.

This is a speed/quality tradeoff, not the new default. On a small constructed
135-token teacher-forced check, BF16, uniform Q4, Q3-up/gate-Q4-down, and
uniform Q3 had NLL 2.618, 2.707, 2.725, and 2.865 respectively. The mixed
layout stayed much closer to Q4 than uniform Q3, but this proxy is not a broad
accuracy evaluation. Uniform Q4 remains the recommended default until the
target workload has been evaluated. The projection metadata is a FreeToken
checkpoint extension; ordinary mlx-lm does not load this expert-only format.

## Relationship with upstream FreeToken

This repository tracks the official FreeToken source tree and carries the MLX
backend directly under `python/freetoken/`. FreeToken-MLX remains independent so
Apple-specific experiments can move quickly without asking upstream to maintain
an unsupported platform. Backend-neutral ideas, measurements, and small reusable
changes are shared with upstream when useful.

FreeToken and its paper, branding, and original implementation belong to the
FlashML project and its contributors. FreeToken-MLX's additions focus on the
Apple Silicon backend, adaptive residency, expert-only MLX quantization, memory
budgeting, and reproducible MLX experiments.

## Citation

To cite this independent FreeToken-MLX study, use the author manuscript:

```bibtex
@unpublished{zhu2026freetokenmlx,
  author = {Zhu, Kewen},
  title = {{FreeToken-MLX}: Memory-Bounded {MoE} Inference on {Apple Silicon}},
  year = {2026},
  note = {Author manuscript},
  url = {https://stevezkw1998.github.io/freetoken-mlx/}
}
```

For the reproducibility artifact, see the [versioned benchmark citation](CITATION.cff). If you use the upstream FreeToken system, please also cite the original
[FreeToken paper](https://arxiv.org/abs/2608.16157):

```bibtex
@article{yang2026freetoken,
  title={FreeToken: Efficient Edge-Native MoE Serving with Bandwidth-Adaptive Execution},
  author={Yang, Shuo and Fan, Xiaoze and Pan, Melissa and Xi, Haocheng and Wang, Zhe and Sun, Shanlin and Keutzer, Kurt and Han, Song and Zaharia, Matei and Xu, Chenfeng and Stoica, Ion},
  journal={arXiv preprint arXiv:2608.16157},
  year={2026}
}
```

## Acknowledgment

FreeToken-MLX is built directly on
[FlashML-org/FreeToken](https://github.com/FlashML-org/FreeToken) and is grateful
to its authors and contributors. Upstream FreeToken was deeply inspired by
[mini-sglang](https://github.com/sgl-project/mini-sglang), and learned from and
reused code from the following projects:
[SGLang](https://github.com/sgl-project/sglang),
[vLLM](https://github.com/vllm-project/vllm),
[FlashInfer](https://github.com/flashinfer-ai/flashinfer),
[flash-linear-attention](https://github.com/fla-org/flash-linear-attention),
[LightLLM](https://github.com/ModelTC/lightllm) and [llama.cpp](https://github.com/ggml-org/llama.cpp).

## License

[Apache License 2.0](LICENSE). FreeToken branding and upstream project materials
remain attributable to FlashML and the FreeToken contributors.
