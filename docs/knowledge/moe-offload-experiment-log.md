# MoE offload engineering knowledge: small-cache experiments

Date: 2026-12-25 (Pacific). Companion [reproducible research artifacts](../../benchmarks/m4/cache-retention/README.md).
This is a research decision log: observations, rejected approaches, controls,
and prerequisites for the next experiment, not a production feature announcement.

## 1. Identify the real bottleneck before optimizing

- Historical 55-slot global SLRU reported 0 hits over 21,131 requests in five
  complete Q4 fixed replay runs. These counts include prefill. The old logs lack
  ordered full-layer expert IDs. Do not infer exact reuse distribution or
  decode-only hit rate from these totals.
- For strictly sequential one-token decode, with L routed layers and K unique
  expert IDs per layer group, at least (L−1)×K other distinct layer-expert keys
  intervene between consecutive requests for the same layer's expert. With
  24 layers and top-4, that is ≥92. A cold global demand LRU/SLRU with 55 slots
  cannot retain such requests until reuse; promotion cannot start without a hit.
  This does not generalize to prefill, warmed protected segments, skipped layers,
  overlapping or batched scheduling. Treat this as a cache-policy constraint,
  not proof of original historical miss causality.
- Public trace replay on Sage-A1.5/Qwen3.6-35B Q4_K_M and DeepSeek-V4-Flash
  (3,112,960 requests) showed global demand LRU/SLRU zero hits at virtual
  budgets 88/86; fixed per-layer group retention 13.724%/15.416%, vs global
  frequency/bypass 11.405%/13.452%. These are recorded expert IDs from different
  inference stacks, not Apple inference measurements. See the bundle for exact
  source revisions, selection, controls, and reproduction.
- Existing prior art evaluates layer-local and global caching already:
  [1bit engine](https://1bit.gg/moe-streaming.html),
  [moe-anywhere](https://github.com/carl0sfelipe/moe-anywhere),
  [ExpertCacheBenchmark](https://github.com/pachi-33/ExpertCacheBenchmark).
  Do not present layer-aware caching as novel by itself.

## 2. Decisions and rejected branches

| Direction | Observation | Decision |
|---|---|---|
| Rule-based fixed q=2, group bypass | Simple bounded policy; positive across both external traces; later synthetic Metal timing positive | Continue under strict real-model verification |
| Dynamic quota based on first 32 token positions | +0.146 pp on Sage, −0.076 pp on DeepSeek; no general improvement | NO-GO for current adaptive policy; no RL training |
| Train RL on synthetic routing / offline oracle gap | No independently validated real ordered decoding traces; oracle has unavailable future information | NO-GO |
| Compare only first-layer or synthetic routing | Useful for debugging and falsification, cannot represent a whole model | Scope explicitly; no throughput claim |
| Count fewer materializations as direct speedup | Anchor opens unchanged (128→128), though loads fell 44%; component speed only ~7% | Separately measure cache misses, mapping opens, compute and wall time |
| Optimize global mapping/weight reads in isolation | Existing [M4 expert-replay comparison](../../benchmarks/m4/expert-replay/README.md) observed substantial load-stage benefit but much smaller combined benefit | Report end-to-end matched comparison when available |
| New upstream aligned/direct file-read work | [MLX #5098](https://github.com/ml-explore/mlx/pull/5098), [M=1 kernel issue #4509](https://github.com/ml-explore/mlx/issues/4509) are relevant. Prior local investigation indicated many tensor offsets are not aligned; isolated reads are not proof that the FreeToken loader benefits | Pin actual MLX versions; confirm source path and alignment before comparative claim |
| Skip BF16 parity on the assumption that implementations are deterministic | Existing component diagnostics found small BF16 rounding/greedy discrepancies. Matching a few expert matrices is insufficient to prove full-model equivalence | Keep mismatch records; use fixed-prefix logits/routing and conditional quality |
| Force cache purge or lower hardware safety threshold to get a run | Raw free bytes fell quickly after purge; file cache repopulates. This is not evidence of a leak or continuous disk reading | Never force pressure or close user applications; preserve refusal and avoid repeated purge |

## 3. Implement progressively, fail closed

The proposed `FixedLayerRetentionCache` owns a fixed per-layer number of
persistent expert handles, serves other misses transiently, then selects tags
by recent group, cumulative frequency and deterministic expert ID. Candidate
48 retained + at most 4 transient handles; global comparator up to 51 + 4.
For top-4 and quota 2, no complete group can be served entirely from that
layer's retained cache. Equal logical handles do not imply equal physical
memory, lazy graph lifetimes, or mapped pages.

Test order: ordered trace parser (bounds, missing footer, failed materialization,
resize), offline oracle and comparable online policies, actual cache class
contract, packed synthetic Q4 CUDA-free CPU, then actual small Metal fixture,
then true-model diagnostic only, then trace-off performance. The CPU model
transition verifies cache identity, synchronized offsets, dense hashes,
ordered routes, top-1, complete logits and KV; invalid shape / wrong KV /
resource budget abort and poison the session. The 20 Metal worker receipts are
separate from timing claims. Full real worker outputs are still missing.

## 4. Mac memory pitfalls and safety receipt

A raw free-page reserve is different from Activity Monitor's reclaimable
file cache or memory pressure. File-backed pages can include live mappings and
must not all be assumed reclaimable. `memory_pressure -Q` is a diagnostic metric,
not a guarantee of bytes available to a model. macOS can use idle memory for
file caching; see [Apple Activity Monitor memory guidance](https://support.apple.com/guide/activity-monitor/actmntr1004/mac).

The first component admission was refused (all three raw-free samples below
1.5 GiB); it was never counted as a timed trial. A later admitted component
run completed all 20 workers with zero swaps and stable pageout counters.
Afterward a 30-second read-only observation showed file-backed pages about
3.75 GiB and no sustained read surge. Cumulative process disk-read counters are
not a decomposition of page-cache ownership. The system was green with
zero swap. This is compatible with ordinary reuse of file caches and does not
prove the precise process responsible for historical cache refill.

A subsequent seven-sample full-model check failed the predeclared raw
3 GiB headroom gate (see raw receipt). No model launched, no safety threshold
was reduced, and no new model weights were downloaded. Do not report the
metadata-only dry-run as a passing inference run or infer an OOM from a
pre-launch refusal. Avoid using excessive system instrumentation during a
small-memory test; keep diagnostic/benchmark runs separate.

## 5. Next experiment (not yet executed)

Frozen checkpoint: mlx-community/Qwen1.5-MoE-A2.7B-4bit, revision
`11aaad5b454a361ae33f19fb47b72bc74b3c3b55`; 24 routed layers, 60 experts
per layer, top-4, expert bytes 4,866,048, common nominal 55-slot budget
267,632,640 bytes. Verify tokenizer/config hashes and frozen replay trace.
Local metadata verification passed; dependency environment MLX 0.32.1,
MLX-LM 0.31.3 differs from the small Metal fixture. Do not pool results.

- Admission: seven samples over 30s, raw free ≥3 GiB, pressure level 1,
  system metric ≥60%, no new pageouts/swapouts, stable swap. Before each
  worker re-check. No other model runs. During worker, raw free ≥768 MiB,
  lifetime physical footprint ≤2.5 GiB, bounded 180s, abort upon any
  safety or invalid telemetry. No tuning thresholds downward to bypass.
- Common original prefill in chunks of four; explicit cold decode transition,
  stable eager path, two shard maps, eval/sync every layer, no overlap,
  grouped GEMV or draft. Separate workers; equivalent fixed tokens.
- First 32 fixed decoder inputs, 768 ordered layer groups, 3,072 requested
  experts. Require exact full logit digest per step, top1, routes, KV
  offsets and denominators, then compare per-layer hits, shard opens and
  measured physical/device memory. If not exact, keep the mismatch and stop.
- Only after safe exact real-model diagnostic, use separate trace-off balanced
  timing pairs; multiple prompts; common prefill/transition recorded
  separately; report full decode timing and guard samples. No synthetic
  result is evidence for real model tok/s. Reject unsafe or nonpositive result.
- Longer sequence, real route locality, adaptive policies and cross-device
  trials are subsequent hypotheses, not current performance commitments.
