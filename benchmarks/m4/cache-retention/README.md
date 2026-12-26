# Tiny-budget MoE cache retention: experiments and reproducibility

Research-only, opt-in prototype; **not a production backend change**. Base commit:
[`5fc306b`](https://github.com/stevezkw1998/freetoken-mlx/tree/5fc306b656be9adeb7ad8df31b48a271f763c62f).
The goal is to reduce repeated expert materialization under extremely tight
SSD-offload budgets without changing the ordered expert computation.

## Evidence ladder

| Experiment | Result | What it establishes |
|---|---|---|
| Historical Qwen1.5 Q4 55-slot fixed replay | 0/21,131 cache hits in five complete runs (includes prefill) | Observation only; old logs lack ordered full-layer expert IDs |
| BF16 first-layer route audit | 384 requests, fixed two-slot recency 6.25%, frequency 3.91%, offline optimum 18.75% | First-layer prefill-derived IDs; not end-to-end Q4 |
| 32 public trace sequences, 3,112,960 expert requests | Layer group recency 13.724% and 15.416%; global demand LRU/SLRU both 0% | Offline ID-only replay in two external model traces |
| Adaptive per-layer quota | +0.146 pp Sage, −0.076 pp DeepSeek vs fixed quota | Negative result; fixed policy preferred |
| Packed Q4 synthetic Metal component | 8/8 paired timing wins; 7.02% / 3.22% paired median savings | Actual Apple M4 component latency, not model tokens/s |
| Tiny random Qwen2-MoE CPU prefill → decode | 96/96 complete logits, 2,304/2,304 ordered groups, identical top-1/KV | Explicit transition and arithmetic contract only |
| Full Qwen1.5 Q4 | Metadata-only validation; admission NO-GO | **No full-model result or performance claim** |

Source and result bundles are listed below, and the [knowledge log](../../../docs/knowledge/moe-offload-experiment-log.md)
records decisions, negative results, and safeguards.

## Measured Apple M4 packed-Q4 result (2026-12-25)

MLX 0.32.5, GPU / Metal, 24 synthetic layers, 8 experts/layer, top-4,
16 fixed token positions, three 128×128 affine packed Q4 projections per expert,
group 64. 55 nominal equal-size expert handles including 4 current-group transient
handles; global SLRU retains at most 51, fixed per-layer policy at most 48.
Both use eager materialization, identical ordered linear/activation/accumulation,
eight shard maps, eval/synchronize every layer, no overlap or draft.
Prewarm is excluded; both start measured cache cold. Four diagnostic workers
and 16 timing workers, balanced first-arm order. Complete output digests match
in diagnostic runs. Timing runs validate final output and diagnostic load counts.

| Synthetic route | Loads global → layer | Shard opens global → layer | Wall-time medians (ms) | Median paired savings | Wins |
|---|---:|---:|---:|---:|---:|
| Anchor + rotating | 1536 → 855 (−44.34%) | 128 → 128 | 281.78 → 256.73 | 7.02% | 4/4 |
| Uniform seed | 1536 → 1185 (−22.85%) | 126 → 116 | 283.46 → 266.41 | 3.22% | 4/4 |

Paired savings = median of 100×(global−layer)/global across matched pairs; it
is not the ratio of the two reported medians. Only four pairs per case; no
statistical/generalized speedup claim. 72 memory-guard samples: minimum raw
free 2.424 GiB; largest lifetime process footprint 77.704 MiB; largest MLX
peak 1.480 MiB. The nominal slot cap is not a physical peak-memory guarantee.

Full [summary](receipts/metal-summary.json), [worker receipts](receipts/metal-workers.json),
and [raw outputs, guard samples, and manifest](artifacts/packed-q4-metal-results.tar.gz).

## Additional offline result: how much room for better policies?

Run `python3 -B analyze_routes.py` (standard library only; no model or GPU).
The exact per-layer offline optimum can retain only previously retained or
currently requested experts, no prefetch, two slots per layer, matching
the prototype's retention constraints. A separate brute-force recursion
that permits empty slots agrees on all 243 small checks.

| Synthetic route | Measured recent hits | Frequency-first replay | Offline oracle |
|---|---:|---:|---:|
| Anchor | 681/1536 (44.34%) | 681/1536 | 720/1536 (46.88%) |
| Uniform | 351/1536 (22.85%) | 350/1536 | 649/1536 (42.25%) |

Exact recency counts independently reproduce both measured Metal counts.
Frequency-first and oracle are ID-only results, **not timed**. Random uniform
has an offline gap because the oracle sees future IDs; this is not evidence a
causal policy can close that gap. Anchor is already close. See
[recheck receipt](receipts/synthetic-oracle-recheck.json).

## Reproduce

Run `python3 -B verify_results.py` from this directory for a standard-library
readback of 20 workers, eight matched pairs, all 72 guard samples and the CPU
transition receipts. Verify archived bytes: `cd artifacts && shasum -a 256 -c SHA256SUMS`.
Extract each archive into a new separate directory; names inside are relative.
The original source archives preserve the frozen scripts and pinned code, even
when their historical notes say "private." Those labels describe status at
measurement, not a current access requirement.

* [Frozen component source + synthetic packed weights](artifacts/packed-q4-cache-fixture.tar.gz):
  exact fixture, generator, worker, pinned minimal FreeToken code, safety
  controller, source hashes. In an extracted disposable folder, run
  `shasum -a 256 -c MANIFEST.sha256`; then with a compatible existing Python
  and MLX 0.32.5, run `python guarded_run.py /path/to/python` on Apple Silicon
  only if its admission gate passes. This writes a new `metal-results` folder.
  Do not overwrite the archived result folder. The component uses no full model.
* [Raw Metal receipts](artifacts/packed-q4-metal-results.tar.gz):
  original result-file bytes preserved, AppleDouble metadata excluded.
  Check `shasum -a 256 -c metal-results-manifest.sha256` after extraction.
  The separately included source manifest identifies the companion fixture.
* [Public-trace analysis](artifacts/full-route-cache-diagnostic.tar.gz):
  pinned download references, scripts, per-request aggregate counts, manifests,
  bootstrap and adaptive results; not raw third-party routing arrays.
  See included README for exact dependencies and commands. Separate
  [summary](receipts/public-route-summary.json),
  [adaptive](receipts/public-route-adaptive.json).
* [First-layer BF16 diagnostic](artifacts/layer-retention-diagnostic.tar.gz):
  source trace subset, audit, counts, hashes. It is not a full-model trace.
* [Ordered-cache-access instrumentation draft](artifacts/freetoken-ordered-cache-access-private.tar.gz):
  opt-in patch and tests, not applied to production; no prompt text, paths
  or token content; diagnostic-only, bounded streaming receipt, no speed claims.
* [Tiny CPU model transition](artifacts/prefill-transition-q4-contract.tar.gz):
  reference model test, transcript/digests and environment; see its README for
  exact adjacent component fixture directory name.

The full-model run remains **unexecuted**: see [metadata receipt](receipts/full-model-preflight-only.json)
and [admission refusal](receipts/full-admission-no-go-2026-12-25.json).
Do not substitute synthetic results for missing real Qwen1.5 Q4 outputs.
